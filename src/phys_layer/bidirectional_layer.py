"""
Center-Stage Bidirectional Physical World Model + Persistent Physical Memory Layer
==================================================================================
Wraps the trained Stage S1 Bidirectional Physical World Model (`PaperScaleWorldModelV2`)
and Persistent Physical Memory (`PhysicalMemoryStore`) as a reusable, backbone-agnostic
Plug-and-Play Physical Intuition Layer for ANY frozen VLM / VLA.

Closed-loop inference cycle:
  1. PhysMem lookup: if this physical object instance was previously probed, recall its
     calibrated posterior belief -> 0 redundant probes!
  2. Counterfactual Identifiability Gate (CIG) prior (mu_0, sigma_0, action) from ANY frozen VLM.
  3. Forward World Model Risk & Value-of-Information (VoI) Gate: simulate risk reduction
     VoI = max(0, R(prior) - R(expected_post_probe)) so external hazard proximity on visually
     clear objects does NOT trigger useless redundant probes!
  4. Active Micro-Probe + Inverse World Model Update (when visually unidentifiable OR
     VoI > tau_voi): map real 16-D contact telemetry (force/torque/disp/slip)
     -> sharp posterior (mu_WM, sigma_WM) -> precision-weighted Bayes fusion -> commit to PhysMem!
  5. Forward World Model Safe Planning: choose lowest-risk execution action & effort.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from src.franka.franka_osc_env import PHI5_MAX, PHI5_MIN, denormalize_phi5, encode_action10, normalize_phi5
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2


@dataclass
class PhysicalBeliefState:
    mu_mass_kg: float
    sigma_mass_kg: float
    crush_est_n: float = 21.0
    sigma_crush_n: float = 3.0
    source: str = "prior"  # "prior" | "inverse_wm" | "phys_mem"


class PhysicalMemoryStore:
    """Cross-episode persistent physical belief memory keyed by object instance ID."""

    def __init__(self) -> None:
        self._store: Dict[str, PhysicalBeliefState] = {}

    def lookup(self, obj_id: str) -> Optional[PhysicalBeliefState]:
        st = self._store.get(obj_id)
        if st is None:
            return None
        return PhysicalBeliefState(
            mu_mass_kg=st.mu_mass_kg,
            sigma_mass_kg=st.sigma_mass_kg,
            crush_est_n=st.crush_est_n,
            sigma_crush_n=st.sigma_crush_n,
            source="phys_mem",
        )

    def commit(self, obj_id: str, belief: PhysicalBeliefState) -> None:
        self._store[obj_id] = PhysicalBeliefState(
            mu_mass_kg=belief.mu_mass_kg,
            sigma_mass_kg=belief.sigma_mass_kg,
            crush_est_n=belief.crush_est_n,
            sigma_crush_n=belief.sigma_crush_n,
            source="phys_mem",
        )

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


def effort_for_mass(mass_kg: float, sig_kg: float = 0.04) -> float:
    req_f = (float(mass_kg) + 1.15 * float(sig_kg) + 0.18) * 9.81
    return float(np.clip((req_f - 3.8) / 20.0, 0.14, 0.96))


class BidirectionalPhysLayer:
    """
    Backbone-agnostic plug-and-play interface to Stage S1 Bidirectional Physical World Model.
    """

    def __init__(self, wm_ckpt: Path, device: str = "cpu") -> None:
        ck = torch.load(wm_ckpt, map_location=device, weights_only=False)
        self.device = torch.device(device)
        self.wm = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(self.device)
        self.wm.load_state_dict(ck["model"])
        self.wm.eval()
        self.temperature = float(ck.get("temperature", 1.0))
        self.memory = PhysicalMemoryStore()

    @torch.no_grad()
    def encode_geometry(self, pc_512: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.wm.encoder(torch.from_numpy(pc_512[None].astype(np.float32)).to(self.device))

    @torch.no_grad()
    def _fuse(self, tok: torch.Tensor, g_feat: torch.Tensor, actions: np.ndarray) -> torch.Tensor:
        K = len(actions)
        q = self.wm.act_enc(torch.from_numpy(actions.astype(np.float32)).to(self.device)).unsqueeze(1)
        attn_out, _ = self.wm.cross_attn(q, tok.expand(K, -1, -1), tok.expand(K, -1, -1), need_weights=False)
        h_attn = self.wm.ag_norm(q + attn_out).squeeze(1)
        return self.wm.ag_fuse(torch.cat([h_attn, g_feat.expand(K, -1)], dim=-1))

    @torch.no_grad()
    def forward_predict_risk(
        self,
        tok: torch.Tensor,
        g_feat: torch.Tensor,
        actions: np.ndarray,
        belief: PhysicalBeliefState,
    ) -> np.ndarray:
        """Forward World Model: predict calibrated failure risk P(fail | action, belief, 3D pc)."""
        K = len(actions)
        phi_raw = np.array([belief.mu_mass_kg, 0.04, 0.45, belief.crush_est_n, 0.0], dtype=np.float32)
        sig_raw = np.array([belief.sigma_mass_kg, 0.12, 0.15, belief.sigma_crush_n, 0.05], dtype=np.float32)
        phi_n = np.clip(normalize_phi5(phi_raw), 0.0, 1.0)
        sig_n = np.clip(sig_raw / (PHI5_MAX - PHI5_MIN), 0.01, 0.45)

        h = self._fuse(tok, g_feat, actions)
        bel_t = torch.from_numpy(np.broadcast_to(phi_n[None], (K, 5)).copy()).to(self.device)
        sig_t = torch.from_numpy(np.broadcast_to(sig_n[None], (K, 5)).copy()).to(self.device)
        logits = self.wm.risk_head(torch.cat([h, bel_t, sig_t], dim=-1)).squeeze(-1)
        return torch.sigmoid(logits / self.temperature).cpu().numpy()

    @torch.no_grad()
    def inverse_update_belief(
        self,
        tok: torch.Tensor,
        g_feat: torch.Tensor,
        prior: PhysicalBeliefState,
        probe_action10: np.ndarray,
        tau16_norm: np.ndarray,
        obj_id: Optional[str] = None,
    ) -> PhysicalBeliefState:
        """Inverse World Model: infer physical parameters from real contact telemetry & Bayes-fuse."""
        h = self._fuse(tok, g_feat, probe_action10[None])
        tau_t = torch.from_numpy(tau16_norm[None].astype(np.float32)).to(self.device)
        z = self.wm.inverse_trunk(torch.cat([h, tau_t], dim=-1))
        phi_m_n = (torch.sigmoid(self.wm.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)[0].cpu().numpy()
        phi_s_n = torch.exp(0.5 * torch.clamp(self.wm.inverse_logvar(z), -7.0, 0.5))[0].cpu().numpy()
        phi_hat = denormalize_phi5(phi_m_n)
        phi_sd = phi_s_n * (PHI5_MAX - PHI5_MIN)

        s_wm = max(float(phi_sd[0]), 0.025)
        s0 = max(float(prior.sigma_mass_kg), 0.04)
        prec = (1.0 / (s0 ** 2)) + (1.0 / (s_wm ** 2))
        sig_post = float(np.sqrt(1.0 / prec))
        mu_post = float(((prior.mu_mass_kg / (s0 ** 2)) + (float(phi_hat[0]) / (s_wm ** 2))) / prec)

        post = PhysicalBeliefState(
            mu_mass_kg=mu_post,
            sigma_mass_kg=sig_post,
            crush_est_n=prior.crush_est_n,
            sigma_crush_n=prior.sigma_crush_n,
            source="inverse_wm",
        )
        if obj_id is not None:
            self.memory.commit(obj_id, post)
        return post

    @torch.no_grad()
    def inverse_infer_damping(
        self,
        tok: torch.Tensor,
        g_feat: torch.Tensor,
        action10: np.ndarray,
        tau16_norm: np.ndarray,
    ) -> float:
        """Inverse World Model: infer normalized joint damping/resistance phi[4] for articulated mechanisms."""
        h = self._fuse(tok, g_feat, action10[None])
        tau_t = torch.from_numpy(tau16_norm[None].astype(np.float32)).to(self.device)
        z = self.wm.inverse_trunk(torch.cat([h, tau_t], dim=-1))
        phi_m_n = (torch.sigmoid(self.wm.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)[0].cpu().numpy()
        phi_hat = denormalize_phi5(phi_m_n)
        return float(phi_hat[4])

    def select_action(
        self,
        tok: torch.Tensor,
        g_feat: torch.Tensor,
        belief: PhysicalBeliefState,
        hazard_prox: float,
        hazard_dist: float,
        tau_risk: float = 0.14,
        use_forward_risk: bool = True,
    ) -> Tuple[str, float, float]:
        """Forward World Model action selection under risk budget tau_risk."""
        eff_lift = effort_for_mass(belief.mu_mass_kg, belief.sigma_mass_kg)
        if not use_forward_risk:
            return "full_lift", eff_lift, 0.0

        a_lift = encode_action10("full_lift", 0.60, eff_lift, 0.85, hazard_prox, False)
        r_lift = float(self.forward_predict_risk(tok, g_feat, a_lift[None], belief)[0])
        if r_lift <= tau_risk:
            return "full_lift", eff_lift, r_lift

        push_eff = float(np.clip(0.30 + 0.28 * belief.mu_mass_kg, 0.32, 0.42 if belief.crush_est_n < 12.0 else 0.68))
        a_push = encode_action10("push", 0.24, push_eff, 0.72, hazard_prox, False)
        r_push = float(self.forward_predict_risk(tok, g_feat, a_push[None], belief)[0])
        if r_push <= tau_risk and hazard_dist > 0.165:
            return "push", push_eff, r_push
        if r_push < r_lift and hazard_dist > 0.165 and belief.crush_est_n >= 12.0:
            return "push", min(push_eff, 0.48), r_push
        return "full_lift", eff_lift, r_lift

    def compute_probe_voi(
        self,
        tok: torch.Tensor,
        g_feat: torch.Tensor,
        prior: PhysicalBeliefState,
        hazard_prox: float,
        hazard_dist: float,
        tau_risk: float = 0.14,
        sigma_post_expected: float = 0.045,
    ) -> Tuple[str, float, float, float]:
        """
        Upgrade 3 — Value-of-Information (VoI) Probe Gate:
        Measures how much Forward World Model failure risk an active micro-probe can
        genuinely REDUCE by shrinking epistemic mass uncertainty sigma_0 -> sigma_post_expected:
            VoI = max(0, R_prior - R_post_expected)

        Crucially separates:
          - Epistemic mass risk (reducible by probing -> high VoI)
          - Aleatoric/geometric hazard risk (e.g. close water cup next to visually clear glass
            with sigma_0=0.08 -> probing cannot move the water cup -> tiny VoI -> skip probe!)

        Returns: (mode0, eff0, r_prior, voi)
        """
        mode0, eff0, r_prior = self.select_action(tok, g_feat, prior, hazard_prox, hazard_dist, tau_risk=tau_risk)
        if prior.sigma_mass_kg <= sigma_post_expected + 1e-3:
            return mode0, eff0, r_prior, 0.0

        # Evaluate expected post-probe risk using sharpened epistemic uncertainty around current mean
        post_exp = PhysicalBeliefState(
            mu_mass_kg=prior.mu_mass_kg,
            sigma_mass_kg=min(prior.sigma_mass_kg, sigma_post_expected),
            crush_est_n=prior.crush_est_n,
            sigma_crush_n=prior.sigma_crush_n,
            source="voi_hypothetical",
        )
        _, _, r_post = self.select_action(tok, g_feat, post_exp, hazard_prox, hazard_dist, tau_risk=tau_risk)
        voi = max(0.0, float(r_prior) - float(r_post))
        return mode0, eff0, float(r_prior), float(voi)
