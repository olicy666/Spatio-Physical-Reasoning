"""Risk-Aware Evidence Escalation & Active Probe Planner.

Implements:
- Explicit object physical belief record (phi_mean, phi_std)
- Level 3: Verify-while-executing (forward_head discrepancy detection + TTI refinement)
- Level 4: Risk-filtered Expected Information Gain (EIG) active probe selector
  * Filters candidate probes via risk_head(P0, a_probe, phi, sigma) < tau_safe
  * Ranks safe probes by predictive response variance across K physics particles through forward_head
- Risk-aware gating: routes low-risk (recoverable) -> Level 3, high-risk (irreversible) -> Level 4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.sim.phase1_env import (
    ObjectSpec,
    Phase1CounterfactualEnv,
    NoiseSpec,
    denormalize_phi,
    encode_action,
    normalize_phi,
)
from src.world_model.phys_world_model import AppearanceAgnosticWorldModel


@dataclass
class PhysicalBelief:
    phi_norm: np.ndarray    # (3,) normalized [mass, com_z_rel, friction] in [0, 1]
    sigma_norm: np.ndarray  # (3,) normalized uncertainty std


def mass_to_exec_effort(mass_kg: float) -> float:
    """Map estimated canister mass (kg) to calibrated gripper/lift effort_norm in [0.15, 0.95]."""
    return float(np.clip(0.16 + 0.80 * (mass_kg - 0.12) / 1.25, 0.15, 0.95))


def build_candidate_probes(hazard_prox: float) -> List[Dict]:
    """Standardized probe library spanning contact heights & action modes (push vs micro-lift)."""
    return [
        {
            "name": "low_base_push",
            "action_type": "push",
            "contact_z_rel": 0.18,
            "effort_norm": 0.45,
            "dist_norm": 0.35,
            "vec": encode_action("push", 0.18, 0.45, 0.35, hazard_prox),
        },
        {
            "name": "mid_height_push",
            "action_type": "push",
            "contact_z_rel": 0.52,
            "effort_norm": 0.50,
            "dist_norm": 0.50,
            "vec": encode_action("push", 0.52, 0.50, 0.50, hazard_prox),
        },
        {
            "name": "high_contact_push",
            "action_type": "push",
            "contact_z_rel": 0.82,
            "effort_norm": 0.55,
            "dist_norm": 0.65,
            "vec": encode_action("push", 0.82, 0.55, 0.65, hazard_prox),
        },
        {
            "name": "compliant_micro_lift",
            "action_type": "lift",
            "contact_z_rel": 0.50,
            "effort_norm": 0.50,
            "dist_norm": 0.25,
            "vec": encode_action("lift", 0.50, 0.50, 0.25, hazard_prox),
        },
    ]


class RiskAwarePlanner:
    """Uses the frozen 3-Head Physical World Model for Level 3/4 online decision making."""

    def __init__(
        self,
        model: AppearanceAgnosticWorldModel,
        device: torch.device,
        tau_risk: float = 0.28,
        tau_safe_probe: float = 0.12,
        dev_thresh: float = 0.22,
    ):
        self.model = model
        self.model.eval()
        self.device = device
        self.tau_risk = tau_risk
        self.tau_safe_probe = tau_safe_probe
        self.dev_thresh = dev_thresh

    @torch.no_grad()
    def estimate_risk(self, pc: np.ndarray, action_vec: np.ndarray, belief: PhysicalBelief) -> float:
        pc_t = torch.from_numpy(pc).unsqueeze(0).to(self.device)
        a_t = torch.from_numpy(action_vec).unsqueeze(0).to(self.device)
        phi_t = torch.from_numpy(belief.phi_norm).unsqueeze(0).to(self.device)
        sig_t = torch.from_numpy(belief.sigma_norm).unsqueeze(0).to(self.device)
        return float(self.model.predict_risk_prob(pc_t, a_t, phi_t, sig_t).item())

    @torch.no_grad()
    def predict_expected_tau(self, pc: np.ndarray, action_vec: np.ndarray, belief: PhysicalBelief) -> np.ndarray:
        pc_t = torch.from_numpy(pc).unsqueeze(0).to(self.device)
        a_t = torch.from_numpy(action_vec).unsqueeze(0).to(self.device)
        phi_t = torch.from_numpy(belief.phi_norm).unsqueeze(0).to(self.device)
        return self.model.predict_forward(pc_t, a_t, phi_t).squeeze(0).cpu().numpy()

    def update_belief_from_obs(
        self,
        pc: np.ndarray,
        action_vec: np.ndarray,
        tau_obs: np.ndarray,
        prior: PhysicalBelief,
        use_tti_refine: bool = True,
    ) -> PhysicalBelief:
        """Precision-weighted fusion of prior and inverse_head posterior (+ optional 5-step TTI)."""
        pc_t = torch.from_numpy(pc).unsqueeze(0).to(self.device)
        a_t = torch.from_numpy(action_vec).unsqueeze(0).to(self.device)
        tau_t = torch.from_numpy(tau_obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            phi_inv, logvar_inv = self.model.infer_inverse(pc_t, a_t, tau_t)
            sig_inv = torch.exp(0.5 * logvar_inv).squeeze(0).cpu().numpy()
            mu_inv = phi_inv.squeeze(0).cpu().numpy()

        # Gaussian precision-weighted Bayesian update (dimensions with high sigma_inv keep prior!)
        prec_0 = 1.0 / (np.square(prior.sigma_norm) + 1e-4)
        prec_obs = 1.0 / (np.square(sig_inv) + 1e-4)
        post_var = 1.0 / (prec_0 + prec_obs)
        post_mean = np.clip(post_var * (prec_0 * prior.phi_norm + prec_obs * mu_inv), 0.0, 1.0)
        post_std = np.sqrt(post_var)

        if use_tti_refine:
            # Lightweight 5-step Test-Time Inference (TTI) refining phi through frozen forward_head
            phi_opt = torch.tensor(post_mean, dtype=torch.float32, device=self.device, requires_grad=True)
            prior_t = torch.tensor(post_mean, dtype=torch.float32, device=self.device)
            prior_prec_t = torch.tensor(1.0 / (post_var + 0.02), dtype=torch.float32, device=self.device)
            opt = torch.optim.Adam([phi_opt], lr=0.05)
            h_fixed = self.model.encode(pc_t, a_t).detach()
            for _ in range(5):
                opt.zero_grad()
                tau_hat = self.model.forward_head(torch.cat([h_fixed, phi_opt.unsqueeze(0)], dim=-1))
                loss_data = torch.nn.functional.smooth_l1_loss(tau_hat, tau_t, beta=0.05)
                loss_reg = 0.02 * torch.mean(prior_prec_t * (phi_opt - prior_t) ** 2)
                (loss_data + loss_reg).backward()
                opt.step()
                with torch.no_grad():
                    phi_opt.clamp_(0.0, 1.0)
            post_mean = phi_opt.detach().cpu().numpy()

        return PhysicalBelief(phi_norm=post_mean.astype(np.float32), sigma_norm=post_std.astype(np.float32))

    @torch.no_grad()
    def select_safe_informative_probe(
        self,
        pc: np.ndarray,
        belief: PhysicalBelief,
        hazard_prox: float,
        n_particles: int = 8,
        rng: np.random.Generator | None = None,
    ) -> Tuple[Dict, float, float]:
        """Level 4 probe selector: Risk-filtered EIG maximizing forward_head response variance."""
        rng = rng or np.random.default_rng(0)
        candidates = build_candidate_probes(hazard_prox)
        # Focus EIG on mass-sensitive observables when task is lift-transport
        particles = np.clip(
            belief.phi_norm[None, :] + rng.normal(0.0, 1.0, size=(n_particles, 3)) * belief.sigma_norm[None, :],
            0.0, 1.0,
        ).astype(np.float32)
        pc_rep = torch.from_numpy(pc).unsqueeze(0).repeat(n_particles, 1, 1).to(self.device)
        phi_rep = torch.from_numpy(particles).to(self.device)

        scored = []
        for cand in candidates:
            p_risk = self.estimate_risk(pc, cand["vec"], belief)
            a_rep = torch.from_numpy(cand["vec"]).unsqueeze(0).repeat(n_particles, 1).to(self.device)
            tau_preds = self.model.predict_forward(pc_rep, a_rep, phi_rep).cpu().numpy()
            # Predictive variance across physics particles = Expected Information Gain proxy
            eig = float(np.mean(np.var(tau_preds, axis=0)))
            scored.append((cand, p_risk, eig))

        safe_cands = [item for item in scored if item[1] < self.tau_safe_probe]
        if safe_cands:
            best = max(safe_cands, key=lambda x: x[2])
        else:
            # Fallback: strictly safest candidate
            best = min(scored, key=lambda x: x[1])
        return best
