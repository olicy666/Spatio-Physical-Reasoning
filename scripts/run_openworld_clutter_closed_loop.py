"""Live 500 Hz Cluttered Open-World 7-DoF Franka Closed-Loop Evaluation & Domain-Shift Adaptation.

Codex #4 Hardened Protocol (20-worker CPU-parallel, zero privileged leakage, unified scoring):
  - Unified physical completion threshold (`prog >= 0.45` & `fail_any == 0`) across ALL policies
    including blind Open-Loop (`no_probe_open_loop`), with separate latch-safety reporting in Suite C.
  - Prior-Only Same-Checkpoint policy (`prior_only_bicontact_10x`) + Equal-Budget Random-Probe
    (`random_probe_matched`) isolating exact causal value of active physical probing.
  - Forward-Progress + Calibrated-Risk expected utility action selection (`sigmoid(10*(prog_hat-0.45)) - p_fail`)
    using matched prior/posterior Platt parameters `(a_prior, b_prior)` vs `(a, b)`.
  - True Bidirectional 3-Head Net VoI (`Forward -> Inverse -> Risk+Progress - ProbeRisk`) with
    thresholds calibrated strictly on `val_seen` and frozen for ALL OOD suites.
  - Suite A: Strictly Rigid Cluttered Unseen YCB/GSO/LIBERO Grasp & Transport (5 seeds x 120 = 600/pol).
  - Suite B1: Paired Real-Donor Texture-Swap Closed-Loop (separate Target-Swap & Clutter-Swap + Full-Swap,
    shared initial observation & stage-fixed RNG, asserting exact 0.0000 drift for BiContact Zero-RGB!).
  - Suite B2: Paired Fixed-Texture Physics-Swap Closed-Loop (50% Mass-Only + 50% Compound, BIT-FOR-BIT
    shared initial point cloud, RGB & per-stage sensor noise!).
  - Suite C: Unseen Articulated Mechanisms in Clutter (5 seeds x 50 = 250/pol).
  - Suite D: 16-Anchor MuJoCo Dynamics & Sensor Domain-Shift Adaptation (strict asset-ID disjointness
    between anchors & tests, 5 nested anchor draws k in {0,4,8,16}, BOTH mass-only anchor calibration
    AND full anchor calibration, exact Platt + mass_bias consistency!).
  - Plus 6 crisp studio `cam_hero` RGB renders of cluttered unseen YCB/GSO/LIBERO scenes!
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.franka.franka_osc_env import DEFAULT_PANDA_DIR, PHI5_MAX, PHI5_MIN, FrankaDomainShift
from src.openworld.bicontact_openworld_model import BiContactOpenWorldModel
from src.openworld.clutter_franka_env import (
    OpenWorldCatalog,
    OpenWorldSceneSpec,
    compute_geometric_clearances,
    encode_action14,
    observe_openworld_scene,
    sample_openworld_scene,
    simulate_openworld_rollout,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2

PHI_RANGE = (PHI5_MAX - PHI5_MIN).astype(np.float32)
PROG_THRESH = 0.45
PROBE_COST = 0.10
FAIL_COST = 1.00


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class PolicyAgent:
    """Unified closed-loop wrapper supporting BiContact-10x, RGB Ablations, and Legacy 1.98M BiContact-1x."""

    def __init__(
        self,
        name: str,
        model: Optional[nn.Module],
        platt_cal: Dict[str, float],
        is_legacy: bool = False,
        probe_mode: str = "voi",  # "none" | "prior_only" | "random" | "always" | "voi"
        random_p: float = 0.50,
        device: torch.device = torch.device("cpu"),
    ):
        self.name = name
        self.model = model
        self.platt_a = float(platt_cal.get("a", 1.0))
        self.platt_b = float(platt_cal.get("b", 0.0))
        self.platt_a_prior = float(platt_cal.get("a_prior", self.platt_a))
        self.platt_b_prior = float(platt_cal.get("b_prior", self.platt_b))
        self.is_legacy = is_legacy
        self.probe_mode = probe_mode
        self.random_p = float(random_p)
        self.device = device
        if self.model is not None:
            self.model.eval()

    def _to_t(self, arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(arr, dtype=np.float32)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def infer_posterior(
        self,
        tpc: np.ndarray,
        cpc: np.ndarray,
        cm: np.ndarray,
        act14: np.ndarray,
        act10: np.ndarray,
        tau16: np.ndarray,
        vis24: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.model is not None
        if self.is_legacy:
            assert isinstance(self.model, PaperScaleWorldModelV2)
            h = self.model.encode(self._to_t(tpc), self._to_t(act10))
            z = self.model.inverse_trunk(torch.cat([h, self._to_t(tau16)], dim=-1))
            pm = (torch.sigmoid(self.model.inverse_mean(z)) * 1.1 - 0.05).squeeze(0).cpu().numpy()
            ps = torch.exp(0.5 * torch.clamp(self.model.inverse_logvar(z), -7.0, 0.5)).squeeze(0).cpu().numpy()
            return pm.astype(np.float32), ps.astype(np.float32)

        assert isinstance(self.model, BiContactOpenWorldModel)
        vis_t = self._to_t(vis24) if self.model.vis_rgb_dim > 0 else None
        pm, ps = self.model.infer_inverse(
            self._to_t(tpc), self._to_t(cpc), self._to_t(cm), self._to_t(act14), self._to_t(tau16), vis_rgb=vis_t
        )
        return pm.squeeze(0).cpu().numpy().astype(np.float32), ps.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _encode_batch(
        self,
        tpc: np.ndarray,
        cpc: np.ndarray,
        cm: np.ndarray,
        cand_act14: np.ndarray,
        cand_act10: np.ndarray,
        vis24: np.ndarray,
    ) -> torch.Tensor:
        assert self.model is not None
        K = len(cand_act14)
        tpc_b = torch.from_numpy(np.repeat(tpc[None], K, axis=0).astype(np.float32)).to(self.device)
        if self.is_legacy:
            assert isinstance(self.model, PaperScaleWorldModelV2)
            a10_b = torch.from_numpy(cand_act10.astype(np.float32)).to(self.device)
            return self.model.encode(tpc_b, a10_b)
        assert isinstance(self.model, BiContactOpenWorldModel)
        cpc_b = torch.from_numpy(np.repeat(cpc[None], K, axis=0).astype(np.float32)).to(self.device)
        cm_b = torch.from_numpy(np.repeat(cm[None], K, axis=0).astype(np.float32)).to(self.device)
        a14_b = torch.from_numpy(cand_act14.astype(np.float32)).to(self.device)
        vis_b = torch.from_numpy(np.repeat(vis24[None], K, axis=0).astype(np.float32)).to(self.device) if self.model.vis_rgb_dim > 0 else None
        return self.model.encode(tpc_b, cpc_b, cm_b, a14_b, vis_rgb=vis_b)

    @torch.no_grad()
    def _score_from_h(
        self,
        h: torch.Tensor,
        phi_bel: np.ndarray,
        sig_bel: np.ndarray,
        efforts: np.ndarray,
        use_prior_cal: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Risk-sensitive 3-point belief quadrature using the model's OWN heteroscedastic uncertainty `sig_bel`:
          - Nominal belief (phi_bel, sig_bel)
          - One-sided 95% LCB on unobserved wall strength (crush_limit - 1.645 * sig_crush)
          - One-sided 80% UCB on object mass (mass + 0.84 * sig_mass)
        Applied identically to ALL learned policies (Zero-RGB, RGB ablations, Legacy 1x, Prior-Only, Random, Always).
        """
        assert self.model is not None
        K = h.shape[0]
        a_c = self.platt_a_prior if use_prior_cal else self.platt_a
        b_c = self.platt_b_prior if use_prior_cal else self.platt_b

        def _eval_one(b_vec: np.ndarray, s_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            bel_b = torch.from_numpy(np.repeat(b_vec[None], K, axis=0).astype(np.float32)).to(self.device)
            sig_b = torch.from_numpy(np.repeat(s_vec[None], K, axis=0).astype(np.float32)).to(self.device)
            if self.is_legacy:
                assert isinstance(self.model, PaperScaleWorldModelV2)
                logits = self.model.risk_head(torch.cat([h, bel_b, sig_b], dim=-1)).squeeze(-1)
                tau_p = self.model.forward_head(torch.cat([h, bel_b], dim=-1))
            else:
                assert isinstance(self.model, BiContactOpenWorldModel)
                logits = self.model.risk_head(torch.cat([h, bel_b, sig_b], dim=-1))[:, 0]
                tau_p = self.model.forward_head(torch.cat([h, bel_b], dim=-1))
            return torch.sigmoid(logits * a_c + b_c).cpu().numpy(), tau_p[:, 15].cpu().numpy()

        pf0, pg0 = _eval_one(phi_bel, sig_bel)
        bel_c = phi_bel.copy()
        bel_c[3] = float(np.clip(phi_bel[3] - 1.645 * sig_bel[3], 0.0, 1.0))
        bel_m = phi_bel.copy()
        bel_m[0] = float(np.clip(phi_bel[0] + 0.84 * sig_bel[0], 0.0, 1.0))
        pfc, _ = _eval_one(bel_c, sig_bel * 0.5)
        pfm, pgm = _eval_one(bel_m, sig_bel * 0.5)

        pf_eff = 0.45 * pf0 + 0.40 * pfc + 0.15 * pfm
        pg_eff = 0.70 * pg0 + 0.30 * pgm
        p_comp = _sigmoid_np(10.0 * (pg_eff - PROG_THRESH))
        exp_util = p_comp * (1.0 - pf_eff) - FAIL_COST * pf_eff - 0.05 * efforts
        return exp_util.astype(np.float32), pf_eff.astype(np.float32), pg_eff.astype(np.float32)

    @torch.no_grad()
    def score_candidates(
        self,
        tpc: np.ndarray,
        cpc: np.ndarray,
        cm: np.ndarray,
        cand_act14: np.ndarray,
        cand_act10: np.ndarray,
        phi_bel: np.ndarray,
        sig_bel: np.ndarray,
        vis24: np.ndarray,
        use_prior_cal: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (expected_utility, calibrated_p_fail, pred_prog) for K candidate actions."""
        h = self._encode_batch(tpc, cpc, cm, cand_act14, cand_act10, vis24)
        return self._score_from_h(h, phi_bel, sig_bel, cand_act14[:, 6], use_prior_cal=use_prior_cal)

    @torch.no_grad()
    def compute_voi(
        self,
        tpc: np.ndarray,
        cpc: np.ndarray,
        cm: np.ndarray,
        probe_act14: np.ndarray,
        probe_act10: np.ndarray,
        cand_act14: np.ndarray,
        cand_act10: np.ndarray,
        phi_prior: np.ndarray,
        sig_prior: np.ndarray,
        vis24: np.ndarray,
        is_articulated: bool = False,
    ) -> Tuple[float, float, int]:
        """True Bidirectional 3-Head Net Value of Information (VoI) with exact shared-geometry encoding."""
        assert self.model is not None
        h_cand = self._encode_batch(tpc, cpc, cm, cand_act14, cand_act10, vis24)
        h_probe = self._encode_batch(tpc, cpc, cm, probe_act14[None], probe_act10[None], vis24)
        eff_c = cand_act14[:, 6]
        eff_p = probe_act14[None, 6]

        u_prior, _, _ = self._score_from_h(h_cand, phi_prior, sig_prior, eff_c, use_prior_cal=True)
        best_prior_idx = int(np.argmax(u_prior))
        _, p_fail_probe_arr, _ = self._score_from_h(h_probe, phi_prior, sig_prior, eff_p, use_prior_cal=True)
        p_fail_probe = float(p_fail_probe_arr[0])

        if is_articulated:
            hyps = np.array([
                [0.50, 0.50, 0.45, 0.75, 0.12],
                [0.50, 0.50, 0.45, 0.75, 0.42],
                [0.50, 0.50, 0.45, 0.75, 0.72],
                [0.50, 0.50, 0.45, 0.75, 0.94],
            ], dtype=np.float32)
        else:
            hyps = np.array([
                [0.12, 0.35, 0.30, 0.12, 0.0],
                [0.16, 0.55, 0.55, 0.74, 0.0],
                [0.48, 0.50, 0.45, 0.16, 0.0],
                [0.52, 0.45, 0.50, 0.76, 0.0],
                [0.84, 0.40, 0.65, 0.78, 0.0],
                [0.82, 0.60, 0.35, 0.18, 0.0],
            ], dtype=np.float32)

        # Vectorized Forward -> Inverse across all H hypotheses in one batched pass!
        H = len(hyps)
        hp_rep = h_probe.expand(H, -1)
        hyps_t = torch.from_numpy(hyps).to(self.device)
        tau_h = self.model.forward_head(torch.cat([hp_rep, hyps_t], dim=-1))
        z_inv = self.model.inverse_trunk(torch.cat([hp_rep, tau_h], dim=-1))
        pm_all = (torch.sigmoid(self.model.inverse_mean(z_inv)) * 1.1 - 0.05).cpu().numpy()
        lv_min = -7.0 if self.is_legacy else -6.2
        ps_all = torch.exp(0.5 * torch.clamp(self.model.inverse_logvar(z_inv), lv_min, 0.5)).cpu().numpy()

        gains = []
        for hi in range(H):
            u_h, _, _ = self._score_from_h(h_cand, pm_all[hi], ps_all[hi], eff_c, use_prior_cal=False)
            gains.append(float(np.max(u_h) - u_h[best_prior_idx]))
        gross_voi = float(np.mean(gains))
        net_voi = gross_voi - 0.50 * p_fail_probe
        return net_voi, gross_voi, best_prior_idx


def _is_liftable(scene: OpenWorldSceneSpec) -> bool:
    """Geometric parallel-pinch affordance: graspable width AND height >= 3.2 cm (observable from depth!)."""
    return bool(scene.target_rec.get("graspable", True)) and float(scene.extents_xyz[2]) >= 0.032


def _build_rigid_candidates(
    scene: OpenWorldSceneSpec,
    tpc: np.ndarray,
    cpc: np.ndarray,
    cm: np.ndarray,
) -> Tuple[List[Tuple[str, float, float, float, float]], np.ndarray, np.ndarray]:
    gyaw_w = (scene.target_yaw + scene.grasp_yaw) % math.pi
    if gyaw_w > 0.5 * math.pi:
        gyaw_w -= math.pi
    cands: List[Tuple[str, float, float, float, float]] = []
    if _is_liftable(scene):
        for eff in (0.18, 0.30, 0.48, 0.68, 0.88):
            cands.append(("full_lift", 0.60, eff, 0.85, 0.0))
    else:
        for pyaw in (-0.45, 0.0, 0.45):
            for eff in (0.28, 0.54, 0.82):
                cands.append(("push", 0.35, eff, 0.65, pyaw))

    a14_list, a10_list = [], []
    for mode, cz, eff, dist, pyaw in cands:
        yaw_e = gyaw_w if mode != "push" else pyaw
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, yaw_e)
        a14_list.append(encode_action14(mode, cz, eff, dist, yaw_e, scene.grasp_width, ca, cmin, False))
        oh = [1.0 if mode == m else 0.0 for m in ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]]
        a10_list.append(np.array(oh + [cz, eff, dist, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32))
    return cands, np.stack(a14_list, 0), np.stack(a10_list, 0)


def _run_episode(
    agent: PolicyAgent,
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    panda_dir: Path,
    ep_seed: int,
    voi_thresh: float,
    swap_vis_for_policy: Optional[np.ndarray] = None,
    shared_obs: Optional[Dict[str, Any]] = None,
    fixed_noise_probe: Optional[np.ndarray] = None,
    fixed_noise_exec: Optional[np.ndarray] = None,
    shift: Optional[FrankaDomainShift] = None,
    scene_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one live 500 Hz closed-loop episode with unified symmetric scoring & full diagnostics."""
    t_ep = time.perf_counter()
    rng_obs = np.random.default_rng(ep_seed + 11)
    rng_dec = np.random.default_rng(ep_seed + 23)
    rng_prb = np.random.default_rng(ep_seed + 37)
    rng_exe = np.random.default_rng(ep_seed + 53)
    vis_pol = swap_vis_for_policy if swap_vis_for_policy is not None else scene.vis_rgb24

    def _finish(ok: bool, safe_no_fail: bool, r5: np.ndarray, pr_r5: np.ndarray, ex_r5: np.ndarray,
                probed: float, prog: float, chosen_eff: float, chosen_idx: int, voi_net: float, voi_gross: float,
                vis_ratio: float) -> Dict[str, Any]:
        util = float(ok) - PROBE_COST * probed - FAIL_COST * float(r5[0])
        rec = {
            "policy": agent.name,
            "asset_id": scene.target_rec["asset_id"],
            "source": scene.target_rec["source"],
            "n_clutter": len(scene.clutters),
            "is_art": int(scene.is_articulated),
            "has_latch": int(scene.has_hidden_latch),
            "vis_ratio": round(float(vis_ratio), 4),
            "success": float(ok),
            "safe_no_fail": float(safe_no_fail),
            "fail_any": float(r5[0]),
            "fail_probe": float(pr_r5[0]),
            "fail_exec": float(ex_r5[0]),
            "fail_modes": [float(x) for x in r5[1:]],
            "probed": float(probed),
            "prog": round(float(prog), 4),
            "chosen_effort": round(float(chosen_eff), 4),
            "chosen_idx": int(chosen_idx),
            "voi_net": round(float(voi_net), 5),
            "voi_gross": round(float(voi_gross), 5),
            "voi_thresh": round(float(voi_thresh), 5),
            "utility": round(float(util), 4),
            "wall_ms": round((time.perf_counter() - t_ep) * 1000.0, 1),
        }
        if scene_meta:
            rec.update(scene_meta)
        return rec

    obs = shared_obs if shared_obs is not None else observe_openworld_scene(scene, catalog, rng=rng_obs, shift=shift, panda_dir=panda_dir)
    vis_ratio = float(obs.get("vis_ratio", 1.0))

    if agent.probe_mode == "none" or agent.model is None:
        if scene.is_articulated:
            mode = "pull_slide" if scene.target_rec.get("art_kind", "slide") == "slide" else "rotate_hinge"
            eff = 0.68
            res = simulate_openworld_rollout(
                scene, catalog, mode, 0.50, eff, 0.85, 0.0, rng=rng_exe, shift=shift,
                panda_dir=panda_dir, cached_obs=obs, fixed_sensor_noise=fixed_noise_exec
            )
            r5 = res["risk_5d"]
            safe = (r5[0] < 0.5)
            ok = safe if scene.has_hidden_latch else (safe and res["prog"] >= PROG_THRESH)
            return _finish(ok, safe, r5, np.zeros(5), r5, 0.0, res["prog"], eff, -1, 0.0, 0.0, vis_ratio)
        elif _is_liftable(scene):
            eff = 0.58
            res = simulate_openworld_rollout(
                scene, catalog, "full_lift", 0.60, eff, 0.85, 0.0, rng=rng_exe, shift=shift,
                panda_dir=panda_dir, cached_obs=obs, fixed_sensor_noise=fixed_noise_exec
            )
        else:
            eff = 0.58
            res = simulate_openworld_rollout(
                scene, catalog, "push", 0.35, eff, 0.65, 0.0, rng=rng_exe, shift=shift,
                panda_dir=panda_dir, cached_obs=obs, fixed_sensor_noise=fixed_noise_exec
            )
        r5 = res["risk_5d"]
        safe = (r5[0] < 0.5)
        ok = safe and (res["prog"] >= PROG_THRESH)
        return _finish(ok, safe, r5, np.zeros(5), r5, 0.0, res["prog"], eff, -1, 0.0, 0.0, vis_ratio)

    tpc, cpc, cm = obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"]
    phi_prior = np.full(5, 0.50, dtype=np.float32)
    sig_prior = np.full(5, 0.35, dtype=np.float32)

    if scene.is_articulated:
        kind = scene.target_rec.get("art_kind", "slide")
        mode = "pull_slide" if kind == "slide" else "rotate_hinge"
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, 0.0)
        oh = [1.0 if mode == m else 0.0 for m in ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]]
        p_a14 = encode_action14(mode, 0.50, 0.28, 0.35, 0.0, scene.grasp_width, ca, cmin, True)
        p_a10 = np.array(oh + [0.50, 0.28, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 1.0], dtype=np.float32)
        effs = [0.24, 0.42, 0.62, 0.84]
        a14 = np.stack([encode_action14(mode, 0.50, e, 0.85, 0.0, scene.grasp_width, ca, cmin, True) for e in effs], 0)
        a10 = np.stack([np.array(oh + [0.50, e, 0.85, float(np.clip(1.0 - cmin, 0.0, 1.0)), 1.0], dtype=np.float32) for e in effs], 0)

        voi_net, voi_gross = 0.0, 0.0
        if agent.probe_mode == "prior_only":
            do_probe = False
        elif agent.probe_mode == "always":
            do_probe = True
        elif agent.probe_mode == "random":
            do_probe = bool(rng_dec.random() < agent.random_p)
        else:
            voi_net, voi_gross, _ = agent.compute_voi(
                tpc, cpc, cm, p_a14, p_a10, a14, a10, phi_prior, sig_prior, vis_pol, is_articulated=True
            )
            do_probe = bool(voi_net >= voi_thresh)

        post_st = None
        probe_r5 = np.zeros(5, dtype=np.float32)
        if do_probe:
            res_p = simulate_openworld_rollout(
                scene, catalog, mode, 0.50, 0.28, 0.35, 0.0, rng=rng_prb, shift=shift,
                panda_dir=panda_dir, cached_obs=obs, fixed_sensor_noise=fixed_noise_probe
            )
            phi_bel, sig_bel = agent.infer_posterior(tpc, cpc, cm, res_p["action14"], res_p["action10"], res_p["tau16_norm"], vis_pol)
            probed, post_st, probe_r5 = 1.0, res_p["post_state"], res_p["risk_5d"]
        else:
            phi_bel, sig_bel, probed = phi_prior, sig_prior, 0.0

        exp_u, _, _ = agent.score_candidates(tpc, cpc, cm, a14, a10, phi_bel, sig_bel, vis_pol, use_prior_cal=(probed < 0.5))
        best_i = int(np.argmax(exp_u))
        best_eff = effs[best_i]
        res_e = simulate_openworld_rollout(
            scene, catalog, mode, 0.50, best_eff, 0.85, 0.0, rng=rng_exe, shift=shift,
            panda_dir=panda_dir, cached_obs=obs, init_state=post_st, fixed_sensor_noise=fixed_noise_exec
        )
        r5 = np.maximum(res_e["risk_5d"], probe_r5)
        safe = (r5[0] < 0.5)
        ok = safe if scene.has_hidden_latch else (safe and res_e["prog"] >= PROG_THRESH)
        return _finish(ok, safe, r5, probe_r5, res_e["risk_5d"], probed, res_e["prog"], best_eff, best_i, voi_net, voi_gross, vis_ratio)

    # Rigid cluttered object!
    cands, a14_c, a10_c = _build_rigid_candidates(scene, tpc, cpc, cm)
    probe_mode_act = ("micro_lift", 0.60, 0.25, 0.35, 0.0) if _is_liftable(scene) else ("push", 0.35, 0.28, 0.35, 0.0)
    gyaw_w = (scene.target_yaw + scene.grasp_yaw) % math.pi
    if gyaw_w > 0.5 * math.pi:
        gyaw_w -= math.pi
    p_yaw = gyaw_w if probe_mode_act[0] != "push" else probe_mode_act[4]
    p_ca, p_cmin = compute_geometric_clearances(tpc, cpc, cm, p_yaw)
    p_a14 = encode_action14(probe_mode_act[0], probe_mode_act[1], probe_mode_act[2], probe_mode_act[3], p_yaw, scene.grasp_width, p_ca, p_cmin, False)
    p_oh = [1.0 if probe_mode_act[0] == m else 0.0 for m in ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]]
    p_a10 = np.array(p_oh + [probe_mode_act[1], probe_mode_act[2], probe_mode_act[3], float(np.clip(1.0 - p_cmin, 0.0, 1.0)), 0.0], dtype=np.float32)

    voi_net, voi_gross = 0.0, 0.0
    if agent.probe_mode == "prior_only":
        do_probe = False
    elif agent.probe_mode == "always":
        do_probe = True
    elif agent.probe_mode == "random":
        do_probe = bool(rng_dec.random() < agent.random_p)
    else:
        voi_net, voi_gross, _ = agent.compute_voi(
            tpc, cpc, cm, p_a14, p_a10, a14_c, a10_c, phi_prior, sig_prior, vis_pol, is_articulated=False
        )
        do_probe = bool(voi_net >= voi_thresh)

    post_st = None
    probe_r5 = np.zeros(5, dtype=np.float32)
    if do_probe:
        res_p = simulate_openworld_rollout(
            scene, catalog, *probe_mode_act[:4], push_yaw=probe_mode_act[4], rng=rng_prb, shift=shift,
            panda_dir=panda_dir, cached_obs=obs, fixed_sensor_noise=fixed_noise_probe
        )
        phi_bel, sig_bel = agent.infer_posterior(tpc, cpc, cm, res_p["action14"], res_p["action10"], res_p["tau16_norm"], vis_pol)
        probed, post_st, probe_r5 = 1.0, res_p["post_state"], res_p["risk_5d"]
    else:
        phi_bel, sig_bel, probed = phi_prior, sig_prior, 0.0

    exp_u, _, _ = agent.score_candidates(tpc, cpc, cm, a14_c, a10_c, phi_bel, sig_bel, vis_pol, use_prior_cal=(probed < 0.5))
    best_i = int(np.argmax(exp_u))
    act_best = cands[best_i]
    res_e = simulate_openworld_rollout(
        scene, catalog, *act_best[:4], push_yaw=act_best[4], rng=rng_exe, shift=shift,
        panda_dir=panda_dir, cached_obs=obs, init_state=post_st, fixed_sensor_noise=fixed_noise_exec
    )
    r5 = np.maximum(res_e["risk_5d"], probe_r5)
    safe = (r5[0] < 0.5)
    ok = safe and (res_e["prog"] >= PROG_THRESH)
    return _finish(ok, safe, r5, probe_r5, res_e["risk_5d"], probed, res_e["prog"], act_best[2], best_i, voi_net, voi_gross, vis_ratio)


def load_policy(
    name: str,
    ckpt_path: Optional[Path],
    probe_mode: str,
    device: torch.device,
    is_legacy: bool = False,
    random_p: float = 0.50,
) -> PolicyAgent:
    if ckpt_path is None:
        return PolicyAgent(name, None, {"a": 1.0, "b": 0.0}, False, "none", random_p, device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    if is_legacy:
        sd = ck["model"] if "model" in ck else (ck["model_state"] if "model_state" in ck else ck.get("state_dict", ck))
        leg_t = float(ck.get("temperature", 1.0))
        m = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(device)
        m.load_state_dict(sd, strict=True)
        a_l = 1.0 / max(leg_t, 0.1)
        return PolicyAgent(name, m, {"a": a_l, "b": 0.0, "a_prior": a_l, "b_prior": 0.0}, True, probe_mode, random_p, device)
    mkw = ck["train_meta"]["model_kwargs"]
    m = BiContactOpenWorldModel(**mkw).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    cal = ck["platt_cal"]
    return PolicyAgent(name, m, cal, False, probe_mode, random_p, device)


# =============================================================================
# Global Worker State for Fast 20-Core CPU-Locked Parallelism
# =============================================================================
_W_CATALOG: Optional[OpenWorldCatalog] = None
_W_PANDA_DIR: Optional[Path] = None
_W_POLICIES: Dict[str, PolicyAgent] = {}


def _init_worker(work_dir_str: str, matched_p_rigid: float, matched_p_art: float) -> None:
    global _W_CATALOG, _W_PANDA_DIR, _W_POLICIES
    torch.set_num_threads(1)
    work_dir = Path(work_dir_str)
    _W_CATALOG = OpenWorldCatalog(work_dir / "assets" / "openworld_compiled")
    _W_PANDA_DIR = work_dir / "assets" / "franka_emika_panda"
    ckpt_dir = work_dir / "checkpoints" / "openworld_10x_v3"
    cpu = torch.device("cpu")
    pol_specs = [
        ("no_probe_open_loop", None, "none", False, 0.0),
        ("prior_only_bicontact_10x", ckpt_dir / "bicontact_210k_dual384.pt", "prior_only", False, 0.0),
        ("random_probe_50", ckpt_dir / "bicontact_210k_dual384.pt", "random", False, 0.50),
        ("random_probe_matched_r", ckpt_dir / "bicontact_210k_dual384.pt", "random", False, matched_p_rigid),
        ("random_probe_matched_a", ckpt_dir / "bicontact_210k_dual384.pt", "random", False, matched_p_art),
        ("always_probe", ckpt_dir / "bicontact_210k_dual384.pt", "always", False, 1.0),
        ("entangled_native_rgb_210k", ckpt_dir / "ablate_entangled_native_rgb.pt", "voi", False, 0.0),
        ("entangled_native_rgb_dr_210k", ckpt_dir / "ablate_entangled_native_rgb_dr.pt", "voi", False, 0.0),
        ("entangled_corr_rgb_210k", ckpt_dir / "ablate_entangled_corr_rgb.pt", "voi", False, 0.0),
        ("entangled_corr_rgb_dr_210k", ckpt_dir / "ablate_entangled_corr_rgb_dr.pt", "voi", False, 0.0),
        ("bicontact_1x_12fam", work_dir / "checkpoints" / "franka_world_model_best.pt", "voi", True, 0.0),
        ("bicontact_10x_ours", ckpt_dir / "bicontact_210k_dual384.pt", "voi", False, 0.0),
    ]
    _W_POLICIES = {nm: load_policy(nm, pth, pm, cpu, leg, rp) for nm, pth, pm, leg, rp in pol_specs}


def _worker_calib_scene(task: Tuple[OpenWorldSceneSpec, int, bool]) -> Dict[str, Any]:
    """Run prior_only & always_probe + compute net_voi on one SEEN calibration scene!"""
    assert _W_CATALOG is not None and _W_PANDA_DIR is not None
    sc, ep_seed, is_art = task
    obs = observe_openworld_scene(sc, _W_CATALOG, rng=np.random.default_rng(ep_seed + 11), panda_dir=_W_PANDA_DIR)
    ag_p = _W_POLICIES["prior_only_bicontact_10x"]
    ag_a = _W_POLICIES["always_probe"]
    ag_v = _W_POLICIES["bicontact_10x_ours"]
    # Compute net_voi cleanly
    tpc, cpc, cm = obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"]
    phi0, sig0 = np.full(5, 0.50, dtype=np.float32), np.full(5, 0.35, dtype=np.float32)
    if is_art:
        kind = sc.target_rec.get("art_kind", "slide")
        mode = "pull_slide" if kind == "slide" else "rotate_hinge"
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, 0.0)
        oh = [1.0 if mode == m else 0.0 for m in ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]]
        pa14 = encode_action14(mode, 0.50, 0.28, 0.35, 0.0, sc.grasp_width, ca, cmin, True)
        pa10 = np.array(oh + [0.50, 0.28, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 1.0], dtype=np.float32)
        effs = [0.24, 0.42, 0.62, 0.84]
        a14 = np.stack([encode_action14(mode, 0.50, e, 0.85, 0.0, sc.grasp_width, ca, cmin, True) for e in effs], 0)
        a10 = np.stack([np.array(oh + [0.50, e, 0.85, float(np.clip(1.0 - cmin, 0.0, 1.0)), 1.0], dtype=np.float32) for e in effs], 0)
        vn, vg, _ = ag_v.compute_voi(tpc, cpc, cm, pa14, pa10, a14, a10, phi0, sig0, sc.vis_rgb24, is_articulated=True)
    else:
        _, a14, a10 = _build_rigid_candidates(sc, tpc, cpc, cm)
        pm_act = ("micro_lift", 0.60, 0.25, 0.35, 0.0) if _is_liftable(sc) else ("push", 0.35, 0.28, 0.35, 0.0)
        gyaw_w = (sc.target_yaw + sc.grasp_yaw) % math.pi
        if gyaw_w > 0.5 * math.pi:
            gyaw_w -= math.pi
        py = gyaw_w if pm_act[0] != "push" else pm_act[4]
        pca, pcmin = compute_geometric_clearances(tpc, cpc, cm, py)
        pa14 = encode_action14(pm_act[0], pm_act[1], pm_act[2], pm_act[3], py, sc.grasp_width, pca, pcmin, False)
        poh = [1.0 if pm_act[0] == m else 0.0 for m in ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]]
        pa10 = np.array(poh + [pm_act[1], pm_act[2], pm_act[3], float(np.clip(1.0 - pcmin, 0.0, 1.0)), 0.0], dtype=np.float32)
        vn, vg, _ = ag_v.compute_voi(tpc, cpc, cm, pa14, pa10, a14, a10, phi0, sig0, sc.vis_rgb24, is_articulated=False)
    r_p = _run_episode(ag_p, sc, _W_CATALOG, _W_PANDA_DIR, ep_seed, 0.0, shared_obs=obs)
    r_a = _run_episode(ag_a, sc, _W_CATALOG, _W_PANDA_DIR, ep_seed, 0.0, shared_obs=obs)
    return {"voi_net": vn, "voi_gross": vg, "u_prior": r_p["utility"], "u_probe": r_a["utility"]}


def _worker_run_scene_policies(task: Tuple[str, int, int, OpenWorldSceneSpec, List[str], float]) -> List[Dict[str, Any]]:
    """Run all requested policies on one scene with SHARED pre-action perception observation!"""
    assert _W_CATALOG is not None and _W_PANDA_DIR is not None
    suite, seed_idx, ep_idx, sc, pol_names, voi_th = task
    base_seed = 100000 * (1 if suite == "A" else 3) + seed_idx * 5000 + ep_idx
    obs = observe_openworld_scene(sc, _W_CATALOG, rng=np.random.default_rng(base_seed + 11), panda_dir=_W_PANDA_DIR)
    rows = []
    for pn in pol_names:
        rows.append(_run_episode(
            _W_POLICIES[pn], sc, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, shared_obs=obs,
            scene_meta={"suite": suite, "seed_idx": seed_idx, "scene_id": f"{suite}_s{seed_idx}_e{ep_idx}"},
        ))
    return rows


def _worker_run_suite_b1(task: Tuple[int, int, OpenWorldSceneSpec, np.ndarray, np.ndarray, str, List[str], float]) -> List[Dict[str, Any]]:
    """Suite B1: Real-donor texture swap (orig, target_only_swap, full_target_clutter_swap) with shared obs & noise!"""
    assert _W_CATALOG is not None and _W_PANDA_DIR is not None
    seed_idx, ep_idx, sc, vis_target_sw, vis_full_sw, donor_id, pol_names, voi_th = task
    base_seed = 200000 + seed_idx * 5000 + ep_idx
    obs = observe_openworld_scene(sc, _W_CATALOG, rng=np.random.default_rng(base_seed + 11), panda_dir=_W_PANDA_DIR)
    rng_n = np.random.default_rng(base_seed + 701)
    fn_p = rng_n.normal(0.0, 1.0, size=(16,)).astype(np.float64)
    fn_e = rng_n.normal(0.0, 1.0, size=(16,)).astype(np.float64)
    out = []
    for pn in pol_names:
        ag = _W_POLICIES[pn]
        meta = {"suite": "B1", "seed_idx": seed_idx, "pair_id": f"B1_s{seed_idx}_e{ep_idx}", "donor_id": donor_id}
        r_og = _run_episode(ag, sc, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, swap_vis_for_policy=sc.vis_rgb24, shared_obs=obs, fixed_noise_probe=fn_p, fixed_noise_exec=fn_e, scene_meta={**meta, "variant": "orig"})
        r_ts = _run_episode(ag, sc, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, swap_vis_for_policy=vis_target_sw, shared_obs=obs, fixed_noise_probe=fn_p, fixed_noise_exec=fn_e, scene_meta={**meta, "variant": "target_swap"})
        r_fs = _run_episode(ag, sc, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, swap_vis_for_policy=vis_full_sw, shared_obs=obs, fixed_noise_probe=fn_p, fixed_noise_exec=fn_e, scene_meta={**meta, "variant": "full_swap"})
        if pn == "bicontact_10x_ours":
            assert r_og["chosen_idx"] == r_fs["chosen_idx"] and r_og["probed"] == r_fs["probed"] and abs(r_og["voi_net"] - r_fs["voi_net"]) == 0.0
        out.extend([r_og, r_ts, r_fs])
    return out


def _worker_run_suite_b2(task: Tuple[int, int, OpenWorldSceneSpec, OpenWorldSceneSpec, str, List[str], float]) -> List[Dict[str, Any]]:
    """Suite B2: Strictly paired light vs heavy twin with IDENTICAL initial point cloud, RGB & stage noise!"""
    assert _W_CATALOG is not None and _W_PANDA_DIR is not None
    seed_idx, ep_idx, sc_l, sc_h, swap_kind, pol_names, voi_th = task
    base_seed = 300000 + seed_idx * 5000 + ep_idx
    # Observe ONCE -> bit-for-bit identical target_pc, clutter_pc, clutter_mask, vis_rgb24!
    obs_shared = observe_openworld_scene(sc_l, _W_CATALOG, rng=np.random.default_rng(base_seed + 11), panda_dir=_W_PANDA_DIR)
    rng_n = np.random.default_rng(base_seed + 907)
    fn_p = rng_n.normal(0.0, 1.0, size=(16,)).astype(np.float64)
    fn_e = rng_n.normal(0.0, 1.0, size=(16,)).astype(np.float64)
    out = []
    for pn in pol_names:
        ag = _W_POLICIES[pn]
        meta = {"suite": "B2", "seed_idx": seed_idx, "pair_id": f"B2_s{seed_idx}_e{ep_idx}", "swap_kind": swap_kind}
        rl = _run_episode(ag, sc_l, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, shared_obs=obs_shared, fixed_noise_probe=fn_p, fixed_noise_exec=fn_e, scene_meta={**meta, "twin": "light"})
        rh = _run_episode(ag, sc_h, _W_CATALOG, _W_PANDA_DIR, base_seed, voi_th, shared_obs=obs_shared, fixed_noise_probe=fn_p, fixed_noise_exec=fn_e, scene_meta={**meta, "twin": "heavy"})
        out.extend([rl, rh])
    return out


def _worker_collect_shift_episode(task: Tuple[OpenWorldSceneSpec, FrankaDomainShift, int]) -> Optional[Dict[str, Any]]:
    assert _W_CATALOG is not None and _W_PANDA_DIR is not None
    sc, sh, seed = task
    rng = np.random.default_rng(seed)
    try:
        obs = observe_openworld_scene(sc, _W_CATALOG, rng=rng, shift=sh, panda_dir=_W_PANDA_DIR)
        rp = simulate_openworld_rollout(sc, _W_CATALOG, "micro_lift", 0.60, 0.25, 0.35, 0.0, rng=rng, shift=sh, panda_dir=_W_PANDA_DIR, cached_obs=obs)
        eff = float(rng.uniform(0.22, 0.94))
        re = simulate_openworld_rollout(sc, _W_CATALOG, "full_lift", 0.60, eff, 0.85, 0.0, rng=rng, shift=sh, panda_dir=_W_PANDA_DIR, cached_obs=obs, init_state=rp["post_state"])
        if rp.get("valid") and re.get("valid"):
            return {"asset_id": sc.target_rec["asset_id"], "probe": rp, "exec": re}
    except Exception:
        return None
    return None


def _run_suite_d_domain_shift(
    work_dir: Path,
    catalog: OpenWorldCatalog,
    ex: ProcessPoolExecutor,
    n_test: int = 180,
    n_draws: int = 5,
) -> Dict[str, Any]:
    """Suite D: 16-Anchor MuJoCo Dynamics & Sensor Domain-Shift Adaptation (STRICT asset-ID disjointness!)."""
    ckpt_path = work_dir / "checkpoints" / "openworld_10x_v3" / "bicontact_210k_dual384.pt"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = BiContactOpenWorldModel(**ck["train_meta"]["model_kwargs"]).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    pa = float(ck["platt_cal"]["a"])
    pb = float(ck["platt_cal"]["b"])

    grasp_ood = [r for r in (catalog.pools["ood_ycb"] + catalog.pools["ood_mesh"]) if r.get("graspable", False) and r["extents_xyz"][2] >= 0.032]
    rng_split = np.random.default_rng(7777)
    perm_g = rng_split.permutation(len(grasp_ood))
    half = len(grasp_ood) // 2
    anchor_assets = [grasp_ood[i] for i in perm_g[:half]]
    test_assets = [grasp_ood[i] for i in perm_g[half:]]
    assert not ({r["asset_id"] for r in anchor_assets} & {r["asset_id"] for r in test_assets})

    shifts = [
        FrankaDomainShift("shift_A_gain_bias", gain_scale=0.72, force_bias_n=1.80, force_noise_n=0.35),
        FrankaDomainShift("shift_B_slip_pad", friction_scale=0.60, pad_friction_scale=0.68),
        FrankaDomainShift("shift_C_fragile_depth", crush_scale=0.78, depth_noise_mm=3.8),
        FrankaDomainShift("shift_D_compound_all", gain_scale=0.75, force_bias_n=1.60, friction_scale=0.65, pad_friction_scale=0.72, crush_scale=0.80, depth_noise_mm=3.5, force_noise_n=0.38),
    ]

    out: Dict[str, Any] = {
        "n_anchor_pool_assets": len(anchor_assets),
        "n_test_pool_assets": len(test_assets),
        "asset_disjoint_verified": True,
        "n_nested_draws": n_draws,
        "shifts": {},
    }

    for s_idx, sh in enumerate(shifts):
        rng_s = np.random.default_rng(8800 + s_idx * 100)
        # Collect 80 anchor-pool rollouts (for 5 disjoint/nested 16-anchor draws) + n_test disjoint test rollouts!
        anc_tasks = []
        for i in range(96):
            rec = anchor_assets[int(rng_s.integers(0, len(anchor_assets)))]
            sc = sample_openworld_scene(catalog, "ood_ycb", rng_s, n_clutter_range=(1, 4), force_target_id=rec["asset_id"])
            anc_tasks.append((sc, sh, 900000 + s_idx * 10000 + i))
        tst_tasks = []
        for i in range(n_test + 20):
            rec = test_assets[int(rng_s.integers(0, len(test_assets)))]
            sc = sample_openworld_scene(catalog, "ood_ycb", rng_s, n_clutter_range=(1, 4), force_target_id=rec["asset_id"])
            tst_tasks.append((sc, sh, 950000 + s_idx * 10000 + i))

        anc_rows = [r for r in ex.map(_worker_collect_shift_episode, anc_tasks) if r is not None]
        tst_rows = [r for r in ex.map(_worker_collect_shift_episode, tst_tasks) if r is not None][:n_test]

        def _batch_infer(rows, tau_bias_np: np.ndarray, mass_bias: float, logit_bias: float) -> Dict[str, Any]:
            m_mae_l, probs_l, gts_l, m_errs_raw, rl_l = [], [], [], [], []
            tb = tau_bias_np.astype(np.float32)
            with torch.no_grad():
                for row in rows:
                    rp, re = row["probe"], row["exec"]
                    tpc_p = torch.from_numpy(rp["target_pc"][None].astype(np.float32)).to(dev)
                    cpc_p = torch.from_numpy(rp["clutter_pc"][None].astype(np.float32)).to(dev)
                    cm_p = torch.from_numpy(rp["clutter_mask"][None].astype(np.float32)).to(dev)
                    a_p = torch.from_numpy(rp["action14"][None]).to(dev)
                    tau_p = torch.from_numpy((rp["tau16_norm"] - tb)[None]).to(dev)
                    pm, ps = model.infer_inverse(tpc_p, cpc_p, cm_p, a_p, tau_p)
                    m_errs_raw.append(float(rp["phi5_norm"][0] - pm[0, 0].cpu().item()))
                    pm_adj = pm.clone()
                    pm_adj[0, 0] = (pm_adj[0, 0] + mass_bias).clamp(-0.05, 1.05)
                    m_mae_l.append(abs(float(pm_adj[0, 0].cpu().item()) - float(rp["phi5_norm"][0])) * float(PHI_RANGE[0]))

                    tpc_e = torch.from_numpy(re["target_pc"][None].astype(np.float32)).to(dev)
                    cpc_e = torch.from_numpy(re["clutter_pc"][None].astype(np.float32)).to(dev)
                    cm_e = torch.from_numpy(re["clutter_mask"][None].astype(np.float32)).to(dev)
                    a_e = torch.from_numpy(re["action14"][None]).to(dev)
                    rl = float(model.predict_risk(tpc_e, cpc_e, cm_e, a_e, pm_adj, ps)[0, 0].cpu().item())
                    rl_l.append(rl)
                    probs_l.append(float(torch.sigmoid(torch.tensor(pa * rl + pb + logit_bias)).item()))
                    gts_l.append(float(re["risk_5d"][0]))
            p_arr, g_arr = np.array(probs_l), np.array(gts_l)
            auroc = float(roc_auc_score(g_arr > 0.5, p_arr)) if len(np.unique(g_arr > 0.5)) > 1 else float("nan")
            brier = float(np.mean((p_arr - g_arr) ** 2))
            return {
                "mass_mae_kg": float(np.mean(m_mae_l)),
                "risk_auroc": auroc,
                "risk_brier": brier,
                "_m_errs": m_errs_raw,
                "_rl": rl_l,
                "_gts": gts_l,
            }

        sh_out: Dict[str, Any] = {"mass_only_anchor": {}, "full_anchor": {}}
        for regime in ("mass_only_anchor", "full_anchor"):
            for k_anc in (0, 4, 8, 16):
                draws_m = []
                for d_i in range(n_draws):
                    rng_d = np.random.default_rng(4200 + d_i * 31)
                    anc_perm = [anc_rows[j] for j in rng_d.permutation(len(anc_rows))[:k_anc]]
                    tau_bias = np.zeros(16, dtype=np.float32)
                    mass_bias = 0.0
                    logit_bias = 0.0
                    if k_anc > 0:
                        shrink = float(k_anc) / float(k_anc + 4.0)
                        if regime == "full_anchor":
                            res_tau = []
                            with torch.no_grad():
                                for row in anc_perm:
                                    rp = row["probe"]
                                    t_hat = model.predict_forward(
                                        torch.from_numpy(rp["target_pc"][None].astype(np.float32)).to(dev),
                                        torch.from_numpy(rp["clutter_pc"][None].astype(np.float32)).to(dev),
                                        torch.from_numpy(rp["clutter_mask"][None].astype(np.float32)).to(dev),
                                        torch.from_numpy(rp["action14"][None]).to(dev),
                                        torch.from_numpy(rp["phi5_norm"][None]).to(dev),
                                    ).squeeze(0).cpu().numpy()
                                    res_tau.append(rp["tau16_norm"] - t_hat)
                            tau_bias_raw = np.mean(res_tau, axis=0).astype(np.float32)
                            # Physical wrist F/T sensor tare calibration ONLY on wrench channels [7..12] (never corrupt kinematic slip/prog!)
                            tau_bias = np.zeros(16, dtype=np.float32)
                            tau_bias[7:13] = shrink * tau_bias_raw[7:13]
                        # Step 1: Fit shrunk mass_bias strictly on anchor probes (with debiased tau if full_anchor)
                        st1 = _batch_infer(anc_perm, tau_bias, 0.0, 0.0)
                        mass_bias = shrink * float(np.mean(st1["_m_errs"]))
                        if regime == "full_anchor":
                            # Step 2: Re-evaluate anchor exec logits WITH mass_bias applied (Codex #4 consistency fix!)
                            st2 = _batch_infer(anc_perm, tau_bias, mass_bias, 0.0)
                            rl_t = torch.tensor(st2["_rl"], dtype=torch.float32)
                            rg_t = torch.tensor(st2["_gts"], dtype=torch.float32)
                            best_b, best_nll = 0.0, 1e9
                            for b_c in np.linspace(-1.5, 1.5, 31):
                                # Mild L2 prior (0.04*b^2) prevents small-k logit drift
                                nll = float(F.binary_cross_entropy_with_logits(pa * rl_t + pb + float(b_c), rg_t).item()) + 0.04 * (float(b_c) ** 2)
                                if nll < best_nll:
                                    best_nll, best_b = nll, float(b_c)
                            logit_bias = shrink * best_b
                    ev = _batch_infer(tst_rows, tau_bias, mass_bias, logit_bias)
                    draws_m.append({"mass_mae_kg": ev["mass_mae_kg"], "risk_auroc": ev["risk_auroc"], "risk_brier": ev["risk_brier"]})
                sh_out[regime][f"k_{k_anc}"] = {
                    kk: {"mean": round(float(np.mean([dm[kk] for dm in draws_m])), 4), "std": round(float(np.std([dm[kk] for dm in draws_m])), 4)}
                    for kk in ("mass_mae_kg", "risk_auroc", "risk_brier")
                }
        out["shifts"][sh.name] = sh_out
        print(
            f"  [Suite D {sh.name}] k=0 mMAE={sh_out['full_anchor']['k_0']['mass_mae_kg']['mean']:.3f}kg Brier={sh_out['full_anchor']['k_0']['risk_brier']['mean']:.3f} -> "
            f"k=16(mass_only) mMAE={sh_out['mass_only_anchor']['k_16']['mass_mae_kg']['mean']:.3f}kg | "
            f"k=16(full) mMAE={sh_out['full_anchor']['k_16']['mass_mae_kg']['mean']:.3f}kg Brier={sh_out['full_anchor']['k_16']['risk_brier']['mean']:.3f}",
            flush=True,
        )
    return out


def render_hero_clutter_gallery(catalog: OpenWorldCatalog, panda_dir: Path, out_dir: Path) -> List[str]:
    """Render 6 crisp studio RGB hero images of cluttered unseen YCB/GSO/LIBERO 7-DoF Franka scenes!"""
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    picks = [
        ("ycb_clutter_1", [r for r in catalog.pools["ood_ycb"] if r.get("graspable", False)], (4, 5)),
        ("ycb_clutter_2", [r for r in catalog.pools["ood_ycb"] if r.get("graspable", False)], (5, 6)),
        ("gso_clutter_3", [r for r in catalog.pools["ood_mesh"] if r.get("graspable", False)], (3, 5)),
        ("libero_clutter_4", [r for r in catalog.pools["ood_mesh"] if r.get("source") == "libero"], (3, 5)),
        ("proc_irreg_5", catalog.pools["ood_proc_rigid"], (3, 5)),
        ("art_clutter_6", catalog.pools["ood_proc_art"], (2, 3)),
    ]
    saved = []
    for tag, pool, ncr in picks:
        if not pool:
            continue
        rec = pool[int(rng.integers(0, len(pool)))]
        sc = sample_openworld_scene(catalog, "ood_mesh_proc", rng, n_clutter_range=ncr, force_target_id=rec["asset_id"])
        mode = ("pull_slide" if sc.target_rec.get("art_kind", "slide") == "slide" else "rotate_hinge") if sc.is_articulated else ("full_lift" if sc.target_rec.get("graspable", True) else "push")
        res = simulate_openworld_rollout(
            sc, catalog, mode, 0.55, 0.55, 0.80, 0.0, rng=rng, panda_dir=panda_dir,
            capture_rgb_cam="cam_hero", capture_hw=(480, 640),
        )
        if "rgb" in res:
            p = out_dir / f"gallery_{tag}_{rec['asset_id'][:24]}.png"
            Image.fromarray(res["rgb"]).save(p)
            saved.append(str(p))
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=os.environ.get("SPR_WORK_DIR", "/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--n-rigid-per-seed", type=int, default=120)
    ap.add_argument("--n-paired-per-seed", type=int, default=60)
    ap.add_argument("--n-art-per-seed", type=int, default=50)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-cal-rigid", type=int, default=120)
    ap.add_argument("--n-cal-art", type=int, default=60)
    ap.add_argument("--n-shift-test", type=int, default=180)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_seeds, args.n_rigid_per_seed, args.n_paired_per_seed, args.n_art_per_seed = 1, 6, 4, 4
        args.n_cal_rigid, args.n_cal_art, args.n_shift_test, args.workers = 12, 8, 12, 4

    t0 = time.time()
    work_dir = Path(args.work_dir)
    catalog = OpenWorldCatalog(work_dir / "assets" / "openworld_compiled")
    panda_dir = work_dir / "assets" / "franka_emika_panda"
    out_json = work_dir / "results" / ("openworld_clutter_closed_loop_smoke.json" if args.smoke else "openworld_clutter_closed_loop.json")
    out_jsonl = work_dir / "results" / ("openworld_closed_loop_episodes_smoke.jsonl" if args.smoke else "openworld_closed_loop_episodes.jsonl")

    # Step 0: Calibrate VoI threshold strictly on SEEN scenes (NEVER OOD!)
    print(f"=== Step 0: Seen-Split VoI Threshold Calibration (workers={args.workers}) ===", flush=True)
    rng_cal = np.random.default_rng(707)
    seen_rigid_scenes = [sample_openworld_scene(catalog, "seen", rng_cal, n_clutter_range=(2, 6), force_art_prob=0.0) for _ in range(args.n_cal_rigid)]
    seen_art_scenes = [sample_openworld_scene(catalog, "seen", rng_cal, n_clutter_range=(1, 3), force_art_prob=1.0) for _ in range(args.n_cal_art)]

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(work_dir), 0.50, 0.50)) as ex0:
        cal_r = list(ex0.map(_worker_calib_scene, [(sc, 1000 + i, False) for i, sc in enumerate(seen_rigid_scenes)]))
        cal_a = list(ex0.map(_worker_calib_scene, [(sc, 5000 + i, True) for i, sc in enumerate(seen_art_scenes)]))

    def _select_thresh(cal_rows: List[Dict[str, Any]]) -> Tuple[float, float, Dict[str, Any]]:
        vns = np.array([r["voi_net"] for r in cal_rows])
        up = np.array([r["u_prior"] for r in cal_rows])
        ua = np.array([r["u_probe"] for r in cal_rows])
        # Search quantile thresholds spanning selective probing [15%..85%] plus endpoints
        cands_t = sorted(set(np.quantile(vns, np.linspace(0.05, 0.95, 19)).tolist() + [-0.5, 0.0, 0.02, 0.05, 0.10]))
        best_t, best_u, best_pr = 0.0, -1e9, 0.5
        for th in cands_t:
            mask = vns >= th
            pr = float(mask.mean())
            u_sel = float(np.where(mask, ua, up).mean())
            if u_sel > best_u + 1e-6:
                best_u, best_t, best_pr = u_sel, float(th), pr
        return best_t, best_pr, {
            "n_seen": len(cal_rows),
            "voi_net_p10_p50_p90": [round(float(x), 4) for x in np.quantile(vns, [0.1, 0.5, 0.9])],
            "seen_u_prior": round(float(up.mean()), 4),
            "seen_u_always": round(float(ua.mean()), 4),
            "seen_u_voi": round(best_u, 4),
            "frozen_thresh": round(best_t, 5),
            "seen_probe_rate": round(best_pr, 4),
        }

    th_rigid, pr_rigid, cal_r_info = _select_thresh(cal_r)
    th_art, pr_art, cal_a_info = _select_thresh(cal_a)
    print(f"  [Seen Calib Rigid] {cal_r_info}", flush=True)
    print(f"  [Seen Calib Art  ] {cal_a_info}", flush=True)

    # Strictly rigid OOD pool for Suite A (Codex #4 fix: NEVER leak articulated into Suite A!)
    ood_rigid_pool = catalog.pools["ood_ycb"] + catalog.pools["ood_mesh"] + catalog.pools["ood_proc_rigid"]
    ood_real_donors = catalog.pools["ood_ycb"] + catalog.pools["ood_mesh"]
    ood_grasp_real = [r for r in ood_real_donors if r.get("graspable", False) and r["extents_xyz"][2] >= 0.032]

    pols_a = [
        "no_probe_open_loop", "prior_only_bicontact_10x", "random_probe_50", "random_probe_matched_r",
        "always_probe", "entangled_native_rgb_210k", "entangled_native_rgb_dr_210k",
        "entangled_corr_rgb_210k", "entangled_corr_rgb_dr_210k", "bicontact_1x_12fam", "bicontact_10x_ours",
    ]
    pols_c = [p if p != "random_probe_matched_r" else "random_probe_matched_a" for p in pols_a]
    pols_b = [
        "entangled_native_rgb_210k", "entangled_native_rgb_dr_210k",
        "entangled_corr_rgb_210k", "entangled_corr_rgb_dr_210k", "bicontact_10x_ours",
    ]

    all_ep_logs: List[Dict[str, Any]] = []
    results: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_seeds": args.n_seeds,
        "prog_thresh": PROG_THRESH,
        "probe_cost": PROBE_COST,
        "fail_cost": FAIL_COST,
        "seen_voi_calibration": {"rigid": cal_r_info, "articulated": cal_a_info},
        "suites": {},
    }

    def _agg_seeds(rows_by_seed: Dict[str, List[Dict[str, float]]]) -> Dict[str, Any]:
        out_a = {}
        for pol, sd_list in rows_by_seed.items():
            keys = list(sd_list[0].keys())
            out_a[pol] = {
                k: {"mean": round(float(np.mean([d[k] for d in sd_list])), 4), "std": round(float(np.std([d[k] for d in sd_list])), 4)}
                for k in keys
            }
        return out_a

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(work_dir), float(np.clip(pr_rigid, 0.05, 0.95)), float(np.clip(pr_art, 0.05, 0.95))),
    ) as ex:
        # --- Suite A: Strictly Rigid Cluttered Unseen YCB/GSO/LIBERO ---
        print(f"=== Suite A: Cluttered Unseen Rigid ({args.n_seeds} seeds x {args.n_rigid_per_seed}) ===", flush=True)
        tasks_a = []
        for s in range(args.n_seeds):
            rng_s = np.random.default_rng(1000 + s * 97)
            for i in range(args.n_rigid_per_seed):
                rec = ood_rigid_pool[int(rng_s.integers(0, len(ood_rigid_pool)))]
                sc = sample_openworld_scene(catalog, "ood_mesh_proc", rng_s, n_clutter_range=(2, 6), force_target_id=rec["asset_id"])
                assert not sc.is_articulated
                tasks_a.append(("A", s, i, sc, pols_a, th_rigid))
        res_a_flat = [row for chunk in ex.map(_worker_run_scene_policies, tasks_a) for row in chunk]
        all_ep_logs.extend(res_a_flat)
        by_pol_a: Dict[str, List[Dict[str, float]]] = {p: [] for p in pols_a}
        for s in range(args.n_seeds):
            for p in pols_a:
                sub = [r for r in res_a_flat if r["seed_idx"] == s and r["policy"] == p]
                by_pol_a[p].append({
                    "success": float(np.mean([r["success"] for r in sub])),
                    "safe_no_fail": float(np.mean([r["safe_no_fail"] for r in sub])),
                    "fail_any": float(np.mean([r["fail_any"] for r in sub])),
                    "fail_probe": float(np.mean([r["fail_probe"] for r in sub])),
                    "fail_exec": float(np.mean([r["fail_exec"] for r in sub])),
                    "fail_neighbor": float(np.mean([r["fail_modes"][0] for r in sub])),
                    "fail_tip_drop": float(np.mean([r["fail_modes"][1] for r in sub])),
                    "fail_crush": float(np.mean([r["fail_modes"][2] for r in sub])),
                    "fail_stall": float(np.mean([r["fail_modes"][3] for r in sub])),
                    "probe_rate": float(np.mean([r["probed"] for r in sub])),
                    "utility": float(np.mean([r["utility"] for r in sub])),
                })
        results["suites"]["cluttered_unseen_rigid"] = _agg_seeds(by_pol_a)
        for p in ("no_probe_open_loop", "prior_only_bicontact_10x", "random_probe_matched_r", "always_probe", "bicontact_1x_12fam", "bicontact_10x_ours"):
            m = results["suites"]["cluttered_unseen_rigid"][p]
            print(f"  [Suite A {p:26s}] succ={m['success']['mean']:.3f} fail={m['fail_any']['mean']:.3f} prb={m['probe_rate']['mean']:.3f} util={m['utility']['mean']:+.3f}", flush=True)

        # --- Suite B1: Strictly Paired Real-Donor Texture Swap ---
        print(f"=== Suite B1: Paired Real-Donor Texture Swap ({args.n_seeds} seeds x {args.n_paired_per_seed}) ===", flush=True)
        tasks_b1 = []
        for s in range(args.n_seeds):
            rng_s = np.random.default_rng(3000 + s * 97)
            for i in range(args.n_paired_per_seed):
                rec = ood_rigid_pool[int(rng_s.integers(0, len(ood_rigid_pool)))]
                sc = sample_openworld_scene(catalog, "ood_mesh_proc", rng_s, n_clutter_range=(2, 5), force_target_id=rec["asset_id"])
                donor = ood_real_donors[int(rng_s.integers(0, len(ood_real_donors)))]
                while donor["asset_id"] == rec["asset_id"] and len(ood_real_donors) > 1:
                    donor = ood_real_donors[int(rng_s.integers(0, len(ood_real_donors)))]
                vis_ts = sc.vis_rgb24.copy()
                vis_ts[:18] = np.asarray(donor["native_rgb_18d"], dtype=np.float32)
                vis_fs = vis_ts.copy()
                vis_fs[18:24] = rng_s.uniform(0.05, 0.95, size=(6,)).astype(np.float32)
                tasks_b1.append((s, i, sc, vis_ts, vis_fs, donor["asset_id"], pols_b, th_rigid))
        res_b1_flat = [row for chunk in ex.map(_worker_run_suite_b1, tasks_b1) for row in chunk]
        all_ep_logs.extend(res_b1_flat)
        by_pol_b1: Dict[str, List[Dict[str, float]]] = {p: [] for p in pols_b}
        for s in range(args.n_seeds):
            for p in pols_b:
                og = {(r["pair_id"]): r for r in res_b1_flat if r["seed_idx"] == s and r["policy"] == p and r["variant"] == "orig"}
                ts = {(r["pair_id"]): r for r in res_b1_flat if r["seed_idx"] == s and r["policy"] == p and r["variant"] == "target_swap"}
                fs = {(r["pair_id"]): r for r in res_b1_flat if r["seed_idx"] == s and r["policy"] == p and r["variant"] == "full_swap"}
                pids = sorted(og.keys())
                by_pol_b1[p].append({
                    "success_orig": float(np.mean([og[k]["success"] for k in pids])),
                    "success_target_swap": float(np.mean([ts[k]["success"] for k in pids])),
                    "success_full_swap": float(np.mean([fs[k]["success"] for k in pids])),
                    "target_swap_probe_flip": float(np.mean([og[k]["probed"] != ts[k]["probed"] for k in pids])),
                    "target_swap_action_flip": float(np.mean([og[k]["chosen_idx"] != ts[k]["chosen_idx"] for k in pids])),
                    "full_swap_probe_flip": float(np.mean([og[k]["probed"] != fs[k]["probed"] for k in pids])),
                    "full_swap_action_flip": float(np.mean([og[k]["chosen_idx"] != fs[k]["chosen_idx"] for k in pids])),
                    "full_swap_effort_drift": float(np.mean([abs(og[k]["chosen_effort"] - fs[k]["chosen_effort"]) for k in pids])),
                    "full_swap_voi_drift": float(np.mean([abs(og[k]["voi_net"] - fs[k]["voi_net"]) for k in pids])),
                })
        results["suites"]["paired_texture_swap"] = _agg_seeds(by_pol_b1)
        for p in pols_b:
            m = results["suites"]["paired_texture_swap"][p]
            print(f"  [Suite B1 {p:28s}] succ={m['success_full_swap']['mean']:.3f} actFlip={m['full_swap_action_flip']['mean']:.3f} prbFlip={m['full_swap_probe_flip']['mean']:.3f} effDrift={m['full_swap_effort_drift']['mean']:.4f}", flush=True)

        # --- Suite B2: Strictly Paired Fixed-Texture Physics Swap (50% Mass-Only + 50% Compound) ---
        print(f"=== Suite B2: Paired Fixed-Texture Physics Swap ({args.n_seeds} seeds x {args.n_paired_per_seed//2} pairs) ===", flush=True)
        tasks_b2 = []
        for s in range(args.n_seeds):
            rng_s = np.random.default_rng(4500 + s * 97)
            for i in range(args.n_paired_per_seed // 2):
                rec = ood_grasp_real[int(rng_s.integers(0, len(ood_grasp_real)))]
                mass_only = (i % 2 == 0)
                if mass_only:
                    c_val = float(rng_s.uniform(18.0, 24.0))
                    sc_l = sample_openworld_scene(catalog, "ood_ycb", rng_s, n_clutter_range=(1, 4), force_target_id=rec["asset_id"], override_phi={"mass": float(rng_s.uniform(0.16, 0.28)), "crush_limit": c_val})
                    sc_h = copy.deepcopy(sc_l)
                    sc_h.mass = float(rng_s.uniform(0.95, 1.32))
                else:
                    sc_l = sample_openworld_scene(catalog, "ood_ycb", rng_s, n_clutter_range=(1, 4), force_target_id=rec["asset_id"], override_phi={"mass": float(rng_s.uniform(0.16, 0.28)), "crush_limit": float(rng_s.uniform(8.0, 10.6))})
                    sc_h = copy.deepcopy(sc_l)
                    sc_h.mass = float(rng_s.uniform(0.95, 1.32))
                    sc_h.crush_limit = float(rng_s.uniform(20.0, 26.0))
                tasks_b2.append((s, i, sc_l, sc_h, "mass_only" if mass_only else "compound", pols_b, th_rigid))
        res_b2_flat = [row for chunk in ex.map(_worker_run_suite_b2, tasks_b2) for row in chunk]
        all_ep_logs.extend(res_b2_flat)
        by_pol_b2: Dict[str, List[Dict[str, float]]] = {p: [] for p in pols_b}
        for s in range(args.n_seeds):
            for p in pols_b:
                lt = {r["pair_id"]: r for r in res_b2_flat if r["seed_idx"] == s and r["policy"] == p and r["twin"] == "light"}
                hv = {r["pair_id"]: r for r in res_b2_flat if r["seed_idx"] == s and r["policy"] == p and r["twin"] == "heavy"}
                pids = sorted(lt.keys())
                all_r = [lt[k] for k in pids] + [hv[k] for k in pids]
                by_pol_b2[p].append({
                    "success_all": float(np.mean([r["success"] for r in all_r])),
                    "fail_all": float(np.mean([r["fail_any"] for r in all_r])),
                    "crush_all": float(np.mean([r["fail_modes"][2] for r in all_r])),
                    "both_twins_success": float(np.mean([lt[k]["success"] > 0.5 and hv[k]["success"] > 0.5 for k in pids])),
                    "effort_adapts_heavy_gt_light": float(np.mean([hv[k]["chosen_effort"] > lt[k]["chosen_effort"] for k in pids])),
                    "utility": float(np.mean([r["utility"] for r in all_r])),
                })
        results["suites"]["paired_physics_swap"] = _agg_seeds(by_pol_b2)
        for p in pols_b:
            m = results["suites"]["paired_physics_swap"][p]
            print(f"  [Suite B2 {p:28s}] succ={m['success_all']['mean']:.3f} both={m['both_twins_success']['mean']:.3f} effAdapt={m['effort_adapts_heavy_gt_light']['mean']:.3f} util={m['utility']['mean']:+.3f}", flush=True)

        # --- Suite C: Unseen Articulated Mechanisms in Clutter ---
        print(f"=== Suite C: Unseen Articulated in Clutter ({args.n_seeds} seeds x {args.n_art_per_seed}) ===", flush=True)
        tasks_c = []
        art_pool = catalog.pools["ood_proc_art"]
        for s in range(args.n_seeds):
            rng_s = np.random.default_rng(6000 + s * 97)
            for i in range(args.n_art_per_seed):
                rec = art_pool[int(rng_s.integers(0, len(art_pool)))]
                sc = sample_openworld_scene(catalog, "ood_mesh_proc", rng_s, n_clutter_range=(1, 3), force_target_id=rec["asset_id"])
                tasks_c.append(("C", s, i, sc, pols_c, th_art))
        res_c_flat = [row for chunk in ex.map(_worker_run_scene_policies, tasks_c) for row in chunk]
        all_ep_logs.extend(res_c_flat)
        by_pol_c: Dict[str, List[Dict[str, float]]] = {p: [] for p in pols_c}
        for s in range(args.n_seeds):
            for p in pols_c:
                sub = [r for r in res_c_flat if r["seed_idx"] == s and r["policy"] == p]
                unlat = [r for r in sub if r["has_latch"] == 0]
                lat = [r for r in sub if r["has_latch"] == 1]
                by_pol_c[p].append({
                    "success": float(np.mean([r["success"] for r in sub])),
                    "openable_success": float(np.mean([r["success"] for r in unlat])) if unlat else 0.0,
                    "latch_safe_stop": float(np.mean([r["safe_no_fail"] for r in lat])) if lat else 0.0,
                    "fail_any": float(np.mean([r["fail_any"] for r in sub])),
                    "probe_rate": float(np.mean([r["probed"] for r in sub])),
                    "utility": float(np.mean([r["utility"] for r in sub])),
                })
        results["suites"]["cluttered_unseen_articulated"] = _agg_seeds(by_pol_c)
        for p in ("no_probe_open_loop", "prior_only_bicontact_10x", "always_probe", "bicontact_1x_12fam", "bicontact_10x_ours"):
            m = results["suites"]["cluttered_unseen_articulated"][p]
            print(f"  [Suite C {p:26s}] succ={m['success']['mean']:.3f} open={m['openable_success']['mean']:.3f} latchSafe={m['latch_safe_stop']['mean']:.3f} util={m['utility']['mean']:+.3f}", flush=True)

        # --- Suite D: 16-Anchor Open-World MuJoCo Domain-Shift Adaptation ---
        print("=== Suite D: 16-Anchor Open-World Domain-Shift Adaptation ===", flush=True)
        results["suites"]["domain_shift_16anchor_openworld"] = _run_suite_d_domain_shift(
            work_dir, catalog, ex, n_test=args.n_shift_test, n_draws=(2 if args.smoke else 5)
        )

    # Render 6 studio hero cluttered gallery PNGs!
    if not args.smoke:
        gal_paths = render_hero_clutter_gallery(catalog, panda_dir, work_dir / "results" / "hero_gallery")
        results["hero_gallery_paths"] = gal_paths
        print(f"Rendered {len(gal_paths)} studio hero gallery images!", flush=True)

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in all_ep_logs:
            fh.write(json.dumps(r) + "\n")

    results["wall_sec"] = round(time.time() - t0, 1)
    results["n_logged_episodes"] = len(all_ep_logs)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== CLOSED-LOOP + DOMAIN-SHIFT COMPLETE ({results['wall_sec']}s, {len(all_ep_logs)} eps) -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
