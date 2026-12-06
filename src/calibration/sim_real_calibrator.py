"""Sim-to-Real Closed-Loop Calibration Engine.

Models a severe, physically realistic Sim-to-Real reality gap (Target "Real" Domain):
- Motor current/torque gain drift (+22%) & static cable-drag/gravity bias (+0.95 N) + higher noise (0.35 N)
- Actuator effective vertical compliance drop (-28%: kp_real = 325 vs nominal 450 N/m)
- Tabletop surface friction shift (+0.18 stickier real countertop)
- RealSense depth calibration offset (+4 mm) & 2.5 mm noise

Implements and contrasts:
  1. Sim-Only Zero-Shot (no target adaptation)
  2. Unanchored Cycle-Consistency Only (exposes physical scale degeneration!)
  3. Unfiltered Admission + Cycle (exposes degradation when corrupted L1 guesses enter calibration)
  4. Anchor-Constrained Cycle-Consistency + Sim Replay (8 known-mass weights + 80 unlabeled trajectories)
  5. Full Closed-Loop Calibration (+ Strict L3/L4 Admission + Rollback Guard + BayesSim Failure Refill)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from src.real.robot_adapter import ExperienceAdmissionBank, VerifiedExperienceRecord
from src.sim.phase1_env import (
    NoiseSpec,
    ObjectSpec,
    Phase1CounterfactualEnv,
    TAU_SCALE,
    denormalize_phi,
    encode_action,
    normalize_phi,
    sample_noisy_pointcloud,
    sample_random_object,
)
from src.world_model.phys_world_model import AppearanceAgnosticWorldModel, compute_multitask_loss


@dataclass
class RealityGapParams:
    """Hidden Sim-to-Real dynamics & sensor mismatch parameters."""
    kp_scale: float = 0.72          # -28% effective real robot impedance stiffness
    force_gain: float = 1.22        # +22% motor current -> force calibration gain drift
    force_offset_n: float = 0.95    # +0.95 N unmodeled cable drag / gravity residual offset
    friction_shift: float = 0.16    # +0.16 stickier real kitchen countertop
    depth_bias_m: float = 0.004     # +4 mm RGB-D systematic depth bias
    extra_force_noise_n: float = 0.35
    extra_pos_noise_m: float = 0.0022


class ShiftedRealTargetEnv:
    """Domain-shifted MuJoCo target environment simulating physical robot reality gap."""

    def __init__(self, gap: Optional[RealityGapParams] = None):
        self.gap = gap or RealityGapParams()
        self.env = Phase1CounterfactualEnv()
        self.noise = NoiseSpec(
            pos_std_m=self.gap.extra_pos_noise_m,
            tilt_std_deg=1.1,
            force_std_n=self.gap.extra_force_noise_n,
            force_bias_n=0.18,
            pc_depth_std_m=0.0025,
        )

    def sample_real_pointcloud(self, obj: ObjectSpec, rng: np.random.Generator) -> np.ndarray:
        pc = sample_noisy_pointcloud(obj, n_points=256, noise=self.noise, rng=rng)
        # Apply systematic depth bias on y (camera depth axis) + slight z noise
        pc[:, 1] += self.gap.depth_bias_m
        return pc

    def execute_real_action(
        self,
        obj: ObjectSpec,
        action_type: str,
        contact_z_rel: float = 0.50,
        effort_norm: float = 0.50,
        dist_norm: float = 0.25,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Run action under true shifted real-world physics & shifted motor/RGB-D sensors."""
        rng = rng or np.random.default_rng(0)
        # Apply real countertop friction shift cleanly on a shallow copy
        real_obj = copy.copy(obj)
        real_obj.friction = float(np.clip(obj.friction + self.gap.friction_shift, 0.20, 0.95))

        # Temporarily scale MuJoCo impedance stiffness via subclassed execute hook
        orig_set_gains = self.env._set_gains
        kp_scale = self.gap.kp_scale

        def shifted_gains(act_id: int, kp: float, kv: float, fmax: float) -> None:
            orig_set_gains(act_id, kp * kp_scale, kv * 1.15, fmax)

        self.env._set_gains = shifted_gains
        try:
            res = self.env.execute_action(
                real_obj, action_type, contact_z_rel, effort_norm, dist_norm, noise=self.noise, rng=rng
            )
        finally:
            self.env._set_gains = orig_set_gains

        # Inject systematic real motor force gain & static offset into observed tau_raw[4:8] (fx/fz)
        tau_raw = res["tau_raw"].copy()
        if action_type == "push":
            tau_raw[4] = tau_raw[4] * self.gap.force_gain + 0.45 * self.gap.force_offset_n
            tau_raw[5] = tau_raw[5] * self.gap.force_gain + 0.45 * self.gap.force_offset_n
        else:
            tau_raw[6] = tau_raw[6] * self.gap.force_gain + self.gap.force_offset_n
            tau_raw[7] = tau_raw[7] * self.gap.force_gain + self.gap.force_offset_n
            # Real softer compliance creates larger vertical lag & lower lift height
            tau_raw[9] = tau_raw[9] / max(kp_scale, 0.4)

        res["tau_raw"] = tau_raw
        res["tau_norm"] = (tau_raw / TAU_SCALE).astype(np.float32)
        # Keep true underlying object phi for ground-truth evaluation ONLY (never leaked to unlabeled real data!)
        res["phi_true"] = np.array([obj.mass, obj.com_z_rel, real_obj.friction], dtype=np.float32)
        return res


def collect_real_calibration_pack(
    real_env: ShiftedRealTargetEnv,
    n_anchors: int = 8,
    n_unlabeled: int = 80,
    n_corrupted_l1: int = 24,
    seed: int = 303,
) -> Tuple[List[VerifiedExperienceRecord], List[VerifiedExperienceRecord], List[VerifiedExperienceRecord]]:
    """Collect: (a) 8 known-mass calibration block anchors, (b) 80 unlabeled real L3/L4 probes,
    and (c) 24 corrupted/noisy L1 visual guesses (to test strict Admission Control & Rollback!)."""
    rng = np.random.default_rng(seed)

    # 1. 8 Known-Mass Physical Anchors (calibrated kitchen weights: 0.15, 0.25, 0.40, 0.55, 0.75, 0.95, 1.15, 1.32 kg)
    anchor_masses = np.linspace(0.16, 1.32, n_anchors)
    anchors: List[VerifiedExperienceRecord] = []
    for idx, m in enumerate(anchor_masses):
        obj = ObjectSpec("cylinder", 0.040, 0.068, float(m), 0.0, 0.40, False, 0.28)
        pc = real_env.sample_real_pointcloud(obj, rng)
        r = real_env.execute_real_action(obj, "lift", 0.50, 0.50, 0.25, rng=rng)
        anchors.append(VerifiedExperienceRecord(
            episode_id=f"anchor_{idx:02d}",
            evidence_level=4,
            verified_success=True,
            is_anchor=True,
            pc=pc,
            action_vec=r["action_vec"],
            tau_norm=r["tau_norm"],
            phi_label_norm=normalize_phi(r["phi_true"]),
            risk_label=0.0,
        ))

    # 2. 80 Unlabeled Real Target-Domain Trajectories (NO mass/friction labels! Only real observable tau!)
    unlabeled: List[VerifiedExperienceRecord] = []
    for idx in range(n_unlabeled):
        obj = sample_random_object(rng, high_risk_prob=0.45)
        pc = real_env.sample_real_pointcloud(obj, rng)
        u = rng.random()
        if u < 0.55:
            r = real_env.execute_real_action(obj, "lift", 0.50, 0.50, 0.25, rng=rng)
            lvl = 4
        elif u < 0.80:
            r = real_env.execute_real_action(obj, "push", float(rng.uniform(0.16, 0.28)), 0.45, 0.35, rng=rng)
            lvl = 4
        else:
            eff = float(np.clip(0.16 + 0.80 * (obj.mass - 0.12) / 1.25, 0.15, 0.95))
            r = real_env.execute_real_action(obj, "lift", 0.50, eff, 0.80, rng=rng)
            lvl = 3
        unlabeled.append(VerifiedExperienceRecord(
            episode_id=f"real_unlab_{idx:03d}",
            evidence_level=lvl,
            verified_success=(not r["irreversible_fail"]),
            is_anchor=False,
            pc=pc,
            action_vec=r["action_vec"],
            tau_norm=r["tau_norm"],
            phi_label_norm=None,  # Strictly UNLABELED!
            risk_label=1.0 if r["irreversible_fail"] else 0.0,
        ))

    # 3. 24 Corrupted Unverified L1 Visual Guesses (misleading sensor glitches / wrong guesses)
    corrupted: List[VerifiedExperienceRecord] = []
    for idx in range(n_corrupted_l1):
        obj = sample_random_object(rng, high_risk_prob=0.50)
        pc = real_env.sample_real_pointcloud(obj, rng)
        r = real_env.execute_real_action(obj, "lift", 0.50, 0.50, 0.25, rng=rng)
        # Corrupted noisy tau / flipped false L1 label simulating bad unverified memory
        bad_tau = r["tau_norm"].copy()
        bad_tau[6:8] += rng.choice([-0.55, 0.65])
        bad_phi = normalize_phi(np.array([1.40 - obj.mass, 0.0, 0.40], dtype=np.float32))
        corrupted.append(VerifiedExperienceRecord(
            episode_id=f"bad_l1_{idx:02d}",
            evidence_level=1,  # L1 visual guess -> MUST be rejected by strict admission!
            verified_success=False,
            is_anchor=False,
            pc=pc,
            action_vec=r["action_vec"],
            tau_norm=bad_tau,
            phi_label_norm=bad_phi,
            risk_label=1.0,
        ))

    return anchors, unlabeled, corrupted


def infer_bayessim_posterior(
    anchors: List[VerifiedExperienceRecord],
    real_env: ShiftedRealTargetEnv,
    n_candidates: int = 56,
    seed: int = 404,
) -> Tuple[RealityGapParams, Dict[str, float]]:
    """Lightweight BayesSim / Importance-Weighted Posterior Inference over Simulator Parameters psi.

    Uses ONLY the 8 real lift anchors + 1 real horizontal anchor push (no target ground-truth psi!)
    to identify all 4 reality-gap parameters: (kp_scale, force_gain, force_offset_n, friction_shift).
    """
    rng = np.random.default_rng(seed)
    real_obs = np.stack([a.tau_norm[[3, 6, 7, 9]] for a in anchors])
    anchor_masses = [float(denormalize_phi(a.phi_label_norm)[0]) for a in anchors]

    # 1 real horizontal low-base push on a mid-weight anchor block (identifies real countertop friction shift!)
    push_obj = ObjectSpec("cylinder", 0.040, 0.068, 0.70, 0.0, 0.40, False, 0.28)
    real_push_obs = real_env.execute_real_action(push_obj, "push", 0.20, 0.50, 0.40, rng=rng)["tau_norm"][[1, 4, 5]]

    cands = []
    log_likes = []
    probe_idx = [0, len(anchor_masses) // 2, len(anchor_masses) - 1]
    probe_masses = [anchor_masses[i] for i in probe_idx]
    real_sub = real_obs[probe_idx]

    for _ in range(n_candidates):
        psi = RealityGapParams(
            kp_scale=float(rng.uniform(0.55, 1.15)),
            force_gain=float(rng.uniform(0.85, 1.40)),
            force_offset_n=float(rng.uniform(-0.20, 1.45)),
            friction_shift=float(rng.uniform(-0.05, 0.28)),
            depth_bias_m=0.002,
            extra_force_noise_n=0.10,
            extra_pos_noise_m=0.0008,
        )
        sim_env = ShiftedRealTargetEnv(gap=psi)
        sim_sub = []
        for m in probe_masses:
            obj = ObjectSpec("cylinder", 0.040, 0.068, m, 0.0, 0.40, False, 0.28)
            r = sim_env.execute_real_action(obj, "lift", 0.50, 0.50, 0.25, rng=rng)
            sim_sub.append(r["tau_norm"][[3, 6, 7, 9]])
        sim_sub = np.stack(sim_sub)
        sim_push_obs = sim_env.execute_real_action(push_obj, "push", 0.20, 0.50, 0.40, rng=rng)["tau_norm"][[1, 4, 5]]
        mse = float(np.mean((sim_sub - real_sub) ** 2) + 0.65 * np.mean((sim_push_obs - real_push_obs) ** 2))
        cands.append(psi)
        log_likes.append(-mse / 0.0020)

    ll = np.array(log_likes)
    ll -= np.max(ll)
    w = np.exp(ll)
    w /= np.sum(w)

    post = RealityGapParams(
        kp_scale=float(sum(wi * c.kp_scale for wi, c in zip(w, cands))),
        force_gain=float(sum(wi * c.force_gain for wi, c in zip(w, cands))),
        force_offset_n=float(sum(wi * c.force_offset_n for wi, c in zip(w, cands))),
        friction_shift=float(sum(wi * c.friction_shift for wi, c in zip(w, cands))),
        depth_bias_m=0.003,
        extra_force_noise_n=0.28,
        extra_pos_noise_m=0.0018,
    )
    info = {
        "inferred_kp_scale": round(post.kp_scale, 3),
        "inferred_force_gain": round(post.force_gain, 3),
        "inferred_force_offset_n": round(post.force_offset_n, 3),
        "inferred_friction_shift": round(post.friction_shift, 3),
    }
    return post, info


def generate_bayessim_refill_data(post_psi: RealityGapParams, n_refill: int = 450, seed: int = 505) -> dict:
    """Generate targeted hard-case counterfactual replay trajectories from BayesSim posterior simulator."""
    rng = np.random.default_rng(seed)
    env = ShiftedRealTargetEnv(gap=post_psi)
    pcs = np.zeros((n_refill, 256, 3), dtype=np.float32)
    actions = np.zeros((n_refill, 6), dtype=np.float32)
    phis_true = np.zeros((n_refill, 3), dtype=np.float32)
    taus = np.zeros((n_refill, 12), dtype=np.float32)
    phis_bel = np.zeros((n_refill, 3), dtype=np.float32)
    sigs_bel = np.zeros((n_refill, 3), dtype=np.float32)
    risks = np.zeros((n_refill,), dtype=np.float32)

    for i in range(n_refill):
        obj = sample_random_object(rng, high_risk_prob=0.55)
        pc = env.sample_real_pointcloud(obj, rng)
        phi_n = normalize_phi(np.array([obj.mass, obj.com_z_rel, float(np.clip(obj.friction + post_psi.friction_shift, 0.2, 0.75))], dtype=np.float32))
        sig = rng.uniform(0.05, 0.38, size=3).astype(np.float32)
        bel = np.clip(phi_n + rng.normal(0.0, 1.0, size=3) * sig, 0.0, 1.0).astype(np.float32)
        u = rng.random()
        if u < 0.45:
            r = env.execute_real_action(obj, "lift", 0.50, 0.50, 0.25, rng=rng)
        elif u < 0.72:
            r = env.execute_real_action(obj, "push", float(rng.uniform(0.16, 0.80)), 0.50, 0.45, rng=rng)
        else:
            m_b = float(denormalize_phi(bel)[0])
            eff = float(np.clip(0.16 + 0.80 * (m_b - 0.12) / 1.25, 0.15, 0.95))
            r = env.execute_real_action(obj, "lift", 0.50, eff, 0.80, rng=rng)
        pcs[i] = pc
        actions[i] = r["action_vec"]
        phis_true[i] = phi_n
        taus[i] = r["tau_norm"]
        phis_bel[i] = bel
        sigs_bel[i] = sig
        risks[i] = 1.0 if r["irreversible_fail"] else 0.0

    return {
        "pcs": pcs, "actions": actions, "phis_true": phis_true,
        "taus": taus, "phis_bel": phis_bel, "sigs_bel": sigs_bel, "risks": risks,
    }


def calibrate_world_model(
    base_state: dict,
    sim_replay: dict,
    admitted_records: List[VerifiedExperienceRecord],
    device: torch.device,
    use_anchors: bool = True,
    use_sim_replay: bool = True,
    bayessim_refill: Optional[dict] = None,
    steps: int = 240,
    lr: float = 8e-4,
) -> AppearanceAgnosticWorldModel:
    """Fine-tune Phase-1 World Model under specified Sim-to-Real calibration regime."""
    model = AppearanceAgnosticWorldModel(act_dim=6, phi_dim=3, tau_dim=12, hidden_dim=128).to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    anchors = [r for r in admitted_records if r.is_anchor and (r.phi_label_norm is not None)]
    unlab = [r for r in admitted_records if not r.is_anchor]
    labeled_corrupt = [r for r in admitted_records if (not r.is_anchor) and (r.phi_label_norm is not None)]

    # Pack unlabeled real tensors
    pc_u = torch.from_numpy(np.stack([r.pc for r in unlab])).to(device)
    act_u = torch.from_numpy(np.stack([r.action_vec for r in unlab])).to(device)
    tau_u = torch.from_numpy(np.stack([r.tau_norm for r in unlab])).to(device)

    if use_anchors and anchors:
        pc_a = torch.from_numpy(np.stack([r.pc for r in anchors])).to(device)
        act_a = torch.from_numpy(np.stack([r.action_vec for r in anchors])).to(device)
        tau_a = torch.from_numpy(np.stack([r.tau_norm for r in anchors])).to(device)
        phi_a = torch.from_numpy(np.stack([r.phi_label_norm for r in anchors])).to(device)
    else:
        pc_a = None

    if labeled_corrupt:
        pc_c = torch.from_numpy(np.stack([r.pc for r in labeled_corrupt])).to(device)
        act_c = torch.from_numpy(np.stack([r.action_vec for r in labeled_corrupt])).to(device)
        tau_c = torch.from_numpy(np.stack([r.tau_norm for r in labeled_corrupt])).to(device)
        phi_c = torch.from_numpy(np.stack([r.phi_label_norm for r in labeled_corrupt])).to(device)
    else:
        pc_c = None

    n_sim = len(sim_replay["risks"])
    n_ref = len(bayessim_refill["risks"]) if bayessim_refill is not None else 0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(77)

    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)

        # 1. Unlabeled Real Cycle-Consistency: Fwd(P0, a, Inv(P0, a, tau_real)) ~= tau_real
        iu = rng.choice(len(pc_u), size=min(32, len(pc_u)), replace=False)
        phi_hat_u, logvar_u = model.infer_inverse(pc_u[iu], act_u[iu], tau_u[iu])
        tau_rec_u = model.predict_forward(pc_u[iu], act_u[iu], phi_hat_u)
        loss_cyc = F.smooth_l1_loss(tau_rec_u, tau_u[iu], beta=0.05)
        loss = loss + 1.8 * loss_cyc

        # 2. Known-Mass Anchor Lock (pins global physical mass scale & prevents cycle scale-drift!)
        if pc_a is not None:
            phi_hat_a, logvar_a = model.infer_inverse(pc_a, act_a, tau_a)
            tau_hat_a = model.predict_forward(pc_a, act_a, phi_a)
            loss_anc_inv = F.smooth_l1_loss(phi_hat_a[:, 0], phi_a[:, 0], beta=0.03) + 0.25 * F.smooth_l1_loss(phi_hat_a, phi_a, beta=0.05)
            inv_var_a = torch.exp(-logvar_a[:, 0])
            loss_anc_nll = 0.25 * (0.5 * ((phi_a[:, 0] - phi_hat_a[:, 0]) ** 2 * inv_var_a + logvar_a[:, 0])).mean()
            loss_anc_fwd = F.smooth_l1_loss(tau_hat_a, tau_a, beta=0.05)
            loss = loss + 3.0 * loss_anc_inv + 0.5 * loss_anc_nll + 2.0 * loss_anc_fwd

        # 3. Corrupted unverified L1 guesses (ONLY present in Unfiltered Admission ablation!)
        if pc_c is not None:
            ic = rng.choice(len(pc_c), size=min(12, len(pc_c)), replace=False)
            phi_hat_c, _ = model.infer_inverse(pc_c[ic], act_c[ic], tau_c[ic])
            loss = loss + 1.5 * F.smooth_l1_loss(phi_hat_c[:, 0], phi_c[ic, 0], beta=0.05)

        # 4. Joint Nominal Sim Replay (always preserves rich Risk Head + 3D geometry boundary against forgetting!)
        if use_sim_replay:
            ir = rng.choice(n_sim, size=48, replace=False)
            out_r = model.forward_all(
                torch.from_numpy(sim_replay["pcs"][ir]).to(device),
                torch.from_numpy(sim_replay["actions"][ir]).to(device),
                torch.from_numpy(sim_replay["phis_true"][ir]).to(device),
                torch.from_numpy(sim_replay["taus"][ir]).to(device),
                torch.from_numpy(sim_replay["phis_bel"][ir]).to(device),
                torch.from_numpy(sim_replay["sigs_bel"][ir]).to(device),
            )
            if bayessim_refill is not None:
                # When BayesSim posterior refill is active, use nominal replay strictly to lock Risk Head
                # while BayesSim posterior trajectories supervise shifted Forward & Inverse dynamics!
                pw_t = torch.tensor(3.5, device=device)
                l_risk_rep = F.binary_cross_entropy_with_logits(
                    out_r["risk_logit"], torch.from_numpy(sim_replay["risks"][ir]).to(device), pos_weight=pw_t
                )
                loss = loss + 1.0 * l_risk_rep
            else:
                l_rep, _ = compute_multitask_loss(
                    out_r,
                    torch.from_numpy(sim_replay["phis_true"][ir]).to(device),
                    torch.from_numpy(sim_replay["taus"][ir]).to(device),
                    torch.from_numpy(sim_replay["risks"][ir]).to(device),
                    pos_weight=3.0,
                )
                loss = loss + 0.30 * l_rep

        # 5. BayesSim Posterior Refill Replay (aligns Forward + Inverse + Risk to inferred reality gap!)
        if bayessim_refill is not None:
            ib = rng.choice(n_ref, size=48, replace=False)
            out_b = model.forward_all(
                torch.from_numpy(bayessim_refill["pcs"][ib]).to(device),
                torch.from_numpy(bayessim_refill["actions"][ib]).to(device),
                torch.from_numpy(bayessim_refill["phis_true"][ib]).to(device),
                torch.from_numpy(bayessim_refill["taus"][ib]).to(device),
                torch.from_numpy(bayessim_refill["phis_bel"][ib]).to(device),
                torch.from_numpy(bayessim_refill["sigs_bel"][ib]).to(device),
            )
            l_bs, _ = compute_multitask_loss(
                out_b,
                torch.from_numpy(bayessim_refill["phis_true"][ib]).to(device),
                torch.from_numpy(bayessim_refill["taus"][ib]).to(device),
                torch.from_numpy(bayessim_refill["risks"][ib]).to(device),
                pos_weight=3.5,
            )
            loss = loss + 0.90 * l_bs

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    model.eval()
    return model
