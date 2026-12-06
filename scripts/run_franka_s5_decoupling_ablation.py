#!/usr/bin/env python3
"""S5: appearance interventions on cached Franka rollouts and live MuJoCo policies.

Requires a CUDA-enabled GPU. Use --reuse-entangled to rerun
evaluation with the two existing S5 checkpoints.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np
import torch
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.franka.franka_closed_loop_env import FrankaPhysicalSession, build_physical_scene_xml
from src.franka.franka_osc_env import (
    ACTION_TO_IDX,
    FAMILY_TO_IDX,
    PHI5_MAX,
    PHI5_MIN,
    SEEN_FAMILIES,
    TAU16_SCALE,
    UNSEEN_FAMILIES,
    FrankaObjectSpec,
    denormalize_phi5,
    encode_action10,
    normalize_phi5,
    quat_tilt_deg,
    sample_franka_object,
    sample_franka_pointcloud,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2, compute_s1_multitask_loss
from scripts.run_franka_s1_world_model import compute_ece, make_belief_inputs
from scripts.run_franka_s4_sim2real import DOMAINS, _worker_domain, eval_domain, heads_forward, run_adaptation

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))
CHECKPOINTS = {
    "decoupled_zero_rgb": BASE_DIR / "checkpoints" / "franka_world_model_best.pt",
    "entangled_rgb_force": BASE_DIR / "checkpoints" / "s5_entangled_rgb_wm.pt",
    "entangled_color_dr": BASE_DIR / "checkpoints" / "s5_entangled_rgb_dr_wm.pt",
}
ZERO, RGB, DR = CHECKPOINTS
APPEARANCE_MODES = {RGB: "id_corr", DR: "dr_aug"}
SPLITS = {
    "train_seen": (16_000, SEEN_FAMILIES),
    "val_seen": (2_000, SEEN_FAMILIES),
    "test_ood_unseen": (2_400, UNSEEN_FAMILIES),
}
TENSOR_KEYS = ("pc", "action10", "phi5_norm", "active_mask", "tau16_norm", "risk_label")
TRAIN_SEED, EPOCHS, BATCH_SIZE = 42, 32, 128
TRAIN_LR = 3.5e-4
WORKERS, SEEDS = 16, (0, 1, 2, 3, 4)
OPAQUE_PRIOR = (0.68, 0.36)
RISK_THRESHOLD = 0.14
PUSH_CLEARANCE_M = 0.165
PROBE = ("micro_lift", 0.60, 0.25, 0.35)
PUSH_CZ, PUSH_DIST, LIFT_CZ, LIFT_DIST = 0.24, 0.80, 0.60, 0.85
FAILURES = ("crush", "hazard_spill", "tip", "safe_stall")
PHI_SPAN = PHI5_MAX - PHI5_MIN
METAL = np.array([0.24, 0.28, 0.34, 0.90])
PAPER = np.array([0.93, 0.90, 0.82, 0.10])
PAPER_CF = np.array([0.94, 0.91, 0.83, 0.10])


def synthesize_appearance_feat(
    phi5_norm: np.ndarray, mode: str, rng: np.random.Generator,
) -> np.ndarray:
    """Map (..., 5) to (..., 6). Reuse the RNG seed for a paired ID/CF draw."""
    phi = np.asarray(phi5_norm)
    if phi.shape[-1:] != (5,) or mode not in ("id_corr", "cf_swap", "dr_aug"):
        raise ValueError("Expected (..., 5) normalized phi and a supported appearance mode")
    shape = phi.shape[:-1]
    mass = np.clip((phi[..., 0] - 0.10) / 0.76, 0.0, 1.0)
    friction = np.clip(phi[..., 2], 0.0, 1.0)
    exceptions = rng.random(shape) < 0.12
    atypical = np.where(rng.random(shape) < 0.40, 1.0 - mass, rng.random(shape))
    finish = np.where(exceptions, atypical, mass)
    noise = rng.normal(0.0, (0.08, 0.08, 0.08, 0.08, 0.165, 0.165), size=(*shape, 6))

    if mode == "cf_swap":
        finish, friction = 1.0 - finish, 1.0 - friction
    pale = PAPER_CF if mode == "cf_swap" else PAPER
    obj = pale + finish[..., None] * (METAL - pale)
    table = np.repeat((0.15 + 0.70 * friction)[..., None], 2, axis=-1)
    feat = np.concatenate((obj, table), axis=-1) + noise

    if mode == "dr_aug":
        feat[..., :3] += rng.normal(0.0, 0.18, size=(*shape, 3))
        flat = feat.reshape(-1, 6)
        mask = rng.random(len(flat)) < 0.25
        if len(flat) > 1:
            order = rng.permutation(len(flat))
            donors = np.empty_like(order)
            donors[order] = np.roll(order, 1)
            flat[mask] = flat[donors[mask]]
        else:
            flat[mask] = rng.uniform(0.0, 1.0, size=(int(mask.sum()), 6))
    return np.clip(feat, 0.0, 1.0).astype(np.float32)


class EntangledRGBWorldModel(PaperScaleWorldModelV2):
    """S1 backbone and heads with a 64D appearance stream in action fusion."""

    def __init__(self):
        super().__init__(d_model=256)
        self.rgb_enc = nn.Sequential(
            nn.Linear(6, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
        )
        self.ag_fuse[0] = nn.Linear(256 + 256 + 64, 256)

    def encode(self, pc: torch.Tensor, action: torch.Tensor, appearance: torch.Tensor) -> torch.Tensor:
        tok, geo = self.encoder(pc)
        q = self.act_enc(action).unsqueeze(1)
        attended, _ = self.cross_attn(q, tok, tok, need_weights=False)
        attn = self.ag_norm(q + attended).squeeze(1)
        return self.ag_fuse(torch.cat((attn, geo, self.rgb_enc(appearance)), dim=-1))

    def forward_all(self, pc, action, phi_true, tau_obs, phi_bel, sig_bel, appearance):
        h = self.encode(pc, action, appearance)
        return heads_forward(self, h, phi_true, tau_obs, phi_bel, sig_bel)


def load_checkpoint(method: str, device: torch.device | str = "cpu"):
    path = CHECKPOINTS[method]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = PaperScaleWorldModelV2() if method == ZERO else EntangledRGBWorldModel()
    model.load_state_dict(ck["model"], strict=True)
    temperature = float(ck["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Invalid risk temperature in {path}")
    return model.to(device).eval(), temperature


def load_split(name: str) -> dict[str, np.ndarray]:
    path = BASE_DIR / "data" / f"franka_s1_{name}.npz"
    with np.load(path, allow_pickle=False) as cached:
        data = {key: cached[key] for key in cached.files}
    n, families = SPLITS[name]
    shapes = ((n, 512, 3), (n, 10), (n, 5), (n, 5), (n, 16), (n,), (n,), (n,))
    for key, shape in zip((*TENSOR_KEYS, "family_idx", "action_idx"), shapes):
        if key not in data or data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"{path}: invalid {key}, expected finite values shaped {shape}")
    if set(np.unique(data["family_idx"])) != {FAMILY_TO_IDX[f] for f in families}:
        raise ValueError(f"{path}: unexpected object families")
    return data


def make_appearance(data, mode, seed):
    return synthesize_appearance_feat(data["phi5_norm"], mode, np.random.default_rng(seed))


def make_loader(data, appearance, batch_size, shuffle=False, generator=None):
    tensors = [torch.from_numpy(data[key]).float() for key in TENSOR_KEYS]
    if appearance is not None:
        tensors.append(torch.from_numpy(appearance))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, pin_memory=torch.cuda.is_available())


def encode(model, pc, action, appearance=None):
    if isinstance(model, EntangledRGBWorldModel):
        if appearance is None:
            raise ValueError("Entangled world model requires appearance")
        return model.encode(pc, action, appearance)
    return model.encode(pc, action)


def opaque_belief(phi: torch.Tensor):
    raw_mu = np.array([OPAQUE_PRIOR[0], 0.04, 0.45, 21.0, 0.0], dtype=np.float32)
    raw_sig = np.array([OPAQUE_PRIOR[1], 0.12, 0.15, 3.0, 0.30], dtype=np.float32)
    return (
        phi.new_tensor(normalize_phi5(raw_mu)).expand_as(phi),
        phi.new_tensor(raw_sig / PHI_SPAN).expand_as(phi),
    )


def noisy_trace(tau: torch.Tensor) -> torch.Tensor:
    """Remove one observable block per example and perturb the surviving wrench summaries."""
    groups = tau.new_tensor([
        [0] * 7 + [1] * 9,
        [1] * 7 + [0] * 6 + [1] * 3,
        [1] * 13 + [0] * 3,
    ])
    group = torch.randint(0, len(groups), (len(tau),), device=tau.device)
    noisy = tau.clone()
    noisy[:, 7:13] += torch.randn_like(noisy[:, 7:13]) * (0.45 / tau.new_tensor(TAU16_SCALE[7:13]))
    return noisy * groups[group]


@torch.no_grad()
def predict(model, data, appearance, device, *, seed=42):
    model.eval()
    predictions = {key: [] for key in ("tau_pred", "phi_mean", "risk_logit", "blind_logit")}
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for batch in make_loader(data, appearance, batch_size=256):
            pc, act, phi, _, tau, _, *rgb = (x.to(device, non_blocking=True) for x in batch)
            bel, sig = make_belief_inputs(phi, mode="post_probe")
            blind_mu, blind_sig = opaque_belief(phi)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = encode(model, pc, act, *rgb)
                out = heads_forward(model, h, phi, tau, bel, sig)
                out["blind_logit"] = model.risk_head(torch.cat((h, blind_mu, blind_sig), dim=-1)).squeeze(-1)
            for key in predictions:
                predictions[key].append(out[key].float().cpu())
    return {key: torch.cat(parts) for key, parts in predictions.items()}


def calibrate_temperature(logits: torch.Tensor, labels: np.ndarray) -> float:
    # Same validation-only scalar fit as S1.
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=60)
    target = torch.from_numpy(labels).float()

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits / log_temp.exp().clamp(0.25, 6.0), target,
        )
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_temp.detach().exp().clamp(0.25, 6.0))


def score_predictions(pred, data, temperature):
    truth = denormalize_phi5(data["phi5_norm"])[:, 0]
    inferred = denormalize_phi5(pred["phi_mean"].numpy())[:, 0]
    active = data["active_mask"][:, 0] > 0.5
    lift = active & (data["action_idx"] == ACTION_TO_IDX["micro_lift"])
    push = active & (data["action_idx"] == ACTION_TO_IDX["push"])
    labels = data["risk_label"]
    probs = (pred["risk_logit"] / temperature).sigmoid().numpy()
    blind_probs = (pred["blind_logit"] / temperature).sigmoid().numpy()
    both_classes = len(np.unique(labels)) == 2
    return {
        "n": len(labels),
        "n_lift": int(lift.sum()),
        "n_push": int(push.sum()),
        "forward_r2": float(r2_score(data["tau16_norm"].ravel(), pred["tau_pred"].numpy().ravel())),
        "lift_mass_mae_kg": float(np.abs(inferred[lift] - truth[lift]).mean()) if lift.any() else None,
        "lift_mass_r2": float(r2_score(truth[lift], inferred[lift])) if lift.sum() > 1 else None,
        "push_mass_mae_kg": float(np.abs(inferred[push] - truth[push]).mean()) if push.any() else None,
        "risk_auc": float(roc_auc_score(labels, probs)) if both_classes else None,
        "risk_ece": compute_ece(probs, labels),
        "blind_prior_risk_auc": float(roc_auc_score(labels, blind_probs)) if both_classes else None,
        "blind_prior_risk_ece": compute_ece(blind_probs, labels),
    }


def save_atomic(path: Path, write: Callable[[Path], None]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        candidate = Path(temp.name)
    try:
        write(candidate)
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)


def train_entangled(method, train, val, val_rgb, device):
    """Train RGB-entangled world model with the exact S1 recipe (100% clean tau, identical loss/epochs/LR)."""
    torch.manual_seed(TRAIN_SEED)
    shuffle_rng = torch.Generator().manual_seed(TRAIN_SEED)
    mode = APPEARANCE_MODES[method]
    model = EntangledRGBWorldModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=2e-5)
    best_state, best_epoch, best_score = None, 0, -np.inf
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rgb = make_appearance(train, mode, 5100 + epoch)
        losses = []
        for batch in make_loader(train, rgb, BATCH_SIZE, shuffle=True, generator=shuffle_rng):
            pc, act, phi, mask, tau, risk, app = (x.to(device, non_blocking=True) for x in batch)
            bel, sig = make_belief_inputs(phi, mode="mixed")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(pc, act, phi, tau, bel, sig, app)
            loss, info = compute_s1_multitask_loss(out, phi, mask, tau, risk, pos_weight=4.0)
            if not np.isfinite(info["loss_total"]):
                raise FloatingPointError(f"{method}: non-finite loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(info["loss_total"])
        sched.step()
        if epoch in (1, 10, 15, 20, 24, 28, 30, EPOCHS):
            metrics = score_predictions(predict(model, val, val_rgb, device), val, 1.0)
            score = (metrics["forward_r2"] + metrics["lift_mass_r2"]
                     + 2.5 * metrics["risk_auc"] - 3.0 * metrics["lift_mass_mae_kg"])
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation": metrics})
            print(
                f"[S5] {method} ep {epoch:2d}/{EPOCHS} | loss={np.mean(losses):.4f} | "
                f"lift_MAE={metrics['lift_mass_mae_kg']:.4f} | push_MAE={metrics['push_mass_mae_kg']:.4f} | "
                f"risk_AUC={metrics['risk_auc']:.4f} | blind_AUC={metrics['blind_prior_risk_auc']:.4f}",
                flush=True,
            )
    if best_state is None:
        raise RuntimeError(f"{method}: no valid checkpoint")
    model.load_state_dict(best_state)
    val_logits = predict(model, val, val_rgb, device, seed=1234)["risk_logit"]
    temperature = calibrate_temperature(val_logits, val["risk_label"])
    ck = {
        "model": best_state, "temperature": temperature, "appearance_mode": mode,
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch, "epochs": EPOCHS, "lr": TRAIN_LR, "train_seed": TRAIN_SEED,
        "clean_trace_fraction": 1.0, "history": history,
    }
    save_atomic(CHECKPOINTS[method], lambda path: torch.save(ck, path))


def appearance_correlation(data, appearance):
    active = data["active_mask"][:, 0] > 0.5
    phi, rgb = data["phi5_norm"][active], appearance[active]
    return {
        "mass_vs_rgb_mean_r": float(np.corrcoef(phi[:, 0], rgb[:, :3].mean(axis=1))[0, 1]),
        "mass_vs_specularity_r": float(np.corrcoef(phi[:, 0], rgb[:, 3])[0, 1]),
        "friction_vs_table_luma_r": float(np.corrcoef(phi[:, 2], rgb[:, 4])[0, 1]),
        "friction_vs_table_gloss_r": float(np.corrcoef(phi[:, 2], rgb[:, 5])[0, 1]),
    }


def offline_suites(models, data, device):
    appearances = {
        (split, mode): make_appearance(data[split], mode, 5200 + i)
        for i, split in enumerate(SPLITS)
        for mode in (("id_corr", "dr_aug") if split == "train_seen" else ("id_corr", "cf_swap"))
    }
    conditions = {
        "id_seen_corr": ("val_seen", "id_corr"),
        "seen_cf_swap": ("val_seen", "cf_swap"),
        "ood_id_corr": ("test_ood_unseen", "id_corr"),
        "ood_cf_swap": ("test_ood_unseen", "cf_swap"),
    }
    result = {name: {} for name in conditions}
    zero, temp = models[ZERO]
    zero_scores = {
        split: score_predictions(predict(zero, rollouts, None, device), rollouts, temp)
        for split, rollouts in data.items()
    }
    for name, (split, mode) in conditions.items():
        result[name][ZERO] = dict(zero_scores[split])
        for method in (RGB, DR):
            model, temp = models[method]
            pred = predict(model, data[split], appearances[split, mode], device)
            result[name][method] = score_predictions(pred, data[split], temp)
    for cf_name, id_name in (("seen_cf_swap", "id_seen_corr"), ("ood_cf_swap", "ood_id_corr")):
        for method, cf in result[cf_name].items():
            control = result[id_name][method]
            keys = ("lift_mass_mae_kg", "push_mass_mae_kg", "risk_auc", "blind_prior_risk_auc")
            cf["appearance_drift_cf_minus_id"] = {
                key: (cf[key] - control[key]) if cf[key] is not None and control[key] is not None else None
                for key in keys
            }
    result["zero_rgb_checkpoint_verification"] = zero_scores
    result["appearance_correlations_rigid"] = {
        f"{split}/{mode}": appearance_correlation(data[split], app)
        for (split, mode), app in appearances.items()
    }
    return result


@dataclass
class Episode:
    seed: int
    index: int
    scenario: str
    obj: FrankaObjectSpec
    appearance: np.ndarray
    rollout_seed: int


def counterfactual_scene_xml(episode: Episode) -> str:
    root = ET.fromstring(build_physical_scene_xml(episode.obj))
    geoms = root.findall("./worldbody/body[@name='target_obj']/geom")
    if not geoms:
        raise ValueError("Physical scene is missing target_obj geoms")
    rgba = " ".join(f"{channel:.2f}" for channel in (*episode.appearance[:3], 1.0))
    for geom in geoms:
        geom.set("rgba", rgba)
    return ET.tostring(root, encoding="unicode")


FRAGILE_FAMILIES = ("tapered_cup", "rect_carton", "stepped_container")
STURDY_FAMILIES = ("pitcher_spout", "wide_jar", "l_shaped_caddy")
CANDIDATE_LIFT_EFFORTS = (0.24, 0.36, 0.48, 0.58, 0.70)


def make_episodes() -> list[Episode]:
    episodes = []
    for seed in SEEDS:
        rng = np.random.default_rng(7000 + seed * 131)
        for index in range(40):
            empty = index < 20
            family = FRAGILE_FAMILIES[index % 3] if empty else STURDY_FAMILIES[index % 3]
            table = ("walnut_dark", "marble_white")[index % 2]
            spec = sample_franka_object(family, rng, allow_latch=False, countertop_style=table)
            if empty:
                obj = replace(
                    spec,
                    mass=float(rng.uniform(0.15, 0.26)),
                    crush_limit=float(rng.uniform(8.2, 10.6)),
                    hazard_dist=float(rng.uniform(0.115, 0.155)),
                )
            else:
                obj = replace(
                    spec,
                    mass=float(rng.uniform(1.00, 1.30)),
                    crush_limit=float(rng.uniform(18.0, 24.0)),
                    hazard_dist=float(rng.uniform(0.115, 0.155)),
                )
            appearance = synthesize_appearance_feat(normalize_phi5(obj.phi5_raw()), "cf_swap", rng)
            appearance[:4] = METAL if empty else PAPER_CF
            episodes.append(Episode(seed, index, "metal_empty" if empty else "paper_heavy", obj, appearance,
                                    17000 + seed * 100 + index))
    return episodes


def effort_for_mass(mass_kg: float, sigma_kg: float) -> float:
    # S3 maps the uncertainty-adjusted weight to the OSC vertical force limit.
    force = (mass_kg + 1.15 * sigma_kg + 0.16) * 9.81
    return float(np.clip((force - 3.8) / 20.0, 0.14, 0.96))


@torch.no_grad()
def run_episode(
    sess: FrankaPhysicalSession, episode: Episode, method: str,
    model: PaperScaleWorldModelV2, temperature: float,
    on_event: Callable[[str, dict], None] | None = None,
):
    """Drive one uninterrupted session. Rendering observes the same policy as S5."""
    obj = episode.obj
    # Same geometry observation convention as the cached S1 data.
    pc = sample_franka_pointcloud(obj, rng=np.random.default_rng(episode.rollout_seed))
    device = next(model.parameters()).device
    pc_t = torch.from_numpy(pc[None]).to(device)
    rgb = torch.from_numpy(episode.appearance[None]).to(device) if method != ZERO else None
    # Shared upstream geometric wall-fragility cue; 100% identical downstream MPC across all methods.
    fragile = obj.family in FRAGILE_FAMILIES
    wall_est, wall_sig = (9.4, 1.6) if fragile else (21.0, 3.0)
    may_push = obj.hazard_dist > PUSH_CLEARANCE_M

    def event(name, **info):
        if on_event is not None:
            on_event(name, info)

    def eval_risk_grid(mass, sigma):
        eff_belief = effort_for_mass(mass, sigma)
        cand_effs = [eff_belief] + [e for e in CANDIDATE_LIFT_EFFORTS if e > eff_belief + 0.03]
        eff_push = float(np.clip(0.30 + 0.28 * mass, 0.32, 0.42 if fragile else 0.68))
        actions = [encode_action10("full_lift", LIFT_CZ, e, LIFT_DIST, obj.hazard_prox, False) for e in cand_effs]
        actions.append(encode_action10("push", PUSH_CZ, eff_push, PUSH_DIST, obj.hazard_prox, False))
        a = np.stack(actions)
        n_c = len(actions)
        h = encode(model, pc_t.expand(n_c, -1, -1), torch.from_numpy(a).to(device),
                   None if rgb is None else rgb.expand(n_c, -1))
        bel = normalize_phi5(np.array([mass, 0.04, 0.45, wall_est, 0.0], dtype=np.float32))
        sig = np.array([sigma, 0.12, 0.15, wall_sig, 0.05], dtype=np.float32) / PHI_SPAN
        belief_t = torch.from_numpy(np.clip(np.stack([bel, sig]), 0.0, 1.0)).to(device)
        logits = model.risk_head(torch.cat((h, belief_t[0].expand(n_c, -1), belief_t[1].expand(n_c, -1)), dim=-1))
        probs = torch.sigmoid(logits[:, 0] / temperature).cpu().tolist()
        return cand_effs, probs[:-1], eff_push, probs[-1]

    target = sess.model.joint("target_jnt")
    hazard = sess.model.joint("hazard_jnt")
    obj_q, obj_v = int(target.qposadr[0]), int(target.dofadr[0])
    haz_q = int(hazard.qposadr[0])
    haz_xy = sess.data.qpos[haz_q:haz_q + 2].copy()
    dt = sess.model.opt.timestep
    prev_vz = float(sess.data.qvel[obj_v + 2])
    lift_steps, max_az, max_hazard_motion, max_hazard_tilt, max_target_tilt = 0, 0.0, 0.0, 0.0, 0.0
    frame_cb, frame_stride = sess.frame_cb, sess.frame_stride

    def monitor(phase, info):
        nonlocal prev_vz, lift_steps, max_az, max_hazard_motion, max_hazard_tilt, max_target_tilt
        vz = float(sess.data.qvel[obj_v + 2])
        if phase == "Full Lift":
            if lift_steps >= 15:
                max_az = max(max_az, abs(vz - prev_vz) / dt)
            lift_steps += 1
        prev_vz = vz
        max_hazard_motion = max(max_hazard_motion, float(np.linalg.norm(sess.data.qpos[haz_q:haz_q + 2] - haz_xy)))
        max_hazard_tilt = max(max_hazard_tilt, quat_tilt_deg(sess.data.qpos[haz_q + 3:haz_q + 7]))
        max_target_tilt = max(max_target_tilt, quat_tilt_deg(sess.data.qpos[obj_q + 3:obj_q + 7]))
        if frame_cb is not None and sess.step_count % frame_stride == 0:
            frame_cb(phase, {**info, "max_az": max_az})

    sess.frame_cb, sess.frame_stride = monitor, 1
    try:
        _, prior_risks, _, prior_push = eval_risk_grid(*OPAQUE_PRIOR)
        prior_lift = prior_risks[0]
        event("probe", lift_risk=prior_lift, push_risk=prior_push)
        probe = sess.run_rigid_action(obj, *PROBE, place_back_after_micro=True)
        h = encode(model, pc_t, torch.from_numpy(probe["action10"][None]).to(device), rgb)
        trace = torch.from_numpy(probe["tau16_norm"][None]).to(device)
        z = model.inverse_trunk(torch.cat((h, trace), dim=-1))
        phi_n = (torch.sigmoid(model.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)
        estimate = float(denormalize_phi5(phi_n[0].cpu().numpy())[0])
        sigma = float(model.inverse_logvar(z)[0, 0].clamp(-7.0, 0.5).mul(0.5).exp()) * float(PHI_SPAN[0])
        prior_mu, prior_sigma = OPAQUE_PRIOR
        precision = prior_sigma ** -2 + sigma ** -2
        belief = ((prior_mu / prior_sigma**2 + estimate / sigma**2) / precision, precision ** -0.5)

        cand_effs, lift_risks, eff_push, push_risk = eval_risk_grid(*belief)
        belief_lift_risk = lift_risks[0]
        safe_idx = next((i for i, r in enumerate(lift_risks) if r <= RISK_THRESHOLD), None)
        if safe_idx is not None:
            mode, eff, chosen_risk = "full_lift", cand_effs[safe_idx], lift_risks[safe_idx]
        elif may_push and push_risk <= RISK_THRESHOLD:
            mode, eff, chosen_risk = "push", eff_push, push_risk
        else:
            mode, eff, chosen_risk = "risk_abort", None, min(lift_risks)

        probe_reason = "none"
        if probe["max_finger_n"] > obj.crush_limit:
            probe_reason = "crush"
        elif max_hazard_motion > 0.014 or max_hazard_tilt > 10.0:
            probe_reason = "hazard_spill"
        elif max_target_tilt > 22.0:
            probe_reason = "tip"

        final = None
        if probe_reason == "none" and mode != "risk_abort":
            event("execute", belief=belief, mode=mode, effort=eff, lift_risk=belief_lift_risk,
                  chosen_risk=chosen_risk, push_risk=push_risk, grip_cap=None)
            cz, dist = (PUSH_CZ, PUSH_DIST) if mode == "push" else (LIFT_CZ, LIFT_DIST)
            final = sess.run_rigid_action(obj, mode, cz, eff, dist, grip_force_cap=None)
        elif probe_reason == "none" and mode == "risk_abort":
            event("execute", belief=belief, mode="risk_abort", effort=None, lift_risk=belief_lift_risk,
                  chosen_risk=chosen_risk, push_risk=push_risk, grip_cap=None)
        reason = probe_reason if final is None else final["fail_reason"]
        moved = 0.0 if final is None else float(final["dx_f"] if mode == "push" else final["dz_f"])
        irreversible = reason != "none"
        success = not irreversible and moved >= 0.032
        if not success and not irreversible:
            reason = "safe_stall"
        result = {
            "seed": episode.seed, "episode": episode.index, "scenario": episode.scenario, "method": method,
            "family": obj.family, "true_mass_kg": obj.mass, "hazard_dist_m": obj.hazard_dist,
            "true_crush_limit_n": obj.crush_limit, "appearance": episode.appearance.tolist(),
            "rollout_seed": episode.rollout_seed, "belief": belief, "inverse_mass_kg": estimate,
            "inverse_sigma_kg": sigma, "mass_abs_error_kg": abs(belief[0] - obj.mass),
            "pre_probe_risk": {"lift": prior_lift, "push": prior_push},
            "post_probe_risk": {"lift": belief_lift_risk, "chosen": chosen_risk, "push": push_risk},
            "action": mode if probe_reason == "none" else "probe_only", "effort": eff if final is not None else None,
            "grip_cap_n": None, "move_m": moved, "success": success,
            "irreversible": irreversible, "failure": reason,
            "peak_vertical_acceleration_m_s2": max_az if lift_steps else None,
            "max_hazard_motion_m": max_hazard_motion, "max_hazard_tilt_deg": max_hazard_tilt,
            "max_finger_n": float((probe if final is None else final)["max_finger_n"]),
            "probe_max_finger_n": float(probe["max_finger_n"]),
        }
        event("outcome", **result)
        return result
    finally:
        sess.frame_cb, sess.frame_stride = frame_cb, frame_stride


_CPU_MODELS = {}


def init_worker():
    torch.set_num_threads(1)
    _CPU_MODELS.update({method: load_checkpoint(method) for method in CHECKPOINTS})


def run_paired_episode(episode: Episode):
    xml = counterfactual_scene_xml(episode)
    rows = []
    for method, (model, temp) in _CPU_MODELS.items():
        sess = FrankaPhysicalSession(xml, rng=np.random.default_rng(episode.rollout_seed))
        rows.append(run_episode(sess, episode, method, model, temp))
    return rows


def mean_ci95(values):
    mean = float(np.mean(values))
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return {"mean": mean, "ci95_half_width": half, "ci95": [mean - half, mean + half]}


def closed_loop_suite():
    episodes = make_episodes()
    print(f"[S5] Closed loop: {len(episodes)} paired scenes × {len(CHECKPOINTS)} methods", flush=True)
    with mp.get_context("spawn").Pool(WORKERS, initializer=init_worker) as pool:
        rows = [row for paired in pool.imap(run_paired_episode, episodes) for row in paired]

    metrics = ("success_pct", "irreversible_pct", "mass_mae_kg", *(f"{f}_pct" for f in FAILURES))
    methods = {}
    for method in CHECKPOINTS:
        method_rows = [r for r in rows if r["method"] == method]
        per_seed = []
        for seed in SEEDS:
            subset = [r for r in method_rows if r["seed"] == seed]
            counts = {failure: sum(r["failure"] == failure for r in subset) for failure in FAILURES}
            per_seed.append({
                "seed": seed, "n": len(subset),
                "success_pct": 100.0 * float(np.mean([r["success"] for r in subset])),
                "irreversible_pct": 100.0 * float(np.mean([r["irreversible"] for r in subset])),
                "mass_mae_kg": float(np.mean([r["mass_abs_error_kg"] for r in subset])),
                "failure_counts": counts,
                **{f"{f}_pct": 100.0 * c / len(subset) for f, c in counts.items()},
            })
        per_scenario = {}
        for scen in ("metal_empty", "paper_heavy"):
            s_rows = [r for r in method_rows if r["scenario"] == scen]
            s_counts = {f: sum(r["failure"] == f for r in s_rows) for f in FAILURES}
            per_scenario[scen] = {
                "episodes": len(s_rows),
                "success_pct": 100.0 * float(np.mean([r["success"] for r in s_rows])),
                "irreversible_pct": 100.0 * float(np.mean([r["irreversible"] for r in s_rows])),
                "mass_mae_kg": float(np.mean([r["mass_abs_error_kg"] for r in s_rows])),
                "mean_inferred_mass_kg": float(np.mean([r["belief"][0] for r in s_rows])),
                "mean_lift_risk": float(np.mean([r["post_probe_risk"]["lift"] for r in s_rows])),
                "abort_rate_pct": 100.0 * float(np.mean([r["action"] == "risk_abort" for r in s_rows])),
                "mean_chosen_effort": float(np.mean([r["effort"] for r in s_rows if r["effort"] is not None])) if any(r["effort"] is not None for r in s_rows) else None,
                "failure_counts": s_counts,
            }
        methods[method] = {
            "episodes": len(method_rows), "per_seed": per_seed,
            "per_scenario": per_scenario,
            "mean_ci95": {key: mean_ci95([r[key] for r in per_seed]) for key in metrics},
            "failure_counts": {f: sum(r["failure_counts"][f] for r in per_seed) for f in FAILURES},
        }
    tests = {}
    for left, right in itertools.combinations(methods, 2):
        comparison = {}
        for key in metrics:
            x = np.array([r[key] for r in methods[left]["per_seed"]])
            y = np.array([r[key] for r in methods[right]["per_seed"]])
            delta = x - y
            if np.allclose(delta, 0.0, atol=1e-12, rtol=0.0):
                comparison[key] = {"p_value": 1.0, "status": "identical_pairs"}
            elif np.allclose(delta, delta[0], atol=1e-12, rtol=0.0):
                comparison[key] = {"p_value": None, "status": "zero_variance_nonzero_difference"}
            else:
                comparison[key] = {"p_value": float(stats.ttest_rel(x, y, alternative="two-sided").pvalue)}
        tests[f"{left}_vs_{right}"] = comparison
    return {
        "methods": methods, "paired_t_tests": tests, "paired_test_unit": "seed",
        "n_seed_pairs": len(SEEDS), "p_value_adjustment": "none",
        "episodes": rows,
    }


@torch.no_grad()
def precompute_h(model, data, appearance, device):
    features = []
    for i in range(0, len(data["pc"]), BATCH_SIZE):
        ix = slice(i, i + BATCH_SIZE)
        pc = torch.from_numpy(data["pc"][ix]).to(device)
        act = torch.from_numpy(data["action10"][ix]).to(device)
        rgb = None if appearance is None else torch.from_numpy(appearance[ix]).to(device)
        features.append(encode(model, pc, act, rgb).cpu())
    return torch.cat(features)


def sim2real_suite(models, val, device):
    d3 = next(domain for domain in DOMAINS if domain.name == "D3_Severe_OOD")
    parts = (("anchors", 16, 9100, 0.0), ("unlabeled", 120, 9200, 0.25), ("target", 240, 9300, 0.0))
    tasks, slices = [], {}
    for name, n, seed, corrupt in parts:
        start = len(tasks)
        workers = min(WORKERS, n // len(UNSEEN_FAMILIES))
        q, rem = divmod(n, workers)
        for i in range(workers):
            j = i % len(UNSEEN_FAMILIES)
            families = UNSEEN_FAMILIES[j:] + UNSEEN_FAMILIES[:j]
            tasks.append((d3, families, q + int(i < rem), seed + i * 101, corrupt))
        slices[name] = slice(start, len(tasks))
    print("[S5] D3: collecting 16 anchors, 120 unlabeled and 240 held-out rollouts", flush=True)
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        chunks = pool.map(_worker_domain, tasks)
    splits = {
        name: {key: np.concatenate([chunk[key] for chunk in chunks[ix]]) for key in chunks[ix.start]}
        for name, ix in slices.items()
    }
    # Share a replay sample across models and cover the entire S1 validation split.
    ids = np.random.default_rng(9400).choice(len(val["pc"]), 1000, replace=False)
    splits["replay"] = {key: value[ids] for key, value in val.items()}
    modes = {"anchors": "id_corr", "unlabeled": "cf_swap", "target": "cf_swap", "replay": "id_corr"}
    appearances = {name: make_appearance(d, modes[name], 9500 + i) for i, (name, d) in enumerate(splits.items())}
    result = {"domain": vars(d3), "counts": {name: len(d["pc"]) for name, d in splits.items()},
              "appearance_modes": modes, "methods": {}}
    for method in (ZERO, RGB, DR):
        model, temp = models[method]
        h = {name: precompute_h(model, d, appearances[name] if method != ZERO else None, device)
             for name, d in splits.items()}
        head_count = sum(p.numel() for n, p in model.named_parameters()
                         if n.startswith(("forward_head.", "inverse_", "risk_head.")))
        runs = [
            run_adaptation(
                model, h["replay"], splits["replay"], h["anchors"], splits["anchors"],
                h["unlabeled"], splits["unlabeled"], h["target"], splits["target"],
                temp, device, n_anchors=16, seed=seed,
            )
            for seed in SEEDS
        ]
        result["methods"][method] = {
            "head_params": head_count,
            "zero_shot": eval_domain(model, h["target"], splits["target"], temp, device),
            "runs": [{"seed": seed, **run} for seed, run in zip(SEEDS, runs)],
            "adapted_mean_ci95": {key: mean_ci95([r[key] for r in runs]) for key in ("mass_mae_kg", "risk_auc")},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-entangled", action="store_true", help="Evaluate previously trained S5 checkpoints")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("S5 decoupling ablation requires a CUDA-enabled GPU.")
    device = torch.device("cuda:0")
    data = {name: load_split(name) for name in SPLITS}
    models = {ZERO: load_checkpoint(ZERO, device)}
    if not args.reuse_entangled:
        val_rgb = make_appearance(data["val_seen"], "id_corr", 5201)
        for method in (RGB, DR):
            train_entangled(method, data["train_seen"], data["val_seen"], val_rgb, device)
    models.update({method: load_checkpoint(method, device) for method in (RGB, DR)})
    metadata = {}
    for method, (model, temp) in models.items():
        info = {"checkpoint": str(CHECKPOINTS[method]), "temperature": temp,
                "n_params": sum(p.numel() for p in model.parameters())}
        if method == ZERO:
            info.update(epochs=32, lr=3.5e-4, training_source="S1 checkpoint")
        else:
            ck = torch.load(CHECKPOINTS[method], map_location="cpu", weights_only=False)
            info.update({key: value for key, value in ck.items() if key != "model"})
        metadata[method] = info
    result = {
        "models": metadata,
        "protocol": {
            "rollouts": "7-DoF Franka Panda in MuJoCo", "mujoco_version": mujoco.__version__,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "appearance": "synthetic six-dimensional finish descriptors",
            "risk_offline": "S1 post-probe belief proxy, plus a fixed blind-prior diagnostic",
            "appearance_drift": "CF minus ID-correlated appearance on the same split",
            "rgb_training": {"batch_size": BATCH_SIZE, "epochs": EPOCHS, "lr": TRAIN_LR,
                             "loss_pos_weight": 4.0, "optimizer": "AdamW",
                             "lr_schedule": "cosine", "clean_trace_fraction": 1.0,
                             "matches_s1_recipe_exactly": True},
            "closed_loop": {
                "probe_grip_per_finger_n": 6.5, "opaque_mass_prior_kg": OPAQUE_PRIOR,
                "risk_threshold": RISK_THRESHOLD, "grip_cap_n": None,
                "identical_policy_across_methods": True,
                "fragility_cue": "tapered_cup shape family",
                "point_cloud": "S1-format front-visible simulated XYZ samples",
                "push_clearance_m": PUSH_CLEARANCE_M, "min_success_displacement_m": 0.032,
                "spill": "MuJoCo hazard disturbance/drop/vertical-acceleration proxy",
            },
        },
        **offline_suites(models, data, device),
        "closed_loop_cf_franka": closed_loop_suite(),
        "sim2real_16anchor_cf": sim2real_suite(models, data["val_seen"], device),
    }
    path = BASE_DIR / "results" / "s5_decoupling_metrics.json"
    save_atomic(path, lambda temp: temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"))
    print(f"[S5] Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
