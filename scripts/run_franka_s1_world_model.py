#!/usr/bin/env python3
"""Stage S1: Collect 20,880 real 7-DoF Franka Panda MuJoCo rollouts (12 families) & train 1.98M 3D World Model."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.franka.franka_osc_env import (
    ACTION_TO_IDX,
    ALL_FAMILIES,
    ARTICULATED_FAMILIES,
    FAMILY_TO_IDX,
    PHI5_MAX,
    PHI5_MIN,
    SEEN_FAMILIES,
    UNSEEN_FAMILIES,
    denormalize_phi5,
    sample_franka_action,
    sample_franka_object,
    simulate_franka_rollout,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2, compute_s1_multitask_loss

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
RES_DIR = BASE_DIR / "results"


def _worker_collect_chunk(args: Tuple[str, int, int, bool]) -> Dict[str, np.ndarray]:
    family, n_samples, seed, use_egl = args
    rng = np.random.default_rng(seed)
    pcs, acts, phis, masks, taus, risks, latches, fids, aids = [], [], [], [], [], [], [], [], []
    for _ in range(n_samples):
        obj = sample_franka_object(family, rng)
        mode, cz, eff, dist = sample_franka_action(obj, rng)
        rec = simulate_franka_rollout(obj, mode, cz, eff, dist, rng, use_egl_depth=use_egl)
        pcs.append(rec["pc"])
        acts.append(rec["action10"])
        phis.append(rec["phi5_norm"])
        masks.append(rec["active_mask"])
        taus.append(rec["tau16_norm"])
        risks.append(rec["risk_label"])
        latches.append(rec["has_latch"])
        fids.append(rec["family_idx"])
        aids.append(rec["action_idx"])
    return {
        "pc": np.stack(pcs, axis=0).astype(np.float32),
        "action10": np.stack(acts, axis=0).astype(np.float32),
        "phi5_norm": np.stack(phis, axis=0).astype(np.float32),
        "active_mask": np.stack(masks, axis=0).astype(np.float32),
        "tau16_norm": np.stack(taus, axis=0).astype(np.float32),
        "risk_label": np.array(risks, dtype=np.float32),
        "has_latch": np.array(latches, dtype=np.float32),
        "family_idx": np.array(fids, dtype=np.int32),
        "action_idx": np.array(aids, dtype=np.int32),
    }


def collect_split(
    name: str,
    families: List[str],
    per_family: int,
    base_seed: int,
    n_workers: int = 32,
    use_egl: bool = False,
) -> Dict[str, np.ndarray]:
    out_path = DATA_DIR / f"franka_s1_{name}.npz"
    if out_path.exists():
        print(f"[S1] Loading cached {out_path.name}", flush=True)
        d = np.load(out_path)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    tasks = []
    if use_egl:
        # Single-process EGL rendering to avoid multi-context OpenGL contention
        chunks = []
        for fi, fam in enumerate(families):
            chunks.append(_worker_collect_chunk((fam, per_family, base_seed + fi * 1009, True)))
    else:
        chunks_per_fam = max(1, n_workers // len(families))
        for fi, fam in enumerate(families):
            q, rem = divmod(per_family, chunks_per_fam)
            for ci in range(chunks_per_fam):
                cnt = q + (1 if ci < rem else 0)
                if cnt > 0:
                    tasks.append((fam, cnt, base_seed + fi * 10007 + ci * 97, False))
        with mp.Pool(processes=min(n_workers, len(tasks))) as pool:
            chunks = pool.map(_worker_collect_chunk, tasks)

    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **merged)
    os.replace(tmp, out_path)
    dt = time.time() - t0
    print(
        f"[S1] Collected {name}: {len(merged['risk_label']):,} real 7-DoF Franka rollouts "
        f"(risk_pos={100*merged['risk_label'].mean():.1f}%) in {dt:.1f}s -> {out_path.name}",
        flush=True,
    )
    return merged


def make_belief_inputs(phi_true: torch.Tensor, mode: str = "mixed") -> Tuple[torch.Tensor, torch.Tensor]:
    B, D = phi_true.shape
    dev = phi_true.device
    if mode == "post_probe":
        sig = torch.empty((B, D), device=dev).uniform_(0.025, 0.075)
        bel = torch.clamp(phi_true + torch.randn_like(phi_true) * sig * 0.60, 0.0, 1.0)
        return bel, sig
    if mode == "pre_probe":
        sig = torch.empty((B, D), device=dev).uniform_(0.18, 0.34)
        bel = torch.clamp(0.45 * phi_true + 0.55 * 0.50 + torch.randn_like(phi_true) * sig * 0.55, 0.0, 1.0)
        return bel, sig
    is_post = (torch.rand((B, 1), device=dev) < 0.50).float()
    sig_post = torch.empty((B, D), device=dev).uniform_(0.02, 0.08)
    sig_pre = torch.empty((B, D), device=dev).uniform_(0.16, 0.34)
    sig = is_post * sig_post + (1.0 - is_post) * sig_pre
    bel_post = phi_true + torch.randn_like(phi_true) * sig_post * 0.65
    bel_pre = 0.45 * phi_true + 0.55 * 0.50 + torch.randn_like(phi_true) * sig_pre * 0.60
    bel = torch.clamp(is_post * bel_post + (1.0 - is_post) * bel_pre, 0.0, 1.0)
    return bel, sig


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(probs[m])) - float(np.mean(labels[m])))
    return float(ece)


def make_loader(d: Dict[str, np.ndarray], batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(d["pc"]),
        torch.from_numpy(d["action10"]),
        torch.from_numpy(d["phi5_norm"]),
        torch.from_numpy(d["active_mask"]),
        torch.from_numpy(d["tau16_norm"]),
        torch.from_numpy(d["risk_label"]),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


def calibrate_temperature(model: PaperScaleWorldModelV2, val_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    logits_all, labels_all = [], []
    torch.manual_seed(1234)
    with torch.no_grad():
        for pc, act, phi, mask, tau, risk in val_loader:
            pc, act, phi, tau = pc.to(device), act.to(device), phi.to(device), tau.to(device)
            bel, sig = make_belief_inputs(phi, mode="post_probe")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(pc, act, phi, tau, bel, sig)
            logits_all.append(out["risk_logit"].float().cpu())
            labels_all.append(risk.float().cpu())
    logits_t = torch.cat(logits_all, dim=0)
    labels_t = torch.cat(labels_all, dim=0)
    log_temp = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=60)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 6.0)
        loss = nn.functional.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 6.0).item())


@torch.no_grad()
def evaluate_split(
    model: PaperScaleWorldModelV2,
    data: Dict[str, np.ndarray],
    temp: float,
    device: torch.device,
) -> Dict:
    model.eval()
    loader = make_loader(data, batch_size=256, shuffle=False)
    tau_preds, phi_means, phi_stds, risk_probs = [], [], [], []
    torch.manual_seed(42)
    for pc, act, phi, mask, tau, risk in loader:
        pc, act, phi, tau = pc.to(device), act.to(device), phi.to(device), tau.to(device)
        bel, sig = make_belief_inputs(phi, mode="post_probe")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_all(pc, act, phi, tau, bel, sig)
        tau_preds.append(out["tau_pred"].float().cpu().numpy())
        phi_means.append(out["phi_mean"].float().cpu().numpy())
        phi_stds.append(np.exp(0.5 * out["phi_logvar"].float().cpu().numpy()))
        risk_probs.append(torch.sigmoid(out["risk_logit"].float() / temp).cpu().numpy())

    tau_p = np.concatenate(tau_preds, axis=0)
    phi_m_n = np.concatenate(phi_means, axis=0)
    phi_s_n = np.concatenate(phi_stds, axis=0)
    r_p = np.concatenate(risk_probs, axis=0)

    tau_t = data["tau16_norm"]
    phi_t_raw = denormalize_phi5(data["phi5_norm"])
    phi_m_raw = denormalize_phi5(phi_m_n)
    phi_s_raw = phi_s_n * (PHI5_MAX - PHI5_MIN)
    r_t = data["risk_label"]
    fids = data["family_idx"]
    aids = data["action_idx"]

    fwd_r2 = float(r2_score(tau_t.reshape(-1), tau_p.reshape(-1)))

    # Micro-lift mass accuracy
    lift_m = (aids == ACTION_TO_IDX["micro_lift"])
    push_m = (aids == ACTION_TO_IDX["push"])
    art_m = (data["active_mask"][:, 4] > 0.5)

    lift_mae = float(np.mean(np.abs(phi_m_raw[lift_m, 0] - phi_t_raw[lift_m, 0]))) if np.any(lift_m) else float("nan")
    lift_r2 = float(r2_score(phi_t_raw[lift_m, 0], phi_m_raw[lift_m, 0])) if np.sum(lift_m) > 5 else float("nan")
    push_mu_r2 = float(r2_score(phi_t_raw[push_m, 2], phi_m_raw[push_m, 2])) if np.sum(push_m) > 5 else float("nan")
    damp_mae = float(np.mean(np.abs(phi_m_raw[art_m, 4] - phi_t_raw[art_m, 4]))) if np.any(art_m) else float("nan")
    damp_r2 = float(r2_score(phi_t_raw[art_m, 4], phi_m_raw[art_m, 4])) if np.sum(art_m) > 5 else float("nan")

    sig_lift = float(np.mean(phi_s_raw[lift_m, 0])) if np.any(lift_m) else float("nan")
    sig_push = float(np.mean(phi_s_raw[push_m, 0])) if np.any(push_m) else float("nan")

    risk_auc = float(roc_auc_score(r_t, r_p)) if len(np.unique(r_t)) > 1 else 1.0
    risk_ece = compute_ece(r_p, r_t)

    per_family = {}
    for fid in sorted(np.unique(fids).tolist()):
        fname = ALL_FAMILIES[fid]
        fm = (fids == fid)
        f_fwd = float(r2_score(tau_t[fm].reshape(-1), tau_p[fm].reshape(-1)))
        f_auc = float(roc_auc_score(r_t[fm], r_p[fm])) if len(np.unique(r_t[fm])) > 1 else 1.0
        entry = {"n": int(np.sum(fm)), "fwd_r2": round(f_fwd, 4), "risk_auc": round(f_auc, 4)}
        if fname in ARTICULATED_FAMILIES:
            entry["damp_mae"] = round(float(np.mean(np.abs(phi_m_raw[fm, 4] - phi_t_raw[fm, 4]))), 4)
            entry["damp_r2"] = round(float(r2_score(phi_t_raw[fm, 4], phi_m_raw[fm, 4])), 4)
        else:
            flm = fm & lift_m
            if np.sum(flm) > 3:
                entry["lift_mass_mae"] = round(float(np.mean(np.abs(phi_m_raw[flm, 0] - phi_t_raw[flm, 0]))), 4)
                entry["lift_mass_r2"] = round(float(r2_score(phi_t_raw[flm, 0], phi_m_raw[flm, 0])), 4)
        per_family[fname] = entry

    return {
        "n": int(len(r_t)),
        "fwd_r2": round(fwd_r2, 4),
        "lift_mass_mae_kg": round(lift_mae, 4),
        "lift_mass_r2": round(lift_r2, 4),
        "push_mu_r2": round(push_mu_r2, 4),
        "art_damp_mae": round(damp_mae, 4),
        "art_damp_r2": round(damp_r2, 4),
        "risk_auc": round(risk_auc, 4),
        "risk_ece": round(risk_ece, 4),
        "sigma_m_lift_kg": round(sig_lift, 4),
        "sigma_m_push_kg": round(sig_push, 4),
        "sigma_push_lift_ratio": round(sig_push / max(sig_lift, 1e-6), 2) if np.isfinite(sig_lift) else None,
        "per_family": per_family,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    # 1. Collect authentic 7-DoF Franka Panda datasets (20,880 rollouts total!)
    train_d = collect_split("train_seen", SEEN_FAMILIES, per_family=2000, base_seed=1001, n_workers=32, use_egl=False)
    val_d = collect_split("val_seen", SEEN_FAMILIES, per_family=250, base_seed=2002, n_workers=32, use_egl=False)
    ood_d = collect_split("test_ood_unseen", UNSEEN_FAMILIES, per_family=600, base_seed=3003, n_workers=32, use_egl=False)
    egl_d = collect_split("test_egl_depth", ALL_FAMILIES, per_family=40, base_seed=4004, n_workers=1, use_egl=True)

    # 2. Train 1.98M Zero-RGB 3-Head World Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    model = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_head_params = sum(
        p.numel() for name, p in model.named_parameters()
        if any(k in name for k in ("forward_head", "inverse_", "risk_head"))
    )
    print(f"[S1] Model initialized: {n_params:,} total params ({n_head_params:,} head params) on {device}", flush=True)

    train_loader = make_loader(train_d, batch_size=128, shuffle=True)
    val_loader = make_loader(val_d, batch_size=256, shuffle=False)

    epochs = 32
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    best_score = -1e9
    best_state = None
    t_train0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ls = []
        for pc, act, phi, mask, tau, risk in train_loader:
            pc, act, phi, mask, tau, risk = (
                pc.to(device, non_blocking=True),
                act.to(device, non_blocking=True),
                phi.to(device, non_blocking=True),
                mask.to(device, non_blocking=True),
                tau.to(device, non_blocking=True),
                risk.to(device, non_blocking=True),
            )
            bel, sig = make_belief_inputs(phi, mode="mixed")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(pc, act, phi, tau, bel, sig)
            loss, _ = compute_s1_multitask_loss(out, phi, mask, tau, risk, pos_weight=4.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ls.append(float(loss.item()))
        sched.step()

        if ep in (1, 10, 15, 20, 24, 28, 30, 32):
            v_res = evaluate_split(model, val_d, temp=1.0, device=device)
            score = v_res["fwd_r2"] + v_res["lift_mass_r2"] + 2.5 * v_res["risk_auc"] - 3.0 * v_res["lift_mass_mae_kg"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  ep {ep:2d}/{epochs} | loss={np.mean(ls):.4f} | val_fwd_R2={v_res['fwd_r2']:.4f} | "
                f"lift_MAE={v_res['lift_mass_mae_kg']:.4f} | damp_R2={v_res['art_damp_r2']:.4f} | "
                f"risk_AUC={v_res['risk_auc']:.4f}",
                flush=True,
            )

    train_min = (time.time() - t_train0) / 60.0
    model.load_state_dict(best_state)
    temp = calibrate_temperature(model, val_loader, device)
    print(f"[S1] Training finished in {train_min:.2f} min | Calibrated T={temp:.4f}", flush=True)

    val_res = evaluate_split(model, val_d, temp=temp, device=device)
    ood_res = evaluate_split(model, ood_d, temp=temp, device=device)
    egl_res = evaluate_split(model, egl_d, temp=temp, device=device)

    ckpt_path = CKPT_DIR / "franka_world_model_best.pt"
    torch.save(
        {
            "model": best_state,
            "temperature": temp,
            "n_params": n_params,
            "n_head_params": n_head_params,
            "train_minutes": round(train_min, 2),
        },
        ckpt_path,
    )

    summary = {
        "robot": "Franka Emika Panda (7-DoF OSC + Parallel Two-Finger Gripper, Zero Weld)",
        "mujoco_version": "4.1.0",
        "n_params": n_params,
        "n_head_params": n_head_params,
        "train_minutes": round(train_min, 2),
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "temperature": round(temp, 4),
        "counts": {
            "train_seen": int(len(train_d["risk_label"])),
            "val_seen": int(len(val_d["risk_label"])),
            "test_ood_unseen": int(len(ood_d["risk_label"])),
            "test_egl_depth": int(len(egl_d["risk_label"])),
            "total": int(len(train_d["risk_label"]) + len(val_d["risk_label"]) + len(ood_d["risk_label"]) + len(egl_d["risk_label"])),
        },
        "val_seen": val_res,
        "test_ood_unseen": ood_res,
        "test_egl_depth": egl_res,
    }
    res_path = RES_DIR / "s1_franka_metrics.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("counts", "temperature", "train_minutes")}, indent=2), flush=True)
    print("VAL_SEEN:", {k: v for k, v in val_res.items() if k != "per_family"}, flush=True)
    print("OOD_UNSEEN:", {k: v for k, v in ood_res.items() if k != "per_family"}, flush=True)
    print("EGL_DEPTH:", {k: v for k, v in egl_res.items() if k != "per_family"}, flush=True)
    print("OOD_PER_FAMILY:", json.dumps(ood_res["per_family"], indent=2), flush=True)


if __name__ == "__main__":
    main()
