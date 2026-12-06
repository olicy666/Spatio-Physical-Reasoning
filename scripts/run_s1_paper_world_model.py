"""Stage S1 Paper-Scale 3D Physical World Model Pipeline (12 Object Families, EGL Depth).

Collects 25,000+ counterfactual MuJoCo trajectories across 12 composite 3D object families with a
STRICT 8-Seen / 4-Unseen OOD shape split + genuine MuJoCo EGL depth-camera evaluation split,
trains the ~2.0M-param Multi-Scale k-NN EdgeConv + Set-Transformer + Action-Geometry Cross-Attention
3-Head World Model in native A100 bf16 with sharded Google Drive persistence and resumable checkpoints,
runs post-hoc Risk Temperature Calibration, and exports paper-grade metrics, LaTeX table, and figure.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, r2_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paper_scale.object_families import (
    ACTION_MODES,
    ACTION_TO_IDX,
    ALL_FAMILIES,
    ARTICULATED_FAMILIES,
    FAMILY_TO_IDX,
    PHI5_MAX,
    PHI5_MIN,
    SEEN_FAMILIES,
    TAU16_SCALE,
    UNSEEN_FAMILIES,
    denormalize_phi5,
    sample_paper_action,
    sample_paper_object,
    simulate_paper_rollout,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2, compute_s1_multitask_loss


def _worker_collect_chunk(args_tuple: Tuple[List[str], int, int]) -> Dict[str, np.ndarray]:
    """Pure-CPU MuJoCo rollout worker (NO OpenGL/EGL calls inside forked workers)."""
    families, n_samples, seed = args_tuple
    rng = np.random.default_rng(seed)
    pcs = np.empty((n_samples, 512, 3), dtype=np.float32)
    acts = np.empty((n_samples, 10), dtype=np.float32)
    phis = np.empty((n_samples, 5), dtype=np.float32)
    masks = np.empty((n_samples, 5), dtype=np.float32)
    taus = np.empty((n_samples, 16), dtype=np.float32)
    risks = np.empty((n_samples,), dtype=np.float32)
    latches = np.empty((n_samples,), dtype=np.float32)
    fam_ids = np.empty((n_samples,), dtype=np.int32)
    act_ids = np.empty((n_samples,), dtype=np.int32)

    n_fam = len(families)
    for i in range(n_samples):
        fam = families[i % n_fam]
        obj = sample_paper_object(fam, rng, high_risk_prob=0.50)
        mode, cz, eff, dist = sample_paper_action(obj, rng)
        rec = simulate_paper_rollout(obj, mode, cz, eff, dist, rng, use_egl_depth=False)
        pcs[i] = rec["pc"]
        acts[i] = rec["action10"]
        phis[i] = rec["phi5_norm"]
        masks[i] = rec["active_mask"]
        taus[i] = rec["tau16_norm"]
        risks[i] = rec["risk_label"]
        latches[i] = rec["has_latch"]
        fam_ids[i] = rec["family_idx"]
        act_ids[i] = rec["action_idx"]

    return {
        "pc": pcs,
        "action10": acts,
        "phi5_norm": phis,
        "active_mask": masks,
        "tau16_norm": taus,
        "risk_label": risks,
        "has_latch": latches,
        "family_idx": fam_ids,
        "action_idx": act_ids,
    }


def concat_dicts(chunks: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = chunks[0].keys()
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}


def collect_or_load_shard(
    path: Path,
    families: List[str],
    n_samples: int,
    seed: int,
    workers: int,
    label: str,
) -> Dict[str, np.ndarray]:
    if path.exists():
        d = dict(np.load(path))
        if len(d["risk_label"]) == n_samples:
            print(f"[Cache HIT] {label}: {path.name} ({n_samples:,} trajectories)", flush=True)
            return d

    t0 = time.time()
    n_w = max(1, min(workers, n_samples // 100 or 1))
    base = n_samples // n_w
    rem = n_samples - base * n_w
    jobs = []
    for wi in range(n_w):
        cnt = base + (1 if wi < rem else 0)
        if cnt > 0:
            jobs.append((families, cnt, seed + wi * 1009))

    if n_w == 1:
        chunks = [_worker_collect_chunk(jobs[0])]
    else:
        ctx = mp.get_context("fork" if sys.platform != "win32" else "spawn")
        with ctx.Pool(processes=n_w) as pool:
            chunks = pool.map(_worker_collect_chunk, jobs)

    data = concat_dicts(chunks)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **data)
    os.replace(tmp_path, path)
    dt = time.time() - t0
    fail_rate = float(np.mean(data["risk_label"]) * 100.0)
    print(
        f"[Collected] {label}: {n_samples:,} rollouts in {dt:.1f}s "
        f"({n_samples / max(dt, 0.1):.0f} traj/s, fail={fail_rate:.1f}%) -> {path.name}",
        flush=True,
    )
    return data


def collect_or_load_egl_eval(path: Path, n_per_family: int, seed: int) -> Dict[str, np.ndarray]:
    """Sequentially collect genuine MuJoCo EGL depth-camera point clouds across ALL 12 families."""
    total = n_per_family * len(ALL_FAMILIES)
    if path.exists():
        d = dict(np.load(path))
        if len(d["risk_label"]) == total:
            print(f"[Cache HIT] Real-EGL-Depth Eval: {path.name} ({total:,} trajectories)", flush=True)
            return d

    t0 = time.time()
    os.environ.setdefault("MUJOCO_GL", "egl")
    rng = np.random.default_rng(seed)
    pcs, acts, phis, masks, taus, risks, latches, fids, aids = [], [], [], [], [], [], [], [], []
    for fam in ALL_FAMILIES:
        for _ in range(n_per_family):
            obj = sample_paper_object(fam, rng, high_risk_prob=0.50)
            mode, cz, eff, dist = sample_paper_action(obj, rng)
            rec = simulate_paper_rollout(obj, mode, cz, eff, dist, rng, use_egl_depth=True)
            pcs.append(rec["pc"])
            acts.append(rec["action10"])
            phis.append(rec["phi5_norm"])
            masks.append(rec["active_mask"])
            taus.append(rec["tau16_norm"])
            risks.append(rec["risk_label"])
            latches.append(rec["has_latch"])
            fids.append(rec["family_idx"])
            aids.append(rec["action_idx"])

    data = {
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
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **data)
    os.replace(tmp_path, path)
    dt = time.time() - t0
    print(f"[Collected] Real-EGL-Depth Eval: {total:,} depth-backprojected rollouts in {dt:.1f}s -> {path.name}", flush=True)
    return data


def make_belief_inputs(phi_true: torch.Tensor, mode: str = "mixed") -> Tuple[torch.Tensor, torch.Tensor]:
    """Synthesize pre-probe (uncertain VLM prior) & post-probe (narrow) beliefs for Risk Head."""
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

    # Mixed 50/50 during training so Risk Head handles BOTH pre-probe uncertainty & post-probe precision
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
    n = len(probs)
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(probs[m])) - float(np.mean(labels[m])))
    return float(ece)


def calibrate_risk_temperature(
    model: PaperScaleWorldModelV2,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> float:
    """Fit post-hoc scalar temperature T > 0 on val_seen minimizing binary cross-entropy."""
    model.eval()
    logits_all, labels_all = [], []
    torch.manual_seed(1234)
    with torch.no_grad():
        for pc, act, phi, mask, tau, risk in val_loader:
            pc, act, phi, tau = pc.to(device), act.to(device), phi.to(device), tau.to(device)
            bel, sig = make_belief_inputs(phi, mode="post_probe")
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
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
        loss = F.binary_cross_entropy_with_logits(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(0.25, 6.0).item())


@torch.no_grad()
def evaluate_split(
    model: PaperScaleWorldModelV2,
    split_data: Dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    temperature: float,
    split_name: str,
    batch_size: int = 256,
) -> Dict:
    model.eval()
    n = len(split_data["risk_label"])
    tau_preds, phi_means, phi_stds = [], [], []
    risk_logits_post, risk_logits_pre = [], []

    torch.manual_seed(2026)
    for i in range(0, n, batch_size):
        sl = slice(i, min(n, i + batch_size))
        pc = torch.from_numpy(split_data["pc"][sl]).to(device)
        act = torch.from_numpy(split_data["action10"][sl]).to(device)
        phi = torch.from_numpy(split_data["phi5_norm"][sl]).to(device)
        tau = torch.from_numpy(split_data["tau16_norm"][sl]).to(device)

        bel_post, sig_post = make_belief_inputs(phi, mode="post_probe")
        bel_pre, sig_pre = make_belief_inputs(phi, mode="pre_probe")

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out_post = model.forward_all(pc, act, phi, tau, bel_post, sig_post)
            out_pre = model.forward_all(pc, act, phi, tau, bel_pre, sig_pre)

        tau_preds.append(out_post["tau_pred"].float().cpu().numpy())
        phi_means.append(out_post["phi_mean"].float().cpu().numpy())
        phi_stds.append(torch.exp(0.5 * out_post["phi_logvar"]).float().cpu().numpy())
        risk_logits_post.append(out_post["risk_logit"].float().cpu().numpy())
        risk_logits_pre.append(out_pre["risk_logit"].float().cpu().numpy())

    tau_pred = np.concatenate(tau_preds, axis=0)
    tau_true = split_data["tau16_norm"]
    phi_mean_n = np.concatenate(phi_means, axis=0)
    phi_std_n = np.concatenate(phi_stds, axis=0)
    phi_true_n = split_data["phi5_norm"]
    active_mask = split_data["active_mask"]
    risk_true = split_data["risk_label"]
    fam_ids = split_data["family_idx"]
    act_ids = split_data["action_idx"]

    phi_pred_raw = denormalize_phi5(phi_mean_n)
    phi_true_raw = denormalize_phi5(phi_true_n)
    phi_std_raw = phi_std_n * (PHI5_MAX - PHI5_MIN)

    # Forward motion R2 across active dims (exclude near-constant zero dims per action by overall flat R2)
    fwd_r2 = float(r2_score(tau_true.reshape(-1), tau_pred.reshape(-1)))
    fwd_rmse = float(np.sqrt(np.mean((tau_true - tau_pred) ** 2)))

    # Lift mass metrics (micro_lift + full_lift on rigid objects)
    m_mlift = act_ids == ACTION_TO_IDX["micro_lift"]
    m_flift = act_ids == ACTION_TO_IDX["full_lift"]
    m_lift = m_mlift | m_flift
    m_push = act_ids == ACTION_TO_IDX["push"]
    m_art = active_mask[:, 4] > 0.5

    mlift_mae = float(np.mean(np.abs(phi_pred_raw[m_mlift, 0] - phi_true_raw[m_mlift, 0]))) if np.any(m_mlift) else float("nan")
    mlift_r2 = float(r2_score(phi_true_raw[m_mlift, 0], phi_pred_raw[m_mlift, 0])) if np.sum(m_mlift) > 5 else float("nan")
    lift_mae = float(np.mean(np.abs(phi_pred_raw[m_lift, 0] - phi_true_raw[m_lift, 0]))) if np.any(m_lift) else float("nan")
    lift_r2 = float(r2_score(phi_true_raw[m_lift, 0], phi_pred_raw[m_lift, 0])) if np.sum(m_lift) > 5 else float("nan")

    # Push friction & CoM_z metrics
    push_mu_mae = float(np.mean(np.abs(phi_pred_raw[m_push, 2] - phi_true_raw[m_push, 2]))) if np.any(m_push) else float("nan")
    push_mu_r2 = float(r2_score(phi_true_raw[m_push, 2], phi_pred_raw[m_push, 2])) if np.sum(m_push) > 5 else float("nan")
    push_com_mae = float(np.mean(np.abs(phi_pred_raw[m_push, 1] - phi_true_raw[m_push, 1]))) if np.any(m_push) else float("nan")

    # Articulated damping metrics
    art_damp_mae = float(np.mean(np.abs(phi_pred_raw[m_art, 4] - phi_true_raw[m_art, 4]))) if np.any(m_art) else float("nan")
    art_damp_r2 = float(r2_score(phi_true_raw[m_art, 4], phi_pred_raw[m_art, 4])) if np.sum(m_art) > 5 else float("nan")

    # Emergent observability ratio: sigma_mass(Push) / sigma_mass(Micro-Lift)
    sig_m_mlift = float(np.mean(phi_std_raw[m_mlift, 0])) if np.any(m_mlift) else float("nan")
    sig_m_push = float(np.mean(phi_std_raw[m_push, 0])) if np.any(m_push) else float("nan")
    obs_ratio = float(sig_m_push / max(sig_m_mlift, 1e-6)) if (not math.isnan(sig_m_mlift) and not math.isnan(sig_m_push)) else float("nan")

    # Heteroscedastic 1-sigma & 2-sigma empirical coverage across active physical dimensions
    z_scores = np.abs(phi_true_n - phi_mean_n) / np.clip(phi_std_n, 1e-4, 10.0)
    act_bool = active_mask > 0.5
    cov_1sig = float(np.mean(z_scores[act_bool] <= 1.0))
    cov_2sig = float(np.mean(z_scores[act_bool] <= 2.0))

    # Risk Head metrics (post-probe & pre-probe, raw vs temperature-calibrated)
    logits_post = np.concatenate(risk_logits_post, axis=0)
    logits_pre = np.concatenate(risk_logits_pre, axis=0)
    probs_post_raw = 1.0 / (1.0 + np.exp(-np.clip(logits_post, -30, 30)))
    probs_post_cal = 1.0 / (1.0 + np.exp(-np.clip(logits_post / temperature, -30, 30)))
    probs_pre_cal = 1.0 / (1.0 + np.exp(-np.clip(logits_pre / temperature, -30, 30)))

    has_both = len(np.unique(risk_true)) == 2
    risk_auc_post = float(roc_auc_score(risk_true, probs_post_cal)) if has_both else float("nan")
    risk_auc_pre = float(roc_auc_score(risk_true, probs_pre_cal)) if has_both else float("nan")
    ece_raw = compute_ece(probs_post_raw, risk_true)
    ece_cal = compute_ece(probs_post_cal, risk_true)
    brier_cal = float(brier_score_loss(risk_true, probs_post_cal))

    # Per-family breakdown
    per_family = {}
    for fam_name in ALL_FAMILIES:
        fid = FAMILY_TO_IDX[fam_name]
        fm = fam_ids == fid
        if not np.any(fm):
            continue
        f_fwd = float(r2_score(tau_true[fm].reshape(-1), tau_pred[fm].reshape(-1)))
        f_has_both = len(np.unique(risk_true[fm])) == 2
        f_auc = float(roc_auc_score(risk_true[fm], probs_post_cal[fm])) if f_has_both else float("nan")
        if fam_name in ARTICULATED_FAMILIES:
            f_key_mae = float(np.mean(np.abs(phi_pred_raw[fm, 4] - phi_true_raw[fm, 4])))
            f_key_r2 = float(r2_score(phi_true_raw[fm, 4], phi_pred_raw[fm, 4])) if np.sum(fm) > 5 else float("nan")
            metric_kind = "damp_mae"
        else:
            fm_ml = fm & m_mlift
            f_key_mae = float(np.mean(np.abs(phi_pred_raw[fm_ml, 0] - phi_true_raw[fm_ml, 0]))) if np.any(fm_ml) else float("nan")
            f_key_r2 = float(r2_score(phi_true_raw[fm_ml, 0], phi_pred_raw[fm_ml, 0])) if np.sum(fm_ml) > 5 else float("nan")
            metric_kind = "mlift_mass_mae"
        per_family[fam_name] = {
            "n": int(np.sum(fm)),
            "is_unseen": fam_name in UNSEEN_FAMILIES,
            "is_articulated": fam_name in ARTICULATED_FAMILIES,
            "fwd_r2": f_fwd,
            "risk_auc": f_auc,
            "metric_kind": metric_kind,
            "key_mae": f_key_mae,
            "key_r2": f_key_r2,
        }

    # ROC curve points for plotting (downsampled cleanly)
    fpr, tpr = ([], [])
    if has_both:
        fpr_a, tpr_a, _ = roc_curve(risk_true, probs_post_cal)
        step = max(1, len(fpr_a) // 120)
        fpr = [float(x) for x in fpr_a[::step]] + [1.0]
        tpr = [float(x) for x in tpr_a[::step]] + [1.0]

    res = {
        "split": split_name,
        "n": int(n),
        "fail_rate_pct": float(np.mean(risk_true) * 100.0),
        "fwd_r2": fwd_r2,
        "fwd_rmse": fwd_rmse,
        "mlift_mass_mae_kg": mlift_mae,
        "mlift_mass_r2": mlift_r2,
        "all_lift_mass_mae_kg": lift_mae,
        "all_lift_mass_r2": lift_r2,
        "push_friction_mae": push_mu_mae,
        "push_friction_r2": push_mu_r2,
        "push_com_z_mae": push_com_mae,
        "art_damping_mae": art_damp_mae,
        "art_damping_r2": art_damp_r2,
        "sigma_mass_mlift_kg": sig_m_mlift,
        "sigma_mass_push_kg": sig_m_push,
        "observability_ratio": obs_ratio,
        "cov_1sigma_pct": cov_1sig * 100.0,
        "cov_2sigma_pct": cov_2sig * 100.0,
        "risk_auc_post": risk_auc_post,
        "risk_auc_pre": risk_auc_pre,
        "risk_ece_raw": ece_raw,
        "risk_ece_cal": ece_cal,
        "risk_brier_cal": brier_cal,
        "per_family": per_family,
        "roc_fpr": fpr,
        "roc_tpr": tpr,
        "probs_post_cal": probs_post_cal,
        "risk_true": risk_true,
    }
    print(
        f"\n[{split_name} | N={n:,}] Fwd R²={fwd_r2:.4f} | MicroLift Mass MAE={mlift_mae:.4f} kg (R²={mlift_r2:.4f}) | "
        f"Push μ MAE={push_mu_mae:.4f} (R²={push_mu_r2:.3f}) | Art Damp MAE={art_damp_mae:.4f} (R²={art_damp_r2:.3f})\n"
        f"    Obs Ratio σ_m(Push/Lift)={obs_ratio:.2f}x ({sig_m_push:.3f}/{sig_m_mlift:.3f} kg) | "
        f"Coverage 1σ={cov_1sig*100:.1f}% / 2σ={cov_2sig*100:.1f}% | "
        f"Risk AUC(post/pre)={risk_auc_post:.4f}/{risk_auc_pre:.4f} | ECE={ece_raw:.4f}->{ece_cal:.4f}",
        flush=True,
    )
    return res


def export_latex_table(out_path: Path, m_seen: Dict, m_ood: Dict, m_egl: Dict, n_params: int, n_train: int):
    """Export IEEE/RSS/CoRL booktabs LaTeX table for Stage S1 generalization audit."""
    def fmt(v, nd=3):
        return "--" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v:.{nd}f}"

    lines = [
        "% Auto-generated by scripts/run_s1_paper_world_model.py (Stage S1 Paper-Scale World Model)",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Stage S1 Paper-Scale 3D Physical World Model Generalization Audit "
        f"({n_params/1e6:.2f}M params, trained on {n_train:,} rollouts across 8 seen families; "
        "zero RGB input, zero fine-tuning on held-out shapes or EGL depth scans).}",
        "\\label{tab:s1_world_model_ood}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Evaluation Split} & \\textbf{$N$} & \\textbf{Fwd $R^2$} & \\textbf{Lift Mass MAE (kg) / $R^2$} & "
        "\\textbf{Push $\\mu$ $R^2$} & \\textbf{Art. Damp $R^2$} & \\textbf{$\\sigma_m$ Ratio} & \\textbf{Risk AUC / ECE} \\\\",
        "\\midrule",
        f"Seen Families Val (8 fam.) & {m_seen['n']:,} & {fmt(m_seen['fwd_r2'], 3)} & "
        f"{fmt(m_seen['mlift_mass_mae_kg'], 3)} / {fmt(m_seen['mlift_mass_r2'], 3)} & "
        f"{fmt(m_seen['push_friction_r2'], 3)} & {fmt(m_seen['art_damping_r2'], 3)} & "
        f"{fmt(m_seen['observability_ratio'], 2)}$\\times$ & {fmt(m_seen['risk_auc_post'], 3)} / {fmt(m_seen['risk_ece_cal'], 3)} \\\\",
        f"\\textbf{{Strictly Unseen OOD (4 fam.)}} & {m_ood['n']:,} & \\textbf{{{fmt(m_ood['fwd_r2'], 3)}}} & "
        f"\\textbf{{{fmt(m_ood['mlift_mass_mae_kg'], 3)} / {fmt(m_ood['mlift_mass_r2'], 3)}}} & "
        f"{fmt(m_ood['push_friction_r2'], 3)} & {fmt(m_ood['art_damping_r2'], 3)} & "
        f"{fmt(m_ood['observability_ratio'], 2)}$\\times$ & \\textbf{{{fmt(m_ood['risk_auc_post'], 3)} / {fmt(m_ood['risk_ece_cal'], 3)}}} \\\\",
        f"Real MuJoCo EGL Depth (12 fam.) & {m_egl['n']:,} & {fmt(m_egl['fwd_r2'], 3)} & "
        f"{fmt(m_egl['mlift_mass_mae_kg'], 3)} / {fmt(m_egl['mlift_mass_r2'], 3)} & "
        f"{fmt(m_egl['push_friction_r2'], 3)} & {fmt(m_egl['art_damping_r2'], 3)} & "
        f"{fmt(m_egl['observability_ratio'], 2)}$\\times$ & {fmt(m_egl['risk_auc_post'], 3)} / {fmt(m_egl['risk_ece_cal'], 3)} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textit{Per-Family Breakdown on the 4 Strictly Unseen Held-Out OOD Geometries:}} \\\\",
    ]
    for fam in UNSEEN_FAMILIES:
        pf = m_ood["per_family"][fam]
        pretty = fam.replace("_", "\\_")
        if pf["is_articulated"]:
            lines.append(
                f"\\quad {pretty} (Art.) & {pf['n']:,} & {fmt(pf['fwd_r2'], 3)} & -- & -- & "
                f"{fmt(pf['key_r2'], 3)} (MAE {fmt(pf['key_mae'], 3)}) & -- & {fmt(pf['risk_auc'], 3)} \\\\"
            )
        else:
            lines.append(
                f"\\quad {pretty} (Rigid) & {pf['n']:,} & {fmt(pf['fwd_r2'], 3)} & "
                f"{fmt(pf['key_mae'], 3)} / {fmt(pf['key_r2'], 3)} & -- & -- & -- & {fmt(pf['risk_auc'], 3)} \\\\"
            )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_s1_figure(out_png: Path, history: List[Dict], m_seen: Dict, m_ood: Dict, m_egl: Dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=220)
    fig.suptitle(
        "Stage S1: Paper-Scale 3D Physical World Model (~2.0M Multi-Scale EdgeConv + Set-Transformer)\n"
        "25,000+ Counterfactual Rollouts · Strict 8-Seen vs. 4-Unseen OOD Shape Split · Real EGL Depth Audit",
        fontsize=11.5, fontweight="bold", y=0.985,
    )

    # Panel (a): Training & Validation Convergence
    ax = axes[0, 0]
    ep = [h["epoch"] for h in history]
    ax.plot(ep, [h["train_total"] for h in history], color="#1f5aa6", lw=2.0, label="Train Total Loss")
    ax.plot(ep, [h["val_total"] for h in history], color="#d94f30", lw=2.0, label="Val Total Loss (Seen)")
    ax.plot(ep, [h["val_fwd"] for h in history], color="#2a9d8f", lw=1.4, ls="--", label="Val Forward SmoothL1")
    ax.plot(ep, [h["val_risk"] for h in history], color="#e9a020", lw=1.4, ls=":", label="Val Risk BCE")
    ax.set_title("(a) Multi-Task Convergence on A100 (bf16)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel (b): Per-Family Forward R2 across ALL 12 Families (8 Seen vs 4 Strictly Unseen OOD)
    ax = axes[0, 1]
    fam_names, fam_r2, fam_colors = [], [], []
    for fam in SEEN_FAMILIES:
        pf = m_seen["per_family"].get(fam)
        if pf:
            fam_names.append(fam.replace("_", "\n"))
            fam_r2.append(pf["fwd_r2"])
            fam_colors.append("#2a6fbb")
    for fam in UNSEEN_FAMILIES:
        pf = m_ood["per_family"].get(fam)
        if pf:
            fam_names.append("*" + fam.replace("_", "\n"))
            fam_r2.append(pf["fwd_r2"])
            fam_colors.append("#d9534f")

    xs = np.arange(len(fam_names))
    bars = ax.bar(xs, fam_r2, color=fam_colors, alpha=0.90, edgecolor="#222", linewidth=0.5)
    ax.axvline(len(SEEN_FAMILIES) - 0.5, color="#444", ls="--", lw=1.1)
    ax.text(3.5, 0.14, "8 Seen Train Families", ha="center", fontsize=8.5, color="#1f5aa6", fontweight="bold")
    ax.text(9.5, 0.14, "4 Strictly Unseen\nOOD Families (*)", ha="center", fontsize=8.5, color="#b52b27", fontweight="bold")
    for b, v in zip(bars, fam_r2):
        ax.text(b.get_x() + b.get_width() / 2.0, min(v + 0.02, 1.02), f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(fam_names, fontsize=7.2)
    ax.set_ylim(0.0, 1.10)
    ax.set_ylabel("Forward Trajectory $R^2$")
    ax.set_title("(b) Zero-Shot Forward Generalization Across All 12 Families", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Heteroscedastic Observability & Coverage Calibration
    ax = axes[1, 0]
    splits = ["Seen Val\n(8 fam.)", "Unseen OOD\n(4 fam.)", "Real EGL\nDepth (12)"]
    c1 = [m_seen["cov_1sigma_pct"], m_ood["cov_1sigma_pct"], m_egl["cov_1sigma_pct"]]
    c2 = [m_seen["cov_2sigma_pct"], m_ood["cov_2sigma_pct"], m_egl["cov_2sigma_pct"]]
    obs_r = [m_seen["observability_ratio"], m_ood["observability_ratio"], m_egl["observability_ratio"]]
    x = np.arange(len(splits))
    w = 0.30
    b1 = ax.bar(x - w / 2, c1, w, color="#3b82c4", label="Empirical ±1σ Coverage (%)")
    b2 = ax.bar(x + w / 2, c2, w, color="#67b39d", label="Empirical ±2σ Coverage (%)")
    ax.axhline(68.3, color="#1f5aa6", ls="--", lw=1.1, label="Gaussian Ideal ±1σ (68.3%)")
    ax.axhline(95.4, color="#237a57", ls=":", lw=1.2, label="Gaussian Ideal ±2σ (95.4%)")
    for i in range(len(splits)):
        ax.text(x[i] - w / 2, c1[i] + 1.5, f"{c1[i]:.1f}%", ha="center", fontsize=8.0)
        ax.text(x[i] + w / 2, c2[i] + 1.5, f"{c2[i]:.1f}%", ha="center", fontsize=8.0)
        ax.text(x[i], 14.0, f"σ_m Ratio:\n{obs_r[i]:.2f}×", ha="center", fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#d4a017", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("(c) Heteroscedastic Coverage & Emergent Observability", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Irreversible Risk Head ROC Curves (Seen vs Unseen OOD vs Real EGL Depth)
    ax = axes[1, 1]
    ax.plot(m_seen["roc_fpr"], m_seen["roc_tpr"], color="#1f5aa6", lw=2.2,
            label=f"Seen Val (AUC={m_seen['risk_auc_post']:.3f}, ECE={m_seen['risk_ece_cal']:.3f})")
    ax.plot(m_ood["roc_fpr"], m_ood["roc_tpr"], color="#d94f30", lw=2.2,
            label=f"Strictly Unseen OOD (AUC={m_ood['risk_auc_post']:.3f}, ECE={m_ood['risk_ece_cal']:.3f})")
    ax.plot(m_egl["roc_fpr"], m_egl["roc_tpr"], color="#2a9d8f", lw=2.0, ls="--",
            label=f"Real EGL Depth (AUC={m_egl['risk_auc_post']:.3f}, ECE={m_egl['risk_ece_cal']:.3f})")
    ax.plot([0, 1], [0, 1], color="#888", ls=":", lw=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("(d) Irreversible Failure Risk ROC (Temp-Calibrated)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.4, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Stage S1 Paper-Scale 3D Physical World Model")
    default_root = os.environ.get("SPR_S1_OUT_DIR", str(REPO_ROOT / "outputs" / "paper_s1"))
    parser.add_argument("--drive_root", type=str, default=default_root)
    parser.add_argument("--n_train", type=int, default=25000)
    parser.add_argument("--n_shards", type=int, default=5)
    parser.add_argument("--n_val_seen", type=int, default=2400)
    parser.add_argument("--n_test_ood", type=int, default=3200)
    parser.add_argument("--n_egl_per_family", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--workers", type=int, default=min(10, max(2, os.cpu_count() or 4)))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = Path(args.drive_root)
    shard_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    # Only Ampere+ (SM >= 8.0: A100/L4/H100) has hardware BF16 Tensor Cores; Turing T4 (SM 7.5) must use native FP16!
    cc_major = torch.cuda.get_device_capability(0)[0] if use_amp else 0
    use_bf16 = bool(use_amp and cc_major >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_name = "bf16" if use_bf16 else ("fp16+GradScaler" if use_amp else "fp32")
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 78, flush=True)
    print(f"STAGE S1 PAPER-SCALE 3D PHYSICAL WORLD MODEL | Device: {gpu_name} | AMP={amp_name} | CPUs={os.cpu_count()}", flush=True)
    print(f"Persistent Storage: {out_dir}", flush=True)
    print(f"Train={args.n_train:,} (8 Seen) | Val={args.n_val_seen:,} | OOD={args.n_test_ood:,} (4 Unseen) | EGL={args.n_egl_per_family*12:,}", flush=True)
    print("=" * 78, flush=True)

    # 1. Sharded Multi-Process Counterfactual Physics Collection (with Drive Resume!)
    per_shard = args.n_train // args.n_shards
    train_shards = []
    for s_idx in range(args.n_shards):
        cnt = per_shard if s_idx < args.n_shards - 1 else (args.n_train - per_shard * (args.n_shards - 1))
        sd = collect_or_load_shard(
            shard_dir / f"train_seen_shard_{s_idx}.npz",
            SEEN_FAMILIES,
            cnt,
            seed=args.seed + s_idx * 10007,
            workers=args.workers,
            label=f"Train Seen Shard {s_idx+1}/{args.n_shards}",
        )
        train_shards.append(sd)
    train_data = concat_dicts(train_shards)

    val_seen = collect_or_load_shard(
        shard_dir / "val_seen.npz",
        SEEN_FAMILIES,
        args.n_val_seen,
        seed=args.seed + 90001,
        workers=args.workers,
        label="Val Seen (8 families)",
    )
    test_ood = collect_or_load_shard(
        shard_dir / "test_unseen_ood.npz",
        UNSEEN_FAMILIES,
        args.n_test_ood,
        seed=args.seed + 190001,
        workers=args.workers,
        label="Test Strictly Unseen OOD (4 families)",
    )
    test_egl = collect_or_load_egl_eval(
        shard_dir / "test_real_egl_depth.npz",
        n_per_family=args.n_egl_per_family,
        seed=args.seed + 290001,
    )

    # 2. Build DataLoaders & Model
    def to_loader(d: Dict[str, np.ndarray], shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(d["pc"]),
            torch.from_numpy(d["action10"]),
            torch.from_numpy(d["phi5_norm"]),
            torch.from_numpy(d["active_mask"]),
            torch.from_numpy(d["tau16_norm"]),
            torch.from_numpy(d["risk_label"]),
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=2, pin_memory=(device.type == "cuda"))

    train_loader = to_loader(train_data, shuffle=True)
    val_loader = to_loader(val_seen, shuffle=False)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pos_frac = float(np.mean(train_data["risk_label"]))
    pos_weight = float(np.clip((1.0 - pos_frac) / max(pos_frac, 0.05), 1.2, 5.0))
    print(f"\nModel: PaperScaleWorldModelV2 | Params={n_params:,} ({n_params/1e6:.3f}M) | pos_weight={pos_weight:.2f}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=3e-5)

    ckpt_latest = out_dir / "ckpt_latest.pt"
    ckpt_best = out_dir / "world_model_v2_best.pt"
    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict] = []

    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_loss = float(ck["best_val_loss"])
        history = list(ck.get("history", []))
        print(f"[Resume HIT] Resuming from epoch {start_epoch}/{args.epochs} (best_val={best_val_loss:.4f})", flush=True)

    # 3. Resumable A100 bf16 Training Loop
    t_train0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()
        model.train()
        tr_tot = tr_fwd = tr_inv = tr_rsk = 0.0
        n_b = 0
        for pc, act, phi, mask, tau, risk in train_loader:
            pc = pc.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            phi = phi.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            tau = tau.to(device, non_blocking=True)
            risk = risk.to(device, non_blocking=True)

            # Mild on-the-fly point-cloud sensor jitter for stronger depth robustness
            pc_aug = pc + torch.randn_like(pc) * 0.0008
            bel, sig = make_belief_inputs(phi, mode="mixed")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model.forward_all(pc_aug, act, phi, tau, bel, sig)
                loss, ld = compute_s1_multitask_loss(out, phi, mask, tau, risk, pos_weight=pos_weight)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            tr_tot += ld["loss_total"]
            tr_fwd += ld["loss_fwd"]
            tr_inv += ld["loss_inv"]
            tr_rsk += ld["loss_risk"]
            n_b += 1
        scheduler.step()

        # Validation on Seen Val
        model.eval()
        va_tot = va_fwd = va_inv = va_rsk = 0.0
        n_vb = 0
        with torch.no_grad():
            for pc, act, phi, mask, tau, risk in val_loader:
                pc = pc.to(device, non_blocking=True)
                act = act.to(device, non_blocking=True)
                phi = phi.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                tau = tau.to(device, non_blocking=True)
                risk = risk.to(device, non_blocking=True)
                bel, sig = make_belief_inputs(phi, mode="post_probe")
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model.forward_all(pc, act, phi, tau, bel, sig)
                    _, ld = compute_s1_multitask_loss(out, phi, mask, tau, risk, pos_weight=pos_weight)
                va_tot += ld["loss_total"]
                va_fwd += ld["loss_fwd"]
                va_inv += ld["loss_inv"]
                va_rsk += ld["loss_risk"]
                n_vb += 1

        rec = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_total": tr_tot / n_b,
            "train_fwd": tr_fwd / n_b,
            "train_inv": tr_inv / n_b,
            "train_risk": tr_rsk / n_b,
            "val_total": va_tot / n_vb,
            "val_fwd": va_fwd / n_vb,
            "val_inv": va_inv / n_vb,
            "val_risk": va_rsk / n_vb,
        }
        history.append(rec)

        if rec["val_total"] < best_val_loss:
            best_val_loss = rec["val_total"]
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "n_params": n_params,
                "phi5_min": PHI5_MIN,
                "phi5_max": PHI5_MAX,
                "tau16_scale": TAU16_SCALE,
                "temperature": 1.0,
            }, ckpt_best)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} ({time.time()-t_ep:.1f}s) | "
                f"Train={rec['train_total']:.3f} (fwd={rec['train_fwd']:.3f}, inv={rec['train_inv']:.3f}, rsk={rec['train_risk']:.3f}) | "
                f"Val={rec['val_total']:.3f} (best={best_val_loss:.3f})",
                flush=True,
            )

        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "history": history,
            }, ckpt_latest)

    print(f"\nTraining finished in {(time.time() - t_train0) / 60.0:.2f} min! Loading best checkpoint...", flush=True)
    best_ck = torch.load(ckpt_best, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"])

    # 4. Post-hoc Risk Temperature Calibration & Comprehensive Generalization Audit
    temp = calibrate_risk_temperature(model, val_loader, device, amp_dtype, use_amp)
    best_ck["temperature"] = temp
    torch.save(best_ck, ckpt_best)
    print(f"Post-hoc Risk Temperature Calibration: T = {temp:.3f}", flush=True)

    m_seen = evaluate_split(model, val_seen, device, amp_dtype, use_amp, temp, "Seen Val (8 Families)")
    m_ood = evaluate_split(model, test_ood, device, amp_dtype, use_amp, temp, "Strictly Unseen OOD (4 Families)")
    m_egl = evaluate_split(model, test_egl, device, amp_dtype, use_amp, temp, "Real MuJoCo EGL Depth (12 Families)")

    # 5. Export Paper-Grade Figure, LaTeX Table, and JSON Summary
    png_path = out_dir / "s1_paper_world_model.png"
    tex_path = out_dir / "s1_ood_table.tex"
    json_path = out_dir / "s1_metrics.json"

    plot_s1_figure(png_path, history, m_seen, m_ood, m_egl)
    export_latex_table(tex_path, m_seen, m_ood, m_egl, n_params, args.n_train)

    def strip_arrays(m: Dict) -> Dict:
        return {k: v for k, v in m.items() if k not in ("probs_post_cal", "risk_true", "roc_fpr", "roc_tpr")}

    summary = {
        "gpu": gpu_name,
        "amp_mode": amp_name,
        "n_params": n_params,
        "n_train": args.n_train,
        "epochs": args.epochs,
        "best_epoch": int(best_ck["epoch"]),
        "risk_temperature": temp,
        "seen_val": strip_arrays(m_seen),
        "unseen_ood": strip_arrays(m_ood),
        "real_egl_depth": strip_arrays(m_egl),
        "history_tail": history[-5:],
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Stage S1 Gate Check Summary
    gate_pass = (
        m_ood["fwd_r2"] >= 0.85
        and m_ood["mlift_mass_mae_kg"] <= 0.045
        and m_ood["risk_auc_post"] >= 0.90
        and m_egl["fwd_r2"] >= 0.80
    )
    print("\n" + "=" * 78, flush=True)
    print(f"STAGE S1 PAPER-SCALE GATE: {'PASS' if gate_pass else 'REVIEW NEEDED'}", flush=True)
    print(f"  * Unseen 4-Family OOD Fwd R²      = {m_ood['fwd_r2']:.4f} (Target >= 0.85)", flush=True)
    print(f"  * Unseen 4-Family Lift Mass MAE   = {m_ood['mlift_mass_mae_kg']:.4f} kg / R²={m_ood['mlift_mass_r2']:.4f}", flush=True)
    print(f"  * Unseen 4-Family Risk AUC / ECE  = {m_ood['risk_auc_post']:.4f} / {m_ood['risk_ece_cal']:.4f}", flush=True)
    print(f"  * Real EGL Depth (12 fam) Fwd R²  = {m_egl['fwd_r2']:.4f} | Mass MAE={m_egl['mlift_mass_mae_kg']:.4f} kg", flush=True)
    print(f"  * Artifacts persisted to Drive    : {out_dir}", flush=True)
    print("    - world_model_v2_best.pt", flush=True)
    print("    - s1_metrics.json", flush=True)
    print("    - s1_ood_table.tex", flush=True)
    print("    - s1_paper_world_model.png", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
