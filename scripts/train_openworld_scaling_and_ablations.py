"""GPU Training & Full Evaluation Suite for BiContact Open-World 10x Scaling & Decoupling Ablations.

Runs cleanly on ONE idle RTX 4090 (`CUDA_VISIBLE_DEVICES=1`) in bf16 AMP:
  1. 10x Data-Scaling Law (`dual_stream`, d=384, ~5.17M, Zero-RGB):
       16k (1x) -> 32k (2x) -> 64k (4x) -> 128k (8x) -> 210k (13.1x)
  2. Capacity & Clutter-Fusion Ablations (at 210k):
       - BiContact-2.4M (`dual_stream`, d=256)
       - BiContact-5.2M (`dual_stream`, d=384) [Main Model]
       - Iso-Param Merged-Cloud (`merged_cloud`, d=384, ~5.17M, 3-layer Transformer, 96 tokens)
       - Target-Only (`target_only`, d=384, ignores clutter stream)
       - Unit-Sphere Normalized 3D (`unit_sphere`, d=384, destroys absolute metric scale)
  3. Visual-Physical Decoupling Ablations (at 210k, matched capacity & budget):
       - BiContact Zero-RGB (Ours, vis_rgb_dim=0)
       - Entangled RGB+Force (vis_rgb_dim=24)
       - Entangled RGB+Force + Strong Color/Texture DR (vis_rgb_dim=24, aggressive training DR)
  4. Zero-Shot Legacy 1x Baseline:
       - Original 1.98M 12-family checkpoint (`franka_world_model_best.pt`) evaluated zero-shot on identical OOD splits!

Evaluates EVERY model across:
  - val_seen, ood_ycb (Tier A), ood_mesh_proc (Tier B), ood_egl_clutter (Tier C)
  - Clutter-density breakdown (clean=0 vs moderate=1..3 vs dense=4..6)
  - Real-Posterior Probe->Execute evaluation (ZERO ground-truth phi leakage!)
  - Paired Intervention 1 (Fixed Physics, Swapped Texture/Clutter Color)
  - Paired Intervention 2 (Fixed Native YCB/GSO Texture, Swapped Hidden Physics)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from src.franka.franka_osc_env import PHI5_MAX, PHI5_MIN
from src.openworld.bicontact_openworld_model import (
    BiContactOpenWorldModel,
    batched_fps,
    compute_openworld_multitask_loss,
    count_parameters,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2

PHI_RANGE = (PHI5_MAX - PHI5_MIN).astype(np.float32)


def load_split_npz(split_dir: Path, max_n: Optional[int] = None) -> Dict[str, np.ndarray]:
    files = sorted(glob.glob(str(split_dir / "*.npz")))
    if not files and split_dir.is_file():
        files = [str(split_dir)]
    assert files, f"No .npz files found under {split_dir}"
    keys = [
        "target_pc", "clutter_pc", "clutter_mask", "action14", "action10",
        "phi5_norm", "active_mask", "tau16_norm", "risk_5d", "vis_rgb24",
        "vis_rgb24_corr", "vis_ratio", "backfilled", "n_clutter", "action_idx", "asset_idx", "pair_kind_id",
    ]
    buf: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    tot = 0
    for f in files:
        d = np.load(f)
        n = len(d["risk_5d"])
        take = n if max_n is None else min(n, max_n - tot)
        if take <= 0:
            break
        for k in keys:
            assert k in d, f"Missing required key `{k}` in {f}"
            buf[k].append(d[k][:take])
        tot += take
    return {k: np.concatenate(buf[k], axis=0) for k in keys}


@torch.no_grad()
def attach_fps_cache(data: Dict[str, np.ndarray], device: torch.device, batch_size: int = 2048) -> None:
    """Precompute exact deterministic FPS anchor indices ONCE on GPU (100% bit-for-bit identical to on-the-fly FPS!)."""
    N = len(data["risk_5d"])
    t_idx_l, c_idx_l, c_val_l, m_idx_l, m_val_l = [], [], [], [], []
    for i in range(0, N, batch_size):
        sl = slice(i, min(i + batch_size, N))
        tp = torch.from_numpy(data["target_pc"][sl].astype(np.float32)).to(device) * 10.0
        cp = torch.from_numpy(data["clutter_pc"][sl].astype(np.float32)).to(device) * 10.0
        cm = torch.from_numpy(data["clutter_mask"][sl].astype(np.float32)).to(device)
        ti, _ = batched_fps(tp, 64)
        ci, cv = batched_fps(cp, 32, valid_mask=cm)
        all_xyz = torch.cat([tp, cp], dim=1)
        all_m = torch.cat([torch.ones((tp.shape[0], tp.shape[1]), device=device, dtype=cm.dtype), cm], dim=1)
        mi, mv = batched_fps(all_xyz, 96, valid_mask=all_m)
        t_idx_l.append(ti.to(torch.int16).cpu().numpy())
        c_idx_l.append(ci.to(torch.int16).cpu().numpy())
        c_val_l.append(cv.cpu().numpy())
        m_idx_l.append(mi.to(torch.int16).cpu().numpy())
        m_val_l.append(mv.cpu().numpy())
    data["fps_t_idx"] = np.concatenate(t_idx_l, axis=0)
    data["fps_c_idx"] = np.concatenate(c_idx_l, axis=0)
    data["fps_c_val"] = np.concatenate(c_val_l, axis=0)
    data["fps_m_idx"] = np.concatenate(m_idx_l, axis=0)
    data["fps_m_val"] = np.concatenate(m_val_l, axis=0)


def _slice_fps_cache(data: Dict[str, np.ndarray], idx_or_sl: Any, device: torch.device) -> Optional[Dict[str, torch.Tensor]]:
    if "fps_t_idx" not in data:
        return None
    return {
        "t_idx": torch.from_numpy(data["fps_t_idx"][idx_or_sl]).to(device, non_blocking=True),
        "c_idx": torch.from_numpy(data["fps_c_idx"][idx_or_sl]).to(device, non_blocking=True),
        "c_val": torch.from_numpy(data["fps_c_val"][idx_or_sl]).to(device, non_blocking=True),
        "m_idx": torch.from_numpy(data["fps_m_idx"][idx_or_sl]).to(device, non_blocking=True),
        "m_val": torch.from_numpy(data["fps_m_val"][idx_or_sl]).to(device, non_blocking=True),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(probs), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return float(ece)


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def augment_vis_rgb_dr(vis: torch.Tensor) -> torch.Tensor:
    """Physically bounded color/texture/illumination DR strictly preserving valid feature ranges."""
    B = vis.shape[0]
    v = vis.clone()
    # 35% independent target texture swap + 35% independent clutter RGB swap
    swap_t = torch.rand(B, device=v.device) < 0.35
    if swap_t.any():
        perm_t = torch.randperm(B, device=v.device)
        v[swap_t, :18] = v[perm_t][swap_t, :18]
    swap_c = torch.rand(B, device=v.device) < 0.35
    if swap_c.any():
        perm_c = torch.randperm(B, device=v.device)
        v[swap_c, 18:24] = v[perm_c][swap_c, 18:24]
    # Bounded brightness/contrast + hue rotation + bounded roughness/metallic jitter
    scale = torch.empty((B, 1), device=v.device).uniform_(0.55, 1.45)
    shift = torch.empty((B, 3), device=v.device).uniform_(-0.22, 0.22)
    v[:, :3] = (v[:, :3] * scale + shift).clamp(0.02, 0.98)
    v[:, 3:11] = (v[:, 3:11] + torch.randn((B, 8), device=v.device) * 0.14).clamp(0.0, 1.0)
    ang = torch.empty((B, 1), device=v.device).uniform_(-math.pi, math.pi)
    ca, sa = torch.cos(ang), torch.sin(ang)
    hc, hs = v[:, 11:12], v[:, 12:13]
    v[:, 11:12] = (hc * ca - hs * sa).clamp(-1.0, 1.0)
    v[:, 12:13] = (hc * sa + hs * ca).clamp(-1.0, 1.0)
    v[:, 13:17] = (v[:, 13:17] + torch.randn((B, 4), device=v.device) * 0.18).clamp(0.0, 1.0)
    v[:, 17] = (v[:, 0] - v[:, 2]).clamp(-1.0, 1.0)
    v[:, 18:24] = (v[:, 18:24] + torch.randn((B, 6), device=v.device) * 0.20).clamp(0.0, 1.0)
    return v


def sample_train_beliefs(phi_true: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Simulate diverse belief states from broad prior (sig~0.35) to sharp post-probe posterior (sig~0.04)."""
    B, D = phi_true.shape
    device = phi_true.device
    u = torch.rand((B, 1), device=device)
    # 35% uninformative broad prior, 65% informed posterior with realistic heteroscedastic spread
    is_prior = (u < 0.35).float()
    sig_post = torch.empty((B, D), device=device).uniform_(0.035, 0.20)
    sig_prior = torch.empty((B, D), device=device).uniform_(0.28, 0.40)
    sig = is_prior * sig_prior + (1.0 - is_prior) * sig_post
    bel_post = (phi_true + torch.randn_like(phi_true) * sig_post).clamp(-0.05, 1.05)
    bel_prior = torch.full_like(phi_true, 0.50) + torch.randn_like(phi_true) * 0.08
    bel = is_prior * bel_prior + (1.0 - is_prior) * bel_post
    return bel, sig


def _fit_platt_ab(logits_t: torch.Tensor, labels_t: torch.Tensor) -> Tuple[float, float]:
    """Fit 2-parameter Platt calibration (a * logit + b) via L-BFGS to fix weighted-BCE slope AND intercept bias!"""
    a = torch.ones(1, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.25, max_iter=60)
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a.clamp(0.15, 4.0) * logits_t + b, labels_t)
        loss.backward()
        return loss
    opt.step(closure)
    return round(float(a.clamp(0.15, 4.0).item()), 4), round(float(b.item()), 4)


@torch.no_grad()
def fit_platt_calibration(
    model: BiContactOpenWorldModel,
    val_paired_probe_exec: Dict[str, np.ndarray],
    device: torch.device,
    vis_key: str = "vis_rgb24",
    batch_size: int = 256,
) -> Dict[str, float]:
    """Fit separate 2-param Platt calibration (a, b) for BOTH real-probe posteriors AND prior on seen val_paired!"""
    model.eval()
    M = len(val_paired_probe_exec["risk_5d"])
    ev, od = np.arange(0, M, 2), np.arange(1, M, 2)
    l_post, l_prior, labels_all = [], [], []
    for i in range(0, len(ev), batch_size):
        ie, io = ev[i : i + batch_size], od[i : i + batch_size]
        tpc_e = torch.from_numpy(val_paired_probe_exec["target_pc"][ie].astype(np.float32)).to(device)
        cpc_e = torch.from_numpy(val_paired_probe_exec["clutter_pc"][ie].astype(np.float32)).to(device)
        cm_e = torch.from_numpy(val_paired_probe_exec["clutter_mask"][ie].astype(np.float32)).to(device)
        act_e = torch.from_numpy(val_paired_probe_exec["action14"][ie]).to(device)
        tau_e = torch.from_numpy(val_paired_probe_exec["tau16_norm"][ie]).to(device)
        vis_e = torch.from_numpy(val_paired_probe_exec[vis_key][ie]).to(device) if model.vis_rgb_dim > 0 else None

        tpc_o = torch.from_numpy(val_paired_probe_exec["target_pc"][io].astype(np.float32)).to(device)
        cpc_o = torch.from_numpy(val_paired_probe_exec["clutter_pc"][io].astype(np.float32)).to(device)
        cm_o = torch.from_numpy(val_paired_probe_exec["clutter_mask"][io].astype(np.float32)).to(device)
        act_o = torch.from_numpy(val_paired_probe_exec["action14"][io]).to(device)
        vis_o = torch.from_numpy(val_paired_probe_exec[vis_key][io]).to(device) if model.vis_rgb_dim > 0 else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pm, ps = model.infer_inverse(tpc_e, cpc_e, cm_e, act_e, tau_e, vis_rgb=vis_e)
            rl_post = model.predict_risk(tpc_o, cpc_o, cm_o, act_o, pm, ps, vis_rgb=vis_o)[:, 0]
            rl_prior = model.predict_risk(
                tpc_o, cpc_o, cm_o, act_o,
                torch.full_like(pm, 0.50), torch.full_like(ps, 0.35), vis_rgb=vis_o
            )[:, 0]
        l_post.append(rl_post.float().cpu())
        l_prior.append(rl_prior.float().cpu())
        labels_all.append(torch.from_numpy(val_paired_probe_exec["risk_5d"][io, 0]))
    lt_post = torch.cat(l_post, dim=0)
    lt_prior = torch.cat(l_prior, dim=0)
    y_t = torch.cat(labels_all, dim=0)
    with torch.enable_grad():
        a_p, b_p = _fit_platt_ab(lt_post, y_t)
        a_0, b_0 = _fit_platt_ab(lt_prior, y_t)
    return {"a": a_p, "b": b_p, "a_prior": a_0, "b_prior": b_0}


def train_one_model(
    run_name: str,
    train_data: Dict[str, np.ndarray],
    val_data: Dict[str, np.ndarray],
    val_paired: Dict[str, np.ndarray],
    train_indices: np.ndarray,
    model_kwargs: Dict[str, Any],
    epochs: int,
    batch_size: int,
    lr: float,
    rgb_dr: bool,
    vis_key: str,
    pos_weights: torch.Tensor,
    device: torch.device,
    ckpt_dir: Path,
    manifest_sha: str,
    seed: int = 42,
) -> Tuple[BiContactOpenWorldModel, Dict[str, float], Dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BiContactOpenWorldModel(**model_kwargs).to(device)
    n_params = count_parameters(model)
    n_train = len(train_indices)

    ckpt_path = ckpt_dir / f"{run_name}.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        tm = ck.get("train_meta", {})
        if (
            tm.get("manifest_sha") == manifest_sha
            and tm.get("n_train") == int(n_train)
            and tm.get("seed") == int(seed)
            and tm.get("vis_key") == vis_key
            and tm.get("rgb_dr") == bool(rgb_dr)
            and "platt_cal" in ck
        ):
            model.load_state_dict(ck["state_dict"])
            cal = ck["platt_cal"]
            print(f"[RESUME CKPT] {run_name} ({n_params/1e6:.2f}M, a={cal['a']:.2f}, b={cal['b']:+.2f}) loaded!", flush=True)
            return model, cal, tm

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(40, int(0.06 * total_steps))
    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    best_val_loss = 1e9
    best_state = None
    t0 = time.time()
    rng = np.random.default_rng(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_indices)
        tr_loss = 0.0
        n_batches = 0
        for bi in range(0, n_train, batch_size):
            idx = perm[bi : bi + batch_size]
            if len(idx) < 8:
                continue
            tpc = torch.from_numpy(train_data["target_pc"][idx].astype(np.float32)).to(device, non_blocking=True)
            cpc = torch.from_numpy(train_data["clutter_pc"][idx].astype(np.float32)).to(device, non_blocking=True)
            cm = torch.from_numpy(train_data["clutter_mask"][idx].astype(np.float32)).to(device, non_blocking=True)
            act = torch.from_numpy(train_data["action14"][idx]).to(device, non_blocking=True)
            phi = torch.from_numpy(train_data["phi5_norm"][idx]).to(device, non_blocking=True)
            am = torch.from_numpy(train_data["active_mask"][idx]).to(device, non_blocking=True)
            tau = torch.from_numpy(train_data["tau16_norm"][idx]).to(device, non_blocking=True)
            r5 = torch.from_numpy(train_data["risk_5d"][idx]).to(device, non_blocking=True)
            vis = None
            if model.vis_rgb_dim > 0:
                vis = torch.from_numpy(train_data[vis_key][idx]).to(device, non_blocking=True)
                if rgb_dr:
                    vis = augment_vis_rgb_dr(vis)

            bel, sig = sample_train_beliefs(phi)
            fc = _slice_fps_cache(train_data, idx, device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_all(tpc, cpc, cm, act, phi, tau, bel, sig, vis_rgb=vis, fps_cache=fc)
            loss, _ = compute_openworld_multitask_loss(out, phi, am, tau, r5, pos_weights=pos_weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_batches += 1

        # Evaluate val_seen EVERY epoch for clean early-stopping & convergence tracking!
        if True:
            model.eval()
            val_loss = val_fwd = val_inv = val_rsk = 0.0
            vn = 0
            with torch.no_grad():
                Nv = len(val_data["risk_5d"])
                for vi in range(0, Nv, 512):
                    sl = slice(vi, min(vi + 512, Nv))
                    tpc = torch.from_numpy(val_data["target_pc"][sl].astype(np.float32)).to(device)
                    cpc = torch.from_numpy(val_data["clutter_pc"][sl].astype(np.float32)).to(device)
                    cm = torch.from_numpy(val_data["clutter_mask"][sl].astype(np.float32)).to(device)
                    act = torch.from_numpy(val_data["action14"][sl]).to(device)
                    phi = torch.from_numpy(val_data["phi5_norm"][sl]).to(device)
                    am = torch.from_numpy(val_data["active_mask"][sl]).to(device)
                    tau = torch.from_numpy(val_data["tau16_norm"][sl]).to(device)
                    r5 = torch.from_numpy(val_data["risk_5d"][sl]).to(device)
                    vis = torch.from_numpy(val_data[vis_key][sl]).to(device) if model.vis_rgb_dim > 0 else None
                    bel = phi
                    sig = torch.full_like(phi, 0.10)
                    fc_v = _slice_fps_cache(val_data, sl, device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = model.forward_all(tpc, cpc, cm, act, phi, tau, bel, sig, vis_rgb=vis, fps_cache=fc_v)
                    vl, vst = compute_openworld_multitask_loss(out, phi, am, tau, r5, pos_weights=pos_weights)
                    val_loss += float(vl.item()); val_fwd += vst["loss_fwd"]; val_inv += vst["loss_inv"]; val_rsk += vst["loss_risk"]
                    vn += 1
            val_loss /= max(vn, 1); val_fwd /= max(vn, 1); val_inv /= max(vn, 1); val_rsk /= max(vn, 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, max(2, epochs // 3), max(3, 2 * epochs // 3), epochs):
                print(
                    f"  [{run_name}] ep {ep:3d}/{epochs} | tr={tr_loss/max(n_batches,1):.3f} | "
                    f"val={val_loss:.3f} [f={val_fwd:.3f} i={val_inv:.3f} r={val_rsk:.3f}] (best={best_val_loss:.3f}) | {time.time()-t0:.1f}s",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    cal = fit_platt_calibration(model, val_paired, device, vis_key=vis_key)
    train_meta = {
        "manifest_sha": manifest_sha,
        "seed": int(seed),
        "n_train": int(n_train),
        "params": int(n_params),
        "epochs": int(epochs),
        "total_steps": int(total_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "best_val_loss": round(best_val_loss, 4),
        "train_sec": round(time.time() - t0, 1),
        "rgb_dr": bool(rgb_dr),
        "vis_key": vis_key,
        "model_kwargs": model_kwargs,
    }
    torch.save({"state_dict": model.state_dict(), "platt_cal": cal, "temp_cal": round(1.0 / max(cal["a"], 0.1), 3), "train_meta": train_meta}, ckpt_path)
    print(f"[SAVED] {run_name} ({n_params/1e6:.2f}M, n={n_train}, steps={total_steps}, a={cal['a']:.2f} b={cal['b']:+.2f}, {train_meta['train_sec']}s)", flush=True)
    return model, cal, train_meta


def _asset_clustered_ci(
    asset_ids: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> Tuple[float, float]:
    """95% bootstrap confidence interval clustered by unique 3D object asset_id (Codex #3 rigor!)."""
    uniq = np.unique(asset_ids)
    if len(uniq) < 4:
        return (float("nan"), float("nan"))
    by_a = {int(a): np.where(asset_ids == a)[0] for a in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_a[int(a)] for a in samp])
        v = safe_auroc(y_true[idx], y_score[idx])
        if math.isfinite(v):
            vals.append(v)
    if len(vals) < 10:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


@torch.no_grad()
def eval_standard_split(
    model: BiContactOpenWorldModel,
    data: Dict[str, np.ndarray],
    platt_cal: Dict[str, float],
    device: torch.device,
    vis_key: str = "vis_rgb24",
    swap_vis_rgb: bool = False,
    shared_bel_sig: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: int = 77,
) -> Dict[str, Any]:
    """Evaluate forward, inverse (with coverage), oracle-belief multi-mode risk, and clutter stratification.
    Uses STRICTLY SEPARATE RNG for texture swap + shared (bel, sig) so Zero-RGB drift is mathematically 0.00000!
    """
    model.eval()
    N = len(data["risk_5d"])

    vis_arr = data[vis_key].copy()
    if swap_vis_rgb:
        rng_swap = np.random.default_rng(seed + 9999)
        perm = rng_swap.permutation(N)
        vis_arr[:, :18] = data[vis_key][perm, :18]
        vis_arr[:, 18:24] = rng_swap.uniform(0.05, 0.95, size=(N, 6)).astype(np.float32)

    tau_preds, phi_means, phi_stds, risk_probs = [], [], [], []
    if shared_bel_sig is not None:
        bel_all, sig_all = shared_bel_sig
    else:
        rng_bel = np.random.default_rng(seed)
        sig_all = rng_bel.uniform(0.06, 0.14, size=data["phi5_norm"].shape).astype(np.float32)
        bel_all = np.clip(data["phi5_norm"] + rng_bel.normal(0.0, sig_all).astype(np.float32), -0.05, 1.05)

    for i in range(0, N, 512):
        sl = slice(i, min(i + 512, N))
        tpc = torch.from_numpy(data["target_pc"][sl].astype(np.float32)).to(device)
        cpc = torch.from_numpy(data["clutter_pc"][sl].astype(np.float32)).to(device)
        cm = torch.from_numpy(data["clutter_mask"][sl].astype(np.float32)).to(device)
        act = torch.from_numpy(data["action14"][sl]).to(device)
        phi = torch.from_numpy(data["phi5_norm"][sl]).to(device)
        tau = torch.from_numpy(data["tau16_norm"][sl]).to(device)
        bel = torch.from_numpy(bel_all[sl]).to(device)
        sig = torch.from_numpy(sig_all[sl]).to(device)
        vis = torch.from_numpy(vis_arr[sl]).to(device) if model.vis_rgb_dim > 0 else None
        fc_e = _slice_fps_cache(data, sl, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_all(tpc, cpc, cm, act, phi, tau, bel, sig, vis_rgb=vis, fps_cache=fc_e)
        tau_preds.append(out["tau_pred"].float().cpu().numpy())
        phi_means.append(out["phi_mean"].float().cpu().numpy())
        phi_stds.append(torch.exp(0.5 * out["phi_logvar"].float()).cpu().numpy())
        rp = torch.sigmoid(out["risk_logits"].float() * platt_cal["a"] + platt_cal["b"]).cpu().numpy()
        risk_probs.append(rp)

    tau_p = np.concatenate(tau_preds, axis=0)
    phi_m = np.concatenate(phi_means, axis=0)
    phi_s = np.concatenate(phi_stds, axis=0)
    r_p = np.concatenate(risk_probs, axis=0)

    tau_gt = data["tau16_norm"]
    phi_gt = data["phi5_norm"]
    am = data["active_mask"] > 0.5
    r_gt = data["risk_5d"]

    fwd_mae = float(np.abs(tau_p - tau_gt).mean())
    err_n = np.abs(phi_m - phi_gt)
    inv_mae_norm = float(err_n[am].mean())
    mass_m = am[:, 0]
    mass_mae_kg = float((err_n[mass_m, 0] * PHI_RANGE[0]).mean()) if mass_m.any() else float("nan")
    fric_mae = float((err_n[mass_m, 2] * PHI_RANGE[2]).mean()) if mass_m.any() else float("nan")
    crush_mae_n = float((err_n[mass_m, 3] * PHI_RANGE[3]).mean()) if mass_m.any() else float("nan")
    art_m = am[:, 4]
    damp_mae = float(err_n[art_m, 4].mean()) if art_m.any() else float("nan")

    # 90% empirical Gaussian coverage (|err| <= 1.645 * std) on active dims
    cov90 = float((err_n[am] <= 1.645 * phi_s[am]).mean())
    nll_inv = float((0.5 * (((phi_m - phi_gt) ** 2) / (phi_s ** 2 + 1e-6) + 2.0 * np.log(phi_s + 1e-6)))[am].mean())

    # Risk metrics (union + 4 individual failure modes!)
    auroc_any = safe_auroc(r_gt[:, 0], r_p[:, 0])
    ci_lo, ci_hi = _asset_clustered_ci(data["asset_idx"], r_gt[:, 0], r_p[:, 0])
    f1_any = float(f1_score(r_gt[:, 0] > 0.5, r_p[:, 0] >= 0.5, zero_division=0))
    ece_any = compute_ece(r_p[:, 0], r_gt[:, 0])
    brier_any = float(np.mean((r_p[:, 0] - r_gt[:, 0]) ** 2))
    mode_aurocs = {
        "neighbor": round(safe_auroc(r_gt[:, 1], r_p[:, 1]), 4),
        "tip_drop": round(safe_auroc(r_gt[:, 2], r_p[:, 2]), 4),
        "wall_crush": round(safe_auroc(r_gt[:, 3], r_p[:, 3]), 4),
        "collision_stall": round(safe_auroc(r_gt[:, 4], r_p[:, 4]), 4),
    }

    # Clutter-density stratification!
    nc = data["n_clutter"]
    by_clutter = {}
    for cname, mask in [("clean_0", nc == 0), ("moderate_1_3", (nc >= 1) & (nc <= 3)), ("dense_4_6", nc >= 4)]:
        if mask.sum() >= 30:
            by_clutter[cname] = {
                "n": int(mask.sum()),
                "risk_auroc": round(safe_auroc(r_gt[mask, 0], r_p[mask, 0]), 4),
                "fwd_mae": round(float(np.abs(tau_p[mask] - tau_gt[mask]).mean()), 4),
                "mass_mae_kg": round(float((err_n[mask & mass_m, 0] * PHI_RANGE[0]).mean()), 4) if (mask & mass_m).any() else None,
            }

    return {
        "n": int(N),
        "fwd_mae": round(fwd_mae, 4),
        "inv_mae_norm": round(inv_mae_norm, 4),
        "mass_mae_kg": round(mass_mae_kg, 4),
        "friction_mae": round(fric_mae, 4),
        "crush_mae_n": round(crush_mae_n, 4),
        "damp_mae": round(damp_mae, 4),
        "inv_cov90": round(cov90, 4),
        "inv_nll": round(nll_inv, 4),
        "risk_auroc": round(auroc_any, 4),
        "risk_auroc_ci95_asset": [ci_lo, ci_hi],
        "risk_f1": round(f1_any, 4),
        "risk_ece": round(ece_any, 4),
        "risk_brier": round(brier_any, 4),
        "mode_aurocs": mode_aurocs,
        "by_clutter": by_clutter,
        "_raw_risk_p": r_p[:, 0],
        "_raw_mass_hat": phi_m[:, 0] * PHI_RANGE[0] + PHI5_MIN[0],
    }


@torch.no_grad()
def eval_real_probe_posterior(
    model: BiContactOpenWorldModel,
    paired_probe_exec: Dict[str, np.ndarray],
    platt_cal: Dict[str, float],
    device: torch.device,
    vis_key: str = "vis_rgb24",
) -> Dict[str, Any]:
    """Codex #1/#3 Real-Posterior Validation (ZERO ground-truth phi leakage!):
    1. Run model.infer_inverse on real micro-probe observation (even indices)
    2. Feed ONLY that inferred (phi_post, sig_post) into model.predict_risk for post-probe action (odd indices)
    3. Compare directly against hidden-probe prior (separately Platt-calibrated on seen val_paired!)
    """
    model.eval()
    M = len(paired_probe_exec["risk_5d"])
    even = np.arange(0, M, 2)
    odd = np.arange(1, M, 2)

    def _run_batch(sl_idx: np.ndarray, fn_mode: str, bel_in=None, sig_in=None, a_cal: float = 1.0, b_cal: float = 0.0):
        outs = []
        for i in range(0, len(sl_idx), 256):
            idx = sl_idx[i : i + 256]
            tpc = torch.from_numpy(paired_probe_exec["target_pc"][idx].astype(np.float32)).to(device)
            cpc = torch.from_numpy(paired_probe_exec["clutter_pc"][idx].astype(np.float32)).to(device)
            cm = torch.from_numpy(paired_probe_exec["clutter_mask"][idx].astype(np.float32)).to(device)
            act = torch.from_numpy(paired_probe_exec["action14"][idx]).to(device)
            vis = torch.from_numpy(paired_probe_exec[vis_key][idx]).to(device) if model.vis_rgb_dim > 0 else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if fn_mode == "inv":
                    tau = torch.from_numpy(paired_probe_exec["tau16_norm"][idx]).to(device)
                    pm, ps = model.infer_inverse(tpc, cpc, cm, act, tau, vis_rgb=vis)
                    outs.append((pm.float().cpu().numpy(), ps.float().cpu().numpy()))
                else:
                    b = torch.from_numpy(bel_in[i : i + 256]).to(device)
                    s = torch.from_numpy(sig_in[i : i + 256]).to(device)
                    rl = model.predict_risk(tpc, cpc, cm, act, b, s, vis_rgb=vis)[:, 0]
                    outs.append(torch.sigmoid(rl.float() * a_cal + b_cal).cpu().numpy())
        if fn_mode == "inv":
            return np.concatenate([o[0] for o in outs], 0), np.concatenate([o[1] for o in outs], 0)
        return np.concatenate(outs, 0)

    phi_post, sig_post = _run_batch(even, "inv")
    phi_gt = paired_probe_exec["phi5_norm"][odd]
    r_gt = paired_probe_exec["risk_5d"][odd, 0]

    p_post = _run_batch(odd, "risk", bel_in=phi_post, sig_in=sig_post, a_cal=platt_cal["a"], b_cal=platt_cal["b"])
    p_prior = _run_batch(
        odd, "risk",
        bel_in=np.full_like(phi_post, 0.50, dtype=np.float32),
        sig_in=np.full_like(sig_post, 0.35, dtype=np.float32),
        a_cal=platt_cal["a_prior"], b_cal=platt_cal["b_prior"],
    )

    mass_err_kg = np.abs(phi_post[:, 0] - phi_gt[:, 0]) * PHI_RANGE[0]
    mass_cov90 = float((np.abs(phi_post[:, 0] - phi_gt[:, 0]) <= 1.645 * sig_post[:, 0]).mean())
    ci_lo, ci_hi = _asset_clustered_ci(paired_probe_exec["asset_idx"][odd], r_gt, p_post)
    return {
        "n_pairs": int(len(even)),
        "real_post_mass_mae_kg": round(float(mass_err_kg.mean()), 4),
        "real_post_mass_cov90": round(mass_cov90, 4),
        "hidden_probe_prior_auroc": round(safe_auroc(r_gt, p_prior), 4),
        "real_post_risk_auroc": round(safe_auroc(r_gt, p_post), 4),
        "real_post_risk_auroc_ci95_asset": [ci_lo, ci_hi],
        "auroc_gain_from_real_probe": round(safe_auroc(r_gt, p_post) - safe_auroc(r_gt, p_prior), 4),
        "hidden_probe_prior_ece": round(compute_ece(p_prior, r_gt), 4),
        "real_post_ece": round(compute_ece(p_post, r_gt), 4),
        "real_post_brier": round(float(np.mean((p_post - r_gt) ** 2)), 4),
    }


@torch.no_grad()
def eval_paired_phys_swap(
    model: BiContactOpenWorldModel,
    paired_phys_swap: Dict[str, np.ndarray],
    platt_cal: Dict[str, float],
    device: torch.device,
    vis_key: str = "vis_rgb24",
) -> Dict[str, Any]:
    """Paired Intervention 2: IDENTICAL native YCB/GSO object, point cloud & texture, SWAPPED hidden physics!
    Reports overall + separate Mass-Only Swap (pair_kind_id=2) and Compound Physics Swap (pair_kind_id=3)!
    """
    model.eval()
    M = len(paired_phys_swap["risk_5d"])
    res = eval_standard_split(model, paired_phys_swap, platt_cal, device, vis_key=vis_key, swap_vis_rgb=False)
    m_hat = res["_raw_mass_hat"]
    m_gt = paired_phys_swap["phi5_norm"][:, 0] * PHI_RANGE[0] + PHI5_MIN[0]
    pk = paired_phys_swap.get("pair_kind_id", np.full(M, 3))

    def _sub_metrics(pair_mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(pair_mask):
            return {}
        ml_h, mh_h = m_hat[0::2][pair_mask], m_hat[1::2][pair_mask]
        ml_g, mh_g = m_gt[0::2][pair_mask], m_gt[1::2][pair_mask]
        mae = float(0.5 * (np.abs(ml_h - ml_g).mean() + np.abs(mh_h - mh_g).mean()))
        rank_acc = float((mh_h > ml_h).mean())
        d_rec = float(np.mean((mh_h - ml_h) / np.maximum(mh_g - ml_g, 0.1)))
        return {
            "n_pairs": int(pair_mask.sum()),
            "mass_mae_kg": round(mae, 4),
            "pair_rank_acc": round(rank_acc, 4),
            "delta_mass_recovery": round(d_rec, 4),
        }

    pk_pair = pk[0::2]
    all_m = _sub_metrics(np.ones(M // 2, dtype=bool))
    return {
        "n_pairs": int(M // 2),
        "phys_swap_mass_mae_kg": all_m["mass_mae_kg"],
        "phys_swap_pair_rank_acc": all_m["pair_rank_acc"],
        "phys_swap_delta_mass_recovery": all_m["delta_mass_recovery"],
        "phys_swap_risk_auroc": res["risk_auroc"],
        "phys_swap_fwd_mae": res["fwd_mae"],
        "mass_only_swap": _sub_metrics(pk_pair == 2),
        "compound_swap": _sub_metrics(pk_pair == 3),
    }


@torch.no_grad()
def eval_legacy_1x_baseline(
    legacy_ckpt: Path,
    splits: Dict[str, Dict[str, np.ndarray]],
    paired_probe_exec: Dict[str, np.ndarray],
    paired_phys_swap: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-shot evaluation of our original 1.98M 12-family checkpoint (`franka_world_model_best.pt`) on 10x OOD!"""
    if not legacy_ckpt.exists():
        return {"error": f"Missing {legacy_ckpt}"}
    ck = torch.load(legacy_ckpt, map_location=device, weights_only=False)
    sd = ck["model"] if "model" in ck else (ck["model_state"] if "model_state" in ck else (ck["state_dict"] if "state_dict" in ck else ck))
    leg_temp = float(ck.get("temperature", 1.0))
    m = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()

    out_all: Dict[str, Any] = {"params": count_parameters(m), "n_train": 16000, "temperature": leg_temp}
    rng = np.random.default_rng(77)
    for sp_name, data in splits.items():
        N = len(data["risk_5d"])
        sig_all = rng.uniform(0.06, 0.14, size=data["phi5_norm"].shape).astype(np.float32)
        bel_all = np.clip(data["phi5_norm"] + rng.normal(0.0, sig_all).astype(np.float32), -0.05, 1.05)
        tp_l, pm_l, rp_l = [], [], []
        for i in range(0, N, 512):
            sl = slice(i, min(i + 512, N))
            pc = torch.from_numpy(data["target_pc"][sl].astype(np.float32)).to(device)
            a10 = torch.from_numpy(data["action10"][sl]).to(device)
            phi = torch.from_numpy(data["phi5_norm"][sl]).to(device)
            tau = torch.from_numpy(data["tau16_norm"][sl]).to(device)
            bel = torch.from_numpy(bel_all[sl]).to(device)
            sig = torch.from_numpy(sig_all[sl]).to(device)
            o = m.forward_all(pc, a10, phi, tau, bel, sig)
            tp_l.append(o["tau_pred"].float().cpu().numpy())
            pm_l.append(o["phi_mean"].float().cpu().numpy())
            rp_l.append(torch.sigmoid(o["risk_logit"].float() / leg_temp).cpu().numpy())
        tau_p = np.concatenate(tp_l, 0)
        phi_m = np.concatenate(pm_l, 0)
        r_p = np.concatenate(rp_l, 0)
        am = data["active_mask"] > 0.5
        mass_m = am[:, 0]
        r_gt = data["risk_5d"][:, 0]
        out_all[sp_name] = {
            "n": int(N),
            "fwd_mae": round(float(np.abs(tau_p - data["tau16_norm"]).mean()), 4),
            "mass_mae_kg": round(float((np.abs(phi_m[mass_m, 0] - data["phi5_norm"][mass_m, 0]) * PHI_RANGE[0]).mean()), 4),
            "risk_auroc": round(safe_auroc(r_gt, r_p), 4),
            "risk_ece": round(compute_ece(r_p, r_gt), 4),
            "risk_brier": round(float(np.mean((r_p - r_gt) ** 2)), 4),
        }

    # Legacy real-probe posterior eval
    M = len(paired_probe_exec["risk_5d"])
    ev, od = np.arange(0, M, 2), np.arange(1, M, 2)
    pc_e = torch.from_numpy(paired_probe_exec["target_pc"][ev].astype(np.float32)).to(device)
    a10_e = torch.from_numpy(paired_probe_exec["action10"][ev]).to(device)
    tau_e = torch.from_numpy(paired_probe_exec["tau16_norm"][ev]).to(device)
    h_e = m.encode(pc_e, a10_e)
    z_e = m.inverse_trunk(torch.cat([h_e, tau_e], dim=-1))
    pm_e = (torch.sigmoid(m.inverse_mean(z_e)) * 1.1 - 0.05)
    ps_e = torch.exp(0.5 * torch.clamp(m.inverse_logvar(z_e), -7.0, 0.5))
    pc_o = torch.from_numpy(paired_probe_exec["target_pc"][od].astype(np.float32)).to(device)
    a10_o = torch.from_numpy(paired_probe_exec["action10"][od]).to(device)
    h_o = m.encode(pc_o, a10_o)
    rp_o = torch.sigmoid(m.risk_head(torch.cat([h_o, pm_e, ps_e], dim=-1)).squeeze(-1) / leg_temp).cpu().numpy()
    pm_np = pm_e.cpu().numpy()
    out_all["real_probe_posterior"] = {
        "real_post_mass_mae_kg": round(float((np.abs(pm_np[:, 0] - paired_probe_exec["phi5_norm"][od, 0]) * PHI_RANGE[0]).mean()), 4),
        "real_post_risk_auroc": round(safe_auroc(paired_probe_exec["risk_5d"][od, 0], rp_o), 4),
        "real_post_ece": round(compute_ece(rp_o, paired_probe_exec["risk_5d"][od, 0]), 4),
    }
    return out_all


def run_full_eval(
    run_name: str,
    model: BiContactOpenWorldModel,
    platt_cal: Dict[str, float],
    train_meta: Dict[str, Any],
    eval_splits: Dict[str, Dict[str, np.ndarray]],
    paired_probe_exec: Dict[str, np.ndarray],
    paired_phys_swap: Dict[str, np.ndarray],
    device: torch.device,
    vis_key: str = "vis_rgb24",
) -> Dict[str, Any]:
    report: Dict[str, Any] = {"run_name": run_name, "platt_cal": platt_cal, "train_meta": train_meta, "splits_oracle_belief": {}}
    raw_orig: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    shared_bs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for sp_name, sp_data in eval_splits.items():
        rng_b = np.random.default_rng(77)
        sig_a = rng_b.uniform(0.06, 0.14, size=sp_data["phi5_norm"].shape).astype(np.float32)
        bel_a = np.clip(sp_data["phi5_norm"] + rng_b.normal(0.0, sig_a).astype(np.float32), -0.05, 1.05)
        shared_bs[sp_name] = (bel_a, sig_a)
        r = eval_standard_split(model, sp_data, platt_cal, device, vis_key=vis_key, swap_vis_rgb=False, shared_bel_sig=shared_bs[sp_name])
        raw_orig[sp_name] = (r.pop("_raw_risk_p"), r.pop("_raw_mass_hat"))
        report["splits_oracle_belief"][sp_name] = r
    report["splits"] = report["splits_oracle_belief"]

    # Paired Intervention 1: Texture & Clutter-Color Swap on ood_ycb + ood_mesh_proc (shared bel/sig -> Zero-RGB drift == 0.0!)
    tex_swap = {}
    for sp_name in ("ood_ycb", "ood_mesh_proc"):
        r_sw = eval_standard_split(model, eval_splits[sp_name], platt_cal, device, vis_key=vis_key, swap_vis_rgb=True, shared_bel_sig=shared_bs[sp_name])
        rp_sw = r_sw.pop("_raw_risk_p")
        mh_sw = r_sw.pop("_raw_mass_hat")
        rp_og, mh_og = raw_orig[sp_name]
        if model.vis_rgb_dim == 0:
            assert np.allclose(rp_og, rp_sw, atol=0.0), f"Zero-RGB invariance violated on {run_name}!"
            assert np.allclose(mh_og, mh_sw, atol=0.0), f"Zero-RGB inverse invariance violated on {run_name}!"
        tex_swap[sp_name] = {
            "risk_auroc_after_swap": r_sw["risk_auroc"],
            "mass_mae_kg_after_swap": r_sw["mass_mae_kg"],
            "risk_drift_abs": round(float(np.abs(rp_og - rp_sw).mean()), 5),
            "mass_drift_kg": round(float(np.abs(mh_og - mh_sw).mean()), 5),
            "risk_flip_rate": round(float(((rp_og >= 0.5) != (rp_sw >= 0.5)).mean()), 5),
        }
    report["intervention_1_texture_swap"] = tex_swap
    report["intervention_2_phys_swap"] = eval_paired_phys_swap(model, paired_phys_swap, platt_cal, device, vis_key=vis_key)
    report["real_probe_posterior"] = eval_real_probe_posterior(model, paired_probe_exec, platt_cal, device, vis_key=vis_key)

    ycb = report["splits"]["ood_ycb"]
    mp = report["splits"]["ood_mesh_proc"]
    egl = report["splits"]["ood_egl_clutter"]
    rp = report["real_probe_posterior"]
    ts = report["intervention_1_texture_swap"]["ood_ycb"]
    ps = report["intervention_2_phys_swap"]
    print(
        f"[EVAL {run_name:22s}] YCB(AUROC={ycb['risk_auroc']:.3f} mMAE={ycb['mass_mae_kg']:.3f}kg) | "
        f"MeshProc(AUROC={mp['risk_auroc']:.3f}) | EGL(AUROC={egl['risk_auroc']:.3f}) | "
        f"RealPost(AUROC={rp['real_post_risk_auroc']:.3f}, +{rp['auroc_gain_from_real_probe']:.3f}) | "
        f"TexDrift={ts['risk_drift_abs']:.4f} | PhysSwapRank={ps['phys_swap_pair_rank_acc']:.3f}",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=os.environ.get("SPR_WORK_DIR", "/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--data-dir", type=str, default="")
    ap.add_argument("--epochs-full", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    work_dir = Path(args.work_dir)
    data_dir = Path(args.data_dir) if args.data_dir else (work_dir / "data" / "openworld_250k")
    ds_summ = json.loads((data_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    manifest_sha = str(ds_summ.get("manifest_sha256", "unknown"))
    ckpt_dir = work_dir / "checkpoints" / "openworld_10x_v3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_path = work_dir / "results" / "openworld_10x_scaling_and_ablations.json"
    res_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== BiContact Open-World 10x Scaling & Decoupling Suite on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) ===", flush=True)

    t_load = time.time()
    train_data = load_split_npz(data_dir / "train_seen")
    val_data = load_split_npz(data_dir / "val_seen")
    eval_splits = {
        "val_seen": val_data,
        "ood_ycb": load_split_npz(data_dir / "ood_ycb"),
        "ood_mesh_proc": load_split_npz(data_dir / "ood_mesh_proc"),
        "ood_egl_clutter": load_split_npz(data_dir / "ood_egl_clutter"),
    }
    val_paired = load_split_npz(data_dir / "val_paired" / "probe_exec.npz")
    paired_probe_exec = load_split_npz(data_dir / "ood_paired" / "probe_exec.npz")
    paired_phys_swap = load_split_npz(data_dir / "ood_paired" / "phys_swap.npz")
    N_train_total = len(train_data["risk_5d"])
    t_fps = time.time()
    attach_fps_cache(train_data, device)
    for sp_d in eval_splits.values():
        attach_fps_cache(sp_d, device)
    print(f"Precomputed exact deterministic FPS caches on GPU in {time.time()-t_fps:.1f}s!", flush=True)
    print(
        f"Loaded ALL splits into RAM in {time.time()-t_load:.1f}s: "
        f"train={N_train_total}, val={len(val_data['risk_5d'])}, "
        f"ood_ycb={len(eval_splits['ood_ycb']['risk_5d'])}, "
        f"ood_mesh_proc={len(eval_splits['ood_mesh_proc']['risk_5d'])}, "
        f"ood_egl={len(eval_splits['ood_egl_clutter']['risk_5d'])}, "
        f"paired_probe={len(paired_probe_exec['risk_5d'])//2} pairs, "
        f"paired_phys={len(paired_phys_swap['risk_5d'])//2} pairs",
        flush=True,
    )

    # Assert OOD native & corr RGB columns are identical (zero leakage on OOD!)
    for ood_k in ("ood_ycb", "ood_mesh_proc", "ood_egl_clutter"):
        assert np.allclose(eval_splits[ood_k]["vis_rgb24"], eval_splits[ood_k]["vis_rgb24_corr"], atol=1e-5), f"OOD vis_rgb mismatch on {ood_k}"
    assert np.allclose(paired_probe_exec["vis_rgb24"], paired_probe_exec["vis_rgb24_corr"], atol=1e-5)
    assert np.allclose(paired_phys_swap["vis_rgb24"], paired_phys_swap["vis_rgb24_corr"], atol=1e-5)

    # Fix global class pos_weights ONCE across all scaling subsets so every run optimizes identical objective!
    pos_rates_full = np.clip(train_data["risk_5d"].mean(axis=0), 0.03, 0.85)
    fixed_pos_weights = torch.from_numpy(np.clip((1.0 - pos_rates_full) / pos_rates_full, 0.7, 5.0).astype(np.float32)).to(device)

    # Fixed nested permutation so 16k ⊂ 32k ⊂ 64k ⊂ 128k ⊂ 210k!
    rng_perm = np.random.default_rng(args.seed)
    master_perm = rng_perm.permutation(N_train_total)

    all_results: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_sha": manifest_sha,
        "n_train_total": int(N_train_total),
        "fixed_pos_weights": [round(float(x), 3) for x in fixed_pos_weights.cpu().tolist()],
        "legacy_1x_12fam": eval_legacy_1x_baseline(
            work_dir / "checkpoints" / "franka_world_model_best.pt",
            eval_splits, paired_probe_exec, paired_phys_swap, device,
        ),
        "runs": {},
    }
    print(
        f"[LEGACY 1x 12-Fam 1.98M Zero-Shot] YCB AUROC={all_results['legacy_1x_12fam'].get('ood_ycb',{}).get('risk_auroc')} | "
        f"MeshProc AUROC={all_results['legacy_1x_12fam'].get('ood_mesh_proc',{}).get('risk_auroc')} | "
        f"EGL AUROC={all_results['legacy_1x_12fam'].get('ood_egl_clutter',{}).get('risk_auroc')} | "
        f"RealPost AUROC={all_results['legacy_1x_12fam'].get('real_probe_posterior',{}).get('real_post_risk_auroc')}",
        flush=True,
    )

    # Experiment schedule: (run_name, n_sub, epochs, model_kwargs, rgb_dr, vis_key, seed)
    # Scaling curve includes fixed-budget iso-step control (`scale_16k_iso_steps` = ~8,200 steps matched to 210k!)
    schedule = [
        # --- 1. 10x Data Scaling Law (BiContact Zero-RGB Dual-Stream 5.17M) ---
        ("scale_16k_1x",          min(16000, N_train_total),  34, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("scale_16k_iso_steps",   min(16000, N_train_total), 180, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("scale_32k_2x",          min(32000, N_train_total),  26, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("scale_64k_4x",          min(64000, N_train_total),  20, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("scale_128k_8x",         min(128000, N_train_total), 16, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("bicontact_210k_dual384", N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        # Multi-seed verification on flagship model (3 independent seeds!)
        ("bicontact_210k_s102",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", 102),
        ("bicontact_210k_s202",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", 202),
        # --- 2. Architecture / Capacity / Metric-Geometry Ablations (at full 210k) ---
        ("ablate_dual256_2.4M",   N_train_total, args.epochs_full, dict(d_model=256, geometry_mode="dual_stream", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("ablate_merged_cloud",   N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="merged_cloud", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("ablate_target_only",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="target_only", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        ("ablate_unit_sphere",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="unit_sphere", vis_rgb_dim=0), False, "vis_rgb24", args.seed),
        # --- 3A. Primary Visual-Physical Decoupling (100% Pure Unaltered Native RGB!) ---
        ("ablate_entangled_native_rgb",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=24), False, "vis_rgb24", args.seed),
        ("ablate_entangled_native_rgb_dr", N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=24), True,  "vis_rgb24", args.seed),
        # --- 3B. Shortcut Stress Test (Kitchen Material-Correlated RGB!) ---
        ("ablate_entangled_corr_rgb",    N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=24), False, "vis_rgb24_corr", args.seed),
        ("ablate_entangled_corr_rgb_dr", N_train_total, args.epochs_full, dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=24), True,  "vis_rgb24_corr", args.seed),
    ]

    for run_name, n_sub, eps, mkw, rgb_dr, vkey, rseed in schedule:
        sub_idx = master_perm[:n_sub]
        model, platt_cal, tmeta = train_one_model(
            run_name, train_data, val_data, val_paired, sub_idx, mkw,
            epochs=eps, batch_size=args.batch_size, lr=args.lr,
            rgb_dr=rgb_dr, vis_key=vkey, pos_weights=fixed_pos_weights,
            device=device, ckpt_dir=ckpt_dir, manifest_sha=manifest_sha, seed=rseed,
        )
        rep = run_full_eval(
            run_name, model, platt_cal, tmeta, eval_splits, paired_probe_exec, paired_phys_swap, device, vis_key=vkey
        )
        all_results["runs"][run_name] = rep
        # Save incrementally after every single run so zero progress can ever be lost!
        res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    print(f"=== ALL 11 MODELS + LEGACY ZERO-SHOT COMPLETE -> {res_path} ===", flush=True)


if __name__ == "__main__":
    main()
