"""Train & Evaluate Real-Image RGB Decoupling Benchmark (DINOv2 ViT-L/14-reg4 & ResNet-50 vs BiContact Zero-RGB).

Codex Option A Step 3 Training & Statistical Evaluation Suite:
  - Identical 5.17M physical backbone (`BiContactOpenWorldModel`), identical 48k train rows,
    identical steps/epochs/LR/optimizer, identical seen validation checkpoint selection.
  - 12 runs parallelized across 4x RTX 4090:
      * Zero-RGB (`vis_rgb_dim=0`): 3 seeds (42, 102, 202)
      * Frozen DINOv2 ViT-L/14-reg4 (`vis_rgb_dim=2048`): Native, Native+Pixel-DR, Corr (70/30), Corr+Pixel-DR, Shuffled-RGB Control
      * Frozen ResNet-50 (`vis_rgb_dim=2048`): Native, Native+Pixel-DR, Corr (70/30), Corr+Pixel-DR
  - Evaluates offline on `val_seen`, `ood_ycb` (native / indep 50/50 / rev 30/70), `ood_mesh` (native / indep / rev),
    paired `B1-Img` (1,000 real material-swap pairs), paired `B2-Img` (1,000 identical-RGB physics-swap twins),
    plus asset-clustered paired bootstrap 95% CIs (2,000 resamples)!
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.franka.franka_osc_env import PHI5_MAX, PHI5_MIN
from src.openworld.bicontact_openworld_model import (
    BiContactOpenWorldModel,
    batched_fps,
    compute_openworld_multitask_loss,
    count_parameters,
)

PHI_RANGE = (PHI5_MAX - PHI5_MIN).astype(np.float32)


def _precompute_scene_fps(tpc: np.ndarray, cpc: np.ndarray, cm: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
    """Precompute exact deterministic FPS anchor indices once per unique scene on GPU."""
    N = len(tpc)
    t_idx_l, c_idx_l, c_val_l = [], [], []
    bs = 512
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(N, s + bs)
            tp = torch.from_numpy(tpc[s:e].astype(np.float32)).to(device) * 10.0
            cp = torch.from_numpy(cpc[s:e].astype(np.float32)).to(device) * 10.0
            m = torch.from_numpy(cm[s:e].astype(np.float32)).to(device)
            ti, _ = batched_fps(tp, 64, valid_mask=None)
            ci, cv = batched_fps(cp, 32, valid_mask=m)
            t_idx_l.append(ti.cpu())
            c_idx_l.append(ci.cpu())
            c_val_l.append(cv.cpu())
    return {
        "t_idx": torch.cat(t_idx_l, dim=0),
        "c_idx": torch.cat(c_idx_l, dim=0),
        "c_val": torch.cat(c_val_l, dim=0),
    }


def _fit_platt_1d(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Fit 2-parameter Platt temperature/bias strictly on val_seen via L-BFGS."""
    lg = torch.tensor(logits, dtype=torch.float32)
    yb = torch.tensor(labels, dtype=torch.float32)
    a = torch.tensor([1.0], requires_grad=True)
    b = torch.tensor([0.0], requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.25, max_iter=60)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lg * a + b, yb) + 1e-4 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.detach().clamp(0.15, 5.0).item()), float(b.detach().clamp(-4.0, 4.0).item())


def _build_scene_vis_matrix(
    split_data: Dict[str, Any],
    backbone: str,     # "none" | "dino" | "r50"
    view_key: str,     # "native" | "corr" | "indep" | "rev" | "dark_ood" | "light_ood"
    shuffle_seed: Optional[int] = None,
) -> Optional[np.ndarray]:
    if backbone == "none":
        return None
    arr = split_data[f"{backbone}_{view_key}"].astype(np.float32)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(len(arr))
        arr = arr[perm].copy()
    return arr


def _make_belief_inputs(
    phi5: torch.Tensor,
    mode: str,  # "train_mix" | "prior" | "true_post"
    rng_gen: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = phi5.shape[0]
    dev = phi5.device
    if mode == "prior":
        return torch.full((B, 5), 0.50, device=dev), torch.full((B, 5), 0.35, device=dev)
    if mode == "true_post":
        # Simulated post-probe belief: mass known closely, crush remains uncertain (matches 6.2N probe physics!)
        bel = phi5.clone()
        bel[:, 3] = 0.50
        sig = torch.tensor([0.06, 0.25, 0.25, 0.35, 0.35], device=dev).unsqueeze(0).expand(B, -1)
        return bel, sig
    # Training mix matching BiContact-210k: 35% prior, 45% noisy posterior, 20% tight mass-posterior
    u = torch.rand((B,), device=dev, generator=rng_gen)
    bel = torch.full((B, 5), 0.50, device=dev)
    sig = torch.full((B, 5), 0.35, device=dev)

    m_mid = (u >= 0.35) & (u < 0.80)
    if m_mid.any():
        k = int(m_mid.sum().item())
        s_vec = torch.empty((k, 5), device=dev).uniform_(0.04, 0.28, generator=rng_gen)
        noise = torch.randn((k, 5), device=dev, generator=rng_gen) * s_vec
        bel[m_mid] = (phi5[m_mid] + noise).clamp(-0.05, 1.05)
        sig[m_mid] = s_vec

    m_post = u >= 0.80
    if m_post.any():
        k = int(m_post.sum().item())
        s_vec = torch.tensor([0.05, 0.22, 0.22, 0.35, 0.35], device=dev).unsqueeze(0).expand(k, -1).clone()
        noise = torch.randn((k, 5), device=dev, generator=rng_gen) * s_vec
        b_tmp = (phi5[m_post] + noise).clamp(-0.05, 1.05)
        b_tmp[:, 3] = 0.50  # wall crush unobserved by safe probe!
        bel[m_post] = b_tmp
        sig[m_post] = s_vec
    return bel, sig


@torch.no_grad()
def eval_split_detailed(
    model: BiContactOpenWorldModel,
    split_data: Dict[str, Any],
    fps_cache: Dict[str, torch.Tensor],
    backbone: str,
    view_key: str,
    device: torch.device,
    shuffle_seed: Optional[int] = None,
    platt_cal: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate prior & posterior risk AUROC/Brier, inverse mass MAE, forward RMSE + per-row arrays for bootstrap."""
    model.eval()
    row_s = split_data["row_scene_idx"]
    tpc_s = split_data["target_pc"].astype(np.float32)
    cpc_s = split_data["clutter_pc"].astype(np.float32)
    cm_s = split_data["clutter_mask"].astype(np.float32)
    vis_s = _build_scene_vis_matrix(split_data, backbone, view_key, shuffle_seed=shuffle_seed)

    act14 = split_data["action14"]
    phi5 = split_data["phi5_norm"]
    tau16 = split_data["tau16_norm"]
    risk5 = split_data["risk_5d"]
    aidx = split_data["action_idx"]
    N = len(act14)

    prior_logits = np.empty((N,), dtype=np.float32)
    post_logits = np.empty((N,), dtype=np.float32)
    phi_pred = np.empty((N, 5), dtype=np.float32)
    tau_pred = np.empty((N, 16), dtype=np.float32)

    bs = 512
    for s in range(0, N, bs):
        e = min(N, s + bs)
        si = row_s[s:e]
        tp = torch.from_numpy(tpc_s[si]).to(device)
        cp = torch.from_numpy(cpc_s[si]).to(device)
        cm = torch.from_numpy(cm_s[si]).to(device)
        ac = torch.from_numpy(act14[s:e]).to(device)
        ph = torch.from_numpy(phi5[s:e]).to(device)
        ta = torch.from_numpy(tau16[s:e]).to(device)
        vi = torch.from_numpy(vis_s[si]).to(device) if vis_s is not None else None
        fc = {
            "t_idx": fps_cache["t_idx"][si].to(device),
            "c_idx": fps_cache["c_idx"][si].to(device),
            "c_val": fps_cache["c_val"][si].to(device),
        }
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(tp, cp, cm, ac, vis_rgb=vi, fps_cache=fc)
            tp_out = model.forward_head(torch.cat([h, ph], dim=-1))
            z_inv = model.inverse_trunk(torch.cat([h, ta], dim=-1))
            pm = torch.sigmoid(model.inverse_mean(z_inv)) * 1.1 - 0.05
            ps = torch.exp(0.5 * torch.clamp(model.inverse_logvar(z_inv), -6.2, 0.5))

            bel_pr, sig_pr = _make_belief_inputs(ph, "prior")
            lg_pr = model.risk_head(torch.cat([h, bel_pr, sig_pr], dim=-1))[:, 0]
            # Posterior risk using inferred belief from observed contact trace!
            lg_po = model.risk_head(torch.cat([h, pm, ps], dim=-1))[:, 0]

        prior_logits[s:e] = lg_pr.float().cpu().numpy()
        post_logits[s:e] = lg_po.float().cpu().numpy()
        phi_pred[s:e] = pm.float().cpu().numpy()
        tau_pred[s:e] = tp_out.float().cpu().numpy()

    y_risk = risk5[:, 0]
    a_pr = float(platt_cal["a_prior"]) if platt_cal else 1.0
    b_pr = float(platt_cal["b_prior"]) if platt_cal else 0.0
    a_po = float(platt_cal["a"]) if platt_cal else 1.0
    b_po = float(platt_cal["b"]) if platt_cal else 0.0

    p_prior = 1.0 / (1.0 + np.exp(-np.clip(prior_logits * a_pr + b_pr, -30, 30)))
    p_post = 1.0 / (1.0 + np.exp(-np.clip(post_logits * a_po + b_po, -30, 30)))

    mass_err_kg = np.abs(phi_pred[:, 0] - phi5[:, 0]) * PHI_RANGE[0]
    micro_mask = (aidx == 1)  # micro_lift probe rows!
    probe_mmae = float(mass_err_kg[micro_mask].mean()) if micro_mask.any() else float(mass_err_kg.mean())
    all_mmae = float(mass_err_kg.mean())
    fwd_rmse = float(np.sqrt(np.mean((tau_pred - tau16) ** 2)))

    auroc_prior = float(roc_auc_score(y_risk, p_prior)) if len(np.unique(y_risk)) > 1 else 0.5
    auroc_post = float(roc_auc_score(y_risk, p_post)) if len(np.unique(y_risk)) > 1 else 0.5
    brier_prior = float(np.mean((p_prior - y_risk) ** 2))
    brier_post = float(np.mean((p_post - y_risk) ** 2))

    return {
        "metrics": {
            "n_rows": int(N),
            "prior_auroc": round(auroc_prior, 4),
            "post_auroc": round(auroc_post, 4),
            "prior_brier": round(brier_prior, 4),
            "post_brier": round(brier_post, 4),
            "probe_mass_mae_kg": round(probe_mmae, 4),
            "all_mass_mae_kg": round(all_mmae, 4),
            "fwd_rmse": round(fwd_rmse, 4),
        },
        "arrays": {
            "prior_logits": prior_logits,
            "post_logits": post_logits,
            "p_prior": p_prior,
            "p_post": p_post,
            "mass_err_kg": mass_err_kg,
            "phi_pred_m": phi_pred[:, 0] * PHI_RANGE[0] + PHI5_MIN[0],
            "y_risk": y_risk,
            "micro_mask": micro_mask,
            "asset_ids": split_data["asset_id"][row_s],
        },
    }


@torch.no_grad()
def eval_b1_material_swap(
    model: BiContactOpenWorldModel,
    b1_data: Dict[str, Any],
    fps_b1: Dict[str, torch.Tensor],
    backbone: str,
    device: torch.device,
    shuffle_seed: Optional[int],
    platt_cal: Dict[str, float],
) -> Dict[str, Any]:
    """B1-Img Paired Visual Material Swap: Native vs Dark-OOD vs Light-OOD on IDENTICAL depth & physics."""
    r_nat = eval_split_detailed(model, b1_data, fps_b1, backbone, "native", device, shuffle_seed, platt_cal)["arrays"]
    r_dk = eval_split_detailed(model, b1_data, fps_b1, backbone, "dark_ood", device, shuffle_seed, platt_cal)["arrays"]
    r_lt = eval_split_detailed(model, b1_data, fps_b1, backbone, "light_ood", device, shuffle_seed, platt_cal)["arrays"]

    # Dark vs Light real material swap on full_lift rows (action_idx == 2) & probe mass on micro_lift (action_idx == 1)
    fl_m = ~r_nat["micro_mask"]
    ml_m = r_nat["micro_mask"]

    dk_lt_prior_drift = np.abs(r_dk["p_prior"][fl_m] - r_lt["p_prior"][fl_m])
    dk_lt_post_drift = np.abs(r_dk["p_post"][fl_m] - r_lt["p_post"][fl_m])
    dk_lt_flip_prior = ((r_dk["p_prior"][fl_m] >= 0.5) != (r_lt["p_prior"][fl_m] >= 0.5)).astype(np.float32)
    dk_lt_flip_post = ((r_dk["p_post"][fl_m] >= 0.5) != (r_lt["p_post"][fl_m] >= 0.5)).astype(np.float32)
    nat_sw_prior_drift = 0.5 * (np.abs(r_nat["p_prior"][fl_m] - r_dk["p_prior"][fl_m]) + np.abs(r_nat["p_prior"][fl_m] - r_lt["p_prior"][fl_m]))
    mass_drift_kg = np.abs(r_dk["phi_pred_m"][ml_m] - r_lt["phi_pred_m"][ml_m])

    return {
        "metrics": {
            "n_pairs": int(fl_m.sum()),
            "dark_vs_light_prior_risk_drift": round(float(dk_lt_prior_drift.mean()), 5),
            "dark_vs_light_post_risk_drift": round(float(dk_lt_post_drift.mean()), 5),
            "dark_vs_light_prior_flip_pct": round(float(dk_lt_flip_prior.mean()) * 100.0, 2),
            "dark_vs_light_post_flip_pct": round(float(dk_lt_flip_post.mean()) * 100.0, 2),
            "native_vs_swap_prior_risk_drift": round(float(nat_sw_prior_drift.mean()), 5),
            "probe_mass_drift_kg": round(float(mass_drift_kg.mean()), 5),
        },
        "arrays": {
            "dk_lt_prior_drift": dk_lt_prior_drift,
            "dk_lt_flip_prior": dk_lt_flip_prior,
            "mass_drift_kg": mass_drift_kg,
            "asset_ids_fl": r_nat["asset_ids"][fl_m],
        },
    }


@torch.no_grad()
def eval_b2_physics_swap(
    model: BiContactOpenWorldModel,
    b2_data: Dict[str, Any],
    fps_b2: Dict[str, torch.Tensor],
    backbone: str,
    device: torch.device,
    shuffle_seed: Optional[int],
    platt_cal: Dict[str, float],
) -> Dict[str, Any]:
    """B2-Img Paired Fixed-Image Physics Swap: Identical 224x224 RGB, Light-Fragile vs Heavy-Sturdy twins."""
    model.eval()
    row_s = b2_data["row_scene_idx"]
    tpc_s = b2_data["target_pc"].astype(np.float32)
    cpc_s = b2_data["clutter_pc"].astype(np.float32)
    cm_s = b2_data["clutter_mask"].astype(np.float32)
    vis_s = _build_scene_vis_matrix(b2_data, backbone, "native", shuffle_seed=shuffle_seed)

    act14 = b2_data["action14"]
    phi5 = b2_data["phi5_norm"]
    tau16 = b2_data["tau16_norm"]
    risk5 = b2_data["risk_5d"]
    aidx = b2_data["action_idx"]
    twin = b2_data["twin_id"]

    # Every B2 scene has 4 rows: [twin0_probe, twin0_exec, twin1_probe, twin1_exec]
    probe_idx = np.where(aidx == 1)[0]
    exec_idx = np.where(aidx == 2)[0]
    assert len(probe_idx) == len(exec_idx)

    N = len(probe_idx)
    p_prior_exec = np.empty((N,), dtype=np.float32)
    p_post_exec = np.empty((N,), dtype=np.float32)
    pred_mass_kg = np.empty((N,), dtype=np.float32)
    true_mass_kg = phi5[probe_idx, 0] * PHI_RANGE[0] + PHI5_MIN[0]
    y_exec = risk5[exec_idx, 0]

    a_pr, b_pr = float(platt_cal["a_prior"]), float(platt_cal["b_prior"])
    a_po, b_po = float(platt_cal["a"]), float(platt_cal["b"])

    bs = 512
    for s in range(0, N, bs):
        e = min(N, s + bs)
        pi = probe_idx[s:e]
        ei = exec_idx[s:e]
        si = row_s[pi]
        tp = torch.from_numpy(tpc_s[si]).to(device)
        cp = torch.from_numpy(cpc_s[si]).to(device)
        cm = torch.from_numpy(cm_s[si]).to(device)
        vi = torch.from_numpy(vis_s[si]).to(device) if vis_s is not None else None
        fc = {"t_idx": fps_b2["t_idx"][si].to(device), "c_idx": fps_b2["c_idx"][si].to(device), "c_val": fps_b2["c_val"][si].to(device)}

        ac_p = torch.from_numpy(act14[pi]).to(device)
        ta_p = torch.from_numpy(tau16[pi]).to(device)
        ac_e = torch.from_numpy(act14[ei]).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Infer posterior strictly from 6.2N micro-lift probe trace!
            hp = model.encode(tp, cp, cm, ac_p, vis_rgb=vi, fps_cache=fc)
            z_inv = model.inverse_trunk(torch.cat([hp, ta_p], dim=-1))
            pm = torch.sigmoid(model.inverse_mean(z_inv)) * 1.1 - 0.05
            ps = torch.exp(0.5 * torch.clamp(model.inverse_logvar(z_inv), -6.2, 0.5))

            # 2. Score full_lift execution risk BEFORE probe (prior) vs AFTER probe (posterior)!
            he = model.encode(tp, cp, cm, ac_e, vis_rgb=vi, fps_cache=fc)
            bel_pr = torch.full_like(pm, 0.50)
            sig_pr = torch.full_like(ps, 0.35)
            lg_pr = model.risk_head(torch.cat([he, bel_pr, sig_pr], dim=-1))[:, 0]
            lg_po = model.risk_head(torch.cat([he, pm, ps], dim=-1))[:, 0]

        p_prior_exec[s:e] = torch.sigmoid(lg_pr.float() * a_pr + b_pr).cpu().numpy()
        p_post_exec[s:e] = torch.sigmoid(lg_po.float() * a_po + b_po).cpu().numpy()
        pred_mass_kg[s:e] = (pm[:, 0].float().cpu().numpy() * PHI_RANGE[0] + PHI5_MIN[0])

    # Pairwise twin separation: Twin 0 (light) vs Twin 1 (heavy)
    m_t0 = pred_mass_kg[twin[probe_idx] == 0]
    m_t1 = pred_mass_kg[twin[probe_idx] == 1]
    t0_true = true_mass_kg[twin[probe_idx] == 0]
    t1_true = true_mass_kg[twin[probe_idx] == 1]
    twin_rank_acc = float(np.mean(m_t1 > m_t0))

    return {
        "metrics": {
            "n_twins": int(N // 2),
            "prior_exec_auroc": round(float(roc_auc_score(y_exec, p_prior_exec)), 4),
            "post_exec_auroc": round(float(roc_auc_score(y_exec, p_post_exec)), 4),
            "delta_auroc_from_probe": round(float(roc_auc_score(y_exec, p_post_exec) - roc_auc_score(y_exec, p_prior_exec)), 4),
            "probe_mass_mae_kg": round(float(np.mean(np.abs(pred_mass_kg - true_mass_kg))), 4),
            "twin_heavy_gt_light_acc": round(twin_rank_acc * 100.0, 2),
            "mean_pred_gap_kg": round(float(np.mean(m_t1 - m_t0)), 4),
            "mean_true_gap_kg": round(float(np.mean(t1_true - t0_true)), 4),
        }
    }


def _train_single_run(task: Tuple[Dict[str, Any], str, str, int, int, int]) -> Dict[str, Any]:
    spec, data_dir_str, ckpt_dir_str, gpu_id, epochs, batch_size = task
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    seed = int(spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    data_dir = Path(data_dir_str)
    ckpt_dir = Path(ckpt_dir_str)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_name = spec["name"]
    backbone = spec["backbone"]    # "none" | "dino" | "r50"
    train_view = spec["train_view"]  # "native" | "corr"
    use_dr = bool(spec["use_dr"])
    shuffle_rgb = bool(spec.get("shuffle_rgb", False))
    vis_dim = 0 if backbone == "none" else 2048

    t0 = time.perf_counter()
    tr = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=False)
    va = torch.load(data_dir / "val.pt", map_location="cpu", weights_only=False)
    ycb = torch.load(data_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(data_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    b1 = torch.load(data_dir / "b1.pt", map_location="cpu", weights_only=False)
    b2 = torch.load(data_dir / "b2.pt", map_location="cpu", weights_only=False)

    # Precompute FPS once per split on this GPU (~1s total!)
    fps_tr = _precompute_scene_fps(tr["target_pc"], tr["clutter_pc"], tr["clutter_mask"], device)
    fps_va = _precompute_scene_fps(va["target_pc"], va["clutter_pc"], va["clutter_mask"], device)
    fps_ycb = _precompute_scene_fps(ycb["target_pc"], ycb["clutter_pc"], ycb["clutter_mask"], device)
    fps_om = _precompute_scene_fps(om["target_pc"], om["clutter_pc"], om["clutter_mask"], device)
    fps_b1 = _precompute_scene_fps(b1["target_pc"], b1["clutter_pc"], b1["clutter_mask"], device)
    fps_b2 = _precompute_scene_fps(b2["target_pc"], b2["clutter_pc"], b2["clutter_mask"], device)

    # Prepare scene-level RGB matrices (4 views if Pixel-DR: clean + dr0 + dr1 + dr2)
    vis_tr_views: List[np.ndarray] = []
    if backbone != "none":
        sh_seed = (seed + 9991) if shuffle_rgb else None
        vis_tr_views.append(_build_scene_vis_matrix(tr, backbone, train_view, shuffle_seed=sh_seed))
        if use_dr:
            for k in range(3):
                vis_tr_views.append(_build_scene_vis_matrix(tr, backbone, f"{train_view}_dr{k}", shuffle_seed=sh_seed))

    mkw = dict(act_dim=14, phi_dim=5, tau_dim=16, d_model=384, geometry_mode="dual_stream", vis_rgb_dim=vis_dim, n_risk_heads=5)
    model = BiContactOpenWorldModel(**mkw).to(device)
    n_params = count_parameters(model)

    # Compute exact class pos_weights on train split
    r_tr = tr["risk_5d"]
    pw_list = []
    for k in range(5):
        pos = float(r_tr[:, k].mean())
        pw_list.append(float(np.clip((1.0 - pos) / max(pos, 0.02), 1.0, 5.0)))
    pos_weights = torch.tensor(pw_list, device=device, dtype=torch.float32)

    # Move compact training tensors to GPU for blazingly fast epochs!
    tr_tpc = torch.from_numpy(tr["target_pc"].astype(np.float32)).to(device)
    tr_cpc = torch.from_numpy(tr["clutter_pc"].astype(np.float32)).to(device)
    tr_cm = torch.from_numpy(tr["clutter_mask"].astype(np.float32)).to(device)
    tr_t_idx = fps_tr["t_idx"].to(device)
    tr_c_idx = fps_tr["c_idx"].to(device)
    tr_c_val = fps_tr["c_val"].to(device)
    tr_rs = torch.from_numpy(tr["row_scene_idx"].astype(np.int64)).to(device)
    tr_act = torch.from_numpy(tr["action14"]).to(device)
    tr_phi = torch.from_numpy(tr["phi5_norm"]).to(device)
    tr_am = torch.from_numpy(tr["active_mask"]).to(device)
    tr_tau = torch.from_numpy(tr["tau16_norm"]).to(device)
    tr_r5 = torch.from_numpy(tr["risk_5d"]).to(device)
    tr_vis_gpu = [torch.from_numpy(v).to(device) for v in vis_tr_views]

    N_tr = len(tr_act)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.0e-5)
    rng_g = torch.Generator(device=device)
    rng_g.manual_seed(seed + 13)

    best_score = -1e9
    best_sd = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device, generator=rng_g)
        # Pick fresh Pixel-DR view per scene if DR enabled (25% clean, 75% pre-encoder Pixel-DR)
        if tr_vis_gpu:
            if len(tr_vis_gpu) > 1:
                view_sel = torch.randint(0, len(tr_vis_gpu), (len(tr_tpc),), device=device, generator=rng_g)
                stacked = torch.stack(tr_vis_gpu, dim=0)  # (4, S, 2048)
                vis_ep = stacked[view_sel, torch.arange(len(tr_tpc), device=device)]
            else:
                vis_ep = tr_vis_gpu[0]
        else:
            vis_ep = None

        tot_loss = 0.0
        n_b = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            si = tr_rs[idx]
            ph = tr_phi[idx]
            bel, sig = _make_belief_inputs(ph, "train_mix", rng_gen=rng_g)
            vi = vis_ep[si] if vis_ep is not None else None
            fc = {"t_idx": tr_t_idx[si], "c_idx": tr_c_idx[si], "c_val": tr_c_val[si]}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(tr_tpc[si], tr_cpc[si], tr_cm[si], tr_act[idx], ph, tr_tau[idx], bel, sig, vis_rgb=vi, fps_cache=fc)
            loss, _ = compute_openworld_multitask_loss(out, ph, tr_am[idx], tr_tau[idx], tr_r5[idx], pos_weights=pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()

        # Select checkpoint strictly on val_seen (matched seen distribution!)
        if ep == epochs or ep % 5 == 0 or ep >= epochs - 4:
            sh_val = (seed + 7771) if shuffle_rgb else None
            ev_v = eval_split_detailed(model, va, fps_va, backbone, train_view, device, shuffle_seed=sh_val)
            m_v = ev_v["metrics"]
            score = m_v["post_auroc"] + 0.5 * m_v["prior_auroc"] - 0.8 * m_v["probe_mass_mae_kg"] - 0.5 * m_v["fwd_rmse"]
            if score > best_score:
                best_score = score
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    # Fit Platt calibration strictly on val_seen!
    sh_val = (seed + 7771) if shuffle_rgb else None
    ev_va_raw = eval_split_detailed(model, va, fps_va, backbone, train_view, device, shuffle_seed=sh_val)
    a_pr, b_pr = _fit_platt_1d(ev_va_raw["arrays"]["prior_logits"], ev_va_raw["arrays"]["y_risk"])
    a_po, b_po = _fit_platt_1d(ev_va_raw["arrays"]["post_logits"], ev_va_raw["arrays"]["y_risk"])
    platt_cal = {"a": a_po, "b": b_po, "a_prior": a_pr, "b_prior": b_pr}

    # Full offline evaluation across ALL splits & OOD appearance regimes!
    sh_eval = (seed + 5551) if shuffle_rgb else None
    evals: Dict[str, Any] = {}
    evals["val_seen"] = eval_split_detailed(model, va, fps_va, backbone, train_view, device, sh_val, platt_cal)["metrics"]

    raw_cache: Dict[str, Any] = {}
    for split_nm, sdata, sfps in [("ood_ycb", ycb, fps_ycb), ("ood_mesh", om, fps_om)]:
        for vk in ("native", "indep", "rev"):
            res_ev = eval_split_detailed(model, sdata, sfps, backbone, vk, device, sh_eval, platt_cal)
            evals[f"{split_nm}_{vk}"] = res_ev["metrics"]
            raw_cache[f"{split_nm}_{vk}"] = {
                "p_prior": res_ev["arrays"]["p_prior"].astype(np.float16),
                "p_post": res_ev["arrays"]["p_post"].astype(np.float16),
                "mass_err_kg": res_ev["arrays"]["mass_err_kg"].astype(np.float16),
                "y_risk": res_ev["arrays"]["y_risk"].astype(np.int8),
                "micro_mask": res_ev["arrays"]["micro_mask"],
                "asset_ids": res_ev["arrays"]["asset_ids"],
            }

    b1_res = eval_b1_material_swap(model, b1, fps_b1, backbone, device, sh_eval, platt_cal)
    evals["b1_material_swap"] = b1_res["metrics"]
    raw_cache["b1"] = b1_res["arrays"]

    b2_res = eval_b2_physics_swap(model, b2, fps_b2, backbone, device, sh_eval, platt_cal)
    evals["b2_physics_swap"] = b2_res["metrics"]

    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({
        "run_name": run_name,
        "state_dict": best_sd,
        "platt_cal": platt_cal,
        "train_meta": {"model_kwargs": mkw, "spec": spec, "best_ep": best_ep, "n_params": n_params},
        "evals": evals,
    }, ckpt_path)
    # Save compact per-row arrays for asset-clustered paired bootstrap!
    torch.save(raw_cache, ckpt_dir / f"{run_name}_eval_rows.pt")

    dt = time.perf_counter() - t0
    print(
        f"[GPU{gpu_id}] {run_name:24s} ({n_params/1e6:.2f}M, ep={best_ep:2d}, {dt:5.1f}s) | "
        f"YCB-Nat: pr={evals['ood_ycb_native']['prior_auroc']:.3f}/po={evals['ood_ycb_native']['post_auroc']:.3f} mMAE={evals['ood_ycb_native']['probe_mass_mae_kg']:.3f} | "
        f"YCB-Rev: pr={evals['ood_ycb_rev']['prior_auroc']:.3f}/po={evals['ood_ycb_rev']['post_auroc']:.3f} | "
        f"B1-drift={evals['b1_material_swap']['dark_vs_light_prior_risk_drift']:.4f} flip={evals['b1_material_swap']['dark_vs_light_prior_flip_pct']:4.1f}% | "
        f"B2: {evals['b2_physics_swap']['prior_exec_auroc']:.3f}->{evals['b2_physics_swap']['post_exec_auroc']:.3f}",
        flush=True,
    )
    return {"run_name": run_name, "spec": spec, "n_params": n_params, "best_ep": best_ep, "platt_cal": platt_cal, "evals": evals, "wall_sec": round(dt, 1)}


def _asset_clustered_bootstrap(
    ref_rows: Dict[str, Any],
    cmp_rows: Dict[str, Any],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Asset-clustered paired bootstrap 95% CI comparing ref (Zero-RGB) minus cmp (RGB baseline)."""
    aids = ref_rows["asset_ids"]
    uniq = np.unique(aids)
    groups = [np.where(aids == a)[0] for a in uniq]
    y = ref_rows["y_risk"].astype(np.float32)
    mm = ref_rows["micro_mask"]
    rp_pr, cp_pr = ref_rows["p_prior"].astype(np.float32), cmp_rows["p_prior"].astype(np.float32)
    rp_po, cp_po = ref_rows["p_post"].astype(np.float32), cmp_rows["p_post"].astype(np.float32)
    rm, cm_e = ref_rows["mass_err_kg"].astype(np.float32), cmp_rows["mass_err_kg"].astype(np.float32)

    rng = np.random.default_rng(seed)
    d_pr_auc, d_po_auc, d_mmae = [], [], []
    G = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, G, size=G)
        idx = np.concatenate([groups[g] for g in draw])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        d_pr_auc.append(float(roc_auc_score(yy, rp_pr[idx]) - roc_auc_score(yy, cp_pr[idx])))
        d_po_auc.append(float(roc_auc_score(yy, rp_po[idx]) - roc_auc_score(yy, cp_po[idx])))
        idx_m = idx[mm[idx]]
        if len(idx_m) > 0:
            d_mmae.append(float(rm[idx_m].mean() - cm_e[idx_m].mean()))

    def _ci(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_diff": round(float(a.mean()), 4),
            "ci95_lo": round(float(np.percentile(a, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(a, 97.5)), 4),
            "p_ref_better": round(float(np.mean(a > 0.0)), 4),
        }

    return {
        "n_assets": int(G),
        "delta_prior_auroc_ref_minus_cmp": _ci(d_pr_auc),
        "delta_post_auroc_ref_minus_cmp": _ci(d_po_auc),
        "delta_probe_mmae_ref_minus_cmp": _ci(d_mmae),
    }


def _gpu_worker_loop(gpu_id: int, specs: List[Dict[str, Any]], data_dir: str, ckpt_dir: str, epochs: int, batch_size: int) -> List[Dict[str, Any]]:
    return [_train_single_run((sp, data_dir, ckpt_dir, gpu_id, epochs, batch_size)) for sp in specs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--data_dir", type=Path, default=None)
    ap.add_argument("--ckpt_dir", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    data_dir = args.data_dir or (args.work_dir / "datasets" / "real_image_48k")
    ckpt_dir = args.ckpt_dir or (args.work_dir / "checkpoints" / "real_image_48k")
    out_json = args.out_json or (args.work_dir / "results" / "real_image_48k_decoupling.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    run_specs: List[Dict[str, Any]] = [
        {"name": "bicontact_zero_rgb_s42",  "backbone": "none", "train_view": "native", "use_dr": False, "seed": 42},
        {"name": "bicontact_zero_rgb_s102", "backbone": "none", "train_view": "native", "use_dr": False, "seed": 102},
        {"name": "bicontact_zero_rgb_s202", "backbone": "none", "train_view": "native", "use_dr": False, "seed": 202},
        {"name": "dinov2_native",           "backbone": "dino", "train_view": "native", "use_dr": False, "seed": 42},
        {"name": "dinov2_native_dr",        "backbone": "dino", "train_view": "native", "use_dr": True,  "seed": 42},
        {"name": "dinov2_corr",             "backbone": "dino", "train_view": "corr",   "use_dr": False, "seed": 42},
        {"name": "dinov2_corr_dr",          "backbone": "dino", "train_view": "corr",   "use_dr": True,  "seed": 42},
        {"name": "dinov2_shuffled_ctrl",    "backbone": "dino", "train_view": "native", "use_dr": False, "shuffle_rgb": True, "seed": 42},
        {"name": "resnet50_native",         "backbone": "r50",  "train_view": "native", "use_dr": False, "seed": 42},
        {"name": "resnet50_native_dr",      "backbone": "r50",  "train_view": "native", "use_dr": True,  "seed": 42},
        {"name": "resnet50_corr",           "backbone": "r50",  "train_view": "corr",   "use_dr": False, "seed": 42},
        {"name": "resnet50_corr_dr",        "backbone": "r50",  "train_view": "corr",   "use_dr": True,  "seed": 42},
    ]

    n_gpus = max(1, torch.cuda.device_count())
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n_gpus)]
    for i, sp in enumerate(run_specs):
        buckets[i % n_gpus].append(sp)

    print(f"Training {len(run_specs)} real-image models across {n_gpus} GPU(s) ({args.epochs} epochs, bs={args.batch_size})...", flush=True)
    t_all = time.perf_counter()
    results_map: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=n_gpus, mp_context=mp.get_context("spawn")) as ex:
        futs = [
            ex.submit(_gpu_worker_loop, gi, buckets[gi], str(data_dir), str(ckpt_dir), args.epochs, args.batch_size)
            for gi in range(n_gpus) if buckets[gi]
        ]
        for fut in futs:
            for res in fut.result():
                results_map[res["run_name"]] = res

    # Compute Asset-Clustered Paired Bootstrap 95% CIs comparing BiContact Zero-RGB vs every RGB baseline!
    print("\n=== Computing Asset-Clustered Paired Bootstrap 95% CIs (2,000 resamples) ===", flush=True)
    ref_raw = torch.load(ckpt_dir / "bicontact_zero_rgb_s42_eval_rows.pt", map_location="cpu", weights_only=False)
    paired_cis: Dict[str, Any] = {}
    for cmp_name in [
        "dinov2_native", "dinov2_native_dr", "dinov2_corr", "dinov2_corr_dr", "dinov2_shuffled_ctrl",
        "resnet50_native", "resnet50_native_dr", "resnet50_corr", "resnet50_corr_dr",
    ]:
        cmp_raw = torch.load(ckpt_dir / f"{cmp_name}_eval_rows.pt", map_location="cpu", weights_only=False)
        paired_cis[f"zero_rgb_vs_{cmp_name}"] = {
            "ood_ycb_native": _asset_clustered_bootstrap(ref_raw["ood_ycb_native"], cmp_raw["ood_ycb_native"]),
            "ood_ycb_indep":  _asset_clustered_bootstrap(ref_raw["ood_ycb_indep"],  cmp_raw["ood_ycb_indep"]),
            "ood_ycb_rev":    _asset_clustered_bootstrap(ref_raw["ood_ycb_rev"],    cmp_raw["ood_ycb_rev"]),
            "ood_mesh_native": _asset_clustered_bootstrap(ref_raw["ood_mesh_native"], cmp_raw["ood_mesh_native"]),
            "ood_mesh_rev":    _asset_clustered_bootstrap(ref_raw["ood_mesh_rev"],    cmp_raw["ood_mesh_rev"]),
        }

    # Summarize 3-seed Zero-RGB mean +/- std
    s3 = [results_map[k]["evals"] for k in ("bicontact_zero_rgb_s42", "bicontact_zero_rgb_s102", "bicontact_zero_rgb_s202")]
    zero_s3 = {}
    for sk in ("ood_ycb_native", "ood_mesh_native", "b2_physics_swap"):
        zero_s3[sk] = {}
        for mk in s3[0][sk]:
            vals = [x[sk][mk] for x in s3 if isinstance(x[sk][mk], (int, float))]
            if vals:
                zero_s3[sk][mk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    report = {
        "data_dir": str(data_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "runs": results_map,
        "zero_rgb_3seed": zero_s3,
        "asset_clustered_paired_cis": paired_cis,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete real-image decoupling report -> {out_json} ({report['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
