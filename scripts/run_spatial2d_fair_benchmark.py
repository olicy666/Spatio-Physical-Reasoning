"""Fair Full-Strength Spatial-2D (64-Token DINOv2 3-Seed + End-to-End Fine-Tuned DINOv2/ResNet-50) Benchmark.

Directly addresses every Reviewer #2 fairness audit point from GPT 6.3 Astra:
  1. Preserves full 2D spatial layout via 8x8=64 DINOv2 spatial patch tokens (+ CLS + 2D pos embed + 2-layer Transformer,
     4.86M trainable — iso-token, iso-Transformer with 5.17M BiContact-3D!).
  2. Includes TWO end-to-end fine-tuned Spatial-2D backbones trained on raw 224x224 RGBs with fresh online GPU Pixel-DR
     and differential AdamW LRs:
       - `e2e_sp2d_dino_last2_dr_s42` : DINOv2 ViT-L/14 last 2 Transformer blocks unfrozen (30.05M trainable)
       - `e2e_sp2d_r50_s34_dr_s42`    : ResNet-50 Stage 3 + Stage 4 unfrozen with 7x7=49 spatial grid (27.44M trainable)
  3. Evaluates val_seen EVERY SINGLE EPOCH (zero coarse 5-epoch gaps), logs complete convergence curves,
     and runs 3 seeds (42, 102, 202) on Spatial-2D DINOv2 Nat.+DR matching BiContact Zero-RGB (3-sd).
  4. Runs ALL live 500 Hz Home-to-Tray suites (A, B1, AND B2) in ONE unified run WITH `bicontact_zero_rgb_{prior,voi,always}`
     in the exact same B2 run + full asset-clustered paired bootstrap 95% CIs across Suite A, Suite B1, and Suite B2!
  5. Respects `CUDA_VISIBLE_DEVICES` strictly (designed for <= 2 idle RTX 4090 GPUs).
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import rankdata

from src.franka.franka_osc_env import PHI5_MIN
from src.openworld.bicontact_openworld_model import (
    BiContactOpenWorldModel,
    compute_openworld_multitask_loss,
    count_parameters,
)
from src.openworld.clutter_franka_env import OpenWorldCatalog, OpenWorldSceneSpec
from src.openworld.textured_pick_and_place import VisualTextureCatalog
from src.openworld.vision_backbones import (
    FrozenDINOv2ViTL14,
    TrainableDINOv2Last2Spatial,
    TrainableResNet50Stage34Spatial,
)
from scripts.collect_real_image_48k import _scanned_pools, choose_material_name
from scripts.train_real_image_decoupling import PHI_RANGE, _fit_platt_1d, _make_belief_inputs
from scripts import eval_home_to_tray_real_image as h2t

MODE_NAMES = ("risk_any", "neighbor_disturb", "tip_drop", "wall_crush", "collision_stall")


def fast_auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC (matches sklearn to 1e-12, ~25x faster for bootstrap)."""
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(score, method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# =============================================================================
# Offline Evaluation Helpers for Spatial-2D Token & E2E Models
# =============================================================================
@torch.no_grad()
def _extract_tokens_from_e2e_backbone(
    backbone_mod: torch.nn.Module,
    rgb_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    backbone_mod.eval()
    N = len(rgb_u8)
    outs = []
    for s in range(0, N, batch_size):
        x = torch.from_numpy(rgb_u8[s : s + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok = backbone_mod(x, apply_dr=False)
        outs.append(tok.float().cpu().numpy().astype(np.float16))
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def eval_spatial_split(
    model: BiContactOpenWorldModel,
    split_data: Dict[str, Any],
    vis_tokens: np.ndarray,  # (S, T, C) fp16/fp32
    device: torch.device,
    platt_cal: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    model.eval()
    row_s = split_data["row_scene_idx"]
    act14 = split_data["action14"]
    phi5 = split_data["phi5_norm"]
    tau16 = split_data["tau16_norm"]
    risk5 = split_data["risk_5d"]
    aidx = split_data["action_idx"]
    N = len(act14)

    pr_logits5 = np.empty((N, 5), dtype=np.float32)
    po_logits5 = np.empty((N, 5), dtype=np.float32)
    phi_pred = np.empty((N, 5), dtype=np.float32)
    tau_pred = np.empty((N, 16), dtype=np.float32)
    dummy_tpc = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dummy_cpc = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dummy_cm = torch.zeros((1, 4), dtype=torch.float32, device=device)

    bs = 512
    for s in range(0, N, bs):
        e = min(N, s + bs)
        si = row_s[s:e]
        vi = torch.from_numpy(vis_tokens[si].astype(np.float32)).to(device, non_blocking=True)
        ac = torch.from_numpy(act14[s:e]).to(device, non_blocking=True)
        ph = torch.from_numpy(phi5[s:e]).to(device, non_blocking=True)
        ta = torch.from_numpy(tau16[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(dummy_tpc, dummy_cpc, dummy_cm, ac, vis_rgb=vi)
            tp_out = model.forward_head(torch.cat([h, ph], dim=-1))
            z_inv = model.inverse_trunk(torch.cat([h, ta], dim=-1))
            pm = torch.sigmoid(model.inverse_mean(z_inv)) * 1.1 - 0.05
            ps = torch.exp(0.5 * torch.clamp(model.inverse_logvar(z_inv), -6.2, 0.5))
            bel_pr, sig_pr = _make_belief_inputs(ph, "prior")
            lg_pr5 = model.risk_head(torch.cat([h, bel_pr, sig_pr], dim=-1))
            lg_po5 = model.risk_head(torch.cat([h, pm, ps], dim=-1))
        pr_logits5[s:e] = lg_pr5.float().cpu().numpy()
        po_logits5[s:e] = lg_po5.float().cpu().numpy()
        phi_pred[s:e] = pm.float().cpu().numpy()
        tau_pred[s:e] = tp_out.float().cpu().numpy()

    y_risk = risk5[:, 0]
    a_pr = float(platt_cal["a_prior"]) if platt_cal else 1.0
    b_pr = float(platt_cal["b_prior"]) if platt_cal else 0.0
    a_po = float(platt_cal["a"]) if platt_cal else 1.0
    b_po = float(platt_cal["b"]) if platt_cal else 0.0

    p_prior = 1.0 / (1.0 + np.exp(-np.clip(pr_logits5[:, 0] * a_pr + b_pr, -30, 30)))
    p_post = 1.0 / (1.0 + np.exp(-np.clip(po_logits5[:, 0] * a_po + b_po, -30, 30)))

    mass_err_kg = np.abs(phi_pred[:, 0] - phi5[:, 0]) * PHI_RANGE[0]
    micro_mask = aidx == 1
    probe_mmae = float(mass_err_kg[micro_mask].mean()) if micro_mask.any() else float(mass_err_kg.mean())
    fwd_rmse = float(np.sqrt(np.mean((tau_pred - tau16) ** 2)))

    metrics: Dict[str, Any] = {
        "n_rows": int(N),
        "prior_auroc": round(fast_auroc(y_risk, p_prior), 4),
        "post_auroc": round(fast_auroc(y_risk, p_post), 4),
        "prior_brier": round(float(np.mean((p_prior - y_risk) ** 2)), 4),
        "post_brier": round(float(np.mean((p_post - y_risk) ** 2)), 4),
        "probe_mass_mae_kg": round(probe_mmae, 4),
        "fwd_rmse": round(fwd_rmse, 4),
    }
    for k, mname in enumerate(MODE_NAMES):
        yk = risk5[:, k]
        metrics[f"{mname}_prior_auroc"] = round(fast_auroc(yk, pr_logits5[:, k]), 4) if len(np.unique(yk)) > 1 else None
        metrics[f"{mname}_post_auroc"] = round(fast_auroc(yk, po_logits5[:, k]), 4) if len(np.unique(yk)) > 1 else None

    return {
        "metrics": metrics,
        "arrays": {
            "prior_logits": pr_logits5[:, 0],
            "post_logits": po_logits5[:, 0],
            "p_prior": p_prior,
            "p_post": p_post,
            "pr_nbr": pr_logits5[:, 1],
            "po_nbr": po_logits5[:, 1],
            "y_nbr": risk5[:, 1].astype(np.int8),
            "mass_err_kg": mass_err_kg,
            "phi_pred_m": phi_pred[:, 0] * PHI_RANGE[0] + PHI5_MIN[0],
            "y_risk": y_risk.astype(np.int8),
            "micro_mask": micro_mask,
            "asset_ids": split_data["asset_id"][row_s],
        },
    }


@torch.no_grad()
def eval_spatial_b1(
    model: BiContactOpenWorldModel,
    b1_data: Dict[str, Any],
    tok_nat: np.ndarray,
    tok_dk: np.ndarray,
    tok_lt: np.ndarray,
    device: torch.device,
    platt_cal: Dict[str, float],
) -> Dict[str, Any]:
    r_nat = eval_spatial_split(model, b1_data, tok_nat, device, platt_cal)["arrays"]
    r_dk = eval_spatial_split(model, b1_data, tok_dk, device, platt_cal)["arrays"]
    r_lt = eval_spatial_split(model, b1_data, tok_lt, device, platt_cal)["arrays"]
    fl_m = ~r_nat["micro_mask"]
    ml_m = r_nat["micro_mask"]
    dk_lt_pr_drift = np.abs(r_dk["p_prior"][fl_m] - r_lt["p_prior"][fl_m])
    dk_lt_po_drift = np.abs(r_dk["p_post"][fl_m] - r_lt["p_post"][fl_m])
    dk_lt_pr_flip = ((r_dk["p_prior"][fl_m] >= 0.5) != (r_lt["p_prior"][fl_m] >= 0.5)).astype(np.float32)
    dk_lt_po_flip = ((r_dk["p_post"][fl_m] >= 0.5) != (r_lt["p_post"][fl_m] >= 0.5)).astype(np.float32)
    mass_drift = np.abs(r_dk["phi_pred_m"][ml_m] - r_lt["phi_pred_m"][ml_m])
    return {
        "n_pairs": int(fl_m.sum()),
        "dark_vs_light_prior_risk_drift": round(float(dk_lt_pr_drift.mean()), 5),
        "dark_vs_light_post_risk_drift": round(float(dk_lt_po_drift.mean()), 5),
        "dark_vs_light_prior_flip_pct": round(float(dk_lt_pr_flip.mean()) * 100.0, 2),
        "dark_vs_light_post_flip_pct": round(float(dk_lt_po_flip.mean()) * 100.0, 2),
        "probe_mass_drift_kg": round(float(mass_drift.mean()), 5),
    }


@torch.no_grad()
def eval_spatial_b2(
    model: BiContactOpenWorldModel,
    b2_data: Dict[str, Any],
    tok_nat: np.ndarray,
    device: torch.device,
    platt_cal: Dict[str, float],
) -> Dict[str, Any]:
    model.eval()
    row_s = b2_data["row_scene_idx"]
    act14 = b2_data["action14"]
    phi5 = b2_data["phi5_norm"]
    tau16 = b2_data["tau16_norm"]
    risk5 = b2_data["risk_5d"]
    aidx = b2_data["action_idx"]
    twin = b2_data["twin_id"]

    probe_idx = np.where(aidx == 1)[0]
    exec_idx = np.where(aidx == 2)[0]
    N = len(probe_idx)
    p_pr_e = np.empty((N,), dtype=np.float32)
    p_po_e = np.empty((N,), dtype=np.float32)
    pred_m = np.empty((N,), dtype=np.float32)
    true_m = phi5[probe_idx, 0] * PHI_RANGE[0] + PHI5_MIN[0]
    y_e = risk5[exec_idx, 0]
    a_pr, b_pr = float(platt_cal["a_prior"]), float(platt_cal["b_prior"])
    a_po, b_po = float(platt_cal["a"]), float(platt_cal["b"])
    dtp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcm = torch.zeros((1, 4), dtype=torch.float32, device=device)

    for s in range(0, N, 512):
        e = min(N, s + 512)
        pi, ei = probe_idx[s:e], exec_idx[s:e]
        si = row_s[pi]
        vi = torch.from_numpy(tok_nat[si].astype(np.float32)).to(device)
        ac_p = torch.from_numpy(act14[pi]).to(device)
        ta_p = torch.from_numpy(tau16[pi]).to(device)
        ac_e = torch.from_numpy(act14[ei]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hp = model.encode(dtp, dcp, dcm, ac_p, vis_rgb=vi)
            z_inv = model.inverse_trunk(torch.cat([hp, ta_p], dim=-1))
            pm = torch.sigmoid(model.inverse_mean(z_inv)) * 1.1 - 0.05
            ps = torch.exp(0.5 * torch.clamp(model.inverse_logvar(z_inv), -6.2, 0.5))
            he = model.encode(dtp, dcp, dcm, ac_e, vis_rgb=vi)
            bel_pr = torch.full_like(pm, 0.50)
            sig_pr = torch.full_like(ps, 0.35)
            lg_pr = model.risk_head(torch.cat([he, bel_pr, sig_pr], dim=-1))[:, 0]
            lg_po = model.risk_head(torch.cat([he, pm, ps], dim=-1))[:, 0]
        p_pr_e[s:e] = torch.sigmoid(lg_pr.float() * a_pr + b_pr).cpu().numpy()
        p_po_e[s:e] = torch.sigmoid(lg_po.float() * a_po + b_po).cpu().numpy()
        pred_m[s:e] = pm[:, 0].float().cpu().numpy() * PHI_RANGE[0] + PHI5_MIN[0]

    m0 = pred_m[twin[probe_idx] == 0]
    m1 = pred_m[twin[probe_idx] == 1]
    return {
        "n_twins": int(N // 2),
        "prior_exec_auroc": round(fast_auroc(y_e, p_pr_e), 4),
        "post_exec_auroc": round(fast_auroc(y_e, p_po_e), 4),
        "delta_auroc_from_probe": round(fast_auroc(y_e, p_po_e) - fast_auroc(y_e, p_pr_e), 4),
        "probe_mass_mae_kg": round(float(np.mean(np.abs(pred_m - true_m))), 4),
        "twin_heavy_gt_light_acc": round(float(np.mean(m1 > m0)) * 100.0, 2),
    }


def _bootstrap_offline_ci(ref_arr: Dict[str, Any], cmp_arr: Dict[str, Any], ref_nbr: Dict[str, Any], n_boot: int = 2000) -> Dict[str, Any]:
    aids = ref_arr["asset_ids"]
    uniq = np.unique(aids)
    groups = [np.where(aids == a)[0] for a in uniq]
    y = ref_arr["y_risk"].astype(np.float32)
    yn = ref_nbr["y_nbr"].astype(np.float32)
    mm = ref_arr["micro_mask"]
    rp_pr, cp_pr = ref_arr["p_prior"].astype(np.float32), cmp_arr["p_prior"].astype(np.float32)
    rp_po, cp_po = ref_arr["p_post"].astype(np.float32), cmp_arr["p_post"].astype(np.float32)
    rn_pr, cn_pr = ref_nbr["pr_nbr"].astype(np.float32), cmp_arr["pr_nbr"].astype(np.float32)
    rm, cm_e = ref_arr["mass_err_kg"].astype(np.float32), cmp_arr["mass_err_kg"].astype(np.float32)

    rng = np.random.default_rng(2026)
    d_pr, d_po, d_nbr, d_m = [], [], [], []
    G = len(groups)
    for _ in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, G, size=G)])
        yy = y[idx]
        if len(np.unique(yy)) >= 2:
            d_pr.append(fast_auroc(yy, rp_pr[idx]) - fast_auroc(yy, cp_pr[idx]))
            d_po.append(fast_auroc(yy, rp_po[idx]) - fast_auroc(yy, cp_po[idx]))
        yyn = yn[idx]
        if len(np.unique(yyn)) >= 2:
            d_nbr.append(fast_auroc(yyn, rn_pr[idx]) - fast_auroc(yyn, cn_pr[idx]))
        im = idx[mm[idx]]
        if len(im) > 0:
            d_m.append(float(rm[im].mean() - cm_e[im].mean()))

    def _ci(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_diff": round(float(a.mean()), 4),
            "ci95": [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)],
            "p_gt_0": round(float(np.mean(a > 0.0)), 4),
        }

    return {
        "n_assets": int(G),
        "delta_prior_auroc": _ci(d_pr),
        "delta_post_auroc": _ci(d_po),
        "delta_nbr_prior_auroc": _ci(d_nbr),
        "delta_probe_mmae": _ci(d_m),
    }


# =============================================================================
# Part 1A: Train Frozen 64-Token Spatial DINOv2 Models (Every-Epoch Val, 3 Seeds!)
# =============================================================================
def _train_frozen_spatial_worker(task: Tuple[Dict[str, Any], str, str, str, int, int, int]) -> Dict[str, Any]:
    spec, base_dir_str, sp_dir_str, ckpt_dir_str, gpu_id, epochs, batch_size = task
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    seed = int(spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_dir, sp_dir, ckpt_dir = Path(base_dir_str), Path(sp_dir_str), Path(ckpt_dir_str)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_name = spec["name"]
    use_dr = bool(spec["use_dr"])

    t0 = time.perf_counter()
    tr = torch.load(base_dir / "train.pt", map_location="cpu", weights_only=False)
    va = torch.load(base_dir / "val.pt", map_location="cpu", weights_only=False)
    ycb = torch.load(base_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(base_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    b1 = torch.load(base_dir / "b1.pt", map_location="cpu", weights_only=False)
    b2 = torch.load(base_dir / "b2.pt", map_location="cpu", weights_only=False)

    sp_tr = torch.load(sp_dir / "train_dino_sp65.pt", map_location="cpu", weights_only=False)
    sp_va = torch.load(sp_dir / "val_dino_sp65.pt", map_location="cpu", weights_only=False)
    sp_ycb = torch.load(sp_dir / "ood_ycb_dino_sp65.pt", map_location="cpu", weights_only=False)
    sp_om = torch.load(sp_dir / "ood_mesh_dino_sp65.pt", map_location="cpu", weights_only=False)
    sp_b1 = torch.load(sp_dir / "b1_dino_sp65.pt", map_location="cpu", weights_only=False)
    sp_b2 = torch.load(sp_dir / "b2_dino_sp65.pt", map_location="cpu", weights_only=False)

    tr_views = [torch.from_numpy(sp_tr["dino_sp_native"]).to(device)]  # fp16 on GPU (~1.5 GB!)
    if use_dr:
        for k in range(3):
            tr_views.append(torch.from_numpy(sp_tr[f"dino_sp_native_dr{k}"]).to(device))  # total ~6 GB on 24 GB 4090!

    mkw = dict(act_dim=14, phi_dim=5, tau_dim=16, d_model=384, geometry_mode="spatial_2d_tokens", vis_rgb_dim=1024, n_risk_heads=5, vis_num_tokens=65)
    model = BiContactOpenWorldModel(**mkw).to(device)
    n_params = count_parameters(model)

    r_tr = tr["risk_5d"]
    pw_list = [float(np.clip((1.0 - float(r_tr[:, k].mean())) / max(float(r_tr[:, k].mean()), 0.02), 1.0, 5.0)) for k in range(5)]
    pos_weights = torch.tensor(pw_list, device=device, dtype=torch.float32)

    dtp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcm = torch.zeros((1, 4), dtype=torch.float32, device=device)
    tr_rs = torch.from_numpy(tr["row_scene_idx"].astype(np.int64)).to(device)
    tr_act = torch.from_numpy(tr["action14"]).to(device)
    tr_phi = torch.from_numpy(tr["phi5_norm"]).to(device)
    tr_am = torch.from_numpy(tr["active_mask"]).to(device)
    tr_tau = torch.from_numpy(tr["tau16_norm"]).to(device)
    tr_r5 = torch.from_numpy(tr["risk_5d"]).to(device)
    n_scenes = len(tr["target_pc"])

    N_tr = len(tr_act)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2.0e-5)
    rng_g = torch.Generator(device=device)
    rng_g.manual_seed(seed + 13)

    best_score = -1e9
    best_sd = None
    best_ep = 0
    val_history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device, generator=rng_g)
        if len(tr_views) > 1:
            vsel = torch.randint(0, len(tr_views), (n_scenes,), device=device, generator=rng_g)
        else:
            vsel = None

        ep_loss = 0.0
        nb = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            si = tr_rs[idx]
            ph = tr_phi[idx]
            bel, sig = _make_belief_inputs(ph, "train_mix", rng_gen=rng_g)
            if vsel is not None:
                # Gather mixed view per scene without duplicating 6 GB tensor
                vi = torch.empty((len(si), 65, 1024), dtype=torch.float16, device=device)
                v_ids = vsel[si]
                for vk_i, tv in enumerate(tr_views):
                    m_k = v_ids == vk_i
                    if m_k.any():
                        vi[m_k] = tv[si[m_k]]
            else:
                vi = tr_views[0][si]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(dtp, dcp, dcm, tr_act[idx], ph, tr_tau[idx], bel, sig, vis_rgb=vi)
            loss, _ = compute_openworld_multitask_loss(out, ph, tr_am[idx], tr_tau[idx], tr_r5[idx], pos_weights=pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()

        # EVERY-EPOCH val_seen evaluation (zero coarse 5-epoch gaps!)
        m_v = eval_spatial_split(model, va, sp_va["dino_sp_native"], device)["metrics"]
        score = m_v["post_auroc"] + 0.5 * m_v["prior_auroc"] - 0.8 * m_v["probe_mass_mae_kg"] - 0.5 * m_v["fwd_rmse"]
        val_history.append({
            "ep": ep, "train_loss": round(ep_loss / max(nb, 1), 4),
            "val_pr": m_v["prior_auroc"], "val_po": m_v["post_auroc"],
            "val_nbr": m_v["neighbor_disturb_prior_auroc"], "val_mmae": m_v["probe_mass_mae_kg"],
            "score": round(score, 4),
        })
        if score > best_score:
            best_score = score
            best_ep = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    ev_va = eval_spatial_split(model, va, sp_va["dino_sp_native"], device)
    a_pr, b_pr = _fit_platt_1d(ev_va["arrays"]["prior_logits"], ev_va["arrays"]["y_risk"])
    a_po, b_po = _fit_platt_1d(ev_va["arrays"]["post_logits"], ev_va["arrays"]["y_risk"])
    platt_cal = {"a": a_po, "b": b_po, "a_prior": a_pr, "b_prior": b_pr}

    evals: Dict[str, Any] = {"val_seen": eval_spatial_split(model, va, sp_va["dino_sp_native"], device, platt_cal)["metrics"]}
    raw_cache: Dict[str, Any] = {}
    for s_nm, sdata, sp_d in [("ood_ycb", ycb, sp_ycb), ("ood_mesh", om, sp_om)]:
        for vk in ("native", "indep", "rev"):
            rv = eval_spatial_split(model, sdata, sp_d[f"dino_sp_{vk}"], device, platt_cal)
            evals[f"{s_nm}_{vk}"] = rv["metrics"]
            raw_cache[f"{s_nm}_{vk}"] = {
                "p_prior": rv["arrays"]["p_prior"].astype(np.float16),
                "p_post": rv["arrays"]["p_post"].astype(np.float16),
                "pr_nbr": rv["arrays"]["pr_nbr"].astype(np.float16),
                "mass_err_kg": rv["arrays"]["mass_err_kg"].astype(np.float16),
                "y_risk": rv["arrays"]["y_risk"],
                "micro_mask": rv["arrays"]["micro_mask"],
                "asset_ids": rv["arrays"]["asset_ids"],
            }

    evals["b1_material_swap"] = eval_spatial_b1(model, b1, sp_b1["dino_sp_native"], sp_b1["dino_sp_dark_ood"], sp_b1["dino_sp_light_ood"], device, platt_cal)
    evals["b2_physics_swap"] = eval_spatial_b2(model, b2, sp_b2["dino_sp_native"], device, platt_cal)

    torch.save({
        "run_name": run_name,
        "state_dict": best_sd,
        "platt_cal": platt_cal,
        "train_meta": {"model_kwargs": mkw, "spec": spec, "best_ep": best_ep, "n_params": n_params, "val_history": val_history},
        "evals": evals,
    }, ckpt_dir / f"{run_name}.pt")
    torch.save(raw_cache, ckpt_dir / f"{run_name}_eval_rows.pt")

    dt = time.perf_counter() - t0
    print(
        f"[GPU{gpu_id}] {run_name:28s} ({n_params/1e6:.2f}M, ep={best_ep:2d}/{epochs}, {dt:5.1f}s) | "
        f"val={evals['val_seen']['post_auroc']:.3f} | YCB-Nat po={evals['ood_ycb_native']['post_auroc']:.3f} "
        f"nbr={evals['ood_ycb_native']['neighbor_disturb_prior_auroc']:.3f} mMAE={evals['ood_ycb_native']['probe_mass_mae_kg']:.3f} | "
        f"Mesh nbr={evals['ood_mesh_native']['neighbor_disturb_prior_auroc']:.3f} | "
        f"B1-flip={evals['b1_material_swap']['dark_vs_light_prior_flip_pct']:4.1f}%",
        flush=True,
    )
    return {
        "run_name": run_name, "spec": spec, "n_params": n_params, "best_ep": best_ep,
        "platt_cal": platt_cal, "evals": evals, "val_history": val_history, "wall_sec": round(dt, 1),
    }


# =============================================================================
# Part 1B: End-to-End Fine-Tuned Spatial-2D Models on Raw 224x224 RGBs!
# =============================================================================
def _train_e2e_spatial_worker(task: Tuple[Dict[str, Any], str, str, str, int, int, int]) -> Dict[str, Any]:
    spec, base_dir_str, sp_dir_str, ckpt_dir_str, gpu_id, epochs, scene_bs = task
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    seed = int(spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    base_dir, sp_dir, ckpt_dir = Path(base_dir_str), Path(sp_dir_str), Path(ckpt_dir_str)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_name = spec["name"]
    arch = spec["arch"]  # "e2e_dino_last2" | "e2e_r50_s34"

    t0 = time.perf_counter()
    tr = torch.load(base_dir / "train.pt", map_location="cpu", weights_only=False)
    va = torch.load(base_dir / "val.pt", map_location="cpu", weights_only=False)
    ycb = torch.load(base_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(base_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    b1 = torch.load(base_dir / "b1.pt", map_location="cpu", weights_only=False)
    b2 = torch.load(base_dir / "b2.pt", map_location="cpu", weights_only=False)

    rgb_tr = torch.load(sp_dir / "train_rgb224.pt", map_location="cpu", weights_only=False)["rgb_native"]  # (12000, 224, 224, 3) u8
    rgb_va = torch.load(sp_dir / "val_rgb224.pt", map_location="cpu", weights_only=False)["rgb_native"]
    rgb_ycb = torch.load(sp_dir / "ood_ycb_rgb224.pt", map_location="cpu", weights_only=False)
    rgb_om = torch.load(sp_dir / "ood_mesh_rgb224.pt", map_location="cpu", weights_only=False)
    rgb_b1 = torch.load(sp_dir / "b1_rgb224.pt", map_location="cpu", weights_only=False)
    rgb_b2 = torch.load(sp_dir / "b2_rgb224.pt", map_location="cpu", weights_only=False)

    if arch == "e2e_dino_last2":
        vis_bb: torch.nn.Module = TrainableDINOv2Last2Spatial(unfreeze_last_k=2).to(device)
        vis_dim, n_tok, bb_lr = 1024, 65, 2.0e-5
    elif arch == "e2e_r50_s34":
        vis_bb = TrainableResNet50Stage34Spatial().to(device)
        vis_dim, n_tok, bb_lr = 2048, 50, 5.0e-5
    else:
        raise ValueError(arch)

    mkw = dict(act_dim=14, phi_dim=5, tau_dim=16, d_model=384, geometry_mode="spatial_2d_tokens", vis_rgb_dim=vis_dim, n_risk_heads=5, vis_num_tokens=n_tok)
    head = BiContactOpenWorldModel(**mkw).to(device)
    n_bb_params = count_parameters(vis_bb)
    n_head_params = count_parameters(head)
    n_total_trainable = n_bb_params + n_head_params

    # Group row indices per scene (exact 4 actions per scene -> 4x faster vision forward!)
    n_scenes = len(rgb_tr)
    rs_np = tr["row_scene_idx"]
    # Verify contiguous 4-row-per-scene structure (or build exact scene->rows map)
    scene_rows = np.empty((n_scenes, 4), dtype=np.int64)
    counts = np.zeros(n_scenes, dtype=np.int64)
    for ri, si in enumerate(rs_np):
        scene_rows[si, counts[si]] = ri
        counts[si] += 1
    assert bool((counts == 4).all()), "Expected exactly 4 action rows per train scene!"

    r_tr = tr["risk_5d"]
    pw_list = [float(np.clip((1.0 - float(r_tr[:, k].mean())) / max(float(r_tr[:, k].mean()), 0.02), 1.0, 5.0)) for k in range(5)]
    pos_weights = torch.tensor(pw_list, device=device, dtype=torch.float32)

    dtp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcp = torch.zeros((1, 4, 3), dtype=torch.float32, device=device)
    dcm = torch.zeros((1, 4), dtype=torch.float32, device=device)
    tr_act = torch.from_numpy(tr["action14"]).to(device)
    tr_phi = torch.from_numpy(tr["phi5_norm"]).to(device)
    tr_am = torch.from_numpy(tr["active_mask"]).to(device)
    tr_tau = torch.from_numpy(tr["tau16_norm"]).to(device)
    tr_r5 = torch.from_numpy(tr["risk_5d"]).to(device)
    scene_rows_t = torch.from_numpy(scene_rows).to(device)

    bb_params = [p for p in vis_bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": bb_lr, "weight_decay": 1.0e-2},
        {"params": head.parameters(), "lr": 5.0e-4, "weight_decay": 1.0e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-6)
    rng_g = torch.Generator(device=device)
    rng_g.manual_seed(seed + 13)
    rng_np = np.random.default_rng(seed + 19)

    best_score = -1e9
    best_head_sd = None
    best_bb_sd = None
    best_ep = 0
    val_history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        vis_bb.train()
        head.train()
        s_perm = rng_np.permutation(n_scenes)
        ep_loss = 0.0
        nb = 0
        for s in range(0, n_scenes, scene_bs):
            s_idx_np = s_perm[s : s + scene_bs]
            B_s = len(s_idx_np)
            imgs_b = torch.from_numpy(rgb_tr[s_idx_np]).to(device, non_blocking=True)
            row_idx = scene_rows_t[torch.from_numpy(s_idx_np).to(device)].reshape(-1)  # (B_s * 4,)
            ph = tr_phi[row_idx]
            bel, sig = _make_belief_inputs(ph, "train_mix", rng_gen=rng_g)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tok_s = vis_bb(imgs_b, apply_dr=True)                    # (B_s, T, C)
                tok_r = tok_s.repeat_interleave(4, dim=0)                # (B_s * 4, T, C)
                out = head.forward_all(dtp, dcp, dcm, tr_act[row_idx], ph, tr_tau[row_idx], bel, sig, vis_rgb=tok_r)
            loss, _ = compute_openworld_multitask_loss(out, ph, tr_am[row_idx], tr_tau[row_idx], tr_r5[row_idx], pos_weights=pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(bb_params) + list(head.parameters()), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()

        # EVERY-EPOCH val_seen evaluation!
        va_tok = _extract_tokens_from_e2e_backbone(vis_bb, rgb_va, device, batch_size=64)
        m_v = eval_spatial_split(head, va, va_tok, device)["metrics"]
        score = m_v["post_auroc"] + 0.5 * m_v["prior_auroc"] - 0.8 * m_v["probe_mass_mae_kg"] - 0.5 * m_v["fwd_rmse"]
        val_history.append({
            "ep": ep, "train_loss": round(ep_loss / max(nb, 1), 4),
            "val_pr": m_v["prior_auroc"], "val_po": m_v["post_auroc"],
            "val_nbr": m_v["neighbor_disturb_prior_auroc"], "val_mmae": m_v["probe_mass_mae_kg"],
            "score": round(score, 4),
        })
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [{run_name}] ep={ep:2d}/{epochs} loss={ep_loss/max(nb,1):.4f} val_po={m_v['post_auroc']:.3f} val_nbr={m_v['neighbor_disturb_prior_auroc']:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if score > best_score:
            best_score = score
            best_ep = ep
            best_head_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            # Save only trainable backbone params (compact ~45-50 MB instead of 1.2 GB!)
            best_bb_sd = {k: v.detach().cpu().clone() for k, v in vis_bb.state_dict().items() if any(k.startswith(pref) for pref in ("backbone.blocks.22", "backbone.blocks.23", "backbone.norm", "net.layer3", "net.layer4"))}

    assert best_head_sd is not None and best_bb_sd is not None
    head.load_state_dict(best_head_sd)
    vis_bb.load_state_dict(best_bb_sd, strict=False)
    head.eval()
    vis_bb.eval()

    va_tok = _extract_tokens_from_e2e_backbone(vis_bb, rgb_va, device, batch_size=64)
    ev_va = eval_spatial_split(head, va, va_tok, device)
    a_pr, b_pr = _fit_platt_1d(ev_va["arrays"]["prior_logits"], ev_va["arrays"]["y_risk"])
    a_po, b_po = _fit_platt_1d(ev_va["arrays"]["post_logits"], ev_va["arrays"]["y_risk"])
    platt_cal = {"a": a_po, "b": b_po, "a_prior": a_pr, "b_prior": b_pr}

    evals: Dict[str, Any] = {"val_seen": eval_spatial_split(head, va, va_tok, device, platt_cal)["metrics"]}
    raw_cache: Dict[str, Any] = {}
    for s_nm, sdata, rgb_d in [("ood_ycb", ycb, rgb_ycb), ("ood_mesh", om, rgb_om)]:
        for vk in ("native", "indep", "rev"):
            tk = _extract_tokens_from_e2e_backbone(vis_bb, rgb_d[f"rgb_{vk}"], device, batch_size=64)
            rv = eval_spatial_split(head, sdata, tk, device, platt_cal)
            evals[f"{s_nm}_{vk}"] = rv["metrics"]
            raw_cache[f"{s_nm}_{vk}"] = {
                "p_prior": rv["arrays"]["p_prior"].astype(np.float16),
                "p_post": rv["arrays"]["p_post"].astype(np.float16),
                "pr_nbr": rv["arrays"]["pr_nbr"].astype(np.float16),
                "mass_err_kg": rv["arrays"]["mass_err_kg"].astype(np.float16),
                "y_risk": rv["arrays"]["y_risk"],
                "micro_mask": rv["arrays"]["micro_mask"],
                "asset_ids": rv["arrays"]["asset_ids"],
            }

    b1_nat = _extract_tokens_from_e2e_backbone(vis_bb, rgb_b1["rgb_native"], device, batch_size=64)
    b1_dk = _extract_tokens_from_e2e_backbone(vis_bb, rgb_b1["rgb_dark_ood"], device, batch_size=64)
    b1_lt = _extract_tokens_from_e2e_backbone(vis_bb, rgb_b1["rgb_light_ood"], device, batch_size=64)
    evals["b1_material_swap"] = eval_spatial_b1(head, b1, b1_nat, b1_dk, b1_lt, device, platt_cal)

    b2_nat = _extract_tokens_from_e2e_backbone(vis_bb, rgb_b2["rgb_native"], device, batch_size=64)
    evals["b2_physics_swap"] = eval_spatial_b2(head, b2, b2_nat, device, platt_cal)

    torch.save({
        "run_name": run_name,
        "state_dict": best_head_sd,
        "backbone_delta_sd": best_bb_sd,
        "platt_cal": platt_cal,
        "train_meta": {
            "model_kwargs": mkw, "spec": spec, "best_ep": best_ep,
            "n_params": n_total_trainable, "n_bb_params": n_bb_params, "n_head_params": n_head_params,
            "val_history": val_history,
        },
        "evals": evals,
    }, ckpt_dir / f"{run_name}.pt")
    torch.save(raw_cache, ckpt_dir / f"{run_name}_eval_rows.pt")

    dt = time.perf_counter() - t0
    print(
        f"[GPU{gpu_id}] {run_name:28s} ({n_total_trainable/1e6:.1f}M trn, ep={best_ep:2d}/{epochs}, {dt:5.1f}s) | "
        f"val={evals['val_seen']['post_auroc']:.3f} | YCB-Nat po={evals['ood_ycb_native']['post_auroc']:.3f} "
        f"nbr={evals['ood_ycb_native']['neighbor_disturb_prior_auroc']:.3f} mMAE={evals['ood_ycb_native']['probe_mass_mae_kg']:.3f} | "
        f"Mesh nbr={evals['ood_mesh_native']['neighbor_disturb_prior_auroc']:.3f} | "
        f"B1-flip={evals['b1_material_swap']['dark_vs_light_prior_flip_pct']:4.1f}%",
        flush=True,
    )
    return {
        "run_name": run_name, "spec": spec, "n_params": n_total_trainable,
        "n_bb_params": n_bb_params, "n_head_params": n_head_params,
        "best_ep": best_ep, "platt_cal": platt_cal, "evals": evals,
        "val_history": val_history, "wall_sec": round(dt, 1),
    }


# =============================================================================
# Part 2: Unified Live 500 Hz Home-to-Tray Eval (With Same-Run Zero-RGB on A/B1/B2!)
# =============================================================================
def _precompute_spatial_live_features(
    scene_tasks: List[Tuple[int, OpenWorldSceneSpec, Optional[str], Optional[str]]],
    work_dir: Path,
    sp_ckpt_dir: Path,
    workers: int,
    egl_gpu_ids: List[int],
) -> Tuple[Dict[int, Dict[str, Dict[str, np.ndarray]]], Dict[int, np.ndarray]]:
    """Render post-settle 224x224 RGBs & extract frozen Spatial-DINOv2 + fine-tuned E2E DINOv2 + E2E ResNet-50 tokens."""
    def _init_w(wd_s: str, gids: List[int]) -> None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gids[os.getpid() % max(len(gids), 1)])
        h2t._init_render_worker(wd_s, max(len(gids), 1))
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gids[os.getpid() % max(len(gids), 1)])

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"),
        initializer=h2t._init_render_worker, initargs=(str(work_dir), len(egl_gpu_ids)),
    ) as ex:
        rendered = list(ex.map(h2t._render_scene_views_job, scene_tasks, chunksize=4))

    valid = [r for r in rendered if r["ok"]]
    sample_rgbs = {r["sid"]: r["native"].copy() for r in valid[:3]}
    dev0 = torch.device("cuda:0")

    # 1. Frozen Spatial DINOv2 (65x1024)
    dino_frz = FrozenDINOv2ViTL14(device=dev0)
    # 2. Fine-tuned E2E DINOv2 last-2 (65x1024)
    ck_d = torch.load(sp_ckpt_dir / "e2e_sp2d_dino_last2_dr_s42.pt", map_location="cpu", weights_only=False)
    dino_e2e = TrainableDINOv2Last2Spatial(unfreeze_last_k=2).to(dev0)
    dino_e2e.load_state_dict(ck_d["backbone_delta_sd"], strict=False)
    dino_e2e.eval()
    # 3. Fine-tuned E2E ResNet-50 Stage 3-4 (50x2048)
    ck_r = torch.load(sp_ckpt_dir / "e2e_sp2d_r50_s34_dr_s42.pt", map_location="cpu", weights_only=False)
    r50_e2e = TrainableResNet50Stage34Spatial().to(dev0)
    r50_e2e.load_state_dict(ck_r["backbone_delta_sd"], strict=False)
    r50_e2e.eval()

    feat_map: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {r["sid"]: {} for r in valid}
    for vk in ("native", "mat1", "mat2"):
        sub = [r for r in valid if vk in r]
        if not sub:
            continue
        imgs = np.stack([r[vk] for r in sub], axis=0)
        f_sp_dino = dino_frz.encode_spatial_grid_u8_batch(imgs, batch_size=128)
        f_e2e_dino = _extract_tokens_from_e2e_backbone(dino_e2e, imgs, dev0, batch_size=64)
        f_e2e_r50 = _extract_tokens_from_e2e_backbone(r50_e2e, imgs, dev0, batch_size=64)
        for i, r in enumerate(sub):
            feat_map[r["sid"]][vk] = {
                "sp_dino": f_sp_dino[i],
                "e2e_dino": f_e2e_dino[i],
                "e2e_r50": f_e2e_r50[i],
            }

    del dino_frz, dino_e2e, r50_e2e
    torch.cuda.empty_cache()
    return feat_map, sample_rgbs


def _init_spatial_eval_worker(work_dir_str: str, base_ckpt_dir_str: str, sp_ckpt_dir_str: str, n_vis_gpus: int) -> None:
    torch.set_num_threads(1)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(os.getpid() % max(n_vis_gpus, 1))
    wd = Path(work_dir_str)
    bcd = Path(base_ckpt_dir_str)
    scd = Path(sp_ckpt_dir_str)
    h2t._E_CAT = OpenWorldCatalog(wd / "assets" / "openworld_compiled")
    h2t._E_VCAT = VisualTextureCatalog(wd / "assets" / "openworld_compiled")
    h2t._E_PANDA = wd / "assets" / "franka_emika_panda"
    cpu = torch.device("cpu")

    # (pol_name, ckpt_path, feat_key, probe_mode)
    specs = [
        ("bicontact_zero_rgb_prior",           bcd / "bicontact_zero_rgb_s42.pt",      "none",     "prior_only"),
        ("bicontact_zero_rgb_voi",             bcd / "bicontact_zero_rgb_s42.pt",      "none",     "voi"),
        ("bicontact_zero_rgb_always",          bcd / "bicontact_zero_rgb_s42.pt",      "none",     "always"),
        ("sp2d_dino_nat_dr_prior",             scd / "sp2d_dino_nat_dr_s42.pt",        "sp_dino",  "prior_only"),
        ("sp2d_dino_native_s42",               scd / "sp2d_dino_native_s42.pt",        "sp_dino",  "voi"),
        ("sp2d_dino_nat_dr_s42",               scd / "sp2d_dino_nat_dr_s42.pt",        "sp_dino",  "voi"),
        ("sp2d_dino_nat_dr_s42_always",        scd / "sp2d_dino_nat_dr_s42.pt",        "sp_dino",  "always"),
        ("sp2d_dino_nat_dr_s102",              scd / "sp2d_dino_nat_dr_s102.pt",       "sp_dino",  "voi"),
        ("sp2d_dino_nat_dr_s202",              scd / "sp2d_dino_nat_dr_s202.pt",       "sp_dino",  "voi"),
        ("e2e_sp2d_dino_last2_dr_prior",       scd / "e2e_sp2d_dino_last2_dr_s42.pt",  "e2e_dino", "prior_only"),
        ("e2e_sp2d_dino_last2_dr_s42",         scd / "e2e_sp2d_dino_last2_dr_s42.pt",  "e2e_dino", "voi"),
        ("e2e_sp2d_dino_last2_dr_s42_always",  scd / "e2e_sp2d_dino_last2_dr_s42.pt",  "e2e_dino", "always"),
        ("e2e_sp2d_r50_s34_dr_s42",            scd / "e2e_sp2d_r50_s34_dr_s42.pt",     "e2e_r50",  "voi"),
        ("e2e_sp2d_r50_s34_dr_s42_always",     scd / "e2e_sp2d_r50_s34_dr_s42.pt",     "e2e_r50",  "always"),
    ]
    h2t._E_POLS = {}
    for pname, cpath, fkey, pmode in specs:
        ck = torch.load(cpath, map_location=cpu, weights_only=False)
        m = BiContactOpenWorldModel(**ck["train_meta"]["model_kwargs"]).to(cpu)
        m.load_state_dict(ck["state_dict"], strict=True)
        ag = h2t.PolicyAgent(pname, m, ck["platt_cal"], is_legacy=False, probe_mode=pmode, device=cpu)
        h2t._E_POLS[pname] = (ag, fkey, pmode, False)


def _bootstrap_suite_b2_ci(ref_rows: List[Dict[str, Any]], cmp_rows: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    """Asset-clustered paired bootstrap 95% CI on Suite B2 (both-twins solved & probe mass MAE)."""
    ref_l = [r for r in ref_rows if r["twin"] == "light_twin"]
    ref_h = [r for r in ref_rows if r["twin"] == "heavy_twin"]
    cmp_l = [r for r in cmp_rows if r["twin"] == "light_twin"]
    cmp_h = [r for r in cmp_rows if r["twin"] == "heavy_twin"]
    assert len(ref_l) == len(cmp_l) == len(ref_h) == len(cmp_h)

    aids = np.array([r["asset_id"] for r in ref_l])
    uniq = np.unique(aids)
    groups = [np.where(aids == a)[0] for a in uniq]

    rb = np.array([float(a["success"] and b["success"]) for a, b in zip(ref_l, ref_h)])
    cb = np.array([float(a["success"] and b["success"]) for a, b in zip(cmp_l, cmp_h)])
    ru = np.array([0.5 * (a["utility"] + b["utility"]) for a, b in zip(ref_l, ref_h)])
    cu = np.array([0.5 * (a["utility"] + b["utility"]) for a, b in zip(cmp_l, cmp_h)])

    # Pair-level average mass error (when both policies probed)
    rm = np.array([
        0.5 * (a.get("probe_meta", {}).get("mass_err", np.nan) + b.get("probe_meta", {}).get("mass_err", np.nan))
        for a, b in zip(ref_l, ref_h)
    ], dtype=np.float64)
    cm = np.array([
        0.5 * (a.get("probe_meta", {}).get("mass_err", np.nan) + b.get("probe_meta", {}).get("mass_err", np.nan))
        for a, b in zip(cmp_l, cmp_h)
    ], dtype=np.float64)

    rng = np.random.default_rng(2026)
    db, du, dm = [], [], []
    G = len(groups)
    for _ in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, G, size=G)])
        db.append(float((rb[idx].mean() - cb[idx].mean()) * 100.0))
        du.append(float(ru[idx].mean() - cu[idx].mean()))
        valid_m = np.isfinite(rm[idx]) & np.isfinite(cm[idx])
        if valid_m.any():
            dm.append(float(rm[idx][valid_m].mean() - cm[idx][valid_m].mean()))

    def _s(v: List[float], dec: int = 2) -> Dict[str, Any]:
        if not v:
            return {}
        a = np.asarray(v, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), dec),
            "ci95": [round(float(np.percentile(a, 2.5)), dec), round(float(np.percentile(a, 97.5)), dec)],
            "p_gt_0": round(float(np.mean(a > 0.0)), 4),
        }

    return {"n_assets": int(G), "delta_both_pct": _s(db, 2), "delta_util": _s(du, 4), "delta_mmae_kg": _s(dm, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--frozen_epochs", type=int, default=30)
    ap.add_argument("--e2e_epochs", type=int, default=25)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    n_vis_gpus = max(1, torch.cuda.device_count())
    assert n_vis_gpus <= 2, f"GPU etiquette violation: {n_vis_gpus} GPUs visible! Pin CUDA_VISIBLE_DEVICES to <= 2 idle GPUs!"
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1")
    egl_gpu_ids = [int(x.strip()) for x in cvd.split(",") if x.strip().isdigit()] or list(range(n_vis_gpus))

    base_dir = args.work_dir / "datasets" / "real_image_48k"
    sp_dir = args.work_dir / "datasets" / "real_image_48k_spatial2d"
    base_ckpt_dir = args.work_dir / "checkpoints" / "real_image_48k"
    sp_ckpt_dir = args.work_dir / "checkpoints" / "real_image_48k_spatial2d"
    out_json = args.work_dir / "results" / "real_image_48k_spatial2d_fair.json"
    sp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    frozen_specs = [
        {"name": "sp2d_dino_nat_dr_s42",  "use_dr": True,  "seed": 42},
        {"name": "sp2d_dino_nat_dr_s102", "use_dr": True,  "seed": 102},
        {"name": "sp2d_dino_nat_dr_s202", "use_dr": True,  "seed": 202},
        {"name": "sp2d_dino_native_s42",  "use_dr": False, "seed": 42},
    ]
    e2e_specs = [
        {"name": "e2e_sp2d_dino_last2_dr_s42", "arch": "e2e_dino_last2", "seed": 42},
        {"name": "e2e_sp2d_r50_s34_dr_s42",    "arch": "e2e_r50_s34",    "seed": 42},
    ]

    t_all = time.perf_counter()
    offline_runs: Dict[str, Any] = {}

    if not args.skip_train:
        print(f"=== [Part 1A/3] Training 4 Frozen 64-Token Spatial-2D DINOv2 Models on {n_vis_gpus} GPU(s) (CUDA_VISIBLE_DEVICES={cvd}) ===", flush=True)
        # Run 2 at a time across our 2 assigned GPUs!
        for batch_start in range(0, len(frozen_specs), n_vis_gpus):
            chunk = frozen_specs[batch_start : batch_start + n_vis_gpus]
            with ProcessPoolExecutor(max_workers=len(chunk), mp_context=mp.get_context("spawn")) as ex:
                futs = [
                    ex.submit(_train_frozen_spatial_worker, (sp, str(base_dir), str(sp_dir), str(sp_ckpt_dir), gi, args.frozen_epochs, 256))
                    for gi, sp in enumerate(chunk)
                ]
                for fut in futs:
                    r = fut.result()
                    offline_runs[r["run_name"]] = r

        print(f"\n=== [Part 1B/3] Training 2 End-to-End Fine-Tuned Spatial-2D Backbones on Raw 224x224 RGBs ({n_vis_gpus} GPU(s)) ===", flush=True)
        with ProcessPoolExecutor(max_workers=min(n_vis_gpus, len(e2e_specs)), mp_context=mp.get_context("spawn")) as ex:
            futs = [
                ex.submit(_train_e2e_spatial_worker, (sp, str(base_dir), str(sp_dir), str(sp_ckpt_dir), gi % n_vis_gpus, args.e2e_epochs, 64))
                for gi, sp in enumerate(e2e_specs)
            ]
            for fut in futs:
                r = fut.result()
                offline_runs[r["run_name"]] = r
    else:
        for sp in frozen_specs + e2e_specs:
            ck = torch.load(sp_ckpt_dir / f"{sp['name']}.pt", map_location="cpu", weights_only=False)
            offline_runs[sp["name"]] = {
                "run_name": sp["name"], "spec": sp, "n_params": ck["train_meta"]["n_params"],
                "best_ep": ck["train_meta"]["best_ep"], "platt_cal": ck["platt_cal"],
                "evals": ck["evals"], "val_history": ck["train_meta"].get("val_history", []),
            }

    # Compute fast asset-clustered paired bootstrap 95% CIs vs BiContact Zero-RGB s42!
    print("\n=== Computing Offline Asset-Clustered Paired Bootstrap 95% CIs (2,000 resamples) ===", flush=True)
    ref_raw = torch.load(base_ckpt_dir / "bicontact_zero_rgb_s42_eval_rows.pt", map_location="cpu", weights_only=False)
    # Grab exact Zero-RGB neighbor logits from existing per-mode eval on GPU 0
    dev0 = torch.device("cuda:0")
    from scripts.run_pure2d_benchmark import eval_per_mode_auroc
    from scripts.train_real_image_decoupling import _precompute_scene_fps
    ycb = torch.load(base_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(base_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    ck0 = torch.load(base_ckpt_dir / "bicontact_zero_rgb_s42.pt", map_location=dev0, weights_only=False)
    m0 = BiContactOpenWorldModel(**ck0["train_meta"]["model_kwargs"]).to(dev0)
    m0.load_state_dict(ck0["state_dict"], strict=True)
    fps_y = _precompute_scene_fps(ycb["target_pc"], ycb["clutter_pc"], ycb["clutter_mask"], dev0)
    fps_m = _precompute_scene_fps(om["target_pc"], om["clutter_pc"], om["clutter_mask"], dev0)
    ref_nbr_y = eval_per_mode_auroc(m0, ycb, fps_y, "none", "native", dev0)["arrays"]
    ref_nbr_m = eval_per_mode_auroc(m0, om, fps_m, "none", "native", dev0)["arrays"]
    del m0
    torch.cuda.empty_cache()

    offline_paired_cis: Dict[str, Any] = {}
    for sp in frozen_specs + e2e_specs:
        nm = sp["name"]
        cr = torch.load(sp_ckpt_dir / f"{nm}_eval_rows.pt", map_location="cpu", weights_only=False)
        offline_paired_cis[f"zero_rgb_vs_{nm}"] = {
            "ood_ycb_native": _bootstrap_offline_ci(ref_raw["ood_ycb_native"], cr["ood_ycb_native"], ref_nbr_y),
            "ood_ycb_rev":    _bootstrap_offline_ci(ref_raw["ood_ycb_rev"],    cr["ood_ycb_rev"],    ref_nbr_y),
            "ood_mesh_native": _bootstrap_offline_ci(ref_raw["ood_mesh_native"], cr["ood_mesh_native"], ref_nbr_m),
        }

    # Summarize 3-seed Spatial-2D DINOv2 Nat+DR offline mean +/- SD
    s3_sp = [offline_runs[k]["evals"] for k in ("sp2d_dino_nat_dr_s42", "sp2d_dino_nat_dr_s102", "sp2d_dino_nat_dr_s202")]
    sp2d_3seed_offline: Dict[str, Any] = {}
    for sk in ("ood_ycb_native", "ood_ycb_rev", "ood_mesh_native", "b1_material_swap", "b2_physics_swap"):
        sp2d_3seed_offline[sk] = {}
        for mk, mv in s3_sp[0][sk].items():
            if isinstance(mv, (int, float)):
                vals = [x[sk][mk] for x in s3_sp]
                sp2d_3seed_offline[sk][mk] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    # === Part 2: Unified Live 500 Hz Continuous Home-to-Tray Eval (With Same-Run Zero-RGB on A/B1/B2!) ===
    print("\n=== [Part 2/3] Running Unified Live 500 Hz Home-to-Tray Eval (Same-Run Zero-RGB + Spatial-2D + E2E-2D!) ===", flush=True)
    comp = args.work_dir / "assets" / "openworld_compiled"
    pdir = args.work_dir / "assets" / "franka_emika_panda"
    catalog = OpenWorldCatalog(comp)
    vis_catalog = VisualTextureCatalog(comp)
    pools = _scanned_pools(catalog, vis_catalog)

    calib_scenes = h2t.sample_pnp_scenes(80, "seen", 800000, catalog, vis_catalog, pools)
    suite_a_scenes = h2t.sample_pnp_scenes(360, "ood_mix", 810000, catalog, vis_catalog, pools)
    suite_b1_raw = h2t.sample_pnp_scenes(300, "ood_mix", 820000, catalog, vis_catalog, pools)
    suite_b2_raw = h2t.sample_pnp_scenes(300, "ood_mix", 830000, catalog, vis_catalog, pools, balanced_regimes=False)

    b1_mats: Dict[int, Tuple[str, str]] = {}
    for sid, sc in suite_b1_raw:
        rng_m = np.random.default_rng(sid + 91)
        b1_mats[sid] = (
            choose_material_name(vis_catalog, sc.mass, sc.crush_limit, "ood_dark", rng_m),
            choose_material_name(vis_catalog, sc.mass, sc.crush_limit, "ood_light", rng_m),
        )

    b2_twins: List[Tuple[int, str, OpenWorldSceneSpec, OpenWorldSceneSpec]] = []
    for idx, (sid, sc) in enumerate(suite_b2_raw):
        rng_t = np.random.default_rng(sid + 131)
        sc_l, sc_h = copy.deepcopy(sc), copy.deepcopy(sc)
        if idx < 200:
            b2_kind = "compound"
            sc_l.mass, sc_l.crush_limit = float(rng_t.uniform(0.20, 0.38)), float(rng_t.uniform(7.8, 10.4))
            sc_h.mass, sc_h.crush_limit = float(rng_t.uniform(0.95, 1.32)), float(rng_t.uniform(18.0, 25.5))
        else:
            b2_kind = "mass_only"
            sc_l.mass, sc_l.crush_limit = float(rng_t.uniform(0.20, 0.36)), 12.2
            sc_h.mass, sc_h.crush_limit = float(rng_t.uniform(0.95, 1.32)), 12.2
        b2_twins.append((sid, b2_kind, sc_l, sc_h))

    render_tasks = (
        [(sid, sc, None, None) for sid, sc in calib_scenes]
        + [(sid, sc, None, None) for sid, sc in suite_a_scenes]
        + [(sid, sc, b1_mats[sid][0], b1_mats[sid][1]) for sid, sc in suite_b1_raw]
        + [(sid, sc_l, None, None) for sid, _, sc_l, _ in b2_twins]
    )
    t_ren = time.perf_counter()
    feat_map, sample_rgbs = _precompute_spatial_live_features(render_tasks, args.work_dir, sp_ckpt_dir, workers=min(args.workers, 24), egl_gpu_ids=egl_gpu_ids)
    print(f"Precomputed Spatial/E2E vision tokens for {len(feat_map)}/{len(render_tasks)} scenes in {time.perf_counter()-t_ren:.1f}s", flush=True)

    parity_diffs = [
        int(np.max(np.abs(h2t._render_settled_rgb224(sc, catalog, vis_catalog, pdir, None).astype(np.int32) - sample_rgbs[sid].astype(np.int32))))
        for sid, sc in calib_scenes[:3] if sid in sample_rgbs
    ]
    assert max(parity_diffs) <= 2, f"RGB parity failed: {parity_diffs}"

    voi_pols = [
        "bicontact_zero_rgb_voi",
        "sp2d_dino_native_s42",
        "sp2d_dino_nat_dr_s42", "sp2d_dino_nat_dr_s102", "sp2d_dino_nat_dr_s202",
        "e2e_sp2d_dino_last2_dr_s42",
        "e2e_sp2d_r50_s34_dr_s42",
    ]
    suite_a_pols = [
        "bicontact_zero_rgb_prior", "bicontact_zero_rgb_always",
        "sp2d_dino_nat_dr_prior", "e2e_sp2d_dino_last2_dr_prior",
    ] + voi_pols
    suite_b1_pols = voi_pols
    suite_b2_pols = [
        "bicontact_zero_rgb_prior", "bicontact_zero_rgb_voi", "bicontact_zero_rgb_always",
        "sp2d_dino_nat_dr_prior", "e2e_sp2d_dino_last2_dr_prior",
        "sp2d_dino_nat_dr_s42", "sp2d_dino_nat_dr_s102", "sp2d_dino_nat_dr_s202", "sp2d_dino_nat_dr_s42_always",
        "e2e_sp2d_dino_last2_dr_s42", "e2e_sp2d_dino_last2_dr_s42_always",
        "e2e_sp2d_r50_s34_dr_s42", "e2e_sp2d_r50_s34_dr_s42_always",
    ]

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_spatial_eval_worker, initargs=(str(args.work_dir), str(base_ckpt_dir), str(sp_ckpt_dir), n_vis_gpus),
    ) as ex:
        print(f"=== Calibrating Seen-80 VoI Thresholds ({len(voi_pols)} policies) ===", flush=True)
        cal_tasks = [(sid, sc, feat_map[sid]["native"], feat_map[sid]["native"], voi_pols) for sid, sc in calib_scenes if sid in feat_map]
        cal_res = list(ex.map(h2t._worker_calib_job, cal_tasks, chunksize=2))
        vth_map: Dict[str, float] = {}
        voi_calib_stats: Dict[str, Any] = {}
        for pn in voi_pols:
            vns = np.array([c[pn]["voi_net"] for c in cal_res], dtype=np.float64)
            upr = np.array([c[pn]["u_prior"] for c in cal_res], dtype=np.float64)
            upb = np.array([c[pn]["u_probe"] for c in cal_res], dtype=np.float64)
            cands_th = np.unique(np.concatenate([
                np.quantile(vns, np.linspace(0.0, 1.0, 41)),
                [float(vns.min()) - 1e-4, 0.0, 0.02, 0.05, float(vns.max()) + 1e-4],
            ]))
            best_th, best_u = 0.02, -1e9
            for th in cands_th:
                u_mix = float(np.mean(np.where(vns >= th, upb, upr)))
                if u_mix > best_u:
                    best_u, best_th = u_mix, float(th)
            vth_map[pn] = round(best_th, 5)
            voi_calib_stats[pn] = {
                "std": round(float(np.std(vns)), 5),
                "seen_u_prior": round(float(np.mean(upr)), 4),
                "seen_u_always": round(float(np.mean(upb)), 4),
                "seen_u_cal_voi": round(best_u, 4),
                "seen_probe_pct": round(float(np.mean(vns >= best_th)) * 100.0, 1),
            }
        print("Seen VoI thresholds:", json.dumps(vth_map), flush=True)

        print(f"=== Running Suite A-PnP (360 unseen scenes, {len(suite_a_pols)} policies) ===", flush=True)
        a_tasks = [(sid, sc, feat_map[sid]["native"], feat_map[sid]["native"], suite_a_pols, vth_map) for sid, sc in suite_a_scenes if sid in feat_map]
        a_rows_flat = [r for grp in ex.map(h2t._worker_suite_a_job, a_tasks, chunksize=2) for r in grp]
        a_by_pol: Dict[str, List[Dict[str, Any]]] = {pn: [] for pn in suite_a_pols}
        for r in a_rows_flat:
            a_by_pol[r["policy"]].append(r)
        a_summary = {pn: h2t._summarize_pnp_rows(a_by_pol[pn]) for pn in suite_a_pols}
        a_by_quad = {
            pn: {q: h2t._summarize_pnp_rows([r for r in a_by_pol[pn] if r["quadrant"] == q]) for q in h2t.QUADRANTS}
            for pn in suite_a_pols
        }
        for pn in suite_a_pols:
            s = a_summary[pn]
            print(f"  [Suite A] {pn:32s} | Succ={s['success_pct']:5.1f}% | Exc={s['crush_pct']:4.1f}% | Slip={s['slip_pct']:4.1f}% | Prb={s['probe_pct']:5.1f}% | Util={s['utility']:+.4f}", flush=True)

        print(f"=== Running Suite B1-Img (300 paired UV material swaps x 3, {len(suite_b1_pols)} policies) ===", flush=True)
        b1_tasks = [
            (sid, sc, b1_mats[sid][0], b1_mats[sid][1], feat_map[sid], feat_map[sid]["native"], suite_b1_pols, vth_map)
            for sid, sc in suite_b1_raw if sid in feat_map
        ]
        b1_rows_flat = [r for grp in ex.map(h2t._worker_suite_b1_job, b1_tasks, chunksize=2) for r in grp]
        b1_by_pol: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {pn: {} for pn in suite_b1_pols}
        for r in b1_rows_flat:
            b1_by_pol[r["policy"]].setdefault(r["scene_id"], {})[r["appearance"]] = r
        b1_summary: Dict[str, Any] = {}
        for pn in suite_b1_pols:
            pairs = list(b1_by_pol[pn].values())
            nat_r, dk_r, lt_r = [p["native"] for p in pairs], [p["dark_ood"] for p in pairs], [p["light_ood"] for p in pairs]
            m_dl = h2t._pair_flip_metrics(dk_r, lt_r)
            m_nd = h2t._pair_flip_metrics(nat_r, dk_r)
            m_nl = h2t._pair_flip_metrics(nat_r, lt_r)
            b1_summary[pn] = {
                "n_pairs": len(pairs),
                "native": h2t._summarize_pnp_rows(nat_r),
                "dark_ood": h2t._summarize_pnp_rows(dk_r),
                "light_ood": h2t._summarize_pnp_rows(lt_r),
                "dark_vs_light": m_dl, "native_vs_dark": m_nd, "native_vs_light": m_nl,
            }
            print(
                f"  [Suite B1] {pn:28s} | Nat/Dk/Lt={b1_summary[pn]['native']['success_pct']:5.1f}/{b1_summary[pn]['dark_ood']['success_pct']:5.1f}/{b1_summary[pn]['light_ood']['success_pct']:5.1f}% "
                f"| Flip(D-L/N-D/N-L)={m_dl['any_action_flip_pct']:5.1f}/{m_nd['any_action_flip_pct']:5.1f}/{m_nl['any_action_flip_pct']:5.1f}% | OutF={m_dl['outcome_flip_pct']:4.1f}%",
                flush=True,
            )

        print(f"=== Running Suite B2-Img (300 twins = 600 eps, SAME-RUN Zero-RGB + Spatial-2D + E2E-2D!) ===", flush=True)
        b2_tasks = [
            (sid, bk, sc_l, sc_h, feat_map[sid]["native"], feat_map[sid]["native"], suite_b2_pols, vth_map)
            for sid, bk, sc_l, sc_h in b2_twins if sid in feat_map
        ]
        b2_rows_flat = [r for grp in ex.map(h2t._worker_suite_b2_job, b2_tasks, chunksize=2) for r in grp]
        b2_by_pol: Dict[str, List[Dict[str, Any]]] = {pn: [] for pn in suite_b2_pols}
        for r in b2_rows_flat:
            b2_by_pol[r["policy"]].append(r)

        def _sub_b2(rr: List[Dict[str, Any]]) -> Dict[str, Any]:
            sl = [r for r in rr if r["twin"] == "light_twin"]
            sh = [r for r in rr if r["twin"] == "heavy_twin"]
            return {
                "all": h2t._summarize_pnp_rows(rr),
                "both_twins_solved_pct": round(float(np.mean([a["success"] and b["success"] for a, b in zip(sl, sh)])) * 100.0, 2),
                "heavy_minus_light_effort": round(float(np.mean([b["effort"] - a["effort"] for a, b in zip(sl, sh)])), 4),
            }

        b2_summary: Dict[str, Any] = {}
        for pn in suite_b2_pols:
            sub = b2_by_pol[pn]
            b2_summary[pn] = {
                "overall": _sub_b2(sub),
                "compound_twins": _sub_b2([r for r in sub if r["b2_kind"] == "compound"]),
                "mass_only_twins": _sub_b2([r for r in sub if r["b2_kind"] == "mass_only"]),
            }
            ov = b2_summary[pn]["overall"]
            print(
                f"  [Suite B2] {pn:34s} | All={ov['all']['success_pct']:5.1f}% Both={ov['both_twins_solved_pct']:5.1f}% "
                f"| Comp={b2_summary[pn]['compound_twins']['both_twins_solved_pct']:5.1f}% Mass={b2_summary[pn]['mass_only_twins']['both_twins_solved_pct']:5.1f}% | mMAE={ov['all']['probe_mass_mae_kg']}",
                flush=True,
            )

    # Full Asset-Clustered Paired Bootstrap 95% CIs across Suite A & Suite B2 (SAME-RUN!)
    a_cis = {
        f"zero_rgb_voi_vs_{pn}": h2t._asset_bootstrap_pnp(a_by_pol["bicontact_zero_rgb_voi"], a_by_pol[pn])
        for pn in suite_a_pols if pn != "bicontact_zero_rgb_voi"
    }
    b2_cis: Dict[str, Any] = {}
    for pn in ("sp2d_dino_nat_dr_prior", "e2e_sp2d_dino_last2_dr_prior", "sp2d_dino_nat_dr_s42", "e2e_sp2d_dino_last2_dr_s42", "e2e_sp2d_r50_s34_dr_s42"):
        b2_cis[f"zero_rgb_voi_vs_{pn}"] = _bootstrap_suite_b2_ci(b2_by_pol["bicontact_zero_rgb_voi"], b2_by_pol[pn])
    for pn in ("sp2d_dino_nat_dr_s42_always", "e2e_sp2d_dino_last2_dr_s42_always", "e2e_sp2d_r50_s34_dr_s42_always"):
        b2_cis[f"zero_rgb_always_vs_{pn}"] = _bootstrap_suite_b2_ci(b2_by_pol["bicontact_zero_rgb_always"], b2_by_pol[pn])

    # Summarize 3-seed live Suite A / B1 / B2 mean +/- SD for Spatial-2D DINOv2 Nat+DR!
    s3_keys = ("sp2d_dino_nat_dr_s42", "sp2d_dino_nat_dr_s102", "sp2d_dino_nat_dr_s202")
    sp2d_3seed_live = {
        "suite_a_succ_pct": {"mean": round(float(np.mean([a_summary[k]["success_pct"] for k in s3_keys])), 2), "std": round(float(np.std([a_summary[k]["success_pct"] for k in s3_keys])), 2)},
        "suite_a_exc_pct":  {"mean": round(float(np.mean([a_summary[k]["crush_pct"] for k in s3_keys])), 2), "std": round(float(np.std([a_summary[k]["crush_pct"] for k in s3_keys])), 2)},
        "suite_a_util":     {"mean": round(float(np.mean([a_summary[k]["utility"] for k in s3_keys])), 4), "std": round(float(np.std([a_summary[k]["utility"] for k in s3_keys])), 4)},
        "suite_b1_dl_flip": {"mean": round(float(np.mean([b1_summary[k]["dark_vs_light"]["any_action_flip_pct"] for k in s3_keys])), 2), "std": round(float(np.std([b1_summary[k]["dark_vs_light"]["any_action_flip_pct"] for k in s3_keys])), 2)},
        "suite_b1_out_flip":{"mean": round(float(np.mean([b1_summary[k]["dark_vs_light"]["outcome_flip_pct"] for k in s3_keys])), 2), "std": round(float(np.std([b1_summary[k]["dark_vs_light"]["outcome_flip_pct"] for k in s3_keys])), 2)},
        "suite_b2_both_pct":{"mean": round(float(np.mean([b2_summary[k]["overall"]["both_twins_solved_pct"] for k in s3_keys])), 2), "std": round(float(np.std([b2_summary[k]["overall"]["both_twins_solved_pct"] for k in s3_keys])), 2)},
    }

    report = {
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "cuda_visible_devices": cvd,
        "rgb_parity_max_abs_diff_u8": max(parity_diffs),
        "offline_runs": offline_runs,
        "sp2d_3seed_offline": sp2d_3seed_offline,
        "offline_paired_cis": offline_paired_cis,
        "voi_thresholds_seen": vth_map,
        "voi_calib_stats": voi_calib_stats,
        "suite_a_pnp": a_summary,
        "suite_a_by_quadrant": a_by_quad,
        "suite_a_paired_cis": a_cis,
        "suite_b1_material_swap": b1_summary,
        "suite_b2_physics_twins": b2_summary,
        "suite_b2_paired_cis": b2_cis,
        "sp2d_3seed_live": sp2d_3seed_live,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete fair Spatial-2D report -> {out_json} ({report['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
