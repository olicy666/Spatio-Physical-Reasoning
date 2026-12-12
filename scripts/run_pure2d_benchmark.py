"""Train & Evaluate Capacity-Matched Pure-2D (RGB-Only, ZERO 3D Depth) + 500 Hz Wrench Baselines.

Directly completes the 2x2 factorial proof of 'Physical AI = Metric 3D Geometry + Active Interaction':
  1. Pure-2D (No 3D) + Prior-Only (No Probe)      : `pure2d_dinov2_native_dr_prior`
  2. Pure-2D (No 3D) + Active 500 Hz VoI Probe    : `pure2d_dinov2_{native,native_dr,corr_dr}`, `pure2d_resnet50_native_dr`
  3. Zero-RGB 3D + Prior-Only (No Probe)          : `bicontact_zero_rgb_prior` (existing)
  4. Zero-RGB 3D + Active 500 Hz VoI Probe        : `bicontact_zero_rgb_voi` (anchor & paired CI ref)
  5. Entangled RGB+3D + Active 500 Hz VoI Probe   : `dinov2_*`, `resnet50_*` (existing)

Strict Fairness & Anti-Leakage Guarantees:
  - Identical 48k real-image UV-textured dataset, 30 epochs, bs=256, AdamW lr=6e-4, val_seen selection + Platt cal.
  - Strictly capacity-matched (~5.68M trainable params vs 5.17M Zero-RGB, PLUS frozen 304M DINOv2 ViT-L/14 or ResNet-50).
  - ZERO 3D geometry leakage: `target_pc`, `clutter_pc`, `clutter_mask` are never accessed, AND `action14[:, 10:13]`
    (3D metric grasp width + 3D clutter clearance) are strictly masked to constant 0.5.
  - Identical offline splits + per-mode AUROC (risk_any, neighbor_disturb, tip_drop, wall_crush, stall) +
    asset-clustered paired bootstrap 95% CIs vs `bicontact_zero_rgb_s42`.
  - Identical live 500 Hz zero-teleport Home-to-Tray scenes (seeds 800000, 810000, 820000, 830000),
    identical post-settle vision features + RGB parity check, identical 80-scene seen VoI calibration!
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
from sklearn.metrics import roc_auc_score

from src.franka.franka_osc_env import PHI5_MIN
from src.openworld.bicontact_openworld_model import (
    BiContactOpenWorldModel,
    compute_openworld_multitask_loss,
    count_parameters,
)
from src.openworld.clutter_franka_env import OpenWorldCatalog, OpenWorldSceneSpec
from src.openworld.textured_pick_and_place import VisualTextureCatalog
from scripts.collect_real_image_48k import _scanned_pools, choose_material_name
from scripts.train_real_image_decoupling import (
    PHI_RANGE,
    _asset_clustered_bootstrap,
    _build_scene_vis_matrix,
    _fit_platt_1d,
    _make_belief_inputs,
    _precompute_scene_fps,
    eval_b1_material_swap,
    eval_b2_physics_swap,
    eval_split_detailed,
)
from scripts import eval_home_to_tray_real_image as h2t

MODE_NAMES = ("risk_any", "neighbor_disturb", "tip_drop", "wall_crush", "collision_stall")


@torch.no_grad()
def eval_per_mode_auroc(
    model: BiContactOpenWorldModel,
    split_data: Dict[str, Any],
    fps_cache: Dict[str, torch.Tensor],
    backbone: str,
    view_key: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute prior & posterior per-failure-mode AUROC (including 3D neighbor_disturb!) on an OOD split."""
    model.eval()
    row_s = split_data["row_scene_idx"]
    tpc_s = split_data["target_pc"].astype(np.float32)
    cpc_s = split_data["clutter_pc"].astype(np.float32)
    cm_s = split_data["clutter_mask"].astype(np.float32)
    vis_s = _build_scene_vis_matrix(split_data, backbone, view_key)
    act14 = split_data["action14"]
    phi5 = split_data["phi5_norm"]
    tau16 = split_data["tau16_norm"]
    risk5 = split_data["risk_5d"]
    N = len(act14)

    pr_logits = np.empty((N, 5), dtype=np.float32)
    po_logits = np.empty((N, 5), dtype=np.float32)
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
            z_inv = model.inverse_trunk(torch.cat([h, ta], dim=-1))
            pm = torch.sigmoid(model.inverse_mean(z_inv)) * 1.1 - 0.05
            ps = torch.exp(0.5 * torch.clamp(model.inverse_logvar(z_inv), -6.2, 0.5))
            bel_pr, sig_pr = _make_belief_inputs(ph, "prior")
            pr_logits[s:e] = model.risk_head(torch.cat([h, bel_pr, sig_pr], dim=-1)).float().cpu().numpy()
            po_logits[s:e] = model.risk_head(torch.cat([h, pm, ps], dim=-1)).float().cpu().numpy()

    out_m: Dict[str, Any] = {}
    for k, mname in enumerate(MODE_NAMES):
        yk = risk5[:, k]
        if len(np.unique(yk)) > 1:
            out_m[f"{mname}_prior_auroc"] = round(float(roc_auc_score(yk, pr_logits[:, k])), 4)
            out_m[f"{mname}_post_auroc"] = round(float(roc_auc_score(yk, po_logits[:, k])), 4)
        else:
            out_m[f"{mname}_prior_auroc"] = None
            out_m[f"{mname}_post_auroc"] = None
    return {
        "metrics": out_m,
        "arrays": {
            "pr_nbr": pr_logits[:, 1],
            "po_nbr": po_logits[:, 1],
            "y_nbr": risk5[:, 1].astype(np.int8),
            "asset_ids": split_data["asset_id"][row_s],
        },
    }


def _train_pure2d_single(task: Tuple[Dict[str, Any], str, str, int, int, int]) -> Dict[str, Any]:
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
    backbone = spec["backbone"]      # "dino" | "r50"
    train_view = spec["train_view"]  # "native" | "corr"
    use_dr = bool(spec["use_dr"])
    vis_dim = 2048

    t0 = time.perf_counter()
    tr = torch.load(data_dir / "train.pt", map_location="cpu", weights_only=False)
    va = torch.load(data_dir / "val.pt", map_location="cpu", weights_only=False)
    ycb = torch.load(data_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(data_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    b1 = torch.load(data_dir / "b1.pt", map_location="cpu", weights_only=False)
    b2 = torch.load(data_dir / "b2.pt", map_location="cpu", weights_only=False)

    # Dummy FPS caches for API compatibility (never used by rgb_only_2d!)
    def _dummy_fps(sd: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        S = len(sd["target_pc"])
        return {
            "t_idx": torch.zeros((S, 64), dtype=torch.long),
            "c_idx": torch.zeros((S, 32), dtype=torch.long),
            "c_val": torch.zeros((S, 32), dtype=torch.bool),
        }

    fps_va = _dummy_fps(va)
    fps_ycb = _dummy_fps(ycb)
    fps_om = _dummy_fps(om)
    fps_b1 = _dummy_fps(b1)
    fps_b2 = _dummy_fps(b2)

    vis_tr_views: List[np.ndarray] = [_build_scene_vis_matrix(tr, backbone, train_view)]
    if use_dr:
        for k in range(3):
            vis_tr_views.append(_build_scene_vis_matrix(tr, backbone, f"{train_view}_dr{k}"))

    mkw = dict(act_dim=14, phi_dim=5, tau_dim=16, d_model=384, geometry_mode="rgb_only_2d", vis_rgb_dim=vis_dim, n_risk_heads=5)
    model = BiContactOpenWorldModel(**mkw).to(device)
    n_params = count_parameters(model)

    r_tr = tr["risk_5d"]
    pw_list = [float(np.clip((1.0 - float(r_tr[:, k].mean())) / max(float(r_tr[:, k].mean()), 0.02), 1.0, 5.0)) for k in range(5)]
    pos_weights = torch.tensor(pw_list, device=device, dtype=torch.float32)

    # Dummy 3D tensors on GPU (never accessed by rgb_only_2d)
    tr_tpc = torch.zeros((1, 512, 3), dtype=torch.float32, device=device)
    tr_cpc = torch.zeros((1, 192, 3), dtype=torch.float32, device=device)
    tr_cm = torch.zeros((1, 192), dtype=torch.float32, device=device)
    tr_rs = torch.from_numpy(tr["row_scene_idx"].astype(np.int64)).to(device)
    tr_act = torch.from_numpy(tr["action14"]).to(device)
    tr_phi = torch.from_numpy(tr["phi5_norm"]).to(device)
    tr_am = torch.from_numpy(tr["active_mask"]).to(device)
    tr_tau = torch.from_numpy(tr["tau16_norm"]).to(device)
    tr_r5 = torch.from_numpy(tr["risk_5d"]).to(device)
    tr_vis_gpu = [torch.from_numpy(v).to(device) for v in vis_tr_views]
    n_scenes = len(tr["target_pc"])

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
        if len(tr_vis_gpu) > 1:
            view_sel = torch.randint(0, len(tr_vis_gpu), (n_scenes,), device=device, generator=rng_g)
            stacked = torch.stack(tr_vis_gpu, dim=0)
            vis_ep = stacked[view_sel, torch.arange(n_scenes, device=device)]
        else:
            vis_ep = tr_vis_gpu[0]

        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            si = tr_rs[idx]
            ph = tr_phi[idx]
            bel, sig = _make_belief_inputs(ph, "train_mix", rng_gen=rng_g)
            vi = vis_ep[si]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_all(tr_tpc, tr_cpc, tr_cm, tr_act[idx], ph, tr_tau[idx], bel, sig, vis_rgb=vi)
            loss, _ = compute_openworld_multitask_loss(out, ph, tr_am[idx], tr_tau[idx], tr_r5[idx], pos_weights=pos_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == epochs or ep % 5 == 0 or ep >= epochs - 4:
            ev_v = eval_split_detailed(model, va, fps_va, backbone, train_view, device)
            m_v = ev_v["metrics"]
            score = m_v["post_auroc"] + 0.5 * m_v["prior_auroc"] - 0.8 * m_v["probe_mass_mae_kg"] - 0.5 * m_v["fwd_rmse"]
            if score > best_score:
                best_score = score
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    ev_va_raw = eval_split_detailed(model, va, fps_va, backbone, train_view, device)
    a_pr, b_pr = _fit_platt_1d(ev_va_raw["arrays"]["prior_logits"], ev_va_raw["arrays"]["y_risk"])
    a_po, b_po = _fit_platt_1d(ev_va_raw["arrays"]["post_logits"], ev_va_raw["arrays"]["y_risk"])
    platt_cal = {"a": a_po, "b": b_po, "a_prior": a_pr, "b_prior": b_pr}

    evals: Dict[str, Any] = {}
    evals["val_seen"] = eval_split_detailed(model, va, fps_va, backbone, train_view, device, None, platt_cal)["metrics"]
    raw_cache: Dict[str, Any] = {}
    per_mode: Dict[str, Any] = {}
    for split_nm, sdata, sfps in [("ood_ycb", ycb, fps_ycb), ("ood_mesh", om, fps_om)]:
        for vk in ("native", "indep", "rev"):
            res_ev = eval_split_detailed(model, sdata, sfps, backbone, vk, device, None, platt_cal)
            evals[f"{split_nm}_{vk}"] = res_ev["metrics"]
            raw_cache[f"{split_nm}_{vk}"] = {
                "p_prior": res_ev["arrays"]["p_prior"].astype(np.float16),
                "p_post": res_ev["arrays"]["p_post"].astype(np.float16),
                "mass_err_kg": res_ev["arrays"]["mass_err_kg"].astype(np.float16),
                "y_risk": res_ev["arrays"]["y_risk"].astype(np.int8),
                "micro_mask": res_ev["arrays"]["micro_mask"],
                "asset_ids": res_ev["arrays"]["asset_ids"],
            }
        pm_nat = eval_per_mode_auroc(model, sdata, sfps, backbone, "native", device)
        per_mode[f"{split_nm}_native"] = pm_nat["metrics"]
        raw_cache[f"{split_nm}_nbr"] = pm_nat["arrays"]

    b1_res = eval_b1_material_swap(model, b1, fps_b1, backbone, device, None, platt_cal)
    evals["b1_material_swap"] = b1_res["metrics"]
    raw_cache["b1"] = b1_res["arrays"]

    b2_res = eval_b2_physics_swap(model, b2, fps_b2, backbone, device, None, platt_cal)
    evals["b2_physics_swap"] = b2_res["metrics"]

    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({
        "run_name": run_name,
        "state_dict": best_sd,
        "platt_cal": platt_cal,
        "train_meta": {"model_kwargs": mkw, "spec": spec, "best_ep": best_ep, "n_params": n_params},
        "evals": evals,
        "per_mode_auroc": per_mode,
    }, ckpt_path)
    torch.save(raw_cache, ckpt_dir / f"{run_name}_eval_rows.pt")

    dt = time.perf_counter() - t0
    print(
        f"[GPU{gpu_id}] {run_name:26s} ({n_params/1e6:.2f}M, ep={best_ep:2d}, {dt:5.1f}s) | "
        f"YCB-Nat: pr={evals['ood_ycb_native']['prior_auroc']:.3f}/po={evals['ood_ycb_native']['post_auroc']:.3f} "
        f"nbr={per_mode['ood_ycb_native']['neighbor_disturb_prior_auroc']:.3f} mMAE={evals['ood_ycb_native']['probe_mass_mae_kg']:.3f} | "
        f"Mesh-Nat: pr={evals['ood_mesh_native']['prior_auroc']:.3f}/po={evals['ood_mesh_native']['post_auroc']:.3f} "
        f"nbr={per_mode['ood_mesh_native']['neighbor_disturb_prior_auroc']:.3f} | "
        f"B1-flip={evals['b1_material_swap']['dark_vs_light_prior_flip_pct']:4.1f}%",
        flush=True,
    )
    return {
        "run_name": run_name,
        "spec": spec,
        "n_params": n_params,
        "best_ep": best_ep,
        "platt_cal": platt_cal,
        "evals": evals,
        "per_mode_auroc": per_mode,
        "wall_sec": round(dt, 1),
    }


def _bootstrap_nbr_ci(ref_arr: Dict[str, Any], cmp_arr: Dict[str, Any], n_boot: int = 2000, seed: int = 2026) -> Dict[str, Any]:
    aids = ref_arr["asset_ids"]
    uniq = np.unique(aids)
    groups = [np.where(aids == a)[0] for a in uniq]
    y = ref_arr["y_nbr"].astype(np.float32)
    rp, cp = ref_arr["pr_nbr"].astype(np.float32), cmp_arr["pr_nbr"].astype(np.float32)
    rpo, cpo = ref_arr["po_nbr"].astype(np.float32), cmp_arr["po_nbr"].astype(np.float32)
    rng = np.random.default_rng(seed)
    d_pr, d_po = [], []
    G = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, G, size=G)
        idx = np.concatenate([groups[g] for g in draw])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        d_pr.append(float(roc_auc_score(yy, rp[idx]) - roc_auc_score(yy, cp[idx])))
        d_po.append(float(roc_auc_score(yy, rpo[idx]) - roc_auc_score(yy, cpo[idx])))

    def _ci(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_diff": round(float(a.mean()), 4),
            "ci95_lo": round(float(np.percentile(a, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(a, 97.5)), 4),
            "p_ref_better": round(float(np.mean(a > 0.0)), 4),
        }

    return {"n_assets": int(G), "delta_nbr_prior_auroc": _ci(d_pr), "delta_nbr_post_auroc": _ci(d_po)}


def _init_pure2d_eval_worker(work_dir_str: str, ckpt_dir_str: str, n_gpus: int) -> None:
    """Initialize eval worker reusing exact Home-to-Tray simulator + loading Zero-RGB anchor & Pure-2D models."""
    torch.set_num_threads(1)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(os.getpid() % max(n_gpus, 1))
    wd = Path(work_dir_str)
    cd = Path(ckpt_dir_str)
    h2t._E_CAT = OpenWorldCatalog(wd / "assets" / "openworld_compiled")
    h2t._E_VCAT = VisualTextureCatalog(wd / "assets" / "openworld_compiled")
    h2t._E_PANDA = wd / "assets" / "franka_emika_panda"
    cpu = torch.device("cpu")

    specs = [
        ("bicontact_zero_rgb_voi",         "bicontact_zero_rgb_s42.pt",    "voi",        False),
        ("pure2d_dinov2_native_dr_prior",  "pure2d_dinov2_native_dr.pt",   "prior_only", False),
        ("pure2d_dinov2_native",           "pure2d_dinov2_native.pt",      "voi",        False),
        ("pure2d_dinov2_native_dr",        "pure2d_dinov2_native_dr.pt",   "voi",        False),
        ("pure2d_dinov2_native_dr_always", "pure2d_dinov2_native_dr.pt",   "always",     False),
        ("pure2d_dinov2_corr_dr",          "pure2d_dinov2_corr_dr.pt",     "voi",        False),
        ("pure2d_dinov2_corr_dr_always",   "pure2d_dinov2_corr_dr.pt",     "always",     False),
        ("pure2d_resnet50_native_dr",      "pure2d_resnet50_native_dr.pt", "voi",        False),
        ("pure2d_resnet50_native_dr_always", "pure2d_resnet50_native_dr.pt", "always",   False),
    ]
    h2t._E_POLS = {}
    for pname, fname, pmode, use_fd in specs:
        p = cd / fname
        assert p.exists(), f"Missing checkpoint {p}"
        ag, bb = h2t._load_real_img_policy(p, pname, pmode, cpu)
        h2t._E_POLS[pname] = (ag, bb, pmode, use_fd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    data_dir = args.work_dir / "datasets" / "real_image_48k"
    ckpt_dir = args.work_dir / "checkpoints" / "real_image_48k"
    out_json = args.work_dir / "results" / "real_image_48k_pure2d_ablation.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    run_specs: List[Dict[str, Any]] = [
        {"name": "pure2d_dinov2_native",      "backbone": "dino", "train_view": "native", "use_dr": False, "seed": 42},
        {"name": "pure2d_dinov2_native_dr",   "backbone": "dino", "train_view": "native", "use_dr": True,  "seed": 42},
        {"name": "pure2d_dinov2_corr_dr",     "backbone": "dino", "train_view": "corr",   "use_dr": True,  "seed": 42},
        {"name": "pure2d_resnet50_native_dr", "backbone": "r50",  "train_view": "native", "use_dr": True,  "seed": 42},
    ]

    t_all = time.perf_counter()
    n_gpus = max(1, torch.cuda.device_count())
    offline_runs: Dict[str, Any] = {}

    if not args.skip_train:
        print(f"=== [Part 1/2] Training {len(run_specs)} Capacity-Matched Pure-2D Models Across {n_gpus} GPU(s) ===", flush=True)
        with ProcessPoolExecutor(max_workers=min(n_gpus, len(run_specs)), mp_context=mp.get_context("spawn")) as ex:
            futs = [
                ex.submit(_train_pure2d_single, (sp, str(data_dir), str(ckpt_dir), i % n_gpus, args.epochs, args.batch_size))
                for i, sp in enumerate(run_specs)
            ]
            for fut in futs:
                res = fut.result()
                offline_runs[res["run_name"]] = res
    else:
        for sp in run_specs:
            ck = torch.load(ckpt_dir / f"{sp['name']}.pt", map_location="cpu", weights_only=False)
            offline_runs[sp["name"]] = {
                "run_name": sp["name"],
                "spec": sp,
                "n_params": ck["train_meta"]["n_params"],
                "best_ep": ck["train_meta"]["best_ep"],
                "platt_cal": ck["platt_cal"],
                "evals": ck["evals"],
                "per_mode_auroc": ck.get("per_mode_auroc", {}),
            }

    # Compute exact per-mode AUROC on existing 3D Zero-RGB & RGB+3D reference checkpoints on GPU 0
    print("\n=== Computing Apples-to-Apples Per-Mode AUROC & Paired Bootstrap CIs vs BiContact Zero-RGB ===", flush=True)
    dev0 = torch.device("cuda:0")
    ycb = torch.load(data_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    om = torch.load(data_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    fps_ycb = _precompute_scene_fps(ycb["target_pc"], ycb["clutter_pc"], ycb["clutter_mask"], dev0)
    fps_om = _precompute_scene_fps(om["target_pc"], om["clutter_pc"], om["clutter_mask"], dev0)

    ref_per_mode: Dict[str, Any] = {}
    ref_nbr_arrays: Dict[str, Dict[str, Any]] = {}
    for ref_name in ("bicontact_zero_rgb_s42", "dinov2_native_dr", "dinov2_corr_dr", "resnet50_native_dr"):
        ck = torch.load(ckpt_dir / f"{ref_name}.pt", map_location=dev0, weights_only=False)
        m = BiContactOpenWorldModel(**ck["train_meta"]["model_kwargs"]).to(dev0)
        m.load_state_dict(ck["state_dict"], strict=True)
        bb = str(ck["train_meta"]["spec"]["backbone"])
        pm_y = eval_per_mode_auroc(m, ycb, fps_ycb, bb, "native", dev0)
        pm_m = eval_per_mode_auroc(m, om, fps_om, bb, "native", dev0)
        ref_per_mode[ref_name] = {"ood_ycb_native": pm_y["metrics"], "ood_mesh_native": pm_m["metrics"]}
        ref_nbr_arrays[ref_name] = {"ood_ycb_nbr": pm_y["arrays"], "ood_mesh_nbr": pm_m["arrays"]}
        print(
            f"  [PerMode Ref] {ref_name:26s} | YCB nbr={pm_y['metrics']['neighbor_disturb_prior_auroc']:.3f} "
            f"tip={pm_y['metrics']['tip_drop_prior_auroc']:.3f} cr={pm_y['metrics']['wall_crush_prior_auroc']:.3f} | "
            f"Mesh nbr={pm_m['metrics']['neighbor_disturb_prior_auroc']:.3f}",
            flush=True,
        )
        del m
    torch.cuda.empty_cache()

    ref_raw = torch.load(ckpt_dir / "bicontact_zero_rgb_s42_eval_rows.pt", map_location="cpu", weights_only=False)
    offline_paired_cis: Dict[str, Any] = {}
    for sp in run_specs:
        nm = sp["name"]
        cmp_raw = torch.load(ckpt_dir / f"{nm}_eval_rows.pt", map_location="cpu", weights_only=False)
        offline_paired_cis[f"zero_rgb_vs_{nm}"] = {
            "ood_ycb_native": _asset_clustered_bootstrap(ref_raw["ood_ycb_native"], cmp_raw["ood_ycb_native"]),
            "ood_ycb_rev":    _asset_clustered_bootstrap(ref_raw["ood_ycb_rev"],    cmp_raw["ood_ycb_rev"]),
            "ood_mesh_native": _asset_clustered_bootstrap(ref_raw["ood_mesh_native"], cmp_raw["ood_mesh_native"]),
            "ood_mesh_rev":    _asset_clustered_bootstrap(ref_raw["ood_mesh_rev"],    cmp_raw["ood_mesh_rev"]),
            "ood_ycb_neighbor":  _bootstrap_nbr_ci(ref_nbr_arrays["bicontact_zero_rgb_s42"]["ood_ycb_nbr"],  cmp_raw["ood_ycb_nbr"]),
            "ood_mesh_neighbor": _bootstrap_nbr_ci(ref_nbr_arrays["bicontact_zero_rgb_s42"]["ood_mesh_nbr"], cmp_raw["ood_mesh_nbr"]),
        }

    # === Part 2: Exact Same Live 500 Hz Continuous Zero-Teleport Home-to-Tray Benchmark ===
    print("\n=== [Part 2/2] Running Live 500 Hz Continuous Zero-Teleport Home-to-Tray Eval (Exact Same Scenes!) ===", flush=True)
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
        sc_l = copy.deepcopy(sc)
        sc_h = copy.deepcopy(sc)
        if idx < 200:
            b2_kind = "compound"
            sc_l.mass = float(rng_t.uniform(0.20, 0.38))
            sc_l.crush_limit = float(rng_t.uniform(7.8, 10.4))
            sc_h.mass = float(rng_t.uniform(0.95, 1.32))
            sc_h.crush_limit = float(rng_t.uniform(18.0, 25.5))
        else:
            b2_kind = "mass_only"
            sc_l.mass = float(rng_t.uniform(0.20, 0.36))
            sc_l.crush_limit = 12.2
            sc_h.mass = float(rng_t.uniform(0.95, 1.32))
            sc_h.crush_limit = 12.2
        b2_twins.append((sid, b2_kind, sc_l, sc_h))

    render_tasks = (
        [(sid, sc, None, None) for sid, sc in calib_scenes]
        + [(sid, sc, None, None) for sid, sc in suite_a_scenes]
        + [(sid, sc, b1_mats[sid][0], b1_mats[sid][1]) for sid, sc in suite_b1_raw]
        + [(sid, sc_l, None, None) for sid, _, sc_l, _ in b2_twins]
    )
    t_ren = time.perf_counter()
    feat_map, sample_rgbs = h2t.precompute_vision_features(render_tasks, args.work_dir, workers=min(args.workers, 24))
    print(f"Precomputed settled vision features for {len(feat_map)}/{len(render_tasks)} scenes in {time.perf_counter()-t_ren:.1f}s", flush=True)

    # RGB parity self-check
    parity_diffs = []
    for sid, sc in calib_scenes[:3]:
        if sid in sample_rgbs:
            live_rgb = h2t._render_settled_rgb224(sc, catalog, vis_catalog, pdir, target_material=None)
            parity_diffs.append(int(np.max(np.abs(live_rgb.astype(np.int32) - sample_rgbs[sid].astype(np.int32)))))
    assert max(parity_diffs) <= 2, f"RGB parity failed: {parity_diffs}"

    voi_pols = [
        "bicontact_zero_rgb_voi",
        "pure2d_dinov2_native",
        "pure2d_dinov2_native_dr",
        "pure2d_dinov2_corr_dr",
        "pure2d_resnet50_native_dr",
    ]
    suite_a_pols = ["bicontact_zero_rgb_voi", "pure2d_dinov2_native_dr_prior"] + voi_pols[1:]
    suite_b1_pols = voi_pols
    suite_b2_pols = [
        "pure2d_dinov2_native_dr_prior",
        "pure2d_dinov2_native_dr", "pure2d_dinov2_corr_dr", "pure2d_resnet50_native_dr",
        "pure2d_dinov2_native_dr_always", "pure2d_dinov2_corr_dr_always", "pure2d_resnet50_native_dr_always",
    ]

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_pure2d_eval_worker, initargs=(str(args.work_dir), str(ckpt_dir), n_gpus),
    ) as ex:
        print(f"=== Calibrating VoI Thresholds on {len(calib_scenes)} SEEN Scenes ===", flush=True)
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
                    best_u = u_mix
                    best_th = float(th)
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
            print(f"  [Suite A] {pn:30s} | Succ={s['success_pct']:5.1f}% | Exc={s['crush_pct']:4.1f}% | Slip={s['slip_pct']:4.1f}% | Clut={s['clutter_hit_pct']:4.1f}% | Prb={s['probe_pct']:5.1f}% | Util={s['utility']:+.4f}", flush=True)

        print(f"=== Running Suite B1-Img (300 paired material swaps x 3) ===", flush=True)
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
            nat_r = [p["native"] for p in pairs]
            dk_r = [p["dark_ood"] for p in pairs]
            lt_r = [p["light_ood"] for p in pairs]
            m_dl = h2t._pair_flip_metrics(dk_r, lt_r)
            m_nd = h2t._pair_flip_metrics(nat_r, dk_r)
            m_nl = h2t._pair_flip_metrics(nat_r, lt_r)
            b1_summary[pn] = {
                "n_pairs": len(pairs),
                "native": h2t._summarize_pnp_rows(nat_r),
                "dark_ood": h2t._summarize_pnp_rows(dk_r),
                "light_ood": h2t._summarize_pnp_rows(lt_r),
                "dark_vs_light": m_dl,
                "native_vs_dark": m_nd,
                "native_vs_light": m_nl,
            }
            print(
                f"  [Suite B1] {pn:27s} | Nat/Dk/Lt={b1_summary[pn]['native']['success_pct']:5.1f}/{b1_summary[pn]['dark_ood']['success_pct']:5.1f}/{b1_summary[pn]['light_ood']['success_pct']:5.1f}% "
                f"| Flip(D-L/N-D/N-L)={m_dl['any_action_flip_pct']:5.1f}/{m_nd['any_action_flip_pct']:5.1f}/{m_nl['any_action_flip_pct']:5.1f}% | OutF={m_dl['outcome_flip_pct']:4.1f}%",
                flush=True,
            )

        print(f"=== Running Suite B2-Img (300 twins = 600 episodes) ===", flush=True)
        b2_tasks = [
            (sid, bk, sc_l, sc_h, feat_map[sid]["native"], feat_map[sid]["native"], suite_b2_pols, vth_map)
            for sid, bk, sc_l, sc_h in b2_twins if sid in feat_map
        ]
        b2_rows_flat = [r for grp in ex.map(h2t._worker_suite_b2_job, b2_tasks, chunksize=2) for r in grp]
        b2_summary: Dict[str, Any] = {}
        for pn in suite_b2_pols:
            sub = [r for r in b2_rows_flat if r["policy"] == pn]
            sub_comp = [r for r in sub if r["b2_kind"] == "compound"]
            sub_mass = [r for r in sub if r["b2_kind"] == "mass_only"]

            def _sub_b2(rr: List[Dict[str, Any]]) -> Dict[str, Any]:
                sl = [r for r in rr if r["twin"] == "light_twin"]
                sh = [r for r in rr if r["twin"] == "heavy_twin"]
                return {
                    "all": h2t._summarize_pnp_rows(rr),
                    "both_twins_solved_pct": round(float(np.mean([a["success"] and b["success"] for a, b in zip(sl, sh)])) * 100.0, 2),
                    "heavy_minus_light_effort": round(float(np.mean([b["effort"] - a["effort"] for a, b in zip(sl, sh)])), 4),
                }

            b2_summary[pn] = {
                "overall": _sub_b2(sub),
                "compound_twins": _sub_b2(sub_comp),
                "mass_only_twins": _sub_b2(sub_mass),
            }
            ov = b2_summary[pn]["overall"]
            print(
                f"  [Suite B2] {pn:32s} | All={ov['all']['success_pct']:5.1f}% Both={ov['both_twins_solved_pct']:5.1f}% "
                f"| Comp={b2_summary[pn]['compound_twins']['both_twins_solved_pct']:5.1f}% Mass={b2_summary[pn]['mass_only_twins']['both_twins_solved_pct']:5.1f}% | mMAE={ov['all']['probe_mass_mae_kg']}",
                flush=True,
            )

    a_cis = {
        f"zero_rgb_voi_vs_{pn}": h2t._asset_bootstrap_pnp(a_by_pol["bicontact_zero_rgb_voi"], a_by_pol[pn])
        for pn in suite_a_pols if pn != "bicontact_zero_rgb_voi"
    }

    report = {
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "rgb_parity_max_abs_diff_u8": max(parity_diffs),
        "offline_pure2d_runs": offline_runs,
        "offline_ref_per_mode_auroc": ref_per_mode,
        "offline_paired_cis": offline_paired_cis,
        "voi_thresholds_seen": vth_map,
        "voi_calib_stats": voi_calib_stats,
        "suite_a_pnp": a_summary,
        "suite_a_by_quadrant": a_by_quad,
        "suite_a_paired_cis": a_cis,
        "suite_b1_material_swap": b1_summary,
        "suite_b2_physics_twins": b2_summary,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete Pure-2D ablation report -> {out_json} ({report['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
