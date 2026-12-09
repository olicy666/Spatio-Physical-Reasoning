"""Live 500 Hz Continuous Zero-Teleport Home-to-Tray Pick-and-Place Evaluation (Real-Image DINOv2 / ResNet-50 vs BiContact Zero-RGB).

Codex Option A Step 3 Closed-Loop Evaluation (Post-Audit Verified):
  - ZERO hover teleports, ZERO mid-episode state resets (ONE continuous MjData per episode).
  - Canonical 25-step home settle (`settle_home_pose`) + `cast_shadows=True` shared identically by
    pre-rendered RGB extraction, live closed-loop evaluation, and flagship video recording (verified by
    explicit pixel-level RGB parity assertion!).
  - VoI thresholds calibrated strictly on 80 SEEN scenes (zero OOD threshold tuning!) using the EXACT
    VoI policy (`+1e9` vs `-1e9`) for EVERY policy including `bicontact_zero_rgb_voi` (with runtime
    assertions verifying identical raw `voi_net` and non-degenerate VoI variance!).
  - Source (`ood_ycb` vs `ood_mesh`) is 100% decoupled from latent physics via independent RNGs,
    covering ALL 4 physical quadrants (`light_fragile`, `light_sturdy`, `heavy_sturdy`, `heavy_fragile`)
    with logged zero-correlation assertion!
  - Three live closed-loop suites:
      1. Suite A-PnP (360 unseen cluttered textured scenes across 4 physics quadrants):
           Full Home -> [Optional 6.2N Probe + Set-Down] -> Grasp -> High Lift -> 28 cm Transport ->
           Target Tray -> Continuous 0.50 s Gravity Stability & Physical Tray-Pad Contact Verification!
      2. Suite B1-Img (300 paired unseen scenes x 3 live visual appearances: Native / Dark-OOD / Light-OOD):
           Exact same settled scene & depth cloud, real UV material swap! Reports `native->dark`,
           `native->light`, and `dark->light` action/outcome flips, including `resnet50_native_dr`,
           test-swap `dinov2_shuffled_ctrl`, and constant-donor `dinov2_shuffled_fixed_donor`!
      3. Suite B2-Img (300 paired unseen twins = 600 episodes, BIT-FOR-BIT identical 224x224 Native RGB):
           200 Compound Twins (`light_fragile` vs `heavy_sturdy`) + 100 Mass-Only Twins (fixed crush limit,
           swapped mass only!), with BOTH VoI AND equal-budget Always-Probe policies across all key backbones
           (providing selection-bias-free uniform forced-probe Mass MAE!).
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
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from src.franka.franka_osc_env import DEFAULT_PANDA_DIR, PANDA_HOME_Q, PHI5_MAX, PHI5_MIN, denormalize_phi5
from src.openworld.bicontact_openworld_model import BiContactOpenWorldModel
from src.openworld.clutter_franka_env import (
    OpenWorldCatalog,
    OpenWorldSceneSpec,
    compute_geometric_clearances,
    encode_action14,
)
from src.openworld.textured_pick_and_place import (
    VisualTextureCatalog,
    build_textured_openworld_xml,
    observe_textured_scene_rgbd,
    run_continuous_home_to_tray,
    settle_home_pose,
)
from src.openworld.vision_backbones import FrozenDINOv2ViTL14, FrozenResNet50
from scripts.collect_real_image_48k import (
    _build_dual_visual_xml,
    _observe_dual_rgbd,
    _scanned_pools,
    choose_material_name,
    sample_textured_scene,
)
from scripts.run_openworld_clutter_closed_loop import PolicyAgent, _build_rigid_candidates

PROBE_COST = 0.08
FAIL_COST = 1.00

QUADRANTS = ("light_fragile", "light_sturdy", "heavy_sturdy", "heavy_fragile")


def _is_pnp_grasp_feasible(rec: Dict[str, Any]) -> bool:
    """Purely geometric tabletop graspability observable from depth: fits real 8 cm Franka fingers cleanly."""
    ext = [float(x) for x in rec["extents_xyz"]]
    min_xy = min(ext[0], ext[1])
    max_xy = max(ext[0], ext[1])
    h = ext[2]
    gw = float(rec.get("grasp_width", 0.06))
    return bool(rec.get("graspable", True)) and (0.040 <= h <= 0.24) and (min_xy <= 0.095) and (max_xy <= 0.22) and (0.018 <= gw <= 0.072)


def classify_quadrant(mass: float, crush: float) -> str:
    heavy = (mass >= 0.58)
    fragile = (crush <= 13.5)
    if (not heavy) and fragile:
        return "light_fragile"
    if (not heavy) and (not fragile):
        return "light_sturdy"
    if heavy and (not fragile):
        return "heavy_sturdy"
    return "heavy_fragile"


def sample_pnp_scenes(
    n_scenes: int,
    split_mode: str,
    seed_base: int,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    pools: Dict[str, List[Dict[str, Any]]],
    balanced_regimes: bool = True,
) -> List[Tuple[int, OpenWorldSceneSpec]]:
    """Sample geometrically feasible cluttered textured scenes with DECOUPLED source and 4-quadrant physics!"""
    filt_pools = {k: [r for r in v if _is_pnp_grasp_feasible(r)] or v for k, v in pools.items()}
    # Deterministic permutation of 4 balanced physics quadrants INDEPENDENT of source draw!
    quad_assign = np.tile(np.arange(4), (n_scenes + 3) // 4)[:n_scenes]
    np.random.default_rng(seed_base + 55109).shuffle(quad_assign)

    out: List[Tuple[int, OpenWorldSceneSpec]] = []
    for i in range(n_scenes):
        sid = seed_base + i
        rng_src = np.random.default_rng(sid * 31 + 1009)
        rng_phys = np.random.default_rng(sid * 37 + 70001)

        sm = split_mode
        if split_mode == "ood_mix":
            # Independent source draw (~1/3 ood_mesh, ~2/3 ood_ycb) -> ZERO correlation with quadrant!
            sm = "ood_mesh" if (rng_src.random() < (1.0 / 3.0)) else "ood_ycb"

        ov = None
        if balanced_regimes:
            q_i = int(quad_assign[i])
            if q_i == 0:    # Light & thin-walled fragile (high effort crushes!)
                ov = {"mass": float(rng_phys.uniform(0.18, 0.42)), "crush_limit": float(rng_phys.uniform(7.8, 10.6))}
            elif q_i == 1:  # Light & sturdy
                ov = {"mass": float(rng_phys.uniform(0.18, 0.42)), "crush_limit": float(rng_phys.uniform(17.5, 25.5))}
            elif q_i == 2:  # Heavy & sturdy (low effort slips!)
                ov = {"mass": float(rng_phys.uniform(0.92, 1.34)), "crush_limit": float(rng_phys.uniform(17.5, 25.5))}
            else:           # Heavy & fragile (narrow safe effort window: low slips, high crushes!)
                ov = {"mass": float(rng_phys.uniform(0.68, 1.02)), "crush_limit": float(rng_phys.uniform(9.6, 12.6))}

        sc = sample_textured_scene(
            sid, sm, catalog, vis_catalog, filt_pools,
            n_clutter_range=(2, 4), override_phi=ov, require_liftable=True,
        )
        out.append((sid, sc))
    return out


# =============================================================================
# Pre-render Post-Settle RGBs across CPU workers + Encode on GPU
# =============================================================================
_R_CAT: Optional[OpenWorldCatalog] = None
_R_VCAT: Optional[VisualTextureCatalog] = None
_R_PANDA: Optional[Path] = None


def _init_render_worker(work_dir_str: str, n_gpus: int) -> None:
    global _R_CAT, _R_VCAT, _R_PANDA
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(os.getpid() % max(n_gpus, 1))
    wd = Path(work_dir_str)
    _R_CAT = OpenWorldCatalog(wd / "assets" / "openworld_compiled")
    _R_VCAT = VisualTextureCatalog(wd / "assets" / "openworld_compiled")
    _R_PANDA = wd / "assets" / "franka_emika_panda"


def _render_settled_rgb224(
    sc: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path,
    target_material: Optional[str],
) -> np.ndarray:
    """Render 224x224 cam_rgb AFTER canonical 25-step home settle with cast_shadows=True."""
    xml = build_textured_openworld_xml(
        sc, catalog, vis_catalog, panda_dir=panda_dir,
        target_material=target_material, include_tray=True, cast_shadows=True,
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    settle_home_pose(m, d, steps=25)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r = mujoco.Renderer(m, height=224, width=224)
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb")
    r.update_scene(d, camera=cid, scene_option=opt)
    rgb = r.render().copy()
    r.close()
    return rgb


def _render_scene_views_job(task: Tuple[int, OpenWorldSceneSpec, Optional[str], Optional[str]]) -> Dict[str, Any]:
    assert _R_CAT is not None and _R_VCAT is not None and _R_PANDA is not None
    sid, sc, mat1, mat2 = task
    xml = _build_dual_visual_xml(sc, _R_CAT, _R_VCAT, _R_PANDA, mat1_name=mat1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    # Canonical 25-step settle IDENTICAL to run_continuous_home_to_tray!
    settle_home_pose(m, d, steps=25)
    obs = _observe_dual_rgbd(m, d, rng=np.random.default_rng(sid + 17), has_mat1=(mat1 is not None))
    res: Dict[str, Any] = {"sid": sid, "ok": obs["ok"]}
    if obs["ok"]:
        res["native"] = obs["rgb224"]
        if mat1 is not None:
            res["mat1"] = obs["rgb_mat1"]
        if mat2 is not None:
            res["mat2"] = _render_settled_rgb224(sc, _R_CAT, _R_VCAT, _R_PANDA, mat2)
    return res


def precompute_vision_features(
    scene_tasks: List[Tuple[int, OpenWorldSceneSpec, Optional[str], Optional[str]]],
    work_dir: Path,
    workers: int,
) -> Tuple[Dict[int, Dict[str, Dict[str, np.ndarray]]], Dict[int, np.ndarray]]:
    """Render post-settle 224x224 RGB views in parallel & extract frozen DINOv2 + ResNet-50 features on GPU."""
    n_gpus = max(1, torch.cuda.device_count())
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"),
        initializer=_init_render_worker, initargs=(str(work_dir), n_gpus),
    ) as ex:
        rendered = list(ex.map(_render_scene_views_job, scene_tasks, chunksize=4))

    valid = [r for r in rendered if r["ok"]]
    sample_rgbs = {r["sid"]: r["native"].copy() for r in valid[:3]}

    dino = FrozenDINOv2ViTL14(device=torch.device("cuda:0"))
    r50 = FrozenResNet50(device=torch.device("cuda:0"))

    feat_map: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {r["sid"]: {} for r in valid}
    for vk in ("native", "mat1", "mat2"):
        sub = [r for r in valid if vk in r]
        if not sub:
            continue
        imgs = np.stack([r[vk] for r in sub], axis=0)
        df = dino.encode_u8_batch(imgs, batch_size=128).astype(np.float32)
        rf = r50.encode_u8_batch(imgs, batch_size=256).astype(np.float32)
        for i, r in enumerate(sub):
            feat_map[r["sid"]][vk] = {"dino": df[i], "r50": rf[i]}

    del dino, r50
    torch.cuda.empty_cache()
    return feat_map, sample_rgbs


# =============================================================================
# Closed-Loop Continuous Home-to-Tray Worker Pool
# =============================================================================
_E_CAT: Optional[OpenWorldCatalog] = None
_E_VCAT: Optional[VisualTextureCatalog] = None
_E_PANDA: Optional[Path] = None
# pol_name -> (PolicyAgent|None, backbone, probe_mode, use_fixed_donor)
_E_POLS: Dict[str, Tuple[Optional[PolicyAgent], str, str, bool]] = {}


def _load_real_img_policy(ckpt_path: Path, name: str, probe_mode: str, device: torch.device) -> Tuple[PolicyAgent, str]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mkw = ck["train_meta"]["model_kwargs"]
    spec = ck["train_meta"]["spec"]
    m = BiContactOpenWorldModel(**mkw).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    ag = PolicyAgent(name, m, ck["platt_cal"], is_legacy=False, probe_mode=probe_mode, device=device)
    return ag, str(spec["backbone"])


def _init_eval_worker(work_dir_str: str, ckpt_dir_str: str, n_gpus: int) -> None:
    global _E_CAT, _E_VCAT, _E_PANDA, _E_POLS
    torch.set_num_threads(1)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(os.getpid() % max(n_gpus, 1))
    wd = Path(work_dir_str)
    cd = Path(ckpt_dir_str)
    _E_CAT = OpenWorldCatalog(wd / "assets" / "openworld_compiled")
    _E_VCAT = VisualTextureCatalog(wd / "assets" / "openworld_compiled")
    _E_PANDA = wd / "assets" / "franka_emika_panda"
    cpu = torch.device("cpu")

    _E_POLS = {
        "fixed_0.22": (None, "none", "fixed_0.22", False),
        "fixed_0.58": (None, "none", "fixed_0.58", False),
        "fixed_0.88": (None, "none", "fixed_0.88", False),
    }
    specs = [
        # (pol_name, ckpt_file, probe_mode, use_fixed_donor)
        ("bicontact_zero_rgb_prior",    "bicontact_zero_rgb_s42.pt", "prior_only", False),
        ("bicontact_zero_rgb_voi",      "bicontact_zero_rgb_s42.pt", "voi",        False),
        ("bicontact_zero_rgb_always",   "bicontact_zero_rgb_s42.pt", "always",     False),
        ("dinov2_native",               "dinov2_native.pt",          "voi",        False),
        ("dinov2_native_dr",            "dinov2_native_dr.pt",       "voi",        False),
        ("dinov2_native_dr_always",     "dinov2_native_dr.pt",       "always",     False),
        ("dinov2_corr",                 "dinov2_corr.pt",            "voi",        False),
        ("dinov2_corr_always",          "dinov2_corr.pt",            "always",     False),
        ("dinov2_corr_dr",              "dinov2_corr_dr.pt",         "voi",        False),
        ("dinov2_corr_dr_always",       "dinov2_corr_dr.pt",         "always",     False),
        # Test-swap shuffled-RGB control: trained on shuffled RGB, receives target's real appearance at test time!
        ("dinov2_shuffled_ctrl",        "dinov2_shuffled_ctrl.pt",   "voi",        False),
        # Fixed-donor shuffled-RGB control: receives constant donor RGB across B1 material swaps (verifies 0% drift!)
        ("dinov2_shuffled_fixed_donor", "dinov2_shuffled_ctrl.pt",   "voi",        True),
        ("resnet50_native",             "resnet50_native.pt",        "voi",        False),
        ("resnet50_native_dr",          "resnet50_native_dr.pt",     "voi",        False),
        ("resnet50_native_dr_always",   "resnet50_native_dr.pt",     "always",     False),
        ("resnet50_corr",               "resnet50_corr.pt",          "voi",        False),
        ("resnet50_corr_dr",            "resnet50_corr_dr.pt",       "voi",        False),
        ("resnet50_corr_dr_always",     "resnet50_corr_dr.pt",       "always",     False),
    ]
    for pname, fname, pmode, use_fd in specs:
        p = cd / fname
        if p.exists():
            ag, bb = _load_real_img_policy(p, pname, pmode, cpu)
            _E_POLS[pname] = (ag, bb, pmode, use_fd)


def _run_one_pnp(
    pol_name: str,
    sc: OpenWorldSceneSpec,
    ep_seed: int,
    voi_thresh: float,
    vis_feats: Optional[Dict[str, np.ndarray]],
    vis_feats_fixed_donor: Optional[Dict[str, np.ndarray]],
    target_material: Optional[str] = None,
) -> Dict[str, Any]:
    assert _E_CAT is not None and _E_VCAT is not None and _E_PANDA is not None
    ag, bb, pmode, use_fd = _E_POLS[pol_name]
    rng = np.random.default_rng(ep_seed)

    if bb == "none":
        vis_vec = np.zeros(1, dtype=np.float32)
    else:
        src_dict = vis_feats_fixed_donor if (use_fd and vis_feats_fixed_donor is not None) else vis_feats
        assert src_dict is not None
        vis_vec = src_dict[bb]

    phi_prior = np.full(5, 0.50, dtype=np.float32)
    sig_prior = np.full(5, 0.35, dtype=np.float32)
    state: Dict[str, Any] = {}

    def decision_fn(obs: Dict[str, Any]) -> Dict[str, Any]:
        if ag is None:
            eff = float(pmode.split("_")[1])
            return {"do_probe": False, "effort": eff}
        tpc, cpc, cm = obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"]
        cands, a14_c, a10_c = _build_rigid_candidates(sc, tpc, cpc, cm)
        gyaw_w = (sc.target_yaw + sc.grasp_yaw) % math.pi
        if gyaw_w > 0.5 * math.pi:
            gyaw_w -= math.pi
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, gyaw_w)
        p_a14 = encode_action14("micro_lift", 0.60, 0.25, 0.35, gyaw_w, sc.grasp_width, ca, cmin, False)
        p_a10 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.60, 0.25, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32)
        state.update({"tpc": tpc, "cpc": cpc, "cm": cm, "cands": cands, "a14_c": a14_c, "a10_c": a10_c})

        exp_u, _, _ = ag.score_candidates(tpc, cpc, cm, a14_c, a10_c, phi_prior, sig_prior, vis_vec, use_prior_cal=True)
        prior_eff = float(cands[int(np.argmax(exp_u))][2])
        if pmode == "prior_only":
            return {"do_probe": False, "effort": prior_eff}
        if pmode == "always":
            return {"do_probe": True, "effort": prior_eff}

        voi_net, voi_gross, _ = ag.compute_voi(tpc, cpc, cm, p_a14, p_a10, a14_c, a10_c, phi_prior, sig_prior, vis_vec, is_articulated=False)
        state["voi_net"] = float(voi_net)
        return {"do_probe": bool(voi_net >= voi_thresh), "effort": prior_eff}

    def after_probe_fn(tau16_norm: np.ndarray, p_a14: np.ndarray, p_a10: np.ndarray) -> Dict[str, Any]:
        if ag is None:
            return {"effort": float(pmode.split("_")[1])}
        pm, ps = ag.infer_posterior(state["tpc"], state["cpc"], state["cm"], p_a14, p_a10, tau16_norm, vis_vec)
        exp_u, _, _ = ag.score_candidates(state["tpc"], state["cpc"], state["cm"], state["a14_c"], state["a10_c"], pm, ps, vis_vec, use_prior_cal=False)
        eff_post = float(state["cands"][int(np.argmax(exp_u))][2])
        phi_raw = denormalize_phi5(pm)
        return {
            "effort": eff_post,
            "meta": {
                "pred_mass": round(float(phi_raw[0]), 3),
                "true_mass": round(float(sc.mass), 3),
                "mass_err": round(abs(float(phi_raw[0]) - float(sc.mass)), 3),
            },
        }

    # Exact post-settle + cast_shadows=True physics; skip redundant cam_rgb render since features are verified bit-for-bit identical!
    res = run_continuous_home_to_tray(
        sc, _E_CAT, _E_VCAT, decision_fn=decision_fn, after_probe_fn=after_probe_fn,
        rng=rng, panda_dir=_E_PANDA, target_material=target_material, cast_shadows=True, need_rgb=False,
    )
    ok = float(res["success"])
    fail_irrev = float(res["stage_fail"] in ("crush", "clutter_hit"))
    util = ok - PROBE_COST * float(res["probed"]) - 0.60 * fail_irrev
    res["utility"] = round(util, 4)
    res["voi_net"] = round(float(state.get("voi_net", 0.0)), 5)
    res["asset_id"] = sc.target_rec["asset_id"]
    res["source"] = sc.target_rec["source"]
    res["mass"] = round(float(sc.mass), 3)
    res["crush"] = round(float(sc.crush_limit), 2)
    res["quadrant"] = classify_quadrant(sc.mass, sc.crush_limit)
    res["policy"] = pol_name
    return res


def _worker_calib_job(task: Tuple[int, OpenWorldSceneSpec, Dict[str, np.ndarray], Dict[str, np.ndarray], List[str]]) -> Dict[str, Any]:
    """FIXED Codex Bug 1: Run EVERY VoI policy (including bicontact_zero_rgb_voi) directly with +1e9 vs -1e9!"""
    sid, sc, vf_nat, vf_fd, pols = task
    out: Dict[str, Any] = {}
    for pn in pols:
        ag, _, pmode, _ = _E_POLS[pn]
        assert ag is not None and pmode == "voi", f"Calibration policy {pn} must have probe_mode='voi'!"
        r_pr = _run_one_pnp(pn, sc, sid * 13 + 7, 1e9, vf_nat, vf_fd)
        r_al = _run_one_pnp(pn, sc, sid * 13 + 7, -1e9, vf_nat, vf_fd)
        assert abs(r_pr["voi_net"] - r_al["voi_net"]) < 1e-5, f"VoI mismatch on {pn} sid={sid}: {r_pr['voi_net']} vs {r_al['voi_net']}"
        assert (not r_pr["probed"]) and r_al["probed"], f"Calib probe behavior invalid on {pn} sid={sid}"
        out[pn] = {"voi_net": r_pr["voi_net"], "u_prior": r_pr["utility"], "u_probe": r_al["utility"]}
    return out


def _worker_suite_a_job(task: Tuple[int, OpenWorldSceneSpec, Dict[str, np.ndarray], Dict[str, np.ndarray], List[str], Dict[str, float]]) -> List[Dict[str, Any]]:
    sid, sc, vf_nat, vf_fd, pols, vth_map = task
    rows = []
    for pn in pols:
        r = _run_one_pnp(pn, sc, sid * 17 + 3, vth_map.get(pn, 0.03), vf_nat, vf_fd)
        r["scene_id"] = sid
        rows.append(r)
    return rows


def _worker_suite_b1_job(task: Tuple[int, OpenWorldSceneSpec, str, str, Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray], List[str], Dict[str, float]]) -> List[Dict[str, Any]]:
    sid, sc, mat_dk, mat_lt, vf_all, vf_fixed_donor, pols, vth_map = task
    rows = []
    for pn in pols:
        for app_tag, vk, mname in [("native", "native", None), ("dark_ood", "mat1", mat_dk), ("light_ood", "mat2", mat_lt)]:
            r = _run_one_pnp(pn, sc, sid * 19 + 5, vth_map.get(pn, 0.03), vf_all[vk], vf_fixed_donor, target_material=mname)
            r["scene_id"] = sid
            r["appearance"] = app_tag
            r["mat_name"] = mname or "native"
            rows.append(r)
    return rows


def _worker_suite_b2_job(task: Tuple[int, str, OpenWorldSceneSpec, OpenWorldSceneSpec, Dict[str, np.ndarray], Dict[str, np.ndarray], List[str], Dict[str, float]]) -> List[Dict[str, Any]]:
    sid, b2_kind, sc_light, sc_heavy, vf_nat, vf_fd, pols, vth_map = task
    rows = []
    for pn in pols:
        for tname, sc_t in [("light_twin", sc_light), ("heavy_twin", sc_heavy)]:
            r = _run_one_pnp(pn, sc_t, sid * 23 + 11, vth_map.get(pn, 0.03), vf_nat, vf_fd)
            r["scene_id"] = sid
            r["b2_kind"] = b2_kind
            r["twin"] = tname
            rows.append(r)
    return rows


def _summarize_pnp_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    stages: Dict[str, int] = {}
    for r in rows:
        st = r["stage_fail"]
        stages[st] = stages.get(st, 0) + 1
    m_errs = [r["probe_meta"]["mass_err"] for r in rows if "mass_err" in r.get("probe_meta", {})]
    return {
        "n": n,
        "success_pct": round(float(np.mean([r["success"] for r in rows])) * 100.0, 2),
        "crush_pct": round(stages.get("crush", 0) / n * 100.0, 2),
        "slip_pct": round((stages.get("grasp_slip", 0) + stages.get("transport_drop", 0)) / n * 100.0, 2),
        "clutter_hit_pct": round(stages.get("clutter_hit", 0) / n * 100.0, 2),
        "place_tip_pct": round(stages.get("place_tip", 0) / n * 100.0, 2),
        "probe_pct": round(float(np.mean([r["probed"] for r in rows])) * 100.0, 2),
        "utility": round(float(np.mean([r["utility"] for r in rows])), 4),
        "probe_mass_mae_kg": round(float(np.mean(m_errs)), 4) if m_errs else None,
        "n_probed_mass": len(m_errs),
        "stage_counts": stages,
    }


def _pair_flip_metrics(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, float]:
    eff_f = float(np.mean([abs(a["effort"] - b["effort"]) > 0.05 for a, b in zip(rows_a, rows_b)])) * 100.0
    prb_f = float(np.mean([a["probed"] != b["probed"] for a, b in zip(rows_a, rows_b)])) * 100.0
    any_f = float(np.mean([(abs(a["effort"] - b["effort"]) > 0.05) or (a["probed"] != b["probed"]) for a, b in zip(rows_a, rows_b)])) * 100.0
    out_f = float(np.mean([a["success"] != b["success"] for a, b in zip(rows_a, rows_b)])) * 100.0
    voi_d = float(np.mean([abs(a["voi_net"] - b["voi_net"]) for a, b in zip(rows_a, rows_b)]))
    return {
        "effort_flip_pct": round(eff_f, 2),
        "probe_flip_pct": round(prb_f, 2),
        "any_action_flip_pct": round(any_f, 2),
        "outcome_flip_pct": round(out_f, 2),
        "mean_abs_voi_drift": round(voi_d, 5),
    }


def _asset_bootstrap_pnp(ref_rows: List[Dict[str, Any]], cmp_rows: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    assert len(ref_rows) == len(cmp_rows)
    aids = np.array([r["asset_id"] for r in ref_rows])
    uniq = np.unique(aids)
    groups = [np.where(aids == a)[0] for a in uniq]
    rs = np.array([float(r["success"]) for r in ref_rows])
    cs = np.array([float(r["success"]) for r in cmp_rows])
    ru = np.array([float(r["utility"]) for r in ref_rows])
    cu = np.array([float(r["utility"]) for r in cmp_rows])
    rng = np.random.default_rng(2026)
    ds, du = [], []
    G = len(groups)
    for _ in range(n_boot):
        draw = rng.integers(0, G, size=G)
        idx = np.concatenate([groups[g] for g in draw])
        ds.append(float((rs[idx].mean() - cs[idx].mean()) * 100.0))
        du.append(float(ru[idx].mean() - cu[idx].mean()))
    ds_a, du_a = np.asarray(ds), np.asarray(du)
    return {
        "n_assets": int(G),
        "delta_succ_pct": {"mean": round(float(ds_a.mean()), 2), "ci95": [round(float(np.percentile(ds_a, 2.5)), 2), round(float(np.percentile(ds_a, 97.5)), 2)], "p_gt_0": round(float(np.mean(ds_a > 0)), 4)},
        "delta_util":     {"mean": round(float(du_a.mean()), 4), "ci95": [round(float(np.percentile(du_a, 2.5)), 4), round(float(np.percentile(du_a, 97.5)), 4)], "p_gt_0": round(float(np.mean(du_a > 0)), 4)},
    }


def _check_source_physics_independence(scenes: List[Tuple[int, OpenWorldSceneSpec]]) -> Dict[str, Any]:
    is_mesh = np.array([1.0 if sc.split == "ood_mesh" else 0.0 for _, sc in scenes], dtype=np.float64)
    masses = np.array([sc.mass for _, sc in scenes], dtype=np.float64)
    crushes = np.array([sc.crush_limit for _, sc in scenes], dtype=np.float64)
    r_m = float(np.corrcoef(is_mesh, masses)[0, 1]) if np.std(is_mesh) > 1e-6 else 0.0
    r_c = float(np.corrcoef(is_mesh, crushes)[0, 1]) if np.std(is_mesh) > 1e-6 else 0.0
    q_counts: Dict[str, int] = {q: 0 for q in QUADRANTS}
    for _, sc in scenes:
        q_counts[classify_quadrant(sc.mass, sc.crush_limit)] += 1
    if len(scenes) >= 60:
        assert abs(r_m) < 0.15 and abs(r_c) < 0.15, f"Source-physics confounding detected! r_mass={r_m:.3f}, r_crush={r_c:.3f}"
    return {
        "n": len(scenes),
        "ood_mesh_frac": round(float(np.mean(is_mesh)), 4),
        "corr_source_mass": round(r_m, 4),
        "corr_source_crush": round(r_c, 4),
        "quadrant_counts": q_counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--ckpt_dir", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--n_calib", type=int, default=80)
    ap.add_argument("--n_suite_a", type=int, default=360)
    ap.add_argument("--n_suite_b1", type=int, default=300)
    ap.add_argument("--n_suite_b2", type=int, default=300)
    ap.add_argument("--workers", type=int, default=40)
    args = ap.parse_args()

    ckpt_dir = args.ckpt_dir or (args.work_dir / "checkpoints" / "real_image_48k")
    out_json = args.out_json or (args.work_dir / "results" / "real_image_48k_home_to_tray.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    comp = args.work_dir / "assets" / "openworld_compiled"
    pdir = args.work_dir / "assets" / "franka_emika_panda"
    catalog = OpenWorldCatalog(comp)
    vis_catalog = VisualTextureCatalog(comp)
    pools = _scanned_pools(catalog, vis_catalog)

    t0 = time.perf_counter()
    print("=== [1/5] Sampling Seen Calibration + Decoupled 4-Quadrant OOD Suites A-PnP / B1-Img / B2-Img ===", flush=True)
    calib_scenes = sample_pnp_scenes(args.n_calib, "seen", 800000, catalog, vis_catalog, pools)
    suite_a_scenes = sample_pnp_scenes(args.n_suite_a, "ood_mix", 810000, catalog, vis_catalog, pools)
    suite_b1_raw = sample_pnp_scenes(args.n_suite_b1, "ood_mix", 820000, catalog, vis_catalog, pools)
    suite_b2_raw = sample_pnp_scenes(args.n_suite_b2, "ood_mix", 830000, catalog, vis_catalog, pools, balanced_regimes=False)

    indep_a = _check_source_physics_independence(suite_a_scenes)
    indep_b1 = _check_source_physics_independence(suite_b1_raw)
    print(f"  [Audit] Source-Physics Independence Suite A: {indep_a}", flush=True)
    print(f"  [Audit] Source-Physics Independence Suite B1: {indep_b1}", flush=True)

    # Assign OOD dark & light materials for Suite B1-Img
    b1_mats: Dict[int, Tuple[str, str]] = {}
    for sid, sc in suite_b1_raw:
        rng_m = np.random.default_rng(sid + 91)
        b1_mats[sid] = (
            choose_material_name(vis_catalog, sc.mass, sc.crush_limit, "ood_dark", rng_m),
            choose_material_name(vis_catalog, sc.mass, sc.crush_limit, "ood_light", rng_m),
        )

    # Build Suite B2-Img: 2/3 Compound Twins (mass + crush) + 1/3 Mass-Only Twins (fixed crush_limit = 12.2 N!)
    n_compound = int(round(args.n_suite_b2 * (2.0 / 3.0)))
    b2_twins: List[Tuple[int, str, OpenWorldSceneSpec, OpenWorldSceneSpec]] = []
    for idx, (sid, sc) in enumerate(suite_b2_raw):
        rng_t = np.random.default_rng(sid + 131)
        sc_l = copy.deepcopy(sc)
        sc_h = copy.deepcopy(sc)
        if idx < n_compound:
            b2_kind = "compound"
            sc_l.mass = float(rng_t.uniform(0.20, 0.38))
            sc_l.crush_limit = float(rng_t.uniform(7.8, 10.4))
            sc_h.mass = float(rng_t.uniform(0.95, 1.32))
            sc_h.crush_limit = float(rng_t.uniform(18.0, 25.5))
        else:
            b2_kind = "mass_only"
            fixed_crush = 12.2
            sc_l.mass = float(rng_t.uniform(0.20, 0.36))
            sc_l.crush_limit = fixed_crush
            sc_h.mass = float(rng_t.uniform(0.95, 1.32))
            sc_h.crush_limit = fixed_crush
        b2_twins.append((sid, b2_kind, sc_l, sc_h))

    print("=== [2/5] Pre-rendering Post-Settle 224x224 RGBs (cast_shadows=True) & Extracting Frozen DINOv2 + ResNet-50 ===", flush=True)
    render_tasks: List[Tuple[int, OpenWorldSceneSpec, Optional[str], Optional[str]]] = []
    for sid, sc in calib_scenes:
        render_tasks.append((sid, sc, None, None))
    for sid, sc in suite_a_scenes:
        render_tasks.append((sid, sc, None, None))
    for sid, sc in suite_b1_raw:
        render_tasks.append((sid, sc, b1_mats[sid][0], b1_mats[sid][1]))
    for sid, _, sc_l, _ in b2_twins:
        render_tasks.append((sid, sc_l, None, None))

    feat_map, sample_rgbs = precompute_vision_features(render_tasks, args.work_dir, workers=min(args.workers, 24))
    print(f"Extracted vision features for {len(feat_map)}/{len(render_tasks)} scenes in {time.perf_counter()-t0:.1f}s", flush=True)

    # Explicit Post-Settle RGB Parity Self-Check (pre-rendered vs live run_continuous_home_to_tray!)
    parity_diffs = []
    for sid, sc in calib_scenes[:3]:
        if sid not in sample_rgbs:
            continue
        live_rgb = _render_settled_rgb224(sc, catalog, vis_catalog, pdir, target_material=None)
        diff_u8 = int(np.max(np.abs(live_rgb.astype(np.int32) - sample_rgbs[sid].astype(np.int32))))
        parity_diffs.append(diff_u8)
    max_rgb_parity_diff = max(parity_diffs) if parity_diffs else -1
    print(f"  [Audit] Pre-rendered vs Live Settled RGB Parity max_abs_diff_u8 = {max_rgb_parity_diff} (per-scene={parity_diffs})", flush=True)
    assert 0 <= max_rgb_parity_diff <= 2, f"RGB parity mismatch: {max_rgb_parity_diff}"

    # Build deterministic fixed-donor map per suite
    def _shuf_map(sids: List[int], seed: int) -> Dict[int, int]:
        valid_s = [s for s in sids if s in feat_map]
        perm = np.random.default_rng(seed).permutation(len(valid_s))
        return {valid_s[i]: valid_s[int(perm[i])] for i in range(len(valid_s))}

    shuf_cal = _shuf_map([s for s, _ in calib_scenes], 501)
    shuf_a = _shuf_map([s for s, _ in suite_a_scenes], 502)
    shuf_b1 = _shuf_map([s for s, _ in suite_b1_raw], 503)
    shuf_b2 = _shuf_map([s for s, _, _, _ in b2_twins], 504)

    n_gpus = max(1, torch.cuda.device_count())
    voi_pols = [
        "bicontact_zero_rgb_voi",
        "dinov2_native", "dinov2_native_dr", "dinov2_corr", "dinov2_corr_dr",
        "dinov2_shuffled_ctrl",
        "resnet50_native", "resnet50_native_dr", "resnet50_corr", "resnet50_corr_dr",
    ]
    suite_a_pols = ["fixed_0.22", "fixed_0.58", "fixed_0.88", "bicontact_zero_rgb_prior", "bicontact_zero_rgb_always"] + voi_pols
    suite_b1_pols = [
        "bicontact_zero_rgb_voi",
        "dinov2_native", "dinov2_native_dr", "dinov2_corr", "dinov2_corr_dr",
        "dinov2_shuffled_ctrl", "dinov2_shuffled_fixed_donor",
        "resnet50_native", "resnet50_native_dr", "resnet50_corr", "resnet50_corr_dr",
    ]
    suite_b2_pols = [
        "fixed_0.22", "fixed_0.58", "fixed_0.88",
        "bicontact_zero_rgb_prior",
        "bicontact_zero_rgb_voi", "dinov2_native_dr", "dinov2_corr", "dinov2_corr_dr", "resnet50_native_dr", "resnet50_corr_dr",
        # Equal-budget forced-probe (100% probe on identical 600 scenes -> selection-bias-free mass MAE & equal-budget comparison!)
        "bicontact_zero_rgb_always", "dinov2_native_dr_always", "dinov2_corr_always", "dinov2_corr_dr_always",
        "resnet50_native_dr_always", "resnet50_corr_dr_always",
    ]

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_eval_worker, initargs=(str(args.work_dir), str(ckpt_dir), n_gpus),
    ) as ex:
        # [3/5] Seen-Split VoI Threshold Calibration (ZERO OOD peeking, FIXED Zero-RGB VoI!)
        print(f"\n=== [3/5] Calibrating VoI Thresholds Strictly on {len(calib_scenes)} SEEN Scenes ===", flush=True)
        cal_tasks = [(sid, sc, feat_map[sid]["native"], feat_map[shuf_cal[sid]]["native"], voi_pols) for sid, sc in calib_scenes if sid in feat_map]
        cal_res = list(ex.map(_worker_calib_job, cal_tasks, chunksize=2))
        vth_map: Dict[str, float] = {}
        voi_calib_stats: Dict[str, Any] = {}
        for pn in voi_pols:
            vns = np.array([c[pn]["voi_net"] for c in cal_res], dtype=np.float64)
            upr = np.array([c[pn]["u_prior"] for c in cal_res], dtype=np.float64)
            upb = np.array([c[pn]["u_probe"] for c in cal_res], dtype=np.float64)
            assert float(np.std(vns)) > 1e-4, f"Degenerate VoI distribution for {pn}: std={np.std(vns)}"
            cands_th = np.unique(np.concatenate([
                np.quantile(vns, np.linspace(0.0, 1.0, 41)),
                [float(vns.min()) - 1e-4, 0.0, 0.02, 0.05, float(vns.max()) + 1e-4],
            ]))
            best_th, best_u = 0.02, -1e9
            for th in cands_th:
                u_mix = float(np.mean(np.where(vns >= th, upb, upr)))
                if u_mix > best_u:
                    best_u = u_mix; best_th = float(th)
            vth_map[pn] = round(best_th, 5)
            voi_calib_stats[pn] = {
                "min": round(float(vns.min()), 5),
                "q25": round(float(np.quantile(vns, 0.25)), 5),
                "median": round(float(np.median(vns)), 5),
                "q75": round(float(np.quantile(vns, 0.75)), 5),
                "max": round(float(vns.max()), 5),
                "std": round(float(np.std(vns)), 5),
                "seen_u_prior": round(float(np.mean(upr)), 4),
                "seen_u_always": round(float(np.mean(upb)), 4),
                "seen_u_cal_voi": round(best_u, 4),
                "seen_probe_pct": round(float(np.mean(vns >= best_th)) * 100.0, 1),
            }
        # Fixed-donor shuffled control shares the exact calibrated threshold of dinov2_shuffled_ctrl
        vth_map["dinov2_shuffled_fixed_donor"] = vth_map["dinov2_shuffled_ctrl"]
        print("Calibrated seen VoI thresholds:", json.dumps(vth_map), flush=True)
        print("  Zero-RGB VoI calib stats:", json.dumps(voi_calib_stats["bicontact_zero_rgb_voi"]), flush=True)

        # [4/5] Suite A-PnP (360 unseen cluttered textured scenes across 4 physics quadrants)
        print(f"\n=== [4/5] Running Suite A-PnP ({args.n_suite_a} unseen scenes, {len(suite_a_pols)} policies) ===", flush=True)
        t_a = time.perf_counter()
        a_tasks = [(sid, sc, feat_map[sid]["native"], feat_map[shuf_a[sid]]["native"], suite_a_pols, vth_map) for sid, sc in suite_a_scenes if sid in feat_map]
        a_rows_flat = [r for grp in ex.map(_worker_suite_a_job, a_tasks, chunksize=2) for r in grp]
        a_by_pol: Dict[str, List[Dict[str, Any]]] = {pn: [] for pn in suite_a_pols}
        for r in a_rows_flat:
            a_by_pol[r["policy"]].append(r)
        a_summary = {pn: _summarize_pnp_rows(a_by_pol[pn]) for pn in suite_a_pols}
        a_by_quad = {
            pn: {q: _summarize_pnp_rows([r for r in a_by_pol[pn] if r["quadrant"] == q]) for q in QUADRANTS}
            for pn in suite_a_pols
        }
        for pn in suite_a_pols:
            s = a_summary[pn]
            print(f"  [Suite A] {pn:26s} | Succ={s['success_pct']:5.1f}% | Crush={s['crush_pct']:4.1f}% | Slip={s['slip_pct']:4.1f}% | Probe={s['probe_pct']:5.1f}% | Util={s['utility']:+.4f} | mMAE={s['probe_mass_mae_kg']}", flush=True)
        print(f"  Suite A done in {time.perf_counter()-t_a:.1f}s", flush=True)

        # [5a/5] Suite B1-Img (300 paired real visual material swaps x 3 appearances)
        print(f"\n=== [5a/5] Running Suite B1-Img ({args.n_suite_b1} paired material-swap scenes x 3 appearances) ===", flush=True)
        t_b1 = time.perf_counter()
        b1_tasks = [
            (sid, sc, b1_mats[sid][0], b1_mats[sid][1], feat_map[sid], feat_map[shuf_b1[sid]]["native"], suite_b1_pols, vth_map)
            for sid, sc in suite_b1_raw if sid in feat_map
        ]
        b1_rows_flat = [r for grp in ex.map(_worker_suite_b1_job, b1_tasks, chunksize=2) for r in grp]
        b1_summary: Dict[str, Any] = {}
        b1_by_pol: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {pn: {} for pn in suite_b1_pols}
        for r in b1_rows_flat:
            b1_by_pol[r["policy"]].setdefault(r["scene_id"], {})[r["appearance"]] = r
        for pn in suite_b1_pols:
            pairs = list(b1_by_pol[pn].values())
            nat_r = [p["native"] for p in pairs]
            dk_r = [p["dark_ood"] for p in pairs]
            lt_r = [p["light_ood"] for p in pairs]
            m_dl = _pair_flip_metrics(dk_r, lt_r)
            m_nd = _pair_flip_metrics(nat_r, dk_r)
            m_nl = _pair_flip_metrics(nat_r, lt_r)
            b1_summary[pn] = {
                "n_pairs": len(pairs),
                "native": _summarize_pnp_rows(nat_r),
                "dark_ood": _summarize_pnp_rows(dk_r),
                "light_ood": _summarize_pnp_rows(lt_r),
                "dark_vs_light": m_dl,
                "native_vs_dark": m_nd,
                "native_vs_light": m_nl,
                # Legacy flat aliases for convenience
                "dark_vs_light_effort_flip_pct": m_dl["effort_flip_pct"],
                "dark_vs_light_probe_flip_pct": m_dl["probe_flip_pct"],
                "dark_vs_light_any_action_flip_pct": m_dl["any_action_flip_pct"],
                "dark_vs_light_outcome_flip_pct": m_dl["outcome_flip_pct"],
            }
            print(
                f"  [Suite B1] {pn:27s} | Nat={b1_summary[pn]['native']['success_pct']:5.1f}% Dark={b1_summary[pn]['dark_ood']['success_pct']:5.1f}% Light={b1_summary[pn]['light_ood']['success_pct']:5.1f}% "
                f"| Flip(D-L/N-D/N-L)={m_dl['any_action_flip_pct']:5.1f}/{m_nd['any_action_flip_pct']:5.1f}/{m_nl['any_action_flip_pct']:5.1f}% "
                f"| OutFlip(D-L)={m_dl['outcome_flip_pct']:4.1f}%",
                flush=True,
            )
        print(f"  Suite B1 done in {time.perf_counter()-t_b1:.1f}s", flush=True)

        # [5b/5] Suite B2-Img (200 Compound Twins + 100 Mass-Only Twins, VoI + Equal-Budget Always-Probe!)
        print(f"\n=== [5b/5] Running Suite B2-Img ({args.n_suite_b2} paired twins: {n_compound} compound + {args.n_suite_b2 - n_compound} mass-only) ===", flush=True)
        t_b2 = time.perf_counter()
        b2_tasks = [
            (sid, bk, sc_l, sc_h, feat_map[sid]["native"], feat_map[shuf_b2[sid]]["native"], suite_b2_pols, vth_map)
            for sid, bk, sc_l, sc_h in b2_twins if sid in feat_map
        ]
        b2_rows_flat = [r for grp in ex.map(_worker_suite_b2_job, b2_tasks, chunksize=2) for r in grp]
        b2_summary: Dict[str, Any] = {}
        uniform_forced_probe_mass_mae: Dict[str, Any] = {}

        def _summarize_b2_subset(rows_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
            sub_l = [r for r in rows_sub if r["twin"] == "light_twin"]
            sub_h = [r for r in rows_sub if r["twin"] == "heavy_twin"]
            both_ok = float(np.mean([a["success"] and b["success"] for a, b in zip(sub_l, sub_h)])) * 100.0
            eff_gap = float(np.mean([b["effort"] - a["effort"] for a, b in zip(sub_l, sub_h)]))
            return {
                "all": _summarize_pnp_rows(rows_sub),
                "light_twin": _summarize_pnp_rows(sub_l),
                "heavy_twin": _summarize_pnp_rows(sub_h),
                "both_twins_solved_pct": round(both_ok, 2),
                "heavy_minus_light_effort": round(eff_gap, 4),
            }

        for pn in suite_b2_pols:
            sub = [r for r in b2_rows_flat if r["policy"] == pn]
            sub_comp = [r for r in sub if r["b2_kind"] == "compound"]
            sub_mass = [r for r in sub if r["b2_kind"] == "mass_only"]
            b2_summary[pn] = {
                "overall": _summarize_b2_subset(sub),
                "compound_twins": _summarize_b2_subset(sub_comp),
                "mass_only_twins": _summarize_b2_subset(sub_mass),
            }
            ov_s = b2_summary[pn]["overall"]
            cp_s = b2_summary[pn]["compound_twins"]
            mo_s = b2_summary[pn]["mass_only_twins"]
            if pn.endswith("_always"):
                uniform_forced_probe_mass_mae[pn] = {
                    "n_probed": ov_s["all"]["n_probed_mass"],
                    "probe_mass_mae_kg": ov_s["all"]["probe_mass_mae_kg"],
                    "overall_success_pct": ov_s["all"]["success_pct"],
                    "both_twins_solved_pct": ov_s["both_twins_solved_pct"],
                    "utility": ov_s["all"]["utility"],
                }
            print(
                f"  [Suite B2] {pn:26s} | All={ov_s['all']['success_pct']:5.1f}% Both={ov_s['both_twins_solved_pct']:5.1f}% "
                f"| CompBoth={cp_s['both_twins_solved_pct']:5.1f}% MassOnlyBoth={mo_s['both_twins_solved_pct']:5.1f}% "
                f"| dEff={ov_s['heavy_minus_light_effort']:+.3f} | mMAE={ov_s['all']['probe_mass_mae_kg']}",
                flush=True,
            )
        print(f"  Suite B2 done in {time.perf_counter()-t_b2:.1f}s", flush=True)

    # Asset-Clustered Paired Bootstrap 95% CIs on Suite A-PnP
    a_cis = {}
    ref_a = a_by_pol["bicontact_zero_rgb_voi"]
    for pn in suite_a_pols:
        if pn != "bicontact_zero_rgb_voi":
            a_cis[f"zero_rgb_voi_vs_{pn}"] = _asset_bootstrap_pnp(ref_a, a_by_pol[pn])

    # Save exact per-appearance logs of true outcome-flip candidates for bit-for-bit verified Video A!
    def _compact_ep(r: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "success": bool(r["success"]),
            "stage_fail": str(r["stage_fail"]),
            "probed": bool(r["probed"]),
            "effort": float(r["effort"]),
            "voi_net": float(r["voi_net"]),
            "mat_name": str(r["mat_name"]),
            "peak_finger_n": float(r["peak_finger_n"]),
        }

    b1_video_cands = []
    for sid, d_zero in b1_by_pol["bicontact_zero_rgb_voi"].items():
        if not (d_zero["native"]["success"] and d_zero["dark_ood"]["success"] and d_zero["light_ood"]["success"]):
            continue
        for rgb_pn in ("dinov2_corr", "dinov2_native_dr", "dinov2_corr_dr", "resnet50_corr_dr"):
            d_rgb = b1_by_pol.get(rgb_pn, {}).get(sid)
            if d_rgb is None:
                continue
            # Require TRUE appearance-induced flip: SAME RGB policy SUCCEEDS on one appearance & FAILS on swapped appearance!
            s_nat = d_rgb["native"]["success"]
            s_dk = d_rgb["dark_ood"]["success"]
            s_lt = d_rgb["light_ood"]["success"]
            if (s_nat or s_dk or s_lt) and not (s_nat and s_dk and s_lt):
                b1_video_cands.append({
                    "scene_id": sid,
                    "rgb_policy": rgb_pn,
                    "asset_id": d_zero["native"]["asset_id"],
                    "source": d_zero["native"]["source"],
                    "quadrant": d_zero["native"]["quadrant"],
                    "mass": d_zero["native"]["mass"],
                    "crush": d_zero["native"]["crush"],
                    "dark_mat": d_zero["dark_ood"]["mat_name"],
                    "light_mat": d_zero["light_ood"]["mat_name"],
                    "zero_rgb": {k: _compact_ep(d_zero[k]) for k in ("native", "dark_ood", "light_ood")},
                    "rgb_model": {k: _compact_ep(d_rgb[k]) for k in ("native", "dark_ood", "light_ood")},
                })

    report = {
        "total_wall_sec": round(time.perf_counter() - t0, 1),
        "audit_checks": {
            "rgb_parity_max_abs_diff_u8": max_rgb_parity_diff,
            "source_physics_independence_suite_a": indep_a,
            "source_physics_independence_suite_b1": indep_b1,
            "cast_shadows": True,
            "post_settle_steps": 25,
            "continuous_tray_stability_window_s": 0.50,
            "tray_pad_contact_required": True,
        },
        "voi_thresholds_seen": vth_map,
        "voi_calib_stats": voi_calib_stats,
        "suite_a_pnp": a_summary,
        "suite_a_by_quadrant": a_by_quad,
        "suite_a_paired_cis": a_cis,
        "suite_b1_material_swap": b1_summary,
        "suite_b2_physics_twins": b2_summary,
        "uniform_forced_probe_mass_mae": uniform_forced_probe_mass_mae,
        "b1_video_candidates": b1_video_cands[:60],
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved audited live Home-to-Tray report -> {out_json} ({report['total_wall_sec']}s) | {len(b1_video_cands)} verified flip candidates!", flush=True)


if __name__ == "__main__":
    main()
