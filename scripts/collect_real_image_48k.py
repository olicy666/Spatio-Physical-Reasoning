"""Synchronized 48k Real-Image Textured RGB-D + 500 Hz Franka Physics Collector & Multi-GPU Vision Feature Extractor.

Implements Codex Option A Step 3 (with `--sanity_2k` Gate 2.5):
  1. Uses ONLY real UV-mapped scanned meshes (`visual_manifest.json`: 49 seen GSO/LIBERO, 68 unseen YCB,
     19 unseen GSO/LIBERO) + seamless triplanar material bank (`material_bank/`: seen vs ood materials).
  2. Strict `cam_rgb` sightline guard so tall clutter never unfairly blinds DINOv2 / ResNet-50 on target RGB.
  3. Synchronized multi-appearance rendering from ONE MuJoCo scene:
       - Seen train/val: `native` PNG + `corr` (70%/30% cross-randomized realistic dark-heavy / light-fragile
         using seen materials) + 3 pre-encoder Pixel-DR views (`apply_pixel_dr_u8` BEFORE encoding!).
       - OOD test (`ood_ycb`, `ood_mesh`): `native` + `mat_indep` (50/50 unseen OOD materials)
         + `mat_rev` (30/70 reversed unseen OOD materials stress test).
       - Paired `B1-Img` (1,000 unseen OOD scenes x 3 appearances: native / dark_ood / light_ood;
         exact bit-for-bit identical depth & contact trace!).
       - Paired `B2-Img` (1,000 unseen OOD identical-RGB physics-swap twins: exact bit-for-bit identical
         224x224 native RGB & depth; Twin A light-fragile vs Twin B heavy-sturdy!).
  4. Physics-aligned 500 Hz 7-DoF Franka OSC rollouts (`grip_f_each = 3.2 + e*16.5`, `fmax_z = 6.5 + e*22.0`),
     matching `textured_pick_and_place.py` continuous Home-to-Tray dynamics!
  5. Extracts frozen `DINOv2 ViT-L/14-reg4` (2048-D) & `ResNet-50` (2048-D) FP16 features across 4x RTX 4090.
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
from PIL import Image

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    TAU16_SCALE,
    FrankaOSCController,
    _rot_push_tilted,
    _rot_topdown,
    normalize_phi5,
    quat_tilt_deg,
)
from src.openworld.clutter_franka_env import (
    ACTION_TO_IDX,
    ClutterPlacement,
    OpenWorldCatalog,
    OpenWorldSceneSpec,
    compute_geometric_clearances,
    encode_action14,
)
from src.openworld.textured_pick_and_place import (
    TRAY_HALF,
    TRAY_XY,
    VisualTextureCatalog,
    build_textured_openworld_xml,
    observe_textured_scene_rgbd,
)
from src.openworld.vision_backbones import (
    FrozenDINOv2ViTL14,
    FrozenResNet50,
    apply_pixel_dr_u8,
)


def _scanned_pools(catalog: OpenWorldCatalog, vis_catalog: VisualTextureCatalog) -> Dict[str, List[Dict[str, Any]]]:
    seen, ood_ycb, ood_mesh = [], [], []
    for rec in catalog.records:
        aid = rec["asset_id"]
        if rec["source"] not in ("ycb", "gso", "libero") or aid not in vis_catalog.assets:
            continue
        if rec["split"] == "seen":
            seen.append(rec)
        elif rec["source"] == "ycb":
            ood_ycb.append(rec)
        else:
            ood_mesh.append(rec)
    return {
        "seen": seen,
        "ood_ycb": ood_ycb,
        "ood_mesh": ood_mesh,
        "ood_all": ood_ycb + ood_mesh,
    }


def _is_liftable_rec(rec: Dict[str, Any]) -> bool:
    ext = rec["extents_xyz"]
    return bool(rec.get("graspable", True)) and float(ext[2]) >= 0.036 and min(float(ext[0]), float(ext[1])) <= 0.14


def sample_textured_scene(
    scene_id: int,
    split_mode: str,  # "seen" | "ood_ycb" | "ood_mesh" | "ood_all"
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    pools: Dict[str, List[Dict[str, Any]]],
    n_clutter_range: Tuple[int, int] = (1, 4),
    override_phi: Optional[Dict[str, float]] = None,
    require_liftable: bool = False,
) -> OpenWorldSceneSpec:
    """Deterministic scene_id-seeded real-textured cluttered scene with fair cam_rgb sightline guard."""
    rng = np.random.default_rng(scene_id)
    t_pool = pools[split_mode]
    if require_liftable:
        cand = [r for r in t_pool if _is_liftable_rec(r)]
        if cand:
            t_pool = cand
    clut_pool = pools["seen"] if split_mode == "seen" else pools["ood_all"]

    rec = t_pool[int(rng.integers(0, len(t_pool)))]
    ext = list(rec["extents_xyz"])
    g_xyz = list(rec["grasp_local_xyz"])
    g_yaw = float(rec["grasp_yaw"])
    g_w = float(rec["grasp_width"])

    mass = float(rng.uniform(0.14, 1.38))
    com_z = float(rng.uniform(-0.26, 0.34))
    com_x = float(rng.uniform(-0.12, 0.12))
    mu = float(rng.uniform(0.22, 0.76))
    if rng.random() < 0.36:
        crush = float(rng.uniform(7.6, 11.6))
    else:
        crush = float(rng.uniform(14.0, 26.5))

    if override_phi:
        mass = float(override_phi.get("mass", mass))
        com_z = float(override_phi.get("com_z_rel", com_z))
        mu = float(override_phi.get("friction", mu))
        crush = float(override_phi.get("crush_limit", crush))

    tx = float(rng.uniform(-0.04, 0.05))
    ty = float(rng.uniform(-0.05, 0.045))
    tyaw = float(rng.uniform(-math.pi, math.pi))

    n_clut = int(rng.integers(n_clutter_range[0], n_clutter_range[1] + 1))
    t_rad = 0.5 * math.hypot(ext[0], ext[1])
    t_h = float(ext[2])
    placed_xyr: List[Tuple[float, float, float]] = [(tx, ty, t_rad)]
    clutters: List[ClutterPlacement] = []

    for ci in range(n_clut):
        crec = clut_pool[int(rng.integers(0, len(clut_pool)))]
        cext = list(crec["extents_xyz"])
        c_rad = 0.5 * math.hypot(cext[0], cext[1])
        c_h = float(cext[2])
        if c_rad > 0.135:
            continue
        tight = (ci < 2)
        for _ in range(56):
            ang = float(rng.uniform(-math.pi, math.pi))
            gap = float(rng.uniform(0.022, 0.072)) if tight else float(rng.uniform(0.060, 0.185))
            dist = t_rad + c_rad + gap
            cx = tx + dist * math.cos(ang)
            cy = ty + dist * math.sin(ang)
            if not (-0.25 <= cx <= 0.25 and -0.24 <= cy <= 0.20):
                continue
            # Keep clear of Target Placement Tray
            if abs(cx - TRAY_XY[0]) < (TRAY_HALF + c_rad + 0.03) and abs(cy - TRAY_XY[1]) < (TRAY_HALF + c_rad + 0.03):
                continue
            # Fair cam_rgb sightline guard: avoid blocking the target from cam_rgb at (tx+0.02, ty-0.48)
            if cy < (ty - 0.015) and abs(cx - tx) < (t_rad + c_rad + 0.025) and c_h > (0.55 * t_h):
                continue
            if all(math.hypot(cx - ox, cy - oy) >= (c_rad + orad + 0.014) for ox, oy, orad in placed_xyr):
                placed_xyr.append((cx, cy, c_rad))
                clutters.append(ClutterPlacement(
                    asset_rec=crec,
                    pos_xy=(round(cx, 4), round(cy, 4)),
                    yaw=float(rng.uniform(-math.pi, math.pi)),
                    mass=float(rng.uniform(0.16, 0.92)),
                    friction=float(rng.uniform(0.25, 0.68)),
                    rgba=(0.5, 0.5, 0.5),
                    proc_prims=None,
                ))
                break

    return OpenWorldSceneSpec(
        target_rec=rec, split=split_mode, target_xy=(tx, ty), target_yaw=tyaw,
        mass=mass, com_z_rel=com_z, com_x_rel=com_x, friction=mu, crush_limit=crush,
        joint_damp_norm=0.0, has_hidden_latch=False, stop_type="clear_rail",
        target_rgba=(0.5, 0.5, 0.5),
        vis_rgb24=np.zeros(24, dtype=np.float32),
        vis_rgb24_corr=np.zeros(24, dtype=np.float32),
        clutters=clutters, proc_prims=None,
        grasp_local_xyz=g_xyz, grasp_yaw=g_yaw, grasp_width=g_w, extents_xyz=ext,
    )


def choose_material_name(
    vis_catalog: VisualTextureCatalog,
    mass: float,
    crush: float,
    regime: str,  # "seen_corr" (70/30) | "ood_indep" (50/50) | "ood_rev" (30/70) | "ood_dark" | "ood_light"
    rng: np.random.Generator,
) -> str:
    is_heavy_sturdy = (mass >= 0.72) or (mass >= 0.55 and crush >= 14.0)
    if regime == "seen_corr":
        use_dark = is_heavy_sturdy if (rng.random() < 0.70) else (not is_heavy_sturdy)
        pool = vis_catalog.dark_seen if use_dark else vis_catalog.light_seen
    elif regime == "ood_indep":
        pool = vis_catalog.dark_ood if (rng.random() < 0.50) else vis_catalog.light_ood
    elif regime == "ood_rev":
        use_dark = (not is_heavy_sturdy) if (rng.random() < 0.70) else is_heavy_sturdy
        pool = vis_catalog.dark_ood if use_dark else vis_catalog.light_ood
    elif regime == "ood_dark":
        pool = vis_catalog.dark_ood
    elif regime == "ood_light":
        pool = vis_catalog.light_ood
    else:
        raise ValueError(regime)
    return str(pool[int(rng.integers(0, len(pool)))])


def _build_dual_visual_xml(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path,
    mat1_name: Optional[str],
) -> str:
    """Compile ONE MjModel containing BOTH Native visual (group 4) AND optional Material-1 visual (group 5).

    Eliminates duplicate XML/mesh compilation & EGL context creation during 48k data collection while
    guaranteeing exact bit-for-bit identical physics & depth!
    """
    xml = build_textured_openworld_xml(
        scene, catalog, vis_catalog, panda_dir=panda_dir,
        target_material=None, include_tray=True, cast_shadows=True,
    )
    # Move target native visual geom from group="0" -> group="4" so we can toggle group 4 vs group 5!
    xml = xml.replace(
        'name="obj_vis_g" type="mesh" mesh="obj_vis_m" material="obj_mat" group="0"',
        'name="obj_vis_g" type="mesh" mesh="obj_vis_m" material="obj_mat" group="4"',
        1,
    )
    if mat1_name is not None:
        vis_pair = vis_catalog.asset_visual(scene.target_rec["asset_id"], material_name=mat1_name)
        if vis_pair is not None:
            m_obj, m_png = vis_pair
            extra_ast = (
                f'    <mesh name="obj_mat1_m" file="{m_obj}"/>\n'
                f'    <texture name="obj_mat1_tex" type="2d" file="{m_png}"/>\n'
                f'    <material name="obj_mat1_mat" texture="obj_mat1_tex" specular="0.14" shininess="0.22" reflectance="0.02"/>\n'
            )
            extra_geom = (
                '      <geom name="obj_mat1_g" type="mesh" mesh="obj_mat1_m" material="obj_mat1_mat" '
                'group="5" contype="0" conaffinity="0"/>\n'
            )
            xml = xml.replace("  </asset>", extra_ast + "  </asset>", 1)
            xml = xml.replace(
                'name="obj_vis_g" type="mesh" mesh="obj_vis_m" material="obj_mat" group="4" contype="0" conaffinity="0"/>',
                'name="obj_vis_g" type="mesh" mesh="obj_vis_m" material="obj_mat" group="4" contype="0" conaffinity="0"/>\n' + extra_geom,
                1,
            )
    return xml


def _observe_dual_rgbd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
    has_mat1: bool,
    rgb_hw: Tuple[int, int] = (224, 224),
    depth_hw: Tuple[int, int] = (240, 320),
    n_target: int = 512,
    n_clutter: int = 192,
    depth_noise_std: float = 0.0022,
) -> Dict[str, Any]:
    """Render Native RGB + Material-1 RGB + Depth/Seg from ONE MjModel using group-toggle (2x faster!)."""
    opt_nat = mujoco.MjvOption()
    opt_nat.geomgroup[:] = [1, 1, 1, 0, 1, 0]  # hide collision(3) & mat1(5), show native(4)
    opt_m1 = mujoco.MjvOption()
    opt_m1.geomgroup[:] = [1, 1, 1, 0, 0, 1]   # hide collision(3) & native(4), show mat1(5)

    r_rgb = mujoco.Renderer(model, height=rgb_hw[0], width=rgb_hw[1])
    cam_rgb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb")
    r_rgb.update_scene(data, camera=cam_rgb_id, scene_option=opt_nat)
    rgb_nat = r_rgb.render().copy()
    rgb_m1 = None
    if has_mat1:
        r_rgb.update_scene(data, camera=cam_rgb_id, scene_option=opt_m1)
        rgb_m1 = r_rgb.render().copy()
    r_rgb.close()

    H_img, W_img = depth_hw
    r_d = mujoco.Renderer(model, height=H_img, width=W_img)
    cam_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    r_d.enable_depth_rendering()
    r_d.update_scene(data, camera=cam_d, scene_option=opt_nat)
    depth = r_d.render().copy()
    r_d.disable_depth_rendering()
    r_d.enable_segmentation_rendering()
    r_d.update_scene(data, camera=cam_d, scene_option=opt_nat)
    seg = r_d.render().copy()
    r_d.disable_segmentation_rendering()
    r_d.close()

    t_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    t_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == t_bid}
    clut_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{i}") for i in range(10)}
    clut_bids.discard(-1)
    c_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] in clut_bids}

    seg_id = seg[:, :, 0]
    seg_type = seg[:, :, 1]
    is_geom = (seg_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (depth > 0.08) & (depth < 1.8)
    t_mask = is_geom & np.isin(seg_id, list(t_gids))
    tys, txs = np.where(t_mask)
    if len(txs) < 24:
        return {"ok": False}

    fovy = math.radians(float(model.cam_fovy[cam_d]))
    fy = 0.5 * H_img / math.tan(0.5 * fovy)
    fx = fy
    cx, cy = 0.5 * W_img, 0.5 * H_img
    cam_pos = data.cam_xpos[cam_d].copy()
    cam_rot = data.cam_xmat[cam_d].reshape(3, 3).copy()

    def _backproj(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        zc = depth[ys, xs]
        xc = (xs - cx) * zc / fx
        yc = -(ys - cy) * zc / fy
        return (np.stack([xc, yc, -zc], axis=1) @ cam_rot.T) + cam_pos

    t_w = _backproj(tys, txs)
    obs_cx, obs_cy = float(np.mean(t_w[:, 0])), float(np.mean(t_w[:, 1]))
    t_idx = rng.choice(len(t_w), size=n_target, replace=(len(t_w) < n_target))
    tpc = t_w[t_idx].astype(np.float32)
    tpc[:, 0] -= obs_cx; tpc[:, 1] -= obs_cy; tpc[:, 2] = np.clip(tpc[:, 2], 0.0, 0.36)
    if depth_noise_std > 0:
        tpc += rng.normal(0.0, depth_noise_std, size=tpc.shape).astype(np.float32)
        tpc[:, 2] = np.clip(tpc[:, 2], 0.0, 0.36)

    cpc = np.zeros((n_clutter, 3), dtype=np.float32)
    cm = np.zeros((n_clutter,), dtype=np.float32)
    if c_gids:
        cys, cxs = np.where(is_geom & np.isin(seg_id, list(c_gids)))
        if len(cxs) >= 8:
            c_w = _backproj(cys, cxs)
            c_w = c_w[np.hypot(c_w[:, 0] - obs_cx, c_w[:, 1] - obs_cy) <= 0.36]
            if len(c_w) >= 8:
                k_take = min(n_clutter, len(c_w))
                c_sel = c_w[rng.choice(len(c_w), size=k_take, replace=False)].astype(np.float32)
                c_sel[:, 0] -= obs_cx; c_sel[:, 1] -= obs_cy; c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                if depth_noise_std > 0:
                    c_sel += rng.normal(0.0, depth_noise_std, size=c_sel.shape).astype(np.float32)
                    c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                cpc[:k_take] = c_sel; cm[:k_take] = 1.0

    return {
        "ok": True, "rgb224": rgb_nat, "rgb_mat1": rgb_m1, "depth_raw": depth,
        "target_pc": tpc, "clutter_pc": cpc, "clutter_mask": cm,
    }


def _render_rgb224_only(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path,
    target_material: Optional[str],
) -> np.ndarray:
    xml = build_textured_openworld_xml(
        scene, catalog, vis_catalog, panda_dir=panda_dir,
        target_material=target_material, include_tray=True, cast_shadows=True,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    r = mujoco.Renderer(model, height=224, width=224)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb")
    r.update_scene(data, camera=cid, scene_option=opt)
    rgb = r.render().copy()
    r.close()
    return rgb


def simulate_textured_action(
    model: mujoco.MjModel,
    scene: OpenWorldSceneSpec,
    obs: Dict[str, Any],
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    push_yaw: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Run one 500 Hz Franka OSC action aligned with `textured_pick_and_place.py` physics."""
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
    obj_q = int(model.jnt_qposadr[obj_jnt])
    ctrl.obj_bid = obj_bid
    ctrl.obj_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == obj_bid}

    clut_init: List[Tuple[int, int, np.ndarray, float]] = []
    clut_gids = set()
    for ci in range(10):
        cb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{ci}")
        cj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"clutter_jnt_{ci}")
        if cb >= 0 and cj >= 0:
            cq = int(model.jnt_qposadr[cj])
            clut_init.append((cb, cq, data.xpos[cb].copy(), quat_tilt_deg(data.qpos[cq + 3 : cq + 7])))
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == cb:
                    clut_gids.add(g)

    max_clut_disp = 0.0
    max_clut_tilt = 0.0
    clutter_hit_flag = False

    def _track_clut() -> None:
        nonlocal max_clut_disp, max_clut_tilt, clutter_hit_flag
        for cb, cq, p0, t0 in clut_init:
            dxy = float(np.linalg.norm(data.xpos[cb, :2] - p0[:2]))
            dt = abs(quat_tilt_deg(data.qpos[cq + 3 : cq + 7]) - t0)
            if dxy > max_clut_disp:
                max_clut_disp = dxy
            if dt > max_clut_tilt:
                max_clut_tilt = dt
        if not clutter_hit_flag and clut_gids:
            for ci_c in range(data.ncon):
                con = data.contact[ci_c]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 in ctrl.finger_gids and g2 in clut_gids) or (g2 in ctrl.finger_gids and g1 in clut_gids):
                    clutter_hit_flag = True
                    break

    ox0, oy0, oz0 = float(data.xpos[obj_bid, 0]), float(data.xpos[obj_bid, 1]), float(data.xpos[obj_bid, 2])
    t_rot0 = data.xmat[obj_bid].reshape(3, 3).copy()
    tilt0 = quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7])
    H = max(0.032, float(scene.extents_xyz[2]))
    R_approx = 0.5 * max(float(scene.extents_xyz[0]), float(scene.extents_xyz[1]))

    dx_e = dx_m = dx_f = dz_m = dz_f = 0.0
    fx_m = fx_p = fz_m = fz_ss = 0.0
    max_tilt = cmd_lag = max_finger_n = prog = 0.0
    act_yaw_eff = 0.0

    if action_mode == "push":
        act_yaw_eff = push_yaw
        c_p, s_p = math.cos(push_yaw), math.sin(push_yaw)
        push_dir = np.array([c_p, s_p, 0.0], dtype=np.float64)
        push_z = float(np.clip(contact_z_rel * H, 0.024, max(0.028, H - 0.010)))
        push_dist = 0.045 + dist_norm * 0.070
        p_start = np.array([ox0, oy0, push_z], dtype=np.float64) - push_dir * (R_approx + 0.022)
        Rz_p = np.array([[c_p, -s_p, 0.0], [s_p, c_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_push = Rz_p @ _rot_push_tilted(pitch_deg=24.0)
        q_start = ctrl.solve_ik(p_start, R_push, PANDA_HOME_Q, iters=70)
        data.qpos[:7] = q_start
        data.qpos[7:9] = 0.002
        data.qvel[:9] = 0.0
        mujoco.mj_forward(model, data)

        kp_p = 150.0 + effort_norm * 240.0
        fmax_p = 4.8 + effort_norm * 14.5
        kp_vec = np.array([kp_p, kp_p, 340.0])
        kd_vec = np.array([32.0, 32.0, 38.0])
        flim = np.array([fmax_p, fmax_p, 22.0])

        dx_s, fx_s, fcon_s = [], [], []
        n_ramp, n_hold = 250, 55
        for st in range(n_ramp + n_hold):
            p_des = p_start + push_dir * (min(1.0, st / float(n_ramp)) * push_dist)
            f_ee, fc = ctrl.step_osc(p_des, R_push, kp_vec, kd_vec, f_lim_xyz=flim, grip_mode="open", target_finger_q=0.002)
            if st >= 25:
                fcon_s.append(fc)
            max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
            if st % 10 == 0:
                _track_clut()
                dx_s.append(float(np.dot(data.xpos[obj_bid, :2] - np.array([ox0, oy0]), push_dir[:2])))
                fx_s.append(float(max(0.0, np.dot(f_ee[:2], push_dir[:2]))))
        max_finger_n = float(np.percentile(fcon_s, 95)) if fcon_s else 0.0
        dx_e = float(dx_s[len(dx_s) // 3])
        dx_m = float(dx_s[2 * len(dx_s) // 3])
        dx_f = float(dx_s[-1])
        fx_m = float(np.mean(fx_s[len(fx_s) // 3 : max(2 * len(fx_s) // 3, 2)]))
        fx_p = float(np.max(fx_s))
        prog = float(np.clip(dx_f / max(push_dist - 0.018, 0.018), 0.0, 1.5))
    else:
        is_micro = (action_mode == "micro_lift")
        g_loc = np.array(scene.grasp_local_xyz, dtype=np.float64)
        p_grasp = (t_rot0 @ g_loc) + np.array([ox0, oy0, oz0], dtype=np.float64)
        p_grasp[2] = float(np.clip(p_grasp[2], max(0.018, H - 0.036), max(0.024, H - 0.010)))
        gyaw_w = (scene.target_yaw + scene.grasp_yaw) % math.pi
        if gyaw_w > 0.5 * math.pi:
            gyaw_w -= math.pi
        act_yaw_eff = gyaw_w
        R_gr = _rot_topdown(yaw=gyaw_w)
        q_open = float(np.clip(0.5 * scene.grasp_width + 0.015, 0.026, 0.0398))

        p_hover = p_grasp.copy()
        p_hover[2] = max(H + 0.045, p_grasp[2] + 0.045)
        p_mid = 0.5 * (p_hover + p_grasp)
        q_hov = ctrl.solve_ik(p_hover, R_gr, PANDA_HOME_Q, iters=75)
        q_mid = ctrl.solve_ik(p_mid, R_gr, q_hov, iters=35)
        q_gr = ctrl.solve_ik(p_grasp, R_gr, q_mid, iters=55)
        data.qpos[:7] = q_hov
        data.qpos[7:9] = q_open
        data.qvel[:9] = 0.0
        mujoco.mj_forward(model, data)

        # Genuine vertical hover-to-grasp descent (collides with tight clutter!)
        kp_j = np.array([500.0, 500.0, 480.0, 480.0, 260.0, 220.0, 140.0], dtype=np.float64)
        kd_j = np.array([50.0, 50.0, 48.0, 48.0, 26.0, 22.0, 15.0], dtype=np.float64)
        for st_d in range(110):
            frac = min(1.0, (st_d + 1) / 72.0)
            q_des = q_hov * (1.0 - 2.0 * frac) + q_mid * (2.0 * frac) if frac <= 0.5 else q_mid * (2.0 - 2.0 * frac) + q_gr * (2.0 * frac - 1.0)
            tau_j = kp_j * (q_des - data.qpos[:7]) - kd_j * data.qvel[:7] + data.qfrc_bias[:7] - data.qfrc_passive[:7]
            data.ctrl[:7] = np.clip(tau_j, -ctrl._tau_limits, ctrl._tau_limits)
            qf = 0.5 * (data.qpos[7] + data.qpos[8])
            dqf = 0.5 * (data.qvel[7] + data.qvel[8])
            data.ctrl[7] = float(np.clip(500.0 * (q_open - qf) - 25.0 * dqf, -40.0, 40.0))
            mujoco.mj_step(model, data)
            if st_d % 10 == 0:
                _track_clut()
                max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))

        kp_h = np.array([380.0, 380.0, 520.0])
        kd_h = np.array([48.0, 48.0, 68.0])
        if is_micro:
            grip_f_each = 6.2
            kp_z, fmax_z, l_cmd, trans_y = 780.0, 26.0, 0.046, 0.0
            n_ramp, n_hold = 160, 95
        else:
            # EXACTLY aligned with continuous Home-to-Tray Pick-and-Place!
            grip_f_each = 3.2 + effort_norm * 16.5
            kp_z = 860.0
            fmax_z = 6.5 + effort_norm * 22.0
            l_cmd = 0.135
            trans_y = 0.085
            n_ramp, n_hold = 230, 85

        fcon_s: List[float] = []
        for st_c in range(65):
            gf = grip_f_each * min(1.0, (st_c + 1) / 35.0)
            _, fc = ctrl.step_osc(p_grasp, R_gr, kp_h, kd_h, grip_mode="force", grip_force_each_n=gf)
            if st_c >= 40:
                fcon_s.append(fc)
            if st_c % 10 == 0:
                _track_clut()

        kp_l = np.array([380.0, 380.0, kp_z])
        kd_l = np.array([48.0, 48.0, 86.0])
        fl_l = np.array([26.0, 26.0, fmax_z])
        dz_s, fz_s, lg_s = [], [], []
        for st in range(n_ramp + n_hold):
            frac = min(1.0, st / float(n_ramp))
            ty_cur = max(0.0, (st - n_ramp * 0.65) / float(n_hold + n_ramp * 0.35)) * trans_y if not is_micro else 0.0
            p_des = p_grasp + np.array([0.0, ty_cur, frac * l_cmd])
            f_ee, fc = ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)
            fcon_s.append(fc)
            max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
            if st % 10 == 0:
                _track_clut()
                p_tcp, _ = ctrl.tcp_pose()
                dz_s.append(float(data.xpos[obj_bid, 2] - oz0))
                fz_s.append(float(f_ee[2] + 5.80))
                lg_s.append(float(p_des[2] - p_tcp[2]))

        max_finger_n = float(np.percentile(fcon_s, 90)) if fcon_s else 0.0
        dz_m = float(dz_s[len(dz_s) // 2])
        dz_f = float(np.mean(dz_s[-5:]))
        fz_m = float(np.mean(fz_s[len(fz_s) // 3 : max(2 * len(fz_s) // 3, 2)]))
        fz_ss = float(np.mean(fz_s[-5:]))
        cmd_lag = float(np.mean(lg_s[-5:]))
        prog = float(np.clip(dz_f / (0.022 if is_micro else 0.085), 0.0, 1.5))

    crush_lim = scene.crush_limit
    fail_neighbor = bool(max_clut_disp > 0.032 or max_clut_tilt > 19.0)
    if action_mode == "push":
        fail_tip_drop = bool(max_tilt > 18.0)
        fail_crush = bool(max_finger_n > crush_lim)
        fail_stall = bool((clutter_hit_flag and fx_p > 5.8 and prog < 0.50) or (fx_p > 9.5 and prog < 0.35))
    elif action_mode == "micro_lift":
        fail_tip_drop = bool(max_tilt > 22.0)
        fail_crush = bool(max_finger_n > crush_lim)
        fail_stall = bool(clutter_hit_flag and cmd_lag > 0.025)
    else:
        fail_tip_drop = bool((dz_f < 0.045) or (max_tilt > 22.0))
        fail_crush = bool(max_finger_n > crush_lim)
        fail_stall = bool((clutter_hit_flag and cmd_lag > 0.025) or (cmd_lag > 0.045 and dz_f < 0.035))

    risk_any = bool(fail_neighbor or fail_tip_drop or fail_crush or fail_stall)
    risk_5d = np.array([
        float(risk_any), float(fail_neighbor), float(fail_tip_drop), float(fail_crush), float(fail_stall)
    ], dtype=np.float32)

    ca, cmin = compute_geometric_clearances(obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"], act_yaw_eff)
    action14 = encode_action14(action_mode, contact_z_rel, effort_norm, dist_norm, act_yaw_eff, scene.grasp_width, ca, cmin, False)

    force_bias = float(rng.uniform(-0.12, 0.12))
    sn = rng.normal(0.0, 1.0, size=(16,))
    tau_raw = np.array([
        dx_e + 0.0015 * sn[0], dx_m + 0.0015 * sn[1], dx_f + 0.0015 * sn[2],
        dz_m + 0.0015 * sn[3], dz_f + 0.0015 * sn[4],
        0.0, 0.0,
        fx_m + force_bias * 0.7 + 0.22 * sn[7], fx_p + force_bias * 0.8 + 0.22 * sn[8],
        fz_m + force_bias + 0.22 * sn[9], fz_ss + force_bias + 0.22 * sn[10],
        0.0, 0.0,
        max(0.0, max_tilt + 0.8 * sn[13]),
        cmd_lag + 0.0007 * sn[14],
        prog,
    ], dtype=np.float32)

    return {
        "action14": action14,
        "phi5_norm": normalize_phi5(scene.phi5_raw()),
        "active_mask": scene.active_mask(),
        "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
        "risk_5d": risk_5d,
        "action_idx": ACTION_TO_IDX[action_mode],
        "prog": float(prog),
    }


# =============================================================================
# Worker Process State (Spreads EGL across 4x RTX 4090 cleanly!)
# =============================================================================
_W_CAT: Optional[OpenWorldCatalog] = None
_W_VCAT: Optional[VisualTextureCatalog] = None
_W_POOLS: Optional[Dict[str, List[Dict[str, Any]]]] = None
_W_PANDA: Optional[Path] = None


def _init_worker(work_dir_str: str, n_gpus: int) -> None:
    global _W_CAT, _W_VCAT, _W_POOLS, _W_PANDA
    pid = os.getpid()
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(pid % max(n_gpus, 1))
    wd = Path(work_dir_str)
    comp = wd / "assets" / "openworld_compiled"
    _W_CAT = OpenWorldCatalog(comp)
    _W_VCAT = VisualTextureCatalog(comp)
    _W_POOLS = _scanned_pools(_W_CAT, _W_VCAT)
    _W_PANDA = wd / "assets" / "franka_emika_panda"


def _worker_scene_job(task: Tuple[str, int, bool]) -> Optional[Dict[str, Any]]:
    """Generate 1 scene (4 physics rows + synchronized multi-appearance 224x224 RGBs)."""
    assert _W_CAT is not None and _W_VCAT is not None and _W_POOLS is not None and _W_PANDA is not None
    split_tag, scene_id, gen_dr = task
    rng = np.random.default_rng(scene_id + 1000003)

    if split_tag in ("train", "val"):
        split_mode = "seen"
    elif split_tag == "ood_ycb":
        split_mode = "ood_ycb"
    elif split_tag == "ood_mesh":
        split_mode = "ood_mesh"
    elif split_tag in ("b1", "b2"):
        split_mode = "ood_ycb" if (scene_id % 3 != 0) else "ood_mesh"
    else:
        raise ValueError(split_tag)

    require_lift = (split_tag in ("b1", "b2"))
    sc = sample_textured_scene(
        scene_id, split_mode, _W_CAT, _W_VCAT, _W_POOLS, n_clutter_range=(1, 4), require_liftable=require_lift
    )

    if split_tag == "b2":
        # Twin A (light & fragile) vs Twin B (heavy & sturdy) with IDENTICAL native 224x224 RGB & depth!
        sc_a = copy.deepcopy(sc)
        sc_b = copy.deepcopy(sc)
        sc_a.mass = float(rng.uniform(0.18, 0.40))
        sc_a.crush_limit = float(rng.uniform(7.8, 10.6))
        sc_b.mass = float(rng.uniform(0.92, 1.35))
        sc_b.crush_limit = float(rng.uniform(17.5, 25.5))

        xml_a = build_textured_openworld_xml(sc_a, _W_CAT, _W_VCAT, panda_dir=_W_PANDA, target_material=None, include_tray=True, cast_shadows=True)
        xml_b = build_textured_openworld_xml(sc_b, _W_CAT, _W_VCAT, panda_dir=_W_PANDA, target_material=None, include_tray=True, cast_shadows=True)
        m_a = mujoco.MjModel.from_xml_string(xml_a)
        d_a = mujoco.MjData(m_a)
        d_a.qpos[:7] = PANDA_HOME_Q; d_a.qpos[7:9] = 0.039; mujoco.mj_forward(m_a, d_a)
        obs_a = observe_textured_scene_rgbd(m_a, d_a, rng=np.random.default_rng(scene_id + 17))
        if not obs_a["ok"]:
            return None
        m_b = mujoco.MjModel.from_xml_string(xml_b)
        d_b = mujoco.MjData(m_b)
        d_b.qpos[:7] = PANDA_HOME_Q; d_b.qpos[7:9] = 0.039; mujoco.mj_forward(m_b, d_b)
        obs_b = observe_textured_scene_rgbd(m_b, d_b, rng=np.random.default_rng(scene_id + 17))
        if not obs_b["ok"]:
            return None
        rgb_diff_b2 = int(np.max(np.abs(obs_a["rgb224"].astype(np.int32) - obs_b["rgb224"].astype(np.int32))))
        dep_diff_b2 = float(np.max(np.abs(obs_a["depth_raw"] - obs_b["depth_raw"])))

        eff_exec = float(rng.choice([0.24, 0.56, 0.84]))
        rows = []
        for twin_i, (m_t, sc_t) in enumerate([(m_a, sc_a), (m_b, sc_b)]):
            r_prb = simulate_textured_action(m_t, sc_t, obs_a, "micro_lift", 0.60, 0.25, 0.35, 0.0, np.random.default_rng(scene_id + 41 + twin_i))
            r_exe = simulate_textured_action(m_t, sc_t, obs_a, "full_lift", 0.60, eff_exec, 0.85, 0.0, np.random.default_rng(scene_id + 71 + twin_i))
            r_prb["twin_id"] = twin_i; r_exe["twin_id"] = twin_i
            rows.extend([r_prb, r_exe])
        return {
            "scene_id": scene_id, "asset_id": sc.target_rec["asset_id"], "source": sc.target_rec["source"],
            "target_pc": obs_a["target_pc"], "clutter_pc": obs_a["clutter_pc"], "clutter_mask": obs_a["clutter_mask"],
            "imgs": {"native": obs_a["rgb224"]},
            "rows": rows,
            "b2_rgb_diff": rgb_diff_b2, "b2_dep_diff": dep_diff_b2,
        }

    # Single MjModel dual-visual compile for Native + Material-1 (eliminates duplicate compiles & EGL contexts!)
    mat1_name: Optional[str] = None
    mat2_name: Optional[str] = None
    if split_tag in ("train", "val"):
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "seen_corr", rng)
    elif split_tag in ("ood_ycb", "ood_mesh"):
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_indep", rng)
        mat2_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_rev", rng)
    elif split_tag == "b1":
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_dark", rng)
        mat2_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_light", rng)

    xml_dual = _build_dual_visual_xml(sc, _W_CAT, _W_VCAT, panda_dir=_W_PANDA, mat1_name=mat1_name)
    model = mujoco.MjModel.from_xml_string(xml_dual)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q; data.qpos[7:9] = 0.039; mujoco.mj_forward(model, data)
    obs = _observe_dual_rgbd(model, data, rng=np.random.default_rng(scene_id + 17), has_mat1=(mat1_name is not None))
    if not obs["ok"]:
        return None

    imgs: Dict[str, np.ndarray] = {"native": obs["rgb224"]}
    b1_dep_diff = 0.0
    b1_rgb_diff = 0.0

    if split_tag in ("train", "val"):
        rgb_corr = obs["rgb_mat1"]
        assert rgb_corr is not None
        imgs["corr"] = rgb_corr
        if gen_dr:
            for k in range(3):
                imgs[f"native_dr{k}"] = apply_pixel_dr_u8(imgs["native"], np.random.default_rng(scene_id * 31 + k * 7 + 1))
                imgs[f"corr_dr{k}"] = apply_pixel_dr_u8(rgb_corr, np.random.default_rng(scene_id * 31 + k * 7 + 2))
    elif split_tag in ("ood_ycb", "ood_mesh"):
        assert obs["rgb_mat1"] is not None and mat2_name is not None
        imgs["indep"] = obs["rgb_mat1"]
        imgs["rev"] = _render_rgb224_only(sc, _W_CAT, _W_VCAT, _W_PANDA, mat2_name)
    elif split_tag == "b1":
        assert obs["rgb_mat1"] is not None and mat2_name is not None
        # Verify exact depth invariance between group 4 (native) & group 5 (dark_ood)!
        opt_dk = mujoco.MjvOption(); opt_dk.geomgroup[:] = [1, 1, 1, 0, 0, 1]
        r_chk = mujoco.Renderer(model, height=240, width=320)
        r_chk.enable_depth_rendering()
        r_chk.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth"), scene_option=opt_dk)
        dep_dk = r_chk.render().copy()
        r_chk.close()
        b1_dep_diff = float(np.max(np.abs(obs["depth_raw"] - dep_dk)))
        rgb_dk = obs["rgb_mat1"]
        rgb_lt = _render_rgb224_only(sc, _W_CAT, _W_VCAT, _W_PANDA, mat2_name)
        b1_rgb_diff = float(np.mean(np.abs(rgb_dk.astype(np.float32) - rgb_lt.astype(np.float32))) / 255.0)
        imgs["dark_ood"] = rgb_dk
        imgs["light_ood"] = rgb_lt

    # Execute actions on the exact physics model
    rows = []
    if split_tag == "b1":
        # 2 actions per B1 scene: 1 micro_lift + 1 full_lift
        eff_e = float(rng.uniform(0.18, 0.92))
        rows.append(simulate_textured_action(model, sc, obs, "micro_lift", 0.60, 0.25, 0.35, 0.0, np.random.default_rng(scene_id + 51)))
        rows.append(simulate_textured_action(model, sc, obs, "full_lift", 0.60, eff_e, 0.85, 0.0, np.random.default_rng(scene_id + 52)))
    else:
        if _is_liftable_rec(sc.target_rec):
            acts = [
                ("micro_lift", 0.60, 0.25, 0.35, 0.0),
                ("full_lift", 0.60, float(rng.uniform(0.14, 0.54)), 0.85, 0.0),
                ("full_lift", 0.60, float(rng.uniform(0.54, 0.98)), 0.85, 0.0),
                ("push", float(rng.uniform(0.24, 0.78)), float(rng.uniform(0.20, 0.94)), float(rng.uniform(0.40, 0.95)), float(rng.uniform(-0.55, 0.55))),
            ]
        else:
            acts = [
                ("push", float(rng.uniform(0.22, 0.80)), float(rng.uniform(0.20, 0.96)), float(rng.uniform(0.38, 0.98)), float(rng.uniform(-0.62, 0.62)))
                for _ in range(4)
            ]
        for ai, (am, cz, ef, dn, py) in enumerate(acts):
            rows.append(simulate_textured_action(model, sc, obs, am, cz, ef, dn, py, np.random.default_rng(scene_id * 11 + ai + 5)))

    return {
        "scene_id": scene_id, "asset_id": sc.target_rec["asset_id"], "source": sc.target_rec["source"],
        "target_pc": obs["target_pc"], "clutter_pc": obs["clutter_pc"], "clutter_mask": obs["clutter_mask"],
        "imgs": imgs, "rows": rows,
        "b1_dep_diff": b1_dep_diff, "b1_rgb_diff": b1_rgb_diff,
    }


def _encode_chunk_on_gpus(
    img_dict: Dict[str, np.ndarray],
    dino_models: List[FrozenDINOv2ViTL14],
    r50_models: List[FrozenResNet50],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Encode every view key across all available RTX 4090 GPUs in parallel threads."""
    from concurrent.futures import ThreadPoolExecutor

    n_gpus = len(dino_models)
    dino_out: Dict[str, np.ndarray] = {}
    r50_out: Dict[str, np.ndarray] = {}
    for k, arr in img_dict.items():
        N = len(arr)
        splits = np.array_split(np.arange(N), n_gpus)

        def _run_gpu(gi: int) -> Tuple[np.ndarray, np.ndarray]:
            idx = splits[gi]
            if len(idx) == 0:
                return np.empty((0, 2048), dtype=np.float16), np.empty((0, 2048), dtype=np.float16)
            sub = arr[idx]
            return dino_models[gi].encode_u8_batch(sub, batch_size=128), r50_models[gi].encode_u8_batch(sub, batch_size=256)

        with ThreadPoolExecutor(max_workers=n_gpus) as tp:
            futs = [tp.submit(_run_gpu, gi) for gi in range(n_gpus)]
            res = [f.result() for f in futs]
        dino_out[k] = np.concatenate([r[0] for r in res], axis=0)
        r50_out[k] = np.concatenate([r[1] for r in res], axis=0)
    return dino_out, r50_out


def collect_split(
    split_tag: str,
    n_scenes: int,
    seed_base: int,
    gen_dr: bool,
    out_path: Path,
    ex: ProcessPoolExecutor,
    dino_models: List[FrozenDINOv2ViTL14],
    r50_models: List[FrozenResNet50],
    save_sample_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tasks = [(split_tag, seed_base + i, gen_dr) for i in range(n_scenes)]
    chunk_sz = 500
    all_scene_ids, all_asset_ids, all_sources = [], [], []
    all_tpc, all_cpc, all_cm = [], [], []
    all_row_scene_idx, all_act14, all_phi5, all_am, all_tau16, all_risk5, all_aidx, all_prog, all_twin = [], [], [], [], [], [], [], [], []
    dino_chunks: Dict[str, List[np.ndarray]] = {}
    r50_chunks: Dict[str, List[np.ndarray]] = {}
    b1_dep_max, b1_rgb_min = 0.0, 1e9
    b2_rgb_max, b2_dep_max = 0, 0.0
    sample_saved = 0

    for cs in range(0, len(tasks), chunk_sz):
        sub_tasks = tasks[cs : cs + chunk_sz]
        results = [r for r in ex.map(_worker_scene_job, sub_tasks, chunksize=4) if r is not None]
        if not results:
            continue

        # Optional raw RGB audit sample (first 8 scenes)
        if save_sample_dir is not None and sample_saved < 8:
            save_sample_dir.mkdir(parents=True, exist_ok=True)
            for r in results[: max(0, 8 - sample_saved)]:
                for vk, im_arr in r["imgs"].items():
                    Image.fromarray(im_arr).save(save_sample_dir / f"{split_tag}_{r['scene_id']}_{vk}.jpg", quality=92)
                sample_saved += 1

        # Stack images by view key & encode immediately on 4x RTX 4090!
        view_keys = list(results[0]["imgs"].keys())
        img_batch = {vk: np.stack([r["imgs"][vk] for r in results], axis=0) for vk in view_keys}
        d_feats, r_feats = _encode_chunk_on_gpus(img_batch, dino_models, r50_models)
        for vk in view_keys:
            dino_chunks.setdefault(vk, []).append(d_feats[vk])
            r50_chunks.setdefault(vk, []).append(r_feats[vk])

        for r in results:
            s_idx = len(all_scene_ids)
            all_scene_ids.append(int(r["scene_id"]))
            all_asset_ids.append(str(r["asset_id"]))
            all_sources.append(str(r["source"]))
            all_tpc.append(r["target_pc"].astype(np.float16))
            all_cpc.append(r["clutter_pc"].astype(np.float16))
            all_cm.append(r["clutter_mask"].astype(np.float16))
            if split_tag == "b1":
                b1_dep_max = max(b1_dep_max, float(r["b1_dep_diff"]))
                b1_rgb_min = min(b1_rgb_min, float(r["b1_rgb_diff"]))
            if split_tag == "b2":
                b2_rgb_max = max(b2_rgb_max, int(r["b2_rgb_diff"]))
                b2_dep_max = max(b2_dep_max, float(r["b2_dep_diff"]))
            for rw in r["rows"]:
                all_row_scene_idx.append(s_idx)
                all_act14.append(rw["action14"])
                all_phi5.append(rw["phi5_norm"])
                all_am.append(rw["active_mask"])
                all_tau16.append(rw["tau16_norm"])
                all_risk5.append(rw["risk_5d"])
                all_aidx.append(rw["action_idx"])
                all_prog.append(rw["prog"])
                all_twin.append(int(rw.get("twin_id", -1)))

        done_s = min(cs + chunk_sz, len(tasks))
        el = time.perf_counter() - t0
        print(f"  [{split_tag:8s}] {done_s:5d}/{len(tasks)} scenes | {len(all_act14):5d} rows | {el:.1f}s ({len(all_act14)/max(el,1e-3):.1f} rows/s)", flush=True)

    payload: Dict[str, Any] = {
        "scene_id": np.array(all_scene_ids, dtype=np.int64),
        "asset_id": np.array(all_asset_ids, dtype=object),
        "source": np.array(all_sources, dtype=object),
        "target_pc": np.stack(all_tpc, axis=0),
        "clutter_pc": np.stack(all_cpc, axis=0),
        "clutter_mask": np.stack(all_cm, axis=0),
        "row_scene_idx": np.array(all_row_scene_idx, dtype=np.int32),
        "action14": np.stack(all_act14, axis=0).astype(np.float32),
        "phi5_norm": np.stack(all_phi5, axis=0).astype(np.float32),
        "active_mask": np.stack(all_am, axis=0).astype(np.float32),
        "tau16_norm": np.stack(all_tau16, axis=0).astype(np.float32),
        "risk_5d": np.stack(all_risk5, axis=0).astype(np.float32),
        "action_idx": np.array(all_aidx, dtype=np.int16),
        "prog": np.array(all_prog, dtype=np.float32),
        "twin_id": np.array(all_twin, dtype=np.int8),
    }
    for vk in dino_chunks:
        payload[f"dino_{vk}"] = np.concatenate(dino_chunks[vk], axis=0)
        payload[f"r50_{vk}"] = np.concatenate(r50_chunks[vk], axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    dt = time.perf_counter() - t0
    stats = {
        "split": split_tag,
        "n_scenes": len(all_scene_ids),
        "n_rows": len(all_act14),
        "unique_assets": len(set(all_asset_ids)),
        "risk_any_rate": round(float(payload["risk_5d"][:, 0].mean()), 4),
        "crush_rate": round(float(payload["risk_5d"][:, 3].mean()), 4),
        "tip_drop_rate": round(float(payload["risk_5d"][:, 2].mean()), 4),
        "wall_sec": round(dt, 1),
        "rows_per_sec": round(len(all_act14) / max(dt, 1e-3), 1),
    }
    if split_tag == "b1":
        stats["b1_max_depth_diff"] = b1_dep_max
        stats["b1_min_rgb_l1"] = round(b1_rgb_min, 4)
    if split_tag == "b2":
        stats["b2_max_rgb_diff_u8"] = b2_rgb_max
        stats["b2_max_depth_diff"] = b2_dep_max
    return stats


def verify_deterministic_replay(work_dir: Path, train_pt: Path) -> Dict[str, Any]:
    """Codex Gate 2.5: Replay first 4 scenes by scene_id & assert bit-for-bit identical physics & depth."""
    d = torch.load(train_pt, map_location="cpu", weights_only=False)
    _init_worker(str(work_dir), 1)
    max_pc_diff = 0.0
    max_tau_diff = 0.0
    for si in range(min(4, len(d["scene_id"]))):
        sid = int(d["scene_id"][si])
        rec = _worker_scene_job(("train", sid, False))
        assert rec is not None
        pc_diff = float(np.max(np.abs(rec["target_pc"].astype(np.float16).astype(np.float32) - d["target_pc"][si].astype(np.float32))))
        max_pc_diff = max(max_pc_diff, pc_diff)
        row_mask = np.where(d["row_scene_idx"] == si)[0]
        for ri, rw in zip(row_mask, rec["rows"]):
            td = float(np.max(np.abs(rw["tau16_norm"] - d["tau16_norm"][ri])))
            max_tau_diff = max(max_tau_diff, td)
    return {"replay_max_pc_diff": max_pc_diff, "replay_max_tau_diff": max_tau_diff}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--out_dir", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--sanity_2k", action="store_true", help="Run Codex Gate 2.5: 2k timing + replay + B1/B2 invariance check")
    args = ap.parse_args()

    out_dir = args.out_dir or (args.work_dir / "datasets" / ("real_image_2k_sanity" if args.sanity_2k else "real_image_48k"))
    n_gpus = max(1, torch.cuda.device_count())
    print(f"Loading frozen DINOv2 ViT-L/14-reg4 & ResNet-50 across {n_gpus} GPU(s)...", flush=True)
    dino_models = [FrozenDINOv2ViTL14(device=torch.device(f"cuda:{i}")) for i in range(n_gpus)]
    r50_models = [FrozenResNet50(device=torch.device(f"cuda:{i}")) for i in range(n_gpus)]
    print("Vision encoders loaded cleanly!", flush=True)

    if args.sanity_2k:
        plan = [
            ("train",    500,  100000, True),
            ("val",      100,  200000, False),
            ("ood_ycb",  100,  300000, False),
            ("ood_mesh",  60,  400000, False),
            ("b1",        60,  500000, False),
            ("b2",        60,  600000, False),
        ]
    else:
        # Full 48k train + 4k seen val + 10k OOD + 1k B1 pairs + 1k B2 pairs!
        plan = [
            ("train",   12000, 1000000, True),
            ("val",      1000, 2000000, False),
            ("ood_ycb",  1500, 3000000, False),
            ("ood_mesh", 1000, 4000000, False),
            ("b1",       1000, 5000000, False),
            ("b2",       1000, 6000000, False),
        ]

    t_all = time.perf_counter()
    summary = {}
    sample_dir = out_dir / "audit_samples"
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_worker, initargs=(str(args.work_dir), len(dino_models)),
    ) as ex:
        for stag, n_sc, sbase, gdr in plan:
            print(f"\n=== Collecting {stag} ({n_sc} scenes, dr={gdr}) ===", flush=True)
            st = collect_split(
                stag, n_sc, sbase, gdr, out_dir / f"{stag}.pt", ex,
                dino_models, r50_models, save_sample_dir=(sample_dir if stag in ("train", "ood_ycb", "b1", "b2") else None),
            )
            summary[stag] = st
            print(json.dumps(st), flush=True)

    print("\n=== Codex Replay & Split-Disjointness Audit ===", flush=True)
    replay = verify_deterministic_replay(args.work_dir, out_dir / "train.pt")
    d_tr = torch.load(out_dir / "train.pt", map_location="cpu", weights_only=False)
    d_ycb = torch.load(out_dir / "ood_ycb.pt", map_location="cpu", weights_only=False)
    d_om = torch.load(out_dir / "ood_mesh.pt", map_location="cpu", weights_only=False)
    tr_assets = set(d_tr["asset_id"].tolist())
    ood_assets = set(d_ycb["asset_id"].tolist()) | set(d_om["asset_id"].tolist())
    overlap = sorted(tr_assets & ood_assets)
    audit = {
        **replay,
        "seen_unique_assets": len(tr_assets),
        "ood_unique_assets": len(ood_assets),
        "asset_overlap": overlap,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
        "dino_feature_finite": bool(np.isfinite(d_tr["dino_native"].astype(np.float32)).all()),
        "r50_feature_finite": bool(np.isfinite(d_tr["r50_native"].astype(np.float32)).all()),
        "dino_native_vs_corr_l2": round(float(np.linalg.norm(d_tr["dino_native"].astype(np.float32) - d_tr["dino_corr"].astype(np.float32), axis=1).mean()), 4),
    }
    print(json.dumps(audit, indent=2), flush=True)
    assert len(overlap) == 0, f"CRITICAL: Asset overlap between seen and OOD: {overlap}"
    assert audit["replay_max_pc_diff"] == 0.0 and audit["replay_max_tau_diff"] == 0.0, f"Replay mismatch: {replay}"
    assert summary["b1"]["b1_max_depth_diff"] == 0.0, f"B1 depth invariance broken!"
    assert summary["b2"]["b2_max_rgb_diff_u8"] <= 1 and summary["b2"]["b2_max_depth_diff"] == 0.0, f"B2 RGB/depth invariance broken!"

    (out_dir / "collection_manifest.json").write_text(json.dumps({"splits": summary, "audit": audit}, indent=2), encoding="utf-8")
    print(f"\nALL GATES PASSED! Saved manifest -> {out_dir / 'collection_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
