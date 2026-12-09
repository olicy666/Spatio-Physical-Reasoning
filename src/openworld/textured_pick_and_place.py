"""Real Textured MuJoCo Open-World Environment & Zero-Teleport Continuous Home-to-Tray Pick-and-Place.

Upgrades BiContact-10x evaluation per Option A + Codex review:
  1. Loads real UV-mapped `visual.obj` + PNG textures (`visual_manifest.json`) on top of exact
     multi-part convex collision meshes (group 3 hidden, group 0 textured visual, explicit inertial).
  2. Supports BOTH unaltered native YCB/GSO/LIBERO PNG textures AND artifact-free triplanar
     seamless material swaps (`material_bank/*.png`) with bit-for-bit identical depth & contact physics.
  3. Executes FULL continuous single-`MjData` Home-to-Tray Pick-and-Place (ZERO hover teleports,
     ZERO mid-episode state resets):
       PANDA_HOME_Q -> hover -> [optional 6.2N micro-lift probe -> gentle set-down -> re-hover]
       -> grasp -> high lift -> 26-30 cm lateral transport -> soft place on Target Tray -> release
       -> retract -> 0.50 s gravity stability verification!
  4. Decomposes every outcome by physical stage (`probe_fail`, `grasp_slip`, `crush`, `clutter_hit`,
     `transport_drop`, `place_tip_or_miss`).
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    PHI5_MAX,
    PHI5_MIN,
    FrankaDomainShift,
    FrankaOSCController,
    _load_menagerie_panda_fragments,
    _rot_topdown,
    quat_tilt_deg,
)
from src.openworld.clutter_franka_env import (
    TAU16_SCALE,
    OpenWorldCatalog,
    OpenWorldSceneSpec,
    _body_geoms_xml,
    compute_geometric_clearances,
    encode_action14,
)

# Physical Target Placement Tray on the +y side of the cluttered tabletop (~26-32 cm from target zone)
TRAY_XY = (0.10, 0.25)
TRAY_HALF = 0.088
TRAY_TOP_Z = 0.010


class VisualTextureCatalog:
    """Loads `visual_manifest.json` mapping scanned asset IDs to aligned UV visual meshes & material bank."""

    def __init__(self, compiled_dir: Path):
        self.compiled_dir = Path(compiled_dir)
        vpath = self.compiled_dir / "visual_manifest.json"
        if not vpath.exists():
            raise FileNotFoundError(f"Missing visual_manifest.json at {vpath}. Run build_textured_visual_assets.py first.")
        data = json.loads(vpath.read_text(encoding="utf-8"))
        self.assets: Dict[str, Dict[str, Any]] = data["assets"]
        self.material_bank: Dict[str, Dict[str, Any]] = data["material_bank"]
        self.dark_seen = [k for k, v in self.material_bank.items() if v["group"] == "dark" and v["mat_split"] == "seen"]
        self.light_seen = [k for k, v in self.material_bank.items() if v["group"] == "light" and v["mat_split"] == "seen"]
        self.dark_ood = [k for k, v in self.material_bank.items() if v["group"] == "dark" and v["mat_split"] == "ood"]
        self.light_ood = [k for k, v in self.material_bank.items() if v["group"] == "light" and v["mat_split"] == "ood"]
        self.dark_all = self.dark_seen + self.dark_ood
        self.light_all = self.light_seen + self.light_ood

    def material_png(self, mat_name: str) -> Path:
        return (self.compiled_dir / self.material_bank[mat_name]["path"]).resolve()

    def asset_visual(self, asset_id: str, material_name: Optional[str] = None) -> Optional[Tuple[Path, Path]]:
        rec = self.assets.get(asset_id)
        if rec is None:
            return None
        if material_name is not None:
            return (self.compiled_dir / rec["visual_mat_obj"]).resolve(), self.material_png(material_name)
        return (self.compiled_dir / rec["visual_obj"]).resolve(), (self.compiled_dir / rec["texture_png"]).resolve()


def _textured_body_xml(
    prefix: str,
    rec: Dict[str, Any],
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    friction_str: str,
    rgba_str: str,
    proc_prims: Optional[List[Tuple[str, List[float], List[float], List[float]]]],
    material_override: Optional[str] = None,
) -> Tuple[str, str]:
    """Emit collision geoms (group 3 hidden) + aligned UV textured visual mesh (group 0, contype=0) for scanned assets."""
    vis_pair = vis_catalog.asset_visual(rec["asset_id"], material_name=material_override) if rec["source"] in ("ycb", "gso", "libero") else None
    if vis_pair is None:
        return _body_geoms_xml(prefix, rec, catalog, friction_str, rgba_str, proc_prims)

    vis_obj, tex_png = vis_pair
    parts = catalog.part_abs_paths(rec)
    asset_lines: List[str] = [
        f'    <mesh name="{prefix}_vis_m" file="{vis_obj}"/>',
        f'    <texture name="{prefix}_tex" type="2d" file="{tex_png}"/>',
        f'    <material name="{prefix}_mat" texture="{prefix}_tex" specular="0.14" shininess="0.22" reflectance="0.02"/>',
    ]
    geom_lines: List[str] = [
        f'      <geom name="{prefix}_vis_g" type="mesh" mesh="{prefix}_vis_m" material="{prefix}_mat" group="0" contype="0" conaffinity="0"/>'
    ]
    for i, pp in enumerate(parts):
        mname = f"{prefix}_col_m{i}"
        asset_lines.append(f'    <mesh name="{mname}" file="{pp}"/>')
        geom_lines.append(
            f'      <geom name="{prefix}_g{i}" type="mesh" mesh="{mname}" group="3" '
            f'friction="{friction_str}" priority="1" condim="4" rgba="0.5 0.5 0.5 0"/>'
        )
    return "\n".join(asset_lines), "\n".join(geom_lines)


def build_textured_openworld_xml(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    shift: Optional[FrankaDomainShift] = None,
    target_material: Optional[str] = None,
    clutter_materials: Optional[List[Optional[str]]] = None,
    include_tray: bool = True,
    cast_shadows: bool = True,
) -> str:
    """Build complete textured cluttered 7-DoF Franka MuJoCo XML with optional Target Placement Tray."""
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)
    if shift is not None and abs(shift.pad_friction_scale - 1.0) > 1e-4:
        pad_mu = 1.28 * shift.pad_friction_scale
        def_inner = def_inner.replace('friction="1.28 0.025 0.004"', f'friction="{pad_mu:.3f} 0.025 0.004"')

    f_scale = shift.friction_scale if shift is not None else 1.0
    extra_assets: List[str] = []
    extra_bodies: List[str] = []

    mu = float(np.clip(scene.friction * f_scale, 0.12, 0.95))
    fr = f"{mu:.4f} 0.005 0.0005"
    r, g, b = scene.target_rgba
    rgba = f"{r:.3f} {g:.3f} {b:.3f} 1"
    t_ast, t_geoms = _textured_body_xml(
        "obj", scene.target_rec, catalog, vis_catalog, fr, rgba, scene.proc_prims, material_override=target_material
    )
    if t_ast:
        extra_assets.append(t_ast)

    dx, dy, dz = [max(0.02, float(x)) for x in scene.extents_xyz]
    m = scene.mass
    ix = max(2e-5, m * (dy * dy + dz * dz) / 12.0)
    iy = max(2e-5, m * (dx * dx + dz * dz) / 12.0)
    iz = max(2e-5, m * (dx * dx + dy * dy) / 12.0)
    cx = scene.com_x_rel * (0.45 * dx)
    cz = float(np.clip((0.50 + 0.42 * scene.com_z_rel) * dz, 0.010, dz - 0.010))
    tx, ty = scene.target_xy
    q_w = math.cos(0.5 * scene.target_yaw)
    q_z = math.sin(0.5 * scene.target_yaw)
    extra_bodies.append(f"""
        <body name="target_obj" pos="{tx:.4f} {ty:.4f} 0.0010" quat="{q_w:.5f} 0 0 {q_z:.5f}">
          <freejoint name="target_jnt"/>
          <inertial pos="{cx:.4f} 0 {cz:.4f}" mass="{m:.4f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
{t_geoms}
        </body>""")

    for ci, clut in enumerate(scene.clutters):
        # Keep clutter clear of Target Placement Tray if include_tray
        px, py = float(clut.pos_xy[0]), float(clut.pos_xy[1])
        if include_tray and abs(px - TRAY_XY[0]) < (TRAY_HALF + 0.065) and abs(py - TRAY_XY[1]) < (TRAY_HALF + 0.065):
            continue
        cmu = float(np.clip(clut.friction * f_scale, 0.15, 0.90))
        cfr = f"{cmu:.4f} 0.005 0.0005"
        cr, cg, cb = clut.rgba
        crgba = f"{cr:.3f} {cg:.3f} {cb:.3f} 1"
        cmat = clutter_materials[ci] if (clutter_materials is not None and ci < len(clutter_materials)) else None
        c_ast, c_geoms = _textured_body_xml(
            f"clut{ci}", clut.asset_rec, catalog, vis_catalog, cfr, crgba, clut.proc_prims, material_override=cmat
        )
        if c_ast:
            extra_assets.append(c_ast)
        cext = [max(0.02, float(x)) for x in clut.asset_rec["extents_xyz"]]
        cm = clut.mass
        cix = max(2e-5, cm * (cext[1] ** 2 + cext[2] ** 2) / 12.0)
        ciy = max(2e-5, cm * (cext[0] ** 2 + cext[2] ** 2) / 12.0)
        ciz = max(2e-5, cm * (cext[0] ** 2 + cext[1] ** 2) / 12.0)
        qw = math.cos(0.5 * clut.yaw)
        qz = math.sin(0.5 * clut.yaw)
        extra_bodies.append(f"""
        <body name="clutter_{ci}" pos="{px:.4f} {py:.4f} 0.0012" quat="{qw:.5f} 0 0 {qz:.5f}">
          <freejoint name="clutter_jnt_{ci}"/>
          <inertial pos="0 0 {0.48*cext[2]:.4f}" mass="{cm:.4f}" diaginertia="{cix:.6f} {ciy:.6f} {ciz:.6f}"/>
{c_geoms}
        </body>""")

    tray_xml = ""
    if include_tray:
        tx_t, ty_t = TRAY_XY
        th = TRAY_HALF
        rim = 0.008
        rh = 0.011
        tray_xml = f"""
        <body name="target_tray" pos="{tx_t:.4f} {ty_t:.4f} 0.000">
          <geom name="tray_pad" type="box" pos="0 0 {TRAY_TOP_Z*0.5:.4f}" size="{th:.4f} {th:.4f} {TRAY_TOP_Z*0.5:.4f}"
                rgba="0.12 0.36 0.66 1.0" friction="0.65 0.01 0.001" condim="4"/>
          <geom name="tray_inner" type="box" pos="0 0 {TRAY_TOP_Z + 0.0005:.4f}" size="{th-0.014:.4f} {th-0.014:.4f} 0.0005"
                rgba="0.86 0.91 0.97 1.0" contype="0" conaffinity="0"/>
          <geom name="tray_rim_xp" type="box" pos="{th+rim*0.5:.4f} 0 {rh:.4f}" size="{rim*0.5:.4f} {th+rim:.4f} {rh:.4f}" rgba="0.58 0.42 0.27 1" friction="0.45 0.005 0.0005"/>
          <geom name="tray_rim_xm" type="box" pos="{-(th+rim*0.5):.4f} 0 {rh:.4f}" size="{rim*0.5:.4f} {th+rim:.4f} {rh:.4f}" rgba="0.58 0.42 0.27 1" friction="0.45 0.005 0.0005"/>
          <geom name="tray_rim_yp" type="box" pos="0 {th+rim*0.5:.4f} {rh:.4f}" size="{th:.4f} {rim*0.5:.4f} {rh:.4f}" rgba="0.58 0.42 0.27 1" friction="0.45 0.005 0.0005"/>
          <geom name="tray_rim_ym" type="box" pos="0 {-(th+rim*0.5):.4f} {rh:.4f}" size="{th:.4f} {rim*0.5:.4f} {rh:.4f}" rgba="0.58 0.42 0.27 1" friction="0.45 0.005 0.0005"/>
        </body>"""

    cs_str = "true" if cast_shadows else "false"
    # Camera angled directly at target zone + clutter for crisp 224x224 RGB-D policy input
    cam_rgb_pos = f"{tx + 0.02:.3f} {ty - 0.48:.3f} {max(0.32, dz + 0.24):.3f}"
    xml = f"""
<mujoco model="bicontact_textured_pnp">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.28 0.28 0.30" ambient="0.34 0.34 0.36" specular="0.06 0.06 0.06"/>
  </visual>
  <default>
    {def_inner}
  </default>
  <asset>
    {ast_inner}
{chr(10).join(extra_assets)}
    <texture type="skybox" builtin="gradient" rgb1="0.98 0.99 1.00" rgb2="0.93 0.95 0.97" width="128" height="128"/>
    <texture name="tex_table" type="2d" builtin="flat" rgb1="0.80 0.77 0.72" rgb2="0.77 0.74 0.69" width="64" height="64"/>
    <material name="mat_table" texture="tex_table" reflectance="0.0" specular="0.01" shininess="0.03"/>
  </asset>
  <worldbody>
    <light pos="-0.30 -0.95 1.55" dir="0.22 0.45 -1.0" diffuse="0.54 0.54 0.54" specular="0.06 0.06 0.06" castshadow="{cs_str}"/>
    <light pos="0.85 0.50 1.25" dir="-0.55 -0.25 -0.9" diffuse="0.24 0.25 0.27" castshadow="false"/>
    <camera name="cam_depth" pos="0.02 -0.52 0.36" xyaxes="1 0 0 0 0.56 0.83" fovy="48"/>
    <camera name="cam_rgb" pos="{cam_rgb_pos}" xyaxes="1 0 0 0 0.52 0.85" fovy="44"/>
    <camera name="cam_hero" pos="1.12 -0.70 0.78" xyaxes="0.551 0.834 0 -0.316 0.209 0.925" fovy="46"/>
    <geom name="table" type="box" pos="-0.06 0.04 -0.020" size="0.66 0.48 0.020"
          material="mat_table" friction="0.05 0.002 0.0002" priority="0" condim="4"
          solref="0.006 1" solimp="0.93 0.97 0.001"/>
    {wb_panda}
{tray_xml}
{chr(10).join(extra_bodies)}
  </worldbody>
  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>
  </equality>
  <actuator>
    <motor name="tau1" joint="joint1" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="grip_force" tendon="split" ctrllimited="true" ctrlrange="-70 40"/>
  </actuator>
  <contact>
    <exclude body1="link0" body2="link1"/>
  </contact>
</mujoco>"""
    return xml


def observe_textured_scene_rgbd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rng: np.random.Generator,
    rgb_hw: Tuple[int, int] = (224, 224),
    depth_hw: Tuple[int, int] = (240, 320),
    n_target: int = 512,
    n_clutter: int = 192,
    depth_noise_std: float = 0.0022,
    need_rgb: bool = True,
) -> Dict[str, Any]:
    """Render synchronized 224x224 textured RGB + 320x240 EGL metric depth point cloud from ONE live `MjData`.

    Uses visual group 0 for RGB and renders depth+segmentation from group 0 (visual silhouette),
    so swapping `<texture>` PNGs changes RGB while keeping depth & point clouds BIT-FOR-BIT identical!
    """
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]  # hide collision group 3, show textured visual group 0

    # 1. 224x224 textured pre-action RGB (optional when verified bit-for-bit identical pre-encoded features are passed)
    if need_rgb:
        r_rgb = mujoco.Renderer(model, height=rgb_hw[0], width=rgb_hw[1])
        cam_rgb_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb")
        r_rgb.update_scene(data, camera=cam_rgb_id, scene_option=opt)
        rgb224 = r_rgb.render().copy()
        r_rgb.close()
    else:
        rgb224 = np.zeros((rgb_hw[0], rgb_hw[1], 3), dtype=np.uint8)

    # 2. 320x240 EGL depth + segmentation -> exact metric target & clutter point clouds
    H_img, W_img = depth_hw
    r_d = mujoco.Renderer(model, height=H_img, width=W_img)
    cam_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    r_d.enable_depth_rendering()
    r_d.update_scene(data, camera=cam_d, scene_option=opt)
    depth = r_d.render().copy()
    r_d.disable_depth_rendering()

    r_d.enable_segmentation_rendering()
    r_d.update_scene(data, camera=cam_d, scene_option=opt)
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

    if len(txs) < 24:
        return {"ok": False, "rgb224": rgb224, "target_pc": np.zeros((n_target, 3), np.float32), "clutter_pc": np.zeros((n_clutter, 3), np.float32), "clutter_mask": np.zeros((n_clutter,), np.float32)}

    t_w = _backproj(tys, txs)
    obs_cx, obs_cy = float(np.mean(t_w[:, 0])), float(np.mean(t_w[:, 1]))
    t_idx = rng.choice(len(t_w), size=n_target, replace=(len(t_w) < n_target))
    tpc = t_w[t_idx].astype(np.float32)
    tpc[:, 0] -= obs_cx
    tpc[:, 1] -= obs_cy
    tpc[:, 2] = np.clip(tpc[:, 2], 0.0, 0.36)
    if depth_noise_std > 0:
        tpc += rng.normal(0.0, depth_noise_std, size=tpc.shape).astype(np.float32)
        tpc[:, 2] = np.clip(tpc[:, 2], 0.0, 0.36)

    cpc = np.zeros((n_clutter, 3), dtype=np.float32)
    cm = np.zeros((n_clutter,), dtype=np.float32)
    if c_gids:
        cys, cxs = np.where(is_geom & np.isin(seg_id, list(c_gids)))
        if len(cxs) >= 8:
            c_w = _backproj(cys, cxs)
            dists = np.hypot(c_w[:, 0] - obs_cx, c_w[:, 1] - obs_cy)
            c_w = c_w[dists <= 0.36]
            if len(c_w) >= 8:
                k_take = min(n_clutter, len(c_w))
                c_sel = c_w[rng.choice(len(c_w), size=k_take, replace=False)].astype(np.float32)
                c_sel[:, 0] -= obs_cx
                c_sel[:, 1] -= obs_cy
                c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                if depth_noise_std > 0:
                    c_sel += rng.normal(0.0, depth_noise_std, size=c_sel.shape).astype(np.float32)
                    c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                cpc[:k_take] = c_sel
                cm[:k_take] = 1.0

    return {
        "ok": True,
        "rgb224": rgb224,
        "depth_raw": depth,
        "target_pc": tpc,
        "clutter_pc": cpc,
        "clutter_mask": cm,
        "obs_xy": np.array([obs_cx, obs_cy], dtype=np.float32),
        "vis_ratio": float(len(txs)) / float(H_img * W_img),
    }


def _joint_pd_move(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctrl: FrankaOSCController,
    q_goal: np.ndarray,
    steps: int,
    finger_q: float = 0.039,
    grip_force_each_n: Optional[float] = None,
    track_cb: Optional[Callable[[], None]] = None,
    max_joint_rad_per_step: float = 0.0045,
) -> None:
    """Smooth 500 Hz cosine joint-space PD transit with adaptive speed + arrival settle (ZERO teleportation!)."""
    q0 = data.qpos[:7].copy()
    max_dq = float(np.max(np.abs(q_goal - q0)))
    ramp_steps = max(int(steps), int(math.ceil(max_dq / max(max_joint_rad_per_step, 1e-4))))
    kp_j = np.array([540.0, 540.0, 520.0, 520.0, 280.0, 240.0, 150.0], dtype=np.float64)
    kd_j = np.array([54.0, 54.0, 52.0, 52.0, 28.0, 24.0, 16.0], dtype=np.float64)
    total_steps = ramp_steps + 90
    for st in range(total_steps):
        u = min(1.0, (st + 1) / float(max(ramp_steps, 1)))
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        q_des = (1.0 - s) * q0 + s * q_goal
        tau = kp_j * (q_des - data.qpos[:7]) - kd_j * data.qvel[:7] + data.qfrc_bias[:7] - data.qfrc_passive[:7]
        data.ctrl[:7] = np.clip(tau, -ctrl._tau_limits, ctrl._tau_limits)
        if grip_force_each_n is not None:
            data.ctrl[7] = float(np.clip(-2.0 * grip_force_each_n, -70.0, 40.0))
        else:
            qf = 0.5 * (float(data.qpos[7]) + float(data.qpos[8]))
            dqf = 0.5 * (float(data.qvel[7]) + float(data.qvel[8]))
            data.ctrl[7] = float(np.clip(520.0 * (finger_q - qf) - 26.0 * dqf, -40.0, 40.0))
        mujoco.mj_step(model, data)
        if track_cb is not None and (st % 10 == 0):
            track_cb()
        if st >= ramp_steps + 12:
            if float(np.max(np.abs(q_goal - data.qpos[:7]))) < 0.010 and float(np.max(np.abs(data.qvel[:7]))) < 0.12:
                break


def settle_home_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tau_limits: Optional[np.ndarray] = None,
    steps: int = 25,
) -> None:
    """Canonical 25-step neutral PANDA_HOME_Q settle shared by pre-render RGB, live eval, and video."""
    tlim = tau_limits if tau_limits is not None else np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_home = np.array([540.0, 540.0, 520.0, 520.0, 280.0, 240.0, 150.0], dtype=np.float64)
    kd_home = np.array([54.0, 54.0, 52.0, 52.0, 28.0, 24.0, 16.0], dtype=np.float64)
    for _ in range(steps):
        data.ctrl[:7] = np.clip(
            kp_home * (PANDA_HOME_Q - data.qpos[:7]) - kd_home * data.qvel[:7] + data.qfrc_bias[:7] - data.qfrc_passive[:7],
            -tlim, tlim,
        )
        qf = 0.5 * (float(data.qpos[7]) + float(data.qpos[8]))
        dqf = 0.5 * (float(data.qvel[7]) + float(data.qvel[8]))
        data.ctrl[7] = float(np.clip(520.0 * (0.039 - qf) - 26.0 * dqf, -40.0, 40.0))
        mujoco.mj_step(model, data)


def run_continuous_home_to_tray(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    decision_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    after_probe_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]]] = None,
    rng: Optional[np.random.Generator] = None,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    shift: Optional[FrankaDomainShift] = None,
    target_material: Optional[str] = None,
    clutter_materials: Optional[List[Optional[str]]] = None,
    phase_cb: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    frame_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData, str, Dict[str, Any]], None]] = None,
    frame_stride: int = 16,
    cast_shadows: bool = True,
    need_rgb: bool = True,
) -> Dict[str, Any]:
    """Execute ONE unbroken single-`MjData` 500 Hz Home-to-Tray Pick-and-Place episode!

    ZERO hover teleportation, ZERO mid-episode resets.
    `decision_fn(obs)` returns `{"do_probe": bool, "effort": float, "meta": ...}`.
    If `do_probe=True`, `after_probe_fn(tau16_norm, p_a14, p_a10)` returns `{"effort": float, "meta": ...}`.
    """
    rng = rng or np.random.default_rng(0)
    xml = build_textured_openworld_xml(
        scene, catalog, vis_catalog, panda_dir=panda_dir, shift=shift,
        target_material=target_material, clutter_materials=clutter_materials,
        include_tray=True, cast_shadows=cast_shadows,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data, gain_scale=(shift.gain_scale if shift else 1.0))

    # Start strictly at neutral PANDA_HOME_Q & run canonical 25-step settle (ZERO teleport to hover!)
    settle_home_pose(model, data, tau_limits=ctrl._tau_limits, steps=25)

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
    obj_q = int(model.jnt_qposadr[obj_jnt])
    obj_v = int(model.jnt_dofadr[obj_jnt])
    ctrl.obj_bid = obj_bid
    ctrl.obj_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == obj_bid}

    # Record initial clutter poses for disturbance checking
    clut_init: List[Tuple[int, int, np.ndarray, float]] = []
    for ci in range(10):
        cb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{ci}")
        cj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"clutter_jnt_{ci}")
        if cb >= 0 and cj >= 0:
            cq = int(model.jnt_qposadr[cj])
            clut_init.append((cb, cq, data.xpos[cb].copy(), quat_tilt_deg(data.qpos[cq + 3 : cq + 7])))

    max_clut_disp = 0.0
    max_clut_tilt = 0.0
    cur_phase = ["Init"]
    cur_info: Dict[str, Any] = {}
    sim_step_ctr = [0]

    def _on_substep(track_clut: bool = False) -> None:
        sim_step_ctr[0] += 1
        if track_clut:
            _track_clutter()
        if frame_cb is not None and (sim_step_ctr[0] % frame_stride == 0):
            frame_cb(model, data, cur_phase[0], cur_info)

    def _set_phase(name: str, info: Dict[str, Any]) -> None:
        cur_phase[0] = name
        cur_info.clear()
        cur_info.update(info)
        if phase_cb is not None:
            phase_cb(name, info)

    def _track_clutter() -> None:
        nonlocal max_clut_disp, max_clut_tilt
        for cb, cq, p0, t0 in clut_init:
            dxy = float(np.linalg.norm(data.xpos[cb, :2] - p0[:2]))
            dt = abs(quat_tilt_deg(data.qpos[cq + 3 : cq + 7]) - t0)
            if dxy > max_clut_disp:
                max_clut_disp = dxy
            if dt > max_clut_tilt:
                max_clut_tilt = dt

    # 1. Pre-action synchronized RGB-D observation
    obs = observe_textured_scene_rgbd(model, data, rng=rng, need_rgb=need_rgb)
    if not obs["ok"]:
        return {"success": False, "stage_fail": "obs_invalid", "probed": False, "effort": 0.0}

    dec = decision_fn(obs)
    do_probe = bool(dec.get("do_probe", False))
    chosen_eff = float(dec.get("effort", 0.50))

    # Grasp kinematics derived from object pose + local antipodal grasp
    H = max(0.032, float(scene.extents_xyz[2]))
    ox0, oy0, oz0 = float(data.xpos[obj_bid, 0]), float(data.xpos[obj_bid, 1]), float(data.xpos[obj_bid, 2])
    t_rot0 = data.xmat[obj_bid].reshape(3, 3).copy()
    tilt0 = quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7])
    g_loc = np.array(scene.grasp_local_xyz, dtype=np.float64)
    # Respect asset's computed antipodal grasp z while ensuring fingertips clear table (>= 0.018) & palm clears top
    p_grasp = (t_rot0 @ g_loc) + np.array([ox0, oy0, oz0], dtype=np.float64)
    p_grasp[2] = float(np.clip(p_grasp[2], max(0.018, H - 0.036), max(0.024, H - 0.010)))
    gyaw_w = (scene.target_yaw + scene.grasp_yaw) % math.pi
    if gyaw_w > 0.5 * math.pi:
        gyaw_w -= math.pi
    R_gr = _rot_topdown(yaw=gyaw_w)
    q_open = float(np.clip(0.5 * scene.grasp_width + 0.015, 0.026, 0.0398))

    z_high = max(H + 0.14, 0.28)
    p_hover = np.array([p_grasp[0], p_grasp[1], z_high], dtype=np.float64)
    p_pre = np.array([p_grasp[0], p_grasp[1], max(H + 0.045, p_grasp[2] + 0.045)], dtype=np.float64)
    q_hov = ctrl.solve_ik(p_hover, R_gr, PANDA_HOME_Q, iters=110)
    q_pre = ctrl.solve_ik(p_pre, R_gr, q_hov, iters=90)
    q_gr = ctrl.solve_ik(p_grasp, R_gr, q_pre, iters=90)

    # Check IK feasibility (Codex rule: count infeasible plans in denominator!)
    if float(np.linalg.norm(q_gr - q_pre)) > 1.8:
        return {"success": False, "stage_fail": "reach_ik_fail", "probed": False, "effort": chosen_eff}

    force_bias = shift.force_bias_n if shift else float(rng.uniform(-0.12, 0.12))
    force_noise = shift.force_noise_n if shift else 0.22
    crush_lim = scene.crush_limit * (shift.crush_scale if shift else 1.0)
    fcon_all: List[float] = []
    probe_fcon: List[float] = []
    max_tilt_exec = 0.0

    def _pd_track() -> None:
        _track_clutter()
        if frame_cb is not None:
            frame_cb(model, data, cur_phase[0], cur_info)

    # 2. Genuine Home -> High Hover Transit
    _set_phase("Reach Above Target", {"effort": chosen_eff})
    _joint_pd_move(model, data, ctrl, q_hov, steps=120, finger_q=q_open, track_cb=_pd_track)

    # 3. Optional Gentle 6.2 N Micro-Lift Probe + Physical Place-Back (Same MjData!)
    probed = False
    probe_meta: Dict[str, Any] = {}
    if do_probe:
        probed = True
        _set_phase("6.2N Micro-Lift Probe", {"effort": 0.25})
        _joint_pd_move(model, data, ctrl, q_pre, steps=60, finger_q=q_open, track_cb=_pd_track)
        _joint_pd_move(model, data, ctrl, q_gr, steps=70, finger_q=q_open, track_cb=_pd_track)

        kp_h = np.array([380.0, 380.0, 520.0])
        kd_h = np.array([48.0, 48.0, 68.0])
        for st_c in range(65):
            gf = 6.2 * min(1.0, (st_c + 1) / 35.0)
            _, fc = ctrl.step_osc(p_grasp, R_gr, kp_h, kd_h, grip_mode="force", grip_force_each_n=gf)
            if st_c >= 40:
                probe_fcon.append(fc)
            _on_substep(track_clut=(st_c % 10 == 0))

        kp_p = np.array([380.0, 380.0, 780.0])
        kd_p = np.array([48.0, 48.0, 88.0])
        fl_p = np.array([22.0, 22.0, 26.0])
        dz_s, fz_s, lg_s = [], [], []
        probe_max_tilt = 0.0
        n_pr, n_ph = 160, 95
        for st in range(n_pr + n_ph):
            if st == n_pr:
                _set_phase("6.2N Micro-Lift Hold", {"effort": 0.25})
            frac = min(1.0, st / float(n_pr))
            p_des = p_grasp + np.array([0.0, 0.0, frac * 0.046])
            f_ee, fc = ctrl.step_osc(p_des, R_gr, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
            probe_fcon.append(fc)
            probe_max_tilt = max(probe_max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
            if st % 10 == 0:
                _track_clutter()
                p_tcp, _ = ctrl.tcp_pose()
                dz_s.append(float(data.xpos[obj_bid, 2] - oz0))
                fz_s.append(float(f_ee[2] + 5.80))
                lg_s.append(float(p_des[2] - p_tcp[2]))
            _on_substep(track_clut=False)

        # Physically place back gently onto tabletop & open fingers (zero reset!)
        for st in range(100):
            frac = 1.0 - min(1.0, (st + 1) / 85.0)
            p_des = p_grasp + np.array([0.0, 0.0, frac * 0.046])
            ctrl.step_osc(p_des, R_gr, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
            _on_substep(track_clut=(st % 10 == 0))
        for st in range(30):
            ctrl.step_osc(p_grasp, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            _on_substep(track_clut=False)
        _joint_pd_move(model, data, ctrl, q_pre, steps=60, finger_q=q_open, track_cb=_pd_track)

        # Build schema-aligned tau16_norm identical to BiContact-210k training!
        dz_m = float(dz_s[len(dz_s) // 2])
        dz_f = float(np.mean(dz_s[-5:]))
        fz_m = float(np.mean(fz_s[len(fz_s) // 3 : max(2 * len(fz_s) // 3, 2)]))
        fz_ss = float(np.mean(fz_s[-5:]))
        cmd_lag = float(np.mean(lg_s[-5:]))
        prog_p = float(np.clip(dz_f / 0.022, 0.0, 1.5))
        tau_raw = np.array([
            0.0, 0.0, 0.0,
            dz_m + rng.normal(0, 0.0015), dz_f + rng.normal(0, 0.0015),
            0.0, 0.0, 0.0, 0.0,
            fz_m + force_bias + rng.normal(0, force_noise),
            fz_ss + force_bias + rng.normal(0, force_noise),
            0.0, 0.0,
            max(0.0, probe_max_tilt + rng.normal(0, 0.8)),
            cmd_lag + rng.normal(0, 0.0007),
            prog_p,
        ], dtype=np.float32)
        tau16_norm = (tau_raw / TAU16_SCALE).astype(np.float32)
        ca, cmin = compute_geometric_clearances(obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"], gyaw_w)
        p_a14 = encode_action14("micro_lift", 0.60, 0.25, 0.35, gyaw_w, scene.grasp_width, ca, cmin, False)
        p_a10 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.60, 0.25, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32)

        if after_probe_fn is not None:
            upd = after_probe_fn(tau16_norm, p_a14, p_a10)
            chosen_eff = float(upd.get("effort", chosen_eff))
            probe_meta = upd.get("meta", {})

        # Re-read target pose after genuine physical set-down!
        ox1, oy1, oz1 = float(data.xpos[obj_bid, 0]), float(data.xpos[obj_bid, 1]), float(data.xpos[obj_bid, 2])
        t_rot1 = data.xmat[obj_bid].reshape(3, 3).copy()
        p_grasp = (t_rot1 @ g_loc) + np.array([ox1, oy1, oz1], dtype=np.float64)
        p_grasp[2] = float(np.clip(p_grasp[2], max(0.018, H - 0.036), max(0.024, H - 0.010)))
        q_gr = ctrl.solve_ik(p_grasp, R_gr, q_pre, iters=70)
    else:
        _joint_pd_move(model, data, ctrl, q_pre, steps=60, finger_q=q_open, track_cb=_pd_track)

    # 4. Grasp & High Lift (clears surrounding clutter!)
    _set_phase(f"Grasp & Lift (e={chosen_eff:.2f})", {"effort": chosen_eff, **probe_meta})
    _joint_pd_move(model, data, ctrl, q_gr, steps=70, finger_q=q_open, track_cb=_pd_track)

    grip_f_each = 3.2 + chosen_eff * 16.5
    # Account for Panda arm passive joint damping during 16-20 cm high lift while preserving heavy-load slip vs fragile-crush trade-off
    fmax_z = 6.5 + chosen_eff * 22.0
    kp_h = np.array([380.0, 380.0, 520.0])
    kd_h = np.array([48.0, 48.0, 68.0])
    for st_c in range(65):
        gf = grip_f_each * min(1.0, (st_c + 1) / 35.0)
        _, fc = ctrl.step_osc(p_grasp, R_gr, kp_h, kd_h, grip_mode="force", grip_force_each_n=gf)
        if st_c >= 40:
            fcon_all.append(fc)
        _on_substep(track_clut=(st_c % 10 == 0))

    kp_l = np.array([380.0, 380.0, 860.0])
    kd_l = np.array([48.0, 48.0, 86.0])
    fl_l = np.array([26.0, 26.0, fmax_z])
    lift_z = max(0.145, min(0.195, 0.29 - p_grasp[2]))
    p_lifted = p_grasp + np.array([0.0, 0.0, lift_z], dtype=np.float64)

    for st in range(310):
        u = min(1.0, (st + 1) / 255.0)
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        p_des = (1.0 - s) * p_grasp + s * p_lifted
        _, fc = ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)
        fcon_all.append(fc)
        max_tilt_exec = max(max_tilt_exec, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
        _on_substep(track_clut=(st % 10 == 0))

    dz_after_lift = float(data.xpos[obj_bid, 2] - oz0)
    grasp_slipped = (dz_after_lift < 0.045)

    # 5. Smooth Lateral Transport (~26-30 cm, low lateral accel <= 0.37g!) to Target Placement Tray
    p_tray_above = np.array([TRAY_XY[0], TRAY_XY[1], max(p_lifted[2], H + 0.14)], dtype=np.float64)
    p_tray_place = np.array([TRAY_XY[0], TRAY_XY[1], TRAY_TOP_Z + (p_grasp[2] - oz0) + 0.006], dtype=np.float64)

    if not grasp_slipped:
        _set_phase("Transport to Tray", {"effort": chosen_eff, **probe_meta})
        for st in range(340):
            if st == 170:
                _set_phase("Transport Midpoint", {"effort": chosen_eff, **probe_meta})
            u = min(1.0, (st + 1) / 305.0)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = (1.0 - s) * p_lifted + s * p_tray_above
            _, fc = ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)
            fcon_all.append(fc)
            _on_substep(track_clut=(st % 10 == 0))

        # 6. Soft Descent onto Target Placement Tray, Open Fingers & Clean Upward Retract
        _set_phase("Place & Release", {"effort": chosen_eff, **probe_meta})
        for st in range(165):
            u = min(1.0, (st + 1) / 140.0)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = (1.0 - s) * p_tray_above + s * p_tray_place
            _, fc = ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)
            fcon_all.append(fc)
            _on_substep(track_clut=(st % 10 == 0))

        for st in range(35):
            ctrl.step_osc(p_tray_place, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            _on_substep(track_clut=False)

        p_ret = p_tray_place + np.array([0.0, 0.0, 0.14], dtype=np.float64)
        for st in range(145):
            u = min(1.0, (st + 1) / 115.0)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = (1.0 - s) * p_tray_place + s * p_ret
            ctrl.step_osc(p_des, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            _on_substep(track_clut=False)
    else:
        # Grasp slipped: open fingers & retract so viewer clearly sees object stuck/tipped on table!
        _set_phase("Slipped! Retracting", {"effort": chosen_eff, **probe_meta})
        for st in range(35):
            ctrl.step_osc(p_lifted, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            _on_substep(track_clut=False)

    # 7. Codex Continuous 0.50 s (250-step) Post-Release Gravity Stability & Tray-Contact Verification!
    _set_phase("0.5s Stability Check", {"effort": chosen_eff, **probe_meta})
    p_hold_end, R_hold_end = ctrl.tcp_pose()
    tray_pad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tray_pad")
    win_n_steps = 250
    win_tray_contact_steps = 0
    win_in_tray_steps = 0
    win_max_speed = 0.0
    win_max_abs_tilt = 0.0
    win_max_rel_tilt = 0.0
    final_tray_contact = False

    for st in range(win_n_steps):
        ctrl.step_osc(p_hold_end, R_hold_end, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
        _on_substep(track_clut=(st % 25 == 0))

        pos_t = data.xpos[obj_bid]
        vel_t = float(np.linalg.norm(data.qvel[obj_v : obj_v + 3]))
        abs_tilt_t = float(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]))
        rel_tilt_t = abs(abs_tilt_t - tilt0)
        in_tray_t = (abs(float(pos_t[0]) - TRAY_XY[0]) <= TRAY_HALF - 0.005) and (abs(float(pos_t[1]) - TRAY_XY[1]) <= TRAY_HALF - 0.005)
        has_tray_con = False
        if tray_pad_gid >= 0:
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == tray_pad_gid and g2 in ctrl.obj_gids) or (g2 == tray_pad_gid and g1 in ctrl.obj_gids):
                    has_tray_con = True
                    break
        if has_tray_con:
            win_tray_contact_steps += 1
        if in_tray_t:
            win_in_tray_steps += 1
        if vel_t > win_max_speed:
            win_max_speed = vel_t
        if abs_tilt_t > win_max_abs_tilt:
            win_max_abs_tilt = abs_tilt_t
        if rel_tilt_t > win_max_rel_tilt:
            win_max_rel_tilt = rel_tilt_t
        if st == win_n_steps - 1:
            final_tray_contact = has_tray_con

    # Final Decomposed Physical Outcome (strict continuous-window + physical tray contact!)
    max_finger_n = float(np.percentile(fcon_all, 90)) if fcon_all else 0.0
    max_probe_n = float(np.percentile(probe_fcon, 90)) if probe_fcon else 0.0
    peak_finger_n = max(max_finger_n, max_probe_n)

    pos_f = data.xpos[obj_bid].copy()
    vel_f = float(np.linalg.norm(data.qvel[obj_v : obj_v + 3]))
    abs_tilt_f = float(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]))
    tilt_f = abs(abs_tilt_f - tilt0)
    tray_contact_frac = win_tray_contact_steps / float(win_n_steps)

    in_tray = (win_in_tray_steps == win_n_steps) and (abs(float(pos_f[0]) - TRAY_XY[0]) <= TRAY_HALF - 0.005) and (abs(float(pos_f[1]) - TRAY_XY[1]) <= TRAY_HALF - 0.005)
    tray_supported = bool(final_tray_contact and (tray_contact_frac >= 0.85) and (float(pos_f[2]) >= TRAY_TOP_Z - 0.004))
    upright_stable = bool((win_max_abs_tilt <= 26.0) and (win_max_rel_tilt <= 26.0) and (win_max_speed <= 0.08) and (vel_f <= 0.05))
    crushed = bool(peak_finger_n > crush_lim)
    clutter_hit = bool((max_clut_disp > 0.035) or (max_clut_tilt > 20.0))

    if crushed:
        stage_fail = "crush"
    elif clutter_hit:
        stage_fail = "clutter_hit"
    elif grasp_slipped:
        stage_fail = "grasp_slip"
    elif not in_tray:
        stage_fail = "transport_drop"
    elif not (tray_supported and upright_stable):
        stage_fail = "place_tip"
    else:
        stage_fail = "none"

    success = (stage_fail == "none")
    return {
        "success": success,
        "stage_fail": stage_fail,
        "probed": probed,
        "effort": round(chosen_eff, 4),
        "dz_lift": round(dz_after_lift, 4),
        "final_xy": [round(float(pos_f[0]), 4), round(float(pos_f[1]), 4)],
        "final_z": round(float(pos_f[2]), 4),
        "final_tilt": round(float(abs_tilt_f), 2),
        "win_max_abs_tilt": round(float(win_max_abs_tilt), 2),
        "win_max_speed": round(float(win_max_speed), 4),
        "final_speed": round(float(vel_f), 4),
        "tray_contact_frac": round(float(tray_contact_frac), 3),
        "final_tray_contact": bool(final_tray_contact),
        "peak_finger_n": round(float(peak_finger_n), 2),
        "crush_limit": round(float(crush_lim), 2),
        "max_clut_disp": round(float(max_clut_disp), 4),
        "max_clut_tilt": round(float(max_clut_tilt), 2),
        "in_tray": bool(in_tray),
        "tray_supported": bool(tray_supported),
        "upright_stable": bool(upright_stable),
        "probe_meta": probe_meta,
    }
