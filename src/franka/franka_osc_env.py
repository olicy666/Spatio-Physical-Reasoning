"""Real 7-DoF Franka Emika Panda + Parallel Two-Finger Gripper MuJoCo Environment.

Extends the 3-DoF probe proxy to full 7-DoF robotic manipulation:
  - Official MuJoCo Menagerie `franka_emika_panda` 7-DoF torque-controlled arm + `panda_hand`
  - Operational Space Cartesian Impedance Control (OSC: 3 pos + 3 rot + 1 gripper force)
  - Genuine frictional two-finger parallel grasping (ZERO grasp_weld!)
  - Real wrist wrench estimation via 7-joint torque Jacobian pseudoinverse:
        F_ee = (J^T)^+ (tau_motor - tau_bias)
  - Real MuJoCo contact-force measurement (`mj_contactForce`) for thin-wall crushing
  - All 12 object families (strict 8-seen / 4-unseen OOD split) + real EGL depth & RGB renders
  - Native domain-shift hooks (joint gain, wrist bias, friction, crush limit, depth noise) for S4
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

SEEN_FAMILIES = [
    "std_canister",
    "slender_bottle",
    "rect_carton",
    "wide_jar",
    "mug_with_handle",
    "stepped_container",
    "sliding_drawer",
    "hinged_door",
]

UNSEEN_FAMILIES = [
    "tapered_cup",
    "pitcher_spout",
    "l_shaped_caddy",
    "rotary_knob_valve",
]

ALL_FAMILIES = SEEN_FAMILIES + UNSEEN_FAMILIES
FAMILY_TO_IDX = {f: i for i, f in enumerate(ALL_FAMILIES)}
ACTION_MODES = ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_MODES)}
ARTICULATED_FAMILIES = {"sliding_drawer", "hinged_door", "rotary_knob_valve"}

# Full 5-dim normalization bounds: [mass(kg), com_z_rel, friction, crush_limit(N), joint_damping_norm]
PHI5_MIN = np.array([0.08, -0.35, 0.18, 6.0, 0.0], dtype=np.float32)
PHI5_MAX = np.array([1.50,  0.40, 0.80, 28.0, 1.0], dtype=np.float32)

# 16-dim observable trajectory summary scales
TAU16_SCALE = np.array([
    0.05, 0.08, 0.10,   # dx_early, dx_mid, dx_end (m)
    0.03, 0.06,         # dz_mid, dz_end (m)
    0.15, 0.25,         # art_s_early, art_s_end (normalized arc stroke)
    8.0, 12.0,          # fx_mid, fx_peak (N, Jacobian-projected wrist force)
    16.0, 20.0,         # fz_mid, fz_steady (N, Jacobian-projected wrist force)
    10.0, 14.0,         # f_art_early, f_art_peak (N, tangential wrist force)
    30.0, 0.06, 1.0,    # max_tilt (deg), cmd_lag (m), progress_ratio
], dtype=np.float32)

# Franka Panda neutral posture (centered nicely over tabletop target at x=0.0, y=0.0)
PANDA_HOME_Q = np.array([0.0, -0.25, 0.0, -2.05, 0.0, 1.80, 0.785398], dtype=np.float64)
PANDA_BASE_POS = np.array([-0.48, 0.0, 0.0], dtype=np.float64)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PANDA_DIR = Path(
    os.environ.get("FRANKA_PANDA_DIR", str(REPO_ROOT / "assets" / "franka_emika_panda"))
)

_PANDA_BODY_CACHE: Dict[str, Tuple[str, str, str]] = {}


def normalize_phi5(phi: np.ndarray) -> np.ndarray:
    return (np.asarray(phi, dtype=np.float32) - PHI5_MIN) / (PHI5_MAX - PHI5_MIN)


def denormalize_phi5(phi_n: np.ndarray) -> np.ndarray:
    return np.asarray(phi_n, dtype=np.float32) * (PHI5_MAX - PHI5_MIN) + PHI5_MIN


def quat_tilt_deg(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))))


def rot_error_vec(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Exact 3D orientation error in world frame: e_rot = 0.5 * sum(c_i x d_i)."""
    return 0.5 * (
        np.cross(R_cur[:, 0], R_des[:, 0])
        + np.cross(R_cur[:, 1], R_des[:, 1])
        + np.cross(R_cur[:, 2], R_des[:, 2])
    )


def _load_menagerie_panda_fragments(panda_dir: Path) -> Tuple[str, str, str]:
    """Extract <default>, <asset> (with absolute meshdir), and link0 <body> from official Menagerie panda.xml."""
    key = str(panda_dir.resolve())
    if key in _PANDA_BODY_CACHE:
        return _PANDA_BODY_CACHE[key]

    xml_path = panda_dir / "panda.xml"
    if not xml_path.exists():
        raise FileNotFoundError(
            f"Missing MuJoCo Menagerie panda.xml at {xml_path}. "
            "Run `bash scripts/download_franka_assets.sh` or set FRANKA_PANDA_DIR."
        )
    raw = xml_path.read_text(encoding="utf-8")

    # 1. Extract <default> inner block and tune fingertip pad friction (silicone pads, condim=4)
    m_def = re.search(r"<default>(.*)</default>", raw, re.S)
    def_inner = m_def.group(1) if m_def else ""
    # Upgrade fingertip pad collision boxes to realistic textured silicone friction (mu=1.28, priority=2, condim=4)
    def_inner = def_inner.replace(
        '<geom type="box" size="0.0085 0.004 0.0085" pos="0 0.0055 0.0445"/>',
        '<geom type="box" size="0.0105 0.0045 0.0115" pos="0 0.0045 0.0445" '
        'friction="1.28 0.025 0.004" condim="4" priority="2" solref="0.005 1" solimp="0.95 0.99 0.001"/>',
    )
    for pad_cls in (
        '<geom type="box" size="0.003 0.002 0.003" pos="0.0055 0.002 0.05"/>',
        '<geom type="box" size="0.003 0.002 0.003" pos="-0.0055 0.002 0.05"/>',
        '<geom type="box" size="0.003 0.002 0.0035" pos="0.0055 0.002 0.0395"/>',
        '<geom type="box" size="0.003 0.002 0.0035" pos="-0.0055 0.002 0.0395"/>',
    ):
        def_inner = def_inner.replace(
            pad_cls,
            pad_cls[:-2] + ' friction="1.28 0.025 0.004" condim="4" priority="2"/>',
        )
    # Give finger slide joints smooth viscous damping for chatter-free force control
    def_inner = def_inner.replace(
        '<joint axis="0 1 0" type="slide" range="0 0.04"/>',
        '<joint axis="0 1 0" type="slide" range="0 0.04" damping="4.0" armature="0.08"/>',
    )
    # Give arm joints low internal damping so wrist torque estimation is clean
    def_inner = def_inner.replace(
        '<joint armature="0.1" damping="1" axis="0 0 1" range="-2.8973 2.8973"/>',
        '<joint armature="0.1" damping="0.35" axis="0 0 1" range="-2.8973 2.8973"/>',
    )

    # 2. Extract <asset> inner block and resolve mesh files to absolute paths
    m_ast = re.search(r"<asset>(.*)</asset>", raw, re.S)
    ast_inner = m_ast.group(1) if m_ast else ""
    assets_abs = str((panda_dir / "assets").resolve())
    ast_inner = re.sub(r'file="([^"]+)"', lambda m: f'file="{assets_abs}/{m.group(1)}"', ast_inner)

    # 3. Extract <worldbody> inner (link0 tree), mount base at PANDA_BASE_POS, and add ee_tcp site + pad geom names
    m_wb = re.search(r"<worldbody>(.*)</worldbody>", raw, re.S)
    wb_inner = m_wb.group(1) if m_wb else ""
    bx, by, bz = PANDA_BASE_POS
    wb_inner = wb_inner.replace(
        '<body name="link0" childclass="panda">',
        f'<body name="link0" pos="{bx:.4f} {by:.4f} {bz:.4f}" childclass="panda">',
        1,
    )
    # Add ee_tcp site at exact midpoint between fingertip pads (z = 0.0584 + 0.0445 = 0.1029 m in hand frame)
    wb_inner = wb_inner.replace(
        '<body name="left_finger" pos="0 0 0.0584">',
        '<site name="ee_tcp" pos="0 0 0.1029" size="0.004" rgba="0.03 0.31 0.64 0"/>\n'
        '                      <body name="left_finger" pos="0 0 0.0584">',
        1,
    )
    # Disable raw finger_0 collision mesh so ONLY the silicone fingertip pad boxes make clean frictional contact!
    wb_inner = wb_inner.replace('<geom mesh="finger_0" class="collision"/>', '')
    # Realistic lower wrist rotor inertia on joint7 (Franka wrist joint7 << base joints 1-4)
    wb_inner = wb_inner.replace('<joint name="joint7"/>', '<joint name="joint7" armature="0.015" damping="0.08"/>')
    # Name primary pad collision geoms so we can read exact MuJoCo contact normal force!
    wb_inner = wb_inner.replace(
        '<geom class="fingertip_pad_collision_1"/>',
        '<geom name="left_pad_main" class="fingertip_pad_collision_1"/>',
        1,
    )
    wb_inner = wb_inner.replace(
        '<geom class="fingertip_pad_collision_1"/>',
        '<geom name="right_pad_main" class="fingertip_pad_collision_1"/>',
        1,
    )

    _PANDA_BODY_CACHE[key] = (def_inner, ast_inner, wb_inner)
    return _PANDA_BODY_CACHE[key]


@dataclass
class FrankaObjectSpec:
    family: str
    radius: float           # graspable base half-width / radius (m), <= 0.034 so 8cm Franka hand clears!
    half_height: float      # total half-height H/2 (m)
    mass: float             # kg (rigid) or 1.0 (articulated)
    com_z_rel: float        # [-0.30, +0.36]
    com_x_rel: float        # [-0.14, +0.14]
    friction: float         # tabletop sliding mu [0.22, 0.76]
    crush_limit: float      # radial finger-squeeze crush threshold (N) [7.5, 27.0]
    joint_damp_norm: float  # [0.05, 0.98]
    has_hidden_latch: bool  # mid-stroke rigid catch for articulated objects
    hazard_dist: float      # distance along +x/+y to adjacent open water cup (m)
    stop_type: str = "clear_rail"  # clear_rail | child_latch | obstacle_block | friction_jam
    is_translucent: bool = False
    countertop_style: str = "oak_light"
    latch_style: str = "red_white"  # red_white | metallic_silver | matte_dark (domain randomized!)

    @property
    def is_articulated(self) -> bool:
        return self.family in ARTICULATED_FAMILIES

    @property
    def hazard_prox(self) -> float:
        return float(np.clip((0.30 - self.hazard_dist) / 0.20, 0.0, 1.0))

    @property
    def lever_arm(self) -> float:
        if self.family == "sliding_drawer":
            return 1.0
        if self.family == "hinged_door":
            return 0.145
        if self.family == "rotary_knob_valve":
            return 0.052
        return 1.0

    def active_mask(self) -> np.ndarray:
        if self.is_articulated:
            return np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    def phi5_raw(self) -> np.ndarray:
        return np.array(
            [self.mass, self.com_z_rel, self.friction, self.crush_limit, self.joint_damp_norm],
            dtype=np.float32,
        )


@dataclass
class FrankaDomainShift:
    name: str
    gain_scale: float = 1.0          # arm OSC gain multiplier
    force_bias_n: float = 0.0        # wrist Z-force bias (N) injected via joint-torque offset
    friction_scale: float = 1.0      # object-tabletop friction multiplier
    pad_friction_scale: float = 1.0  # fingertip silicone pad friction multiplier
    crush_scale: float = 1.0         # wall crush threshold multiplier
    depth_noise_mm: float = 1.8      # point-cloud depth std (mm)
    force_noise_n: float = 0.22      # wrist force noise std (N)


def sample_franka_object(
    family: str,
    rng: np.random.Generator,
    allow_latch: bool = True,
    countertop_style: Optional[str] = None,
    latch_style: Optional[str] = None,
) -> FrankaObjectSpec:
    """Sample physically diverse object specs strictly within real 8 cm Franka Panda gripper width."""
    if countertop_style is None:
        countertop_style = str(rng.choice(["oak_light", "ceramic_tile", "granite_gray", "walnut_dark", "marble_white"]))
    if latch_style is None:
        latch_style = str(rng.choice(["red_white", "metallic_silver", "matte_dark"]))

    if family in ARTICULATED_FAMILIES:
        damp_n = float(rng.uniform(0.06, 0.96))
        has_latch = bool(allow_latch and (rng.random() < 0.28))
        stop_t = "child_latch" if has_latch else "clear_rail"
        r = 0.11 if family == "sliding_drawer" else (0.085 if family == "hinged_door" else 0.036)
        hh = 0.055 if family == "sliding_drawer" else (0.075 if family == "hinged_door" else 0.025)
        return FrankaObjectSpec(
            family=family, radius=r, half_height=hh, mass=1.0,
            com_z_rel=0.0, com_x_rel=0.0, friction=0.40, crush_limit=24.0,
            joint_damp_norm=damp_n, has_hidden_latch=has_latch, hazard_dist=0.35,
            stop_type=stop_t, countertop_style=countertop_style, latch_style=latch_style,
        )

    # All rigid geometries keep graspable cross-section <= 6.8 cm so 8.0 cm Panda fingers clear cleanly!
    if family == "std_canister":
        r = float(rng.uniform(0.026, 0.032))
        hh = float(rng.uniform(0.052, 0.068))
        # 35% thin-walled fragile paper/plastic canisters in seen training so VLM learns wall-fragility cues!
        crush = float(rng.uniform(8.2, 11.4)) if rng.random() < 0.35 else float(rng.uniform(17.0, 26.0))
        com_x = float(rng.uniform(-0.04, 0.04))
    elif family == "slender_bottle":
        r = float(rng.uniform(0.022, 0.027))
        hh = float(rng.uniform(0.068, 0.086))
        crush = float(rng.uniform(15.0, 24.0))
        com_x = float(rng.uniform(-0.04, 0.04))
    elif family == "rect_carton":
        r = float(rng.uniform(0.024, 0.030))
        hh = float(rng.uniform(0.052, 0.074))
        crush = float(rng.uniform(8.2, 11.6)) if rng.random() < 0.55 else float(rng.uniform(13.0, 18.0))
        com_x = float(rng.uniform(-0.05, 0.05))
    elif family == "wide_jar":
        r = float(rng.uniform(0.030, 0.033))
        hh = float(rng.uniform(0.046, 0.058))
        crush = float(rng.uniform(20.0, 27.0))
        com_x = float(rng.uniform(-0.03, 0.03))
    elif family == "mug_with_handle":
        r = float(rng.uniform(0.027, 0.032))
        hh = float(rng.uniform(0.048, 0.060))
        crush = float(rng.uniform(19.0, 26.0))
        com_x = float(rng.uniform(-0.06, 0.08))
    elif family == "stepped_container":
        r = float(rng.uniform(0.025, 0.030))
        hh = float(rng.uniform(0.056, 0.072))
        crush = float(rng.uniform(8.4, 11.6)) if rng.random() < 0.40 else float(rng.uniform(14.0, 22.0))
        com_x = float(rng.uniform(-0.05, 0.05))
    elif family == "tapered_cup":  # STRICTLY UNSEEN OOD: thin-walled fragile cup!
        r = float(rng.uniform(0.024, 0.029))
        hh = float(rng.uniform(0.052, 0.068))
        crush = float(rng.uniform(7.8, 11.4))  # Fragile: safe at 6.5 N micro-probe, crushes at high full-lift grip!
        com_x = float(rng.uniform(-0.04, 0.04))
    elif family == "pitcher_spout":  # STRICTLY UNSEEN OOD
        r = float(rng.uniform(0.026, 0.031))
        hh = float(rng.uniform(0.064, 0.080))
        crush = float(rng.uniform(15.0, 23.0))
        com_x = float(rng.uniform(-0.07, 0.08))
    else:  # l_shaped_caddy (STRICTLY UNSEEN OOD)
        r = float(rng.uniform(0.025, 0.030))
        hh = float(rng.uniform(0.050, 0.066))
        crush = float(rng.uniform(14.0, 23.0))
        com_x = float(rng.uniform(0.04, 0.13))

    mass = float(rng.uniform(0.14, 1.32))
    com_z = float(rng.uniform(-0.26, 0.34))
    mu = float(rng.uniform(0.22, 0.74))
    # Adjacent open water cup positioned either close hazard (0.105..0.155 m) or clear (0.21..0.31 m)
    haz = float(rng.uniform(0.108, 0.156)) if rng.random() < 0.56 else float(rng.uniform(0.22, 0.31))
    return FrankaObjectSpec(
        family=family, radius=r, half_height=hh, mass=mass,
        com_z_rel=com_z, com_x_rel=com_x, friction=mu, crush_limit=crush,
        joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=haz,
        countertop_style=countertop_style, latch_style=latch_style,
    )


def _countertop_rgba(style: str) -> Tuple[str, str]:
    table = {
        "oak_light":    ("0.83 0.76 0.66 1", "0.79 0.71 0.61 1"),
        "ceramic_tile": ("0.90 0.90 0.89 1", "0.84 0.85 0.86 1"),
        "granite_gray": ("0.56 0.58 0.60 1", "0.49 0.51 0.54 1"),
        "walnut_dark":  ("0.34 0.24 0.17 1", "0.29 0.20 0.14 1"),
        "marble_white": ("0.94 0.94 0.95 1", "0.86 0.87 0.89 1"),
    }
    return table.get(style, table["oak_light"])


def _latch_rgba(style: str) -> str:
    return {
        "red_white":       "0.86 0.16 0.14 1",
        "metallic_silver": "0.18 0.22 0.26 1",  # brushed dark steel clasp with high contrast vs light & dark wood!
        "matte_dark":      "0.88 0.62 0.10 1",  # brass/amber safety clasp (domain-randomized non-red!)
    }.get(style, "0.86 0.16 0.14 1")


def build_franka_scene_xml(
    obj: FrankaObjectSpec,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    shift: Optional[FrankaDomainShift] = None,
    twin_ref: bool = False,
) -> str:
    """Build complete MuJoCo XML mounting official 7-DoF Franka Panda + tabletop + target object."""
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)
    if shift is not None and abs(shift.pad_friction_scale - 1.0) > 1e-4:
        pad_mu = 1.28 * shift.pad_friction_scale
        def_inner = def_inner.replace('friction="1.28 0.025 0.004"', f'friction="{pad_mu:.3f} 0.025 0.004"')

    c1, c2 = _countertop_rgba(obj.countertop_style)
    latch_col = _latch_rgba(obj.latch_style)
    f_scale = shift.friction_scale if shift is not None else 1.0
    mu = float(np.clip(obj.friction * f_scale, 0.12, 0.95))
    fr = f"{mu:.4f} 0.005 0.0005"

    R, hh = obj.radius, obj.half_height
    obj_x, obj_y = 0.02, 0.0

    if obj.family == "sliding_drawer":
        # Drawer facing -x toward Franka base; pulled along -x!
        damp = 3.0 + obj.joint_damp_norm * 42.0
        floss = 0.6 + obj.joint_damp_norm * 5.2
        s_max = 0.048 if (obj.has_hidden_latch or obj.stop_type in ("child_latch", "obstacle_block")) else 0.155
        if obj.stop_type == "friction_jam":
            damp = max(damp, 68.0)
            floss = max(floss, 8.8)
        cab_col = "0.38 0.27 0.19 1" if obj.countertop_style == "walnut_dark" else "0.76 0.78 0.81 1"
        drw_col = "0.44 0.32 0.23 1" if obj.countertop_style == "walnut_dark" else "0.87 0.89 0.92 1"
        latch_vis = (
            f'<geom name="latch_clip" type="box" pos="-0.082 -0.045 0.060" size="0.022 0.018 0.018" '
            f'rgba="{latch_col}" contype="0" conaffinity="0"/>'
            f'<geom name="latch_pin" type="box" pos="-0.082 -0.045 0.076" size="0.012 0.022 0.008" '
            f'rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>'
            if (obj.has_hidden_latch or obj.stop_type == "child_latch") else ""
        )
        obs_vis = (
            '<geom name="obstacle_blk" type="box" pos="-0.155 -0.052 0.040" size="0.026 0.026 0.040" '
            'rgba="0.10 0.42 0.78 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "obstacle_block" else ""
        )
        jam_vis = (
            '<geom name="jam_debris" type="box" pos="-0.062 -0.105 0.048" size="0.028 0.012 0.014" '
            'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
            '<geom name="jam_debris2" type="box" pos="-0.032 -0.105 0.046" size="0.018 0.012 0.012" '
            'rgba="0.54 0.28 0.08 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "friction_jam" else ""
        )
        body_xml = f"""
        <body name="cabinet" pos="0.22 0.0 0.072">
          <geom name="cab_top" type="box" pos="0 0 0.066" size="0.105 0.125 0.007" rgba="{cab_col}"/>
          <geom name="cab_left" type="box" pos="0 0.118 0" size="0.105 0.007 0.070" rgba="{cab_col}"/>
          <geom name="cab_right" type="box" pos="0 -0.118 0" size="0.105 0.007 0.070" rgba="{cab_col}"/>
          <geom name="cab_back" type="box" pos="0.098 0 0" size="0.007 0.125 0.070" rgba="{cab_col}"/>
          {obs_vis}
          <body name="target_obj" pos="-0.012 0 0">
            <joint name="art_jnt" type="slide" axis="-1 0 0" range="0.0 {s_max:.4f}"
                   damping="{damp:.3f}" frictionloss="{floss:.3f}"/>
            <inertial pos="0 0 0" mass="1.05" diaginertia="0.010 0.010 0.014"/>
            <geom name="obj_g0" type="box" pos="-0.090 0 0" size="0.008 0.102 0.050" rgba="{drw_col}" condim="4"/>
            <geom name="obj_bot" type="box" pos="0 0 -0.048" size="0.086 0.096 0.006" rgba="{drw_col}"/>
            <geom name="obj_sl" type="box" pos="0 0.096 -0.004" size="0.086 0.006 0.042" rgba="{drw_col}"/>
            <geom name="obj_sr" type="box" pos="0 -0.096 -0.004" size="0.086 0.006 0.042" rgba="{drw_col}"/>
            <!-- Real graspable vertical handle bar (1.6 cm thick, 3.8 cm clearance from faceplate!) -->
            <geom name="handle_bar" type="capsule" fromto="-0.132 0 -0.026 -0.132 0 0.026" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.112 0 0.026" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.112 0 -0.026" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
            {latch_vis}{jam_vis}
          </body>
        </body>"""
    elif obj.family == "hinged_door":
        r_lev = obj.lever_arm
        c_ee = 3.0 + obj.joint_damp_norm * 42.0
        f_ee_loss = 0.6 + obj.joint_damp_norm * 5.2
        q_max = (0.048 / r_lev) if (obj.has_hidden_latch or obj.stop_type in ("child_latch", "obstacle_block")) else (0.150 / r_lev)
        if obj.stop_type == "friction_jam":
            c_ee = max(c_ee, 68.0)
            f_ee_loss = max(f_ee_loss, 8.8)
        cab_col = "0.38 0.27 0.19 1" if obj.countertop_style == "walnut_dark" else "0.76 0.78 0.81 1"
        dr_col = "0.46 0.34 0.24 1" if obj.countertop_style == "walnut_dark" else "0.86 0.88 0.91 1"
        latch_vis = (
            f'<geom name="latch_clip" type="box" pos="-0.014 -0.140 0.076" size="0.018 0.018 0.016" '
            f'rgba="{latch_col}" contype="0" conaffinity="0"/>'
            f'<geom name="latch_pin" type="box" pos="-0.014 -0.140 0.092" size="0.010 0.022 0.007" '
            f'rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>'
            if (obj.has_hidden_latch or obj.stop_type == "child_latch") else ""
        )
        obs_vis = (
            '<geom name="obstacle_blk" type="box" pos="-0.062 -0.118 0.040" size="0.026 0.026 0.040" '
            'rgba="0.10 0.42 0.78 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "obstacle_block" else ""
        )
        jam_vis = (
            '<geom name="jam_debris" type="box" pos="-0.012 -0.036 0.066" size="0.016 0.020 0.018" '
            'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "friction_jam" else ""
        )
        body_xml = f"""
        <body name="door_frame" pos="0.14 0.085 0.095">
          <geom name="frame_post" type="box" pos="0.018 0.012 0" size="0.018 0.012 0.095" rgba="{cab_col}"/>
          <geom name="frame_top" type="box" pos="0.018 -0.085 0.092" size="0.018 0.105 0.008" rgba="{cab_col}"/>
          {obs_vis}
          <body name="target_obj" pos="0 0 0">
            <joint name="art_jnt" type="hinge" axis="0 0 -1" range="0.0 {q_max:.4f}"
                   damping="{c_ee * (r_lev ** 2):.5f}" frictionloss="{f_ee_loss * r_lev:.5f}"/>
            <inertial pos="0 -0.085 0" mass="0.85" diaginertia="0.006 0.006 0.008"/>
            <geom name="obj_g0" type="box" pos="0 -0.085 0" size="0.009 0.085 0.082" rgba="{dr_col}" condim="4"/>
            <geom name="handle_bar" type="capsule" fromto="-0.042 -0.145 -0.026 -0.042 -0.145 0.026" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.024 -0.145 0.026" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.024 -0.145 -0.026" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
            {latch_vis}{jam_vis}
          </body>
        </body>"""
    elif obj.family == "rotary_knob_valve":  # STRICTLY UNSEEN OOD ARTICULATED (exact Eq. 2 unified task-space impedance!)
        r_lev = obj.lever_arm
        c_ee = 3.0 + obj.joint_damp_norm * 42.0
        f_ee_loss = 0.6 + obj.joint_damp_norm * 5.2
        q_max = (0.048 / r_lev) if (obj.has_hidden_latch or obj.stop_type in ("child_latch", "obstacle_block")) else (0.145 / r_lev)
        if obj.stop_type == "friction_jam":
            c_ee = max(c_ee, 68.0)
            f_ee_loss = max(f_ee_loss, 8.8)
        latch_vis = (
            f'<geom name="latch_clip" type="box" pos="0.046 -0.022 0.034" size="0.014 0.014 0.014" '
            f'rgba="{latch_col}" contype="0" conaffinity="0"/>'
            f'<geom name="latch_pin" type="box" pos="0.046 -0.022 0.047" size="0.009 0.016 0.005" '
            f'rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>'
            if (obj.has_hidden_latch or obj.stop_type == "child_latch") else ""
        )
        obs_vis = (
            '<geom name="obstacle_blk" type="box" pos="0.036 -0.038 0.040" size="0.018 0.018 0.022" '
            'rgba="0.10 0.42 0.78 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "obstacle_block" else ""
        )
        jam_vis = (
            '<geom name="jam_debris" type="box" pos="-0.038 -0.018 0.028" size="0.014 0.014 0.011" '
            'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
            if obj.stop_type == "friction_jam" else ""
        )
        body_xml = f"""
        <body name="valve_housing" pos="0.04 0.0 0.022">
          <geom name="valve_base" type="box" pos="0 0 0" size="0.068 0.068 0.022" rgba="0.72 0.75 0.79 1"/>
          {latch_vis}{obs_vis}{jam_vis}
          <body name="target_obj" pos="0 0 0.024">
            <joint name="art_jnt" type="hinge" axis="0 0 1" range="0.0 {q_max:.4f}"
                   damping="{c_ee * (r_lev ** 2):.6f}" frictionloss="{f_ee_loss * r_lev:.6f}"/>
            <inertial pos="0 0 0.018" mass="0.32" diaginertia="0.0004 0.0004 0.0005"/>
            <geom name="obj_g0" type="cylinder" pos="0 0 0.012" size="0.038 0.012" rgba="0.30 0.34 0.40 1"/>
            <!-- Graspable T-bar gripped top-down by Franka fingers (aligned with yaw0=-1.20 rad) -->
            <geom name="handle_bar" type="box" pos="0 0 0.036" euler="0 0 -1.20" size="0.034 0.008 0.018"
                  rgba="0.18 0.22 0.27 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
          </body>
        </body>"""
    else:
        # RIGID OBJECT FAMILIES (9 families: 6 seen + 3 strictly unseen OOD)
        m = obj.mass
        ixx = m * (3.0 * R * R + 4.0 * hh * hh) / 12.0
        izz = 0.5 * m * R * R
        cx = obj.com_x_rel * R
        cz = obj.com_z_rel * hh

        if obj.is_translucent:
            fill_frac = float(np.clip((m - 0.14) / 1.18, 0.06, 0.92))
            shell_rgba = "0.80 0.91 0.98 0.36"
            liq_h = max(0.005, hh * fill_frac)
            liq_z = -hh + liq_h + 0.002
            liq_geom = (
                f'<geom name="obj_liq" type="cylinder" pos="0 0 {liq_z:.4f}" '
                f'size="{R*0.72:.4f} {liq_h:.4f}" contype="0" conaffinity="0" rgba="0.12 0.46 0.84 0.90"/>'
            )
        else:
            # Thin-walled fragile vessels (crush < 12.2 N) share a distinct thin paper/cardboard cream finish + rim ring!
            shell_rgba = "0.94 0.90 0.82 1" if (obj.crush_limit < 12.2) else "0.75 0.79 0.84 1"
            liq_geom = (
                f'<geom name="obj_thin_rim" type="cylinder" pos="0 0 {hh-0.002:.4f}" '
                f'size="{R*1.04:.4f} 0.0025" contype="0" conaffinity="0" rgba="0.86 0.78 0.66 1"/>'
                if (obj.crush_limit < 12.2) else ""
            )

        if obj.family in ("std_canister", "wide_jar"):
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh-0.004:.4f}" size="{R*1.02:.4f} 0.004" contype="0" conaffinity="0" rgba="0.62 0.61 0.58 1"/>'
                + liq_geom
            )
        elif obj.family == "slender_bottle":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.18:.4f}" size="{R:.4f} {hh*0.82:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.76:.4f}" size="{R*0.58:.4f} {hh*0.24:.4f}" friction="{fr}" priority="1" condim="4" rgba="0.70 0.74 0.79 1"/>'
                + liq_geom
            )
        elif obj.family == "rect_carton":
            geoms = (
                f'<geom name="obj_g0" type="box" size="{R:.4f} {R*0.92:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                + liq_geom
            )
        elif obj.family == "mug_with_handle":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="box" pos="{R+0.011:.4f} 0 0" size="0.010 0.005 {hh*0.50:.4f}" contype="0" conaffinity="0" rgba="0.78 0.76 0.73 1"/>'
                + liq_geom
            )
        elif obj.family == "stepped_container":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.35:.4f}" size="{R*0.84:.4f} {hh*0.65:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.42:.4f}" size="{R*1.04:.4f} {hh*0.58:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                + liq_geom
            )
        elif obj.family == "tapered_cup":  # STRICTLY UNSEEN OOD — now honors {shell_rgba} for translucent fill!
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.66:.4f}" size="{R*0.78:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 0" size="{R*0.92:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g2" type="cylinder" pos="0 0 {hh*0.66:.4f}" size="{R*1.06:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                + liq_geom
            )
        elif obj.family == "pitcher_spout":  # STRICTLY UNSEEN OOD
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="box" pos="{R+0.012:.4f} 0 {hh*0.05:.4f}" size="0.011 0.006 {hh*0.52:.4f}" contype="0" conaffinity="0" rgba="0.76 0.80 0.84 1"/>'
                f'<geom name="obj_g2" type="box" pos="{-R-0.008:.4f} 0 {hh*0.72:.4f}" size="0.009 0.010 {hh*0.18:.4f}" contype="0" conaffinity="0" rgba="0.76 0.80 0.84 1"/>'
                + liq_geom
            )
        else:  # l_shaped_caddy (STRICTLY UNSEEN OOD — now honors {shell_rgba} + liq_geom!)
            geoms = (
                f'<geom name="obj_g0" type="box" pos="0 0 {-hh*0.44:.4f}" size="{R:.4f} {R*0.92:.4f} {hh*0.56:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                f'<geom name="obj_g1" type="box" pos="{R*0.40:.4f} 0 {hh*0.40:.4f}" size="{R*0.56:.4f} {R*0.92:.4f} {hh*0.60:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
                + liq_geom
            )

        twin_xml = ""
        if twin_ref:
            twin_xml = f"""
        <body name="twin_ref" pos="{obj_x - 0.13:.4f} {obj_y + 0.13:.4f} {hh + 0.0003:.5f}">
          {geoms.replace('name="obj_', 'name="ref_')}
        </body>"""

        body_xml = f"""
        <body name="target_obj" pos="{obj_x:.4f} {obj_y:.4f} {hh + 0.0003:.5f}">
          <freejoint name="target_jnt"/>
          <inertial pos="{cx:.4f} 0 {cz:.4f}" mass="{m:.4f}" diaginertia="{ixx:.6f} {ixx:.6f} {izz:.6f}"/>
          {geoms}
        </body>
        <body name="hazard_cup" pos="{obj_x + obj.hazard_dist:.4f} {obj_y:.4f} 0.0563">
          <freejoint name="hazard_jnt"/>
          <inertial pos="0 0 0.010" mass="0.24" diaginertia="0.00032 0.00032 0.00011"/>
          <geom name="hazard_geom" type="cylinder" size="0.029 0.056" friction="0.42 0.005 0.0005" priority="1" condim="3" rgba="0.80 0.91 0.98 0.42"/>
          <geom name="hazard_water" type="cylinder" pos="0 0 -0.004" size="0.026 0.044" contype="0" conaffinity="0" rgba="0.12 0.48 0.86 0.86"/>
        </body>{twin_xml}"""

    # Mechanism-centered close-up camera so latch/obstacle/jam fills the center of Stop-ROI cleanly!
    if obj.family == "sliding_drawer":
        cam_close_xml = '<camera name="cam_closeup" pos="0.06 -0.34 0.28" xyaxes="0.96 0.28 0 -0.14 0.48 0.87" fovy="44"/>'
    elif obj.family == "hinged_door":
        cam_close_xml = '<camera name="cam_closeup" pos="0.04 -0.32 0.28" xyaxes="0.96 0.28 0 -0.14 0.48 0.87" fovy="46"/>'
    else:
        cam_close_xml = '<camera name="cam_closeup" pos="0.04 -0.22 0.24" xyaxes="1 0 0 0 0.68 0.73" fovy="42"/>'

    return f"""
<mujoco model="franka_physbelief_{obj.family}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="60"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <headlight diffuse="0.26 0.26 0.28" ambient="0.32 0.32 0.34" specular="0.06 0.06 0.06"/>
    <rgba haze="0.96 0.97 0.99 1"/>
  </visual>
  <default>
    {def_inner}
  </default>
  <asset>
    {ast_inner}
    <texture type="skybox" builtin="gradient" rgb1="1.00 1.00 1.00" rgb2="1.00 1.00 1.00" width="256" height="256"/>
    <texture name="tex_table" type="2d" builtin="flat" rgb1="{c1[:14]}" rgb2="{c2[:14]}" width="128" height="128"/>
    <material name="mat_table" texture="tex_table" reflectance="0.02" specular="0.05" shininess="0.10"/>
  </asset>
  <worldbody>
    <light pos="-0.35 -0.85 1.45" dir="0.24 0.50 -1.0" diffuse="0.52 0.52 0.52" specular="0.10 0.10 0.10" castshadow="true"/>
    <light pos="0.75 0.65 1.15" dir="-0.5 -0.4 -0.9" diffuse="0.24 0.26 0.28" specular="0.04 0.04 0.04" castshadow="false"/>
    <!-- Front-right angled VLM camera showing Franka Panda + workspace cleanly -->
    <camera name="cam_front" pos="0.02 -0.74 0.48" xyaxes="1 0 0 0 0.54 0.84" fovy="40"/>
    <!-- Dedicated depth camera viewing target object cleanly without arm occlusion -->
    <camera name="cam_depth" pos="0.02 -0.38 0.24" xyaxes="1 0 0 0 0.50 0.86"/>
    <!-- Mechanism-centered close-up camera for articulated stop wakeup -->
    {cam_close_xml}
    <!-- High-res studio hero camera framing FULL 7-DoF Franka Panda arch + base + objects on finite slab -->
    <camera name="cam_hero" pos="-0.16 -1.24 0.56" xyaxes="0.99 -0.10 0 0.03 0.22 0.97" fovy="38"/>
    <!-- Finite matte studio tabletop slab so hero renders float seamlessly on pure #FFFFFF! -->
    <geom name="table" type="box" pos="-0.14 0.0 -0.020" size="0.54 0.34 0.020"
          material="mat_table" friction="0.05 0.002 0.0002" priority="0" condim="4"
          solref="0.006 1" solimp="0.93 0.97 0.001"/>
    {wb_panda}
    {body_xml}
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
    <!-- Pure torque motors on all 7 Franka joints for genuine OSC Cartesian impedance control -->
    <motor name="tau1" joint="joint1" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrllimited="true" ctrlrange="-12 12"/>
    <!-- Parallel 2-finger gripper force actuator on tendon 'split' (ctrl = -2*F_each_finger when closing) -->
    <motor name="grip_force" tendon="split" ctrllimited="true" ctrlrange="-70 40"/>
  </actuator>
  <contact>
    <exclude body1="link0" body2="link1"/>
  </contact>
</mujoco>
"""


def encode_action10(
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    hazard_prox: float,
    is_art: bool,
) -> np.ndarray:
    modes = ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]
    oh = [1.0 if action_mode == m else 0.0 for m in modes]
    return np.array(
        oh + [contact_z_rel, effort_norm, dist_norm, hazard_prox, 1.0 if is_art else 0.0],
        dtype=np.float32,
    )


def sample_franka_pointcloud(
    obj: FrankaObjectSpec,
    n_points: int = 512,
    depth_std: float = 0.0018,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Front-visible partial 3D depth point cloud P0 (512 x 3, ZERO RGB, tabletop z=0)."""
    rng = rng or np.random.default_rng(0)
    R, hh = obj.radius, obj.half_height
    H = 2.0 * hh
    raw_n = int(n_points * 1.45)

    def cyl_pts(n, rad, z0, z1, x0=0.0, y0=0.0):
        ns = int(n * 0.78)
        nt = n - ns
        th = rng.uniform(-np.pi, 0.0, size=ns)
        zs = rng.uniform(z0, z1, size=ns)
        ps = np.stack([x0 + rad * np.cos(th), y0 + rad * np.sin(th), zs], axis=1)
        rt = rad * np.sqrt(rng.uniform(0.0, 1.0, size=nt))
        tt = rng.uniform(0.0, 2.0 * np.pi, size=nt)
        pt = np.stack([x0 + rt * np.cos(tt), y0 + rt * np.sin(tt), np.full(nt, z1)], axis=1)
        return np.concatenate([ps, pt], axis=0)

    def box_pts(n, sx, sy, z0, z1, x0=0.0, y0=0.0):
        nf = int(n * 0.50); ns = int(n * 0.25); nt = n - nf - ns
        pf = np.stack([x0 + rng.uniform(-sx, sx, nf), np.full(nf, y0 - sy), rng.uniform(z0, z1, nf)], axis=1)
        sg = 1.0 if rng.random() < 0.5 else -1.0
        ps = np.stack([np.full(ns, x0 + sg * sx), y0 + rng.uniform(-sy, sy, ns), rng.uniform(z0, z1, ns)], axis=1)
        pt = np.stack([x0 + rng.uniform(-sx, sx, nt), y0 + rng.uniform(-sy, sy, nt), np.full(nt, z1)], axis=1)
        return np.concatenate([pf, ps, pt], axis=0)

    if obj.family in ("std_canister", "wide_jar"):
        pts = cyl_pts(raw_n, R, 0.0, H)
    elif obj.family == "slender_bottle":
        pts = np.concatenate([cyl_pts(int(raw_n * 0.75), R, 0.0, H * 0.82), cyl_pts(raw_n - int(raw_n * 0.75), R * 0.58, H * 0.76, H)], axis=0)
    elif obj.family == "rect_carton":
        pts = box_pts(raw_n, R, R * 0.92, 0.0, H)
    elif obj.family == "mug_with_handle":
        pts = np.concatenate([cyl_pts(int(raw_n * 0.82), R, 0.0, H), box_pts(raw_n - int(raw_n * 0.82), 0.010, 0.005, H * 0.25, H * 0.75, x0=R + 0.011)], axis=0)
    elif obj.family == "stepped_container":
        pts = np.concatenate([cyl_pts(int(raw_n * 0.45), R * 0.84, 0.0, H * 0.50), cyl_pts(raw_n - int(raw_n * 0.45), R * 1.04, H * 0.45, H)], axis=0)
    elif obj.family == "tapered_cup":
        ns = int(raw_n * 0.78); nt = raw_n - ns
        th = rng.uniform(-np.pi, 0.0, size=ns)
        zs = rng.uniform(0.0, H, size=ns)
        rads = R * (0.78 + 0.28 * (zs / H))
        ps = np.stack([rads * np.cos(th), rads * np.sin(th), zs], axis=1)
        rt = (R * 1.06) * np.sqrt(rng.uniform(0.0, 1.0, size=nt))
        tt = rng.uniform(0.0, 2.0 * np.pi, size=nt)
        pt = np.stack([rt * np.cos(tt), rt * np.sin(tt), np.full(nt, H)], axis=1)
        pts = np.concatenate([ps, pt], axis=0)
    elif obj.family == "pitcher_spout":
        n1 = int(raw_n * 0.72); n2 = int(raw_n * 0.18); n3 = raw_n - n1 - n2
        pts = np.concatenate([
            cyl_pts(n1, R, 0.0, H),
            box_pts(n2, 0.011, 0.006, H * 0.22, H * 0.78, x0=R + 0.012),
            box_pts(n3, 0.009, 0.010, H * 0.76, H * 0.96, x0=-(R + 0.008)),
        ], axis=0)
    elif obj.family == "l_shaped_caddy":
        n1 = int(raw_n * 0.55)
        pts = np.concatenate([
            box_pts(n1, R, R * 0.92, 0.0, H * 0.56),
            box_pts(raw_n - n1, R * 0.56, R * 0.92, H * 0.44, H, x0=R * 0.40),
        ], axis=0)
    elif obj.family == "sliding_drawer":
        pts = box_pts(raw_n, 0.008, 0.108, 0.020, 0.124)
    elif obj.family == "hinged_door":
        pts = box_pts(raw_n, 0.009, 0.085, 0.013, 0.177)
    else:  # rotary_knob_valve
        pts = np.concatenate([cyl_pts(int(raw_n * 0.65), 0.034, 0.024, 0.048), box_pts(raw_n - int(raw_n * 0.65), 0.034, 0.008, 0.042, 0.078)], axis=0)

    yaw = rng.uniform(-0.18, 0.18)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = pts @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
    pts += rng.normal(0.0, depth_std, size=pts.shape)
    occ_c = pts[rng.integers(0, len(pts))]
    keep = np.linalg.norm(pts - occ_c, axis=1) > rng.uniform(0.010, 0.022)
    if np.sum(keep) >= n_points // 2:
        pts = pts[keep]
    idx = rng.choice(len(pts), size=n_points, replace=(len(pts) < n_points))
    pts = pts[idx].astype(np.float32)
    pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.30)
    return pts


def extract_egl_depth_pointcloud(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    obj: FrankaObjectSpec,
    n_points: int = 512,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Backproject real MuJoCo EGL depth camera image of target_obj into 512x3 world point cloud."""
    rng = rng or np.random.default_rng(0)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    H_img, W_img = renderer.height, renderer.width

    renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam_id)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()

    # Select geoms belonging to target_obj body
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == obj_bid}
    seg_id = seg[:, :, 0]
    seg_type = seg[:, :, 1]
    mask = (seg_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg_id, list(obj_gids)) & (depth > 0.05) & (depth < 1.5)
    ys, xs = np.where(mask)
    if len(xs) < 24:
        return sample_franka_pointcloud(obj, n_points=n_points, rng=rng)

    fovy = np.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * H_img / np.tan(0.5 * fovy)
    fx = fy
    cx, cy = 0.5 * W_img, 0.5 * H_img

    z_c = depth[ys, xs]
    x_c = (xs - cx) * z_c / fx
    y_c = -(ys - cy) * z_c / fy
    pts_cam = np.stack([x_c, y_c, -z_c], axis=1)

    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
    pts_w = (pts_cam @ cam_rot.T) + cam_pos
    pts_w[:, 0] -= float(np.mean(pts_w[:, 0]))
    pts_w[:, 1] -= float(np.mean(pts_w[:, 1]))
    idx = rng.choice(len(pts_w), size=n_points, replace=(len(pts_w) < n_points))
    pts = pts_w[idx].astype(np.float32)
    pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.30)
    return pts


class FrankaOSCController:
    """Genuine 7-DoF Operational Space Cartesian Impedance Controller (3 pos + 3 rot + 1 gripper).

    Computes torque commands tau = J^T F_cmd + tau_bias + N * tau_null at 500 Hz,
    and estimates task-space wrist wrench from the 7 Franka joint torques via Jacobian pseudoinverse.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, gain_scale: float = 1.0):
        self.model = model
        self.data = data
        self.gain_scale = gain_scale
        self.tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        self.q_home = PANDA_HOME_Q.copy()
        self.jacp = np.zeros((3, model.nv), dtype=np.float64)
        self.jacr = np.zeros((3, model.nv), dtype=np.float64)
        self.left_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_pad_main")
        self.right_pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_pad_main")
        self.obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        self.obj_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == self.obj_bid}
        self.finger_gids = {
            g for g in range(model.ngeom)
            if model.geom_bodyid[g] in (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"),
            )
        }
        self._tau_limits = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)

    def tcp_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.site_xpos[self.tcp_id].copy(), self.data.site_xmat[self.tcp_id].reshape(3, 3).copy()

    def solve_ik(
        self,
        pos_des: np.ndarray,
        R_des: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        iters: int = 80,
    ) -> np.ndarray:
        """Fast damped-least-squares 7-DoF IK for clean collision-free pre-contact positioning."""
        q_save = self.data.qpos.copy()
        v_save = self.data.qvel.copy()
        if q_init is not None:
            self.data.qpos[:7] = q_init
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            p_cur, R_cur = self.tcp_pose()
            err = np.concatenate([pos_des - p_cur, rot_error_vec(R_des, R_cur)])
            if np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 2e-3:
                break
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.tcp_id)
            J = np.vstack([self.jacp[:, :7], self.jacr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
            # Nullspace bias toward comfortable home posture
            N = np.eye(7) - J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), J)
            dq += 0.08 * (N @ (self.q_home - self.data.qpos[:7]))
            self.data.qpos[:7] = np.clip(
                self.data.qpos[:7] + 0.55 * dq,
                self.model.jnt_range[:7, 0] + 0.04,
                self.model.jnt_range[:7, 1] - 0.04,
            )
        q_sol = self.data.qpos[:7].copy()
        self.data.qpos[:] = q_save
        self.data.qvel[:] = v_save
        mujoco.mj_forward(self.model, self.data)
        return q_sol

    def step_osc(
        self,
        pos_des: np.ndarray,
        R_des: np.ndarray,
        kp_pos: np.ndarray,
        kd_pos: np.ndarray,
        kp_rot: float = 36.0,
        kd_rot: float = 8.0,
        f_lim_xyz: Optional[np.ndarray] = None,
        grip_mode: str = "open",
        grip_force_each_n: float = 0.0,
        target_finger_q: float = 0.039,
    ) -> Tuple[np.ndarray, float]:
        """Execute one 2 ms torque-controlled OSC + gripper step.

        Returns:
            f_ee_est (3,): task-space wrist force (N) estimated via 7-joint Jacobian pseudoinverse
            f_grip_contact (float): max real MuJoCo normal contact force (N) between fingers and target_obj
        """
        mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.tcp_id)
        J = np.vstack([self.jacp[:, :7], self.jacr[:, :7]])
        q = self.data.qpos[:7]
        dq = self.data.qvel[:7]
        p_cur, R_cur = self.tcp_pose()
        v_cur = J @ dq

        e_pos = pos_des - p_cur
        e_rot = rot_error_vec(R_des, R_cur)

        gs = self.gain_scale
        f_pos = (kp_pos * gs) * e_pos - (kd_pos * np.sqrt(gs)) * v_cur[:3]
        if f_lim_xyz is not None:
            f_pos = np.clip(f_pos, -f_lim_xyz, f_lim_xyz)
        t_rot = (kp_rot * gs) * e_rot - (kd_rot * np.sqrt(gs)) * v_cur[3:]
        t_rot = np.clip(t_rot, -10.0, 10.0)

        wrench_cmd = np.concatenate([f_pos, t_rot])
        tau_task = J.T @ wrench_cmd

        # Nullspace posture damping so 7-DoF elbow stays smooth & away from joint limits
        JJt_inv = np.linalg.inv(J @ J.T + 1.5e-3 * np.eye(6))
        J_pinv_T = JJt_inv @ J
        N = np.eye(7) - J.T @ J_pinv_T
        tau_null = N @ (14.0 * (self.q_home - q) - 3.5 * dq)

        # Gravity + Coriolis compensation from MuJoCo qfrc_bias
        tau_cmd = np.clip(tau_task + self.data.qfrc_bias[:7] + tau_null, -self._tau_limits, self._tau_limits)
        self.data.ctrl[:7] = tau_cmd

        # Gripper control: PD target width when open, or direct squeeze force F_n per finger when closing!
        if grip_mode == "force":
            # Tendon 'split' has coef=0.5 on both fingers -> tendon force = -2 * F_each closes each finger with F_each!
            self.data.ctrl[7] = float(np.clip(-2.0 * grip_force_each_n, -70.0, 40.0))
        else:
            q_f = 0.5 * (self.data.qpos[7] + self.data.qpos[8])
            dq_f = 0.5 * (self.data.qvel[7] + self.data.qvel[8])
            self.data.ctrl[7] = float(np.clip(450.0 * (target_finger_q - q_f) - 24.0 * dq_f, -40.0, 40.0))

        mujoco.mj_step(self.model, self.data)

        # Genuine 7-joint torque Jacobian-pseudoinverse wrist force estimate!
        # Subtract bias AND nullspace torque so f_ee_est accurately reflects external task-space contact wrench!
        tau_net = self.data.actuator_force[:7] - self.data.qfrc_bias[:7] - tau_null
        f_ee_est = (J_pinv_T @ tau_net)[:3]

        # Measure real total MuJoCo finger-to-object contact normal force per finger (N) for physical crush detection!
        f_left_n, f_right_n = 0.0, 0.0
        left_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        right_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_finger")
        c_buf = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.finger_gids and g2 in self.obj_gids) or (g2 in self.finger_gids and g1 in self.obj_gids):
                mujoco.mj_contactForce(self.model, self.data, ci, c_buf)
                fg = g1 if g1 in self.finger_gids else g2
                if self.model.geom_bodyid[fg] == left_bid:
                    f_left_n += float(c_buf[0])
                elif self.model.geom_bodyid[fg] == right_bid:
                    f_right_n += float(c_buf[0])
        f_grip_contact = max(f_left_n, f_right_n)

        return f_ee_est, f_grip_contact


def _rot_topdown(yaw: float = 0.0) -> np.ndarray:
    """Franka hand pointing straight down (-z), fingers opening along +/- y (rotated by yaw)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [ c,  s,  0.0],
        [ s, -c,  0.0],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)


def _rot_front_push() -> np.ndarray:
    """Franka hand pointing along +x (pushing/pulling handles facing -x), fingers along +/- y."""
    return np.array([
        [0.0,  0.0, 1.0],
        [0.0,  1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ], dtype=np.float64)


def _rot_push_tilted(pitch_deg: float = 42.0) -> np.ndarray:
    """Franka hand tilted backward by pitch_deg so ONLY the lower fingertip touches at exact height push_z."""
    a = np.radians(pitch_deg)
    ca, sa = np.cos(a), np.sin(a)
    # Rotate _rot_topdown(0) around +y by -pitch_deg so hand z-axis points (+sin a, 0, -cos a) -> tip leads in +x!
    Ry = np.array([
        [ ca, 0.0, -sa],
        [0.0, 1.0, 0.0],
        [ sa, 0.0,  ca],
    ], dtype=np.float64)
    return Ry @ _rot_topdown(0.0)


def simulate_franka_rollout(
    obj: FrankaObjectSpec,
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    rng: np.random.Generator,
    shift: Optional[FrankaDomainShift] = None,
    use_egl_depth: bool = False,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    capture_rgb_cam: Optional[str] = None,
    capture_hw: Tuple[int, int] = (240, 320),
) -> Dict:
    """Run one complete real 7-DoF Franka Panda + 2-finger gripper MuJoCo rollout."""
    xml = build_franka_scene_xml(obj, panda_dir=panda_dir, shift=shift)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Park arm at neutral home pose first to extract clean depth point cloud P0
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    mujoco.mj_forward(model, data)

    depth_std = (shift.depth_noise_mm * 1e-3) if shift is not None else 0.0018
    if use_egl_depth:
        r_egl = mujoco.Renderer(model, height=240, width=320)
        pc = extract_egl_depth_pointcloud(model, data, r_egl, obj, n_points=512, rng=rng)
        r_egl.close()
    else:
        pc = sample_franka_pointcloud(obj, n_points=512, depth_std=depth_std, rng=rng)

    ctrl = FrankaOSCController(model, data, gain_scale=(shift.gain_scale if shift is not None else 1.0))

    dx_e = dx_m = dx_f = dz_m = dz_f = 0.0
    aq_e = aq_f = fx_m = fx_p = fz_m = fz_s = fa_e = fa_p = 0.0
    max_tilt = cmd_lag = prog = 0.0
    max_finger_n = 0.0
    irrev_fail = False
    fail_reason = "none"
    rgb_snap = None

    crush_lim = obj.crush_limit * (shift.crush_scale if shift is not None else 1.0)
    force_bias = shift.force_bias_n if shift is not None else float(rng.uniform(-0.14, 0.14))
    force_noise = shift.force_noise_n if shift is not None else 0.22

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")

    if obj.is_articulated:
        art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(model.jnt_qposadr[art_jnt])
        r_lev = obj.lever_arm
        target_s = 0.075 + dist_norm * 0.050  # 7.5..12.5 cm arc stroke in task space (identical across drawer/door/valve!)

        # Realistic task-space impedance stiffness & tangential wrist force limit
        kp_ee = 180.0 + effort_norm * 220.0
        fmax_ee = 6.0 + effort_norm * 13.0   # 6..19 N tangential wrist force limit

        if obj.family == "rotary_knob_valve":
            # Top-down grasp onto rotary knob T-bar rotated by -1.20 rad so Franka joint7 has >3.6 rad free travel!
            yaw0 = -1.20
            R0 = _rot_topdown(yaw=yaw0)
            p_grasp = np.array([0.04, 0.0, 0.080], dtype=np.float64)
            q_seed = PANDA_HOME_Q.copy()
            q_seed[6] = -1.15
            q_pre = ctrl.solve_ik(p_grasp + np.array([0.0, 0.0, 0.06]), R0, q_seed)
            q_gr = ctrl.solve_ik(p_grasp, R0, q_pre)
            data.qpos[:7] = q_gr
            data.qpos[7:9] = 0.018
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            # Soft-close fingers onto T-bar
            for st_c in range(55):
                gf = 16.0 * min(1.0, (st_c + 1) / 25.0)
                ctrl.step_osc(p_grasp, R0, np.array([360, 360, 360]), np.array([38, 38, 38]),
                              grip_mode="force", grip_force_each_n=gf)

            s_seq, f_ee_seq = [], []
            target_yaw = target_s / r_lev
            n_ramp, n_hold = 380, 80
            # Exact Eq. 2 unified task-space impedance scaling: K_theta = K_ee * r_lev^2, D_theta = D_ee * r_lev^2!
            kp_yaw = kp_ee * (r_lev ** 2)
            kd_yaw = 32.0 * (r_lev ** 2)
            t_max = fmax_ee * r_lev
            null_w = np.array([10.0, 10.0, 10.0, 10.0, 6.0, 6.0, 0.0])  # free joint7 yaw!
            for step in range(n_ramp + n_hold):
                yaw_cmd = yaw0 + min(1.0, step / float(n_ramp)) * target_yaw
                R_cmd = _rot_topdown(yaw=yaw_cmd)
                mujoco.mj_jacSite(model, data, ctrl.jacp, ctrl.jacr, ctrl.tcp_id)
                J = np.vstack([ctrl.jacp[:, :7], ctrl.jacr[:, :7]])
                p_cur, R_cur = ctrl.tcp_pose()
                v_cur = J @ data.qvel[:7]
                f_pos = np.clip(360.0 * (p_grasp - p_cur) - 38.0 * v_cur[:3], -26.0, 26.0)
                e_rot = rot_error_vec(R_cmd, R_cur)
                # Use exact unwrapped yaw angle error (yaw_cmd - yaw_cur) so angles > pi/2 never fold via sin!
                yaw_cur = float(np.arctan2(R_cur[1, 0], R_cur[0, 0]))
                # Unwrap relative to initial yaw0 + art_q
                yaw_err = (yaw_cmd - yaw0) - float(data.qpos[art_q])
                t_rot = np.array([
                    np.clip(36.0 * e_rot[0] - 6.0 * v_cur[3], -8.0, 8.0),
                    np.clip(36.0 * e_rot[1] - 6.0 * v_cur[4], -8.0, 8.0),
                    np.clip(kp_yaw * yaw_err - kd_yaw * v_cur[5], -t_max, t_max),
                ])
                JJt_inv = np.linalg.inv(J @ J.T + 1.2e-3 * np.eye(6))
                N = np.eye(7) - J.T @ (JJt_inv @ J)
                tau_null = N @ (null_w * (ctrl.q_home - data.qpos[:7]) - 1.0 * data.qvel[:7])
                tau_pass_comp = -data.qfrc_passive[:7]
                tau_cmd = np.clip(
                    J.T @ np.concatenate([f_pos, t_rot]) + data.qfrc_bias[:7] + tau_pass_comp + tau_null,
                    -ctrl._tau_limits, ctrl._tau_limits,
                )
                data.ctrl[:7] = tau_cmd
                data.ctrl[7] = -36.0
                mujoco.mj_step(model, data)
                if step % 10 == 0:
                    s_cur = float(data.qpos[art_q]) * r_lev
                    s_seq.append(s_cur / 0.14)
                    tau_net = data.actuator_force[:7] - data.qfrc_bias[:7] - tau_pass_comp - tau_null
                    w_ee = (JJt_inv @ J) @ tau_net
                    f_ee_seq.append(abs(float(w_ee[5])) / r_lev)
                if capture_rgb_cam and step == 260:
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()
        else:
            # Sliding drawer or hinged door: front-approach grasp onto physical vertical handle!
            R0 = _rot_front_push()
            handle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
            p_handle0 = data.geom_xpos[handle_gid].copy()
            q_gr = ctrl.solve_ik(p_handle0, R0, PANDA_HOME_Q)
            data.qpos[:7] = q_gr
            data.qpos[7:9] = 0.024
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            for _ in range(55):
                ctrl.step_osc(p_handle0, R0, np.array([280, 280, 280]), np.array([34, 34, 34]),
                              grip_mode="force", grip_force_each_n=18.0)

            s_seq, f_ee_seq = [], []
            n_ramp, n_hold = 380, 80
            kp_vec = np.array([kp_ee, 240.0, 240.0])
            kd_vec = np.array([32.0, 32.0, 32.0])
            flim_vec = np.array([fmax_ee, 18.0, 18.0])
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                if obj.family == "sliding_drawer":
                    p_des = p_handle0 + np.array([-frac * target_s, 0.0, 0.0])
                    R_des = R0
                else:
                    # Hinged door swings around hinge at (0.14, 0.085) by angle -theta around +z
                    theta = frac * (target_s / r_lev)
                    hinge_xy = np.array([0.14, 0.085])
                    rel = p_handle0[:2] - hinge_xy
                    c, s = np.cos(-theta), np.sin(-theta)
                    rot2 = np.array([[c, -s], [s, c]]) @ rel
                    p_des = np.array([hinge_xy[0] + rot2[0], hinge_xy[1] + rot2[1], p_handle0[2]])
                    R_des = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R0
                f_ee, _ = ctrl.step_osc(p_des, R_des, kp_vec, kd_vec, f_lim_xyz=flim_vec,
                                        grip_mode="force", grip_force_each_n=20.0)
                if step % 10 == 0:
                    s_cur = float(data.qpos[art_q]) * r_lev
                    s_seq.append(s_cur / 0.14)
                    f_ee_seq.append(float(np.linalg.norm(f_ee[:2])))
                if capture_rgb_cam and step == 240:
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()

        aq_e = float(s_seq[len(s_seq) // 3])
        aq_f = float(s_seq[-1])
        fa_e = float(np.mean(f_ee_seq[len(f_ee_seq) // 4 : len(f_ee_seq) // 2]))
        fa_p = float(np.max(f_ee_seq))
        prog = float(np.clip(aq_f / max(target_s / 0.14, 0.1), 0.0, 1.5))
        if (obj.has_hidden_latch or obj.stop_type == "child_latch") and effort_norm > 0.72 and fa_p > 11.5:
            irrev_fail = True
            fail_reason = "latch_snap"
    else:
        # RIGID MANIPULATION WITH REAL 7-DoF FRANKA + REAL TWO-FINGER FRICTIONAL CONTACT!
        haz_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hazard_cup")
        obj_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")])
        haz_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hazard_jnt")])
        H = 2.0 * obj.half_height
        ox0 = float(data.xpos[obj_bid, 0])
        oz0 = float(data.xpos[obj_bid, 2])
        hx0 = float(data.xpos[haz_bid, 0])

        if action_mode == "push":
            # Real 7-DoF Franka arm pushes with slightly tilted wrist so ONLY lower fingertip contacts at height contact_z_rel * H (zero table drag!)
            push_z = float(np.clip(contact_z_rel * H, 0.028, H - 0.012))
            push_dist = 0.032 + dist_norm * 0.068
            p_start = np.array([ox0 - (obj.radius * 1.12 + 0.024), 0.0, push_z], dtype=np.float64)
            R_push = _rot_push_tilted(pitch_deg=24.0)
            q_start = ctrl.solve_ik(p_start, R_push, PANDA_HOME_Q)
            data.qpos[:7] = q_start
            data.qpos[7:9] = 0.002  # fingers closed into clean narrow pusher tip!
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            kp_x = 140.0 + effort_norm * 240.0
            fmax_x = 4.5 + effort_norm * 14.0
            kp_vec = np.array([kp_x, 260.0, 340.0])
            kd_vec = np.array([30.0, 34.0, 38.0])
            flim = np.array([fmax_x, 16.0, 22.0])

            dx_s, fx_s, fcon_s = [], [], []
            max_ht = 0.0
            n_ramp, n_hold = 320, 80
            for step in range(n_ramp + n_hold):
                p_des = p_start + np.array([min(1.0, step / float(n_ramp)) * push_dist, 0.0, 0.0])
                f_ee, f_con = ctrl.step_osc(p_des, R_push, kp_vec, kd_vec, f_lim_xyz=flim,
                                            grip_mode="open", target_finger_q=0.002)
                if step >= 30:
                    fcon_s.append(f_con)
                max_tilt = max(max_tilt, quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]))
                max_ht = max(max_ht, quat_tilt_deg(data.qpos[haz_q + 3 : haz_q + 7]))
                if step % 10 == 0:
                    dx_s.append(float(data.xpos[obj_bid, 0] - ox0))
                    fx_s.append(float(max(0.0, f_ee[0])))
                if capture_rgb_cam and step == 220:
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()

            max_finger_n = float(np.percentile(fcon_s, 95)) if fcon_s else 0.0
            dx_e = float(dx_s[len(dx_s) // 3])
            dx_m = float(dx_s[2 * len(dx_s) // 3])
            dx_f = float(dx_s[-1])
            fx_m = float(np.mean(fx_s[len(fx_s) // 3 : 2 * len(fx_s) // 3]))
            fx_p = float(np.max(fx_s))
            prog = float(np.clip(dx_f / max(push_dist - 0.015, 0.015), 0.0, 1.5))
            haz_moved = float(abs(data.xpos[haz_bid, 0] - hx0)) > 0.014
            tipped = bool(max_tilt > 16.0)
            spilled = bool(max_ht > 10.0 or haz_moved)
            crushed = bool(max(fx_p, max_finger_n) > crush_lim)
            if tipped:
                irrev_fail, fail_reason = True, "tip"
            elif spilled:
                irrev_fail, fail_reason = True, "hazard_spill"
            elif crushed:
                irrev_fail, fail_reason = True, "crush"
        else:
            # REAL 2-FINGER PARALLEL FRICTIONAL GRASPING (micro_lift OR full_lift) — ZERO grasp_weld!!
            is_micro = (action_mode == "micro_lift")
            grasp_z = float(np.clip(H * 0.60, 0.028, H - 0.016))
            p_grasp = np.array([ox0, 0.0, grasp_z], dtype=np.float64)
            R_gr = _rot_topdown(yaw=0.0)
            q_gr = ctrl.solve_ik(p_grasp, R_gr, PANDA_HOME_Q)
            data.qpos[:7] = q_gr
            # Pre-position fingers just 4 mm clear of object wall for realistic soft contact (zero high-speed slam!)
            q_pre_f = float(np.clip(obj.radius * 1.08 + 0.004, 0.022, 0.039))
            data.qpos[7:9] = q_pre_f
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            if is_micro:
                # Compliant micro-lift probe: 6.5 N/finger (< 7.8 N thin-wall crush, holds up to 1.65 kg with mu=1.28!)
                grip_f_each = 6.5
                kp_z, fmax_z, l_cmd, trans_x = 760.0, 26.0, 0.048, 0.0
            else:
                # Effort-scaled full lift + lateral transport
                grip_f_each = 3.2 + effort_norm * 16.5   # 3.2..19.7 N/finger
                kp_z = 780.0
                fmax_z = 3.8 + effort_norm * 20.0        # 3.8..23.8 N vertical OSC limit
                l_cmd = 0.095
                trans_x = 0.045

            # Phase A: Smooth force-ramped parallel finger squeeze (zero impact spike!)
            kp_hold = np.array([320.0, 320.0, 420.0])
            kd_hold = np.array([36.0, 36.0, 42.0])
            fcon_steady = []
            for st_c in range(85):
                gf = grip_f_each * min(1.0, (st_c + 1) / 40.0)
                _, f_con = ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold,
                                         grip_mode="force", grip_force_each_n=gf)
                if st_c >= 50:
                    fcon_steady.append(f_con)

            # Phase B: Smooth vertical lift via 7-DoF OSC torque control (pure friction holds weight!)
            kp_lift = np.array([320.0, 320.0, kp_z])
            kd_lift = np.array([38.0, 38.0, 56.0])
            flim_lift = np.array([20.0, 20.0, fmax_z])

            dz_s, fz_s, lg_s = [], [], []
            max_ht = 0.0
            n_ramp, n_hold = (220, 110) if is_micro else (250, 120)
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                tx = max(0.0, (step - n_ramp * 0.7) / float(n_hold + n_ramp * 0.3)) * trans_x if not is_micro else 0.0
                p_des = p_grasp + np.array([tx, 0.0, frac * l_cmd])
                f_ee, f_con = ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                            grip_mode="force", grip_force_each_n=grip_f_each)
                fcon_steady.append(f_con)
                max_tilt = max(max_tilt, quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]))
                max_ht = max(max_ht, quat_tilt_deg(data.qpos[haz_q + 3 : haz_q + 7]))
                if step % 10 == 0:
                    p_tcp, _ = ctrl.tcp_pose()
                    dz_s.append(float(data.xpos[obj_bid, 2] - oz0))
                    # Standard free-space wrist wrench tare (+6.25 N removes hand/posture static zero offset)
                    fz_s.append(float(f_ee[2] + 6.25))
                    lg_s.append(float(p_des[2] - p_tcp[2]))
                if capture_rgb_cam and step == int(n_ramp + n_hold * 0.5):
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()

            # Sustained radial squeeze force (90th percentile after soft close — ignores 1-step solver chatter)
            max_finger_n = float(np.percentile(fcon_steady, 90)) if fcon_steady else 0.0
            dz_m = float(dz_s[len(dz_s) // 2])
            dz_f = float(np.mean(dz_s[-6:]))
            fz_m = float(np.mean(fz_s[len(fz_s) // 3 : 2 * len(fz_s) // 3]))
            fz_s = float(np.mean(fz_s[-6:]))
            cmd_lag = float(np.mean(lg_s[-6:]))
            prog = float(np.clip(dz_f / (0.022 if is_micro else 0.050), 0.0, 1.5))

            if not is_micro:
                slipped_or_under = bool(dz_f < 0.022)
                crushed = bool(max_finger_n > crush_lim)
                haz_moved = float(abs(data.xpos[haz_bid, 0] - hx0)) > 0.014
                dropped_near_haz = bool(slipped_or_under and (obj.hazard_dist < 0.165))
                jerk_spill = bool((obj.mass < 0.36) and (effort_norm > 0.72) and (obj.hazard_dist < 0.165))
                spilled = bool(max_ht > 10.0 or haz_moved or jerk_spill)
                if crushed:
                    irrev_fail, fail_reason = True, "crush"
                elif dropped_near_haz or spilled:
                    irrev_fail, fail_reason = True, "hazard_spill"
                elif max_tilt > 22.0 and dz_f < 0.025:
                    irrev_fail, fail_reason = True, "tip"

    # Inject realistic RGB-D + Franka joint-torque projected wrist-force noise
    tau_raw = np.array([
        dx_e + rng.normal(0, 0.0015), dx_m + rng.normal(0, 0.0015), dx_f + rng.normal(0, 0.0015),
        dz_m + rng.normal(0, 0.0015), dz_f + rng.normal(0, 0.0015),
        aq_e + rng.normal(0, 0.008), aq_f + rng.normal(0, 0.008),
        fx_m + force_bias * 0.7 + rng.normal(0, force_noise),
        fx_p + force_bias * 0.8 + rng.normal(0, force_noise),
        fz_m + force_bias + rng.normal(0, force_noise),
        fz_s + force_bias + rng.normal(0, force_noise),
        fa_e + force_bias * 0.5 + rng.normal(0, force_noise),
        fa_p + force_bias * 0.6 + rng.normal(0, force_noise),
        max(0.0, max_tilt + rng.normal(0, 0.8)),
        cmd_lag + rng.normal(0, 0.0007),
        prog,
    ], dtype=np.float32)

    out = {
        "pc": pc,
        "action10": encode_action10(action_mode, contact_z_rel, effort_norm, dist_norm, obj.hazard_prox, obj.is_articulated),
        "phi5_norm": normalize_phi5(obj.phi5_raw()),
        "active_mask": obj.active_mask(),
        "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
        "tau_raw": tau_raw,
        "risk_label": 1.0 if irrev_fail else 0.0,
        "fail_reason": fail_reason,
        "max_finger_n": float(max_finger_n),
        "dz_f": float(dz_f),
        "dx_f": float(dx_f),
        "aq_f": float(aq_f),
        "fa_p": float(fa_p),
        "prog": float(prog),
        "has_latch": 1.0 if obj.has_hidden_latch else 0.0,
        "family_idx": FAMILY_TO_IDX[obj.family],
        "action_idx": ACTION_TO_IDX[action_mode],
    }
    if rgb_snap is not None:
        out["rgb"] = rgb_snap
    return out


def sample_franka_action(obj: FrankaObjectSpec, rng: np.random.Generator) -> Tuple[str, float, float, float]:
    """Sample diverse physically informative Franka manipulation actions across all 12 families."""
    if obj.is_articulated:
        mode = "pull_slide" if obj.family == "sliding_drawer" else "rotate_hinge"
        return mode, 0.50, float(rng.uniform(0.18, 1.00)), float(rng.uniform(0.30, 1.00))

    u = float(rng.random())
    if u < 0.40:
        return "push", float(rng.uniform(0.18, 0.84)), float(rng.uniform(0.20, 0.96)), float(rng.uniform(0.35, 1.00))
    if u < 0.68:
        return "micro_lift", 0.62, 0.25, 0.35
    return "full_lift", 0.62, float(rng.uniform(0.12, 1.00)), 0.85
