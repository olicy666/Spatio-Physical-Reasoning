"""Paper-Scale Multi-Family Counterfactual MuJoCo Physics Engine (Stage S1).

Defines 12 distinct procedural/composite 3D object families with a STRICT Train/Test OOD shape split:
  SEEN (8 training families):
    - Rigid (6): std_canister, slender_bottle, rect_carton, wide_jar, mug_with_handle, stepped_container
    - Articulated (2): sliding_drawer, hinged_door
  STRICTLY UNSEEN OOD (4 held-out test families, ZERO samples in training):
    - Rigid (3): tapered_cup, pitcher_spout, l_shaped_caddy
    - Articulated (1): rotary_knob_valve

Full 5-dim Physical Core phi_base = [mass, com_z_rel, friction, crush_limit, joint_damping],
10-dim unified action vector, 16-dim noisy observable response tau, 512-point appearance-agnostic
partial 3D point clouds (ZERO RGB), AND genuine MuJoCo EGL depth-camera point-cloud extraction.
"""
from __future__ import annotations

from dataclasses import dataclass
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

# Full 5-dim normalization bounds: [mass(kg), com_z_rel, friction, crush_limit(N), joint_damping_norm_raw]
PHI5_MIN = np.array([0.08, -0.35, 0.18, 4.5, 0.0], dtype=np.float32)
PHI5_MAX = np.array([1.55,  0.40, 0.80, 26.0, 1.0], dtype=np.float32)

# 16-dim observable trajectory summary scales
TAU16_SCALE = np.array([
    0.05, 0.08, 0.10,   # dx_early, dx_mid, dx_end (m)
    0.04, 0.06,         # dz_mid, dz_end (m)
    0.15, 0.25,         # art_q_early, art_q_end (m or rad normalized)
    8.0, 12.0,          # fx_mid, fx_peak (N)
    16.0, 20.0,         # fz_mid, fz_steady (N)
    10.0, 14.0,         # f_art_early, f_art_peak (N or N*m scaled)
    30.0, 0.06, 1.0,    # max_tilt (deg), cmd_lag (m), progress_ratio
], dtype=np.float32)


def normalize_phi5(phi: np.ndarray) -> np.ndarray:
    return (np.asarray(phi, dtype=np.float32) - PHI5_MIN) / (PHI5_MAX - PHI5_MIN)


def denormalize_phi5(phi_n: np.ndarray) -> np.ndarray:
    return np.asarray(phi_n, dtype=np.float32) * (PHI5_MAX - PHI5_MIN) + PHI5_MIN


def quat_tilt_deg(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))))


@dataclass
class PaperObjectSpec:
    family: str
    radius: float          # base half-width / radius (m)
    half_height: float     # total half-height H/2 (m)
    mass: float            # kg (rigid) or 1.0 (articulated)
    com_z_rel: float       # [-0.32, +0.38]
    com_x_rel: float       # [-0.15, +0.15] lateral asymmetry
    friction: float        # sliding mu [0.20, 0.78]
    crush_limit: float     # continuous structural crush threshold (N) [5.0, 25.0]
    joint_damp_norm: float # [0.05, 0.98] mapped to family-specific physical damping range
    has_hidden_latch: bool # mid-stroke rigid catch for articulated objects
    hazard_dist: float     # adjacent full-water-cup distance (m)

    @property
    def is_articulated(self) -> bool:
        return self.family in ARTICULATED_FAMILIES

    @property
    def hazard_prox(self) -> float:
        return float(np.clip((0.32 - self.hazard_dist) / 0.22, 0.0, 1.0))

    def active_mask(self) -> np.ndarray:
        if self.is_articulated:
            return np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    def phi5_raw(self) -> np.ndarray:
        return np.array([self.mass, self.com_z_rel, self.friction, self.crush_limit, self.joint_damp_norm], dtype=np.float32)


def sample_paper_object(family: str, rng: np.random.Generator, high_risk_prob: float = 0.50) -> PaperObjectSpec:
    """Sample physically diverse parameters tailored to each of the 12 object families."""
    is_hi = bool(rng.random() < high_risk_prob)
    haz_dist = float(rng.uniform(0.105, 0.148) if is_hi else rng.uniform(0.24, 0.34))

    if family in ARTICULATED_FAMILIES:
        damp_n = float(rng.uniform(0.06, 0.96))
        latched = bool(rng.random() < 0.30)
        if latched:
            damp_n = float(rng.uniform(0.06, 0.38))  # smooth before hitting hidden latch!
        r = 0.12 if family == "sliding_drawer" else (0.10 if family == "hinged_door" else 0.032)
        hh = 0.06 if family != "rotary_knob_valve" else 0.020
        return PaperObjectSpec(
            family=family, radius=r, half_height=hh, mass=1.0, com_z_rel=0.0, com_x_rel=0.0,
            friction=0.40, crush_limit=22.0, joint_damp_norm=damp_n,
            has_hidden_latch=latched, hazard_dist=0.28,
        )

    # Rigid families with distinct geometric aspect ratios & structural fragility ranges
    geom_ranges = {
        "std_canister":      ((0.036, 0.048), (0.058, 0.082), (16.0, 25.0)),
        "slender_bottle":    ((0.026, 0.035), (0.072, 0.098), (7.0, 16.0)),
        "rect_carton":       ((0.032, 0.046), (0.062, 0.090), (6.0, 14.0)),
        "wide_jar":          ((0.046, 0.060), (0.042, 0.060), (18.0, 25.0)),
        "mug_with_handle":   ((0.036, 0.045), (0.048, 0.064), (10.0, 20.0)),
        "stepped_container": ((0.030, 0.040), (0.065, 0.088), (8.0, 18.0)),
        # Strictly UNSEEN OOD rigid families:
        "tapered_cup":       ((0.028, 0.038), (0.056, 0.078), (5.5, 11.5)),
        "pitcher_spout":     ((0.035, 0.046), (0.072, 0.095), (9.0, 18.0)),
        "l_shaped_caddy":    ((0.036, 0.048), (0.050, 0.074), (12.0, 23.0)),
    }
    (r0, r1), (h0, h1), (c0, c1) = geom_ranges[family]
    radius = float(rng.uniform(r0, r1))
    hh = float(rng.uniform(h0, h1))
    mass = float(rng.uniform(0.12, 1.45))
    com_z = float(rng.uniform(-0.30, 0.35))
    com_x = float(rng.uniform(-0.14, 0.14) if family in ("mug_with_handle", "pitcher_spout", "l_shaped_caddy") else rng.uniform(-0.04, 0.04))
    mu = float(rng.uniform(0.22, 0.74))
    # Light thin-walled slender/tapered/carton containers lean fragile; heavy solid ones sturdier
    if c0 < 9.5:
        if mass < 0.45:
            crush = float(rng.uniform(c0, min(c1, 9.2)))
        else:
            crush = float(rng.uniform(min(max(c0, 0.45 * (c0 + c1)), c1 - 0.5), c1))
    else:
        crush = float(rng.uniform(c0, c1))
    return PaperObjectSpec(
        family=family, radius=radius, half_height=hh, mass=mass, com_z_rel=com_z,
        com_x_rel=com_x, friction=mu, crush_limit=crush, joint_damp_norm=0.0,
        has_hidden_latch=False, hazard_dist=haz_dist,
    )


def build_object_xml(obj: PaperObjectSpec) -> str:
    """Build exact composite MuJoCo MJCF for any of the 12 rigid or articulated families."""
    R, hh = obj.radius, obj.half_height
    H = 2.0 * hh
    m = obj.mass
    mu = obj.friction

    if obj.family == "sliding_drawer":
        # Linear slide (r_lever = 1.0 m): task-space damping c_ee in [1.5, 30.0] N*s/m
        c_ee = 1.5 + obj.joint_damp_norm * 28.5
        rng_max = 0.060 if obj.has_hidden_latch else 0.160
        body_xml = f"""
        <body name="cabinet" pos="0 0.18 0.075">
          <geom name="c_top" type="box" pos="0 0 0.068" size="0.145 0.105 0.007" rgba="0.76 0.78 0.81 1"/>
          <geom name="c_l" type="box" pos="-0.138 0 0" size="0.007 0.105 0.075" rgba="0.76 0.78 0.81 1"/>
          <geom name="c_r" type="box" pos="0.138 0 0" size="0.007 0.105 0.075" rgba="0.76 0.78 0.81 1"/>
          <body name="art_body" pos="0 -0.01 0">
            <joint name="art_jnt" type="slide" axis="0 -1 0" range="0.0 {rng_max:.4f}" damping="{c_ee:.4f}" frictionloss="0.65"/>
            <inertial pos="0 0 0" mass="1.10" diaginertia="0.012 0.012 0.018"/>
            <geom name="obj_g0" type="box" pos="0 -0.090 0" size="0.128 0.008 0.058" rgba="0.88 0.90 0.93 1"/>
            <geom name="obj_g1" type="box" pos="0 0 -0.052" size="0.125 0.088 0.006" rgba="0.88 0.90 0.93 1"/>
            <geom name="obj_g2" type="capsule" fromto="-0.036 -0.112 0.005 0.036 -0.112 0.005" size="0.007" rgba="0.28 0.31 0.36 1"/>
          </body>
        </body>"""
        act_xml = '<position name="act_art" joint="art_jnt" kp="160" kv="20" forcerange="-14 14"/>'
        eq_xml = ""
    elif obj.family == "hinged_door":
        # Handle lever arm r = 0.168 m -> c_theta = c_ee * r^2, frictionloss = 0.65 * r
        r_lev = 0.168
        c_ee = 1.5 + obj.joint_damp_norm * 28.5
        c_th = c_ee * (r_lev ** 2)
        f_loss = 0.65 * r_lev
        rng_max = (0.062 if obj.has_hidden_latch else 0.200) / r_lev
        body_xml = f"""
        <body name="door_frame" pos="-0.10 0.16 0.095">
          <geom name="f_post" type="box" pos="-0.018 0 0" size="0.012 0.025 0.095" contype="0" conaffinity="0" rgba="0.72 0.74 0.78 1"/>
          <body name="art_body" pos="0 0 0">
            <joint name="art_jnt" type="hinge" axis="0 0 1" pos="0 0 0" range="0.0 {rng_max:.4f}" damping="{c_th:.5f}" frictionloss="{f_loss:.5f}"/>
            <inertial pos="0.095 0 0" mass="0.85" diaginertia="0.006 0.008 0.006"/>
            <geom name="obj_g0" type="box" pos="0.095 0 0" size="0.095 0.010 0.088" rgba="0.86 0.87 0.90 1"/>
            <geom name="obj_g1" type="cylinder" pos="0.168 -0.022 0" euler="1.5708 0 0" size="0.009 0.015" rgba="0.28 0.31 0.36 1"/>
          </body>
        </body>"""
        act_xml = f'<position name="act_art" joint="art_jnt" kp="{160*(r_lev**2):.4f}" kv="{20*(r_lev**2):.4f}" forcerange="{-14*r_lev:.4f} {14*r_lev:.4f}"/>'
        eq_xml = ""
    elif obj.family == "rotary_knob_valve":
        # Knob rim lever arm r = 0.042 m -> unified task-space wrist tangential mechanics!
        r_lev = 0.042
        c_ee = 1.5 + obj.joint_damp_norm * 28.5
        c_th = c_ee * (r_lev ** 2)
        f_loss = 0.65 * r_lev
        rng_max = (0.058 if obj.has_hidden_latch else 0.180) / r_lev
        body_xml = f"""
        <body name="knob_panel" pos="0 0.05 0.015">
          <geom name="k_base" type="box" pos="0 0 0" size="0.075 0.060 0.015" contype="0" conaffinity="0" rgba="0.74 0.76 0.80 1"/>
          <body name="art_body" pos="0 0 0.018">
            <joint name="art_jnt" type="hinge" axis="0 0 1" pos="0 0 0" range="0.0 {rng_max:.4f}" damping="{c_th:.5f}" frictionloss="{f_loss:.5f}"/>
            <inertial pos="0 0 0.016" mass="0.22" diaginertia="0.00044 0.00044 0.00044"/>
            <geom name="obj_g0" type="cylinder" pos="0 0 0.014" size="0.042 0.014" rgba="0.82 0.84 0.88 1"/>
            <geom name="obj_g1" type="box" pos="0 -0.016 0.030" size="0.007 0.028 0.006" rgba="0.24 0.28 0.34 1"/>
          </body>
        </body>"""
        act_xml = f'<position name="act_art" joint="art_jnt" kp="{160*(r_lev**2):.5f}" kv="{20*(r_lev**2):.5f}" forcerange="{-14*r_lev:.5f} {14*r_lev:.5f}"/>'
        eq_xml = ""
    else:
        # Composite rigid body geoms per family
        ixx = m * (3.0 * R * R + H * H) / 12.0
        izz = 0.5 * m * R * R
        cx = obj.com_x_rel * R
        cz = obj.com_z_rel * hh
        fr = f'{mu:.4f} 0.005 0.0005'
        if obj.family == "std_canister" or obj.family == "wide_jar":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.88 0.87 0.84 1"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh-0.004:.4f}" size="{R*1.03:.4f} 0.005" contype="0" conaffinity="0" rgba="0.68 0.67 0.64 1"/>'
            )
        elif obj.family == "slender_bottle":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.20:.4f}" size="{R:.4f} {hh*0.80:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.86 0.88 0.90 1"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.75:.4f}" size="{R*0.52:.4f} {hh*0.25:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.72 0.75 0.78 1"/>'
            )
        elif obj.family == "rect_carton":
            geoms = f'<geom name="obj_g0" type="box" size="{R:.4f} {R*0.86:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.82 0.74 0.62 1"/>'
        elif obj.family == "mug_with_handle":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.88 0.87 0.85 1"/>'
                f'<geom name="obj_g1" type="box" pos="{R+0.012:.4f} 0 0" size="0.012 0.006 {hh*0.52:.4f}" contype="0" conaffinity="0" rgba="0.80 0.79 0.77 1"/>'
            )
        elif obj.family == "stepped_container":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.35:.4f}" size="{R*0.82:.4f} {hh*0.65:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.86 0.85 0.82 1"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.42:.4f}" size="{R*1.18:.4f} {hh*0.58:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.84 0.83 0.80 1"/>'
            )
        elif obj.family == "tapered_cup":
            # 3-ring stacked tapered silhouette (strictly UNSEEN OOD shape!)
            geoms = (
                f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.66:.4f}" size="{R*0.76:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.93 0.93 0.91 1"/>'
                f'<geom name="obj_g1" type="cylinder" pos="0 0 0" size="{R*0.92:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.93 0.93 0.91 1"/>'
                f'<geom name="obj_g2" type="cylinder" pos="0 0 {hh*0.66:.4f}" size="{R*1.08:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.93 0.93 0.91 1"/>'
            )
        elif obj.family == "pitcher_spout":
            geoms = (
                f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.86 0.89 0.91 1"/>'
                f'<geom name="obj_g1" type="box" pos="{R+0.015:.4f} 0 {hh*0.05:.4f}" size="0.015 0.007 {hh*0.58:.4f}" contype="0" conaffinity="0" rgba="0.78 0.82 0.85 1"/>'
                f'<geom name="obj_g2" type="box" pos="{-R-0.009:.4f} 0 {hh*0.72:.4f}" size="0.011 0.012 {hh*0.20:.4f}" contype="0" conaffinity="0" rgba="0.78 0.82 0.85 1"/>'
            )
        else:  # l_shaped_caddy (strictly UNSEEN OOD asymmetric L-block!)
            geoms = (
                f'<geom name="obj_g0" type="box" pos="0 0 {-hh*0.45:.4f}" size="{R:.4f} {R*0.92:.4f} {hh*0.55:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.84 0.82 0.78 1"/>'
                f'<geom name="obj_g1" type="box" pos="{R*0.45:.4f} 0 {hh*0.40:.4f}" size="{R*0.55:.4f} {R*0.92:.4f} {hh*0.60:.4f}" friction="{fr}" priority="1" condim="3" rgba="0.80 0.78 0.74 1"/>'
            )

        body_xml = f"""
        <body name="target_obj" pos="0 0 {hh + 0.0002:.5f}">
          <freejoint name="target_jnt"/>
          <inertial pos="{cx:.4f} 0 {cz:.4f}" mass="{m:.4f}" diaginertia="{ixx:.6f} {ixx:.6f} {izz:.6f}"/>
          {geoms}
        </body>
        <body name="hazard_cup" pos="{obj.hazard_dist:.4f} 0 0.0602">
          <freejoint name="hazard_jnt"/>
          <inertial pos="0 0 0.012" mass="0.24" diaginertia="0.00034 0.00034 0.00012"/>
          <geom name="hazard_geom" type="cylinder" size="0.032 0.060" friction="0.42 0.005 0.0005" priority="1" condim="3" rgba="0.96 0.96 0.95 1"/>
          <geom name="hazard_water" type="cylinder" pos="0 0 0.056" size="0.030 0.003" contype="0" conaffinity="0" rgba="0.22 0.56 0.86 0.88"/>
        </body>"""
        act_xml = ""
        eq_xml = f"""
        <equality>
          <weld name="grasp_weld" body1="probe_body" body2="target_obj" active="false"
                relpose="0 0 {-(hh + 0.005):.5f} 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
        </equality>"""

    return f"""
<mujoco model="paper_s1_{obj.family}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <light pos="0.1 -0.6 1.2" dir="-0.05 0.4 -1" diffuse="0.85 0.85 0.85"/>
    <camera name="cam_depth" pos="0.00 -0.40 0.25" xyaxes="1 0 0 0 0.52 0.85"/>
    <geom name="table" type="box" pos="0 0.05 -0.025" size="0.70 0.50 0.025"
          friction="0.05 0.002 0.0002" priority="0" rgba="0.83 0.79 0.73 1"/>
    {body_xml}
    <body name="probe_body" pos="-0.12 0 0.04">
      <joint name="probe_x" type="slide" axis="1 0 0" range="-0.40 0.40" damping="1.5"/>
      <joint name="probe_y" type="slide" axis="0 1 0" range="-0.35 0.35" damping="1.5"/>
      <joint name="probe_z" type="slide" axis="0 0 1" range="0.012 0.44" damping="1.5"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.0002 0.0002 0.0002"/>
      <geom name="probe_tip" type="sphere" size="0.014" friction="0.35 0.005 0.0005" rgba="0.16 0.42 0.68 1"/>
    </body>
  </worldbody>
  {eq_xml}
  <actuator>
    <position name="act_x" joint="probe_x" kp="200" kv="28" forcerange="-16 16"/>
    <position name="act_y" joint="probe_y" kp="260" kv="32" forcerange="-16 16"/>
    <position name="act_z" joint="probe_z" kp="460" kv="44" forcerange="-26 26"/>
    {act_xml}
  </actuator>
</mujoco>
"""


def sample_composite_pointcloud(obj: PaperObjectSpec, n_points: int = 512, depth_std: float = 0.0018, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Fast front-visible partial 3D point cloud P0 (512 x 3, ZERO RGB) faithfully reflecting composite geometry."""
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
        pts = np.concatenate([cyl_pts(int(raw_n * 0.75), R, 0.0, H * 0.80), cyl_pts(raw_n - int(raw_n * 0.75), R * 0.52, H * 0.75, H)], axis=0)
    elif obj.family == "rect_carton":
        pts = box_pts(raw_n, R, R * 0.86, 0.0, H)
    elif obj.family == "mug_with_handle":
        pts = np.concatenate([cyl_pts(int(raw_n * 0.82), R, 0.0, H), box_pts(raw_n - int(raw_n * 0.82), 0.012, 0.006, H * 0.24, H * 0.76, x0=R + 0.012)], axis=0)
    elif obj.family == "stepped_container":
        pts = np.concatenate([cyl_pts(int(raw_n * 0.45), R * 0.82, 0.0, H * 0.50), cyl_pts(raw_n - int(raw_n * 0.45), R * 1.18, H * 0.45, H)], axis=0)
    elif obj.family == "tapered_cup":
        # Continuous linear taper from bottom 0.74R to top 1.10R!
        ns = int(raw_n * 0.78); nt = raw_n - ns
        th = rng.uniform(-np.pi, 0.0, size=ns)
        zs = rng.uniform(0.0, H, size=ns)
        rads = R * (0.74 + 0.36 * (zs / H))
        ps = np.stack([rads * np.cos(th), rads * np.sin(th), zs], axis=1)
        rt = (R * 1.10) * np.sqrt(rng.uniform(0.0, 1.0, size=nt))
        tt = rng.uniform(0.0, 2.0 * np.pi, size=nt)
        pt = np.stack([rt * np.cos(tt), rt * np.sin(tt), np.full(nt, H)], axis=1)
        pts = np.concatenate([ps, pt], axis=0)
    elif obj.family == "pitcher_spout":
        n1 = int(raw_n * 0.72); n2 = int(raw_n * 0.18); n3 = raw_n - n1 - n2
        pts = np.concatenate([
            cyl_pts(n1, R, 0.0, H),
            box_pts(n2, 0.015, 0.007, H * 0.20, H * 0.80, x0=R + 0.015),
            box_pts(n3, 0.011, 0.012, H * 0.76, H * 0.96, x0=-(R + 0.009)),
        ], axis=0)
    elif obj.family == "l_shaped_caddy":
        n1 = int(raw_n * 0.55)
        pts = np.concatenate([
            box_pts(n1, R, R * 0.92, 0.0, H * 0.55),
            box_pts(raw_n - n1, R * 0.55, R * 0.92, H * 0.45, H, x0=R * 0.45),
        ], axis=0)
    elif obj.family == "sliding_drawer":
        pts = box_pts(raw_n, 0.128, 0.020, 0.017, 0.133)
    elif obj.family == "hinged_door":
        pts = box_pts(raw_n, 0.095, 0.012, 0.007, 0.183)
    else:  # rotary_knob_valve (r_knob = 0.042 m + top pointer bar)
        pts = np.concatenate([cyl_pts(int(raw_n * 0.70), 0.042, 0.033, 0.061), box_pts(raw_n - int(raw_n * 0.70), 0.007, 0.028, 0.056, 0.068, y0=-0.016)], axis=0)

    # Yaw jitter + RealSense D435i noise + localized occlusion patch
    yaw = rng.uniform(-0.22, 0.22)
    c, s = np.cos(yaw), np.sin(yaw)
    pts = pts @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
    pts += rng.normal(0.0, depth_std, size=pts.shape)
    occ_c = pts[rng.integers(0, len(pts))]
    keep = np.linalg.norm(pts - occ_c, axis=1) > rng.uniform(0.012, 0.028)
    if np.sum(keep) >= n_points // 2:
        pts = pts[keep]
    idx = rng.choice(len(pts), size=n_points, replace=(len(pts) < n_points))
    pts = pts[idx].astype(np.float32)
    pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.32)
    return pts


def extract_real_egl_depth_pointcloud(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, obj: PaperObjectSpec, n_points: int = 512, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Extract genuine MuJoCo EGL depth-backprojected partial 3D point cloud P0 for real-depth eval!"""
    rng = rng or np.random.default_rng(0)
    target_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("obj_g0", "obj_g1", "obj_g2")
    } - {-1}

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="cam_depth")
    seg = renderer.render()
    mask = np.isin(seg[:, :, 0], list(target_gids)) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    renderer.disable_segmentation_rendering()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="cam_depth")
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    ys, xs = np.where(mask & (depth > 0.05) & (depth < 2.0))
    if len(xs) < 16:
        return sample_composite_pointcloud(obj, n_points=n_points, rng=rng)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    fovy = np.radians(model.cam_fovy[cam_id])
    H_img, W_img = depth.shape
    fy = 0.5 * H_img / np.tan(0.5 * fovy)
    fx = fy
    cx, cy = W_img / 2.0, H_img / 2.0

    z = depth[ys, xs] + rng.normal(0.0, 0.0018, size=len(xs))
    pts_cam = np.stack([(xs - cx) * z / fx, -(ys - cy) * z / fy, -z], axis=1)
    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    pts_w = (pts_cam @ cam_rot.T) + cam_pos
    # Center XY at object mean while preserving exact tabletop z=0 height!
    pts_w[:, 0] -= float(np.mean(pts_w[:, 0]))
    pts_w[:, 1] -= float(np.mean(pts_w[:, 1]))
    idx = rng.choice(len(pts_w), size=n_points, replace=(len(pts_w) < n_points))
    pts = pts_w[idx].astype(np.float32)
    pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.32)
    return pts


def encode_action10(action_mode: str, contact_z_rel: float, effort_norm: float, dist_norm: float, hazard_prox: float, is_art: bool) -> np.ndarray:
    """10-dim unified action vector across rigid & articulated manipulation primitives."""
    modes = ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]
    oh = [1.0 if action_mode == m else 0.0 for m in modes]
    return np.array(oh + [contact_z_rel, effort_norm, dist_norm, hazard_prox, 1.0 if is_art else 0.0], dtype=np.float32)


def _set_eq(model, data, eq_id, active: bool):
    v = 1 if active else 0
    if hasattr(data, "eq_active"):
        data.eq_active[eq_id] = v
    elif hasattr(model, "eq_active"):
        model.eq_active[eq_id] = v


def _set_gains(model, act_id, kp, kv, fmax):
    model.actuator_gainprm[act_id, 0] = kp
    model.actuator_biasprm[act_id, 1] = -kp
    model.actuator_biasprm[act_id, 2] = -kv
    model.actuator_forcerange[act_id] = [-fmax, fmax]


def simulate_paper_rollout(
    obj: PaperObjectSpec,
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    rng: np.random.Generator,
    use_egl_depth: bool = False,
) -> Dict:
    """Run one complete MuJoCo rollout for any of the 12 families and return (pc, action10, tau16, risk_label)."""
    xml = build_object_xml(obj)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if use_egl_depth:
        r_egl = mujoco.Renderer(model, height=240, width=320)
        pc = extract_real_egl_depth_pointcloud(model, data, r_egl, obj, n_points=512, rng=rng)
        r_egl.close()
    else:
        pc = sample_composite_pointcloud(obj, n_points=512, rng=rng)

    dx_e = dx_m = dx_f = dz_m = dz_f = 0.0
    aq_e = aq_f = fx_m = fx_p = fz_m = fz_s = fa_e = fa_p = 0.0
    max_tilt = cmd_lag = prog = 0.0
    irrev_fail = False

    if obj.is_articulated:
        art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(model.jnt_qposadr[art_jnt])
        act_art = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_art")
        # Unified task-space (wrist end-effector) lever arm: drawer=1.0m, door=0.168m, knob=0.042m
        r_lev = 1.0 if obj.family == "sliding_drawer" else (0.168 if obj.family == "hinged_door" else 0.042)
        target_s = 0.08 + dist_norm * 0.06   # 8..14 cm end-effector stroke in meters
        target_q = target_s / r_lev
        kp_ee = 120.0 + effort_norm * 140.0  # N/m
        kv_ee = 20.0                         # N*s/m
        fmax_ee = 6.0 + effort_norm * 12.0   # 6..18 N wrist tangential force limit
        _set_gains(model, act_art, kp_ee * (r_lev ** 2), kv_ee * (r_lev ** 2), fmax_ee * r_lev)

        s_seq, f_ee_seq = [], []
        n_ramp, n_hold = 420, 110
        for step in range(n_ramp + n_hold):
            data.ctrl[act_art] = min(1.0, step / float(n_ramp)) * target_q
            mujoco.mj_step(model, data)
            if step % 10 == 0:
                # Report unified task-space arc displacement s_ee = r * q (m) and wrist force F_ee = tau / r (N)!
                s_seq.append(float(data.qpos[art_q]) * r_lev / 0.14)
                f_ee_seq.append(float(data.actuator_force[act_art]) / r_lev)
        aq_e = float(s_seq[len(s_seq) // 3])
        aq_f = float(s_seq[-1])
        fa_e = float(np.mean(f_ee_seq[len(f_ee_seq) // 4 : len(f_ee_seq) // 2]))
        fa_p = float(np.max(f_ee_seq))
        prog = float(np.clip(aq_f / max(target_s / 0.14, 0.1), 0.0, 1.5))
        # Over-forcing a latched drawer/door/knob at high wrist effort risks snapping/jamming
        irrev_fail = bool(obj.has_hidden_latch and effort_norm > 0.78 and fa_p > 0.70 * fmax_ee)
    else:
        obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        haz_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hazard_cup")
        obj_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")])
        haz_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hazard_jnt")])
        px_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "probe_x")])
        py_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "probe_y")])
        pz_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "probe_z")])
        ax_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_x")
        ay_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_y")
        az_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_z")
        eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
        H = 2.0 * obj.half_height

        if action_mode == "push":
            push_z = float(np.clip(contact_z_rel * H, 0.016, H - 0.010))
            push_dist = 0.025 + dist_norm * 0.070
            x0_p = -(obj.radius * 1.22 + 0.014 + 0.012)
            data.qpos[px_q], data.qpos[py_q], data.qpos[pz_q] = x0_p, 0.0, push_z
            data.ctrl[ax_id], data.ctrl[ay_id], data.ctrl[az_id] = x0_p, 0.0, push_z
            _set_gains(model, ax_id, 130.0 + effort_norm * 250.0, 28.0, 4.0 + effort_norm * 14.0)
            mujoco.mj_forward(model, data)
            for _ in range(20):
                mujoco.mj_step(model, data)
            ox0 = float(data.xpos[obj_bid, 0])
            hx0 = float(data.xpos[haz_bid, 0])
            dx_s, fx_s = [], []
            max_ht = 0.0
            for step in range(440):
                data.ctrl[ax_id] = x0_p + min(1.0, step / 340.0) * push_dist
                mujoco.mj_step(model, data)
                max_tilt = max(max_tilt, quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]))
                max_ht = max(max_ht, quat_tilt_deg(data.qpos[haz_q + 3 : haz_q + 7]))
                if step % 10 == 0:
                    dx_s.append(float(data.xpos[obj_bid, 0] - ox0))
                    fx_s.append(float(data.actuator_force[ax_id]))
            dx_e = float(dx_s[len(dx_s) // 3]); dx_m = float(dx_s[2 * len(dx_s) // 3]); dx_f = float(dx_s[-1])
            fx_m = float(np.mean(fx_s[len(fx_s) // 3 : 2 * len(fx_s) // 3])); fx_p = float(np.max(fx_s))
            prog = float(np.clip(dx_f / max(push_dist - 0.012, 0.01), 0.0, 1.5))
            haz_moved = float(abs(data.xpos[haz_bid, 0] - hx0)) > 0.015
            tipped = bool(max_tilt > 16.0)
            spilled = bool(max_ht > 10.0 or haz_moved)
            crushed = bool(fx_p > obj.crush_limit)
            irrev_fail = bool(tipped or spilled or crushed)
        else:
            z0_p = H + 0.0052
            data.qpos[px_q], data.qpos[py_q], data.qpos[pz_q] = 0.0, 0.0, z0_p
            data.ctrl[ax_id], data.ctrl[ay_id], data.ctrl[az_id] = 0.0, 0.0, z0_p
            is_micro = (action_mode == "micro_lift")
            if is_micro:
                kp_z, fmax_z, l_cmd, grip_f = 460.0, 26.0, 0.056, 3.8
            else:
                kp_z = 540.0
                fmax_z = 4.2 + effort_norm * 18.0
                l_cmd = 0.088
                grip_f = 3.2 + effort_norm * 12.5
            _set_gains(model, az_id, kp_z, 44.0, fmax_z)
            _set_eq(model, data, eq_id, True)
            mujoco.mj_forward(model, data)
            oz0 = float(data.xpos[obj_bid, 2])
            dz_s, fz_s, lg_s = [], [], []
            for step in range(360):
                z_cmd = z0_p + min(1.0, step / 230.0) * l_cmd
                data.ctrl[az_id] = z_cmd
                mujoco.mj_step(model, data)
                if step % 10 == 0:
                    dz_s.append(float(data.xpos[obj_bid, 2] - oz0))
                    fz_s.append(float(data.actuator_force[az_id]))
                    lg_s.append(float(z_cmd - data.qpos[pz_q]))
            _set_eq(model, data, eq_id, False)
            dz_m = float(dz_s[len(dz_s) // 2]); dz_f = float(np.mean(dz_s[-10:]))
            fz_m = float(np.mean(fz_s[len(fz_s) // 3 : 2 * len(fz_s) // 3])); fz_s = float(np.mean(fz_s[-10:]))
            cmd_lag = float(np.mean(lg_s[-10:]))
            prog = float(np.clip(dz_f / 0.035, 0.0, 1.5))
            if not is_micro:
                req_f = (obj.mass + 0.22) * 9.81
                under = bool((req_f > fmax_z * 0.96) or (dz_f < 0.018))
                crushed = bool(grip_f > obj.crush_limit)
                dropped = bool(under and (obj.hazard_dist < 0.16))
                spilled = bool((obj.mass < 0.40) and (effort_norm > 0.72) and (obj.hazard_dist < 0.16))
                irrev_fail = bool(crushed or dropped or spilled)

    # Inject realistic RGB-D + robot proprioception noise
    fb = float(rng.uniform(-0.16, 0.16))
    tau_raw = np.array([
        dx_e + rng.normal(0, 0.0016), dx_m + rng.normal(0, 0.0016), dx_f + rng.normal(0, 0.0016),
        dz_m + rng.normal(0, 0.0016), dz_f + rng.normal(0, 0.0016),
        aq_e + rng.normal(0, 0.008), aq_f + rng.normal(0, 0.008),
        fx_m + fb + rng.normal(0, 0.26), fx_p + fb + rng.normal(0, 0.26),
        fz_m + fb + rng.normal(0, 0.26), fz_s + fb + rng.normal(0, 0.26),
        fa_e + fb * 0.5 + rng.normal(0, 0.22), fa_p + fb * 0.5 + rng.normal(0, 0.22),
        max(0.0, max_tilt + rng.normal(0, 0.9)), cmd_lag + rng.normal(0, 0.0007), prog,
    ], dtype=np.float32)

    return {
        "pc": pc,
        "action10": encode_action10(action_mode, contact_z_rel, effort_norm, dist_norm, obj.hazard_prox, obj.is_articulated),
        "phi5_norm": normalize_phi5(obj.phi5_raw()),
        "active_mask": obj.active_mask(),
        "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
        "risk_label": 1.0 if irrev_fail else 0.0,
        "has_latch": 1.0 if obj.has_hidden_latch else 0.0,
        "family_idx": FAMILY_TO_IDX[obj.family],
        "action_idx": ACTION_TO_IDX[action_mode],
    }


def sample_paper_action(obj: PaperObjectSpec, rng: np.random.Generator) -> Tuple[str, float, float, float]:
    """Sample diverse physically informative manipulation actions across rigid & articulated families."""
    if obj.is_articulated:
        mode = "pull_slide" if obj.family == "sliding_drawer" else "rotate_hinge"
        cz = 0.50
        effort = float(rng.uniform(0.18, 1.00))
        dist = float(rng.uniform(0.30, 1.00))
        return mode, cz, effort, dist

    u = float(rng.random())
    if u < 0.42:
        mode = "push"
        cz = float(rng.uniform(0.16, 0.84))
        effort = float(rng.uniform(0.15, 0.98))
        dist = float(rng.uniform(0.20, 1.00))
    elif u < 0.68:
        mode = "micro_lift"
        cz = 0.50
        effort = 0.35
        dist = 0.40
    else:
        mode = "full_lift"
        cz = 0.50
        effort = float(rng.uniform(0.12, 0.98))
        dist = 0.85
    return mode, cz, effort, dist
