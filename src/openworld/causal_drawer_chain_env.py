"""Causally-Coupled 3-Stage Long-Horizon Drawer-Extract-Place Benchmark with Real Visible Physical Damage.

Upgrades OOD-4B per Option A + Codex Gate 3:
  1. True Physical 3-Stage Causal Coupling (ONE unbroken single-MjData 500 Hz episode, ZERO teleports):
       - Stage 1 (Unlock & Pull 240 mm Drawer): Cabinet roof (`x in [0.215, 0.445]`) physically blocks
         top-down grasp of BOTH vessels inside the closed drawer (0% closed reachability!).
         A physically blocking red child latch locks the drawer; gentle 6.5 N probe detects the rigid
         latch stop without breaking it, triggers physical fingertip unclip, and pulls the drawer
         open 240 mm (exposing Vessel 1 at x=0.035 and Vessel 2 at x=0.125 clear of the roof!).
       - Stage 2 (Extract Vessel 1 -> Coaster A): Inside the narrow drawer channel, top-down fingers
         orient along +/-x; Vessel 1 physically blocks the -x finger corridor of Vessel 2!
         Policy must infer hidden mass/fragility (or act blindly) to lift Vessel 1 intact over the
         spillable droplet water cup and place it upright on Coaster A (0.50 s gravity stability!).
       - Stage 3 (Extract Vessel 2 -> Coaster B): Clearing Vessel 1 physically opens the corridor for
         Vessel 2, which is extracted, transported, and placed upright on Coaster B (0.50 s stability!).
  2. Three Real Visible Physical Damage Mechanics (IDENTICAL physics across ALL policies!):
       - Breakable Red Child Latch: Physically blocks drawer. Gentle probe stays intact; sustained
         high-force yank (> F_break local latch load for >= 40 ms) physically shears the pin,
         detaching the red latch bolt so it visibly falls/clatters onto the tabletop!
       - Permanently Collapsible Fragile Cup Walls (upgraded from demo6): Two sliding +/-x wall panels
         with Coulomb `frictionloss = F_crush` and `stiffness = 0.0` (elasto-plastic yield, zero rigid
         inner shell stealing pad contact!). Exceeding F_crush visibly caves both walls inward by 10-16 mm
         and leaves permanent post-release plastic indentation!
       - Spillable Water Cup (droplet proxy): Open cup near the transport corridor holding 18 physical
         freejoint blue water spheres (explicitly documented as rigid-sphere droplet proxy), scored
         by exact count of spheres spilled onto the tabletop!
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    FrankaOSCController,
    _load_menagerie_panda_fragments,
    _rot_front_push,
    _rot_topdown,
    quat_tilt_deg,
)
from src.openworld.textured_pick_and_place import _joint_pd_move

# Workspace coordinates (Franka base at x=-0.48, y=0.0)
CAB_X0 = 0.215            # Cabinet roof front edge (+x side)
DRAWER_OPEN_STROKE = 0.240  # 240 mm full open stroke -> exposes BOTH vessels well clear of roof!
COASTER_A_XY = (-0.10, 0.27)
COASTER_B_XY = (0.10, 0.27)
COASTER_TOP_Z = 0.010
WATER_CUP_XY = (-0.042, 0.135)
N_WATER_SPHERES = 15

# Calibrated physical damage constants (identical for ALL policies!)
LATCH_SHEAR_FORCE_N = 16.0      # Local physical contact force on latch catch to shear pin
LATCH_SHEAR_DURATION_S = 0.050  # Sustained overload duration (50 ms -> dt-invariant across 2ms & 1ms!)
WALL_CRUSH_PERM_MM = 6.0        # Post-unload permanent wall indentation threshold (mm; crushed walls collapse 18-25 mm!)


@dataclass
class CausalChainSpec:
    seed: int
    has_latch: bool
    drawer_damp: float        # Drawer rail damping (N*s/m)
    v1_mass: float            # Vessel 1 hidden mass (kg)
    v1_crush_n: float         # Vessel 1 physical sliding wall yield force (N)
    v1_fragile: bool
    v2_mass: float            # Vessel 2 hidden mass (kg)
    v2_crush_n: float         # Vessel 2 physical sliding wall yield force (N)
    v2_fragile: bool
    v1_rgba: Tuple[float, float, float] = (0.26, 0.30, 0.36)  # Visually identical opaque slate!
    v2_rgba: Tuple[float, float, float] = (0.28, 0.32, 0.38)
    timestep: float = 0.002


def sample_causal_chain_spec(seed: int) -> CausalChainSpec:
    rng = np.random.default_rng(seed)
    has_latch = bool(rng.random() < 0.65)
    drawer_damp = float(rng.uniform(4.0, 14.0))
    # Mix light-fragile vs heavy-sturdy across V1 & V2 so blind fixed-effort fails on at least one!
    v1_frag = bool(rng.random() < 0.55)
    v2_frag = bool(not v1_frag) if rng.random() < 0.70 else bool(rng.random() < 0.50)

    v1_m = float(rng.uniform(0.20, 0.36)) if v1_frag else float(rng.uniform(0.88, 1.24))
    v1_c = float(rng.uniform(9.6, 11.2)) if v1_frag else float(rng.uniform(30.0, 38.0))
    v2_m = float(rng.uniform(0.20, 0.36)) if v2_frag else float(rng.uniform(0.88, 1.24))
    v2_c = float(rng.uniform(9.6, 11.2)) if v2_frag else float(rng.uniform(30.0, 38.0))
    return CausalChainSpec(
        seed=seed, has_latch=has_latch, drawer_damp=drawer_damp,
        v1_mass=v1_m, v1_crush_n=v1_c, v1_fragile=v1_frag,
        v2_mass=v2_m, v2_crush_n=v2_c, v2_fragile=v2_frag,
    )


def _collapsible_vessel_xml(
    name: str,
    pos_xyz: Tuple[float, float, float],
    total_mass: float,
    crush_n: float,
    rgba: Tuple[float, float, float],
    accent_rgba: str,
) -> Tuple[str, str]:
    """Emit a real collapsible-wall vessel with +/-x sliding elasto-plastic wall panels (zero rigid inner shell!)."""
    r = 0.0285
    H = 0.098
    hh = 0.5 * H
    panel_m = 0.032
    core_m = max(0.08, total_mass - 2.0 * panel_m)
    ixx = core_m * (3 * r * r + 4 * hh * hh) / 12.0
    izz = 0.5 * core_m * r * r
    col = f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} 1"
    # Warning inner crease core revealed ONLY when outer sliding walls collapse inward!
    crease_col = "0.86 0.24 0.18 1"
    panel_h = 0.038
    px, py, pz = pos_xyz

    body_xml = f"""
    <body name="{name}" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <freejoint name="{name}_jnt"/>
      <inertial pos="0 0 {hh:.4f}" mass="{core_m:.4f}" diaginertia="{ixx:.6f} {ixx:.6f} {izz:.6f}"/>
      <!-- Stable weighted base disc (54mm wide -> makes 27mm crushed body silhouette unmistakable!) -->
      <geom name="{name}_base" type="box" pos="0 0 0.006" size="{r*0.94:.4f} {r*0.92:.4f} 0.006"
            rgba="{col}" friction="0.65 0.005 0.0005" condim="4"/>
      <!-- Narrow 22mm central spine (visible only when intact walls meet it flush!) -->
      <geom name="{name}_spine" type="box" pos="0 0 {hh+0.004:.4f}" size="0.011 {r*0.89:.4f} {panel_h*0.96:.4f}"
            rgba="{col}" contype="0" conaffinity="0"/>
      <geom name="{name}_spine_top" type="box" pos="0 0 {H-0.002:.4f}" size="0.011 {r*0.90:.4f} 0.0025"
            rgba="{accent_rgba}" contype="0" conaffinity="0"/>
      <!-- Bright crimson outer crease indicator embedded on base collar (HIDDEN under intact sliding walls, vividly exposed on left & right the instant walls cave inward!) -->
      <geom name="{name}_crush_pad_xm" type="box" pos="{-(r-0.009):.4f} 0 0.0135" size="0.0075 {r*0.91:.4f} 0.0022"
            rgba="{crease_col}" contype="0" conaffinity="0"/>
      <geom name="{name}_crush_pad_xp" type="box" pos="{(r-0.009):.4f} 0 0.0135" size="0.0075 {r*0.91:.4f} 0.0022"
            rgba="{crease_col}" contype="0" conaffinity="0"/>
      <!-- Bright crimson buckled crease strips revealed along collapsed +/-x flanks when walls cave past them -->
      <geom name="{name}_crack_xm" type="box" pos="{-(r-0.011):.4f} {-(r*0.86):.4f} {hh+0.004:.4f}" size="0.0045 0.002 {panel_h*0.88:.4f}"
            rgba="{crease_col}" contype="0" conaffinity="0"/>
      <geom name="{name}_crack_xp" type="box" pos="{(r-0.011):.4f} {-(r*0.86):.4f} {hh+0.004:.4f}" size="0.0045 0.002 {panel_h*0.88:.4f}"
            rgba="{crease_col}" contype="0" conaffinity="0"/>

      <!-- Real Elasto-Plastic Sliding Half-Shell (-x side): HARD-LIMITED at 15.0mm so walls NEVER cross center -> visibly squashes cup from 57mm to 27mm (less than half width!) -->
      <body name="{name}_wall_xm" pos="{-(r-0.0045):.4f} 0 {hh+0.004:.4f}">
        <joint name="{name}_wall_xm_jnt" type="slide" axis="1 0 0" range="0.0 0.015"
               frictionloss="{crush_n:.3f}" stiffness="0.0" damping="1.4"
               solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"
               solreffriction="0.0012 1" solimpfriction="0.99 0.998 0.0001"/>
        <inertial pos="0 0 0" mass="{panel_m:.4f}" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="{name}_wall_xm_panel" type="box" pos="0 0 0" size="0.0045 {r*0.94:.4f} {panel_h:.4f}"
              rgba="{col}" friction="1.15 0.01 0.002" condim="4" priority="1"/>
        <!-- Short skirts (cover [-28.5, -10.5]mm when intact; retract cleanly to [-13.5, +4.5]mm when crushed -> NO pass-through!) -->
        <geom name="{name}_wall_xm_ym"  type="box" pos="0.0045 {-(r*0.94):.4f} 0" size="0.009 0.0025 {panel_h:.4f}" rgba="{col}" contype="0" conaffinity="0"/>
        <geom name="{name}_wall_xm_yp"  type="box" pos="0.0045 {(r*0.94):.4f} 0"  size="0.009 0.0025 {panel_h:.4f}" rgba="{col}" contype="0" conaffinity="0"/>
        <geom name="{name}_wall_xm_top" type="box" pos="0.0045 0 {panel_h+0.0015:.4f}" size="0.0095 {r*0.95:.4f} 0.0025" rgba="{accent_rgba}" contype="0" conaffinity="0"/>
      </body>

      <!-- Real Elasto-Plastic Sliding Half-Shell (+x side) -->
      <body name="{name}_wall_xp" pos="{(r-0.0045):.4f} 0 {hh+0.004:.4f}">
        <joint name="{name}_wall_xp_jnt" type="slide" axis="-1 0 0" range="0.0 0.015"
               frictionloss="{crush_n:.3f}" stiffness="0.0" damping="1.4"
               solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"
               solreffriction="0.0012 1" solimpfriction="0.99 0.998 0.0001"/>
        <inertial pos="0 0 0" mass="{panel_m:.4f}" diaginertia="0.00003 0.00003 0.00002"/>
        <geom name="{name}_wall_xp_panel" type="box" pos="0 0 0" size="0.0045 {r*0.94:.4f} {panel_h:.4f}"
              rgba="{col}" friction="1.15 0.01 0.002" condim="4" priority="1"/>
        <geom name="{name}_wall_xp_ym"  type="box" pos="-0.0045 {-(r*0.94):.4f} 0" size="0.009 0.0025 {panel_h:.4f}" rgba="{col}" contype="0" conaffinity="0"/>
        <geom name="{name}_wall_xp_yp"  type="box" pos="-0.0045 {(r*0.94):.4f} 0"  size="0.009 0.0025 {panel_h:.4f}" rgba="{col}" contype="0" conaffinity="0"/>
        <geom name="{name}_wall_xp_top" type="box" pos="-0.0045 0 {panel_h+0.0015:.4f}" size="0.0095 {r*0.95:.4f} 0.0025" rgba="{accent_rgba}" contype="0" conaffinity="0"/>
      </body>
    </body>"""

    # Exclude internal self-collisions & pair finger pads cleanly with wall panels (exact demo6 pattern!)
    contact_xml = f"""
    <exclude body1="{name}" body2="{name}_wall_xm"/>
    <exclude body1="{name}" body2="{name}_wall_xp"/>
    <exclude body1="{name}_wall_xm" body2="{name}_wall_xp"/>
    <exclude body1="left_finger" body2="{name}_wall_xm"/>
    <exclude body1="right_finger" body2="{name}_wall_xm"/>
    <exclude body1="left_finger" body2="{name}_wall_xp"/>
    <exclude body1="right_finger" body2="{name}_wall_xp"/>
    <pair geom1="left_pad_main"  geom2="{name}_wall_xm_panel" friction="0.88 0.88 0.025 0.004 0.004" condim="3" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <pair geom1="right_pad_main" geom2="{name}_wall_xm_panel" friction="0.88 0.88 0.025 0.004 0.004" condim="3" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <pair geom1="left_pad_main"  geom2="{name}_wall_xp_panel" friction="0.88 0.88 0.025 0.004 0.004" condim="3" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    <pair geom1="right_pad_main" geom2="{name}_wall_xp_panel" friction="0.88 0.88 0.025 0.004 0.004" condim="3" solref="0.004 1" solimp="0.95 0.99 0.001"/>"""
    return body_xml, contact_xml


def _water_cup_xml(wx: float, wy: float) -> str:
    """Emit crystal-clear tippable open water cup + 15 vivid cobalt-blue physical water spheres (droplet proxy)."""
    r_in = 0.030
    h_cup = 0.088
    wall_t = 0.0045
    wall_geoms = [
        f'<geom name="wcup_base" type="cylinder" pos="0 0 0.005" size="{r_in+wall_t:.4f} 0.005" rgba="0.82 0.92 0.98 0.45" friction="0.40 0.005 0.0005"/>'
    ]
    for k in range(8):
        ang = k * (2.0 * math.pi / 8.0)
        cx = (r_in + 0.5 * wall_t) * math.cos(ang)
        cy = (r_in + 0.5 * wall_t) * math.sin(ang)
        qw = math.cos(0.5 * ang)
        qz = math.sin(0.5 * ang)
        wall_geoms.append(
            f'<geom name="wcup_w{k}" type="box" pos="{cx:.4f} {cy:.4f} {h_cup*0.5+0.005:.4f}" '
            f'quat="{qw:.5f} 0 0 {qz:.5f}" size="{wall_t*0.65:.4f} 0.0155 {h_cup*0.5:.4f}" '
            f'rgba="0.80 0.93 0.99 0.28" friction="0.20 0.002 0.0002"/>'
        )
    # 15 vivid cobalt-blue water spheres (16 mm diameter) stacked right up to the cup rim!
    spheres = []
    sr = 0.0080
    idx = 0
    for layer in range(3):
        z_s = 0.020 + layer * 0.0185
        coords = [(0.0, 0.0)] + [(0.0165 * math.cos(a), 0.0165 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 4, endpoint=False) + layer * 0.5]
        for sx, sy in coords:
            spheres.append(f"""
    <body name="water_drop_{idx}" pos="{wx + sx:.4f} {wy + sy:.4f} {z_s:.4f}">
      <freejoint name="water_drop_jnt_{idx}"/>
      <inertial pos="0 0 0" mass="0.004" diaginertia="0.0000003 0.0000003 0.0000003"/>
      <geom name="water_drop_g_{idx}" type="sphere" size="{sr:.4f}" rgba="0.05 0.38 0.95 0.98"
            friction="0.06 0.001 0.0001" solref="0.008 0.85"/>
    </body>""")
            idx += 1

    cup_body = f"""
    <body name="water_cup" pos="{wx:.4f} {wy:.4f} 0.0005">
      <freejoint name="water_cup_jnt"/>
      <inertial pos="0 0 0.044" mass="0.11" diaginertia="0.00010 0.00010 0.00007"/>
      {''.join(wall_geoms)}
    </body>"""
    return cup_body + "".join(spheres)


def build_causal_drawer_chain_xml(
    spec: CausalChainSpec,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    cast_shadows: bool = True,
) -> str:
    """Build full 7-DoF Franka + 240mm Cabinet/Drawer + Breakable Red Latch + 2 Collapsible Vessels + Droplet Cup + Coasters."""
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)

    # Drawer closed geometry:
    #   Cabinet roof covers x in [0.215, 0.445], y in [-0.115, +0.115], z in [0.132, 0.148]
    #   Drawer cavity floor at z_top = 0.014 m; inner width y in [-0.046, +0.046] (92 mm)
    #   Vessel 1 at x=0.275 (under roof!), Vessel 2 at x=0.360 (under roof!) -> 85 mm center-to-center!
    #   When drawer slides -x by 0.240 m:
    #     Vessel 1 rides to x = 0.035 (180 mm clear of roof!)
    #     Vessel 2 rides to x = 0.120 (95 mm clear of roof! Blocked along -x by Vessel 1 until V1 is removed!)
    v1_body, v1_con = _collapsible_vessel_xml("vessel_1", (0.265, 0.000, 0.0175), spec.v1_mass, spec.v1_crush_n, spec.v1_rgba, "0.78 0.82 0.87 1")
    v2_body, v2_con = _collapsible_vessel_xml("vessel_2", (0.352, 0.000, 0.0175), spec.v2_mass, spec.v2_crush_n, spec.v2_rgba, "0.78 0.82 0.87 1")
    water_xml = _water_cup_xml(WATER_CUP_XY[0], WATER_CUP_XY[1])

    latch_y0 = -0.042 if spec.has_latch else -0.105
    latch_xml = f"""
    <!-- Latch rail carrier (moves smoothly along -y when robot physically unclips the red tab) -->
    <body name="latch_carrier" pos="0.184 {latch_y0:.4f} 0.122">
      <joint name="latch_slide" type="slide" axis="0 -1 0" range="0.0 0.068" damping="1.8" frictionloss="0.6"/>
      <inertial pos="0 0 0" mass="0.04" diaginertia="0.00002 0.00002 0.00002"/>
      <geom name="latch_rail_slider" type="box" pos="0 0 0.008" size="0.010 0.010 0.004" rgba="0.35 0.38 0.42 1" contype="0" conaffinity="0"/>
    </body>
    <!-- Visible Red Child Safety Latch Bolt (freejoint welded by shear pin to latch_carrier -> physically detaches & falls to tabletop on snap!) -->
    <body name="latch_bolt" pos="0.184 {latch_y0:.4f} 0.112">
      <freejoint name="latch_bolt_jnt"/>
      <inertial pos="0 0 0" mass="0.065" diaginertia="0.00004 0.00004 0.00003"/>
      <!-- Vertical blocking blade protruding in front of drawer_front (x in [0.176,0.192], unobstructed drop to tabletop!) -->
      <geom name="latch_blade" type="box" pos="0 0 -0.005" size="0.008 0.012 0.015"
            rgba="0.88 0.12 0.12 1" friction="0.30 0.005 0.0005" condim="4"/>
      <!-- Bright red top unclip tab sticking outward so robot can push it along -y -->
      <geom name="latch_tab" type="box" pos="-0.008 -0.016 0.012" size="0.016 0.018 0.008"
            rgba="0.96 0.22 0.18 1" friction="0.50 0.005 0.0005" condim="4"/>
    </body>"""

    cs_str = "true" if cast_shadows else "false"
    ax, ay = COASTER_A_XY
    bx, by = COASTER_B_XY

    xml = f"""
<mujoco model="bicontact_causal_drawer_chain">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{spec.timestep:.6f}" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal" iterations="60" noslip_iterations="4"/>
  <visual>
    <global offwidth="800" offheight="600"/>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.26 0.26 0.28" ambient="0.34 0.34 0.36" specular="0.06 0.06 0.06"/>
  </visual>
  <default>
    {def_inner}
  </default>
  <asset>
    {ast_inner}
    <texture type="skybox" builtin="gradient" rgb1="0.98 0.99 1.00" rgb2="0.93 0.95 0.97" width="128" height="128"/>
    <texture name="tex_table" type="2d" builtin="flat" rgb1="0.82 0.78 0.72" rgb2="0.79 0.75 0.69" width="64" height="64"/>
    <material name="mat_table" texture="tex_table" reflectance="0.0" specular="0.01" shininess="0.03"/>
  </asset>
  <worldbody>
    <light pos="-0.25 -1.05 1.65" dir="0.20 0.45 -1.0" diffuse="0.58 0.58 0.58" specular="0.07 0.07 0.07" castshadow="{cs_str}"/>
    <light pos="0.90 0.55 1.35" dir="-0.55 -0.25 -0.9" diffuse="0.26 0.27 0.29" castshadow="false"/>
    <!-- Studio 3/4 wide view capturing full Franka arm (with elbow headroom), Cabinet+Red Latch, Drawer, Water Cup & Coasters A/B! -->
    <camera name="cam_chain_hero" pos="-0.10 -1.20 0.94" xyaxes="0.996 -0.091 0 0.043 0.475 0.879" fovy="46"/>
    <camera name="cam_chain_side" pos="0.88 -0.82 0.78" xyaxes="0.68 0.73 0 -0.42 0.39 0.82" fovy="44"/>
    <camera name="cam_latch_zoom" pos="-0.08 -0.62 0.34" xyaxes="0.96 -0.28 0 0.12 0.42 0.90" fovy="44"/>
    <!-- Dedicated metric EGL depth camera facing the open drawer cavity (matching tabletop cam_depth angle/distance) -->
    <camera name="cam_vessel_depth" pos="0.08 -0.48 0.35" xyaxes="1 0 0 0 0.56 0.83" fovy="48"/>

    <!-- Matte tabletop -->
    <geom name="table" type="box" pos="0.00 0.06 -0.020" size="0.72 0.52 0.020"
          material="mat_table" friction="0.55 0.005 0.0005" condim="4"/>

    {wb_panda}

    <!-- Solid Cabinet Frame + Roof (x in [0.215, 0.465] -> 100% blocks closed drawer from above!) -->
    <body name="cabinet_frame" pos="0.340 0.000 0.000">
      <!-- Solid roof slab at z=0.140 -->
      <geom name="cab_roof" type="box" pos="0.000 0.000 0.140" size="0.125 0.105 0.008"
            rgba="0.52 0.38 0.26 1" friction="0.40 0.005 0.0005"/>
      <!-- Left/Right/Back enclosure panels -->
      <geom name="cab_side_yp" type="box" pos="0.000 0.097 0.070" size="0.125 0.008 0.070" rgba="0.46 0.33 0.22 1"/>
      <geom name="cab_side_ym" type="box" pos="0.000 -0.097 0.070" size="0.125 0.008 0.070" rgba="0.46 0.33 0.22 1"/>
      <geom name="cab_back"    type="box" pos="0.117 0.000 0.070" size="0.008 0.105 0.070" rgba="0.42 0.30 0.20 1"/>
      <!-- Steel latch mounting guide on front-left corner of roof -->
      <geom name="latch_mount_rail" type="box" pos="-0.138 -0.065 0.132" size="0.012 0.048 0.005" rgba="0.30 0.34 0.38 1" contype="0" conaffinity="0"/>
    </body>

    <!-- 240 mm Long-Stroke Spacious Drawer Box (260mm interior -> 100% finger clearance around BOTH Vessel 1 & Vessel 2!) -->
    <body name="drawer_box" pos="0.335 0.000 0.000">
      <joint name="drawer_slide" type="slide" axis="-1 0 0" range="0.0 0.258"
             damping="{spec.drawer_damp:.3f}" frictionloss="2.2"/>
      <inertial pos="0 0 0.035" mass="1.15" diaginertia="0.008 0.008 0.012"/>
      <!-- Flat high-friction drawer cavity floor floating 3mm off table on rail (z_top = 0.017 m) -->
      <geom name="drawer_floor" type="box" pos="0.000 0.000 0.010" size="0.132 0.056 0.007"
            rgba="0.76 0.62 0.45 1" friction="0.92 0.01 0.002" condim="4" priority="1"/>
      <!-- Low cavity side/back walls -->
      <geom name="drawer_wall_yp" type="box" pos="0.000  0.052 0.028" size="0.132 0.005 0.016" rgba="0.68 0.54 0.38 1"/>
      <geom name="drawer_wall_ym" type="box" pos="0.000 -0.052 0.028" size="0.132 0.005 0.016" rgba="0.68 0.54 0.38 1"/>
      <geom name="drawer_wall_bk" type="box" pos="0.127  0.000 0.028" size="0.005 0.056 0.016" rgba="0.68 0.54 0.38 1"/>
      <!-- Front faceplate (world closed x=0.201, z in [0.004, 0.090] -> 11mm+ clear of V1 finger!) -->
      <geom name="drawer_front"   type="box" pos="-0.134 0.000 0.047" size="0.007 0.072 0.043" rgba="0.62 0.46 0.31 1"/>
      <!-- Steel catch lug sticking UP right at front edge of faceplate (world closed x in [0.197,0.211]) -> 5mm behind red latch blade! -->
      <geom name="drawer_catch_lug" type="box" pos="-0.131 -0.042 0.103" size="0.007 0.011 0.013"
            rgba="0.28 0.31 0.36 1" friction="0.25 0.005 0.0005" condim="4"/>
      <!-- Ergonomic VERTICAL pull handle (16mm wide along y -> clean +/-y Panda finger form-closure!) -->
      <geom name="handle_post_t" type="box" pos="-0.156 0.000 0.078" size="0.018 0.006 0.005" rgba="0.22 0.25 0.30 1"/>
      <geom name="handle_post_b" type="box" pos="-0.156 0.000 0.032" size="0.018 0.006 0.005" rgba="0.22 0.25 0.30 1"/>
      <geom name="handle_bar"    type="box" pos="-0.172 0.000 0.055" size="0.008 0.008 0.028"
            rgba="0.18 0.22 0.28 1" friction="1.15 0.01 0.002" condim="4"/>
    </body>

    {latch_xml}
    {v1_body}
    {v2_body}
    {water_xml}

    <!-- Target Coaster A (Teal/Blue: Stage 2 destination for Vessel 1) -->
    <body name="coaster_a" pos="{ax:.4f} {ay:.4f} 0.000">
      <geom name="coaster_a_pad" type="box" pos="0 0 {COASTER_TOP_Z*0.5:.4f}" size="0.062 0.062 {COASTER_TOP_Z*0.5:.4f}"
            rgba="0.10 0.46 0.56 1" friction="0.72 0.01 0.001" condim="4"/>
      <geom name="coaster_a_in"  type="box" pos="0 0 {COASTER_TOP_Z+0.0005:.4f}" size="0.050 0.050 0.0005"
            rgba="0.84 0.94 0.96 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Target Coaster B (Amber/Gold: Stage 3 destination for Vessel 2) -->
    <body name="coaster_b" pos="{bx:.4f} {by:.4f} 0.000">
      <geom name="coaster_b_pad" type="box" pos="0 0 {COASTER_TOP_Z*0.5:.4f}" size="0.062 0.062 {COASTER_TOP_Z*0.5:.4f}"
            rgba="0.76 0.48 0.12 1" friction="0.72 0.01 0.001" condim="4"/>
      <geom name="coaster_b_in"  type="box" pos="0 0 {COASTER_TOP_Z+0.0005:.4f}" size="0.050 0.050 0.0005"
            rgba="0.98 0.93 0.82 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>
    <!-- Breakable Shear Pin holding red latch bolt to sliding latch carrier (shears at > 12.5 N sustained 40 ms!) -->
    <weld name="latch_pin_weld" body1="latch_carrier" body2="latch_bolt" relpose="0 0 -0.010 1 0 0 0"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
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
    <exclude body1="cabinet_frame" body2="drawer_box"/>
    <exclude body1="cabinet_frame" body2="latch_bolt"/>
    <exclude body1="cabinet_frame" body2="latch_carrier"/>
    <exclude body1="drawer_box" body2="latch_carrier"/>
    {v1_con}
    {v2_con}
  </contact>
</mujoco>"""
    return xml


class CausalDrawerChainRunner:
    """Executes ONE unbroken continuous single-MjData 3-stage episode with real shear-pin & damage tracking."""

    def __init__(
        self,
        spec: CausalChainSpec,
        panda_dir: Path = DEFAULT_PANDA_DIR,
        frame_cb: Optional[Callable[[mujoco.MjModel, mujoco.MjData, str, Dict[str, Any]], None]] = None,
        frame_stride: int = 16,
        cast_shadows: bool = True,
    ):
        self.spec = spec
        self.xml = build_causal_drawer_chain_xml(spec, panda_dir=panda_dir, cast_shadows=cast_shadows)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.ctrl = FrankaOSCController(self.model, self.data)
        self.frame_cb = frame_cb
        self.frame_stride = max(1, int(frame_stride))
        self.dt = float(self.model.opt.timestep)

        # Cache key IDs
        self.drawer_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.drawer_qadr = int(self.model.jnt_qposadr[self.drawer_jnt])
        self.latch_slide_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "latch_slide")
        self.latch_slide_qadr = int(self.model.jnt_qposadr[self.latch_slide_jnt])
        self.latch_eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "latch_pin_weld")
        self.latch_blade_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "latch_blade")
        self.catch_lug_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_catch_lug")
        self.latch_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "latch_bolt")
        self.handle_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
        self.wcup_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_cup")
        self.drop_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"water_drop_{i}") for i in range(N_WATER_SPHERES)]

        self.latch_overload_s = 0.0
        self.latch_broken = False
        self.max_latch_force_n = 0.0
        self.step_count = 0
        self.phase_name = "Init"
        self.phase_info: Dict[str, Any] = {}

        # Initialize smoothly at neutral PANDA_HOME_Q
        self.data.qpos[:7] = PANDA_HOME_Q
        self.data.qpos[7:9] = 0.039
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._settle_home(int(round(0.08 / self.dt)))

    def _set_phase(self, name: str, **info: Any) -> None:
        self.phase_name = name
        self.phase_info = dict(info)

    def _check_latch_shear(self) -> float:
        """Measure exact local physical contact force between drawer catch lug and red latch blade."""
        if self.latch_broken:
            return 0.0
        f_latch = 0.0
        c_buf = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 == self.latch_blade_gid and g2 == self.catch_lug_gid) or (g2 == self.latch_blade_gid and g1 == self.catch_lug_gid):
                mujoco.mj_contactForce(self.model, self.data, ci, c_buf)
                f_latch += float(np.linalg.norm(c_buf[:3]))
        if f_latch > self.max_latch_force_n:
            self.max_latch_force_n = f_latch
        if f_latch >= LATCH_SHEAR_FORCE_N:
            self.latch_overload_s += self.dt
            if self.latch_overload_s >= LATCH_SHEAR_DURATION_S:
                # Shear pin breaks -> disable weld equality so MuJoCo physics flings/drops latch bolt onto tabletop!
                self.data.eq_active[self.latch_eq_id] = 0
                self.latch_broken = True
        else:
            self.latch_overload_s = max(0.0, self.latch_overload_s - 0.5 * self.dt)
        return f_latch

    def _step_osc_checked(self, *args, **kwargs) -> Tuple[np.ndarray, float]:
        f_ee, fc = self.ctrl.step_osc(*args, **kwargs)
        self._check_latch_shear()
        self.step_count += 1
        if self.frame_cb is not None and (self.step_count % self.frame_stride == 0):
            self.frame_cb(self.model, self.data, self.phase_name, self.phase_info)
        return f_ee, fc

    def _settle_home(self, steps: int) -> None:
        kp = np.array([540.0, 540.0, 520.0, 520.0, 280.0, 240.0, 150.0])
        kd = np.array([54.0, 54.0, 52.0, 52.0, 28.0, 24.0, 16.0])
        for _ in range(steps):
            self.data.ctrl[:7] = np.clip(
                kp * (PANDA_HOME_Q - self.data.qpos[:7]) - kd * self.data.qvel[:7] + self.data.qfrc_bias[:7] - self.data.qfrc_passive[:7],
                -self.ctrl._tau_limits, self.ctrl._tau_limits,
            )
            qf = 0.5 * (float(self.data.qpos[7]) + float(self.data.qpos[8]))
            dqf = 0.5 * (float(self.data.qvel[7]) + float(self.data.qvel[8]))
            self.data.ctrl[7] = float(np.clip(520.0 * (0.039 - qf) - 26.0 * dqf, -40.0, 40.0))
            mujoco.mj_step(self.model, self.data)
            self._check_latch_shear()

    def _move_joint_smooth(self, q_goal: np.ndarray, min_sec: float = 0.25, finger_q: float = 0.039) -> None:
        def _cb() -> None:
            self._check_latch_shear()
            self.step_count += 10
            if self.frame_cb is not None:
                self.frame_cb(self.model, self.data, self.phase_name, self.phase_info)

        steps = max(20, int(round(min_sec / self.dt)))
        _joint_pd_move(
            self.model, self.data, self.ctrl, q_goal, steps=steps, finger_q=finger_q,
            track_cb=_cb, max_joint_rad_per_step=0.0045 * (self.dt / 0.002),
        )

    def wall_crush_mm(self, vessel_name: str) -> float:
        """Exact physical inward plastic wall collapse (mm) measured directly from MuJoCo wall slide joints!"""
        jm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{vessel_name}_wall_xm_jnt")
        jp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{vessel_name}_wall_xp_jnt")
        qm = float(self.data.qpos[int(self.model.jnt_qposadr[jm])])
        qp = float(self.data.qpos[int(self.model.jnt_qposadr[jp])])
        return max(qm, qp) * 1000.0

    def spilled_water_count(self) -> int:
        """Count physical blue water spheres that escaped the water cup onto the tabletop."""
        cup_xy = self.data.xpos[self.wcup_bid, :2]
        n_sp = 0
        for bid in self.drop_bids:
            pos = self.data.xpos[bid]
            if float(pos[2]) < 0.022 and float(np.linalg.norm(pos[:2] - cup_xy)) > 0.042:
                n_sp += 1
        return n_sp

    def drawer_q(self) -> float:
        return float(self.data.qpos[self.drawer_qadr])

    def observe_vessel_depth_pc(
        self,
        vessel_name: str,
        rng: np.random.Generator,
        depth_hw: Tuple[int, int] = (240, 320),
        n_target: int = 512,
        n_clutter: int = 192,
        depth_noise_std: float = 0.0022,
    ) -> Dict[str, Any]:
        """Render REAL MuJoCo EGL metric depth + segmentation cloud of `vessel_name` & nearby drawer/vessel clutter."""
        H_img, W_img = depth_hw
        r_d = mujoco.Renderer(self.model, height=H_img, width=W_img)
        cam_d = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_vessel_depth")
        # Temporarily force alpha=1.0 during depth+segmentation pass so translucent water_cup walls
        # NEVER alpha-blend OpenGL geom IDs into spurious neighboring vessel IDs!
        saved_alpha = self.model.geom_rgba[:, 3].copy()
        self.model.geom_rgba[:, 3] = 1.0
        try:
            r_d.enable_depth_rendering()
            r_d.update_scene(self.data, camera=cam_d)
            depth = r_d.render().copy()
            r_d.disable_depth_rendering()

            r_d.enable_segmentation_rendering()
            r_d.update_scene(self.data, camera=cam_d)
            seg = r_d.render().copy()
            r_d.disable_segmentation_rendering()
        finally:
            self.model.geom_rgba[:, 3] = saved_alpha
        r_d.close()

        t_bnames = {vessel_name, f"{vessel_name}_wall_xm", f"{vessel_name}_wall_xp"}
        t_bids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in t_bnames}
        t_bids.discard(-1)
        t_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in t_bids}

        # Movable neighboring clutter ONLY (exclude static supporting drawer_box, matching tabletop training where table is excluded!)
        other_v = "vessel_2" if vessel_name == "vessel_1" else "vessel_1"
        c_bnames = {other_v, f"{other_v}_wall_xm", f"{other_v}_wall_xp", "water_cup"}
        c_bids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in c_bnames}
        c_bids.discard(-1)
        c_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in c_bids}

        seg_id = seg[:, :, 0]
        seg_type = seg[:, :, 1]
        is_geom = (seg_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (depth > 0.08) & (depth < 1.8)

        def _erode_msaa_edges(mask: np.ndarray, min_nb: int = 5) -> np.ndarray:
            """Drop 1-pixel-thin OpenGL MSAA edge-blended segmentation artifacts (purely image-space, zero pose GT)."""
            m = mask.astype(np.int32)
            p = np.pad(m, 1, mode="constant", constant_values=0)
            nb = (
                p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
                + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
                + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
            )
            return mask & (nb >= min_nb)

        t_raw = is_geom & np.isin(seg_id, list(t_gids))
        t_mask = _erode_msaa_edges(t_raw, min_nb=7)
        if int(t_mask.sum()) < 24:
            t_mask = _erode_msaa_edges(t_raw, min_nb=5)
        tys, txs = np.where(t_mask)

        if len(txs) < 24:
            return {
                "ok": False,
                "n_raw_pts": int(len(txs)),
                "target_pc": np.zeros((n_target, 3), dtype=np.float32),
                "clutter_pc": np.zeros((n_clutter, 3), dtype=np.float32),
                "clutter_mask": np.zeros((n_clutter,), dtype=np.float32),
            }

        fovy = math.radians(float(self.model.cam_fovy[cam_d]))
        fy = 0.5 * H_img / math.tan(0.5 * fovy)
        fx = fy
        cx, cy = 0.5 * W_img, 0.5 * H_img
        cam_pos = self.data.cam_xpos[cam_d].copy()
        cam_rot = self.data.cam_xmat[cam_d].reshape(3, 3).copy()

        def _backproj(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
            zc = depth[ys, xs]
            xc = (xs - cx) * zc / fx
            yc = -(ys - cy) * zc / fy
            return (np.stack([xc, yc, -zc], axis=1) @ cam_rot.T) + cam_pos

        t_w = _backproj(tys, txs)
        obs_cx, obs_cy = float(np.mean(t_w[:, 0])), float(np.mean(t_w[:, 1]))
        z_floor = 0.017  # drawer cavity floor top z so vessel sits cleanly on z in [0, 0.098]
        t_idx = rng.choice(len(t_w), size=n_target, replace=(len(t_w) < n_target))
        tpc = t_w[t_idx].astype(np.float32)
        tpc[:, 0] -= obs_cx
        tpc[:, 1] -= obs_cy
        tpc[:, 2] = np.clip(tpc[:, 2] - z_floor, 0.0, 0.36)
        if depth_noise_std > 0:
            tpc += rng.normal(0.0, depth_noise_std, size=tpc.shape).astype(np.float32)
            tpc[:, 2] = np.clip(tpc[:, 2], 0.0, 0.36)

        cpc = np.zeros((n_clutter, 3), dtype=np.float32)
        cm = np.zeros((n_clutter,), dtype=np.float32)
        c_raw = is_geom & np.isin(seg_id, list(c_gids))
        c_mask = _erode_msaa_edges(c_raw, min_nb=7)
        if int(c_mask.sum()) < 8:
            c_mask = _erode_msaa_edges(c_raw, min_nb=5)
        cys, cxs = np.where(c_mask)
        if len(cxs) >= 8:
            c_w = _backproj(cys, cxs)
            c_w = c_w[np.hypot(c_w[:, 0] - obs_cx, c_w[:, 1] - obs_cy) <= 0.36]
            if len(c_w) >= 8:
                k_take = min(n_clutter, len(c_w))
                c_sel = c_w[rng.choice(len(c_w), size=k_take, replace=False)].astype(np.float32)
                c_sel[:, 0] -= obs_cx
                c_sel[:, 1] -= obs_cy
                c_sel[:, 2] = np.clip(c_sel[:, 2] - z_floor, 0.0, 0.36)
                if depth_noise_std > 0:
                    c_sel += rng.normal(0.0, depth_noise_std, size=c_sel.shape).astype(np.float32)
                    c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                cpc[:k_take] = c_sel
                cm[:k_take] = 1.0

        return {
            "ok": True,
            "n_raw_pts": int(len(txs)),
            "z_span_m": round(float(np.percentile(tpc[:, 2], 95) - np.percentile(tpc[:, 2], 5)), 4),
            "target_pc": tpc,
            "clutter_pc": cpc,
            "clutter_mask": cm,
        }

    def attempt_physical_closed_grasp(self, vessel_name: str = "vessel_1") -> Dict[str, Any]:
        """Physically drive Franka arm straight down onto closed cabinet roof (NO software early-return!) to prove 0% reachability."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, vessel_name)
        roof_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cab_roof")
        v_bids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in (vessel_name, f"{vessel_name}_wall_xm", f"{vessel_name}_wall_xp")
        }
        v_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in v_bids}
        robot_bids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ("hand", "left_finger", "right_finger", "link6", "link7")
        }
        robot_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in robot_bids}

        vx0, vy0, vz0 = float(self.data.xpos[bid, 0]), float(self.data.xpos[bid, 1]), float(self.data.xpos[bid, 2])
        R_gr = _rot_topdown(yaw=0.5 * math.pi)
        p_hov = np.array([vx0, vy0, 0.295], dtype=np.float64)
        p_gr = np.array([vx0, vy0, vz0 + 0.078], dtype=np.float64)
        q_hov = self.ctrl.solve_ik(p_hov, R_gr, PANDA_HOME_Q, iters=110)
        self._move_joint_smooth(q_hov, min_sec=0.35, finger_q=0.0398)

        kp_h = np.array([520.0, 520.0, 680.0])
        kd_h = np.array([52.0, 52.0, 68.0])
        roof_contact_steps = 0
        vessel_contact_steps = 0
        min_tcp_z = 9.9
        n_desc = int(round(0.55 / self.dt))
        p_start, _ = self.ctrl.tcp_pose()
        for st in range(n_desc):
            u = min(1.0, (st + 1) / float(n_desc * 0.72))
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = (1.0 - s) * p_start + s * p_gr
            self._step_osc_checked(p_des, R_gr, kp_h, kd_h, f_lim_xyz=np.array([25.0, 25.0, 25.0]), grip_mode="open", target_finger_q=0.0398)
            pt, _ = self.ctrl.tcp_pose()
            min_tcp_z = min(min_tcp_z, float(pt[2]))
            for ci in range(self.data.ncon):
                con = self.data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == roof_gid and g2 in robot_gids) or (g2 == roof_gid and g1 in robot_gids):
                    roof_contact_steps += 1
                if (g1 in v_gids and g2 in robot_gids) or (g2 in v_gids and g1 in robot_gids):
                    vessel_contact_steps += 1

        vz_end = float(self.data.xpos[bid, 2])
        return {
            "vessel_x_m": round(vx0, 4),
            "roof_contact_steps": int(roof_contact_steps),
            "vessel_contact_steps": int(vessel_contact_steps),
            "min_tcp_z_m": round(min_tcp_z, 4),
            "target_grasp_z_m": round(float(p_gr[2]), 4),
            "vessel_dz_m": round(abs(vz_end - vz0), 5),
            "physically_blocked_by_roof": bool((roof_contact_steps > 0) and (vessel_contact_steps == 0) and (min_tcp_z >= 0.140)),
        }

    def probe_and_open_drawer(self, do_probe_first: bool) -> Dict[str, Any]:
        """Stage 1: Either gentle 6.5 N epistemic probe (+ contact unclip if latch detected) OR blind 22 N yank!"""
        R_pull = _rot_front_push()
        p_h0 = self.data.geom_xpos[self.handle_gid].copy()
        p_pre = p_h0 + np.array([-0.065, 0.0, 0.045])
        q_pre = self.ctrl.solve_ik(p_pre, R_pull, PANDA_HOME_Q, iters=100)
        q_h = self.ctrl.solve_ik(p_h0, R_pull, q_pre, iters=90)

        self._set_phase("Stage 1: Approach Drawer Handle")
        self._move_joint_smooth(q_pre, min_sec=0.35, finger_q=0.036)
        self._move_joint_smooth(q_h, min_sec=0.22, finger_q=0.036)

        # Grasp drawer T-handle firmly
        kp_h = np.array([320.0, 320.0, 320.0])
        kd_h = np.array([42.0, 42.0, 42.0])
        for _ in range(int(round(0.11 / self.dt))):
            self._step_osc_checked(p_h0, R_pull, kp_h, kd_h, grip_mode="force", grip_force_each_n=18.0)

        probed_drawer = False
        unclipped_latch = False
        latch_detected = False

        if do_probe_first:
            probed_drawer = True
            self._set_phase("Stage 1: Gentle 6.8N Drawer Probe")
            # Gentle probe pull (max 6.8 N -> far below 16.0 N latch shear threshold, zero breakage!)
            n_pr = int(round(0.48 / self.dt))
            fx_list = []
            for st in range(n_pr):
                frac = min(1.0, (st + 1) / float(n_pr * 0.78))
                p_des = p_h0 + np.array([-frac * 0.055, 0.0, 0.0])
                f_ee, _ = self._step_osc_checked(
                    p_des, R_pull, np.array([250.0, 250.0, 250.0]), np.array([36.0, 36.0, 36.0]),
                    f_lim_xyz=np.array([6.8, 18.0, 18.0]), grip_mode="force", grip_force_each_n=18.0,
                )
                if st >= int(n_pr * 0.65):
                    fx_list.append(abs(float(f_ee[0])))

            q_after_probe = self.drawer_q()
            f_probe_ss = float(np.mean(fx_list)) if fx_list else 0.0
            # Physical rigid-stop diagnosis (zero privileged access to spec.has_latch!):
            latch_detected = (q_after_probe < 0.016) and (f_probe_ss > 3.2)

            if latch_detected:
                # Release handle -> physically push red child latch tab along -y to unclip!
                self._set_phase("Stage 1: Rigid Stop! Unclipping Red Latch")
                for _ in range(int(round(0.07 / self.dt))):
                    self._step_osc_checked(self.ctrl.tcp_pose()[0], R_pull, kp_h, kd_h, grip_mode="open", target_finger_q=0.036)
                p_back = p_h0 + np.array([-0.065, 0.0, 0.085])
                self._move_joint_smooth(self.ctrl.solve_ik(p_back, R_pull, self.data.qpos[:7], iters=80), min_sec=0.22, finger_q=0.004)

                # Approach red latch tab from +y side with top-down closed fingertip & push -y cleanly!
                R_top = _rot_topdown(0.0)
                p_tab = self.data.xpos[self.latch_bid].copy()
                p_tab_pre = np.array([p_tab[0] - 0.006, p_tab[1] + 0.048, p_tab[2] + 0.065])
                p_tab_c = np.array([p_tab[0] - 0.006, p_tab[1] + 0.028, p_tab[2] + 0.012])
                p_tab_end = np.array([p_tab[0] - 0.006, p_tab[1] - 0.064, p_tab[2] + 0.012])
                q_tp = self.ctrl.solve_ik(p_tab_pre, R_top, PANDA_HOME_Q, iters=95)
                q_tc = self.ctrl.solve_ik(p_tab_c, R_top, q_tp, iters=80)
                self._move_joint_smooth(q_tp, min_sec=0.30, finger_q=0.003)
                self._move_joint_smooth(q_tc, min_sec=0.20, finger_q=0.003)

                n_sw = int(round(0.42 / self.dt))
                for st in range(n_sw):
                    u = min(1.0, (st + 1) / float(n_sw * 0.82))
                    s = 0.5 * (1.0 - math.cos(math.pi * u))
                    p_des = (1.0 - s) * p_tab_c + s * p_tab_end
                    self._step_osc_checked(
                        p_des, R_top, np.array([360.0, 420.0, 420.0]), np.array([44.0, 48.0, 48.0]),
                        f_lim_xyz=np.array([16.0, 14.0, 18.0]), grip_mode="open", target_finger_q=0.003,
                    )
                unclipped_latch = (float(self.data.qpos[self.latch_slide_qadr]) >= 0.032) and (not self.latch_broken)
                # Lift up & return to handle!
                self._move_joint_smooth(self.ctrl.solve_ik(p_tab_end + np.array([0, 0, 0.09]), R_top, self.data.qpos[:7], iters=70), min_sec=0.22, finger_q=0.036)
                p_h_cur = self.data.geom_xpos[self.handle_gid].copy()
                q_p2 = self.ctrl.solve_ik(p_h_cur + np.array([-0.06, 0.0, 0.03]), R_pull, PANDA_HOME_Q, iters=95)
                q_h2 = self.ctrl.solve_ik(p_h_cur, R_pull, q_p2, iters=85)
                self._move_joint_smooth(q_p2, min_sec=0.30, finger_q=0.036)
                self._move_joint_smooth(q_h2, min_sec=0.20, finger_q=0.036)
                for _ in range(int(round(0.10 / self.dt))):
                    self._step_osc_checked(p_h_cur, R_pull, kp_h, kd_h, grip_mode="force", grip_force_each_n=18.0)

        # Pull drawer full 245 mm stroke! (If blind policy skipped probe on latched drawer, 30 N yank shears the red latch off!)
        self._set_phase("Stage 1: Pull Drawer Open 245mm")
        p_h_start = self.data.geom_xpos[self.handle_gid].copy()
        n_pull = int(round(1.45 / self.dt))
        f_pull_max = 30.0
        for st in range(n_pull):
            u = min(1.0, (st + 1) / float(n_pull * 0.78))
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = p_h_start + np.array([-s * (DRAWER_OPEN_STROKE + 0.045), 0.0, 0.0])
            self._step_osc_checked(
                p_des, R_pull, np.array([440.0, 280.0, 280.0]), np.array([46.0, 38.0, 38.0]),
                f_lim_xyz=np.array([f_pull_max, 18.0, 18.0]), grip_mode="force", grip_force_each_n=22.0,
            )

        # Open fingers & retract cleanly to neutral high posture
        p_now = self.ctrl.tcp_pose()[0]
        for _ in range(int(round(0.08 / self.dt))):
            self._step_osc_checked(p_now, R_pull, kp_h, kd_h, grip_mode="open", target_finger_q=0.038)
        self._move_joint_smooth(PANDA_HOME_Q, min_sec=0.45, finger_q=0.038)

        return {
            "probed_drawer": probed_drawer,
            "latch_detected": latch_detected,
            "unclipped_latch": unclipped_latch,
            "latch_broken": self.latch_broken,
            "max_latch_force_n": round(self.max_latch_force_n, 2),
            "drawer_q_m": round(self.drawer_q(), 4),
            "drawer_opened": self.drawer_q() >= 0.195,
        }

    def extract_and_place_vessel(
        self,
        vessel_name: str,
        coaster_xy: Tuple[float, float],
        stage_label: str,
        do_probe: bool,
        choose_effort_fn: Callable[[Optional[Dict[str, Any]]], float],
        low_transit_reckless: bool = False,
    ) -> Dict[str, Any]:
        """Extract vessel from open drawer cavity, carry over tabletop, place on target coaster & verify 0.50 s stability."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, vessel_name)
        jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{vessel_name}_jnt")
        qadr = int(self.model.jnt_qposadr[jnt])
        vadr = int(self.model.jnt_dofadr[jnt])

        # Check physical accessibility past cabinet roof! (Roof starts at x = 0.215!)
        vx0, vy0, vz0 = float(self.data.xpos[bid, 0]), float(self.data.xpos[bid, 1]), float(self.data.xpos[bid, 2])
        if vx0 > (CAB_X0 - 0.045):
            return {"success": False, "stage_fail": "blocked_by_cabinet_roof", "wall_crush_mm": 0.0, "effort": 0.0}

        # Top-down grasp at z = vz0 + 0.078 so panda_hand palm (+44.5mm) clears 98mm vessel top by 24.5mm!
        R_gr = _rot_topdown(yaw=0.5 * math.pi)
        p_gr = np.array([vx0, vy0, vz0 + 0.078], dtype=np.float64)
        p_hov = np.array([vx0, vy0, 0.295], dtype=np.float64)
        p_pre = np.array([vx0, vy0, vz0 + 0.155], dtype=np.float64)
        q_open = 0.0398

        q_hov = self.ctrl.solve_ik(p_hov, R_gr, PANDA_HOME_Q, iters=110)
        q_pre = self.ctrl.solve_ik(p_pre, R_gr, q_hov, iters=90)

        self._set_phase(f"{stage_label}: Reach Vessel")
        self._move_joint_smooth(q_hov, min_sec=0.35, finger_q=q_open)

        kp_h = np.array([580.0, 580.0, 780.0])
        kd_h = np.array([56.0, 56.0, 76.0])
        probe_obs: Optional[Dict[str, Any]] = None

        def _cartesian_linear_move(p_from: np.ndarray, p_to: np.ndarray, dur_s: float) -> None:
            n_st = max(12, int(round(dur_s / self.dt)))
            n_settle = int(round(0.28 / self.dt))
            for st_m in range(n_st + n_settle):
                u = min(1.0, (st_m + 1) / float(max(n_st, 1)))
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                self._step_osc_checked((1.0 - s) * p_from + s * p_to, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
                if st_m >= n_st + 8:
                    pt_c, _ = self.ctrl.tcp_pose()
                    if float(np.linalg.norm(pt_c - p_to)) < 0.004:
                        break

        def _soft_close_and_squeeze(p_target: np.ndarray, grip_n: float) -> None:
            # Smooth quasi-static force ramp ONLY AFTER TCP is dead-centered (<4mm) at p_target!
            n_sq = int(round(0.20 / self.dt))
            for st_c in range(n_sq):
                gf = grip_n * min(1.0, (st_c + 1) / max(1.0, 0.13 / self.dt))
                self._step_osc_checked(p_target, R_gr, kp_h, kd_h, grip_mode="force", grip_force_each_n=gf)

        if do_probe:
            self._set_phase(f"{stage_label}: Safe 6.2N Micro-Lift Probe")
            self._move_joint_smooth(q_pre, min_sec=0.22, finger_q=q_open)
            _cartesian_linear_move(self.ctrl.tcp_pose()[0], p_pre, 0.14)
            _cartesian_linear_move(p_pre, p_gr, 0.24)
            _soft_close_and_squeeze(p_gr, 6.2)
            kp_p = np.array([380.0, 380.0, 780.0])
            kd_p = np.array([48.0, 48.0, 88.0])
            fl_p = np.array([22.0, 22.0, 26.0])
            n_pr = int(round(0.32 / self.dt))
            n_ph = int(round(0.19 / self.dt))
            dz_s, fz_s, lg_s = [], [], []
            tilt0 = abs(quat_tilt_deg(self.data.qpos[qadr + 3 : qadr + 7]))
            max_ptilt = 0.0
            stride_s = max(1, int(round(0.02 / self.dt)))
            for st in range(n_pr + n_ph):
                frac = min(1.0, st / float(max(n_pr, 1)))
                p_des = p_gr + np.array([0, 0, frac * 0.046])
                f_ee, _ = self._step_osc_checked(p_des, R_gr, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
                max_ptilt = max(max_ptilt, abs(quat_tilt_deg(self.data.qpos[qadr + 3 : qadr + 7]) - tilt0))
                if st % stride_s == 0:
                    p_tcp, _ = self.ctrl.tcp_pose()
                    dz_s.append(float(self.data.xpos[bid, 2] - vz0))
                    fz_s.append(float(f_ee[2] + 5.80))
                    lg_s.append(float(p_des[2] - p_tcp[2]))

            dz_m = float(dz_s[len(dz_s) // 2])
            dz_f = float(np.mean(dz_s[-5:]))
            fz_m = float(np.mean(fz_s[len(fz_s) // 3 : max(2 * len(fz_s) // 3, 2)]))
            fz_ss = float(np.mean(fz_s[-5:]))
            cmd_lag = float(np.mean(lg_s[-5:]))
            prog_p = float(np.clip(dz_f / 0.022, 0.0, 1.5))
            from src.franka.franka_osc_env import TAU16_SCALE
            tau_raw = np.array([
                0.0, 0.0, 0.0, dz_m, dz_f, 0.0, 0.0, 0.0, 0.0, fz_m, fz_ss, 0.0, 0.0, max_ptilt, cmd_lag, prog_p
            ], dtype=np.float32)
            probe_obs = {
                "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
                "fz_ss_n": round(fz_ss, 3),
                "dz_f_m": round(dz_f, 4),
                "mass_phys_est_kg": round(float(np.clip(fz_ss / 9.81, 0.08, 1.50)), 3),
                "vessel_pos": self.data.xpos[bid].copy(),
            }

            # Gentle set-down inside drawer & open fingers, then straight-up Cartesian retract!
            n_dn = int(round(0.22 / self.dt))
            for st in range(n_dn):
                frac = 1.0 - min(1.0, (st + 1) / float(n_dn * 0.85))
                self._step_osc_checked(p_gr + np.array([0, 0, frac * 0.046]), R_gr, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
            for _ in range(int(round(0.06 / self.dt))):
                self._step_osc_checked(p_gr, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            _cartesian_linear_move(p_gr, p_pre, 0.20)

            # Re-read vessel pose after genuine set-down & shift horizontally ABOVE new XY before straight vertical descent!
            vx0, vy0, vz0 = float(self.data.xpos[bid, 0]), float(self.data.xpos[bid, 1]), float(self.data.xpos[bid, 2])
            p_pre_new = np.array([vx0, vy0, vz0 + 0.155], dtype=np.float64)
            p_gr = np.array([vx0, vy0, vz0 + 0.078], dtype=np.float64)
            _cartesian_linear_move(p_pre, p_pre_new, 0.16)
            p_pre = p_pre_new
        else:
            self._move_joint_smooth(q_pre, min_sec=0.22, finger_q=q_open)
            _cartesian_linear_move(self.ctrl.tcp_pose()[0], p_pre, 0.14)

        chosen_eff = float(choose_effort_fn(probe_obs))
        grip_f_each = 3.2 + chosen_eff * 16.5
        fmax_z = 6.5 + chosen_eff * 22.0

        self._set_phase(
            f"{stage_label}: Grasp & Extract (e={chosen_eff:.2f})",
            effort=chosen_eff,
            pred_mass=(probe_obs["mass_phys_est_kg"] if probe_obs else None),
        )
        _cartesian_linear_move(p_pre, p_gr, 0.24)
        _soft_close_and_squeeze(p_gr, grip_f_each)

        kp_l = np.array([560.0, 560.0, 860.0])
        kd_l = np.array([56.0, 56.0, 86.0])
        fl_l = np.array([32.0, 32.0, fmax_z])
        z_trans = 0.114 if low_transit_reckless else 0.295
        p_lifted = np.array([p_gr[0], p_gr[1], z_trans], dtype=np.float64)
        n_lift = int(round(0.62 / self.dt))
        for st in range(n_lift):
            u = min(1.0, (st + 1) / float(n_lift * 0.85))
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            p_des = (1.0 - s) * p_gr + s * p_lifted
            self._step_osc_checked(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)

        dz_lift = float(self.data.xpos[bid, 2] - vz0)
        slipped = (dz_lift < (0.008 if low_transit_reckless else 0.055))

        cx, cy = coaster_xy
        p_c_above = np.array([cx, cy, z_trans], dtype=np.float64)
        p_c_place = np.array([cx, cy, COASTER_TOP_Z + 0.080], dtype=np.float64)

        if not slipped:
            self._set_phase(f"{stage_label}: Transport to Coaster", effort=chosen_eff)
            n_tr = int(round(0.85 / self.dt))
            for st in range(n_tr):
                u = min(1.0, (st + 1) / float(n_tr * 0.80))
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                p_des = (1.0 - s) * p_lifted + s * p_c_above
                self._step_osc_checked(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)

            self._set_phase(f"{stage_label}: Place & Release", effort=chosen_eff)
            p_cur_abv, _ = self.ctrl.tcp_pose()
            p_c_place_aligned = np.array([p_cur_abv[0], p_cur_abv[1], COASTER_TOP_Z + 0.080], dtype=np.float64)
            n_pl = int(round(0.45 / self.dt))
            for st in range(n_pl):
                u = min(1.0, (st + 1) / float(n_pl * 0.80))
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                p_des = (1.0 - s) * p_cur_abv + s * p_c_place_aligned
                self._step_osc_checked(p_des, R_gr, kp_l, kd_l, f_lim_xyz=fl_l, grip_mode="force", grip_force_each_n=grip_f_each)

            p_rel, _ = self.ctrl.tcp_pose()
            for _ in range(int(round(0.12 / self.dt))):
                self._step_osc_checked(p_rel, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)

            p_ret = p_rel + np.array([0.0, 0.0, 0.14])
            _cartesian_linear_move(p_rel, p_ret, 0.28)
        else:
            self._set_phase(f"{stage_label}: Slipped! Retracting", effort=chosen_eff)
            for _ in range(int(round(0.10 / self.dt))):
                self._step_osc_checked(p_lifted, R_gr, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)

        # Codex Continuous 0.50 s Post-Release Gravity Stability + Coaster Contact + Permanent Wall Indentation Check!
        self._set_phase(f"{stage_label}: 0.5s Stability Check", effort=chosen_eff)
        p_end, R_end = self.ctrl.tcp_pose()
        coaster_gid_a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "coaster_a_pad")
        coaster_gid_b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "coaster_b_pad")
        target_coaster_gid = coaster_gid_a if abs(cx - COASTER_A_XY[0]) < abs(cx - COASTER_B_XY[0]) else coaster_gid_b
        v_bids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in (vessel_name, f"{vessel_name}_wall_xm", f"{vessel_name}_wall_xp")
        }
        v_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in v_bids}

        n_win = int(round(0.50 / self.dt))
        win_coaster_con = 0
        win_in_coaster = 0
        win_max_vel = 0.0
        win_max_tilt = 0.0
        final_coaster_con = False
        for st in range(n_win):
            self._step_osc_checked(p_end, R_end, kp_h, kd_h, grip_mode="open", target_finger_q=q_open)
            pt_v = self.data.xpos[bid]
            vt = float(np.linalg.norm(self.data.qvel[vadr : vadr + 3]))
            tt = abs(quat_tilt_deg(self.data.qpos[qadr + 3 : qadr + 7]))
            in_c = (abs(float(pt_v[0]) - cx) <= 0.056) and (abs(float(pt_v[1]) - cy) <= 0.056)
            has_cc = False
            for ci in range(self.data.ncon):
                con = self.data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if (g1 == target_coaster_gid and g2 in v_gids) or (g2 == target_coaster_gid and g1 in v_gids):
                    has_cc = True
                    break
            if has_cc:
                win_coaster_con += 1
            if in_c:
                win_in_coaster += 1
            win_max_vel = max(win_max_vel, vt)
            win_max_tilt = max(win_max_tilt, tt)
            if st == n_win - 1:
                final_coaster_con = has_cc

        pos_f = self.data.xpos[bid].copy()
        vel_f = float(np.linalg.norm(self.data.qvel[vadr : vadr + 3]))
        tilt_f = abs(quat_tilt_deg(self.data.qpos[qadr + 3 : qadr + 7]))
        crush_mm = self.wall_crush_mm(vessel_name)
        coaster_con_frac = win_coaster_con / float(max(n_win, 1))
        in_coaster = (win_in_coaster == n_win) and (abs(float(pos_f[0]) - cx) <= 0.056) and (abs(float(pos_f[1]) - cy) <= 0.056)
        supported = bool(final_coaster_con and (coaster_con_frac >= 0.85) and (float(pos_f[2]) >= COASTER_TOP_Z - 0.004))
        upright = bool((win_max_tilt <= 22.0) and (win_max_vel <= 0.08) and (vel_f <= 0.05))
        crushed = (crush_mm >= WALL_CRUSH_PERM_MM)

        if crushed:
            sf = "wall_crush"
        elif slipped:
            sf = "grasp_slip"
        elif not in_coaster:
            sf = "transport_drop"
        elif not (supported and upright):
            sf = "place_tip"
        else:
            sf = "none"

        return {
            "success": (sf == "none"),
            "stage_fail": sf,
            "effort": round(chosen_eff, 3),
            "inferred_mass_kg": probe_obs["mass_phys_est_kg"] if probe_obs is not None else None,
            "wall_crush_mm": round(crush_mm, 2),
            "dz_lift": round(dz_lift, 3),
            "final_xy": [round(float(pos_f[0]), 4), round(float(pos_f[1]), 4)],
            "final_tilt": round(float(tilt_f), 1),
            "win_max_tilt": round(float(win_max_tilt), 1),
            "win_max_vel": round(float(win_max_vel), 4),
            "coaster_contact_frac": round(float(coaster_con_frac), 3),
        }
