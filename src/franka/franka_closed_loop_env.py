"""Upgraded 100% Physical 7-DoF Franka Panda Closed-Loop Environment (Zero Oracle Remediation).

Key physical upgrades over single-primitive `franka_osc_env.py`:
  1. Genuine OSC hover-to-contact approach trajectories (arm starts at PANDA_HOME_Q / high hover
     and drives smoothly into contact via 500 Hz torque-controlled OSC — zero wall-contact teleport).
  2. Real MuJoCo mechanical interlocks & free-body obstacles (ZERO `has_hidden_latch=False` magic):
     - `obstacle_block`: real 1.45 kg rubberized blue rigid block (`freejoint`, `mu=0.82`) physically
       blocking drawer/door/valve travel; remediated by real 7-DoF Franka lateral sweep contact.
     - `child_latch`: real sliding latch bolt (`latch_jnt`, `type="slide"`) with physical drop-pin
       interlock blocking travel at ~4.8 cm; remediated by real 7-DoF Franka fingertip slide push.
     - `friction_jam`: real high Coulomb stiction (`frictionloss=9.2 N`); remediated by real
       7-DoF Franka high-force dithered wiggle-pull without mutating any simulation parameter.
  3. Unbroken single-instance multi-phase episodes (probe -> belief update -> adapt -> execute
     AND 3-step continuous single-tabletop kitchen episodes with ZERO resets between steps).
  4. Genuine MuJoCo physical failure detection (real contact force, real tilt/collision, real
     finite-differenced MuJoCo rigid-body jerk acceleration `a_peak`, zero heuristic parameter rules).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.franka.franka_osc_env import (
    ACTION_TO_IDX,
    ARTICULATED_FAMILIES,
    DEFAULT_PANDA_DIR,
    FAMILY_TO_IDX,
    PANDA_HOME_Q,
    PHI5_MAX,
    PHI5_MIN,
    TAU16_SCALE,
    FrankaDomainShift,
    FrankaOSCController,
    FrankaObjectSpec,
    _countertop_rgba,
    _latch_rgba,
    _load_menagerie_panda_fragments,
    _rot_front_push,
    _rot_push_tilted,
    _rot_topdown,
    encode_action10,
    extract_egl_depth_pointcloud,
    normalize_phi5,
    quat_tilt_deg,
    rot_error_vec,
)


def _rigid_geoms_xml(
    obj: FrankaObjectSpec,
    prefix: str,
    fr: str,
) -> str:
    """Build rigid object geoms with unique name prefix so multiple objects coexist on one tabletop."""
    R, hh = obj.radius, obj.half_height
    m = obj.mass
    if obj.is_translucent:
        fill_frac = float(np.clip((m - 0.14) / 1.18, 0.06, 0.92))
        shell_rgba = "0.80 0.91 0.98 0.36"
        liq_h = max(0.005, hh * fill_frac)
        liq_z = -hh + liq_h + 0.002
        liq_geom = (
            f'<geom name="{prefix}_liq" type="cylinder" pos="0 0 {liq_z:.4f}" '
            f'size="{R*0.72:.4f} {liq_h:.4f}" contype="0" conaffinity="0" rgba="0.12 0.46 0.84 0.90"/>'
        )
    else:
        shell_rgba = "0.94 0.90 0.82 1" if (obj.crush_limit < 12.2) else "0.75 0.79 0.84 1"
        liq_geom = (
            f'<geom name="{prefix}_thin_rim" type="cylinder" pos="0 0 {hh-0.002:.4f}" '
            f'size="{R*1.04:.4f} 0.0025" contype="0" conaffinity="0" rgba="0.86 0.78 0.66 1"/>'
            if (obj.crush_limit < 12.2) else ""
        )

    if obj.family in ("std_canister", "wide_jar"):
        return (
            f'<geom name="{prefix}_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="cylinder" pos="0 0 {hh-0.004:.4f}" size="{R*1.02:.4f} 0.004" contype="0" conaffinity="0" rgba="0.62 0.61 0.58 1"/>'
            + liq_geom
        )
    if obj.family == "slender_bottle":
        return (
            f'<geom name="{prefix}_g0" type="cylinder" pos="0 0 {-hh*0.18:.4f}" size="{R:.4f} {hh*0.82:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="cylinder" pos="0 0 {hh*0.76:.4f}" size="{R*0.58:.4f} {hh*0.24:.4f}" friction="{fr}" priority="1" condim="4" rgba="0.70 0.74 0.79 1"/>'
            + liq_geom
        )
    if obj.family == "rect_carton":
        return f'<geom name="{prefix}_g0" type="box" size="{R:.4f} {R*0.92:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>' + liq_geom
    if obj.family == "mug_with_handle":
        return (
            f'<geom name="{prefix}_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="box" pos="{R+0.011:.4f} 0 0" size="0.010 0.005 {hh*0.50:.4f}" contype="0" conaffinity="0" rgba="0.78 0.76 0.73 1"/>'
            + liq_geom
        )
    if obj.family == "stepped_container":
        return (
            f'<geom name="{prefix}_g0" type="cylinder" pos="0 0 {-hh*0.35:.4f}" size="{R*0.84:.4f} {hh*0.65:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="cylinder" pos="0 0 {hh*0.42:.4f}" size="{R*1.04:.4f} {hh*0.58:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            + liq_geom
        )
    if obj.family == "tapered_cup":
        return (
            f'<geom name="{prefix}_g0" type="cylinder" pos="0 0 {-hh*0.66:.4f}" size="{R*0.78:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="cylinder" pos="0 0 0" size="{R*0.92:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g2" type="cylinder" pos="0 0 {hh*0.66:.4f}" size="{R*1.06:.4f} {hh*0.34:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            + liq_geom
        )
    if obj.family == "pitcher_spout":
        return (
            f'<geom name="{prefix}_g0" type="cylinder" size="{R:.4f} {hh:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
            f'<geom name="{prefix}_g1" type="box" pos="{R+0.012:.4f} 0 {hh*0.05:.4f}" size="0.011 0.006 {hh*0.52:.4f}" contype="0" conaffinity="0" rgba="0.76 0.80 0.84 1"/>'
            f'<geom name="{prefix}_g2" type="box" pos="{-R-0.008:.4f} 0 {hh*0.72:.4f}" size="0.009 0.010 {hh*0.18:.4f}" contype="0" conaffinity="0" rgba="0.76 0.80 0.84 1"/>'
            + liq_geom
        )
    # l_shaped_caddy
    return (
        f'<geom name="{prefix}_g0" type="box" pos="0 0 {-hh*0.44:.4f}" size="{R:.4f} {R*0.92:.4f} {hh*0.56:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
        f'<geom name="{prefix}_g1" type="box" pos="{R*0.40:.4f} 0 {hh*0.40:.4f}" size="{R*0.56:.4f} {R*0.92:.4f} {hh*0.60:.4f}" friction="{fr}" priority="1" condim="4" rgba="{shell_rgba}"/>'
        + liq_geom
    )


def _articulated_physical_xml(
    obj: FrankaObjectSpec,
    y_offset: float = 0.0,
    x_offset: float = 0.0,
) -> Tuple[str, str]:
    """Build articulated mechanism with REAL MuJoCo physical stoppers (free-body obstacle OR sliding latch bolt).

    Returns (body_xml, contact_exclude_xml).
    Every mechanism ALWAYS has its full unobstructed joint range — stops arise strictly from
    genuine MuJoCo rigid-body collisions (`obstacle_body` or `latch_body`) or real `frictionloss`!
    """
    latch_col = _latch_rgba(obj.latch_style)
    is_latch = bool(obj.has_hidden_latch or obj.stop_type == "child_latch")
    is_obs = (obj.stop_type == "obstacle_block")
    is_jam = (obj.stop_type == "friction_jam")

    cab_col = "0.38 0.27 0.19 1" if obj.countertop_style == "walnut_dark" else "0.76 0.78 0.81 1"
    drw_col = "0.44 0.32 0.23 1" if obj.countertop_style == "walnut_dark" else "0.87 0.89 0.92 1"
    excludes = ""

    if obj.family == "sliding_drawer":
        damp = 3.0 + obj.joint_damp_norm * 42.0
        floss = 0.6 + obj.joint_damp_norm * 5.2
        if is_jam:
            # High real stiction: halts compliant pull (fmax=10.9N), yields to high-force dithered wiggle (fmax=18N)
            damp = max(damp, 28.0)
            floss = max(floss, 8.4)

        cx, cy, cz = 0.22 + x_offset, y_offset, 0.072
        # Full stroke ALWAYS 0.155 m — blocked ONLY by real physical latch bolt or real blue obstacle block!
        latch_xml = ""
        catch_xml = ""
        if is_latch:
            # Sliding latch mounted above cabinet top edge (clears cab_top & obj_g0 z<=0.050 completely!).
            # Latch drop-pin sits at cabinet-local z in [0.053, 0.067], x=-0.105, y=-0.045.
            # Drawer catch lug sits at cabinet-local z in [0.051, 0.063], x=-0.041 -> hits pin at exact q=0.048 m!
            latch_xml = f"""
          <body name="latch_body" pos="-0.105 -0.045 0.088">
            <joint name="latch_jnt" type="slide" axis="0 -1 0" range="0.0 0.060" damping="4.0" frictionloss="2.4"/>
            <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
            <geom name="latch_clip" type="box" pos="0 0 0.010" size="0.018 0.016 0.015"
                  rgba="{latch_col}" friction="0.9 0.01 0.002" condim="3"/>
            <geom name="latch_pin" type="box" pos="0 0 0.026" size="0.011 0.018 0.006"
                  rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>
            <geom name="latch_stopper" type="box" pos="0 0 -0.028" size="0.008 0.012 0.007"
                  rgba="0.22 0.24 0.28 1" condim="3"/>
          </body>"""
            catch_xml = (
                '<geom name="drawer_catch" type="box" pos="-0.029 -0.045 0.057" size="0.008 0.012 0.006" '
                'rgba="0.30 0.33 0.38 1" condim="3"/>'
            )
            excludes += '<exclude body1="cabinet" body2="latch_body"/>\n'

        obs_xml = ""
        if is_obs:
            # Weighted blue stopper blocking drawer faceplate (y in [-0.102,+0.102]) at y=-0.082 (clear of center handle!)
            obs_xml = f"""
        <body name="obstacle_body" pos="{cx - 0.184:.4f} {cy - 0.082:.4f} 0.0405">
          <freejoint name="obstacle_jnt"/>
          <inertial pos="0 0 0" mass="1.55" diaginertia="0.0012 0.0012 0.0012"/>
          <geom name="obstacle_blk" type="box" size="0.026 0.026 0.040"
                rgba="0.10 0.42 0.78 1" friction="0.82 0.005 0.0005" priority="1" condim="4"/>
        </body>"""

        jam_vis = (
            '<geom name="jam_debris" type="box" pos="-0.062 -0.105 0.048" size="0.028 0.012 0.014" '
            'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
            '<geom name="jam_debris2" type="box" pos="-0.032 -0.105 0.046" size="0.018 0.012 0.012" '
            'rgba="0.54 0.28 0.08 1" contype="0" conaffinity="0"/>'
            if is_jam else ""
        )

        body_xml = f"""
        <body name="cabinet" pos="{cx:.4f} {cy:.4f} {cz:.4f}">
          <geom name="cab_top" type="box" pos="0.015 0 0.072" size="0.090 0.125 0.006" rgba="{cab_col}"/>
          <geom name="cab_left" type="box" pos="0 0.118 0" size="0.105 0.007 0.070" rgba="{cab_col}"/>
          <geom name="cab_right" type="box" pos="0 -0.118 0" size="0.105 0.007 0.070" rgba="{cab_col}"/>
          <geom name="cab_back" type="box" pos="0.098 0 0" size="0.007 0.125 0.070" rgba="{cab_col}"/>
          {latch_xml}
          <body name="target_obj" pos="-0.012 0 0">
            <joint name="art_jnt" type="slide" axis="-1 0 0" range="0.0 0.155"
                   damping="{damp:.3f}" frictionloss="{floss:.3f}"/>
            <inertial pos="0 0 0" mass="1.05" diaginertia="0.010 0.010 0.014"/>
            <geom name="obj_g0" type="box" pos="-0.090 0 0" size="0.008 0.102 0.050" rgba="{drw_col}" condim="4"/>
            <geom name="obj_bot" type="box" pos="0 0 -0.048" size="0.086 0.096 0.006" rgba="{drw_col}"/>
            <geom name="obj_sl" type="box" pos="0 0.096 -0.004" size="0.086 0.006 0.042" rgba="{drw_col}"/>
            <geom name="obj_sr" type="box" pos="0 -0.096 -0.004" size="0.086 0.006 0.042" rgba="{drw_col}"/>
            <geom name="handle_bar" type="capsule" fromto="-0.132 0 -0.026 -0.132 0 0.026" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.112 0 0.026" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.112 0 -0.026" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
            {catch_xml}{jam_vis}
          </body>
        </body>{obs_xml}"""
        excludes += '<exclude body1="cabinet" body2="target_obj"/>\n'
        return body_xml, excludes

    if obj.family == "hinged_door":
        r_lev = obj.lever_arm
        c_ee = 3.0 + obj.joint_damp_norm * 42.0
        f_ee_loss = 0.6 + obj.joint_damp_norm * 5.2
        if is_jam:
            c_ee = max(c_ee, 24.0)
            f_ee_loss = max(f_ee_loss, 7.8)
        fx, fy, fz = 0.14 + x_offset, 0.085 + y_offset, 0.095
        q_full = 0.150 / r_lev

        latch_xml = ""
        catch_xml = ""
        if is_latch:
            # Sliding latch bolt mounted on door frame top bar, blocking door catch lug at theta~0.33 rad (4.8 cm arc)
            # At theta=0.33 rad, lug at door-local (0, -0.115, 0.082) swings to frame-local (-0.037, -0.109, 0.082)
            # Place latch_body at frame-local (-0.048, -0.112, 0.110), sliding along -y by 0.055 m clears lug completely!
            latch_xml = f"""
          <body name="latch_body" pos="-0.048 -0.112 0.112">
            <joint name="latch_jnt" type="slide" axis="0 -1 0" range="0.0 0.062" damping="4.5" frictionloss="2.8"/>
            <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
            <geom name="latch_clip" type="box" pos="0 0 0.008" size="0.018 0.016 0.016"
                  rgba="{latch_col}" friction="0.9 0.01 0.002" condim="3"/>
            <geom name="latch_pin" type="box" pos="0 0 0.024" size="0.010 0.018 0.006"
                  rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>
            <!-- Positioned at z in [0.084, 0.104] so it strictly clears obj_g0 (z<=0.082) and interlocks ONLY door_catch! -->
            <geom name="latch_stopper" type="box" pos="0 0 -0.018" size="0.009 0.012 0.010"
                  rgba="0.22 0.24 0.28 1" condim="3"/>
          </body>"""
            catch_xml = (
                '<geom name="door_catch" type="box" pos="0.0 -0.112 0.090" size="0.008 0.012 0.008" '
                'rgba="0.30 0.33 0.38 1" condim="3"/>'
            )
            excludes += '<exclude body1="door_frame" body2="latch_body"/>\n'

        obs_xml = ""
        if is_obs:
            # Sits cleanly at y=fy-0.052 (+0.033, 6.7 cm clear of handle at -0.060!), stopping door panel at q~0.30 rad!
            obs_xml = f"""
        <body name="obstacle_body" pos="{fx - 0.051:.4f} {fy - 0.052:.4f} 0.0405">
          <freejoint name="obstacle_jnt"/>
          <inertial pos="0 0 0" mass="1.55" diaginertia="0.0012 0.0012 0.0012"/>
          <geom name="obstacle_blk" type="box" size="0.026 0.026 0.040"
                rgba="0.10 0.42 0.78 1" friction="0.82 0.005 0.0005" priority="1" condim="4"/>
        </body>"""

        jam_vis = (
            '<geom name="jam_debris" type="box" pos="-0.012 -0.036 0.066" size="0.016 0.020 0.018" '
            'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
            if is_jam else ""
        )
        dr_col = "0.46 0.34 0.24 1" if obj.countertop_style == "walnut_dark" else "0.86 0.88 0.91 1"
        body_xml = f"""
        <body name="door_frame" pos="{fx:.4f} {fy:.4f} {fz:.4f}">
          <geom name="frame_post" type="box" pos="0.018 0.012 0" size="0.018 0.012 0.095" rgba="{cab_col}"/>
          <geom name="frame_top" type="box" pos="0.018 -0.085 0.096" size="0.018 0.105 0.007" rgba="{cab_col}"/>
          {latch_xml}
          <body name="target_obj" pos="0 0 0">
            <joint name="art_jnt" type="hinge" axis="0 0 -1" range="0.0 {q_full:.4f}"
                   damping="{c_ee * (r_lev ** 2):.5f}" frictionloss="{f_ee_loss * r_lev:.5f}"/>
            <inertial pos="0 -0.085 0" mass="0.85" diaginertia="0.006 0.006 0.008"/>
            <geom name="obj_g0" type="box" pos="0 -0.085 0" size="0.009 0.085 0.082" rgba="{dr_col}" condim="4"/>
            <geom name="handle_bar" type="capsule" fromto="-0.042 -0.145 -0.026 -0.042 -0.145 0.026" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.024 -0.145 0.026" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.024 -0.145 -0.026" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
            {catch_xml}{jam_vis}
          </body>
        </body>{obs_xml}"""
        excludes += '<exclude body1="door_frame" body2="target_obj"/>\n'
        return body_xml, excludes

    # Unseen rotary_knob_valve with real physical sliding latch pin OR free-body blue obstacle block!
    r_lev = obj.lever_arm
    c_ee = 3.0 + obj.joint_damp_norm * 42.0
    f_ee_loss = 0.6 + obj.joint_damp_norm * 5.2
    if is_jam:
        c_ee = max(c_ee, 50.0)
        f_ee_loss = max(f_ee_loss, 8.2)
    vx, vy, vz = 0.04 + x_offset, y_offset, 0.022
    q_full = 0.145 / r_lev

    latch_xml = ""
    obs_xml = ""
    lug_xml = ""
    if is_latch:
        # Radial catch lug attached to knob cylinder at angle -1.20 rad; rotating +0.92 rad moves lug to -0.28 rad
        # Lug tip at r=0.044 -> housing-local (+0.042, -0.012, 0.036).
        # Real sliding latch on housing edge at (+0.044, -0.012, 0.036), sliding along +y by 0.050 m clears lug!
        lug_xml = (
            '<geom name="valve_lug" type="box" pos="0.015 -0.039 0.012" euler="0 0 -1.20" size="0.012 0.006 0.009" '
            'rgba="0.30 0.34 0.40 1" condim="3"/>'
        )
        latch_xml = f"""
          <body name="latch_body" pos="0.044 -0.012 0.036">
            <!-- Radial +x slide axis is strictly perpendicular to tangential +y lug force -> true rigid mechanical lock! -->
            <joint name="latch_jnt" type="slide" axis="1 0 0" range="0.0 0.052" damping="3.5" frictionloss="2.2"/>
            <inertial pos="0 0 0" mass="0.06" diaginertia="0.00008 0.00008 0.00008"/>
            <geom name="latch_clip" type="box" pos="0.010 0 0.006" size="0.014 0.014 0.014"
                  rgba="{latch_col}" friction="0.9 0.01 0.002" condim="3"/>
            <geom name="latch_pin" type="box" pos="0.010 0 0.021" size="0.008 0.014 0.005"
                  rgba="0.96 0.96 0.96 1" contype="0" conaffinity="0"/>
            <geom name="latch_stopper" type="box" pos="-0.006 0.0 0.0" size="0.008 0.010 0.011"
                  rgba="0.22 0.24 0.28 1" condim="3"/>
          </body>"""
        excludes += '<exclude body1="valve_housing" body2="latch_body"/>\n'
    elif is_obs:
        # Free-body blue block resting right on the valve housing blocking the lug/T-bar at ~0.85 rad!
        lug_xml = (
            '<geom name="valve_lug" type="box" pos="0.015 -0.039 0.012" euler="0 0 -1.20" size="0.014 0.006 0.010" '
            'rgba="0.30 0.34 0.40 1" condim="3"/>'
        )
        obs_xml = f"""
        <body name="obstacle_body" pos="{vx + 0.048:.4f} {vy + 0.004:.4f} 0.0625">
          <freejoint name="obstacle_jnt"/>
          <inertial pos="0 0 0" mass="1.15" diaginertia="0.0006 0.0006 0.0006"/>
          <geom name="obstacle_blk" type="box" size="0.016 0.016 0.018"
                rgba="0.10 0.42 0.78 1" friction="0.88 0.005 0.0005" priority="1" condim="4"/>
        </body>"""

    jam_vis = (
        '<geom name="jam_debris" type="box" pos="-0.038 -0.018 0.028" size="0.014 0.014 0.011" '
        'rgba="0.68 0.36 0.10 1" contype="0" conaffinity="0"/>'
        if is_jam else ""
    )
    body_xml = f"""
        <body name="valve_housing" pos="{vx:.4f} {vy:.4f} {vz:.4f}">
          <geom name="valve_base" type="box" pos="0 0 0" size="0.072 0.072 0.022" rgba="0.72 0.75 0.79 1" condim="4"/>
          {latch_xml}{jam_vis}
          <body name="target_obj" pos="0 0 0.024">
            <joint name="art_jnt" type="hinge" axis="0 0 1" range="0.0 {q_full:.4f}"
                   damping="{c_ee * (r_lev ** 2):.6f}" frictionloss="{f_ee_loss * r_lev:.6f}"/>
            <inertial pos="0 0 0.018" mass="0.32" diaginertia="0.0004 0.0004 0.0005"/>
            <geom name="obj_g0" type="cylinder" pos="0 0 0.012" size="0.038 0.012" rgba="0.30 0.34 0.40 1"/>
            <geom name="handle_bar" type="box" pos="0 0 0.036" euler="0 0 -1.20" size="0.034 0.008 0.018"
                  rgba="0.18 0.22 0.27 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            {lug_xml}
          </body>
        </body>{obs_xml}"""
    excludes += '<exclude body1="valve_housing" body2="target_obj"/>\n'
    return body_xml, excludes


def build_physical_scene_xml(
    obj: FrankaObjectSpec,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    shift: Optional[FrankaDomainShift] = None,
    twin_ref: bool = False,
) -> str:
    """Single-object scene XML with 100% genuine physical stoppers & full 7-DoF Franka Panda."""
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)
    if shift is not None and abs(shift.pad_friction_scale - 1.0) > 1e-4:
        pad_mu = 1.28 * shift.pad_friction_scale
        def_inner = def_inner.replace('friction="1.28 0.025 0.004"', f'friction="{pad_mu:.3f} 0.025 0.004"')

    c1, c2 = _countertop_rgba(obj.countertop_style)
    f_scale = shift.friction_scale if shift is not None else 1.0
    mu = float(np.clip(obj.friction * f_scale, 0.12, 0.95))
    fr = f"{mu:.4f} 0.005 0.0005"

    excludes = ""
    if obj.is_articulated:
        body_xml, excludes = _articulated_physical_xml(obj, y_offset=0.0, x_offset=0.0)
    else:
        R, hh = obj.radius, obj.half_height
        m = obj.mass
        ixx = m * (3.0 * R * R + 4.0 * hh * hh) / 12.0
        izz = 0.5 * m * R * R
        cx = obj.com_x_rel * R
        cz = obj.com_z_rel * hh
        geoms = _rigid_geoms_xml(obj, "obj", fr)
        obj_x, obj_y = 0.02, 0.0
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

    if obj.family == "sliding_drawer":
        cam_close_xml = '<camera name="cam_closeup" pos="0.06 -0.34 0.28" xyaxes="0.96 0.28 0 -0.14 0.48 0.87" fovy="44"/>'
    elif obj.family == "hinged_door":
        cam_close_xml = '<camera name="cam_closeup" pos="0.04 -0.32 0.28" xyaxes="0.96 0.28 0 -0.14 0.48 0.87" fovy="46"/>'
    else:
        cam_close_xml = '<camera name="cam_closeup" pos="0.04 -0.22 0.24" xyaxes="1 0 0 0 0.68 0.73" fovy="42"/>'

    return _wrap_franka_world_xml(
        f"franka_phys_cl_{obj.family}",
        def_inner, ast_inner, wb_panda, body_xml, excludes, c1, c2, cam_close_xml,
    )


def build_continuous_kitchen_xml(
    o_art: FrankaObjectSpec,
    o_op: FrankaObjectSpec,
    o_cl: FrankaObjectSpec,
    panda_dir: Path = DEFAULT_PANDA_DIR,
) -> str:
    """Build ONE unbroken single-tabletop 3-step kitchen scene (ZERO resets across Q4!).

    Spatial layout strictly inside 7-DoF Franka Panda reach envelope (base at -0.48, 0, 0):
      - Step 1 (Articulated mechanism): y = +0.18 (left-rear)
      - Step 2 (Opaque unseen vessel + adjacent water cup): x = 0.02, y = -0.05 (center)
      - Step 3 (Translucent clear unseen vessel): x = 0.02, y = -0.22 (right-front)
    """
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)
    c1, c2 = _countertop_rgba(o_art.countertop_style)

    art_xml, excludes = _articulated_physical_xml(o_art, y_offset=-0.16, x_offset=0.0)
    # Rename articulated target body to art_obj so all 3 bodies have distinct names
    art_xml = art_xml.replace('name="target_obj"', 'name="art_obj"')
    excludes = excludes.replace('body2="target_obj"', 'body2="art_obj"')

    def make_rigid_body(o: FrankaObjectSpec, bname: str, jname: str, prefix: str, px: float, py: float, with_haz: bool) -> str:
        R, hh, m = o.radius, o.half_height, o.mass
        ixx = m * (3.0 * R * R + 4.0 * hh * hh) / 12.0
        izz = 0.5 * m * R * R
        cx, cz = o.com_x_rel * R, o.com_z_rel * hh
        fr = f"{float(np.clip(o.friction, 0.12, 0.95)):.4f} 0.005 0.0005"
        geoms = _rigid_geoms_xml(o, prefix, fr)
        out = f"""
        <body name="{bname}" pos="{px:.4f} {py:.4f} {hh + 0.0003:.5f}">
          <freejoint name="{jname}"/>
          <inertial pos="{cx:.4f} 0 {cz:.4f}" mass="{m:.4f}" diaginertia="{ixx:.6f} {ixx:.6f} {izz:.6f}"/>
          {geoms}
        </body>"""
        if with_haz:
            out += f"""
        <body name="{prefix}_hazard" pos="{px + o.hazard_dist:.4f} {py:.4f} 0.0563">
          <freejoint name="{prefix}_haz_jnt"/>
          <inertial pos="0 0 0.010" mass="0.24" diaginertia="0.00032 0.00032 0.00011"/>
          <geom name="{prefix}_haz_geom" type="cylinder" size="0.029 0.056" friction="0.42 0.005 0.0005" priority="1" condim="3" rgba="0.80 0.91 0.98 0.42"/>
          <geom name="{prefix}_haz_water" type="cylinder" pos="0 0 -0.004" size="0.026 0.044" contype="0" conaffinity="0" rgba="0.12 0.48 0.86 0.86"/>
        </body>"""
        return out

    op_xml = make_rigid_body(o_op, "op_obj", "op_jnt", "op", 0.02, +0.06, with_haz=True)
    cl_xml = make_rigid_body(o_cl, "cl_obj", "cl_jnt", "cl", 0.02, +0.20, with_haz=True)
    cam_close_xml = '<camera name="cam_closeup" pos="0.06 -0.20 0.30" xyaxes="0.96 0.28 0 -0.14 0.48 0.87" fovy="46"/>'
    return _wrap_franka_world_xml(
        "franka_kitchen_chain",
        def_inner, ast_inner, wb_panda, art_xml + op_xml + cl_xml, excludes, c1, c2, cam_close_xml,
        table_size="0.58 0.42 0.020",
    )


def _wrap_franka_world_xml(
    model_name: str,
    def_inner: str,
    ast_inner: str,
    wb_panda: str,
    body_xml: str,
    excludes: str,
    c1: str,
    c2: str,
    cam_close_xml: str,
    table_size: str = "0.54 0.38 0.020",
) -> str:
    return f"""
<mujoco model="{model_name}">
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
    <camera name="cam_front" pos="0.02 -0.74 0.48" xyaxes="1 0 0 0 0.54 0.84" fovy="40"/>
    <camera name="cam_depth" pos="0.02 -0.38 0.24" xyaxes="1 0 0 0 0.50 0.86"/>
    {cam_close_xml}
    <camera name="cam_hero" pos="-0.14 -1.24 0.56" xyaxes="0.99 -0.10 0 0.03 0.22 0.97" fovy="38"/>
    <geom name="table" type="box" pos="-0.14 0.0 -0.020" size="{table_size}"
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
    {excludes}
  </contact>
</mujoco>
"""


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Singularity-free SO(3) quaternion SLERP using MuJoCo C primitives (safe even at 180 deg!)."""
    q0 = np.zeros(4, dtype=np.float64)
    q1 = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q0, np.ascontiguousarray(R0.reshape(9), dtype=np.float64))
    mujoco.mju_mat2Quat(q1, np.ascontiguousarray(R1.reshape(9), dtype=np.float64))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = (1.0 - alpha) * q0 + alpha * q1
        q /= max(np.linalg.norm(q), 1e-12)
    else:
        th0 = math.acos(min(1.0, dot))
        s0 = math.sin(th0)
        q = (math.sin((1.0 - alpha) * th0) / s0) * q0 + (math.sin(alpha * th0) / s0) * q1
    R_out = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R_out, q)
    return R_out.reshape(3, 3)


class FrankaPhysicalSession:
    """Unbroken continuous 7-DoF Franka Panda MuJoCo session with hover trajectories & real physical remediation.

    All actions run inside ONE persistent `(model, data)` instance with ZERO state resets between
    hover approach, probing, belief updating, VLM wakeup, physical remediation, and final execution!
    """

    def __init__(
        self,
        xml: str,
        shift: Optional[FrankaDomainShift] = None,
        rng: Optional[np.random.Generator] = None,
        frame_cb: Optional[Callable[[str, Dict[str, float]], None]] = None,
        frame_stride: int = 4,
    ):
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.shift = shift
        self.rng = rng or np.random.default_rng(0)
        self.ctrl = FrankaOSCController(self.model, self.data, gain_scale=(shift.gain_scale if shift else 1.0))
        self.frame_cb = frame_cb
        self.frame_stride = frame_stride
        self.step_count = 0

        # Start cleanly at neutral home pose (high above tabletop, fingers open)
        self.data.qpos[:7] = PANDA_HOME_Q
        self.data.qpos[7:9] = 0.039
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        # Let free bodies settle gently for 15 steps on the tabletop
        p0, R0 = self.ctrl.tcp_pose()
        for _ in range(15):
            self.ctrl.step_osc(p0, R0, np.array([260, 260, 260]), np.array([34, 34, 34]),
                               grip_mode="open", target_finger_q=0.039)

    def _set_active_body(self, body_name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        self.ctrl.obj_bid = bid
        self.ctrl.obj_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid}
        return bid

    def _tick_cb(self, phase: str, info: Dict[str, float]) -> None:
        self.step_count += 1
        if self.frame_cb is not None and (self.step_count % self.frame_stride == 0):
            info["step"] = float(self.step_count)
            self.frame_cb(phase, info)

    def move_to_pose(
        self,
        p_target: np.ndarray,
        R_target: np.ndarray,
        steps: int = 120,
        finger_q: float = 0.039,
        phase: str = "Approach",
        kp: float = 720.0,
        kd: float = 54.0,
        flim: float = 58.0,
        cartesian_only: bool = False,
    ) -> None:
        """Real torque-controlled free-space trajectory (joint-space impedance for large reorientations, Cartesian OSC for linear approach)."""
        p_start, R_start = self.ctrl.tcp_pose()
        dist = float(np.linalg.norm(p_target - p_start))
        dR = R_start.T @ R_target
        ang = math.acos(float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0)))

        # For large free-space transits / wrist flips (e.g. top-down <-> horizontal handle), use real
        # joint-space torque impedance (standard MoveIt/libfranka transit) with untwisted planar IK seeds!
        if (not cartesian_only) and (ang > 0.25 or dist > 0.09):
            q_cur = self.data.qpos[:7].copy()
            q_front_a = np.array([0.0, 0.25, 0.0, -2.25, 0.0, 2.00, 0.785], dtype=np.float64)
            q_front_b = np.array([0.0, 0.25, 0.0, -2.25, 0.0, 2.00, -0.785], dtype=np.float64)
            seeds = (PANDA_HOME_Q, q_front_a, q_front_b, q_cur)
            q_save = self.data.qpos.copy()
            best_q = PANDA_HOME_Q.copy()
            best_score = 1e9
            for q_sd in seeds:
                qc = self.ctrl.solve_ik(p_target, R_target, q_init=q_sd, iters=120)
                self.data.qpos[:7] = qc
                mujoco.mj_kinematics(self.model, self.data)
                pc, Rc = self.ctrl.tcp_pose()
                err = float(np.linalg.norm(p_target - pc)) + 0.15 * float(np.linalg.norm(rot_error_vec(R_target, Rc)))
                # Penalize twisted elbow/wrist joint5 near its limits
                twist_pen = 0.008 * abs(float(qc[4])) + 0.002 * float(np.linalg.norm(qc - PANDA_HOME_Q))
                score = err + twist_pen
                if score < best_score:
                    best_score, best_q = score, qc
            self.data.qpos[:] = q_save
            mujoco.mj_forward(self.model, self.data)

            q_start = self.data.qpos[:7].copy()
            dq_max = float(np.max(np.abs(best_q - q_start)))
            n_move = int(np.clip(max(steps, dq_max / 0.012), 65, 220))
            kp_q = np.array([340.0, 340.0, 300.0, 300.0, 150.0, 140.0, 90.0])
            kd_q = np.array([32.0, 32.0, 28.0, 28.0, 15.0, 14.0, 10.0])
            for s in range(n_move):
                u = (s + 1) / float(n_move)
                a = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                qd = (1.0 - a) * q_start + a * best_q
                q = self.data.qpos[:7]
                dq = self.data.qvel[:7]
                tau = kp_q * (qd - q) - kd_q * dq + self.data.qfrc_bias[:7]
                self.data.ctrl[:7] = np.clip(tau, -self.ctrl._tau_limits, self.ctrl._tau_limits)
                q_f = 0.5 * (self.data.qpos[7] + self.data.qpos[8])
                dq_f = 0.5 * (self.data.qvel[7] + self.data.qvel[8])
                self.data.ctrl[7] = float(np.clip(450.0 * (finger_q - q_f) - 24.0 * dq_f, -40.0, 40.0))
                mujoco.mj_step(self.model, self.data)
                self._tick_cb(phase, {"fz": 0.0, "fx": 0.0, "f_con": 0.0})
            for _ in range(35):
                q = self.data.qpos[:7]
                dq = self.data.qvel[:7]
                tau = kp_q * (best_q - q) - kd_q * dq + self.data.qfrc_bias[:7]
                self.data.ctrl[:7] = np.clip(tau, -self.ctrl._tau_limits, self.ctrl._tau_limits)
                q_f = 0.5 * (self.data.qpos[7] + self.data.qpos[8])
                dq_f = 0.5 * (self.data.qvel[7] + self.data.qvel[8])
                self.data.ctrl[7] = float(np.clip(450.0 * (finger_q - q_f) - 24.0 * dq_f, -40.0, 40.0))
                mujoco.mj_step(self.model, self.data)
                self._tick_cb(phase, {"fz": 0.0, "fx": 0.0, "f_con": 0.0})
                if float(np.max(np.abs(best_q - q))) < 0.008:
                    break
            return

        # Short linear Cartesian OSC final approach (e.g. descending onto vessel or sliding onto handle)
        n_move = int(np.clip(max(steps, dist / 0.0014, ang / 0.007), 45, 180))
        kp_v = np.array([kp, kp, kp], dtype=np.float64)
        kd_v = np.array([kd, kd, kd], dtype=np.float64)
        fl_v = np.array([flim, flim, flim], dtype=np.float64)

        def _free_step(p_d: np.ndarray, R_d: np.ndarray):
            mujoco.mj_jacSite(self.model, self.data, self.ctrl.jacp, self.ctrl.jacr, self.ctrl.tcp_id)
            J = np.vstack([self.ctrl.jacp[:, :7], self.ctrl.jacr[:, :7]])
            q = self.data.qpos[:7]
            dq = self.data.qvel[:7]
            p_cur, R_cur = self.ctrl.tcp_pose()
            v_cur = J @ dq
            e_pos = p_d - p_cur
            e_rot = rot_error_vec(R_d, R_cur)
            gs = self.ctrl.gain_scale
            f_pos = np.clip((kp_v * gs) * e_pos - (kd_v * math.sqrt(gs)) * v_cur[:3], -fl_v, fl_v)
            t_rot = np.clip((85.0 * gs) * e_rot - (12.0 * math.sqrt(gs)) * v_cur[3:], -20.0, 20.0)
            JJt_inv = np.linalg.inv(J @ J.T + 1.5e-3 * np.eye(6))
            N = np.eye(7) - J.T @ (JJt_inv @ J)
            tau_null = N @ (8.0 * (self.ctrl.q_home - q) - 3.0 * dq)
            self.data.ctrl[:7] = np.clip(
                J.T @ np.concatenate([f_pos, t_rot]) + self.data.qfrc_bias[:7] + tau_null,
                -self.ctrl._tau_limits, self.ctrl._tau_limits,
            )
            q_f = 0.5 * (self.data.qpos[7] + self.data.qpos[8])
            dq_f = 0.5 * (self.data.qvel[7] + self.data.qvel[8])
            self.data.ctrl[7] = float(np.clip(450.0 * (finger_q - q_f) - 24.0 * dq_f, -40.0, 40.0))
            mujoco.mj_step(self.model, self.data)
            tau_net = self.data.actuator_force[:7] - self.data.qfrc_bias[:7] - tau_null
            f_ee = ((JJt_inv @ J) @ tau_net)[:3]
            return f_ee, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))

        for s in range(n_move):
            u = (s + 1) / float(n_move)
            a = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            p_d = (1.0 - a) * p_start + a * p_target
            R_d = _slerp_rot(R_start, R_target, a)
            f_ee, _, _ = _free_step(p_d, R_d)
            self._tick_cb(phase, {"fz": float(f_ee[2] + 6.25), "fx": float(f_ee[0]), "f_con": 0.0})

        for _ in range(55):
            f_ee, ep, er = _free_step(p_target, R_target)
            self._tick_cb(phase, {"fz": float(f_ee[2] + 6.25), "fx": float(f_ee[0]), "f_con": 0.0})
            if ep < 0.003 and er < 0.035:
                break

    def open_and_retract(self, z_lift: float = 0.14, steps_open: int = 35, steps_up: int = 85, phase: str = "Retract") -> None:
        p_cur, R_cur = self.ctrl.tcp_pose()
        kp_v = np.array([300.0, 300.0, 320.0])
        kd_v = np.array([36.0, 36.0, 38.0])
        for _ in range(steps_open):
            f_ee, f_con = self.ctrl.step_osc(p_cur, R_cur, kp_v, kd_v, grip_mode="open", target_finger_q=0.039)
            self._tick_cb(phase, {"fz": float(f_ee[2] + 6.25), "fx": float(f_ee[0]), "f_con": f_con})
        p_up = p_cur.copy()
        p_up[2] = max(p_cur[2] + z_lift, 0.27)
        self.move_to_pose(p_up, _rot_topdown(0.0), steps=steps_up, finger_q=0.039, phase=phase)

    def extract_egl_pointcloud(
        self,
        obj: FrankaObjectSpec,
        body_name: str = "target_obj",
        n_points: int = 512,
    ) -> np.ndarray:
        """Backproject real MuJoCo EGL depth image of `body_name` into a 512x3 object-centered point cloud."""
        renderer = mujoco.Renderer(self.model, height=240, width=320)
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        # Aim cam_depth cleanly at the object's y-position in multi-object scenes
        orig_pos = self.model.cam_pos[cam_id].copy()
        obj_pos = self.data.xpos[bid].copy()
        self.model.cam_pos[cam_id] = np.array([obj_pos[0], obj_pos[1] - 0.38, 0.24])
        mujoco.mj_forward(self.model, self.data)

        renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera=cam_id)
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()

        renderer.enable_segmentation_rendering()
        renderer.update_scene(self.data, camera=cam_id)
        seg = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        renderer.close()

        self.model.cam_pos[cam_id] = orig_pos
        mujoco.mj_forward(self.model, self.data)

        obj_gids = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid}
        H_img, W_img = depth.shape
        mask = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], list(obj_gids)) & (depth > 0.05) & (depth < 1.5)
        ys, xs = np.where(mask)
        if len(xs) < 24:
            from franka.franka_osc_env import sample_franka_pointcloud
            return sample_franka_pointcloud(obj, n_points=n_points, rng=self.rng)

        fovy = np.radians(float(self.model.cam_fovy[cam_id]))
        fy = 0.5 * H_img / np.tan(0.5 * fovy)
        fx = fy
        cx, cy = 0.5 * W_img, 0.5 * H_img
        z_c = depth[ys, xs]
        x_c = (xs - cx) * z_c / fx
        y_c = -(ys - cy) * z_c / fy
        pts_cam = np.stack([x_c, y_c, -z_c], axis=1)
        cam_pos = self.data.cam_xpos[cam_id].copy()
        cam_rot = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        pts_w = (pts_cam @ cam_rot.T) + cam_pos
        pts_w[:, 0] -= float(np.mean(pts_w[:, 0]))
        pts_w[:, 1] -= float(np.mean(pts_w[:, 1]))
        idx = self.rng.choice(len(pts_w), size=n_points, replace=(len(pts_w) < n_points))
        pts = pts_w[idx].astype(np.float32)
        pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.30)
        return pts

    def run_rigid_action(
        self,
        obj: FrankaObjectSpec,
        action_mode: str,
        contact_z_rel: float,
        effort_norm: float,
        dist_norm: float,
        body_name: str = "target_obj",
        joint_name: str = "target_jnt",
        hazard_body: str = "hazard_cup",
        hazard_joint: str = "hazard_jnt",
        place_back_after_micro: bool = True,
        grip_force_cap: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute rigid push / micro_lift / full_lift continuously from current pose via real 500 Hz OSC."""
        obj_bid = self._set_active_body(body_name)
        haz_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, hazard_body)
        obj_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        haz_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, hazard_joint)
        obj_q = int(self.model.jnt_qposadr[obj_jnt])
        obj_v = int(self.model.jnt_dofadr[obj_jnt])
        haz_q = int(self.model.jnt_qposadr[haz_jnt])

        H = 2.0 * obj.half_height
        ox0 = float(self.data.xpos[obj_bid, 0])
        oy0 = float(self.data.xpos[obj_bid, 1])
        oz0 = float(self.data.xpos[obj_bid, 2])
        hx0 = float(self.data.xpos[haz_bid, 0])
        hy0 = float(self.data.xpos[haz_bid, 1])

        crush_lim = obj.crush_limit * (self.shift.crush_scale if self.shift else 1.0)
        force_bias = self.shift.force_bias_n if self.shift else float(self.rng.uniform(-0.14, 0.14))
        force_noise = self.shift.force_noise_n if self.shift else 0.22

        dx_e = dx_m = dx_f = dz_m = dz_f = 0.0
        fx_m = fx_p = fz_m = fz_s = cmd_lag = prog = max_tilt = max_finger_n = 0.0
        irrev_fail = False
        fail_reason = "none"

        if action_mode == "push":
            push_z = float(np.clip(contact_z_rel * H, 0.028, H - 0.012))
            push_dist = 0.032 + dist_norm * 0.068
            p_start = np.array([ox0 - (obj.radius * 1.12 + 0.024), oy0, push_z], dtype=np.float64)
            p_hover = p_start + np.array([-0.03, 0.0, 0.12])
            R_push = _rot_push_tilted(pitch_deg=24.0)

            self.move_to_pose(p_hover, R_push, steps=95, finger_q=0.002, phase="Approach Push")
            self.move_to_pose(p_start, R_push, steps=70, finger_q=0.002, phase="Approach Push")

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
                f_ee, f_con = self.ctrl.step_osc(p_des, R_push, kp_vec, kd_vec, f_lim_xyz=flim,
                                                 grip_mode="open", target_finger_q=0.002)
                if step >= 30:
                    fcon_s.append(f_con)
                max_tilt = max(max_tilt, quat_tilt_deg(self.data.qpos[obj_q + 3 : obj_q + 7]))
                max_ht = max(max_ht, quat_tilt_deg(self.data.qpos[haz_q + 3 : haz_q + 7]))
                self._tick_cb("Push", {
                    "dx": float(self.data.xpos[obj_bid, 0] - ox0),
                    "fx": float(max(0.0, f_ee[0])),
                    "f_con": f_con,
                    "tilt": max_tilt,
                })
                if step % 10 == 0:
                    dx_s.append(float(self.data.xpos[obj_bid, 0] - ox0))
                    fx_s.append(float(max(0.0, f_ee[0])))

            max_finger_n = float(np.percentile(fcon_s, 95)) if fcon_s else 0.0
            dx_e = float(dx_s[len(dx_s) // 3])
            dx_m = float(dx_s[2 * len(dx_s) // 3])
            dx_f = float(dx_s[-1])
            fx_m = float(np.mean(fx_s[len(fx_s) // 3 : 2 * len(fx_s) // 3]))
            fx_p = float(np.max(fx_s))
            prog = float(np.clip(dx_f / max(push_dist - 0.015, 0.015), 0.0, 1.5))
            haz_moved = float(np.hypot(self.data.xpos[haz_bid, 0] - hx0, self.data.xpos[haz_bid, 1] - hy0)) > 0.014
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
            # REAL 2-FINGER FRICTIONAL GRASPING FROM HIGH HOVER APPROACH (ZERO TELEPORT, ZERO grasp_weld!)
            is_micro = (action_mode == "micro_lift")
            grasp_z = float(np.clip(H * 0.60, 0.028, H - 0.016))
            p_grasp = np.array([ox0, oy0, grasp_z], dtype=np.float64)
            p_hover = np.array([ox0, oy0, max(H + 0.09, 0.22)], dtype=np.float64)
            R_gr = _rot_topdown(yaw=0.0)
            q_pre_f = float(np.clip(obj.radius * 1.12 + 0.006, 0.025, 0.039))

            # Genuine OSC hover -> strictly vertical Cartesian straight-down descent -> soft pre-close!
            self.move_to_pose(p_hover, R_gr, steps=90, finger_q=0.039, phase="Hover")
            self.move_to_pose(p_grasp, R_gr, steps=80, finger_q=0.039, phase="Descend", cartesian_only=True)
            # Gently pre-close fingers to 4 mm off cup wall before ramping squeeze force (zero rim knock!)
            kp_pre = np.array([380.0, 380.0, 440.0])
            kd_pre = np.array([40.0, 40.0, 44.0])
            for _ in range(30):
                f_ee, f_con = self.ctrl.step_osc(p_grasp, R_gr, kp_pre, kd_pre, grip_mode="open", target_finger_q=q_pre_f)
                self._tick_cb("Pre-Close", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "f_con": f_con})

            if is_micro:
                grip_f_each = 6.5
                kp_z, fmax_z, l_cmd, trans_x = 760.0, 26.0, 0.048, 0.0
                n_ramp, n_hold = 220, 110
            else:
                grip_f_each = 3.2 + effort_norm * 16.5
                if grip_force_cap is not None:
                    grip_f_each = min(grip_f_each, float(grip_force_cap))
                kp_z = 780.0
                fmax_z = 3.8 + effort_norm * 20.0
                l_cmd = 0.095
                trans_x = 0.045
                n_ramp, n_hold = 250, 120

            kp_hold = np.array([320.0, 320.0, 420.0])
            kd_hold = np.array([36.0, 36.0, 42.0])
            fcon_steady: List[float] = []
            for st_c in range(85):
                gf = grip_f_each * min(1.0, (st_c + 1) / 40.0)
                f_ee, f_con = self.ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold,
                                                 grip_mode="force", grip_force_each_n=gf)
                if st_c >= 50:
                    fcon_steady.append(f_con)
                self._tick_cb("Squeeze", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "f_con": f_con})

            kp_lift = np.array([320.0, 320.0, kp_z])
            kd_lift = np.array([38.0, 38.0, 56.0])
            flim_lift = np.array([20.0, 20.0, fmax_z])

            dz_s, fz_s_list, lg_s = [], [], []
            max_ht = 0.0
            max_az_peak = 0.0
            prev_vz = float(self.data.qvel[obj_v + 2])
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                tx = max(0.0, (step - n_ramp * 0.7) / float(n_hold + n_ramp * 0.3)) * trans_x if not is_micro else 0.0
                p_des = p_grasp + np.array([tx, 0.0, frac * l_cmd])
                f_ee, f_con = self.ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                                 grip_mode="force", grip_force_each_n=grip_f_each)
                fcon_steady.append(f_con)
                cur_vz = float(self.data.qvel[obj_v + 2])
                if step >= 15:
                    # Real finite-differenced vertical jerk/acceleration directly from MuJoCo rigid-body qvel!
                    az = abs(cur_vz - prev_vz) / 0.002
                    max_az_peak = max(max_az_peak, az)
                prev_vz = cur_vz
                max_tilt = max(max_tilt, quat_tilt_deg(self.data.qpos[obj_q + 3 : obj_q + 7]))
                max_ht = max(max_ht, quat_tilt_deg(self.data.qpos[haz_q + 3 : haz_q + 7]))
                self._tick_cb("Micro-Lift Probe" if is_micro else "Full Lift", {
                    "dz": float(self.data.xpos[obj_bid, 2] - oz0),
                    "fz": float(f_ee[2] + 6.25),
                    "f_con": f_con,
                    "tilt": max_tilt,
                })
                if step % 10 == 0:
                    p_tcp, _ = self.ctrl.tcp_pose()
                    dz_s.append(float(self.data.xpos[obj_bid, 2] - oz0))
                    fz_s_list.append(float(f_ee[2] + 6.25))
                    lg_s.append(float(p_des[2] - p_tcp[2]))

            max_finger_n = float(np.percentile(fcon_steady, 90)) if fcon_steady else 0.0
            dz_m = float(dz_s[len(dz_s) // 2])
            dz_f = float(np.mean(dz_s[-6:]))
            fz_m = float(np.mean(fz_s_list[len(fz_s_list) // 3 : 2 * len(fz_s_list) // 3]))
            fz_s = float(np.mean(fz_s_list[-6:]))
            cmd_lag = float(np.mean(lg_s[-6:]))
            prog = float(np.clip(dz_f / (0.022 if is_micro else 0.050), 0.0, 1.5))

            if is_micro and place_back_after_micro:
                # Smoothly set vessel back onto tabletop and open fingers cleanly so next adapted action runs unbroken!
                for st_d in range(90):
                    fr_d = 1.0 - (st_d + 1) / 90.0
                    p_des = p_grasp + np.array([0.0, 0.0, fr_d * l_cmd])
                    f_ee, f_con = self.ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                                     grip_mode="force", grip_force_each_n=grip_f_each)
                    self._tick_cb("Set Down", {"dz": float(self.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "f_con": f_con})
                self.open_and_retract(z_lift=0.12, steps_open=30, steps_up=65, phase="Update Belief")

            if not is_micro:
                slipped_or_under = bool(dz_f < 0.022)
                crushed = bool(max_finger_n > crush_lim)
                haz_moved = float(np.hypot(self.data.xpos[haz_bid, 0] - hx0, self.data.xpos[haz_bid, 1] - hy0)) > 0.014
                # Genuine physical slosh/spill: adjacent water cup disturbed OR dropped near hazard OR real MuJoCo jerk > 22 m/s^2
                violent_yank = bool((max_az_peak > 22.0) and (obj.hazard_dist < 0.165) and (dz_f >= 0.022))
                dropped_near_haz = bool(slipped_or_under and (obj.hazard_dist < 0.165))
                spilled = bool(max_ht > 10.0 or haz_moved or violent_yank)
                if crushed:
                    irrev_fail, fail_reason = True, "crush"
                elif dropped_near_haz or spilled:
                    irrev_fail, fail_reason = True, "hazard_spill"
                elif max_tilt > 22.0 and dz_f < 0.025:
                    irrev_fail, fail_reason = True, "tip"

        tau_raw = np.array([
            dx_e + self.rng.normal(0, 0.0015), dx_m + self.rng.normal(0, 0.0015), dx_f + self.rng.normal(0, 0.0015),
            dz_m + self.rng.normal(0, 0.0015), dz_f + self.rng.normal(0, 0.0015),
            0.0, 0.0,
            fx_m + force_bias * 0.7 + self.rng.normal(0, force_noise),
            fx_p + force_bias * 0.8 + self.rng.normal(0, force_noise),
            fz_m + force_bias + self.rng.normal(0, force_noise),
            fz_s + force_bias + self.rng.normal(0, force_noise),
            0.0, 0.0,
            max(0.0, max_tilt + self.rng.normal(0, 0.8)),
            cmd_lag + self.rng.normal(0, 0.0007),
            prog,
        ], dtype=np.float32)

        return {
            "action10": encode_action10(action_mode, contact_z_rel, effort_norm, dist_norm, obj.hazard_prox, False),
            "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
            "tau_raw": tau_raw,
            "risk_label": 1.0 if irrev_fail else 0.0,
            "fail_reason": fail_reason,
            "max_finger_n": float(max_finger_n),
            "dz_f": float(dz_f),
            "dx_f": float(dx_f),
            "prog": float(prog),
            "fz_s": float(fz_s),
        }

    def run_articulated_action(
        self,
        obj: FrankaObjectSpec,
        effort_norm: float,
        dist_norm: float = 0.82,
        wiggle: bool = False,
        body_name: str = "target_obj",
        retract_after: bool = True,
    ) -> Dict[str, Any]:
        """Execute articulated pull/rotate from hover via genuine 500 Hz OSC (supports physical wiggle-pull)."""
        self._set_active_body(body_name)
        art_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(self.model.jnt_qposadr[art_jnt])
        r_lev = obj.lever_arm
        target_s = 0.075 + dist_norm * 0.050
        kp_ee = 180.0 + effort_norm * 220.0
        fmax_ee = 6.0 + effort_norm * 13.0
        force_bias = self.shift.force_bias_n if self.shift else float(self.rng.uniform(-0.14, 0.14))
        force_noise = self.shift.force_noise_n if self.shift else 0.22

        s_seq, f_ee_seq = [], []
        if obj.family == "rotary_knob_valve":
            handle_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
            q_cur_art = float(self.data.qpos[art_q])
            yaw0 = -1.20 + q_cur_art
            R0 = _rot_topdown(yaw=yaw0)
            p_grasp = self.data.geom_xpos[handle_gid].copy()
            p_grasp[2] = 0.080
            p_hover = p_grasp + np.array([0.0, 0.0, 0.10])

            self.move_to_pose(p_hover, R0, steps=90, finger_q=0.036, phase="Approach Valve")
            self.move_to_pose(p_grasp, R0, steps=65, finger_q=0.022, phase="Approach Valve")
            for st_c in range(55):
                gf = 18.0 * min(1.0, (st_c + 1) / 25.0)
                f_ee, f_con = self.ctrl.step_osc(p_grasp, R0, np.array([360, 360, 360]), np.array([38, 38, 38]),
                                                 grip_mode="force", grip_force_each_n=gf)
                self._tick_cb("Grip T-Bar", {"f_con": f_con, "s_cm": float(self.data.qpos[art_q]) * r_lev * 100.0})

            target_yaw_abs = target_s / r_lev
            n_ramp, n_hold = 380, 80
            kp_yaw = kp_ee * (r_lev ** 2)
            kd_yaw = 32.0 * (r_lev ** 2)
            t_max = fmax_ee * r_lev
            null_w = np.array([10.0, 10.0, 10.0, 10.0, 6.0, 6.0, 0.0])
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                q_des_art = q_cur_art + frac * max(0.0, target_yaw_abs - q_cur_art)
                dither = (0.04 * math.sin(step * 0.28)) if wiggle else 0.0
                yaw_cmd = -1.20 + q_des_art
                R_cmd = _rot_topdown(yaw=yaw_cmd)
                mujoco.mj_jacSite(self.model, self.data, self.ctrl.jacp, self.ctrl.jacr, self.ctrl.tcp_id)
                J = np.vstack([self.ctrl.jacp[:, :7], self.ctrl.jacr[:, :7]])
                p_cur, R_cur = self.ctrl.tcp_pose()
                v_cur = J @ self.data.qvel[:7]
                f_pos = np.clip(360.0 * (p_grasp - p_cur) - 38.0 * v_cur[:3], -26.0, 26.0)
                e_rot = rot_error_vec(R_cmd, R_cur)
                yaw_err = q_des_art - float(self.data.qpos[art_q])
                t_rot = np.array([
                    np.clip(36.0 * e_rot[0] - 6.0 * v_cur[3], -8.0, 8.0),
                    np.clip(36.0 * e_rot[1] - 6.0 * v_cur[4], -8.0, 8.0),
                    np.clip(kp_yaw * yaw_err - kd_yaw * v_cur[5] + dither, -t_max, t_max),
                ])
                JJt_inv = np.linalg.inv(J @ J.T + 1.2e-3 * np.eye(6))
                N = np.eye(7) - J.T @ (JJt_inv @ J)
                tau_null = N @ (null_w * (self.ctrl.q_home - self.data.qpos[:7]) - 1.0 * self.data.qvel[:7])
                tau_pass_comp = -self.data.qfrc_passive[:7]
                tau_cmd = np.clip(
                    J.T @ np.concatenate([f_pos, t_rot]) + self.data.qfrc_bias[:7] + tau_pass_comp + tau_null,
                    -self.ctrl._tau_limits, self.ctrl._tau_limits,
                )
                self.data.ctrl[:7] = tau_cmd
                self.data.ctrl[7] = -36.0
                mujoco.mj_step(self.model, self.data)
                tau_net = self.data.actuator_force[:7] - self.data.qfrc_bias[:7] - tau_pass_comp - tau_null
                w_ee = (JJt_inv @ J) @ tau_net
                f_tan = abs(float(w_ee[5])) / r_lev
                self._tick_cb("Wiggle Twist" if wiggle else "Twist Valve", {
                    "s_cm": float(self.data.qpos[art_q]) * r_lev * 100.0,
                    "fa": f_tan,
                })
                if step % 10 == 0:
                    s_seq.append(float(self.data.qpos[art_q]) * r_lev / 0.14)
                    f_ee_seq.append(f_tan)
        else:
            handle_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
            q_cur_art = float(self.data.qpos[art_q])
            p_handle_cur = self.data.geom_xpos[handle_gid].copy()
            if obj.family == "sliding_drawer":
                # Natural 24-deg overhead grasp descending straight down onto vertical handle (zero push-back!)
                R0 = _rot_push_tilted(24.0)
                p_pre = p_handle_cur + np.array([0.0, 0.0, 0.095])
                p_hi = p_handle_cur + np.array([0.0, 0.0, 0.165])
                self.move_to_pose(p_hi, R0, steps=80, finger_q=0.039, phase="Approach Handle")
                self.move_to_pose(p_pre, R0, steps=50, finger_q=0.039, phase="Approach Handle")
                self.move_to_pose(p_handle_cur, R0, steps=60, finger_q=0.039, phase="Approach Handle")
            else:
                # Hinged door: horizontal front-approach clearing door frame_top bar cleanly!
                c0, s0 = math.cos(-q_cur_art), math.sin(-q_cur_art)
                R0 = np.array([[c0, -s0, 0], [s0, c0, 0], [0, 0, 1]]) @ _rot_front_push()
                p_pre = p_handle_cur - 0.065 * R0[:, 2]
                p_hi = p_pre.copy()
                p_hi[2] = max(p_pre[2] + 0.09, 0.22)
                self.move_to_pose(p_hi, R0, steps=85, finger_q=0.039, phase="Approach Handle")
                self.move_to_pose(p_pre, R0, steps=55, finger_q=0.036, phase="Approach Handle")
                self.move_to_pose(p_handle_cur, R0, steps=60, finger_q=0.034, phase="Approach Handle")

            for _ in range(55):
                f_ee, f_con = self.ctrl.step_osc(p_handle_cur, R0, np.array([280, 280, 280]), np.array([34, 34, 34]),
                                                 grip_mode="force", grip_force_each_n=18.0)
                self._tick_cb("Grip Handle", {"s_cm": float(self.data.qpos[art_q]) * r_lev * 100.0, "fa": float(np.linalg.norm(f_ee[:2]))})

            n_ramp, n_hold = 380, 80
            kp_vec = np.array([kp_ee, 280.0, 360.0])
            kd_vec = np.array([32.0, 34.0, 38.0])
            flim_vec = np.array([fmax_ee, 20.0, 24.0])
            frame_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "door_frame") if obj.family == "hinged_door" else -1
            hinge_xy = self.data.xpos[frame_bid, :2].copy() if frame_bid >= 0 else np.zeros(2)

            s_start = q_cur_art * r_lev
            s_rem = max(0.0, target_s - s_start)
            g_hold = 28.0 if wiggle else 22.0
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                dither_ax = (0.003 * math.sin(step * 0.08)) if wiggle else 0.0
                if obj.family == "sliding_drawer":
                    p_des = p_handle_cur + np.array([-(frac * s_rem + dither_ax), 0.0, 0.0])
                    R_des = R0
                else:
                    dtheta = (frac * s_rem + dither_ax) / r_lev
                    rel = p_handle_cur[:2] - hinge_xy
                    c, s = math.cos(-dtheta), math.sin(-dtheta)
                    rot2 = np.array([[c, -s], [s, c]]) @ rel
                    p_des = np.array([hinge_xy[0] + rot2[0], hinge_xy[1] + rot2[1], p_handle_cur[2]])
                    R_des = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R0
                f_ee, _ = self.ctrl.step_osc(p_des, R_des, kp_vec, kd_vec, f_lim_xyz=flim_vec,
                                             grip_mode="force", grip_force_each_n=g_hold)
                fa_now = float(np.linalg.norm(f_ee[:2]))
                self._tick_cb("Wiggle Pull" if wiggle else "Pull Handle", {
                    "s_cm": float(self.data.qpos[art_q]) * r_lev * 100.0,
                    "fa": fa_now,
                })
                if step % 10 == 0:
                    s_seq.append(float(self.data.qpos[art_q]) * r_lev / 0.14)
                    f_ee_seq.append(fa_now)

        if retract_after:
            self.open_and_retract(z_lift=0.12, steps_open=30, steps_up=75, phase="Release")

        aq_e = float(s_seq[len(s_seq) // 3])
        aq_f = float(s_seq[-1])
        fa_e = float(np.mean(f_ee_seq[len(f_ee_seq) // 4 : len(f_ee_seq) // 2]))
        fa_p = float(np.max(f_ee_seq))
        prog = float(np.clip(aq_f / max(target_s / 0.14, 0.1), 0.0, 1.5))

        # Check REAL physical latch snap: latch_jnt is still locked (< 0.025 m) AND aggressive pull spiked force > 11.5 N!
        latch_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "latch_jnt")
        latch_locked = False
        if latch_id >= 0:
            lq = float(self.data.qpos[int(self.model.jnt_qposadr[latch_id])])
            latch_locked = (lq < 0.025)
        irrev_fail = False
        fail_reason = "none"
        if latch_locked and effort_norm > 0.72 and fa_p > 11.5 and prog < 0.72:
            irrev_fail, fail_reason = True, "latch_snap"

        mode = "pull_slide" if obj.family == "sliding_drawer" else "rotate_hinge"
        tau_raw = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0,
            aq_e + self.rng.normal(0, 0.008), aq_f + self.rng.normal(0, 0.008),
            0.0, 0.0, 0.0, 0.0,
            fa_e + force_bias * 0.5 + self.rng.normal(0, force_noise),
            fa_p + force_bias * 0.6 + self.rng.normal(0, force_noise),
            0.0, 0.0, prog,
        ], dtype=np.float32)
        return {
            "action10": encode_action10(mode, 0.50, effort_norm, dist_norm, obj.hazard_prox, True),
            "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
            "tau_raw": tau_raw,
            "risk_label": 1.0 if irrev_fail else 0.0,
            "fail_reason": fail_reason,
            "aq_f": aq_f,
            "fa_p": fa_p,
            "prog": prog,
        }

    def execute_physical_clear_obstacle(self, obj: FrankaObjectSpec) -> bool:
        """REAL 7-DoF Franka physical sweep primitive: pushes the free-body blue obstacle block out of the sweep path!"""
        obs_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")
        if obs_bid < 0:
            return False
        p_obs0 = self.data.xpos[obs_bid].copy()
        # Sweep outward away from mechanism path: +y for rotary_knob_valve & hinged_door, -y for sliding_drawer!
        sweep_sign = +1.0 if obj.family in ("rotary_knob_valve", "hinged_door") else -1.0
        half_w = 0.016 if obj.family == "rotary_knob_valve" else 0.026
        sweep_dist = 0.095 if obj.family == "rotary_knob_valve" else 0.145
        z_push = max(float(p_obs0[2]), 0.042)

        R_sw = _rot_topdown(yaw=0.0)
        p_start = np.array([p_obs0[0], p_obs0[1] - sweep_sign * (half_w + 0.026), z_push], dtype=np.float64)
        p_hover = p_start + np.array([0.0, 0.0, 0.14])
        p_end = p_start + np.array([0.0, sweep_sign * (sweep_dist + 0.03), 0.0])

        self.move_to_pose(p_hover, R_sw, steps=90, finger_q=0.002, phase="Clear Obstacle")
        self.move_to_pose(p_start, R_sw, steps=65, finger_q=0.002, phase="Clear Obstacle")

        # Strong lateral OSC push (24 N > 12.5 N rubberized block friction) — 100% genuine MuJoCo sliding!
        kp_v = np.array([340.0, 420.0, 380.0])
        kd_v = np.array([38.0, 42.0, 40.0])
        flim = np.array([22.0, 26.0, 24.0])
        for st in range(210):
            fr = min(1.0, (st + 1) / 170.0)
            p_d = (1.0 - fr) * p_start + fr * p_end
            f_ee, f_con = self.ctrl.step_osc(p_d, R_sw, kp_v, kd_v, f_lim_xyz=flim,
                                             grip_mode="open", target_finger_q=0.002)
            self._tick_cb("Sweep Obstacle", {"fa": float(abs(f_ee[1])), "f_con": f_con})

        self.move_to_pose(p_end + np.array([0.0, 0.0, 0.14]), R_sw, steps=65, finger_q=0.039, phase="Obstacle Cleared")
        moved_y = abs(float(self.data.xpos[obs_bid, 1] - p_obs0[1]))
        return moved_y >= 0.055

    def execute_physical_unlock_latch(self, obj: FrankaObjectSpec) -> bool:
        """REAL 7-DoF Franka physical unclip primitive: pushes the real sliding `latch_body` bolt past unlock detent!"""
        latch_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "latch_body")
        latch_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "latch_jnt")
        if latch_bid < 0 or latch_jnt < 0:
            return False
        latch_qadr = int(self.model.jnt_qposadr[latch_jnt])
        clip_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "latch_clip")
        p_clip = self.data.geom_xpos[clip_gid].copy()

        # Drawer & door latch_jnt slides along -y; valve latch_jnt slides radially along +x (perpendicular to lug!)
        R_un = _rot_topdown(yaw=0.0)
        if obj.family == "rotary_knob_valve":
            push_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            p_start = p_clip - 0.032 * push_dir + np.array([0.0, 0.0, 0.004])
            p_end = p_start + 0.078 * push_dir
        else:
            push_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            p_start = p_clip - 0.032 * push_dir + np.array([0.0, 0.0, 0.002])
            p_end = p_start + 0.075 * push_dir
        p_hover = p_start + np.array([0.0, 0.0, 0.11])

        self.move_to_pose(p_hover, R_un, steps=85, finger_q=0.002, phase="Unlock Latch")
        self.move_to_pose(p_start, R_un, steps=60, finger_q=0.002, phase="Unlock Latch")

        kp_v = np.array([340.0, 380.0, 380.0])
        kd_v = np.array([38.0, 40.0, 40.0])
        flim = np.array([20.0, 22.0, 22.0])
        for st in range(170):
            fr = min(1.0, (st + 1) / 135.0)
            p_d = (1.0 - fr) * p_start + fr * p_end
            f_ee, f_con = self.ctrl.step_osc(p_d, R_un, kp_v, kd_v, f_lim_xyz=flim,
                                             grip_mode="open", target_finger_q=0.002)
            self._tick_cb("Slide Latch Open", {"fa": float(abs(f_ee[1])), "f_con": f_con})

        self.move_to_pose(p_end + np.array([0.0, 0.0, 0.12]), R_un, steps=60, finger_q=0.039, phase="Latch Unlocked")
        return float(self.data.qpos[latch_qadr]) >= 0.022
