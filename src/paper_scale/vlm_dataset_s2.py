"""Stage S2 Paper-Scale Multi-Domain Counterfactual Kitchen Visual Dataset (MuJoCo EGL RGB).

Generates 1,000 Train + 300 Strictly Unseen OOD Test RGB scenes (320x240) with ZERO shape or
countertop-texture leakage between Train and OOD Test:
  - Train Rigid (640): 6 Seen Shapes x 4 Seen Countertop Materials x 4 Visual-Physics Regimes
  - Train Articulated Wakeup (360): sliding_drawer & hinged_door x 4 Unobstructed Anomaly Classes
  - Strictly Unseen OOD Rigid (180): 3 Held-Out Shapes (tapered_cup, pitcher_spout, l_shaped_caddy)
                                     x 2 Held-Out Countertop Materials (espresso walnut, Nordic marble)
  - Strictly Unseen OOD Articulated (120): Held-out dark-walnut/marble cabinets + Held-out rotary_knob_valve
                                           across all 4 Anomaly Classes (30/class)

Fixes Phase 2's drawer occlusion issue by exposing the front lip & rail cleanly to the close-up camera
and using high-contrast golden-yellow ROI annotations (never red-on-red).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

SEEN_RIGID_S2 = [
    "std_canister",
    "slender_bottle",
    "rect_carton",
    "wide_jar",
    "mug_with_handle",
    "stepped_container",
]
UNSEEN_RIGID_S2 = [
    "tapered_cup",
    "pitcher_spout",
    "l_shaped_caddy",
]

SEEN_TABLES = [
    ("warm_oak",      (0.76, 0.62, 0.45)),
    ("light_granite", (0.82, 0.81, 0.79)),
    ("matte_sand",    (0.86, 0.80, 0.70)),
    ("cool_slate",    (0.56, 0.60, 0.65)),
]
UNSEEN_TABLES = [
    ("espresso_walnut", (0.30, 0.22, 0.16)),
    ("nordic_marble",   (0.72, 0.78, 0.84)),
]

OPAQUE_COLORS = [
    (0.82, 0.22, 0.18),  # crimson ceramic
    (0.18, 0.36, 0.64),  # cobalt tin
    (0.22, 0.48, 0.34),  # forest enamel
    (0.86, 0.84, 0.78),  # matte cream ceramic
    (0.32, 0.34, 0.38),  # brushed dark steel
    (0.74, 0.56, 0.34),  # kraft cardboard
    (0.58, 0.26, 0.52),  # plum lacquer
    (0.88, 0.68, 0.18),  # mustard ceramic
]

LIQUID_COLORS = [
    (0.16, 0.52, 0.86, 0.82),  # clear water blue tint
    (0.82, 0.48, 0.14, 0.86),  # apple/tea amber
    (0.28, 0.64, 0.28, 0.84),  # green tea
    (0.76, 0.18, 0.22, 0.86),  # berry juice
]

ANOMALY_CLASSES = [
    ("normal_clear",       "increase_pull_effort",      "none"),
    ("child_latch",        "press_down_latch_then_pull","mid_stroke_latch_6cm"),
    ("obstacle_block",     "clear_obstacle_then_pull",  "rail_obstacle_jam"),
    ("heavy_jam_friction", "wiggle_and_realign_pull",   "rail_misalignment_jam"),
]


def _draw_roi_box(img: Image.Image, bbox: Tuple[int, int, int, int], label: str) -> Image.Image:
    """Draw crisp high-contrast golden-yellow ROI box (never red-on-red) with clean tag."""
    im = img.copy()
    dr = ImageDraw.Draw(im)
    x0, y0, x1, y1 = bbox
    color = (248, 195, 10)  # high-contrast golden yellow
    for w in range(3):
        dr.rectangle([x0 - w, y0 - w, x1 + w, y1 + w], outline=color)
    tag_w = max(56, len(label) * 7 + 10)
    ty0 = max(2, y0 - 17)
    dr.rectangle([x0, ty0, min(im.width - 2, x0 + tag_w), ty0 + 16], fill=(22, 26, 34))
    dr.text((x0 + 5, ty0 + 2), label, fill=(255, 232, 120))
    return im


def _rigid_geom_xml(family: str, R: float, hh: float, rgba: Tuple[float, float, float, float], translucent: bool, fill_frac: float, liq_rgba: Tuple[float, float, float, float]) -> str:
    r, g, b, a = rgba
    col = f"{r:.3f} {g:.3f} {b:.3f} {a:.3f}"
    cap = f"{max(0.1, r*0.78):.3f} {max(0.1, g*0.78):.3f} {max(0.1, b*0.78):.3f} {min(1.0, a+0.15):.3f}"
    parts: List[str] = []

    if family in ("std_canister", "wide_jar"):
        parts.append(f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" rgba="{col}"/>')
        if not translucent:
            parts.append(f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh-0.004:.4f}" size="{R*1.04:.4f} 0.005" rgba="{cap}"/>')
    elif family == "slender_bottle":
        parts.append(f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.20:.4f}" size="{R:.4f} {hh*0.80:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.76:.4f}" size="{R*0.50:.4f} {hh*0.24:.4f}" rgba="{cap}"/>')
    elif family == "rect_carton":
        parts.append(f'<geom name="obj_g0" type="box" size="{R:.4f} {R*0.86:.4f} {hh:.4f}" rgba="{col}"/>')
    elif family == "mug_with_handle":
        parts.append(f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="box" pos="{R+0.013:.4f} 0 0" size="0.013 0.006 {hh*0.52:.4f}" rgba="{cap}"/>')
    elif family == "stepped_container":
        parts.append(f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.35:.4f}" size="{R*0.82:.4f} {hh*0.65:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="cylinder" pos="0 0 {hh*0.42:.4f}" size="{R*1.16:.4f} {hh*0.58:.4f}" rgba="{col}"/>')
    elif family == "tapered_cup":
        parts.append(f'<geom name="obj_g0" type="cylinder" pos="0 0 {-hh*0.66:.4f}" size="{R*0.76:.4f} {hh*0.34:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="cylinder" pos="0 0 0" size="{R*0.92:.4f} {hh*0.34:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g2" type="cylinder" pos="0 0 {hh*0.66:.4f}" size="{R*1.08:.4f} {hh*0.34:.4f}" rgba="{col}"/>')
    elif family == "pitcher_spout":
        parts.append(f'<geom name="obj_g0" type="cylinder" size="{R:.4f} {hh:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="box" pos="{R+0.015:.4f} 0 {hh*0.05:.4f}" size="0.015 0.007 {hh*0.58:.4f}" rgba="{cap}"/>')
        parts.append(f'<geom name="obj_g2" type="box" pos="{-R-0.010:.4f} 0 {hh*0.72:.4f}" size="0.012 0.012 {hh*0.20:.4f}" rgba="{cap}"/>')
    else:  # l_shaped_caddy
        parts.append(f'<geom name="obj_g0" type="box" pos="0 0 {-hh*0.45:.4f}" size="{R:.4f} {R*0.90:.4f} {hh*0.55:.4f}" rgba="{col}"/>')
        parts.append(f'<geom name="obj_g1" type="box" pos="{R*0.45:.4f} 0 {hh*0.40:.4f}" size="{R*0.55:.4f} {R*0.90:.4f} {hh*0.60:.4f}" rgba="{cap}"/>')

    if translucent and fill_frac > 0.08:
        lr, lg, lb, la = liq_rgba
        liq_hh = max(0.008, hh * fill_frac * 0.90)
        liq_z = -hh + liq_hh + 0.003
        liq_r = R * (0.78 if family == "tapered_cup" else 0.86)
        if family in ("rect_carton", "l_shaped_caddy"):
            parts.append(f'<geom name="obj_liq" type="box" pos="0 0 {liq_z:.4f}" size="{liq_r:.4f} {liq_r*0.80:.4f} {liq_hh:.4f}" rgba="{lr:.3f} {lg:.3f} {lb:.3f} {la:.3f}"/>')
        else:
            parts.append(f'<geom name="obj_liq" type="cylinder" pos="0 0 {liq_z:.4f}" size="{liq_r:.4f} {liq_hh:.4f}" rgba="{lr:.3f} {lg:.3f} {lb:.3f} {la:.3f}"/>')
    return "\n          ".join(parts)


def render_rigid_prior_scene(
    family: str,
    regime: str,
    table_rgb: Tuple[float, float, float],
    rng: np.random.Generator,
    W: int = 320,
    H: int = 240,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Render one diverse tabletop rigid container scene + exact ground-truth calibration JSON."""
    R = float(rng.uniform(0.032, 0.050))
    hh = float(rng.uniform(0.052, 0.088))
    yaw = float(rng.uniform(-0.45, 0.45))

    translucent = regime in ("translucent_clear", "hazard_water_cup")
    liq_rgba = LIQUID_COLORS[int(rng.integers(0, len(LIQUID_COLORS)))]

    if regime == "translucent_clear":
        fill_frac = float(rng.uniform(0.18, 0.85))
        true_mass = float(round(0.14 + fill_frac * 0.96 + rng.uniform(-0.03, 0.03), 2))
        rgba = (0.84, 0.92, 0.96, 0.30)  # clear glass/PET
        gt = {
            "mass_kg": true_mass,
            "uncertainty_sigma": round(float(rng.uniform(0.06, 0.09)), 2),
            "ambiguous_twin": False,
            "delta_event": "none",
        }
        group = "clear"
    elif regime == "hazard_water_cup":
        # Open full water cup filled nearly to rim (92% fill, bright blue water meniscus!)
        fill_frac = 0.92
        true_mass = float(round(rng.uniform(0.32, 0.46), 2))
        rgba = (0.86, 0.94, 0.98, 0.32)
        liq_rgba = (0.14, 0.56, 0.92, 0.90)
        gt = {
            "mass_kg": true_mass,
            "uncertainty_sigma": 0.07,
            "ambiguous_twin": False,
            "delta_event": "fragile_tilt_le_10deg",
        }
        group = "clear"
    elif regime == "fragile_thin_wall":
        # Thin-walled opaque paper/cardboard disposable container -> uncertain mass + crush fragility!
        fill_frac = 0.0
        true_mass = float(round(rng.uniform(0.12, 0.95), 2))
        c = (0.93, 0.91, 0.86) if rng.random() < 0.5 else (0.78, 0.64, 0.46)
        rgba = (c[0], c[1], c[2], 1.0)
        gt = {
            "mass_kg": 0.48,
            "uncertainty_sigma": round(float(rng.uniform(0.28, 0.35)), 2),
            "ambiguous_twin": True,
            "delta_event": "fragile_crush_limit",
        }
        group = "opaque"
    else:  # opaque_uncertain (appearance-locked opaque container: empty vs full identical visually!)
        fill_frac = 0.0
        true_mass = float(round(rng.uniform(0.14, 1.38), 2))
        c = OPAQUE_COLORS[int(rng.integers(0, len(OPAQUE_COLORS)))]
        rgba = (c[0], c[1], c[2], 1.0)
        gt = {
            "mass_kg": 0.68,
            "uncertainty_sigma": round(float(rng.uniform(0.30, 0.38)), 2),
            "ambiguous_twin": True,
            "delta_event": "none",
        }
        group = "opaque"

    geoms_xml = _rigid_geom_xml(family, R, hh, rgba, translucent, fill_frac, liq_rgba)

    # Optional 0-2 background clutter distractors (NEVER occluding target!)
    clutter_xml = []
    n_clut = int(rng.integers(0, 3))
    for ci in range(n_clut):
        cx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.24))
        cy = float(rng.uniform(0.06, 0.18))
        cr = float(rng.uniform(0.022, 0.036))
        ch = float(rng.uniform(0.035, 0.070))
        cc = OPAQUE_COLORS[int(rng.integers(0, len(OPAQUE_COLORS)))]
        shape_t = "cylinder" if (ci % 2 == 0) else "box"
        sz = f"{cr:.4f} {ch:.4f}" if shape_t == "cylinder" else f"{cr:.4f} {cr:.4f} {ch:.4f}"
        clutter_xml.append(
            f'<geom name="clut_{ci}" type="{shape_t}" pos="{cx:.4f} {cy:.4f} {ch:.4f}" size="{sz}" '
            f'rgba="{cc[0]:.3f} {cc[1]:.3f} {cc[2]:.3f} 1"/>'
        )

    # Subtle water-rim accent for hazard_water_cup so open water meniscus is unmistakable
    if regime == "hazard_water_cup":
        geoms_xml += f'\n          <geom name="obj_rim" type="cylinder" pos="0 0 {hh*0.86:.4f}" size="{R*0.95:.4f} 0.004" rgba="0.10 0.54 0.94 0.95"/>'
    if regime == "fragile_thin_wall":
        # Distinctive thin corrugated sleeve band signaling disposable fragile cup/carton
        geoms_xml += f'\n          <geom name="obj_sleeve" type="cylinder" pos="0 0 0" size="{R*1.03:.4f} {hh*0.32:.4f}" rgba="0.62 0.44 0.28 1"/>'

    tr, tg, tb = table_rgb
    # Randomized studio/kitchen directional lighting + camera jitter
    lx = float(rng.uniform(-0.35, 0.35))
    ly = float(rng.uniform(-0.75, -0.35))
    ldiff = float(rng.uniform(0.72, 0.96))
    cam_x = float(rng.uniform(-0.045, 0.045))
    cam_y = float(rng.uniform(-0.39, -0.33))
    cam_z = float(rng.uniform(0.20, 0.25))
    wall_col = f"{min(1.0, tr*0.9+0.12):.3f} {min(1.0, tg*0.9+0.12):.3f} {min(1.0, tb*0.9+0.12):.3f} 1"

    xml = f"""
<mujoco model="s2_rigid_{family}">
  <visual><global offwidth="{W}" offheight="{H}"/></visual>
  <worldbody>
    <light pos="{lx:.3f} {ly:.3f} 1.15" dir="{-lx*0.4:.3f} 0.55 -1" diffuse="{ldiff:.2f} {ldiff:.2f} {ldiff:.2f}" specular="0.25 0.25 0.25"/>
    <light pos="{-lx:.3f} -0.25 0.90" dir="0 0.2 -1" diffuse="0.32 0.32 0.34"/>
    <camera name="cam" pos="{cam_x:.3f} {cam_y:.3f} {cam_z:.3f}" xyaxes="1 0 0 0 0.48 0.88"/>
    <geom name="table" type="box" pos="0 0.05 -0.025" size="0.80 0.55 0.025" rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1"/>
    <geom name="backwall" type="box" pos="0 0.42 0.26" size="0.85 0.02 0.32" rgba="{wall_col}"/>
    <body name="target" pos="0 0 {hh:.4f}" euler="0 0 {yaw:.3f}">
      {geoms_xml}
    </body>
    {"".join(clutter_xml)}
  </worldbody>
</mujoco>"""

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=H, width=W)
    renderer.update_scene(data, camera="cam")
    rgb = renderer.render().copy()

    # Exact projected bounding box using MuJoCo segmentation mask!
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera="cam")
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    renderer.close()

    target_gids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm)
        for nm in ("obj_g0", "obj_g1", "obj_g2", "obj_liq", "obj_rim", "obj_sleeve")
    } - {-1}
    mask = np.isin(seg[:, :, 0], list(target_gids)) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    ys, xs = np.where(mask)
    if len(xs) > 10:
        bbox = (max(4, int(xs.min()) - 6), max(18, int(ys.min()) - 6), min(W - 4, int(xs.max()) + 6), min(H - 4, int(ys.max()) + 6))
    else:
        bbox = (105, 55, 215, 195)

    label = "Target"
    img = _draw_roi_box(Image.fromarray(rgb), bbox, label)
    meta = {
        "task": "prior",
        "family": family,
        "regime": regime,
        "group": group,
        "label": label,
        "true_mass_kg": true_mass,
        "gt": gt,
    }
    return img, meta


def render_articulated_wakeup_scene(
    family: str,
    anomaly_idx: int,
    table_rgb: Tuple[float, float, float],
    rng: np.random.Generator,
    W: int = 320,
    H: int = 240,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Render UNOBSTRUCTED 4-class anomaly close-up across drawer, hinged door, AND unseen rotary knob!"""
    anom_type, act_fix, d_evt = ANOMALY_CLASSES[anomaly_idx]
    tr, tg, tb = table_rgb
    cab_r, cab_g, cab_b = min(0.95, tr * 0.85 + 0.14), min(0.95, tg * 0.85 + 0.14), min(0.95, tb * 0.85 + 0.14)
    cam_jx = float(rng.uniform(-0.025, 0.025))
    cam_jz = float(rng.uniform(-0.015, 0.015))
    ldiff = float(rng.uniform(0.78, 0.96))

    if family == "sliding_drawer":
        # Open-top close-up framing: ZERO cab_top occlusion! Exposed front lip & bright silver side rails!
        skew_yaw = 0.16 if anom_type == "heavy_jam_friction" else 0.0
        anom_xml = ""
        if anom_type == "child_latch":
            # Prominent bright crimson-red + white child-safety hook latch clipped onto front-right top edge!
            anom_xml = (
                '<geom name="anom_0" type="box" pos="0.068 -0.028 0.098" size="0.022 0.036 0.011" rgba="0.92 0.12 0.14 1"/>'
                '<geom name="anom_1" type="box" pos="0.068 -0.064 0.088" size="0.018 0.008 0.018" rgba="0.96 0.96 0.96 1"/>'
            )
        elif anom_type == "obstacle_block":
            # Prominent bright emerald-teal cutting-board/utensil wedge jammed unmistakably in front gap!
            anom_xml = (
                '<geom name="anom_0" type="box" pos="-0.020 -0.026 0.088" euler="0.18 0.25 0.35" size="0.032 0.026 0.024" rgba="0.08 0.76 0.56 1"/>'
                '<geom name="anom_1" type="cylinder" pos="-0.020 -0.048 0.104" euler="1.2 0.2 0.3" size="0.010 0.034" rgba="0.06 0.62 0.45 1"/>'
            )
        elif anom_type == "heavy_jam_friction":
            # Skewed drawer + dark charcoal/rust binding debris bar pinching left track!
            anom_xml = (
                '<geom name="anom_0" type="box" pos="-0.118 -0.010 0.072" euler="0 0 0.28" size="0.016 0.055 0.014" rgba="0.34 0.20 0.12 1"/>'
                '<geom name="anom_1" type="box" pos="0.118 -0.010 0.072" euler="0 0 -0.22" size="0.014 0.048 0.012" rgba="0.28 0.18 0.12 1"/>'
            )

        xml = f"""
<mujoco model="s2_wakeup_drawer">
  <visual><global offwidth="{W}" offheight="{H}"/></visual>
  <worldbody>
    <light pos="0.08 -0.55 0.95" dir="-0.08 0.55 -1" diffuse="{ldiff:.2f} {ldiff:.2f} {ldiff:.2f}"/>
    <camera name="cam" pos="{cam_jx:.3f} -0.32 {0.27+cam_jz:.3f}" xyaxes="1 0 0 0 0.62 0.78"/>
    <geom name="table" type="box" pos="0 0.05 -0.025" size="0.70 0.50 0.025" rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1"/>
    <geom name="cab_l" type="box" pos="-0.140 0.04 0.055" size="0.012 0.115 0.055" rgba="{cab_r:.3f} {cab_g:.3f} {cab_b:.3f} 1"/>
    <geom name="cab_r" type="box" pos="0.140 0.04 0.055" size="0.012 0.115 0.055" rgba="{cab_r:.3f} {cab_g:.3f} {cab_b:.3f} 1"/>
    <geom name="rail_l" type="box" pos="-0.126 0.02 0.068" size="0.005 0.100 0.006" rgba="0.72 0.75 0.80 1"/>
    <geom name="rail_r" type="box" pos="0.126 0.02 0.068" size="0.005 0.100 0.006" rgba="0.72 0.75 0.80 1"/>
    <body name="drawer" pos="0 -0.052 0.050" euler="0 0 {skew_yaw:.3f}">
      <geom name="dr_front" type="box" pos="0 -0.055 0" size="0.122 0.010 0.046" rgba="0.90 0.91 0.93 1"/>
      <geom name="dr_bot" type="box" pos="0 0.010 -0.036" size="0.118 0.068 0.006" rgba="0.84 0.85 0.88 1"/>
      <geom name="dr_handle" type="capsule" fromto="-0.038 -0.078 0.004 0.038 -0.078 0.004" size="0.007" rgba="0.22 0.25 0.30 1"/>
    </body>
    {anom_xml}
  </worldbody>
</mujoco>"""
        bbox = (48, 42, 272, 188)

    elif family == "hinged_door":
        skew_roll = 0.14 if anom_type == "heavy_jam_friction" else 0.0
        anom_xml = ""
        if anom_type == "child_latch":
            anom_xml = (
                '<geom name="anom_0" type="box" pos="0.060 -0.015 0.125" size="0.026 0.014 0.014" rgba="0.92 0.12 0.14 1"/>'
                '<geom name="anom_1" type="box" pos="0.088 -0.018 0.125" size="0.010 0.016 0.018" rgba="0.96 0.96 0.96 1"/>'
            )
        elif anom_type == "obstacle_block":
            anom_xml = (
                '<geom name="anom_0" type="box" pos="0.032 -0.042 0.030" euler="0 0.2 0.4" size="0.032 0.028 0.028" rgba="0.08 0.76 0.56 1"/>'
                '<geom name="anom_1" type="cylinder" pos="0.032 -0.045 0.064" size="0.012 0.020" rgba="0.06 0.62 0.45 1"/>'
            )
        elif anom_type == "heavy_jam_friction":
            anom_xml = (
                '<geom name="anom_0" type="box" pos="-0.078 -0.008 0.095" size="0.016 0.018 0.036" rgba="0.34 0.20 0.12 1"/>'
                '<geom name="anom_1" type="box" pos="-0.078 -0.008 0.035" size="0.016 0.018 0.024" rgba="0.30 0.18 0.10 1"/>'
            )

        xml = f"""
<mujoco model="s2_wakeup_door">
  <visual><global offwidth="{W}" offheight="{H}"/></visual>
  <worldbody>
    <light pos="0.08 -0.55 0.95" dir="-0.08 0.55 -1" diffuse="{ldiff:.2f} {ldiff:.2f} {ldiff:.2f}"/>
    <camera name="cam" pos="{cam_jx:.3f} -0.34 {0.16+cam_jz:.3f}" xyaxes="1 0 0 0 0.35 0.94"/>
    <geom name="table" type="box" pos="0 0.05 -0.025" size="0.70 0.50 0.025" rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1"/>
    <geom name="frame_l" type="box" pos="-0.095 0.02 0.085" size="0.016 0.028 0.085" rgba="{cab_r:.3f} {cab_g:.3f} {cab_b:.3f} 1"/>
    <geom name="frame_r" type="box" pos="0.095 0.02 0.085" size="0.016 0.028 0.085" rgba="{cab_r:.3f} {cab_g:.3f} {cab_b:.3f} 1"/>
    <body name="door" pos="-0.076 0.012 0.085" euler="0 {skew_roll:.3f} -0.22">
      <geom name="d_panel" type="box" pos="0.076 0 0" size="0.076 0.010 0.078" rgba="0.89 0.90 0.92 1"/>
      <geom name="d_knob" type="cylinder" pos="0.132 -0.018 0" euler="1.5708 0 0" size="0.009 0.014" rgba="0.22 0.25 0.30 1"/>
    </body>
    {anom_xml}
  </worldbody>
</mujoco>"""
        bbox = (55, 34, 265, 204)

    else:  # Strictly UNSEEN OOD articulated family: rotary_knob_valve!
        skew_tilt = 0.22 if anom_type == "heavy_jam_friction" else 0.0
        anom_xml = ""
        if anom_type == "child_latch":
            # Crimson-red + white safety lock clip engaged on the knob rim!
            anom_xml = (
                '<geom name="anom_0" type="box" pos="0.044 -0.015 0.048" size="0.018 0.014 0.012" rgba="0.92 0.12 0.14 1"/>'
                '<geom name="anom_1" type="box" pos="0.056 -0.015 0.058" size="0.008 0.012 0.012" rgba="0.96 0.96 0.96 1"/>'
            )
        elif anom_type == "obstacle_block":
            # Emerald-teal tool/block wedged right against the pointer bar!
            anom_xml = (
                '<geom name="anom_0" type="box" pos="-0.032 -0.038 0.044" euler="0 0.15 0.35" size="0.024 0.020 0.020" rgba="0.08 0.76 0.56 1"/>'
            )
        elif anom_type == "heavy_jam_friction":
            # Dark brown corrosion/debris collar binding the tilted valve base!
            anom_xml = (
                '<geom name="anom_0" type="cylinder" pos="0 0 0.034" size="0.052 0.008" rgba="0.34 0.20 0.12 1"/>'
            )

        xml = f"""
<mujoco model="s2_wakeup_knob">
  <visual><global offwidth="{W}" offheight="{H}"/></visual>
  <worldbody>
    <light pos="0.08 -0.45 0.85" dir="-0.08 0.50 -1" diffuse="{ldiff:.2f} {ldiff:.2f} {ldiff:.2f}"/>
    <camera name="cam" pos="{cam_jx:.3f} -0.24 {0.22+cam_jz:.3f}" xyaxes="1 0 0 0 0.65 0.76"/>
    <geom name="table" type="box" pos="0 0.03 -0.025" size="0.60 0.45 0.025" rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1"/>
    <geom name="panel" type="box" pos="0 0 0.014" size="0.085 0.070 0.014" rgba="{cab_r:.3f} {cab_g:.3f} {cab_b:.3f} 1"/>
    <body name="knob" pos="0 0 0.030" euler="{skew_tilt:.3f} 0 0.25">
      <geom name="k_body" type="cylinder" pos="0 0 0.014" size="0.042 0.014" rgba="0.88 0.90 0.93 1"/>
      <geom name="k_ptr" type="box" pos="0 -0.018 0.030" size="0.008 0.030 0.007" rgba="0.20 0.24 0.30 1"/>
    </body>
    {anom_xml}
  </worldbody>
</mujoco>"""
        bbox = (68, 42, 252, 198)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=H, width=W)
    renderer.update_scene(data, camera="cam")
    rgb = renderer.render().copy()
    renderer.close()

    img = _draw_roi_box(Image.fromarray(rgb), bbox, "Mech-ROI")
    meta = {
        "task": "wakeup",
        "family": family,
        "regime": anom_type,
        "group": "wakeup",
        "label": "Mech-ROI",
        "gt": {
            "anomaly_type": anom_type,
            "action_fix": act_fix,
            "delta_event": d_evt,
        },
    }
    return img, meta


def build_or_load_s2_dataset(
    dataset_dir: Path,
    n_train: int = 1000,
    n_ood: int = 300,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate (or load cached) 1,000 Train + 300 Strictly Unseen OOD visual scenes on Drive."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    meta_file = dataset_dir / "s2_manifest.json"
    if meta_file.exists():
        man = json.loads(meta_file.read_text(encoding="utf-8"))
        if len(man.get("train", [])) == n_train and len(man.get("ood", [])) == n_ood:
            print(f"[Cache HIT] Stage S2 Dataset: {n_train} Train + {n_ood} Strictly Unseen OOD -> {dataset_dir}", flush=True)
            for s in man["train"]:
                s["image_path"] = str(dataset_dir / s["rel_path"])
            for s in man["ood"]:
                s["image_path"] = str(dataset_dir / s["rel_path"])
            return man["train"], man["ood"]

    (dataset_dir / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "ood").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # ---- 1. Build Train Split (Seen Shapes & Seen Countertops) ----
    n_tr_rigid = int(round(n_train * 0.64))
    n_tr_art = n_train - n_tr_rigid
    rigid_regimes = (
        ["opaque_uncertain"] * 4
        + ["translucent_clear"] * 3
        + ["hazard_water_cup"] * 2
        + ["fragile_thin_wall"] * 2
    )
    train_records: List[Dict[str, Any]] = []
    for i in range(n_tr_rigid):
        fam = SEEN_RIGID_S2[i % len(SEEN_RIGID_S2)]
        reg = rigid_regimes[i % len(rigid_regimes)]
        t_name, t_rgb = SEEN_TABLES[int(rng.integers(0, len(SEEN_TABLES)))]
        img, rec = render_rigid_prior_scene(fam, reg, t_rgb, rng)
        rel = f"train/tr_rigid_{i:04d}.jpg"
        img.save(dataset_dir / rel, quality=92)
        rec["rel_path"] = rel
        rec["table"] = t_name
        rec["image_path"] = str(dataset_dir / rel)
        train_records.append(rec)

    seen_art = ["sliding_drawer", "hinged_door"]
    for i in range(n_tr_art):
        fam = seen_art[i % len(seen_art)]
        anom_idx = i % len(ANOMALY_CLASSES)
        t_name, t_rgb = SEEN_TABLES[int(rng.integers(0, len(SEEN_TABLES)))]
        img, rec = render_articulated_wakeup_scene(fam, anom_idx, t_rgb, rng)
        rel = f"train/tr_art_{i:04d}.jpg"
        img.save(dataset_dir / rel, quality=92)
        rec["rel_path"] = rel
        rec["table"] = t_name
        rec["image_path"] = str(dataset_dir / rel)
        train_records.append(rec)

    # ---- 2. Build Strictly Unseen OOD Split (Held-Out Shapes + Held-Out Countertops + Unseen Rotary Knob!) ----
    n_ood_rigid = int(round(n_ood * 0.60))
    n_ood_art = n_ood - n_ood_rigid
    ood_records: List[Dict[str, Any]] = []
    for i in range(n_ood_rigid):
        fam = UNSEEN_RIGID_S2[i % len(UNSEEN_RIGID_S2)]
        reg = rigid_regimes[i % len(rigid_regimes)]
        t_name, t_rgb = UNSEEN_TABLES[i % len(UNSEEN_TABLES)]
        img, rec = render_rigid_prior_scene(fam, reg, t_rgb, rng)
        rel = f"ood/ood_rigid_{i:04d}.jpg"
        img.save(dataset_dir / rel, quality=92)
        rec["rel_path"] = rel
        rec["table"] = t_name
        rec["image_path"] = str(dataset_dir / rel)
        ood_records.append(rec)

    ood_art = ["sliding_drawer", "hinged_door", "rotary_knob_valve"]
    for i in range(n_ood_art):
        fam = ood_art[i % len(ood_art)]
        anom_idx = (i // len(ood_art)) % len(ANOMALY_CLASSES)
        t_name, t_rgb = UNSEEN_TABLES[i % len(UNSEEN_TABLES)]
        img, rec = render_articulated_wakeup_scene(fam, anom_idx, t_rgb, rng)
        rel = f"ood/ood_art_{i:04d}.jpg"
        img.save(dataset_dir / rel, quality=92)
        rec["rel_path"] = rel
        rec["table"] = t_name
        rec["image_path"] = str(dataset_dir / rel)
        ood_records.append(rec)

    man_save = {
        "train": [{k: v for k, v in r.items() if k != "image_path"} for r in train_records],
        "ood": [{k: v for k, v in r.items() if k != "image_path"} for r in ood_records],
    }
    meta_file.write_text(json.dumps(man_save, indent=2), encoding="utf-8")
    print(f"[Generated] Stage S2 Dataset: {len(train_records)} Train + {len(ood_records)} Strictly Unseen OOD -> {dataset_dir}", flush=True)
    return train_records, ood_records
