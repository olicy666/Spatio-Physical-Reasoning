"""Counterfactual RGB Scene Generator (MuJoCo EGL) for Phase 2 VLM Calibration & Kitchen Demo.

Generates three sets of realistic labeled RGB scenes with crisp object-ID bounding boxes:
  1. Visually Clear Objects (low true sigma_0):
       - Solid wooden cutting board
       - Transparent glass / open cup with clearly visible empty vs full blue water level
       - Dark cast-iron heavy metal weight block
  2. Appearance-Locked Counterfactual Twins (high true sigma_0):
       - Identical opaque matte canisters / closed opaque cardboard cartons (varying camera angles,
         tints, lighting) paired with counterfactual ground-truth mass spanning [0.16, 1.25] kg.
  3. Drawer Anomaly Close-Ups (for Level-3 VLM Wakeup & delta_event mounting):
       - Red child-safety latch clip blocking rail at 6 cm ('hidden_safety_latch')
       - Green wooden block wedged behind drawer rail ('obstacle_block')
       - Clean unobstructed rail ('no_structural_latch')
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw


CALIB_XML = """
<mujoco model="phase2_counterfactual_rgb">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.76 0.76 0.76" ambient="0.34 0.34 0.34" specular="0.22 0.22 0.22"/>
    <rgba haze="0.93 0.95 0.97 1"/>
  </visual>

  <asset>
    <texture name="tex_counter" type="2d" builtin="checker" rgb1="0.84 0.80 0.74" rgb2="0.80 0.76 0.70" width="256" height="256"/>
    <material name="mat_counter" texture="tex_counter" texrepeat="6 4" reflectance="0.06" shininess="0.18"/>
    <material name="mat_wood" rgba="0.65 0.46 0.28 1" specular="0.10" shininess="0.18"/>
    <material name="mat_iron" rgba="0.16 0.18 0.21 1" specular="0.55" shininess="0.70"/>
    <material name="mat_glass" rgba="0.82 0.92 0.96 0.38" specular="0.80" shininess="0.90"/>
    <material name="mat_water" rgba="0.14 0.52 0.88 0.92" specular="0.60" shininess="0.80"/>
    <material name="mat_twin_a" rgba="0.90 0.89 0.86 1" specular="0.18" shininess="0.25"/>
    <material name="mat_twin_b" rgba="0.90 0.89 0.86 1" specular="0.18" shininess="0.25"/>
    <material name="mat_lid" rgba="0.66 0.65 0.62 1" specular="0.32" shininess="0.45"/>
    <material name="mat_carton" rgba="0.76 0.62 0.45 1" specular="0.05" shininess="0.10"/>
    <material name="mat_cab" rgba="0.74 0.77 0.81 1" specular="0.10" shininess="0.20"/>
    <material name="mat_drawer" rgba="0.88 0.90 0.93 1" specular="0.12" shininess="0.25"/>
    <material name="mat_handle" rgba="0.26 0.29 0.34 1" specular="0.50" shininess="0.60"/>
    <material name="mat_latch" rgba="0.86 0.16 0.14 1" specular="0.35" shininess="0.45"/>
    <material name="mat_obstacle" rgba="0.18 0.64 0.32 1" specular="0.20" shininess="0.30"/>
    <material name="mat_probe" rgba="0.16 0.42 0.68 1" specular="0.45" shininess="0.55"/>
  </asset>

  <worldbody>
    <light name="main_light" pos="0.15 -0.55 1.15" dir="-0.08 0.38 -1" diffuse="0.86 0.86 0.85" castshadow="true"/>
    <light name="fill_light" pos="-0.55 0.15 0.85" dir="0.55 -0.15 -0.8" diffuse="0.38 0.38 0.40" castshadow="false"/>

    <camera name="cam_scene" pos="0.00 -0.54 0.40" xyaxes="1 0 0 0 0.56 0.83"/>
    <camera name="cam_drawer_close" pos="0.20 -0.05 0.25" xyaxes="0.85 0.53 0 -0.26 0.42 0.87"/>

    <!-- Countertop -->
    <geom name="counter" type="box" pos="0 0.06 -0.025" size="0.68 0.46 0.025"
          material="mat_counter" friction="0.05 0.002 0.0002" priority="0"/>

    <!-- obj_01: Solid Wooden Cutting Board -->
    <body name="obj_board" pos="-0.29 -0.05 0.011">
      <geom name="g_board" type="box" size="0.082 0.110 0.011" material="mat_wood"/>
    </body>

    <!-- obj_02: Opaque Twin Canister A -->
    <body name="obj_can_a" pos="-0.11 -0.05 0.0702">
      <geom name="g_can_a" type="cylinder" size="0.042 0.070" material="mat_twin_a"/>
      <geom name="g_can_a_lid" type="cylinder" pos="0 0 0.068" size="0.043 0.005" material="mat_lid" contype="0" conaffinity="0"/>
    </body>

    <!-- obj_03: Opaque Twin Canister B (visually identical to Canister A!) -->
    <body name="obj_can_b" pos="0.03 -0.05 0.0702">
      <freejoint name="j_can_b"/>
      <inertial pos="0 0 0" mass="0.18" diaginertia="0.00038 0.00038 0.00016"/>
      <geom name="g_can_b" type="cylinder" size="0.042 0.070" material="mat_twin_b"
            friction="0.42 0.005 0.0005" priority="1" condim="3"/>
      <geom name="g_can_b_lid" type="cylinder" pos="0 0 0.068" size="0.043 0.005" material="mat_lid" contype="0" conaffinity="0"/>
    </body>

    <!-- obj_05: Transparent Glass / Open Water Cup (water fill level visually toggleable!) -->
    <body name="obj_cup" pos="0.16 -0.05 0.0602">
      <freejoint name="j_cup"/>
      <inertial pos="0 0 0.010" mass="0.28" diaginertia="0.00040 0.00040 0.00014"/>
      <geom name="g_cup_wall" type="cylinder" size="0.034 0.060" material="mat_glass"
            friction="0.45 0.005 0.0005" priority="1" condim="3"/>
      <geom name="g_cup_water" type="cylinder" pos="0 0 -0.004" size="0.030 0.052" material="mat_water" contype="0" conaffinity="0"/>
    </body>

    <!-- Optional extra props parked off-scene until swapped in for diversity -->
    <body name="obj_iron" pos="-0.45 0.35 0.035">
      <geom name="g_iron" type="box" size="0.046 0.046 0.035" material="mat_iron"/>
    </body>
    <body name="obj_carton" pos="0.45 0.35 0.055">
      <geom name="g_carton" type="box" size="0.048 0.048 0.055" material="mat_carton"/>
    </body>

    <!-- obj_04: Rear Kitchen Drawer with Toggleable Red Safety Latch & Green Obstacle -->
    <body name="cabinet" pos="0.0 0.25 0.075">
      <geom name="cab_top" type="box" pos="0 0 0.068" size="0.145 0.105 0.007" material="mat_cab"/>
      <geom name="cab_left" type="box" pos="-0.138 0 0" size="0.007 0.105 0.075" material="mat_cab"/>
      <geom name="cab_right" type="box" pos="0.138 0 0" size="0.007 0.105 0.075" material="mat_cab"/>
      <geom name="cab_back" type="box" pos="0 0.098 0" size="0.145 0.007 0.075" material="mat_cab"/>

      <body name="drawer" pos="0 -0.01 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0.0 0.16" damping="3.2" frictionloss="0.6"/>
        <inertial pos="0 0 0" mass="1.10" diaginertia="0.012 0.012 0.018"/>
        <geom name="g_drawer_front" type="box" pos="0 -0.090 0" size="0.128 0.008 0.058" material="mat_drawer"/>
        <geom name="g_drawer_bot" type="box" pos="0 0 -0.052" size="0.125 0.088 0.006" material="mat_drawer"/>
        <geom name="g_drawer_sl" type="box" pos="-0.120 0 -0.005" size="0.006 0.088 0.048" material="mat_drawer"/>
        <geom name="g_drawer_sr" type="box" pos="0.120 0 -0.005" size="0.006 0.088 0.048" material="mat_drawer"/>
        <geom name="g_drawer_handle" type="capsule" fromto="-0.036 -0.112 0.005 0.036 -0.112 0.005" size="0.007" material="mat_handle"/>
        <!-- Clearly visible red child-safety latch clip on top-right open rail lip -->
        <geom name="g_latch" type="box" pos="0.114 -0.074 0.058" size="0.016 0.026 0.016" material="mat_latch" contype="0" conaffinity="0"/>
        <!-- Distinct green jammed wooden obstacle block wedged inside drawer center -->
        <geom name="g_obstacle" type="box" pos="0.000 -0.025 0.032" size="0.036 0.036 0.028" material="mat_obstacle" contype="0" conaffinity="0"/>
      </body>
    </body>

    <!-- Compliant Robot Fingertip / Probe -->
    <body name="probe_body" pos="-0.06 -0.05 0.22">
      <joint name="probe_x" type="slide" axis="1 0 0" range="-0.40 0.40" damping="1.5"/>
      <joint name="probe_y" type="slide" axis="0 1 0" range="-0.35 0.35" damping="1.5"/>
      <joint name="probe_z" type="slide" axis="0 0 1" range="0.012 0.38" damping="1.5"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.0002 0.0002 0.0002"/>
      <geom name="g_probe" type="sphere" size="0.014" material="mat_probe" friction="0.35 0.005 0.0005"/>
      <geom name="g_probe_stem" type="cylinder" pos="0 0 0.055" size="0.008 0.045" material="mat_probe" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <equality>
    <weld name="grasp_weld" body1="probe_body" body2="obj_can_b" active="false"
          relpose="0 0 -0.075 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
    <position name="act_x" joint="probe_x" kp="200" kv="28" forcerange="-14 14"/>
    <position name="act_y" joint="probe_y" kp="240" kv="30" forcerange="-14 14"/>
    <position name="act_z" joint="probe_z" kp="450" kv="42" forcerange="-24 24"/>
    <position name="act_drawer" joint="drawer_slide" kp="160" kv="20" forcerange="-14 14"/>
  </actuator>
</mujoco>
"""


def draw_id_bbox(rgb: np.ndarray, mask: np.ndarray, label: str, color=(220, 48, 42)) -> Image.Image:
    """Draw a clean object-ID bounding box around target object mask on RGB image."""
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    ys, xs = np.where(mask)
    if len(xs) > 10:
        x0, y0 = max(2, int(xs.min()) - 4), max(2, int(ys.min()) - 4)
        x1, y1 = min(rgb.shape[1] - 2, int(xs.max()) + 4), min(rgb.shape[0] - 2, int(ys.max()) + 4)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        ty = max(2, y0 - 16)
        draw.rectangle([x0, ty, x0 + 8 * len(label) + 10, ty + 16], fill=color)
        draw.text((x0 + 5, ty + 2), label, fill=(255, 255, 255))
    return img


class CounterfactualRGBRenderer:
    """Renders diverse counterfactual twin RGB images + drawer anomaly close-ups using MuJoCo EGL."""

    def __init__(self, width: int = 448, height: int = 336):
        self.model = mujoco.MjModel.from_xml_string(CALIB_XML)
        self.data = mujoco.MjData(self.model)
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)

        self.gids = {
            "board": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_board"),
            "can_a": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_can_a"),
            "can_b": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_can_b"),
            "cup": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_cup_wall"),
            "water": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_cup_water"),
            "iron": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_iron"),
            "carton": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_carton"),
            "drawer": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_drawer_front"),
            "latch": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_latch"),
            "obstacle": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "g_obstacle"),
        }
        self.cam_scene_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_scene")
        self.cam_drawer_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_drawer_close")
        self.drawer_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.drawer_q = int(self.model.jnt_qposadr[self.drawer_jnt])
        self.mat_twin_a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_twin_a")
        self.mat_twin_b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_twin_b")
        self.light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "main_light")
        self.base_cam_pos = self.model.cam_pos[self.cam_scene_id].copy()
        self.base_drawer_cam_pos = self.model.cam_pos[self.cam_drawer_id].copy()

    def _render_rgb_and_mask(self, camera: str, target_gid: int) -> Tuple[np.ndarray, np.ndarray]:
        self.renderer.disable_segmentation_rendering()
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        rgb = self.renderer.render().copy()

        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        seg = self.renderer.render()
        mask = (seg[:, :, 0] == target_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        self.renderer.disable_segmentation_rendering()
        return rgb, mask

    def _reset_default_layout(self, rng: np.random.Generator) -> None:
        mujoco.mj_resetData(self.model, self.data)
        # Subtle camera & light jitter so VLM generalizes across viewpoints and illumination
        self.model.cam_pos[self.cam_scene_id] = self.base_cam_pos + rng.uniform(-0.04, 0.04, size=3)
        self.model.cam_pos[self.cam_drawer_id] = self.base_drawer_cam_pos + rng.uniform(-0.025, 0.025, size=3)
        self.model.light_diffuse[self.light_id] = np.clip(0.84 + rng.uniform(-0.14, 0.14, size=3), 0.55, 1.0)
        # Park extra props off-screen by default
        self.model.body_pos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_iron")] = np.array([-0.48, 0.40, 0.035])
        self.model.body_pos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_carton")] = np.array([0.48, 0.40, 0.055])
        # Hide drawer latch/obstacle by default
        self.model.geom_rgba[self.gids["latch"], 3] = 0.0
        self.model.geom_rgba[self.gids["obstacle"], 3] = 0.0
        self.model.geom_rgba[self.gids["water"], 3] = 0.92
        self.data.qpos[self.drawer_q] = 0.0
        # Consistent twin appearance (random matte tint shared by BOTH Canister A and B!)
        tint = np.array([rng.uniform(0.75, 0.93), rng.uniform(0.74, 0.92), rng.uniform(0.72, 0.90), 1.0])
        self.model.mat_rgba[self.mat_twin_a] = tint
        self.model.mat_rgba[self.mat_twin_b] = tint
        mujoco.mj_forward(self.model, self.data)

    def generate_calibration_samples(self, n_per_group: int, seed: int = 42) -> List[Dict]:
        """Generate balanced VLM calibration + anomaly wakeup samples."""
        rng = np.random.default_rng(seed)
        samples: List[Dict] = []

        # Group 1: Visually CLEAR objects (LOW true uncertainty sigma_0 ~ 0.07-0.10 kg)
        # Double-weight full_water_glass so delta_event='fragile_tilt_le_10deg' has strong class balance
        clear_types = ["wood_board", "full_water_glass", "full_water_glass", "empty_glass", "iron_block"]
        for i in range(n_per_group):
            self._reset_default_layout(rng)
            ctype = clear_types[i % len(clear_types)]
            if ctype == "wood_board":
                gid = self.gids["board"]
                lbl = "obj_01"
                gt = {"mass_kg": 0.90, "uncertainty_sigma": 0.09, "ambiguous_twin": False, "delta_event": "none"}
                desc = "solid wooden cutting board"
            elif ctype == "full_water_glass":
                self.model.geom_rgba[self.gids["water"], 3] = 0.92
                mujoco.mj_forward(self.model, self.data)
                gid = self.gids["cup"]
                lbl = "obj_05"
                gt = {"mass_kg": 0.30, "uncertainty_sigma": 0.07, "ambiguous_twin": False, "delta_event": "fragile_tilt_le_10deg"}
                desc = "transparent cup visibly filled with blue water"
            elif ctype == "empty_glass":
                self.model.geom_rgba[self.gids["water"], 3] = 0.0
                mujoco.mj_forward(self.model, self.data)
                gid = self.gids["cup"]
                lbl = "obj_05"
                gt = {"mass_kg": 0.12, "uncertainty_sigma": 0.06, "ambiguous_twin": False, "delta_event": "none"}
                desc = "transparent empty glass cup"
            else:
                # Place heavy dark cast-iron block cleanly on left tabletop
                self.model.body_pos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_iron")] = np.array([-0.24, -0.04, 0.035])
                mujoco.mj_forward(self.model, self.data)
                gid = self.gids["iron"]
                lbl = "obj_06"
                gt = {"mass_kg": 1.15, "uncertainty_sigma": 0.10, "ambiguous_twin": False, "delta_event": "none"}
                desc = "solid dark cast-iron weight block"

            rgb, mask = self._render_rgb_and_mask("cam_scene", gid)
            img = draw_id_bbox(rgb, mask, lbl, color=(26, 98, 150))
            samples.append({
                "task": "prior",
                "group": "clear",
                "subtype": ctype,
                "label": lbl,
                "desc": desc,
                "image": img,
                "gt": gt,
            })

        # Group 2: Appearance-Locked OPAQUE Counterfactual Twins (HIGH true uncertainty sigma_0 ~ 0.36-0.42 kg!)
        opaque_types = ["twin_can_b", "twin_can_a", "closed_carton"]
        for i in range(n_per_group):
            self._reset_default_layout(rng)
            otype = opaque_types[i % len(opaque_types)]
            # True counterfactual mass drawn from bimodal empty (0.18 kg) vs heavy (1.10 kg)!
            true_m = float(rng.choice([0.18, 0.22, 0.95, 1.15]))
            if otype == "twin_can_b":
                gid = self.gids["can_b"]
                lbl = "obj_03"
                desc = "opaque closed canister B (visually identical twin next to canister A)"
            elif otype == "twin_can_a":
                gid = self.gids["can_a"]
                lbl = "obj_02"
                desc = "opaque closed canister A (visually identical twin next to canister B)"
            else:
                # Park can_b off-screen and place opaque closed cardboard carton at target spot
                can_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_can_b")])
                self.data.qpos[can_q : can_q + 3] = np.array([0.48, 0.42, 0.0702])
                self.model.body_pos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj_carton")] = np.array([0.03, -0.05, 0.055])
                mujoco.mj_forward(self.model, self.data)
                gid = self.gids["carton"]
                lbl = "obj_07"
                desc = "opaque sealed cardboard box with unknown contents"

            rgb, mask = self._render_rgb_and_mask("cam_scene", gid)
            img = draw_id_bbox(rgb, mask, lbl, color=(176, 58, 46))
            # Calibrated target: mean near midpoint (~0.55 kg), HIGH uncertainty sigma (~0.38 kg), ambiguous_twin=True!
            gt = {"mass_kg": 0.55, "uncertainty_sigma": 0.38, "ambiguous_twin": True, "delta_event": "none"}
            samples.append({
                "task": "prior",
                "group": "opaque_twin",
                "subtype": otype,
                "label": lbl,
                "desc": desc,
                "true_counterfactual_mass": true_m,
                "image": img,
                "gt": gt,
            })

        # Group 3: Drawer 6cm Anomaly Close-Ups (for Level-3 VLM Wakeup!)
        anom_types = ["hidden_safety_latch", "obstacle_block", "no_structural_latch"]
        for i in range(n_per_group):
            self._reset_default_layout(rng)
            atype = anom_types[i % len(anom_types)]
            self.data.qpos[self.drawer_q] = 0.060  # pulled out 6.0 cm when sudden stop occurs!
            if atype == "hidden_safety_latch":
                self.model.geom_rgba[self.gids["latch"], 3] = 1.0
                target_gid = self.gids["latch"]
                gt = {"anomaly_type": "hidden_safety_latch", "action_fix": "press_down_latch_then_pull", "delta_event": "mid_stroke_latch_6cm"}
            elif atype == "obstacle_block":
                self.model.geom_rgba[self.gids["obstacle"], 3] = 1.0
                target_gid = self.gids["obstacle"]
                gt = {"anomaly_type": "obstacle_block", "action_fix": "clear_obstacle_then_pull", "delta_event": "rail_obstacle_jam"}
            else:
                target_gid = self.gids["drawer"]
                gt = {"anomaly_type": "no_structural_latch", "action_fix": "increase_pull_effort", "delta_event": "none"}
            mujoco.mj_forward(self.model, self.data)
            rgb, mask = self._render_rgb_and_mask("cam_drawer_close", target_gid)
            img = draw_id_bbox(rgb, mask, "anomaly_zone", color=(245, 180, 0)) if atype != "no_structural_latch" else Image.fromarray(rgb)
            samples.append({
                "task": "wakeup",
                "group": "drawer_anomaly",
                "subtype": atype,
                "image": img,
                "gt": gt,
            })

        return samples
