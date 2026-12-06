"""Minimal Counterfactual Kitchen Environment in MuJoCo (Phase 0).

Implements an appearance-locked counterfactual tabletop scene:
- Two visually identical matte off-white canisters (Canister A reference, Canister B probe target)
  with independent controllable hidden physics: mass m, CoM height offset com_z, sliding friction mu.
- An adjacent full open water cup (for high-push vs low-base tipping safety evaluation).
- A wooden cutting board (high-confidence visual reference object).
- A kitchen drawer with controllable viscous damping and toggleable 6 cm hidden child-safety latch.
- A compliant impedance-controlled 3-DoF end-effector probe + virtual RGB-D point-cloud extractor.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import mujoco


KITCHEN_XML = """
<mujoco model="counterfactual_kitchen_phase0">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32" specular="0.18 0.18 0.18"/>
    <rgba haze="0.94 0.95 0.97 1"/>
  </visual>

  <asset>
    <texture name="tex_table" type="2d" builtin="checker" rgb1="0.84 0.80 0.74" rgb2="0.81 0.77 0.71" width="256" height="256"/>
    <material name="mat_table" texture="tex_table" texrepeat="6 4" reflectance="0.05" shininess="0.15"/>
    <material name="mat_can" rgba="0.90 0.89 0.86 1" specular="0.18" shininess="0.25"/>
    <material name="mat_lid" rgba="0.68 0.67 0.64 1" specular="0.30" shininess="0.45"/>
    <material name="mat_board" rgba="0.66 0.48 0.31 1" specular="0.08" shininess="0.15"/>
    <material name="mat_cup" rgba="0.96 0.96 0.95 1" specular="0.10" shininess="0.10"/>
    <material name="mat_water" rgba="0.22 0.56 0.86 0.88" specular="0.6" shininess="0.8"/>
    <material name="mat_cabinet" rgba="0.75 0.77 0.80 1" specular="0.10" shininess="0.20"/>
    <material name="mat_drawer" rgba="0.86 0.88 0.91 1" specular="0.12" shininess="0.25"/>
    <material name="mat_handle" rgba="0.28 0.31 0.36 1" specular="0.50" shininess="0.60"/>
    <material name="mat_probe" rgba="0.16 0.42 0.68 1" specular="0.45" shininess="0.55"/>
    <material name="mat_latch" rgba="0.82 0.24 0.22 1" specular="0.30" shininess="0.40"/>
  </asset>

  <worldbody>
    <light pos="0.1 -0.6 1.2" dir="-0.05 0.4 -1" diffuse="0.85 0.85 0.85" castshadow="true"/>
    <light pos="-0.6 0.2 0.9" dir="0.6 -0.2 -0.8" diffuse="0.40 0.40 0.42" castshadow="false"/>

    <!-- Cameras: angled 3/4 kitchen view + canister/cup close-up + drawer/latch view -->
    <camera name="cam_main" pos="0.00 -0.58 0.44" xyaxes="1 0 0 0 0.58 0.81"/>
    <camera name="cam_can_close" pos="0.04 -0.36 0.22" xyaxes="1 0 0 0 0.447 0.894"/>
    <camera name="cam_drawer" pos="0.24 -0.18 0.31" xyaxes="0.865 0.501 0 -0.232 0.401 0.886"/>

    <!-- Kitchen Countertop (top surface strictly at z = 0.0) -->
    <geom name="table" type="box" pos="0 0.05 -0.025" size="0.65 0.45 0.025"
          material="mat_table" friction="0.05 0.002 0.0002" priority="0"
          solref="0.008 1" solimp="0.92 0.96 0.001"/>

    <!-- Wooden Cutting Board (visual context, high-confidence low-sigma object) -->
    <body name="cutting_board" pos="-0.31 -0.05 0.009">
      <geom name="board_geom" type="box" size="0.085 0.115 0.009" material="mat_board"/>
    </body>

    <!-- Canister A (visually identical twin reference on the left) -->
    <body name="can_a" pos="-0.15 -0.05 0.0702">
      <geom name="can_a_geom" type="cylinder" size="0.042 0.070" material="mat_can"/>
      <geom name="can_a_lid" type="cylinder" pos="0 0 0.068" size="0.043 0.005" material="mat_lid" contype="0" conaffinity="0"/>
    </body>

    <!-- Canister B (visually identical active probe target; priority=1 locks exact mu) -->
    <body name="can_b" pos="0.0 -0.05 0.0702">
      <freejoint name="can_b_jnt"/>
      <inertial pos="0 0 0" mass="0.50" diaginertia="0.00104 0.00104 0.00044"/>
      <geom name="can_b_geom" type="cylinder" size="0.042 0.070" material="mat_can"
            friction="0.40 0.005 0.0005" priority="1" condim="3"
            solref="0.008 1" solimp="0.92 0.96 0.001"/>
      <geom name="can_b_lid" type="cylinder" pos="0 0 0.068" size="0.043 0.005" material="mat_lid" contype="0" conaffinity="0"/>
    </body>

    <!-- Full Open Water Cup beside Canister B (irreversible spill hazard, realistic 2 cm clearance!) -->
    <body name="water_cup" pos="0.098 -0.05 0.0602">
      <freejoint name="cup_jnt"/>
      <inertial pos="0 0 0.010" mass="0.26" diaginertia="0.00038 0.00038 0.00014"/>
      <geom name="cup_geom" type="cylinder" size="0.033 0.060" material="mat_cup"
            friction="0.45 0.005 0.0005" priority="1" condim="3"
            solref="0.008 1" solimp="0.92 0.96 0.001"/>
      <geom name="cup_water" type="cylinder" pos="0 0 0.056" size="0.031 0.003" material="mat_water" contype="0" conaffinity="0"/>
    </body>

    <!-- Rear Countertop Kitchen Drawer Cabinet -->
    <body name="cabinet" pos="0.0 0.27 0.075">
      <geom name="cab_top" type="box" pos="0 0 0.068" size="0.145 0.105 0.007" material="mat_cabinet"/>
      <geom name="cab_left" type="box" pos="-0.138 0 0" size="0.007 0.105 0.075" material="mat_cabinet"/>
      <geom name="cab_right" type="box" pos="0.138 0 0" size="0.007 0.105 0.075" material="mat_cabinet"/>
      <geom name="cab_back" type="box" pos="0 0.098 0" size="0.145 0.007 0.075" material="mat_cabinet"/>

      <!-- Sliding Drawer (pulls out along -y toward front workspace) -->
      <body name="drawer" pos="0 -0.01 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0.0 0.16" damping="4.0" frictionloss="0.7"/>
        <inertial pos="0 0 0" mass="1.10" diaginertia="0.012 0.012 0.018"/>
        <geom name="drawer_front" type="box" pos="0 -0.090 0" size="0.128 0.008 0.058" material="mat_drawer"/>
        <geom name="drawer_bottom" type="box" pos="0 0 -0.052" size="0.125 0.088 0.006" material="mat_drawer"/>
        <geom name="drawer_side_l" type="box" pos="-0.120 0 -0.005" size="0.006 0.088 0.048" material="mat_drawer"/>
        <geom name="drawer_side_r" type="box" pos="0.120 0 -0.005" size="0.006 0.088 0.048" material="mat_drawer"/>
        <geom name="drawer_handle" type="capsule" fromto="-0.036 -0.112 0.005 0.036 -0.112 0.005" size="0.007" material="mat_handle"/>
        <geom name="drawer_post_l" type="cylinder" pos="-0.036 -0.102 0.005" euler="1.5708 0 0" size="0.005 0.010" material="mat_handle"/>
        <geom name="drawer_post_r" type="cylinder" pos="0.036 -0.102 0.005" euler="1.5708 0 0" size="0.005 0.010" material="mat_handle"/>
        <!-- Visual indicator of hidden child-safety latch on right inner rail -->
        <geom name="latch_clip" type="box" pos="0.124 -0.035 0.042" size="0.008 0.016 0.010" material="mat_latch" contype="0" conaffinity="0"/>
      </body>
    </body>

    <!-- 3-DoF Impedance-Controlled End-Effector Probe -->
    <body name="probe_body" pos="0 0 0">
      <joint name="probe_x" type="slide" axis="1 0 0" range="-0.40 0.40" damping="1.5"/>
      <joint name="probe_y" type="slide" axis="0 1 0" range="-0.35 0.35" damping="1.5"/>
      <joint name="probe_z" type="slide" axis="0 0 1" range="0.012 0.38" damping="1.5"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.0002 0.0002 0.0002"/>
      <geom name="probe_tip" type="sphere" size="0.014" material="mat_probe"
            friction="0.35 0.005 0.0005" solref="0.008 1" solimp="0.92 0.96 0.001"/>
      <geom name="probe_stem" type="cylinder" pos="0 0 0.055" size="0.008 0.045" material="mat_probe" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <equality>
    <!-- Activated ONLY during micro-lift probe to model closed parallel-jaw grasp without contact slip -->
    <weld name="grasp_weld" body1="probe_body" body2="can_b" active="false"
          relpose="0 0 -0.075 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
    <position name="act_x" joint="probe_x" kp="180" kv="26" forcerange="-14 14"/>
    <position name="act_y" joint="probe_y" kp="180" kv="26" forcerange="-14 14"/>
    <position name="act_z" joint="probe_z" kp="220" kv="28" forcerange="-22 22"/>
    <position name="act_drawer" joint="drawer_slide" kp="150" kv="22" forcerange="-14 14"/>
  </actuator>
</mujoco>
"""


@dataclass
class SensorNoiseConfig:
    """Realistic RGB-D (RealSense D435i) + robot joint/EE proprioception noise."""
    pos_std_m: float = 0.0015       # 1.5 mm object position tracking jitter
    tilt_std_deg: float = 0.8       # 0.8 deg orientation jitter
    force_std_n: float = 0.25       # 0.25 N force/effort reading noise
    force_bias_range_n: float = 0.15  # +/-0.15 N random calibration zero-drift per trial


def _set_eq_active(model: mujoco.MjModel, data: mujoco.MjData, eq_id: int, active: bool) -> None:
    val = 1 if active else 0
    if hasattr(data, "eq_active"):
        data.eq_active[eq_id] = val
    elif hasattr(model, "eq_active"):
        model.eq_active[eq_id] = val


def quat_tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Return tilt angle (degrees) of body local +z axis relative to world +z."""
    w, x, y, z = quat_wxyz
    # Third column z-component of rotation matrix = 1 - 2*(x^2 + y^2)
    cos_t = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_t)))


class CounterfactualKitchenEnv:
    """Wrapper over the MuJoCo counterfactual kitchen scene."""

    def __init__(self, render_width: int = 480, render_height: int = 360):
        self.model = mujoco.MjModel.from_xml_string(KITCHEN_XML)
        self.data = mujoco.MjData(self.model)
        self.render_width = render_width
        self.render_height = render_height
        self._renderer: Optional[mujoco.Renderer] = None

        # Resolve IDs once
        self.can_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "can_b")
        self.can_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "can_b_geom")
        self.cup_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "water_cup")
        self.can_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "can_b_jnt")
        self.cup_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_jnt")
        self.drawer_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.drawer_dof = int(self.model.jnt_dofadr[self.drawer_jnt])
        self.drawer_qpos = int(self.model.jnt_qposadr[self.drawer_jnt])
        self.latch_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "latch_clip")

        self.px_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_x")
        self.py_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_y")
        self.pz_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_z")
        self.px_q = int(self.model.jnt_qposadr[self.px_jnt])
        self.py_q = int(self.model.jnt_qposadr[self.py_jnt])
        self.pz_q = int(self.model.jnt_qposadr[self.pz_jnt])

        self.act_x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_x")
        self.act_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_y")
        self.act_z = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_z")
        self.act_drawer = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_drawer")
        self.grasp_eq = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")

        self.can_qpos_adr = int(self.model.jnt_qposadr[self.can_jnt])
        self.cup_qpos_adr = int(self.model.jnt_qposadr[self.cup_jnt])

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        return self._renderer

    def render_rgb(self, camera: str = "cam_main") -> np.ndarray:
        r = self._get_renderer()
        r.disable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def extract_canister_pointcloud(
        self, camera: str = "cam_can_close", n_points: int = 512, depth_noise_m: float = 0.0015,
        rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Extract appearance-agnostic 3D local point cloud P0 (no RGB!) from virtual RGB-D."""
        rng = rng or np.random.default_rng(0)
        r = self._get_renderer()
        # Segmentation mask for can_b_geom
        r.enable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        seg = r.render()
        mask = (seg[:, :, 0] == self.can_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        r.disable_segmentation_rendering()

        # Depth map (meters)
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        depth = r.render().copy()
        r.disable_depth_rendering()

        ys, xs = np.where(mask & (depth > 0.05) & (depth < 2.0))
        if len(xs) == 0:
            return np.zeros((n_points, 3), dtype=np.float32)

        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        fovy = np.radians(self.model.cam_fovy[cam_id])
        H, W = depth.shape
        fy = 0.5 * H / np.tan(0.5 * fovy)
        fx = fy
        cx, cy = W / 2.0, H / 2.0

        z = depth[ys, xs] + rng.normal(0.0, depth_noise_m, size=len(xs))
        x_cam = (xs - cx) * z / fx
        y_cam = -(ys - cy) * z / fy
        z_cam = -z  # MuJoCo camera looks along -Z
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)

        cam_pos = self.data.cam_xpos[cam_id]
        cam_rot = self.data.cam_xmat[cam_id].reshape(3, 3)
        pts_world = (pts_cam @ cam_rot.T) + cam_pos

        if len(pts_world) >= n_points:
            idx = rng.choice(len(pts_world), size=n_points, replace=False)
        else:
            idx = rng.choice(len(pts_world), size=n_points, replace=True)
        return pts_world[idx].astype(np.float32)

    def _set_actuator_gains(self, act_id: int, kp: float, kv: float, fmax: float) -> None:
        self.model.actuator_gainprm[act_id, 0] = kp
        self.model.actuator_biasprm[act_id, 1] = -kp
        self.model.actuator_biasprm[act_id, 2] = -kv
        self.model.actuator_forcerange[act_id] = [-fmax, fmax]

    def set_canister_physics(self, mass: float, com_z: float = 0.0, friction: float = 0.40) -> None:
        """Counterfactually vary hidden physics while locking canister RGB appearance."""
        R, H = 0.042, 0.140
        self.model.body_mass[self.can_bid] = float(mass)
        self.model.body_ipos[self.can_bid] = np.array([0.0, 0.0, float(com_z)])
        ixx = mass * (3.0 * R * R + H * H) / 12.0
        izz = 0.5 * mass * R * R
        self.model.body_inertia[self.can_bid] = np.array([ixx, ixx, izz])
        self.model.geom_friction[self.can_gid] = np.array([float(friction), 0.005, 0.0005])

    def set_drawer_physics(self, damping: float, has_hidden_latch: bool = False) -> None:
        """Set drawer viscous damping and optional 6 cm rigid child-safety latch stop."""
        self.model.dof_damping[self.drawer_dof] = float(damping)
        if has_hidden_latch:
            self.model.jnt_range[self.drawer_jnt] = np.array([0.0, 0.060])
            self.model.geom_rgba[self.latch_gid] = np.array([0.82, 0.24, 0.22, 1.0])
        else:
            self.model.jnt_range[self.drawer_jnt] = np.array([0.0, 0.160])
            self.model.geom_rgba[self.latch_gid] = np.array([0.82, 0.24, 0.22, 0.0])

    def reset(self, probe_pos: Tuple[float, float, float] = (-0.072, -0.05, 0.025)) -> None:
        mujoco.mj_resetData(self.model, self.data)
        _set_eq_active(self.model, self.data, self.grasp_eq, False)
        self.data.qpos[self.px_q] = probe_pos[0]
        self.data.qpos[self.py_q] = probe_pos[1]
        self.data.qpos[self.pz_q] = probe_pos[2]
        self.data.ctrl[self.act_x] = probe_pos[0]
        self.data.ctrl[self.act_y] = probe_pos[1]
        self.data.ctrl[self.act_z] = probe_pos[2]
        self.data.ctrl[self.act_drawer] = 0.0
        self._set_actuator_gains(self.act_drawer, kp=0.0, kv=0.0, fmax=14.0)
        mujoco.mj_forward(self.model, self.data)

    def run_push_probe(
        self,
        mass: float,
        friction: float,
        com_z: float = 0.0,
        push_z: float = 0.025,
        push_dist: float = 0.044,
        stiff_mode: bool = False,
        record_video: bool = False,
        camera: str = "cam_can_close",
        noise: Optional[SensorNoiseConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Execute gentle horizontal push on Canister B (low-base 2.5 cm vs high 11.5 cm)."""
        rng = rng or np.random.default_rng(0)
        noise = noise or SensorNoiseConfig()
        self.set_canister_physics(mass=mass, com_z=com_z, friction=friction)
        self.set_drawer_physics(damping=4.0, has_hidden_latch=False)

        x_start = -0.068  # 1.2 cm clear left of canister edge (-0.042 - 0.014 = -0.056)
        self.reset(probe_pos=(x_start, -0.05, push_z))
        if stiff_mode:
            self._set_actuator_gains(self.act_x, kp=1400.0, kv=85.0, fmax=35.0)
            self._set_actuator_gains(self.act_y, kp=1400.0, kv=85.0, fmax=35.0)
            self._set_actuator_gains(self.act_z, kp=1400.0, kv=85.0, fmax=35.0)
        else:
            self._set_actuator_gains(self.act_x, kp=180.0, kv=26.0, fmax=12.0)
            self._set_actuator_gains(self.act_y, kp=260.0, kv=32.0, fmax=12.0)
            self._set_actuator_gains(self.act_z, kp=260.0, kv=32.0, fmax=12.0)

        # Let objects settle briefly
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)

        can_x0 = float(self.data.xpos[self.can_bid, 0])
        cup_x0 = float(self.data.xpos[self.cup_bid, 0])
        n_ramp = 420   # 0.84 s smooth push
        n_hold = 130   # 0.26 s settle/observe
        total_steps = n_ramp + n_hold

        can_dx_hist, probe_dx_hist, fx_hist, can_tilt_hist = [], [], [], []
        frames = []
        max_can_tilt = 0.0
        max_cup_tilt = 0.0

        for step in range(total_steps):
            alpha = min(1.0, step / float(n_ramp))
            x_cmd = x_start + alpha * push_dist
            self.data.ctrl[self.act_x] = x_cmd
            self.data.ctrl[self.act_y] = -0.05
            self.data.ctrl[self.act_z] = push_z
            mujoco.mj_step(self.model, self.data)

            can_t = quat_tilt_deg(self.data.qpos[self.can_qpos_adr + 3 : self.can_qpos_adr + 7])
            cup_t = quat_tilt_deg(self.data.qpos[self.cup_qpos_adr + 3 : self.cup_qpos_adr + 7])
            max_can_tilt = max(max_can_tilt, can_t)
            max_cup_tilt = max(max_cup_tilt, cup_t)

            if step % 10 == 0:  # 50 Hz observable stream
                can_dx_hist.append(float(self.data.xpos[self.can_bid, 0] - can_x0))
                probe_dx_hist.append(float(self.data.qpos[self.px_q] - x_start))
                fx_hist.append(float(self.data.actuator_force[self.act_x]))
                can_tilt_hist.append(can_t)
            if record_video and step % 12 == 0:
                frames.append(self.render_rgb(camera=camera))

        # Inject realistic sensor noise (RGB-D jitter + motor force noise & zero-drift)
        can_dx_arr = np.array(can_dx_hist) + rng.normal(0.0, noise.pos_std_m, size=len(can_dx_hist))
        probe_dx_arr = np.array(probe_dx_hist) + rng.normal(0.0, 0.0005, size=len(probe_dx_hist))
        f_bias = rng.uniform(-noise.force_bias_range_n, noise.force_bias_range_n)
        fx_arr = np.array(fx_hist) + f_bias + rng.normal(0.0, noise.force_std_n, size=len(fx_hist))
        tilt_arr = np.array(can_tilt_hist) + rng.normal(0.0, noise.tilt_std_deg, size=len(can_tilt_hist))

        # Compact observable feature vectors (vision-only vs vision+proprioception)
        q_idx = np.linspace(5, len(can_dx_arr) - 1, 8, dtype=int)
        vision_feats = np.concatenate([
            can_dx_arr[q_idx],
            [can_dx_arr[-1], np.max(can_dx_arr), np.mean(np.diff(can_dx_arr[-15:])),
             float(probe_dx_arr[-1] - can_dx_arr[-1]), np.max(tilt_arr)],
        ])
        effort_feats = np.concatenate([
            fx_arr[q_idx],
            [np.max(fx_arr), np.mean(fx_arr[-15:]), np.percentile(fx_arr, 90),
             float(np.mean(fx_arr[-15:]) / (abs(can_dx_arr[-1]) + 0.005))],
        ])

        cup_disp = float(abs(self.data.xpos[self.cup_bid, 0] - cup_x0))
        return {
            "mass": mass,
            "friction": friction,
            "com_z": com_z,
            "resistance_n": mass * 9.81 * friction,
            "vision_feats": vision_feats.astype(np.float32),
            "full_feats": np.concatenate([vision_feats, effort_feats]).astype(np.float32),
            "can_dx_clean": float(can_dx_hist[-1]),
            "peak_force_clean": float(np.max(fx_hist)),
            "can_tipped": bool(max_can_tilt > 15.0),
            "cup_spilled": bool(max_cup_tilt > 10.0 or cup_disp > 0.012),
            "max_can_tilt": max_can_tilt,
            "max_cup_tilt": max_cup_tilt,
            "frames": frames,
        }

    def run_micro_lift_probe(
        self,
        mass: float,
        friction: float,
        com_z: float = 0.0,
        stiff_mode: bool = False,
        noise: Optional[SensorNoiseConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Execute 1.5 cm compliant vertical micro-lift probe (measures pure mass m, decoupled from mu!)."""
        rng = rng or np.random.default_rng(0)
        noise = noise or SensorNoiseConfig()
        self.set_canister_physics(mass=mass, com_z=com_z, friction=friction)
        self.set_drawer_physics(damping=4.0, has_hidden_latch=False)

        z_start = 0.1452  # exact top-lid contact matching relpose z = -0.075
        self.reset(probe_pos=(0.0, -0.05, z_start))
        if stiff_mode:
            # High-gain stiff position control: empty & heavy cans follow nearly identical trajectories!
            self._set_actuator_gains(self.act_z, kp=2800.0, kv=120.0, fmax=40.0)
            lift_cmd_max = 0.022
        else:
            # Compliant impedance lift: kp=450 N/m * 0.052 m = 23.4 N > 16 N max load -> lifts ALL canisters cleanly
            # while producing clear gravitational droop (delta_z = m*g / kp) even in camera vision!
            self._set_actuator_gains(self.act_z, kp=450.0, kv=42.0, fmax=24.0)
            lift_cmd_max = 0.052
        self._set_actuator_gains(self.act_x, kp=400.0, kv=40.0, fmax=15.0)
        self._set_actuator_gains(self.act_y, kp=400.0, kv=40.0, fmax=15.0)

        # Activate closed parallel-jaw grasp weld at exact zero-offset pose
        _set_eq_active(self.model, self.data, self.grasp_eq, True)
        mujoco.mj_forward(self.model, self.data)

        can_z0 = float(self.data.xpos[self.can_bid, 2])
        n_ramp = 250   # 0.50 s gentle vertical micro-lift
        n_hold = 150   # 0.30 s static hold to read steady gravitational load

        dz_hist, fz_hist, cmd_lag_hist = [], [], []
        for step in range(n_ramp + n_hold):
            alpha = min(1.0, step / float(n_ramp))
            z_cmd = z_start + alpha * lift_cmd_max
            self.data.ctrl[self.act_z] = z_cmd
            mujoco.mj_step(self.model, self.data)
            if step % 10 == 0:
                can_dz = float(self.data.xpos[self.can_bid, 2] - can_z0)
                dz_hist.append(can_dz)
                fz_hist.append(float(self.data.actuator_force[self.act_z]))
                cmd_lag_hist.append(float(z_cmd - self.data.qpos[self.pz_q]))

        _set_eq_active(self.model, self.data, self.grasp_eq, False)

        dz_arr = np.array(dz_hist) + rng.normal(0.0, noise.pos_std_m, size=len(dz_hist))
        lag_arr = np.array(cmd_lag_hist) + rng.normal(0.0, 0.0006, size=len(cmd_lag_hist))
        f_bias = rng.uniform(-noise.force_bias_range_n, noise.force_bias_range_n)
        fz_arr = np.array(fz_hist) + f_bias + rng.normal(0.0, noise.force_std_n, size=len(fz_hist))

        q_idx = np.linspace(4, len(dz_arr) - 1, 8, dtype=int)
        # Strict camera-only vision features (canister RGB-D vertical displacement only, no joint lag/torque!)
        vision_feats = np.concatenate([dz_arr[q_idx], [np.mean(dz_arr[-12:]), np.max(dz_arr)]])
        # Proprioception features (motor effort + command tracking lag)
        effort_feats = np.concatenate([fz_arr[q_idx], lag_arr[q_idx], [np.mean(fz_arr[-12:]), np.max(fz_arr), np.mean(lag_arr[-12:])]])

        return {
            "mass": mass,
            "friction": friction,
            "vision_feats": vision_feats.astype(np.float32),
            "full_feats": np.concatenate([vision_feats, effort_feats]).astype(np.float32),
            "steady_fz_clean": float(np.mean(fz_hist[-12:])),
            "steady_dz_clean": float(np.mean(dz_hist[-12:])),
        }

    def run_drawer_pull_probe(
        self,
        damping: float,
        has_hidden_latch: bool = False,
        record_video: bool = False,
        camera: str = "cam_drawer",
        noise: Optional[SensorNoiseConfig] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Execute 10 cm compliant drawer pull to measure damping and detect 6 cm hidden safety latch."""
        rng = rng or np.random.default_rng(0)
        noise = noise or SensorNoiseConfig()
        self.set_canister_physics(mass=0.50, com_z=0.0, friction=0.40)
        self.set_drawer_physics(damping=damping, has_hidden_latch=has_hidden_latch)
        # Park probe right at drawer handle visually
        self.reset(probe_pos=(0.0, 0.148, 0.080))
        self._set_actuator_gains(self.act_drawer, kp=160.0, kv=20.0, fmax=14.0)
        self._set_actuator_gains(self.act_x, kp=300.0, kv=30.0, fmax=10.0)
        self._set_actuator_gains(self.act_y, kp=300.0, kv=30.0, fmax=10.0)
        self._set_actuator_gains(self.act_z, kp=300.0, kv=30.0, fmax=10.0)

        n_ramp = 550   # 1.10 s pull toward 0.105 m
        n_hold = 120   # 0.24 s hold
        pull_target = 0.105

        q_hist, v_hist, f_hist = [], [], []
        frames = []
        for step in range(n_ramp + n_hold):
            alpha = min(1.0, step / float(n_ramp))
            q_cmd = alpha * pull_target
            self.data.ctrl[self.act_drawer] = q_cmd
            # Visually track drawer handle with probe tip
            cur_q = float(self.data.qpos[self.drawer_qpos])
            self.data.ctrl[self.act_y] = 0.148 - cur_q
            mujoco.mj_step(self.model, self.data)

            if step % 10 == 0:  # 50 Hz
                q_hist.append(float(self.data.qpos[self.drawer_qpos]))
                v_hist.append(float(self.data.qvel[self.drawer_dof]))
                f_hist.append(float(self.data.actuator_force[self.act_drawer]))
            if record_video and step % 12 == 0:
                frames.append(self.render_rgb(camera=camera))

        q_arr = np.array(q_hist) + rng.normal(0.0, noise.pos_std_m, size=len(q_hist))
        f_bias = rng.uniform(-noise.force_bias_range_n, noise.force_bias_range_n)
        f_arr = np.array(f_hist) + f_bias + rng.normal(0.0, noise.force_std_n, size=len(f_hist))
        vel_est = np.gradient(q_arr, 0.02)

        idx = np.linspace(4, len(q_arr) - 1, 10, dtype=int)
        # Early (0-4 cm) vs late (post-6 cm) contrast captures "smooth first 5 cm, sudden stop at 6 cm"
        early_f = float(np.mean(f_arr[10:25]))
        late_f = float(np.mean(f_arr[-15:]))
        early_v = float(np.mean(vel_est[10:25]))
        late_v = float(np.mean(vel_est[-15:]))
        feats = np.concatenate([
            q_arr[idx], f_arr[idx], vel_est[idx],
            [early_f, late_f, late_f - early_f, early_v, late_v, float(np.max(q_arr)), float(np.max(f_arr))]
        ])

        return {
            "damping": damping,
            "has_hidden_latch": has_hidden_latch,
            "feats": feats.astype(np.float32),
            "q_curve": np.array(q_hist, dtype=np.float32),
            "f_curve": np.array(f_hist, dtype=np.float32),
            "frames": frames,
        }
