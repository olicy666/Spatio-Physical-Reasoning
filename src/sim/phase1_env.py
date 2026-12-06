"""Phase 1 Multi-Geometry Counterfactual Manipulation Environment in MuJoCo.

Supports:
- Diverse object geometries (cylindrical canisters, tall slender cups/bottles, rectangular cartons)
  with appearance-agnostic noisy partial 3D point clouds P0 (256 x 3, ZERO RGB!).
- Independent hidden physical core: mass m, CoM height ratio com_z_rel, sliding friction mu,
  plus fragile crush limit (for irreversible crush/spill risk).
- Parameterized actions:
    * Push probes/actions at arbitrary relative height contact_z_rel in [0.15, 0.88] and push distance
    * Compliant micro-lift probes (gentle 1.5 cm vertical lift to measure pure mass m)
    * Full task execution: Lift & transport onto target (low safe tray vs high shelf over water cup)
      using a specified belief-driven effort tier (Light / Medium / Heavy).
- Real MuJoCo rigid-body failure outcomes: tipping, adjacent water-cup spill, under-force slip/drop,
  and fragile-wall over-force crush.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import mujoco


PHASE1_XML = """
<mujoco model="phase1_counterfactual_world">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="480" offheight="360"/>
    <headlight diffuse="0.74 0.74 0.74" ambient="0.32 0.32 0.32" specular="0.18 0.18 0.18"/>
  </visual>

  <asset>
    <material name="mat_table" rgba="0.83 0.79 0.73 1" specular="0.08" shininess="0.15"/>
    <material name="mat_obj" rgba="0.89 0.88 0.85 1" specular="0.18" shininess="0.25"/>
    <material name="mat_cup" rgba="0.96 0.96 0.95 1" specular="0.10" shininess="0.10"/>
    <material name="mat_water" rgba="0.22 0.56 0.86 0.88" specular="0.5" shininess="0.7"/>
    <material name="mat_probe" rgba="0.16 0.42 0.68 1" specular="0.45" shininess="0.55"/>
  </asset>

  <worldbody>
    <light pos="0.1 -0.6 1.2" dir="-0.05 0.4 -1" diffuse="0.85 0.85 0.85"/>
    <camera name="cam_front" pos="0.04 -0.44 0.26" xyaxes="1 0 0 0 0.48 0.88"/>

    <!-- Tabletop surface at exact z = 0.0 -->
    <geom name="table" type="box" pos="0 0 -0.025" size="0.70 0.45 0.025"
          material="mat_table" friction="0.05 0.002 0.0002" priority="0"
          solref="0.008 1" solimp="0.92 0.96 0.001"/>

    <!-- Target Object (switches dynamically between cylinder & box geometry!) -->
    <body name="target_obj" pos="0 0 0.0702">
      <freejoint name="target_jnt"/>
      <inertial pos="0 0 0" mass="0.50" diaginertia="0.001 0.001 0.0005"/>
      <geom name="target_cyl" type="cylinder" size="0.042 0.070" material="mat_obj"
            friction="0.40 0.005 0.0005" priority="1" condim="3"
            solref="0.008 1" solimp="0.92 0.96 0.001"/>
      <geom name="target_box" type="box" size="0.038 0.038 0.065" material="mat_obj"
            friction="0.40 0.005 0.0005" priority="1" condim="3" contype="0" conaffinity="0"
            rgba="0.89 0.88 0.85 0" solref="0.008 1" solimp="0.92 0.96 0.001"/>
    </body>

    <!-- Adjacent Full Water Cup (moved closer/farther to vary irreversibility!) -->
    <body name="hazard_cup" pos="0.135 0 0.0602">
      <freejoint name="hazard_jnt"/>
      <inertial pos="0 0 0.012" mass="0.24" diaginertia="0.00034 0.00034 0.00012"/>
      <geom name="hazard_geom" type="cylinder" size="0.032 0.060" material="mat_cup"
            friction="0.42 0.005 0.0005" priority="1" condim="3"
            solref="0.008 1" solimp="0.92 0.96 0.001"/>
      <geom name="hazard_water" type="cylinder" pos="0 0 0.056" size="0.030 0.003"
            material="mat_water" contype="0" conaffinity="0"/>
    </body>

    <!-- 3-DoF Impedance-Controlled Probe / Gripper -->
    <body name="probe_body" pos="-0.08 0 0.03">
      <joint name="probe_x" type="slide" axis="1 0 0" range="-0.35 0.35" damping="1.5"/>
      <joint name="probe_y" type="slide" axis="0 1 0" range="-0.30 0.30" damping="1.5"/>
      <joint name="probe_z" type="slide" axis="0 0 1" range="0.012 0.42" damping="1.5"/>
      <inertial pos="0 0 0" mass="0.22" diaginertia="0.0002 0.0002 0.0002"/>
      <geom name="probe_tip" type="sphere" size="0.014" material="mat_probe"
            friction="0.35 0.005 0.0005" solref="0.008 1" solimp="0.92 0.96 0.001"/>
    </body>
  </worldbody>

  <equality>
    <weld name="grasp_weld" body1="probe_body" body2="target_obj" active="false"
          relpose="0 0 -0.075 1 0 0 0" solref="0.008 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
    <position name="act_x" joint="probe_x" kp="180" kv="26" forcerange="-14 14"/>
    <position name="act_y" joint="probe_y" kp="260" kv="32" forcerange="-14 14"/>
    <position name="act_z" joint="probe_z" kp="450" kv="42" forcerange="-24 24"/>
  </actuator>
</mujoco>
"""


@dataclass
class ObjectSpec:
    shape: str            # "cylinder" or "box"
    radius: float         # cylinder radius or box half-width (m)
    half_height: float    # half-height H/2 (m)
    mass: float           # true mass (kg) in [0.12, 1.38]
    com_z_rel: float      # CoM vertical offset fraction in [-0.30, +0.35]
    friction: float       # true sliding friction mu in [0.22, 0.72]
    fragile: bool = False # thin-walled crushable object (crush if grip effort > 8.5 N)
    hazard_dist: float = 0.22  # center-to-center distance to adjacent full water cup (m)


@dataclass
class NoiseSpec:
    pos_std_m: float = 0.0015
    tilt_std_deg: float = 0.8
    force_std_n: float = 0.25
    force_bias_n: float = 0.15
    pc_depth_std_m: float = 0.0015


# Normalization bounds for physical core phi = [mass, com_z_rel, friction]
PHI_MIN = np.array([0.10, -0.35, 0.20], dtype=np.float32)
PHI_MAX = np.array([1.45,  0.40, 0.75], dtype=np.float32)

# Normalization scales for 12-dim observable response tau
TAU_SCALE = np.array([
    0.06, 0.08,    # dx_mid, dx_end (m)
    0.05, 0.06,    # dz_mid, dz_end (m)
    8.0,  12.0,    # fx_mid, fx_peak (N)
    15.0, 18.0,    # fz_mid, fz_steady (N)
    30.0, 0.05,    # max_tilt (deg), z_cmd_lag (m)
    1.0,  1.0,     # moved_ratio, lift_success_ratio
], dtype=np.float32)


def normalize_phi(phi: np.ndarray) -> np.ndarray:
    return (np.asarray(phi, dtype=np.float32) - PHI_MIN) / (PHI_MAX - PHI_MIN)


def denormalize_phi(phi_norm: np.ndarray) -> np.ndarray:
    return np.asarray(phi_norm, dtype=np.float32) * (PHI_MAX - PHI_MIN) + PHI_MIN


def quat_tilt_deg(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    cos_t = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_t)))


def sample_random_object(rng: np.random.Generator, high_risk_prob: float = 0.5) -> ObjectSpec:
    """Sample diverse multi-geometry appearance-agnostic counterfactual object."""
    shape = "cylinder" if rng.random() < 0.72 else "box"
    if shape == "cylinder":
        # Mix regular canisters and tall slender containers
        if rng.random() < 0.45:
            radius = float(rng.uniform(0.028, 0.036))
            half_h = float(rng.uniform(0.062, 0.088))
        else:
            radius = float(rng.uniform(0.036, 0.048))
            half_h = float(rng.uniform(0.055, 0.082))
    else:
        radius = float(rng.uniform(0.032, 0.048))
        half_h = float(rng.uniform(0.052, 0.082))

    mass = float(rng.uniform(0.14, 1.35))
    com_z_rel = float(rng.uniform(-0.28, 0.34))
    friction = float(rng.uniform(0.24, 0.70))
    # Geometrically grounded fragility: slender light cylinders (e.g., full paper cup / thin bottle)
    fragile = bool((mass < 0.48) and (shape == "cylinder") and (radius < 0.039))
    is_high_risk = bool(rng.random() < high_risk_prob)
    hazard_dist = float(rng.uniform(0.105, 0.148) if is_high_risk else rng.uniform(0.23, 0.34))
    return ObjectSpec(
        shape=shape, radius=radius, half_height=half_h,
        mass=mass, com_z_rel=com_z_rel, friction=friction,
        fragile=fragile, hazard_dist=hazard_dist,
    )


def sample_noisy_pointcloud(
    obj: ObjectSpec, n_points: int = 256, noise: Optional[NoiseSpec] = None,
    rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Generate realistic camera-front partial 3D surface point cloud P0 (no RGB!) with sensor degradation.

    Coordinates are centered at (x=0, y=0) with tabletop strictly at z=0, matching virtual RGB-D
    backprojection from a front-angled camera (y < 0 looking toward +y) plus Gaussian depth noise
    and random partial occlusion patch dropout.
    """
    rng = rng or np.random.default_rng(0)
    noise = noise or NoiseSpec()
    H = 2.0 * obj.half_height
    R = obj.radius
    raw_n = int(n_points * 1.45)

    if obj.shape == "cylinder":
        # 75% front-visible curved side (-pi to 0 -> y <= 0), 25% top lid
        n_side = int(raw_n * 0.75)
        n_top = raw_n - n_side
        theta = rng.uniform(-np.pi, 0.0, size=n_side)
        z_s = rng.uniform(0.0, H, size=n_side)
        pts_side = np.stack([R * np.cos(theta), R * np.sin(theta), z_s], axis=1)

        r_t = R * np.sqrt(rng.uniform(0.0, 1.0, size=n_top))
        th_t = rng.uniform(0.0, 2.0 * np.pi, size=n_top)
        pts_top = np.stack([r_t * np.cos(th_t), r_t * np.sin(th_t), np.full(n_top, H)], axis=1)
        pts = np.concatenate([pts_side, pts_top], axis=0)
    else:
        # Front face (y=-R), one random visible side (x=+-R), and top face (z=H)
        n_f = int(raw_n * 0.50)
        n_s = int(raw_n * 0.25)
        n_t = raw_n - n_f - n_s
        pts_f = np.stack([rng.uniform(-R, R, n_f), np.full(n_f, -R), rng.uniform(0.0, H, n_f)], axis=1)
        side_sign = 1.0 if rng.random() < 0.5 else -1.0
        pts_s = np.stack([np.full(n_s, side_sign * R), rng.uniform(-R, R, n_s), rng.uniform(0.0, H, n_s)], axis=1)
        pts_t = np.stack([rng.uniform(-R, R, n_t), rng.uniform(-R, R, n_t), np.full(n_t, H)], axis=1)
        pts = np.concatenate([pts_f, pts_s, pts_t], axis=0)

    # Random small yaw perturbation & realistic RealSense D435i noise + partial occlusion dropout
    yaw = rng.uniform(-0.20, 0.20)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pts = pts @ rot.T
    pts += rng.normal(0.0, noise.pc_depth_std_m, size=pts.shape)

    # Simulate realistic 15% localized occlusion patch
    occ_center = pts[rng.integers(0, len(pts))]
    dists = np.linalg.norm(pts - occ_center, axis=1)
    keep = dists > rng.uniform(0.012, 0.026)
    if np.sum(keep) >= n_points // 2:
        pts = pts[keep]

    idx = rng.choice(len(pts), size=n_points, replace=(len(pts) < n_points))
    pts = pts[idx].astype(np.float32)
    pts[:, 2] = np.clip(pts[:, 2], 0.0, 0.30)
    return pts


def encode_action(
    action_type: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    hazard_prox: float,
) -> np.ndarray:
    """Encode unified 6-dim action vector a for the 3-head physical world model."""
    is_push = 1.0 if action_type == "push" else 0.0
    is_lift = 1.0 if action_type == "lift" else 0.0
    return np.array([is_push, is_lift, contact_z_rel, effort_norm, dist_norm, hazard_prox], dtype=np.float32)


class Phase1CounterfactualEnv:
    """Multi-geometry MuJoCo environment for Phase 1 World Model & Risk-Aware Planner."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(PHASE1_XML)
        self.data = mujoco.MjData(self.model)

        self.obj_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        self.cyl_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_cyl")
        self.box_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_box")
        self.haz_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hazard_cup")

        self.obj_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
        self.haz_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "hazard_jnt")
        self.obj_q = int(self.model.jnt_qposadr[self.obj_jnt])
        self.haz_q = int(self.model.jnt_qposadr[self.haz_jnt])

        self.px_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_x")])
        self.py_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_y")])
        self.pz_q = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "probe_z")])

        self.act_x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_x")
        self.act_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_y")
        self.act_z = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_z")
        self.grasp_eq = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")

    def _set_eq_active(self, active: bool) -> None:
        val = 1 if active else 0
        if hasattr(self.data, "eq_active"):
            self.data.eq_active[self.grasp_eq] = val
        elif hasattr(self.model, "eq_active"):
            self.model.eq_active[self.grasp_eq] = val

    def _set_gains(self, act_id: int, kp: float, kv: float, fmax: float) -> None:
        self.model.actuator_gainprm[act_id, 0] = kp
        self.model.actuator_biasprm[act_id, 1] = -kp
        self.model.actuator_biasprm[act_id, 2] = -kv
        self.model.actuator_forcerange[act_id] = [-fmax, fmax]

    def configure_object(self, obj: ObjectSpec) -> None:
        """Dynamically reconfigure geometry, inertia, CoM, friction, and adjacent hazard."""
        R, hh = obj.radius, obj.half_height
        H = 2.0 * hh
        m = obj.mass

        self.model.body_mass[self.obj_bid] = m
        self.model.body_ipos[self.obj_bid] = np.array([0.0, 0.0, obj.com_z_rel * hh])
        if obj.shape == "cylinder":
            ixx = m * (3.0 * R * R + H * H) / 12.0
            izz = 0.5 * m * R * R
            self.model.geom_size[self.cyl_gid] = np.array([R, hh, 0.0])
            self.model.geom_friction[self.cyl_gid] = np.array([obj.friction, 0.005, 0.0005])
            self.model.geom_contype[self.cyl_gid] = 1
            self.model.geom_conaffinity[self.cyl_gid] = 1
            self.model.geom_rgba[self.cyl_gid, 3] = 1.0
            self.model.geom_contype[self.box_gid] = 0
            self.model.geom_conaffinity[self.box_gid] = 0
            self.model.geom_rgba[self.box_gid, 3] = 0.0
        else:
            w = 2.0 * R
            ixx = m * (w * w + H * H) / 12.0
            izz = m * (w * w + w * w) / 6.0
            self.model.geom_size[self.box_gid] = np.array([R, R, hh])
            self.model.geom_friction[self.box_gid] = np.array([obj.friction, 0.005, 0.0005])
            self.model.geom_contype[self.box_gid] = 1
            self.model.geom_conaffinity[self.box_gid] = 1
            self.model.geom_rgba[self.box_gid, 3] = 1.0
            self.model.geom_contype[self.cyl_gid] = 0
            self.model.geom_conaffinity[self.cyl_gid] = 0
            self.model.geom_rgba[self.cyl_gid, 3] = 0.0

        self.model.body_inertia[self.obj_bid] = np.array([ixx, ixx, izz])
        # Update weld vertical offset so probe sits cleanly at top lid during micro-lift
        self.model.eq_data[self.grasp_eq, 3:6] = np.array([0.0, 0.0, -(hh + 0.005)])

    def _reset_scene(self, obj: ObjectSpec, probe_pos: Tuple[float, float, float]) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._set_eq_active(False)
        # Set exact initial resting heights
        self.data.qpos[self.obj_q : self.obj_q + 3] = np.array([0.0, 0.0, obj.half_height + 0.0002])
        self.data.qpos[self.obj_q + 3 : self.obj_q + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qpos[self.haz_q : self.haz_q + 3] = np.array([obj.hazard_dist, 0.0, 0.0602])
        self.data.qpos[self.haz_q + 3 : self.haz_q + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        self.data.qpos[self.px_q] = probe_pos[0]
        self.data.qpos[self.py_q] = probe_pos[1]
        self.data.qpos[self.pz_q] = probe_pos[2]
        self.data.ctrl[self.act_x] = probe_pos[0]
        self.data.ctrl[self.act_y] = probe_pos[1]
        self.data.ctrl[self.act_z] = probe_pos[2]
        mujoco.mj_forward(self.model, self.data)

    def execute_action(
        self,
        obj: ObjectSpec,
        action_type: str,
        contact_z_rel: float = 0.20,
        effort_norm: float = 0.55,
        dist_norm: float = 0.50,
        noise: Optional[NoiseSpec] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict:
        """Run a real MuJoCo push or lift/transport rollout and return noisy tau + exact failure labels."""
        rng = rng or np.random.default_rng(0)
        noise = noise or NoiseSpec()
        self.configure_object(obj)
        H = 2.0 * obj.half_height
        hazard_prox = float(np.clip((0.32 - obj.hazard_dist) / 0.22, 0.0, 1.0))

        dx_mid = dx_end = dz_mid = dz_end = 0.0
        fx_mid = fx_peak = fz_mid = fz_steady = 0.0
        max_obj_tilt = max_haz_tilt = z_lag = 0.0
        tipped = spilled = dropped = crushed = False

        if action_type == "push":
            push_z = float(np.clip(contact_z_rel * H, 0.016, H - 0.010))
            push_dist = 0.026 + dist_norm * 0.068  # 2.6 cm .. 9.4 cm
            kp_x = 120.0 + effort_norm * 260.0     # 120 .. 380 N/m
            fmax_x = 4.0 + effort_norm * 14.0      # 4 .. 18 N
            x_start = -(obj.radius + 0.014 + 0.010)
            self._reset_scene(obj, (x_start, 0.0, push_z))
            self._set_gains(self.act_x, kp=kp_x, kv=28.0, fmax=fmax_x)
            self._set_gains(self.act_y, kp=300.0, kv=32.0, fmax=14.0)
            self._set_gains(self.act_z, kp=300.0, kv=32.0, fmax=14.0)

            for _ in range(25):
                mujoco.mj_step(self.model, self.data)
            x0 = float(self.data.xpos[self.obj_bid, 0])
            hx0 = float(self.data.xpos[self.haz_bid, 0])

            n_ramp, n_hold = 380, 120
            dx_seq, fx_seq = [], []
            for step in range(n_ramp + n_hold):
                alpha = min(1.0, step / float(n_ramp))
                self.data.ctrl[self.act_x] = x_start + alpha * push_dist
                mujoco.mj_step(self.model, self.data)
                ot = quat_tilt_deg(self.data.qpos[self.obj_q + 3 : self.obj_q + 7])
                ht = quat_tilt_deg(self.data.qpos[self.haz_q + 3 : self.haz_q + 7])
                max_obj_tilt = max(max_obj_tilt, ot)
                max_haz_tilt = max(max_haz_tilt, ht)
                if step % 10 == 0:
                    dx_seq.append(float(self.data.xpos[self.obj_bid, 0] - x0))
                    fx_seq.append(float(self.data.actuator_force[self.act_x]))

            dx_mid = float(dx_seq[len(dx_seq) // 2])
            dx_end = float(dx_seq[-1])
            fx_mid = float(np.mean(fx_seq[len(fx_seq) // 3 : 2 * len(fx_seq) // 3]))
            fx_peak = float(np.max(fx_seq))
            haz_disp = float(abs(self.data.xpos[self.haz_bid, 0] - hx0))
            tipped = bool(max_obj_tilt > 16.0)
            spilled = bool(max_haz_tilt > 10.0 or haz_disp > 0.015)
            # Pushing too hard into a fragile cup can crush/dent it
            crushed = bool(obj.fragile and fx_peak > 7.5)
            moved_ratio = float(np.clip(dx_end / max(push_dist - 0.010, 0.01), 0.0, 1.5))
            lift_ratio = 0.0

        else:
            # Compliant micro-lift (dist_norm <= 0.35) OR full lift-transport execution (dist_norm > 0.35)
            z_start = H + 0.0052
            self._reset_scene(obj, (0.0, 0.0, z_start))
            is_micro_probe = bool(dist_norm <= 0.35)
            if is_micro_probe:
                # Safe compliant micro-lift: kp=450, lift_cmd=0.052 -> lifts all cans 1.5-4.5 cm safely!
                kp_z = 450.0
                fmax_z = 24.0
                lift_cmd = 0.052
                grip_force_n = 3.5  # gentle compliant grip -> never crushes fragile cup!
            else:
                # Full task execution driven by effort_norm (0.2=Light, 0.55=Medium, 0.90=Heavy)
                kp_z = 520.0
                # Gripper/lift capacity scales with commanded effort tier!
                fmax_z = 4.2 + effort_norm * 16.5  # Light~7.5N, Med~13.3N, Heavy~19.0N
                lift_cmd = 0.085
                grip_force_n = 3.0 + effort_norm * 11.0  # Light~5.2N, Med~9.0N, Heavy~12.9N

            self._set_gains(self.act_z, kp=kp_z, kv=42.0, fmax=fmax_z)
            self._set_gains(self.act_x, kp=400.0, kv=40.0, fmax=15.0)
            self._set_gains(self.act_y, kp=400.0, kv=40.0, fmax=15.0)
            self._set_eq_active(True)
            mujoco.mj_forward(self.model, self.data)

            z0 = float(self.data.xpos[self.obj_bid, 2])
            n_ramp, n_hold = 250, 140
            dz_seq, fz_seq, lag_seq = [], [], []
            for step in range(n_ramp + n_hold):
                alpha = min(1.0, step / float(n_ramp))
                z_cmd = z_start + alpha * lift_cmd
                self.data.ctrl[self.act_z] = z_cmd
                mujoco.mj_step(self.model, self.data)
                if step % 10 == 0:
                    dz_seq.append(float(self.data.xpos[self.obj_bid, 2] - z0))
                    fz_seq.append(float(self.data.actuator_force[self.act_z]))
                    lag_seq.append(float(z_cmd - self.data.qpos[self.pz_q]))

            self._set_eq_active(False)
            dz_mid = float(dz_seq[len(dz_seq) // 2])
            dz_end = float(np.mean(dz_seq[-10:]))
            fz_mid = float(np.mean(fz_seq[len(fz_seq) // 3 : 2 * len(fz_seq) // 3]))
            fz_steady = float(np.mean(fz_seq[-10:]))
            z_lag = float(np.mean(lag_seq[-10:]))
            moved_ratio = 0.0
            lift_ratio = float(np.clip(dz_end / 0.035, 0.0, 1.5))

            if not is_micro_probe:
                # Real physical execution failure modes separating Recoverable (Level 3) vs Irreversible (Level 4):
                # 1. Under-force stall: required weight exceeds lift capacity
                req_force = (obj.mass + 0.22) * 9.81
                under_force = bool((req_force > fmax_z * 0.96) or (dz_end < 0.018))
                # 2. Over-force crush on thin-walled fragile slender cylinder (irreversible!)
                crushed = bool(obj.fragile and grip_force_n > 8.2)
                # 3. Irreversible drop/spill ONLY in cluttered high-risk hazard zone (clear tabletop stall is recoverable!)
                dropped = bool(under_force and (obj.hazard_dist < 0.16))
                spilled = bool((obj.mass < 0.38) and (effort_norm > 0.70) and (obj.hazard_dist < 0.16))

        # Inject realistic sensor noise into observable response tau
        f_bias = float(rng.uniform(-noise.force_bias_n, noise.force_bias_n))
        tau_raw = np.array([
            dx_mid + rng.normal(0.0, noise.pos_std_m),
            dx_end + rng.normal(0.0, noise.pos_std_m),
            dz_mid + rng.normal(0.0, noise.pos_std_m),
            dz_end + rng.normal(0.0, noise.pos_std_m),
            fx_mid + f_bias + rng.normal(0.0, noise.force_std_n),
            fx_peak + f_bias + rng.normal(0.0, noise.force_std_n),
            fz_mid + f_bias + rng.normal(0.0, noise.force_std_n),
            fz_steady + f_bias + rng.normal(0.0, noise.force_std_n),
            max(0.0, max_obj_tilt + rng.normal(0.0, noise.tilt_std_deg)),
            z_lag + rng.normal(0.0, 0.0006),
            moved_ratio,
            lift_ratio,
        ], dtype=np.float32)

        irreversible_fail = bool(tipped or spilled or dropped or crushed)
        action_vec = encode_action(action_type, contact_z_rel, effort_norm, dist_norm, hazard_prox)
        phi_true = np.array([obj.mass, obj.com_z_rel, obj.friction], dtype=np.float32)

        return {
            "action_vec": action_vec,
            "phi_true": phi_true,
            "tau_norm": (tau_raw / TAU_SCALE).astype(np.float32),
            "tau_raw": tau_raw,
            "irreversible_fail": irreversible_fail,
            "tipped": tipped,
            "spilled": spilled,
            "dropped": dropped,
            "crushed": crushed,
            "dz_end_clean": dz_end,
            "dx_end_clean": dx_end,
            "max_obj_tilt": max_obj_tilt,
        }
