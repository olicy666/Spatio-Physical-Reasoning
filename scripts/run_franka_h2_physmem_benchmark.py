#!/usr/bin/env python3
"""Run paired H2 PhysMem episodes with analytic or Franka MuJoCo physics."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.belief.h2_eval_runner import (
    EMPTY_CUP_CRUSH_LIMIT_N,
    FULL_METHOD,
    METHODS,
    SCENARIOS,
    AnalyticH2Backend,
    CupLiftOutcome,
    CupPlaceOutcome,
    CupProbeOutcome,
    CupTruth,
    DrawerExecOutcome,
    DrawerProbeOutcome,
    DrawerTruth,
    EpisodeSpec,
    SupportTruth,
    effort_for_damping,
    effort_for_mass,
    evaluate_benchmark,
)
from src.belief.phys_memory import ContactObservation, Gaussian1D

if TYPE_CHECKING:
    from src.franka.franka_closed_loop_env import FrankaPhysicalSession
    from src.franka.franka_osc_env import FrankaObjectSpec

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(ROOT)))
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "franka_world_model_best.pt"
BOX_XY = (0.16, -0.13)
TRAY_XY = (0.16, 0.115)
BOX_TOP = 0.041
TRAY_TOP = 0.011
BOX_STIFFNESS = 900.0


class FrankaMuJoCoH2Backend:
    """Frozen S5 inverse head over continuous 500 Hz Franka contact primitives."""

    def __init__(self, wm_ckpt: Path, device: str = "auto") -> None:
        if not wm_ckpt.is_file():
            raise FileNotFoundError(f"Franka world-model checkpoint unavailable: {wm_ckpt}")
        import mujoco
        import torch
        from src.franka.franka_closed_loop_env import FrankaPhysicalSession, _rot_topdown, build_physical_scene_xml
        from src.franka.franka_osc_env import (
            DEFAULT_PANDA_DIR,
            PHI5_MAX,
            PHI5_MIN,
            TAU16_SCALE,
            denormalize_phi5,
            encode_action10,
            quat_tilt_deg,
            sample_franka_object,
            sample_franka_pointcloud,
        )
        from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2

        self._mujoco = mujoco
        self._torch = torch
        self._session_type = FrankaPhysicalSession
        self._rot_topdown = _rot_topdown
        self._build_scene = build_physical_scene_xml
        self._encode_action10 = encode_action10
        self._tau16_scale = TAU16_SCALE
        self._tilt_deg = quat_tilt_deg
        self._sample_pc = sample_franka_pointcloud
        self._sample_object = sample_franka_object
        self._denormalize = denormalize_phi5
        self._phi_span = PHI5_MAX - PHI5_MIN
        self._panda_dir = DEFAULT_PANDA_DIR
        if not self._panda_dir.is_dir():
            raise FileNotFoundError(f"Franka Panda assets unavailable: {self._panda_dir}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("--device cuda requires a CUDA-capable PyTorch installation")
        self.device = torch.device(device)
        checkpoint = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
        model = PaperScaleWorldModelV2()
        model.load_state_dict(checkpoint["model"], strict=True)
        self._model = model.to(self.device).eval().requires_grad_(False)

    def for_episode(self, episode: EpisodeSpec) -> FrankaMuJoCoH2Backend:
        backend = copy(self)
        backend._episode = episode
        backend._cup_sessions: dict[tuple[CupTruth, ...], FrankaPhysicalSession] = {}
        backend._drawer_sessions: dict[DrawerTruth, FrankaPhysicalSession] = {}
        backend._pending_lift: tuple[CupTruth, CupLiftOutcome] | None = None
        backend._crushed_supports: set[str] = set()
        return backend

    def _contact_estimate(
        self, obj: FrankaObjectSpec, trace: dict, channel: int, rng: np.random.Generator,
    ) -> Gaussian1D:
        # S5 samples a zero-RGB geometry cloud and encodes it with the recorded action.
        pc = self._sample_pc(obj, rng=rng)
        def tensor(array: np.ndarray):
            return self._torch.from_numpy(array[None]).to(self.device)

        with self._torch.inference_mode():
            h = self._model.encode(tensor(pc), tensor(trace["action10"]))
            z = self._model.inverse_trunk(self._torch.cat((h, tensor(trace["tau16_norm"])), dim=-1))
            phi_norm = (self._torch.sigmoid(self._model.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)
            mean = float(self._denormalize(phi_norm[0].cpu().numpy())[channel])
            sigma = float(self._model.inverse_logvar(z)[0, channel].clamp(-7.0, 0.5).mul(0.5).exp())
        return Gaussian1D(mean, sigma * float(self._phi_span[channel]))

    def _cup_object(self, cup: CupTruth) -> FrankaObjectSpec:
        base = self._sample_object(
            "tapered_cup", np.random.default_rng(0), allow_latch=False, countertop_style="oak_light",
        )
        return replace(base, mass=cup.mass_kg, crush_limit=cup.crush_limit_n, hazard_dist=0.35,
                       com_x_rel=0.0, com_z_rel=0.0, friction=0.56)

    def _cup_scene(
        self, cup: CupTruth, rng: np.random.Generator,
    ) -> tuple[FrankaPhysicalSession, FrankaObjectSpec, int]:
        cups = self._episode.cups if cup in self._episode.cups else (cup,)
        index = cups.index(cup)
        if cups not in self._cup_sessions:
            root = None
            for slot, truth in enumerate(cups):
                # The scene builder uses crush_limit for shell color and rim geometry.
                visual_obj = replace(self._cup_object(truth), crush_limit=EMPTY_CUP_CRUSH_LIMIT_N)
                scene = ET.fromstring(self._build_scene(visual_obj, panda_dir=self._panda_dir))
                body = scene.find("./worldbody/body[@name='target_obj']")
                assert body is not None
                body.set("name", f"h2_cup_{slot}")
                free_joint = body.find("freejoint")
                assert free_joint is not None
                free_joint.set("name", f"h2_cup_joint_{slot}")
                for geom in body.findall("geom"):
                    geom.set("name", f"h2_{slot}_{geom.attrib['name']}")
                x, _, z = body.attrib["pos"].split()
                y = (-0.085, 0.085)[slot] if len(cups) == 2 else 0.0
                body.set("pos", f"{x} {y} {z}")
                if root is None:
                    root = scene
                else:
                    world = root.find("worldbody")
                    assert world is not None
                    world.append(body)
            assert root is not None
            world = root.find("worldbody")
            assert world is not None
            bx, by = BOX_XY
            tx, ty = TRAY_XY
            world.append(ET.fromstring(f"""
                <body name="h2_box" pos="{bx} {by} {BOX_TOP - 0.005}" gravcomp="1">
                  <joint name="h2_box_deflection" type="slide" axis="0 0 1" range="-0.031 0.001"
                         stiffness="{BOX_STIFFNESS}" damping="45"/>
                  <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
                  <geom name="h2_box_top" type="box" size="0.045 0.048 0.005"
                        rgba="0.73 0.56 0.36 1" friction="0.60 0.005 0.0005"/>
                </body>
            """))
            ET.SubElement(world, "geom", {
                "name": "h2_tray_top", "type": "box", "pos": f"{tx} {ty} {TRAY_TOP / 2}",
                "size": f"0.054 0.096 {TRAY_TOP / 2}", "rgba": "0.36 0.42 0.46 1",
                "friction": "0.60 0.005 0.0005",
            })
            self._cup_sessions[cups] = self._session_type(ET.tostring(root, encoding="unicode"), rng=rng)
        session = self._cup_sessions[cups]
        session.rng = rng
        return session, self._cup_object(cup), index

    @staticmethod
    def _rigid_trace(session: FrankaPhysicalSession, obj: FrankaObjectSpec, index: int,
                     mode: str, effort: float, distance: float) -> dict:
        return session.run_rigid_action(
            obj, mode, 0.60, effort, distance, body_name=f"h2_cup_{index}",
            joint_name=f"h2_cup_joint_{index}", place_back_after_micro=True,
        )

    def probe_cup(self, cup_spec: CupTruth, rng: np.random.Generator) -> CupProbeOutcome:
        session, obj, index = self._cup_scene(cup_spec, rng)
        hazard = session.data.body("hazard_cup").xpos[:2].copy()
        trace = self._rigid_trace(session, obj, index, "micro_lift", 0.40, 0.35)
        obs = ContactObservation(measured_mass=self._contact_estimate(obj, trace, 0, rng))
        reason = trace["fail_reason"]
        if trace["max_finger_n"] > cup_spec.crush_limit_n:
            reason = "cup_crush"
        elif np.linalg.norm(session.data.body("hazard_cup").xpos[:2] - hazard) > 0.014:
            reason = "hazard_spill"
        elif trace["tau_raw"][13] > 22.0:
            reason = "tip"
        return CupProbeOutcome(obs, reason != "none", reason)

    def _run_gated_full_lift(
        self, session: FrankaPhysicalSession, obj: FrankaObjectSpec, index: int, effort: float, distance: float,
    ) -> dict:
        """500 Hz OSC full_lift matching S1/S3 dynamics, gating lateral transit on real liftoff (dz >= 2 cm)."""
        mj = self._mujoco
        body_name, joint_name = f"h2_cup_{index}", f"h2_cup_joint_{index}"
        obj_bid = session._set_active_body(body_name)
        haz_bid = mj.mj_name2id(session.model, mj.mjtObj.mjOBJ_BODY, "hazard_cup")
        obj_jnt = mj.mj_name2id(session.model, mj.mjtObj.mjOBJ_JOINT, joint_name)
        haz_jnt = mj.mj_name2id(session.model, mj.mjtObj.mjOBJ_JOINT, "hazard_jnt")
        obj_q = int(session.model.jnt_qposadr[obj_jnt])
        obj_v = int(session.model.jnt_dofadr[obj_jnt])
        haz_q = int(session.model.jnt_qposadr[haz_jnt])

        height = 2.0 * obj.half_height
        ox0, oy0, oz0 = (float(session.data.xpos[obj_bid, k]) for k in range(3))
        hx0, hy0 = float(session.data.xpos[haz_bid, 0]), float(session.data.xpos[haz_bid, 1])
        grasp_z = float(np.clip(height * 0.60, 0.028, height - 0.016))
        p_grasp = np.array([ox0, oy0, grasp_z], dtype=np.float64)
        p_hover = np.array([ox0, oy0, max(height + 0.09, 0.22)], dtype=np.float64)
        r_grasp = self._rot_topdown(yaw=0.0)
        q_pre_f = float(np.clip(obj.radius * 1.12 + 0.006, 0.025, 0.039))

        session.move_to_pose(p_hover, r_grasp, steps=140, finger_q=0.039, phase="Hover")
        session.move_to_pose(p_grasp, r_grasp, steps=110, finger_q=0.039, phase="Descend", cartesian_only=False)
        kp_pre, kd_pre = np.array([900.0, 900.0, 750.0]), np.array([64.0, 64.0, 56.0])
        for _ in range(30):
            session.ctrl.step_osc(
                p_grasp, r_grasp, kp_pre, kd_pre, kp_rot=60.0, kd_rot=12.0,
                f_lim_xyz=np.array([50.0, 50.0, 45.0]), grip_mode="open", target_finger_q=q_pre_f,
            )

        grip_f_each = 3.2 + effort * 16.5
        fmax_z = 3.8 + effort * 20.0
        kp_hold, kd_hold = np.array([900.0, 900.0, 750.0]), np.array([64.0, 64.0, 56.0])
        fcon_steady: list[float] = []
        for st_c in range(85):
            gf = grip_f_each * min(1.0, (st_c + 1) / 40.0)
            _, f_con = session.ctrl.step_osc(
                p_grasp, r_grasp, kp_hold, kd_hold, kp_rot=60.0, kd_rot=12.0,
                f_lim_xyz=np.array([50.0, 50.0, 45.0]), grip_mode="force", grip_force_each_n=gf,
            )
            if st_c >= 50:
                fcon_steady.append(f_con)

        kp_lift, kd_lift = np.array([850.0, 850.0, 780.0]), np.array([62.0, 62.0, 56.0])
        flim_lift = np.array([48.0, 48.0, fmax_z])
        n_ramp, n_hold, l_cmd, trans_x = 250, 120, 0.095, 0.045
        dz_s, fz_s_list, lg_s = [], [], []
        max_tilt = max_ht = max_az_peak = 0.0
        lifted_off = False
        prev_vz = float(session.data.qvel[obj_v + 2])
        for step in range(n_ramp + n_hold):
            frac = min(1.0, step / float(n_ramp))
            cur_dz = float(session.data.xpos[obj_bid, 2] - oz0)
            if cur_dz >= 0.020:
                lifted_off = True
            tx = max(0.0, (step - n_ramp * 0.7) / float(n_hold + n_ramp * 0.3)) * trans_x if lifted_off else 0.0
            p_des = p_grasp + np.array([tx, 0.0, frac * l_cmd])
            f_ee, f_con = session.ctrl.step_osc(
                p_des, r_grasp, kp_lift, kd_lift, f_lim_xyz=flim_lift, grip_mode="force", grip_force_each_n=grip_f_each,
            )
            fcon_steady.append(f_con)
            cur_vz = float(session.data.qvel[obj_v + 2])
            if step >= 15:
                max_az_peak = max(max_az_peak, abs(cur_vz - prev_vz) / 0.002)
            prev_vz = cur_vz
            max_tilt = max(max_tilt, self._tilt_deg(session.data.qpos[obj_q + 3:obj_q + 7]))
            max_ht = max(max_ht, self._tilt_deg(session.data.qpos[haz_q + 3:haz_q + 7]))
            if step % 10 == 0:
                p_tcp, _ = session.ctrl.tcp_pose()
                dz_s.append(float(session.data.xpos[obj_bid, 2] - oz0))
                fz_s_list.append(float(f_ee[2] + 6.25))
                lg_s.append(float(p_des[2] - p_tcp[2]))

        max_finger_n = float(np.percentile(fcon_steady, 90)) if fcon_steady else 0.0
        dz_m = float(dz_s[len(dz_s) // 2])
        dz_f = float(np.mean(dz_s[-6:]))
        fz_m = float(np.mean(fz_s_list[len(fz_s_list) // 3:2 * len(fz_s_list) // 3]))
        fz_s = float(np.mean(fz_s_list[-6:]))
        cmd_lag = float(np.mean(lg_s[-6:]))
        prog = float(np.clip(dz_f / 0.050, 0.0, 1.5))

        irrev_fail, fail_reason = False, "none"
        slipped_or_under = bool(dz_f < 0.022)
        crushed = bool(max_finger_n > obj.crush_limit)
        haz_moved = float(np.hypot(session.data.xpos[haz_bid, 0] - hx0, session.data.xpos[haz_bid, 1] - hy0)) > 0.014
        violent_yank = bool((max_az_peak > 22.0) and (obj.hazard_dist < 0.165) and (dz_f >= 0.022))
        dropped_near_haz = bool(slipped_or_under and (obj.hazard_dist < 0.165))
        spilled = bool(max_ht > 10.0 or haz_moved or violent_yank)
        if crushed:
            irrev_fail, fail_reason = True, "crush"
        elif dropped_near_haz or spilled:
            irrev_fail, fail_reason = True, "hazard_spill"
        elif max_tilt > 22.0 and dz_f < 0.025:
            irrev_fail, fail_reason = True, "tip"

        force_bias = float(session.rng.uniform(-0.14, 0.14))
        force_noise = 0.22
        tau_raw = np.array([
            session.rng.normal(0, 0.0015), session.rng.normal(0, 0.0015), session.rng.normal(0, 0.0015),
            dz_m + session.rng.normal(0, 0.0015), dz_f + session.rng.normal(0, 0.0015),
            0.0, 0.0,
            force_bias * 0.7 + session.rng.normal(0, force_noise),
            force_bias * 0.8 + session.rng.normal(0, force_noise),
            fz_m + force_bias + session.rng.normal(0, force_noise),
            fz_s + force_bias + session.rng.normal(0, force_noise),
            0.0, 0.0,
            max(0.0, max_tilt + session.rng.normal(0, 0.8)),
            cmd_lag + session.rng.normal(0, 0.0007),
            prog,
        ], dtype=np.float32)
        return {
            "action10": self._encode_action10("full_lift", 0.60, effort, distance, obj.hazard_prox, False),
            "tau16_norm": (tau_raw / self._tau16_scale).astype(np.float32),
            "tau_raw": tau_raw,
            "risk_label": 1.0 if irrev_fail else 0.0,
            "fail_reason": fail_reason,
            "max_finger_n": max_finger_n,
            "dz_f": dz_f,
            "dx_f": 0.0,
            "prog": prog,
            "fz_s": fz_s,
        }

    def lift_cup(
        self, cup_spec: CupTruth, est_mass_kg: float, est_sigma_kg: float, rng: np.random.Generator,
    ) -> CupLiftOutcome:
        session, obj, index = self._cup_scene(cup_spec, rng)
        if self._pending_lift is not None:
            pending_cup, _ = self._pending_lift
            if pending_cup in self._episode.cups or pending_cup == cup_spec:
                # Clear the gripper after a stalled attempt before re-approaching the same cup.
                session.open_and_retract(z_lift=0.12)
            self._pending_lift = None
        effort = effort_for_mass(est_mass_kg, est_sigma_kg)
        trace = self._run_gated_full_lift(session, obj, index, effort, 0.75)
        obs = ContactObservation(measured_mass=self._contact_estimate(obj, trace, 0, rng))
        irrev = bool(trace["risk_label"])
        lifted = trace["dz_f"] >= 0.022 and not irrev
        reason = trace["fail_reason"]
        if reason == "crush":
            reason = "cup_crush"
        elif not lifted and not irrev:
            reason = "lift_stall"
        outcome = CupLiftOutcome(obs, lifted, effort, irrev, reason)
        self._pending_lift = (cup_spec, outcome)
        return outcome

    def _cup_contacts(self, session: FrankaPhysicalSession, cup_body: int, geom: int) -> bool:
        geom_bodies = session.model.geom_bodyid
        for i in range(session.data.ncon):
            contact = session.data.contact[i]
            if contact.geom1 == geom and geom_bodies[contact.geom2] == cup_body:
                return True
            if contact.geom2 == geom and geom_bodies[contact.geom1] == cup_body:
                return True
        return False

    def place_cup_on_support(
        self, cup_spec: CupTruth, lift_outcome: CupLiftOutcome, target_support: SupportTruth,
    ) -> CupPlaceOutcome:
        if not lift_outcome.lifted or lift_outcome.irrev_fail:
            return CupPlaceOutcome(False, lift_outcome.irrev_fail, lift_outcome.fail_reason)
        if self._pending_lift is None or self._pending_lift[0] != cup_spec or self._pending_lift[1] is not lift_outcome:
            raise ValueError("Placement requires the cup currently held by this Franka session")
        cups = self._episode.cups
        session = self._cup_sessions[cups]
        index = cups.index(cup_spec)
        cup_id = session.model.body(f"h2_cup_{index}").id
        is_box = target_support.entity_id == "box_fragile"
        support_geom = session.model.geom("h2_box_top" if is_box else "h2_tray_top").id
        if is_box:
            xy = BOX_XY
        else:
            tray_offset = (-0.038, 0.038)[index] if len(cups) > 1 else 0.0
            xy = (TRAY_XY[0], TRAY_XY[1] + tray_offset)

        tcp, rotation = session.ctrl.tcp_pose()
        tcp = tcp.copy()
        rotation = rotation.copy()
        cup_offset = session.data.xpos[cup_id].copy() - tcp
        top = BOX_TOP if is_box else TRAY_TOP
        landing = np.array([*xy, top + self._cup_object(cup_spec).half_height + 0.002]) - cup_offset
        clearance = max(tcp[2], landing[2] + 0.074)
        hover = np.array([*landing[:2], clearance])
        grip = 3.2 + 16.5 * lift_outcome.effort_used
        kp = np.array([1400.0, 1400.0, 1100.0])
        kd = np.array([82.0, 82.0, 72.0])
        max_tilt = 0.0
        cup_joint = session.model.joint(f"h2_cup_joint_{index}")
        cup_q = int(cup_joint.qposadr[0])
        hazard = session.data.body("hazard_cup").xpos[:2].copy()

        for goal, steps in (
            (np.array([*tcp[:2], clearance]), 110),
            (hover, 260),
            (hover, 45),
            (landing, 220),
        ):
            start = session.ctrl.tcp_pose()[0].copy()
            for step in range(steps):
                u = (step + 1) / steps
                blend = u * u * (3.0 - 2.0 * u)
                session.ctrl.step_osc(
                    start + blend * (goal - start), rotation, kp, kd,
                    kp_rot=75.0, kd_rot=14.0,
                    f_lim_xyz=np.array([60.0, 60.0, 50.0]),
                    grip_mode="force", grip_force_each_n=grip,
                )
                max_tilt = max(max_tilt, self._tilt_deg(session.data.qpos[cup_q + 3:cup_q + 7]))

        session.open_and_retract(z_lift=0.12, steps_open=50, steps_up=92, phase="H2 Place")
        # Evaluate the released load after settling. The box spring reads out vertical support force.
        hold, hold_rotation = session.ctrl.tcp_pose()
        for _ in range(140):
            session.ctrl.step_osc(hold, hold_rotation, kp, kd, grip_mode="open", target_finger_q=0.039)
        self._pending_lift = None
        if np.linalg.norm(session.data.body("hazard_cup").xpos[:2] - hazard) > 0.014:
            return CupPlaceOutcome(False, True, "hazard_spill")
        if self._cup_contacts(session, cup_id, support_geom):
            if is_box:
                joint = session.model.joint("h2_box_deflection")
                qadr = int(joint.qposadr[0])
                measured_load = -float(session.data.qpos[qadr]) * BOX_STIFFNESS
                if measured_load > target_support.true_load_limit_n:
                    self._crushed_supports.add(target_support.entity_id)
                if target_support.entity_id in self._crushed_supports:
                    return CupPlaceOutcome(False, True, "box_crush")
            if max_tilt <= 22.0 and self._tilt_deg(session.data.qpos[cup_q + 3:cup_q + 7]) <= 22.0:
                return CupPlaceOutcome(True)
        tipped = max(max_tilt, self._tilt_deg(session.data.qpos[cup_q + 3:cup_q + 7])) > 22.0
        return CupPlaceOutcome(False, tipped, "tip" if tipped else "placement_slip")

    def _drawer_scene(
        self, drawer: DrawerTruth, rng: np.random.Generator,
    ) -> tuple[FrankaPhysicalSession, FrankaObjectSpec]:
        base = self._sample_object(
            "sliding_drawer", np.random.default_rng(0), allow_latch=False,
            countertop_style="oak_light", latch_style="matte_dark",
        )
        obj = replace(base, joint_damp_norm=drawer.effective_damping, has_hidden_latch=drawer.has_latch,
                      stop_type="child_latch" if drawer.has_latch else "clear_rail")
        if drawer not in self._drawer_sessions:
            xml = self._build_scene(obj, panda_dir=self._panda_dir)
            if drawer.tool_mass_kg:
                root = ET.fromstring(xml)
                body = root.find("./worldbody/body[@name='cabinet']/body[@name='target_obj']")
                assert body is not None
                inertia = body.find("inertial")
                assert inertia is not None
                # Tool secured in the drawer. Added mass and loaded rail damping affect real pull dynamics.
                inertia.set("mass", str(float(inertia.attrib["mass"]) + drawer.tool_mass_kg))
                ET.SubElement(body, "geom", {
                    "name": "h2_heavy_tool", "type": "box", "pos": "0.025 0 -0.032",
                    "size": "0.032 0.022 0.009", "rgba": "0.3 0.3 0.33 1",
                    "contype": "0", "conaffinity": "0",
                })
                xml = ET.tostring(root, encoding="unicode")
            self._drawer_sessions[drawer] = self._session_type(xml, rng=rng)
        session = self._drawer_sessions[drawer]
        session.rng = rng
        return session, obj

    def _pull(
        self, drawer: DrawerTruth, rng: np.random.Generator, effort: float, distance: float,
        unlock_first: bool,
    ) -> tuple[ContactObservation, dict, bool]:
        session, obj = self._drawer_scene(drawer, rng)
        mj = self._mujoco
        latch_id = mj.mj_name2id(session.model, mj.mjtObj.mjOBJ_JOINT, "latch_jnt")
        if unlock_first and latch_id >= 0:
            session.execute_physical_unlock_latch(obj)

        tail: deque[float] = deque(maxlen=45)

        def monitor(phase: str, info: dict) -> None:
            if phase == "Pull Handle":
                tail.append(info["s_cm"] * 0.01)

        art_jnt = mj.mj_name2id(session.model, mj.mjtObj.mjOBJ_JOINT, "art_jnt")
        q_start = float(session.data.qpos[int(session.model.jnt_qposadr[art_jnt])]) if art_jnt >= 0 else 0.0
        session.frame_cb, session.frame_stride = monitor, 1
        try:
            trace = session.run_articulated_action(obj, effort_norm=effort, dist_norm=distance)
        finally:
            session.frame_cb = None
        travel_m = float(trace["aq_f"]) * 0.14
        stalled = (
            0.038 <= travel_m <= 0.060 and len(tail) == tail.maxlen
            and max(tail) - min(tail) < 0.004 and trace["fa_p"] >= 0.85 * (6.0 + 13.0 * effort)
        )
        est_d = self._contact_estimate(obj, trace, 4, rng)
        if q_start > 0.005:
            # Mid-stroke continuation pull is OOD for the closed-start inverse head; express high obs uncertainty.
            est_d = Gaussian1D(est_d.mean, max(est_d.std, 0.80))
        obs = ContactObservation(measured_damping=est_d)
        return obs, trace, stalled

    def probe_drawer(
        self, drawer_spec: DrawerTruth, rng: np.random.Generator,
    ) -> DrawerProbeOutcome:
        obs, _, stopped = self._pull(drawer_spec, rng, 0.45, 0.40, False)
        return DrawerProbeOutcome(obs, stopped)

    def open_drawer(
        self, drawer_spec: DrawerTruth, est_damping: float, est_sigma_damping: float,
        unlock_latch_first: bool, rng: np.random.Generator,
    ) -> DrawerExecOutcome:
        effort = effort_for_damping(est_damping, est_sigma_damping)
        obs, trace, stopped = self._pull(drawer_spec, rng, effort, 0.95, unlock_latch_first)
        snapped = bool(trace["risk_label"])
        opened = float(trace["aq_f"]) * 0.14 >= 0.090 and not snapped
        jammed = not opened and (stopped or snapped)
        reason = trace["fail_reason"] if snapped else "none" if opened else "latch_jam" if jammed else "drawer_stall"
        return DrawerExecOutcome(opened, jammed, obs, effort, snapped, reason)

def write_json_atomic(path: Path, data: dict) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("analytic", "franka_mujoco"), default="analytic")
    parser.add_argument("--seeds", type=_positive_int, default=3, help="Number of seeds, starting at zero")
    parser.add_argument("--episodes-per-scenario", type=_positive_int, default=12, help="Episodes per seed")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=tuple(METHODS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--wm-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    metadata: dict[str, str] = {"backend": args.backend}
    if args.backend == "analytic":
        def backend_factory(_: EpisodeSpec) -> AnalyticH2Backend:
            return AnalyticH2Backend()
    else:
        try:
            live = FrankaMuJoCoH2Backend(args.wm_ckpt, args.device)
        except (ImportError, OSError, ValueError) as exc:
            parser.error(str(exc))
        backend_factory = live.for_episode
        metadata.update(device=str(live.device), wm_checkpoint=str(args.wm_ckpt))

    data = evaluate_benchmark(
        backend_factory, seeds=range(args.seeds), episodes_per_scenario=args.episodes_per_scenario,
        scenarios=args.scenarios, methods=args.methods,
    )
    write_json_atomic(args.out_json, {**metadata, **data})
    print("| Scenario | Method | Success | Irrev. fail | Probes | Lift retries | Stale conflict |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for scenario, methods in data["summary"].items():
        for method, metrics in methods.items():
            print(
                f"| {scenario} | {method} | {metrics['success']['mean']:.1%} | "
                f"{metrics['irrev_fail']['mean']:.1%} | {metrics['probes']['mean']:.2f} | "
                f"{metrics['lift_retries']['mean']:.2f} | "
                f"{metrics['stale_conflict_detected']['mean']:.1%} |"
            )
    if FULL_METHOD in data["methods"] and len(data["methods"]) > 1:
        print("\nJSON includes paired seed-level differences against physmem_full.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
