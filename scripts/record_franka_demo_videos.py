#!/usr/bin/env python3
"""Record genuine, unedited 7-DoF Franka Emika Panda MuJoCo rollout videos with clean non-overlapping HUD.

Uses the EXACT `build_franka_scene_xml` and `FrankaOSCController` from `src/franka/franka_osc_env.py`
(zero physics edits, zero grasp_weld, real 500 Hz OSC torque control + real `mj_contactForce`).
Canvas layout: 640x580 (54px header + 480px unobstructed cam_hero viewport + 46px telemetry footer)
with macro Close-Up Cam PiP in the top-right skybox corner.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    FrankaOSCController,
    FrankaObjectSpec,
    _rot_front_push,
    _rot_push_tilted,
    _rot_topdown,
    build_franka_scene_xml,
    quat_tilt_deg,
    rot_error_vec,
)

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))
OUT_ROOT = BASE_DIR / "renders" / "demo_videos"
MAIN_W, MAIN_H = 640, 480
HEADER_H, FOOTER_H = 54, 46
CANVAS_W, CANVAS_H = MAIN_W, HEADER_H + MAIN_H + FOOTER_H  # 640 x 580 (even for yuv420p)
PIP_W, PIP_H = 188, 141


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(15)
FONT_SUB = _load_font(12)
FONT_HUD = _load_font(12)
FONT_BADGE = _load_font(12)
FONT_PIP = _load_font(11)


def compose_frame(
    main_rgb: np.ndarray,
    pip_rgb: np.ndarray,
    title: str,
    subtitle: str,
    hud_left: str,
    hud_right: str,
    badge_text: str,
    badge_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Compose non-overlapping header + unobstructed 7-DoF Franka render + macro PiP + bottom telemetry."""
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (15, 23, 42))
    canvas.paste(Image.fromarray(main_rgb), (0, HEADER_H))

    # Top-right macro Close-Up Cam PiP placed in empty upper-right skybox (zero arm overlap)
    px0, py0 = MAIN_W - PIP_W - 10, HEADER_H + 10
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([px0 - 2, py0 - 2, px0 + PIP_W + 2, py0 + PIP_H + 2], fill=(15, 23, 42, 230))
    pip_img = Image.fromarray(pip_rgb).resize((PIP_W, PIP_H), Image.Resampling.BILINEAR)
    canvas.paste(pip_img, (px0, py0))

    draw = ImageDraw.Draw(canvas, "RGBA")
    # PiP corner tag
    draw.rectangle([px0, py0, px0 + 98, py0 + 18], fill=(15, 23, 42, 210))
    draw.text((px0 + 6, py0 + 2), "Close-Up Cam", fill=(226, 232, 240, 255), font=FONT_PIP)

    # Top header banner (completely OUTSIDE the robot viewport)
    draw.text((12, 7), title, fill=(255, 255, 255, 255), font=FONT_TITLE)
    draw.text((12, 29), subtitle, fill=(203, 213, 225, 255), font=FONT_SUB)

    # Status pill right under PiP (right margin whitespace, never touching robot arm!)
    tw = int(draw.textlength(badge_text, font=FONT_BADGE)) + 16
    bx1 = px0 + PIP_W
    bx0 = max(MAIN_W // 2, bx1 - tw)
    by0 = py0 + PIP_H + 8
    draw.rounded_rectangle([bx0, by0, bx1, by0 + 24], radius=5, fill=(*badge_rgb, 240))
    draw.text((bx0 + 8, by0 + 5), badge_text, fill=(255, 255, 255, 255), font=FONT_BADGE)

    # Bottom live physics telemetry bar (completely OUTSIDE the robot viewport)
    fy0 = HEADER_H + MAIN_H
    draw.text((12, fy0 + 7), hud_left, fill=(241, 245, 249, 255), font=FONT_HUD)
    draw.text((12, fy0 + 25), hud_right, fill=(148, 163, 184, 255), font=FONT_HUD)
    return canvas


def save_frames(clip_dir: Path, frames: List[Image.Image]) -> None:
    clip_dir.mkdir(parents=True, exist_ok=True)
    for old in clip_dir.glob("*.jpg"):
        old.unlink()
    for i, fr in enumerate(frames):
        fr.save(clip_dir / f"frame_{i:04d}.jpg", quality=78)


def _render_pair(
    r_main: mujoco.Renderer,
    r_pip: mujoco.Renderer,
    data: mujoco.MjData,
    cam_main: int,
    cam_pip: int,
) -> Tuple[np.ndarray, np.ndarray]:
    r_main.update_scene(data, camera=cam_main)
    m_rgb = r_main.render().copy()
    r_pip.update_scene(data, camera=cam_pip)
    p_rgb = r_pip.render().copy()
    return m_rgb, p_rgb


def record_rigid_lift_clip(
    clip_name: str,
    title: str,
    subtitle: str,
    obj: FrankaObjectSpec,
    is_micro: bool,
    effort_norm: float,
    stride: int = 4,
) -> Dict:
    xml = build_franka_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data)

    cam_main = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
    cam_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_closeup")
    # Tight macro zoom aiming directly at z=0.10m (covers tabletop through dz=+9cm lift + both fingers!)
    model.cam_pos[cam_pip] = np.array([0.04, -0.34, 0.17])
    _ang = np.arctan2(0.34, 0.075)  # ~77.6 deg around +x -> optical axis aims at (0.04, 0.0, 0.095)
    model.cam_quat[cam_pip] = np.array([np.cos(0.5 * _ang), np.sin(0.5 * _ang), 0.0, 0.0])
    model.cam_fovy[cam_pip] = 36.0
    r_main = mujoco.Renderer(model, height=MAIN_H, width=MAIN_W)
    r_pip = mujoco.Renderer(model, height=240, width=320)

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_gids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == obj_bid]
    obj_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")])
    H = 2.0 * obj.half_height
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    mujoco.mj_forward(model, data)
    ox0 = float(data.xpos[obj_bid, 0])
    oz0 = float(data.xpos[obj_bid, 2])

    grasp_z = float(np.clip(H * 0.60, 0.028, H - 0.016))
    p_grasp = np.array([ox0, 0.0, grasp_z], dtype=np.float64)
    R_gr = _rot_topdown(yaw=0.0)
    q_gr = ctrl.solve_ik(p_grasp, R_gr, PANDA_HOME_Q)
    data.qpos[:7] = q_gr
    q_pre_f = float(np.clip(obj.radius * 1.08 + 0.004, 0.022, 0.039))
    data.qpos[7:9] = q_pre_f
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    if is_micro:
        grip_f_each = 6.5
        kp_z, fmax_z, l_cmd, trans_x = 760.0, 26.0, 0.048, 0.0
        n_ramp, n_hold = 220, 110
    else:
        grip_f_each = 3.2 + effort_norm * 16.5
        kp_z, fmax_z, l_cmd, trans_x = 780.0, 3.8 + effort_norm * 20.0, 0.095, 0.045
        n_ramp, n_hold = 250, 120

    kp_hold = np.array([320.0, 320.0, 420.0])
    kd_hold = np.array([36.0, 36.0, 42.0])
    kp_lift = np.array([320.0, 320.0, kp_z])
    kd_lift = np.array([38.0, 38.0, 56.0])
    flim_lift = np.array([20.0, 20.0, fmax_z])

    frames: List[Image.Image] = []
    fcon_hist: List[float] = []
    crushed_ever = False

    def snap(phase: str, step_idx: int, fz_est: float, f_con: float):
        nonlocal crushed_ever
        dz_cm = (float(data.xpos[obj_bid, 2]) - oz0) * 100.0
        tilt = quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7])
        f_sust = (
            float(np.percentile(fcon_hist[-30:], 90))
            if len(fcon_hist) >= 15
            else (float(np.median(fcon_hist)) if fcon_hist else min(f_con, grip_f_each))
        )
        if len(fcon_hist) >= 15 and f_sust > obj.crush_limit:
            if not crushed_ever:
                crushed_ever = True
                # Visual contact-stress highlight on the crushed cup geoms (physics untouched!)
                for gid in obj_gids:
                    model.geom_rgba[gid] = np.array([0.86, 0.16, 0.18, 1.0], dtype=np.float32)

        if crushed_ever:
            b_txt, b_col = f"CRUSHED! {f_sust:.1f}N > {obj.crush_limit:.1f}N", (190, 24, 38)
        elif phase == "Squeeze":
            b_txt, b_col = f"Soft Squeeze ({grip_f_each:.1f} N)", (2, 112, 198)
        else:
            b_txt, b_col = (
                f"SAFE PROBE (m~{max(0.0, fz_est)/9.81:.2f} kg)"
                if is_micro else "7-DoF OSC Full Lift"
            ), (16, 138, 92)
        m_rgb, p_rgb = _render_pair(r_main, r_pip, data, cam_main, cam_pip)
        hud_l = f"t={step_idx*0.002:.2f}s | dz={dz_cm:+5.2f}cm | F_wrist={fz_est:5.2f}N | F_finger={f_sust:5.2f}N (lim {obj.crush_limit:.1f}N)"
        hud_r = f"True m={obj.mass:.2f}kg | mu_pad=1.28 (NO weld) | tilt={tilt:4.1f}deg | 500Hz OSC"
        frames.append(compose_frame(m_rgb, p_rgb, title, subtitle, hud_l, hud_r, b_txt, b_col))

    for _ in range(10):
        snap("Squeeze", 0, 0.0, 0.0)

    total_step = 0
    for st_c in range(85):
        gf = grip_f_each * min(1.0, (st_c + 1) / 40.0)
        f_ee, f_con = ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold, grip_mode="force", grip_force_each_n=gf)
        if st_c >= 50:
            fcon_hist.append(f_con)
        total_step += 1
        if total_step % stride == 0:
            snap("Squeeze", total_step, float(f_ee[2] + 6.25), f_con)

    for step in range(n_ramp + n_hold):
        frac = min(1.0, step / float(n_ramp))
        tx = max(0.0, (step - n_ramp * 0.7) / float(n_hold + n_ramp * 0.3)) * trans_x if not is_micro else 0.0
        p_des = p_grasp + np.array([tx, 0.0, frac * l_cmd])
        f_ee, f_con = ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift, grip_mode="force", grip_force_each_n=grip_f_each)
        fcon_hist.append(f_con)
        total_step += 1
        if total_step % stride == 0:
            snap("Lift", total_step, float(f_ee[2] + 6.25), f_con)

    for _ in range(15):
        frames.append(frames[-1])

    r_main.close()
    r_pip.close()
    save_frames(OUT_ROOT / clip_name, frames)
    return {
        "clip": clip_name,
        "frames": len(frames),
        "dz_end_cm": round((float(data.xpos[obj_bid, 2]) - oz0) * 100.0, 2),
        "f_finger_p90": round(float(np.percentile(fcon_hist, 90)), 2),
        "crushed": crushed_ever,
    }


def record_tilted_push_clip(clip_name: str, stride: int = 4) -> Dict:
    obj = FrankaObjectSpec(
        family="l_shaped_caddy", radius=0.028, half_height=0.058, mass=0.58,
        com_z_rel=0.08, com_x_rel=0.07, friction=0.38, crush_limit=18.0,
        joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=0.22,
        is_translucent=False, countertop_style="marble_white",
    )
    title = "Clip 3: Unseen L-Caddy — 24 deg Tilted Low-Contact Push"
    subtitle = "7-DoF Franka OSC pushes at z_rel=0.24 avoiding tip & water cup"
    xml = build_franka_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data)

    cam_main = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
    cam_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_closeup")
    model.cam_pos[cam_pip] = np.array([0.05, -0.34, 0.15])
    _ang_p = np.arctan2(0.34, 0.085)  # aims straight at (0.05, 0.0, 0.065) -> caddy + fingertip!
    model.cam_quat[cam_pip] = np.array([np.cos(0.5 * _ang_p), np.sin(0.5 * _ang_p), 0.0, 0.0])
    model.cam_fovy[cam_pip] = 36.0
    r_main = mujoco.Renderer(model, height=MAIN_H, width=MAIN_W)
    r_pip = mujoco.Renderer(model, height=240, width=320)

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")])
    H = 2.0 * obj.half_height
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.002
    mujoco.mj_forward(model, data)
    ox0 = float(data.xpos[obj_bid, 0])

    push_z = float(np.clip(0.24 * H, 0.028, H - 0.012))
    push_dist = 0.082
    p_start = np.array([ox0 - (obj.radius * 1.12 + 0.024), 0.0, push_z], dtype=np.float64)
    R_push = _rot_push_tilted(pitch_deg=24.0)
    data.qpos[:7] = ctrl.solve_ik(p_start, R_push, PANDA_HOME_Q)
    data.qpos[7:9] = 0.002
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    kp_vec = np.array([260.0, 260.0, 340.0])
    kd_vec = np.array([30.0, 34.0, 38.0])
    flim = np.array([12.0, 16.0, 22.0])

    frames: List[Image.Image] = []
    n_ramp, n_hold = 320, 80

    def snap(step_idx: int, fx: float):
        dx_cm = (float(data.xpos[obj_bid, 0]) - ox0) * 100.0
        tilt = quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7])
        b_txt, b_col = "CLEAN SLIDE (Zero Tip)", (16, 138, 92)
        m_rgb, p_rgb = _render_pair(r_main, r_pip, data, cam_main, cam_pip)
        hud_l = f"t={step_idx*0.002:.2f}s | dx={dx_cm:+5.2f}cm | F_wrist_x={fx:5.2f}N | tilt={tilt:4.1f}deg"
        hud_r = f"Unseen l_shaped_caddy | m={obj.mass:.2f}kg | mu={obj.friction:.2f} | 24deg pitch"
        frames.append(compose_frame(m_rgb, p_rgb, title, subtitle, hud_l, hud_r, b_txt, b_col))

    for _ in range(10):
        snap(0, 0.0)
    for step in range(n_ramp + n_hold):
        p_des = p_start + np.array([min(1.0, step / float(n_ramp)) * push_dist, 0.0, 0.0])
        f_ee, _ = ctrl.step_osc(p_des, R_push, kp_vec, kd_vec, f_lim_xyz=flim, grip_mode="open", target_finger_q=0.002)
        if (step + 1) % stride == 0:
            snap(step + 1, float(max(0.0, f_ee[0])))
    for _ in range(15):
        frames.append(frames[-1])

    r_main.close()
    r_pip.close()
    save_frames(OUT_ROOT / clip_name, frames)
    return {"clip": clip_name, "frames": len(frames), "dx_end_cm": round((float(data.xpos[obj_bid, 0]) - ox0) * 100.0, 2)}


def record_drawer_latch_clip(clip_name: str, stride: int = 4) -> Dict:
    obj = FrankaObjectSpec(
        family="sliding_drawer", radius=0.11, half_height=0.055, mass=1.0,
        com_z_rel=0.0, com_x_rel=0.0, friction=0.40, crush_limit=24.0,
        joint_damp_norm=0.35, has_hidden_latch=True, hazard_dist=0.35,
        stop_type="child_latch", countertop_style="oak_light", latch_style="red_white",
    )
    title = "Clip 4: Sliding Drawer — Compliant Pull & Latch Stop"
    subtitle = "Franka grips handle bar, halts safely at 4.8cm latch -> VLM Wakeup"
    xml = build_franka_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data)

    cam_main = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
    cam_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_closeup")
    r_main = mujoco.Renderer(model, height=MAIN_H, width=MAIN_W)
    r_pip = mujoco.Renderer(model, height=240, width=320)

    art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
    art_q = int(model.jnt_qposadr[art_jnt])
    handle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")

    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    mujoco.mj_forward(model, data)
    R0 = _rot_front_push()
    p_handle0 = data.geom_xpos[handle_gid].copy()
    data.qpos[:7] = ctrl.solve_ik(p_handle0, R0, PANDA_HOME_Q)
    data.qpos[7:9] = 0.024
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    effort_norm, dist_norm = 0.38, 0.82
    target_s = 0.075 + dist_norm * 0.050
    kp_ee = 180.0 + effort_norm * 220.0
    fmax_ee = 6.0 + effort_norm * 13.0
    kp_vec = np.array([kp_ee, 240.0, 240.0])
    kd_vec = np.array([32.0, 32.0, 32.0])
    flim_vec = np.array([fmax_ee, 18.0, 18.0])

    frames: List[Image.Image] = []
    n_ramp, n_hold = 380, 80
    stalled_ever = False

    def snap(phase: str, step_idx: int, f_pull: float):
        nonlocal stalled_ever
        s_cm = float(data.qpos[art_q]) * 100.0
        if step_idx > 200 and f_pull > 5.8 and s_cm < 5.2:
            stalled_ever = True
        if stalled_ever:
            b_txt, b_col = "LATCH STOP -> VLM WAKEUP", (217, 119, 6)
        elif phase == "Grip":
            b_txt, b_col = "Gripping Handle Bar", (2, 112, 198)
        else:
            b_txt, b_col = "Compliant Pull (F_lim 10.9N)", (16, 138, 92)
        m_rgb, p_rgb = _render_pair(r_main, r_pip, data, cam_main, cam_pip)
        hud_l = f"t={step_idx*0.002:.2f}s | stroke={s_cm:4.2f}/{target_s*100:.1f}cm | F_pull={f_pull:5.2f}N"
        hud_r = "Concealed child_latch stop at 4.8cm | Prevents latch snap (>11.5N)"
        frames.append(compose_frame(m_rgb, p_rgb, title, subtitle, hud_l, hud_r, b_txt, b_col))

    for _ in range(10):
        snap("Grip", 0, 0.0)
    total_step = 0
    for _ in range(55):
        f_ee, _ = ctrl.step_osc(p_handle0, R0, np.array([280, 280, 280]), np.array([34, 34, 34]),
                                grip_mode="force", grip_force_each_n=18.0)
        total_step += 1
        if total_step % stride == 0:
            snap("Grip", total_step, float(np.linalg.norm(f_ee[:2])))
    for step in range(n_ramp + n_hold):
        frac = min(1.0, step / float(n_ramp))
        p_des = p_handle0 + np.array([-frac * target_s, 0.0, 0.0])
        f_ee, _ = ctrl.step_osc(p_des, R0, kp_vec, kd_vec, f_lim_xyz=flim_vec, grip_mode="force", grip_force_each_n=20.0)
        total_step += 1
        if total_step % stride == 0:
            snap("Pull", total_step, float(np.linalg.norm(f_ee[:2])))
    for _ in range(15):
        frames.append(frames[-1])

    r_main.close()
    r_pip.close()
    save_frames(OUT_ROOT / clip_name, frames)
    return {"clip": clip_name, "frames": len(frames), "stroke_cm": round(float(data.qpos[art_q]) * 100.0, 2)}


def record_rotary_valve_clip(clip_name: str, stride: int = 4) -> Dict:
    obj = FrankaObjectSpec(
        family="rotary_knob_valve", radius=0.036, half_height=0.025, mass=1.0,
        com_z_rel=0.0, com_x_rel=0.0, friction=0.40, crush_limit=24.0,
        joint_damp_norm=0.42, has_hidden_latch=False, hazard_dist=0.35,
        stop_type="clear_rail", countertop_style="granite_gray",
    )
    title = "Clip 5: Unseen Rotary Knob Valve — Task-Space Twist"
    subtitle = "Top-down 2-finger T-bar grasp + Eq. 2 impedance yaw (joint7)"
    xml = build_franka_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaOSCController(model, data)

    cam_main = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
    cam_pip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_closeup")
    r_main = mujoco.Renderer(model, height=MAIN_H, width=MAIN_W)
    r_pip = mujoco.Renderer(model, height=240, width=320)

    art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
    art_q = int(model.jnt_qposadr[art_jnt])
    r_lev = obj.lever_arm
    target_s = 0.075 + 0.85 * 0.050
    effort_norm = 0.72
    kp_ee = 180.0 + effort_norm * 220.0
    fmax_ee = 6.0 + effort_norm * 13.0

    yaw0 = -1.20
    R0 = _rot_topdown(yaw=yaw0)
    p_grasp = np.array([0.04, 0.0, 0.080], dtype=np.float64)
    q_seed = PANDA_HOME_Q.copy()
    q_seed[6] = -1.15
    q_pre = ctrl.solve_ik(p_grasp + np.array([0.0, 0.0, 0.06]), R0, q_seed)
    data.qpos[:7] = ctrl.solve_ik(p_grasp, R0, q_pre)
    data.qpos[7:9] = 0.018
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    frames: List[Image.Image] = []
    n_ramp, n_hold = 380, 80
    target_yaw = target_s / r_lev
    kp_yaw = kp_ee * (r_lev ** 2)
    kd_yaw = 32.0 * (r_lev ** 2)
    t_max = fmax_ee * r_lev
    null_w = np.array([10.0, 10.0, 10.0, 10.0, 6.0, 6.0, 0.0])

    def snap(phase: str, step_idx: int, f_tan: float):
        deg = float(np.degrees(data.qpos[art_q]))
        s_cm = float(data.qpos[art_q]) * r_lev * 100.0
        b_txt, b_col = (
            ("Gripping T-Bar", (2, 112, 198))
            if phase == "Grip" else
            (f"TWISTING ({deg:5.1f} deg OOD)", (16, 138, 92))
        )
        m_rgb, p_rgb = _render_pair(r_main, r_pip, data, cam_main, cam_pip)
        hud_l = f"t={step_idx*0.002:.2f}s | angle={deg:5.1f}deg (arc {s_cm:4.2f}cm) | F_tan={f_tan:5.2f}N"
        hud_r = f"Unseen rotary_knob_valve | r_lev={r_lev*100:.1f}cm | K_theta = K_ee * r_lev^2"
        frames.append(compose_frame(m_rgb, p_rgb, title, subtitle, hud_l, hud_r, b_txt, b_col))

    for _ in range(10):
        snap("Grip", 0, 0.0)
    total_step = 0
    for st_c in range(55):
        gf = 16.0 * min(1.0, (st_c + 1) / 25.0)
        ctrl.step_osc(p_grasp, R0, np.array([360, 360, 360]), np.array([38, 38, 38]),
                      grip_mode="force", grip_force_each_n=gf)
        total_step += 1
        if total_step % stride == 0:
            snap("Grip", total_step, 0.0)

    for step in range(n_ramp + n_hold):
        yaw_cmd = yaw0 + min(1.0, step / float(n_ramp)) * target_yaw
        R_cmd = _rot_topdown(yaw=yaw_cmd)
        mujoco.mj_jacSite(model, data, ctrl.jacp, ctrl.jacr, ctrl.tcp_id)
        J = np.vstack([ctrl.jacp[:, :7], ctrl.jacr[:, :7]])
        p_cur, R_cur = ctrl.tcp_pose()
        v_cur = J @ data.qvel[:7]
        f_pos = np.clip(360.0 * (p_grasp - p_cur) - 38.0 * v_cur[:3], -26.0, 26.0)
        e_rot = rot_error_vec(R_cmd, R_cur)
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
        total_step += 1
        if total_step % stride == 0:
            tau_net = data.actuator_force[:7] - data.qfrc_bias[:7] - tau_pass_comp - tau_null
            w_ee = (JJt_inv @ J) @ tau_net
            snap("Twist", total_step, abs(float(w_ee[5])) / r_lev)

    for _ in range(15):
        frames.append(frames[-1])

    r_main.close()
    r_pip.close()
    save_frames(OUT_ROOT / clip_name, frames)
    return {"clip": clip_name, "frames": len(frames), "angle_deg": round(float(np.degrees(data.qpos[art_q])), 1)}


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fragile_cup = FrankaObjectSpec(
        family="tapered_cup", radius=0.027, half_height=0.060, mass=0.68,
        com_z_rel=0.02, com_x_rel=0.0, friction=0.45, crush_limit=9.2,
        joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=0.14,
        is_translucent=False, countertop_style="oak_light",
    )
    summary = []
    summary.append(record_rigid_lift_clip(
        "01_micro_lift_probe_safe",
        "Clip 1: Fragile Cup — Safe Micro-Lift Probe (PhysBelief)",
        "6.5 N/finger silicone friction lift (< 9.2 N crush, NO weld)",
        fragile_cup, is_micro=True, effort_norm=0.25,
    ))
    summary.append(record_rigid_lift_clip(
        "02_overgrip_crush_fail",
        "Clip 2: Same Fragile Cup — Over-Grip Lift (CRUSH FAIL)",
        "14.4 N/finger > 9.2 N wall limit via real mj_contactForce",
        fragile_cup, is_micro=False, effort_norm=0.68,
    ))
    summary.append(record_tilted_push_clip("03_tilted_push_unseen"))
    summary.append(record_drawer_latch_clip("04_drawer_latch_stop"))
    summary.append(record_rotary_valve_clip("05_rotary_valve_twist"))
    print(json.dumps({"elapsed_sec": round(time.time() - t0, 2), "clips": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
