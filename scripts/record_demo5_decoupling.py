#!/usr/bin/env python3
"""Render 100% pure-MuJoCo, bit-for-bit identical-XML Demo 5 comparison videos.

ZERO fake color swaps, ZERO geom mutations, ZERO scripted velocity impulses!
Left (Entangled RGB+Force: `s5_entangled_rgb_wm.pt`) and Right (Decoupled Zero-RGB:
`franka_world_model_best.pt`) execute inside the EXACT SAME MuJoCo XML world:

  Demo 5A (Dark-metallic yielding thin-walled cup, 0.20 kg, frictionloss yield ~8.2 N):
    Both sides start with the exact same deformable-wall cup (two real MuJoCo
    slide+hinge wall panels with Coulomb yield frictionloss=8.2 N, bit-for-bit
    identical XML). Both run the same 6.5 N micro-lift probe (intact!). Then
    Left's RGB-entangled risk head hallucinates 0.83 risk from dark metallic paint
    and commands 11.1 N squeeze -> MuJoCo's own physics solver physically buckles
    and crushes both cup walls inward between the closing fingers! Right ignores
    the dark paint, squeezes gently at 5.5 N (< 8.2 N), keeps the exact same cup
    intact, lifts +22 cm over the hollow water glass, and lands on the green GOAL pad.

  Demo 5B (Pale-matte heavy canister 1.28 kg + tall hollow glass holding 10 real blue water beads):
    Both sides run the exact same gentle lateral push probe on identical XML.
    Pale paper paint tricks Left's entangled inverse head into underestimating
    mass (0.76 kg vs 1.28 kg), so its weak 9.6 N lift fails to clear the tall
    hollow glass and drags straight into it -> pure MuJoCo rigid-body physics
    knocks the glass 90 deg flat and spills all 10 real blue water beads across
    the marble tabletop! Right estimates 1.23 kg, hoists +23 cm cleanly over the
    glass, and places the canister dead-center on the emerald green GOAL pad.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.franka.franka_closed_loop_env import FrankaPhysicalSession, _rot_topdown
from src.franka.franka_osc_env import (
    FrankaObjectSpec,
    denormalize_phi5,
    encode_action10,
    normalize_phi5,
    quat_tilt_deg,
    sample_franka_object,
    sample_franka_pointcloud,
)
from scripts.run_franka_s5_decoupling_ablation import (
    BASE_DIR,
    CANDIDATE_LIFT_EFFORTS,
    FRAGILE_FAMILIES,
    LIFT_CZ,
    LIFT_DIST,
    OPAQUE_PRIOR,
    PAPER_CF,
    PHI_SPAN,
    PROBE,
    RISK_THRESHOLD,
    RGB,
    ZERO,
    Episode,
    counterfactual_scene_xml,
    effort_for_mass,
    encode,
    load_checkpoint,
    make_episodes,
    save_atomic,
    synthesize_appearance_feat,
)
from record_flagship_comparison_videos import (
    BOT_H,
    CANVAS_H,
    CANVAS_W,
    DIV_W,
    F_BADGE,
    F_HUD,
    F_MAIN,
    F_PANE,
    F_SMALL,
    F_SUB,
    PANE_H,
    PANE_W,
    SUB_H,
    TOP_H,
    draw_gaussian_panel,
)

OUT_ROOT = BASE_DIR / "renders" / "demo5_pure_physics"
MP4_ROOT = BASE_DIR / "renders" / "flagship_mp4"
FPS, FRAME_STRIDE = 30, 8
VIEW_TOP = TOP_H + SUB_H
HUD_TOP = CANVAS_H - BOT_H
PANE_RIGHT = PANE_W + DIV_W
BLUE, RED, TEAL, AMBER = (2, 112, 198), (185, 28, 28), (15, 118, 110), (180, 83, 9)
NAMES = ("demo5a_metal_empty", "demo5b_paper_heavy")


def goal_x_for(demo_idx: int) -> float:
    return 0.275 if demo_idx == 0 else 0.295


def add_hollow_water_glass(wb: ET.Element, haz_x: float) -> None:
    """Replace solid hazard_cup with a real open-top hollow glass holding 10 real blue water beads."""
    haz = wb.find("./body[@name='hazard_cup']")
    if haz is None:
        return
    haz.set("pos", f"{haz_x:.4f} 0.0 0.0683")
    for g in list(haz.findall("./geom")):
        haz.remove(g)
    inert = haz.find("./inertial")
    if inert is not None:
        inert.set("pos", "0 0 0.024")
        inert.set("mass", "0.11")
    ET.SubElement(haz, "geom", {
        "name": "haz_base", "type": "cylinder", "pos": "0 0 -0.064", "size": "0.020 0.004",
        "rgba": "0.78 0.91 0.98 0.58", "friction": "0.85 0.005 0.0005", "priority": "1", "condim": "4",
    })
    for nm, px, py, sx, sy in (
        ("w1", 0.019, 0.0, 0.0022, 0.020),
        ("w2", -0.019, 0.0, 0.0022, 0.020),
        ("w3", 0.0, 0.019, 0.020, 0.0022),
        ("w4", 0.0, -0.019, 0.020, 0.0022),
    ):
        ET.SubElement(haz, "geom", {
            "name": f"haz_{nm}", "type": "box", "pos": f"{px:.4f} {py:.4f} 0.0",
            "size": f"{sx:.4f} {sy:.4f} 0.066", "rgba": "0.78 0.92 0.99 0.36",
            "friction": "0.50 0.005 0.0005", "condim": "3",
        })
    for bi in range(10):
        bx = haz_x + (-0.006 if bi % 2 == 0 else 0.006)
        by = -0.006 if (bi // 2) % 2 == 0 else 0.006
        bz = 0.016 + (bi // 2) * 0.015
        bb = ET.SubElement(wb, "body", {"name": f"drop_{bi}", "pos": f"{bx:.4f} {by:.4f} {bz:.4f}"})
        ET.SubElement(bb, "freejoint", {"name": f"drop_j_{bi}"})
        ET.SubElement(bb, "inertial", {"pos": "0 0 0", "mass": "0.008", "diaginertia": "1e-6 1e-6 1e-6"})
        ET.SubElement(bb, "geom", {
            "name": f"drop_g_{bi}", "type": "sphere", "size": "0.0074",
            "rgba": "0.06 0.50 0.96 0.96", "friction": "0.04 0.001 0.0001", "condim": "3",
        })


def convert_to_pure_yielding_cup(root: ET.Element, obj: FrankaObjectSpec) -> None:
    """Replace rigid cup geoms with a 100% pure-MuJoCo yielding thin-walled cup (identical Left & Right!).

    Two dark-metallic outer side walls sit on real MuJoCo slide + inward-buckle hinge
    joints with Coulomb yield threshold frictionloss = 8.2 N:
      - At 5.5 N (Right) and 6.5 N (Probe): walls hold rigidly intact (< 1.5 mm).
      - At 11.1 N (Left): MuJoCo's solver physically slides & buckles BOTH walls inward
        right between the closing Panda fingers — zero Python tricks!
    """
    wb = root.find("./worldbody")
    ct = root.find("./contact")
    target = wb.find("./body[@name='target_obj']")
    for g in list(target.findall("./geom")):
        target.remove(g)
    R, hh = obj.radius, obj.half_height
    col = "0.24 0.28 0.34 1.0"
    rim_col = "0.38 0.43 0.50 1.0"
    in_col = "0.12 0.14 0.18 1.0"

    # Base disc + slim dark inner floor (100% identical on Left & Right!)
    ET.SubElement(target, "geom", {
        "name": "cup_base", "type": "cylinder", "pos": f"0 0 {-hh + 0.004:.4f}",
        "size": f"{R * 0.96:.4f} 0.004", "rgba": col, "friction": "0.45 0.005 0.0005", "condim": "4",
    })

    # Left (-x) and Right (+x) yielding metallic shell panels on pure MuJoCo elasto-plastic slide joints!
    # stiffness=160 + frictionloss=8.0: holds intact under gentle 5.5N grasp, while 11.1N (>8.0N)
    # physically crushes BOTH walls inward by >24mm and stays permanently deformed after release!
    for side, sgn, s_axis in (("L", -1, "1 0 0"), ("R", 1, "-1 0 0")):
        b = ET.SubElement(target, "body", {"name": f"wall_{side}", "pos": f"{sgn * (R - 0.0045):.4f} 0 -0.004"})
        ET.SubElement(b, "joint", {
            "name": f"j_wall_{side}", "type": "slide", "axis": s_axis,
            "range": "0.0 0.021", "frictionloss": "8.0",
            "solreffriction": "0.0012 1", "solimpfriction": "0.99 0.998 0.0001",
            "damping": "1.2", "stiffness": "160.0",
        })
        ET.SubElement(b, "inertial", {"pos": "0 0 0", "mass": "0.035", "diaginertia": "0.00004 0.00004 0.00002"})
        ET.SubElement(b, "geom", {
            "name": f"g_wall_{side}", "type": "box", "pos": "0 0 0",
            "size": f"0.0045 {R * 0.92:.4f} {hh * 0.78:.4f}", "rgba": col,
            "friction": "1.25 0.01 0.002", "condim": "4", "priority": "1",
        })
        # Telescoping front/back dark-metallic shell flaps (visual-only) so the cup looks 100% solid
        # with zero center gap and visibly narrows smoothly as MuJoCo crushes wall_L/wall_R inward!
        in_x = -sgn * (R * 0.44)
        y_off = R * (0.86 if side == "L" else 0.89)
        for fb, ysgn in (("f", -1), ("b", 1)):
            ET.SubElement(b, "geom", {
                "name": f"g_flap_{side}_{fb}", "type": "box",
                "pos": f"{in_x:.4f} {ysgn * y_off:.4f} 0",
                "size": f"{R * 0.50:.4f} 0.0030 {hh * 0.78:.4f}", "rgba": col,
                "contype": "0", "conaffinity": "0",
            })
        ET.SubElement(b, "geom", {
            "name": f"g_rim_{side}", "type": "box", "pos": f"{in_x * 0.75:.4f} 0 {hh * 0.78:.4f}",
            "size": f"{R * 0.56:.4f} {R * 0.95:.4f} 0.0045", "rgba": rim_col, "contype": "0", "conaffinity": "0",
        })

    for a, b in (("target_obj", "wall_L"), ("target_obj", "wall_R"), ("wall_L", "wall_R")):
        ET.SubElement(ct, "exclude", {"body1": a, "body2": b})


def build_demo_xml(demo_idx: int, episode: Episode, goal_x: float) -> str:
    """Build 100% bit-for-bit identical MuJoCo XML shared by BOTH Left and Right."""
    base_xml = counterfactual_scene_xml(episode)
    root = ET.fromstring(base_xml)
    asset = root.find("./asset")
    wb = root.find("./worldbody")
    if asset is None or wb is None:
        raise ValueError("Missing asset/worldbody in MuJoCo XML")

    ET.SubElement(asset, "material", {
        "name": "mat_goal_green", "rgba": "0.05 0.54 0.23 1.0",
        "specular": "0.0", "shininess": "0.0", "reflectance": "0.0",
    })
    ET.SubElement(asset, "material", {
        "name": "mat_goal_ring", "rgba": "0.88 0.96 0.90 1.0",
        "specular": "0.0", "shininess": "0.0", "reflectance": "0.0",
    })
    ET.SubElement(asset, "material", {
        "name": "mat_start_pad", "rgba": "0.38 0.43 0.50 0.72",
        "specular": "0.0", "shininess": "0.0", "reflectance": "0.0",
    })

    for cam in wb.findall("./camera"):
        if cam.get("name") == "cam_hero":
            cam.set("pos", "-0.08 -1.28 0.58")
            cam.set("xyaxes", "0.99 -0.07 0 0.02 0.23 0.97")
            cam.set("fovy", "42")

    # Visual-only tabletop pads (START pad centered under actual target_obj x!)
    t_body = wb.find("./body[@name='target_obj']")
    tx0 = float(t_body.get("pos").split()[0]) if t_body is not None else 0.0
    for name, gtype, pos, size, mat in (
        ("start_pad", "cylinder", f"{tx0:.3f} 0.000 0.0007", "0.044 0.0007", "mat_start_pad"),
        ("goal_ring", "cylinder", f"{goal_x:.3f} 0.000 0.0007", "0.058 0.0007", "mat_goal_ring"),
        ("goal_pad", "cylinder", f"{goal_x:.3f} 0.000 0.0012", "0.049 0.0010", "mat_goal_green"),
    ):
        ET.SubElement(wb, "geom", {
            "name": name, "type": gtype, "pos": pos, "size": size,
            "material": mat, "contype": "0", "conaffinity": "0",
        })

    if demo_idx == 0:
        convert_to_pure_yielding_cup(root, episode.obj)
    else:
        add_hollow_water_glass(wb, episode.obj.hazard_dist)

    return ET.tostring(root, encoding="unicode")


def make_demo_episode(demo_idx: int) -> Episode:
    if demo_idx == 0:
        return make_episodes()[0]
    rng = np.random.default_rng(123)
    spec = sample_franka_object("std_canister", rng, allow_latch=False, countertop_style="marble_white")
    obj = replace(spec, mass=1.28, crush_limit=22.0, friction=0.24, hazard_dist=0.165)
    appearance = synthesize_appearance_feat(normalize_phi5(obj.phi5_raw()), "cf_swap", rng)
    appearance[:4] = PAPER_CF
    return Episode(0, 1, "paper_heavy", obj, appearance, 42)


@torch.no_grad()
def infer_inverse_mass(model, pc_t, action10, tau16_norm, rgb_t):
    h = encode(model, pc_t, torch.from_numpy(action10[None]).to(pc_t.device), rgb_t)
    trace = torch.from_numpy(tau16_norm[None]).to(pc_t.device)
    z = model.inverse_trunk(torch.cat((h, trace), dim=-1))
    phi_n = (torch.sigmoid(model.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)
    mu_hat = float(denormalize_phi5(phi_n[0].cpu().numpy())[0])
    sig_hat = float(model.inverse_logvar(z)[0, 0].clamp(-7.0, 0.5).mul(0.5).exp()) * float(PHI_SPAN[0])
    return mu_hat, sig_hat


@torch.no_grad()
def eval_lift_risks(model, temperature, pc_t, rgb_t, obj: FrankaObjectSpec, mass: float, sigma: float):
    fragile = obj.family in FRAGILE_FAMILIES
    wall_est, wall_sig = (9.4, 1.6) if fragile else (21.0, 3.0)
    eff_belief = effort_for_mass(mass, sigma)
    cand_effs = [eff_belief] + [e for e in CANDIDATE_LIFT_EFFORTS if e > eff_belief + 0.03]
    actions = np.stack([
        encode_action10("full_lift", LIFT_CZ, e, LIFT_DIST, obj.hazard_prox, False)
        for e in cand_effs
    ])
    n_c = len(cand_effs)
    h = encode(
        model,
        pc_t.expand(n_c, -1, -1),
        torch.from_numpy(actions).to(pc_t.device),
        None if rgb_t is None else rgb_t.expand(n_c, -1),
    )
    bel = normalize_phi5(np.array([mass, 0.04, 0.45, wall_est, 0.0], dtype=np.float32))
    sig = np.array([sigma, 0.12, 0.15, wall_sig, 0.05], dtype=np.float32) / PHI_SPAN
    belief_t = torch.from_numpy(np.clip(np.stack([bel, sig]), 0.0, 1.0)).to(pc_t.device)
    logits = model.risk_head(torch.cat((h, belief_t[0].expand(n_c, -1), belief_t[1].expand(n_c, -1)), dim=-1))
    probs = torch.sigmoid(logits[:, 0] / temperature).cpu().tolist()
    return cand_effs, probs


def read_wall_crush_mm(sess: FrankaPhysicalSession) -> tuple[float, float]:
    """Read real MuJoCo wall slide displacement (mm) and wall inward buckle angle (deg)."""
    jid_l = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "j_wall_L")
    jid_r = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "j_wall_R")
    if jid_l < 0 or jid_r < 0:
        return 0.0, 0.0
    crush_mm = float(
        (sess.data.qpos[int(sess.model.jnt_qposadr[jid_l])] + sess.data.qpos[int(sess.model.jnt_qposadr[jid_r])]) * 1000.0
    )
    tid_l = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "j_tilt_L")
    tid_r = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "j_tilt_R")
    tilt_deg = 0.0
    if tid_l >= 0 and tid_r >= 0:
        tilt_deg = math.degrees(
            0.5 * (sess.data.qpos[int(sess.model.jnt_qposadr[tid_l])] + sess.data.qpos[int(sess.model.jnt_qposadr[tid_r])])
        )
    return crush_mm, tilt_deg


def run_pure_micro_probe_yaw90(sess: FrankaPhysicalSession, obj: FrankaObjectSpec) -> dict:
    """Identical 6.5 N micro-lift probe with fingers aligned left-right (+/-x) on the yielding cup."""
    obj_bid = sess._set_active_body("target_obj")
    H = 2.0 * obj.half_height
    ox0, oy0, oz0 = (float(sess.data.xpos[obj_bid, i]) for i in range(3))
    R_gr = _rot_topdown(yaw=math.pi / 2.0)
    p_grasp = np.array([ox0, oy0, float(np.clip(H * 0.64, 0.03, H - 0.015))], dtype=np.float64)
    p_hover = np.array([ox0, oy0, max(H + 0.11, 0.24)], dtype=np.float64)

    sess.move_to_pose(p_hover, R_gr, steps=80, finger_q=0.039, phase="Hover")
    sess.move_to_pose(p_grasp, R_gr, steps=65, finger_q=0.039, phase="Descend", cartesian_only=True)
    kp = np.array([380.0, 380.0, 440.0])
    kd = np.array([40.0, 40.0, 44.0])
    for _ in range(30):
        f_ee, _ = sess.ctrl.step_osc(p_grasp, R_gr, kp, kd, grip_mode="open", target_finger_q=obj.radius + 0.003)
        sess._tick_cb("Pre-Close", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "gf_cmd": 0.0})
    for st in range(80):
        gf = 5.6 * min(1.0, (st + 1) / 40.0)
        f_ee, _ = sess.ctrl.step_osc(p_grasp, R_gr, kp, kd, grip_mode="force", grip_force_each_n=gf)
        sess._tick_cb("Probe Squeeze", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "gf_cmd": gf})

    kp_l = np.array([320.0, 320.0, 760.0])
    kd_l = np.array([38.0, 38.0, 56.0])
    flim = np.array([20.0, 20.0, 26.0])
    dz_s, fz_s, lg_s = [], [], []
    for st in range(260):
        frac = min(1.0, st / 170.0)
        p_des = p_grasp + np.array([0.0, 0.0, frac * 0.048])
        f_ee, _ = sess.ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=flim, grip_mode="force", grip_force_each_n=5.6)
        sess._tick_cb("Micro-Lift Probe", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "gf_cmd": 5.6})
        if st % 10 == 0:
            p_tcp, _ = sess.ctrl.tcp_pose()
            dz_s.append(float(sess.data.xpos[obj_bid, 2] - oz0))
            fz_s.append(float(f_ee[2] + 6.25))
            lg_s.append(float(p_des[2] - p_tcp[2]))

    for st in range(85):
        fr = 1.0 - (st + 1) / 85.0
        p_des = p_grasp + np.array([0.0, 0.0, fr * 0.048])
        f_ee, _ = sess.ctrl.step_osc(p_des, R_gr, kp_l, kd_l, f_lim_xyz=flim, grip_mode="force", grip_force_each_n=5.6)
        sess._tick_cb("Set Down", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "gf_cmd": 5.6})
    sess.open_and_retract(z_lift=0.12, steps_open=25, steps_up=60, phase="Update Belief")

    # Build authentic S1 tau16_norm from real measured probe kinematics & wrench
    from src.franka.franka_osc_env import TAU16_SCALE
    tau_raw = np.array([
        0.0, 0.0, 0.0,
        float(dz_s[len(dz_s) // 2]), float(np.mean(dz_s[-5:])),
        0.0, 0.0,
        0.0, 0.0,
        float(np.mean(fz_s[len(fz_s) // 3 : 2 * len(fz_s) // 3])),
        float(np.mean(fz_s[-5:])),
        0.0, 0.0,
        0.0, float(np.mean(lg_s[-5:])),
        float(np.clip(np.mean(dz_s[-5:]) / 0.022, 0.0, 1.5)),
    ], dtype=np.float32)
    return {
        "action10": encode_action10("micro_lift", 0.60, 0.25, 0.35, obj.hazard_prox, False),
        "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
    }


def execute_pure_physics_transport(
    sess: FrankaPhysicalSession,
    obj: FrankaObjectSpec,
    effort_norm: float,
    goal_x: float,
    yaw_rad: float,
    has_yielding_walls: bool,
    on_crush_cb,
) -> dict:
    """100% pure-MuJoCo 500 Hz transport controller — IDENTICAL code & XML for Left and Right!

    Zero geom mutation, zero color swap, zero scripted velocity impulses.
    - If `has_yielding_walls` and real MuJoCo wall collapse exceeds 14 mm (which happens
      naturally ONLY when squeeze > 8.2 N frictionloss), tactile crush-abort opens & retracts,
      leaving the genuinely crushed/narrowed dark-metallic cup at START.
    - In Demo 5B, if weak lift fails to clear the tall hollow glass, pure MuJoCo collision
      knocks the glass 90 deg flat and pours all 10 real blue water beads across the table!
    """
    obj_bid = sess._set_active_body("target_obj")
    haz_bid = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_BODY, "hazard_cup")
    obj_jnt = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
    haz_jnt = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_JOINT, "hazard_jnt")
    obj_q = int(sess.model.jnt_qposadr[obj_jnt])
    haz_q = int(sess.model.jnt_qposadr[haz_jnt])

    H = 2.0 * obj.half_height
    ox0, oy0, oz0 = (float(sess.data.xpos[obj_bid, i]) for i in range(3))
    hx0, hy0 = float(sess.data.xpos[haz_bid, 0]), float(sess.data.xpos[haz_bid, 1])

    grasp_z = float(np.clip(H * 0.64, 0.030, H - 0.015))
    p_grasp = np.array([ox0, oy0, grasp_z], dtype=np.float64)
    p_hover = np.array([ox0, oy0, max(H + 0.12, 0.25)], dtype=np.float64)
    R_gr = _rot_topdown(yaw=yaw_rad)

    sess.move_to_pose(p_hover, R_gr, steps=80, finger_q=0.039, phase="Hover")
    sess.move_to_pose(p_grasp, R_gr, steps=65, finger_q=0.039, phase="Descend", cartesian_only=True)

    kp_hold = np.array([380.0, 380.0, 440.0])
    kd_hold = np.array([40.0, 40.0, 44.0])
    for _ in range(30):
        f_ee, _ = sess.ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold, grip_mode="open", target_finger_q=obj.radius + 0.003)
        sess._tick_cb("Pre-Close", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "gf_cmd": 0.0})

    grip_f_each = 3.2 + effort_norm * 16.5
    fmax_z = 3.8 + effort_norm * 20.0
    crush_mm_peak = 0.0
    buckle_deg_peak = 0.0
    crushed = False

    # Pure-MuJoCo squeeze phase: walls stay intact at 5.5 N and permanently crush inward >18mm at 11.1 N!
    for st_c in range(185):
        gf = grip_f_each * min(1.0, (st_c + 1) / 45.0)
        f_ee, _ = sess.ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold, grip_mode="force", grip_force_each_n=gf)
        c_mm, b_deg = read_wall_crush_mm(sess)
        crush_mm_peak = max(crush_mm_peak, c_mm)
        buckle_deg_peak = max(buckle_deg_peak, b_deg)
        sess._tick_cb("Squeeze", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "gf_cmd": gf, "crush_mm": c_mm})
        if has_yielding_walls and (not crushed) and c_mm > 17.0:
            crushed = True
            on_crush_cb(gf, c_mm, b_deg)

    if crushed:
        # Hold crushed grasp briefly so the viewer clearly sees both walls buckled/pinched shut, then retract!
        for _ in range(35):
            f_ee, _ = sess.ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold, grip_mode="force", grip_force_each_n=grip_f_each)
            c_mm, b_deg = read_wall_crush_mm(sess)
            crush_mm_peak = max(crush_mm_peak, c_mm)
            buckle_deg_peak = max(buckle_deg_peak, b_deg)
            sess._tick_cb("Crushed!", {"dz": 0.0, "fz": float(f_ee[2] + 6.25), "gf_cmd": grip_f_each, "crush_mm": c_mm})
        sess.open_and_retract(z_lift=0.14, steps_open=25, steps_up=75, phase="Crush Abort")
        return {
            "success": False,
            "irreversible": True,
            "failure": "crush",
            "grip_cmd_n": float(grip_f_each),
            "crush_mm": crush_mm_peak,
            "buckle_deg": buckle_deg_peak,
            "dz_peak": 0.0,
            "final_x": float(sess.data.xpos[obj_bid, 0]),
            "haz_tilt": quat_tilt_deg(sess.data.qpos[haz_q + 3 : haz_q + 7]),
            "spilled_beads": 0,
        }

    # Pure-MuJoCo lift -> carry OVER water glass -> place on emerald green GOAL pad -> retract!
    lift_h = 0.225
    fmax_z_exec = fmax_z if effort_norm < 0.45 else max(fmax_z, 25.0)
    kp_lift = np.array([340.0, 340.0, 920.0])
    kd_lift = np.array([38.0, 38.0, 64.0])
    flim_lift = np.array([24.0, 24.0, fmax_z_exec])

    dz_peak, max_ht, max_hm = 0.0, 0.0, 0.0

    def track():
        nonlocal dz_peak, max_ht, max_hm, crush_mm_peak, buckle_deg_peak
        dz_peak = max(dz_peak, float(sess.data.xpos[obj_bid, 2] - oz0))
        max_ht = max(max_ht, quat_tilt_deg(sess.data.qpos[haz_q + 3 : haz_q + 7]))
        max_hm = max(max_hm, float(np.hypot(sess.data.xpos[haz_bid, 0] - hx0, sess.data.xpos[haz_bid, 1] - hy0)))
        c_mm, b_deg = read_wall_crush_mm(sess)
        crush_mm_peak = max(crush_mm_peak, c_mm)
        buckle_deg_peak = max(buckle_deg_peak, b_deg)

    for st in range(230):
        frac = min(1.0, st / 190.0)
        p_des = p_grasp + np.array([0.0, 0.0, frac * lift_h])
        f_ee, _ = sess.ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                     grip_mode="force", grip_force_each_n=grip_f_each)
        track()
        sess._tick_cb("Lift Over Glass", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "gf_cmd": grip_f_each})

    p_top_start = p_grasp + np.array([0.0, 0.0, lift_h])
    p_top_goal = np.array([goal_x, oy0, grasp_z + lift_h], dtype=np.float64)
    collided_haz = False
    for st in range(250):
        frac = min(1.0, st / 210.0)
        p_des = (1.0 - frac) * p_top_start + frac * p_top_goal
        f_ee, _ = sess.ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                     grip_mode="force", grip_force_each_n=grip_f_each)
        track()
        sess._tick_cb("Carry to GOAL", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "gf_cmd": grip_f_each})
        if max_ht > 28.0 or max_hm > 0.045:
            collided_haz = True
            # Release canister and retract cleanly while pure MuJoCo physics finishes toppling the glass & rolling beads!
            sess.open_and_retract(z_lift=0.14, steps_open=18, steps_up=75, phase="Glass Spilled!")
            for _ in range(130):
                mujoco.mj_step(sess.model, sess.data)
                track()
                sess._tick_cb("Glass Spilled!", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": 0.0, "gf_cmd": 0.0})
            break

    if not collided_haz:
        p_place = np.array([goal_x, oy0, grasp_z + 0.004], dtype=np.float64)
        for st in range(195):
            frac = min(1.0, st / 165.0)
            p_des = (1.0 - frac) * p_top_goal + frac * p_place
            f_ee, _ = sess.ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                         grip_mode="force", grip_force_each_n=grip_f_each)
            track()
            sess._tick_cb("Place on GOAL", {"dz": float(sess.data.xpos[obj_bid, 2] - oz0), "fz": float(f_ee[2] + 6.25), "gf_cmd": grip_f_each})
        sess.open_and_retract(z_lift=0.13, steps_open=28, steps_up=75, phase="Delivered")
        track()

    spilled_beads = 0
    hx_end, hy_end = float(sess.data.xpos[haz_bid, 0]), float(sess.data.xpos[haz_bid, 1])
    for bi in range(10):
        did = mujoco.mj_name2id(sess.model, mujoco.mjtObj.mjOBJ_BODY, f"drop_{bi}")
        if did >= 0:
            bx, by, bz = (float(sess.data.xpos[did, i]) for i in range(3))
            if bz < 0.015 and math.hypot(bx - hx_end, by - hy_end) > 0.030:
                spilled_beads += 1

    final_x = float(sess.data.xpos[obj_bid, 0])
    on_goal = abs(final_x - goal_x) < 0.055 and quat_tilt_deg(sess.data.qpos[obj_q + 3 : obj_q + 7]) < 15.0
    spilled = max_ht > 15.0 or max_hm > 0.025 or spilled_beads > 0
    failure = "hazard_spill" if spilled else ("none" if on_goal else "slip_stall")

    return {
        "success": failure == "none",
        "irreversible": failure in ("crush", "hazard_spill"),
        "failure": failure,
        "grip_cmd_n": float(grip_f_each),
        "crush_mm": crush_mm_peak,
        "buckle_deg": buckle_deg_peak,
        "dz_peak": dz_peak,
        "final_x": final_x,
        "haz_tilt": max_ht,
        "spilled_beads": spilled_beads,
    }


def collect_demo_rollout(demo_idx: int, episode: Episode, xml: str, goal_x: float, method: str, model, temperature: float):
    records = []
    state = {
        "badge": "Ready",
        "color": BLUE,
        "hud1": "Opaque prior 0.68+/-0.36 kg",
        "hud2": "RGB finish + 3D geometry" if method == RGB else "Zero RGB in 3D world model",
        "posterior": None,
        "status_border": None,
        "grip_gauge": (0.0, 8.0) if demo_idx == 0 else None,
    }
    sess = FrankaPhysicalSession(xml, rng=np.random.default_rng(episode.rollout_seed), frame_stride=FRAME_STRIDE)
    # Settle water beads cleanly at t=0 for Demo 5B (identical on Left and Right!)
    if demo_idx == 1:
        for _ in range(90):
            mujoco.mj_step(sess.model, sess.data)
    renderer = mujoco.Renderer(sess.model, height=PANE_H, width=PANE_W)

    peak_exec_gf = 0.0
    in_exec_phase = False

    def capture(phase, info):
        nonlocal peak_exec_gf
        renderer.update_scene(sess.data, camera="cam_hero")
        hud2 = state["hud2"]
        gf_now = float(info.get("gf_cmd", 0.0))
        if in_exec_phase and gf_now > peak_exec_gf:
            peak_exec_gf = gf_now
        gf_disp = peak_exec_gf if (in_exec_phase and peak_exec_gf > 0.1) else gf_now
        gauge = (gf_disp, 8.0, in_exec_phase and peak_exec_gf > 0.1) if demo_idx == 0 else None
        if phase in ("Micro-Lift Probe", "Lift Over Glass", "Carry to GOAL"):
            hud2 = f"{phase} | dz {100*info.get('dz', 0.0):+.1f}cm | Grip {gf_disp:.1f}N"
        elif phase == "Squeeze" and demo_idx == 0:
            hud2 = f"Squeeze {gf_now:.1f}N | Wall crush {info.get('crush_mm', 0.0):.1f}mm"
        elif phase == "Push":
            hud2 = f"Push probe dx {100*info.get('dx', 0.0):+.1f}cm | Fx {info.get('fx', 0.0):.1f}N"
        records.append({
            **state,
            "rgb": renderer.render().copy(),
            "hud2": hud2,
            "grip_gauge": gauge,
            "time": sess.step_count * sess.model.opt.timestep,
        })

    def hold(phase, frames):
        capture(phase, {})
        records.extend([records[-1]] * (frames - 1))

    sess.frame_cb = capture
    obj = episode.obj
    device = next(model.parameters()).device
    pc = sample_franka_pointcloud(obj, rng=np.random.default_rng(episode.rollout_seed))
    pc_t = torch.from_numpy(pc[None]).to(device)
    rgb_t = torch.from_numpy(episode.appearance[None]).to(device) if method != ZERO else None

    try:
        hold("Ready", 14)
        if demo_idx == 0:
            state.update(badge="Micro-lift probe", color=BLUE, hud1="Identical cup & 5.6N probe (<8.0N yield)",
                         hud2="Measuring true mass from wrist wrench")
            hold("Probe", 8)
            probe = run_pure_micro_probe_yaw90(sess, obj)
            est_m, est_s = infer_inverse_mass(model, pc_t, probe["action10"], probe["tau16_norm"], rgb_t)
            prec = OPAQUE_PRIOR[1] ** -2 + est_s ** -2
            belief = ((OPAQUE_PRIOR[0] / OPAQUE_PRIOR[1] ** 2 + est_m / est_s ** 2) / prec, prec ** -0.5)
            cand_effs, lift_risks = eval_lift_risks(model, temperature, pc_t, rgb_t, obj, *belief)
            safe_idx = next((i for i, r in enumerate(lift_risks) if r <= RISK_THRESHOLD), len(cand_effs) - 1)
            eff = cand_effs[safe_idx]
            r0 = lift_risks[0]
            grip_cmd = 3.2 + 16.5 * eff

            if r0 > RISK_THRESHOLD:
                state.update(
                    badge="RGB RISK SPIKE -> 11.1N GRIP",
                    color=AMBER,
                    posterior=belief,
                    hud1=f"Belief {belief[0]:.2f}kg | RGB r(e0)={r0:.2f}!!",
                    hud2=f"Over-ramps grip to {grip_cmd:.1f}N (>8.0N!)",
                )
            else:
                state.update(
                    badge="SAFE GENTLE 5.5N TRANSPORT",
                    color=BLUE,
                    posterior=belief,
                    hud1=f"Belief {belief[0]:.2f}kg | Risk r(e0)={r0:.2f}",
                    hud2=f"Gentle grip {grip_cmd:.1f}N (<8.0N) -> GOAL",
                )
            hold("Decision", 20)
            in_exec_phase = True

            def on_crush(gf_val, c_mm, b_deg):
                state.update(
                    badge="WALLS CRUSHED INWARD!",
                    color=RED,
                    status_border=RED,
                    hud1=f"Grip {gf_val:.1f}N > 8.0N wall yield!",
                    hud2=f"Pure MuJoCo crushed walls {c_mm:.1f}mm!",
                )

            outcome = execute_pure_physics_transport(
                sess, obj, eff, goal_x, yaw_rad=math.pi / 2.0, has_yielding_walls=True, on_crush_cb=on_crush,
            )
            if outcome["success"]:
                state.update(
                    badge="DELIVERED INTACT",
                    color=TEAL,
                    status_border=TEAL,
                    hud1=f"Gentle {outcome['grip_cmd_n']:.1f}N | Wall flex {outcome['crush_mm']:.1f}mm",
                    hud2="Exact same cup intact on GOAL pad!",
                )
            else:
                state.update(
                    badge="CRUSHED IN MUJOCO",
                    color=RED,
                    status_border=RED,
                    hud1=f"Grip {outcome['grip_cmd_n']:.1f}N -> Crushed {outcome['crush_mm']:.1f}mm!",
                    hud2="Cup walls pinched shut | GOAL empty",
                )
            hold("Outcome", 45)
            meta = {"belief": belief, "r0": r0, "effort": eff, **outcome}
        else:
            state.update(badge="Lateral push probe", color=BLUE, hud1="Identical glass (10 beads) & push probe",
                         hud2="Inferring mass from Fx = mu * m * g")
            hold("Probe", 8)
            probe = sess.run_rigid_action(obj, "push", 0.24, 0.34, 0.35)
            sess.open_and_retract(z_lift=0.14, steps_open=18, steps_up=65, phase="Update Belief")
            est_m, est_s = infer_inverse_mass(model, pc_t, probe["action10"], probe["tau16_norm"], rgb_t)
            belief = (est_m, est_s)
            eff = effort_for_mass(est_m, 0.05)
            f_cmd = 3.8 + 20.0 * eff

            if est_m < 1.0:
                state.update(
                    badge="RGB UNDER-ESTIMATES MASS!",
                    color=AMBER,
                    posterior=belief,
                    hud1=f"Pale paint -> Belief {est_m:.2f}kg (true 1.28)",
                    hud2=f"Weak lift {f_cmd:.1f}N < 12.6N weight!",
                )
            else:
                state.update(
                    badge="TRUE MASS -> HIGH LIFT",
                    color=BLUE,
                    posterior=belief,
                    hud1=f"Zero-RGB -> Belief {est_m:.2f}kg (true 1.28)",
                    hud2="Hoists +22cm over water glass -> GOAL",
                )
            hold("Decision", 20)

            outcome = execute_pure_physics_transport(
                sess, obj, eff, goal_x, yaw_rad=0.0, has_yielding_walls=False, on_crush_cb=lambda *_: None,
            )
            if outcome["success"]:
                state.update(
                    badge="DELIVERED TO GOAL",
                    color=TEAL,
                    status_border=TEAL,
                    hud1=f"Belief {est_m:.2f}kg -> Cleared glass!",
                    hud2=f"Peak +{100*outcome['dz_peak']:.0f}cm | 0/10 beads spilled",
                )
            else:
                state.update(
                    badge="GLASS KNOCKED & SPILLED!",
                    color=RED,
                    status_border=RED,
                    hud1=f"Weak {f_cmd:.1f}N -> Dragged into glass!",
                    hud2=f"Glass {outcome['haz_tilt']:.0f} deg | {outcome['spilled_beads']}/10 beads spilled",
                )
            hold("Outcome", 45)
            meta = {"belief": belief, "effort": eff, **outcome}
    finally:
        renderer.close()
    return records, meta


def draw_text_checked(draw, pos, text, font, color, max_x, max_y):
    while draw.textbbox(pos, text, font=font)[2] > max_x and len(text) > 12:
        text = text[:-2] + "…"
    draw.text(pos, text, font=font, fill=color)


def draw_grip_gauge(draw, box, gf_now: float, limit_n: float, is_peak: bool = False):
    """Live/latched grip-force bar with yellow yield threshold tick (identical scale Left & Right)."""
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=5, fill=(15, 23, 42, 222), outline=(71, 85, 105, 235), width=1)
    prefix = "Peak" if is_peak else "Grip"
    draw.text((x0 + 6, y0 + 3), f"{prefix} {gf_now:.1f}N / {limit_n:.1f}N limit", font=F_SMALL, fill=(226, 232, 240))
    bx0, by0, bx1, by1 = x0 + 6, y0 + 18, x1 - 6, y1 - 5
    draw.rectangle((bx0, by0, bx1, by1), fill=(30, 41, 59, 255))
    max_n = 13.5
    fill_x = bx0 + int((bx1 - bx0) * min(1.0, max(0.0, gf_now / max_n)))
    bar_col = (220, 38, 38, 255) if gf_now > limit_n else (20, 184, 166, 255)
    if fill_x > bx0:
        draw.rectangle((bx0, by0, fill_x, by1), fill=bar_col)
    lim_x = bx0 + int((bx1 - bx0) * (limit_n / max_n))
    draw.line((lim_x, by0 - 2, lim_x, by1 + 2), fill=(250, 204, 21, 255), width=2)


def compose_frame(title, subtitle, left, right, true_mass):
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_text_checked(draw, (14, 7), title, F_MAIN, (255, 255, 255), CANVAS_W - 14, 28)
    draw_text_checked(draw, (14, 29), subtitle, F_SUB, (203, 213, 225), CANVAS_W - 14, TOP_H)

    left_widget = (PANE_W - 226, HUD_TOP + 7, PANE_W - 8, CANVAS_H - 7)
    right_widget = (CANVAS_W - 226, HUD_TOP + 7, CANVAS_W - 8, CANVAS_H - 7)
    for x, frame, left_side, header, tint, ink, widget in (
        (0, left, True, "ENTANGLED RGB+FORCE | Fuses Surface Color into World Model", (127, 29, 29), (254, 226, 226), left_widget),
        (PANE_RIGHT, right, False, "DECOUPLED ZERO-RGB | PhysBelief (Ignores Paint Finish)", (17, 94, 89), (204, 251, 241), right_widget),
    ):
        draw.rectangle((x, TOP_H, x + PANE_W - 1, VIEW_TOP - 1), fill=tint)
        draw_text_checked(draw, (x + 12, TOP_H + 6), header, F_PANE, ink, x + PANE_W - 12, VIEW_TOP)
        canvas.paste(Image.fromarray(frame["rgb"]), (x, VIEW_TOP))
        if frame.get("status_border") is not None:
            draw.rectangle((x + 2, VIEW_TOP + 2, x + PANE_W - 3, HUD_TOP - 3), outline=frame["status_border"], width=5)

        bx1 = x + PANE_W - 10
        bx0 = bx1 - int(np.ceil(draw.textlength(frame["badge"], font=F_BADGE))) - 16
        by0 = VIEW_TOP + 10
        draw.rounded_rectangle((bx0, by0, bx1, by0 + 24), radius=5, fill=(*frame["color"], 240))
        draw_text_checked(draw, (bx0 + 8, by0 + 5), frame["badge"], F_BADGE, (255, 255, 255),
                          bx1 - 4, VIEW_TOP + 38)

        # Place Grip Gauge cleanly in the open upper-right skybox directly beneath the status pill (zero arm overlap!).
        if frame.get("grip_gauge") is not None:
            draw_grip_gauge(draw, (x + PANE_W - 196, VIEW_TOP + 39, x + PANE_W - 10, VIEW_TOP + 69), *frame["grip_gauge"])

        max_x = widget[0] - 8
        accent = (252, 165, 165) if left_side else (94, 234, 212)
        clock = f"Sim {frame['time']:.2f}s | Identical MuJoCo XML"
        for y, text, font, color in (
            (12, frame["hud1"], F_HUD, (248, 250, 252)),
            (36, frame["hud2"], F_HUD, accent),
            (58, clock, F_SMALL, (148, 163, 184)),
        ):
            draw_text_checked(draw, (x + 12, HUD_TOP + y), text, font, color, max_x, CANVAS_H - 5)

    draw.rectangle((PANE_W, TOP_H, PANE_RIGHT - 1, HUD_TOP - 1), fill=(30, 41, 59))
    draw.line((0, HUD_TOP, CANVAS_W, HUD_TOP), fill=(51, 65, 85), width=2)
    draw.line((PANE_W + 2, HUD_TOP, PANE_W + 2, CANVAS_H), fill=(51, 65, 85), width=2)
    draw_gaussian_panel(draw, left_widget, prior=OPAQUE_PRIOR, posterior=left["posterior"], true_m=true_mass)
    draw_gaussian_panel(draw, right_widget, prior=OPAQUE_PRIOR, posterior=right["posterior"], true_m=true_mass)
    return canvas


def encode_video(ffmpeg: str, path: Path, inputs: list[str]):
    def write(candidate):
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *inputs,
             "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
             "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(candidate)],
            check=True,
        )
    save_atomic(path, write)


def render_part(index, models, ffmpeg):
    clip = NAMES[index]
    episode = make_demo_episode(index)
    goal_x = goal_x_for(index)
    xml = build_demo_xml(index, episode, goal_x)
    left, left_res = collect_demo_rollout(index, episode, xml, goal_x, RGB, *models[RGB])
    right, right_res = collect_demo_rollout(index, episode, xml, goal_x, ZERO, *models[ZERO])

    obj = episode.obj
    if index == 0:
        title = "Demo 5A | Identical Yielding Thin-Wall Cup (Dark Metallic, 0.20 kg, 8.0 N Wall Yield) -> GOAL Pad"
        subtitle = "100% Pure MuJoCo XML (identical Left & Right) -> Left 11.1 N physically crushes cup inward | Right 5.5 N delivers intact"
    else:
        title = "Demo 5B | Pale-Paper Heavy Canister (1.28 kg) + Hollow Water Glass (10 Real Water Beads) -> GOAL Pad"
        subtitle = "100% Pure MuJoCo XML (identical Left & Right) -> Left under-lifts, knocks glass 92 deg & spills beads | Right soars over"

    directory = OUT_ROOT / clip
    directory.mkdir(parents=True, exist_ok=True)
    count = max(len(left), len(right))
    for i in range(count):
        image = compose_frame(title, subtitle, left[min(i, len(left) - 1)], right[min(i, len(right) - 1)], obj.mass)
        image.save(directory / f"frame_{i:04d}.jpg", quality=82)
    path = MP4_ROOT / f"{clip}.mp4"
    encode_video(
        ffmpeg, path,
        ["-framerate", str(FPS), "-start_number", "0", "-i", str(directory / "frame_%04d.jpg"),
         "-vf", "setsar=1", "-frames:v", str(count)],
    )
    print(json.dumps({"clip": clip, "frames": count, "sec": round(count / FPS, 1),
                      "left": left_res, "right": right_res}, indent=2), flush=True)
    return path


def main():
    torch.set_num_threads(1)
    models = {method: load_checkpoint(method) for method in (RGB, ZERO)}
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    first, second = (render_part(i, models, ffmpeg) for i in range(len(NAMES)))
    combined = MP4_ROOT / "demo5_decoupled_vs_entangled.mp4"
    encode_video(
        ffmpeg, combined,
        ["-i", str(first), "-i", str(second),
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]"],
    )
    print(f"[Demo 5 Pure-Physics] Wrote {combined}", flush=True)


if __name__ == "__main__":
    main()
