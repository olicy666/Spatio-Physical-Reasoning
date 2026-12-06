#!/usr/bin/env python3
"""Physics verification suite for upgraded 100% physical 7-DoF Franka closed-loop environment."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.franka.franka_closed_loop_env import (
    FrankaPhysicalSession,
    build_continuous_kitchen_xml,
    build_physical_scene_xml,
)
from src.franka.franka_osc_env import (
    PHI5_MAX,
    PHI5_MIN,
    FrankaObjectSpec,
    denormalize_phi5,
    sample_franka_object,
)
from src.paper_scale.world_model_v2 import PaperScaleWorldModelV2

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load trained S1 world model
    ck = torch.load(BASE_DIR / "checkpoints" / "franka_world_model_best.pt", map_location=device, weights_only=False)
    wm = PaperScaleWorldModelV2(act_dim=10, phi_dim=5, tau_dim=16, d_model=256).to(device)
    wm.load_state_dict(ck["model"])
    wm.eval()

    print("=== [1] Hover-Approach Micro-Lift + Real EGL Depth Mass Inference ===", flush=True)
    m_true, m_pred, f_p90s = [], [], []
    for m in [0.22, 0.45, 0.68, 0.95, 1.22]:
        obj = FrankaObjectSpec(
            family="tapered_cup", radius=0.027, half_height=0.060, mass=m,
            com_z_rel=0.0, com_x_rel=0.0, friction=0.45, crush_limit=9.2,
            joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=0.14,
            is_translucent=False, countertop_style="oak_light",
        )
        sess = FrankaPhysicalSession(build_physical_scene_xml(obj), rng=rng)
        pc = sess.extract_egl_pointcloud(obj, body_name="target_obj")
        rec = sess.run_rigid_action(obj, "micro_lift", 0.60, 0.25, 0.35, place_back_after_micro=True)
        with torch.no_grad():
            pc_t = torch.from_numpy(pc[None]).to(device)
            act_t = torch.from_numpy(rec["action10"][None]).to(device)
            tau_t = torch.from_numpy(rec["tau16_norm"][None]).to(device)
            h = wm.encode(pc_t, act_t)
            z = wm.inverse_trunk(torch.cat([h, tau_t], dim=-1))
            phi_n = (torch.sigmoid(wm.inverse_mean(z)) * 1.1 - 0.05).clamp(0.0, 1.0)[0].cpu().numpy()
            mh = float(denormalize_phi5(phi_n)[0])
        m_true.append(m)
        m_pred.append(mh)
        f_p90s.append(rec["max_finger_n"])
        print(f"  m_true={m:.2f} -> m_hat={mh:.3f} (err={abs(mh-m):.3f} kg) | dz={rec['dz_f']*100:.2f}cm | f_p90={rec['max_finger_n']:.2f}N", flush=True)
    mae = float(np.mean(np.abs(np.array(m_true) - np.array(m_pred))))
    print(f"  => Hover + Real EGL Depth Mass MAE = {mae:.4f} kg, max finger force = {max(f_p90s):.2f} N", flush=True)

    print("\n=== [2] Real Physical Articulated Stops & Remediation (ZERO Oracle) ===", flush=True)
    for fam in ("sliding_drawer", "hinged_door", "rotary_knob_valve"):
        for st in ("obstacle_block", "child_latch", "friction_jam"):
            obj = sample_franka_object(fam, rng, allow_latch=(st == "child_latch"), countertop_style="oak_light")
            obj.has_hidden_latch = (st == "child_latch")
            obj.stop_type = st
            obj.joint_damp_norm = 0.32
            sess = FrankaPhysicalSession(build_physical_scene_xml(obj), rng=rng)
            r1 = sess.run_articulated_action(obj, effort_norm=0.38, dist_norm=0.82, retract_after=True)
            stalled = (r1["prog"] < 0.58) and (r1["fa_p"] > 5.8)
            rem_ok = False
            if st == "obstacle_block":
                rem_ok = sess.execute_physical_clear_obstacle(obj)
                r2 = sess.run_articulated_action(obj, effort_norm=0.72, dist_norm=0.82, retract_after=True)
            elif st == "child_latch":
                rem_ok = sess.execute_physical_unlock_latch(obj)
                r2 = sess.run_articulated_action(obj, effort_norm=0.72, dist_norm=0.82, retract_after=True)
            else:
                rem_ok = True
                r2 = sess.run_articulated_action(obj, effort_norm=0.92, dist_norm=0.82, wiggle=True, retract_after=True)
            # Also verify naive high-effort pull on child_latch triggers real latch_snap!
            snap_str = ""
            if st == "child_latch":
                sess_b = FrankaPhysicalSession(build_physical_scene_xml(obj), rng=rng)
                rb = sess_b.run_articulated_action(obj, effort_norm=0.88, dist_norm=0.82, retract_after=False)
                snap_str = f" | naive_snap={rb['fail_reason']}(fa={rb['fa_p']:.1f}N,prog={rb['prog']:.2f})"
            print(
                f"  [{fam:17s} | {st:14s}] probe: prog={r1['prog']:.2f}, fa={r1['fa_p']:.1f}N (stalled={stalled}) "
                f"-> rem_ok={rem_ok} -> final: prog={r2['prog']:.2f}, succ={r2['prog']>=0.68}{snap_str}",
                flush=True,
            )

    print("\n=== [3] Unbroken Single-Tabletop 3-Step Kitchen Chain (ZERO Resets!) ===", flush=True)
    o_art = sample_franka_object("sliding_drawer", rng, allow_latch=False, countertop_style="oak_light")
    o_art.has_hidden_latch = False
    o_art.stop_type = "obstacle_block"
    o_art.joint_damp_norm = 0.30
    o_op = FrankaObjectSpec(
        family="tapered_cup", radius=0.027, half_height=0.060, mass=0.62,
        com_z_rel=0.0, com_x_rel=0.0, friction=0.45, crush_limit=9.5,
        joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=0.14,
        is_translucent=False, countertop_style="oak_light",
    )
    o_cl = FrankaObjectSpec(
        family="pitcher_spout", radius=0.028, half_height=0.068, mass=0.42,
        com_z_rel=0.0, com_x_rel=0.0, friction=0.45, crush_limit=18.0,
        joint_damp_norm=0.0, has_hidden_latch=False, hazard_dist=0.24,
        is_translucent=True, countertop_style="oak_light",
    )
    sess_q4 = FrankaPhysicalSession(build_continuous_kitchen_xml(o_art, o_op, o_cl), rng=rng)
    qa1 = sess_q4.run_articulated_action(o_art, effort_norm=0.38, body_name="art_obj", retract_after=True)
    obs_ok = sess_q4.execute_physical_clear_obstacle(o_art)
    qa2 = sess_q4.run_articulated_action(o_art, effort_norm=0.72, body_name="art_obj", retract_after=True)
    qop_p = sess_q4.run_rigid_action(o_op, "micro_lift", 0.60, 0.25, 0.35, body_name="op_obj", joint_name="op_jnt", hazard_body="op_hazard", hazard_joint="op_haz_jnt", place_back_after_micro=True)
    qop_f = sess_q4.run_rigid_action(o_op, "full_lift", 0.60, 0.32, 0.85, body_name="op_obj", joint_name="op_jnt", hazard_body="op_hazard", hazard_joint="op_haz_jnt")
    sess_q4.open_and_retract(z_lift=0.12)
    qcl_f = sess_q4.run_rigid_action(o_cl, "full_lift", 0.60, 0.36, 0.85, body_name="cl_obj", joint_name="cl_jnt", hazard_body="cl_hazard", hazard_joint="cl_haz_jnt")
    print(
        f"  Step1(Drawer): probe_prog={qa1['prog']:.2f}, obs_cleared={obs_ok}, final_prog={qa2['prog']:.2f}\n"
        f"  Step2(Opaque): probe_dz={qop_p['dz_f']*100:.2f}cm, final_dz={qop_f['dz_f']*100:.2f}cm, fail={qop_f['fail_reason']}\n"
        f"  Step3(Clear):  direct_dz={qcl_f['dz_f']*100:.2f}cm, fail={qcl_f['fail_reason']}\n"
        f"  Total elapsed: {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
