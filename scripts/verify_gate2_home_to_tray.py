"""Codex Gate 2 Verification: Zero-Teleport Continuous Home-to-Tray Pick-and-Place + Wrist-Wrench Calibration.

Tests:
  1. Wrist-wrench accuracy: empty-space lift vs known masses {0.20, 0.55, 1.00, 1.30} kg
     (checks static offset, linear gravity slope, and ramp-vs-hold inertial contamination).
  2. 24 unseen cluttered textured YCB/GSO/LIBERO scenes evaluated under ONE continuous single-MjData
     Home -> [Optional 6.2N Probe -> Set-Down] -> Grasp -> High Lift -> 28 cm Transport -> Target Tray
     -> Release -> Retract -> 0.50 s Stability Check.
  3. Zero-shot transfer of frozen `bicontact_210k_dual384.pt` (Prior-Only, VoI, Always-Probe) vs
     fixed open-loop efforts (0.22, 0.58, 0.88), reporting decomposed stage failures & probe mass MAE.
  4. Saves 4-phase preview strip (`cam_hero` + `cam_rgb`) for Visual QA.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    PHI5_MAX,
    PHI5_MIN,
    FrankaOSCController,
    _rot_topdown,
    denormalize_phi5,
)
from src.openworld.clutter_franka_env import (
    OpenWorldCatalog,
    OpenWorldSceneSpec,
    compute_geometric_clearances,
    encode_action14,
    sample_openworld_scene,
)
from src.openworld.textured_pick_and_place import (
    TRAY_XY,
    VisualTextureCatalog,
    build_textured_openworld_xml,
    run_continuous_home_to_tray,
)
from scripts.run_openworld_clutter_closed_loop import (
    _build_rigid_candidates,
    _is_liftable,
    load_policy,
)


def check_wrist_wrench_calibration(
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path,
) -> Dict[str, Any]:
    """Verify steady-state wrist Z-force calibration: empty space vs known rigid loads."""
    rng = np.random.default_rng(77)
    ycb_pool = [r for r in catalog.pools["ood_ycb"] if r.get("graspable", True) and r["extents_xyz"][2] >= 0.06]
    rec = ycb_pool[0]

    # Empty-space lift (no target contact)
    sc_empty = sample_openworld_scene(catalog, "ood_ycb", rng=np.random.default_rng(11), n_clutter_range=(0, 0))
    sc_empty.target_rec = rec
    sc_empty.target_xy = (0.35, -0.35)  # far away so gripper lifts empty air
    sc_empty.extents_xyz = list(rec["extents_xyz"])
    sc_empty.grasp_local_xyz = list(rec["grasp_local_xyz"])
    sc_empty.grasp_width = float(rec["grasp_width"])
    xml_e = build_textured_openworld_xml(sc_empty, catalog, vis_catalog, panda_dir=panda_dir, include_tray=False)
    m_e = mujoco.MjModel.from_xml_string(xml_e)
    d_e = mujoco.MjData(m_e)
    c_e = FrankaOSCController(m_e, d_e)
    p0 = np.array([0.02, 0.0, 0.09], dtype=np.float64)
    R0 = _rot_topdown(0.0)
    d_e.qpos[:7] = c_e.solve_ik(p0, R0, PANDA_HOME_Q, iters=70)
    d_e.qpos[7:9] = 0.025
    d_e.qvel[:] = 0.0
    mujoco.mj_forward(m_e, d_e)
    kp_p = np.array([380.0, 380.0, 780.0])
    kd_p = np.array([48.0, 48.0, 88.0])
    fl_p = np.array([22.0, 22.0, 26.0])
    fz_ramp, fz_hold = [], []
    for st in range(160 + 95):
        frac = min(1.0, st / 160.0)
        f_ee, _ = c_e.step_osc(p0 + np.array([0.0, 0.0, frac * 0.046]), R0, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
        if st % 10 == 0:
            if st < 160:
                fz_ramp.append(float(f_ee[2]))
            else:
                fz_hold.append(float(f_ee[2]))
    empty_hold = float(np.mean(fz_hold[-5:]))
    empty_ramp = float(np.mean(fz_ramp[len(fz_ramp) // 3 : 2 * len(fz_ramp) // 3]))

    # Known loads
    rows = []
    for mass_kg in (0.20, 0.55, 1.00, 1.30):
        sc = sample_openworld_scene(
            catalog, "ood_ycb", rng=np.random.default_rng(12), n_clutter_range=(0, 0),
            override_phi={"mass": mass_kg, "crush_limit": 24.0, "friction": 0.60},
        )
        sc.target_rec = rec
        sc.extents_xyz = list(rec["extents_xyz"])
        sc.grasp_local_xyz = list(rec["grasp_local_xyz"])
        sc.grasp_width = float(rec["grasp_width"])
        sc.target_xy = (0.02, 0.0)
        sc.target_yaw = 0.0
        xml = build_textured_openworld_xml(sc, catalog, vis_catalog, panda_dir=panda_dir, include_tray=False)
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        ctrl = FrankaOSCController(m, d)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
        d.qpos[:7] = PANDA_HOME_Q
        d.qpos[7:9] = 0.039
        mujoco.mj_forward(m, d)
        H = float(sc.extents_xyz[2])
        p_gr = np.array([0.02, 0.0, np.clip(sc.grasp_local_xyz[2], max(0.020, H - 0.028), max(0.024, H - 0.012))])
        d.qpos[:7] = ctrl.solve_ik(p_gr, R0, PANDA_HOME_Q, iters=70)
        d.qpos[7:9] = 0.038
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        for st_c in range(65):
            ctrl.step_osc(p_gr, R0, np.array([380.0, 380.0, 520.0]), np.array([48.0, 48.0, 68.0]), grip_mode="force", grip_force_each_n=6.2 * min(1.0, (st_c + 1) / 35.0))
        fz_m_l, fz_h_l, dz_l = [], [], []
        oz0 = float(d.xpos[bid, 2])
        for st in range(160 + 95):
            frac = min(1.0, st / 160.0)
            f_ee, _ = ctrl.step_osc(p_gr + np.array([0.0, 0.0, frac * 0.046]), R0, kp_p, kd_p, f_lim_xyz=fl_p, grip_mode="force", grip_force_each_n=6.2)
            if st % 10 == 0:
                dz_l.append(float(d.xpos[bid, 2] - oz0))
                if st < 160:
                    fz_m_l.append(float(f_ee[2] + 5.80))
                else:
                    fz_h_l.append(float(f_ee[2] + 5.80))
        mg = mass_kg * 9.81
        fz_ss = float(np.mean(fz_h_l[-5:]))
        fz_mid = float(np.mean(fz_m_l[len(fz_m_l) // 3 : 2 * len(fz_m_l) // 3]))
        rows.append({
            "mass_kg": mass_kg,
            "true_mg_n": round(mg, 3),
            "fz_ss_cal_n": round(fz_ss, 3),
            "fz_mid_cal_n": round(fz_mid, 3),
            "err_ss_n": round(fz_ss - mg, 3),
            "dz_final_mm": round(float(np.mean(dz_l[-5:])) * 1000.0, 1),
        })

    # Fit linear slope between true_mg and fz_ss_cal
    xs = np.array([r["true_mg_n"] for r in rows])
    ys = np.array([r["fz_ss_cal_n"] for r in rows])
    slope, intercept = np.polyfit(xs, ys, 1)
    return {
        "empty_raw_hold_n": round(empty_hold, 3),
        "empty_raw_ramp_n": round(empty_ramp, 3),
        "empty_plus_5.80_n": round(empty_hold + 5.80, 3),
        "load_slope": round(float(slope), 4),
        "load_intercept_n": round(float(intercept), 3),
        "loads": rows,
    }


def sample_graspable_textured_scenes(
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    n_scenes: int,
    seed: int = 2026,
) -> List[OpenWorldSceneSpec]:
    """Sample diverse unseen cluttered graspable scanned YCB/GSO/LIBERO scenes."""
    rng = np.random.default_rng(seed)
    scenes: List[OpenWorldSceneSpec] = []
    attempts = 0
    while len(scenes) < n_scenes and attempts < n_scenes * 20:
        attempts += 1
        split_choice = "ood_ycb" if (len(scenes) % 2 == 0) else "ood_mixed"
        sc = sample_openworld_scene(catalog, split_choice, rng=rng, n_clutter_range=(2, 4))
        if sc.is_articulated:
            continue
        if sc.target_rec["source"] not in ("ycb", "gso", "libero"):
            continue
        if sc.target_rec["asset_id"] not in vis_catalog.assets:
            continue
        if not _is_liftable(sc):
            continue
        # Ensure at least half are challenging fragile or heavy cases!
        idx = len(scenes)
        if idx % 3 == 0:
            sc.mass = float(rng.uniform(0.18, 0.42))
            sc.crush_limit = float(rng.uniform(7.8, 10.6))
        elif idx % 3 == 1:
            sc.mass = float(rng.uniform(0.88, 1.32))
            sc.crush_limit = float(rng.uniform(16.0, 25.0))
        scenes.append(sc)
    return scenes


def run_policy_on_scene(
    policy_name: str,
    agent: Any,
    sc: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    vis_catalog: VisualTextureCatalog,
    panda_dir: Path,
    ep_seed: int,
    voi_thresh: float = 0.045,
    capture_preview: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(ep_seed)
    phi_prior = np.full(5, 0.50, dtype=np.float32)
    sig_prior = np.full(5, 0.35, dtype=np.float32)
    vis0 = np.zeros(24, dtype=np.float32)

    state: Dict[str, Any] = {}
    snaps: Dict[str, np.ndarray] = {}

    def _frame_cb(model: mujoco.MjModel, data: mujoco.MjData, phase: str, info: Dict[str, Any]) -> None:
        if not capture_preview:
            return
        want = None
        if phase == "6.2N Micro-Lift Hold" and "probe" not in snaps:
            want = "probe"
        elif phase == "Transport Midpoint" and "transport" not in snaps:
            want = "transport"
        elif phase.startswith("0.5s") and "placed" not in snaps:
            want = "placed"
        if want is not None:
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            r = mujoco.Renderer(model, height=360, width=480)
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
            r.update_scene(data, camera=cid, scene_option=opt)
            snaps[want] = r.render().copy()
            r.close()

    def decision_fn(obs: Dict[str, Any]) -> Dict[str, Any]:
        if capture_preview:
            snaps["obs_rgb224"] = obs["rgb224"].copy()
        if policy_name.startswith("fixed_"):
            eff = float(policy_name.split("_")[1])
            return {"do_probe": False, "effort": eff}

        tpc, cpc, cm = obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"]
        cands, a14_c, a10_c = _build_rigid_candidates(sc, tpc, cpc, cm)
        gyaw_w = (sc.target_yaw + sc.grasp_yaw) % math.pi
        if gyaw_w > 0.5 * math.pi:
            gyaw_w -= math.pi
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, gyaw_w)
        p_a14 = encode_action14("micro_lift", 0.60, 0.25, 0.35, gyaw_w, sc.grasp_width, ca, cmin, False)
        p_a10 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.60, 0.25, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32)
        state.update({"tpc": tpc, "cpc": cpc, "cm": cm, "cands": cands, "a14_c": a14_c, "a10_c": a10_c})

        exp_u, _, _ = agent.score_candidates(tpc, cpc, cm, a14_c, a10_c, phi_prior, sig_prior, vis0, use_prior_cal=True)
        prior_eff = float(cands[int(np.argmax(exp_u))][2])

        if policy_name == "bicontact_prior":
            return {"do_probe": False, "effort": prior_eff}
        if policy_name == "bicontact_always_probe":
            return {"do_probe": True, "effort": prior_eff}

        voi_net, voi_gross, _ = agent.compute_voi(
            tpc, cpc, cm, p_a14, p_a10, a14_c, a10_c, phi_prior, sig_prior, vis0, is_articulated=False
        )
        state["voi_net"] = voi_net
        return {"do_probe": bool(voi_net >= voi_thresh), "effort": prior_eff}

    def after_probe_fn(tau16_norm: np.ndarray, p_a14: np.ndarray, p_a10: np.ndarray) -> Dict[str, Any]:
        if policy_name.startswith("fixed_"):
            return {"effort": float(policy_name.split("_")[1])}
        pm, ps = agent.infer_posterior(state["tpc"], state["cpc"], state["cm"], p_a14, p_a10, tau16_norm, vis0)
        exp_u, p_fail, p_prog = agent.score_candidates(
            state["tpc"], state["cpc"], state["cm"], state["a14_c"], state["a10_c"], pm, ps, vis0, use_prior_cal=False
        )
        best_i = int(np.argmax(exp_u))
        eff_post = float(state["cands"][best_i][2])
        phi_raw = denormalize_phi5(pm)
        return {
            "effort": eff_post,
            "meta": {
                "pred_mass": round(float(phi_raw[0]), 3),
                "true_mass": round(float(sc.mass), 3),
                "mass_err": round(abs(float(phi_raw[0]) - float(sc.mass)), 3),
                "pred_crush": round(float(phi_raw[3]), 2),
                "true_crush": round(float(sc.crush_limit), 2),
            },
        }

    res = run_continuous_home_to_tray(
        sc, catalog, vis_catalog, decision_fn=decision_fn, after_probe_fn=after_probe_fn,
        rng=rng, panda_dir=panda_dir, frame_cb=_frame_cb if capture_preview else None, frame_stride=12,
    )
    res["asset_id"] = sc.target_rec["asset_id"]
    res["source"] = sc.target_rec["source"]
    res["mass"] = round(float(sc.mass), 3)
    res["crush"] = round(float(sc.crush_limit), 2)
    return res, snaps


def save_preview_strip(snaps: Dict[str, np.ndarray], out_path: Path, subtitle: str) -> None:
    W, H = 420, 315
    keys = [("obs_rgb224", "1. Policy RGB Input (224x224)"), ("probe", "2. 6.2N Micro-Lift Probe"),
            ("transport", "3. 28cm Transport Over Clutter"), ("placed", "4. Placed & 0.5s Stable on Tray")]
    canvas = Image.new("RGB", (W * 4 + 25, H + 54), (246, 248, 251))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), f"Gate 2 Continuous Home-to-Tray Preview | {subtitle}", fill=(20, 30, 45))
    for i, (k, title) in enumerate(keys):
        x0 = 5 + i * (W + 5)
        y0 = 32
        arr = snaps.get(k)
        if arr is not None:
            im = Image.fromarray(arr).resize((W, H), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + W, y0 + 22], fill=(22, 34, 52))
        draw.text((x0 + 8, y0 + 4), title, fill=(255, 255, 255))
    canvas.save(out_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--n_scenes", type=int, default=24)
    ap.add_argument("--out_json", type=Path, default=Path("/tmp/gate2_home_to_tray_report.json"))
    ap.add_argument("--out_img", type=Path, default=Path("/tmp/gate2_home_to_tray_qa.jpg"))
    args = ap.parse_args()

    compiled_dir = args.work_dir / "assets" / "openworld_compiled"
    panda_dir = args.work_dir / "assets" / "franka_emika_panda"
    ckpt_path = args.work_dir / "checkpoints" / "openworld_10x_v3" / "bicontact_210k_dual384.pt"

    catalog = OpenWorldCatalog(compiled_dir)
    vis_catalog = VisualTextureCatalog(compiled_dir)

    print("=== [1/3] Wrist-Wrench Calibration Check (Empty vs Known Loads) ===", flush=True)
    wrench = check_wrist_wrench_calibration(catalog, vis_catalog, panda_dir)
    print(json.dumps(wrench, indent=2), flush=True)

    print(f"\n=== [2/3] Sampling {args.n_scenes} Unseen Cluttered Textured YCB/GSO Scenes ===", flush=True)
    scenes = sample_graspable_textured_scenes(catalog, vis_catalog, args.n_scenes, seed=2026)
    print(f"Sampled {len(scenes)} scenes (sources: { {s: sum(1 for sc in scenes if sc.target_rec['source']==s) for s in ('ycb','gso','libero')} })", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = load_policy("bicontact_210k", ckpt_path, "voi", device)

    # Read frozen seen VoI threshold from prior closed-loop report if present
    voi_thresh = 0.045
    cl_json = args.work_dir / "results" / "openworld_10x_closed_loop.json"
    if cl_json.exists():
        try:
            d_cl = json.loads(cl_json.read_text(encoding="utf-8"))
            voi_thresh = float(d_cl.get("voi_calibration", {}).get("rigid_voi_thresh", voi_thresh))
        except Exception:
            pass
    print(f"Using frozen seen VoI threshold = {voi_thresh:.4f}", flush=True)

    policies = ["fixed_0.22", "fixed_0.58", "fixed_0.88", "bicontact_prior", "bicontact_always_probe", "bicontact_voi"]
    summary: Dict[str, Any] = {}
    all_rows: Dict[str, List[Dict[str, Any]]] = {}
    preview_saved = False

    print("\n=== [3/3] Running Continuous Zero-Teleport Home-to-Tray Benchmark ===", flush=True)
    for pol in policies:
        t0 = time.perf_counter()
        rows = []
        for idx, sc in enumerate(scenes):
            want_cap = (pol == "bicontact_always_probe" and not preview_saved and sc.target_rec["source"] == "ycb" and sc.mass > 0.70)
            res, snaps = run_policy_on_scene(
                pol, agent, sc, catalog, vis_catalog, panda_dir, ep_seed=9000 + idx, voi_thresh=voi_thresh,
                capture_preview=want_cap,
            )
            if want_cap and res["success"] and len(snaps) == 4:
                save_preview_strip(snaps, args.out_img, f"{sc.target_rec['asset_id']} (m={sc.mass:.2f}kg, crush={sc.crush_limit:.1f}N)")
                preview_saved = True
            rows.append(res)

        dt = time.perf_counter() - t0
        succ = float(np.mean([r["success"] for r in rows]))
        probe_rate = float(np.mean([r["probed"] for r in rows]))
        m_errs = [r["probe_meta"]["mass_err"] for r in rows if "mass_err" in r.get("probe_meta", {})]
        stages = {}
        for r in rows:
            st = r["stage_fail"]
            stages[st] = stages.get(st, 0) + 1
        summary[pol] = {
            "n": len(rows),
            "success_rate": round(succ * 100.0, 1),
            "probe_rate": round(probe_rate * 100.0, 1),
            "probe_mass_mae_kg": round(float(np.mean(m_errs)), 3) if m_errs else None,
            "stage_counts": stages,
            "sec_per_ep": round(dt / max(len(rows), 1), 2),
        }
        all_rows[pol] = rows
        print(f"  {pol:24s} | Succ={succ*100:5.1f}% | Probe={probe_rate*100:5.1f}% | "
              f"mMAE={summary[pol]['probe_mass_mae_kg']} | stages={stages} | {dt/len(rows):.2f}s/ep", flush=True)

    # Fallback preview capture if no heavy YCB matched
    if not preview_saved:
        for idx, sc in enumerate(scenes):
            res, snaps = run_policy_on_scene(
                "bicontact_always_probe", agent, sc, catalog, vis_catalog, panda_dir, ep_seed=9000 + idx,
                voi_thresh=voi_thresh, capture_preview=True,
            )
            if len(snaps) == 4:
                save_preview_strip(snaps, args.out_img, f"{sc.target_rec['asset_id']} (m={sc.mass:.2f}kg, ok={res['success']})")
                preview_saved = True
                break

    report = {"wrench_calibration": wrench, "voi_thresh": voi_thresh, "summary": summary, "rows": all_rows}
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 2 report -> {args.out_json} | Preview -> {args.out_img} (saved={preview_saved})", flush=True)


if __name__ == "__main__":
    main()
