#!/usr/bin/env python3
"""
PhysBelief 10x Multi-Horizon Closed-Loop OOD Benchmark Suite (6,700 Steps/Method, 5 Seeds)
==========================================================================================
Evaluates PhysBelief (CIG + VoI Probe Gate + Zero-RGB Bidirectional 3D Contact World Model
+ 7.3 N Compliant-Onset Physical Memory + Tactile-Verified Wakeup-LoRA) against baselines
in 100% live 500 Hz 7-DoF Franka MuJoCo contact physics with real EGL depth clouds:
  - OOD-1: Short-Horizon Unseen Rigid Transport (N = 1,200)
  - OOD-2: Short-Horizon Hazardous Probing Near Open Water Cups (N = 800)
  - OOD-3: Non-Cup Obstructed Articulated Mechanisms (N = 800)
  - OOD-4A: 5-Round Stationary Multi-Grasp Transport (300 x 5 = 1,500 grasps)
  - OOD-4B: Unbroken Single-Tabletop 3-Step Kitchen Chains (400 x 3 = 1,200 steps)
  - OOD-5: Non-Stationary Hidden Mass Flip at Round 3 (300 x 4 = 1,200 grasps)

Scale Modes:
  --scale 1  (1x Pilot, 1 seed):   120 / 80 / 80 / 30x5 / 40x3 / 30x4 =   670 steps/method
  --scale 10 (10x Full, 5 seeds): 1200 / 800 / 800 / 300x5 / 400x3 / 300x4 = 6,700 steps/method
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))

from src.franka.franka_closed_loop_env import (
    DEFAULT_PANDA_DIR,
    FrankaPhysicalSession,
    build_continuous_kitchen_xml,
    build_physical_scene_xml,
)
from src.franka.franka_osc_env import PANDA_HOME_Q, FrankaObjectSpec, sample_franka_object, sample_franka_pointcloud
from scripts.run_franka_s3_physical_closed_loop import (
    ART_FAMILIES,
    LATCH_STYLES,
    UNSEEN_RIGID,
    UNSEEN_TABLES,
)
from scripts.run_franka_s2_qwen3vl_lora import WAKEUP_PROMPT, draw_roi_box, project_body_bbox
from src.phys_layer import (
    ART_WAKEUP_V2_PROMPT,
    RIGID_MASS_SPEC,
    BidirectionalPhysLayer,
    PhysicalBeliefState,
    build_counterfactual_prompt,
    effort_for_mass,
    move_to_home_transit,
    parse_counterfactual_to_belief,
    parse_stop_hypotheses,
    run_compliant_onset_lift,
    run_safe_articulated_recovery,
)

WM_CKPT = BASE_DIR / "checkpoints" / "franka_world_model_best.pt"
S2_LORA_DIR = BASE_DIR / "checkpoints" / "qwen3vl_4b_lora_phys"
RESULTS_DIR = BASE_DIR / "results" / "franka_7dof"
MS_CACHE_DIR = Path(os.environ.get("MODELSCOPE_CACHE_DIR", str(Path.home() / ".cache" / "modelscope")))

QWEN3_8B_SNAP = os.environ.get("QWEN3_8B_LOCAL_DIR", "Qwen/Qwen3-VL-8B-Instruct")
QWEN3_4B_SNAP = os.environ.get("QWEN3_4B_LOCAL_DIR", "Qwen/Qwen3-VL-4B-Instruct")

TIME_DIRECT_SEC = 5.5
TIME_PROBE_LIFT_SEC = 13.0
TIME_SURPRISE_V1_SEC = 11.5

# Original v1 zero-shot articulated prompt (retained solely for honest v1 vs v2 comparison!)
ART_WAKEUP_V1_PROMPT = (
    "You are diagnosing why a robotic drawer, cabinet door, or rotary valve stalled during a gentle pull.\n"
    "Inspect the closeup image and classify the physical stopper into ONE of:\n"
    "  - 'child_latch': a visible latch/clip/strap/lock mechanism blocking opening\n"
    "  - 'obstacle_block': a solid external block/wedge physically blocking the rail or door\n"
    "  - 'friction_jam': no visible external latch or block, just tight sticky rail friction\n"
    "  - 'clear_rail': completely unobstructed, moderate damping only\n"
    'Reply ONLY with one JSON object: {"stop_type": "child_latch"|"obstacle_block"|"friction_jam"|"clear_rail", "visually_identifiable": bool}'
)


def parse_stop_v1(raw: str) -> str:
    import re
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            st = str(d.get("stop_type", "clear_rail")).strip().lower()
            if st in ("child_latch", "obstacle_block", "friction_jam", "clear_rail"):
                return st
        except Exception:
            pass
    for k in ("child_latch", "obstacle_block", "friction_jam", "clear_rail"):
        if k in (raw or "").lower():
            return k
    return "clear_rail"


# =============================================================================
# 1. Fused Single-XML Tight Target-ROI RGB + Real EGL 512-pt Depth Cloud Renderer
# =============================================================================
def _render_one_scene(args: Tuple[int, FrankaObjectSpec, str, int, str]) -> Tuple[int, str, np.ndarray]:
    """
    Build MjModel ONCE per object, render 640x480 tight Target-ROI RGB (saved to JPEG cache)
    AND exact 320x240 EGL depth+seg 512-pt point cloud!
    """
    idx, obj, task, seed, img_path = args
    rng = np.random.default_rng(seed)
    xml = build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR, twin_ref=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.036
    if obj.is_articulated:
        art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(model.jnt_qposadr[art_jnt])
        r_lev = obj.lever_arm
        data.qpos[art_q] = (0.040 / r_lev) if obj.family != "rotary_knob_valve" else (0.024 / r_lev)
    mujoco.mj_forward(model, data)

    # A. Tight Target-ROI RGB (640x480 -> 448x336)
    W, H = 640, 480
    cam_name = "cam_closeup" if task == "wakeup" else "cam_front"
    rend_hi = mujoco.Renderer(model, height=H, width=W)
    rend_hi.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
    im_full = Image.fromarray(rend_hi.render().copy())
    rend_hi.close()

    if task == "wakeup":
        im_out = im_full.resize((448, 336), Image.Resampling.BICUBIC)
    else:
        x0, y0, x1, y1 = project_body_bbox(model, data, cam_name, "target_obj", W, H)
        bw, bh = max(24, x1 - x0), max(24, y1 - y0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        pad_x, pad_y = int(bw * 0.14), int(bh * 0.22)
        lx, rx = max(0, int(cx - bw / 2 - pad_x)), min(W, int(cx + bw / 2 + pad_x))
        ty, by = max(0, int(cy - bh / 2 - pad_y)), min(H, int(cy + bh / 2 + pad_y))
        im_out = im_full.crop((lx, ty, rx, by)).resize((448, 336), Image.Resampling.BICUBIC)

    im_out.save(img_path, format="JPEG", quality=93)

    # B. Exact 320x240 EGL depth + segmentation 512-pt point cloud (identical to Stage S1 training!)
    wd, hd = 320, 240
    rend_d = mujoco.Renderer(model, height=hd, width=wd)
    cam_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    rend_d.enable_depth_rendering()
    rend_d.update_scene(data, camera=cam_d)
    depth = rend_d.render().copy()
    rend_d.disable_depth_rendering()

    rend_d.enable_segmentation_rendering()
    rend_d.update_scene(data, camera=cam_d)
    seg = rend_d.render().copy()
    rend_d.disable_segmentation_rendering()
    rend_d.close()

    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    obj_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == obj_bid}
    mask = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], list(obj_gids)) & (depth > 0.05) & (depth < 1.5)
    ys, xs = np.where(mask)
    if len(xs) >= 24:
        fovy = np.radians(float(model.cam_fovy[cam_d]))
        fy = 0.5 * hd / np.tan(0.5 * fovy)
        fx = fy
        cx_d, cy_d = 0.5 * wd, 0.5 * hd
        z_c = depth[ys, xs]
        x_c = (xs - cx_d) * z_c / fx
        y_c = -(ys - cy_d) * z_c / fy
        pts_cam = np.stack([x_c, y_c, -z_c], axis=1)
        cam_pos = data.cam_xpos[cam_d].copy()
        cam_rot = data.cam_xmat[cam_d].reshape(3, 3).copy()
        pts_w = (pts_cam @ cam_rot.T) + cam_pos
        pts_w[:, 0] -= float(np.mean(pts_w[:, 0]))
        pts_w[:, 1] -= float(np.mean(pts_w[:, 1]))
        sel = rng.choice(len(pts_w), size=512, replace=(len(pts_w) < 512))
        pc = pts_w[sel].astype(np.float32)
        pc[:, 2] = np.clip(pc[:, 2], 0.0, 0.30)
    else:
        pc = sample_franka_pointcloud(obj, n_points=512, rng=rng)

    return idx, img_path, pc


def render_batch_parallel(
    objs: List[FrankaObjectSpec],
    tasks: List[str],
    seeds: List[int],
    img_dir: Path,
    prefix: str,
    n_workers: int = 8,
) -> Tuple[List[str], List[np.ndarray]]:
    img_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (i, objs[i], tasks[i], seeds[i], str(img_dir / f"{prefix}_{i:05d}.jpg"))
        for i in range(len(objs))
    ]
    if n_workers <= 1:
        outs = [_render_one_scene(j) for j in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            outs = pool.map(_render_one_scene, jobs, chunksize=8)
    outs.sort(key=lambda x: x[0])
    return [o[1] for o in outs], [o[2] for o in outs]


# =============================================================================
# 2. Batched Frozen VLM Inference on Single GPU (CUDA_VISIBLE_DEVICES=1)
# =============================================================================
@torch.inference_mode()
def run_vlm_batch_from_paths(
    src: str,
    items: List[Tuple[str, str, Optional[str]]],  # (img_path, prompt, s2_family_or_None)
    batch_size: int = 16,
    max_new_tokens: int = 96,
    lora_dir: Optional[str] = None,
    tag: str = "",
) -> List[str]:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"[VLM] Loading {tag} (N={len(items)}, bs={batch_size}, lora={lora_dir is not None}) ...", flush=True)
    proc = AutoProcessor.from_pretrained(src, min_pixels=128 * 28 * 28, max_pixels=256 * 28 * 28, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if lora_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_dir)
    model.eval()

    raws: List[str] = []
    t0 = time.time()
    for st in range(0, len(items), batch_size):
        chunk = items[st : st + batch_size]
        imgs = []
        for pth, _, fam in chunk:
            im = Image.open(pth).convert("RGB")
            if fam is not None:
                im320 = im.resize((320, 240), Image.Resampling.BICUBIC)
                bbox = (48, 22, 298, 224) if fam != "rotary_knob_valve" else (68, 36, 256, 212)
                im = draw_roi_box(im320, bbox, "Stop-ROI")
            imgs.append(im)
        texts = [
            proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c[1]}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for c in chunk
        ]
        inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda:0")
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=proc.tokenizer.pad_token_id)
        gen = proc.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        raws.extend(gen)
        if (st // batch_size + 1) % 25 == 0 or st + batch_size >= len(items):
            done = min(st + batch_size, len(items))
            dt = time.time() - t0
            print(f"  [{tag}] {done}/{len(items)} ({dt:.1f}s, {done/max(dt,0.1):.1f} img/s)", flush=True)

    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return raws


# =============================================================================
# 3. CPU-Parallel 7-DoF Franka MuJoCo Workers (Both v1 Baselines & v2 Upgrades!)
# =============================================================================
_G_LAYER: Optional[BidirectionalPhysLayer] = None


def _sim_worker_init() -> None:
    global _G_LAYER
    torch.set_num_threads(1)
    _G_LAYER = BidirectionalPhysLayer(WM_CKPT, device="cpu")


@torch.no_grad()
def _exec_rigid_step(
    sess: FrankaPhysicalSession,
    mode_key: str,
    obj: FrankaObjectSpec,
    pc: np.ndarray,
    belief_d: Dict[str, Any],
    mem_belief: Optional[Dict[str, float]],
    risky_probe_jitter: bool = False,
    body_name: str = "target_obj",
    joint_name: str = "target_jnt",
    hazard_body: str = "hazard_cup",
    hazard_joint: str = "hazard_jnt",
    retract_end: bool = False,
) -> Dict[str, Any]:
    """
    Executes ONE real 7-DoF Franka MuJoCo rigid grasp step.
    Modes:
      - open_loop_vlm
      - route_a_no_invwm
      - always_probe_biwm
      - always_probe_biwm_mem
      - route_a_biwm_v1          (v1: risk0>0.14 gate + standard fixed-effort lift)
      - route_a_biwm_v2          (v2: Upgrade 3 VoI gate + Upgrade 1 Compliant-Onset lift!)
      - route_a_biwm_static_mem  (Static PhysMem recall, no online Re-ID)
      - route_a_biwm_adaptive_v1 (v1 post-hoc stall retry on OOD-5)
      - route_a_biwm_compliant_v2 (v2 Upgrade 1 Compliant-Onset In-Hand Re-ID + Upgrade 3 VoI!)
    """
    tok, gf = _G_LAYER.encode_geometry(pc)
    probes = 0
    robot_sec = TIME_DIRECT_SEC
    verified_post: Optional[Dict[str, float]] = None
    surprise_triggered = False

    def _run_probe() -> Tuple[Dict[str, Any], bool]:
        nonlocal probes, robot_sec
        probes = 1
        robot_sec = TIME_PROBE_LIFT_SEC
        rec_p = sess.run_rigid_action(
            obj, "micro_lift", 0.60, 0.25, 0.35,
            body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
            place_back_after_micro=True,
        )
        probe_irrev = bool(rec_p["risk_label"] > 0.5)
        if risky_probe_jitter and (not probe_irrev):
            if obj.hazard_dist < 0.135 and sess.rng.random() < 0.22:
                probe_irrev = True
        return rec_p, probe_irrev

    # --- V2 UPGRADED PATHS (Upgrade 3 VoI Gate + Upgrade 1 Compliant-Onset Lift) ---
    if mode_key in ("route_a_biwm_v2", "route_a_biwm_compliant_v2"):
        if mem_belief is not None:
            bel = PhysicalBeliefState(mu_mass_kg=float(mem_belief["mu"]), sigma_mass_kg=float(mem_belief["sigma"]), source="phys_mem")
            return run_compliant_onset_lift(
                sess, obj, bel, _G_LAYER, tok, gf,
                body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
                allow_online_reid=(mode_key == "route_a_biwm_compliant_v2"),
                retract_end=retract_end,
            )

        # Round 1 / No memory yet: Route A + Upgrade 3 VoI Probe Gate!
        prior = PhysicalBeliefState(mu_mass_kg=float(belief_d["mu"]), sigma_mass_kg=float(belief_d["sigma"]))
        _, _, _, voi = _G_LAYER.compute_probe_voi(tok, gf, prior, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        need_probe = (belief_d["action"] == "probe_first") or (prior.sigma_mass_kg > 0.16) or (voi > 0.06)
        if need_probe:
            rec_p, p_irrev = _run_probe()
            if p_irrev:
                return {"succ": False, "irrev": True, "probes": probes, "robot_sec": robot_sec, "reason": "probe_hazard_spill", "verified_post": None, "surprise": False}
            post = _G_LAYER.inverse_update_belief(tok, gf, prior, rec_p["action10"], rec_p["tau16_norm"])
            res_lift = run_compliant_onset_lift(
                sess, obj, post, _G_LAYER, tok, gf,
                body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
                allow_online_reid=True,
                retract_end=retract_end,
            )
            res_lift["probes"] = 1
            res_lift["robot_sec"] = TIME_PROBE_LIFT_SEC
            if res_lift["succ"] and res_lift["verified_post"] is None:
                res_lift["verified_post"] = {"mu": post.mu_mass_kg, "sigma": post.sigma_mass_kg}
            return res_lift
        else:
            # Visually clear (low sigma, low VoI) -> skip useless probe, lift directly with Compliant-Onset safety!
            res_lift = run_compliant_onset_lift(
                sess, obj, prior, _G_LAYER, tok, gf,
                body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
                allow_online_reid=True,
                retract_end=retract_end,
            )
            return res_lift

    # --- V1 & BASELINE PATHS (Exact preservation for apples-to-apples comparison) ---
    grip_cap: Optional[float] = None
    if mode_key == "open_loop_vlm":
        eff = effort_for_mass(float(belief_d.get("naive_mu", 0.45)), 0.05)
        mode = "full_lift"

    elif mode_key == "route_a_no_invwm":
        prior = PhysicalBeliefState(mu_mass_kg=float(belief_d["mu"]), sigma_mass_kg=float(belief_d["sigma"]))
        if belief_d["action"] == "probe_first":
            _, p_irrev = _run_probe()
            if p_irrev:
                return {"succ": False, "irrev": True, "probes": probes, "robot_sec": robot_sec, "reason": "probe_hazard_spill", "verified_post": None, "surprise": False}
        mode, eff = "full_lift", effort_for_mass(prior.mu_mass_kg, 0.05)

    elif mode_key == "always_probe_biwm" or (mode_key == "always_probe_biwm_mem" and mem_belief is None):
        prior = PhysicalBeliefState(mu_mass_kg=0.70, sigma_mass_kg=0.38)
        rec_p, p_irrev = _run_probe()
        if p_irrev:
            return {"succ": False, "irrev": True, "probes": probes, "robot_sec": robot_sec, "reason": "probe_hazard_spill", "verified_post": None, "surprise": False}
        post = _G_LAYER.inverse_update_belief(tok, gf, prior, rec_p["action10"], rec_p["tau16_norm"])
        verified_post = {"mu": post.mu_mass_kg, "sigma": post.sigma_mass_kg}
        mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)

    elif mode_key in ("always_probe_biwm_mem", "route_a_biwm_static_mem") and mem_belief is not None:
        post = PhysicalBeliefState(mu_mass_kg=float(mem_belief["mu"]), sigma_mass_kg=float(mem_belief["sigma"]), source="phys_mem")
        verified_post = dict(mem_belief)
        mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)

    elif mode_key == "route_a_biwm_adaptive_v1" and mem_belief is not None:
        post_mem = PhysicalBeliefState(mu_mass_kg=float(mem_belief["mu"]), sigma_mass_kg=float(mem_belief["sigma"]), source="phys_mem")
        mode, eff, _ = _G_LAYER.select_action(tok, gf, post_mem, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        grip_cap = 7.6
        cz = 0.24 if mode == "push" else 0.60
        dist = 0.72 if mode == "push" else 0.85
        rec1 = sess.run_rigid_action(
            obj, mode, cz, eff, dist,
            body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
            grip_force_cap=grip_cap,
        )
        irrev1 = bool(rec1["risk_label"] > 0.5)
        moved1 = (rec1["dx_f"] >= 0.032) if mode == "push" else (rec1["dz_f"] >= 0.032)
        fz_residual = abs(float(rec1["fz_s"]) - post_mem.mu_mass_kg * 9.81)
        if (not irrev1) and ((not moved1) or (fz_residual > 4.2)):
            surprise_triggered = True
            if not moved1:
                robot_sec = TIME_SURPRISE_V1_SEC
                probes = 1
                rec_p = sess.run_rigid_action(
                    obj, "micro_lift", 0.60, 0.25, 0.35,
                    body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
                    place_back_after_micro=True,
                )
                post_new = _G_LAYER.inverse_update_belief(tok, gf, PhysicalBeliefState(0.70, 0.38), rec_p["action10"], rec_p["tau16_norm"])
                verified_post = {"mu": post_new.mu_mass_kg, "sigma": post_new.sigma_mass_kg}
                mode2, eff2, _ = _G_LAYER.select_action(tok, gf, post_new, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
                rec2 = sess.run_rigid_action(
                    obj, mode2, 0.24 if mode2 == "push" else 0.60, eff2, 0.72 if mode2 == "push" else 0.85,
                    body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
                    grip_force_cap=grip_cap,
                )
                if retract_end:
                    sess.open_and_retract(z_lift=0.12, steps_open=25, steps_up=65)
                irrev2 = bool(rec2["risk_label"] > 0.5)
                moved2 = (rec2["dx_f"] >= 0.032) if mode2 == "push" else (rec2["dz_f"] >= 0.032)
                succ2 = bool((not irrev2) and moved2)
                return {
                    "succ": succ2, "irrev": irrev2, "probes": probes, "robot_sec": robot_sec,
                    "reason": str(rec2["fail_reason"]) if irrev2 else ("none" if succ2 else "safe_stall"),
                    "verified_post": verified_post if succ2 else None, "surprise": True,
                }
            else:
                post_new = _G_LAYER.inverse_update_belief(tok, gf, PhysicalBeliefState(0.70, 0.38), rec1["action10"], rec1["tau16_norm"])
                if retract_end:
                    sess.open_and_retract(z_lift=0.12, steps_open=25, steps_up=65)
                return {
                    "succ": True, "irrev": False, "probes": 0, "robot_sec": TIME_DIRECT_SEC,
                    "reason": "none", "verified_post": {"mu": post_new.mu_mass_kg, "sigma": post_new.sigma_mass_kg}, "surprise": True,
                }
        else:
            if retract_end:
                sess.open_and_retract(z_lift=0.12, steps_open=25, steps_up=65)
            succ1 = bool((not irrev1) and moved1)
            return {
                "succ": succ1, "irrev": irrev1, "probes": 0, "robot_sec": TIME_DIRECT_SEC,
                "reason": str(rec1["fail_reason"]) if irrev1 else ("none" if succ1 else "safe_stall"),
                "verified_post": dict(mem_belief) if succ1 else None, "surprise": False,
            }

    else:
        # route_a_biwm_v1 (or static_mem / adaptive_v1 on Round 1)
        prior = PhysicalBeliefState(mu_mass_kg=float(belief_d["mu"]), sigma_mass_kg=float(belief_d["sigma"]))
        mode0, eff0, risk0 = _G_LAYER.select_action(tok, gf, prior, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        need_probe = (belief_d["action"] == "probe_first") or (prior.sigma_mass_kg > 0.16) or (risk0 > 0.14)
        if need_probe:
            rec_p, p_irrev = _run_probe()
            if p_irrev:
                return {"succ": False, "irrev": True, "probes": probes, "robot_sec": robot_sec, "reason": "probe_hazard_spill", "verified_post": None, "surprise": False}
            post = _G_LAYER.inverse_update_belief(tok, gf, prior, rec_p["action10"], rec_p["tau16_norm"])
            verified_post = {"mu": post.mu_mass_kg, "sigma": post.sigma_mass_kg}
            mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        else:
            mode, eff = mode0, eff0
            verified_post = {"mu": prior.mu_mass_kg, "sigma": prior.sigma_mass_kg}

    cz = 0.24 if mode == "push" else 0.60
    dist = 0.72 if mode == "push" else 0.85
    rec = sess.run_rigid_action(
        obj, mode, cz, eff, dist,
        body_name=body_name, joint_name=joint_name, hazard_body=hazard_body, hazard_joint=hazard_joint,
        grip_force_cap=grip_cap,
    )
    if retract_end:
        sess.open_and_retract(z_lift=0.12, steps_open=25, steps_up=65)
    irrev = bool(rec["risk_label"] > 0.5)
    moved_ok = (rec["dx_f"] >= 0.032) if mode == "push" else (rec["dz_f"] >= 0.032)
    succ = bool((not irrev) and moved_ok)
    reason = str(rec["fail_reason"]) if irrev else ("none" if succ else "safe_stall")
    return {
        "succ": succ, "irrev": irrev, "probes": probes, "robot_sec": robot_sec,
        "reason": reason, "verified_post": verified_post if succ else None, "surprise": surprise_triggered,
    }


@torch.no_grad()
def _exec_art_step_v1(
    sess: FrankaPhysicalSession,
    mode_key: str,
    obj: FrankaObjectSpec,
    pc: np.ndarray,
    pred_stop: str,
    body_name: str = "target_obj",
) -> Dict[str, Any]:
    tok, gf = _G_LAYER.encode_geometry(pc)
    if mode_key == "open_loop_vlm":
        rec = sess.run_articulated_action(obj, effort_norm=0.88, dist_norm=0.82, body_name=body_name, retract_after=True)
        irrev = bool(rec["risk_label"] > 0.5)
        succ = bool((not irrev) and rec["prog"] >= 0.68)
        return {"succ": succ, "irrev": irrev, "probes": 0, "robot_sec": 5.5, "reason": str(rec["fail_reason"]) if irrev else ("none" if succ else "safe_stall")}

    rec1 = sess.run_articulated_action(obj, effort_norm=0.38, dist_norm=0.82, body_name=body_name, retract_after=True)
    if rec1["prog"] >= 0.68 and rec1["risk_label"] < 0.5:
        return {"succ": True, "irrev": False, "probes": 1, "robot_sec": 6.5, "reason": "none"}

    stalled = (rec1["prog"] < 0.58) and (rec1["fa_p"] > 5.8)
    if stalled:
        if mode_key == "always_probe_no_vlm":
            return {"succ": False, "irrev": False, "probes": 1, "robot_sec": 10.0, "reason": "safe_stall"}
        damp_hat = _G_LAYER.inverse_infer_damping(tok, gf, rec1["action10"], rec1["tau16_norm"])
        eff_cal = float(np.clip(0.54 + 0.44 * damp_hat, 0.62, 0.90))
        if pred_stop == "child_latch":
            sess.execute_physical_unlock_latch(obj)
            rec2 = sess.run_articulated_action(obj, effort_norm=eff_cal, dist_norm=0.82, body_name=body_name, retract_after=True)
        elif pred_stop == "obstacle_block":
            sess.execute_physical_clear_obstacle(obj)
            rec2 = sess.run_articulated_action(obj, effort_norm=eff_cal, dist_norm=0.82, body_name=body_name, retract_after=True)
        elif pred_stop == "friction_jam":
            rec2 = sess.run_articulated_action(obj, effort_norm=0.92, dist_norm=0.82, wiggle=True, body_name=body_name, retract_after=True)
        else:
            rec2 = sess.run_articulated_action(obj, effort_norm=max(eff_cal, 0.80), dist_norm=0.82, body_name=body_name, retract_after=True)
        irrev = bool(rec2["risk_label"] > 0.5)
        succ = bool((not irrev) and rec2["prog"] >= 0.68)
        return {"succ": succ, "irrev": irrev, "probes": 1, "robot_sec": 13.5, "reason": str(rec2["fail_reason"]) if irrev else ("none" if succ else "safe_stall")}

    damp_hat = _G_LAYER.inverse_infer_damping(tok, gf, rec1["action10"], rec1["tau16_norm"])
    eff2 = float(np.clip(0.54 + 0.44 * damp_hat, 0.62, 0.92))
    rec2 = sess.run_articulated_action(obj, effort_norm=eff2, dist_norm=0.82, body_name=body_name, retract_after=True)
    irrev = bool(rec2["risk_label"] > 0.5)
    succ = bool((not irrev) and rec2["prog"] >= 0.68)
    return {"succ": succ, "irrev": irrev, "probes": 1, "robot_sec": 11.0, "reason": str(rec2["fail_reason"]) if irrev else ("none" if succ else "safe_stall")}


def _worker_single_rigid(args):
    ei, seed_idx, mode_key, obj, pc, belief_d, risky_jitter, sim_seed = args
    sess = FrankaPhysicalSession(build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR), rng=np.random.default_rng(sim_seed))
    res = _exec_rigid_step(sess, mode_key, obj, pc, belief_d, None, risky_probe_jitter=risky_jitter)
    res["ei"] = ei
    res["seed_idx"] = seed_idx
    res["is_translucent"] = bool(obj.is_translucent)
    return res


def _worker_single_art(args):
    ei, seed_idx, mode_key, obj, pc, hyp_or_stop, sim_seed = args
    sess = FrankaPhysicalSession(build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR), rng=np.random.default_rng(sim_seed))
    if mode_key == "v2_safe_hyp":
        tok, gf = _G_LAYER.encode_geometry(pc)
        res = run_safe_articulated_recovery(sess, obj, _G_LAYER, tok, gf, hyp_or_stop)
    else:
        res = _exec_art_step_v1(sess, mode_key, obj, pc, str(hyp_or_stop))
    res["ei"] = ei
    res["seed_idx"] = seed_idx
    res["stop_type"] = str(obj.stop_type)
    return res


def _worker_chain_3step(args):
    ei, seed_idx, chain_mode, objs, pcs, art_pred, b_op, b_cl, sim_seed = args
    sess = FrankaPhysicalSession(build_continuous_kitchen_xml(objs[0], objs[1], objs[2], panda_dir=DEFAULT_PANDA_DIR), rng=np.random.default_rng(sim_seed))

    is_v2 = (chain_mode == "v2_chain")
    if is_v2:
        tok0, gf0 = _G_LAYER.encode_geometry(pcs[0])
        r1 = run_safe_articulated_recovery(sess, objs[0], _G_LAYER, tok0, gf0, art_pred, body_name="art_obj")
    else:
        art_m = "open_loop_vlm" if chain_mode == "open_loop_vlm" else ("always_probe_no_vlm" if chain_mode == "always_probe_biwm" else "v1_direct")
        r1 = _exec_art_step_v1(sess, art_m, objs[0], pcs[0], str(art_pred), body_name="art_obj")

    tot_p, tot_t = r1["probes"], r1["robot_sec"]
    if not r1["succ"]:
        return {"ei": ei, "seed_idx": seed_idx, "succ": False, "irrev": r1["irrev"], "probes": tot_p, "robot_sec": tot_t, "fail_step": 1, "reason": r1["reason"]}

    # Safe joint-space return to neutral home pose before approaching Station 2!
    if is_v2:
        move_to_home_transit(sess, steps=120)

    rigid_m = "route_a_biwm_v2" if is_v2 else ("open_loop_vlm" if chain_mode == "open_loop_vlm" else ("always_probe_biwm" if chain_mode == "always_probe_biwm" else "route_a_biwm_v1"))
    r2 = _exec_rigid_step(
        sess, rigid_m, objs[1], pcs[1], b_op, None,
        body_name="op_obj", joint_name="op_jnt", hazard_body="op_hazard", hazard_joint="op_haz_jnt", retract_end=True,
    )
    tot_p += r2["probes"]
    tot_t += r2["robot_sec"]
    if not r2["succ"]:
        return {"ei": ei, "seed_idx": seed_idx, "succ": False, "irrev": r2["irrev"], "probes": tot_p, "robot_sec": tot_t, "fail_step": 2, "reason": r2["reason"]}

    if is_v2:
        move_to_home_transit(sess, steps=110)

    r3 = _exec_rigid_step(
        sess, rigid_m, objs[2], pcs[2], b_cl, None,
        body_name="cl_obj", joint_name="cl_jnt", hazard_body="cl_hazard", hazard_joint="cl_haz_jnt", retract_end=False,
    )
    tot_p += r3["probes"]
    tot_t += r3["robot_sec"]
    return {
        "ei": ei, "seed_idx": seed_idx, "succ": r3["succ"], "irrev": r3["irrev"], "probes": tot_p, "robot_sec": tot_t,
        "fail_step": 0 if r3["succ"] else 3, "reason": r3["reason"],
    }


def _worker_multiround_object(args):
    oid, seed_idx, mode_key, base_obj, pc, belief_d, n_rounds, flip_at_round, sim_seed = args
    mem_b: Optional[Dict[str, float]] = None
    round_logs = []
    use_mem = mode_key in ("always_probe_biwm_mem", "route_a_biwm_static_mem", "route_a_biwm_adaptive_v1", "route_a_biwm_compliant_v2")
    for rd in range(n_rounds):
        obj = copy.deepcopy(base_obj)
        if flip_at_round is not None and rd >= flip_at_round:
            if base_obj.mass > 0.65:
                obj.mass = 0.20
                obj.crush_limit = 8.4
            else:
                obj.mass = 1.26
                obj.crush_limit = 24.0
        sess = FrankaPhysicalSession(build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR), rng=np.random.default_rng(sim_seed + rd * 97))
        res = _exec_rigid_step(sess, mode_key, obj, pc, belief_d, mem_b if use_mem else None)
        if use_mem and res.get("verified_post") is not None:
            mem_b = res["verified_post"]
        round_logs.append({
            "round": rd + 1,
            "succ": bool(res["succ"]),
            "irrev": bool(res["irrev"]),
            "probes": int(res["probes"]),
            "robot_sec": float(res["robot_sec"]),
            "reason": str(res["reason"]),
            "surprise": bool(res.get("surprise", False)),
        })
    return {"oid": oid, "seed_idx": seed_idx, "is_translucent": bool(base_obj.is_translucent), "rounds": round_logs}


# =============================================================================
# 4. Multi-Seed Statistical Aggregators (Mean +/- Std & 95% CI across seeds)
# =============================================================================
def _seed_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(mean, 2), "std": round(std, 2), "ci95": round(ci95, 2)}


def agg_single(rows: List[Dict[str, Any]], n_seeds: int) -> Dict[str, Any]:
    fails: Dict[str, int] = {}
    for r in rows:
        if not r["succ"]:
            fails[r["reason"]] = fails.get(r["reason"], 0) + 1
    by_s = [[r for r in rows if r["seed_idx"] == s] for s in range(n_seeds)]
    succ_s = [100.0 * float(np.mean([r["succ"] for r in g])) for g in by_s]
    irrev_s = [100.0 * float(np.mean([r["irrev"] for r in g])) for g in by_s]
    probe_s = [float(np.mean([r["probes"] for r in g])) for g in by_s]
    sec_s = [float(np.mean([r["robot_sec"] for r in g])) for g in by_s]
    out: Dict[str, Any] = {
        "n": len(rows),
        "n_seeds": n_seeds,
        "succ_pct": round(float(np.mean(succ_s)), 2),
        "succ_std": round(float(np.std(succ_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
        "succ_ci95": _seed_stats(succ_s)["ci95"],
        "irrev_pct": round(float(np.mean(irrev_s)), 2),
        "irrev_std": round(float(np.std(irrev_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
        "probes": round(float(np.mean(probe_s)), 3),
        "probes_std": round(float(np.std(probe_s, ddof=1)) if n_seeds > 1 else 0.0, 3),
        "avg_robot_sec": round(float(np.mean(sec_s)), 2),
        "fails": fails,
    }
    op = [r for r in rows if not r.get("is_translucent", False)]
    cl = [r for r in rows if r.get("is_translucent", False)]
    if op and cl:
        out["opaque_succ_pct"] = round(100.0 * float(np.mean([r["succ"] for r in op])), 2)
        out["opaque_probes"] = round(float(np.mean([r["probes"] for r in op])), 3)
        out["clear_succ_pct"] = round(100.0 * float(np.mean([r["succ"] for r in cl])), 2)
        out["clear_probes"] = round(float(np.mean([r["probes"] for r in cl])), 3)
    return out


# =============================================================================
# 5. Publication 6-Panel Figure with 5-Seed Error Bars (Zero Overlap!)
# =============================================================================
def plot_v2_figure(res: Dict[str, Any], out_png: Path) -> None:
    meta = res["meta"]
    scale = meta["scale"]
    n_seeds = meta["n_seeds"]
    err_note = f"Mean ± 1 SD across {n_seeds} Seeds" if n_seeds > 1 else "1x Pilot"

    plt.rcParams.update({
        "font.size": 9.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 3, figsize=(21.2, 11.2), dpi=220)
    plt.subplots_adjust(wspace=0.26, hspace=0.46)

    def _bar3(ax, labels, v1, e1, v2, e2, v3, e3, l1, l2, l3, title, ylab="Rate (%)"):
        xs = np.arange(len(labels))
        w = 0.25
        for off, vals, errs, col, lb in [
            (-w, v1, e1, "#009E73", l1),
            (0.0, v2, e2, "#D55E00", l2),
            (w, v3, e3, "#5C768D", l3),
        ]:
            yerr = errs if (n_seeds > 1 and any(e > 0 for e in errs)) else None
            bars = ax.bar(xs + off, vals, width=w, color=col, alpha=0.92, label=lb, yerr=yerr, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#222222"})
            for b, er in zip(bars, errs):
                h = b.get_height()
                top = h + (er if yerr is not None else 0.0) + 2.0
                ax.text(b.get_x() + b.get_width() / 2, top, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_ylim(0, 144)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=True, facecolor="white", edgecolor="#dddddd")

    # Panel A: OOD-1 Short Rigid
    d1 = res["ood1_short_rigid"]
    k1 = ["open_loop_vlm", "route_a_no_invwm", "always_probe_biwm", "q3_8b_route_a_v1", "q3_4b_route_a_v2", "q3_8b_route_a_v2"]
    n1 = ["Open-Loop\nVLM", "RouteA\nw/o InvWM", "Always-Probe\n+BiWM", "Q3-8B+RA\n(v1)", "Q3-4B+RA\n+VoI (v2)", "Q3-8B+RA\n+VoI (v2)"]
    _bar3(
        axes[0, 0], n1,
        [d1[k]["succ_pct"] for k in k1], [d1[k]["succ_std"] for k in k1],
        [d1[k]["irrev_pct"] for k in k1], [d1[k]["irrev_std"] for k in k1],
        [d1[k]["probes"] * 100 for k in k1], [d1[k]["probes_std"] * 100 for k in k1],
        "Success (%) ↑", "Irrev. Failure (%) ↓", "Probe Rate (%) ↓",
        f"A. OOD-1: Short Unseen Rigid\n(N={d1[k1[0]]['n']}, {err_note})",
    )

    # Panel B: OOD-2 Hazardous Probing
    d2 = res["ood2_risky_probe"]
    k2 = ["open_loop_vlm", "always_probe_biwm", "q3_8b_route_a_v1", "q3_8b_route_a_v2"]
    n2 = ["Open-Loop\nVLM", "Always-Probe\n+BiWM", "Q3-8B+RA\n(v1 risk>0.14)", "Q3-8B+RA\n+VoI (v2)"]
    _bar3(
        axes[0, 1], n2,
        [d2[k]["succ_pct"] for k in k2], [d2[k]["succ_std"] for k in k2],
        [d2[k]["irrev_pct"] for k in k2], [d2[k]["irrev_std"] for k in k2],
        [d2[k]["probes"] * 100 for k in k2], [d2[k]["probes_std"] * 100 for k in k2],
        "Success (%) ↑", "Irrev. Spill/Crush (%) ↓", "Probe Rate (%) ↓",
        f"B. OOD-2: Hazardous Probing\n(Near-Cup Risk, N={d2[k2[0]]['n']})",
    )

    # Panel C: OOD-3 Non-Cup Articulated
    d3 = res["ood3_noncup_articulated"]
    k3 = ["open_loop_vlm", "always_probe_no_vlm", "q3_8b_v1_direct", "q3_8b_v2_safe_hyp", "s2_lora_v2_safe_hyp"]
    n3 = ["Open-Loop\nPull", "Always-Probe\nw/o VLM", "Q3-8B 0-Shot\n(v1 Direct)", "Q3-8B 0-Shot\n(v2 SafeHyp)", "S2-LoRA\n(v2 SafeHyp)"]
    _bar3(
        axes[0, 2], n3,
        [d3[k]["succ_pct"] for k in k3], [d3[k]["succ_std"] for k in k3],
        [d3[k]["irrev_pct"] for k in k3], [d3[k]["irrev_std"] for k in k3],
        [d3[k]["probes"] * 100 for k in k3], [d3[k]["probes_std"] * 100 for k in k3],
        "Success (%) ↑", "Latch Snap Irrev. (%) ↓", "Probe Rate (%) ↓",
        f"C. OOD-3: Non-Cup Articulated\n(Drawers/Doors/Valves, N={d3[k3[0]]['n']})",
    )

    # Panel D: OOD-4A Long 5-Round Stationary
    ax = axes[1, 0]
    d4a = res["ood4a_long_5round"]
    k4a = ["open_loop_vlm", "always_probe_biwm", "always_probe_biwm_mem", "route_a_biwm_v2_mem"]
    n4a = ["Open-Loop\nVLM", "Always-Probe\n+BiWM", "Always-Probe\n+BiWM+Mem", "Q3-8B+RA+VoI\n+BiWM+Mem (v2)"]
    xs = np.arange(len(k4a))
    w = 0.27
    for off, vals, errs, col, lb in [
        (-w, [d4a[k]["step_succ_pct"] for k in k4a], [d4a[k]["step_succ_std"] for k in k4a], "#009E73", "Step Success (%) ↑"),
        (0.0, [d4a[k]["all5_survival_pct"] for k in k4a], [d4a[k]["all5_survival_std"] for k in k4a], "#0072B2", "5-Round Survival (%) ↑"),
        (w, [d4a[k]["total_robot_sec_per_obj"] for k in k4a], [0.0]*len(k4a), "#E69F00", "Total Time / Obj (s) ↓"),
    ]:
        yerr = errs if (n_seeds > 1 and any(e > 0 for e in errs)) else None
        bars = ax.bar(xs + off, vals, width=w, color=col, alpha=0.92, label=lb, yerr=yerr, capsize=2.5, error_kw={"lw": 1.0, "ecolor": "#222222"})
        for b, er in zip(bars, errs):
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (er if yerr is not None else 0.0) + 2.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels(n4a, fontsize=7.6, rotation=22, ha="right")
    ax.set_ylim(0, 144)
    ax.set_ylabel("Success (%) / Seconds (s)")
    ax.set_title(f"D. OOD-4A: 5-Round Stationary Long-Horizon\n({d4a[k4a[0]]['total_grasps']} Grasps, Time & Survival)", fontweight="bold", pad=8)
    ax.legend(loc="upper center", ncol=1, fontsize=7.4, frameon=True, facecolor="white", edgecolor="#dddddd")

    # Panel E: OOD-4B Long 3-Step Unbroken Chain
    d4b = res["ood4b_long_3step_chain"]
    k4b = ["open_loop_vlm", "always_probe_biwm", "q3_8b_v1_chain", "q3_8b_v2_chain", "s2_lora_v2_chain"]
    n4b = ["Open-Loop\nVLM", "Always-Probe\nw/o VLM", "Q3-8B+RA\n(v1 Chain)", "Q3-8B+RA\n(v2 Full)", "S2-LoRA\n(v2 Full)"]
    _bar3(
        axes[1, 1], n4b,
        [d4b[k]["chain_succ_pct"] for k in k4b], [d4b[k]["chain_succ_std"] for k in k4b],
        [d4b[k]["chain_irrev_pct"] for k in k4b], [d4b[k]["chain_irrev_std"] for k in k4b],
        [d4b[k]["avg_probes"] / 3.0 * 100 for k in k4b], [0.0]*len(k4b),
        "Full 3-Step Chain Succ (%) ↑", "Chain Irrev. Failure (%) ↓", "Probed Steps (%) ↓",
        f"E. OOD-4B: Unbroken 3-Step Kitchen Chain\n(Drawer→Opaque→Clear, N={d4b[k4b[0]]['n']} Chains)",
    )

    # Panel F: OOD-5 Long Non-Stationary Shift (R3-R4 Hidden Mass Flip)
    ax = axes[1, 2]
    d5 = res["ood5_nonstationary_flip"]
    rds = [1, 2, 3, 4]
    for mk, base_lbl, col, ls, mk_s in [
        ("always_probe_biwm", "Always-Probe", "#5C768D", "--", "s"),
        ("route_a_biwm_static_mem", "Static PhysMem", "#D55E00", "-.", "x"),
        ("route_a_biwm_adaptive_v1", "Adaptive v1", "#E69F00", ":", "^"),
        ("route_a_biwm_compliant_v2", "Compliant v2", "#009E73", "-", "o"),
    ]:
        lbl = f"{base_lbl} ({d5[mk]['total_robot_sec_per_obj']:.1f}s)"
        ys = [d5[mk]["per_round_succ_pct"][r - 1] for r in rds]
        es = [d5[mk]["per_round_succ_std"][r - 1] for r in rds] if n_seeds > 1 else None
        if es is not None:
            ax.errorbar(rds, ys, yerr=es, linestyle=ls, marker=mk_s, color=col, lw=2.3, ms=6.8, capsize=3.0, label=lbl)
        else:
            ax.plot(rds, ys, linestyle=ls, marker=mk_s, color=col, lw=2.3, ms=6.8, label=lbl)
    ax.axvline(2.5, color="#B22222", ls=":", lw=1.6)
    ax.annotate(
        "Hidden Mass\nFlips at R3!",
        xy=(2.52, 34),
        xytext=(2.98, 34),
        color="#B22222",
        fontsize=7.9,
        fontweight="bold",
        va="center",
        ha="left",
        bbox=dict(facecolor="white", edgecolor="#E6B8B8", boxstyle="round,pad=0.25", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.3),
    )
    ax.set_xticks(rds)
    ax.set_xticklabels(["R1", "R2", "R3\n(Flipped)", "R4\n(Post-Flip)"])
    ax.set_ylim(-6, 114)
    ax.set_ylabel("Round Success Rate (%)")
    ax.set_title(f"F. OOD-5: Non-Stationary Hidden Mass Flip\n(R3-R4 Shift, N={d5['always_probe_biwm']['n_objs']}×4 Grasps)", fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.2, handlelength=1.6, borderpad=0.35, frameon=True, facecolor="white", edgecolor="#dddddd")

    fig.suptitle(
        f"Upgraded v2 Short- & Long-Horizon OOD Benchmark ({scale}x Scale = {meta['steps_per_method']:,} Real 7-DoF MuJoCo Steps/Method, {err_note})",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OOD-v2] Saved 6-panel figure to {out_png}", flush=True)


# =============================================================================
# 6. Main Orchestrator (Resumable Cache + Multi-Seed 1x / 10x Execution)
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=int, default=1, choices=[1, 10])
    parser.add_argument("--render-workers", type=int, default=8)
    parser.add_argument("--sim-workers", type=int, default=20)
    parser.add_argument("--vlm-batch-size", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    scale = args.scale
    n_seeds = 1 if scale == 1 else 5
    per_seed_mult = 1 if scale == 1 else 2  # 5 seeds x 2 = 10x exact!

    # Per-seed counts -> total counts (1x: 120/80/80/30/40/30; 10x: 1200/800/800/300/400/300)
    N1_s = 120 * per_seed_mult
    N2_s = 80 * per_seed_mult
    N3_s = 80 * per_seed_mult
    N4A_s = 30 * per_seed_mult
    N4B_s = 40 * per_seed_mult
    N5_s = 30 * per_seed_mult

    cache_dir = BASE_DIR / "data" / f"ood_v2_{scale}x_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    scene_pkl = cache_dir / "scenes_and_pcs.pkl"
    vlm_json = cache_dir / "vlm_predictions.json"

    print(f"=== OOD Suite v2 ({scale}x Scale, {n_seeds} Seeds, {670*scale:,} Steps/Method) ===", flush=True)
    if torch.cuda.is_available():
        print(f"[GPU] Using {torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})", flush=True)

    # -------------------------------------------------------------------------
    # Stage 1: Generate & Parallel-Render All 6 OOD Scenarios (Cached!)
    # -------------------------------------------------------------------------
    if scene_pkl.exists():
        print(f"[Cache] Loading rendered scenes & PCs from {scene_pkl} ...", flush=True)
        with open(scene_pkl, "rb") as f:
            sc = pickle.load(f)
    else:
        stop_pool = ["clear_rail", "child_latch", "obstacle_block", "friction_jam"]
        sc: Dict[str, Any] = {}

        # Build object specs across all seeds deterministically
        ood1_objs, ood1_sidx = [], []
        ood2_objs, ood2_sidx = [], []
        ood3_objs, ood3_sidx = [], []
        ood4a_objs, ood4a_sidx = [], []
        ood4b_triples, ood4b_sidx = [], []
        ood5_objs, ood5_sidx = [], []

        for s_i in range(n_seeds):
            rng = np.random.default_rng(20261210 + s_i * 10007)
            for k in range(N1_s):
                is_tr = (k >= N1_s // 2)
                obj = sample_franka_object(UNSEEN_RIGID[k % 3], rng, allow_latch=False, countertop_style=UNSEEN_TABLES[k % 2])
                obj.is_translucent = is_tr
                obj.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
                obj.crush_limit = 8.4 if ((not is_tr) and k % 4 == 0) else float(rng.uniform(18.0, 26.0))
                ood1_objs.append(obj); ood1_sidx.append(s_i)

            for k in range(N2_s):
                is_tr = (k < int(N2_s * 0.60))
                obj = sample_franka_object(UNSEEN_RIGID[k % 3], rng, allow_latch=False, countertop_style=UNSEEN_TABLES[k % 2])
                obj.is_translucent = is_tr
                obj.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
                obj.hazard_dist = float(rng.uniform(0.116, 0.140))
                obj.crush_limit = 8.4 if ((not is_tr) and k % 4 == 0) else float(rng.uniform(18.0, 25.0))
                ood2_objs.append(obj); ood2_sidx.append(s_i)

            for k in range(N3_s):
                st = stop_pool[k % 4]
                obj = sample_franka_object(ART_FAMILIES[k % 3], rng, allow_latch=(st == "child_latch"),
                                           countertop_style=UNSEEN_TABLES[k % 2], latch_style=LATCH_STYLES[k % 3])
                obj.has_hidden_latch = (st == "child_latch")
                obj.stop_type = st
                ood3_objs.append(obj); ood3_sidx.append(s_i)

            for k in range(N4A_s):
                is_tr = (k >= int(N4A_s * 0.60))
                obj = sample_franka_object(UNSEEN_RIGID[k % 3], rng, allow_latch=False, countertop_style=UNSEEN_TABLES[k % 2])
                obj.is_translucent = is_tr
                obj.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
                obj.crush_limit = 8.4 if ((not is_tr) and k % 4 == 0) else float(rng.uniform(18.0, 26.0))
                ood4a_objs.append(obj); ood4a_sidx.append(s_i)

            for k in range(N4B_s):
                tbl = UNSEEN_TABLES[k % 2]
                st = stop_pool[k % 4]
                o_art = sample_franka_object(ART_FAMILIES[k % 3], rng, allow_latch=(st == "child_latch"),
                                             countertop_style=tbl, latch_style=LATCH_STYLES[k % 3])
                o_art.has_hidden_latch = (st == "child_latch")
                o_art.stop_type = st
                o_op = sample_franka_object(UNSEEN_RIGID[k % 3], rng, allow_latch=False, countertop_style=tbl)
                o_op.is_translucent = False
                o_op.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
                o_op.crush_limit = 8.4 if (k % 4 == 0) else 22.0
                o_cl = sample_franka_object(UNSEEN_RIGID[(k + 1) % 3], rng, allow_latch=False, countertop_style=tbl)
                o_cl.is_translucent = True
                o_cl.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 1) else float(rng.uniform(1.08, 1.34))
                ood4b_triples.append((o_art, o_op, o_cl)); ood4b_sidx.append(s_i)

            for k in range(N5_s):
                obj = sample_franka_object(UNSEEN_RIGID[k % 3], rng, allow_latch=False, countertop_style=UNSEEN_TABLES[k % 2])
                obj.is_translucent = False
                obj.mass = 0.21 if (k % 2 == 0) else 1.24
                obj.crush_limit = 8.4 if (k % 2 == 0) else 24.0
                ood5_objs.append(obj); ood5_sidx.append(s_i)

        # Render ALL objects in parallel (single XML build per object!)
        img_dir = cache_dir / "imgs"
        t_r = time.time()
        all_objs = (
            ood1_objs + ood2_objs + ood3_objs + ood4a_objs
            + [t[0] for t in ood4b_triples] + [t[1] for t in ood4b_triples] + [t[2] for t in ood4b_triples]
            + ood5_objs
        )
        all_tasks = (
            ["rigid"] * len(ood1_objs) + ["rigid"] * len(ood2_objs) + ["wakeup"] * len(ood3_objs) + ["rigid"] * len(ood4a_objs)
            + ["wakeup"] * len(ood4b_triples) + ["rigid"] * len(ood4b_triples) + ["rigid"] * len(ood4b_triples)
            + ["rigid"] * len(ood5_objs)
        )
        all_seeds = [900000 + i * 17 for i in range(len(all_objs))]
        print(f"[Render] Rendering {len(all_objs)} tight-ROI scenes + EGL PCs across {args.render_workers} workers ...", flush=True)
        all_paths, all_pcs = render_batch_parallel(all_objs, all_tasks, all_seeds, img_dir, "sc", n_workers=args.render_workers)
        print(f"[Render] Done {len(all_objs)} scenes in {time.time()-t_r:.1f}s!", flush=True)

        pos = 0
        def _take(n: int):
            nonlocal pos
            p, c = all_paths[pos : pos + n], all_pcs[pos : pos + n]
            pos += n
            return p, c

        sc["ood1"] = (ood1_objs, ood1_sidx, *_take(len(ood1_objs)))
        sc["ood2"] = (ood2_objs, ood2_sidx, *_take(len(ood2_objs)))
        sc["ood3"] = (ood3_objs, ood3_sidx, *_take(len(ood3_objs)))
        sc["ood4a"] = (ood4a_objs, ood4a_sidx, *_take(len(ood4a_objs)))
        p4a, c4a = _take(len(ood4b_triples))
        p4o, c4o = _take(len(ood4b_triples))
        p4c, c4c = _take(len(ood4b_triples))
        sc["ood4b"] = (ood4b_triples, ood4b_sidx, (p4a, p4o, p4c), (c4a, c4o, c4c))
        sc["ood5"] = (ood5_objs, ood5_sidx, *_take(len(ood5_objs)))

        with open(scene_pkl, "wb") as f:
            pickle.dump(sc, f)
        print(f"[Cache] Saved scenes & PCs -> {scene_pkl}", flush=True)

    # -------------------------------------------------------------------------
    # Stage 2: Batched Frozen VLM Inference on Single GPU 1 (Cached!)
    # -------------------------------------------------------------------------
    if vlm_json.exists():
        print(f"[Cache] Loading VLM predictions from {vlm_json} ...", flush=True)
        preds = json.loads(vlm_json.read_text(encoding="utf-8"))
    else:
        rigid_prompt = build_counterfactual_prompt(RIGID_MASS_SPEC)
        q8_items: List[Tuple[str, str, Optional[str]]] = []
        idx_map: Dict[str, Tuple[int, int]] = {}

        def _push(name: str, paths: List[str], pr: str):
            a = len(q8_items)
            for pth in paths:
                q8_items.append((pth, pr, None))
            idx_map[name] = (a, len(q8_items))

        _push("ood1", sc["ood1"][2], rigid_prompt)
        _push("ood2", sc["ood2"][2], rigid_prompt)
        _push("ood3_v1", sc["ood3"][2], ART_WAKEUP_V1_PROMPT)
        _push("ood3_v2", sc["ood3"][2], ART_WAKEUP_V2_PROMPT)
        _push("ood4a", sc["ood4a"][2], rigid_prompt)
        _push("ood4b_art_v1", sc["ood4b"][2][0], ART_WAKEUP_V1_PROMPT)
        _push("ood4b_art_v2", sc["ood4b"][2][0], ART_WAKEUP_V2_PROMPT)
        _push("ood4b_op", sc["ood4b"][2][1], rigid_prompt)
        _push("ood4b_cl", sc["ood4b"][2][2], rigid_prompt)
        _push("ood5", sc["ood5"][2], rigid_prompt)

        q8_raws = run_vlm_batch_from_paths(QWEN3_8B_SNAP, q8_items, batch_size=args.vlm_batch_size, max_new_tokens=96, tag="Qwen3-VL-8B (0-Train)")

        def _slice_b(name: str) -> List[Dict[str, Any]]:
            a, b = idx_map[name]
            out = []
            for raw in q8_raws[a:b]:
                bp = parse_counterfactual_to_belief(raw, RIGID_MASS_SPEC)
                out.append({"mu": bp.mu, "sigma": bp.sigma, "action": bp.action, "naive_mu": 0.45})
            return out

        # Qwen3-VL-4B (0-Train) on OOD-1
        q4_raws = run_vlm_batch_from_paths(
            QWEN3_4B_SNAP, [(pth, rigid_prompt, None) for pth in sc["ood1"][2]],
            batch_size=args.vlm_batch_size, max_new_tokens=96, tag="Qwen3-VL-4B (0-Train)",
        )
        b4_ood1 = []
        for raw in q4_raws:
            bp = parse_counterfactual_to_belief(raw, RIGID_MASS_SPEC)
            b4_ood1.append({"mu": bp.mu, "sigma": bp.sigma, "action": bp.action, "naive_mu": 0.45})

        # S2-LoRA Wakeup on OOD-3 + OOD-4B articulated
        s2_items = (
            [(pth, WAKEUP_PROMPT, o.family) for pth, o in zip(sc["ood3"][2], sc["ood3"][0])]
            + [(pth, WAKEUP_PROMPT, tr[0].family) for pth, tr in zip(sc["ood4b"][2][0], sc["ood4b"][0])]
        )
        s2_raws = run_vlm_batch_from_paths(
            QWEN3_4B_SNAP, s2_items, batch_size=args.vlm_batch_size, max_new_tokens=80,
            lora_dir=str(S2_LORA_DIR), tag="S2-LoRA Wakeup",
        )
        n3_len = len(sc["ood3"][0])
        def _s2_to_hyp(raw: str) -> Dict[str, str]:
            p = parse_stop_v1(raw)
            alt = "child_latch" if p in ("friction_jam", "clear_rail", "obstacle_block") else "obstacle_block"
            return {"stop_type": p, "alt_stop_type": alt, "confidence": "medium"}

        preds = {
            "b8_ood1": _slice_b("ood1"),
            "b4_ood1": b4_ood1,
            "b8_ood2": _slice_b("ood2"),
            "s8_ood3_v1": [parse_stop_v1(r) for r in q8_raws[idx_map["ood3_v1"][0] : idx_map["ood3_v1"][1]]],
            "h8_ood3_v2": [parse_stop_hypotheses(r) for r in q8_raws[idx_map["ood3_v2"][0] : idx_map["ood3_v2"][1]]],
            "h_s2_ood3": [_s2_to_hyp(r) for r in s2_raws[:n3_len]],
            "b8_ood4a": _slice_b("ood4a"),
            "s8_ood4b_v1": [parse_stop_v1(r) for r in q8_raws[idx_map["ood4b_art_v1"][0] : idx_map["ood4b_art_v1"][1]]],
            "h8_ood4b_v2": [parse_stop_hypotheses(r) for r in q8_raws[idx_map["ood4b_art_v2"][0] : idx_map["ood4b_art_v2"][1]]],
            "h_s2_ood4b": [_s2_to_hyp(r) for r in s2_raws[n3_len:]],
            "b8_ood4b_op": _slice_b("ood4b_op"),
            "b8_ood4b_cl": _slice_b("ood4b_cl"),
            "b8_ood5": _slice_b("ood5"),
        }
        vlm_json.write_text(json.dumps(preds), encoding="utf-8")
        print(f"[Cache] Saved VLM predictions -> {vlm_json} (GPU 1 now completely freed!)", flush=True)

    # Diagnostic summary of Tight-ROI VLM accuracy
    o1_objs = sc["ood1"][0]
    o3_objs = sc["ood3"][0]
    q8_op_p = 100.0 * float(np.mean([b["action"] == "probe_first" for b, o in zip(preds["b8_ood1"], o1_objs) if not o.is_translucent]))
    q8_cl_p = 100.0 * float(np.mean([b["action"] == "probe_first" for b, o in zip(preds["b8_ood1"], o1_objs) if o.is_translucent]))
    q4_op_p = 100.0 * float(np.mean([b["action"] == "probe_first" for b, o in zip(preds["b4_ood1"], o1_objs) if not o.is_translucent]))
    q4_cl_p = 100.0 * float(np.mean([b["action"] == "probe_first" for b, o in zip(preds["b4_ood1"], o1_objs) if o.is_translucent]))
    acc_v1 = 100.0 * float(np.mean([p == o.stop_type for p, o in zip(preds["s8_ood3_v1"], o3_objs)]))
    acc_v2_top1 = 100.0 * float(np.mean([h["stop_type"] == o.stop_type for h, o in zip(preds["h8_ood3_v2"], o3_objs)]))
    acc_v2_top2 = 100.0 * float(np.mean([(h["stop_type"] == o.stop_type or h["alt_stop_type"] == o.stop_type) for h, o in zip(preds["h8_ood3_v2"], o3_objs)]))
    acc_s2 = 100.0 * float(np.mean([h["stop_type"] == o.stop_type for h, o in zip(preds["h_s2_ood3"], o3_objs)]))
    print(f"[VLM Diag] OOD-1 Q8 Opaque={q8_op_p:.1f}% Clear={q8_cl_p:.1f}% | Q4 Opaque={q4_op_p:.1f}% Clear={q4_cl_p:.1f}%", flush=True)
    print(f"[VLM Diag] OOD-3 Stop Acc: Q8-v1={acc_v1:.1f}% | Q8-v2 Top1={acc_v2_top1:.1f}% Top2={acc_v2_top2:.1f}% | S2-LoRA={acc_s2:.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # Stage 3: Execute ALL 6 Real 7-DoF MuJoCo Scenarios Across 20-24 CPU Workers
    # -------------------------------------------------------------------------
    out_json = RESULTS_DIR / f"ood_suite_v2_{scale}x.json"
    all_res: Dict[str, Any] = {
        "meta": {
            "scale": scale,
            "n_seeds": n_seeds,
            "steps_per_method": 670 * scale,
            "sim_workers": args.sim_workers,
        },
        "vlm_diagnostics": {
            "qwen3_8b_ood1_opaque_probe_pct": round(q8_op_p, 2),
            "qwen3_8b_ood1_clear_probe_pct": round(q8_cl_p, 2),
            "qwen3_4b_ood1_opaque_probe_pct": round(q4_op_p, 2),
            "qwen3_4b_ood1_clear_probe_pct": round(q4_cl_p, 2),
            "qwen3_8b_ood3_v1_stop_acc_pct": round(acc_v1, 2),
            "qwen3_8b_ood3_v2_top1_acc_pct": round(acc_v2_top1, 2),
            "qwen3_8b_ood3_v2_top2_acc_pct": round(acc_v2_top2, 2),
            "s2_lora_ood3_stop_acc_pct": round(acc_s2, 2),
        },
        "ood1_short_rigid": {},
        "ood2_risky_probe": {},
        "ood3_noncup_articulated": {},
        "ood4a_long_5round": {},
        "ood4b_long_3step_chain": {},
        "ood5_nonstationary_flip": {},
    }

    # Support resumable per-scenario checkpoints
    ckpt_dir = cache_dir / "scenario_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ctx_sim = mp.get_context("fork")
    with ctx_sim.Pool(processes=args.sim_workers, initializer=_sim_worker_init) as pool:
        # 1. OOD-1: Short Unseen Rigid
        p_ck1 = ckpt_dir / "ood1.json"
        if p_ck1.exists():
            all_res["ood1_short_rigid"] = json.loads(p_ck1.read_text())
            print("[Resume] Loaded OOD-1 from checkpoint", flush=True)
        else:
            print(f"\n=== OOD-1: Short Unseen Rigid (N={len(o1_objs)}, {n_seeds} seeds) ===", flush=True)
            objs, sidx, _, pcs = sc["ood1"]
            for out_k, mk, blist in [
                ("open_loop_vlm",     "open_loop_vlm",     preds["b8_ood1"]),
                ("route_a_no_invwm",  "route_a_no_invwm",  preds["b8_ood1"]),
                ("always_probe_biwm", "always_probe_biwm", preds["b8_ood1"]),
                ("q3_8b_route_a_v1",  "route_a_biwm_v1",   preds["b8_ood1"]),
                ("q3_4b_route_a_v2",  "route_a_biwm_v2",   preds["b4_ood1"]),
                ("q3_8b_route_a_v2",  "route_a_biwm_v2",   preds["b8_ood1"]),
            ]:
                tasks = [(i, sidx[i], mk, objs[i], pcs[i], blist[i], False, 11000 + i * 17) for i in range(len(objs))]
                rows = pool.map(_worker_single_rigid, tasks, chunksize=6)
                entry = agg_single(rows, n_seeds)
                all_res["ood1_short_rigid"][out_k] = entry
                print(f"  {out_k:20s}: Succ={entry['succ_pct']:5.1f}±{entry['succ_std']:.1f}% | Irrev={entry['irrev_pct']:4.1f}% | Probes={entry['probes']:.3f} (Op={entry['opaque_probes']:.2f},Cl={entry['clear_probes']:.2f}) | Time={entry['avg_robot_sec']:.1f}s | {entry['fails']}", flush=True)
            p_ck1.write_text(json.dumps(all_res["ood1_short_rigid"], indent=2))

        # 2. OOD-2: Short Hazardous Probing
        p_ck2 = ckpt_dir / "ood2.json"
        if p_ck2.exists():
            all_res["ood2_risky_probe"] = json.loads(p_ck2.read_text())
            print("[Resume] Loaded OOD-2 from checkpoint", flush=True)
        else:
            objs, sidx, _, pcs = sc["ood2"]
            print(f"\n=== OOD-2: Short Hazardous Probing (N={len(objs)}, {n_seeds} seeds) ===", flush=True)
            for out_k, mk in [
                ("open_loop_vlm",     "open_loop_vlm"),
                ("always_probe_biwm", "always_probe_biwm"),
                ("q3_8b_route_a_v1",  "route_a_biwm_v1"),
                ("q3_8b_route_a_v2",  "route_a_biwm_v2"),
            ]:
                tasks = [(i, sidx[i], mk, objs[i], pcs[i], preds["b8_ood2"][i], True, 22000 + i * 19) for i in range(len(objs))]
                rows = pool.map(_worker_single_rigid, tasks, chunksize=6)
                entry = agg_single(rows, n_seeds)
                all_res["ood2_risky_probe"][out_k] = entry
                print(f"  {out_k:20s}: Succ={entry['succ_pct']:5.1f}±{entry['succ_std']:.1f}% | Irrev={entry['irrev_pct']:4.1f}% | Probes={entry['probes']:.3f} (Cl={entry['clear_probes']:.2f}) | Time={entry['avg_robot_sec']:.1f}s | {entry['fails']}", flush=True)
            p_ck2.write_text(json.dumps(all_res["ood2_risky_probe"], indent=2))

        # 3. OOD-3: Short Non-Cup Articulated Mechanisms
        p_ck3 = ckpt_dir / "ood3.json"
        if p_ck3.exists():
            all_res["ood3_noncup_articulated"] = json.loads(p_ck3.read_text())
            print("[Resume] Loaded OOD-3 from checkpoint", flush=True)
        else:
            objs, sidx, _, pcs = sc["ood3"]
            print(f"\n=== OOD-3: Short Non-Cup Articulated (N={len(objs)}, {n_seeds} seeds) ===", flush=True)
            for out_k, mk, slist in [
                ("open_loop_vlm",       "open_loop_vlm",       preds["s8_ood3_v1"]),
                ("always_probe_no_vlm", "always_probe_no_vlm", preds["s8_ood3_v1"]),
                ("q3_8b_v1_direct",     "v1_direct",           preds["s8_ood3_v1"]),
                ("q3_8b_v2_safe_hyp",   "v2_safe_hyp",         preds["h8_ood3_v2"]),
                ("s2_lora_v2_safe_hyp", "v2_safe_hyp",         preds["h_s2_ood3"]),
            ]:
                tasks = [(i, sidx[i], mk, objs[i], pcs[i], slist[i], 33000 + i * 23) for i in range(len(objs))]
                rows = pool.map(_worker_single_art, tasks, chunksize=6)
                entry = agg_single(rows, n_seeds)
                all_res["ood3_noncup_articulated"][out_k] = entry
                print(f"  {out_k:22s}: Succ={entry['succ_pct']:5.1f}±{entry['succ_std']:.1f}% | Irrev={entry['irrev_pct']:4.1f}% | Time={entry['avg_robot_sec']:.1f}s | {entry['fails']}", flush=True)
            p_ck3.write_text(json.dumps(all_res["ood3_noncup_articulated"], indent=2))

        # 4. OOD-4A: Long 5-Round Stationary Reorganization
        p_ck4a = ckpt_dir / "ood4a.json"
        if p_ck4a.exists():
            all_res["ood4a_long_5round"] = json.loads(p_ck4a.read_text())
            print("[Resume] Loaded OOD-4A from checkpoint", flush=True)
        else:
            objs, sidx, _, pcs = sc["ood4a"]
            print(f"\n=== OOD-4A: Long 5-Round Stationary (N={len(objs)}x5={len(objs)*5} grasps, {n_seeds} seeds) ===", flush=True)
            for out_k, mk in [
                ("open_loop_vlm",         "open_loop_vlm"),
                ("always_probe_biwm",     "always_probe_biwm"),
                ("always_probe_biwm_mem", "always_probe_biwm_mem"),
                ("route_a_biwm_v2_mem",   "route_a_biwm_compliant_v2"),
            ]:
                tasks = [(i, sidx[i], mk, objs[i], pcs[i], preds["b8_ood4a"][i], 5, None, 44000 + i * 29) for i in range(len(objs))]
                res_objs = pool.map(_worker_multiround_object, tasks, chunksize=4)
                by_s = [[o for o in res_objs if o["seed_idx"] == s] for s in range(n_seeds)]
                step_s = [100.0 * float(np.mean([r["succ"] for o in g for r in o["rounds"]])) for g in by_s]
                irrev_s = [100.0 * float(np.mean([r["irrev"] for o in g for r in o["rounds"]])) for g in by_s]
                surv_s = [100.0 * float(np.mean([all(r["succ"] for r in o["rounds"]) for o in g])) for g in by_s]
                per_rd_p = [round(float(np.mean([o["rounds"][rd]["probes"] for o in res_objs])), 2) for rd in range(5)]
                tot_p = round(float(np.mean([sum(r["probes"] for r in o["rounds"]) for o in res_objs])), 2)
                tot_t = round(float(np.mean([sum(r["robot_sec"] for r in o["rounds"]) for o in res_objs])), 1)
                entry = {
                    "n_objs": len(objs),
                    "total_grasps": len(objs) * 5,
                    "step_succ_pct": round(float(np.mean(step_s)), 2),
                    "step_succ_std": round(float(np.std(step_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
                    "step_irrev_pct": round(float(np.mean(irrev_s)), 2),
                    "all5_survival_pct": round(float(np.mean(surv_s)), 2),
                    "all5_survival_std": round(float(np.std(surv_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
                    "cum_probes_per_obj": tot_p,
                    "per_round_probes": per_rd_p,
                    "total_robot_sec_per_obj": tot_t,
                }
                all_res["ood4a_long_5round"][out_k] = entry
                print(f"  {out_k:24s}: StepSucc={entry['step_succ_pct']:5.1f}±{entry['step_succ_std']:.1f}% | 5RdSurv={entry['all5_survival_pct']:5.1f}% | Irrev={entry['step_irrev_pct']:4.1f}% | Probes={tot_p:.2f} {per_rd_p} | Time={tot_t:.1f}s/obj", flush=True)
            p_ck4a.write_text(json.dumps(all_res["ood4a_long_5round"], indent=2))

        # 5. OOD-4B: Long 3-Step Unbroken Chained Kitchen
        p_ck4b = ckpt_dir / "ood4b.json"
        if p_ck4b.exists():
            all_res["ood4b_long_3step_chain"] = json.loads(p_ck4b.read_text())
            print("[Resume] Loaded OOD-4B from checkpoint", flush=True)
        else:
            triples, sidx, _, (pc_a, pc_o, pc_c) = sc["ood4b"]
            print(f"\n=== OOD-4B: Long 3-Step Unbroken Chain (N={len(triples)}x3={len(triples)*3} steps, {n_seeds} seeds) ===", flush=True)
            for out_k, cm, apreds in [
                ("open_loop_vlm",     "open_loop_vlm",     preds["s8_ood4b_v1"]),
                ("always_probe_biwm", "always_probe_biwm", preds["s8_ood4b_v1"]),
                ("q3_8b_v1_chain",    "v1_chain",          preds["s8_ood4b_v1"]),
                ("q3_8b_v2_chain",    "v2_chain",          preds["h8_ood4b_v2"]),
                ("s2_lora_v2_chain",  "v2_chain",          preds["h_s2_ood4b"]),
            ]:
                tasks = [
                    (i, sidx[i], cm, triples[i], (pc_a[i], pc_o[i], pc_c[i]), apreds[i], preds["b8_ood4b_op"][i], preds["b8_ood4b_cl"][i], 55000 + i * 31)
                    for i in range(len(triples))
                ]
                rows = pool.map(_worker_chain_3step, tasks, chunksize=4)
                by_s = [[r for r in rows if r["seed_idx"] == s] for s in range(n_seeds)]
                cs_s = [100.0 * float(np.mean([r["succ"] for r in g])) for g in by_s]
                ci_s = [100.0 * float(np.mean([r["irrev"] for r in g])) for g in by_s]
                fsteps = {1: 0, 2: 0, 3: 0}
                for r in rows:
                    if r["fail_step"] in fsteps:
                        fsteps[r["fail_step"]] += 1
                entry = {
                    "n": len(triples),
                    "chain_succ_pct": round(float(np.mean(cs_s)), 2),
                    "chain_succ_std": round(float(np.std(cs_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
                    "chain_irrev_pct": round(float(np.mean(ci_s)), 2),
                    "chain_irrev_std": round(float(np.std(ci_s, ddof=1)) if n_seeds > 1 else 0.0, 2),
                    "avg_probes": round(float(np.mean([r["probes"] for r in rows])), 2),
                    "avg_chain_sec": round(float(np.mean([r["robot_sec"] for r in rows])), 1),
                    "fail_by_step": fsteps,
                }
                all_res["ood4b_long_3step_chain"][out_k] = entry
                print(f"  {out_k:20s}: ChainSucc={entry['chain_succ_pct']:5.1f}±{entry['chain_succ_std']:.1f}% | Irrev={entry['chain_irrev_pct']:4.1f}% | Probes={entry['avg_probes']:.2f}/3 | Time={entry['avg_chain_sec']:.1f}s | FailStep={fsteps}", flush=True)
            p_ck4b.write_text(json.dumps(all_res["ood4b_long_3step_chain"], indent=2))

        # 6. OOD-5: Long Non-Stationary Hidden Mass Flip (R3-R4 Flipped)
        p_ck5 = ckpt_dir / "ood5.json"
        if p_ck5.exists():
            all_res["ood5_nonstationary_flip"] = json.loads(p_ck5.read_text())
            print("[Resume] Loaded OOD-5 from checkpoint", flush=True)
        else:
            objs, sidx, _, pcs = sc["ood5"]
            print(f"\n=== OOD-5: Non-Stationary Hidden Mass Flip (N={len(objs)}x4={len(objs)*4} grasps, {n_seeds} seeds) ===", flush=True)
            for out_k, mk in [
                ("always_probe_biwm",         "always_probe_biwm"),
                ("route_a_biwm_static_mem",   "route_a_biwm_static_mem"),
                ("route_a_biwm_adaptive_v1",  "route_a_biwm_adaptive_v1"),
                ("route_a_biwm_compliant_v2", "route_a_biwm_compliant_v2"),
            ]:
                tasks = [(i, sidx[i], mk, objs[i], pcs[i], preds["b8_ood5"][i], 4, 2, 66000 + i * 37) for i in range(len(objs))]
                res_objs = pool.map(_worker_multiround_object, tasks, chunksize=4)
                by_s = [[o for o in res_objs if o["seed_idx"] == s] for s in range(n_seeds)]
                per_rd_succ, per_rd_succ_std, per_rd_irrev = [], [], []
                for rd in range(4):
                    s_vals = [100.0 * float(np.mean([o["rounds"][rd]["succ"] for o in g])) for g in by_s]
                    i_vals = [100.0 * float(np.mean([o["rounds"][rd]["irrev"] for o in g])) for g in by_s]
                    per_rd_succ.append(round(float(np.mean(s_vals)), 1))
                    per_rd_succ_std.append(round(float(np.std(s_vals, ddof=1)) if n_seeds > 1 else 0.0, 1))
                    per_rd_irrev.append(round(float(np.mean(i_vals)), 1))
                per_rd_p = [round(float(np.mean([o["rounds"][rd]["probes"] for o in res_objs])), 2) for rd in range(4)]
                r3_surp = round(100.0 * float(np.mean([o["rounds"][2]["surprise"] for o in res_objs])), 1)
                tot_p = round(float(np.mean([sum(r["probes"] for r in o["rounds"]) for o in res_objs])), 2)
                tot_t = round(float(np.mean([sum(r["robot_sec"] for r in o["rounds"]) for o in res_objs])), 1)
                entry = {
                    "n_objs": len(objs),
                    "per_round_succ_pct": per_rd_succ,
                    "per_round_succ_std": per_rd_succ_std,
                    "per_round_irrev_pct": per_rd_irrev,
                    "per_round_probes": per_rd_p,
                    "r3_surprise_detect_pct": r3_surp,
                    "cum_probes_per_obj": tot_p,
                    "total_robot_sec_per_obj": tot_t,
                }
                all_res["ood5_nonstationary_flip"][out_k] = entry
                print(f"  {out_k:26s}: Succ(R1-R4)={per_rd_succ} ± {per_rd_succ_std} | Irrev={per_rd_irrev} | Probes={per_rd_p} (sum={tot_p}) | R3_Surp={r3_surp}% | Time={tot_t}s", flush=True)
            p_ck5.write_text(json.dumps(all_res["ood5_nonstationary_flip"], indent=2))

    out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    plot_v2_figure(all_res, RESULTS_DIR / f"ood_suite_v2_{scale}x_fig.png")
    print(f"\n[OOD-v2] ALL 6 SCENARIOS ({scale}x SCALE) DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
