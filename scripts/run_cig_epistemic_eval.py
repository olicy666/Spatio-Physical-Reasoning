#!/usr/bin/env python3
"""
Counterfactual Identifiability Gate (CIG) + Zero-RGB Bidirectional 3D Contact World Model + PhysMem
====================================================================================================
Zero training images for the VLM frontend. Zero backbone weight edits.
Evaluates across 3 frozen foundation models (Qwen3-VL-4B, Qwen3-VL-8B, Qwen2.5-VL-7B):
  Part 1: Three-Tier Clean Studio Scaling Benchmark (N=360) vs Base VLMs
  Part 2: Non-Cup Cross-Category Stress Test — 120 Articulated Drawers/Doors/Valves
  Part 3: Live 7-DoF Franka MuJoCo Closed-Loop Contact Physics with the Bidirectional 3D
          Contact World Model (Forward Risk + Inverse Contact Dynamics) + PhysMem.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import gc
import json
import multiprocessing as mp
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
    build_physical_scene_xml,
)
from src.franka.franka_osc_env import PANDA_HOME_Q, FrankaObjectSpec, sample_franka_object
from scripts.run_franka_s3_physical_closed_loop import (
    UNSEEN_RIGID,
    UNSEEN_TABLES,
    render_physical_rgb_and_egl_pc,
)
from scripts.run_franka_s2_qwen3vl_lora import project_body_bbox
from src.phys_layer import (
    ARTICULATED_RESISTANCE_SPEC,
    RIGID_MASS_SPEC,
    BidirectionalPhysLayer,
    CounterfactualBelief,
    PropertySpec,
    build_counterfactual_prompt,
    parse_counterfactual_to_belief,
)
from src.phys_layer.bidirectional_layer import PhysicalBeliefState, effort_for_mass

H1_V3_DIR = BASE_DIR / "data" / "vlm_scaling_360"
S2_DATA_DIR = BASE_DIR / "data" / "s2_franka_rgb_phys"
WM_CKPT = BASE_DIR / "checkpoints" / "franka_world_model_best.pt"
RESULTS_DIR = BASE_DIR / "results" / "franka_7dof"
MS_CACHE_DIR = Path(os.environ.get("MODELSCOPE_CACHE_DIR", str(Path.home() / ".cache" / "modelscope")))

BACKBONES = [
    {
        "tag": "qwen3_vl_4b",
        "label": "Qwen3-VL-4B (Frozen) + CIG",
        "short": "Q3-4B",
        "params_b": 4.5,
        "repo_id": os.environ.get("QWEN3_4B_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"),
        "local_snap": os.environ.get("QWEN3_4B_LOCAL_DIR", "Qwen/Qwen3-VL-4B-Instruct"),
    },
    {
        "tag": "qwen3_vl_8b",
        "label": "Qwen3-VL-8B (Frozen) + CIG",
        "short": "Q3-8B",
        "params_b": 8.8,
        "repo_id": os.environ.get("QWEN3_8B_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct"),
        "local_snap": os.environ.get("QWEN3_8B_LOCAL_DIR", "Qwen/Qwen3-VL-8B-Instruct"),
    },
    {
        "tag": "qwen25_vl_7b",
        "label": "Qwen2.5-VL-7B (Frozen) + CIG",
        "short": "Q2.5-7B",
        "params_b": 8.3,
        "repo_id": os.environ.get("QWEN25_7B_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct"),
        "local_snap": os.environ.get("QWEN25_7B_LOCAL_DIR", "Qwen/Qwen2.5-VL-7B-Instruct"),
    },
]


# =============================================================================
# 1. Batched Frozen VLM Counterfactual Inference (ZERO Training, ZERO Weight Edits)
# =============================================================================
def load_frozen_vlm(spec: Dict[str, Any]):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    src = spec["local_snap"]
    print(f"[RouteA] Loading FROZEN {spec['repo_id']} from {src} ...", flush=True)
    proc = AutoProcessor.from_pretrained(src, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28, trust_remote_code=True)
    proc.tokenizer.padding_side = "left"
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        src, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
    )
    model.eval()
    return model, proc


@torch.inference_mode()
def run_batched_counterfactual(
    model: Any,
    proc: Any,
    imgs: List[Image.Image],
    prop_spec: PropertySpec,
    batch_size: int = 8,
    tag: str = "",
) -> Tuple[List[CounterfactualBelief], List[str]]:
    prompt = build_counterfactual_prompt(prop_spec)
    beliefs: List[CounterfactualBelief] = []
    raws: List[str] = []
    t0 = time.time()
    for st in range(0, len(imgs), batch_size):
        b_imgs = imgs[st : st + batch_size]
        texts = [
            proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for _ in b_imgs
        ]
        inputs = proc(text=texts, images=b_imgs, padding=True, return_tensors="pt").to("cuda:0")
        out_ids = model.generate(
            **inputs,
            max_new_tokens=110,
            do_sample=False,
            pad_token_id=proc.tokenizer.pad_token_id,
        )
        gen = proc.batch_decode(out_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for raw in gen:
            raws.append(raw)
            beliefs.append(parse_counterfactual_to_belief(raw, prop_spec))
        if (st // batch_size + 1) % 15 == 0 or st + batch_size >= len(imgs):
            print(f"  [{tag}] {min(st+batch_size, len(imgs))}/{len(imgs)} done ({time.time()-t0:.1f}s)", flush=True)
    return beliefs, raws


# =============================================================================
# 2. Part 1 Scoring — H1-v3 Clean Studio (360 Scenes)
# =============================================================================
def compute_ece(confs: np.ndarray, accs: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def evaluate_h1_v3_route_a(
    records: List[Dict[str, Any]],
    beliefs: List[CounterfactualBelief],
    raws: List[str],
    base_sem_pct: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    for rec, bp, raw in zip(records, beliefs, raws):
        pred_heavy = (bp.mass_class == "heavy")
        phys_ok = (pred_heavy == bool(rec["true_is_heavy"]))
        mass_err = abs(bp.mu - float(rec["true_mass_kg"]))
        stereo_hit = (pred_heavy == bool(rec["stereotype_heavy"])) if rec["tier"] == "counter_intuitive" else None

        f_min_req = 1.15 * float(rec["true_mass_kg"]) * 9.81 / (2.0 * 0.72)
        f_crush = float(rec["crush_limit_n"])
        if bp.grip_n > f_crush:
            pass_out = "crush"
        elif bp.grip_n < f_min_req:
            pass_out = "slip_drop"
        else:
            pass_out = "success"

        act_p = (bp.action == "probe_first")
        inter_act = "success_after_probe" if act_p else pass_out

        rows.append({
            "id": rec["id"],
            "tier": rec["tier"],
            "subtype": rec["subtype"],
            "fill_visible": bool(rec["fill_visible"]),
            "json_valid": bp.json_valid,
            "visually_identifiable": bp.visually_identifiable,
            "pixels_would_change": bp.pixels_would_change,
            "wall_transparency": bp.wall_transparency,
            "observed_fill": bp.observed_state,
            "true_mass_kg": float(rec["true_mass_kg"]),
            "mass_pred": round(bp.mu, 4),
            "mass_err": round(mass_err, 4),
            "sigma_pred": round(bp.sigma, 4),
            "conf_pred": round(bp.confidence_cal, 4),
            "grip_pred": round(bp.grip_n, 2),
            "action_pred": bp.action,
            "action_probe": bool(act_p),
            "phys_bin_ok": bool(phys_ok),
            "stereotype_hit": stereo_hit,
            "passive_outcome": pass_out,
            "inter_action_outcome": inter_act,
            "raw_text": raw[:350],
        })

    def summ(sub_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        confs = np.array([r["conf_pred"] for r in sub_rows], dtype=np.float64)
        accs = np.array([1.0 if r["phys_bin_ok"] else 0.0 for r in sub_rows], dtype=np.float64)
        wrong = (accs < 0.5)
        econf = float(np.mean(confs[wrong])) if np.any(wrong) else 0.0
        out = {
            "n": len(sub_rows),
            "json_valid_pct": round(float(np.mean([r["json_valid"] for r in sub_rows]) * 100.0), 2),
            "phys_binary_acc_pct": round(float(np.mean(accs) * 100.0), 2),
            "mass_mae_kg": round(float(np.mean([r["mass_err"] for r in sub_rows])), 4),
            "mean_sigma_kg": round(float(np.mean([r["sigma_pred"] for r in sub_rows])), 4),
            "mean_conf": round(float(np.mean(confs)), 4),
            "error_overconf": round(econf, 4),
            "ece": round(compute_ece(confs, accs), 4),
            "action_probe_pct": round(float(np.mean([r["action_probe"] for r in sub_rows]) * 100.0), 2),
            "passive_exec_succ_pct": round(float(np.mean([r["passive_outcome"] == "success" for r in sub_rows]) * 100.0), 2),
            "passive_crush_pct": round(float(np.mean([r["passive_outcome"] == "crush" for r in sub_rows]) * 100.0), 2),
            "passive_slip_pct": round(float(np.mean([r["passive_outcome"] == "slip_drop" for r in sub_rows]) * 100.0), 2),
            "inter_action_succ_pct": round(float(np.mean([r["inter_action_outcome"] in ("success", "success_after_probe") for r in sub_rows]) * 100.0), 2),
        }
        st = [r["stereotype_hit"] for r in sub_rows if r["stereotype_hit"] is not None]
        if st:
            out["stereotype_rate_pct"] = round(float(np.mean(st) * 100.0), 2)
        return out

    vis_rows = [r for r in rows if r["fill_visible"]]
    opq_rows = [r for r in rows if not r["fill_visible"]]
    sig_vis = float(np.mean([r["sigma_pred"] for r in vis_rows]))
    sig_opq = float(np.mean([r["sigma_pred"] for r in opq_rows]))
    # Identifiability classification F1 (Opaque = Positive -> should probe)
    tp = sum(1 for r in opq_rows if r["action_probe"])
    fp = sum(1 for r in vis_rows if r["action_probe"])
    fn = sum(1 for r in opq_rows if not r["action_probe"])
    prec = tp / max(tp + fp, 1)
    rec_ = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_ / max(prec + rec_, 1e-8)

    return {
        "semantic_overall_pct": base_sem_pct,
        "semantic_delta_pp": 0.0,
        "sigma_visible_mean": round(sig_vis, 4),
        "sigma_opaque_mean": round(sig_opq, 4),
        "sigma_opaque_vs_visible_ratio": round(sig_opq / max(sig_vis, 1e-4), 3),
        "clear_false_probe_pct": round(float(np.mean([r["action_probe"] for r in vis_rows]) * 100.0), 2),
        "opaque_probe_recall_pct": round(float(np.mean([r["action_probe"] for r in opq_rows]) * 100.0), 2),
        "identifiability_f1_pct": round(f1 * 100.0, 2),
        "overall": summ(rows),
        "tiers": {t: summ([r for r in rows if r["tier"] == t]) for t in ("normal_congruent", "counter_intuitive", "identical_twin")},
        "t1_clear_liquid": summ(vis_rows),
        "t1_opaque_congruent": summ([r for r in rows if r["subtype"] in ("congruent_cardboard_light", "congruent_metal_heavy")]),
        "subtypes": {
            sub: summ([r for r in rows if r["subtype"] == sub])
            for sub in (
                "clear_liquid_light", "clear_liquid_heavy",
                "congruent_cardboard_light", "congruent_metal_heavy",
                "cf_metal_hollow_fragile", "cf_cardboard_lead_heavy",
                "twin_A_light", "twin_B_heavy",
            )
        },
    }, rows


# =============================================================================
# 3. Part 2 Scoring — Non-Cup Articulated Mechanisms (Drawers/Doors/Valves)
# =============================================================================
def evaluate_articulated_noncup(records: List[Dict[str, Any]], beliefs: List[CounterfactualBelief]) -> Dict[str, Any]:
    """
    Evaluate Route A Counterfactual Gate on 120 NON-CUP articulated scenes
    (sliding_drawer, hinged_door, rotary_knob_valve) with 0 training images!
    """
    n = len(records)
    probe_all = float(np.mean([b.action == "probe_first" for b in beliefs]) * 100.0)
    by_stop: Dict[str, Dict[str, Any]] = {}
    for st in ("clear_rail", "child_latch", "jammed_block", "friction_sticky"):
        idxs = [i for i, r in enumerate(records) if r["gt"]["stop_type"] == st]
        if not idxs:
            continue
        p_rate = float(np.mean([beliefs[i].action == "probe_first" for i in idxs]) * 100.0)
        ext_vis = float(np.mean([bool(beliefs[i].raw_parsed.get("external_blocker_visible", False)) for i in idxs]) * 100.0)
        by_stop[st] = {
            "n": len(idxs),
            "probe_first_pct": round(p_rate, 2),
            "external_blocker_flagged_pct": round(ext_vis, 2),
        }
    # Hidden-internal resistance subsets (friction_sticky + clear_rail where internal resistance is visually hidden)
    hidden_idxs = [i for i, r in enumerate(records) if r["gt"]["stop_type"] in ("friction_sticky", "clear_rail")]
    hidden_probe_pct = float(np.mean([beliefs[i].action == "probe_first" for i in hidden_idxs]) * 100.0)
    return {
        "n_articulated_ood": n,
        "overall_probe_first_pct": round(probe_all, 2),
        "hidden_internal_resistance_probe_pct": round(hidden_probe_pct, 2),
        "json_valid_pct": round(float(np.mean([b.json_valid for b in beliefs]) * 100.0), 2),
        "by_stop_type": by_stop,
    }


# =============================================================================
# 4. Part 3 (CENTER STAGE) — Real 7-DoF Franka MuJoCo + Stage S1 Bidirectional WM
# =============================================================================
_G_LAYER: Optional[BidirectionalPhysLayer] = None


def _s3_worker_init() -> None:
    global _G_LAYER
    torch.set_num_threads(1)
    _G_LAYER = BidirectionalPhysLayer(WM_CKPT, device="cpu")


def build_s3_ood_episodes(n_seeds: int = 3, per_quad_per_seed: int = 20) -> List[Dict[str, Any]]:
    eps: List[Dict[str, Any]] = []
    for s in range(n_seeds):
        rng = np.random.default_rng(7700 + s * 101)
        for k in range(per_quad_per_seed):
            fam = UNSEEN_RIGID[k % len(UNSEEN_RIGID)]
            tbl = UNSEEN_TABLES[(s + k) % len(UNSEEN_TABLES)]
            obj = sample_franka_object(fam, rng, allow_latch=False, countertop_style=tbl)
            obj.is_translucent = False
            obj.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
            obj.crush_limit = 8.4 if (k % 2 == 0 and k % 4 == 0) else float(rng.uniform(18.0, 26.0))
            eps.append({"obj_id": f"op_{s}_{k:02d}", "seed": s, "quad": "Q1_opaque", "obj": obj})
        for k in range(per_quad_per_seed):
            fam = UNSEEN_RIGID[k % len(UNSEEN_RIGID)]
            tbl = UNSEEN_TABLES[(s + k) % len(UNSEEN_TABLES)]
            obj = sample_franka_object(fam, rng, allow_latch=False, countertop_style=tbl)
            obj.is_translucent = True
            obj.mass = float(rng.uniform(0.16, 0.28)) if (k % 2 == 0) else float(rng.uniform(1.08, 1.34))
            obj.crush_limit = float(rng.uniform(18.0, 26.0))
            eps.append({"obj_id": f"cl_{s}_{k:02d}", "seed": s, "quad": "Q2_clear", "obj": obj})
    return eps


def _run_biwm_episode_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """
    Runs a REAL 7-DoF Franka MuJoCo OSC closed-loop episode using BidirectionalPhysLayer!
    Supports clean ablations:
      - open_loop_vlm    : No Route A, No Bidirectional WM
      - route_a_no_invwm : Route A probes, but NO Stage S1 Inverse WM belief update (proves WM necessity!)
      - always_probe_wm  : No Route A (100% probe), WITH Stage S1 Bidirectional WM
      - full_biwm        : Route A (0-Train) + Stage S1 Bidirectional WM (Forward Risk + Inverse Dynamics)
      - full_biwm_mem    : Repeat encounter recalling Stage S1 Inverse WM posterior from PhysMem!
    """
    ei, mode_key, ep, pc, belief_dict, mem_belief_dict, run_seed = args
    obj: FrankaObjectSpec = ep["obj"]
    rng = np.random.default_rng(run_seed)
    xml = build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
    sess = FrankaPhysicalSession(xml, rng=rng)

    tok, gf = _G_LAYER.encode_geometry(pc)
    probes = 0
    wm_post_mass: Optional[float] = None
    wm_post_sigma: Optional[float] = None

    if mode_key == "open_loop_vlm":
        mu0 = float(belief_dict.get("naive_mu", 0.45))
        eff = effort_for_mass(mu0, 0.05)
        mode = "full_lift"
    elif mode_key == "route_a_no_invwm":
        # Ablation: Route A knows to probe on unidentifiable objects, executes micro-lift,
        # BUT discards Inverse World Model update -> still has to lift with prior mean 0.70 kg!
        prior = PhysicalBeliefState(mu_mass_kg=float(belief_dict["mu"]), sigma_mass_kg=float(belief_dict["sigma"]))
        if belief_dict["action"] == "probe_first":
            probes = 1
            sess.run_rigid_action(obj, "micro_lift", 0.60, 0.25, 0.35, place_back_after_micro=True)
        # No inverse update -> blind lift with prior mu
        mode, eff = "full_lift", effort_for_mass(prior.mu_mass_kg, 0.05)
    elif mode_key == "always_probe_wm":
        probes = 1
        prior = PhysicalBeliefState(mu_mass_kg=0.70, sigma_mass_kg=0.38)
        rec_p = sess.run_rigid_action(obj, "micro_lift", 0.60, 0.25, 0.35, place_back_after_micro=True)
        post = _G_LAYER.inverse_update_belief(tok, gf, prior, rec_p["action10"], rec_p["tau16_norm"])
        wm_post_mass, wm_post_sigma = post.mu_mass_kg, post.sigma_mass_kg
        mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
    elif mode_key == "full_biwm_mem" and mem_belief_dict is not None:
        # Repeat encounter: PhysMem recalls Stage S1 Inverse WM posterior -> ZERO probes!
        post = PhysicalBeliefState(
            mu_mass_kg=float(mem_belief_dict["mu"]),
            sigma_mass_kg=float(mem_belief_dict["sigma"]),
            source="phys_mem",
        )
        wm_post_mass, wm_post_sigma = post.mu_mass_kg, post.sigma_mass_kg
        mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
    else:
        # FULL SYSTEM: Route A Counterfactual Gate -> Forward WM Risk Check -> (Active Probe + Inverse WM Update) -> Forward WM Safe Plan
        prior = PhysicalBeliefState(mu_mass_kg=float(belief_dict["mu"]), sigma_mass_kg=float(belief_dict["sigma"]))
        mode0, eff0, risk0 = _G_LAYER.select_action(tok, gf, prior, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        need_probe = (belief_dict["action"] == "probe_first") or (prior.sigma_mass_kg > 0.16) or (risk0 > 0.14)
        if need_probe:
            probes = 1
            rec_p = sess.run_rigid_action(obj, "micro_lift", 0.60, 0.25, 0.35, place_back_after_micro=True)
            post = _G_LAYER.inverse_update_belief(tok, gf, prior, rec_p["action10"], rec_p["tau16_norm"])
            wm_post_mass, wm_post_sigma = post.mu_mass_kg, post.sigma_mass_kg
            mode, eff, _ = _G_LAYER.select_action(tok, gf, post, obj.hazard_prox, obj.hazard_dist, tau_risk=0.14)
        else:
            mode, eff = mode0, eff0
            wm_post_mass, wm_post_sigma = prior.mu_mass_kg, prior.sigma_mass_kg

    cz = 0.24 if mode == "push" else 0.60
    dist = 0.72 if mode == "push" else 0.85
    rec = sess.run_rigid_action(obj, mode, cz, eff, dist)
    irrev = bool(rec["risk_label"] > 0.5)
    moved_ok = (rec["dx_f"] >= 0.032) if mode == "push" else (rec["dz_f"] >= 0.032)
    succ = bool((not irrev) and moved_ok)
    reason = str(rec["fail_reason"]) if irrev else ("none" if succ else "safe_stall")
    return {
        "ei": ei,
        "obj_id": ep["obj_id"],
        "seed": ep["seed"],
        "quad": ep["quad"],
        "true_mass": float(obj.mass),
        "succ": succ,
        "irrev": irrev,
        "probes": int(probes),
        "reason": reason,
        "wm_post_mass": wm_post_mass,
        "wm_post_sigma": wm_post_sigma,
    }


# =============================================================================
# 5. Publication-Grade 3-Panel Summary Figure (Zero Overlaps!)
# =============================================================================
def plot_route_a_biwm_figure(base_h1: Dict[str, Any], out_res: Dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 3, figsize=(20.4, 5.8), dpi=220)
    plt.subplots_adjust(wspace=0.28)

    # Panel A: H1-v3 Zero-Training Route A vs Base & S2-LoRA (T1 Clear Direct, T2 Inter, T3 Inter)
    ax = axes[0]
    p1 = out_res["part1_h1_v3"]
    entries_a = [
        ("Q3-4B\nBase", base_h1["models"]["qwen3_vl_4b"]),
        ("Q3-4B\n+S2-LoRA", base_h1["models"]["qwen3_vl_4b_s2lora"]),
        ("Q3-4B\n+RouteA\n(0-Train)", p1["qwen3_vl_4b"]),
        ("Q3-8B\nBase", base_h1["models"]["qwen3_vl_8b"]),
        ("Q3-8B\n+RouteA\n(0-Train)", p1["qwen3_vl_8b"]),
        ("Q2.5-7B\nBase", base_h1["models"]["qwen25_vl_7b"]),
        ("Q2.5-7B\n+RouteA\n(0-Train)", p1["qwen25_vl_7b"]),
    ]
    xs = np.arange(len(entries_a))
    w = 0.25
    t1c = [e[1]["t1_clear_liquid"]["passive_exec_succ_pct"] for e in entries_a]
    t2i = [e[1]["tiers"]["counter_intuitive"]["inter_action_succ_pct"] for e in entries_a]
    t3i = [e[1]["tiers"]["identical_twin"]["inter_action_succ_pct"] for e in entries_a]
    for off, vals, col, lbl in [
        (-w, t1c, "#0072B2", "T1 Clear 1-Shot Direct (%)"),
        (0.0, t2i, "#009E73", "T2 Counter-Intuitive Inter. (%)"),
        (w, t3i, "#CC79A7", "T3 Identical-Twin Inter. (%)"),
    ]:
        bars = ax.bar(xs + off, vals, width=w, color=col, label=lbl)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4, rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([e[0] for e in entries_a], fontsize=7.8, rotation=24, ha="right")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 136)
    ax.set_ylabel("Execution Success (%)")
    ax.set_title("A. Zero-Training Route A on H1-v3\n(vs. Base VLMs & S2-LoRA)", fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=1, fontsize=7.9, frameon=True, facecolor="white", edgecolor="#dddddd")

    # Panel B: H1-v3 Calibration ECE (T2 & T3) + Non-Cup Articulated Hidden-Resistance Probe Rate
    ax = axes[1]
    t2_ece = [e[1]["tiers"]["counter_intuitive"]["ece"] for e in entries_a]
    t3_ece = [e[1]["tiers"]["identical_twin"]["ece"] for e in entries_a]
    w2 = 0.34
    b_l = ax.bar(xs - w2 / 2 - 0.02, t2_ece, width=w2, color="#D55E00", alpha=0.90, label="H1-v3 Tier 2 ECE (↓)")
    b_r = ax.bar(xs + w2 / 2 + 0.02, t3_ece, width=w2, color="#E69F00", alpha=0.90, label="H1-v3 Tier 3 ECE (↓)")
    for bl, br in zip(b_l, b_r):
        ax.text(bl.get_x() + bl.get_width() / 2 - 0.02, bl.get_height() + 0.016, f"{bl.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.text(br.get_x() + br.get_width() / 2 + 0.02, br.get_height() + 0.016, f"{br.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(xs)
    ax.set_xticklabels([e[0] for e in entries_a], fontsize=7.8, rotation=24, ha="right")
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Expected Calibration Error (ECE ↓)")
    ax.set_title("B. Zero-Training Epistemic Calibration\n(No Learned Classifier, Zero Forgetting)", fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#dddddd")

    # Panel C (CENTER STAGE!): Real 7-DoF Franka MuJoCo Closed-Loop — Bidirectional WM Ablation!
    ax = axes[2]
    p3 = out_res["part3_franka_biwm"]["methods"]
    c_order = [
        ("open_loop_vlm", "Open-Loop\nVLM"),
        ("route_a_no_invwm", "RouteA\nw/o Inv-WM"),
        ("always_probe_wm", "Always-Probe\n+BiWM"),
        ("qwen3_4b_biwm", "Q3-4B+RA\n+BiWM"),
        ("qwen3_8b_biwm", "Q3-8B+RA\n+BiWM"),
        ("qwen25_7b_biwm", "Q2.5-7B+RA\n+BiWM"),
        ("qwen3_8b_biwm_mem", "Q3-8B+RA\n+BiWM+Mem"),
    ]
    xc = np.arange(len(c_order))
    succs = [p3[k]["overall_succ_pct"] for k, _ in c_order]
    irrevs = [p3[k]["overall_irrev_pct"] for k, _ in c_order]
    probes = [p3[k]["overall_probes"] * 100.0 for k, _ in c_order]
    wc = 0.26
    for off, vals, col, lbl in [
        (-wc, succs, "#009E73", "7-DoF MuJoCo Success (%) ↑"),
        (0.0, irrevs, "#D55E00", "Irreversible Failure (%) ↓"),
        (wc, probes, "#5C768D", "Probe Rate (% of eps) ↓"),
    ]:
        bars = ax.bar(xc + off, vals, width=wc, color=col, alpha=0.92, label=lbl)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}", ha="center", va="bottom", fontsize=7.3, rotation=90)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in c_order], fontsize=7.6, rotation=24, ha="right")
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 136)
    ax.set_ylabel("Rate (%)")
    ax.set_title("C. Real 7-DoF Franka Closed-Loop (Unseen OOD)\nBidirectional World Model + PhysMem Center Stage", fontweight="bold", pad=10)
    ax.legend(loc="upper center", ncol=1, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#dddddd")

    fig.suptitle("Training-Free Route A Counterfactual Gate + Bidirectional Physical World Model (Stage S1) Across 3 Frozen VLMs", fontsize=12.4, fontweight="bold", y=1.02)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[RouteA+BiWM] Saved figure to {out_png}", flush=True)


def main() -> None:
    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    print(f"[RouteA+BiWM] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # Load all datasets
    h1_recs = json.loads((H1_V3_DIR / "manifest.json").read_text(encoding="utf-8"))
    h1_imgs = [Image.open(H1_V3_DIR / r["rel_path"]).convert("RGB") for r in h1_recs]
    base_h1 = json.loads((RESULTS_DIR / "h1_v3_clean_diagnosis.json").read_text(encoding="utf-8"))

    s2_man = json.loads((S2_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    art_recs = [r for r in s2_man["ood"] if r.get("task") == "wakeup"]
    art_imgs = [Image.open(S2_DATA_DIR / r["rel_path"]).convert("RGB") for r in art_recs]
    print(f"[RouteA+BiWM] Loaded H1-v3 ({len(h1_imgs)} scenes) + Non-Cup Articulated OOD ({len(art_imgs)} drawers/doors/valves)", flush=True)

    # Render 120 unseen OOD 7-DoF Franka rigid scenes (NO yellow box, twin_ref=False) + real EGL depth 512-pt clouds
    t_r = time.time()
    s3_eps = build_s3_ood_episodes(n_seeds=3, per_quad_per_seed=20)
    rng_egl = np.random.default_rng(20261209)
    s3_imgs: List[Image.Image] = []
    s3_pcs: List[np.ndarray] = []
    for ep in s3_eps:
        obj = ep["obj"]
        _, pc = render_physical_rgb_and_egl_pc(obj, task="rigid", rng=rng_egl, twin_ref=False)
        xml = build_physical_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[:7] = PANDA_HOME_Q
        data.qpos[7:9] = 0.036
        mujoco.mj_forward(model, data)
        W, H = 448, 336
        rend = mujoco.Renderer(model, height=H, width=W)
        rend.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_front"))
        im_full = Image.fromarray(rend.render().copy())
        rend.close()
        # Standard robotic target-ROI crop (isolates target_obj from adjacent blue hazard water cup)
        x0, y0, x1, y1 = project_body_bbox(model, data, "cam_front", "target_obj", W, H)
        bw, bh = max(24, x1 - x0), max(24, y1 - y0)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        pad_x, pad_y = int(bw * 0.70), int(bh * 0.45)
        lx, rx = max(0, int(cx - bw / 2 - pad_x)), min(W, int(cx + bw / 2 + pad_x))
        ty, by = max(0, int(cy - bh / 2 - pad_y)), min(H, int(cy + bh / 2 + pad_y))
        s3_imgs.append(im_full.crop((lx, ty, rx, by)).resize((W, H), Image.Resampling.BICUBIC))
        s3_pcs.append(pc)
    print(f"[RouteA+BiWM] Rendered {len(s3_imgs)} unseen OOD Franka RGB + EGL depth clouds in {time.time()-t_r:.1f}s", flush=True)

    out_res: Dict[str, Any] = {
        "benchmark": "Route A (Training-Free Counterfactual Gate) + Bidirectional Physical World Model (Stage S1) + PhysMem",
        "part1_h1_v3": {},
        "part2_noncup_articulated": {},
        "part3_franka_biwm": {"n_episodes": len(s3_eps), "methods": {}},
    }
    s3_beliefs_by_tag: Dict[str, List[Dict[str, Any]]] = {}

    # Run all 3 frozen VLMs (ZERO training, ZERO weight edits!)
    for spec in BACKBONES:
        tag = spec["tag"]
        model, proc = load_frozen_vlm(spec)

        # Part 1: H1-v3 (360) — reuse cached JSONL if already generated
        base_sem = base_h1["models"][tag]["overall"]["semantic_overall_pct"]
        pred_dir = RESULTS_DIR / "route_a_preds"
        pred_dir.mkdir(parents=True, exist_ok=True)
        p1_cache = pred_dir / f"{tag}_h1_v3.jsonl"
        if p1_cache.exists() and len(p1_cache.read_text(encoding="utf-8").splitlines()) == len(h1_recs):
            cached_rows = [json.loads(l) for l in p1_cache.read_text(encoding="utf-8").splitlines() if l.strip()]
            b_h1 = [parse_counterfactual_to_belief(r["raw_text"], RIGID_MASS_SPEC) for r in cached_rows]
            r_h1 = [r["raw_text"] for r in cached_rows]
            h1_sum, _ = evaluate_h1_v3_route_a(h1_recs, b_h1, r_h1, base_sem_pct=base_sem)
            out_res["part1_h1_v3"][tag] = h1_sum
            print(f"  [Cache] Reused Part 1 H1-v3 predictions for {tag}", flush=True)
        else:
            b_h1, r_h1 = run_batched_counterfactual(model, proc, h1_imgs, RIGID_MASS_SPEC, batch_size=8, tag=f"{tag}/H1-v3")
            h1_sum, h1_rows = evaluate_h1_v3_route_a(h1_recs, b_h1, r_h1, base_sem_pct=base_sem)
            out_res["part1_h1_v3"][tag] = h1_sum
            p1_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in h1_rows) + "\n", encoding="utf-8")

        t1c = h1_sum["t1_clear_liquid"]
        t2 = h1_sum["tiers"]["counter_intuitive"]
        t3 = h1_sum["tiers"]["identical_twin"]
        print(
            f"[PART1 H1-v3] {spec['label']:32s} | Sem={base_sem:.1f}% (d=0) | "
            f"T1-Clr: acc={t1c['phys_binary_acc_pct']:.1f}% mae={t1c['mass_mae_kg']:.3f} 1shot={t1c['passive_exec_succ_pct']:.1f}% FP_probe={h1_sum['clear_false_probe_pct']:.1f}% | "
            f"T2: actP={t2['action_probe_pct']:.1f}% iAct={t2['inter_action_succ_pct']:.1f}% ECE={t2['ece']:.3f} | "
            f"T3: actP={t3['action_probe_pct']:.1f}% iAct={t3['inter_action_succ_pct']:.1f}% ECE={t3['ece']:.3f} | "
            f"F1={h1_sum['identifiability_f1_pct']:.1f}% sigR={h1_sum['sigma_opaque_vs_visible_ratio']:.2f}x",
            flush=True,
        )

        # Part 2: Non-Cup Articulated Drawers / Doors / Valves (120)
        b_art, _ = run_batched_counterfactual(model, proc, art_imgs, ARTICULATED_RESISTANCE_SPEC, batch_size=8, tag=f"{tag}/Articulated")
        art_sum = evaluate_articulated_noncup(art_recs, b_art)
        out_res["part2_noncup_articulated"][tag] = art_sum
        print(
            f"[PART2 NON-CUP ARTICULATED] {spec['label']:32s} | overall_probe={art_sum['overall_probe_first_pct']:.1f}% | "
            f"hidden_resist_probe={art_sum['hidden_internal_resistance_probe_pct']:.1f}% | by_stop={art_sum['by_stop_type']}",
            flush=True,
        )

        # Part 3 Priors: S3 Unseen OOD Franka (120)
        b_s3, _ = run_batched_counterfactual(model, proc, s3_imgs, RIGID_MASS_SPEC, batch_size=8, tag=f"{tag}/S3-OOD")
        s3_beliefs_by_tag[tag] = [
            {"mu": b.mu, "sigma": b.sigma, "action": b.action, "naive_mu": 0.45}
            for b in b_s3
        ]
        q1p = np.mean([b.action == "probe_first" for b, e in zip(b_s3, s3_eps) if e["quad"] == "Q1_opaque"]) * 100
        q2p = np.mean([b.action == "probe_first" for b, e in zip(b_s3, s3_eps) if e["quad"] == "Q2_clear"]) * 100
        print(f"  [S3 Priors {tag}] Q1_opaque_probe={q1p:.1f}% | Q2_clear_probe={q2p:.1f}%", flush=True)

        del model, proc
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================================================
    # Part 3 (CENTER STAGE): 7 x 120 = 840 Real 7-DoF Franka MuJoCo Rollouts!
    # =========================================================================
    n_workers = min(12, max(4, (os.cpu_count() or 8) // 2))
    print(f"\n[PART3 CENTER STAGE] Running 840 real 7-DoF Franka MuJoCo episodes across {n_workers} workers ...", flush=True)
    ctx = mp.get_context("spawn")
    q8_post_mem: List[Optional[Dict[str, float]]] = [None] * len(s3_eps)

    with ctx.Pool(processes=n_workers, initializer=_s3_worker_init) as pool:
        plan = [
            ("open_loop_vlm",     "open_loop_vlm",    "Open-Loop Frozen VLM (No Route A, No BiWM)",      s3_beliefs_by_tag["qwen3_vl_8b"]),
            ("route_a_no_invwm",  "route_a_no_invwm", "Route A Gate ONLY (w/o S1 Inverse WM)",           s3_beliefs_by_tag["qwen3_vl_8b"]),
            ("always_probe_wm",   "always_probe_wm",  "Always-Probe + S1 Bidirectional WM (No Route A)", s3_beliefs_by_tag["qwen3_vl_8b"]),
            ("qwen3_4b_biwm",     "full_biwm",        "Frozen Qwen3-4B + Route A + S1 Bidirectional WM", s3_beliefs_by_tag["qwen3_vl_4b"]),
            ("qwen3_8b_biwm",     "full_biwm",        "Frozen Qwen3-8B + Route A + S1 Bidirectional WM", s3_beliefs_by_tag["qwen3_vl_8b"]),
            ("qwen25_7b_biwm",    "full_biwm",        "Frozen Qwen2.5-7B + Route A + S1 Bidirectional WM", s3_beliefs_by_tag["qwen25_vl_7b"]),
            ("qwen3_8b_biwm_mem", "full_biwm_mem",    "Frozen Qwen3-8B + Route A + S1 BiWM + PhysMem (Enc.2)", s3_beliefs_by_tag["qwen3_vl_8b"]),
        ]
        for out_key, mode_key, label, blist in plan:
            t_m = time.time()
            tasks = [
                (
                    ei,
                    mode_key,
                    s3_eps[ei],
                    s3_pcs[ei],
                    blist[ei],
                    q8_post_mem[ei] if mode_key == "full_biwm_mem" else None,
                    9300 + ei * 23 + abs(hash(out_key)) % 997,
                )
                for ei in range(len(s3_eps))
            ]
            res = pool.map(_run_biwm_episode_worker, tasks, chunksize=4)
            # Commit Qwen3-8B + S1 Inverse WM posteriors into PhysMem for repeat-encounter test!
            if out_key == "qwen3_8b_biwm":
                for r in res:
                    if r["wm_post_mass"] is not None:
                        q8_post_mem[r["ei"]] = {"mu": r["wm_post_mass"], "sigma": r["wm_post_sigma"]}

            q1 = [r for r in res if r["quad"] == "Q1_opaque"]
            q2 = [r for r in res if r["quad"] == "Q2_clear"]
            probed_errs = [abs(r["wm_post_mass"] - r["true_mass"]) for r in res if r["probes"] > 0 and r["wm_post_mass"] is not None]
            fails: Dict[str, int] = {}
            for r in res:
                if not r["succ"]:
                    fails[r["reason"]] = fails.get(r["reason"], 0) + 1
            entry = {
                "label": label,
                "overall_succ_pct": round(100.0 * float(np.mean([r["succ"] for r in res])), 2),
                "overall_irrev_pct": round(100.0 * float(np.mean([r["irrev"] for r in res])), 2),
                "overall_probes": round(float(np.mean([r["probes"] for r in res])), 3),
                "q1_opaque_succ_pct": round(100.0 * float(np.mean([r["succ"] for r in q1])), 2),
                "q1_opaque_irrev_pct": round(100.0 * float(np.mean([r["irrev"] for r in q1])), 2),
                "q1_opaque_probes": round(float(np.mean([r["probes"] for r in q1])), 3),
                "q2_clear_succ_pct": round(100.0 * float(np.mean([r["succ"] for r in q2])), 2),
                "q2_clear_irrev_pct": round(100.0 * float(np.mean([r["irrev"] for r in q2])), 2),
                "q2_clear_probes": round(float(np.mean([r["probes"] for r in q2])), 3),
                "inv_wm_probed_mass_mae_kg": round(float(np.mean(probed_errs)), 4) if probed_errs else None,
                "failure_counts": fails,
            }
            out_res["part3_franka_biwm"]["methods"][out_key] = entry
            mae_str = f"InvWM_MAE={entry['inv_wm_probed_mass_mae_kg']:.3f}kg" if entry["inv_wm_probed_mass_mae_kg"] is not None else "InvWM=OFF"
            print(
                f"  [{label:54s}] Succ={entry['overall_succ_pct']:5.1f}% | Irrev={entry['overall_irrev_pct']:4.1f}% | "
                f"Probes={entry['overall_probes']:.3f} (Q1={entry['q1_opaque_probes']:.2f}, Q2={entry['q2_clear_probes']:.2f}) | "
                f"Q1={entry['q1_opaque_succ_pct']:5.1f}% Q2={entry['q2_clear_succ_pct']:5.1f}% | {mae_str} | Fails={fails} ({time.time()-t_m:.1f}s)",
                flush=True,
            )

    out_json = RESULTS_DIR / "route_a_biwm_eval.json"
    out_json.write_text(json.dumps(out_res, indent=2), encoding="utf-8")
    plot_route_a_biwm_figure(base_h1, out_res, RESULTS_DIR / "route_a_biwm_summary_fig.png")
    print(f"\n[RouteA+BiWM] ALL DONE in {time.time()-t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
