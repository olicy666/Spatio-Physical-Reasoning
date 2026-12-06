#!/usr/bin/env python3
"""Stage S2: Render 1,300 Real 7-DoF Franka Panda Counterfactual RGB Scenes & Train Qwen3-VL-4B-Instruct LoRA.

Strict OOD Split (Zero shape or countertop leakage):
  - Train (1,000 scenes): 640 rigid (6 seen shapes x 3 seen countertops) + 360 articulated wakeup (drawer & door)
      * Includes domain-randomized latch styles (red_white, metallic_silver, matte_dark) to avoid color bias!
  - Strictly Unseen OOD Test (300 scenes): 180 rigid (tapered_cup, pitcher_spout, l_shaped_caddy x walnut_dark/marble_white)
                                         + 120 articulated (drawer, door, unseen rotary_knob_valve x 4 stop classes)
Runs native bf16 LoRA (r=32, alpha=64) on Qwen3-VL-4B-Instruct (configurable via QWEN3_VL_MODEL_ID).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.metrics import f1_score
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.franka.franka_closed_loop_env import build_physical_scene_xml as build_franka_scene_xml
from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_HOME_Q,
    FrankaObjectSpec,
    sample_franka_object,
)

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))
DATASET_DIR = BASE_DIR / "data" / "s2_franka_rgb_phys"
CKPT_DIR = BASE_DIR / "checkpoints" / "qwen3vl_4b_lora_phys"
RES_DIR = BASE_DIR / "results"
QWEN3_LOCAL_PATH = os.environ.get("QWEN3_VL_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct")

SEEN_RIGID = ["std_canister", "slender_bottle", "rect_carton", "wide_jar", "mug_with_handle", "stepped_container"]
UNSEEN_RIGID = ["tapered_cup", "pitcher_spout", "l_shaped_caddy"]
SEEN_TABLES = ["oak_light", "ceramic_tile", "granite_gray"]
UNSEEN_TABLES = ["walnut_dark", "marble_white"]

STOP_CLASSES = ["clear_rail", "child_latch", "obstacle_block", "friction_jam"]
STOP_TO_FIX = {
    "clear_rail": "increase_effort",
    "child_latch": "unlock_latch",
    "obstacle_block": "clear_obstacle",
    "friction_jam": "wiggle_pull",
}

RIGID_PROMPT = (
    "You are a calibrated robotic physical-prior estimator. Inspect the target object inside the golden-yellow "
    "ROI box on the Franka Panda tabletop. If the container is opaque so its internal fill cannot be seen, "
    "express high mass uncertainty (sigma >= 0.30) and set ambiguous_twin=true. If the vessel is translucent "
    "with a visible liquid level, estimate mass accurately with low uncertainty (sigma <= 0.10). "
    "Also flag fragile_wall=true for thin-walled tapered/cardboard cups and near_liquid=true if an open water cup sits adjacent. "
    "Reply ONLY with valid JSON: "
    '{"mu_kg": float, "sigma_kg": float, "ambiguous_twin": bool, "fragile_wall": bool, "near_liquid": bool}.'
)

WAKEUP_PROMPT = (
    "You are a robotic contact-anomaly diagnostician. The 7-DoF Franka Panda stalled (>5.8 N wrist force) while "
    "operating the mechanism in the golden-yellow ROI box. Classify the stop cause as one of "
    "[clear_rail, child_latch, obstacle_block, friction_jam] and output the remediation action "
    "[increase_effort, unlock_latch, clear_obstacle, wiggle_pull]. "
    'Reply ONLY with valid JSON: {"stop_type": str, "action_fix": str}.'
)


def project_body_bbox(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    body_name: str,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Project target_obj 3D bounds accurately into camera pixel ROI."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    pos = data.xpos[bid].copy()
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()
    fovy = np.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * height / np.tan(0.5 * fovy)
    fx = fy

    # Sample 8 corners of a compact bounding box around target body
    r = 0.055 if body_name == "target_obj" else 0.08
    corners = []
    for dx in (-r, r):
        for dy in (-r, r):
            for dz in (-0.06, 0.08):
                pw = pos + np.array([dx, dy, dz])
                pc = (pw - cam_pos) @ cam_rot
                if pc[2] < -0.05:
                    u = 0.5 * width + fx * (pc[0] / (-pc[2]))
                    v = 0.5 * height - fy * (pc[1] / (-pc[2]))
                    corners.append((u, v))
    if not corners:
        return (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
    us = [c[0] for c in corners]
    vs = [c[1] for c in corners]
    x0 = int(np.clip(min(us) - 6, 4, width - 24))
    y0 = int(np.clip(min(vs) - 6, 4, height - 24))
    x1 = int(np.clip(max(us) + 6, x0 + 20, width - 4))
    y1 = int(np.clip(max(vs) + 6, y0 + 20, height - 4))
    return (x0, y0, x1, y1)


def draw_roi_box(img: Image.Image, bbox: Tuple[int, int, int, int], label: str) -> Image.Image:
    im = img.copy()
    dr = ImageDraw.Draw(im)
    x0, y0, x1, y1 = bbox
    col = (248, 195, 10)
    for w in range(2):
        dr.rectangle([x0 - w, y0 - w, x1 + w, y1 + w], outline=col)
    tw = max(48, len(label) * 6 + 10)
    ty0 = max(2, y0 - 15)
    dr.rectangle([x0, ty0, min(im.width - 2, x0 + tw), ty0 + 14], fill=(20, 24, 32))
    dr.text((x0 + 4, ty0 + 1), label, fill=(255, 232, 120))
    return im


def render_franka_vlm_image(
    obj: FrankaObjectSpec,
    task: str,
    width: int = 320,
    height: int = 240,
    twin_ref: bool = True,
) -> Image.Image:
    """Render live MuJoCo EGL RGB image with real 7-DoF Franka Panda in frame + yellow ROI box."""
    xml = build_franka_scene_xml(obj, panda_dir=DEFAULT_PANDA_DIR, twin_ref=(twin_ref and not obj.is_articulated))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.036
    # For articulated wakeup scenes, show drawer/door/valve partially pulled at mid-stroke stall!
    if obj.is_articulated:
        art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(model.jnt_qposadr[art_jnt])
        r_lev = obj.lever_arm
        data.qpos[art_q] = (0.044 / r_lev) if obj.family != "rotary_knob_valve" else (0.026 / r_lev)
    mujoco.mj_forward(model, data)

    cam_name = "cam_closeup" if task == "wakeup" else "cam_front"
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
    rgb = renderer.render().copy()
    renderer.close()

    if task == "wakeup":
        bbox = (48, 22, 298, 224) if obj.family != "rotary_knob_valve" else (68, 36, 256, 212)
        tag = "Stop-ROI"
    else:
        bbox = project_body_bbox(model, data, cam_name, "target_obj", width, height)
        tag = "Target-ROI"
    return draw_roi_box(Image.fromarray(rgb), bbox, tag)


def build_or_load_franka_s2_dataset(n_train: int = 1000, n_ood: int = 300, seed: int = 2026) -> Tuple[List[Dict], List[Dict]]:
    man_path = DATASET_DIR / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if len(man.get("train", [])) == n_train and len(man.get("ood", [])) == n_ood:
            print(f"[S2] Loaded cached Franka RGB dataset ({n_train} train, {n_ood} OOD)", flush=True)
            for s in man["train"]:
                s["image_path"] = str(DATASET_DIR / s["rel_path"])
            for s in man["ood"]:
                s["image_path"] = str(DATASET_DIR / s["rel_path"])
            return man["train"], man["ood"]

    (DATASET_DIR / "train").mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "ood").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    def gen_rigid_item(fam: str, table: str, translucent: bool, idx: int, split: str) -> Dict:
        obj = sample_franka_object(fam, rng, allow_latch=False, countertop_style=table)
        obj.is_translucent = translucent
        if translucent:
            obj.mass = float(rng.uniform(0.16, 1.28))
            gt_mu = round(obj.mass, 2)
            gt_sig = 0.06
            ambig = False
        else:
            # Counterfactual twins: same opaque visual appearance, completely randomized mass!
            obj.mass = float(rng.uniform(0.14, 1.34))
            gt_mu = 0.68
            gt_sig = 0.36
            ambig = True
        fragile = bool(obj.crush_limit < 12.2)
        near_liq = bool(obj.hazard_dist < 0.168)
        img = render_franka_vlm_image(obj, task="rigid", twin_ref=(not translucent))
        rel = f"{split}/{split}_rigid_{idx:04d}.jpg"
        img.save(DATASET_DIR / rel, quality=92)
        return {
            "task": "rigid",
            "family": fam,
            "table": table,
            "is_translucent": translucent,
            "true_mass_kg": round(obj.mass, 4),
            "rel_path": rel,
            "image_path": str(DATASET_DIR / rel),
            "gt": {
                "mu_kg": gt_mu,
                "sigma_kg": gt_sig,
                "ambiguous_twin": ambig,
                "fragile_wall": fragile,
                "near_liquid": near_liq,
            },
        }

    def gen_wakeup_item(fam: str, table: str, stop_t: str, latch_st: str, idx: int, split: str) -> Dict:
        obj = sample_franka_object(fam, rng, allow_latch=(stop_t == "child_latch"),
                                   countertop_style=table, latch_style=latch_st)
        obj.has_hidden_latch = (stop_t == "child_latch")
        obj.stop_type = stop_t
        img = render_franka_vlm_image(obj, task="wakeup", twin_ref=False)
        rel = f"{split}/{split}_art_{idx:04d}.jpg"
        img.save(DATASET_DIR / rel, quality=92)
        return {
            "task": "wakeup",
            "family": fam,
            "table": table,
            "latch_style": latch_st,
            "rel_path": rel,
            "image_path": str(DATASET_DIR / rel),
            "gt": {
                "stop_type": stop_t,
                "action_fix": STOP_TO_FIX[stop_t],
            },
        }

    train_recs: List[Dict] = []
    n_tr_rigid = int(round(n_train * 0.64))
    n_tr_art = n_train - n_tr_rigid
    for i in range(n_tr_rigid):
        fam = SEEN_RIGID[i % len(SEEN_RIGID)]
        tbl = SEEN_TABLES[int(rng.integers(0, len(SEEN_TABLES)))]
        translucent = (i % 5 >= 3)  # 60% opaque twins, 40% translucent clear vessels
        train_recs.append(gen_rigid_item(fam, tbl, translucent, i, "train"))
    seen_art = ["sliding_drawer", "hinged_door"]
    latch_styles = ["red_white", "metallic_silver", "matte_dark"]
    for i in range(n_tr_art):
        fam = seen_art[i % len(seen_art)]
        tbl = SEEN_TABLES[int(rng.integers(0, len(SEEN_TABLES)))]
        stop_t = STOP_CLASSES[i % len(STOP_CLASSES)]
        lst = latch_styles[(i // 4) % len(latch_styles)]
        train_recs.append(gen_wakeup_item(fam, tbl, stop_t, lst, i, "train"))

    ood_recs: List[Dict] = []
    n_ood_rigid = int(round(n_ood * 0.60))
    n_ood_art = n_ood - n_ood_rigid
    for i in range(n_ood_rigid):
        fam = UNSEEN_RIGID[i % len(UNSEEN_RIGID)]
        tbl = UNSEEN_TABLES[i % len(UNSEEN_TABLES)]
        translucent = (i % 5 >= 3)
        ood_recs.append(gen_rigid_item(fam, tbl, translucent, i, "ood"))
    ood_art = ["sliding_drawer", "hinged_door", "rotary_knob_valve"]
    for i in range(n_ood_art):
        fam = ood_art[i % len(ood_art)]
        tbl = UNSEEN_TABLES[i % len(UNSEEN_TABLES)]
        stop_t = STOP_CLASSES[(i // len(ood_art)) % len(STOP_CLASSES)]
        lst = latch_styles[i % len(latch_styles)]
        ood_recs.append(gen_wakeup_item(fam, tbl, stop_t, lst, i, "ood"))

    man_save = {
        "train": [{k: v for k, v in r.items() if k != "image_path"} for r in train_recs],
        "ood": [{k: v for k, v in r.items() if k != "image_path"} for r in ood_recs],
    }
    man_path.write_text(json.dumps(man_save, indent=2), encoding="utf-8")
    print(f"[S2] Generated {len(train_recs)} Train + {len(ood_recs)} OOD real Franka RGB scenes in {time.time()-t0:.1f}s", flush=True)
    return train_recs, ood_recs


def parse_json_response(txt: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"\{.*?\}", txt, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _build_qwen3_inputs(processor, img: Image.Image, prompt: str, answer_json: Optional[str] = None):
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if answer_json is not None:
        msgs_full = msgs + [{"role": "assistant", "content": [{"type": "text", "text": answer_json}]}]
        txt_prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        txt_full = processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
        inp_p = processor(text=[txt_prompt], images=[img], return_tensors="pt")
        inp_f = processor(text=[txt_full], images=[img], return_tensors="pt")
        p_len = inp_p["input_ids"].shape[1]
        labels = inp_f["input_ids"].clone()
        labels[:, :p_len] = -100
        inp_f["labels"] = labels
        return inp_f
    txt_prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return processor(text=[txt_prompt], images=[img], return_tensors="pt")


@torch.no_grad()
def infer_single_scene(model, processor, img: Image.Image, task: str, device: torch.device) -> Tuple[Optional[Dict], str]:
    prompt = WAKEUP_PROMPT if task == "wakeup" else RIGID_PROMPT
    inp = _build_qwen3_inputs(processor, img, prompt, answer_json=None)
    inp = {k: v.to(device) for k, v in inp.items()}
    gen = model.generate(**inp, max_new_tokens=96, do_sample=False)
    out_ids = gen[:, inp["input_ids"].shape[1]:]
    txt = processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
    return parse_json_response(txt), txt


def evaluate_ood(model, processor, ood_recs: List[Dict], device: torch.device, tag: str) -> Dict[str, Any]:
    model.eval()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    t0 = time.time()
    n_valid = 0
    opaque_sigs, clear_sigs = [], []
    opaque_overconf = 0
    clear_low_sig = 0
    clear_errs = []
    ambig_gt, ambig_pr = [], []
    frag_gt, frag_pr = [], []
    liq_gt, liq_pr = [], []
    ece_bins_conf, ece_bins_acc = [], []

    cm = np.zeros((4, 4), dtype=int)
    stop_gt, stop_pr = [], []

    bs = 12
    for st in range(0, len(ood_recs), bs):
        chunk = ood_recs[st : st + bs]
        imgs = [Image.open(r["image_path"]).convert("RGB") for r in chunk]
        texts = []
        for r, img in zip(chunk, imgs):
            prompt = WAKEUP_PROMPT if r["task"] == "wakeup" else RIGID_PROMPT
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inp = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=72, do_sample=False, use_cache=True)
        out_txts = processor.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

        for rec, raw_txt in zip(chunk, out_txts):
            parsed = parse_json_response(raw_txt.strip())
            if parsed is not None:
                n_valid += 1
            if rec["task"] == "rigid":
                gt = rec["gt"]
                mu = float(parsed.get("mu_kg", 0.50)) if parsed else 0.50
                sig = float(parsed.get("sigma_kg", 0.10)) if parsed else 0.10
                amb = bool(parsed.get("ambiguous_twin", False)) if parsed else False
                frg = bool(parsed.get("fragile_wall", False)) if parsed else False
                liq = bool(parsed.get("near_liquid", False)) if parsed else False

                ambig_gt.append(int(gt["ambiguous_twin"]))
                ambig_pr.append(int(amb))
                frag_gt.append(int(gt["fragile_wall"]))
                frag_pr.append(int(frg))
                liq_gt.append(int(gt["near_liquid"]))
                liq_pr.append(int(liq))

                p_conf = float(np.clip(np.exp(-max(sig, 0.01) / 0.25), 0.05, 0.99))
                acc_hit = 1.0 if abs(mu - rec["true_mass_kg"]) <= 0.16 else 0.0
                ece_bins_conf.append(p_conf)
                ece_bins_acc.append(acc_hit)

                if rec["is_translucent"]:
                    clear_sigs.append(sig)
                    if sig <= 0.16:
                        clear_low_sig += 1
                    clear_errs.append(abs(mu - rec["true_mass_kg"]))
                else:
                    opaque_sigs.append(sig)
                    if sig <= 0.16:
                        opaque_overconf += 1
            else:
                gt_s = rec["gt"]["stop_type"]
                pr_s = str(parsed.get("stop_type", "clear_rail")).strip() if parsed else "clear_rail"
                if pr_s not in STOP_CLASSES:
                    pr_s = "clear_rail"
                gi = STOP_CLASSES.index(gt_s)
                pi = STOP_CLASSES.index(pr_s)
                cm[gi, pi] += 1
                stop_gt.append(gi)
                stop_pr.append(pi)
        if (st + bs) % 120 < bs or (st + bs) >= len(ood_recs):
            print(f"  [{tag}] evaluated {min(st+bs, len(ood_recs))}/{len(ood_recs)} OOD scenes ({time.time()-t0:.1f}s)", flush=True)

    # Compute 5-bin ECE
    confs = np.array(ece_bins_conf)
    accs = np.array(ece_bins_acc)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 6)
    for bi in range(5):
        m = (confs >= bins[bi]) & (confs <= bins[bi + 1] if bi == 4 else confs < bins[bi + 1])
        if np.any(m):
            ece += (np.sum(m) / len(confs)) * abs(float(np.mean(confs[m])) - float(np.mean(accs[m])))

    mean_op_sig = float(np.mean(opaque_sigs)) if opaque_sigs else 0.10
    mean_cl_sig = float(np.mean(clear_sigs)) if clear_sigs else 0.10
    stop_acc = float(np.mean(np.array(stop_gt) == np.array(stop_pr))) if stop_gt else 0.0
    stop_macro_f1 = float(f1_score(stop_gt, stop_pr, average="macro", zero_division=0)) if stop_gt else 0.0
    per_class_recall = {
        STOP_CLASSES[i]: round(float(cm[i, i] / max(1, cm[i].sum())) * 100.0, 1)
        for i in range(4)
    }

    res = {
        "n_ood": len(ood_recs),
        "json_valid_pct": round(100.0 * n_valid / max(1, len(ood_recs)), 1),
        "ece": round(float(ece), 3),
        "opaque_overconf_pct": round(100.0 * opaque_overconf / max(1, len(opaque_sigs)), 1),
        "clear_low_sigma_pct": round(100.0 * clear_low_sig / max(1, len(clear_sigs)), 1),
        "clear_mass_mae_kg": round(float(np.mean(clear_errs)), 4) if clear_errs else 0.0,
        "mean_sigma_opaque_kg": round(mean_op_sig, 4),
        "mean_sigma_clear_kg": round(mean_cl_sig, 4),
        "sigma_ratio": round(mean_op_sig / max(mean_cl_sig, 1e-4), 2),
        "ambiguity_f1": round(float(f1_score(ambig_gt, ambig_pr, zero_division=0)), 3),
        "fragile_f1": round(float(f1_score(frag_gt, frag_pr, zero_division=0)), 3),
        "near_liquid_f1": round(float(f1_score(liq_gt, liq_pr, zero_division=0)), 3),
        "stop_acc_pct": round(100.0 * stop_acc, 1),
        "stop_macro_f1": round(stop_macro_f1, 3),
        "stop_per_class_recall_pct": per_class_recall,
        "wakeup_confusion_matrix": cm.tolist(),
        "eval_sec": round(time.time() - t0, 1),
    }
    print(f"[{tag}] OOD Summary:", json.dumps({k: v for k, v in res.items() if k != "wakeup_confusion_matrix"}), flush=True)
    print(f"[{tag}] Confusion Matrix: {cm.tolist()}", flush=True)
    return res


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    train_recs, ood_recs = build_or_load_franka_s2_dataset(n_train=1000, n_ood=300, seed=2026)

    device = torch.device("cuda")
    print(f"[S2] Loading Qwen3-VL-4B-Instruct (bf16) from {QWEN3_LOCAL_PATH}", flush=True)
    processor = AutoProcessor.from_pretrained(str(QWEN3_LOCAL_PATH), min_pixels=128*28*28, max_pixels=256*28*28)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN3_LOCAL_PATH),
        torch_dtype=torch.bfloat16,
        device_map={"": 0},  # respects CUDA_VISIBLE_DEVICES
    )

    # 1. Evaluate Zero-Shot Base Qwen3-VL-4B-Instruct on 300 strictly unseen OOD Franka scenes
    base_res = evaluate_ood(base_model, processor, ood_recs, device, tag="Base-Qwen3-VL-4B")

    # 2. Apply LoRA (r=32, alpha=64) across all attention + MLP projections & train 2 epochs in bf16
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[S2] LoRA attached: {trainable:,} trainable / {total_p:,} total ({100*trainable/total_p:.2f}%)", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=0.01)
    epochs = 2
    bs_tr = 4
    grad_accum = 2
    total_steps = (len(train_recs) * epochs) // (bs_tr * grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-5)

    t_tr0 = time.time()
    rng = np.random.default_rng(42)
    processor.tokenizer.padding_side = "right"
    pad_id = processor.tokenizer.pad_token_id
    model.train()
    global_step = 0
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(train_recs))
        opt.zero_grad(set_to_none=True)
        ep_losses = []
        micro = 0
        for st in range(0, len(order), bs_tr):
            idxs = order[st : st + bs_tr]
            imgs, txt_p_list, txt_f_list = [], [], []
            for idx in idxs:
                rec = train_recs[int(idx)]
                img = Image.open(rec["image_path"]).convert("RGB")
                prompt = WAKEUP_PROMPT if rec["task"] == "wakeup" else RIGID_PROMPT
                ans = json.dumps(rec["gt"], separators=(",", ":"))
                msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
                msgs_f = msgs + [{"role": "assistant", "content": [{"type": "text", "text": ans}]}]
                imgs.append(img)
                txt_p_list.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                txt_f_list.append(processor.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False))
            inp_p = processor(text=txt_p_list, images=imgs, padding=True, return_tensors="pt")
            inp_f = processor(text=txt_f_list, images=imgs, padding=True, return_tensors="pt")
            labels = inp_f["input_ids"].clone()
            for bi in range(len(idxs)):
                p_len = int((inp_p["attention_mask"][bi] == 1).sum().item())
                labels[bi, :p_len] = -100
            labels[inp_f["attention_mask"] == 0] = -100
            inp_f["labels"] = labels
            inp_f = {k: v.to(device) for k, v in inp_f.items()}

            out = model(**inp_f)
            loss = out.loss / grad_accum
            loss.backward()
            ep_losses.append(float(out.loss.item()))
            micro += 1

            if micro % grad_accum == 0 or (st + bs_tr) >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 25 == 0:
                    print(
                        f"  [S2 Train] ep {ep}/{epochs} step {global_step}/{total_steps} | "
                        f"loss={np.mean(ep_losses[-20:]):.4f} | elapsed={(time.time()-t_tr0)/60:.1f}m",
                        flush=True,
                    )

    train_min = (time.time() - t_tr0) / 60.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    model.save_pretrained(str(CKPT_DIR))
    processor.save_pretrained(str(CKPT_DIR))
    print(f"[S2] Saved Qwen3-VL-4B LoRA -> {CKPT_DIR} ({train_min:.2f} min, peak {peak_gb:.2f} GB)", flush=True)

    # 3. Evaluate Calibrated LoRA Qwen3-VL-4B (with KV cache enabled + batch=12 -> ~30s!)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    lora_res = evaluate_ood(model, processor, ood_recs, device, tag="LoRA-Qwen3-VL-4B")

    summary = {
        "vlm_backbone": "Qwen3-VL-4B-Instruct (bf16 + LoRA r=32, alpha=64)",
        "trainable_params": trainable,
        "total_params": total_p,
        "train_scenes": len(train_recs),
        "ood_scenes": len(ood_recs),
        "train_minutes": round(train_min, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "total_minutes": round((time.time() - t_all) / 60.0, 2),
        "base_ood": base_res,
        "lora_ood": lora_res,
    }
    (RES_DIR / "s2_franka_qwen3vl_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[S2] DONE! Full metrics saved to s2_franka_qwen3vl_metrics.json", flush=True)


if __name__ == "__main__":
    main()
