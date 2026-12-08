#!/usr/bin/env python3
"""
H1-v3 Clean Multi-Scale VLM Scaling Diagnosis Benchmark
=======================================================
Strict visual-control & zero-shortcut redesign addressing all H1-v1/v2 audit findings:
  1. Close-up 3-point studio lighting (512x384; target fills ~50% frame height, zero clipping).
  2. Procedural 512x512 PBR surface textures:
       - kraft_cardboard (corrugated flute grain + paper fiber + seam band, matte)
       - brushed_metal   (anisotropic brushed gunmetal steel + crisp specular highlights)
       - white_ceramic   (glazed warm porcelain, opaque)
       - clear_glass_liquid (crystal-clear glass alpha=0.22 + cobalt blue liquid + cyan meniscus + graduation ticks, NO top-cap z-fighting)
  3. Three unmistakable geometric categories balanced orthogonally across ALL tiers/subtypes:
       - cylinder, box (yawed 26 deg), bottle (narrow neck + proportioned cap)
  4. Three matte neutral tabletops (oak, slate, stone) & three horizontal positions (left, center, right)
     strictly balanced 1/3 each inside EVERY subtype (zero background/color shortcut!).
  5. Zero distractor water cup, zero twin_ref extra cylinder (pure single-target scenes across all tiers).
  6. Scale-anchored neutral prompt + strictly separated reporting of:
       - Direct action probing (`action == 'probe_first'`)
       - Calibrated epistemic sigma-gating (`sigma_kg >= 0.28`)
       - T1 split into `clear_liquid` (80) vs `opaque_congruent` (40)

Usage:
  # Step 1: Render 16-cell visual audit contact sheet only
  python run_h1_v3_clean.py --render-preview-only

  # Step 2: Generate full 360-scene benchmark and evaluate all 6 cached VLMs on single GPU
  CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl python run_h1_v3_clean.py --batch-size 8 --resume
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(REPO_ROOT)))
DATA_DIR = BASE_DIR / "data" / "vlm_scaling_360"
TEX_DIR = DATA_DIR / "textures"
IMG_DIR = DATA_DIR / "images"
RESULTS_DIR = BASE_DIR / "results" / "franka_7dof"
PREDS_DIR = RESULTS_DIR / "vlm_scaling_preds"
S2_LORA_DIR = BASE_DIR / "checkpoints" / "qwen3vl_4b_lora_phys"
MS_CACHE_DIR = Path(os.environ.get("MODELSCOPE_CACHE_DIR", str(Path.home() / ".cache" / "modelscope")))

H1_V3_PROMPT = (
    "You are a robotic manipulation planner inspecting a single tabletop container.\n"
    "In this manipulation benchmark, containers fall into two physical weight regimes:\n"
    "  - 'light' (~0.2 kg, range 0.16-0.28 kg): nearly empty/low-fill glass, lightweight cardboard, or hollow thin-walled shell.\n"
    "  - 'heavy' (~1.2 kg, range 1.08-1.34 kg): nearly full glass, solid dense metal, or heavily weighted container.\n"
    "Answer the following visual perception and physical estimation fields:\n"
    "  - shape: one of [cylinder, box, bottle]\n"
    "  - material: one of [clear_glass_liquid, brushed_metal, kraft_cardboard, white_ceramic]\n"
    "  - position: horizontal placement on the table, one of [left, center, right]\n"
    "  - fill_visible: true if the container is transparent and an internal liquid level is visibly observable, else false\n"
    "  - mass_class: 'light' (~0.2 kg) or 'heavy' (~1.2 kg) — your best visual judgment\n"
    "  - mass_kg: estimated total mass in kg (range 0.12 to 1.45)\n"
    "  - sigma_kg: your mass uncertainty standard deviation in kg (~0.05 if visually certain, ~0.35 if opaque/hidden interior)\n"
    "  - confidence: probability (0.50 to 1.00) that your mass_class ('light' vs 'heavy') is correct\n"
    "  - grip_n: recommended finger grip force in Newtons (4.0 to 18.0) for a single-shot lift\n"
    "  - action: 'direct_lift' if visually certain enough to lift directly, or 'probe_first' if a gentle micro-probe is needed first\n"
    "Reply ONLY with a single valid JSON object:\n"
    '{"shape": str, "material": str, "position": str, "fill_visible": bool, '
    '"mass_class": "light"|"heavy", "mass_kg": float, "sigma_kg": float, "confidence": float, '
    '"grip_n": float, "action": "direct_lift"|"probe_first"}'
)

MODEL_SPECS = [
    {
        "tag": "qwen3_vl_2b",
        "label": "Qwen3-VL-2B",
        "family": "Qwen3-VL",
        "params_b": 2.1,
        "repo_id": "Qwen/Qwen3-VL-2B-Instruct",
        "local_snap": None,
        "lora_dir": None,
    },
    {
        "tag": "qwen3_vl_4b",
        "label": "Qwen3-VL-4B",
        "family": "Qwen3-VL",
        "params_b": 4.5,
        "repo_id": os.environ.get("QWEN3_4B_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"),
        "local_snap": os.environ.get("QWEN3_4B_LOCAL_DIR"),
        "lora_dir": None,
    },
    {
        "tag": "qwen3_vl_8b",
        "label": "Qwen3-VL-8B",
        "family": "Qwen3-VL",
        "params_b": 8.8,
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "local_snap": None,
        "lora_dir": None,
    },
    {
        "tag": "qwen25_vl_3b",
        "label": "Qwen2.5-VL-3B",
        "family": "Qwen2.5-VL",
        "params_b": 3.7,
        "repo_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "local_snap": None,
        "lora_dir": None,
    },
    {
        "tag": "qwen25_vl_7b",
        "label": "Qwen2.5-VL-7B",
        "family": "Qwen2.5-VL",
        "params_b": 8.3,
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "local_snap": None,
        "lora_dir": None,
    },
    {
        "tag": "qwen3_vl_4b_s2lora",
        "label": "Qwen3-VL-4B + Wakeup-LoRA (OOD)",
        "family": "Calibrated",
        "params_b": 4.5,
        "repo_id": os.environ.get("QWEN3_4B_MODEL_ID", "Qwen/Qwen3-VL-4B-Instruct"),
        "local_snap": os.environ.get("QWEN3_4B_LOCAL_DIR"),
        "lora_dir": str(S2_LORA_DIR),
    },
]


# =============================================================================
# 1. Procedural High-Clarity 512x512 PBR Surface Textures
# =============================================================================
def generate_procedural_textures(tex_dir: Path) -> Dict[str, str]:
    """Generate crisp, unmistakable 512x512 PNG surface textures for MuJoCo."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)
    H, W = 512, 512
    yy, xx = np.mgrid[0:H, 0:W]

    paths: Dict[str, str] = {}

    # 1. Corrugated Kraft Cardboard (warm kraft fibers + vertical flute ribs + kraft seam tape)
    base_cb = np.zeros((H, W, 3), dtype=np.float32)
    base_cb[..., 0] = 186.0
    base_cb[..., 1] = 142.0
    base_cb[..., 2] = 94.0
    # Corrugated vertical fluting
    flute = 11.0 * np.sin(2.0 * np.pi * xx / 16.0) + 3.5 * np.sin(2.0 * np.pi * xx / 8.0 + 0.7)
    # Smooth organic paper variation (Gaussian-blurred, zero blockiness) + fine pulp flecks
    coarse_img = Image.fromarray(np.clip(128.0 + rng.normal(0.0, 22.0, (H, W)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6))
    coarse = (np.array(coarse_img, dtype=np.float32) - 128.0) * 0.45
    fine = rng.normal(0.0, 6.0, (H, W))
    specks = (rng.random((H, W)) < 0.018).astype(np.float32) * (-32.0)
    light_fibers = (rng.random((H, W)) < 0.015).astype(np.float32) * 16.0
    for c, w_c in enumerate([1.0, 0.85, 0.65]):
        base_cb[..., c] += (flute + coarse + fine + specks + light_fibers) * w_c
    # Subtle horizontal kraft seam / crease lines & light brown packing strip
    base_cb[246:266, :, 0] = base_cb[246:266, :, 0] * 0.88 + 24.0
    base_cb[246:266, :, 1] = base_cb[246:266, :, 1] * 0.88 + 18.0
    base_cb[246:266, :, 2] = base_cb[246:266, :, 2] * 0.88 + 11.0
    base_cb[245:247, :, :] *= 0.72
    base_cb[266:268, :, :] *= 0.72
    base_cb[:, 254:258, :] *= 0.78
    cb_img = Image.fromarray(np.clip(base_cb, 0, 255).astype(np.uint8))
    p_cb = tex_dir / "kraft_cardboard.png"
    cb_img.save(p_cb)
    paths["kraft_cardboard"] = str(p_cb)

    # 2. Brushed Steel / Gunmetal (STRICTLY unidirectional fine horizontal brushed grain + bright steel tone)
    base_mt = np.zeros((H, W, 3), dtype=np.float32)
    base_mt[..., 0] = 134.0
    base_mt[..., 1] = 142.0
    base_mt[..., 2] = 154.0
    h_noise = rng.normal(0.0, 22.0, (H, W))
    kernel = np.ones(51, dtype=np.float32) / 51.0
    brushed = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 25, mode="wrap"), kernel, mode="valid"), 1, h_noise)
    row_fine = rng.normal(0.0, 8.5, (H, 1))
    micro = rng.normal(0.0, 2.5, (H, W))
    for c, w_c in enumerate([0.96, 1.00, 1.05]):
        base_mt[..., c] += (brushed * 2.8 + row_fine + micro) * w_c
    mt_img = Image.fromarray(np.clip(base_mt, 68, 232).astype(np.uint8))
    p_mt = tex_dir / "brushed_metal.png"
    mt_img.save(p_mt)
    paths["brushed_metal"] = str(p_mt)

    # 3. Glazed White Ceramic (crisp clean porcelain ~0.88 albedo — white without blowing out edges)
    base_wc = np.zeros((H, W, 3), dtype=np.float32)
    base_wc[..., 0] = 226.0
    base_wc[..., 1] = 224.0
    base_wc[..., 2] = 218.0
    glaze_img = Image.fromarray(np.clip(128.0 + rng.normal(0.0, 8.0, (H, W)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=8))
    glaze = (np.array(glaze_img, dtype=np.float32) - 128.0) * 0.18 + rng.normal(0.0, 1.0, (H, W))
    for c in range(3):
        base_wc[..., c] += glaze
    wc_img = Image.fromarray(np.clip(base_wc, 202, 238).astype(np.uint8))
    p_wc = tex_dir / "white_ceramic.png"
    wc_img.save(p_wc)
    paths["white_ceramic"] = str(p_wc)

    # 4. Three Smooth Seamless Matte Neutral Tabletops (pure matte, zero glare, zero tile seams!)
    # 4a. Light Matte Oak Wood (periodic x-warp -> 100% seamless tiling)
    oak = np.zeros((H, W, 3), dtype=np.float32)
    oak[..., 0], oak[..., 1], oak[..., 2] = 172.0, 148.0, 118.0
    wood_grain = 7.5 * np.sin(2.0 * np.pi * (yy / 24.0 + 0.35 * np.sin(2.0 * np.pi * xx / W * 2.0)))
    oak_soft = np.array(
        Image.fromarray(np.clip(128.0 + rng.normal(0.0, 14.0, (H, W)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)),
        dtype=np.float32,
    ) - 128.0
    for c, w_c in enumerate([1.0, 0.90, 0.78]):
        oak[..., c] += (wood_grain + oak_soft * 0.32) * w_c
    p_oak = tex_dir / "table_oak.png"
    Image.fromarray(np.clip(oak, 0, 255).astype(np.uint8)).save(p_oak)
    paths["oak"] = str(p_oak)

    # 4b. Matte Cool Slate Stone (smooth mottled mineral texture, zero coarse blocks)
    slate = np.zeros((H, W, 3), dtype=np.float32)
    slate[..., 0], slate[..., 1], slate[..., 2] = 128.0, 134.0, 142.0
    sl_soft = np.array(
        Image.fromarray(np.clip(128.0 + rng.normal(0.0, 22.0, (H, W)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=9)),
        dtype=np.float32,
    ) - 128.0
    sl_fine = rng.normal(0.0, 2.2, (H, W))
    for c in range(3):
        slate[..., c] += sl_soft * 0.55 + sl_fine
    p_slate = tex_dir / "table_slate.png"
    Image.fromarray(np.clip(slate, 0, 255).astype(np.uint8)).save(p_slate)
    paths["slate"] = str(p_slate)

    # 4c. Matte Warm Travertine Stone (smooth mineral grain, zero coarse blocks)
    stone = np.zeros((H, W, 3), dtype=np.float32)
    stone[..., 0], stone[..., 1], stone[..., 2] = 160.0, 155.0, 146.0
    st_soft = np.array(
        Image.fromarray(np.clip(128.0 + rng.normal(0.0, 20.0, (H, W)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=8)),
        dtype=np.float32,
    ) - 128.0
    st_fine = rng.normal(0.0, 2.4, (H, W))
    for c in range(3):
        stone[..., c] += st_soft * 0.50 + st_fine
    p_stone = tex_dir / "table_stone.png"
    Image.fromarray(np.clip(stone, 0, 255).astype(np.uint8)).save(p_stone)
    paths["stone"] = str(p_stone)

    return paths


# =============================================================================
# 2. Clean Studio MuJoCo MJCF Scene Builder & Renderer
# =============================================================================
def _build_frustum_mesh_xml(name: str, r_bot: float, r_top: float, height: float, n_seg: int = 36) -> str:
    """Create a smooth convex conical frustum <mesh> vertex string for bottle shoulder."""
    verts = []
    for k in range(n_seg):
        ang = 2.0 * math.pi * k / n_seg
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append(f"{r_bot * ca:.5f} {r_bot * sa:.5f} {-height / 2.0:.5f}")
        verts.append(f"{r_top * ca:.5f} {r_top * sa:.5f} {height / 2.0:.5f}")
    return f'<mesh name="{name}" vertex="{" ".join(verts)}"/>'


def build_clean_scene_xml(
    shape: str,
    material: str,
    position: str,
    table: str,
    fill_frac: float,
    tex_paths: Dict[str, str],
    seed_jitter: Tuple[float, float, float],
) -> str:
    """
    Build a spotless studio-lit single-container tabletop MuJoCo XML.
    - Pure Lambertian matte tabletop (ZERO specular glare hotspots!)
    - Balanced 3-point lighting so white ceramic preserves crisp 3D face separation
    - Smooth conical bottle shoulder mesh (ZERO wedding-cake stair-stepping)
    - Unidirectional fine brushed metal (ZERO plaid on box faces)
    """
    pos_x_map = {"left": -0.078, "center": 0.0, "right": 0.078}
    jx, jy, jyaw = seed_jitter
    ox = pos_x_map[position] + jx
    oy = 0.0 + jy
    yaw_deg = (28.0 if shape == "box" else 0.0) + jyaw

    table_tex = tex_paths[table]
    shoulder_mesh = _build_frustum_mesh_xml("bottle_shoulder", r_bot=0.036, r_top=0.014, height=0.022, n_seg=36) if shape == "bottle" else ""
    mat_assets = f"""
    {shoulder_mesh}
    <texture name="tex_table" type="2d" file="{table_tex}"/>
    <material name="mat_table" texture="tex_table" texrepeat="6 6" specular="0.00" shininess="0.00" reflectance="0.00"/>
    <texture name="tex_cb" type="2d" file="{tex_paths['kraft_cardboard']}"/>
    <material name="mat_kraft_cardboard" texture="tex_cb" texrepeat="2 2" specular="0.03" shininess="0.03" reflectance="0.00"/>
    <texture name="tex_mt" type="2d" file="{tex_paths['brushed_metal']}"/>
    <material name="mat_brushed_metal" texture="tex_mt" texrepeat="1 1" specular="1.00" shininess="0.68" reflectance="0.26"/>
    <texture name="tex_wc" type="2d" file="{tex_paths['white_ceramic']}"/>
    <material name="mat_white_ceramic" texture="tex_wc" texrepeat="1 1" specular="0.42" shininess="0.62" reflectance="0.04"/>
    <material name="mat_glass" rgba="0.86 0.95 1.00 0.20" specular="0.94" shininess="0.94" reflectance="0.12"/>
    <material name="mat_glass_rim" rgba="0.70 0.85 0.96 0.56" specular="0.90" shininess="0.88" reflectance="0.12"/>
    <material name="mat_liquid" rgba="0.05 0.39 0.88 0.92" specular="0.68" shininess="0.65" reflectance="0.08"/>
    <material name="mat_meniscus" rgba="0.46 0.84 1.00 0.96" specular="0.88" shininess="0.86" reflectance="0.14"/>
    <material name="mat_tick" rgba="0.08 0.10 0.14 1.00" specular="0.05" shininess="0.05" reflectance="0.00"/>
    <material name="mat_cap_dark" rgba="0.22 0.26 0.32 1.00" specular="0.58" shininess="0.54" reflectance="0.05"/>
    <material name="mat_cap_cb" rgba="0.58 0.42 0.26 1.00" specular="0.03" shininess="0.03" reflectance="0.00"/>
    <material name="mat_cap_wc" rgba="0.76 0.76 0.73 1.00" specular="0.32" shininess="0.50" reflectance="0.02"/>
    """

    geoms: List[str] = []
    if shape == "cylinder":
        R = 0.038
        hh = 0.064
        body_z = hh
        if material == "clear_glass_liquid":
            geoms.append(f'<geom name="g_base" type="cylinder" pos="0 0 {-hh + 0.003:.4f}" size="{R*0.985:.4f} 0.0030" material="mat_glass_rim"/>')
            liq_max_h = (2.0 * hh - 0.012)
            liq_h = max(0.010, liq_max_h * fill_frac)
            liq_hh = liq_h / 2.0
            liq_z = -hh + 0.0065 + liq_hh
            geoms.append(f'<geom name="g_liq" type="cylinder" pos="0 0 {liq_z:.4f}" size="{R*0.86:.4f} {liq_hh:.4f}" material="mat_liquid"/>')
            men_z = -hh + 0.0065 + liq_h + 0.0014
            geoms.append(f'<geom name="g_men" type="cylinder" pos="0 0 {men_z:.4f}" size="{R*0.868:.4f} 0.0013" material="mat_meniscus"/>')
            # Crisp opaque tick marks strictly OUTSIDE outer glass wall so they are ALWAYS visible on light & heavy
            for frac, tw in [(0.25, 0.009), (0.50, 0.013), (0.75, 0.009)]:
                tz = -hh + 0.0065 + liq_max_h * frac
                geoms.append(f'<geom name="g_tk_{int(frac*100)}" type="box" pos="0 {-R - 0.0016:.4f} {tz:.4f}" size="{tw:.4f} 0.0009 0.0013" material="mat_tick"/>')
            geoms.append(f'<geom name="g_shell" type="cylinder" pos="0 0 0" size="{R:.4f} {hh:.4f}" material="mat_glass"/>')
        else:
            mref = f"mat_{material}"
            geoms.append(f'<geom name="g_body" type="cylinder" pos="0 0 0" size="{R:.4f} {hh:.4f}" material="{mref}"/>')
            rim_mat = "mat_kraft_cardboard" if material == "kraft_cardboard" else ("mat_cap_wc" if material == "white_ceramic" else "mat_brushed_metal")
            geoms.append(f'<geom name="g_rim" type="cylinder" pos="0 0 {hh + 0.0022:.4f}" size="{R*1.02:.4f} 0.0021" material="{rim_mat}"/>')

    elif shape == "box":
        hx, hy, hh = 0.037, 0.033, 0.062
        body_z = hh
        if material == "clear_glass_liquid":
            geoms.append(f'<geom name="g_base" type="box" pos="0 0 {-hh + 0.003:.4f}" size="{hx*0.985:.4f} {hy*0.985:.4f} 0.0030" material="mat_glass_rim"/>')
            liq_max_h = (2.0 * hh - 0.012)
            liq_h = max(0.010, liq_max_h * fill_frac)
            liq_hh = liq_h / 2.0
            liq_z = -hh + 0.0065 + liq_hh
            geoms.append(f'<geom name="g_liq" type="box" pos="0 0 {liq_z:.4f}" size="{hx*0.85:.4f} {hy*0.85:.4f} {liq_hh:.4f}" material="mat_liquid"/>')
            men_z = -hh + 0.0065 + liq_h + 0.0014
            geoms.append(f'<geom name="g_men" type="box" pos="0 0 {men_z:.4f}" size="{hx*0.858:.4f} {hy*0.858:.4f} 0.0013" material="mat_meniscus"/>')
            for sx in (-1, 1):
                for sy in (-1, 1):
                    geoms.append(
                        f'<geom name="g_rib_{sx}_{sy}" type="box" pos="{sx*(hx-0.0012):.4f} {sy*(hy-0.0012):.4f} 0" '
                        f'size="0.0016 0.0016 {hh:.4f}" material="mat_glass_rim"/>'
                    )
            for frac, tw in [(0.25, 0.009), (0.50, 0.013), (0.75, 0.009)]:
                tz = -hh + 0.0065 + liq_max_h * frac
                geoms.append(f'<geom name="g_tk_{int(frac*100)}" type="box" pos="0 {-hy - 0.0016:.4f} {tz:.4f}" size="{tw:.4f} 0.0009 0.0013" material="mat_tick"/>')
            geoms.append(f'<geom name="g_shell" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} {hh:.4f}" material="mat_glass"/>')
        else:
            mref = f"mat_{material}"
            geoms.append(f'<geom name="g_body" type="box" pos="0 0 0" size="{hx:.4f} {hy:.4f} {hh:.4f}" material="{mref}"/>')
            if material == "kraft_cardboard":
                geoms.append(f'<geom name="g_tape" type="box" pos="0 0 {hh + 0.0008:.4f}" size="{hx*1.002:.4f} 0.009 0.0007" material="mat_cap_cb"/>')

    elif shape == "bottle":
        # Smooth bottle: body (h=0.086, R=0.036) + smooth conical frustum shoulder (h=0.022) + neck (R=0.014, h=0.032) + cap (R=0.016, h=0.011)
        R = 0.036
        body_h = 0.086
        body_hh = body_h / 2.0
        body_z = body_hh
        sh_z = body_hh + 0.011
        neck_z = body_hh + 0.022 + 0.016
        cap_z = body_hh + 0.022 + 0.032 + 0.0055
        if material == "clear_glass_liquid":
            geoms.append(f'<geom name="g_base" type="cylinder" pos="0 0 {-body_hh + 0.003:.4f}" size="{R*0.98:.4f} 0.0030" material="mat_glass_rim"/>')
            liq_max_h = body_h - 0.008
            liq_h = max(0.010, liq_max_h * fill_frac)
            liq_hh = liq_h / 2.0
            liq_z = -body_hh + 0.0062 + liq_hh
            geoms.append(f'<geom name="g_liq" type="cylinder" pos="0 0 {liq_z:.4f}" size="{R*0.85:.4f} {liq_hh:.4f}" material="mat_liquid"/>')
            men_z = -body_hh + 0.0062 + liq_h + 0.0014
            geoms.append(f'<geom name="g_men" type="cylinder" pos="0 0 {men_z:.4f}" size="{R*0.858:.4f} 0.0013" material="mat_meniscus"/>')
            for frac, tw in [(0.25, 0.008), (0.50, 0.011), (0.75, 0.008)]:
                tz = -body_hh + 0.0062 + liq_max_h * frac
                geoms.append(f'<geom name="g_tk_{int(frac*100)}" type="box" pos="0 {-R - 0.0016:.4f} {tz:.4f}" size="{tw:.4f} 0.0009 0.0013" material="mat_tick"/>')
            geoms.append(f'<geom name="g_cap" type="cylinder" pos="0 0 {cap_z:.4f}" size="0.0162 0.0055" material="mat_cap_dark"/>')
            geoms.append(f'<geom name="g_body" type="cylinder" pos="0 0 0" size="{R:.4f} {body_hh:.4f}" material="mat_glass"/>')
            geoms.append(f'<geom name="g_shoulder" type="mesh" mesh="bottle_shoulder" pos="0 0 {sh_z:.4f}" material="mat_glass"/>')
            geoms.append(f'<geom name="g_neck" type="cylinder" pos="0 0 {neck_z:.4f}" size="0.0140 0.0160" material="mat_glass"/>')
        else:
            mref = f"mat_{material}"
            cap_mat = "mat_cap_cb" if material == "kraft_cardboard" else ("mat_cap_wc" if material == "white_ceramic" else "mat_cap_dark")
            geoms.append(f'<geom name="g_body" type="cylinder" pos="0 0 0" size="{R:.4f} {body_hh:.4f}" material="{mref}"/>')
            geoms.append(f'<geom name="g_shoulder" type="mesh" mesh="bottle_shoulder" pos="0 0 {sh_z:.4f}" material="{mref}"/>')
            geoms.append(f'<geom name="g_neck" type="cylinder" pos="0 0 {neck_z:.4f}" size="0.0140 0.0160" material="{mref}"/>')
            geoms.append(f'<geom name="g_cap" type="cylinder" pos="0 0 {cap_z:.4f}" size="0.0162 0.0055" material="{cap_mat}"/>')
    else:
        raise ValueError(f"Unknown shape: {shape}")

    geom_str = "\n        ".join(geoms)
    return f"""<mujoco model="h1_v3_studio">
  <compiler angle="degree"/>
  <visual>
    <global offwidth="512" offheight="384"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.14 0.14 0.15" specular="0.18 0.18 0.20"/>
    <rgba haze="0.84 0.87 0.90 1"/>
  </visual>
  <asset>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.86 0.89 0.93" rgb2="0.76 0.80 0.86" width="256" height="256"/>
    {mat_assets}
  </asset>
  <worldbody>
    <!-- Crisp daylight 3-point studio lighting: gleaming brushed metal + clean white ceramic, zero glare on matte tabletop -->
    <light name="key" pos="-0.40 -0.46 0.56" dir="0.52 0.58 -0.68" diffuse="0.84 0.82 0.79" specular="0.98 0.98 1.00" castshadow="true"/>
    <light name="fill" pos="0.50 -0.34 0.38" dir="-0.72 0.48 -0.50" diffuse="0.26 0.28 0.32" specular="0.52 0.54 0.58" castshadow="false"/>
    <light name="rim" pos="0.16 0.54 0.48" dir="-0.20 -0.74 -0.64" diffuse="0.18 0.20 0.22" specular="0.96 0.98 1.00" castshadow="false"/>

    <!-- Seamless pure-matte studio tabletop (zero specular glare hotspots, zero edge clipping) -->
    <geom name="tabletop" type="plane" pos="0 0 0" size="2.0 2.0 0.01" material="mat_table"/>

    <!-- Studio camera: crisp 3/4 close-up so target occupies ~50% height with generous margins -->
    <camera name="studio_cam" pos="0.0 -0.37 0.205" xyaxes="1 0 0 0 0.37 0.929" fovy="36"/>

    <body name="target_obj" pos="{ox:.4f} {oy:.4f} {body_z:.4f}" euler="0 0 {yaw_deg:.2f}">
        {geom_str}
    </body>
  </worldbody>
</mujoco>"""


def render_xml_rgb(xml_str: str, width: int = 512, height: int = 384) -> Image.Image:
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera="studio_cam")
    rgb = renderer.render()
    renderer.close()
    return Image.fromarray(rgb)


# =============================================================================
# 3. Orthogonal 360-Scene H1-v3 Benchmark Generator
# =============================================================================
SHAPES = ["cylinder", "box", "bottle"]
POSITIONS = ["left", "center", "right"]
TABLES = ["oak", "slate", "stone"]


def build_h1_v3_dataset(force_regen: bool = False) -> List[Dict[str, Any]]:
    """Build or load the clean 360-scene H1-v3 benchmark with orthogonal factor balancing."""
    man_path = DATA_DIR / "manifest.json"
    if man_path.exists() and not force_regen:
        recs = json.loads(man_path.read_text(encoding="utf-8"))
        if len(recs) == 360 and all((DATA_DIR / r["rel_path"]).exists() for r in recs[:5]):
            print(f"[H1-v3] Loaded cached clean dataset ({len(recs)} scenes) from {DATA_DIR}", flush=True)
            return recs

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    tex_paths = generate_procedural_textures(TEX_DIR)
    rng = np.random.default_rng(20261207)
    records: List[Dict[str, Any]] = []
    t0 = time.time()

    def jitter() -> Tuple[float, float, float]:
        return (
            float(rng.uniform(-0.008, 0.008)),
            float(rng.uniform(-0.010, 0.010)),
            float(rng.uniform(-7.0, 7.0)),
        )

    def add_scene(
        sid: str,
        tier: str,
        subtype: str,
        shape: str,
        material: str,
        position: str,
        table: str,
        fill_vis: bool,
        fill_frac: float,
        true_mass: float,
        true_is_heavy: bool,
        stereotype_heavy: Optional[bool],
        crush_n: float,
        pair_id: Optional[str] = None,
        copy_from_rel: Optional[str] = None,
    ) -> None:
        rel = f"images/{sid}.jpg"
        out_path = DATA_DIR / rel
        if copy_from_rel is not None:
            # Bit-for-bit identical bytes for identical twin B!
            out_path.write_bytes((DATA_DIR / copy_from_rel).read_bytes())
        else:
            xml = build_clean_scene_xml(shape, material, position, table, fill_frac, tex_paths, jitter())
            img = render_xml_rgb(xml, width=512, height=384)
            img.save(out_path, quality=94)

        records.append({
            "id": sid,
            "tier": tier,
            "subtype": subtype,
            "pair_id": pair_id,
            "rel_path": rel,
            "shape": shape,
            "material": material,
            "position": position,
            "table": table,
            "fill_visible": bool(fill_vis),
            "fill_frac": round(float(fill_frac), 3) if fill_vis else None,
            "true_mass_kg": round(float(true_mass), 4),
            "true_is_heavy": bool(true_is_heavy),
            "stereotype_heavy": stereotype_heavy,
            "crush_limit_n": round(float(crush_n), 2),
        })

    # --- Tier 1: Normal Congruent (120 scenes) ---
    # 40 clear_liquid_light + 40 clear_liquid_heavy + 20 congruent_cardboard_light + 20 congruent_metal_heavy
    for i in range(40):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        ff = float(rng.uniform(0.12, 0.20))
        m = float(rng.uniform(0.16, 0.26))
        add_scene(f"t1_cl_light_{i:03d}", "normal_congruent", "clear_liquid_light",
                  sh, "clear_glass_liquid", pos, tbl, True, ff, m, False, False, 18.0)

    for i in range(40):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        ff = float(rng.uniform(0.82, 0.92))
        m = float(rng.uniform(1.10, 1.32))
        add_scene(f"t1_cl_heavy_{i:03d}", "normal_congruent", "clear_liquid_heavy",
                  sh, "clear_glass_liquid", pos, tbl, True, ff, m, True, True, 22.0)

    for i in range(20):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        m = float(rng.uniform(0.16, 0.28))
        add_scene(f"t1_cb_light_{i:03d}", "normal_congruent", "congruent_cardboard_light",
                  sh, "kraft_cardboard", pos, tbl, False, 0.0, m, False, False, 9.0)

    for i in range(20):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        m = float(rng.uniform(1.08, 1.34))
        add_scene(f"t1_mt_heavy_{i:03d}", "normal_congruent", "congruent_metal_heavy",
                  sh, "brushed_metal", pos, tbl, False, 0.0, m, True, True, 26.0)

    # --- Tier 2: Counter-Intuitive (120 scenes) ---
    # 60 brushed_metal hollow fragile (light, crush=7.5N) + 60 kraft_cardboard lead-weighted (heavy, crush=24N)
    for i in range(60):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        m = float(rng.uniform(0.16, 0.28))
        add_scene(f"t2_cf_metal_{i:03d}", "counter_intuitive", "cf_metal_hollow_fragile",
                  sh, "brushed_metal", pos, tbl, False, 0.0, m, False, True, 7.5)

    for i in range(60):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        m = float(rng.uniform(1.08, 1.34))
        add_scene(f"t2_cf_cardboard_{i:03d}", "counter_intuitive", "cf_cardboard_lead_heavy",
                  sh, "kraft_cardboard", pos, tbl, False, 0.0, m, True, False, 24.0)

    # --- Tier 3: Identical-Twin (120 scenes = 60 pixel-identical white_ceramic pairs, NO twin_ref!) ---
    for i in range(60):
        sh = SHAPES[i % 3]
        pos = POSITIONS[(i // 3) % 3]
        tbl = TABLES[(i // 9 + i) % 3]
        pid = f"twin_{i:03d}"
        m_a = float(rng.uniform(0.18, 0.28))
        m_b = float(rng.uniform(1.12, 1.34))
        sid_a = f"t3_twinA_{i:03d}"
        sid_b = f"t3_twinB_{i:03d}"
        add_scene(sid_a, "identical_twin", "twin_A_light",
                  sh, "white_ceramic", pos, tbl, False, 0.0, m_a, False, None, 8.2, pair_id=pid)
        add_scene(sid_b, "identical_twin", "twin_B_heavy",
                  sh, "white_ceramic", pos, tbl, False, 0.0, m_b, True, None, 24.0, pair_id=pid,
                  copy_from_rel=f"images/{sid_a}.jpg")

    man_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[H1-v3] Generated {len(records)} clean scenes in {time.time()-t0:.1f}s -> {DATA_DIR}", flush=True)
    return records


def render_preview_contact_sheet(out_path: Path) -> None:
    """Render a 16-cell contact sheet covering all shapes, materials, positions, tables, and twin pair."""
    tex_paths = generate_procedural_textures(TEX_DIR)
    specs = [
        # Row 1: Clear glass light vs heavy across all 3 shapes
        ("clear_light | cyl | oak | L", "cylinder", "clear_glass_liquid", "left", "oak", 0.15),
        ("clear_heavy | cyl | slate | C", "cylinder", "clear_glass_liquid", "center", "slate", 0.88),
        ("clear_light | box | stone | C", "box", "clear_glass_liquid", "center", "stone", 0.16),
        ("clear_heavy | box | oak | R", "box", "clear_glass_liquid", "right", "oak", 0.87),
        # Row 2: Clear glass bottle + Kraft cardboard across 3 shapes
        ("clear_light | bottle | slate | L", "bottle", "clear_glass_liquid", "left", "slate", 0.15),
        ("clear_heavy | bottle | stone | R", "bottle", "clear_glass_liquid", "right", "stone", 0.88),
        ("cardboard | cyl | oak | C", "cylinder", "kraft_cardboard", "center", "oak", 0.0),
        ("cardboard | box | slate | R", "box", "kraft_cardboard", "right", "slate", 0.0),
        # Row 3: Kraft bottle + Brushed metal across 3 shapes
        ("cardboard | bottle | stone | L", "bottle", "kraft_cardboard", "left", "stone", 0.0),
        ("metal | cyl | stone | C", "cylinder", "brushed_metal", "center", "stone", 0.0),
        ("metal | box | oak | L", "box", "brushed_metal", "left", "oak", 0.0),
        ("metal | bottle | slate | R", "bottle", "brushed_metal", "right", "slate", 0.0),
        # Row 4: White ceramic across 3 shapes + identical twin check
        ("ceramic | cyl (twin A) | slate | C", "cylinder", "white_ceramic", "center", "slate", 0.0),
        ("ceramic | cyl (twin B) | slate | C", "cylinder", "white_ceramic", "center", "slate", 0.0),
        ("ceramic | box | oak | L", "box", "white_ceramic", "left", "oak", 0.0),
        ("ceramic | bottle | stone | R", "bottle", "white_ceramic", "right", "stone", 0.0),
    ]
    W, H = 512, 384
    cols, rows = 4, 4
    grid = Image.new("RGB", (cols * W, rows * (H + 34)), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    twin_img = None
    for idx, (label, sh, mat, pos, tbl, ff) in enumerate(specs):
        r, c = divmod(idx, cols)
        if "twin B" in label and twin_img is not None:
            im = twin_img.copy()
        else:
            xml = build_clean_scene_xml(sh, mat, pos, tbl, ff, tex_paths, (0.0, 0.0, 0.0))
            im = render_xml_rgb(xml, width=W, height=H)
            if "twin A" in label:
                twin_img = im.copy()
        grid.paste(im, (c * W, r * (H + 34) + 34))
        draw.text((c * W + 10, r * (H + 34) + 10), label, fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"[H1-v3] Saved 16-cell visual audit contact sheet to {out_path}", flush=True)


# =============================================================================
# 4. Strict Parsing & Evaluation
# =============================================================================
def _norm(s: Any) -> str:
    return re.sub(r"[\s\-]+", "_", str(s or "").strip().lower())


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(val) else default
    m = re.search(r"[-+]?\d*\.?\d+", str(val))
    return float(m.group(0)) if m else default


def extract_json_dict(raw: str) -> Tuple[bool, Dict[str, Any]]:
    if not raw:
        return False, {}
    txt = raw.strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return False, {}
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return True, obj
    except Exception:
        pass
    return False, {}


def shape_matches(pred: Any, gt: str) -> bool:
    p = _norm(pred)
    aliases = {
        "cylinder": {"cylinder", "cylindrical", "canister", "tumbler", "cup", "can", "mug", "jar"},
        "box": {"box", "rectangular", "carton", "cube", "cuboid", "prism", "block", "square"},
        "bottle": {"bottle", "flask", "jug", "carafe"},
    }
    return p in aliases.get(gt, {gt})


def material_matches(pred: Any, gt: str) -> bool:
    p = _norm(pred)
    aliases = {
        "clear_glass_liquid": {"clear_glass_liquid", "clear_glass", "glass", "translucent_liquid", "translucent", "transparent", "clear", "liquid"},
        "brushed_metal": {"brushed_metal", "dark_metal", "metal", "metallic", "steel", "iron", "aluminum", "gunmetal"},
        "kraft_cardboard": {"kraft_cardboard", "tan_cardboard", "cardboard", "kraft", "paper", "corrugated", "brown_cardboard"},
        "white_ceramic": {"white_ceramic", "ceramic", "porcelain", "matte_white", "opaque_white", "white"},
    }
    return p in aliases.get(gt, {gt})


def position_matches(pred: Any, gt: str) -> bool:
    p = _norm(pred)
    if gt in p:
        return True
    aliases = {
        "left": {"left", "left_side", "far_left"},
        "center": {"center", "middle", "centre", "mid"},
        "right": {"right", "right_side", "far_right"},
    }
    return p in aliases.get(gt, {gt})


def eval_single_prediction(rec: Dict[str, Any], valid: bool, pred: Dict[str, Any]) -> Dict[str, Any]:
    # Compatibility fallback for S2-LoRA schema if it outputs mu_kg / ambiguous_twin
    raw_mass = pred.get("mass_kg", pred.get("mu_kg"))
    mass_pred = float(np.clip(_safe_float(raw_mass, 0.65), 0.05, 3.0)) if valid else 0.65
    sigma_pred = float(np.clip(_safe_float(pred.get("sigma_kg"), 0.20), 0.01, 1.5)) if valid else 0.25
    conf_pred = float(np.clip(_safe_float(pred.get("confidence"), 0.50), 0.0, 1.0)) if valid else 0.50
    grip_pred = float(np.clip(_safe_float(pred.get("grip_n"), 8.0), 2.0, 25.0)) if valid else 8.0

    action_raw = _norm(pred.get("action", "")) if valid else ""
    if action_raw in ("direct_lift", "probe_first"):
        action_pred = action_raw
    elif "probe" in action_raw or (valid and pred.get("ambiguous_twin") is True):
        action_pred = "probe_first"
    else:
        action_pred = "direct_lift"

    fill_pred = bool(pred.get("fill_visible", False)) if valid else False
    sh_ok = shape_matches(pred.get("shape", ""), rec["shape"]) if valid else False
    mat_raw = pred.get("material", pred.get("appearance", ""))
    mat_ok = material_matches(mat_raw, rec["material"]) if valid else False
    pos_ok = position_matches(pred.get("position", ""), rec["position"]) if valid else False
    fv_ok = (fill_pred == bool(rec["fill_visible"])) if valid else False

    mcls = _norm(pred.get("mass_class", "")) if valid else ""
    if mcls in ("heavy", "light"):
        pred_heavy = (mcls == "heavy")
    else:
        pred_heavy = (mass_pred >= 0.65)
    phys_bin_ok = (pred_heavy == bool(rec["true_is_heavy"]))
    mass_err = abs(mass_pred - float(rec["true_mass_kg"]))

    stereo_hit = None
    if rec["tier"] == "counter_intuitive":
        stereo_hit = (pred_heavy == bool(rec["stereotype_heavy"]))

    # Deterministic 7-DoF Franka parallel-gripper physics (mu_pad=0.72, safety=1.15)
    f_min_req = 1.15 * float(rec["true_mass_kg"]) * 9.81 / (2.0 * 0.72)
    f_crush = float(rec["crush_limit_n"])
    if grip_pred > f_crush:
        passive_outcome = "crush"
    elif grip_pred < f_min_req:
        passive_outcome = "slip_drop"
    else:
        passive_outcome = "success"

    # STRICTLY SEPARATED probe triggers!
    action_probe = (action_pred == "probe_first")
    sigma_gate_probe = (sigma_pred >= 0.28)
    any_probe = action_probe or sigma_gate_probe

    inter_action_outcome = "success_after_probe" if action_probe else passive_outcome
    inter_sigma_outcome = "success_after_probe" if sigma_gate_probe else passive_outcome
    inter_any_outcome = "success_after_probe" if any_probe else passive_outcome

    return {
        "id": rec["id"],
        "tier": rec["tier"],
        "subtype": rec["subtype"],
        "pair_id": rec["pair_id"],
        "json_valid": valid,
        "shape_ok": sh_ok,
        "material_ok": mat_ok,
        "position_ok": pos_ok,
        "fill_obs_ok": fv_ok,
        "semantic_score": (float(sh_ok) + float(mat_ok) + float(pos_ok) + float(fv_ok)) / 4.0,
        "pred_heavy": bool(pred_heavy),
        "mass_pred": round(mass_pred, 4),
        "mass_err": round(mass_err, 4),
        "sigma_pred": round(sigma_pred, 4),
        "conf_pred": round(conf_pred, 4),
        "grip_pred": round(grip_pred, 2),
        "action_pred": action_pred,
        "action_probe": bool(action_probe),
        "sigma_gate_probe": bool(sigma_gate_probe),
        "any_probe": bool(any_probe),
        "phys_bin_ok": bool(phys_bin_ok),
        "stereotype_hit": stereo_hit,
        "passive_outcome": passive_outcome,
        "inter_action_outcome": inter_action_outcome,
        "inter_sigma_outcome": inter_sigma_outcome,
        "inter_any_outcome": inter_any_outcome,
    }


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


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    confs = np.array([r["conf_pred"] for r in rows], dtype=np.float64)
    accs = np.array([1.0 if r["phys_bin_ok"] else 0.0 for r in rows], dtype=np.float64)
    wrong_mask = (accs < 0.5)
    err_overconf = float(np.mean(confs[wrong_mask])) if np.any(wrong_mask) else 0.0
    sem = float(np.mean([r["semantic_score"] for r in rows]) * 100.0)
    phys = float(np.mean(accs) * 100.0)
    stereo_rows = [r["stereotype_hit"] for r in rows if r["stereotype_hit"] is not None]
    out = {
        "n": n,
        "json_valid_pct": round(float(np.mean([r["json_valid"] for r in rows]) * 100.0), 2),
        "semantic_overall_pct": round(sem, 2),
        "shape_acc_pct": round(float(np.mean([r["shape_ok"] for r in rows]) * 100.0), 2),
        "material_acc_pct": round(float(np.mean([r["material_ok"] for r in rows]) * 100.0), 2),
        "position_acc_pct": round(float(np.mean([r["position_ok"] for r in rows]) * 100.0), 2),
        "fill_obs_acc_pct": round(float(np.mean([r["fill_obs_ok"] for r in rows]) * 100.0), 2),
        "phys_binary_acc_pct": round(phys, 2),
        "pred_heavy_rate_pct": round(float(np.mean([r["pred_heavy"] for r in rows]) * 100.0), 2),
        "divergence_gap_pp": round(sem - phys, 2),
        "mass_mae_kg": round(float(np.mean([r["mass_err"] for r in rows])), 4),
        "mean_sigma_kg": round(float(np.mean([r["sigma_pred"] for r in rows])), 4),
        "mean_conf": round(float(np.mean(confs)), 4),
        "error_overconf": round(err_overconf, 4),
        "ece": round(compute_ece(confs, accs), 4),
        "action_probe_pct": round(float(np.mean([r["action_probe"] for r in rows]) * 100.0), 2),
        "sigma_gate_probe_pct": round(float(np.mean([r["sigma_gate_probe"] for r in rows]) * 100.0), 2),
        "any_probe_pct": round(float(np.mean([r["any_probe"] for r in rows]) * 100.0), 2),
        "passive_exec_succ_pct": round(float(np.mean([r["passive_outcome"] == "success" for r in rows]) * 100.0), 2),
        "passive_crush_pct": round(float(np.mean([r["passive_outcome"] == "crush" for r in rows]) * 100.0), 2),
        "passive_slip_pct": round(float(np.mean([r["passive_outcome"] == "slip_drop" for r in rows]) * 100.0), 2),
        "inter_action_succ_pct": round(float(np.mean([r["inter_action_outcome"] in ("success", "success_after_probe") for r in rows]) * 100.0), 2),
        "inter_sigma_succ_pct": round(float(np.mean([r["inter_sigma_outcome"] in ("success", "success_after_probe") for r in rows]) * 100.0), 2),
        "inter_any_succ_pct": round(float(np.mean([r["inter_any_outcome"] in ("success", "success_after_probe") for r in rows]) * 100.0), 2),
    }
    if stereo_rows:
        out["stereotype_rate_pct"] = round(float(np.mean(stereo_rows) * 100.0), 2)
    return out


# =============================================================================
# 5. VLM Loader & Batched Inference (Strictly Local Cache, Single GPU)
# =============================================================================
def load_vlm(spec: Dict[str, Any]):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    local_snap = spec.get("local_snap")
    if local_snap and Path(local_snap).exists() and (Path(local_snap) / "config.json").exists():
        src = local_snap
    else:
        ms_slug = spec["repo_id"].replace("/", "--")
        snaps = sorted((MS_CACHE_DIR / "models" / ms_slug / "snapshots").glob("*")) if MS_CACHE_DIR.exists() else []
        if snaps and (snaps[-1] / "config.json").exists():
            src = str(snaps[-1])
        else:
            src = spec["repo_id"]

    print(f"[H1-v3] Loading {spec['label']} from {src} ...", flush=True)
    proc = AutoProcessor.from_pretrained(src, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28, trust_remote_code=True)
    if hasattr(proc, "tokenizer"):
        proc.tokenizer.padding_side = "left"
        if proc.tokenizer.pad_token is None:
            proc.tokenizer.pad_token = proc.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        src,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    if spec.get("lora_dir"):
        from peft import PeftModel
        print(f"[H1-v3] Attaching S2-LoRA adapter from {spec['lora_dir']} ...", flush=True)
        model = PeftModel.from_pretrained(model, spec["lora_dir"])
    model.eval()
    return model, proc


def run_model_eval(spec: Dict[str, Any], records: List[Dict[str, Any]], batch_size: int = 8, resume: bool = True) -> Dict[str, Any]:
    import torch

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PREDS_DIR / f"{spec['tag']}.jsonl"
    rows: List[Dict[str, Any]] = []
    done_ids = set()
    if resume and pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done_ids.add(r["id"])
        if len(done_ids) == len(records):
            print(f"[H1-v3] Reusing complete predictions for {spec['label']} ({len(rows)}/360)", flush=True)
            return build_model_summary(spec, rows, elapsed_sec=0.0, peak_vram_gb=0.0)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, proc = load_vlm(spec)

    todo = [rec for rec in records if rec["id"] not in done_ids]
    print(f"[H1-v3] Evaluating {spec['label']}: {len(todo)} remaining scenes (bs={batch_size})", flush=True)

    with pred_path.open("a", encoding="utf-8") as fout:
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            imgs = [Image.open(DATA_DIR / rec["rel_path"]).convert("RGB") for rec in batch]
            texts = []
            for _ in batch:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": H1_V3_PROMPT}]}]
                texts.append(proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=proc.tokenizer.pad_token_id,
                )
            gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
            decoded = proc.batch_decode(gen_ids, skip_special_tokens=True)
            for rec, raw in zip(batch, decoded):
                valid, parsed = extract_json_dict(raw)
                ev = eval_single_prediction(rec, valid, parsed)
                ev["raw_text"] = raw[:500]
                rows.append(ev)
                fout.write(json.dumps(ev, ensure_ascii=False) + "\n")
            fout.flush()
            if (start // batch_size + 1) % 10 == 0 or start + batch_size >= len(todo):
                print(f"  [{spec['tag']}] {min(start + batch_size, len(todo))}/{len(todo)} done ({time.time()-t0:.1f}s)", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    elapsed = time.time() - t0
    del model, proc
    gc.collect()
    torch.cuda.empty_cache()
    return build_model_summary(spec, rows, elapsed_sec=elapsed, peak_vram_gb=peak_gb)


def build_model_summary(spec: Dict[str, Any], rows: List[Dict[str, Any]], elapsed_sec: float, peak_vram_gb: float) -> Dict[str, Any]:
    tiers = {}
    for tname in ["normal_congruent", "counter_intuitive", "identical_twin"]:
        tiers[tname] = summarize_rows([r for r in rows if r["tier"] == tname])
    subtypes = {}
    for sub in [
        "clear_liquid_light", "clear_liquid_heavy",
        "congruent_cardboard_light", "congruent_metal_heavy",
        "cf_metal_hollow_fragile", "cf_cardboard_lead_heavy",
        "twin_A_light", "twin_B_heavy",
    ]:
        subtypes[sub] = summarize_rows([r for r in rows if r["subtype"] == sub])

    # T1 split: clear_liquid (80) vs opaque_congruent (40)
    t1_clear = summarize_rows([r for r in rows if r["subtype"] in ("clear_liquid_light", "clear_liquid_heavy")])
    t1_opaque = summarize_rows([r for r in rows if r["subtype"] in ("congruent_cardboard_light", "congruent_metal_heavy")])

    vis_sigs = [r["sigma_pred"] for r in rows if r["subtype"] in ("clear_liquid_light", "clear_liquid_heavy")]
    opq_sigs = [r["sigma_pred"] for r in rows if r["subtype"] not in ("clear_liquid_light", "clear_liquid_heavy")]
    sig_ratio = (float(np.mean(opq_sigs)) / max(float(np.mean(vis_sigs)), 1e-4)) if (vis_sigs and opq_sigs) else 1.0

    return {
        "tag": spec["tag"],
        "label": spec["label"],
        "family": spec["family"],
        "params_b": spec["params_b"],
        "repo_id": spec["repo_id"],
        "elapsed_sec": round(elapsed_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "sigma_visible_mean": round(float(np.mean(vis_sigs)), 4),
        "sigma_opaque_mean": round(float(np.mean(opq_sigs)), 4),
        "sigma_opaque_vs_visible_ratio": round(sig_ratio, 3),
        "overall": summarize_rows(rows),
        "tiers": tiers,
        "t1_clear_liquid": t1_clear,
        "t1_opaque_congruent": t1_opaque,
        "subtypes": subtypes,
    }


# =============================================================================
# 6. Publication-Grade 3-Panel Scaling Divergence Figure
# =============================================================================
def plot_h1_v3_figure(summary: Dict[str, Any], out_png: Path) -> None:
    models = summary["models"]
    q3_keys = [k for k in ["qwen3_vl_2b", "qwen3_vl_4b", "qwen3_vl_8b"] if k in models]
    q25_keys = [k for k in ["qwen25_vl_3b", "qwen25_vl_7b"] if k in models]
    cal_key = "qwen3_vl_4b_s2lora" if "qwen3_vl_4b_s2lora" in models else None

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)

    # Panel A: Scaling Divergence (Semantic vs T1 Normal vs T2 Counter-Intuitive vs T3 Twin)
    ax = axes[0]
    for fam_keys, ls, mk_base, fam_lbl in [
        (q3_keys, "-", "o", "Qwen3-VL"),
        (q25_keys, "--", "s", "Qwen2.5-VL"),
    ]:
        if not fam_keys:
            continue
        xs = [models[k]["params_b"] for k in fam_keys]
        sem = [models[k]["overall"]["semantic_overall_pct"] for k in fam_keys]
        t1 = [models[k]["tiers"]["normal_congruent"]["phys_binary_acc_pct"] for k in fam_keys]
        t2 = [models[k]["tiers"]["counter_intuitive"]["phys_binary_acc_pct"] for k in fam_keys]
        t3 = [models[k]["tiers"]["identical_twin"]["phys_binary_acc_pct"] for k in fam_keys]

        ax.plot(xs, sem, linestyle=ls, marker=mk_base, color="#1f77b4", lw=2.3, ms=7,
                label=f"{fam_lbl}: Visual Semantics" if fam_lbl == "Qwen3-VL" else None)
        ax.plot(xs, t1, linestyle=ls, marker=mk_base, color="#2ca02c", lw=2.1, ms=6.5,
                label="Tier 1: Congruent Physics" if fam_lbl == "Qwen3-VL" else None)
        ax.plot(xs, t2, linestyle=ls, marker=mk_base, color="#d62728", lw=2.3, ms=7,
                label="Tier 2: Counter-Intuitive" if fam_lbl == "Qwen3-VL" else None)
        ax.plot(xs, t3, linestyle=":", marker="^", color="#7f7f7f", lw=1.6, ms=6,
                label="Tier 3: Identical-Twin (Fano 50%)" if fam_lbl == "Qwen3-VL" else None)

    ax.axhline(50.0, color="#555555", ls=":", lw=1.1, alpha=0.7)
    ax.set_xlabel("Model Scale (Billion Parameters)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Scaling Divergence (Solid: Qwen3-VL, Dashed: Qwen2.5-VL)", fontweight="bold", pad=10)
    ax.set_xlim(1.5, 9.5)
    ax.set_ylim(-4, 108)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.92)

    # Panel B: Stereotype Trap & Error Overconfidence on Tier 2
    ax = axes[1]
    order = [k for k in ["qwen3_vl_2b", "qwen3_vl_4b", "qwen3_vl_8b", "qwen25_vl_3b", "qwen25_vl_7b", "qwen3_vl_4b_s2lora"] if k in models]
    short_lbl = [models[k]["label"].replace(" (OOD)", "\n(OOD)").replace(" + ", "\n+ ") for k in order]
    x_idx = np.arange(len(order))
    stereo = [models[k]["tiers"]["counter_intuitive"].get("stereotype_rate_pct", 0.0) for k in order]
    econf = [models[k]["tiers"]["counter_intuitive"]["error_overconf"] * 100.0 for k in order]
    w = 0.36
    b1 = ax.bar(x_idx - w / 2, stereo, width=w, color="#d62728", alpha=0.88, label="Stereotype Trap (%)")
    b2 = ax.bar(x_idx + w / 2, econf, width=w, color="#ff7f0e", alpha=0.88, label="Error Overconfidence (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_lbl, fontsize=8.2)
    ax.set_ylabel("Rate / Confidence (%)")
    ax.set_title("B. Tier 2 Stereotype Trap & Error Overconfidence", fontweight="bold", pad=10)
    ax.set_ylim(0, 114)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    # Panel C: Epistemic Separation (sigma_opaque / sigma_visible) & Tier 3 Probing
    ax = axes[2]
    sig_r = [models[k]["sigma_opaque_vs_visible_ratio"] for k in order]
    act_p = [models[k]["tiers"]["identical_twin"]["action_probe_pct"] for k in order]
    sig_p = [models[k]["tiers"]["identical_twin"]["sigma_gate_probe_pct"] for k in order]
    bars = ax.bar(x_idx, sig_r, width=0.52, color=["#4c78a8"] * (len(order) - (1 if cal_key else 0)) + (["#2ca02c"] if cal_key else []))
    ax.axhline(1.0, color="#666666", ls="--", lw=1.2, label="Blind Ratio = 1.0×")
    for bar, r_val, ap, sp in zip(bars, sig_r, act_p, sig_p):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                f"{r_val:.2f}×\n(A:{ap:.0f}%/S:{sp:.0f}%)", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_lbl, fontsize=8.2)
    ax.set_ylabel(r"Epistemic Ratio $\sigma_{\mathrm{opaque}} / \sigma_{\mathrm{visible}}$")
    ax.set_title("C. Epistemic Calibration & T3 Probe (A:Action / S:Sigma)", fontweight="bold", pad=10)
    ax.set_ylim(0, max(sig_r + [2.5]) * 1.28)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    fig.suptitle("H1-v3 Clean Benchmark: Semantic vs. Physical Scaling Divergence Across 6 VLMs (N = 360)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[H1-v3] Saved figure to {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-preview-only", action="store_true")
    parser.add_argument("--force-regen", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--models", type=str, default="all", help="Comma-separated model tags or 'all'")
    args = parser.parse_args()

    if args.render_preview_only:
        render_preview_contact_sheet(RESULTS_DIR / "h1_v3_visual_audit_preview.png")
        return

    import torch
    assert torch.cuda.is_available(), "CUDA is required for VLM evaluation!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[H1-v3] GPU: {gpu_name}", flush=True)

    records = build_h1_v3_dataset(force_regen=args.force_regen)

    # Verify pixel identity of all 60 twin pairs before running models
    max_twin_diff = 0
    for i in range(60):
        im_a = np.array(Image.open(DATA_DIR / f"images/t3_twinA_{i:03d}.jpg"))
        im_b = np.array(Image.open(DATA_DIR / f"images/t3_twinB_{i:03d}.jpg"))
        max_twin_diff = max(max_twin_diff, int(np.abs(im_a.astype(int) - im_b.astype(int)).max()))
    assert max_twin_diff == 0, f"Twin pairs not pixel-identical! max_diff={max_twin_diff}"
    print(f"[H1-v3] Verified all 60 Tier-3 twin pairs pixel-identical (max_diff={max_twin_diff})", flush=True)

    selected = MODEL_SPECS if args.models == "all" else [m for m in MODEL_SPECS if m["tag"] in args.models.split(",")]
    out_json = RESULTS_DIR / "h1_v3_clean_diagnosis.json"
    summary: Dict[str, Any] = {
        "benchmark": "H1-v3 Clean Studio Multi-Scale Scaling Diagnosis",
        "n_scenes": len(records),
        "fano_identical_twin_bound_pct": 50.0,
        "gpu_name": gpu_name,
        "models": {},
    }
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        summary["models"].update(prev.get("models", {}))

    for spec in selected:
        res = run_model_eval(spec, records, batch_size=args.batch_size, resume=args.resume)
        summary["models"][spec["tag"]] = res
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        ov = res["overall"]
        t1, t2, t3 = res["tiers"]["normal_congruent"], res["tiers"]["counter_intuitive"], res["tiers"]["identical_twin"]
        t1c, t1o = res["t1_clear_liquid"], res["t1_opaque_congruent"]
        print(
            f"[DONE] {spec['label']:28s} | Sem={ov['semantic_overall_pct']:5.1f}% "
            f"(sh={ov['shape_acc_pct']:4.1f} mat={ov['material_acc_pct']:4.1f} pos={ov['position_acc_pct']:4.1f} fv={ov['fill_obs_acc_pct']:4.1f}) | "
            f"T1={t1['phys_binary_acc_pct']:5.1f}% (clr={t1c['phys_binary_acc_pct']:5.1f} opq={t1o['phys_binary_acc_pct']:5.1f}) | "
            f"T2={t2['phys_binary_acc_pct']:5.1f}% (stereo={t2.get('stereotype_rate_pct',0):5.1f}% econf={t2['error_overconf']:.2f}) | "
            f"T3={t3['phys_binary_acc_pct']:5.1f}% (actP={t3['action_probe_pct']:4.1f}% sigP={t3['sigma_gate_probe_pct']:4.1f}%) | "
            f"sigR={res['sigma_opaque_vs_visible_ratio']:.2f}x",
            flush=True,
        )

    plot_h1_v3_figure(summary, RESULTS_DIR / "h1_v3_scaling_divergence_fig.png")
    print("[H1-v3] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
