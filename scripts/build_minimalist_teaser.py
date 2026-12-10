#!/usr/bin/env python3
"""Build a minimalist ICML Oral / SuperMimic-style Figure 1 Teaser for BiContact.

Layout (7.05 x 2.86 in, pure white canvas, strictly 2 accents: #084FA3 cobalt & #BC5A29 terracotta):
  - Left (~56%): 2x2 razor-sharp, 1:1 true-aspect-ratio MuJoCo renders from verified benchmark logs
      (top-right status pills in open white sky so the Franka arm is 100% unobstructed!):
      (a) Texture swap, identical 3D physics (Suite B1 sid=820178):
          DINOv2+DR slips (empty tray) vs. BiContact Zero-RGB places upright on tray.
      (b) Identical appearance, hidden mechanics (240 mm Drawer Chain seed=700000):
          Blind open-loop shears red latch & squashes cup vs. BiContact completes all 3 stages intact.
  - Right (~44%): Ultra-minimalist Visual-Physical Decoupling principle (ONLY 1 central cobalt node,
      zero nested flowchart boxes, true circular severed RGB link, 1:1 RGB & 4:3 Metric-Depth swatches,
      vector 500 Hz wrist-wrench waveform, and 3 crisp typographic headline numbers).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

ASSET_DIR = Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper/figures/assets/teaser_v8")
OUT_PDFS = [
    Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper/figures/physbelief_teaser.pdf"),
    Path("/Users/nahida/phd资料汇编/Spatio-Physical-Reasoning/figures_out/physbelief_teaser.pdf"),
]
OUT_PNGS = [
    Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper/figures/physbelief_teaser.png"),
    Path("/Users/nahida/phd资料汇编/Spatio-Physical-Reasoning/assets/bicontact_teaser.png"),
]

OURS = "#084FA3"
OURS_TINT = "#EEF4FB"
THEIRS = "#BC5A29"
INK = "#111827"
SLATE = "#52606D"
MUTED = "#94A3B8"
RULE = "#CBD5E1"
WHITE = "#FFFFFF"

FIG_W, FIG_H = 7.05, 2.86

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _crop_exact_aspect(
    name: str,
    rect_w_norm: float,
    rect_h_norm: float,
    x_span_frac: tuple[float, float] = (0.0, 1.0),
    y_center_frac: float = 0.50,
) -> np.ndarray:
    """Crop image to match the EXACT physical W/H aspect ratio of its target axes box (ZERO distortion!)."""
    im = Image.open(ASSET_DIR / name).convert("RGB")
    W, H = im.size
    target_ar = (rect_w_norm * FIG_W) / (rect_h_norm * FIG_H)

    x0 = int(round(W * x_span_frac[0]))
    x1 = int(round(W * x_span_frac[1]))
    cw = x1 - x0
    ch = int(round(cw / target_ar))
    if ch > H:
        ch = H
        cw = int(round(ch * target_ar))
        cx = int(round(0.5 * (x0 + x1)))
        x0 = max(0, min(W - cw, cx - cw // 2))
        x1 = x0 + cw

    cy = int(round(H * y_center_frac))
    y0 = max(0, min(H - ch, cy - ch // 2))
    y1 = y0 + ch
    return np.asarray(im.crop((x0, y0, x1, y1)))


def _place_photo(
    fig: plt.Figure,
    rect: list[float],
    img: np.ndarray,
    border_col: str,
    border_lw: float,
    badge_text: str,
    badge_bg: str,
    sub_tag: str | None = None,
) -> None:
    ax = fig.add_axes(rect)
    ax.imshow(img, aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(border_lw)
    # Place status pill cleanly in empty TOP-RIGHT white sky (zero overlap with Franka arm on left!)
    ax.text(
        0.975, 0.955, badge_text,
        transform=ax.transAxes, ha="right", va="top",
        fontsize=5.5, fontweight="bold", color=WHITE,
        bbox=dict(boxstyle="round,pad=0.21,rounding_size=0.18", facecolor=badge_bg, edgecolor="none", alpha=0.93),
    )
    if sub_tag:
        ax.text(
            0.975, 0.052, sub_tag,
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.0, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.17,rounding_size=0.14", facecolor=WHITE, edgecolor=border_col, linewidth=0.55, alpha=0.91),
        )


def build_minimalist_teaser() -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # LEFT COLUMN (x in [0.005, 0.555]): 2x2 True-Aspect Real MuJoCo Contrast
    # =========================================================================
    pw, ph = 0.270, 0.415  # physical aspect = 1.9035 / 1.1869 = 1.604 (clean 16:10 widescreen)

    # Exact aspect-matched crops with top elbow headroom & trimmed lower floor!
    img_pnp_fail = _crop_exact_aspect("pnp_rgb_fail.png",    pw, ph, x_span_frac=(0.02, 0.98), y_center_frac=0.52)
    img_pnp_ok   = _crop_exact_aspect("pnp_ours_ok.png",     pw, ph, x_span_frac=(0.02, 0.98), y_center_frac=0.52)
    img_ch_fail  = _crop_exact_aspect("chain_blind_dmg.png", pw, ph, x_span_frac=(0.03, 0.97), y_center_frac=0.50)
    img_ch_ok    = _crop_exact_aspect("chain_ours_ok.png",   pw, ph, x_span_frac=(0.03, 0.97), y_center_frac=0.50)

    # Row 1 Header
    ax.text(0.005, 0.968, "(a) Texture swap, identical 3D physics", fontsize=7.2, fontweight="bold", color=INK, va="center")
    ax.text(0.555, 0.968, "Suite B1 · real UV swap", fontsize=5.8, color=SLATE, va="center", ha="right")

    _place_photo(
        fig, [0.005, 0.524, pw, ph], img_pnp_fail,
        border_col=THEIRS, border_lw=1.0,
        badge_text=r"$\times$  DINOv2+DR slips", badge_bg=THEIRS,
        sub_tag="Empty tray (e=0.18)",
    )
    _place_photo(
        fig, [0.285, 0.524, pw, ph], img_pnp_ok,
        border_col=OURS, border_lw=1.25,
        badge_text=r"$\checkmark$  BiContact (Zero-RGB)", badge_bg=OURS,
        sub_tag="Upright on tray (e=0.30)",
    )

    # Row 2 Header
    ax.text(0.005, 0.465, "(b) Identical appearance, hidden mechanics", fontsize=7.2, fontweight="bold", color=INK, va="center")
    ax.text(0.555, 0.465, "240 mm drawer chain", fontsize=5.8, color=SLATE, va="center", ha="right")

    _place_photo(
        fig, [0.005, 0.020, pw, ph], img_ch_fail,
        border_col=THEIRS, border_lw=1.0,
        badge_text=r"$\times$  Blind open-loop", badge_bg=THEIRS,
        sub_tag="Latch broken · 15 mm crush",
    )
    _place_photo(
        fig, [0.285, 0.020, pw, ph], img_ch_ok,
        border_col=OURS, border_lw=1.25,
        badge_text=r"$\checkmark$  BiContact (pure neural)", badge_bg=OURS,
        sub_tag="All 3 stages intact · 0 spills",
    )

    # =========================================================================
    # SUBTLE VERTICAL HAIRLINE DIVIDER
    # =========================================================================
    ax.plot([0.574, 0.574], [0.022, 0.978], color=RULE, linewidth=0.75)

    # =========================================================================
    # RIGHT COLUMN (x in [0.592, 0.996]): Minimalist Decoupling Architecture
    # =========================================================================
    ax.text(0.592, 0.968, "(c) Decouple appearance from contact", fontsize=7.2, fontweight="bold", color=OURS, va="center")

    # --- Top Isolated Visual Stream (exact 1:1 physical squares!) ---
    sq_in = 0.405  # exact square in inches
    sq_w = sq_in / FIG_W
    sq_h = sq_in / FIG_H
    rgb_nat = _crop_exact_aspect("swatch_rgb_native.png", sq_w, sq_h, x_span_frac=(0.10, 0.90), y_center_frac=0.50)
    rgb_brz = _crop_exact_aspect("swatch_rgb_bronze.png", sq_w, sq_h, x_span_frac=(0.10, 0.90), y_center_frac=0.50)

    x_s1, x_s2 = 0.594, 0.594 + sq_w + 0.008
    y_s = 0.764
    for xs_i, im_s, lbl_s in [(x_s1, rgb_nat, "Native"), (x_s2, rgb_brz, "Swapped")]:
        ax_s = fig.add_axes([xs_i, y_s, sq_w, sq_h])
        ax_s.imshow(im_s, aspect="equal")
        ax_s.set_xticks([]); ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_edgecolor(MUTED); sp.set_linewidth(0.6)
        ax.text(xs_i + sq_w * 0.5, y_s - 0.022, lbl_s, fontsize=5.1, color=SLATE, ha="center", va="center")

    x_rgb_mid = 0.5 * (x_s1 + x_s2 + sq_w)
    ax.text(x_rgb_mid, y_s + sq_h + 0.026, "RGB appearance", fontsize=5.6, fontweight="bold", color=SLATE, ha="center", va="center")

    # Muted dashed arrow -> Visual Prior Only (borderless text!)
    ax.add_patch(FancyArrowPatch(
        (x_s2 + sq_w + 0.008, y_s + 0.5 * sq_h), (0.784, y_s + 0.5 * sq_h),
        arrowstyle="-|>,head_length=3.5,head_width=2.2",
        linestyle="--", linewidth=0.95, color=MUTED,
    ))
    ax.text(0.792, y_s + 0.5 * sq_h + 0.022, "Visual Prior Only", fontsize=6.5, fontweight="bold", color=SLATE, va="center", ha="left")
    ax.text(0.792, y_s + 0.5 * sq_h - 0.024, "Frozen VLM gate · 0 edits", fontsize=5.3, color=MUTED, va="center", ha="left")

    # Iconic SEVERED link between RGB and Contact World Model — TRUE GEOMETRIC CIRCLE via scatter!
    ax.plot([0.822, 0.822], [0.762, 0.625], color=THEIRS, linestyle=":", linewidth=1.0, alpha=0.80, zorder=3)
    ax.scatter([0.822], [0.695], s=140, color=THEIRS, edgecolors=WHITE, linewidths=0.9, zorder=5)
    ax.text(0.822, 0.694, r"$\times$", fontsize=7.8, fontweight="bold", color=WHITE, ha="center", va="center", zorder=6)
    ax.text(0.842, 0.695, "Zero RGB to contact", fontsize=5.6, fontweight="bold", color=THEIRS, ha="left", va="center")

    # Ultra-soft horizontal divider separating isolated RGB stream from physical world model
    ax.plot([0.592, 0.994], [0.648, 0.648], color="#E5E7EB", linestyle="--", linewidth=0.65)

    # --- Bottom Bold Zero-RGB Bidirectional Contact Stream (y in [0.245, 0.615]) ---
    # 1. Exact 4:3 Metric 3D Depth Swatch (ZERO horizontal stretching!)
    dep_h_in = 0.455
    dep_w_in = dep_h_in * (4.0 / 3.0)
    dep_w = dep_w_in / FIG_W
    dep_h = dep_h_in / FIG_H
    dep_x = x_rgb_mid - 0.5 * dep_w
    dep_y = 0.454
    dep_map = _crop_exact_aspect("swatch_depth_only.png", dep_w, dep_h, x_span_frac=(0.06, 0.94), y_center_frac=0.50)

    ax_d = fig.add_axes([dep_x, dep_y, dep_w, dep_h])
    ax_d.imshow(dep_map, aspect="equal")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor(OURS); sp.set_linewidth(0.85)
    ax.text(x_rgb_mid, dep_y - 0.024, "Metric 3D Depth", fontsize=5.5, fontweight="bold", color=OURS, ha="center", va="center")

    # 2. Vector 500 Hz Wrist-Wrench Waveform (crisp breathing room for F_z(t)!)
    w_x, w_y, w_w, w_h = 0.598, 0.286, 0.114, 0.106
    ax_w = fig.add_axes([w_x, w_y, w_w, w_h])
    t_w = np.linspace(0, 1, 140)
    f_w = 0.08 + 0.58 / (1.0 + np.exp(-16 * (t_w - 0.36))) + 0.042 * np.sin(24 * t_w) * (t_w > 0.37)
    ax_w.fill_between(t_w, 0, f_w, color=OURS_TINT, alpha=0.95)
    ax_w.plot(t_w, f_w, color=OURS, linewidth=1.25)
    ax_w.set_xlim(0, 1); ax_w.set_ylim(0, 1.02)
    ax_w.set_xticks([]); ax_w.set_yticks([])
    ax_w.text(0.07, 0.72, r"$F_z(t)$", fontsize=5.4, color=OURS, fontweight="bold", va="center")
    for sp in ax_w.spines.values():
        sp.set_edgecolor(OURS); sp.set_linewidth(0.75)
    ax.text(x_rgb_mid, w_y - 0.024, "500 Hz Wrench", fontsize=5.5, fontweight="bold", color=OURS, ha="center", va="center")

    # Converging bold cobalt arrows into the SINGLE central hero node
    for (x_in, y_in, y_dst) in [
        (dep_x + dep_w + 0.006, dep_y + 0.5 * dep_h, 0.488),
        (w_x + w_w + 0.006,     w_y + 0.5 * w_h,     0.388),
    ]:
        ax.add_patch(FancyArrowPatch(
            (x_in, y_in), (0.760, y_dst),
            arrowstyle="-|>,head_length=4.0,head_width=2.5",
            linewidth=1.25, color=OURS,
        ))

    # THE SINGLE CENTRAL COBALT PILL
    ax.add_patch(FancyBboxPatch(
        (0.763, 0.312), 0.118, 0.252,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=OURS, edgecolor="none", zorder=4,
    ))
    ax.text(0.822, 0.514, "BiContact", fontsize=7.6, fontweight="bold", color=WHITE, ha="center", va="center", zorder=5)
    ax.text(0.822, 0.440, "One Zero-RGB\nBidirectional\nWorld Model", fontsize=5.5, color="#E2EEFA", ha="center", va="center", linespacing=1.28, zorder=5)
    ax.text(0.822, 0.344, "5.17M · 3D", fontsize=5.1, fontweight="bold", color="#BAE6FD", ha="center", va="center", zorder=5)

    # Three clean borderless bidirectional outputs fanning right
    outputs = [
        (0.526, "Forward",   "contact trace",  "-|>,head_length=3.5,head_width=2.2"),
        (0.436, "Inverse",   "mass & risk",    "<|-|>,head_length=3.3,head_width=2.1"),
        (0.346, "VoI Probe", "6.2 N safe act", "-|>,head_length=3.5,head_width=2.2"),
    ]
    for y_o, title_o, sub_o, astyle in outputs:
        ax.add_patch(FancyArrowPatch(
            (0.883, y_o), (0.914, y_o),
            arrowstyle=astyle, linewidth=1.15, color=OURS,
        ))
        ax.text(0.919, y_o + 0.017, title_o, fontsize=6.2, fontweight="bold", color=INK, ha="left", va="center")
        ax.text(0.919, y_o - 0.022, sub_o, fontsize=5.1, color=SLATE, ha="left", va="center")

    # --- Minimalist Bottom Typographic Takeaway Strip ---
    ax.plot([0.592, 0.994], [0.212, 0.212], color=RULE, linewidth=0.75)

    metrics = [
        (0.658, "0.0%",  "Swap Flips",       "vs. 10–43% RGB"),
        (0.795, "10.0%", "Force-Lim Exc.",   "lowest (55.3% succ.)"),
        (0.930, "66.7%", "3-Stage Chain",    "vs. 51.1% Fz/g"),
    ]
    for idx_m, (xm, big_v, m_lbl, m_sub) in enumerate(metrics):
        ax.text(xm, 0.152, big_v, fontsize=10.8, fontweight="bold", color=OURS, ha="center", va="center")
        ax.text(xm, 0.086, m_lbl, fontsize=5.8, fontweight="bold", color=INK, ha="center", va="center")
        ax.text(xm, 0.038, m_sub, fontsize=5.0, color=SLATE, ha="center", va="center")
        if idx_m < 2:
            x_div = xm + 0.068
            ax.plot([x_div, x_div], [0.030, 0.188], color="#E5E7EB", linewidth=0.65)

    for p in OUT_PDFS:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=450, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved {p} ({p.stat().st_size} bytes)")
    for p in OUT_PNGS:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved {p} ({p.stat().st_size} bytes)")
    plt.close(fig)


if __name__ == "__main__":
    build_minimalist_teaser()
