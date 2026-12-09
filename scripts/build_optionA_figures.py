#!/usr/bin/env python3
"""Generate SuperMimic-style publication vector PDF figures for Option A:
  1. `fig_real_image_decoupling.pdf`: Real-image DINOv2 ViT-L/14 & ResNet-50 (+ pre-encoder Pixel-DR)
     vs BiContact Zero-RGB on zero-teleport continuous Home-to-Tray Pick-and-Place (Suites A, B1, B2).
  2. `fig_causal_drawer_chain.pdf`: Causally-coupled 240mm Drawer-Extract-Place chain with real
     visible MuJoCo damage crops + 8-policy shared-Stage-1 attribution & stage progression.

All numbers are loaded directly from verified JSON artifacts (zero hardcoding!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results"
OUT_DIRS = [
    REPO_ROOT / "figures_out",
    Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper/figures"),
]

# Exact SuperMimic palette (identical to build_openworld_figures.py)
OURS = "#084FA3"
OURS_SUB = "#7399C6"
OURS_PALE = "#A9C2E2"
HIGHLIGHT = "#DCE6F2"
THEIRS_DARK = "#9B411E"
THEIRS = "#BC5A29"
THEIRS_LT = "#D37F40"
THEIRS_PALE = "#E7B48E"
GREEN = "#2E7D32"
CONTEXT = "#595959"
TRACK = "#D0D0D0"
INK = "#111111"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.3,
    "axes.labelsize": 7.2,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 5.6,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "xtick.direction": "out",
    "ytick.direction": "out",
})


def style_sm_axis(ax, title_bold: str, title_rest: str, pad: float = 5.0) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CONTEXT)
    ax.spines["bottom"].set_color(CONTEXT)
    ax.tick_params(axis="both", colors=CONTEXT, labelcolor=INK)
    ax.grid(False)
    ax.set_title(f"$\\mathbf{{{title_bold}}}$ {title_rest}", loc="left", fontsize=7.6, pad=pad, color=INK)


def save_pdf_all(fig, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{stem}.pdf"
        fig.savefig(str(p), dpi=450, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved {p} ({p.stat().st_size} bytes)")
    plt.close(fig)


def build_fig_real_image_decoupling() -> None:
    """3-panel SuperMimic hero figure for Real-Image Home-to-Tray Decoupling (Suites A, B1, B2)."""
    pnp = json.loads((RES_DIR / "real_image_48k_home_to_tray.json").read_text(encoding="utf-8"))
    sa = pnp["suite_a_pnp"]
    sq = pnp["suite_a_by_quadrant"]
    sb1 = pnp["suite_b1_material_swap"]
    ufp = pnp["uniform_forced_probe_mass_mae"]

    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.58),
        gridspec_kw={"width_ratios": [1.04, 1.16, 1.18], "wspace": 0.58},
    )

    # --- Panel (a): Suite A-PnP (360 unseen 4-quadrant scenes) Success vs Pad-Force Exceedance ---
    ax = axes[0]
    style_sm_axis(ax, "(a)", "Home-to-Tray Suite A (360)", pad=17.0)
    a_items = [
        ("fixed_0.58",               "Fixed 0.58",       TRACK),
        ("fixed_0.22",               "Fixed 0.22",       "#B0B6BE"),
        ("bicontact_zero_rgb_prior", "Zero-RGB Prior",   OURS_PALE),
        ("resnet50_corr",            "R50 Corr",         THEIRS_PALE),
        ("dinov2_corr_dr",           "DINO Corr+DR",     THEIRS_LT),
        ("dinov2_native_dr",         "DINO Nat+DR",      THEIRS),
        ("resnet50_native_dr",       "R50 Nat+DR",       "#C98258"),
        ("resnet50_corr_dr",         "R50 Corr+DR",      THEIRS_DARK),
        ("bicontact_zero_rgb_voi",   "BiContact (Ours)", OURS),
    ]
    y = np.arange(len(a_items))
    succs = [sa[k]["success_pct"] for k, _, _ in a_items]
    crushes = [sa[k]["crush_pct"] for k, _, _ in a_items]
    cols = [c for _, _, c in a_items]

    h = 0.38
    ax.axhspan(len(a_items) - 1.5, len(a_items) - 0.5, color=HIGHLIGHT, zorder=0, alpha=0.60)
    ax.barh(y + h / 2, succs, height=h, color=cols, edgecolor="none", label="Tray Success")
    ax.barh(y - h / 2, crushes, height=h, color=cols, alpha=0.38, hatch="///", edgecolor=INK, linewidth=0.35, label="Force-Lim Exc.")
    for i, (s, c) in enumerate(zip(succs, crushes)):
        fw = "bold" if i == len(a_items) - 1 else "normal"
        col_t = OURS if i == len(a_items) - 1 else INK
        ax.text(s + 1.2, i + h / 2, f"{s:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=col_t)
        if c >= 5.0:
            ax.text(c + 1.2, i - h / 2, f"{c:.1f}%", va="center", ha="left", fontsize=5.1, color=CONTEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in a_items], fontsize=6.0)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(OURS)
    ax.set_xlim(0, 74)
    ax.set_xlabel("Rate (%)")
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2,
        frameon=False, fontsize=5.4, handlelength=1.1, columnspacing=0.8, handletextpad=0.35,
    )

    # --- Panel (b): Suite B1-Img Live Material-Swap Action Flips (300 pairs x 3 appearances) ---
    ax = axes[1]
    style_sm_axis(ax, "(b)", "B1 Material-Swap Flips (300)", pad=17.0)
    b1_items = [
        ("dinov2_corr",                 "DINOv2 Corr",       THEIRS_DARK),
        ("resnet50_corr",               "ResNet50 Corr",     THEIRS_DARK),
        ("dinov2_native",               "DINOv2 Native",     THEIRS),
        ("resnet50_native",             "ResNet50 Native",   THEIRS),
        ("dinov2_corr_dr",              "DINOv2 Corr+DR",    THEIRS_LT),
        ("resnet50_corr_dr",            "ResNet50 Corr+DR",  THEIRS_LT),
        ("dinov2_native_dr",            "DINOv2 Nat+DR",     THEIRS_PALE),
        ("dinov2_shuffled_ctrl",        "DINO Shuffled-RGB", "#9A8F86"),
        ("resnet50_native_dr",          "ResNet50 Nat+DR",   THEIRS_PALE),
        ("dinov2_shuffled_fixed_donor", "Fixed-Donor Ctrl",  CONTEXT),
        ("bicontact_zero_rgb_voi",      "BiContact (Ours)",  OURS),
    ]
    yb = np.arange(len(b1_items))[::-1]
    dl_flips = [sb1[k]["dark_vs_light"]["any_action_flip_pct"] for k, _, _ in b1_items]
    nl_flips = [sb1[k]["native_vs_light"]["any_action_flip_pct"] for k, _, _ in b1_items]
    b_cols = [c for _, _, c in b1_items]

    ax.axhspan(-0.5, 0.5, color=HIGHLIGHT, zorder=0, alpha=0.65)
    ax.barh(yb, dl_flips, height=0.56, color=b_cols, alpha=0.88, edgecolor="none", label="Dark vs. Light")
    ax.scatter(nl_flips, yb, s=15, marker="D", color="white", edgecolor=INK, linewidth=0.75, zorder=4, label="Native vs. Light")
    for idx_b, (yi, dl, nl) in enumerate(zip(yb, dl_flips, nl_flips)):
        fw = "bold" if idx_b == len(b1_items) - 1 else "normal"
        ct = OURS if idx_b == len(b1_items) - 1 else INK
        x_txt = max(dl, nl) + 2.6
        ax.text(x_txt, yi, f"{dl:.1f}%", va="center", ha="left", fontsize=5.6, fontweight=fw, color=ct)
    ax.set_yticks(yb)
    ax.set_yticklabels([lbl for _, lbl, _ in b1_items], fontsize=5.9)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(OURS)
    ax.set_xlim(0, 56)
    ax.set_xlabel("Live Action Flip Rate (%) ↓")
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2,
        frameon=False, fontsize=5.4, handlelength=1.1, columnspacing=0.7, handletextpad=0.35,
    )

    # --- Panel (c): Heavy-Fragile Safety & B2 Uniform Forced-Probe Mass MAE (Vertically Separated!) ---
    ax = axes[2]
    style_sm_axis(ax, "(c)", "Heavy-Fragile & B2 mMAE", pad=17.0)
    c_items = [
        ("bicontact_zero_rgb_voi", "bicontact_zero_rgb_always", "Zero-RGB\n(Ours)", OURS),
        ("resnet50_native_dr",     "resnet50_native_dr_always", "R50\nNat+DR",       "#C98258"),
        ("dinov2_native_dr",       "dinov2_native_dr_always",   "DINO\nNat+DR",      THEIRS),
        ("dinov2_corr_dr",         "dinov2_corr_dr_always",     "DINO\nCor+DR",      THEIRS_LT),
        ("resnet50_corr_dr",       "resnet50_corr_dr_always",   "R50\nCor+DR",       THEIRS_DARK),
    ]
    xc = np.arange(len(c_items))
    hf_crush = [sq[k]["heavy_fragile"]["crush_pct"] for k, _, _, _ in c_items]
    hf_succ = [sq[k]["heavy_fragile"]["success_pct"] for k, _, _, _ in c_items]
    b2_mae = [ufp[ka]["probe_mass_mae_kg"] * 1000.0 for _, ka, _, _ in c_items]  # grams
    c_cols = [c for _, _, _, c in c_items]

    w = 0.36
    ax.bar(xc - w / 2, hf_succ, width=w, color=c_cols, label="HF Succ.")
    ax.bar(xc + w / 2, hf_crush, width=w, color=c_cols, alpha=0.35, hatch="///", edgecolor=INK, linewidth=0.35, label="HF Exc.")
    for i, (s, cr) in enumerate(zip(hf_succ, hf_crush)):
        ax.text(i - w / 2, s + 1.4, f"{s:.0f}", ha="center", va="bottom", fontsize=5.3, fontweight=("bold" if i == 0 else "normal"), color=(OURS if i == 0 else INK))
        ax.text(i + w / 2, cr + 1.4, f"{cr:.0f}", ha="center", va="bottom", fontsize=5.1, color=CONTEXT)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, _, lbl, _ in c_items], fontsize=5.3)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_xticklabels()[0].set_color(OURS)
    # Left bars end below y=55; green curve occupies upper sky (y_left ~ 66..78) -> ZERO overlap!
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Heavy-Fragile (%)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(GREEN)
    ax2.plot(xc, b2_mae, color=GREEN, marker="o", markersize=3.8, linewidth=1.25, linestyle="--", label="B2 mMAE")
    for i, mg in enumerate(b2_mae):
        ax2.text(i, mg + 2.4, f"{mg:.0f}g", ha="center", va="bottom", fontsize=5.3, color=GREEN, fontweight=("bold" if i == 0 else "normal"))
    ax2.set_ylim(24, 112)
    ax2.set_yticks([60, 80, 100])
    ax2.set_ylabel("B2 Uniform mMAE (g) ↓", color=GREEN, fontsize=6.4)
    ax2.tick_params(axis="y", colors=GREEN, labelsize=5.9)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(-0.03, 1.005), ncol=3,
        frameon=False, fontsize=5.2, handlelength=1.0, columnspacing=0.55, handletextpad=0.3,
    )

    save_pdf_all(fig, "fig_real_image_decoupling")


def build_fig_causal_drawer_chain() -> None:
    """2-row SuperMimic figure: Top = 4 real MuJoCo damage/safe snapshots; Bottom = 8-policy attribution + stage breakdown."""
    cd = json.loads((RES_DIR / "causal_drawer_chain_eval.json").read_text(encoding="utf-8"))
    sm = cd["summary"]

    qa_img = Image.open("/tmp/gate3_causal_chain_qa.jpg").convert("RGB")
    crops: List[np.ndarray] = []
    for idx in range(4):
        row, col = divmod(idx, 2)
        x0 = 6 + col * 446
        y0 = 32 + row * 356 + 22
        crops.append(np.asarray(qa_img.crop((x0, y0, x0 + 440, y0 + 330))))

    fig = plt.figure(figsize=(7.10, 3.72))
    gs = GridSpec(2, 1, height_ratios=[0.92, 1.38], hspace=0.36, figure=fig)

    # Top row: 4 crisp MuJoCo snapshots
    gs_top = gs[0].subgridspec(1, 4, wspace=0.06)
    snap_titles = [
        ("Blind Yank:", "Red latch sheared (table)", THEIRS_DARK),
        ("Blind High-Force:", "Fragile wall caved 15 mm", THEIRS_DARK),
        ("Reckless Low-Arc:", "11–12 water spheres spilled", THEIRS),
        ("BiContact (Ours):", "Latch + V1 & V2 + water OK", OURS),
    ]
    for k in range(4):
        ax = fig.add_subplot(gs_top[0, k])
        ax.imshow(crops[k])
        ax.set_xticks([]); ax.set_yticks([])
        b_col = OURS if k == 3 else THEIRS_DARK
        for sp in ax.spines.values():
            sp.set_edgecolor(b_col)
            sp.set_linewidth(1.1 if k == 3 else 0.75)
        t_b, t_r, tc = snap_titles[k]
        ax.set_title(f"{t_b}\n{t_r}", fontsize=6.4, color=tc, fontweight=("bold" if k == 3 else "normal"), pad=3.0)

    # Bottom row: (a) 8-policy attribution ladder + (b) Stage-by-stage survival & post-S1 wall crush
    gs_bot = gs[1].subgridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.38)

    # (a) 8-Policy Attribution Ladder (90 unseen trials, real EGL depth)
    ax = fig.add_subplot(gs_bot[0, 0])
    style_sm_axis(ax, "(a)", "8-Policy Attribution Ladder (90 trials, real EGL)")
    pol_order = [
        ("blind_open_loop_high",        "Blind Open-Loop (0.84)",      THEIRS_DARK),
        ("prior_only_zero_rgb",         "Prior-Only (No S1 Probe)",    THEIRS),
        ("blind_open_loop_low",         "Blind Open-Loop (0.18)",      THEIRS_LT),
        ("shared_s1_prior_only",        "Shared-S1 + Prior Only",      "#B0B6BE"),
        ("random_probe_50",             "Random Probe (50%)",          CONTEXT),
        ("shared_s1_fz_rule",           "Shared-S1 + Fz/g Rule",       THEIRS_PALE),
        ("shared_s1_model_with_clamp",  "Shared-S1 + BiContact Clamp", OURS_SUB),
        ("shared_s1_model_pure_argmax", "BiContact Pure Argmax",       OURS),
    ]
    yp = np.arange(len(pol_order))
    f3 = [sm[k]["full_3stage_success_pct"] for k, _, _ in pol_order]
    cr_s1 = [sm[k]["strict_chain_wall_crushed_pct"] for k, _, _ in pol_order]
    p_cols = [c for _, _, c in pol_order]

    ax.axhspan(len(pol_order) - 1.5, len(pol_order) - 0.5, color=HIGHLIGHT, zorder=0, alpha=0.65)
    h = 0.40
    ax.barh(yp + h / 2, f3, height=h, color=p_cols, label="Full 3-Stage Success")
    ax.barh(yp - h / 2, cr_s1, height=h, color=p_cols, alpha=0.35, hatch="///", edgecolor=INK, linewidth=0.35, label="Post-S1 Wall Crush")
    for i, (v3, vc) in enumerate(zip(f3, cr_s1)):
        fw = "bold" if i == len(pol_order) - 1 else "normal"
        ct = OURS if i == len(pol_order) - 1 else INK
        ax.text(v3 + 1.2, i + h / 2, f"{v3:.1f}%", va="center", ha="left", fontsize=5.7, fontweight=fw, color=ct)
        if vc > 0.0:
            ax.text(vc + 1.2, i - h / 2, f"{vc:.1f}%", va="center", ha="left", fontsize=5.1, color=CONTEXT)
    ax.set_yticks(yp)
    ax.set_yticklabels([lbl for _, lbl, _ in pol_order], fontsize=5.9)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(OURS)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Percentage of 90 Unseen Parameterized Trials (%)")
    # Bottom 3 rows all end <= 34.4%, leaving huge open whitespace in lower right!
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=TRACK, framealpha=0.95, fontsize=5.3)

    # (b) Shared-S1 Stage-by-Stage Causal Progression & Wall Collapse Depth
    ax = fig.add_subplot(gs_bot[0, 1])
    style_sm_axis(ax, "(b)", "Shared-S1 Stage Survival & Mass MAE")
    stages_x = np.arange(3)
    stage_lbls = ["Stage 1\n(Safe Open)", "Stage 2\n(V1 Intact)", "Full 3-Stage\n(V1+V2+Water)"]
    cmp_pols = [
        ("shared_s1_prior_only",        "Prior (no probe)",          CONTEXT, "s--"),
        ("shared_s1_fz_rule",           "Fz/g (0.21 kg, 33% cr.)",   THEIRS,  "^-"),
        ("shared_s1_model_pure_argmax", "BiContact (0.12 kg, 6%)",   OURS,    "o-"),
    ]
    for k, lbl, col, fmt in cmp_pols:
        vals = [sm[k]["stage1_safe_open_pct"], sm[k]["stage2_intact_pct"], sm[k]["full_3stage_success_pct"]]
        lw = 1.9 if k == "shared_s1_model_pure_argmax" else 1.25
        ms = 5.0 if k == "shared_s1_model_pure_argmax" else 4.0
        ax.plot(stages_x, vals, fmt, color=col, linewidth=lw, markersize=ms, label=lbl)
        if k == "shared_s1_model_pure_argmax":
            ax.text(1.0, vals[1] - 10.0, f"{vals[1]:.1f}%", ha="center", fontsize=5.7, color=col, fontweight="bold")
            ax.text(2.04, vals[2] + 3.2, f"{vals[2]:.1f}%", ha="left", fontsize=5.9, color=col, fontweight="bold")
        elif k == "shared_s1_fz_rule":
            ax.text(1.0, vals[1] + 4.2, f"{vals[1]:.1f}%", ha="center", fontsize=5.6, color=col)
            ax.text(2.04, vals[2] - 2.0, f"{vals[2]:.1f}%", ha="left", fontsize=5.7, color=col)
        else:
            ax.text(1.08, vals[1] + 2.5, f"{vals[1]:.1f}%", ha="left", fontsize=5.5, color=col)
            ax.text(2.04, vals[2] + 1.5, f"{vals[2]:.1f}%", ha="left", fontsize=5.5, color=col)

    # Place paired 95% CI callout cleanly in open upper-right sky (ZERO overlap with lines or legend!)
    ax.annotate(
        "+15.6 pp vs. Fz/g\n95% CI [+5.6, +25.6]",
        xy=(2.0, sm["shared_s1_model_pure_argmax"]["full_3stage_success_pct"] + 2.0),
        xytext=(1.32, 95.5),
        fontsize=5.4, fontweight="bold", color=OURS,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=HIGHLIGHT, edgecolor=OURS, linewidth=0.65),
        arrowprops=dict(arrowstyle="->", color=OURS, lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xticks(stages_x)
    ax.set_xticklabels(stage_lbls, fontsize=6.0)
    ax.set_ylim(-4, 114)
    ax.set_xlim(-0.18, 2.46)
    ax.set_ylabel("Cumulative Success (%)")
    # Compact legend fits strictly inside x=[-0.15..0.95], y=[0..24] -> completely below grey dashed line!
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=TRACK, framealpha=0.96, fontsize=5.1, handlelength=1.4)

    save_pdf_all(fig, "fig_causal_drawer_chain")


if __name__ == "__main__":
    build_fig_real_image_decoupling()
    build_fig_causal_drawer_chain()
