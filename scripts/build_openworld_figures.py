#!/usr/bin/env python3
"""Generate publication-grade SuperMimic-style vector PDF figures for the BiContact
Open-World 10x Scaling, Clutter-Aware Geometry, Visual-Physical Decoupling, and
Cluttered Closed-Loop / Domain-Shift benchmarks directly from verified JSONs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = Path(os.environ.get("SPR_RESULTS_DIR", str(REPO_ROOT / "results")))
_PAPER_FIG_ENV = os.environ.get("SPR_PAPER_FIG_DIR", "")
OUT_DIRS = [REPO_ROOT / "figures_out"] + ([Path(_PAPER_FIG_ENV)] if _PAPER_FIG_ENV else [])

# SuperMimic exact hex palette (identical to build_paper_figures.py)
OURS = "#084FA3"
OURS_SUB = "#7399C6"
OURS_PALE = "#A9C2E2"
HIGHLIGHT = "#DCE6F2"
THEIRS_DARK = "#9B411E"
THEIRS = "#BC5A29"
THEIRS_LT = "#D37F40"
GREEN = "#2E7D32"
GREEN_LT = "#66BB6A"
CONTEXT = "#595959"
TRACK = "#D0D0D0"
REGION = "#F2F2F2"
INK = "#111111"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 7.6,
    "axes.labelsize": 7.6,
    "axes.titlesize": 8.1,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.1,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
})


def style_sm_axis(ax, title_bold: str, title_rest: str) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CONTEXT)
    ax.spines["bottom"].set_color(CONTEXT)
    ax.tick_params(axis="both", colors=CONTEXT, labelcolor=INK)
    ax.grid(False)
    ax.set_title(
        f"$\\mathbf{{{title_bold}}}$ {title_rest}",
        loc="left", fontsize=8.0, pad=5.0, color=INK,
    )


def save_pdf_all(fig, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{stem}.pdf"
        fig.savefig(str(p), dpi=450, bbox_inches="tight", pad_inches=0.025)
        print(f"Saved {p} ({p.stat().st_size} bytes)")
    plt.close(fig)


def build_fig_openworld_scaling_and_decoupling() -> None:
    """3-panel hero figure:
      (a) 10x Open-World Data Scaling Curve (16k -> 210k + iso-step control + Legacy 1x)
      (b) Clutter-Aware & Metric-Scale 3D Representation Ablations (YCB, Neighbor, EGL, RealPost)
      (c) Dual-Regime Visual-Physical Decoupling (Texture-Swap Flip% vs PhysSwap Mass-Rank & YCB mMAE)
    """
    d = json.load(open(RES_DIR / "openworld_10x_scaling_and_ablations.json"))
    runs = d["runs"]
    leg = d["legacy_1x_12fam"]

    fig, axes = plt.subplots(
        1, 3, figsize=(7.05, 2.15),
        gridspec_kw={"width_ratios": [1.12, 1.06, 1.14], "wspace": 0.44},
    )

    # --- (a) 10x Open-World Data Scaling Curve ---
    ax = axes[0]
    style_sm_axis(ax, "(a)", "10$\\times$ data scaling (unseen real meshes)")

    scale_keys = ["scale_16k_1x", "scale_32k_2x", "scale_64k_4x", "scale_128k_8x", "bicontact_210k_dual384"]
    xs_k = np.array([16, 32, 64, 128, 210], dtype=float)
    s3 = [runs["bicontact_210k_dual384"], runs["bicontact_210k_s102"], runs["bicontact_210k_s202"]]

    def _get_curve(metric_fn):
        vals = [metric_fn(runs[k]) for k in scale_keys[:-1]]
        vals.append(float(np.mean([metric_fn(r) for r in s3])))
        std_last = float(np.std([metric_fn(r) for r in s3]))
        return np.array(vals), std_last

    y_ycb, sd_ycb = _get_curve(lambda r: r["splits"]["ood_ycb"]["risk_auroc"] * 100)
    y_mp, sd_mp = _get_curve(lambda r: r["splits"]["ood_mesh_proc"]["risk_auroc"] * 100)
    y_egl, sd_egl = _get_curve(lambda r: r["splits"]["ood_egl_clutter"]["risk_auroc"] * 100)
    y_post, sd_post = _get_curve(lambda r: r["real_probe_posterior"]["real_post_risk_auroc"] * 100)

    ax.set_xscale("log", base=2)
    ax.plot(xs_k, y_mp, color=OURS_SUB, lw=1.25, marker="s", ms=3.0, label="GSO/LIBERO/Proc")
    ax.plot(xs_k, y_egl, color=GREEN, lw=1.30, marker="^", ms=3.2, label="EGL depth (114 OOD)")
    ax.plot(xs_k, y_ycb, color=OURS, lw=1.55, marker="o", ms=3.5, label="Unseen YCB (68)")
    ax.plot(xs_k, y_post, color=THEIRS, lw=1.35, ls="--", marker="D", ms=2.9, label="Real-probe post.")

    # Error bars on 3-seed 210k endpoint
    for yv, sd, col in [(y_mp[-1], sd_mp, OURS_SUB), (y_egl[-1], sd_egl, GREEN), (y_ycb[-1], sd_ycb, OURS), (y_post[-1], sd_post, THEIRS)]:
        ax.errorbar(xs_k[-1], yv, yerr=sd, fmt="none", ecolor=col, elinewidth=0.9, capsize=2.0, zorder=5)

    # Equal-step control (16k, 5,760 steps) hollow markers
    iso = runs["scale_16k_iso_steps"]
    ax.scatter([16.0], [iso["splits"]["ood_ycb"]["risk_auroc"] * 100], s=20, facecolors="white", edgecolors=OURS, linewidths=0.95, zorder=6)
    ax.scatter([16.0], [iso["splits"]["ood_egl_clutter"]["risk_auroc"] * 100], s=20, facecolors="white", edgecolors=GREEN, linewidths=0.95, zorder=6, marker="^")
    ax.annotate("Iso-step\n(5.8k st.)", xy=(16.0, iso["splits"]["ood_ycb"]["risk_auroc"] * 100),
                xytext=(24.0, 72.4), fontsize=5.2, color=CONTEXT,
                arrowprops=dict(arrowstyle="->", color=CONTEXT, lw=0.55, shrinkA=1, shrinkB=2))

    # Legacy 1x horizontal reference line (label placed cleanly BELOW line to never touch legend)
    leg_ycb = leg["ood_ycb"]["risk_auroc"] * 100
    ax.axhline(leg_ycb, color=TRACK, ls=":", lw=0.9, zorder=1)
    ax.text(220, leg_ycb - 0.45, f"Legacy 1\u00d7 YCB ({leg_ycb:.1f})", fontsize=5.1, color=CONTEXT, ha="right", va="top")

    # End labels with clear horizontal margin past x=210
    ax.text(238, y_mp[-1] + 0.3, f"{y_mp[-1]:.1f}", fontsize=5.6, color=OURS_SUB, fontweight="bold", va="center")
    ax.text(238, y_egl[-1] + 0.65, f"{y_egl[-1]:.1f}", fontsize=5.6, color=GREEN, fontweight="bold", va="center")
    ax.text(238, y_ycb[-1] - 0.75, f"{y_ycb[-1]:.1f}", fontsize=5.6, color=OURS, fontweight="bold", va="center")
    ax.text(238, y_post[-1] - 0.2, f"{y_post[-1]:.1f}", fontsize=5.6, color=THEIRS, fontweight="bold", va="center")

    ax.set_xticks(xs_k)
    ax.set_xticklabels(["16k", "32k", "64k", "128k", "210k"], fontsize=6.2)
    ax.minorticks_off()
    ax.set_xlim(12.8, 355.0)
    ax.set_ylim(66.0, 92.5)
    ax.set_yticks([68, 74, 80, 86, 92])
    ax.set_xlabel("Seen training trajectories")
    ax.set_ylabel("OOD Risk AUROC (%)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.14), frameon=False,
              handlelength=1.05, handletextpad=0.32, labelspacing=0.15, fontsize=5.2)

    # --- (b) Clutter-Aware & Metric-Scale 3D Geometry Ablations (210k) ---
    ax = axes[1]
    style_sm_axis(ax, "(b)", "3D geometry ablations (210k)")

    ab_labels = ["Dual-384\n(Ours)", "Merged\nCloud", "Dual-256\n(2.4M)", "Unit\nSphere", "Target\nOnly"]
    ab_keys = ["bicontact_210k_dual384", "ablate_merged_cloud", "ablate_dual256_2.4M", "ablate_unit_sphere", "ablate_target_only"]
    x = np.arange(len(ab_keys))
    w = 0.25

    v_ycb = [runs[k]["splits"]["ood_ycb"]["risk_auroc"] * 100 for k in ab_keys]
    v_nbr = [runs[k]["splits"]["ood_ycb"]["mode_aurocs"]["neighbor"] * 100 for k in ab_keys]
    v_egl = [runs[k]["splits"]["ood_egl_clutter"]["risk_auroc"] * 100 for k in ab_keys]

    ax.bar(x - w, v_ycb, width=w, color=OURS, edgecolor="none", label="YCB overall")
    ax.bar(x,     v_nbr, width=w, color=THEIRS, edgecolor="none", label="YCB neighbor")
    ax.bar(x + w, v_egl, width=w, color=OURS_SUB, edgecolor="none", label="EGL depth")

    # Clean annotations in open whitespace (zero bar collisions!)
    ax.annotate("\u221212.8 pp*", xy=(4.0, v_nbr[4] + 2.4), xytext=(4.0, 85.4),
                fontsize=5.4, fontweight="bold", color=THEIRS_DARK, ha="center",
                arrowprops=dict(arrowstyle="->", color=THEIRS_DARK, lw=0.65, shrinkA=1, shrinkB=1))
    ax.text(4.0, v_nbr[4] + 0.45, f"{v_nbr[4]:.1f}", fontsize=4.6, color=THEIRS_DARK, ha="center", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.90))
    ax.text(3 - w - 0.02, v_ycb[3] + 0.5, f"{v_ycb[3]:.1f}", fontsize=5.1, color=OURS, ha="center", fontweight="bold")
    ax.text(0 - w - 0.04, v_ycb[0] + 0.55, f"{v_ycb[0]:.1f}", fontsize=5.1, color=OURS, ha="center", fontweight="bold")
    ax.text(0 + 0.02,     v_nbr[0] + 0.55, f"{v_nbr[0]:.1f}", fontsize=5.1, color=THEIRS_DARK, ha="center", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(ab_labels, fontsize=5.25)
    ax.set_xlim(-0.62, 4.62)
    ax.set_ylim(64.0, 93.8)
    ax.set_yticks([65, 70, 75, 80, 85, 90])
    ax.set_ylabel("OOD Risk AUROC (%)")
    ax.legend(loc="upper right", ncol=1, frameon=False, handlelength=0.95,
              handletextpad=0.32, labelspacing=0.14, fontsize=5.25)

    # --- (c) Dual-Regime Visual-Physical Decoupling (Paired Interventions) ---
    ax = axes[2]
    style_sm_axis(ax, "(c)", "Visual\u2013physical decoupling (210k)")

    dec_keys = [
        "bicontact_210k_dual384",
        "ablate_entangled_native_rgb_dr",
        "ablate_entangled_native_rgb",
        "ablate_entangled_corr_rgb_dr",
        "ablate_entangled_corr_rgb",
    ]
    dec_labels = ["Zero-RGB\n(Ours)", "Nat.\n+DR", "Native\nRGB", "Corr.\n+DR", "Corr.\nRGB"]
    xd = np.arange(len(dec_keys))
    wd = 0.34

    ps_rank = [runs[k]["intervention_2_phys_swap"]["phys_swap_pair_rank_acc"] * 100 for k in dec_keys]
    tx_flip = [runs[k]["intervention_1_texture_swap"]["ood_ycb"]["risk_flip_rate"] * 100 for k in dec_keys]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(THEIRS)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.tick_params(axis="y", colors=THEIRS, labelcolor=THEIRS_DARK, labelsize=6.4)

    ax.bar(xd - wd / 2, ps_rank, width=wd, color=[OURS, OURS_SUB, OURS_PALE, OURS_SUB, "#C9D3DF"])
    ax2.bar(xd + wd / 2, tx_flip, width=wd, color=[GREEN, THEIRS_LT, THEIRS, THEIRS_LT, THEIRS_DARK])

    # Non-overlapping value annotations
    ax2.text(0.05, 0.32, "0.0%", fontsize=5.35, fontweight="bold", color=GREEN, ha="left", va="bottom")
    for idx in range(1, len(dec_keys)):
        ax2.text(idx + wd / 2 + 0.03, tx_flip[idx] + 0.28, f"{tx_flip[idx]:.1f}%", fontsize=5.0, color=THEIRS_DARK, ha="center", va="bottom")
    ax.text(0 - wd / 2 - 0.02, ps_rank[0] + 0.38, f"{ps_rank[0]:.1f}", fontsize=5.15, color=OURS, fontweight="bold", ha="center")
    ax.text(4 - wd / 2 - 0.06, ps_rank[4] + 0.38, f"{ps_rank[4]:.1f}", fontsize=5.15, color=CONTEXT, fontweight="bold", ha="center")
    ax.annotate("mMAE 0.250 kg\n(+24.6%)", xy=(4 - wd / 2 - 0.06, ps_rank[4] + 1.35), xytext=(2.85, 94.3),
                fontsize=5.0, color=THEIRS_DARK, ha="center",
                arrowprops=dict(arrowstyle="->", color=THEIRS_DARK, lw=0.55, shrinkA=1, shrinkB=1))

    ax.set_xticks(xd)
    ax.set_xticklabels(dec_labels, fontsize=5.25)
    ax.set_xlim(-0.62, 4.66)
    ax.set_ylim(81.0, 97.6)
    ax.set_yticks([82, 86, 90, 94])
    ax.set_ylabel("PhysSwap mass rank (%) $\\uparrow$", color=OURS)
    ax2.set_ylim(0.0, 13.6)
    ax2.set_yticks([0, 3, 6, 9, 12])
    ax2.set_ylabel("TexSwap decision flip (%) $\\downarrow$", color=THEIRS_DARK, fontsize=6.9)

    h1 = Patch(facecolor=OURS, label="PhysSwap rank $\\uparrow$")
    h2 = Patch(facecolor=THEIRS, label="TexSwap flip $\\downarrow$")
    ax.legend(handles=[h1, h2], loc="upper left", frameon=False, handlelength=0.95,
              handletextpad=0.30, labelspacing=0.14, fontsize=5.25)

    save_pdf_all(fig, "fig_openworld_scaling_decoupling")


def build_fig_openworld_closed_loop_and_gallery() -> None:
    """Build 2-row figure combining:
      Top strip: 5 crisp studio cam_hero renders of cluttered unseen YCB/LIBERO/irregular 7-DoF Franka scenes
      Bottom 3 panels:
        (a) Cluttered Unseen Rigid (Suite A) & Articulated (Suite C) Closed-Loop Success & Latch Safety
        (b) Live Counterfactual Decoupling: Real-Donor Texture-Swap Flips (B1) & Compound Physics-Swap Twins (B2)
        (c) 16-Anchor Target-Asset-Disjoint MuJoCo Domain-Shift Adaptation (Suite D: mass_only vs full_anchor)
    """
    cl_path = RES_DIR / "openworld_clutter_closed_loop.json"
    if not cl_path.exists():
        print(f"Skipping closed-loop figure (waiting for {cl_path})")
        return
    cl = json.load(open(cl_path))
    suites = cl["suites"]
    gal_dir = RES_DIR / "hero_gallery"
    imgs = sorted(gal_dir.glob("gallery_*.png"))
    # Order logically: YCB 1, YCB 2, LIBERO Moka, LIBERO Tray, Proc Goblet
    order_keys = ["ycb_clutter_1", "ycb_clutter_2", "libero_clutter_4", "gso_clutter_3", "proc_irreg_5"]
    ordered_imgs = []
    for ok in order_keys:
        m = [p for p in imgs if ok in p.name]
        if m:
            ordered_imgs.append(m[0])
    gal_titles = [
        "YCB Lego (clutter 4)",
        "YCB Cup (clutter 5)",
        "LIBERO Moka Pot",
        "LIBERO Wooden Tray",
        "Irregular OOD Goblet",
    ]

    fig = plt.figure(figsize=(7.05, 3.55))
    gs = GridSpec(2, 1, height_ratios=[0.96, 1.38], hspace=0.40, figure=fig)

    # Top row: 5 cluttered open-world studio renders
    n_gal = len(ordered_imgs)
    gs_top = gs[0].subgridspec(1, n_gal, wspace=0.07)
    for i, img_p in enumerate(ordered_imgs):
        ax = fig.add_subplot(gs_top[0, i])
        im = Image.open(img_p)
        w_im, h_im = im.size
        im_c = im.crop((int(w_im * 0.02), int(h_im * 0.02), int(w_im * 0.96), int(h_im * 0.92)))
        ax.imshow(im_c, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(TRACK)
            sp.set_linewidth(0.55)
        ax.set_title(gal_titles[i], fontsize=6.1, pad=3.0, color=INK)

    # Bottom row: 3 quantitative panels
    gs_bot = gs[1].subgridspec(1, 3, width_ratios=[1.14, 1.12, 1.04], wspace=0.42)

    # (a) Suite A Rigid + Suite C Articulated Closed-Loop
    ax = fig.add_subplot(gs_bot[0, 0])
    style_sm_axis(ax, "(a)", "Cluttered closed-loop (5 seeds)")
    sa = suites["cluttered_unseen_rigid"]
    sc = suites["cluttered_unseen_articulated"]
    pol_show = [
        ("bicontact_1x_12fam", "1\u00d7\nLeg."),
        ("prior_only_bicontact_10x", "Prior\nOnly"),
        ("random_probe_matched_r", "Rand.\nSeen"),
        ("always_probe", "Alw.\nPrb"),
        ("no_probe_open_loop", "Fixed\n0.58"),
        ("bicontact_10x_ours", "Ours\n10\u00d7"),
    ]
    x = np.arange(len(pol_show))
    w = 0.36
    ra_s = [sa[k]["success"]["mean"] * 100 for k, _ in pol_show]
    ra_e = [sa[k]["success"]["std"] * 100 for k, _ in pol_show]
    rc_keys = [k if k != "random_probe_matched_r" else "random_probe_matched_a" for k, _ in pol_show]
    rc_s = [sc[k]["success"]["mean"] * 100 for k in rc_keys]
    rc_e = [sc[k]["success"]["std"] * 100 for k in rc_keys]

    ax.bar(x - w / 2, ra_s, width=w, yerr=ra_e, capsize=1.4, error_kw={"lw": 0.55, "ecolor": CONTEXT},
           color=[THEIRS_LT, OURS_PALE, "#9AA6B2", OURS_SUB, TRACK, OURS], label="Unseen rigid (A)")
    ax.bar(x + w / 2, rc_s, width=w, yerr=rc_e, capsize=1.4, error_kw={"lw": 0.55, "ecolor": CONTEXT},
           color=["#F0CBB0", "#D3E1F2", "#D5DAE0", "#AFC8E4", REGION, GREEN], edgecolor=CONTEXT, lw=0.35, label="Unseen artic. (C)")
    ax.text(5 - w / 2 - 0.07, ra_s[5] + ra_e[5] + 1.6, f"{ra_s[5]:.1f}", fontsize=5.1, fontweight="bold", color=OURS, ha="center")
    ax.text(5 + w / 2 + 0.05, rc_s[5] + rc_e[5] + 1.6, f"{rc_s[5]:.1f}", fontsize=5.1, fontweight="bold", color=GREEN, ha="center")
    ax.text(0 - w / 2 - 0.06, ra_s[0] + ra_e[0] + 1.6, f"{ra_s[0]:.1f}", fontsize=4.9, color=THEIRS_DARK, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in pol_show], fontsize=5.15)
    ax.set_xlim(-0.62, 5.65)
    ax.set_ylim(0, 74)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Closed-loop success (%) $\\uparrow$")
    ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=0.9, columnspacing=0.5, fontsize=5.2)

    # (b) Suite B1 & B2: Live Counterfactual Decoupling Closed-Loop
    ax = fig.add_subplot(gs_bot[0, 1])
    style_sm_axis(ax, "(b)", "Live counterfactual decoupling")
    sb1 = suites["paired_texture_swap"]
    sb2 = suites["paired_physics_swap"]
    b_pols = [
        ("bicontact_10x_ours", "Zero-RGB\n(Ours)"),
        ("entangled_native_rgb_dr_210k", "Nat.\n+DR"),
        ("entangled_native_rgb_210k", "Native\nRGB"),
        ("entangled_corr_rgb_dr_210k", "Corr.\n+DR"),
        ("entangled_corr_rgb_210k", "Corr.\nRGB"),
    ]
    xb = np.arange(len(b_pols))
    wb = 0.34
    flips = [sb1[k]["full_swap_action_flip"]["mean"] * 100 for k, _ in b_pols]
    both_tw = [sb2[k]["both_twins_success"]["mean"] * 100 for k, _ in b_pols]

    ax.bar(xb - wb / 2, both_tw, width=wb, color=[OURS, OURS_SUB, OURS_PALE, OURS_SUB, "#C9D3DF"], label="B2 both-twins (%) $\\uparrow$")
    ax.bar(xb + wb / 2, flips, width=wb, color=[GREEN, THEIRS_LT, THEIRS, THEIRS_LT, THEIRS_DARK], label="B1 TexSwap flip (%) $\\downarrow$")
    ax.text(0.04, 1.0, "0.0%", fontsize=5.1, fontweight="bold", color=GREEN, ha="left", va="bottom")
    for idx in range(len(b_pols)):
        dx_l = -0.07 if idx == 4 else -0.03
        ax.text(idx - wb / 2 + dx_l, both_tw[idx] + 1.1, f"{both_tw[idx]:.1f}", fontsize=4.9, color=OURS if idx == 0 else CONTEXT,
                fontweight="bold" if idx == 0 else "normal", ha="center")
        if idx > 0:
            ax.text(idx + wb / 2 + 0.06, flips[idx] + 1.1, f"{flips[idx]:.1f}", fontsize=4.9, color=THEIRS_DARK, ha="center")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in b_pols], fontsize=5.15)
    ax.set_xlim(-0.62, 4.72)
    ax.set_ylim(0, 62)
    ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_ylabel("Closed-loop rate (%)")
    ax.legend(loc="upper left", frameon=False, handlelength=0.9, labelspacing=0.14, fontsize=5.15)

    # (c) Suite D: 16-Anchor Target-Asset-Disjoint Domain-Shift Adaptation
    ax = fig.add_subplot(gs_bot[0, 2])
    style_sm_axis(ax, "(c)", "Disjoint-asset shift adaptation")
    sd = suites["domain_shift_16anchor_openworld"]["shifts"]
    ks = [0, 4, 8, 16]
    xk = np.arange(len(ks))
    sh_styles = [
        ("shift_A_gain_bias", "Gain+Bias (mass)", OURS, "o", "mass_only_anchor", "-"),
        ("shift_D_compound_all", "Compound (mass)", THEIRS, "D", "mass_only_anchor", "-"),
        ("shift_B_slip_pad", "Slip+Pad (full)", OURS_SUB, "s", "full_anchor", "--"),
        ("shift_C_fragile_depth", "Frag.+Depth (full)", GREEN, "^", "full_anchor", "--"),
    ]
    for sk, slbl, col, mk, reg, ls in sh_styles:
        if sk not in sd:
            continue
        ys = [sd[sk][reg][f"k_{k}"]["mass_mae_kg"]["mean"] for k in ks]
        es = [sd[sk][reg][f"k_{k}"]["mass_mae_kg"]["std"] for k in ks]
        ax.errorbar(xk, ys, yerr=es, color=col, lw=1.30, ls=ls, marker=mk, ms=3.1, capsize=1.6, elinewidth=0.65, label=slbl)
    ax.text(3.16, sd["shift_A_gain_bias"]["mass_only_anchor"]["k_16"]["mass_mae_kg"]["mean"] - 0.001, "\u221237%", fontsize=5.2, fontweight="bold", color=OURS, va="center")
    ax.text(3.16, sd["shift_D_compound_all"]["mass_only_anchor"]["k_16"]["mass_mae_kg"]["mean"] - 0.008, "\u221236%", fontsize=5.2, fontweight="bold", color=THEIRS_DARK, va="center")
    ax.set_xticks(xk)
    ax.set_xticklabels(["0", "4", "8", "16"], fontsize=6.2)
    ax.set_xlim(-0.22, 3.78)
    ax.set_ylim(0.11, 0.315)
    ax.set_yticks([0.12, 0.18, 0.24, 0.30])
    ax.set_xlabel("Disjoint reference probes $k$")
    ax.set_ylabel("Unseen OOD mass MAE (kg) $\\downarrow$")
    ax.legend(loc="upper right", ncol=1, frameon=False, handlelength=1.15, labelspacing=0.14, fontsize=4.95)

    save_pdf_all(fig, "fig_openworld_clutter_closedloop")


if __name__ == "__main__":
    build_fig_openworld_scaling_and_decoupling()
    build_fig_openworld_closed_loop_and_gallery()
