#!/usr/bin/env python3
"""Generate all empirical vector PDF figures for PhysBelief from verified benchmark JSONs
(360-scene 5-VLM scaling diagnosis, 3-VLM zero-training CIG calibration, 10x 5-seed 6,700-step
OOD suite, 20,880-rollout zero-RGB 3D world model, and 16-anchor Sim-to-Real)."""

import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = Path(os.environ.get("SPR_RESULTS_DIR", str(REPO_ROOT / "results" / "franka_7dof")))
OUT_FIG_DIR = Path(os.environ.get("SPR_FIG_OUT_DIR", str(REPO_ROOT / "figures_out")))

S1 = json.load(open(RES_DIR / "s1_franka_metrics.json"))
S4 = json.load(open(RES_DIR / "s4_franka_sim2real_metrics.json"))
PC12 = json.load(open(RES_DIR / "franka_pc12.json"))

# Verbatim server JSON metrics (from h1_v3_clean_diagnosis.json, route_a_biwm_eval.json, ood_suite_v2_10x.json)
H1_SCALING = {
    "scales": ["2B", "4B", "8B"],
    "semantics": [92.71, 94.79, 95.83],
    "t1_normal": [50.83, 72.50, 85.00],
    "t2_counter": [45.83, 18.33, 33.33],
    "t3_twin": [50.00, 50.00, 50.00],
    "probe_rate": [0.00, 0.00, 0.00],
}

ROUTE_A_3VLM = {
    "models": ["Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B"],
    "zs_ece": [0.4806, 0.3887, 0.4515],
    "ra_t23_ece": [0.0523, 0.0523, 0.0523],
    "ra_f1": [98.94, 97.05, 98.59],
}

OOD_10X = {
    "ood1": {
        "open_loop":   {"succ": 50.00, "std": 0.00, "irrev": 28.33, "probes": 0.000, "cl_p": 0.000, "sec": 5.50},
        "ra_no_inv":   {"succ": 66.50, "std": 0.86, "irrev": 16.83, "probes": 0.611, "cl_p": 0.222, "sec": 10.08},
        "always_biwm": {"succ": 99.25, "std": 0.62, "irrev": 0.17,  "probes": 1.000, "cl_p": 1.000, "sec": 13.00},
        "q3_8b_v1":    {"succ": 99.00, "std": 0.91, "irrev": 0.17,  "probes": 0.731, "cl_p": 0.462, "sec": 10.98},
        "q3_4b_v2":    {"succ": 98.50, "std": 1.09, "irrev": 1.50,  "probes": 0.711, "cl_p": 0.422, "sec": 10.83},
        "q3_8b_v2":    {"succ": 98.50, "std": 1.09, "irrev": 1.50,  "probes": 0.634, "cl_p": 0.268, "sec": 10.25},
    },
    "ood2": {
        "open_loop":   {"succ": 50.00, "std": 0.00, "irrev": 50.00, "irrev_std": 0.00, "probes": 0.000, "sec": 5.50, "spills": 400},
        "always_biwm": {"succ": 82.38, "std": 4.01, "irrev": 17.12, "irrev_std": 4.21, "probes": 1.000, "sec": 13.00, "spills": 135},
        "q3_8b_v1":    {"succ": 86.12, "std": 3.35, "irrev": 12.88, "irrev_std": 3.32, "probes": 0.758, "sec": 11.18, "spills": 101},
        "q3_8b_v2":    {"succ": 90.38, "std": 2.10, "irrev": 9.62,  "irrev_std": 2.10, "probes": 0.532, "sec": 9.49,  "spills": 68},
    },
    "ood3": {
        "open_loop":   {"succ": 38.75, "std": 2.72, "irrev": 23.00, "snaps": 184, "stalls": 306, "sec": 5.50},
        "always_novlm":{"succ": 19.12, "std": 2.67, "irrev": 0.00,  "snaps": 0,   "stalls": 647, "sec": 9.64},
        "q3_8b_v1":    {"succ": 78.62, "std": 0.93, "irrev": 8.88,  "snaps": 71,  "stalls": 100, "sec": 12.46},
        "q3_8b_v2":    {"succ": 79.25, "std": 1.28, "irrev": 8.12,  "snaps": 65,  "stalls": 101, "sec": 13.60},
        "s2_lora_v2":  {"succ": 92.75, "std": 1.05, "irrev": 0.00,  "snaps": 0,   "stalls": 58,  "sec": 12.98},
    },
    "ood4a": {
        "always_biwm":     {"probes_r": [1.00, 1.00, 1.00, 1.00, 1.00], "cum_p": 5.00, "sec": 65.0, "surv": 99.67},
        "always_biwm_mem": {"probes_r": [1.00, 0.00, 0.00, 0.00, 0.00], "cum_p": 1.00, "sec": 35.0, "surv": 100.0},
        "ours_v2_mem":     {"probes_r": [0.69, 0.02, 0.02, 0.02, 0.02], "cum_p": 0.75, "sec": 33.1, "surv": 97.67},
    },
    "ood4b": [
        ("Open-Loop VLM",   0.00,  0.00, 43.00, (258, 62, 80)),
        ("Always w/o VLM",  11.25, 1.98, 9.00,  (318, 4,  33)),
        ("Q3-8B + RA (v1)", 38.25, 3.91, 43.00, (97,  93, 57)),
        ("Q3-8B + RA (v2)", 69.00, 1.85, 14.75, (95,  16, 13)),
        ("S2-LoRA + RA (v2)", 76.25, 1.98, 7.50, (65, 17, 13)),
    ],
    "ood5": {
        "rounds": [1, 2, 3, 4],
        "always_biwm":  {"succ": [99.0, 99.7, 99.3, 99.7], "std": [0.9, 0.7, 0.9, 0.7], "p": 4.00, "sec": 52.0},
        "static_mem":   {"succ": [99.0, 99.7, 0.7,  0.7],  "std": [0.9, 0.7, 1.5, 1.5], "p": 1.01, "sec": 29.6},
        "adaptive_v1":  {"succ": [99.0, 99.7, 60.7, 57.0], "std": [0.9, 0.7, 1.9, 2.7], "p": 1.43, "sec": 32.1},
        "compliant_v2": {"succ": [99.3, 98.7, 99.3, 99.0], "std": [0.9, 1.4, 1.5, 1.5], "p": 1.52, "sec": 31.0},
    },
}

# SuperMimic exact hex palette (from root.tex)
OURS = "#084FA3"
OURS_SUB = "#7399C6"
OURS_PALE = "#A9C2E2"
HIGHLIGHT = "#DCE6F2"
THEIRS_DARK = "#9B411E"
THEIRS = "#BC5A29"
THEIRS_LT = "#D37F40"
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
    "axes.titlesize": 8.2,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
})


def style_sm_axis(ax, title_bold, title_rest):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(CONTEXT)
    ax.spines["bottom"].set_color(CONTEXT)
    ax.tick_params(axis="both", colors=CONTEXT, labelcolor=INK)
    ax.grid(False)
    ax.set_title(
        f"$\\mathbf{{{title_bold}}}$ {title_rest}",
        loc="left", fontsize=8.1, pad=5.0, color=INK
    )


def save_pdf(fig, stem):
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_FIG_DIR / f"{stem}.pdf"
    fig.savefig(str(pdf_path), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {pdf_path} ({os.path.getsize(pdf_path)} bytes)")


# =============================================================================
# FIGURE 3 (H1-v3 Scaling Divergence + Zero-Train Route A + OOD-3 Division of Labor)
# =============================================================================
def build_fig_epistemic_frontend():
    fig, axes = plt.subplots(
        1, 3, figsize=(6.75, 1.82),
        gridspec_kw={"width_ratios": [1.10, 1.00, 1.08], "wspace": 0.39}
    )

    # --- (a) H1-v3 Multi-Scale VLM Scaling Divergence (N=360) ---
    ax = axes[0]
    style_sm_axis(ax, "(a)", "Zero-shot VLM scaling ($N{=}360$)")
    xs = np.arange(3)
    ax.axhline(50.0, color=TRACK, linestyle="--", linewidth=0.75, zorder=1)
    ax.text(2.02, 52.2, "Fano bound (50%)", fontsize=5.5, color=CONTEXT, ha="right", va="bottom")

    ax.plot(xs, H1_SCALING["semantics"], color=CONTEXT, linewidth=1.15, linestyle="--",
            marker="s", markersize=2.9, markerfacecolor="white", label="Semantics")
    ax.plot(xs, H1_SCALING["t1_normal"], color=OURS_SUB, linewidth=1.35, linestyle="-",
            marker="o", markersize=3.1, label="T1 Normal")
    ax.plot(xs, H1_SCALING["t2_counter"], color=THEIRS, linewidth=1.45, linestyle="-",
            marker="^", markersize=3.4, label="T2 Counter-int.")
    ax.plot(xs, H1_SCALING["t3_twin"], color=THEIRS_DARK, linewidth=1.2, linestyle=":",
            marker="D", markersize=2.7, label="T3 Twin")
    ax.plot(xs, H1_SCALING["probe_rate"], color=INK, linewidth=1.15, linestyle="-",
            marker="x", markersize=3.5, label="Active probes")

    ax.text(2.07, 96.5, "95.8", fontsize=5.8, color=CONTEXT, va="center")
    ax.text(2.07, 83.5, "85.0", fontsize=5.8, color=OURS, fontweight="bold", va="center")
    ax.text(2.07, 33.3, "33.3", fontsize=5.8, color=THEIRS_DARK, fontweight="bold", va="center")
    ax.text(1.00, 5.5, "0.0% probes across scales", fontsize=5.7, fontweight="bold",
            color=THEIRS_DARK, ha="center")

    ax.set_xticks(xs)
    ax.set_xticklabels(["Qwen3-2B", "Qwen3-4B", "Qwen3-8B"], fontsize=6.3)
    ax.set_xlim(-0.22, 2.46)
    ax.set_ylim(-6, 138)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Accuracy / rate (%)")
    ax.legend(loc="upper left", ncol=2, frameon=False, handlelength=0.95,
              handletextpad=0.28, columnspacing=0.50, labelspacing=0.12, fontsize=5.45)

    # --- (b) Zero-Training CF Gate Across 3 Frozen VLMs ---
    ax = axes[1]
    style_sm_axis(ax, "(b)", "CF gate calibration ($\\Delta$Sem${=}0$)")
    xm = np.arange(3)
    w = 0.29
    zs_ece = ROUTE_A_3VLM["zs_ece"]
    ra_ece = ROUTE_A_3VLM["ra_t23_ece"]
    f1s = ROUTE_A_3VLM["ra_f1"]

    ax.bar(xm - w / 2, zs_ece, width=w, color=THEIRS, label="Zero-shot")
    ax.bar(xm + w / 2, ra_ece, width=w, color=OURS, label="+ CF Gate (0-train)")

    for i, (ze, re, f1) in enumerate(zip(zs_ece, ra_ece, f1s)):
        ax.text(i - w / 2, ze + 0.012, f"{ze:.2f}", ha="center", va="bottom",
                fontsize=5.75, color=THEIRS_DARK)
        ax.text(i + 0.03, re + 0.012, f"{re:.3f}", ha="left", va="bottom",
                fontsize=5.75, fontweight="bold", color=OURS)
        ax.text(i, 0.565, f"F1 {f1:.1f}%", ha="center", va="center", fontsize=5.4,
                fontweight="bold", color=OURS,
                bbox=dict(boxstyle="round,pad=0.12", facecolor=HIGHLIGHT, edgecolor="none"))

    ax.set_xticks(xm)
    ax.set_xticklabels(["Q3-4B", "Q3-8B", "Q2.5-7B"], fontsize=6.3)
    ax.set_xlim(-0.55, 2.58)
    ax.set_ylim(0, 0.76)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_ylabel("Calibration error (ECE $\\downarrow$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
              handlelength=0.85, handletextpad=0.28, columnspacing=0.6, fontsize=5.6)

    # --- (c) OOD-3 Articulated Stop Division of Labor (N=800) ---
    ax = axes[2]
    style_sm_axis(ax, "(c)", "Articulated wakeup ($N{=}800$)")
    cats = ["Open\nLoop", "Always\nno VLM", "8B\nSafe", "BiContact\n(+LoRA)"]
    keys = ["open_loop", "always_novlm", "q3_8b_v2", "s2_lora_v2"]
    succ_c = [OOD_10X["ood3"][k]["succ"] for k in keys]
    std_c = [OOD_10X["ood3"][k]["std"] for k in keys]
    snap_c = [OOD_10X["ood3"][k]["irrev"] for k in keys]

    xc = np.arange(len(cats))
    wc = 0.28
    ax.axvspan(2.54, 3.54, color=HIGHLIGHT, zorder=0)
    cols_c = [THEIRS_LT, THEIRS, OURS_SUB, OURS]
    ax.bar(xc - wc / 2, succ_c, width=wc, color=cols_c, label="Success $\\uparrow$", zorder=3)
    ax.errorbar(xc - wc / 2, succ_c, yerr=std_c, fmt="none", ecolor=INK,
                elinewidth=0.6, capsize=1.4, zorder=4)
    ax.bar(xc + wc / 2, snap_c, width=wc, color="#D6D6D6", hatch="///",
           edgecolor=CONTEXT, linewidth=0.45, label="Latch snap $\\downarrow$", zorder=3)

    for i, (sv, fv) in enumerate(zip(succ_c, snap_c)):
        ax.text(i - wc / 2, sv + std_c[i] + 1.8, f"{sv:.1f}", ha="center", va="bottom",
                fontsize=5.75, fontweight="bold" if i == 3 else "normal",
                color=OURS if i == 3 else INK)
    ax.text(2 + 0.03, snap_c[2] + 1.8, "8.1%", ha="left", va="bottom",
            fontsize=5.5, color=THEIRS_DARK)
    ax.text(3 + 0.03, 2.2, "0.0%\n(0/800)", ha="left", va="bottom",
            fontsize=5.35, fontweight="bold", color=OURS, linespacing=0.90)

    ax.set_xticks(xc)
    xt = ax.set_xticklabels(cats, fontsize=5.85)
    xt[-1].set_fontweight("bold")
    xt[-1].set_color(OURS)
    ax.set_xlim(-0.55, 3.75)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate across 800 trials (%)")
    ax.legend(loc="upper left", frameon=False, handlelength=0.9,
              handletextpad=0.30, labelspacing=0.14, fontsize=5.75)

    save_pdf(fig, "fig4_s2_results")


# =============================================================================
# FIGURE 4 (10x Multi-Horizon Closed-Loop OOD Suite: 6,700 Steps/Method, 5 Seeds)
# =============================================================================
def build_fig_ood_10x_suite():
    fig, axes = plt.subplots(
        2, 3, figsize=(6.75, 3.48),
        gridspec_kw={"width_ratios": [1.05, 1.05, 1.04], "wspace": 0.45, "hspace": 0.56}
    )

    # --- (a) OOD-1 Short Unseen Rigid (N=1,200): Success vs Probes Frontier ---
    ax = axes[0, 0]
    style_sm_axis(ax, "(a)", "OOD-1: Unseen rigid ($N{=}1200$)")
    d1 = OOD_10X["ood1"]

    for k, col, mk, sz in [
        ("open_loop",   THEIRS_LT,   "^", 26),
        ("ra_no_inv",   THEIRS,      "s", 24),
        ("always_biwm", THEIRS_DARK, "D", 25),
        ("q3_8b_v1",    OURS_SUB,    "o", 24),
    ]:
        ax.errorbar([d1[k]["probes"]], [d1[k]["succ"]], yerr=[d1[k]["std"]],
                    fmt="none", ecolor=col, elinewidth=0.7, capsize=1.5, zorder=3)
        fc = "white" if k == "q3_8b_v1" else col
        ax.scatter([d1[k]["probes"]], [d1[k]["succ"]], color=col, facecolor=fc,
                   marker=mk, s=sz, linewidths=1.1, zorder=4)

    ax.text(0.05, 50.5, "Open-Loop (50.0%)", fontsize=5.6, color=THEIRS_DARK, ha="left", va="center")
    ax.text(0.58, 62.5, "CF Gate w/o InvWM\n(66.5%)", fontsize=5.5, color=THEIRS, ha="center", va="top", linespacing=0.92)
    ax.annotate("Always-Probe\n(99.2%, 13.0 s)", xy=(1.00, 97.6), xytext=(1.05, 81.5),
                fontsize=5.4, color=THEIRS_DARK, ha="right", va="top", linespacing=0.92,
                arrowprops=dict(arrowstyle="->", color=THEIRS_DARK, lw=0.6))
    ax.annotate("w/o VoI (Cl=0.46p)", xy=(0.731, 97.6), xytext=(0.01, 72.5),
                fontsize=5.35, color=CONTEXT, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=OURS_SUB, lw=0.6))

    # Highlight BiContact
    ax.scatter([d1["q3_8b_v2"]["probes"]], [d1["q3_8b_v2"]["succ"]], color=HIGHLIGHT, s=110, zorder=2)
    ax.scatter([d1["q3_8b_v2"]["probes"]], [d1["q3_8b_v2"]["succ"]], color=OURS, marker="o", s=34, zorder=5)
    ax.errorbar([d1["q3_8b_v2"]["probes"]], [d1["q3_8b_v2"]["succ"]], yerr=[d1["q3_8b_v2"]["std"]],
                fmt="none", ecolor=OURS, elinewidth=0.8, capsize=1.6, zorder=6)
    ax.annotate("BiContact (98.5%)\nCl: 0.46$\\to$0.27 ($-$42%)",
                xy=(0.615, 97.8), xytext=(0.01, 93.0),
                fontsize=5.4, fontweight="bold", color=OURS, ha="left", va="top", linespacing=1.05,
                arrowprops=dict(arrowstyle="->", color=OURS, lw=0.7))
    ax.annotate("", xy=(0.634, 107.2), xytext=(1.000, 107.2),
                arrowprops=dict(arrowstyle="<->", color=OURS, lw=0.75))
    ax.text(0.817, 108.8, "$-$36.6% probes", fontsize=5.45, fontweight="bold", color=OURS, ha="center")

    ax.set_xlim(-0.06, 1.09)
    ax.set_ylim(44, 116)
    ax.set_yticks([50, 75, 100])
    ax.set_xlabel("Probes per episode")
    ax.set_ylabel("Task success (%)")

    # --- (b) OOD-2 Short Hazardous Probing (N=800) ---
    ax = axes[0, 1]
    style_sm_axis(ax, "(b)", "OOD-2: Hazardous probe ($N{=}800$)")
    d2 = OOD_10X["ood2"]
    m2 = [("open_loop", "Open\nLoop"), ("always_biwm", "Always\nProbe"),
          ("q3_8b_v1", "w/o\nVoI"), ("q3_8b_v2", "BiContact\n(Ours)")]
    x2 = np.arange(len(m2))
    w2 = 0.28
    s2 = [d2[k]["succ"] for k, _ in m2]
    s2_sd = [d2[k]["std"] for k, _ in m2]
    f2 = [d2[k]["irrev"] for k, _ in m2]
    f2_sd = [d2[k]["irrev_std"] for k, _ in m2]

    ax.axvspan(2.54, 3.52, color=HIGHLIGHT, zorder=0)
    ax.bar(x2 - w2 / 2, s2, width=w2, color=[THEIRS_LT, THEIRS_DARK, OURS_SUB, OURS],
           label="Success $\\uparrow$", zorder=3)
    ax.errorbar(x2 - w2 / 2, s2, yerr=s2_sd, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.4, zorder=4)
    ax.bar(x2 + w2 / 2, f2, width=w2, color="#D6D6D6", hatch="///", edgecolor=CONTEXT,
           linewidth=0.45, label="Irrev. spill $\\downarrow$", zorder=3)
    ax.errorbar(x2 + w2 / 2, f2, yerr=f2_sd, fmt="none", ecolor=CONTEXT, elinewidth=0.55, capsize=1.3, zorder=4)

    for i, (sv, fv) in enumerate(zip(s2, f2)):
        ax.text(i - w2 / 2, sv + s2_sd[i] + 1.8, f"{sv:.1f}", ha="center", va="bottom",
                fontsize=5.7, fontweight="bold" if i == 3 else "normal",
                color=OURS if i == 3 else INK)
    ax.text(1 + 0.03, f2[1] + f2_sd[1] + 1.6, "17.1%", ha="left", va="bottom",
            fontsize=5.4, color=THEIRS_DARK)
    ax.text(3 + 0.03, f2[3] + f2_sd[3] + 1.6, "9.6%", ha="left", va="bottom",
            fontsize=5.5, fontweight="bold", color=OURS)
    ax.text(2.38, 113.5, "+8.0 pp · $-$27% time", fontsize=5.45,
            fontweight="bold", color=OURS, ha="center",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=HIGHLIGHT, edgecolor="none"))

    ax.set_xticks(x2)
    xt = ax.set_xticklabels([lbl for _, lbl in m2], fontsize=5.55)
    xt[-1].set_fontweight("bold")
    xt[-1].set_color(OURS)
    ax.set_xlim(-0.55, 3.72)
    ax.set_ylim(0, 144)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.46, 1.02), ncol=2, frameon=False,
              handlelength=0.85, handletextpad=0.28, columnspacing=0.65, fontsize=5.6)

    # --- (c) OOD-3 Non-Cup Articulated Failure Breakdown (/800) ---
    ax = axes[0, 2]
    style_sm_axis(ax, "(c)", "OOD-3: Articulated fails ($/800$)")
    d3 = OOD_10X["ood3"]
    m3 = [("open_loop", "Open\nLoop"), ("always_novlm", "Always\nno VLM"),
          ("q3_8b_v1", "8B\nTop-1"), ("q3_8b_v2", "8B\nSafe"), ("s2_lora_v2", "BiContact\n(+LoRA)")]
    x3 = np.arange(len(m3))
    w3 = 0.48
    snaps = np.array([d3[k]["snaps"] for k, _ in m3])
    stalls = np.array([d3[k]["stalls"] for k, _ in m3])

    ax.axvspan(3.55, 4.48, color=HIGHLIGHT, zorder=0)
    ax.bar(x3, snaps, width=w3, color=THEIRS_DARK, label="Latch snap (irrev.)")
    ax.bar(x3, stalls, width=w3, bottom=snaps, color=OURS_PALE, label="Safe stall")

    for i, (sn, st) in enumerate(zip(snaps, stalls)):
        tot = sn + st
        lbl = f"{tot}" if i < 4 else "58\n(0 snaps)"
        ax.text(i, tot + 12, lbl, ha="center", va="bottom", fontsize=5.6,
                fontweight="bold" if i == 4 else "normal",
                color=OURS if i == 4 else INK, linespacing=0.90)

    ax.set_xticks(x3)
    xt = ax.set_xticklabels([lbl for _, lbl in m3], fontsize=5.65)
    xt[-1].set_fontweight("bold")
    xt[-1].set_color(OURS)
    ax.set_xlim(-0.55, 4.58)
    ax.set_ylim(0, 790)
    ax.set_yticks([0, 200, 400, 600])
    ax.set_ylabel("Non-success episodes")
    ax.legend(loc="upper right", frameon=False, handlelength=0.85,
              handletextpad=0.28, labelspacing=0.14, fontsize=5.65)

    # --- (d) OOD-4A Long 5-Round Stationary Probe Amortization (1,500 grasps) ---
    ax = axes[1, 0]
    style_sm_axis(ax, "(d)", "OOD-4A: 5-round probes ($1500$)")
    rds = np.arange(1, 6)
    d4a = OOD_10X["ood4a"]

    ax.plot(rds, d4a["always_biwm"]["probes_r"], color=THEIRS_DARK, linewidth=1.2,
            linestyle="--", marker="D", markersize=2.9, label="Always (5.00p, 65.0 s)")
    ax.plot(rds, d4a["always_biwm_mem"]["probes_r"], color=OURS_SUB, linewidth=1.2,
            linestyle=":", marker="s", markersize=2.9, markerfacecolor="white",
            label="Always+Mem (1.00p, 35.0 s)")
    ax.plot(rds, d4a["ours_v2_mem"]["probes_r"], color=OURS, linewidth=1.8,
            linestyle="-", marker="o", markersize=3.5, label="BiContact (0.75p, 33.1 s)")

    ax.annotate("$-$49% robot time\n(97.7% 5-rd surv.)", xy=(2.4, 0.03), xytext=(3.15, 0.25),
                fontsize=5.6, fontweight="bold", color=OURS, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=OURS, lw=0.7))

    ax.set_xticks(rds)
    ax.set_xticklabels([f"R{r}" for r in rds])
    ax.set_xlim(0.75, 5.25)
    ax.set_ylim(-0.06, 1.18)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Interaction round on object")
    ax.set_ylabel("Probes / grasp")
    ax.legend(loc="center right", bbox_to_anchor=(1.01, 0.63), frameon=False, handlelength=1.0,
              handletextpad=0.28, labelspacing=0.12, fontsize=5.35)

    # --- (e) OOD-4B Long 3-Step Unbroken Kitchen Chains (400 x 3 = 1,200 steps) ---
    ax = axes[1, 1]
    style_sm_axis(ax, "(e)", "OOD-4B: 3-step chain ($1200$)")
    rows_4b = OOD_10X["ood4b"]
    y4 = np.arange(len(rows_4b))
    vals_4b = [r[1] for r in rows_4b]
    stds_4b = [r[2] for r in rows_4b]
    cols_4b = [THEIRS_LT, THEIRS_DARK, OURS_PALE, OURS_SUB, OURS]

    ax.axhspan(3.52, 4.48, color=HIGHLIGHT, zorder=0)
    ax.barh(y4, vals_4b, height=0.52, color=cols_4b, zorder=3)
    ax.errorbar(vals_4b, y4, xerr=stds_4b, fmt="none", ecolor=INK,
                elinewidth=0.6, capsize=1.4, zorder=4)

    for i, (lbl, sv, sd, ir, fsteps) in enumerate(rows_4b):
        txt = f"{sv:.1f}%" if i < 3 else f"{sv:.1f}% ({ir:.1f}% fail)"
        ax.text(sv + sd + 1.8, i, txt, va="center", ha="left", fontsize=5.5,
                fontweight="bold" if i >= 3 else "normal",
                color=OURS if i == 4 else INK)

    ax.set_yticks(y4)
    yt = ax.set_yticklabels(["Open-Loop", "Always", "w/o VoI", "Frozen 8B", "BiContact\n(+LoRA)"], fontsize=5.8)
    yt[-1].set_fontweight("bold")
    yt[-1].set_color(OURS)
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Unbroken 3-step success (%)")

    # --- (f) OOD-5 Non-Stationary Hidden Mass Flip at R3 (300 x 4 = 1,200 grasps) ---
    ax = axes[1, 2]
    style_sm_axis(ax, "(f)", "OOD-5: R3 mass flip ($1200$)")
    d5 = OOD_10X["ood5"]
    r5 = np.array(d5["rounds"])

    ax.axvspan(2.5, 4.55, color=REGION, zorder=0)
    ax.axvline(2.5, color=THEIRS_DARK, linestyle="--", linewidth=0.8, zorder=2)
    ax.text(2.56, 111.5, "Mass flips at R3", fontsize=5.45, fontweight="bold",
            color=THEIRS_DARK, ha="left", va="center")

    series = [
        ("always_biwm",  CONTEXT,     "--", "D", "white", 1.15, "Always (52s)"),
        ("static_mem",   THEIRS_DARK, "-",  "v", THEIRS_DARK, 1.30, "Static (30s)"),
        ("adaptive_v1",  THEIRS_LT,   "-",  "^", THEIRS_LT, 1.35, "Post-Fail (32s)"),
        ("compliant_v2", OURS,        "-",  "o", OURS, 1.90, "BiContact (31s)"),
    ]
    for k, col, ls, mk, mfc, lw, lbl in series:
        ax.plot(r5, d5[k]["succ"], color=col, linestyle=ls, linewidth=lw,
                marker=mk, markersize=3.1, markerfacecolor=mfc, label=lbl, zorder=4 if k == "compliant_v2" else 3)
        ax.errorbar(r5, d5[k]["succ"], yerr=d5[k]["std"], fmt="none", ecolor=col,
                    elinewidth=0.55, capsize=1.2, zorder=4)

    ax.text(4.07, 97.5, "99.0%", fontsize=5.7, fontweight="bold", color=OURS, va="top", ha="left")
    ax.text(4.07, 57.0, "57.0%", fontsize=5.55, color=THEIRS_LT, va="center", ha="left")
    ax.text(4.07, 2.5,  "0.7%",  fontsize=5.55, color=THEIRS_DARK, va="bottom", ha="left")

    ax.set_xticks(r5)
    ax.set_xticklabels(["R1", "R2", "R3*", "R4*"])
    ax.set_xlim(0.76, 4.65)
    ax.set_ylim(-5, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Round (*post-flip)")
    ax.set_ylabel("Grasp success (%)")
    ax.legend(loc="center left", bbox_to_anchor=(-0.03, 0.46), frameon=False, handlelength=0.75,
              handletextpad=0.22, labelspacing=0.10, fontsize=4.95)

    save_pdf(fig, "fig5_s3_results")


# =============================================================================
# FIGURE 5 (Zero-RGB Bidirectional 3D World Model on 7-DoF Franka — 20,880 Rollouts)
# =============================================================================
def build_fig_world_model():
    fig, axes = plt.subplots(
        1, 3, figsize=(6.75, 1.78),
        gridspec_kw={"width_ratios": [1.22, 0.94, 0.96], "wspace": 0.41}
    )

    ax = axes[0]
    style_sm_axis(ax, "(a)", "Forward $R^2$ across 12 families")
    pf_s = S1["val_seen"]["per_family"]
    pf_o = S1["test_ood_unseen"]["per_family"]
    fams = [
        ("Hinged door",    pf_s["hinged_door"]["fwd_r2"], False),
        ("Sliding drawer", pf_s["sliding_drawer"]["fwd_r2"], False),
        ("Stepped jar",    pf_s["stepped_container"]["fwd_r2"], False),
        ("Slender bottle", pf_s["slender_bottle"]["fwd_r2"], False),
        ("Carton",         pf_s["rect_carton"]["fwd_r2"], False),
        ("Canister",       pf_s["std_canister"]["fwd_r2"], False),
        ("Mug w/ handle",  pf_s["mug_with_handle"]["fwd_r2"], False),
        ("Wide jar",       pf_s["wide_jar"]["fwd_r2"], False),
        ("Rotary valve*",  pf_o["rotary_knob_valve"]["fwd_r2"], True),
        ("Tapered cup*",   pf_o["tapered_cup"]["fwd_r2"], True),
        ("L-caddy*",       pf_o["l_shaped_caddy"]["fwd_r2"], True),
        ("Pitcher*",       pf_o["pitcher_spout"]["fwd_r2"], True),
    ]
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8.35, 9.35, 10.35, 11.35])
    ax.axhspan(7.72, 12.75, color=HIGHLIGHT, zorder=0)
    ax.axhline(7.72, color=CONTEXT, linestyle="--", linewidth=0.55)
    ax.text(0.62, 12.05, "Held-out OOD (*)", fontsize=6.2, fontweight="bold", color=OURS, va="center")

    vals = [v for _, v, _ in fams]
    cols = [OURS if ood else OURS_SUB for _, _, ood in fams]
    ax.hlines(y, 0.60, vals, color=cols, linewidth=1.55, zorder=3)
    ax.scatter(vals, y, color=cols, s=13, zorder=4)
    for yi, (_, v, ood) in zip(y, fams):
        ax.text(v + 0.009, yi, f"{v:.3f}", va="center", ha="left", fontsize=6.0,
                fontweight="bold" if ood else "normal", color=OURS if ood else CONTEXT)

    ax.set_yticks(y)
    yt = ax.set_yticklabels([n for n, _, _ in fams], fontsize=6.3)
    for idx in range(8, 12):
        yt[idx].set_fontweight("bold")
        yt[idx].set_color(OURS)
    ax.set_ylim(-0.6, 12.75)
    ax.set_xlim(0.60, 1.09)
    ax.set_xticks([0.65, 0.75, 0.85, 0.95])
    ax.set_xlabel("Trajectory forward $R^2$")

    ax = axes[1]
    style_sm_axis(ax, "(b)", "Split generalization")
    splits = ["Seen\n(8 fam.)", "OOD\n(4 fam.)", "EGL depth\n(12 fam.)"]
    fwd_r2 = [S1["val_seen"]["fwd_r2"], S1["test_ood_unseen"]["fwd_r2"], S1["test_egl_depth"]["fwd_r2"]]
    mass_r2 = [S1["val_seen"]["lift_mass_r2"], S1["test_ood_unseen"]["lift_mass_r2"], S1["test_egl_depth"]["lift_mass_r2"]]
    risk_auc = [S1["val_seen"]["risk_auc"], S1["test_ood_unseen"]["risk_auc"], S1["test_egl_depth"]["risk_auc"]]

    x = np.arange(len(splits))
    w = 0.23
    ax.bar(x - w, fwd_r2, width=w, color=OURS, label="Forward $R^2$")
    ax.bar(x, mass_r2, width=w, color=OURS_SUB, label="Lift mass $R^2$")
    ax.bar(x + w, risk_auc, width=w, color=THEIRS_LT, label="Risk AUC")

    for xi, (fv, mv) in enumerate(zip(fwd_r2, mass_r2)):
        ax.text(xi - w, fv + 0.008, f"{fv:.2f}", ha="center", va="bottom", fontsize=5.9, color=OURS, fontweight="bold")
        ax.text(xi, mv + 0.008, f"{mv:.2f}", ha="center", va="bottom", fontsize=5.8, color=CONTEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=6.3)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.74, 1.21)
    ax.set_yticks([0.80, 0.90, 1.00])
    ax.set_ylabel("Score")
    ax.legend(loc="upper right", frameon=False, handlelength=0.9, handletextpad=0.35, labelspacing=0.14, fontsize=6.0)

    ax = axes[2]
    style_sm_axis(ax, "(c)", "Push vs. lift uncertainty $\\hat{\\sigma}_m$")
    splits_short = ["Seen", "OOD", "EGL depth"]
    sig_push = [S1["val_seen"]["sigma_m_push_kg"], S1["test_ood_unseen"]["sigma_m_push_kg"], S1["test_egl_depth"]["sigma_m_push_kg"]]
    sig_lift = [S1["val_seen"]["sigma_m_lift_kg"], S1["test_ood_unseen"]["sigma_m_lift_kg"], S1["test_egl_depth"]["sigma_m_lift_kg"]]
    ratios = [f"{S1['val_seen']['sigma_push_lift_ratio']:.1f}×", f"{S1['test_ood_unseen']['sigma_push_lift_ratio']:.1f}×", f"{S1['test_egl_depth']['sigma_push_lift_ratio']:.1f}×"]

    x = np.arange(len(splits_short))
    w = 0.27
    ax.bar(x - w / 2, sig_push, width=w, color=THEIRS, label="Planar push ($\\mu m$ coupled)")
    ax.bar(x + w / 2, sig_lift, width=w, color=OURS, label="Micro-lift ($m$ isolated)")

    for xi, (sp, sl, rt) in enumerate(zip(sig_push, sig_lift, ratios)):
        xc = xi + w / 2
        ax.plot([xc, xc], [sl + 0.012, sp], color=CONTEXT, linewidth=0.75, linestyle="--")
        ax.plot([xc - 0.06, xc + 0.06], [sp, sp], color=CONTEXT, linewidth=0.75)
        ax.text(xc + 0.04, (sp + sl) / 2 + 0.008, rt, fontsize=6.3, fontweight="bold", color=INK, ha="left", va="center")
        ax.text(xi - w / 2, sp + 0.005, f"{sp:.2f}", ha="center", va="bottom", fontsize=5.9, color=THEIRS_DARK)
        ax.text(xi + w / 2, sl + 0.004, f"{sl:.2f}", ha="center", va="bottom", fontsize=5.9, color=OURS, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(splits_short, fontsize=6.4)
    ax.set_xlim(-0.55, 2.65)
    ax.set_ylim(0, 0.28)
    ax.set_yticks([0.0, 0.1, 0.2])
    ax.set_ylabel("Predicted $\\hat{\\sigma}_m$ (kg)")
    ax.legend(loc="upper left", frameon=False, handlelength=0.9, handletextpad=0.35, labelspacing=0.16, fontsize=6.1)

    save_pdf(fig, "fig3_s1_results")


# =============================================================================
# FIGURE 6 (Multi-Domain Sim-to-Real Scaling — 3 Shifted 7-DoF Franka Domains)
# =============================================================================
def build_fig_sim2real():
    fig, axes = plt.subplots(
        1, 3, figsize=(6.75, 1.78),
        gridspec_kw={"width_ratios": [1.08, 1.0, 1.02], "wspace": 0.41}
    )

    xlbls = ["0", "2", "4", "8", "16", "32"]
    xi = np.arange(len(xlbls))
    d1 = S4["domains"]["D1_Soft_Cobot"]["sweep"]
    d2 = S4["domains"]["D2_Stiff_Gripper"]["sweep"]
    d3 = S4["domains"]["D3_Severe_OOD"]["sweep"]
    ss = S4["scaling_summary"]

    d1_mae = np.array([d1[k]["mass_mae_kg"] for k in xlbls])
    d2_mae = np.array([d2[k]["mass_mae_kg"] for k in xlbls])
    d3_mae = np.array([d3[k]["mass_mae_kg"] for k in xlbls])
    mean_mae = np.array([ss[k]["mean_mae"] for k in xlbls])
    zs_mae = ss["zero_shot"]["mean_mae"]

    ax = axes[0]
    style_sm_axis(ax, "(a)", "Target mass MAE (kg)")
    ax.axvspan(3.72, 4.28, color=HIGHLIGHT, zorder=0)
    ax.axhline(zs_mae, color=THEIRS, linestyle="--", linewidth=0.75)
    ax.text(5.05, zs_mae + 0.004, f"Zero-shot ({zs_mae:.3f})", fontsize=5.9, color=THEIRS_DARK, ha="right", va="bottom")

    ax.plot(xi, d1_mae, color=OURS_PALE, linewidth=0.95, marker="o", markersize=2.3, label="D1 Soft")
    ax.plot(xi, d2_mae, color=OURS_SUB, linewidth=0.95, marker="s", markersize=2.3, label="D2 Stiff")
    ax.plot(xi, d3_mae, color=THEIRS_LT, linewidth=1.05, marker="^", markersize=2.5, label="D3 OOD")
    ax.plot(xi, mean_mae, color=OURS, linewidth=1.85, marker="o", markersize=3.5, label="Mean", zorder=5)

    drop_pct = 100.0 * (1.0 - mean_mae[4] / zs_mae)
    ax.plot([4, 4], [mean_mae[4], zs_mae], color=CONTEXT, linewidth=0.75, linestyle=":")
    ax.text(4.0, (mean_mae[4] + zs_mae) / 2, f"−{drop_pct:.1f}%", fontsize=6.3, fontweight="bold", color=OURS, ha="center",
            bbox=dict(boxstyle="square,pad=0.08", facecolor=HIGHLIGHT, edgecolor="none"))

    ax.set_xticks(xi)
    xt = ax.set_xticklabels(xlbls)
    xt[4].set_fontweight("bold")
    xt[4].set_color(OURS)
    ax.set_ylim(0.02, 0.245)
    ax.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Physical anchors $N_{\\mathrm{anchor}}$")
    ax.set_ylabel("Mass MAE (kg)")
    ax.legend(loc="upper right", ncol=2, frameon=False, handlelength=0.95,
              handletextpad=0.3, columnspacing=0.6, labelspacing=0.15, fontsize=5.9)

    ax = axes[1]
    style_sm_axis(ax, "(b)", "Target success recovery (%)")
    d1_sc = np.array([d1[k]["succ_pct"] for k in xlbls])
    d2_sc = np.array([d2[k]["succ_pct"] for k in xlbls])
    d3_sc = np.array([d3[k]["succ_pct"] for k in xlbls])
    mean_sc = np.array([ss[k]["mean_succ_pct"] for k in xlbls])

    ax.axvspan(3.72, 4.28, color=HIGHLIGHT, zorder=0)
    ax.axhline(ss["zero_shot"]["mean_succ_pct"], color=THEIRS, linestyle="--", linewidth=0.75)
    ax.plot(xi, d1_sc, color=OURS_PALE, linewidth=0.95, marker="o", markersize=2.3, label="D1 Soft")
    ax.plot(xi, d2_sc, color=OURS_SUB, linewidth=0.95, marker="s", markersize=2.3, label="D2 Stiff")
    ax.plot(xi, d3_sc, color=THEIRS_LT, linewidth=1.05, marker="^", markersize=2.5, label="D3 OOD")
    ax.plot(xi, mean_sc, color=OURS, linewidth=1.85, marker="o", markersize=3.5, label="Mean", zorder=5)
    ax.annotate("0-anchor fails\n(38.9% mean)", xy=(0.08, 38.9), xytext=(1.35, 50.0),
                fontsize=6.0, color=THEIRS_DARK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=THEIRS_DARK, lw=0.75))

    ax.set_xticks(xi)
    xt = ax.set_xticklabels(xlbls)
    xt[4].set_fontweight("bold")
    xt[4].set_color(OURS)
    ax.set_ylim(10, 108)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Physical anchors $N_{\\mathrm{anchor}}$")
    ax.set_ylabel("Target lift success (%)")
    ax.legend(loc="lower right", ncol=2, frameon=False, handlelength=0.9, handletextpad=0.3, columnspacing=0.55, labelspacing=0.14, fontsize=5.8)

    ax = axes[2]
    style_sm_axis(ax, "(c)", "Risk AUC vs. replay ablation")
    doms = ["D1 Soft\ncobot", "D2 Stiff\ngripper", "D3 Severe\nOOD"]
    auc_no_rep = [
        S4["domains"]["D1_Soft_Cobot"]["ablations"]["no_risk_replay_16"]["risk_auc"],
        S4["domains"]["D2_Stiff_Gripper"]["ablations"]["no_risk_replay_16"]["risk_auc"],
        S4["domains"]["D3_Severe_OOD"]["ablations"]["no_risk_replay_16"]["risk_auc"],
    ]
    auc_full = [d1["16"]["risk_auc"], d2["16"]["risk_auc"], d3["16"]["risk_auc"]]

    xd = np.arange(len(doms))
    w = 0.28
    ax.bar(xd - w / 2, auc_no_rep, width=w, color=THEIRS, label="w/o Risk Replay")
    ax.bar(xd + w / 2, auc_full, width=w, color=OURS, label="BiContact ($N{=}16$)")

    for i, (vn, vf) in enumerate(zip(auc_no_rep, auc_full)):
        ax.text(i - 0.03, vn + 0.006, f"{vn:.3f}", ha="right", va="bottom", fontsize=5.7, color=THEIRS_DARK)
        ax.text(i + 0.03, vf + 0.006, f"{vf:.3f}", ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=OURS)

    ax.set_xticks(xd)
    ax.set_xticklabels(doms, fontsize=6.2)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.76, 1.045)
    ax.set_yticks([0.80, 0.88, 0.96])
    ax.set_ylabel("Target risk ROC-AUC")
    ax.legend(loc="upper left", frameon=False, handlelength=0.9, handletextpad=0.35, labelspacing=0.16, fontsize=6.0)

    save_pdf(fig, "fig6_s4_results")


# =============================================================================
# APPENDIX FIGURE A.1 (12 Real Franka-Graspable 3D Point-Cloud Families)
# =============================================================================
def build_fig_a1_families():
    nice_names = {
        "std_canister": "Canister",
        "slender_bottle": "Slender bottle",
        "rect_carton": "Carton",
        "wide_jar": "Wide jar",
        "mug_with_handle": "Mug w/ handle",
        "stepped_container": "Stepped jar",
        "sliding_drawer": "Sliding drawer",
        "hinged_door": "Hinged door",
        "tapered_cup": "Tapered cup*",
        "pitcher_spout": "Spouted pitcher*",
        "l_shaped_caddy": "L-caddy*",
        "rotary_knob_valve": "Rotary valve*",
    }
    order = [
        ("std_canister", False), ("slender_bottle", False), ("rect_carton", False),
        ("wide_jar", False), ("mug_with_handle", False), ("stepped_container", False),
        ("sliding_drawer", False), ("hinged_door", False), ("tapered_cup", True),
        ("pitcher_spout", True), ("l_shaped_caddy", True), ("rotary_knob_valve", True),
    ]
    pf_s = S1["val_seen"]["per_family"]
    pf_o = S1["test_ood_unseen"]["per_family"]

    fig = plt.figure(figsize=(6.75, 2.38))
    for idx, (fid, ood) in enumerate(order):
        ax = fig.add_subplot(2, 6, idx + 1, projection="3d")
        pts = np.array(PC12[fid], dtype=float)
        col = THEIRS if ood else OURS
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.3, c=col, alpha=0.78, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("none"); ax.yaxis.pane.set_edgecolor("none"); ax.zaxis.pane.set_edgecolor("none")
        ax.grid(False); ax.set_axis_off()
        ax.view_init(elev=20, azim=-52)
        spans = pts.max(axis=0) - pts.min(axis=0)
        max_span = max(spans.max() * 0.55, 0.04)
        mid = (pts.max(axis=0) + pts.min(axis=0)) * 0.5
        ax.set_xlim(mid[0] - max_span, mid[0] + max_span)
        ax.set_ylim(mid[1] - max_span, mid[1] + max_span)
        ax.set_zlim(mid[2] - max_span, mid[2] + max_span)
        r2v = pf_o[fid]["fwd_r2"] if ood else pf_s[fid]["fwd_r2"]
        ax.set_title(
            f"{nice_names[fid]}\n$R^2{{=}}${r2v:.3f}",
            fontsize=6.7, pad=-4, color=THEIRS_DARK if ood else INK,
            fontweight="bold" if ood else "normal"
        )

    plt.subplots_adjust(left=0.0, right=1.0, top=0.90, bottom=0.02, wspace=0.02, hspace=0.22)
    save_pdf(fig, "fig2_s1_12families")


if __name__ == "__main__":
    build_fig_epistemic_frontend()
    build_fig_ood_10x_suite()
    build_fig_world_model()
    build_fig_sim2real()
    build_fig_a1_families()
