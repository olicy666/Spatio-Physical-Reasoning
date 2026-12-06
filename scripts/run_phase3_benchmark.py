"""Phase 3 Four-Quadrant Benchmark Runner, Ablations, LaTeX Tables & Academic Main Figure.

Executes across 3 independent random seeds (3 x 160 = 480 unseen tasks per method):
  1. All 7 Methods (Visual Prior Only, Conservative DR, Implicit RMA/UP-OSI,
     Always-Probe ASID, Never-Probe L1+L3, Ours Full 4-Level Framework, Oracle Sim GT)
  2. All 4 Core Ablations (w/o VLM Calibration, w/o Event Propagation, w/o Risk Head, w/o Δφ_event Wakeup)
  3. Mechanism Study 1: Appearance-Agnostic P0 vs RGB-Coupled World Model (Counterfactual Color Swap)
  4. Multi-Round Persistent Scene (Rounds 1-4) + Sudden Environment Shift (Round 5 -> Rounds 5-8)
  5. Exports publication-ready LaTeX tables (`phase3_main_table.tex`, `phase3_ablation_table.tex`),
     4-panel academic figure (`phase3_paper_figures.png`), and full JSON (`phase3_metrics.json`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase1_benchmark import collect_counterfactual_dataset, train_world_model
from src.belief.risk_planner import RiskAwarePlanner
from src.benchmark.quadrant_suite import (
    generate_quadrant_suite,
    run_cross_appearance_study,
    run_method_on_suite,
    run_multi_round_shift_study,
)
from src.sim.kitchen_env import CounterfactualKitchenEnv
from src.sim.phase1_env import Phase1CounterfactualEnv
from src.world_model.phys_world_model import AppearanceAgnosticWorldModel


def agg_seeds(seed_results: list[dict]) -> dict:
    """Aggregate list of per-seed quadrant dicts into mean & std."""
    out = {}
    for q in ("Q1", "Q2", "Q3", "Q4", "Overall"):
        out[q] = {}
        for k in ("succ_pct", "irrev_pct", "avg_probes", "extra_t"):
            vals = [r[q][k] for r in seed_results]
            out[q][f"{k}_mean"] = round(float(np.mean(vals)), 2 if "pct" in k else 3)
            out[q][f"{k}_std"] = round(float(np.std(vals)), 2 if "pct" in k else 3)
    return out


def format_main_latex_table(main_agg: dict, methods: list[str]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Four-Quadrant Counterfactual Manipulation Benchmark (Table~3, mean $\pm$ std over 3 random seeds, 480 tasks/method).}",
        r"\label{tab:main_quadrant}",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Q1 (L-Rec)} & \textbf{Q2 (L-Irr)} & \textbf{Q3 (S-Rec)} & \textbf{Q4 (S-Irr)} & \textbf{Overall Succ (\%)} & \textbf{Irrev. Fail (\%)} & \textbf{Avg Probes} \\",
        r"\midrule",
    ]
    for m in methods:
        r = main_agg[m]
        bold = m.startswith("Ours")
        if m.startswith("Oracle"):
            lines.append(r"\midrule")
        name = rf"\textbf{{{m}}}" if bold else m
        q1 = f"{r['Q1']['succ_pct_mean']:.1f}"
        q2 = f"{r['Q2']['succ_pct_mean']:.1f}"
        q3 = f"{r['Q3']['succ_pct_mean']:.1f}"
        q4 = f"{r['Q4']['succ_pct_mean']:.1f}"
        ov = f"{r['Overall']['succ_pct_mean']:.1f} $\\pm$ {r['Overall']['succ_pct_std']:.1f}"
        fl = f"{r['Overall']['irrev_pct_mean']:.1f} $\\pm$ {r['Overall']['irrev_pct_std']:.1f}"
        pr = f"{r['Overall']['avg_probes_mean']:.3f}"
        if bold:
            ov, fl, pr = rf"\textbf{{{ov}}}", rf"\textbf{{{fl}}}", rf"\textbf{{{pr}}}"
        lines.append(f"{name} & {q1} & {q2} & {q3} & {q4} & {ov} & {fl} & {pr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


def format_ablation_latex_table(abl_agg: dict, abl_order: list[str], cross_app: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation Study of Core Components across the Four-Quadrant Benchmark (mean over 3 seeds).}",
        r"\label{tab:ablation}",
        r"\small",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Overall (\%)} & \textbf{Irrev. Fail (\%)} & \textbf{Avg Probes} & \textbf{Extra Time (s)} \\",
        r"\midrule",
    ]
    for k in abl_order:
        r = abl_agg[k]["Overall"]
        bold = k.startswith("Ours")
        nm = rf"\textbf{{{k}}}" if bold else k
        lines.append(
            f"{nm} & {r['succ_pct_mean']:.1f} & {r['irrev_pct_mean']:.1f} & {r['avg_probes_mean']:.3f} & {r['extra_t_mean']:.2f} \\\\"
        )
    lines += [
        r"\midrule",
        rf"\multicolumn{{5}}{{l}}{{\textit{{Cross-Appearance Mass MAE:}} Agnostic $P_0$={cross_app['agnostic_ood_swapped_mae_kg']:.3f} kg vs. RGB-Coupled OOD={cross_app['rgb_coupled_ood_swapped_mae_kg']:.3f} kg}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def plot_phase3_paper_figures(main_agg: dict, cross_app: dict, shift_res: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), dpi=180)
    plt.rcParams["axes.edgecolor"] = "#94a3b8"

    # (A) Four-Quadrant Success Rate Grouped Bar Chart (Unified IEEE/Nature Academic Palette!)
    ax = axes[0, 0]
    quads = ["Q1\n(Long·Rec)", "Q2\n(Long·Irr)", "Q3\n(Short·Rec)", "Q4\n(Short·Irr)"]
    show_m = [
        ("Visual Prior Only", "#94a3b8"),
        ("Conservative DR", "#9c6b26"),
        ("Implicit RMA / UP-OSI", "#6b4c9a"),
        ("Always-Probe (ASID)", "#3b82c4"),
        ("Ours (Full 4-Level)", "#1d6b63"),
        ("Oracle (Sim GT)", "#334155"),
    ]
    x = np.arange(4)
    w = 0.13
    for idx, (m, col) in enumerate(show_m):
        vals = [main_agg[m][q]["succ_pct_mean"] for q in ("Q1", "Q2", "Q3", "Q4")]
        offs = (idx - (len(show_m) - 1) / 2.0) * w
        ax.bar(x + offs, vals, w, label=m, color=col, edgecolor="#1e293b", lw=0.45,
               hatch="//" if "Oracle" in m else None, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(quads, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(A) Four-Quadrant Benchmark Breakdown (3 Seeds)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.3, ncol=2, loc="lower left")

    # (B) Signature Pareto Frontier: Overall Success vs. Average Probes (with +-1 std error bars!)
    ax = axes[0, 1]
    styles = {
        "Visual Prior Only": ("#64748b", "s", 80, (6, -12)),
        "Conservative DR": ("#9c6b26", "^", 90, (6, -4)),
        "Implicit RMA / UP-OSI": ("#6b4c9a", "D", 85, (6, 4)),
        "Never-Probe (L1+L3)": ("#1f5a96", "o", 85, (6, 5)),
        "Always-Probe (ASID)": ("#3b82c4", "P", 110, (-92, -16)),
        "Ours (Full 4-Level)": ("#1d6b63", "*", 230, (8, -14)),
        "Oracle (Sim GT)": ("#334155", "X", 105, (8, -4)),
    }
    for m, (col, mk, sz, off) in styles.items():
        ov = main_agg[m]["Overall"]
        px, py = ov["avg_probes_mean"], ov["succ_pct_mean"]
        ax.errorbar(px, py, yerr=ov["succ_pct_std"], fmt="none", ecolor=col, elinewidth=1.0, capsize=2.5, zorder=4)
        ax.scatter(px, py, s=sz, c=col, marker=mk, edgecolors="#0f172a", lw=0.7, zorder=5)
        lbl = f"{m.split(' (')[0]}\n({py:.1f}%, Fail {ov['irrev_pct_mean']:.1f}%)"
        ax.annotate(lbl, (px, py), xytext=off, textcoords="offset points",
                    fontsize=7.3, fontweight="bold" if "Ours" in m else "normal", color=col)
    ax.set_xlim(-0.08, 1.18)
    ax.set_ylim(38, 108)
    ax.set_xlabel("Average Active Probe Steps per Task (Lower = Faster)")
    ax.set_ylabel("Overall Task Success Rate (%) (Higher = Better)")
    ax.set_title("(B) Overall Success vs. Probing Cost Pareto Frontier (480 Tasks/Method)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.grid(alpha=0.28)

    # (C) Mechanism Study 1: Cross-Appearance Generalization (Swapped-Color Counterfactual Test)
    ax = axes[1, 0]
    cats = ["In-Distribution\nAppearance", "Counterfactual\nSwapped Appearance (OOD)"]
    ag_vals = [cross_app["agnostic_id_mae_kg"], cross_app["agnostic_ood_swapped_mae_kg"]]
    rgb_vals = [cross_app["rgb_coupled_id_mae_kg"], cross_app["rgb_coupled_ood_swapped_mae_kg"]]
    x = np.arange(2)
    w = 0.32
    b1 = ax.bar(x - w / 2, ag_vals, w, label="Ours: Appearance-Agnostic (P₀ only)", color="#1d6b63", edgecolor="#1e293b", lw=0.6)
    b2 = ax.bar(x + w / 2, rgb_vals, w, label="Baseline: RGB-Coupled World Model", color="#b03a2e", edgecolor="#1e293b", lw=0.6)
    for grp in (b1, b2):
        for b in grp:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f} kg", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, max(rgb_vals + ag_vals) * 1.28)
    ax.set_ylabel("Mass Estimation MAE (kg) ↓")
    ax.set_title("(C) Mechanism Study: Cross-Appearance Generalization (Zero RGB Leakage)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.2)

    # (D) Multi-Round Persistent Scene (R1-R4) + Sudden Environment Shift at Round 5 (R5-R8)
    ax = axes[1, 1]
    rds = shift_res["rounds"]
    ax2 = ax.twinx()
    l1 = ax.plot(rds, shift_res["ours_succ_pct"], "-o", color="#1d6b63", lw=2.2, ms=5.5, label="Ours Success (%)")
    l2 = ax.plot(rds, shift_res["unfiltered_admit_succ_pct"], "--s", color="#9c6b26", lw=1.7, ms=4.8, label="Unfiltered Admission (%)")
    l3 = ax.plot(rds, shift_res["stale_mem_succ_pct"], ":^", color="#b03a2e", lw=1.8, ms=5.0, label="No Override / Stale Memory (%)")
    l4 = ax2.bar(rds, shift_res["ours_avg_probes"], width=0.38, color="#6b4c9a", alpha=0.26, edgecolor="#6b4c9a", lw=0.7, label="Ours Avg Probes")
    ax.axvline(4.5, color="#b03a2e", ls="--", lw=1.1)
    ax.text(4.6, 22, "Round 5:\nSudden Shift!\n(Latch + Damping)", fontsize=7.6, fontweight="bold", color="#8c2d23")
    ax.set_xticks(rds)
    ax.set_ylim(0, 112)
    ax2.set_ylim(0, 1.35)
    ax.set_xlabel("Persistent Scene Interaction Round")
    ax.set_ylabel("Task Success Rate (%)", color="#1e293b")
    ax2.set_ylabel("Ours Avg Probes / Round", color="#4a3270")
    ax.set_title("(D) Multi-Round Reuse & Mid-Run Environment Shift Recovery", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.grid(alpha=0.25)
    # Unified legend
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, frameon=False, fontsize=7.4, loc="lower left")

    fig.suptitle("Phase 3 Gate-3 Benchmark: Table-3 Four-Quadrant Evaluation, Cross-Appearance & Shift Recovery", fontsize=12.4, fontweight="bold", color="#0f172a", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved Phase 3 paper figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/phase3")
    parser.add_argument("--n_per_quad", type=int, default=40, help="40 x 4 quads = 160 tasks/seed -> 480 tasks across 3 seeds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026])
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load or train Appearance-Agnostic 3-Head World Model + Dataset
    p1_dir = ROOT / "outputs/phase1"
    data_cache = p1_dir / "phase1_dataset.npz"
    if not data_cache.exists():
        data_cache = p1_dir / "phase1_quick_data.npz"
    data = collect_counterfactual_dataset(n_samples=2600, seed=42, cache_path=data_cache)

    wm_ckpt = p1_dir / "world_model_best.pt"
    wm = AppearanceAgnosticWorldModel(act_dim=6, phi_dim=3, tau_dim=12, hidden_dim=128).to(device)
    if wm_ckpt.exists():
        ck = torch.load(wm_ckpt, map_location=device)
        wm.load_state_dict(ck["state_dict"])
        wm.eval()
        print(f"[WM] Loaded existing Phase 1 World Model from {wm_ckpt}")
    else:
        wm, _ = train_world_model(data, device=device, epochs=50, ckpt_path=wm_ckpt)
        wm.eval()

    planner = RiskAwarePlanner(model=wm, device=device, tau_risk=0.22, tau_safe_probe=0.14)
    p1_env = Phase1CounterfactualEnv()
    kitchen_env = CounterfactualKitchenEnv()

    # 2. Main 7-Method Comparison across 3 independent random seeds (Four Quadrants)
    main_methods = [
        "Visual Prior Only",
        "Conservative DR",
        "Implicit RMA / UP-OSI",
        "Always-Probe (ASID)",
        "Never-Probe (L1+L3)",
        "Ours (Full 4-Level)",
        "Oracle (Sim GT)",
    ]
    print(f"\n[Main Benchmark] Running {len(main_methods)} methods x {len(args.seeds)} seeds x {args.n_per_quad*4} tasks...")
    main_raw = {m: [] for m in main_methods}
    for sd in args.seeds:
        suite = generate_quadrant_suite(n_per_quad=args.n_per_quad, seed=sd)
        for m in main_methods:
            main_raw[m].append(run_method_on_suite(m, suite, p1_env, kitchen_env, planner, seed=sd))
    main_agg = {m: agg_seeds(main_raw[m]) for m in main_methods}

    print(f"\n  {'Method':<24} | {'Q1%':>5} | {'Q2%':>5} | {'Q3%':>5} | {'Q4%':>5} | {'Overall %':>13} | {'Irrev Fail %':>12} | {'Probes':>6}")
    print("  " + "-" * 94)
    for m in main_methods:
        r = main_agg[m]
        ov = r["Overall"]
        print(
            f"  {m:<24} | {r['Q1']['succ_pct_mean']:5.1f} | {r['Q2']['succ_pct_mean']:5.1f} | "
            f"{r['Q3']['succ_pct_mean']:5.1f} | {r['Q4']['succ_pct_mean']:5.1f} | "
            f"{ov['succ_pct_mean']:5.1f} +/- {ov['succ_pct_std']:4.1f} | "
            f"{ov['irrev_pct_mean']:5.1f} +/- {ov['irrev_pct_std']:3.1f} | {ov['avg_probes_mean']:6.3f}"
        )

    # 3. Four Core Ablations across 3 seeds
    abl_configs = [
        ("Ours (Full 4-Level)", dict(use_vlm_calib=True, use_event_prop=True, use_risk_head=True, use_wakeup_delta=True)),
        ("w/o VLM Calibration (Zero-Shot σ₀)", dict(use_vlm_calib=False, use_event_prop=True, use_risk_head=True, use_wakeup_delta=True)),
        ("w/o Event Propagation", dict(use_vlm_calib=True, use_event_prop=False, use_risk_head=True, use_wakeup_delta=True)),
        ("w/o Risk Head (σ-Only)", dict(use_vlm_calib=True, use_event_prop=True, use_risk_head=False, use_wakeup_delta=True)),
        ("w/o Δφ_event Wakeup", dict(use_vlm_calib=True, use_event_prop=True, use_risk_head=True, use_wakeup_delta=False)),
    ]
    print(f"\n[Ablations] Running {len(abl_configs)} variants x {len(args.seeds)} seeds...")
    abl_raw = {nm: [] for nm, _ in abl_configs}
    for sd in args.seeds:
        suite = generate_quadrant_suite(n_per_quad=args.n_per_quad, seed=sd)
        for nm, cfg in abl_configs:
            abl_raw[nm].append(run_method_on_suite(nm, suite, p1_env, kitchen_env, planner, seed=sd, **cfg))
    abl_agg = {nm: agg_seeds(abl_raw[nm]) for nm, _ in abl_configs}

    print(f"  {'Ablation Variant':<36} | {'Overall %':>9} | {'Irrev Fail %':>12} | {'Avg Probes':>10} | {'Extra Time':>10}")
    print("  " + "-" * 86)
    for nm, _ in abl_configs:
        ov = abl_agg[nm]["Overall"]
        print(f"  {nm:<36} | {ov['succ_pct_mean']:8.1f}% | {ov['irrev_pct_mean']:11.1f}% | {ov['avg_probes_mean']:10.3f} | {ov['extra_t_mean']:9.2f}s")

    # 4. Mechanism Study 1: Cross-Appearance Generalization
    print("\n[Mechanism Study 1] Training RGB-Coupled World Model for Counterfactual Color-Swap Test...")
    cross_app = run_cross_appearance_study(wm, data, device=device, epochs=40)
    print("  Cross-Appearance Mass MAE:", json.dumps(cross_app))

    # 5. Multi-Round Persistent Scene & Round-5 Sudden Environment Shift
    print("\n[Multi-Round Shift] Running 30 trials x 8 rounds (Environment Shift at Round 5)...")
    shift_res = run_multi_round_shift_study(n_trials=30, n_rounds=8, seed=99)
    print(f"  Ours Succ R1..R8 (%): {shift_res['ours_succ_pct']}")
    print(f"  Ours Probes R1..R8 : {shift_res['ours_avg_probes']}")
    print(f"  Stale Mem R1..R8 (%): {shift_res['stale_mem_succ_pct']}")

    # 6. Export Paper-Ready LaTeX Tables & 4-Panel Academic Figure
    tex_main = format_main_latex_table(main_agg, main_methods)
    tex_abl = format_ablation_latex_table(abl_agg, [nm for nm, _ in abl_configs], cross_app)
    (out_dir / "phase3_main_table.tex").write_text(tex_main, encoding="utf-8")
    (out_dir / "phase3_ablation_table.tex").write_text(tex_abl, encoding="utf-8")
    plot_phase3_paper_figures(main_agg, cross_app, shift_res, out_dir / "phase3_paper_figures.png")

    ours_ov = main_agg["Ours (Full 4-Level)"]["Overall"]
    asid_ov = main_agg["Always-Probe (ASID)"]["Overall"]
    never_ov = main_agg["Never-Probe (L1+L3)"]["Overall"]
    gate3_pass = (
        (ours_ov["succ_pct_mean"] >= 94.0)
        and (ours_ov["irrev_pct_mean"] <= 2.5)
        and (ours_ov["succ_pct_mean"] > asid_ov["succ_pct_mean"])
        and (ours_ov["avg_probes_mean"] <= 0.45)
        and (ours_ov["irrev_pct_mean"] < never_ov["irrev_pct_mean"] - 5.0)
        and (cross_app["rgb_coupled_ood_swapped_mae_kg"] > cross_app["agnostic_ood_swapped_mae_kg"] * 3.0)
    )

    report = {
        "gate3_pass": gate3_pass,
        "elapsed_sec": round(time.time() - t_all, 1),
        "n_tasks_per_method_total": len(args.seeds) * args.n_per_quad * 4,
        "main_benchmark_3seeds": main_agg,
        "ablations_3seeds": {nm: abl_agg[nm]["Overall"] for nm, _ in abl_configs},
        "cross_appearance_study": cross_app,
        "multi_round_shift_study": shift_res,
    }
    with open(out_dir / "phase3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 76)
    print(f"GATE 3 VERDICT: {'PASS (Paper-Ready Table-3 Main Results & Ablations Complete!)' if gate3_pass else 'NEEDS TUNING'}")
    print("=" * 76)
    print("\n--- Generated LaTeX Main Table ---")
    print(tex_main)
    print("\n--- Generated LaTeX Ablation Table ---")
    print(tex_abl)


if __name__ == "__main__":
    main()
