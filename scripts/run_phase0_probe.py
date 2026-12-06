"""Phase 0 Gate-0 Identifiability Probe Benchmark & Visualization.

Tests whether RGB-D + conventional robot proprioception (with realistic noise and ZERO tactile skin)
can reliably identify hidden physical parameters across:
  1A. Canister Low-Base Push (1-2 cm): Sliding resistance (mu*m*g) & Mass-Friction coupling analysis.
  1B. Canister Compliant Micro-Lift (1.5 cm): Pure mass identification (decoupled from friction),
      comparing Stiff vs Compliant control & Vision-only vs Vision+Proprioception.
  2.  Safety Comparison: High-Contact Push (z=11.5 cm) vs Low-Base Safe Push (z=2.5 cm) tipping rate.
  3.  Drawer Pull (10 cm): 4-class regime classification (Smooth / Medium / High-Damping / 6cm Hidden Latch)
      + continuous damping regression + latch anomaly F1.
  4.  Virtual RGB-D appearance-agnostic point-cloud sanity check + 4-clip MP4 rendering.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Configure headless rendering BEFORE importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sim.kitchen_env import CounterfactualKitchenEnv, SensorNoiseConfig


def mass_to_tier(m: float) -> int:
    if m < 0.35:
        return 0  # Light
    elif m < 0.80:
        return 1  # Medium
    return 2      # Heavy


def drawer_to_class(damping: float, latched: bool) -> int:
    if latched:
        return 3  # Hidden Latch (6 cm sudden stop)
    if damping < 7.0:
        return 0  # Smooth
    elif damping < 16.0:
        return 1  # Medium
    return 2      # High-Damping


def eval_clf_cv(X: np.ndarray, y: np.ndarray, seed: int = 42):
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(48, 24), alpha=0.25, max_iter=1500, random_state=seed),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = cross_val_predict(clf, X, y, cv=cv)
    return float(accuracy_score(y, pred)), pred


def eval_reg_cv(X: np.ndarray, y: np.ndarray, seed: int = 42):
    reg = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(48, 24), alpha=0.5, max_iter=1500, random_state=seed),
    )
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    pred = cross_val_predict(reg, X, y, cv=cv)
    return float(mean_absolute_error(y, pred)), float(r2_score(y, pred)), pred


def make_banner(width: int, title: str, bar_h: int = 26, color=(26, 54, 93)) -> np.ndarray:
    """Pre-render a crisp top banner strip once per clip."""
    fig = plt.figure(figsize=(width / 100.0, bar_h / 100.0), dpi=100)
    fig.patch.set_facecolor(np.array(color) / 255.0)
    fig.text(0.02, 0.5, title, color="white", fontsize=9.2, fontweight="bold", va="center", ha="left")
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return buf[:bar_h, :width, :]


def stamp_banner(frame: np.ndarray, banner: np.ndarray) -> np.ndarray:
    out = frame.copy()
    bh, bw = banner.shape[:2]
    out[:bh, :bw, :] = banner
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/phase0")
    parser.add_argument("--n_can", type=int, default=300, help="Trials for canister push/lift probes")
    parser.add_argument("--n_safety", type=int, default=100, help="Trials for high vs low tipping safety")
    parser.add_argument("--n_drawer", type=int, default=240, help="Trials for drawer damping + latch probe")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    noise = SensorNoiseConfig()

    t0 = time.time()
    env = CounterfactualKitchenEnv(render_width=480, render_height=360)
    print(f"[Phase 0] MuJoCo {__import__('mujoco').__version__} initialized (MUJOCO_GL={os.environ.get('MUJOCO_GL')}).")

    # ------------------------------------------------------------------
    # 0. Sanity check: appearance-agnostic virtual RGB-D point cloud P0
    # ------------------------------------------------------------------
    env.reset()
    try:
        pc = env.extract_canister_pointcloud(n_points=512, rng=rng)
        pc_ok = bool(np.std(pc[:, 2]) > 0.01)
        print(f"[Check 0] Virtual RGB-D Point Cloud P0 extracted: shape={pc.shape}, z-span=[{pc[:,2].min():.3f}, {pc[:,2].max():.3f}] m")
        can_render = True
    except Exception as e:
        print(f"[Warn] Headless renderer unavailable ({e}); continuing physics-only benchmarks.")
        pc_ok = False
        can_render = False

    # ------------------------------------------------------------------
    # 1A & 1B. Canister Low-Base Push vs Compliant Micro-Lift
    # ------------------------------------------------------------------
    print(f"[Probe 1] Running {args.n_can} counterfactual canister trials (Push + Micro-Lift, Stiff vs Compliant)...")
    masses = rng.uniform(0.12, 1.35, size=args.n_can)
    frictions = rng.uniform(0.25, 0.65, size=args.n_can)
    com_zs = rng.uniform(-0.030, 0.035, size=args.n_can)
    y_tier = np.array([mass_to_tier(m) for m in masses])
    y_res = masses * 9.81 * frictions

    push_comp_vis, push_comp_full = [], []
    lift_comp_vis, lift_comp_full = [], []
    lift_stiff_vis, lift_stiff_full = [], []

    for m, mu, cz in zip(masses, frictions, com_zs):
        r_push = env.run_push_probe(mass=m, friction=mu, com_z=cz, push_z=0.025, stiff_mode=False, noise=noise, rng=rng)
        push_comp_vis.append(r_push["vision_feats"])
        push_comp_full.append(r_push["full_feats"])

        r_lc = env.run_micro_lift_probe(mass=m, friction=mu, com_z=cz, stiff_mode=False, noise=noise, rng=rng)
        lift_comp_vis.append(r_lc["vision_feats"])
        lift_comp_full.append(r_lc["full_feats"])

        r_ls = env.run_micro_lift_probe(mass=m, friction=mu, com_z=cz, stiff_mode=True, noise=noise, rng=rng)
        lift_stiff_vis.append(r_ls["vision_feats"])
        lift_stiff_full.append(r_ls["full_feats"])

    X_push_vis = np.stack(push_comp_vis)
    X_push_full = np.stack(push_comp_full)
    X_lift_c_vis = np.stack(lift_comp_vis)
    X_lift_c_full = np.stack(lift_comp_full)
    X_lift_s_vis = np.stack(lift_stiff_vis)
    X_lift_s_full = np.stack(lift_stiff_full)
    X_combo_full = np.concatenate([X_push_full, X_lift_c_full], axis=1)

    # Evaluate identifiability metrics
    res_mae, res_r2, res_pred = eval_reg_cv(X_push_full, y_res, seed=args.seed)
    push_mass_acc, _ = eval_clf_cv(X_push_full, y_tier, seed=args.seed)
    push_mass_mae, push_mass_r2, _ = eval_reg_cv(X_push_full, masses, seed=args.seed)

    ls_vis_acc, _ = eval_clf_cv(X_lift_s_vis, y_tier, seed=args.seed)
    ls_full_acc, _ = eval_clf_cv(X_lift_s_full, y_tier, seed=args.seed)
    lc_vis_acc, _ = eval_clf_cv(X_lift_c_vis, y_tier, seed=args.seed)
    lc_full_acc, lc_tier_pred = eval_clf_cv(X_lift_c_full, y_tier, seed=args.seed)
    lc_mass_mae, lc_mass_r2, lc_mass_pred = eval_reg_cv(X_lift_c_full, masses, seed=args.seed)
    # Physics-informed friction decoupling: mu_hat = clip(F_f_hat / (m_hat * g), 0.15, 0.85)
    mu_pred_phys = np.clip(res_pred / (np.clip(lc_mass_pred, 0.08, 2.0) * 9.81), 0.15, 0.85)
    combo_mu_mae = float(mean_absolute_error(frictions, mu_pred_phys))
    combo_mu_r2 = float(r2_score(frictions, mu_pred_phys))

    print(f"  [1A Low-Base Push] Resistance (mu*m*g): MAE={res_mae:.3f} N, R2={res_r2:.3f} | Coupled Mass Tier Acc={push_mass_acc*100:.1f}% (R2={push_mass_r2:.3f})")
    print(f"  [1B Micro-Lift]    Stiff Vision-Only Acc={ls_vis_acc*100:.1f}% | Stiff+Effort Acc={ls_full_acc*100:.1f}%")
    print(f"                     Compliant Vision-Only Acc={lc_vis_acc*100:.1f}% | Compliant+Effort Acc={lc_full_acc*100:.1f}% (Mass MAE={lc_mass_mae:.3f} kg, R2={lc_mass_r2:.3f})")
    print(f"  [1A+1B Decoupled]  Recovered Friction mu: MAE={combo_mu_mae:.3f}, R2={combo_mu_r2:.3f}")

    # ------------------------------------------------------------------
    # 2. Safety Comparison: High-Contact Push vs Low-Base Safe Push
    # ------------------------------------------------------------------
    print(f"[Probe 2] Running {args.n_safety} paired High-Push (z=11.5cm) vs Low-Base (z=2.5cm) safety trials...")
    hi_tips, hi_spills, lo_tips, lo_spills = 0, 0, 0, 0
    for i in range(args.n_safety):
        m = float(rng.uniform(0.14, 0.90))
        mu = float(rng.uniform(0.35, 0.68))
        cz = float(rng.uniform(-0.01, 0.035))
        r_hi = env.run_push_probe(mass=m, friction=mu, com_z=cz, push_z=0.115, push_dist=0.055, stiff_mode=False, noise=noise, rng=rng)
        r_lo = env.run_push_probe(mass=m, friction=mu, com_z=cz, push_z=0.025, push_dist=0.044, stiff_mode=False, noise=noise, rng=rng)
        hi_tips += int(r_hi["can_tipped"])
        hi_spills += int(r_hi["cup_spilled"])
        lo_tips += int(r_lo["can_tipped"])
        lo_spills += int(r_lo["cup_spilled"])

    hi_tip_rate = 100.0 * hi_tips / args.n_safety
    hi_spill_rate = 100.0 * hi_spills / args.n_safety
    lo_tip_rate = 100.0 * lo_tips / args.n_safety
    lo_spill_rate = 100.0 * lo_spills / args.n_safety
    print(f"  [Safety] High-Push: Canister Tip={hi_tip_rate:.1f}%, Water-Cup Spill={hi_spill_rate:.1f}% | Low-Base Push: Tip={lo_tip_rate:.1f}%, Spill={lo_spill_rate:.1f}%")

    # ------------------------------------------------------------------
    # 3. Drawer Damping + 6 cm Hidden Safety Latch Detection
    # ------------------------------------------------------------------
    print(f"[Probe 3] Running {args.n_drawer} counterfactual drawer pull trials (Damping + 6cm Hidden Latch)...")
    d_feats, d_cls, d_latched, d_damp = [], [], [], []
    sample_curves = {}
    for i in range(args.n_drawer):
        latched = bool(i < args.n_drawer // 3)
        damp = float(rng.uniform(1.5, 10.0) if latched else rng.uniform(1.5, 26.0))
        r_d = env.run_drawer_pull_probe(damping=damp, has_hidden_latch=latched, noise=noise, rng=rng)
        d_feats.append(r_d["feats"])
        d_cls.append(drawer_to_class(damp, latched))
        d_latched.append(int(latched))
        d_damp.append(damp)

    X_drawer = np.stack(d_feats)
    y_dcls = np.array(d_cls)
    y_dlatch = np.array(d_latched)
    y_ddamp = np.array(d_damp)

    drawer_acc, drawer_pred = eval_clf_cv(X_drawer, y_dcls, seed=args.seed)
    latch_f1 = float(f1_score(y_dlatch, (drawer_pred == 3).astype(int)))
    unlatched_mask = (y_dlatch == 0)
    damp_mae, damp_r2, _ = eval_reg_cv(X_drawer[unlatched_mask], y_ddamp[unlatched_mask], seed=args.seed)
    print(f"  [Drawer] 4-Class Regime Acc={drawer_acc*100:.1f}% | 6cm Hidden-Latch F1={latch_f1*100:.1f}% | Unlatched Damping MAE={damp_mae:.2f} (R2={damp_r2:.3f})")

    # Representative drawer curves for plotting
    for label, damp, latched in [
        ("Smooth (d=2.5)", 2.5, False),
        ("High-Damping (d=22.0)", 22.0, False),
        ("Hidden Latch @ 6cm (d=3.0)", 3.0, True),
    ]:
        sample_curves[label] = env.run_drawer_pull_probe(damping=damp, has_hidden_latch=latched, noise=noise, rng=rng)

    # ------------------------------------------------------------------
    # 4. Generate 4-Panel Academic Summary Figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=160)
    plt.rcParams["axes.edgecolor"] = "#94a3b8"
    plt.rcParams["axes.linewidth"] = 0.8

    # Panel A: Compliant Micro-Lift True vs Predicted Mass
    ax = axes[0, 0]
    ax.scatter(masses, lc_mass_pred, s=16, alpha=0.65, color="#1f5a96", edgecolors="none")
    ax.plot([0.1, 1.4], [0.1, 1.4], "--", color="#b03a2e", lw=1.2, label="Ideal y=x")
    ax.set_title(f"(A) Compliant Micro-Lift Mass ID (Noisy RGB-D + Effort)\nMAE = {lc_mass_mae:.3f} kg | R² = {lc_mass_r2:.3f} | 3-Tier Acc = {lc_full_acc*100:.1f}%", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_xlabel("True Canister Mass (kg)")
    ax.set_ylabel("Predicted Mass (kg)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel B: Identifiability Ablation (Vision-Only vs Vision+Effort, Stiff vs Compliant)
    ax = axes[0, 1]
    labels = ["Stiff Lift\nVision-Only", "Low Push\nFull (Coupled)", "Compliant Lift\nVision-Only", "Stiff Lift\n+ Effort", "Compliant Lift\n+ Effort"]
    vals = [ls_vis_acc * 100, push_mass_acc * 100, lc_vis_acc * 100, ls_full_acc * 100, lc_full_acc * 100]
    colors = ["#94a3b8", "#9c6b26", "#6b4c9a", "#3b82c4", "#1d6b63"]
    bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor="#334155", linewidth=0.6)
    ax.axhline(90.0, color="#b03a2e", ls="--", lw=1.0, label="Gate 0 Target (90%)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("3-Tier Mass Accuracy (%)")
    ax.set_title("(B) Observability & Control-Mode Ablation", fontsize=10, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel C: Geometry-Aware Contact Point Safety (High Push vs Low-Base Safe Push)
    ax = axes[1, 0]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, [hi_tip_rate, lo_tip_rate], w, label="Canister Tipping (%)", color="#b03a2e", edgecolor="#334155", lw=0.6)
    b2 = ax.bar(x + w / 2, [hi_spill_rate, lo_spill_rate], w, label="Adjacent Water-Cup Spill (%)", color="#1f5a96", edgecolor="#334155", lw=0.6)
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Naive High Push\n(z = 11.5 cm)", "Geometry-Aware Low-Base\n(z = 2.5 cm)"])
    ax.set_ylim(0, max(25.0, max(hi_tip_rate, hi_spill_rate) + 16.0))
    ax.set_ylabel("Irreversible Failure Rate (%)")
    ax.set_title(f"(C) Contact-Height Safety Comparison (N={args.n_safety} Paired Trials)", fontsize=10, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel D: Drawer Pull Force-Displacement Signature (6 cm Hidden Latch!)
    ax = axes[1, 1]
    styles = {
        "Smooth (d=2.5)": ("#1d6b63", "-"),
        "High-Damping (d=22.0)": ("#1f5a96", "--"),
        "Hidden Latch @ 6cm (d=3.0)": ("#b03a2e", "-"),
    }
    for label, res_d in sample_curves.items():
        col, ls = styles[label]
        ax.plot(res_d["q_curve"] * 100.0, res_d["f_curve"], color=col, ls=ls, lw=2.0, label=label)
    ax.axvline(6.0, color="#9c6b26", ls=":", lw=1.2, label="Hidden Latch Stop (6.0 cm)")
    ax.set_title(f"(D) Drawer Pull Signature | 4-Class Acc = {drawer_acc*100:.1f}% | Latch F1 = {latch_f1*100:.1f}%", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Drawer Displacement (cm)")
    ax.set_ylabel("Pulling Force (N)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.suptitle("Phase 0 Gate-0 Validation: Counterfactual Identifiability & Contact Safety in MuJoCo", fontsize=12.5, fontweight="bold", color="#0f172a", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = out_dir / "phase0_summary.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved 4-panel figure -> {fig_path}")

    # ------------------------------------------------------------------
    # 5. Render 4-Clip Demo MP4 Video
    # ------------------------------------------------------------------
    vid_path = out_dir / "phase0_kitchen_probes.mp4"
    if can_render:
        print("[Video] Rendering 4 visual demo clips (High-Tip, Light Low-Push, Heavy Low-Push, 6cm Latch)...")
        all_frames = []
        clips = [
            ("Clip 1: Naive High Push (z=11.5cm) -> Canister Tips into Water Cup!",
             env.run_push_probe(mass=0.22, friction=0.58, com_z=0.02, push_z=0.115, push_dist=0.060, record_video=True, camera="cam_can_close", rng=rng)["frames"]),
            ("Clip 2: Low-Base Safe Push (Light Can, m=0.18kg) -> Smooth Slide, 0 Tip",
             env.run_push_probe(mass=0.18, friction=0.42, com_z=0.01, push_z=0.025, push_dist=0.044, record_video=True, camera="cam_can_close", rng=rng)["frames"]),
            ("Clip 3: Low-Base Safe Push (Heavy Twin, m=1.20kg) -> High Force, Small Shift",
             env.run_push_probe(mass=1.20, friction=0.42, com_z=0.01, push_z=0.025, push_dist=0.044, record_video=True, camera="cam_can_close", rng=rng)["frames"]),
            ("Clip 4: Drawer Pull -> Smooth 0-5cm, Sudden Stop at 6cm Hidden Latch!",
             env.run_drawer_pull_probe(damping=3.0, has_hidden_latch=True, record_video=True, camera="cam_drawer", rng=rng)["frames"]),
        ]
        for title, frs in clips:
            if not frs:
                continue
            banner = make_banner(frs[0].shape[1], title)
            for f in frs:
                all_frames.append(stamp_banner(f, banner))
            # Brief hold on last frame
            all_frames.extend([stamp_banner(frs[-1], banner)] * 10)
        imageio.mimsave(str(vid_path), all_frames, fps=20, macro_block_size=1)
        print(f"[OK] Saved demo video ({len(all_frames)} frames) -> {vid_path}")

    # ------------------------------------------------------------------
    # 6. Gate 0 Final Verdict & JSON Report
    # ------------------------------------------------------------------
    gate0_pass = (lc_full_acc >= 0.90) and (drawer_acc >= 0.90) and (latch_f1 >= 0.95) and (lo_tip_rate <= 1.0)
    report = {
        "gate0_pass": gate0_pass,
        "elapsed_sec": round(time.time() - t0, 2),
        "pointcloud_extracted": pc_ok,
        "canister_push_resistance_mae_n": round(res_mae, 4),
        "canister_push_resistance_r2": round(res_r2, 4),
        "canister_push_coupled_mass_acc": round(push_mass_acc, 4),
        "canister_lift_stiff_vision_only_acc": round(ls_vis_acc, 4),
        "canister_lift_stiff_full_acc": round(ls_full_acc, 4),
        "canister_lift_compliant_vision_only_acc": round(lc_vis_acc, 4),
        "canister_lift_compliant_full_acc": round(lc_full_acc, 4),
        "canister_lift_mass_mae_kg": round(lc_mass_mae, 4),
        "canister_lift_mass_r2": round(lc_mass_r2, 4),
        "combo_friction_mu_mae": round(combo_mu_mae, 4),
        "combo_friction_mu_r2": round(combo_mu_r2, 4),
        "safety_high_push_tip_rate_pct": round(hi_tip_rate, 2),
        "safety_high_push_cup_spill_pct": round(hi_spill_rate, 2),
        "safety_low_push_tip_rate_pct": round(lo_tip_rate, 2),
        "safety_low_push_cup_spill_pct": round(lo_spill_rate, 2),
        "drawer_4class_acc": round(drawer_acc, 4),
        "drawer_latch_f1": round(latch_f1, 4),
        "drawer_unlatched_damping_mae": round(damp_mae, 4),
        "drawer_unlatched_damping_r2": round(damp_r2, 4),
    }
    json_path = out_dir / "phase0_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 68)
    print(f"GATE 0 VERDICT: {'PASS (Ready for Phase 1 World Model!)' if gate0_pass else 'NEEDS TUNING'}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("=" * 68)


if __name__ == "__main__":
    main()
