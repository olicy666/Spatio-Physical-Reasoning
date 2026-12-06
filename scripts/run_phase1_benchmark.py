"""Phase 1 End-to-End Training & Gate-1 Pareto Frontier Benchmark.

1. Generates 3,600 multi-geometry counterfactual MuJoCo rollouts (with realistic sensor noise
   & counterfactual failure labels) directly into disk/Drive cache (~35s).
2. Trains the pure-PyTorch Appearance-Agnostic 3-Head Physical World Model on GPU (~60-90s).
3. Evaluates 3-Head accuracy, heteroscedastic uncertainty calibration, learned observability,
   and runs the 300-task held-out Pareto Frontier comparison across 5 baselines:
     (1) Blind Execution
     (2) Fixed Conservative
     (3) Level-3 Verify-Only (no risk gating)
     (4) Always-Probe (ASID-style)
     (5) Ours (Risk-Aware Gating + Level 3/4 + 3-Head World Model)
4. Saves publication-grade 4-panel figure `phase1_gate1_summary.png`, checkpoint `world_model_best.pt`,
   and full JSON report `phase1_metrics.json`.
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
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sim.phase1_env import (
    NoiseSpec,
    ObjectSpec,
    Phase1CounterfactualEnv,
    denormalize_phi,
    encode_action,
    normalize_phi,
    sample_noisy_pointcloud,
    sample_random_object,
)
from src.world_model.phys_world_model import AppearanceAgnosticWorldModel, compute_multitask_loss
from src.belief.risk_planner import PhysicalBelief, RiskAwarePlanner, mass_to_exec_effort


def collect_counterfactual_dataset(n_samples: int, seed: int = 42, cache_path: Path | None = None):
    if cache_path is not None and cache_path.exists():
        print(f"[Data] Loading cached dataset from {cache_path}...")
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    print(f"[Data] Collecting {n_samples} multi-geometry counterfactual MuJoCo trajectories...")
    t0 = time.time()
    rng = np.random.default_rng(seed)
    env = Phase1CounterfactualEnv()
    noise = NoiseSpec()

    pcs = np.zeros((n_samples, 256, 3), dtype=np.float32)
    actions = np.zeros((n_samples, 6), dtype=np.float32)
    phis_true = np.zeros((n_samples, 3), dtype=np.float32)
    taus = np.zeros((n_samples, 12), dtype=np.float32)
    phis_bel = np.zeros((n_samples, 3), dtype=np.float32)
    sigs_bel = np.zeros((n_samples, 3), dtype=np.float32)
    risks = np.zeros((n_samples,), dtype=np.float32)

    for i in range(n_samples):
        obj = sample_random_object(rng, high_risk_prob=0.52)
        pc = sample_noisy_pointcloud(obj, n_points=256, noise=noise, rng=rng)
        phi_true_norm = normalize_phi(np.array([obj.mass, obj.com_z_rel, obj.friction], dtype=np.float32))

        # Sample realistic belief prior (50% low-uncertainty, 50% ambiguous opaque twin)
        if rng.random() < 0.50:
            sig = rng.uniform(0.03, 0.10, size=3).astype(np.float32)
            bel = np.clip(phi_true_norm + rng.normal(0.0, 1.0, size=3) * sig, 0.0, 1.0).astype(np.float32)
        else:
            sig = rng.uniform(0.24, 0.42, size=3).astype(np.float32)
            bel = np.clip(rng.uniform(0.15, 0.85, size=3), 0.0, 1.0).astype(np.float32)

        # Sample across all 4 physical action regimes
        u = rng.random()
        if u < 0.28:
            # Low-base safe push
            res = env.execute_action(
                obj, "push",
                contact_z_rel=float(rng.uniform(0.14, 0.30)),
                effort_norm=float(rng.uniform(0.30, 0.65)),
                dist_norm=float(rng.uniform(0.18, 0.55)),
                noise=noise, rng=rng,
            )
        elif u < 0.50:
            # Mid / high contact push (counterfactual tipping & spill rollouts!)
            res = env.execute_action(
                obj, "push",
                contact_z_rel=float(rng.uniform(0.45, 0.88)),
                effort_norm=float(rng.uniform(0.40, 0.85)),
                dist_norm=float(rng.uniform(0.40, 0.90)),
                noise=noise, rng=rng,
            )
        elif u < 0.74:
            # Compliant micro-lift probe (1.5-4.5 cm safe lift, cleanly observes pure mass!)
            res = env.execute_action(
                obj, "lift",
                contact_z_rel=0.50,
                effort_norm=0.50,
                dist_norm=0.25,
                noise=noise, rng=rng,
            )
        else:
            # Counterfactual full lift-transport using BELIEF-driven effort (produces real drop/crush/spill!)
            m_bel_kg = float(denormalize_phi(bel)[0])
            eff_cmd = mass_to_exec_effort(m_bel_kg)
            res = env.execute_action(
                obj, "lift",
                contact_z_rel=0.50,
                effort_norm=eff_cmd,
                dist_norm=0.80,
                noise=noise, rng=rng,
            )

        pcs[i] = pc
        actions[i] = res["action_vec"]
        phis_true[i] = phi_true_norm
        taus[i] = res["tau_norm"]
        phis_bel[i] = bel
        sigs_bel[i] = sig
        risks[i] = 1.0 if res["irreversible_fail"] else 0.0

        if (i + 1) % 600 == 0:
            print(f"  collected {i+1}/{n_samples} ({time.time()-t0:.1f}s), positive risk rate={risks[:i+1].mean()*100:.1f}%")

    data = {
        "pcs": pcs, "actions": actions, "phis_true": phis_true,
        "taus": taus, "phis_bel": phis_bel, "sigs_bel": sigs_bel, "risks": risks,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **data)
        print(f"[Data] Saved compressed dataset -> {cache_path} ({cache_path.stat().st_size/1024/1024:.2f} MB)")
    return data


def train_world_model(data: dict, device: torch.device, epochs: int = 55, batch_size: int = 64, ckpt_path: Path | None = None):
    N = len(data["risks"])
    n_train = int(N * 0.85)
    idx = np.arange(N)

    def make_loader(sl, shuffle):
        ds = TensorDataset(
            torch.from_numpy(data["pcs"][sl]),
            torch.from_numpy(data["actions"][sl]),
            torch.from_numpy(data["phis_true"][sl]),
            torch.from_numpy(data["taus"][sl]),
            torch.from_numpy(data["phis_bel"][sl]),
            torch.from_numpy(data["sigs_bel"][sl]),
            torch.from_numpy(data["risks"][sl]),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    tr_loader = make_loader(idx[:n_train], True)
    va_loader = make_loader(idx[n_train:], False)

    pos_rate = float(np.clip(data["risks"][:n_train].mean(), 0.05, 0.95))
    pos_weight = float(np.clip((1.0 - pos_rate) / pos_rate, 1.0, 5.0))

    model = AppearanceAgnosticWorldModel(act_dim=6, phi_dim=3, tau_dim=12, hidden_dim=128).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] AppearanceAgnosticWorldModel ({n_params/1e6:.3f}M params) on {device} | pos_weight={pos_weight:.2f}")

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for pc, act, phi, tau, bel, sig, rsk in tr_loader:
            pc, act, phi, tau, bel, sig, rsk = [x.to(device) for x in (pc, act, phi, tau, bel, sig, rsk)]
            opt.zero_grad()
            out = model.forward_all(pc, act, phi, tau, bel, sig)
            loss, _ = compute_multitask_loss(out, phi, tau, rsk, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item()) * len(pc)
        sched.step()
        tr_loss /= n_train

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for pc, act, phi, tau, bel, sig, rsk in va_loader:
                pc, act, phi, tau, bel, sig, rsk = [x.to(device) for x in (pc, act, phi, tau, bel, sig, rsk)]
                out = model.forward_all(pc, act, phi, tau, bel, sig)
                loss, _ = compute_multitask_loss(out, phi, tau, rsk, pos_weight=pos_weight)
                va_loss += float(loss.item()) * len(pc)
        va_loss /= (N - n_train)

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 15, 30, 45, epochs):
            print(f"  Epoch {ep:02d}/{epochs} | train={tr_loss:.4f} | val={va_loss:.4f} ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "n_params": n_params}, ckpt_path)
        print(f"[Train] Saved best checkpoint -> {ckpt_path}")

    # Validation head-by-head diagnostics
    model.eval()
    va_sl = idx[n_train:]
    with torch.no_grad():
        pc = torch.from_numpy(data["pcs"][va_sl]).to(device)
        act = torch.from_numpy(data["actions"][va_sl]).to(device)
        phi = torch.from_numpy(data["phis_true"][va_sl]).to(device)
        tau = torch.from_numpy(data["taus"][va_sl]).to(device)
        bel = torch.from_numpy(data["phis_bel"][va_sl]).to(device)
        sig = torch.from_numpy(data["sigs_bel"][va_sl]).to(device)
        out = model.forward_all(pc, act, phi, tau, bel, sig)

    tau_pred = out["tau_pred"].cpu().numpy()
    tau_true = data["taus"][va_sl]
    fwd_r2 = float(r2_score(tau_true.reshape(-1), tau_pred.reshape(-1)))

    phi_pred_n = out["phi_mean"].cpu().numpy()
    sig_pred_n = np.exp(0.5 * out["phi_logvar"].cpu().numpy())
    phi_true_n = data["phis_true"][va_sl]
    phi_pred_si = denormalize_phi(phi_pred_n)
    phi_true_si = denormalize_phi(phi_true_n)

    # Check learned observability: Micro-lift vs Push predicted mass sigma!
    act_va = data["actions"][va_sl]
    is_micro = (act_va[:, 1] > 0.5) & (act_va[:, 4] <= 0.35)
    is_push = (act_va[:, 0] > 0.5)
    lift_mass_mae = float(mean_absolute_error(phi_true_si[is_micro, 0], phi_pred_si[is_micro, 0]))
    lift_mass_r2 = float(r2_score(phi_true_si[is_micro, 0], phi_pred_si[is_micro, 0]))
    sig_m_lift = float(np.mean(sig_pred_n[is_micro, 0]))
    sig_m_push = float(np.mean(sig_pred_n[is_push, 0]))
    sig_mu_lift = float(np.mean(sig_pred_n[is_micro, 2]))
    sig_mu_push = float(np.mean(sig_pred_n[is_push, 2]))

    risk_probs = torch.sigmoid(out["risk_logit"]).cpu().numpy()
    risk_auc = float(roc_auc_score(data["risks"][va_sl], risk_probs))

    val_info = {
        "n_params": n_params,
        "fwd_r2": fwd_r2,
        "lift_mass_mae_kg": lift_mass_mae,
        "lift_mass_r2": lift_mass_r2,
        "risk_roc_auc": risk_auc,
        "learned_sigma_m_lift": sig_m_lift,
        "learned_sigma_m_push": sig_m_push,
        "learned_sigma_mu_lift": sig_mu_lift,
        "learned_sigma_mu_push": sig_mu_push,
        "va_lift_true_m": phi_true_si[is_micro, 0],
        "va_lift_pred_m": phi_pred_si[is_micro, 0],
        "va_lift_sig_m": sig_pred_n[is_micro, 0] * float(1.45 - 0.10),
    }
    print(f"[Val] Forward R2={fwd_r2:.3f} | Micro-Lift Mass MAE={lift_mass_mae:.3f} kg (R2={lift_mass_r2:.3f}) | Risk ROC-AUC={risk_auc:.3f}")
    print(f"[Val] Learned Observability (Normalized sigma): Mass(Lift={sig_m_lift:.3f} vs Push={sig_m_push:.3f}) | Friction(Lift={sig_mu_lift:.3f} vs Push={sig_mu_push:.3f})")
    return model, val_info


def evaluate_pareto_benchmark(model: AppearanceAgnosticWorldModel, device: torch.device, n_tasks: int = 300, seed: int = 123):
    """Run held-out 300-task counterfactual benchmark across 5 baselines."""
    print(f"\n[Benchmark] Evaluating 5 baselines on {n_tasks} unseen counterfactual manipulation tasks...")
    rng = np.random.default_rng(seed)
    env = Phase1CounterfactualEnv()
    noise = NoiseSpec()
    planner = RiskAwarePlanner(model=model, device=device, tau_risk=0.22, tau_safe_probe=0.14, dev_thresh=0.18)

    # Pre-generate identical held-out task suite so all 5 methods face the exact same scenarios
    tasks = []
    for i in range(n_tasks):
        obj = sample_random_object(rng, high_risk_prob=0.50)
        pc = sample_noisy_pointcloud(obj, n_points=256, noise=noise, rng=rng)
        phi_true_n = normalize_phi(np.array([obj.mass, obj.com_z_rel, obj.friction], dtype=np.float32))
        hazard_prox = float(np.clip((0.32 - obj.hazard_dist) / 0.22, 0.0, 1.0))

        # 40% visually clear (low sigma0, e.g. solid wood / transparent), 60% opaque ambiguous twin (high sigma0)
        is_ambiguous = bool(rng.random() < 0.60)
        if not is_ambiguous:
            sig0 = np.array([0.05, 0.08, 0.08], dtype=np.float32)
            bel0 = np.clip(phi_true_n + rng.normal(0.0, 1.0, size=3) * sig0, 0.0, 1.0).astype(np.float32)
        else:
            sig0 = np.array([0.34, 0.30, 0.30], dtype=np.float32)
            # Biased misleading visual prior (opaque twin guessed near median 0.45 +- 0.15)
            bel0 = np.clip(np.array([0.45, 0.48, 0.48]) + rng.normal(0.0, 0.12, size=3), 0.05, 0.95).astype(np.float32)
        tasks.append((obj, pc, PhysicalBelief(bel0, sig0), hazard_prox, is_ambiguous))

    methods = ["Blind Execution", "Fixed Conservative", "Level-3 Verify-Only", "Always-Probe (ASID)", "Ours (Risk-Aware)"]
    stats = {m: {"succ": 0, "irrev_fail": 0, "probes": 0, "retries": 0} for m in methods}
    ours_probe_choices = {"low_base_push": 0, "mid_height_push": 0, "high_contact_push": 0, "compliant_micro_lift": 0}
    ours_probe_fails = 0

    def is_task_success(res_exec: dict) -> bool:
        return (not res_exec["irreversible_fail"]) and (res_exec["dz_end_clean"] >= 0.020)

    for obj, pc, bel0, haz_prox, _ in tasks:
        m0_kg = float(denormalize_phi(bel0.phi_norm)[0])
        eff0 = mass_to_exec_effort(m0_kg)
        a_exec0 = encode_action("lift", 0.50, eff0, 0.80, haz_prox)

        # 1. Blind Execution
        r_b = env.execute_action(obj, "lift", 0.50, eff0, 0.80, noise=noise, rng=rng)
        stats["Blind Execution"]["succ"] += int(is_task_success(r_b))
        stats["Blind Execution"]["irrev_fail"] += int(r_b["irreversible_fail"])

        # 2. Fixed Conservative (always uses cautious low-medium effort=0.40)
        r_c = env.execute_action(obj, "lift", 0.50, 0.40, 0.80, noise=noise, rng=rng)
        stats["Fixed Conservative"]["succ"] += int(is_task_success(r_c))
        stats["Fixed Conservative"]["irrev_fail"] += int(r_c["irreversible_fail"])

        # 3. Level-3 Verify-Only (no risk gating -> always executes first, retries with TTI if recoverable!)
        r_v = env.execute_action(obj, "lift", 0.50, eff0, 0.80, noise=noise, rng=rng)
        if r_v["irreversible_fail"]:
            stats["Level-3 Verify-Only"]["irrev_fail"] += 1
        elif is_task_success(r_v):
            stats["Level-3 Verify-Only"]["succ"] += 1
        else:
            # Recoverable under-force stall -> Level 3 forward discrepancy + online TTI (no extra probe!)
            tau_exp = planner.predict_expected_tau(pc, a_exec0, bel0)
            if float(np.linalg.norm(r_v["tau_norm"] - tau_exp)) > planner.dev_thresh or r_v["dz_end_clean"] < 0.020:
                stats["Level-3 Verify-Only"]["retries"] += 1
                bel_upd = planner.update_belief_from_obs(pc, a_exec0, r_v["tau_norm"], bel0, use_tti_refine=True)
                # Physical lower-bound update: failed lift implies mass > current capacity -> escalate cleanly
                m_est = max(float(denormalize_phi(bel_upd.phi_norm)[0]), m0_kg + 0.45)
                eff_new = mass_to_exec_effort(min(m_est, 1.35))
                r_v2 = env.execute_action(obj, "lift", 0.50, eff_new, 0.80, noise=noise, rng=rng)
                stats["Level-3 Verify-Only"]["succ"] += int(is_task_success(r_v2))
                stats["Level-3 Verify-Only"]["irrev_fail"] += int(r_v2["irreversible_fail"])

        # 4. Always-Probe (ASID-style: probes EVERY object upfront with safe micro-lift)
        stats["Always-Probe (ASID)"]["probes"] += 1
        r_p = env.execute_action(obj, "lift", 0.50, 0.50, 0.25, noise=noise, rng=rng)
        bel_p = planner.update_belief_from_obs(pc, r_p["action_vec"], r_p["tau_norm"], bel0, use_tti_refine=True)
        eff_p = mass_to_exec_effort(float(denormalize_phi(bel_p.phi_norm)[0]))
        r_pe = env.execute_action(obj, "lift", 0.50, eff_p, 0.80, noise=noise, rng=rng)
        stats["Always-Probe (ASID)"]["succ"] += int(is_task_success(r_pe))
        stats["Always-Probe (ASID)"]["irrev_fail"] += int(r_p["irreversible_fail"] or r_pe["irreversible_fail"])

        # 5. Ours (Risk-Aware Gating: risk_head decides Level 3 vs skip-3-to-Level-4!)
        p_risk = planner.estimate_risk(pc, a_exec0, bel0)
        if p_risk >= planner.tau_risk:
            # High risk (irreversible): skip Level 3 -> Level 4 Risk-Filtered EIG Probe!
            stats["Ours (Risk-Aware)"]["probes"] += 1
            best_cand, _, _ = planner.select_safe_informative_probe(pc, bel0, haz_prox, n_particles=8, rng=rng)
            ours_probe_choices[best_cand["name"]] += 1
            r_op = env.execute_action(
                obj, best_cand["action_type"], best_cand["contact_z_rel"],
                best_cand["effort_norm"], best_cand["dist_norm"], noise=noise, rng=rng
            )
            if r_op["irreversible_fail"]:
                ours_probe_fails += 1
                stats["Ours (Risk-Aware)"]["irrev_fail"] += 1
            else:
                bel_o = planner.update_belief_from_obs(pc, r_op["action_vec"], r_op["tau_norm"], bel0, use_tti_refine=True)
                eff_o = mass_to_exec_effort(float(denormalize_phi(bel_o.phi_norm)[0]))
                r_oe = env.execute_action(obj, "lift", 0.50, eff_o, 0.80, noise=noise, rng=rng)
                stats["Ours (Risk-Aware)"]["succ"] += int(is_task_success(r_oe))
                stats["Ours (Risk-Aware)"]["irrev_fail"] += int(r_oe["irreversible_fail"])
        else:
            # Low risk (recoverable or low sigma0): skip upfront probe -> Level 3 verify-while-executing!
            r_o1 = env.execute_action(obj, "lift", 0.50, eff0, 0.80, noise=noise, rng=rng)
            if r_o1["irreversible_fail"]:
                stats["Ours (Risk-Aware)"]["irrev_fail"] += 1
            elif is_task_success(r_o1):
                stats["Ours (Risk-Aware)"]["succ"] += 1
            else:
                # Recoverable stall on clear tabletop -> online Level 3 TTI correction (0 upfront probes!)
                stats["Ours (Risk-Aware)"]["retries"] += 1
                bel_o = planner.update_belief_from_obs(pc, a_exec0, r_o1["tau_norm"], bel0, use_tti_refine=True)
                m_est = max(float(denormalize_phi(bel_o.phi_norm)[0]), m0_kg + 0.45)
                eff_o = mass_to_exec_effort(min(m_est, 1.35))
                r_o2 = env.execute_action(obj, "lift", 0.50, eff_o, 0.80, noise=noise, rng=rng)
                stats["Ours (Risk-Aware)"]["succ"] += int(is_task_success(r_o2))
                stats["Ours (Risk-Aware)"]["irrev_fail"] += int(r_o2["irreversible_fail"])

    summary = {}
    print(f"  {'Method':<22} | {'Success %':>9} | {'Irrev Fail %':>12} | {'Avg Probes':>10} | {'L3 Retries':>10}")
    print("  " + "-" * 74)
    for m in methods:
        s = stats[m]
        rec = {
            "success_pct": round(100.0 * s["succ"] / n_tasks, 2),
            "irrev_fail_pct": round(100.0 * s["irrev_fail"] / n_tasks, 2),
            "avg_probes": round(s["probes"] / n_tasks, 3),
            "avg_l3_retries": round(s["retries"] / n_tasks, 3),
        }
        summary[m] = rec
        print(f"  {m:<22} | {rec['success_pct']:8.1f}% | {rec['irrev_fail_pct']:11.1f}% | {rec['avg_probes']:10.3f} | {rec['avg_l3_retries']:10.3f}")

    print(f"  [Ours Level-4 Probe Selection Counts]: {ours_probe_choices} (probe failures={ours_probe_fails})")
    return summary, ours_probe_choices, ours_probe_fails


def plot_gate1_summary(val_info: dict, bench: dict, probe_choices: dict, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4), dpi=170)
    plt.rcParams["axes.edgecolor"] = "#94a3b8"

    # (A) Heteroscedastic Inverse Head: Predicted vs True Mass with +-1 sigma error bars
    ax = axes[0, 0]
    tm, pm, sm = val_info["va_lift_true_m"], val_info["va_lift_pred_m"], val_info["va_lift_sig_m"]
    step = max(1, len(tm) // 75)
    ax.errorbar(tm[::step], pm[::step], yerr=sm[::step], fmt="o", ms=3.8, color="#1f5a96",
                ecolor="#93b4d4", elinewidth=0.9, capsize=1.8, alpha=0.85, label="Inverse Head (±1σ)")
    ax.plot([0.1, 1.4], [0.1, 1.4], "--", color="#b03a2e", lw=1.2, label="Ideal y=x")
    ax.set_title(
        f"(A) 3-Head World Model Accuracy & Uncertainty\n"
        f"Lift Mass MAE={val_info['lift_mass_mae_kg']:.3f} kg (R²={val_info['lift_mass_r2']:.3f}) | "
        f"Fwd R²={val_info['fwd_r2']:.3f} | Risk AUC={val_info['risk_roc_auc']:.3f}",
        fontsize=9.5, fontweight="bold", color="#1e293b",
    )
    ax.set_xlabel("True Object Mass (kg)")
    ax.set_ylabel("Predicted Mass ± 1σ (kg)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.3)

    # (B) Learned Physical Observability (Heteroscedastic NLL automatically adapts sigma!)
    ax = axes[0, 1]
    x = np.arange(2)
    w = 0.34
    lift_sigs = [val_info["learned_sigma_m_lift"], val_info["learned_sigma_mu_lift"]]
    push_sigs = [val_info["learned_sigma_m_push"], val_info["learned_sigma_mu_push"]]
    b1 = ax.bar(x - w / 2, lift_sigs, w, label="After Micro-Lift (mass observable)", color="#1d6b63", edgecolor="#334155", lw=0.6)
    b2 = ax.bar(x + w / 2, push_sigs, w, label="After Horizontal Push (coupled)", color="#9c6b26", edgecolor="#334155", lw=0.6)
    for grp in (b1, b2):
        for b in grp:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Predicted Mass Uncertainty\n(Normalized σ_m)", "Predicted Friction Uncertainty\n(Normalized σ_μ)"])
    ax.set_ylim(0, max(lift_sigs + push_sigs) * 1.28)
    ax.set_ylabel("Mean Posterior Uncertainty σ")
    ax.set_title("(B) Emergent Physical Observability via Heteroscedastic NLL", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.2)

    # (C) Level-4 Risk-Filtered EIG Probe Selection Breakdown
    ax = axes[1, 0]
    p_names = ["Low-Base\nPush", "Mid-Height\nPush", "High-Contact\nPush (Risky)", "Compliant\nMicro-Lift"]
    p_keys = ["low_base_push", "mid_height_push", "high_contact_push", "compliant_micro_lift"]
    p_vals = [probe_choices[k] for k in p_keys]
    p_cols = ["#1f5a96", "#9c6b26", "#b03a2e", "#1d6b63"]
    bars = ax.bar(p_names, p_vals, color=p_cols, width=0.55, edgecolor="#334155", lw=0.6)
    for b, v in zip(bars, p_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(1.0, max(p_vals) * 0.02), f"{v}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, max(10, max(p_vals) * 1.18))
    ax.set_ylabel("Selection Count in Held-Out Tasks")
    ax.set_title("(C) Level-4 Risk-Filtered EIG Probe Selection\n(Automatically Avoids Risky High-Contact Pushes)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.grid(axis="y", alpha=0.25)

    # (D) Signature Pareto Frontier: Success Rate vs Irreversible Failure vs Avg Probes
    ax = axes[1, 1]
    m_styles = {
        "Blind Execution": ("#64748b", "s", 85, (6, -12)),
        "Fixed Conservative": ("#9c6b26", "^", 95, (6, 4)),
        "Level-3 Verify-Only": ("#1f5a96", "D", 90, (6, -12)),
        "Always-Probe (ASID)": ("#6b4c9a", "P", 115, (-85, -14)),
        "Ours (Risk-Aware)": ("#1d6b63", "*", 220, (8, -10)),
    }
    for m, rec in bench.items():
        col, mk, sz, off = m_styles[m]
        ax.scatter(rec["avg_probes"], rec["success_pct"], s=sz, c=col, marker=mk, edgecolors="#0f172a", linewidths=0.7, zorder=5)
        lbl = f"{m}\n(Succ {rec['success_pct']:.1f}%, Fail {rec['irrev_fail_pct']:.1f}%)"
        ax.annotate(lbl, (rec["avg_probes"], rec["success_pct"]), xytext=off, textcoords="offset points",
                    fontsize=7.6, fontweight="bold" if "Ours" in m else "normal", color=col)
    ax.set_xlim(-0.08, 1.18)
    ax.set_ylim(45, 105)
    ax.set_xlabel("Average Upfront Probe Steps per Object (Lower = Faster)")
    ax.set_ylabel("Task Success Rate (%) (Higher = Better)")
    ax.set_title("(D) Pareto Frontier: Success Rate vs. Probing Cost (N=300 Unseen Tasks)", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.grid(alpha=0.28)

    fig.suptitle("Phase 1 Gate-1 Validation: Appearance-Agnostic 3-Head World Model & Risk-Aware Gating", fontsize=12.5, fontweight="bold", color="#0f172a", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] Saved Gate-1 4-panel figure -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/phase1")
    parser.add_argument("--n_train", type=int, default=3200)
    parser.add_argument("--n_eval", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = collect_counterfactual_dataset(args.n_train, seed=args.seed, cache_path=out_dir / "phase1_dataset.npz")
    model, val_info = train_world_model(data, device=device, epochs=args.epochs, ckpt_path=out_dir / "world_model_best.pt")
    bench, probe_choices, probe_fails = evaluate_pareto_benchmark(model, device=device, n_tasks=args.n_eval, seed=args.seed + 100)
    plot_gate1_summary(val_info, bench, probe_choices, out_dir / "phase1_gate1_summary.png")

    ours = bench["Ours (Risk-Aware)"]
    always = bench["Always-Probe (ASID)"]
    blind = bench["Blind Execution"]
    l3 = bench["Level-3 Verify-Only"]

    gate1_pass = (
        (val_info["risk_roc_auc"] >= 0.88)
        and (val_info["lift_mass_r2"] >= 0.93)
        and (ours["success_pct"] >= 90.0)
        and (ours["irrev_fail_pct"] < l3["irrev_fail_pct"] - 5.0)
        and (ours["avg_probes"] <= 0.70)
    )

    report = {
        "gate1_pass": gate1_pass,
        "elapsed_sec": round(time.time() - t_all, 2),
        "device": str(device),
        "world_model_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in val_info.items() if not isinstance(v, np.ndarray)},
        "pareto_benchmark": bench,
        "ours_probe_choices": probe_choices,
        "ours_probe_failures": probe_fails,
        "key_gains": {
            "success_gain_vs_blind_pct": round(ours["success_pct"] - blind["success_pct"], 2),
            "irrev_fail_reduction_vs_l3_pct": round(l3["irrev_fail_pct"] - ours["irrev_fail_pct"], 2),
            "probe_cost_saved_vs_always_probe_pct": round((1.0 - ours["avg_probes"] / max(always["avg_probes"], 1e-6)) * 100.0, 1),
        },
    }
    with open(out_dir / "phase1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"GATE 1 VERDICT: {'PASS (Pareto Frontier Dominated! Ready for Phase 2!)' if gate1_pass else 'NEEDS TUNING'}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("=" * 72)


if __name__ == "__main__":
    main()
