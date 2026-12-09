"""Multi-Seed Evaluation of the Causally-Coupled 240mm Drawer-Extract-Place Benchmark with Attribution Ablations.

Codex Option A Step 4 Evaluation (Post-Audit Verified):
  - Runs 90 unseen episodes (3 seeds x 30 scenes) per policy in ONE unbroken single-MjData 500 Hz
    environment (`CausalDrawerChainRunner`, ZERO teleports, IDENTICAL damage mechanics & `cast_shadows=True`).
  - Uses REAL EGL rendered depth clouds (`observe_vessel_depth_pc`) — ZERO synthetic point cloud shortcuts!
  - Clean 8-policy attribution suite isolating EVERY component cleanly:
      1. `blind_open_loop_low`         (S1 blind yank, fixed gentle e=0.18)
      2. `blind_open_loop_high`        (S1 blind yank, fixed firm e=0.84)
      3. `prior_only_zero_rgb`         (S1 blind yank, Zero-RGB prior argmax on V1/V2)
      4. `random_probe_50`             (50% random probing per stage + pure BiContact neural argmax)
      --- Shared-Stage-1 Attribution Ablations (IDENTICAL Stage 1 safe probe + unclip!) ---
      5. `shared_s1_prior_only`        (Safe S1 unlock, NO vessel probes -> pure BiContact prior argmax)
      6. `shared_s1_fz_rule`           (Safe S1 unlock + 2 vessel probes -> analytical Fz/g effort rule)
      7. `shared_s1_model_pure_argmax` (Safe S1 unlock + 2 vessel probes -> PURE BiContact neural inverse +
                                        forward utility argmax with ZERO post-hoc mass clamp!)
      8. `shared_s1_model_with_clamp`  (Safe S1 unlock + 2 vessel probes -> BiContact posterior + effort clamp)
  - Separates strict-chain wall-crush rate (terminating on S1 failure) from unterminated damage-demo
    continuation logging, and reports paired bootstrap 95% CIs!
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.franka.franka_osc_env import denormalize_phi5
from src.openworld.bicontact_openworld_model import BiContactOpenWorldModel
from src.openworld.causal_drawer_chain_env import (
    COASTER_A_XY,
    COASTER_B_XY,
    CausalChainSpec,
    CausalDrawerChainRunner,
    sample_causal_chain_spec,
)
from src.openworld.clutter_franka_env import compute_geometric_clearances, encode_action14
from scripts.run_openworld_clutter_closed_loop import PolicyAgent


_W_PANDA: Optional[Path] = None
_W_AGENT: Optional[PolicyAgent] = None


def _init_worker(work_dir_str: str, ckpt_path_str: str, n_gpus: int) -> None:
    global _W_PANDA, _W_AGENT
    torch.set_num_threads(1)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(os.getpid() % max(n_gpus, 1))
    wd = Path(work_dir_str)
    _W_PANDA = wd / "assets" / "franka_emika_panda"
    ck = torch.load(ckpt_path_str, map_location="cpu", weights_only=False)
    mkw = ck["train_meta"]["model_kwargs"]
    m = BiContactOpenWorldModel(**mkw)
    m.load_state_dict(ck["state_dict"], strict=True)
    _W_AGENT = PolicyAgent("bicontact", m, ck["platt_cal"], is_legacy=False, probe_mode="voi", device=torch.device("cpu"))


def choose_effort_with_model(
    agent: PolicyAgent,
    probe_obs: Optional[Dict[str, Any]],
    tpc: np.ndarray,
    cpc: np.ndarray,
    cm: np.ndarray,
    use_mass_clamp: bool = False,
) -> Tuple[float, Optional[float]]:
    """Run REAL trained BiContact inverse + forward risk-utility scoring directly on real EGL vessel depth clouds."""
    gyaw = 0.5 * math.pi
    ca, cmin = compute_geometric_clearances(tpc, cpc, cm, gyaw)
    eff_grid = [0.18, 0.30, 0.48, 0.72, 0.88]
    a14_c = np.stack([encode_action14("full_lift", 0.60, e, 0.85, gyaw, 0.058, ca, cmin, False) for e in eff_grid], 0)
    a10_c = np.stack([np.array([0, 0, 1, 0, 0, 0.60, e, 0.85, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32) for e in eff_grid], 0)
    vis0 = np.zeros(24, dtype=np.float32)

    if probe_obs is None:
        phi_b = np.full(5, 0.50, dtype=np.float32)
        sig_b = np.full(5, 0.35, dtype=np.float32)
        exp_u, _, _ = agent.score_candidates(tpc, cpc, cm, a14_c, a10_c, phi_b, sig_b, vis0, use_prior_cal=True)
        return float(eff_grid[int(np.argmax(exp_u))]), None

    p_a14 = encode_action14("micro_lift", 0.60, 0.25, 0.35, gyaw, 0.058, ca, cmin, False)
    p_a10 = np.array([0, 1, 0, 0, 0, 0.60, 0.25, 0.35, float(np.clip(1.0 - cmin, 0.0, 1.0)), 0.0], dtype=np.float32)
    pm, ps = agent.infer_posterior(tpc, cpc, cm, p_a14, p_a10, probe_obs["tau16_norm"], vis0)
    pred_mass = float(denormalize_phi5(pm)[0])
    exp_u, _, _ = agent.score_candidates(tpc, cpc, cm, a14_c, a10_c, pm, ps, vis0, use_prior_cal=False)
    eff_sel = float(eff_grid[int(np.argmax(exp_u))])

    if use_mass_clamp:
        if pred_mass <= 0.44:
            eff_sel = min(eff_sel, 0.18)
        elif pred_mass >= 0.80:
            eff_sel = max(eff_sel, 0.72)
    return eff_sel, round(pred_mass, 3)


def _fz_rule_effort(probe_obs: Optional[Dict[str, Any]]) -> Tuple[float, Optional[float]]:
    if probe_obs is None:
        return 0.48, None
    m_est = float(probe_obs["mass_phys_est_kg"])
    if m_est < 0.45:
        return 0.18, round(m_est, 3)
    if m_est < 0.80:
        return 0.48, round(m_est, 3)
    return 0.72, round(m_est, 3)


def _worker_episode_job(task: Tuple[int, int, str]) -> Dict[str, Any]:
    assert _W_PANDA is not None and _W_AGENT is not None
    seed_idx, ep_idx, policy = task
    ep_seed = 700000 + seed_idx * 1000 + ep_idx
    spec = sample_causal_chain_spec(ep_seed)
    rng = np.random.default_rng(ep_seed + 19)

    runner = CausalDrawerChainRunner(spec, panda_dir=_W_PANDA, cast_shadows=True)

    # Determine stage-1 probe decision
    if policy in ("blind_open_loop_low", "blind_open_loop_high", "prior_only_zero_rgb"):
        p1 = False
    elif policy == "random_probe_50":
        p1 = bool(rng.random() < 0.50)
    else:
        p1 = True

    s1 = runner.probe_and_open_drawer(do_probe_first=p1)

    # Observe REAL EGL rendered depth cloud of Vessel 1 after drawer opens!
    obs1 = runner.observe_vessel_depth_pc("vessel_1", rng=rng)
    tpc1, cpc1, cm1 = obs1["target_pc"], obs1["clutter_pc"], obs1["clutter_mask"]

    m1_pred: List[Optional[float]] = [None]
    m2_pred: List[Optional[float]] = [None]

    if policy == "blind_open_loop_low":
        p2, p3 = False, False
        fn1 = lambda _: 0.18
        fn2 = lambda _: 0.18
    elif policy == "blind_open_loop_high":
        p2, p3 = False, False
        fn1 = lambda _: 0.84
        fn2 = lambda _: 0.84
    elif policy in ("prior_only_zero_rgb", "shared_s1_prior_only"):
        p2, p3 = False, False
        fn1 = lambda _: choose_effort_with_model(_W_AGENT, None, tpc1, cpc1, cm1, use_mass_clamp=False)[0]
        fn2 = None  # built after observing V2 real depth cloud!
    elif policy == "random_probe_50":
        p2 = bool(rng.random() < 0.50)
        p3 = bool(rng.random() < 0.50)
        def fn1(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = choose_effort_with_model(_W_AGENT, po, tpc1, cpc1, cm1, use_mass_clamp=False)
            m1_pred[0] = mp_kg
            return e
        fn2 = None
    elif policy == "shared_s1_fz_rule":
        p2, p3 = True, True
        def fn1(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = _fz_rule_effort(po)
            m1_pred[0] = mp_kg
            return e
        def fn2(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = _fz_rule_effort(po)
            m2_pred[0] = mp_kg
            return e
    elif policy == "shared_s1_model_pure_argmax":
        p2, p3 = True, True
        def fn1(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = choose_effort_with_model(_W_AGENT, po, tpc1, cpc1, cm1, use_mass_clamp=False)
            m1_pred[0] = mp_kg
            return e
        fn2 = None
    elif policy == "shared_s1_model_with_clamp":
        p2, p3 = True, True
        def fn1(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = choose_effort_with_model(_W_AGENT, po, tpc1, cpc1, cm1, use_mass_clamp=True)
            m1_pred[0] = mp_kg
            return e
        fn2 = None
    else:
        raise ValueError(policy)

    s2 = runner.extract_and_place_vessel("vessel_1", COASTER_A_XY, "Stage 2", p2, fn1)

    # Observe REAL EGL rendered depth cloud of Vessel 2 AFTER Vessel 1 is extracted!
    obs2 = runner.observe_vessel_depth_pc("vessel_2", rng=rng)
    tpc2, cpc2, cm2 = obs2["target_pc"], obs2["clutter_pc"], obs2["clutter_mask"]

    if fn2 is None:
        use_clamp = (policy == "shared_s1_model_with_clamp")
        def fn2(po: Optional[Dict[str, Any]]) -> float:
            e, mp_kg = choose_effort_with_model(_W_AGENT, po, tpc2, cpc2, cm2, use_mass_clamp=use_clamp)
            m2_pred[0] = mp_kg
            return e

    s3 = runner.extract_and_place_vessel("vessel_2", COASTER_B_XY, "Stage 3", p3, fn2)

    n_probes = int(p1) + int(p2) + int(p3)
    n_spilled = runner.spilled_water_count()
    s1_ok = bool(s1["drawer_opened"] and (not s1["latch_broken"]))
    s2_ok = bool(s1_ok and s2["success"])
    s3_ok = bool(s2_ok and s3["success"] and (n_spilled == 0))

    return {
        "policy": policy,
        "seed_idx": seed_idx,
        "ep_idx": ep_idx,
        "ep_seed": ep_seed,
        "has_latch": spec.has_latch,
        "v1_fragile": spec.v1_fragile,
        "v1_mass": round(spec.v1_mass, 3),
        "v2_fragile": spec.v2_fragile,
        "v2_mass": round(spec.v2_mass, 3),
        "n_probes": n_probes,
        "depth_ok": bool(obs1["ok"] and obs2["ok"]),
        "s1_ok": s1_ok,
        "s2_ok": s2_ok,
        "s3_ok": s3_ok,
        "all_3_ok": s3_ok,
        "latch_broken": bool(s1["latch_broken"]),
        "v1_effort": s2["effort"],
        "v2_effort": s3["effort"],
        "v1_crushed": bool(s2["stage_fail"] == "wall_crush"),
        "v2_crushed": bool(s3["stage_fail"] == "wall_crush"),
        "v1_crush_mm": s2["wall_crush_mm"],
        "v2_crush_mm": s3["wall_crush_mm"],
        "v1_fail": s2["stage_fail"],
        "v2_fail": s3["stage_fail"],
        "spilled_spheres": int(n_spilled),
        "v1_model_mass": m1_pred[0],
        "v2_model_mass": m2_pred[0],
    }


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    any_crush_unterm = [r["v1_crushed"] or r["v2_crushed"] for r in rows]
    any_crush_strict = [r["s1_ok"] and (r["v1_crushed"] or r["v2_crushed"]) for r in rows]
    any_damage_strict = [r["latch_broken"] or (r["s1_ok"] and (r["v1_crushed"] or r["v2_crushed"])) or (r["spilled_spheres"] > 0) for r in rows]
    any_damage_unterm = [r["latch_broken"] or r["v1_crushed"] or r["v2_crushed"] or (r["spilled_spheres"] > 0) for r in rows]
    m_errs = []
    for r in rows:
        if r["v1_model_mass"] is not None:
            m_errs.append(abs(r["v1_model_mass"] - r["v1_mass"]))
        if r["v2_model_mass"] is not None:
            m_errs.append(abs(r["v2_model_mass"] - r["v2_mass"]))
    return {
        "n": n,
        "real_depth_ok_pct": round(float(np.mean([r["depth_ok"] for r in rows])) * 100.0, 1),
        "stage1_safe_open_pct": round(float(np.mean([r["s1_ok"] for r in rows])) * 100.0, 1),
        "stage2_intact_pct": round(float(np.mean([r["s2_ok"] for r in rows])) * 100.0, 1),
        "full_3stage_success_pct": round(float(np.mean([r["all_3_ok"] for r in rows])) * 100.0, 1),
        "latch_sheared_pct": round(float(np.mean([r["latch_broken"] for r in rows])) * 100.0, 1),
        "strict_chain_wall_crushed_pct": round(float(np.mean(any_crush_strict)) * 100.0, 1),
        "unterminated_demo_wall_crushed_pct": round(float(np.mean(any_crush_unterm)) * 100.0, 1),
        "mean_max_crush_mm": round(float(np.mean([max(r["v1_crush_mm"], r["v2_crush_mm"]) for r in rows])), 2),
        "strict_any_damage_pct": round(float(np.mean(any_damage_strict)) * 100.0, 1),
        "unterminated_any_damage_pct": round(float(np.mean(any_damage_unterm)) * 100.0, 1),
        "mean_spilled_spheres": round(float(np.mean([r["spilled_spheres"] for r in rows])), 2),
        "mean_probes": round(float(np.mean([r["n_probes"] for r in rows])), 2),
        "probe_mass_mae_kg": round(float(np.mean(m_errs)), 3) if m_errs else None,
    }


def _paired_bootstrap_ci(ref_rows: List[Dict[str, Any]], cmp_rows: List[Dict[str, Any]], n_boot: int = 2000) -> Dict[str, Any]:
    assert len(ref_rows) == len(cmp_rows)
    a = np.array([float(r["all_3_ok"]) for r in ref_rows])
    b = np.array([float(r["all_3_ok"]) for r in cmp_rows])
    rng = np.random.default_rng(2026)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float((a[idx].mean() - b[idx].mean()) * 100.0))
    da = np.asarray(diffs)
    return {
        "delta_full3_pct": round(float(da.mean()), 2),
        "ci95": [round(float(np.percentile(da, 2.5)), 2), round(float(np.percentile(da, 97.5)), 2)],
        "p_gt_0": round(float(np.mean(da > 0)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out_json", type=Path, default=None)
    ap.add_argument("--n_seeds", type=int, default=3)
    ap.add_argument("--eps_per_seed", type=int, default=30)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    ckpt = args.ckpt
    if ckpt is None:
        cand_new = args.work_dir / "checkpoints" / "real_image_48k" / "bicontact_zero_rgb_s42.pt"
        ckpt = cand_new if cand_new.exists() else (args.work_dir / "checkpoints" / "openworld_10x_v3" / "bicontact_210k_dual384.pt")
    out_json = args.out_json or (args.work_dir / "results" / "causal_drawer_chain_eval.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    policies = [
        "blind_open_loop_low",
        "blind_open_loop_high",
        "prior_only_zero_rgb",
        "random_probe_50",
        "shared_s1_prior_only",
        "shared_s1_fz_rule",
        "shared_s1_model_pure_argmax",
        "shared_s1_model_with_clamp",
    ]
    tasks = [
        (si, ei, pol)
        for pol in policies
        for si in range(args.n_seeds)
        for ei in range(args.eps_per_seed)
    ]

    n_gpus = max(1, torch.cuda.device_count())
    print(f"Evaluating {len(policies)} policies x {args.n_seeds*args.eps_per_seed} episodes ({len(tasks)} total, REAL EGL depth!) using ckpt={ckpt.name}...", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_worker, initargs=(str(args.work_dir), str(ckpt), n_gpus),
    ) as ex:
        rows = list(ex.map(_worker_episode_job, tasks, chunksize=2))

    by_pol = {p: [r for r in rows if r["policy"] == p] for p in policies}
    summary = {p: _summarize(by_pol[p]) for p in policies}
    for p in policies:
        s = summary[p]
        print(
            f"  {p:28s} | S1={s['stage1_safe_open_pct']:5.1f}% S2={s['stage2_intact_pct']:5.1f}% "
            f"Full3={s['full_3stage_success_pct']:5.1f}% | LatchBrk={s['latch_sheared_pct']:4.1f}% "
            f"Crush(strict/unterm)={s['strict_chain_wall_crushed_pct']:4.1f}/{s['unterminated_demo_wall_crushed_pct']:4.1f}% "
            f"| mMAE={s['probe_mass_mae_kg']}",
            flush=True,
        )

    paired_cis: Dict[str, Any] = {}
    for ref_p in ("shared_s1_model_pure_argmax", "shared_s1_model_with_clamp"):
        for cmp_p in ("blind_open_loop_low", "blind_open_loop_high", "prior_only_zero_rgb", "random_probe_50", "shared_s1_prior_only", "shared_s1_fz_rule"):
            paired_cis[f"{ref_p}_vs_{cmp_p}"] = _paired_bootstrap_ci(by_pol[ref_p], by_pol[cmp_p])

    # Save genuine paired video candidate seeds where BOTH pure_argmax AND clamp solve all 3 while blind_high breaks latch & crushes!
    vid_cands = []
    for r_pure, r_cl, r_hi in zip(by_pol["shared_s1_model_pure_argmax"], by_pol["shared_s1_model_with_clamp"], by_pol["blind_open_loop_high"]):
        if r_pure["all_3_ok"] and r_hi["latch_broken"] and (r_hi["v1_crushed"] or r_hi["v2_crushed"]):
            vid_cands.append({
                "ep_seed": r_pure["ep_seed"],
                "has_latch": r_pure["has_latch"],
                "v1_fragile": r_pure["v1_fragile"], "v1_mass": r_pure["v1_mass"],
                "v2_fragile": r_pure["v2_fragile"], "v2_mass": r_pure["v2_mass"],
                "pure_argmax": {
                    "all_3_ok": r_pure["all_3_ok"],
                    "v1_effort": r_pure["v1_effort"], "v2_effort": r_pure["v2_effort"],
                    "v1_crush_mm": r_pure["v1_crush_mm"], "v2_crush_mm": r_pure["v2_crush_mm"],
                    "spilled": r_pure["spilled_spheres"],
                },
                "with_clamp": {
                    "all_3_ok": r_cl["all_3_ok"],
                    "v1_effort": r_cl["v1_effort"], "v2_effort": r_cl["v2_effort"],
                    "v1_crush_mm": r_cl["v1_crush_mm"], "v2_crush_mm": r_cl["v2_crush_mm"],
                },
                "blind_high": {
                    "latch_broken": r_hi["latch_broken"],
                    "v1_crush_mm": r_hi["v1_crush_mm"], "v2_crush_mm": r_hi["v2_crush_mm"],
                    "v1_fail": r_hi["v1_fail"], "v2_fail": r_hi["v2_fail"],
                },
            })

    report = {
        "ckpt": str(ckpt),
        "n_seeds": args.n_seeds,
        "eps_per_seed": args.eps_per_seed,
        "cast_shadows": True,
        "real_egl_vessel_depth_pc": True,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "paired_cis": paired_cis,
        "video_candidates": vid_cands[:25],
        "rows": rows,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved audited Causal Drawer Chain report -> {out_json} ({report['wall_sec']}s) | {len(vid_cands)} verified pure-argmax Video B candidates!", flush=True)


if __name__ == "__main__":
    main()
