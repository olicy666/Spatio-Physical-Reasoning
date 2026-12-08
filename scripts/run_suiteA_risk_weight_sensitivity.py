"""Codex #5 Suite A Fragility-Weight Sensitivity Experiment (w_crush = 0.0 vs 0.40).

Strictly selects VoI threshold on seen calibration scenes (n=120) for w_crush=0.0 (zero fragility
pessimism: 0.85*pf0 + 0.15*pfm) and evaluates on 5 FRESH held-out OOD seeds (5 x 100 = 500 rigid
cluttered scenes, seed_offset=50 -> zero overlap with primary Suite A scenes!).
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import scripts.run_openworld_clutter_closed_loop as cl
from src.openworld.clutter_franka_env import OpenWorldCatalog, OpenWorldSceneSpec, observe_openworld_scene, sample_openworld_scene


def _patch_w_crush(w_crush: float) -> None:
    """Monkey-patch PolicyAgent._score_from_h to use configurable fragility-hypothesis weight w_crush."""
    w_nom = 0.85 - w_crush
    w_mass = 0.15

    @torch.no_grad()
    def _score_from_h_cfg(self, h, phi_bel, sig_bel, efforts, use_prior_cal=False):
        assert self.model is not None
        K = h.shape[0]
        a_c = self.platt_a_prior if use_prior_cal else self.platt_a
        b_c = self.platt_b_prior if use_prior_cal else self.platt_b

        def _eval_one(b_vec, s_vec):
            bel_b = torch.from_numpy(np.repeat(b_vec[None], K, axis=0).astype(np.float32)).to(self.device)
            sig_b = torch.from_numpy(np.repeat(s_vec[None], K, axis=0).astype(np.float32)).to(self.device)
            logits = self.model.risk_head(torch.cat([h, bel_b, sig_b], dim=-1))[:, 0]
            tau_p = self.model.forward_head(torch.cat([h, bel_b], dim=-1))
            return torch.sigmoid(logits * a_c + b_c).cpu().numpy(), tau_p[:, 15].cpu().numpy()

        pf0, pg0 = _eval_one(phi_bel, sig_bel)
        bel_m = phi_bel.copy()
        bel_m[0] = float(np.clip(phi_bel[0] + 0.84 * sig_bel[0], 0.0, 1.0))
        pfm, pgm = _eval_one(bel_m, sig_bel * 0.5)
        if w_crush > 0.0:
            bel_c = phi_bel.copy()
            bel_c[3] = float(np.clip(phi_bel[3] - 1.645 * sig_bel[3], 0.0, 1.0))
            pfc, _ = _eval_one(bel_c, sig_bel * 0.5)
            pf_eff = w_nom * pf0 + w_crush * pfc + w_mass * pfm
        else:
            pf_eff = w_nom * pf0 + w_mass * pfm
        pg_eff = 0.70 * pg0 + 0.30 * pgm
        p_comp = cl._sigmoid_np(10.0 * (pg_eff - cl.PROG_THRESH))
        exp_util = p_comp * (1.0 - pf_eff) - cl.FAIL_COST * pf_eff - 0.05 * efforts
        return exp_util.astype(np.float32), pf_eff.astype(np.float32), pg_eff.astype(np.float32)

    cl.PolicyAgent._score_from_h = _score_from_h_cfg


def _init_w(work_dir_str: str, w_crush: float) -> None:
    _patch_w_crush(w_crush)
    cl._init_worker(work_dir_str, 0.50, 0.50)


def _run_scene(task: Tuple[int, int, OpenWorldSceneSpec, List[str], float]) -> List[Dict[str, Any]]:
    s, i, sc, pols, vth = task
    base_seed = 700000 + s * 5000 + i
    obs = observe_openworld_scene(sc, cl._W_CATALOG, rng=np.random.default_rng(base_seed + 11), panda_dir=cl._W_PANDA_DIR)
    return [
        cl._run_episode(
            cl._W_POLICIES[p], sc, cl._W_CATALOG, cl._W_PANDA_DIR, base_seed, vth, shared_obs=obs,
            scene_meta={"seed_idx": s, "scene_id": f"SA_sens_s{s}_e{i}"},
        )
        for p in pols
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=os.environ.get("SPR_WORK_DIR", "."))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    work_dir = Path(args.work_dir)
    catalog = OpenWorldCatalog(work_dir / "assets" / "openworld_compiled")
    ood_rigid = catalog.pools["ood_ycb"] + catalog.pools["ood_mesh"] + catalog.pools["ood_proc_rigid"]
    pols = ["no_probe_open_loop", "prior_only_bicontact_10x", "always_probe", "bicontact_10x_ours"]

    # Shared fresh seen calibration scenes (n=120) and 5 fresh OOD seeds (5 x 100 = 500)
    rng_cal = np.random.default_rng(1707)
    seen_cal = [sample_openworld_scene(catalog, "seen", rng_cal, n_clutter_range=(2, 6), force_art_prob=0.0) for _ in range(120)]
    ood_scenes = []
    for s in range(5):
        rng_s = np.random.default_rng(51000 + s * 97)
        for i in range(100):
            rec = ood_rigid[int(rng_s.integers(0, len(ood_rigid)))]
            sc = sample_openworld_scene(catalog, "ood_mesh_proc", rng_s, n_clutter_range=(2, 6), force_target_id=rec["asset_id"])
            ood_scenes.append((s, i, sc))

    out: Dict[str, Any] = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_seen_cal": 120, "n_ood_fresh": 500, "regimes": {}}
    for w_crush in (0.0, 0.40):
        tag = f"w_crush_{w_crush:.2f}"
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_w, initargs=(str(work_dir), w_crush)) as ex:
            cal_r = list(ex.map(cl._worker_calib_scene, [(sc, 81000 + i, False) for i, sc in enumerate(seen_cal)]))
            vns = np.array([r["voi_net"] for r in cal_r])
            up = np.array([r["u_prior"] for r in cal_r])
            ua = np.array([r["u_probe"] for r in cal_r])
            cands_t = sorted(set(np.quantile(vns, np.linspace(0.05, 0.95, 19)).tolist() + [-0.5, 0.0, 0.05, 0.10]))
            best_t, best_u, best_pr = 0.0, -1e9, 0.5
            for th in cands_t:
                mask = vns >= th
                u_s = float(np.where(mask, ua, up).mean())
                if u_s > best_u + 1e-6:
                    best_u, best_t, best_pr = u_s, float(th), float(mask.mean())

            rows = [r for ch in ex.map(_run_scene, [(s, i, sc, pols, best_t) for s, i, sc in ood_scenes]) for r in ch]

        res_p = {}
        for p in pols:
            sds = []
            for s in range(5):
                sub = [r for r in rows if r["seed_idx"] == s and r["policy"] == p]
                sds.append({
                    "success": float(np.mean([r["success"] for r in sub])),
                    "fail_any": float(np.mean([r["fail_any"] for r in sub])),
                    "fail_probe": float(np.mean([r["fail_probe"] for r in sub])),
                    "fail_neighbor": float(np.mean([r["fail_modes"][0] for r in sub])),
                    "fail_tip_drop": float(np.mean([r["fail_modes"][1] for r in sub])),
                    "fail_crush": float(np.mean([r["fail_modes"][2] for r in sub])),
                    "fail_stall": float(np.mean([r["fail_modes"][3] for r in sub])),
                    "probe_rate": float(np.mean([r["probed"] for r in sub])),
                    "mean_effort": float(np.mean([r["chosen_effort"] for r in sub])),
                    "utility": float(np.mean([r["utility"] for r in sub])),
                })
            res_p[p] = {k: {"mean": round(float(np.mean([d[k] for d in sds])), 4), "std": round(float(np.std([d[k] for d in sds])), 4)} for k in sds[0]}

        out["regimes"][tag] = {
            "seen_cal": {
                "seen_u_prior": round(float(up.mean()), 4),
                "seen_u_always": round(float(ua.mean()), 4),
                "seen_u_voi": round(best_u, 4),
                "frozen_thresh": round(best_t, 5),
                "seen_probe_rate": round(best_pr, 4),
            },
            "ood_fresh_500": res_p,
        }
        print(f"=== {tag} (seen_u_prior={up.mean():+.3f}, always={ua.mean():+.3f}, voi={best_u:+.3f}, th={best_t:.3f}) ===", flush=True)
        for p in pols:
            m = res_p[p]
            print(f"  {p:26s} | succ={m['success']['mean']:.3f}±{m['success']['std']:.3f} | fail={m['fail_any']['mean']:.3f} | nbr={m['fail_neighbor']['mean']:.3f} tip={m['fail_tip_drop']['mean']:.3f} cr={m['fail_crush']['mean']:.3f} st={m['fail_stall']['mean']:.3f} | eff={m['mean_effort']['mean']:.3f} prb={m['probe_rate']['mean']:.3f} | util={m['utility']['mean']:+.3f}", flush=True)

    out["wall_sec"] = round(time.time() - t0, 1)
    p_out = work_dir / "results" / "openworld_suiteA_sensitivity.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED {p_out} ({out['wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
