"""Resumable Multi-Core Open-World Cluttered 7-DoF Franka Dataset Collector (258,400 Trajectories).

Collects strictly split-disjoint real 7-DoF Franka Emika Panda MuJoCo trajectories:
  1. train_seen       : 210,000 trajectories (21 x 10k shards; GSO/LIBERO seen + 34 procedural/articulated)
  2. val_seen         :   8,000 trajectories (seen validation)
  3. ood_ycb          :  16,000 trajectories (100% held-out real laser-scanned YCB objects + OOD clutter)
  4. ood_mesh_proc    :  16,000 trajectories (held-out GSO/LIBERO + 18 unseen complex procedural/articulated)
  5. ood_egl_clutter  :   2,400 trajectories (100% zero-fallback real MuJoCo EGL depth + geom segmentation)
  6. val_paired       :   2,000 trajectories (1,000 seen Real Probe->Execute pairs for leakage-free calibration!)
  7. ood_paired       :   4,000 trajectories (1,000 unseen YCB/GSO Real Probe->Execute pairs +
                                              500 Mass-Only Fixed-Texture Swap pairs +
                                              500 Compound Physics Fixed-Texture Swap pairs,
                                              with 100% shared initial 3D point clouds & paired sensor noise!)

Records exact attempts, rejection reasons, visibility/backfill flags, and manifest SHA256.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import copy
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.franka.franka_osc_env import DEFAULT_PANDA_DIR
from src.openworld.clutter_franka_env import (
    OpenWorldCatalog,
    observe_openworld_scene,
    sample_openworld_action,
    sample_openworld_scene,
    simulate_openworld_rollout,
)

_WORKER_CATALOG: OpenWorldCatalog | None = None
_WORKER_ASSET_TO_IDX: Dict[str, int] = {}
_WORKER_PANDA_DIR: Path = DEFAULT_PANDA_DIR


def _init_worker(compiled_dir: str, panda_dir: str, use_egl: bool) -> None:
    global _WORKER_CATALOG, _WORKER_ASSET_TO_IDX, _WORKER_PANDA_DIR
    if use_egl:
        os.environ["MUJOCO_GL"] = "egl"
    _WORKER_PANDA_DIR = Path(panda_dir)
    _WORKER_CATALOG = OpenWorldCatalog(Path(compiled_dir))
    _WORKER_ASSET_TO_IDX = {r["asset_id"]: i for i, r in enumerate(_WORKER_CATALOG.records)}


def _alloc_arrays(count: int) -> Dict[str, np.ndarray]:
    return {
        "target_pc": np.zeros((count, 512, 3), dtype=np.float16),
        "clutter_pc": np.zeros((count, 192, 3), dtype=np.float16),
        "clutter_mask": np.zeros((count, 192), dtype=np.uint8),
        "action14": np.zeros((count, 14), dtype=np.float32),
        "action10": np.zeros((count, 10), dtype=np.float32),
        "phi5_norm": np.zeros((count, 5), dtype=np.float32),
        "active_mask": np.zeros((count, 5), dtype=np.float32),
        "tau16_norm": np.zeros((count, 16), dtype=np.float32),
        "risk_5d": np.zeros((count, 5), dtype=np.float32),
        "vis_rgb24": np.zeros((count, 24), dtype=np.float32),
        "vis_rgb24_corr": np.zeros((count, 24), dtype=np.float32),
        "vis_ratio": np.zeros((count,), dtype=np.float32),
        "backfilled": np.zeros((count,), dtype=np.uint8),
        "n_egl_px": np.zeros((count,), dtype=np.int32),
        "n_clutter": np.zeros((count,), dtype=np.uint8),
        "action_idx": np.zeros((count,), dtype=np.uint8),
        "asset_idx": np.zeros((count,), dtype=np.int16),
        "pair_kind_id": np.zeros((count,), dtype=np.uint8),
    }


def _fill_row(arrs: Dict[str, np.ndarray], k: int, res: Dict[str, Any], pair_kind_id: int = 0) -> None:
    arrs["target_pc"][k] = res["target_pc"].astype(np.float16)
    arrs["clutter_pc"][k] = res["clutter_pc"].astype(np.float16)
    arrs["clutter_mask"][k] = (res["clutter_mask"] > 0.5).astype(np.uint8)
    arrs["action14"][k] = res["action14"]
    arrs["action10"][k] = res["action10"]
    arrs["phi5_norm"][k] = res["phi5_norm"]
    arrs["active_mask"][k] = res["active_mask"]
    arrs["tau16_norm"][k] = np.clip(res["tau16_norm"], -25.0, 25.0)
    arrs["risk_5d"][k] = res["risk_5d"]
    arrs["vis_rgb24"][k] = res["vis_rgb24"]
    arrs["vis_rgb24_corr"][k] = res["vis_rgb24_corr"]
    arrs["vis_ratio"][k] = float(res.get("vis_ratio", 1.0))
    arrs["backfilled"][k] = int(res.get("backfilled", 0))
    arrs["n_egl_px"][k] = int(res.get("n_egl_px", 0))
    arrs["n_clutter"][k] = int(res["n_clutter"])
    arrs["action_idx"][k] = int(res["action_idx"])
    arrs["asset_idx"][k] = _WORKER_ASSET_TO_IDX.get(res["asset_id"], -1)
    arrs["pair_kind_id"][k] = int(pair_kind_id)


def _collect_chunk(args: Tuple[str, int, int, bool, float]) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    split_mode, count, seed_base, use_egl, clutter_prob = args
    assert _WORKER_CATALOG is not None
    cat = _WORKER_CATALOG
    rng = np.random.default_rng(seed_base)
    arrs = _alloc_arrays(count)

    done = 0
    attempts = 0
    rej_egl = 0
    rej_exc = 0
    rej_nan = 0
    max_attempts = count * 8
    while done < count and attempts < max_attempts:
        attempts += 1
        clut_rng = (1, 6) if (rng.random() < clutter_prob) else (0, 0)
        scene = sample_openworld_scene(cat, split_mode, rng, n_clutter_range=clut_rng)
        mode, cz, eff, dist, pyaw = sample_openworld_action(scene, rng)
        try:
            res = simulate_openworld_rollout(
                scene, cat, mode, cz, eff, dist, push_yaw=pyaw,
                rng=rng, use_egl_depth=use_egl, panda_dir=_WORKER_PANDA_DIR,
            )
        except Exception:
            rej_exc += 1
            continue
        if not res.get("valid", False):
            rej_egl += 1
            continue
        if not (np.all(np.isfinite(res["tau16_norm"])) and np.all(np.isfinite(res["target_pc"]))):
            rej_nan += 1
            continue
        _fill_row(arrs, done, res, pair_kind_id=0)
        done += 1

    sliced = {k: v[:done] for k, v in arrs.items()}
    audit = {"attempts": attempts, "accepted": done, "rej_egl": rej_egl, "rej_exc": rej_exc, "rej_nan": rej_nan}
    return sliced, audit


def _collect_paired_chunk(args: Tuple[str, int, int]) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Collect paired episodes:
      - `val_probe_exec` / `ood_probe_exec`: real probe -> continuous post-probe task execution (pair_kind_id=1)
      - `ood_phys_swap`: 50% Mass-Only Swap (pair_kind_id=2) + 50% Compound Swap (pair_kind_id=3),
        sharing BIT-FOR-BIT IDENTICAL initial partial 3D point clouds (`cached_obs`), IDENTICAL native `vis_rgb24`,
        AND paired sensor noise (`fixed_sensor_noise`)!
    """
    pair_mode, n_pairs, seed_base = args
    assert _WORKER_CATALOG is not None
    cat = _WORKER_CATALOG
    rng = np.random.default_rng(seed_base)
    arrs = _alloc_arrays(n_pairs * 2)

    if pair_mode == "val_probe_exec":
        pool = [r for r in cat.pools["seen_rigid"] if r.get("graspable", False)]
        split_arg = "seen"
    else:
        pool = [r for r in (cat.pools["ood_ycb"] + cat.pools["ood_mesh"]) if r.get("graspable", False) and not r["is_articulated"]]
        split_arg = "ood_mixed"
    if not pool:
        pool = cat.pools["ood_ycb"] if split_arg != "seen" else cat.pools["seen_rigid"]

    done_pairs = 0
    attempts = 0
    rej_exc = 0
    rej_nan = 0
    while done_pairs < n_pairs and attempts < n_pairs * 8:
        attempts += 1
        rec = pool[int(rng.integers(0, len(pool)))]
        clut_rng = (1, 5) if (rng.random() < 0.72) else (0, 0)

        if pair_mode in ("val_probe_exec", "ood_probe_exec"):
            pk_id = 1
            scene = sample_openworld_scene(cat, split_arg, rng, n_clutter_range=clut_rng, force_target_id=rec["asset_id"])
            act_a = ("micro_lift", 0.60, 0.25, 0.35, 0.0)
            if rng.random() < 0.65:
                act_b = ("full_lift", 0.60, float(rng.uniform(0.15, 0.98)), 0.85, 0.0)
            else:
                act_b = ("push", float(rng.uniform(0.25, 0.80)), float(rng.uniform(0.25, 0.95)), float(rng.uniform(0.40, 0.95)), float(rng.uniform(-0.45, 0.45)))
            try:
                obs = observe_openworld_scene(scene, cat, rng=rng, panda_dir=_WORKER_PANDA_DIR)
                res_a = simulate_openworld_rollout(scene, cat, *act_a[:4], push_yaw=act_a[4], rng=rng, panda_dir=_WORKER_PANDA_DIR, cached_obs=obs)
                # Execute action B continuously from post-probe physical state!
                res_b = simulate_openworld_rollout(scene, cat, *act_b[:4], push_yaw=act_b[4], rng=rng, panda_dir=_WORKER_PANDA_DIR, cached_obs=obs, init_state=res_a["post_state"])
            except Exception:
                rej_exc += 1
                continue
        else:
            # First half = Mass-Only Swap (pk_id=2); Second half = Compound Physics Swap (pk_id=3)
            mass_only = (done_pairs < (n_pairs // 2))
            pk_id = 2 if mass_only else 3
            base_fric = float(rng.uniform(0.32, 0.58))
            base_crush = float(rng.uniform(18.0, 25.0))
            base_comz = float(rng.uniform(-0.14, 0.22))
            if mass_only:
                phi_a = {"mass": float(rng.uniform(0.16, 0.30)), "friction": base_fric, "crush_limit": base_crush, "com_z_rel": base_comz}
                phi_b = {"mass": float(rng.uniform(0.95, 1.35)), "friction": base_fric, "crush_limit": base_crush, "com_z_rel": base_comz}
            else:
                phi_a = {"mass": float(rng.uniform(0.16, 0.30)), "friction": float(rng.uniform(0.22, 0.35)), "crush_limit": float(rng.uniform(7.8, 10.6)), "com_z_rel": base_comz}
                phi_b = {"mass": float(rng.uniform(0.95, 1.35)), "friction": float(rng.uniform(0.54, 0.74)), "crush_limit": float(rng.uniform(19.5, 26.5)), "com_z_rel": base_comz}

            scene_a = sample_openworld_scene(cat, "ood_mixed", rng, n_clutter_range=clut_rng, force_target_id=rec["asset_id"], override_phi=phi_a)
            scene_b = copy.deepcopy(scene_a)
            scene_b.mass = phi_b["mass"]
            scene_b.friction = phi_b["friction"]
            scene_b.crush_limit = phi_b["crush_limit"]
            scene_b.com_z_rel = phi_b["com_z_rel"]

            # Strictly identical initial partial 3D point clouds & paired sensor noise!
            act_s = ("micro_lift", 0.60, 0.25, 0.35, 0.0) if (mass_only or rng.random() < 0.55) else ("full_lift", 0.60, float(rng.uniform(0.45, 0.92)), 0.85, 0.0)
            shared_noise = rng.normal(0.0, 1.0, size=(16,)).astype(np.float64)
            try:
                obs = observe_openworld_scene(scene_a, cat, rng=rng, panda_dir=_WORKER_PANDA_DIR)
                res_a = simulate_openworld_rollout(scene_a, cat, *act_s[:4], push_yaw=act_s[4], rng=rng, panda_dir=_WORKER_PANDA_DIR, cached_obs=obs, fixed_sensor_noise=shared_noise)
                res_b = simulate_openworld_rollout(scene_b, cat, *act_s[:4], push_yaw=act_s[4], rng=rng, panda_dir=_WORKER_PANDA_DIR, cached_obs=obs, fixed_sensor_noise=shared_noise)
            except Exception:
                rej_exc += 1
                continue

        if not (res_a.get("valid", False) and res_b.get("valid", False)):
            continue
        if not (np.all(np.isfinite(res_a["tau16_norm"])) and np.all(np.isfinite(res_b["tau16_norm"]))):
            rej_nan += 1
            continue

        _fill_row(arrs, 2 * done_pairs, res_a, pair_kind_id=pk_id)
        _fill_row(arrs, 2 * done_pairs + 1, res_b, pair_kind_id=pk_id)
        done_pairs += 1

    m_done = done_pairs * 2
    sliced = {k: v[:m_done] for k, v in arrs.items()}
    audit = {"attempts": attempts, "accepted_pairs": done_pairs, "rej_exc": rej_exc, "rej_nan": rej_nan}
    return sliced, audit


def _merge_and_save(
    results: List[Tuple[Dict[str, np.ndarray], Dict[str, int]]],
    out_path: Path,
) -> Dict[str, Any]:
    chunks = [r[0] for r in results if len(r[0]["risk_5d"]) > 0]
    audits = [r[1] for r in results]
    merged = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0].keys()}
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, **merged)
    tmp.replace(out_path)
    r5 = merged["risk_5d"]
    agg_audit = {k: int(sum(a.get(k, 0) for a in audits)) for k in audits[0].keys()}
    return {
        "path": str(out_path.name),
        "n": int(len(r5)),
        "risk_any": round(float(r5[:, 0].mean()), 4),
        "fail_neighbor": round(float(r5[:, 1].mean()), 4),
        "fail_tip_drop": round(float(r5[:, 2].mean()), 4),
        "fail_crush": round(float(r5[:, 3].mean()), 4),
        "fail_stall": round(float(r5[:, 4].mean()), 4),
        "clutter_frac": round(float((merged["n_clutter"] > 0).mean()), 4),
        "mean_clutter": round(float(merged["n_clutter"].mean()), 2),
        "mean_vis_ratio": round(float(merged["vis_ratio"].mean()), 4),
        "backfill_frac": round(float((merged["backfilled"] > 0).mean()), 4),
        "audit": agg_audit,
    }


def collect_split(
    out_dir: Path,
    split_name: str,
    split_mode: str,
    total_n: int,
    shard_size: int,
    clutter_prob: float,
    compiled_dir: Path,
    panda_dir: Path,
    n_workers: int,
    seed_offset: int,
    use_egl: bool = False,
) -> List[Dict[str, Any]]:
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (total_n + shard_size - 1) // shard_size
    stats_list: List[Dict[str, Any]] = []

    mp_ctx = mp.get_context("spawn") if use_egl else None
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(str(compiled_dir), str(panda_dir), use_egl),
    ) as ex:
        for si in range(n_shards):
            shard_p = split_dir / f"shard_{si:03d}.npz"
            need = min(shard_size, total_n - si * shard_size)
            if shard_p.exists():
                d = np.load(shard_p)
                if len(d["risk_5d"]) == need and "vis_rgb24_corr" in d:
                    r5 = d["risk_5d"]
                    st = {
                        "path": shard_p.name, "n": int(len(r5)),
                        "risk_any": round(float(r5[:, 0].mean()), 4),
                        "fail_neighbor": round(float(r5[:, 1].mean()), 4),
                        "fail_tip_drop": round(float(r5[:, 2].mean()), 4),
                        "fail_crush": round(float(r5[:, 3].mean()), 4),
                        "fail_stall": round(float(r5[:, 4].mean()), 4),
                        "clutter_frac": round(float((d["n_clutter"] > 0).mean()), 4),
                        "mean_clutter": round(float(d["n_clutter"].mean()), 2),
                        "resumed": True,
                    }
                    stats_list.append(st)
                    print(f"[RESUME {split_name}] {shard_p.name} exact n={st['n']}", flush=True)
                    continue

            t0 = time.time()
            n_chunks = max(n_workers * 2, 16)
            base_c = need // n_chunks
            rem = need - base_c * n_chunks
            tasks = []
            for ci in range(n_chunks):
                cnt = base_c + (1 if ci < rem else 0)
                if cnt > 0:
                    seed = seed_offset + si * 10000 + ci * 13 + 7
                    tasks.append((split_mode, cnt, seed, use_egl, clutter_prob))
            res_list = list(ex.map(_collect_chunk, tasks))
            st = _merge_and_save(res_list, shard_p)
            dt = time.time() - t0
            st["sec"] = round(dt, 1)
            st["rate_per_s"] = round(st["n"] / max(dt, 0.1), 1)
            stats_list.append(st)
            print(
                f"[{split_name} {si+1}/{n_shards}] n={st['n']}/{need} ({st['rate_per_s']:.1f}/s, {dt:.1f}s) | "
                f"risk={st['risk_any']:.3f} [nbr={st['fail_neighbor']:.3f} tip={st['fail_tip_drop']:.3f} "
                f"cr={st['fail_crush']:.3f} stl={st['fail_stall']:.3f}] | clut={st['clutter_frac']:.2f} "
                f"vis={st['mean_vis_ratio']:.2f} bf={st['backfill_frac']:.3f}",
                flush=True,
            )
    return stats_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=os.environ.get("SPR_WORK_DIR", "/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--egl-workers", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=210000)
    ap.add_argument("--n-val", type=int, default=8000)
    ap.add_argument("--n-ood-ycb", type=int, default=16000)
    ap.add_argument("--n-ood-mesh", type=int, default=16000)
    ap.add_argument("--n-ood-egl", type=int, default=2400)
    ap.add_argument("--n-paired", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    compiled_dir = work_dir / "assets" / "openworld_compiled"
    panda_dir = work_dir / "assets" / "franka_emika_panda"
    out_dir = Path(args.out_dir) if args.out_dir else (work_dir / "data" / ("openworld_smoke" if args.smoke else "openworld_250k"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((compiled_dir / "openworld_manifest.json").read_text(encoding="utf-8"))
    if args.smoke:
        args.n_train, args.n_val, args.n_ood_ycb, args.n_ood_mesh, args.n_ood_egl, args.n_paired = 80, 40, 40, 40, 32, 20

    t_all = time.time()
    summary: Dict[str, Any] = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_sha256": manifest.get("manifest_sha256", ""),
        "total_assets": manifest.get("total_assets", 0),
        "by_source": manifest.get("by_source", {}),
        "by_split": manifest.get("by_split", {}),
        "splits": {},
    }

    summary["splits"]["train_seen"] = collect_split(
        out_dir, "train_seen", "seen", args.n_train, 10000, 0.68, compiled_dir, panda_dir, args.workers, seed_offset=100000
    )
    summary["splits"]["val_seen"] = collect_split(
        out_dir, "val_seen", "seen", args.n_val, 8000, 0.68, compiled_dir, panda_dir, args.workers, seed_offset=500000
    )
    summary["splits"]["ood_ycb"] = collect_split(
        out_dir, "ood_ycb", "ood_ycb", args.n_ood_ycb, 8000, 0.65, compiled_dir, panda_dir, args.workers, seed_offset=600000
    )
    summary["splits"]["ood_mesh_proc"] = collect_split(
        out_dir, "ood_mesh_proc", "ood_mesh_proc", args.n_ood_mesh, 8000, 0.72, compiled_dir, panda_dir, args.workers, seed_offset=700000
    )
    summary["splits"]["ood_egl_clutter"] = collect_split(
        out_dir, "ood_egl_clutter", "ood_mixed", args.n_ood_egl, 2400, 0.72, compiled_dir, panda_dir,
        args.egl_workers, seed_offset=800000, use_egl=True,
    )

    # Paired Sets: val_paired/probe_exec (seen calibration) + ood_paired/probe_exec + ood_paired/phys_swap!
    with ProcessPoolExecutor(
        max_workers=min(args.workers, 24),
        initializer=_init_worker,
        initargs=(str(compiled_dir), str(panda_dir), False),
    ) as ex:
        for sub_dir, pmode, fname, pseed in (
            ("val_paired", "val_probe_exec", "probe_exec.npz", 880000),
            ("ood_paired", "ood_probe_exec", "probe_exec.npz", 900000),
            ("ood_paired", "ood_phys_swap", "phys_swap.npz", 950000),
        ):
            pdir = out_dir / sub_dir
            pdir.mkdir(parents=True, exist_ok=True)
            pp = pdir / fname
            if pp.exists() and len(np.load(pp)["risk_5d"]) == args.n_paired * 2:
                print(f"[RESUME paired] {sub_dir}/{fname} exact n={args.n_paired*2}", flush=True)
                continue
            t0 = time.time()
            n_ch = min(args.workers, 24)
            base_p = args.n_paired // n_ch
            rem_p = args.n_paired - base_p * n_ch
            tasks = [(pmode, base_p + (1 if i < rem_p else 0), pseed + i * 17) for i in range(n_ch) if base_p + (1 if i < rem_p else 0) > 0]
            res_list = list(ex.map(_collect_paired_chunk, tasks))
            st = _merge_and_save(res_list, pp)
            st["sec"] = round(time.time() - t0, 1)
            summary["splits"][pmode] = [st]
            print(f"[{pmode}] n={st['n']} ({st['n']//2} pairs, {st['sec']}s) | risk={st['risk_any']:.3f}", flush=True)

    summary["total_wall_sec"] = round(time.time() - t_all, 1)
    summary["total_trajectories"] = sum(s["n"] for lst in summary["splits"].values() for s in lst)
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== ALL DONE! Total={summary['total_trajectories']} trajectories in {summary['total_wall_sec']}s -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
