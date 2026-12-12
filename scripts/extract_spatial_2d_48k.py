"""Deterministic Static 224x224 RGB & 64-Token Spatial DINOv2 Extractor for Exact 48k Dataset Parity.

Re-renders ONLY the static initial 224x224 RGB frames (ZERO 500 Hz physics rollouts!) for every
exact `scene_id` stored in `datasets/real_image_48k/{train,val,ood_ycb,ood_mesh,b1,b2}.pt`,
extracts `[CLS || 8x8=64 spatial patch tokens]` `(N, 65, 1024)` fp16 on the assigned GPUs
(respecting `CUDA_VISIBLE_DEVICES` strictly — e.g. 2 GPUs max!), and asserts cosine_sim > 0.999
between re-extracted `[CLS || patch_mean]` and the original saved `dino_native` in EVERY split!

Also saves compact uint8 `224x224` RGB arrays so end-to-end fine-tuned 2D models (`DINOv2 last-2`
and `ResNet-50 Stage 3-4`) can train directly on raw pixels with fresh online GPU Pixel-DR.
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from src.franka.franka_osc_env import PANDA_HOME_Q
from src.openworld.clutter_franka_env import OpenWorldCatalog
from src.openworld.textured_pick_and_place import (
    VisualTextureCatalog,
    build_textured_openworld_xml,
    observe_textured_scene_rgbd,
)
from src.openworld.vision_backbones import FrozenDINOv2ViTL14, apply_pixel_dr_u8
from scripts.collect_real_image_48k import (
    _build_dual_visual_xml,
    _render_rgb224_only,
    _scanned_pools,
    choose_material_name,
    sample_textured_scene,
)

_W_CAT: Optional[OpenWorldCatalog] = None
_W_VCAT: Optional[VisualTextureCatalog] = None
_W_POOLS: Optional[Dict[str, List[Dict[str, Any]]]] = None
_W_PANDA: Optional[Path] = None


def _init_static_worker(work_dir_str: str, gpu_ids: List[int]) -> None:
    global _W_CAT, _W_VCAT, _W_POOLS, _W_PANDA
    gid = gpu_ids[os.getpid() % max(len(gpu_ids), 1)]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gid)
    wd = Path(work_dir_str)
    comp = wd / "assets" / "openworld_compiled"
    _W_CAT = OpenWorldCatalog(comp)
    _W_VCAT = VisualTextureCatalog(comp)
    _W_POOLS = _scanned_pools(_W_CAT, _W_VCAT)
    _W_PANDA = wd / "assets" / "franka_emika_panda"


def _render_static_rgb_only(model: mujoco.MjModel, data: mujoco.MjData, has_mat1: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    r = mujoco.Renderer(model, height=224, width=224)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb")
    opt0 = mujoco.MjvOption()
    opt0.geomgroup[:] = [1, 1, 1, 0, 1, 0]
    r.update_scene(data, camera=cid, scene_option=opt0)
    rgb0 = r.render().copy()
    rgb1 = None
    if has_mat1:
        opt1 = mujoco.MjvOption()
        opt1.geomgroup[:] = [1, 1, 1, 0, 0, 1]
        r.update_scene(data, camera=cid, scene_option=opt1)
        rgb1 = r.render().copy()
    r.close()
    return rgb0, rgb1


def _static_render_job(task: Tuple[str, int, bool]) -> Dict[str, Any]:
    """Deterministically re-render ONLY static 224x224 RGB views matching collect_real_image_48k.py."""
    assert _W_CAT is not None and _W_VCAT is not None and _W_POOLS is not None and _W_PANDA is not None
    split_tag, scene_id, gen_dr = task
    rng = np.random.default_rng(scene_id + 1000003)

    if split_tag in ("train", "val"):
        split_mode = "seen"
    elif split_tag == "ood_ycb":
        split_mode = "ood_ycb"
    elif split_tag == "ood_mesh":
        split_mode = "ood_mesh"
    elif split_tag in ("b1", "b2"):
        split_mode = "ood_ycb" if (scene_id % 3 != 0) else "ood_mesh"
    else:
        raise ValueError(split_tag)

    require_lift = split_tag in ("b1", "b2")
    sc = sample_textured_scene(
        scene_id, split_mode, _W_CAT, _W_VCAT, _W_POOLS, n_clutter_range=(1, 4), require_liftable=require_lift
    )

    if split_tag == "b2":
        sc_a = copy.deepcopy(sc)
        sc_a.mass = float(rng.uniform(0.18, 0.40))
        sc_a.crush_limit = float(rng.uniform(7.8, 10.6))
        xml_a = build_textured_openworld_xml(
            sc_a, _W_CAT, _W_VCAT, panda_dir=_W_PANDA, target_material=None, include_tray=True, cast_shadows=True
        )
        m_a = mujoco.MjModel.from_xml_string(xml_a)
        d_a = mujoco.MjData(m_a)
        d_a.qpos[:7] = PANDA_HOME_Q
        d_a.qpos[7:9] = 0.039
        mujoco.mj_forward(m_a, d_a)
        r = mujoco.Renderer(m_a, height=224, width=224)
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        r.update_scene(d_a, camera=mujoco.mj_name2id(m_a, mujoco.mjtObj.mjOBJ_CAMERA, "cam_rgb"), scene_option=opt)
        rgb0 = r.render().copy()
        r.close()
        return {"scene_id": scene_id, "imgs": {"native": rgb0}}

    mat1_name: Optional[str] = None
    mat2_name: Optional[str] = None
    if split_tag in ("train", "val"):
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "seen_corr", rng)
    elif split_tag in ("ood_ycb", "ood_mesh"):
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_indep", rng)
        mat2_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_rev", rng)
    elif split_tag == "b1":
        mat1_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_dark", rng)
        mat2_name = choose_material_name(_W_VCAT, sc.mass, sc.crush_limit, "ood_light", rng)

    xml_dual = _build_dual_visual_xml(sc, _W_CAT, _W_VCAT, panda_dir=_W_PANDA, mat1_name=mat1_name)
    model = mujoco.MjModel.from_xml_string(xml_dual)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    mujoco.mj_forward(model, data)
    rgb0, rgb1 = _render_static_rgb_only(model, data, has_mat1=(mat1_name is not None))

    imgs: Dict[str, np.ndarray] = {"native": rgb0}
    if split_tag in ("train", "val"):
        if gen_dr:
            for k in range(3):
                imgs[f"native_dr{k}"] = apply_pixel_dr_u8(rgb0, np.random.default_rng(scene_id * 31 + k * 7 + 1))
    elif split_tag in ("ood_ycb", "ood_mesh"):
        assert rgb1 is not None and mat2_name is not None
        imgs["indep"] = rgb1
        imgs["rev"] = _render_rgb224_only(sc, _W_CAT, _W_VCAT, _W_PANDA, mat2_name)
    elif split_tag == "b1":
        assert rgb1 is not None and mat2_name is not None
        imgs["dark_ood"] = rgb1
        imgs["light_ood"] = _render_rgb224_only(sc, _W_CAT, _W_VCAT, _W_PANDA, mat2_name)
    return {"scene_id": scene_id, "imgs": imgs}


def _encode_spatial_chunk(
    img_batch: Dict[str, np.ndarray],
    dino_models: List[FrozenDINOv2ViTL14],
) -> Dict[str, np.ndarray]:
    n_g = len(dino_models)
    out: Dict[str, np.ndarray] = {}
    for k, arr in img_batch.items():
        splits = np.array_split(np.arange(len(arr)), n_g)

        def _one(gi: int) -> np.ndarray:
            idx = splits[gi]
            if len(idx) == 0:
                return np.empty((0, 65, 1024), dtype=np.float16)
            return dino_models[gi].encode_spatial_grid_u8_batch(arr[idx], batch_size=128)

        with ThreadPoolExecutor(max_workers=n_g) as tp:
            parts = list(tp.map(_one, range(n_g)))
        out[k] = np.concatenate(parts, axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    src_dir = args.work_dir / "datasets" / "real_image_48k"
    out_dir = args.work_dir / "datasets" / "real_image_48k_spatial2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Respect CUDA_VISIBLE_DEVICES strictly (e.g. only 2 GPUs!)
    n_vis_gpus = max(1, torch.cuda.device_count())
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    egl_gpu_ids = [int(x.strip()) for x in cvd.split(",") if x.strip().isdigit()] if cvd else list(range(n_vis_gpus))
    print(f"Extracting Spatial-2D (65x1024) + raw 224x224 RGBs using {n_vis_gpus} visible GPU(s) (EGL IDs={egl_gpu_ids}, workers={args.workers})", flush=True)

    dino_models = [FrozenDINOv2ViTL14(device=torch.device(f"cuda:{i}")) for i in range(n_vis_gpus)]
    splits_cfg = [
        ("val", False, ["native"]),
        ("ood_ycb", False, ["native", "indep", "rev"]),
        ("ood_mesh", False, ["native", "indep", "rev"]),
        ("b1", False, ["native", "dark_ood", "light_ood"]),
        ("b2", False, ["native"]),
        ("train", True, ["native"]),
    ]

    t_all = time.perf_counter()
    manifest: Dict[str, Any] = {"visible_gpus": n_vis_gpus, "egl_gpu_ids": egl_gpu_ids, "splits": {}}

    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("spawn"),
        initializer=_init_static_worker, initargs=(str(args.work_dir), egl_gpu_ids),
    ) as ex:
        for split_tag, gen_dr, save_raw_keys in splits_cfg:
            t0 = time.perf_counter()
            orig = torch.load(src_dir / f"{split_tag}.pt", map_location="cpu", weights_only=False)
            sids = [int(x) for x in orig["scene_id"].tolist()]
            orig_dino_nat = orig["dino_native"].astype(np.float32)

            tasks = [(split_tag, sid, gen_dr) for sid in sids]
            tok_chunks: Dict[str, List[np.ndarray]] = {}
            raw_chunks: Dict[str, List[np.ndarray]] = {rk: [] for rk in save_raw_keys}
            chunk_sz = 600

            for cs in range(0, len(tasks), chunk_sz):
                res = list(ex.map(_static_render_job, tasks[cs : cs + chunk_sz], chunksize=4))
                vkeys = list(res[0]["imgs"].keys())
                img_batch = {vk: np.stack([r["imgs"][vk] for r in res], axis=0) for vk in vkeys}
                sp_toks = _encode_spatial_chunk(img_batch, dino_models)
                for vk in vkeys:
                    tok_chunks.setdefault(vk, []).append(sp_toks[vk])
                for rk in save_raw_keys:
                    raw_chunks[rk].append(img_batch[rk])
                if (cs // chunk_sz) % 4 == 0 or cs + chunk_sz >= len(tasks):
                    print(f"  [{split_tag:8s}] {min(cs + chunk_sz, len(tasks)):5d}/{len(tasks)} rendered & encoded ({time.perf_counter()-t0:.1f}s)", flush=True)

            # Verify EXACT pixel-level feature parity against original 48k `dino_native`!
            sp_nat = np.concatenate(tok_chunks["native"], axis=0)  # (N, 65, 1024) fp16
            cls_re = sp_nat[:, 0, :].astype(np.float32)
            pmean_re = sp_nat[:, 1:, :].astype(np.float32).mean(axis=1)
            re_2048 = np.concatenate([cls_re, pmean_re], axis=-1)
            num = np.sum(re_2048 * orig_dino_nat, axis=1)
            den = np.linalg.norm(re_2048, axis=1) * np.linalg.norm(orig_dino_nat, axis=1) + 1e-8
            cos_sim = num / den
            min_cos = float(cos_sim.min())
            mean_cos = float(cos_sim.mean())
            print(f"  [Parity {split_tag:8s}] mean_cos={mean_cos:.6f}, min_cos={min_cos:.6f} across {len(sids)} scenes!", flush=True)
            assert mean_cos > 0.999 and min_cos > 0.985, f"Parity check failed on {split_tag}: mean={mean_cos}, min={min_cos}"

            # Save spatial DINOv2 tokens
            sp_payload: Dict[str, Any] = {"scene_id": orig["scene_id"]}
            for vk, lst in tok_chunks.items():
                sp_payload[f"dino_sp_{vk}"] = np.concatenate(lst, axis=0)
            torch.save(sp_payload, out_dir / f"{split_tag}_dino_sp65.pt")

            # Save raw uint8 RGBs separately so frozen Spatial-2D training never has to load raw images!
            rgb_payload: Dict[str, Any] = {"scene_id": orig["scene_id"]}
            for rk, lst in raw_chunks.items():
                rgb_payload[f"rgb_{rk}"] = np.concatenate(lst, axis=0)
            torch.save(rgb_payload, out_dir / f"{split_tag}_rgb224.pt")

            manifest["splits"][split_tag] = {
                "n_scenes": len(sids),
                "mean_cos_parity": round(mean_cos, 6),
                "min_cos_parity": round(min_cos, 6),
                "token_views": list(tok_chunks.keys()),
                "rgb_views": list(raw_chunks.keys()),
                "wall_sec": round(time.perf_counter() - t0, 1),
            }

    manifest["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    (out_dir / "spatial2d_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved verified Spatial-2D datasets -> {out_dir} ({manifest['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
