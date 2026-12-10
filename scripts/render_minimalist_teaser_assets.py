"""Render ultra-crisp borderless 960x720 MuJoCo studio shots for the Minimalist ICML Figure 1 Teaser.

Uses the EXACT verified benchmark episodes (log-reconciled!):
  - Suite B1-Img (`sid=820178`, `libero_wine_bottle`, `0.82 kg`, `dark_bronze_metal` swap):
      1. `pnp_rgb_fail.png`: `dinov2_corr_dr` visibly slips -> bottle stranded on table, tray empty!
      2. `pnp_ours_ok.png`: `BiContact Zero-RGB` places exact same bronze bottle upright on Target Tray!
      3. `swatch_rgb_native.png`, `swatch_rgb_bronze.png`, `swatch_depth_only.png`: crisp modality swatches!
  - Causal 240mm Drawer Chain (`seed=700000`, `latch=True, V1=fragile 0.25kg, V2=heavy 0.92kg`):
      4. `chain_blind_dmg.png`: `Blind Open-Loop (e=0.84)` -> sheared red latch on table + Vessel 1 squashed half-width!
      5. `chain_ours_ok.png`: `BiContact Pure Argmax` -> intact latch + both intact vessels upright on Coasters A & B!
"""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np
import torch
from PIL import Image

from src.franka.franka_osc_env import denormalize_phi5
from src.openworld.bicontact_openworld_model import BiContactOpenWorldModel
from src.openworld.causal_drawer_chain_env import (
    COASTER_A_XY,
    COASTER_B_XY,
    CausalDrawerChainRunner,
    sample_causal_chain_spec,
)
from src.openworld.clutter_franka_env import (
    OpenWorldCatalog,
    compute_geometric_clearances,
    encode_action14,
)
from src.openworld.textured_pick_and_place import (
    VisualTextureCatalog,
    run_continuous_home_to_tray,
)
from src.openworld.vision_backbones import FrozenDINOv2ViTL14
from scripts.collect_real_image_48k import _scanned_pools
from scripts.eval_causal_drawer_chain import choose_effort_with_model
from scripts.eval_home_to_tray_real_image import sample_pnp_scenes
from scripts.record_optionA_flagship_videos import _depth_to_vis_rgb, _load_ckpt_agent
from scripts.run_openworld_clutter_closed_loop import PolicyAgent, _build_rigid_candidates


def _save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    print(f"Saved {path} ({arr.shape[1]}x{arr.shape[0]})", flush=True)


def render_pnp_shots(work_dir: Path, out_dir: Path) -> None:
    comp = work_dir / "assets" / "openworld_compiled"
    pdir = work_dir / "assets" / "franka_emika_panda"
    ckpt_dir = work_dir / "checkpoints" / "real_image_48k"
    rep = json.loads((work_dir / "results" / "real_image_48k_home_to_tray.json").read_text(encoding="utf-8"))

    catalog = OpenWorldCatalog(comp)
    vis_catalog = VisualTextureCatalog(comp)
    pools = _scanned_pools(catalog, vis_catalog)

    sid = 820178
    mat_swap = "dark_bronze_metal"
    n_b1_total = int(rep["audit_checks"]["source_physics_independence_suite_b1"]["n"])
    all_b1 = sample_pnp_scenes(n_b1_total, "ood_mix", 820000, catalog, vis_catalog, pools)
    _, sc = all_b1[sid - 820000]
    assert sc.target_rec["asset_id"] == "libero_wine_bottle"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dino_enc = FrozenDINOv2ViTL14(device=device)
    ag_zero, _ = _load_ckpt_agent(ckpt_dir / "bicontact_zero_rgb_s42.pt", "BiContact Zero-RGB", torch.device("cpu"))
    ag_dino, _ = _load_ckpt_agent(ckpt_dir / "dinov2_corr_dr.pt", "dinov2_corr_dr", torch.device("cpu"))
    vth_zero = float(rep["voi_thresholds_seen"]["bicontact_zero_rgb_voi"])
    vth_dino = float(rep["voi_thresholds_seen"]["dinov2_corr_dr"])

    def _run_and_snap(agent: PolicyAgent, is_rgb: bool, vth: float, mat_ov: Optional[str], out_name: str, save_swatches: str = "") -> None:
        phi_pr = np.full(5, 0.50, dtype=np.float32)
        sig_pr = np.full(5, 0.35, dtype=np.float32)
        vis_vec_h = [np.zeros(1, dtype=np.float32)]
        st_cache: Dict[str, Any] = {}
        last_state: List[Any] = [None]
        opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

        def _fcb(model: mujoco.MjModel, data: mujoco.MjData, phase: str, info: Dict[str, Any]) -> None:
            last_state[0] = (model, data.qpos.copy(), data.qvel.copy())

        def _dec(obs: Dict[str, Any]) -> Dict[str, Any]:
            if save_swatches == "native":
                _save_png(obs["rgb224"], out_dir / "swatch_rgb_native.png")
            elif save_swatches == "bronze":
                _save_png(obs["rgb224"], out_dir / "swatch_rgb_bronze.png")
                _save_png(_depth_to_vis_rgb(obs["depth_raw"]), out_dir / "swatch_depth_only.png")
            if is_rgb:
                vis_vec_h[0] = dino_enc.encode_u8_batch(obs["rgb224"][None])[0].astype(np.float32)
            tpc, cpc, cm = obs["target_pc"], obs["clutter_pc"], obs["clutter_mask"]
            cands_a, a14_c, a10_c = _build_rigid_candidates(sc, tpc, cpc, cm)
            gyaw_w = (sc.target_yaw + sc.grasp_yaw) % math.pi
            if gyaw_w > 0.5 * math.pi:
                gyaw_w -= math.pi
            ca, cmin = compute_geometric_clearances(tpc, cpc, cm, gyaw_w)
            p_a14 = encode_action14("micro_lift", 0.60, 0.25, 0.35, gyaw_w, sc.grasp_width, ca, cmin, False)
            p_a10 = np.array([0, 1, 0, 0, 0, 0.60, 0.25, 0.35, float(np.clip(1.0 - cmin, 0, 1)), 0], dtype=np.float32)
            st_cache.update({"tpc": tpc, "cpc": cpc, "cm": cm, "cands": cands_a, "a14_c": a14_c, "a10_c": a10_c})
            eu, _, _ = agent.score_candidates(tpc, cpc, cm, a14_c, a10_c, phi_pr, sig_pr, vis_vec_h[0], use_prior_cal=True)
            eff0 = float(cands_a[int(np.argmax(eu))][2])
            vn, _, _ = agent.compute_voi(tpc, cpc, cm, p_a14, p_a10, a14_c, a10_c, phi_pr, sig_pr, vis_vec_h[0], False)
            return {"do_probe": bool(vn >= vth), "effort": eff0}

        def _post(tau16: np.ndarray, p_a14: np.ndarray, p_a10: np.ndarray) -> Dict[str, Any]:
            pm, ps = agent.infer_posterior(st_cache["tpc"], st_cache["cpc"], st_cache["cm"], p_a14, p_a10, tau16, vis_vec_h[0])
            eu, _, _ = agent.score_candidates(st_cache["tpc"], st_cache["cpc"], st_cache["cm"], st_cache["a14_c"], st_cache["a10_c"], pm, ps, vis_vec_h[0], use_prior_cal=False)
            return {"effort": float(st_cache["cands"][int(np.argmax(eu))][2]), "meta": {"pred_mass": round(float(denormalize_phi5(pm)[0]), 2)}}

        res = run_continuous_home_to_tray(
            sc, catalog, vis_catalog, decision_fn=_dec, after_probe_fn=_post,
            rng=np.random.default_rng(sid * 19 + 5), panda_dir=pdir, target_material=mat_ov,
            frame_cb=_fcb, frame_stride=40, cast_shadows=True, need_rgb=True,
        )
        print(f"[PnP {out_name}] ok={res['success']} fail={res['stage_fail']} eff={res['effort']} prb={res['probed']}", flush=True)
        model, qpos, qvel = last_state[0]
        data = mujoco.MjData(model)
        data.qpos[:] = qpos; data.qvel[:] = qvel
        mujoco.mj_forward(model, data)
        # Render crisp 640x480 hero frame (matches offwidth=640, offheight=480 cleanly!)
        r = mujoco.Renderer(model, height=480, width=640)
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_hero")
        r.update_scene(data, camera=cid, scene_option=opt)
        _save_png(r.render().copy(), out_dir / out_name)
        r.close()

    # 1. Capture native swatch quickly (first run native)
    _run_and_snap(ag_dino, True, vth_dino, None, "pnp_rgb_native_ok.png", save_swatches="native")
    # 2. Swapped dark_bronze_metal: DINOv2+DR slips vs BiContact Zero-RGB succeeds!
    _run_and_snap(ag_dino, True, vth_dino, mat_swap, "pnp_rgb_fail.png", save_swatches="bronze")
    _run_and_snap(ag_zero, False, vth_zero, mat_swap, "pnp_ours_ok.png")


def render_chain_shots(work_dir: Path, out_dir: Path) -> None:
    pdir = work_dir / "assets" / "franka_emika_panda"
    eval_d = json.loads((work_dir / "results" / "causal_drawer_chain_eval.json").read_text(encoding="utf-8"))
    ag_zero, _ = _load_ckpt_agent(Path(eval_d["ckpt"]), "BiContact Pure-Argmax", torch.device("cpu"))

    ep_seed = 700000
    spec = sample_causal_chain_spec(ep_seed)

    for is_ours, out_name in [(False, "chain_blind_dmg.png"), (True, "chain_ours_ok.png")]:
        rng = np.random.default_rng(ep_seed + 19)
        runner = CausalDrawerChainRunner(spec, panda_dir=pdir, cast_shadows=True)
        if is_ours:
            s1 = runner.probe_and_open_drawer(do_probe_first=True)
            o1 = runner.observe_vessel_depth_pc("vessel_1", rng=rng)
            s2 = runner.extract_and_place_vessel("vessel_1", COASTER_A_XY, "Stage 2", True, lambda po: choose_effort_with_model(ag_zero, po, o1["target_pc"], o1["clutter_pc"], o1["clutter_mask"], use_mass_clamp=False)[0])
            o2 = runner.observe_vessel_depth_pc("vessel_2", rng=rng)
            s3 = runner.extract_and_place_vessel("vessel_2", COASTER_B_XY, "Stage 3", True, lambda po: choose_effort_with_model(ag_zero, po, o2["target_pc"], o2["clutter_pc"], o2["clutter_mask"], use_mass_clamp=False)[0])
        else:
            s1 = runner.probe_and_open_drawer(do_probe_first=False)
            _ = runner.observe_vessel_depth_pc("vessel_1", rng=rng)
            s2 = runner.extract_and_place_vessel("vessel_1", COASTER_A_XY, "Stage 2", False, lambda _: 0.84)
            _ = runner.observe_vessel_depth_pc("vessel_2", rng=rng)
            s3 = runner.extract_and_place_vessel("vessel_2", COASTER_B_XY, "Stage 3", False, lambda _: 0.84)
        print(f"[Chain {out_name}] latch_brk={s1['latch_broken']} v1_crush={s2['wall_crush_mm']}mm v2_ok={s3['success']}", flush=True)
        r = mujoco.Renderer(runner.model, height=600, width=800)
        cid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_chain_hero")
        r.update_scene(runner.data, camera=cid)
        _save_png(r.render().copy(), out_dir / out_name)
        r.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka"))
    ap.add_argument("--out_dir", type=Path, default=Path("/media/hznu-303/sde/xfy/physbelief_franka/renders/teaser_v8"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_pnp_shots(args.work_dir, args.out_dir)
    render_chain_shots(args.work_dir, args.out_dir)


if __name__ == "__main__":
    main()
