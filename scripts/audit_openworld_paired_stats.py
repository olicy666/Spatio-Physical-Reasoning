"""Paired Asset-Clustered Bootstrap Significance, Seen-Calibrated Uncertainty & CPU Latency Audit.

Addresses Codex #4 rigor checks on the 16 trained openworld_10x_v3 checkpoints:
  1. Paired asset-clustered 95% bootstrap CIs (n_boot=500) comparing BiContact-210k (Zero-RGB)
     against every RGB / geometry / scale baseline on IDENTICAL scenes & assets!
  2. Seen-split calibrated posterior mass sigma_scale (fit strictly on val_paired/probe_exec.npz,
     frozen on OOD ood_paired/probe_exec.npz), plus probe-outcome stratified coverage & interval width!
  3. Single-thread CPU inference latency benchmark (B=1 and B=6) across architecture ablations!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.franka.franka_osc_env import PHI5_MAX, PHI5_MIN
from src.openworld.bicontact_openworld_model import BiContactOpenWorldModel, count_parameters
from scripts.train_openworld_scaling_and_ablations import attach_fps_cache, load_split_npz

PHI_RANGE = (PHI5_MAX - PHI5_MIN).astype(np.float32)


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y > 0.5)) < 2:
        return float("nan")
    return float(roc_auc_score(y > 0.5, p))


@torch.no_grad()
def predict_split_raw(
    model: BiContactOpenWorldModel,
    data: Dict[str, np.ndarray],
    platt_cal: Dict[str, float],
    device: torch.device,
    vis_key: str,
    shared_bel_sig: Tuple[np.ndarray, np.ndarray],
    swap_vis: bool = False,
) -> Dict[str, np.ndarray]:
    model.eval()
    N = len(data["risk_5d"])
    bel_all, sig_all = shared_bel_sig
    vis_arr = data[vis_key].copy()
    if swap_vis:
        rng_sw = np.random.default_rng(77 + 9999)
        perm = rng_sw.permutation(N)
        vis_arr[:, :18] = data[vis_key][perm, :18]
        vis_arr[:, 18:24] = rng_sw.uniform(0.05, 0.95, size=(N, 6)).astype(np.float32)

    rp_l, pm_l, ps_l, fm_l = [], [], [], []
    for i in range(0, N, 512):
        sl = slice(i, min(i + 512, N))
        tpc = torch.from_numpy(data["target_pc"][sl].astype(np.float32)).to(device)
        cpc = torch.from_numpy(data["clutter_pc"][sl].astype(np.float32)).to(device)
        cm = torch.from_numpy(data["clutter_mask"][sl].astype(np.float32)).to(device)
        act = torch.from_numpy(data["action14"][sl]).to(device)
        phi = torch.from_numpy(data["phi5_norm"][sl]).to(device)
        tau = torch.from_numpy(data["tau16_norm"][sl]).to(device)
        bel = torch.from_numpy(bel_all[sl]).to(device)
        sig = torch.from_numpy(sig_all[sl]).to(device)
        vis = torch.from_numpy(vis_arr[sl]).to(device) if model.vis_rgb_dim > 0 else None
        fc = {k: torch.from_numpy(data[k][sl]).to(device) for k in ("_fps_t_idx", "_fps_c_idx") if k in data}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_all(tpc, cpc, cm, act, phi, tau, bel, sig, vis_rgb=vis, fps_cache=fc or None)
        rp_l.append(torch.sigmoid(out["risk_logits"].float() * platt_cal["a"] + platt_cal["b"]).cpu().numpy())
        pm_l.append(out["phi_mean"].float().cpu().numpy())
        ps_l.append(torch.exp(0.5 * out["phi_logvar"].float()).cpu().numpy())
        fm_l.append(out["tau_pred"].float().cpu().numpy())
    return {
        "risk_p": np.concatenate(rp_l, 0),
        "phi_m": np.concatenate(pm_l, 0),
        "phi_s": np.concatenate(ps_l, 0),
        "tau_p": np.concatenate(fm_l, 0),
    }


@torch.no_grad()
def predict_real_probe_raw(
    model: BiContactOpenWorldModel,
    paired: Dict[str, np.ndarray],
    platt_cal: Dict[str, float],
    device: torch.device,
    vis_key: str,
) -> Dict[str, np.ndarray]:
    model.eval()
    M = len(paired["risk_5d"])
    ev, od = np.arange(0, M, 2), np.arange(1, M, 2)

    def _run(sl_idx, mode, bel_in=None, sig_in=None):
        outs = []
        for i in range(0, len(sl_idx), 256):
            idx = sl_idx[i : i + 256]
            tpc = torch.from_numpy(paired["target_pc"][idx].astype(np.float32)).to(device)
            cpc = torch.from_numpy(paired["clutter_pc"][idx].astype(np.float32)).to(device)
            cm = torch.from_numpy(paired["clutter_mask"][idx].astype(np.float32)).to(device)
            act = torch.from_numpy(paired["action14"][idx]).to(device)
            vis = torch.from_numpy(paired[vis_key][idx]).to(device) if model.vis_rgb_dim > 0 else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if mode == "inv":
                    tau = torch.from_numpy(paired["tau16_norm"][idx]).to(device)
                    pm, ps = model.infer_inverse(tpc, cpc, cm, act, tau, vis_rgb=vis)
                    outs.append((pm.float().cpu().numpy(), ps.float().cpu().numpy()))
                else:
                    b = torch.from_numpy(bel_in[i : i + 256]).to(device)
                    s = torch.from_numpy(sig_in[i : i + 256]).to(device)
                    rl = model.predict_risk(tpc, cpc, cm, act, b, s, vis_rgb=vis)[:, 0]
                    outs.append(torch.sigmoid(rl.float() * platt_cal["a"] + platt_cal["b"]).cpu().numpy())
        if mode == "inv":
            return np.concatenate([o[0] for o in outs], 0), np.concatenate([o[1] for o in outs], 0)
        return np.concatenate(outs, 0)

    pm, ps = _run(ev, "inv")
    rp = _run(od, "risk", bel_in=pm, sig_in=ps)
    return {
        "pm": pm,
        "ps": ps,
        "rp": rp,
        "phi_gt": paired["phi5_norm"][od],
        "r_gt": paired["risk_5d"][od, 0],
        "asset_idx": paired["asset_idx"][od],
        "probe_prog": paired["tau16_norm"][ev, 15],
        "probe_fail": paired["risk_5d"][ev, 0],
    }


def paired_asset_boot(
    asset_ids: np.ndarray,
    fn_delta,
    n_boot: int = 500,
    seed: int = 123,
) -> Dict[str, float]:
    """Paired asset-clustered bootstrap for difference (model_A - model_B)."""
    uniq = np.unique(asset_ids)
    by_a = {int(a): np.where(asset_ids == a)[0] for a in uniq}
    all_idx = np.arange(len(asset_ids))
    point = float(fn_delta(all_idx))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_a[int(a)] for a in samp])
        v = float(fn_delta(idx))
        if math.isfinite(v):
            vals.append(v)
    arr = np.array(vals)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    # two-sided bootstrap p-value against 0
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff": round(point, 5), "ci95": [round(float(lo), 5), round(float(hi), 5)], "p_boot": round(p_two, 4)}


def benchmark_cpu_latency(ckpt_dir: Path, names: List[str]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    out = {}
    for nm in names:
        ck = torch.load(ckpt_dir / f"{nm}.pt", map_location=cpu, weights_only=False)
        mkw = ck["train_meta"]["model_kwargs"]
        m = BiContactOpenWorldModel(**mkw).to(cpu)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()
        res_m = {"params_m": round(count_parameters(m) / 1e6, 3)}
        for bs in (1, 6):
            tpc = torch.randn(bs, 512, 3)
            cpc = torch.randn(bs, 192, 3)
            cm = torch.ones(bs, 192)
            act = torch.randn(bs, 14)
            bel = torch.full((bs, 5), 0.5)
            sig = torch.full((bs, 5), 0.2)
            vis = torch.rand(bs, 24) if m.vis_rgb_dim > 0 else None
            # Warmup
            with torch.no_grad():
                for _ in range(5):
                    _ = m.predict_risk(tpc, cpc, cm, act, bel, sig, vis_rgb=vis)
            t0 = time.perf_counter()
            n_it = 30
            with torch.no_grad():
                for _ in range(n_it):
                    _ = m.predict_risk(tpc, cpc, cm, act, bel, sig, vis_rgb=vis)
            ms = (time.perf_counter() - t0) * 1000.0 / n_it
            res_m[f"cpu_1t_risk_b{bs}_ms"] = round(ms, 2)
        out[nm] = res_m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=os.environ.get("SPR_WORK_DIR", "."))
    args = ap.parse_args()
    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data" / "openworld_250k"
    ckpt_dir = work_dir / "checkpoints" / "openworld_10x_v3"
    out_path = work_dir / "results" / "openworld_10x_paired_stats.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ycb = load_split_npz(data_dir / "ood_ycb")
    mp = load_split_npz(data_dir / "ood_mesh_proc")
    egl = load_split_npz(data_dir / "ood_egl_clutter")
    val_p = load_split_npz(data_dir / "val_paired" / "probe_exec.npz")
    ood_p = load_split_npz(data_dir / "ood_paired" / "probe_exec.npz")
    pswap = load_split_npz(data_dir / "ood_paired" / "phys_swap.npz")
    for sp in (ycb, mp, egl, pswap):
        attach_fps_cache(sp, device)

    shared_bs = {}
    for k, sp in [("ycb", ycb), ("mp", mp), ("egl", egl), ("pswap", pswap)]:
        rng = np.random.default_rng(77)
        s = rng.uniform(0.06, 0.14, size=sp["phi5_norm"].shape).astype(np.float32)
        b = np.clip(sp["phi5_norm"] + rng.normal(0.0, s).astype(np.float32), -0.05, 1.05)
        shared_bs[k] = (b, s)

    targets = [
        "bicontact_210k_dual384",
        "scale_16k_1x",
        "scale_16k_iso_steps",
        "ablate_dual256_2.4M",
        "ablate_merged_cloud",
        "ablate_target_only",
        "ablate_unit_sphere",
        "ablate_entangled_native_rgb",
        "ablate_entangled_native_rgb_dr",
        "ablate_entangled_corr_rgb",
        "ablate_entangled_corr_rgb_dr",
    ]

    preds: Dict[str, Dict[str, Any]] = {}
    cov_report: Dict[str, Any] = {}
    for nm in targets:
        ck = torch.load(ckpt_dir / f"{nm}.pt", map_location=device, weights_only=False)
        mkw = ck["train_meta"]["model_kwargs"]
        vkey = ck["train_meta"]["vis_key"]
        cal = ck["platt_cal"]
        m = BiContactOpenWorldModel(**mkw).to(device)
        m.load_state_dict(ck["state_dict"], strict=True)
        m.eval()

        preds[nm] = {
            "ycb": predict_split_raw(m, ycb, cal, device, vkey, shared_bs["ycb"], swap_vis=False),
            "ycb_sw": predict_split_raw(m, ycb, cal, device, vkey, shared_bs["ycb"], swap_vis=True),
            "mp": predict_split_raw(m, mp, cal, device, vkey, shared_bs["mp"], swap_vis=False),
            "egl": predict_split_raw(m, egl, cal, device, vkey, shared_bs["egl"], swap_vis=False),
            "pswap": predict_split_raw(m, pswap, cal, device, vkey, shared_bs["pswap"], swap_vis=False),
            "ood_p": predict_real_probe_raw(m, ood_p, cal, device, vkey),
        }

        # Seen-calibrated mass uncertainty sigma_scale (fit strictly on val_paired!)
        if nm in ("bicontact_210k_dual384", "scale_16k_1x", "ablate_entangled_native_rgb", "ablate_entangled_corr_rgb"):
            vp = predict_real_probe_raw(m, val_p, cal, device, vkey)
            op = preds[nm]["ood_p"]
            z_val = np.abs(vp["pm"][:, 0] - vp["phi_gt"][:, 0]) / np.maximum(vp["ps"][:, 0], 1e-4)
            # Fit scalar sigma_scale so 90% empirical coverage holds on SEEN val_paired!
            sig_scale = float(np.percentile(z_val, 90.0) / 1.64485)
            err_ood = np.abs(op["pm"][:, 0] - op["phi_gt"][:, 0])
            s_raw = np.maximum(op["ps"][:, 0], 1e-4)
            s_cal = s_raw * sig_scale
            ok_p = (op["probe_fail"] < 0.5) & (op["probe_prog"] >= 0.45)
            cov_report[nm] = {
                "seen_fitted_sigma_scale": round(sig_scale, 4),
                "ood_mass_mae_kg": round(float((err_ood * PHI_RANGE[0]).mean()), 4),
                "raw_cov90": round(float((err_ood <= 1.64485 * s_raw).mean()), 4),
                "raw_width90_kg": round(float((2.0 * 1.64485 * s_raw * PHI_RANGE[0]).mean()), 4),
                "raw_nll": round(float((0.5 * ((err_ood / s_raw) ** 2 + 2.0 * np.log(s_raw))).mean()), 4),
                "cal_cov90": round(float((err_ood <= 1.64485 * s_cal).mean()), 4),
                "cal_width90_kg": round(float((2.0 * 1.64485 * s_cal * PHI_RANGE[0]).mean()), 4),
                "cal_nll": round(float((0.5 * ((err_ood / s_cal) ** 2 + 2.0 * np.log(s_cal))).mean()), 4),
                "cov90_probe_clean_raw": round(float((err_ood[ok_p] <= 1.64485 * s_raw[ok_p]).mean()), 4) if ok_p.any() else None,
                "cov90_probe_clean_cal": round(float((err_ood[ok_p] <= 1.64485 * s_cal[ok_p]).mean()), 4) if ok_p.any() else None,
                "cov90_probe_disturbed_raw": round(float((err_ood[~ok_p] <= 1.64485 * s_raw[~ok_p]).mean()), 4) if (~ok_p).any() else None,
                "cov90_probe_disturbed_cal": round(float((err_ood[~ok_p] <= 1.64485 * s_cal[~ok_p]).mean()), 4) if (~ok_p).any() else None,
                "n_probe_clean": int(ok_p.sum()),
                "n_probe_disturbed": int((~ok_p).sum()),
            }

    # Paired asset-clustered bootstrap CIs: ours - baseline
    ref = "bicontact_210k_dual384"
    paired_cis: Dict[str, Any] = {}
    r_ycb_gt = ycb["risk_5d"][:, 0]
    r_ycb_nb = ycb["risk_5d"][:, 1]
    r_egl_gt = egl["risk_5d"][:, 0]
    m_ycb_gt = ycb["phi5_norm"][:, 0]
    m_ycb_am = ycb["active_mask"][:, 0] > 0.5
    ps_assets = pswap["asset_idx"][0::2]

    for comp in targets[1:]:
        pA, pB = preds[ref], preds[comp]
        paired_cis[f"{ref}_vs_{comp}"] = {
            "ycb_auroc_diff": paired_asset_boot(
                ycb["asset_idx"],
                lambda idx: safe_auroc(r_ycb_gt[idx], pA["ycb"]["risk_p"][idx, 0]) - safe_auroc(r_ycb_gt[idx], pB["ycb"]["risk_p"][idx, 0]),
            ),
            "ycb_neighbor_auroc_diff": paired_asset_boot(
                ycb["asset_idx"],
                lambda idx: safe_auroc(r_ycb_nb[idx], pA["ycb"]["risk_p"][idx, 1]) - safe_auroc(r_ycb_nb[idx], pB["ycb"]["risk_p"][idx, 1]),
            ),
            "ycb_mass_mae_diff_kg": paired_asset_boot(
                ycb["asset_idx"][m_ycb_am],
                lambda idx: float((np.abs(pA["ycb"]["phi_m"][m_ycb_am][idx, 0] - m_ycb_gt[m_ycb_am][idx]) - np.abs(pB["ycb"]["phi_m"][m_ycb_am][idx, 0] - m_ycb_gt[m_ycb_am][idx])).mean() * PHI_RANGE[0]),
            ),
            "egl_auroc_diff": paired_asset_boot(
                egl["asset_idx"],
                lambda idx: safe_auroc(r_egl_gt[idx], pA["egl"]["risk_p"][idx, 0]) - safe_auroc(r_egl_gt[idx], pB["egl"]["risk_p"][idx, 0]),
            ),
            "real_post_auroc_diff": paired_asset_boot(
                pA["ood_p"]["asset_idx"],
                lambda idx: safe_auroc(pA["ood_p"]["r_gt"][idx], pA["ood_p"]["rp"][idx]) - safe_auroc(pB["ood_p"]["r_gt"][idx], pB["ood_p"]["rp"][idx]),
            ),
            "phys_swap_rank_diff": paired_asset_boot(
                ps_assets,
                lambda idx: float(((pA["pswap"]["phi_m"][1::2, 0][idx] > pA["pswap"]["phi_m"][0::2, 0][idx]).mean()) - ((pB["pswap"]["phi_m"][1::2, 0][idx] > pB["pswap"]["phi_m"][0::2, 0][idx]).mean())),
            ),
            "tex_swap_drift_diff": paired_asset_boot(
                ycb["asset_idx"],
                lambda idx: float(np.abs(pA["ycb"]["risk_p"][idx, 0] - pA["ycb_sw"]["risk_p"][idx, 0]).mean() - np.abs(pB["ycb"]["risk_p"][idx, 0] - pB["ycb_sw"]["risk_p"][idx, 0]).mean()),
            ),
        }

    cpu_lat = benchmark_cpu_latency(ckpt_dir, ["bicontact_210k_dual384", "ablate_dual256_2.4M", "ablate_merged_cloud", "ablate_target_only", "ablate_entangled_native_rgb"])

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "paired_asset_bootstrap_ci95": paired_cis,
        "posterior_coverage_calibration": cov_report,
        "cpu_1thread_latency": cpu_lat,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
