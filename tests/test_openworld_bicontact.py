"""Unit tests for BiContact Open-World Clutter-Aware Dual-Stream Model, Geometry & Result Integrity."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    from src.openworld.bicontact_openworld_model import (
        BiContactOpenWorldModel,
        batched_fps,
        compute_openworld_multitask_loss,
        count_parameters,
    )
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    from src.openworld.asset_library import PROC_ART_OOD, PROC_ART_SEEN, PROC_RIGID_OOD, PROC_RIGID_SEEN
    from src.openworld.clutter_franka_env import (
        _build_proc_rigid_primitives,
        _sample_primitives_surface,
        compute_geometric_clearances,
        encode_action14,
    )
    HAS_MUJOCO = True
except Exception:
    HAS_MUJOCO = False

REPO_ROOT = Path(__file__).resolve().parents[1]


class OpenWorldBiContactTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_batched_fps_permutation_invariance_and_masking(self) -> None:
        torch.manual_seed(0)
        xyz = torch.randn(4, 128, 3) * 0.08
        mask = torch.ones(4, 128)
        mask[0] = 0.0
        mask[1, 40:] = 0.0

        idx, valid = batched_fps(xyz, 16, valid_mask=mask)
        self.assertEqual(tuple(idx.shape), (4, 16))
        self.assertEqual(tuple(valid.shape), (4, 16))
        self.assertFalse(bool(valid[0].any()))
        self.assertTrue(bool(valid[1].all()))
        self.assertTrue(bool((idx[1] < 40).all()))

        perm = torch.randperm(128)
        idx_a, _ = batched_fps(xyz[2:3], 16)
        idx_b, _ = batched_fps(xyz[2:3, perm], 16)
        pts_a = xyz[2, idx_a[0]]
        pts_b = xyz[2, perm[idx_b[0]]]
        sa = pts_a[pts_a[:, 0].argsort()]
        sb = pts_b[pts_b[:, 0].argsort()]
        self.assertTrue(torch.allclose(sa, sb, atol=1e-5))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_all_model_variants_and_iso_parameter_merged_cloud(self) -> None:
        torch.manual_seed(42)
        B = 6
        tpc = torch.randn(B, 512, 3) * 0.05
        cpc = torch.randn(B, 192, 3) * 0.16
        cm = (torch.rand(B, 192) > 0.35).float()
        cm[0] = 0.0
        act = torch.randn(B, 14)
        phi = torch.rand(B, 5)
        tau = torch.randn(B, 16)
        bel = torch.rand(B, 5)
        sig = torch.rand(B, 5) * 0.2
        am = torch.ones(B, 5)
        r5 = (torch.rand(B, 5) > 0.6).float()
        vis = torch.rand(B, 24)

        p_counts = {}
        for name, kw in [
            ("dual_256", dict(d_model=256, geometry_mode="dual_stream", vis_rgb_dim=0)),
            ("dual_384", dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0)),
            ("merged_384", dict(d_model=384, geometry_mode="merged_cloud", vis_rgb_dim=0)),
            ("target_only_384", dict(d_model=384, geometry_mode="target_only", vis_rgb_dim=0)),
            ("unit_sphere_384", dict(d_model=384, geometry_mode="unit_sphere", vis_rgb_dim=0)),
            ("entangled_384", dict(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=24)),
        ]:
            m = BiContactOpenWorldModel(**kw)
            p_counts[name] = count_parameters(m)
            out = m.forward_all(tpc, cpc, cm, act, phi, tau, bel, sig, vis_rgb=(vis if kw["vis_rgb_dim"] > 0 else None))
            self.assertEqual(tuple(out["tau_pred"].shape), (B, 16))
            self.assertEqual(tuple(out["phi_mean"].shape), (B, 5))
            self.assertEqual(tuple(out["risk_logits"].shape), (B, 5))
            loss, _ = compute_openworld_multitask_loss(out, phi, am, tau, r5)
            loss.backward()
            self.assertTrue(bool(torch.isfinite(loss)))

        rel_diff = abs(p_counts["dual_384"] - p_counts["merged_384"]) / p_counts["dual_384"]
        self.assertLess(rel_diff, 0.12)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_zero_rgb_exact_structural_invariance(self) -> None:
        torch.manual_seed(7)
        m = BiContactOpenWorldModel(d_model=128, geometry_mode="dual_stream", vis_rgb_dim=0).eval()
        tpc = torch.randn(4, 128, 3) * 0.05
        cpc = torch.randn(4, 64, 3) * 0.15
        cm = torch.ones(4, 64)
        act = torch.randn(4, 14)
        tau = torch.randn(4, 16)
        bel = torch.rand(4, 5)
        sig = torch.full((4, 5), 0.1)

        with torch.no_grad():
            pm1, ps1 = m.infer_inverse(tpc, cpc, cm, act, tau, vis_rgb=torch.zeros(4, 24))
            pm2, ps2 = m.infer_inverse(tpc, cpc, cm, act, tau, vis_rgb=torch.ones(4, 24))
            r1 = m.predict_risk(tpc, cpc, cm, act, bel, sig, vis_rgb=torch.zeros(4, 24))
            r2 = m.predict_risk(tpc, cpc, cm, act, bel, sig, vis_rgb=torch.ones(4, 24))
        self.assertTrue(torch.equal(pm1, pm2))
        self.assertTrue(torch.equal(ps1, ps2))
        self.assertTrue(torch.equal(r1, r2))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_ablation_action_bypass_strictly_closed(self) -> None:
        torch.manual_seed(9)
        tpc = torch.randn(4, 128, 3) * 0.05
        cpc = torch.randn(4, 64, 3) * 0.15
        cm = torch.ones(4, 64)
        act_a = torch.randn(4, 14)
        act_b = act_a.clone()
        act_b[:, 11:13] += 3.0

        m_to = BiContactOpenWorldModel(d_model=128, geometry_mode="target_only", vis_rgb_dim=0).eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(m_to.encode(tpc, cpc, cm, act_a), m_to.encode(tpc, cpc, cm, act_b)))

        act_c = act_a.clone()
        act_c[:, 10:13] += 3.0
        m_us = BiContactOpenWorldModel(d_model=128, geometry_mode="unit_sphere", vis_rgb_dim=0).eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(m_us.encode(tpc, cpc, cm, act_a), m_us.encode(tpc, cpc, cm, act_c)))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_pure2d_strict_zero_3d_invariance_and_capacity(self) -> None:
        torch.manual_seed(11)
        m2d = BiContactOpenWorldModel(d_model=384, geometry_mode="rgb_only_2d", vis_rgb_dim=2048).eval()
        m3d = BiContactOpenWorldModel(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0).eval()
        p2d = count_parameters(m2d)
        p3d = count_parameters(m3d)
        # Pure-2D must be capacity-matched (~5.2-6.0M vs 5.17M Zero-RGB, never under-parameterized!)
        self.assertGreaterEqual(p2d, p3d)
        self.assertLessEqual(p2d, int(p3d * 1.25))

        tpc_a = torch.randn(4, 128, 3) * 0.05
        cpc_a = torch.randn(4, 64, 3) * 0.15
        cm_a = torch.ones(4, 64)
        tpc_b = torch.randn(4, 128, 3) * 50.0
        cpc_b = torch.randn(4, 64, 3) * 50.0
        cm_b = torch.zeros(4, 64)
        act_a = torch.randn(4, 14)
        act_b = act_a.clone()
        act_b[:, 10:13] += 5.0
        vis = torch.randn(4, 2048)
        tau = torch.randn(4, 16)
        bel = torch.rand(4, 5)
        sig = torch.full((4, 5), 0.15)

        with torch.no_grad():
            h1 = m2d.encode(tpc_a, cpc_a, cm_a, act_a, vis_rgb=vis)
            h2 = m2d.encode(tpc_b, cpc_b, cm_b, act_b, vis_rgb=vis)
            pm1, ps1 = m2d.infer_inverse(tpc_a, cpc_a, cm_a, act_a, tau, vis_rgb=vis)
            pm2, ps2 = m2d.infer_inverse(tpc_b, cpc_b, cm_b, act_b, tau, vis_rgb=vis)
            r1 = m2d.predict_risk(tpc_a, cpc_a, cm_a, act_a, bel, sig, vis_rgb=vis)
            r2 = m2d.predict_risk(tpc_b, cpc_b, cm_b, act_b, bel, sig, vis_rgb=vis)
        self.assertTrue(torch.equal(h1, h2))
        self.assertTrue(torch.equal(pm1, pm2))
        self.assertTrue(torch.equal(ps1, ps2))
        self.assertTrue(torch.equal(r1, r2))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for neural model tests")
    def test_spatial2d_tokens_zero_3d_invariance_and_layout_sensitivity(self) -> None:
        torch.manual_seed(13)
        m_sp = BiContactOpenWorldModel(
            d_model=384, geometry_mode="spatial_2d_tokens", vis_rgb_dim=1024, vis_num_tokens=65
        ).eval()
        m3d = BiContactOpenWorldModel(d_model=384, geometry_mode="dual_stream", vis_rgb_dim=0).eval()
        p_sp = count_parameters(m_sp)
        p3d = count_parameters(m3d)
        # Strictly iso-parameter (~5.2M vs 5.17M Zero-RGB!)
        self.assertGreaterEqual(p_sp, int(p3d * 0.90))
        self.assertLessEqual(p_sp, int(p3d * 1.25))

        tpc_a = torch.randn(3, 128, 3) * 0.05
        cpc_a = torch.randn(3, 64, 3) * 0.15
        cm_a = torch.ones(3, 64)
        tpc_b = torch.randn(3, 128, 3) * 50.0
        cpc_b = torch.randn(3, 64, 3) * 50.0
        cm_b = torch.zeros(3, 64)
        act_a = torch.randn(3, 14)
        act_b = act_a.clone()
        act_b[:, 10:13] += 4.0
        tok_a = torch.randn(3, 65, 1024)
        tok_perm = tok_a.clone()
        # Swap top-left and bottom-right spatial patches -> must change output!
        tok_perm[:, 1:33, :] = tok_a[:, 33:65, :]
        tok_perm[:, 33:65, :] = tok_a[:, 1:33, :]

        with torch.no_grad():
            h1 = m_sp.encode(tpc_a, cpc_a, cm_a, act_a, vis_rgb=tok_a)
            h2 = m_sp.encode(tpc_b, cpc_b, cm_b, act_b, vis_rgb=tok_a)
            h_sw = m_sp.encode(tpc_a, cpc_a, cm_a, act_a, vis_rgb=tok_perm)
        self.assertTrue(torch.equal(h1, h2))
        self.assertFalse(torch.allclose(h1, h_sw, atol=1e-4))

    @unittest.skipUnless(HAS_MUJOCO, "MuJoCo env required for archetype geometry tests")
    def test_all_52_procedural_and_articulated_archetypes(self) -> None:
        self.assertEqual(len(PROC_RIGID_SEEN), 24)
        self.assertEqual(len(PROC_RIGID_OOD), 12)
        self.assertEqual(len(PROC_ART_SEEN), 10)
        self.assertEqual(len(PROC_ART_OOD), 6)
        self.assertTrue(set(PROC_RIGID_SEEN).isdisjoint(set(PROC_RIGID_OOD)))
        self.assertTrue(set(PROC_ART_SEEN).isdisjoint(set(PROC_ART_OOD)))

        rng = np.random.default_rng(123)
        for aid in PROC_RIGID_SEEN + PROC_RIGID_OOD:
            prims, g_xyz, g_yaw, g_w = _build_proc_rigid_primitives(aid, rng)
            self.assertGreaterEqual(len(prims), 1)
            self.assertTrue(0.015 <= g_w <= 0.072)
            pts, nrms = _sample_primitives_surface(prims, 256, rng)
            self.assertEqual(pts.shape, (256, 3))
            self.assertTrue(bool(np.all(np.isfinite(pts)) and np.all(np.isfinite(nrms))))

        tpc = rng.normal(0, 0.03, size=(512, 3)).astype(np.float32)
        cpc = rng.normal(0.15, 0.02, size=(192, 3)).astype(np.float32)
        cm = np.ones(192, dtype=np.float32)
        ca, cmin = compute_geometric_clearances(tpc, cpc, cm, 0.0)
        self.assertTrue(0.0 <= ca <= 1.0 and 0.0 <= cmin <= 1.0)
        a14 = encode_action14("full_lift", 0.6, 0.5, 0.85, 0.0, 0.055, ca, cmin, False)
        self.assertEqual(a14.shape, (14,))
        self.assertTrue(bool(np.all(np.isfinite(a14))))

    def test_openworld_verified_json_integrity(self) -> None:
        res_dir = REPO_ROOT / "results"
        sc_p = res_dir / "openworld_10x_scaling_and_ablations.json"
        if sc_p.exists():
            sc = json.loads(sc_p.read_text(encoding="utf-8"))
            self.assertEqual(len(sc["runs"]), 16)
            self.assertEqual(sc["n_train_total"], 210000)
            self.assertEqual(sc["runs"]["bicontact_210k_dual384"]["intervention_1_texture_swap"]["ood_ycb"]["risk_drift_abs"], 0.0)
        cl_p = res_dir / "openworld_clutter_closed_loop.json"
        if cl_p.exists():
            cl = json.loads(cl_p.read_text(encoding="utf-8"))
            self.assertEqual(cl["n_logged_episodes"], 13700)
            self.assertEqual(cl["suites"]["paired_texture_swap"]["bicontact_10x_ours"]["full_swap_action_flip"]["mean"], 0.0)
            self.assertTrue(cl["suites"]["domain_shift_16anchor_openworld"]["asset_disjoint_verified"])
        p2d_p = res_dir / "real_image_48k_pure2d_ablation.json"
        if p2d_p.exists():
            p2d = json.loads(p2d_p.read_text(encoding="utf-8"))
            self.assertEqual(len(p2d["offline_pure2d_runs"]), 4)
            self.assertEqual(p2d["suite_b1_material_swap"]["bicontact_zero_rgb_voi"]["dark_vs_light"]["any_action_flip_pct"], 0.0)
            self.assertGreater(p2d["suite_a_pnp"]["bicontact_zero_rgb_voi"]["success_pct"], p2d["suite_a_pnp"]["pure2d_dinov2_native_dr"]["success_pct"])
        sp2d_p = res_dir / "real_image_48k_spatial2d_fair.json"
        if sp2d_p.exists():
            sp2d = json.loads(sp2d_p.read_text(encoding="utf-8"))
            self.assertEqual(len(sp2d["offline_runs"]), 6)
            self.assertEqual(sp2d["suite_b1_material_swap"]["bicontact_zero_rgb_voi"]["dark_vs_light"]["any_action_flip_pct"], 0.0)
            self.assertGreater(sp2d["suite_a_pnp"]["bicontact_zero_rgb_voi"]["success_pct"], sp2d["suite_a_pnp"]["e2e_sp2d_dino_last2_dr_s42"]["success_pct"])
            self.assertGreater(sp2d["suite_a_pnp"]["bicontact_zero_rgb_voi"]["success_pct"], sp2d["suite_a_pnp"]["e2e_sp2d_r50_s34_dr_s42"]["success_pct"])
            self.assertIn("bicontact_zero_rgb_always", sp2d["suite_b2_physics_twins"])


if __name__ == "__main__":
    unittest.main()
