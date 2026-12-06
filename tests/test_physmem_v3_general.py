"""Unit tests for PhysMem v3 domain-agnostic open channels, neural latents, and generic predicates."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.belief import (
    AliasingGroupBelief,
    CausalMutation,
    ChannelCoupling,
    ChannelDecayPolicy,
    ContactObservation,
    DomainProfile,
    Gaussian1D,
    GaussianDiag,
    PhysicalEntity,
    PhysMemError,
    PhysMemoryStore,
    PreconditionEngine,
)

G = Gaussian1D


class OpenChannelAndLatentUnitTests(unittest.TestCase):
    def test_gaussian_diag_wilson_hilferty_calibration_across_dimensions(self):
        rng = np.random.default_rng(12345)
        for dim in (1, 8, 16, 32):
            prior = GaussianDiag(tuple([0.0] * dim), tuple([1.0] * dim))
            false_vetoes = 0
            trials = 400
            for _ in range(trials):
                sample = tuple(float(x) for x in rng.normal(0.0, math.sqrt(2.0), size=dim))
                obs = GaussianDiag(sample, tuple([1.0] * dim))
                if prior.mahalanobis_distance(obs) > 3.0:
                    false_vetoes += 1
            # Equivalent 1D z-score keeps false veto rate tiny (< 2%) even at D=32.
            self.assertLess(false_vetoes / trials, 0.02, f"Too many false vetoes at D={dim}")

            # Genuine shift (>3.5 sigma in combined std sqrt(2)) is cleanly vetoed > 3.0.
            shifted = GaussianDiag(tuple([5.0] * dim), tuple([1.0] * dim))
            self.assertGreater(prior.mahalanobis_distance(shifted), 3.0)

        # Coordinate-wise fusion reduces uncertainty and matches exact 1D fusion.
        a = GaussianDiag((1.0, -2.0), (0.5, 0.4))
        b = GaussianDiag((1.4, -1.6), (0.5, 0.2))
        fused = a.fuse(b)
        self.assertAlmostEqual(fused.mean[0], 1.2)
        self.assertAlmostEqual(fused.std[0], 0.5 / math.sqrt(2.0))
        self.assertAlmostEqual(fused.mean[1], G(-2.0, 0.4).fuse(G(-1.6, 0.2)).mean)

    def test_open_channel_couplings_negative_thermal_softening_and_contact_residual(self):
        wax = PhysicalEntity.open_domain(
            "wax_block",
            intrinsic_channels={"stiffness": G(90.0, 3.0)},
            extrinsic_channels={"delta_temp_c": G(0.0, 0.5)},
            channel_couplings=[ChannelCoupling("delta_temp_c", "stiffness", -1.2, "extrinsic")],
            channel_decays={
                "delta_temp_c": ChannelDecayPolicy("reset_to_prior", reset_prior=G(0.0, 1.0)),
                "stiffness": ChannelDecayPolicy("persist"),
            },
        )
        store = PhysMemoryStore([wax])
        checks = PreconditionEngine(store)
        checks.register_channel_limit("firm_enough", "wax_block", "stiffness", G(60.0, 1.0), upper_bound=False)
        self.assertEqual(checks.evaluate("firm_enough").status, "VALID")

        # Heating by +35 C softens wax stiffness from 90 -> 48 N/m without touching intrinsic stiffness.
        store.apply_mutations([
            CausalMutation("SHIFT_CHANNEL", {
                "entity_id": "wax_block", "channel": "delta_temp_c", "delta": G(35.0, 1.0),
            }),
        ])
        self.assertAlmostEqual(store.get_entity("wax_block").effective_channel("stiffness").mean, 48.0)
        self.assertEqual(checks.evaluate("firm_enough").status, "INVALID")

        # Contact measurement while hot recovers intrinsic stiffness residual cleanly.
        expected_fused = G(90.0, 3.0).fuse(
            G(49.0, 1.5).subtract_independent(G(35.0, math.hypot(0.5, 1.0)).scale(-1.2), min_mean=None),
        )
        store.relocalize_track(
            "wax_block", ContactObservation(measured_channels={"stiffness": G(49.0, 1.5)}),
        )
        self.assertAlmostEqual(
            store.get_entity("wax_block").intrinsic_channels["stiffness"].mean,
            expected_fused.mean, places=6,
        )

        # Overnight cooling resets delta_temp_c back to 0 -> wax returns to firm!
        store.apply_mutations([CausalMutation("SESSION_BOUNDARY", {})])
        self.assertAlmostEqual(
            store.get_entity("wax_block").effective_channel("stiffness").mean,
            expected_fused.mean, places=6,
        )
        self.assertEqual(checks.evaluate("firm_enough").status, "VALID")

    def test_universal_compose_link_and_transfer_channel(self):
        cart = PhysicalEntity.open_domain(
            "cart",
            persistence="fixture",
            intrinsic_channels={"mass": G(6.0, 0.2), "rolling_resistance_n": G(8.0, 0.5)},
            extrinsic_channels={"mass": G(0.0, 0.05)},
            channel_couplings=[ChannelCoupling("mass", "rolling_resistance_n", 0.5, "extrinsic")],
        )
        crate = PhysicalEntity.open_domain("crate_1", intrinsic_channels={"mass": G(14.0, 0.3)})
        vial_a = PhysicalEntity.open_domain("vial_a", extrinsic_channels={"volume_ml": G(100.0, 1.0)})
        vial_b = PhysicalEntity.open_domain("vial_b", extrinsic_channels={"volume_ml": G(20.0, 1.0)})
        store = PhysMemoryStore([cart, crate, vial_a, vial_b])

        store.apply_mutations([
            CausalMutation("COMPOSE_LINK", {"parent_id": "cart", "child_id": "crate_1", "channel_map": {"mass": "mass"}}),
        ])
        self.assertAlmostEqual(store.get_entity("cart").effective_channel("mass").mean, 20.0)
        self.assertAlmostEqual(store.get_entity("cart").effective_channel("rolling_resistance_n").mean, 15.0)
        with self.assertRaises(PhysMemError):
            store.apply_mutations([CausalMutation("COMPOSE_LINK", {"parent_id": "crate_1", "child_id": "cart"})])

        store.apply_mutations([
            CausalMutation("DECOMPOSE_LINK", {"parent_id": "cart", "child_id": "crate_1", "channel_map": {"mass": "mass"}}),
        ])
        self.assertAlmostEqual(store.get_entity("cart").effective_channel("rolling_resistance_n").mean, 8.0)

        store.apply_mutations([
            CausalMutation("TRANSFER_CHANNEL", {
                "src_id": "vial_a", "dst_id": "vial_b", "channel": "volume_ml",
                "fraction": 0.4, "fraction_sigma": 0.05,
            }),
        ])
        self.assertAlmostEqual(store.get_entity("vial_a").effective_channel("volume_ml").mean, 60.0)
        self.assertAlmostEqual(store.get_entity("vial_b").effective_channel("volume_ml").mean, 60.0)

    def test_pure_unnamed_neural_latent_aliasing_conflict_and_json_v3_roundtrip(self):
        lat_a = GaussianDiag((2.0, -1.5, 1.8, -2.0, 1.2, 0.9, -1.7, 2.1), tuple([0.25] * 8))
        lat_b = GaussianDiag((-2.0, 1.5, -1.8, 2.0, -1.2, -0.9, 1.7, -2.1), tuple([0.25] * 8))
        store = PhysMemoryStore(
            [
                PhysicalEntity.open_domain("mystery_A", alias_group="myst", latent_signature=lat_a),
                PhysicalEntity.open_domain("mystery_B", alias_group="myst", latent_signature=lat_b),
            ],
            [AliasingGroupBelief("myst", ["T1", "T2"], ["mystery_A", "mystery_B"])],
        )
        checks = PreconditionEngine(store)
        checks.register_action_safe("safe_T1", "T1", latent_aliasing_thresh=0.5)
        store.apply_mutations([
            CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "myst", "track_confidence": 0.0}),
        ])
        b1 = store.marginal_belief("T1")
        # Identical default shell mass, yet multimodal & ambiguous purely via 8D neural latent!
        self.assertEqual(b1.mass_std_aliasing, 0.0)
        self.assertTrue(b1.is_multimodal)
        self.assertTrue(b1.is_ambiguous)
        self.assertEqual(checks.evaluate("safe_T1").status, "UNCERTAIN")

        # 1 neural contact observation resolves both T1 and T2!
        res = store.relocalize_track("T1", ContactObservation(measured_latent=lat_a))
        self.assertEqual(res.status, "ACCEPTED")
        self.assertEqual(res.matched_entity_id, "mystery_A")
        self.assertEqual(res.resolved_other_tracks, {"T2": "mystery_B"})
        self.assertEqual(checks.evaluate("safe_T1").status, "VALID")

        # JSON v3 round-trip preserves exact open channels & latent_signature deterministically.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "v3_latent.json"
            store.save_json(path)
            raw = json.loads(path.read_text())
            self.assertEqual(raw["schema_version"], 3)
            restored = PhysMemoryStore.load_json(path)
            before_text = path.read_text()
            restored.save_json(path)
            self.assertEqual(path.read_text(), before_text)
            self.assertEqual(restored.get_entity("mystery_A").latent_signature, store.get_entity("mystery_A").latent_signature)

    def test_domain_profile_scales_vla_and_cards_to_warehouse_and_micro_pcb(self):
        warehouse_profile = DomainProfile(
            name="warehouse_20kg",
            primary_channel="mass",
            tier_thresholds=(5.0, 12.0),
            tier_labels=("LIGHT_TOTE", "MED_TOTE", "CRANE_HEAVY"),
            uncertainty_tiers=(0.5, 1.5),
            probe_sigma_thresh=1.2,
            channel_ranges={"mass": (0.0, 25.0)},
            safe_probe_effort=0.30,
            safe_probe_force_n=25.0,
        )
        tote = PhysicalEntity.open_domain("tote_1", intrinsic_channels={"mass": G(18.5, 0.4)})
        store = PhysMemoryStore([tote])
        card = store.get_vlm_cards(["tote_1"], profile=warehouse_profile)[0]
        self.assertEqual(card["primary_tier"], "CRANE_HEAVY")
        self.assertEqual(card["uncertainty_tier"], "LOW")
        vla = store.export_dual_format_vla("tote_1", profile=warehouse_profile)
        self.assertEqual(vla["execution_mode"], "DIRECT")
        self.assertAlmostEqual(vla["normalized_vector"][0], round(18.5 / 25.0, 4))
        self.assertIn("profile=warehouse_20kg", vla["structured_text"])

    def test_24_scenario_ood_benchmark_smoke_passes_all_domains(self):
        from scripts.run_physmem_v3_ood_benchmark import SCENARIOS, run_benchmark

        self.assertGreaterEqual(len(SCENARIOS), 24)
        report = run_benchmark(seeds=1, episodes_per_seed=3)
        self.assertGreaterEqual(report["overall"]["physmem_v3"]["mean_success_rate"], 0.98)
        self.assertGreater(report["overall"]["physmem_v3_probe_reduction_vs_always_probe_pct"], 40.0)
        for row in report["scenarios"]:
            self.assertGreaterEqual(
                row["policies"]["physmem_v3"]["success_rate"], 0.95,
                f"OOD scenario {row['scenario_id']} regressed",
            )


if __name__ == "__main__":
    unittest.main()
