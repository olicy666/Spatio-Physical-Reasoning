"""Numerical and end-to-end checks for the PhysMem engine."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np

from src.belief import (
    EXACT_MAX_K,
    SINKHORN_MAX_K,
    AliasingGroupBelief,
    CausalMutation,
    ContactObservation,
    ExtrinsicState,
    Gaussian1D,
    GaussianMixture1D,
    IntrinsicCore,
    MutationReceipt,
    PhysicalEntity,
    PhysMemError,
    PhysMemoryStore,
    PreconditionEngine,
)

G = Gaussian1D


def entity(
    name: str,
    mass: float,
    *,
    kind: Literal["fixture", "container", "rigid_payload"] = "rigid_payload",
    group: str = "",
    load: float = 5.0,
    damping: float | None = None,
    content: float = 0.0,
    spill: float = 0.0,
) -> PhysicalEntity:
    return PhysicalEntity(
        name, name, group, kind,
        IntrinsicCore(G(mass, 0.02), G(0.42, 0.04), G(load, 0.2), None if damping is None else G(damping, 0.8)),
        ExtrinsicState(content_mass=G(content, 0.01), spill_hazard=spill),
    )


def mutate(store: PhysMemoryStore, op: str, **params) -> MutationReceipt:
    return store.apply_mutations([CausalMutation(op, params)])


def cup_store(*, fill: bool = True) -> PhysMemoryStore:
    store = PhysMemoryStore(
        [
            entity("cup_A", 0.17, kind="container", group="cups"),
            entity("cup_B", 0.17, kind="container", group="cups"),
            entity("steel", 0.78),
            entity("fragile_box", 0.20),
        ],
        [AliasingGroupBelief("cups", ["track_1", "track_2"], ["cup_A", "cup_B"])],
    )
    if fill:
        mutate(store, "FILL", dst_id="cup_A", src_id="steel")
    return store


def stack_checks(store: PhysMemoryStore) -> PreconditionEngine:
    engine = PreconditionEngine(store)
    engine.register_stack_safe("stack_1", "track_1", "fragile_box")
    engine.register_stack_safe("stack_2", "track_2", "fragile_box")
    return engine


class GaussianTests(unittest.TestCase):
    def test_gaussian_arithmetic_and_precision(self):
        first, second = G(2.0, 3.0), G(4.0, 4.0)
        self.assertEqual(first.variance, 9.0)
        self.assertAlmostEqual(first.precision, 1 / 9)
        self.assertEqual(first.add_independent(second), G(6.0, 5.0))
        self.assertEqual(first.subtract_independent(second), G(0.0, 5.0))
        self.assertEqual(first.subtract_independent(second, -3.0), G(-2.0, 5.0))
        self.assertEqual(first.scale(-2.0, 8.0), G(-4.0, 10.0))
        self.assertEqual(first.scale(0.0, 0.1), G(0.0, 0.1))
        fused = first.fuse(second)
        self.assertAlmostEqual(fused.mean, 68 / 25)
        self.assertAlmostEqual(fused.std, 12 / 5)
        self.assertEqual(fused, second.fuse(first))
        self.assertAlmostEqual(fused.precision, first.precision + second.precision)

    def test_probability_distance_and_likelihood(self):
        first = G(2.0, 3.0)
        self.assertAlmostEqual(first.prob_leq(G(7.0, 4.0)), 0.8413447460685429)
        self.assertAlmostEqual(first.prob_leq(G(-3.0, 4.0)), 0.15865525393145707)
        self.assertEqual(first.prob_leq(G(2.0, 4.0)), 0.5)
        self.assertEqual(first.mahalanobis_distance(G(7.0, 4.0)), 1.0)
        self.assertAlmostEqual(first.log_marginal_likelihood(G(7.0, 4.0)), -0.5 * (math.log(50 * math.pi) + 1))
        self.assertAlmostEqual(G(-1e308, 1e308).mahalanobis_distance(G(1e308, 1e308)), math.sqrt(2))
        self.assertEqual(G(0.0, 1e-200).fuse(G(1.0, 1e200)), G(0.0, 1e-200))

    def test_validation_and_factorization(self):
        for mean, std in ((math.nan, 1.0), (math.inf, 1.0), (0.0, math.inf), (0.0, 0.0), (0.0, -1.0)):
            with self.subTest(mean=mean, std=std), self.assertRaises(PhysMemError):
                G(mean, std)
        with self.assertRaises(PhysMemError):
            G(2.0, 3.0).scale(0.0)
        with self.assertRaises(PhysMemError):
            G(2.0, 3.0).scale(1.0, -0.1)
        with self.assertRaises(PhysMemError):
            ExtrinsicState(spill_hazard=1.1)
        drawer = entity("drawer", 0.35, kind="fixture", damping=5.0, content=0.43)
        self.assertAlmostEqual(drawer.effective_mass.mean, 0.78)
        self.assertAlmostEqual(drawer.effective_mass.std, math.hypot(0.02, 0.01))
        self.assertEqual(drawer.mass_tier, "HEAVY")
        self.assertIsNotNone(drawer.effective_damping)
        self.assertAlmostEqual(drawer.effective_damping.mean, 6.72)
        self.assertAlmostEqual(drawer.effective_damping.std, math.hypot(0.8, 0.04))
        drawer.rail_load_coupling = 0
        self.assertEqual(drawer.effective_damping, drawer.intrinsic.joint_damping)
        self.assertEqual(entity("payload", 0.35).mass_tier, "MEDIUM")
        self.assertIsNone(entity("payload", 0.35).effective_damping)


class AliasingTests(unittest.TestCase):
    def test_size_and_bijection_validation(self):
        for tracks, entities in (
            ([], []),
            (["a"], ["x", "y"]),
            (["a", "a"], ["x", "y"]),
            (["a", "b"], ["x", "x"]),
            ([f"t{i}" for i in range(SINKHORN_MAX_K + 1)], [f"e{i}" for i in range(SINKHORN_MAX_K + 1)]),
        ):
            with self.subTest(tracks=tracks, entities=entities), self.assertRaises(PhysMemError):
                AliasingGroupBelief("objects", tracks, entities)
        with self.assertRaises(PhysMemError):
            AliasingGroupBelief(
                "objects", list("abcdefg"), list("tuvwxyz"), inference_mode="exact",
            )
        auto_large = AliasingGroupBelief("objects", list("abcdefg"), list("tuvwxyz"))
        self.assertEqual(auto_large.inference_mode, "sinkhorn")
        self.assertEqual(EXACT_MAX_K, 6)
        for weights in ([0.2, 0.2], [-1.0, 2.0], [math.nan, 0.0], [1.0]):
            with self.subTest(weights=weights), self.assertRaises(PhysMemError):
                AliasingGroupBelief("objects", ["a", "b"], ["x", "y"], weights)
        group = AliasingGroupBelief("objects", ["a", "b"], ["x", "y"])
        for mapping in ({"a": "b"}, {"a": "b", "b": "b"}, {"a": "a", "b": "c"}):
            with self.assertRaises(PhysMemError):
                group.apply_swap_or_occlusion(1.0, mapping)
        with self.assertRaises(PhysMemError):
            group.apply_swap_or_occlusion(math.nan)
        np.testing.assert_array_equal(group.perm_probs, [1.0, 0.0])

    def test_transport_then_mix_preserves_distribution(self):
        weights = np.array([1, 2, 3, 4, 5, 6], dtype=float) / 21
        group = AliasingGroupBelief("objects", ["a", "b", "c"], ["x", "y", "z"], weights)
        matrix = group.association_matrix()
        cycle = {"a": "b", "b": "c", "c": "a"}
        group.apply_swap_or_occlusion(1.0, cycle)
        np.testing.assert_array_equal(sorted(group.perm_probs), sorted(weights))
        np.testing.assert_allclose(group.association_matrix(), matrix[[2, 0, 1]])
        group.apply_swap_or_occlusion(0.6, {"a": "c", "b": "a", "c": "b"})
        np.testing.assert_allclose(group.perm_probs, 0.6 * weights + 0.4 / 6)
        np.testing.assert_allclose(group.association_matrix(), 0.6 * matrix + 0.4 / 3)

    def test_max_size_is_doubly_stochastic(self):
        group = AliasingGroupBelief("objects", list("abcdef"), list("uvwxyz"))
        self.assertEqual(len(group.permutations), 720)
        group.apply_swap_or_occlusion(0)
        np.testing.assert_allclose(group.association_matrix(), np.full((6, 6), 1 / 6))
        for axis in (0, 1):
            np.testing.assert_allclose(group.association_matrix().sum(axis=axis), np.ones(6))
        self.assertAlmostEqual(float(group.perm_probs.sum()), 1.0)

    def test_total_variance_and_expected_spill_all_marginals(self):
        first = entity("first", 0.20, kind="fixture", group="paired", load=2.0, damping=2.0, spill=0.2)
        second = entity("second", 0.80, kind="fixture", group="paired", load=6.0, damping=6.0, spill=0.6)
        first.intrinsic.friction = G(0.3, 0.05)
        second.intrinsic.friction = G(0.7, 0.10)
        first.extrinsic.com_offset_z = G(-0.1, 0.05)
        second.extrinsic.com_offset_z = G(0.2, 0.15)
        group = AliasingGroupBelief("paired", ["a", "b"], ["first", "second"], [0.25, 0.75])
        marginal = group.marginal_belief("a", {"first": first, "second": second})
        pairs = (
            (marginal.mass, first.effective_mass, second.effective_mass),
            (marginal.friction, first.intrinsic.friction, second.intrinsic.friction),
            (marginal.load_limit_n, first.intrinsic.load_limit_n, second.intrinsic.load_limit_n),
            (marginal.com_offset_z, first.extrinsic.com_offset_z, second.extrinsic.com_offset_z),
            (marginal.damping, first.effective_damping, second.effective_damping),
        )
        for output, left, right in pairs:
            self.assertIsNotNone(output)
            expected_mean = 0.25 * left.mean + 0.75 * right.mean
            expected_variance = 0.25 * left.variance + 0.75 * right.variance + 0.25 * 0.75 * (left.mean - right.mean) ** 2
            self.assertAlmostEqual(output.mean, expected_mean)
            self.assertAlmostEqual(output.variance, expected_variance)
        self.assertAlmostEqual(marginal.mass_std_within, first.effective_mass.std)
        self.assertAlmostEqual(marginal.mass_std_aliasing, math.sqrt(0.25 * 0.75) * 0.60)
        self.assertAlmostEqual(marginal.spill_hazard, 0.50)
        self.assertEqual(marginal.entity_probs, {"first": 0.25, "second": 0.75})
        self.assertEqual(marginal.top_entity_id, "second")
        self.assertTrue(marginal.is_ambiguous)

    def test_a1_tracked_swap_without_probes(self):
        store = cup_store()
        checks = stack_checks(store)
        self.assertAlmostEqual(store.get_entity("cup_A").effective_mass.mean, 0.95)
        self.assertEqual(store.get_entity("cup_A").extrinsic.contains, ["steel"])
        self.assertEqual(store.get_entity("cup_A").evidence_level, 2)
        self.assertFalse(store.get_entity("cup_A").admitted_to_persistent)
        mutate(
            store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=1.0,
            track_permutation={"track_1": "track_2", "track_2": "track_1"},
        )
        first, second = [store.marginal_belief(track) for track in ("track_1", "track_2")]
        self.assertEqual((first.top_entity_id, second.top_entity_id), ("cup_B", "cup_A"))
        self.assertEqual((first.mass_std_aliasing, second.mass_std_aliasing), (0.0, 0.0))
        self.assertEqual(checks.evaluate("stack_1").status, "VALID")
        self.assertEqual(checks.evaluate("stack_2").status, "INVALID")
        self.assertEqual([result for receipt in store.audit_log for result in receipt.results], [])

    def test_identical_empty_cups_remain_physically_unambiguous(self):
        store = cup_store(fill=False)
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        checks = stack_checks(store)
        for index in (1, 2):
            belief = store.marginal_belief(f"track_{index}")
            self.assertEqual(belief.entity_probs, {"cup_A": 0.5, "cup_B": 0.5})
            self.assertEqual(belief.mass_std_aliasing, 0.0)
            self.assertFalse(belief.is_ambiguous)
            self.assertEqual(checks.evaluate(f"stack_{index}").status, "VALID")
        self.assertEqual(store.audit_log[0].results, [])

    def test_a2_and_a3_mutual_exclusion_then_secret_refill(self):
        store = cup_store()
        checks = stack_checks(store)
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        belief = store.marginal_belief("track_1")
        self.assertAlmostEqual(belief.mass_std_aliasing, 0.39)
        self.assertTrue(belief.is_ambiguous)
        self.assertEqual(checks.evaluate("stack_1").status, "UNCERTAIN")
        self.assertEqual(checks.evaluate("stack_2").status, "UNCERTAIN")
        heavy = ContactObservation(measured_mass=G(0.95, 0.02))
        receipt = mutate(store, "RECORD_CONTACT_MEASUREMENT", track_id="track_1", obs=heavy)
        first = receipt.results[0]
        self.assertEqual(first.status, "ACCEPTED")
        self.assertEqual(first.matched_entity_id, "cup_A")
        self.assertEqual(first.log_margin, math.inf)
        self.assertEqual(first.top_prob, 1.0)
        self.assertEqual(first.vetoed_entity_ids, ["cup_B"])
        self.assertEqual(first.resolved_other_tracks, {"track_2": "cup_B"})
        np.testing.assert_array_equal(store.get_aliasing_group("cups").perm_probs, [1.0, 0.0])
        self.assertTrue(store.get_entity("cup_A").admitted_to_persistent)
        self.assertFalse(store.get_entity("cup_B").admitted_to_persistent)
        self.assertEqual(checks.evaluate("stack_2").status, "VALID")
        self.assertEqual(sum(len(entry.results) for entry in store.audit_log), 1)

        original_a = store.get_entity("cup_A")
        receipt = mutate(
            store, "RECORD_CONTACT_MEASUREMENT", track_id="track_2", obs=heavy, auto_override_on_stale=True,
        )
        conflict = receipt.results[0]
        self.assertEqual(conflict.status, "STALE_MEMORY_CONFLICT")
        self.assertIsNone(conflict.matched_entity_id)
        self.assertTrue(conflict.stale_override_triggered)
        self.assertEqual(conflict.vetoed_entity_ids, ["cup_B"])
        self.assertEqual(receipt.touched_entities, ["cup_B"])
        updated_b = store.get_entity("cup_B")
        self.assertAlmostEqual(updated_b.extrinsic.content_mass.mean, 0.78)
        self.assertAlmostEqual(updated_b.effective_mass.mean, 0.95)
        self.assertTrue(updated_b.admitted_to_persistent)
        self.assertEqual(updated_b.evidence_level, 4)
        self.assertIn("STALE_MEMORY_CONFLICT", updated_b.history_log[-1])
        self.assertEqual(store.get_entity("cup_A"), original_a)
        self.assertEqual(checks.evaluate("stack_2").status, "INVALID")
        self.assertEqual(store.marginal_belief("track_2").top_entity_id, "cup_B")

    def test_stale_conflict_respects_prior_cutoff_and_override_opt_in(self):
        store = cup_store()
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=1.0 - 1e-10)
        before = store.entities
        prior = store.get_aliasing_group("cups").perm_probs
        result = store.relocalize_track("track_2", ContactObservation(measured_mass=G(0.95, 0.02)))
        self.assertEqual(result.status, "STALE_MEMORY_CONFLICT")
        self.assertFalse(result.stale_override_triggered)
        self.assertEqual(store.entities, before)
        self.assertEqual(store.audit_log[-1].touched_entities, [])
        np.testing.assert_array_equal(store.get_aliasing_group("cups").perm_probs, prior)

    def test_noisy_measurement_updates_soft_posterior_without_admission(self):
        store = cup_store()
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        prior = store.entities
        measured = G(0.56, 0.25)
        result = store.relocalize_track("track_1", ContactObservation(measured_mass=measured), evidence_level=3)
        self.assertEqual(result.status, "AMBIGUOUS")
        self.assertIsNone(result.matched_entity_id)
        self.assertLess(result.log_margin, 1.5)
        self.assertEqual(result.vetoed_entity_ids, [])
        likelihoods = [math.exp(prior[name].effective_mass.log_marginal_likelihood(measured)) for name in ("cup_A", "cup_B")]
        np.testing.assert_allclose(
            store.get_aliasing_group("cups").perm_probs, np.array(likelihoods) / sum(likelihoods),
        )
        for name in ("cup_A", "cup_B"):
            current = store.get_entity(name)
            self.assertFalse(current.admitted_to_persistent)
            self.assertEqual(current.evidence_level, prior[name].evidence_level)
            self.assertEqual(current.extrinsic, prior[name].extrinsic)

    def test_custom_likelihood_and_multi_permutation_margin(self):
        store = PhysMemoryStore(
            [entity(label, 0.2, group="objects") for label in "xyz"],
            [AliasingGroupBelief("objects", list("abc"), list("xyz"))],
        )
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="objects", track_confidence=0)
        obs = ContactObservation(raw_payload={"identity": "x"})

        def likelihood(candidate, contact):
            self.assertEqual(contact.raw_payload, {"identity": "x"})
            matched = candidate.entity_id == contact.raw_payload["identity"]
            candidate.version = 99
            return -1e200, 0.0 if matched else 4.0

        result = store.relocalize_track("a", obs, likelihood_fn=likelihood)
        self.assertEqual(result.status, "AMBIGUOUS")
        self.assertEqual(result.top_prob, 1.0)
        self.assertEqual(result.log_margin, 0.0)
        self.assertEqual(result.vetoed_entity_ids, ["y", "z"])
        np.testing.assert_array_equal(store.get_aliasing_group("objects").perm_probs, [0.5, 0.5, 0, 0, 0, 0])
        self.assertEqual(store.get_entity("x").version, 3)
        self.assertFalse(store.get_entity("x").admitted_to_persistent)

    def test_gaussian_likelihood_combines_channels_and_fuses_residuals(self):
        fixture = entity("drawer", 0.2, kind="fixture", group="single", damping=4.0, content=0.4)
        store = PhysMemoryStore([fixture], [AliasingGroupBelief("single", ["track"], ["drawer"])])
        obs = ContactObservation(G(0.61, 0.04), G(5.8, 0.2), G(0.44, 0.05))
        expected = math.hypot(
            fixture.effective_mass.mahalanobis_distance(obs.measured_mass),
            fixture.effective_damping.mahalanobis_distance(obs.measured_damping),
            fixture.intrinsic.friction.mahalanobis_distance(obs.measured_friction),
        )
        result = store.relocalize_track("track", obs, evidence_level=3)
        self.assertEqual(result.status, "ACCEPTED")
        self.assertEqual(result.log_margin, math.inf)
        self.assertAlmostEqual(result.candidate_mahalanobis["drawer"], expected)
        updated = store.get_entity("drawer")
        damping_residual = obs.measured_damping.subtract_independent(fixture.extrinsic.content_mass.scale(4.0))
        self.assertEqual(updated.intrinsic.joint_damping, fixture.intrinsic.joint_damping.fuse(damping_residual))
        self.assertEqual(updated.intrinsic.friction, fixture.intrinsic.friction.fuse(obs.measured_friction))
        self.assertEqual(updated.evidence_level, 3)
        self.assertTrue(updated.admitted_to_persistent)
        stale = store.relocalize_track("track", ContactObservation(measured_mass=G(1.0, 0.01)))
        self.assertEqual(stale.status, "STALE_MEMORY_CONFLICT")
        self.assertEqual(stale.log_margin, math.inf)
        for bad_contact, options in ((ContactObservation(), {}), (obs, {"evidence_level": 2})):
            with self.assertRaises(PhysMemError):
                store.relocalize_track("track", bad_contact, **options)
        self.assertEqual(store.seq, 2)


    def test_all_conflict_override_pins_probed_track_from_uniform_prior(self):
        store = cup_store(fill=False)
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        checks = stack_checks(store)
        self.assertEqual(checks.evaluate("stack_2").status, "VALID")
        self.assertEqual(store.marginal_belief("track_2").entity_probs, {"cup_A": 0.5, "cup_B": 0.5})
        untouched = store.get_entity("cup_B")

        result = store.relocalize_track(
            "track_2", ContactObservation(measured_mass=G(0.95, 0.02)), auto_override_on_stale=True,
        )

        self.assertEqual(result.status, "STALE_MEMORY_CONFLICT")
        self.assertTrue(result.stale_override_triggered)
        self.assertEqual(result.vetoed_entity_ids, ["cup_A", "cup_B"])
        np.testing.assert_array_equal(store.get_aliasing_group("cups").perm_probs, [0.0, 1.0])
        probed = store.marginal_belief("track_2")
        self.assertEqual(probed.entity_probs, {"cup_A": 1.0, "cup_B": 0.0})
        self.assertAlmostEqual(probed.mass.mean, 0.95)
        self.assertEqual(probed.mass_std_aliasing, 0.0)
        self.assertEqual(store.get_entity("cup_A").evidence_level, 4)
        self.assertAlmostEqual(store.marginal_belief("track_1").mass.mean, 0.17)
        self.assertEqual(store.get_entity("cup_B").extrinsic, untouched.extrinsic)
        self.assertEqual(checks.evaluate("stack_2").status, "INVALID")

    def test_stale_override_restarts_unresolved_tracks_uniformly(self):
        store = PhysMemoryStore(
            [entity(label, 0.17, kind="container", group="objects") for label in "wxyz"],
            [AliasingGroupBelief("objects", list("abcd"), list("wxyz"))],
        )
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="objects", track_confidence=0.5)
        result = store.relocalize_track(
            "a", ContactObservation(measured_mass=G(0.95, 0.02)), auto_override_on_stale=True,
        )
        self.assertEqual(result.status, "STALE_MEMORY_CONFLICT")
        self.assertTrue(result.stale_override_triggered)
        group = store.get_aliasing_group("objects")
        np.testing.assert_allclose(group.perm_probs, [1 / 6 if perm[0] == 0 else 0 for perm in group.permutations])
        np.testing.assert_allclose(group.association_matrix()[1:, 1:], np.full((3, 3), 1 / 3))
        self.assertAlmostEqual(store.get_entity("w").effective_mass.mean, 0.95)
        self.assertEqual(store.get_entity("x").extrinsic.content_mass.mean, 0.0)


class EventTests(unittest.TestCase):
    def test_fill_remove_unknown_payload_and_containment_rules(self):
        store = cup_store(fill=False)
        baseline = store.get_entity("cup_A")
        store.apply_mutations([
            CausalMutation("FILL", {
                "dst_id": "cup_A", "src_id": "steel", "com_shift_z": -0.1, "spill_hazard": 0.4,
            }, confidence=0.65),
        ])
        cup = store.get_entity("cup_A")
        steel = store.get_entity("steel")
        self.assertAlmostEqual(cup.extrinsic.content_mass.mean, steel.effective_mass.mean)
        self.assertAlmostEqual(
            cup.extrinsic.content_mass.std, math.hypot(baseline.extrinsic.content_mass.std, steel.effective_mass.std, 0.30),
        )
        self.assertEqual(cup.extrinsic.com_offset_z, G(-0.1, 0.05))
        self.assertEqual(cup.extrinsic.spill_hazard, 0.4)
        for dst, src in (("cup_A", "cup_A"), ("cup_A", "steel"), ("steel", "cup_A")):
            with self.subTest(dst=dst, src=src), self.assertRaises(PhysMemError):
                mutate(store, "FILL", dst_id=dst, src_id=src)
        mutate(store, "REMOVE", dst_id="cup_A", src_id="steel")
        emptied = store.get_entity("cup_A")
        self.assertEqual(emptied.extrinsic.contains, [])
        self.assertEqual(emptied.extrinsic.content_mass.mean, 0.0)
        self.assertAlmostEqual(emptied.extrinsic.content_mass.std, math.hypot(cup.extrinsic.content_mass.std, steel.effective_mass.std))
        mutate(store, "FILL", dst_id="cup_A", unknown_payload=True)
        uncertain = store.get_entity("cup_A").extrinsic.content_mass
        self.assertEqual(uncertain.mean, 0.0)
        self.assertAlmostEqual(uncertain.std, math.hypot(emptied.extrinsic.content_mass.std, 0.30))
        mutate(store, "REMOVE", dst_id="cup_A", empty_all=True)
        self.assertEqual(store.get_entity("cup_A").extrinsic, ExtrinsicState(G(0.0, 0.015), G(0.0, 0.03)))

    def test_pour_conserves_mean_and_propagates_uncertainty_and_spill(self):
        store = PhysMemoryStore([
            entity("source", 0.2, kind="container", content=0.8, spill=0.7),
            entity("dest", 0.2, kind="container", content=0.2, spill=0.3),
        ])
        original = store.entities
        receipt = mutate(store, "POUR", src_id="source", dst_id="dest", fraction=0.5, fraction_sigma=0.1, is_liquid=True)
        self.assertEqual(receipt.touched_entities, ["source", "dest"])
        transferred_std = math.hypot(0.5 * 0.01, 0.1 * 0.8)
        source, dest = (store.get_entity(name) for name in ("source", "dest"))
        self.assertAlmostEqual(source.extrinsic.content_mass.mean, 0.4)
        self.assertAlmostEqual(dest.extrinsic.content_mass.mean, 0.6)
        self.assertAlmostEqual(source.extrinsic.content_mass.mean + dest.extrinsic.content_mass.mean, 1.0)
        for value in (source, dest):
            self.assertEqual(value.version, original[value.entity_id].version + 1)
            self.assertAlmostEqual(value.extrinsic.content_mass.std, math.hypot(0.01, transferred_std))
            self.assertEqual(value.extrinsic.spill_hazard, 0.7)
        for fraction in (0.0, 1.1, math.inf, True):
            with self.subTest(fraction=fraction), self.assertRaises(PhysMemError):
                mutate(store, "POUR", src_id="source", dst_id="dest", fraction=fraction)
        mutate(store, "POUR", src_id="source", dst_id="dest", fraction=1.0, is_liquid=True)
        self.assertEqual(store.get_entity("source").extrinsic.content_mass.mean, 0.0)
        self.assertEqual(store.get_entity("source").extrinsic.spill_hazard, 0.0)
        self.assertAlmostEqual(store.get_entity("dest").extrinsic.content_mass.mean, 1.0)
        self.assertEqual(store.get_entity("dest").extrinsic.spill_hazard, 0.7)

    def test_b_fixture_and_container_session_persistence(self):
        store = PhysMemoryStore([
            entity("drawer", 2.0, kind="fixture", group="fixtures", damping=5.0),
            entity("other_drawer", 2.0, kind="fixture", group="fixtures", damping=5.0),
            entity("cube", 0.6),
            entity("vessel", 0.17, kind="container", group="vessels", content=0.4, spill=0.6),
            entity("guess", 0.9, kind="container", group="vessels"),
        ], [
            AliasingGroupBelief("fixtures", ["d1", "d2"], ["drawer", "other_drawer"]),
            AliasingGroupBelief("vessels", ["v1", "v2"], ["vessel", "guess"]),
        ])
        drawer_observation = ContactObservation(measured_damping=G(7.0, 0.1))
        with self.assertRaises(PhysMemError):
            mutate(store, "RECORD_CONTACT_MEASUREMENT", track_id="drawer", obs=drawer_observation)
        drawer_probe = mutate(store, "RECORD_CONTACT_MEASUREMENT", track_id="d1", obs=drawer_observation)
        self.assertEqual(drawer_probe.results[0].status, "ACCEPTED")
        self.assertEqual(drawer_probe.results[0].log_margin, math.inf)
        mutate(
            store, "SWAP_OR_OCCLUDE", alias_group="fixtures", track_confidence=0.6,
            track_permutation={"d1": "d2", "d2": "d1"},
        )
        mutate(store, "MOUNT_DELTA", entity_id="drawer", tag="mid_stroke_latch", action_fix="release_first", persistent=True)
        mutate(store, "MOUNT_DELTA", entity_id="drawer", tag="temporary_stop", action_fix="clear")
        mutate(store, "MOUNT_DELTA", entity_id="vessel", tag="temporary_tilt", action_fix="hold_upright")
        mutate(store, "MOUNT_DELTA", entity_id="guess", tag="unverified", action_fix="hold", persistent=True, evidence_level=4)
        self.assertFalse(store.get_entity("guess").admitted_to_persistent)
        mutate(store, "RECORD_CONTACT_MEASUREMENT", track_id="v1", obs=ContactObservation(measured_mass=G(0.57, 0.02)))
        mutate(store, "RECORD_CONTACT_MEASUREMENT", track_id="cube", obs=ContactObservation(measured_mass=G(0.62, 0.02)), evidence_level=3)
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="guess", shell_mass=G(1.22, 0.002), friction=G(0.99, 0.01))
        self.assertEqual(store.get_entity("guess").evidence_level, 1)
        self.assertFalse(store.get_entity("guess").admitted_to_persistent)
        drawer = store.get_entity("drawer")
        cube = store.get_entity("cube")
        mutate(store, "LOAD_DRAWER", drawer_id="drawer", obj_id="cube")
        loaded = store.get_entity("drawer")
        self.assertEqual(loaded.extrinsic.contains, ["cube"])
        self.assertAlmostEqual(loaded.effective_damping.mean, drawer.effective_damping.mean + 4 * cube.effective_mass.mean)
        expected = math.hypot(drawer.intrinsic.joint_damping.std, 4 * loaded.extrinsic.content_mass.std)
        self.assertAlmostEqual(loaded.effective_damping.std, expected)
        mutate(store, "UNLOAD_DRAWER", drawer_id="drawer", obj_id="cube")
        self.assertAlmostEqual(store.get_entity("drawer").effective_damping.mean, drawer.effective_damping.mean)
        with self.assertRaises(PhysMemError):
            mutate(store, "LOAD_DRAWER", drawer_id="vessel", obj_id="cube")
        vessel = store.get_entity("vessel")
        fixture_prior = store.get_aliasing_group("fixtures").perm_probs
        mutate(store, "SESSION_BOUNDARY")
        remembered = store.get_entity("drawer")
        self.assertEqual(remembered.evidence_level, 4)
        self.assertEqual(remembered.intrinsic, drawer.intrinsic)
        self.assertEqual(remembered.active_delta_events, [drawer.delta_events["mid_stroke_latch"]])
        np.testing.assert_array_equal(store.get_aliasing_group("fixtures").perm_probs, fixture_prior)
        reset = store.get_entity("vessel")
        self.assertEqual(reset.intrinsic, vessel.intrinsic)
        self.assertEqual(reset.extrinsic.content_mass, G(0.4, 0.38))
        self.assertEqual(reset.extrinsic.contains, [])
        self.assertEqual(reset.extrinsic.spill_hazard, 0.0)
        self.assertEqual(reset.delta_events, {})
        self.assertEqual(reset.evidence_level, 1)
        self.assertTrue(reset.admitted_to_persistent)
        self.assertEqual(store.get_entity("cube").intrinsic, cube.intrinsic)
        guess = store.get_entity("guess")
        self.assertFalse(guess.admitted_to_persistent)
        self.assertEqual(guess.evidence_level, 1)
        self.assertNotEqual(guess.intrinsic.shell_mass.mean, 1.22)
        self.assertGreaterEqual(guess.intrinsic.shell_mass.std, 0.3)
        self.assertEqual(guess.delta_events, {})
        np.testing.assert_array_equal(store.get_aliasing_group("vessels").perm_probs, [0.5, 0.5])
        mutate(store, "SESSION_BOUNDARY", container_content_prior=G(0.2, 0.45))
        self.assertEqual(store.get_entity("vessel").extrinsic.content_mass, G(0.2, 0.45))

    def test_visual_prior_authority_and_direct_contact(self):
        store = PhysMemoryStore([entity("payload", 0.4)])
        original = store.get_entity("payload")
        self.assertFalse(original.admitted_to_persistent)
        observed = G(0.5, 0.03)
        result = store.relocalize_track("payload", ContactObservation(measured_mass=observed))
        expected = original.intrinsic.shell_mass.fuse(observed.subtract_independent(original.extrinsic.content_mass))
        self.assertEqual(result.status, "DIRECT_UPDATED")
        self.assertEqual(store.get_entity("payload").intrinsic.shell_mass, expected)
        next_prior = G(1.2, 0.01)
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="payload", shell_mass=next_prior, spill_hazard=0.5)
        protected = store.get_entity("payload")
        self.assertEqual(protected.intrinsic.shell_mass, expected)
        self.assertEqual(protected.extrinsic.spill_hazard, 0.5)
        self.assertEqual(protected.evidence_level, 4)
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="payload", shell_mass=next_prior, force=True)
        self.assertEqual(store.get_entity("payload").intrinsic.shell_mass, next_prior)
        with self.assertRaises(PhysMemError):
            mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="payload", admitted_to_persistent=False)
        snapshot = store.get_entity("payload")
        snapshot.intrinsic.shell_mass = G(8.0, 1.0)
        self.assertEqual(store.get_entity("payload").intrinsic.shell_mass, next_prior)


class StoreTests(unittest.TestCase):
    def test_transaction_failure_and_explicit_rollback(self):
        store = cup_store()
        entities, prior, audit = store.entities, store.get_aliasing_group("cups").perm_probs, store.audit_log
        with self.assertRaises(PhysMemError):
            store.apply_mutations([
                CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "cups", "track_confidence": 0.0}),
                CausalMutation("REMOVE", {"dst_id": "cup_B", "src_id": "steel"}),
            ])
        self.assertEqual(store.seq, 1)
        self.assertEqual(store.entities, entities)
        self.assertEqual(store.audit_log, audit)
        np.testing.assert_array_equal(store.get_aliasing_group("cups").perm_probs, prior)
        receipt = store.apply_mutations([
            CausalMutation("REMOVE", {"dst_id": "cup_A", "src_id": "steel"}),
            CausalMutation("FILL", {"dst_id": "cup_B", "src_id": "steel"}, actor="event_detector"),
        ])
        self.assertEqual(receipt.seq, 2)
        self.assertEqual(receipt.touched_entities, ["cup_A", "cup_B"])
        self.assertAlmostEqual(store.get_entity("cup_B").effective_mass.mean, 0.95)
        receipt.mutations[0].params.clear()
        self.assertEqual(store.audit_log[-1].mutations[0].params, {"dst_id": "cup_A", "src_id": "steel"})
        store.rollback_to(1)
        self.assertEqual(store.entities, entities)
        self.assertEqual(store.audit_log, audit)
        np.testing.assert_array_equal(store.get_aliasing_group("cups").perm_probs, prior)
        with self.assertRaises(PhysMemError):
            store.rollback_to(2)
        store.rollback_to(0)
        self.assertEqual(store.seq, 0)
        self.assertEqual(store.get_entity("cup_A").version, 1)
        self.assertEqual(store.get_entity("cup_A").extrinsic.contains, [])

    def test_registration_and_validation(self):
        store = PhysMemoryStore()
        first = entity("first", 0.17, kind="container", group="group")
        store.register_entity(first)
        with self.assertRaises(PhysMemError):
            store.register_entity(first)
        with self.assertRaises(PhysMemError):
            store.register_aliasing_group(AliasingGroupBelief("other", ["t"], ["first"]))
        visual = entity("visual", 0.42)
        visual.admitted_to_persistent = True
        with self.assertRaises(PhysMemError):
            store.register_entity(visual)
        store.register_aliasing_group(AliasingGroupBelief("group", ["t"], ["first"]))
        self.assertEqual(store.seq, 0)
        for op, params in (("PATCH", {}), ("REMOVE", {}), ("MOUNT_DELTA", {"entity_id": "first", "tag": "m", "action_fix": "fix", "state": "paused"})):
            with self.subTest(op=op), self.assertRaises(PhysMemError):
                mutate(store, op, **params)
        mutate(store, "FILL", dst_id="first", payload_mass=G(0.32, 0.02))
        store.register_entity(entity("second", 0.2))
        self.assertEqual(store.seq, 2)
        self.assertEqual(store.audit_log[-1].touched_entities, ["second"])
        store.rollback_to(1)
        with self.assertRaises(PhysMemError):
            store.get_entity("second")
        self.assertAlmostEqual(store.marginal_belief("t").mass.mean, 0.49)

    def test_json_round_trip_all_snapshots_and_audit(self):
        store = cup_store()
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        mutate(store, "MOUNT_DELTA", entity_id="cup_A", tag="tilt_limit", action_fix="hold_upright", persistent=True)
        store.relocalize_track("track_1", ContactObservation(measured_mass=G(0.5, 0.24), raw_payload={"data": [1, 2]}))
        store.relocalize_track("steel", ContactObservation(measured_friction=G(0.45, 0.01)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.json"
            store.save_json(str(path))
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            restored = PhysMemoryStore.load_json(path)
            self.assertEqual(restored.seq, store.seq)
            self.assertEqual(restored.audit_log, store.audit_log)
            self.assertEqual(restored.audit_log[-1].results[0].log_margin, math.inf)
            original_text = path.read_text()
            restored.save_json(path)
            self.assertEqual(path.read_text(), original_text)
            for seq in reversed(range(store.seq + 1)):
                store.rollback_to(seq)
                restored.rollback_to(seq)
                self.assertEqual(restored.entities, store.entities)
                self.assertEqual(restored.audit_log, store.audit_log)
                left, right = [value.get_aliasing_group("cups") for value in (store, restored)]
                self.assertEqual(left.permutations, right.permutations)
                np.testing.assert_array_equal(left.perm_probs, right.perm_probs)
                np.testing.assert_array_equal(left.association_matrix(), right.association_matrix())
            corrupted = json.loads(original_text)
            corrupted["snapshots"][-1]["aliasing_groups"][0]["perm_probs"] = [0.1, 0.1]
            path.write_text(json.dumps(corrupted))
            with self.assertRaises(PhysMemError):
                PhysMemoryStore.load_json(path)

    def test_failed_atomic_save_leaves_no_temporary_file(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)
            directory = parent / "directory"
            directory.mkdir()
            with self.assertRaises(PhysMemError):
                cup_store().save_json(directory)
            self.assertTrue(directory.is_dir())
            self.assertEqual(list(parent.iterdir()), [directory])


class PreconditionAndExportTests(unittest.TestCase):
    def test_incremental_cache_hits_dependencies_and_rollback_branch(self):
        store = cup_store()
        checks = stack_checks(store)
        checks.register_action_safe("steel_safe", "steel")
        initial = checks.evaluate("stack_1")
        self.assertTrue(initial.recomputed)
        self.assertEqual(set(initial.dep_versions), {"cup_A", "cup_B", "fragile_box"})
        self.assertEqual(initial.probability, store.marginal_belief("track_1").mass.scale(9.81).prob_leq(
            store.marginal_belief("fragile_box").load_limit_n,
        ))
        initial.dep_versions.clear()
        checks.evaluate("steel_safe")
        mutate(store, "MOUNT_DELTA", entity_id="steel", tag="interference", action_fix="clear")
        self.assertFalse(checks.evaluate("stack_1").recomputed)
        self.assertEqual(checks.cache_hits, 1)
        self.assertTrue(checks.evaluate("steel_safe").recomputed)
        self.assertEqual(checks.recomputations, 3)
        seq = store.seq
        mutate(store, "REMOVE", dst_id="cup_A", empty_all=True)
        self.assertEqual(checks.evaluate("stack_1").status, "VALID")
        self.assertFalse(checks.evaluate("steel_safe").recomputed)
        store.rollback_to(seq)
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="cup_A", spill_hazard=0.1)
        branch = checks.evaluate("stack_1")
        self.assertTrue(branch.recomputed)
        self.assertEqual(branch.status, "INVALID")

    def test_action_uncertainty_risk_and_delta_resolution(self):
        store = cup_store()
        checks = PreconditionEngine(store)
        checks.register_action_safe("safe", "track_1")
        self.assertEqual(checks.evaluate("safe").status, "VALID")
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="cup_A", spill_hazard=0.4)
        verdict = checks.evaluate("safe")
        self.assertEqual(verdict.status, "UNCERTAIN")
        self.assertAlmostEqual(verdict.probability, 0.6)
        checks.register_action_safe("custom", "track_1", irrev_risk_fn=lambda belief: 0.35 if belief.spill_hazard else 0.1)
        self.assertEqual(checks.evaluate("custom").status, "UNCERTAIN")
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="cup_A", spill_hazard=0.1)
        self.assertAlmostEqual(checks.evaluate("custom").probability, 0.65)
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="cup_A", spill_hazard=0.0)
        self.assertEqual(checks.evaluate("custom").status, "VALID")
        mutate(store, "MOUNT_DELTA", entity_id="cup_A", tag="latch", action_fix="release")
        self.assertEqual(checks.evaluate("custom").status, "INVALID")
        mutate(store, "MOUNT_DELTA", entity_id="cup_A", tag="latch", action_fix="release", state="resolved")
        self.assertEqual(checks.evaluate("custom").status, "VALID")
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        self.assertEqual(checks.evaluate("custom").status, "UNCERTAIN")

    def test_wakeup_silence_and_explicit_triggers(self):
        wakeup = PreconditionEngine.evaluate_wakeup
        self.assertEqual(wakeup(), "SILENT_COMMITTED_EXEC")
        self.assertEqual(wakeup(stage_boundary=True), "STAGE_BOUNDARY")
        self.assertEqual(wakeup(aliasing_spike=True), "ALIASING_SPIKE")
        self.assertEqual(wakeup(expectation_violation=True), "EXPECTATION_VIOLATION")
        self.assertEqual(wakeup(causal_event_commit=True), "CAUSAL_EVENT_COMMIT")
        self.assertEqual(wakeup(stage_boundary=True, causal_event_commit=True), "STAGE_BOUNDARY")

    def test_vla_vector_and_cards_reflect_marginal_uncertainty(self):
        store = cup_store()
        before = store.export_dual_format_vla("track_2")
        mutate(store, "OBSERVE_VISUAL_PRIOR", entity_id="cup_A", spill_hazard=0.2468)
        mutate(store, "MOUNT_DELTA", entity_id="cup_A", tag="mid_stroke_latch", action_fix="release")
        mutate(store, "MOUNT_DELTA", entity_id="cup_B", tag="fragile", action_fix="hold_upright")
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        belief = store.marginal_belief("track_2")
        exported = store.export_dual_format_vla("track_2")
        vector = exported["normalized_vector"]
        self.assertEqual(len(vector), 6)
        self.assertTrue(all(type(value) is float and 0.0 <= value <= 1.0 for value in vector))
        self.assertEqual(vector[:4], [
            round((0.56 - 0.1) / 1.35, 4), round(belief.mass.std / 0.5, 4),
            round(0.35 / 0.75, 4), round(0.22 / 0.55, 4),
        ])
        self.assertGreater(vector[1], before["normalized_vector"][1])
        self.assertEqual(vector[4:], [1.0, 1.0])
        self.assertIn(f"m=0.56+/-{belief.mass.std:.2f}kg", exported["structured_text"])
        self.assertIn("delta_event=", exported["structured_text"])
        self.assertIn("mid_stroke_latch->release", exported["structured_text"])
        self.assertEqual(exported["skill_params"], {
            "grip_effort_norm": round(0.16 + 0.8 * (0.56 - 0.12) / 1.25, 3),
            "max_tilt_deg": 10.0,
            "unlock_latch_first": True,
        })
        cards = store.get_vlm_cards(["track_2"])
        self.assertEqual(cards, [{
            "track_id": "track_2", "alias_group": "cups", "mass_tier": "MEDIUM",
            "uncertainty_tier": "HIGH", "spill_hazard": 0.123, "is_ambiguous": True,
            "delta_event": ["mid_stroke_latch->release", "fragile->hold_upright"],
        }])
        cards[0]["delta_event"].clear()
        self.assertEqual(store.marginal_belief("track_2").active_delta_events, ["mid_stroke_latch", "fragile"])
        self.assertEqual(
            {card["track_id"] for card in store.get_vlm_cards()}, {"track_1", "track_2", "steel", "fragile_box"},
        )

    def test_liquid_fill_and_pour_set_vla_tilt_limit_without_delta_events(self):
        store = PhysMemoryStore([
            entity("source", 0.2, kind="container"),
            entity("dest", 0.2, kind="container", spill=0.349),
        ])
        before = store.export_dual_format_vla("dest")
        self.assertEqual(before["normalized_vector"][4], 0.0)
        self.assertEqual(before["skill_params"]["max_tilt_deg"], 35.0)

        mutate(store, "FILL", dst_id="source", payload_mass=G(0.3, 0.02), spill_hazard=0.35)
        after_fill = store.export_dual_format_vla("source")
        self.assertEqual(after_fill["normalized_vector"][4], 1.0)
        self.assertEqual(after_fill["skill_params"]["max_tilt_deg"], 10.0)

        mutate(store, "POUR", src_id="source", dst_id="dest", fraction=1.0, is_liquid=True)
        after_pour = store.export_dual_format_vla("dest")
        self.assertEqual(store.marginal_belief("dest").spill_hazard, 0.35)
        self.assertIn("delta_event=[none]", after_pour["structured_text"])
        self.assertEqual(after_pour["normalized_vector"][4], 1.0)
        self.assertEqual(after_pour["skill_params"]["max_tilt_deg"], 10.0)
        self.assertEqual(store.export_dual_format_vla("source")["normalized_vector"][4], 0.0)

    def test_vlm_uncertainty_tier_boundaries(self):
        store = PhysMemoryStore([entity("cup", 0.17, kind="container")])
        for std, tier in ((0.099, "LOW"), (0.10, "MEDIUM"), (0.219, "MEDIUM"), (0.22, "HIGH")):
            with self.subTest(std=std):
                mutate(
                    store, "OBSERVE_VISUAL_PRIOR", entity_id="cup",
                    shell_mass=G(0.17, std), content_mass=G(0.0, 1e-12),
                )
                self.assertEqual(store.marginal_belief("cup").mass.std, std)
                self.assertEqual(store.get_vlm_cards(["cup"])[0]["uncertainty_tier"], tier)


class MultimodalMixtureTests(unittest.TestCase):
    def test_exact_mixture_prob_leq_quantiles_and_multimodality(self):
        # Skewed bimodal: 90% light (0.17 kg) + 10% heavy (0.95 kg) against 5.0 N box.
        light = G(0.17, 0.02)
        heavy = G(0.95, 0.02)
        skewed = GaussianMixture1D(((0.90, light), (0.10, heavy)))
        box_limit = G(5.0, 0.2)
        exact_prob = skewed.scale(9.81).prob_leq(box_limit)
        self.assertAlmostEqual(exact_prob, 0.90, places=4)
        self.assertTrue(skewed.is_multimodal())
        self.assertGreater(skewed.mode_separation_sigma(), 20.0)
        for q in (0.05, 0.50, 0.85, 0.95):
            val = skewed.quantile(q)
            self.assertAlmostEqual(skewed.cdf(val), q, places=6)
        self.assertLess(skewed.quantile(0.50), 0.25)
        self.assertGreater(skewed.quantile(0.95), 0.80)

        # All-safe bimodal: 50% 0.15 kg + 50% 0.42 kg on 5.0 N box -> exact prob is >0.99 (VALID!),
        # whereas moment matching inflates std and drops below 0.95 (false UNCERTAIN alarm).
        safe_mix = GaussianMixture1D(((0.5, G(0.15, 0.015)), (0.5, G(0.42, 0.015))))
        self.assertGreater(safe_mix.scale(9.81).prob_leq(box_limit), 0.99)
        moment_prob = safe_mix.total_gaussian.scale(9.81).prob_leq(box_limit)
        self.assertLess(moment_prob, 0.95)

        # Store stack check uses exact mixture: two distinct but both-safe cups remain VALID after occlusion.
        store = PhysMemoryStore(
            [
                entity("small_cup", 0.15, kind="container", group="safe_cups"),
                entity("medium_cup", 0.42, kind="container", group="safe_cups"),
                entity("fragile_box", 0.20, load=5.0),
            ],
            [AliasingGroupBelief("safe_cups", ["t1", "t2"], ["small_cup", "medium_cup"])],
        )
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="safe_cups", track_confidence=0.0)
        checks = PreconditionEngine(store)
        checks.register_stack_safe("stack_t1", "t1", "fragile_box")
        verdict = checks.evaluate("stack_t1")
        self.assertEqual(verdict.status, "VALID")
        self.assertGreater(verdict.probability, 0.99)

    def test_skewed_multimodal_caught_by_action_safe_and_vla_safe_mode(self):
        # 94% empty (0.17 kg) + 6% heavy (0.85 kg): aliasing std = 0.161 < 0.18,
        # yet the 6% heavy mode is multimodal and hazardous.
        store = PhysMemoryStore(
            [
                entity("cup_empty", 0.17, kind="container", group="cups"),
                entity("cup_heavy", 0.85, kind="container", group="cups"),
            ],
            [AliasingGroupBelief("cups", ["t1", "t2"], ["cup_empty", "cup_heavy"], [0.94, 0.06])],
        )
        belief = store.marginal_belief("t1")
        self.assertLess(belief.mass.std, 0.18)
        self.assertTrue(belief.is_multimodal)
        checks = PreconditionEngine(store)
        checks.register_action_safe("lift_t1", "t1", sigma_mass_thresh=0.18)
        verdict = checks.evaluate("lift_t1")
        self.assertEqual(verdict.status, "UNCERTAIN")
        self.assertIn("multimodal", verdict.reason)

        vla_default = store.export_dual_format_vla("t1")
        self.assertEqual(vla_default["execution_mode"], "PROBE_REQUIRED")
        self.assertEqual(len(vla_default["mass_modes"]), 2)
        self.assertIn("q95", vla_default["risk_quantiles_kg"])
        vla_safe = store.export_dual_format_vla("t1", safe_mode=True)
        self.assertEqual(vla_safe["skill_params"]["grip_effort_norm"], 0.22)

        compact = store.get_vlm_cards(["t1"])[0]
        self.assertNotIn("mass_modes", compact)
        detailed = store.get_vlm_cards(["t1"], include_multimodal=True)[0]
        self.assertTrue(detailed["is_multimodal"])
        self.assertEqual(len(detailed["mass_modes"]), 2)


class SinkhornLargeKTests(unittest.TestCase):
    def test_sinkhorn_matches_exact_on_k2_and_first_probe_k4(self):
        # K=2 noisy measurement should match exact permutation posterior bit-for-bit.
        def build(mode: Literal["exact", "sinkhorn"]) -> PhysMemoryStore:
            store = PhysMemoryStore(
                [
                    entity("cup_A", 0.17, kind="container", group="cups"),
                    entity("cup_B", 0.17, kind="container", group="cups"),
                    entity("steel", 0.78),
                ],
                [AliasingGroupBelief("cups", ["t1", "t2"], ["cup_A", "cup_B"], inference_mode=mode)],
            )
            mutate(store, "FILL", dst_id="cup_A", src_id="steel")
            mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
            return store

        exact_s, sink_s = build("exact"), build("sinkhorn")
        noisy = ContactObservation(measured_mass=G(0.62, 0.24))
        r_ex = exact_s.relocalize_track("t1", noisy, evidence_level=3)
        r_sk = sink_s.relocalize_track("t1", noisy, evidence_level=3)
        self.assertEqual(r_ex.status, r_sk.status)
        np.testing.assert_allclose(
            exact_s.get_aliasing_group("cups").association_matrix(),
            sink_s.get_aliasing_group("cups").association_matrix(),
            atol=1e-9,
        )

        # K=4 first probe with 1 heavy + 3 empty matches exact marginal matrix.
        def build4(mode: Literal["exact", "sinkhorn"]) -> PhysMemoryStore:
            names = [f"c{i}" for i in range(4)]
            tracks = [f"t{i}" for i in range(4)]
            ents = [entity(n, 0.95 if i == 0 else 0.17, kind="container", group="g4") for i, n in enumerate(names)]
            store = PhysMemoryStore(ents, [AliasingGroupBelief("g4", tracks, names, inference_mode=mode)])
            mutate(store, "SWAP_OR_OCCLUDE", alias_group="g4", track_confidence=0.0)
            return store

        ex4, sk4 = build4("exact"), build4("sinkhorn")
        obs_empty = ContactObservation(measured_mass=G(0.17, 0.02))
        ex4.relocalize_track("t0", obs_empty, evidence_level=3)
        sk4.relocalize_track("t0", obs_empty, evidence_level=3)
        np.testing.assert_allclose(
            ex4.get_aliasing_group("g4").association_matrix(),
            sk4.get_aliasing_group("g4").association_matrix(),
            atol=1e-9,
        )

    def test_large_k12_single_heavy_clears_remaining_11_tracks(self):
        k = 12
        names = [f"cup_{i}" for i in range(k)]
        tracks = [f"T{i}" for i in range(k)]
        ents = [entity(n, 0.95 if i == 0 else 0.17, kind="container", group="shelf") for i, n in enumerate(names)]
        ents.append(entity("box", 0.20, load=5.0))
        store = PhysMemoryStore(ents, [AliasingGroupBelief("shelf", tracks, names)])
        self.assertEqual(store.get_aliasing_group("shelf").inference_mode, "sinkhorn")
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="shelf", track_confidence=0.0)

        checks = PreconditionEngine(store)
        for tid in tracks:
            checks.register_stack_safe(f"stack_{tid}", tid, "box")
        self.assertEqual(checks.evaluate("stack_T1").status, "UNCERTAIN")

        # Probe T0 -> finds the 1 heavy cup!
        res = store.relocalize_track("T0", ContactObservation(measured_mass=G(0.95, 0.02)))
        self.assertEqual(res.status, "ACCEPTED")
        self.assertEqual(res.matched_entity_id, "cup_0")
        mat = store.get_aliasing_group("shelf").association_matrix()
        np.testing.assert_allclose(mat.sum(axis=1), np.ones(k), atol=1e-9)
        np.testing.assert_allclose(mat.sum(axis=0), np.ones(k), atol=1e-9)
        self.assertAlmostEqual(mat[0, 0], 1.0)
        np.testing.assert_allclose(mat[1:, 0], np.zeros(k - 1), atol=1e-10)
        # All remaining 11 tracks immediately become physically unambiguous & VALID for box!
        for tid in tracks[1:]:
            b = store.marginal_belief(tid)
            self.assertAlmostEqual(b.mass.mean, 0.17, places=5)
            self.assertAlmostEqual(b.mass_std_aliasing, 0.0, places=5)
            self.assertFalse(b.is_multimodal)
            self.assertEqual(checks.evaluate(f"stack_{tid}").status, "VALID")

    def test_large_k12_elimination_deduces_final_heavy_track(self):
        k = 12
        names = [f"cup_{i}" for i in range(k)]
        tracks = [f"T{i}" for i in range(k)]
        ents = [entity(n, 0.95 if i == 0 else 0.17, kind="container", group="shelf") for i, n in enumerate(names)]
        store = PhysMemoryStore(ents, [AliasingGroupBelief("shelf", tracks, names)])
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="shelf", track_confidence=0.0)

        empty_obs = ContactObservation(measured_mass=G(0.17, 0.02))
        last_res = None
        for tid in tracks[:-1]:
            last_res = store.relocalize_track(tid, empty_obs, evidence_level=3)
        assert last_res is not None
        self.assertEqual(last_res.resolved_other_tracks, {tracks[-1]: "cup_0"})
        final_belief = store.marginal_belief(tracks[-1])
        self.assertEqual(final_belief.top_entity_id, "cup_0")
        self.assertAlmostEqual(final_belief.top_entity_prob, 1.0, places=6)
        self.assertAlmostEqual(final_belief.mass.mean, 0.95, places=5)

    def test_sinkhorn_k32_json_roundtrip_and_rollback(self):
        k = 32
        names = [f"bin_{i}" for i in range(k)]
        tracks = [f"B{i}" for i in range(k)]
        ents = [entity(n, 1.0 if i == 3 else 0.2, kind="container", group="rack") for i, n in enumerate(names)]
        store = PhysMemoryStore(ents, [AliasingGroupBelief("rack", tracks, names)])
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="rack", track_confidence=0.0)
        store.relocalize_track("B5", ContactObservation(measured_mass=G(1.0, 0.02)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "k32.json"
            store.save_json(path)
            payload = json.loads(path.read_text())
            self.assertEqual(payload["schema_version"], 2)
            restored = PhysMemoryStore.load_json(path)
            original_text = path.read_text()
            restored.save_json(path)
            self.assertEqual(path.read_text(), original_text)
            np.testing.assert_allclose(
                restored.get_aliasing_group("rack").association_matrix(),
                store.get_aliasing_group("rack").association_matrix(),
            )
            restored.rollback_to(1)
            np.testing.assert_allclose(
                restored.get_aliasing_group("rack").association_matrix(),
                np.full((k, k), 1.0 / k),
            )


class StaleDetachmentTests(unittest.TestCase):
    def test_compound_occlusion_and_mutation_detaches_and_deduces_retroactively(self):
        store = PhysMemoryStore(
            [
                entity("cup_A", 0.17, kind="container", group="trio"),
                entity("cup_B", 0.55, kind="container", group="trio"),
                entity("cup_C", 0.95, kind="container", group="trio"),
                entity("box", 0.20, load=5.0),
            ],
            [AliasingGroupBelief("trio", ["T1", "T2", "T3"], ["cup_A", "cup_B", "cup_C"])],
        )
        checks = PreconditionEngine(store)
        for tid in ("T1", "T2", "T3"):
            checks.register_stack_safe(f"stack_{tid}", tid, "box")
            checks.register_action_safe(f"act_{tid}", tid)
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="trio", track_confidence=0.0)

        # Compound event: T1 (originally cup_C) was secretly overloaded to 1.80 kg behind occlusion.
        res1 = store.relocalize_track(
            "T1", ContactObservation(measured_mass=G(1.80, 0.02)),
            auto_override_on_stale=True, stale_override_policy="detach_on_ambiguous",
        )
        self.assertEqual(res1.status, "STALE_MEMORY_CONFLICT")
        self.assertTrue(res1.stale_override_triggered)
        self.assertEqual(res1.conflict_attribution, "ambiguous_detached")
        self.assertIsNotNone(res1.detached_entity_id)

        # Original entities remain 100% uncorrupted!
        self.assertAlmostEqual(store.get_entity("cup_A").effective_mass.mean, 0.17)
        self.assertAlmostEqual(store.get_entity("cup_B").effective_mass.mean, 0.55)
        self.assertAlmostEqual(store.get_entity("cup_C").effective_mass.mean, 0.95)

        # T1 is actionable with exact L4 mass 1.80 kg and stack_T1 flips to INVALID.
        b1 = store.marginal_belief("T1")
        self.assertAlmostEqual(b1.mass.mean, 1.80)
        self.assertEqual(checks.evaluate("stack_T1").status, "INVALID")
        self.assertEqual(checks.evaluate("act_T1").status, "VALID")

        # T2 and T3 still conservatively span all 3 uncorrupted candidates.
        b2 = store.marginal_belief("T2")
        self.assertAlmostEqual(b2.entity_probs["cup_A"], 1 / 3)
        self.assertAlmostEqual(b2.entity_probs["cup_B"], 1 / 3)
        self.assertAlmostEqual(b2.entity_probs["cup_C"], 1 / 3)
        self.assertEqual(checks.evaluate("act_T2").status, "UNCERTAIN")

        # Probing T2 (0.17) locks T2->cup_A (prob=1.0, VALID for box) while keeping (ghost, T3) over {B, C};
        # probing T3 (0.55) accepts cup_B and retroactively collapses the ghost slot onto cup_C!
        r2 = store.relocalize_track("T2", ContactObservation(measured_mass=G(0.17, 0.02)))
        self.assertAlmostEqual(r2.top_prob, 1.0)
        self.assertEqual(store.marginal_belief("T2").top_entity_id, "cup_A")
        self.assertEqual(checks.evaluate("stack_T2").status, "VALID")
        self.assertAlmostEqual(store.marginal_belief("T3").entity_probs["cup_B"], 0.5)
        self.assertAlmostEqual(store.marginal_belief("T3").entity_probs["cup_C"], 0.5)
        r3 = store.relocalize_track("T3", ContactObservation(measured_mass=G(0.55, 0.02)))
        self.assertEqual(r3.status, "ACCEPTED")
        self.assertEqual(r3.matched_entity_id, "cup_B")
        grp = store.get_aliasing_group("trio")
        ghost_row = next(i for i, tid in enumerate(grp.track_ids) if tid.startswith("__ghost_"))
        self.assertAlmostEqual(grp.association_matrix()[ghost_row, grp.entity_ids.index("cup_C")], 1.0)

        # VLM cards hide internal ghost slot and show T1 cleanly once.
        card_ids = [card["track_id"] for card in store.get_vlm_cards()]
        self.assertIn("T1", card_ids)
        self.assertFalse(any(cid.startswith("__ghost_") for cid in card_ids))

        # JSON roundtrip + rollback preserves detached track_aliases.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "detached.json"
            store.save_json(path)
            restored = PhysMemoryStore.load_json(path)
            self.assertAlmostEqual(restored.marginal_belief("T1").mass.mean, 1.80)
            restored.rollback_to(1)
            self.assertAlmostEqual(restored.marginal_belief("T1").entity_probs["cup_A"], 1 / 3)

    def test_confident_prior_uses_in_place_even_with_detach_policy(self):
        store = cup_store()
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        store.relocalize_track("track_1", ContactObservation(measured_mass=G(0.95, 0.02)))
        res = store.relocalize_track(
            "track_2", ContactObservation(measured_mass=G(0.95, 0.02)),
            auto_override_on_stale=True, stale_override_policy="detach_on_ambiguous",
        )
        self.assertEqual(res.conflict_attribution, "confident_in_place")
        self.assertIsNone(res.detached_entity_id)
        self.assertAlmostEqual(store.get_entity("cup_B").effective_mass.mean, 0.95)


class CounterfactualReconciliationTests(unittest.TestCase):
    def test_reconcile_recovers_missed_swap_and_resolves_other_track(self):
        store = cup_store(fill=False)
        store.apply_mutations([
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel"}, confidence=0.95, actor="vlm"),
        ])
        # Human swaps cups without VLM detecting it; T1 is actually empty cup_B (0.17 kg).
        rec = store.reconcile_contact_conflict("track_1", ContactObservation(measured_mass=G(0.17, 0.02)))
        self.assertEqual(rec.diagnosis, "MISSED_SWAP_RECOVERED")
        self.assertEqual(rec.injected_swap_group, "cups")
        self.assertEqual(rec.relocalization.matched_entity_id, "cup_B")
        self.assertEqual(rec.relocalization.resolved_other_tracks, {"track_2": "cup_A"})
        self.assertAlmostEqual(store.marginal_belief("track_2").mass.mean, 0.95)

    def test_reconcile_rolls_back_low_confidence_false_vlm_fill(self):
        store = cup_store(fill=False)
        store.apply_mutations([
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel"}, confidence=0.72, actor="vlm"),
        ])
        # VLM hallucinated FILL; T1 is actually empty 0.17 kg.
        rec = store.reconcile_contact_conflict("track_1", ContactObservation(measured_mass=G(0.17, 0.02)))
        self.assertEqual(rec.diagnosis, "FALSE_VLM_EVENT_ROLLED_BACK")
        self.assertEqual(rec.rolled_back_seq, 1)
        self.assertEqual(rec.dropped_mutation_op, "FILL")
        self.assertAlmostEqual(store.get_entity("cup_A").effective_mass.mean, 0.17)
        self.assertAlmostEqual(store.marginal_belief("track_2").mass.mean, 0.17)

    def test_reconcile_rolls_back_high_confidence_false_vlm_fill_on_second_contact(self):
        store = cup_store(fill=False)
        checks = stack_checks(store)
        store.apply_mutations([
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel"}, confidence=0.96, actor="vlm"),
        ])
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        # First probe: T1 = 0.17 kg -> matches cup_B, leaving T2 assigned to hallucinated heavy cup_A.
        r1 = store.reconcile_contact_conflict("track_1", ContactObservation(measured_mass=G(0.17, 0.02)))
        self.assertEqual(r1.diagnosis, "CONSISTENT")
        self.assertEqual(r1.relocalization.matched_entity_id, "cup_B")
        # Second contact: T2 is ALSO empty 0.17 kg! L4 guard rejects missed_swap, rolls back false FILL!
        r2 = store.reconcile_contact_conflict("track_2", ContactObservation(measured_mass=G(0.17, 0.02)))
        self.assertEqual(r2.diagnosis, "FALSE_VLM_EVENT_ROLLED_BACK")
        self.assertEqual(r2.dropped_mutation_op, "FILL")
        self.assertAlmostEqual(store.marginal_belief("track_1").mass.mean, 0.17)
        self.assertAlmostEqual(store.marginal_belief("track_2").mass.mean, 0.17)
        self.assertEqual(checks.evaluate("stack_1").status, "VALID")
        self.assertEqual(checks.evaluate("stack_2").status, "VALID")

    def test_reconcile_distinguishes_a3_secret_refill_from_missed_swap_and_vlm_error(self):
        store = cup_store(fill=False)
        checks = stack_checks(store)
        store.apply_mutations([
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel"}, confidence=0.95, actor="vlm"),
        ])
        mutate(store, "SWAP_OR_OCCLUDE", alias_group="cups", track_confidence=0.0)
        # T1 verified heavy (0.95 kg) -> matches cup_A.
        r1 = store.reconcile_contact_conflict("track_1", ContactObservation(measured_mass=G(0.95, 0.02)))
        self.assertEqual(r1.diagnosis, "CONSISTENT")
        self.assertEqual(r1.relocalization.matched_entity_id, "cup_A")
        # T2 was secretly refilled to 0.95 kg! Neither missed_swap nor rolling back FILL can explain BOTH heavy.
        r2 = store.reconcile_contact_conflict("track_2", ContactObservation(measured_mass=G(0.95, 0.02)))
        self.assertEqual(r2.diagnosis, "WORLD_MUTATION_OVERRIDDEN")
        self.assertEqual(r2.relocalization.status, "STALE_MEMORY_CONFLICT")
        self.assertEqual(r2.relocalization.conflict_attribution, "confident_in_place")
        self.assertEqual(checks.evaluate("stack_2").status, "INVALID")

    def test_reconcile_standalone_drawer_vlm_hallucination_and_genuine_mutation(self):
        store = PhysMemoryStore([
            entity("drawer_2", 1.0, kind="fixture", damping=0.25),
            entity("heavy_tool", 0.85),
            entity("solo_cup", 0.17, kind="container"),
        ])
        # VLM falsely reports LOAD_DRAWER(drawer_2, heavy_tool) -> predicted damping ~3.65.
        store.apply_mutations([
            CausalMutation("LOAD_DRAWER", {"drawer_id": "drawer_2", "obj_id": "heavy_tool"}, confidence=0.80, actor="vlm"),
        ])
        rec = store.reconcile_contact_conflict(
            "drawer_2", ContactObservation(measured_damping=G(0.26, 0.05)),
        )
        self.assertEqual(rec.diagnosis, "FALSE_VLM_EVENT_ROLLED_BACK")
        self.assertEqual(rec.dropped_mutation_op, "LOAD_DRAWER")
        self.assertEqual(store.get_entity("drawer_2").extrinsic.contains, [])
        self.assertLess(store.get_entity("drawer_2").effective_damping.mean, 0.40)

        # Standalone container secretly refilled (no suspect VLM event) -> fresh override, not 0.56 average!
        rec_cup = store.reconcile_contact_conflict(
            "solo_cup", ContactObservation(measured_mass=G(0.95, 0.02)),
        )
        self.assertEqual(rec_cup.diagnosis, "WORLD_MUTATION_OVERRIDDEN")
        self.assertAlmostEqual(store.get_entity("solo_cup").effective_mass.mean, 0.95, places=3)


if __name__ == "__main__":
    unittest.main()


