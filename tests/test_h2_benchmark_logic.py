"""Scenario, policy, statistics, and CLI checks for the paired H2 benchmark."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts.run_franka_h2_physmem_benchmark import BOX_STIFFNESS, FrankaMuJoCoH2Backend, write_json_atomic
from src.belief.h2_eval_runner import (
    CUP_PRIOR,
    FULL_METHOD,
    GRAVITY,
    METHODS,
    METRICS,
    PAIRED_METRICS,
    SCENARIOS,
    Action,
    AnalyticH2Backend,
    CupTruth,
    DrawerTruth,
    SupportTruth,
    effort_for_damping,
    effort_for_mass,
    evaluate_benchmark,
    make_episode_spec,
    paired_seed_comparison,
    run_episode,
    summarize_seed_means,
)

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "run_franka_h2_physmem_benchmark.py"
A1, A2, A3, B = SCENARIOS


class RecordingBackend(AnalyticH2Backend):
    def __init__(self) -> None:
        super().__init__()
        self.calls = []

    def probe_cup(self, cup_spec, rng):
        outcome = super().probe_cup(cup_spec, rng)
        self.calls.append(("probe_cup", cup_spec, outcome))
        return outcome

    def lift_cup(self, cup_spec, est_mass_kg, est_sigma_kg, rng):
        outcome = super().lift_cup(cup_spec, est_mass_kg, est_sigma_kg, rng)
        self.calls.append(("lift_cup", cup_spec, outcome))
        return outcome

    def place_cup_on_support(self, cup_spec, lift_outcome, target_support):
        outcome = super().place_cup_on_support(cup_spec, lift_outcome, target_support)
        self.calls.append(("place_cup", cup_spec, target_support, outcome))
        return outcome

    def probe_drawer(self, drawer_spec, rng):
        outcome = super().probe_drawer(drawer_spec, rng)
        self.calls.append(("probe_drawer", drawer_spec, outcome))
        return outcome

    def open_drawer(self, drawer_spec, est_damping, est_sigma_damping, unlock_latch_first, rng):
        outcome = super().open_drawer(drawer_spec, est_damping, est_sigma_damping, unlock_latch_first, rng)
        self.calls.append(("open_drawer", drawer_spec, unlock_latch_first, outcome))
        return outcome


class EpisodeTruthTests(unittest.TestCase):
    def test_paired_truth_and_concealed_refill(self):
        seen_swaps = set()
        seen_filled = set()
        for index in range(20):
            tracked, blind, mutated = [make_episode_spec(s, 7, index) for s in (A1, A2, A3)]
            self.assertEqual(blind, make_episode_spec(A2, 7, index))
            self.assertEqual(tracked.cups, blind.cups)
            self.assertEqual(blind.box, mutated.box)
            self.assertEqual(tracked.tray.true_load_limit_n, 28.0)
            self.assertEqual(tracked.filled_cup, mutated.filled_cup)
            self.assertEqual(tracked.swapped, mutated.swapped)
            self.assertGreaterEqual(tracked.track_confidence, 0.93)
            self.assertEqual(blind.track_confidence, 0.0)
            self.assertEqual(mutated.track_confidence, 0.0)
            self.assertEqual(tuple(c.entity_id for c in blind.cups), tuple(c.entity_id for c in mutated.cups))
            for before, after in zip(blind.cups, mutated.cups, strict=True):
                self.assertEqual(before.alias_group, "opaque_cup")
                self.assertEqual(after.crush_limit_n, 18.0)
                if before.entity_id == blind.filled_cup:
                    self.assertEqual(before.crush_limit_n, 18.0)
                    self.assertEqual(before, after)
                    self.assertAlmostEqual(before.mass_kg, before.shell_mass_kg + blind.steel_mass_kg)
                else:
                    self.assertEqual(before.crush_limit_n, 8.4)
                    self.assertEqual(before.mass_kg, before.shell_mass_kg)
                    self.assertTrue(0.85 <= after.mass_kg <= 1.05)
            seen_swaps.add(blind.swapped)
            seen_filled.add(blind.filled_cup)
        self.assertEqual(seen_swaps, {False, True})
        self.assertEqual(seen_filled, {"cup_A", "cup_B"})

    def test_noise_key_is_independent_of_action_order(self):
        spec = make_episode_spec(A2, 7, 2)
        first = spec.noise(1, 0, Action.LIFT).standard_normal(8)
        spec.noise(1, 1, Action.PROBE).standard_normal(100)
        np.testing.assert_array_equal(first, spec.noise(1, 0, Action.LIFT).standard_normal(8))
        keys = ((2, 0, Action.LIFT), (1, 1, Action.LIFT), (1, 0, Action.RETRY_LIFT), (1, 0, Action.PROBE))
        for key in keys:
            with self.subTest(key=key):
                self.assertFalse(np.array_equal(first, spec.noise(*key).standard_normal(8)))

    def test_physical_calibration_and_irreversible_failures(self):
        self.assertAlmostEqual(effort_for_mass(0.95, 0.055), ((0.95 + 1.15 * 0.055 + 0.16) * GRAVITY - 3.8) / 20)
        self.assertEqual(effort_for_mass(0.17, 0.01), 0.14)
        self.assertEqual(effort_for_mass(4.0, 0.1), 0.96)
        self.assertGreater(effort_for_damping(0.85, 0.05), effort_for_damping(0.20, 0.05))
        backend = AnalyticH2Backend()
        rng = np.random.default_rng(0)
        fragile = CupTruth("fragile", 0.20, crush_limit_n=8.0)
        self.assertFalse(backend.probe_cup(fragile, rng).irrev_fail)
        self.assertEqual(backend.lift_cup(fragile, 1.5, 0.1, rng).fail_reason, "cup_crush")
        heavy = CupTruth("heavy", 1.05)
        stalled = backend.lift_cup(heavy, 0.17, 0.01, rng)
        self.assertFalse(stalled.lifted)
        self.assertGreater(stalled.obs.measured_mass.mean, 0.85)
        self.assertFalse(stalled.irrev_fail)
        lift = backend.lift_cup(heavy, 1.05, 0.055, rng)
        box = SupportTruth("box_fragile", 5.1)
        self.assertEqual(backend.place_cup_on_support(heavy, lift, box).fail_reason, "box_crush")
        light = CupTruth("light", 0.17)
        lift = backend.lift_cup(light, 0.17, 0.01, rng)
        self.assertTrue(backend.place_cup_on_support(light, lift, box).irrev_fail)
        drawer = DrawerTruth("drawer_1", 0.82, True)
        self.assertTrue(backend.probe_drawer(drawer, rng).hit_mid_stroke_stop)
        self.assertTrue(backend.open_drawer(drawer, 0.82, 0.05, False, rng).hit_latch_jam)
        self.assertTrue(backend.open_drawer(drawer, 0.82, 0.05, True, rng).opened)

    def test_thin_wall_force_margin_including_the_reactive_prior(self):
        spec = make_episode_spec(A2, 0, 0)
        light, heavy = sorted(spec.cups, key=lambda cup: cup.mass_kg)
        backend = AnalyticH2Backend()
        rng = np.random.default_rng(1)
        self.assertEqual(light.crush_limit_n, 8.4)
        self.assertEqual(heavy.crush_limit_n, 18.0)
        for cup in spec.cups:
            self.assertFalse(backend.probe_cup(cup, rng).irrev_fail)
        self.assertTrue(backend.lift_cup(light, 0.17, 0.05, rng).lifted)
        self.assertEqual(backend.lift_cup(light, 0.95, 0.05, rng).fail_reason, "cup_crush")
        self.assertTrue(backend.lift_cup(heavy, 0.95, 0.05, rng).lifted)
        self.assertAlmostEqual(effort_for_mass(CUP_PRIOR.mean, CUP_PRIOR.std), 0.30663125)
        for cup in spec.cups:
            lift = backend.lift_cup(cup, CUP_PRIOR.mean, CUP_PRIOR.std, rng)
            self.assertAlmostEqual(3.2 + 16.5 * lift.effort_used, 8.259415625)
            self.assertTrue(lift.lifted)


class PolicyTests(unittest.TestCase):
    def test_a1_uses_observed_fill_and_tracked_swap(self):
        for index in range(12):
            with self.subTest(index=index):
                spec = make_episode_spec(A1, 0, index)
                full = run_episode(AnalyticH2Backend(), spec, FULL_METHOD)
                ablated = run_episode(AnalyticH2Backend(), spec, "physmem_no_event_prop")
                self.assertTrue(full.success)
                self.assertEqual(full.probes, 0)
                self.assertEqual(ablated.probes, 1)
                self.assertEqual(full.cup_routes, ablated.cup_routes)
                self.assertEqual(full.precond_cache_hits, 2)
                self.assertEqual(full.precond_recomputations, 4)
                for index, cup in enumerate(spec.cups, start=1):
                    self.assertEqual(
                        full.cup_routes[f"track_{index}"],
                        "tray_sturdy" if cup.entity_id == spec.filled_cup else "box_fragile",
                    )

    def test_a2_one_probe_resolves_both_tracks(self):
        for index in range(8):
            spec = make_episode_spec(A2, 5, index)
            for method, count in ((FULL_METHOD, 1), ("physmem_no_mutual_excl", 2), ("always_probe_asid", 2)):
                with self.subTest(index=index, method=method):
                    backend = RecordingBackend()
                    record = run_episode(backend, spec, method)
                    probes = [call[1] for call in backend.calls if call[0] == "probe_cup"]
                    self.assertEqual(probes, list(spec.cups[:count]))
                    self.assertEqual(record.probes, count)
                    self.assertTrue(record.success)
                    self.assertFalse(record.irrev_fail)
                    if method == FULL_METHOD:
                        self.assertGreater(record.aliasing_std_before_probe["track_2"], 0.30)
        hard = run_episode(AnalyticH2Backend(), make_episode_spec(A2, 5, 0), "hard_id_no_matrix_w")
        self.assertEqual(hard.aliasing_std_before_probe, {"track_1": 0.0, "track_2": 0.0})
        self.assertEqual(hard.probes, 0)

    def test_a2_hard_id_crushes_empty_cup_only_when_blind_swap_changes_identity(self):
        swapped = set()
        for seed in range(3):
            for index in range(12):
                spec = make_episode_spec(A2, seed, index)
                swapped.add(spec.swapped)
                with self.subTest(seed=seed, index=index, swapped=spec.swapped):
                    backend = RecordingBackend()
                    hard = run_episode(backend, spec, "hard_id_no_matrix_w")
                    full = run_episode(AnalyticH2Backend(), spec, FULL_METHOD)
                    self.assertEqual(hard.probes, 0)
                    self.assertEqual(hard.irrev_fail, spec.swapped)
                    self.assertEqual(hard.success, not spec.swapped)
                    self.assertTrue(full.success)
                    self.assertFalse(full.irrev_fail)
                    self.assertEqual(full.probes, 1)
                    if spec.swapped:
                        self.assertEqual(hard.fail_reason, "cup_crush")
                        crushed = [call[1] for call in backend.calls
                                   if call[0] == "lift_cup" and call[2].fail_reason == "cup_crush"]
                        self.assertEqual(len(crushed), 1)
                        self.assertEqual(crushed[0].mass_kg, crushed[0].shell_mass_kg)
        self.assertEqual(swapped, {False, True})

    def test_a3_mass_residual_enables_diversion_before_contact_with_box(self):
        spec = make_episode_spec(A3, 0, 0)
        full_backend, ablated_backend = RecordingBackend(), RecordingBackend()
        full = run_episode(full_backend, spec, FULL_METHOD)
        disabled = run_episode(ablated_backend, spec, "physmem_no_conflict_veto")
        self.assertEqual(full.probes, 1)
        self.assertEqual(disabled.probes, 1)
        self.assertEqual(full.lift_retries, 1)
        self.assertEqual(full.lift_mass_estimates, disabled.lift_mass_estimates)
        self.assertEqual(full.pre_lift_routes["track_2"], "box_fragile")
        self.assertEqual(full.cup_routes, {"track_1": "tray_sturdy", "track_2": "tray_sturdy"})
        self.assertEqual(disabled.cup_routes["track_2"], "box_fragile")
        self.assertTrue(full.stale_conflict_detected)
        self.assertTrue(full.success)
        self.assertFalse(full.irrev_fail)
        self.assertFalse(disabled.stale_conflict_detected)
        self.assertFalse(disabled.success)
        self.assertTrue(disabled.irrev_fail)
        self.assertEqual(disabled.fail_reason, "box_crush")
        self.assertGreater(full.vlm_wakeups, disabled.vlm_wakeups)
        calls = [call for call in full_backend.calls if call[1] == spec.cups[1]]
        self.assertEqual([call[0] for call in calls], ["lift_cup", "lift_cup", "place_cup"])
        self.assertGreater(calls[0][2].obs.measured_mass.mean, 0.85)
        self.assertFalse(calls[0][2].lifted)
        self.assertTrue(calls[1][2].lifted)

    def test_b_retains_latch_and_damping_and_resets_cup_contents(self):
        spec = make_episode_spec(B, 2, 0)
        full_backend = RecordingBackend()
        full = run_episode(full_backend, spec, FULL_METHOD)
        no_event = run_episode(AnalyticH2Backend(), spec, "physmem_no_event_prop")
        always = run_episode(AnalyticH2Backend(), spec, "always_probe_asid")
        reactive = run_episode(AnalyticH2Backend(), spec, "reactive_no_history")
        self.assertTrue(full.success)
        self.assertEqual(full.discovery_probes, 3)
        self.assertEqual(full.discovery_fail_reason, "none")
        self.assertEqual((full.probes, no_event.probes, always.probes, reactive.probes), (1, 1, 3, 0))
        self.assertEqual(full.cup_routes, {"cup_s1": "tray_sturdy"})
        self.assertEqual(no_event.fail_reason, "drawer_stall")
        self.assertEqual(reactive.fail_reason, "latch_jam")
        self.assertGreater(full.drawer_efforts["drawer_2"], no_event.drawer_efforts["drawer_2"])
        opens = [call for call in full_backend.calls if call[0] == "open_drawer"]
        self.assertEqual([call[1].session for call in opens], [1, 1, 2, 2])
        self.assertEqual([call[2] for call in opens], [True, False, True, False])
        self.assertEqual(opens[-1][1].tool_mass_kg, 0.85)
        probes = [call[1] for call in full_backend.calls if call[0] == "probe_cup"]
        self.assertEqual([cup.mass_kg for cup in probes], [0.17, 0.95])
        self.assertEqual([cup.crush_limit_n for cup in probes], [8.4, 18.0])

    def test_all_methods_use_identical_truth_and_contact_noise(self):
        for scenario in SCENARIOS:
            spec = make_episode_spec(scenario, 1, 4)
            mass_observations = []
            for method in METHODS:
                with self.subTest(scenario=scenario, method=method):
                    backend = RecordingBackend()
                    record = run_episode(backend, spec, method)
                    lifts = [call for call in backend.calls if call[0] == "lift_cup" and call[1] == spec.cups[0]]
                    self.assertTrue(lifts)
                    mass_observations.append(lifts[0][2].obs.measured_mass)
                    if method == "reactive_no_history":
                        self.assertEqual(record.probes, 0)
                        self.assertEqual(record.precond_cache_hits, 0)
                        self.assertEqual(record.precond_recomputations, 0)
            self.assertTrue(all(obs == mass_observations[0] for obs in mass_observations))


class MuJoCoAdapterTests(unittest.TestCase):
    def test_cup_scene_uses_uniform_visual_limit_and_preserves_physical_limit(self):
        @dataclass(frozen=True)
        class ObjectSpec:
            mass: float
            crush_limit: float

        spec = make_episode_spec(A2, 0, 0)
        backend = FrankaMuJoCoH2Backend.__new__(FrankaMuJoCoH2Backend).for_episode(spec)
        backend._panda_dir = ROOT
        backend._cup_object = lambda cup: ObjectSpec(cup.mass_kg, cup.crush_limit_n)
        backend._build_scene = Mock(return_value=(
            '<mujoco><worldbody><body name="target_obj" pos="0.02 0 0.05">'
            '<freejoint/><geom name="shell"/></body></worldbody></mujoco>'
        ))
        backend._session_type = Mock(return_value=SimpleNamespace())
        rng = np.random.default_rng(0)

        for cup in spec.cups:
            _, rollout_obj, _ = backend._cup_scene(cup, rng)
            self.assertEqual(rollout_obj.crush_limit, cup.crush_limit_n)
        visual_objects = [call.args[0] for call in backend._build_scene.call_args_list]
        self.assertEqual([obj.crush_limit for obj in visual_objects], [8.4, 8.4])
        self.assertEqual([obj.mass for obj in visual_objects], [cup.mass_kg for cup in spec.cups])
        backend._session_type.assert_called_once()

    def test_box_failure_persists_from_deflection_with_read_only_model(self):
        @dataclass(frozen=True)
        class Model:
            def body(self, name):
                return SimpleNamespace(id=0)

            def geom(self, name):
                return SimpleNamespace(id=0)

            def joint(self, name):
                return SimpleNamespace(qposadr=[7 if name == "h2_box_deflection" else 0])

        spec = make_episode_spec(A2, 0, 0)
        backend = FrankaMuJoCoH2Backend.__new__(FrankaMuJoCoH2Backend).for_episode(spec)
        backend._cup_object = Mock(return_value=SimpleNamespace(half_height=0.05))
        backend._cup_contacts = Mock(return_value=True)
        backend._tilt_deg = Mock(return_value=0.0)
        data = SimpleNamespace(
            xpos=np.zeros((1, 3)), qpos=np.zeros(8), body=lambda _: SimpleNamespace(xpos=np.zeros(3)),
        )
        session = SimpleNamespace(
            model=Model(), data=data, open_and_retract=Mock(),
            ctrl=SimpleNamespace(tcp_pose=lambda: (np.zeros(3), np.eye(3)), step_osc=Mock()),
        )
        backend._cup_sessions[spec.cups] = session
        cup = min(spec.cups, key=lambda truth: truth.mass_kg)
        lift = AnalyticH2Backend().lift_cup(cup, 0.17, 0.05, np.random.default_rng(0))
        for load, expected_failure in ((1.7, False), (9.0, True), (1.7, True)):
            with self.subTest(load=load, expected_failure=expected_failure):
                data.qpos[-1] = -load / BOX_STIFFNESS
                backend._pending_lift = (cup, lift)
                placement = backend.place_cup_on_support(cup, lift, spec.box)
                self.assertEqual(placement.placed, not expected_failure)
                self.assertEqual(placement.irrev_fail, expected_failure)
                self.assertEqual(placement.fail_reason, "box_crush" if expected_failure else "none")
        self.assertEqual(backend.for_episode(spec)._crushed_supports, set())


class StatisticsTests(unittest.TestCase):
    def test_student_cis_use_seed_sample_std_and_exact_small_df(self):
        summary = summarize_seed_means([1.0, 2.0, 3.0])
        self.assertEqual(summary["seed_means"], [1.0, 2.0, 3.0])
        self.assertEqual(summary["mean"], 2.0)
        self.assertEqual(summary["std"], 1.0)
        self.assertAlmostEqual(summary["ci95"], 4.3026527297 / math.sqrt(3), places=10)
        many = summarize_seed_means(list(range(61)))
        self.assertAlmostEqual(many["ci95"] * math.sqrt(61) / many["std"], 2.0002978220, places=9)
        self.assertIsNone(summarize_seed_means([8.0])["ci95"])

    def test_paired_student_test_sign_and_degenerate_cases(self):
        comparison = paired_seed_comparison([1.0, 3.0], [0.0, 1.0])
        self.assertEqual(comparison["seed_means"], [1.0, 2.0])
        self.assertEqual(comparison["mean"], 1.5)
        self.assertAlmostEqual(comparison["p_value"], 2.0 * math.atan(1 / 3) / math.pi, places=12)
        self.assertEqual(paired_seed_comparison([1, 2], [1, 2])["p_value"], 1.0)
        self.assertEqual(paired_seed_comparison([1, 2], [2, 3])["p_value"], 0.0)
        self.assertIsNone(paired_seed_comparison([1], [0])["p_value"])
        with self.assertRaises(ValueError):
            paired_seed_comparison([1, 2], [0])

    def test_aggregate_all_28_cells_and_seed_level_pairing(self):
        data = evaluate_benchmark(lambda _: AnalyticH2Backend(), seeds=(9, 3, 5), episodes_per_scenario=3)
        self.assertEqual(data["seeds"], [9, 3, 5])
        self.assertEqual(tuple(data["summary"]), SCENARIOS)
        self.assertEqual(len(data["episodes"]), 4 * 7 * 3 * 3)
        for scenario, cells in data["summary"].items():
            self.assertEqual(tuple(cells), tuple(METHODS))
            for name, measures in cells.items():
                self.assertEqual(tuple(measures), METRICS)
                self.assertEqual(len(measures["success"]["seed_means"]), 3)
                for seed_idx, seed in enumerate(data["seeds"]):
                    episodes = [row for row in data["episodes"] if
                                (row["scenario"], row["method"], row["seed"]) == (scenario, name, seed)]
                    cache_rates = []
                    for episode in episodes:
                        hits = episode["precond_cache_hits"]
                        lookups = hits + episode["precond_recomputations"]
                        rate = hits / lookups if lookups else 0.0
                        self.assertEqual(episode["precond_cache_hit_rate"], rate)
                        cache_rates.append(rate)
                    self.assertAlmostEqual(measures["precond_cache_hit_rate"]["seed_means"][seed_idx],
                                           sum(cache_rates) / len(cache_rates))
                    self.assertAlmostEqual(measures["lift_retries"]["seed_means"][seed_idx],
                                           sum(row["lift_retries"] for row in episodes) / len(episodes))
                if name == FULL_METHOD:
                    continue
                paired = data["paired_vs_physmem_full"][scenario][name]
                self.assertEqual(tuple(paired), PAIRED_METRICS)
                for metric in PAIRED_METRICS:
                    expected = np.subtract(measures[metric]["seed_means"], cells[FULL_METHOD][metric]["seed_means"])
                    np.testing.assert_array_equal(expected, paired[metric]["seed_means"])

    def test_validates_duplicate_seeds_and_unknown_filters(self):
        factory = lambda _: AnalyticH2Backend()
        with self.assertRaises(ValueError):
            evaluate_benchmark(factory, seeds=(1, 1), episodes_per_scenario=1)
        with self.assertRaises(ValueError):
            evaluate_benchmark(factory, seeds=(1,), episodes_per_scenario=1, methods=("bad",))


class CliTests(unittest.TestCase):
    def test_analytic_cli_output_and_filtered_schema(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "benchmark.json"
            output.write_text("{}", encoding="utf-8")
            run = subprocess.run(
                [sys.executable, str(CLI), "--backend", "analytic", "--seeds", "2",
                 "--episodes-per-scenario", "3", "--scenarios", A3, B, "--methods",
                 "physmem_no_conflict_veto", FULL_METHOD, "--out-json", str(output)],
                cwd=temp, capture_output=True, text=True, check=True,
            )
            self.assertEqual(run.stderr, "")
            self.assertIn("| Scenario | Method | Success | Irrev. fail | Probes | Lift retries | Stale conflict |",
                          run.stdout)
            self.assertIn(f"| {A3} | {FULL_METHOD} |", run.stdout)
            self.assertIn(f"| {B} | physmem_no_conflict_veto |", run.stdout)
            self.assertEqual(list(Path(temp).iterdir()), [output])
            data = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["backend"], "analytic")
        self.assertEqual(tuple(data["summary"]), (A3, B))
        self.assertEqual(data["methods"], ["physmem_no_conflict_veto", FULL_METHOD])
        self.assertEqual(len(data["episodes"]), 24)
        self.assertEqual(data["summary"][A3][FULL_METHOD]["stale_conflict_detected"]["mean"], 1.0)
        self.assertGreater(data["summary"][A3][FULL_METHOD]["lift_retries"]["mean"], 0.0)
        for row in data["episodes"]:
            self.assertIs(type(row["success"]), bool)
            self.assertIs(type(row["probes"]), int)
            self.assertIs(type(row["fail_reason"]), str)
            self.assertGreaterEqual(row["elapsed_s"], 0.0)

    def test_analytic_import_and_main_work_without_simulator_packages(self):
        code = """
import sys
sys.modules["mujoco"] = None
sys.modules["torch"] = None
from scripts.run_franka_h2_physmem_benchmark import main
raise SystemExit(main(sys.argv[1:]))
"""
        with TemporaryDirectory() as temp:
            result = subprocess.run(
                [sys.executable, "-c", code, "--backend", "analytic", "--seeds", "1",
                 "--episodes-per-scenario", "1", "--scenarios", A1, "--methods", FULL_METHOD,
                 "--out-json", str(Path(temp) / "out.json")],
                cwd=ROOT, capture_output=True, text=True, check=True,
            )
            self.assertEqual(result.stderr, "")
            data = json.loads((Path(temp) / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(data["paired_vs_physmem_full"][A1], {})
            self.assertIsNone(data["summary"][A1][FULL_METHOD]["success"]["ci95"])

    def test_atomic_write_preserves_existing_destination_on_failure(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "benchmark.json"
            output.write_text('{"previous": true}', encoding="utf-8")
            with patch("scripts.run_franka_h2_physmem_benchmark.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    write_json_atomic(output, {"new": True})
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), {"previous": True})
            self.assertEqual(list(Path(temp).iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
