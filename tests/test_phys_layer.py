"""Unit tests for the PhysBelief physical intuition layer (CIG, Bi-WM memory, stop parser)
and verified paper benchmark JSON artifacts."""
from __future__ import annotations

import json
import py_compile
import unittest
from pathlib import Path

from src.phys_layer import (
    ARTICULATED_RESISTANCE_SPEC,
    ART_WAKEUP_V2_PROMPT,
    RIGID_MASS_SPEC,
    PhysicalBeliefState,
    PhysicalMemoryStore,
    build_counterfactual_prompt,
    compute_safe_grip_force,
    effort_for_mass,
    parse_counterfactual_to_belief,
    parse_stop_hypotheses,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "franka_7dof"


class TestPhysLayerCIGAndArtifacts(unittest.TestCase):
    def test_cig_prompt_contains_counterfactual_invariance_query(self) -> None:
        p_rigid = build_counterfactual_prompt(RIGID_MASS_SPEC)
        p_art = build_counterfactual_prompt(ARTICULATED_RESISTANCE_SPEC)
        self.assertIn("internal mass", p_rigid)
        self.assertIn("pixels", p_rigid.lower())
        self.assertIn("internal", p_art.lower())

    def test_cig_parser_separates_opaque_vs_clear_priors(self) -> None:
        raw_opaque = json.dumps({
            "wall_transparency": "opaque",
            "observed_fill": "hidden",
            "pixels_would_change": False,
            "visually_identifiable": False,
            "visual_mass_kg": 0.70,
        })
        b_op = parse_counterfactual_to_belief(raw_opaque, RIGID_MASS_SPEC)
        self.assertEqual(b_op.action, "probe_first")
        self.assertGreaterEqual(b_op.sigma, 0.30)

        raw_clear = json.dumps({
            "wall_transparency": "transparent",
            "observed_fill": "low",
            "pixels_would_change": True,
            "visually_identifiable": True,
            "visual_mass_kg": 0.22,
        })
        b_cl = parse_counterfactual_to_belief(raw_clear, RIGID_MASS_SPEC)
        self.assertEqual(b_cl.action, "direct_lift")
        self.assertLessEqual(b_cl.sigma, 0.16)
        self.assertGreater(compute_safe_grip_force(1.25, 0.08), compute_safe_grip_force(0.20, 0.08))

    @unittest.skipIf(PhysicalMemoryStore is None, "torch runtime not installed")
    def test_memory_store_cache_and_effort_monotonicity(self) -> None:
        store = PhysicalMemoryStore()
        self.assertIsNone(store.lookup("obj_a"))
        st = PhysicalBeliefState(mu_mass_kg=1.22, sigma_mass_kg=0.04, source="inverse_wm")
        store.commit("obj_a", st)
        rec = store.lookup("obj_a")
        self.assertIsNotNone(rec)
        self.assertAlmostEqual(rec.mu_mass_kg, 1.22, places=3)
        self.assertGreater(effort_for_mass(1.25), effort_for_mass(0.20))

    @unittest.skipIf(parse_stop_hypotheses is None, "mujoco/torch runtime not installed")
    def test_stop_hypothesis_parser_returns_valid_top2(self) -> None:
        self.assertIn("child_latch", ART_WAKEUP_V2_PROMPT)
        raw = json.dumps({
            "stop_type": "child_latch",
            "alt_stop_type": "obstacle_block",
            "confidence": "high",
        })
        hyp = parse_stop_hypotheses(raw)
        self.assertEqual(hyp["stop_type"], "child_latch")
        self.assertEqual(hyp["alt_stop_type"], "obstacle_block")

    def test_new_scripts_compile_cleanly(self) -> None:
        for script_name in (
            "run_vlm_scaling_diagnosis.py",
            "run_cig_epistemic_eval.py",
            "run_ood_10x_benchmark.py",
            "build_paper_figures.py",
        ):
            py_compile.compile(str(REPO_ROOT / "scripts" / script_name), doraise=True)

    def test_verified_paper_result_jsons_present_and_consistent(self) -> None:
        d_scale = json.loads((RESULTS_DIR / "vlm_scaling_diagnosis_360.json").read_text())
        self.assertEqual(d_scale["n_scenes"], 360)

        d_cig = json.loads((RESULTS_DIR / "cig_epistemic_eval_3vlm.json").read_text())
        self.assertIn("part1_h1_v3", d_cig)
        self.assertIn("part2_noncup_articulated", d_cig)

        d_ood = json.loads((RESULTS_DIR / "ood_suite_10x_5seed.json").read_text())
        self.assertEqual(d_ood["meta"]["scale"], 10)
        self.assertEqual(d_ood["meta"]["n_seeds"], 5)
        self.assertEqual(d_ood["meta"]["steps_per_method"], 6700)


if __name__ == "__main__":
    unittest.main()
