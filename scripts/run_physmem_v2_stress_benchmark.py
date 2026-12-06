#!/usr/bin/env python3
"""Quantitative 4-suite stress & ablation benchmark for PhysMem v2 upgrades.

Evaluates:
  1. Multimodal exact mixture vs single-Gaussian moment-matching safety gating
  2. Large-K Sinkhorn scalability (K=2..32): accuracy vs exact, latency, probe savings
  3. Compound occlusion + unobserved mutation (K=3): in_place vs detach_on_ambiguous (Ghost Slot)
  4. Noisy VLM event-stream closed-loop stress test (0%/15%/30%/50% corruption + secret refill)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.belief import (
    AliasingGroupBelief,
    CausalMutation,
    ContactObservation,
    ExtrinsicState,
    Gaussian1D,
    GaussianMixture1D,
    IntrinsicCore,
    PhysicalEntity,
    PhysMemoryStore,
    PreconditionEngine,
)
from src.belief.h2_eval_runner import (
    AnalyticH2Backend,
    BOX_RATING,
    CupTruth,
    EMPTY_CUP_CRUSH_LIMIT_N,
    FILLED_CUP_CRUSH_LIMIT_N,
    GRAVITY,
    SupportTruth,
)

G = Gaussian1D


def _cup_entity(eid: str, shell_kg: float, group: str, content_kg: float = 0.0) -> PhysicalEntity:
    return PhysicalEntity(
        eid, eid, group, "container",
        IntrinsicCore(G(shell_kg, 0.015), G(0.50, 0.08), G(18.0, 0.5)),
        ExtrinsicState(content_mass=G(content_kg, 0.012)),
    )


def _box_entity(eid: str = "box_fragile", limit_n: float = 5.0) -> PhysicalEntity:
    return PhysicalEntity(
        eid, eid, "", "fixture",
        IntrinsicCore(G(0.15, 0.02), G(0.50, 0.08), G(limit_n, 0.20)),
    )


# ---------------------------------------------------------------------------
# Suite 1: Exact Multimodal Mixture vs Single-Gaussian Moment-Matching
# ---------------------------------------------------------------------------
def run_suite1_multimodal(seeds: int = 5, episodes: int = 40) -> dict[str, Any]:
    rng = np.random.default_rng(202601)
    # 1A: All-safe bimodal (two visually identical cups: 0.15 kg & 0.42 kg, box limit ~5.0 N -> both safe!)
    v1_false_alarms = 0
    v2_false_alarms = 0
    total_a = seeds * episodes
    for _ in range(total_a):
        limit_n = float(rng.uniform(4.9, 5.4))
        m1 = float(rng.uniform(0.14, 0.17))
        m2 = float(rng.uniform(0.40, 0.43))
        mix = GaussianMixture1D(((0.5, G(m1, 0.015)), (0.5, G(m2, 0.015))))
        box = G(limit_n, 0.20)
        p_moment = mix.total_gaussian.scale(GRAVITY).prob_leq(box)
        p_exact = mix.scale(GRAVITY).prob_leq(box)
        if p_moment < 0.95:
            v1_false_alarms += 1
        if p_exact < 0.95:
            v2_false_alarms += 1

    # 1B: Skewed bimodal hazard (94% empty 0.17 kg + 6% heavy 0.85 kg -> std ≈ 0.161 < 0.18!)
    v1_missed_hazards = 0
    v1_catastrophic = 0
    v2_missed_hazards = 0
    v2_catastrophic = 0
    total_b = seeds * episodes * 5
    for _ in range(total_b):
        is_heavy = bool(rng.random() < 0.06)
        store = PhysMemoryStore(
            [
                _cup_entity("cup_light", 0.17, "cups"),
                _cup_entity("cup_heavy", 0.17, "cups", content_kg=0.68),
                _box_entity("box", 5.0),
            ],
            [AliasingGroupBelief("cups", ["T1", "T2"], ["cup_light", "cup_heavy"], [0.94, 0.06])],
        )
        eng_v1 = PreconditionEngine(store)
        eng_v1.register_action_safe("act", "T1", sigma_mass_thresh=0.18, reject_multimodal=False)
        eng_v2 = PreconditionEngine(store)
        eng_v2.register_action_safe("act", "T1", sigma_mass_thresh=0.18, reject_multimodal=True)
        if eng_v1.evaluate("act").status == "VALID":
            v1_missed_hazards += 1
            if is_heavy:
                v1_catastrophic += 1
        if eng_v2.evaluate("act").status == "VALID":
            v2_missed_hazards += 1
            if is_heavy:
                v2_catastrophic += 1

    return {
        "all_safe_bimodal": {
            "trials": total_a,
            "v1_moment_false_alarm_rate": round(v1_false_alarms / total_a, 4),
            "v2_exact_false_alarm_rate": round(v2_false_alarms / total_a, 4),
        },
        "skewed_bimodal_hazard": {
            "trials": total_b,
            "v1_missed_probe_rate": round(v1_missed_hazards / total_b, 4),
            "v1_catastrophic_rate": round(v1_catastrophic / total_b, 4),
            "v2_missed_probe_rate": round(v2_missed_hazards / total_b, 4),
            "v2_catastrophic_rate": round(v2_catastrophic / total_b, 4),
        },
    }


# ---------------------------------------------------------------------------
# Suite 2: Large-K Sinkhorn Scalability (K = 2, 4, 6, 8, 12, 20, 32)
# ---------------------------------------------------------------------------
def run_suite2_large_k(trials_per_k: int = 40) -> dict[str, Any]:
    rng = np.random.default_rng(202602)
    rows: list[dict[str, Any]] = []
    for k in (2, 4, 6, 8, 12, 20, 32):
        latencies_ms: list[float] = []
        max_ds_err = 0.0
        max_exact_diff: float | None = 0.0 if k <= 6 else None
        probes_list: list[int] = []
        successes = 0
        # Warmup once per K to avoid first-call allocator jitter.
        warm_names = [f"w_{i}" for i in range(k)]
        warm_tracks = [f"W{i}" for i in range(k)]
        warm_store = PhysMemoryStore(
            [_cup_entity(n, 0.17, "warm", content_kg=0.78 if i == 0 else 0.0) for i, n in enumerate(warm_names)],
            [AliasingGroupBelief("warm", warm_tracks, warm_names, inference_mode="sinkhorn")],
        )
        warm_store.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "warm", "track_confidence": 0.0})])
        warm_store.relocalize_track("W0", ContactObservation(measured_mass=G(0.95, 0.025)), evidence_level=3)
        for t in range(trials_per_k):
            heavy_idx = int(rng.integers(k))
            names = [f"cup_{i}" for i in range(k)]
            tracks = [f"T{i}" for i in range(k)]
            ents = [_cup_entity(n, 0.17, "rack", content_kg=0.78 if i == 0 else 0.0) for i, n in enumerate(names)]
            ents.append(_box_entity("box", 5.0))
            store = PhysMemoryStore(ents, [AliasingGroupBelief("rack", tracks, names, inference_mode="sinkhorn")])
            store.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "rack", "track_confidence": 0.0})])

            if k <= 6 and t < 10:
                ex_store = PhysMemoryStore(
                    [_cup_entity(n, 0.17, "rack", content_kg=0.78 if i == 0 else 0.0) for i, n in enumerate(names)],
                    [AliasingGroupBelief("rack", tracks, names, inference_mode="exact")],
                )
                ex_store.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "rack", "track_confidence": 0.0})])
                first_obs = ContactObservation(measured_mass=G(0.95 if heavy_idx == 0 else 0.17, 0.025))
                ex_store.relocalize_track("T0", first_obs, evidence_level=3)
                sk_copy = PhysMemoryStore(
                    [_cup_entity(n, 0.17, "rack", content_kg=0.78 if i == 0 else 0.0) for i, n in enumerate(names)],
                    [AliasingGroupBelief("rack", tracks, names, inference_mode="sinkhorn")],
                )
                sk_copy.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "rack", "track_confidence": 0.0})])
                sk_copy.relocalize_track("T0", first_obs, evidence_level=3)
                diff = float(np.max(np.abs(
                    ex_store.get_aliasing_group("rack").association_matrix()
                    - sk_copy.get_aliasing_group("rack").association_matrix()
                )))
                assert max_exact_diff is not None
                max_exact_diff = max(max_exact_diff, diff)

            checks = PreconditionEngine(store)
            # Bonferroni family-wise risk budget so a single heavy outlier among K items is never ignored.
            alpha_track = min(0.05, 0.25 / k)
            for tid in tracks:
                checks.register_stack_safe(f"s/{tid}", tid, "box", alpha=alpha_track)

            probes = 0
            all_correct = True
            for i, tid in enumerate(tracks):
                verdict = checks.evaluate(f"s/{tid}")
                if verdict.status == "UNCERTAIN":
                    obs_mass = (0.95 if i == heavy_idx else 0.17) + float(rng.normal(0.0, 0.015))
                    t0 = time.perf_counter()
                    store.relocalize_track(tid, ContactObservation(measured_mass=G(obs_mass, 0.025)), evidence_level=3)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    probes += 1
                    mat = store.get_aliasing_group("rack").association_matrix()
                    err = max(
                        float(np.max(np.abs(mat.sum(axis=1) - 1.0))),
                        float(np.max(np.abs(mat.sum(axis=0) - 1.0))),
                    )
                    max_ds_err = max(max_ds_err, err)
                    verdict = checks.evaluate(f"s/{tid}")
                expected_safe = (i != heavy_idx)
                if (verdict.status == "VALID") != expected_safe:
                    all_correct = False
            probes_list.append(probes)
            successes += int(all_correct)

        rows.append({
            "K": k,
            "success_rate": round(successes / trials_per_k, 4),
            "mean_probes": round(float(np.mean(probes_list)), 2),
            "always_probe_baseline": float(k),
            "probe_reduction_pct": round((1.0 - float(np.mean(probes_list)) / k) * 100.0, 1),
            "median_update_ms": round(float(np.median(latencies_ms)), 3),
            "p95_update_ms": round(float(np.percentile(latencies_ms, 95)), 3),
            "max_doubly_stochastic_err": float(f"{max_ds_err:.2e}"),
            "max_exact_diff_first_probe": None if max_exact_diff is None else float(f"{max_exact_diff:.2e}"),
        })
    return {"scaling_table": rows}


# ---------------------------------------------------------------------------
# Suite 3: Compound Occlusion + Secret Mutation on K=3 (Ghost Slot Detachment)
# ---------------------------------------------------------------------------
def run_suite3_compound_detachment(seeds: int = 5, episodes: int = 30) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for policy in ("in_place", "detach_on_ambiguous"):
        history_corrupted = 0
        cascading_conflicts = 0
        routing_success = 0
        retro_identified = 0
        total = seeds * episodes
        for seed in range(seeds):
            rng = np.random.default_rng(202603 + seed * 97)
            for _ in range(episodes):
                # True 3 distinct cups: A=0.17 (safe for box), B=0.62 (tray), C=1.05 (tray)
                orig_masses = {"cup_A": 0.17, "cup_B": 0.62, "cup_C": 1.05}
                perm = list(rng.permutation(["cup_A", "cup_B", "cup_C"]))
                mutated_track_idx = 0  # First probed track is secretly overloaded to 1.80 kg!
                mutated_orig_id = perm[mutated_track_idx]
                true_masses = [
                    1.80 if idx == mutated_track_idx else orig_masses[eid]
                    for idx, eid in enumerate(perm)
                ]

                store = PhysMemoryStore(
                    [
                        _cup_entity("cup_A", 0.17, "trio", content_kg=0.0),
                        _cup_entity("cup_B", 0.17, "trio", content_kg=0.45),
                        _cup_entity("cup_C", 0.17, "trio", content_kg=0.88),
                        _box_entity("box", 5.0),
                    ],
                    [AliasingGroupBelief("trio", ["T1", "T2", "T3"], ["cup_A", "cup_B", "cup_C"])],
                )
                store.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "trio", "track_confidence": 0.0})])
                checks = PreconditionEngine(store)
                for tid in ("T1", "T2", "T3"):
                    checks.register_stack_safe(f"s/{tid}", tid, "box")

                # Probe T1 (the secretly overloaded cup)
                m0 = true_masses[0] + float(rng.normal(0.0, 0.015))
                store.relocalize_track(
                    "T1", ContactObservation(measured_mass=G(m0, 0.025)),
                    auto_override_on_stale=True, stale_override_policy=policy,
                )
                # Check if any unmutated original entity was corrupted!
                corrupted = any(
                    abs(store.get_entity(eid).effective_mass.mean - orig_masses[eid]) > 0.10
                    for eid in ("cup_A", "cup_B", "cup_C")
                    if eid != mutated_orig_id
                )
                history_corrupted += int(corrupted)

                # Now probe remaining T2, T3
                had_cascade = False
                for idx, tid in ((1, "T2"), (2, "T3")):
                    verdict = checks.evaluate(f"s/{tid}")
                    if verdict.status == "UNCERTAIN" or store.marginal_belief(tid).is_multimodal:
                        mi = true_masses[idx] + float(rng.normal(0.0, 0.015))
                        res = store.relocalize_track(
                            tid, ContactObservation(measured_mass=G(mi, 0.025)),
                            auto_override_on_stale=True, stale_override_policy=policy,
                        )
                        if res.status == "STALE_MEMORY_CONFLICT":
                            had_cascade = True
                cascading_conflicts += int(had_cascade)

                # Verify routing safety for all 3 tracks
                ok = True
                for idx, tid in enumerate(("T1", "T2", "T3")):
                    should_box = true_masses[idx] * GRAVITY <= 5.0
                    if (checks.evaluate(f"s/{tid}").status == "VALID") != should_box:
                        ok = False
                routing_success += int(ok)

                # Check retroactive identification of mutated_orig_id via ghost slot
                grp = store.get_aliasing_group("trio")
                ghost_rows = [i for i, tid in enumerate(grp.track_ids) if tid.startswith("__ghost_")]
                if ghost_rows:
                    mat = grp.association_matrix()[ghost_rows[0]]
                    if grp.entity_ids[int(mat.argmax())] == mutated_orig_id and float(mat.max()) > 0.99:
                        retro_identified += 1

        out[policy] = {
            "episodes": total,
            "routing_success_rate": round(routing_success / total, 4),
            "unmutated_entity_corruption_rate": round(history_corrupted / total, 4),
            "cascading_false_conflict_rate": round(cascading_conflicts / total, 4),
            "retroactive_attribution_rate": round(retro_identified / total, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Suite 4: Noisy VLM Event-Stream Closed-Loop Stress Test
# ---------------------------------------------------------------------------
def _run_noisy_vlm_episode(
    backend: AnalyticH2Backend,
    rng: np.random.Generator,
    mode: str,
    fault_kind: str,
) -> dict[str, Any]:
    """Run one 2-cup closed-loop episode under a VLM fault or genuine secret refill."""
    shell = float(rng.uniform(0.16, 0.18))
    steel = float(rng.uniform(0.75, 0.90))
    box = SupportTruth("box_fragile", float(rng.uniform(4.8, 5.5)))
    tray = SupportTruth("tray_sturdy", 28.0)

    # Determine ground-truth cups at [T1, T2] and what the VLM reports.
    vlm_events: list[CausalMutation] = []
    if fault_kind == "clean":
        # cup_A filled, observed tracked swap
        cups = (
            CupTruth("cup_B", shell, shell, EMPTY_CUP_CRUSH_LIMIT_N),
            CupTruth("cup_A", shell + steel, shell, FILLED_CUP_CRUSH_LIMIT_N),
        )
        vlm_events = [
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel_block"}, confidence=0.95, actor="vlm"),
            CausalMutation("SWAP_OR_OCCLUDE", {
                "alias_group": "cups", "track_confidence": 0.96,
                "track_permutation": {"T1": "T2", "T2": "T1"},
            }, confidence=0.96, actor="vlm"),
        ]
    elif fault_kind == "false_fill":
        # Both cups are actually empty, but VLM hallucinates FILL(cup_A)!
        cups = (
            CupTruth("cup_A", shell, shell, EMPTY_CUP_CRUSH_LIMIT_N),
            CupTruth("cup_B", shell, shell, EMPTY_CUP_CRUSH_LIMIT_N),
        )
        vlm_events = [
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel_block"},
                           confidence=float(rng.uniform(0.70, 0.95)), actor="vlm"),
        ]
    elif fault_kind == "missed_swap":
        # cup_A filled, human swaps T1<->T2 behind brief occlusion, VLM misses SWAP!
        cups = (
            CupTruth("cup_B", shell, shell, EMPTY_CUP_CRUSH_LIMIT_N),
            CupTruth("cup_A", shell + steel, shell, FILLED_CUP_CRUSH_LIMIT_N),
        )
        vlm_events = [
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel_block"}, confidence=0.95, actor="vlm"),
        ]
    elif fault_kind == "false_remove":
        # cup_A filled and STILL heavy, but VLM hallucinates REMOVE(cup_A)!
        cups = (
            CupTruth("cup_A", shell + steel, shell, FILLED_CUP_CRUSH_LIMIT_N),
            CupTruth("cup_B", shell, shell, EMPTY_CUP_CRUSH_LIMIT_N),
        )
        vlm_events = [
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel_block"}, confidence=0.95, actor="system"),
            CausalMutation("REMOVE", {"dst_id": "cup_A", "src_id": "steel_block"},
                           confidence=float(rng.uniform(0.72, 0.94)), actor="vlm"),
        ]
    elif fault_kind == "secret_refill":
        # cup_A filled, occlusion observed, AND cup_B secretly refilled behind occlusion!
        cups = (
            CupTruth("cup_A", shell + steel, shell, FILLED_CUP_CRUSH_LIMIT_N),
            CupTruth("cup_B", float(rng.uniform(0.86, 1.02)), shell, FILLED_CUP_CRUSH_LIMIT_N),
        )
        vlm_events = [
            CausalMutation("FILL", {"dst_id": "cup_A", "src_id": "steel_block"}, confidence=0.95, actor="vlm"),
            CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": "cups", "track_confidence": 0.0},
                           confidence=0.95, actor="vlm"),
        ]
    else:
        raise ValueError(fault_kind)

    store = PhysMemoryStore(
        [
            _cup_entity("cup_A", 0.17, "cups"),
            _cup_entity("cup_B", 0.17, "cups"),
            PhysicalEntity("steel_block", "steel_block", "", "rigid_payload",
                           IntrinsicCore(G(steel, 0.012), G(0.5, 0.1), G(18.0, 0.5))),
            _box_entity(box.entity_id, BOX_RATING.mean),
        ],
        [AliasingGroupBelief("cups", ["T1", "T2"], ["cup_A", "cup_B"])],
    )
    for ev in vlm_events:
        store.apply_mutations([ev])

    engine = PreconditionEngine(store)
    for tid in ("T1", "T2"):
        engine.register_action_safe(f"act/{tid}", tid)
        engine.register_stack_safe(f"stack/{tid}", tid, box.entity_id)

    probes = 0
    irrev_fail = False
    success = True
    diagnoses: list[str] = []

    def handle_contact(tid: str, obs: ContactObservation, ev_level: int = 3) -> None:
        if mode == "naive_vlm":
            # Trusts memory without conflict veto (auto_override_on_stale=False, high threshold).
            store.relocalize_track(
                tid, obs, evidence_level=ev_level,
                conflict_mahalanobis_thresh=1e6, auto_override_on_stale=False,
            )
            return
        if mode == "physmem_v1":
            store.relocalize_track(tid, obs, evidence_level=ev_level, auto_override_on_stale=True)
            return
        rec = store.reconcile_contact_conflict(
            tid, obs, evidence_level=ev_level, auto_override_on_stale=True,
        )
        diagnoses.append(rec.diagnosis)

    # Sequential closed-loop execution over T1, T2
    for idx, (tid, cup) in enumerate(zip(("T1", "T2"), cups, strict=True)):
        belief = store.marginal_belief(tid)
        need_probe = engine.evaluate(f"act/{tid}").status != "VALID"
        if mode == "physmem_v2_risk_gated" and not need_probe:
            # L2-unverified heavy-grasp guard: micro-probe before applying crush-capable (>8.4N) grip solely from VLM.
            top_ent = store.get_entity(belief.top_entity_id)
            if belief.mass.mean > 0.50 and top_ent.evidence_level < 3:
                need_probe = True
        if need_probe:
            probe = backend.probe_cup(cup, np.random.default_rng(int(rng.integers(1 << 30))))
            probes += 1
            if probe.irrev_fail:
                success = False
                irrev_fail = True
                continue
            handle_contact(tid, probe.obs, ev_level=3)
            belief = store.marginal_belief(tid)

        estimate = belief.mass
        lift = backend.lift_cup(cup, estimate.mean, estimate.std, np.random.default_rng(int(rng.integers(1 << 30))))
        contact = lift.obs.measured_mass
        assert contact is not None
        if not lift.irrev_fail and estimate.mahalanobis_distance(contact) > 3.0:
            handle_contact(tid, lift.obs, ev_level=3)
            belief = store.marginal_belief(tid)
            estimate = belief.mass

        if not lift.lifted and not lift.irrev_fail and mode != "naive_vlm":
            retry_force = 3.8 + 20.0 * (lift.effort_used + 0.20)
            retry_mass = max(contact.mean, retry_force / GRAVITY - 0.16 - 1.15 * contact.std)
            lift = backend.lift_cup(cup, retry_mass, contact.std, np.random.default_rng(int(rng.integers(1 << 30))))
            if not lift.irrev_fail and lift.obs.measured_mass is not None:
                if estimate.mahalanobis_distance(lift.obs.measured_mass) > 3.0:
                    handle_contact(tid, lift.obs, ev_level=3)

        if not lift.lifted or lift.irrev_fail:
            success = False
            irrev_fail |= lift.irrev_fail
            continue

        use_box = engine.evaluate(f"stack/{tid}").status == "VALID"
        support = box if use_box else tray
        placement = backend.place_cup_on_support(cup, lift, support)
        if not placement.placed or placement.irrev_fail:
            success = False
            irrev_fail |= placement.irrev_fail
        elif use_box != (cup.mass_kg * GRAVITY <= box.true_load_limit_n):
            success = False

    healed = False
    if fault_kind in ("false_fill", "false_remove"):
        healed = "FALSE_VLM_EVENT_ROLLED_BACK" in diagnoses
    elif fault_kind == "missed_swap":
        healed = "MISSED_SWAP_RECOVERED" in diagnoses
    elif fault_kind == "secret_refill":
        healed = "WORLD_MUTATION_OVERRIDDEN" in diagnoses

    return {
        "success": success,
        "irrev_fail": irrev_fail,
        "probes": probes,
        "healed": healed,
        "diagnoses": diagnoses,
    }


def run_suite4_noisy_vlm(seeds: int = 5, episodes_per_seed: int = 40) -> dict[str, Any]:
    backend = AnalyticH2Backend()
    noise_rates = (0.0, 0.15, 0.30, 0.50)
    methods = ("naive_vlm", "physmem_v1", "physmem_v2_reconcile", "physmem_v2_risk_gated")
    results: dict[str, Any] = {}

    for p_err in noise_rates:
        level_key = f"vlm_error_{int(p_err * 100)}pct"
        results[level_key] = {}
        for mode in methods:
            succ_seeds, irrev_seeds, probe_seeds = [], [], []
            fault_healed, fault_total = 0, 0
            refill_detected, refill_total = 0, 0
            for seed in range(seeds):
                rng = np.random.default_rng(202604 + seed * 1009 + int(p_err * 100))
                s_ok, s_irrev, s_probes = 0, 0, 0
                for ep in range(episodes_per_seed):
                    u = float(rng.random())
                    if u < p_err:
                        fault = ("false_fill", "missed_swap", "false_remove")[ep % 3]
                    elif u < p_err + 0.20:
                        fault = "secret_refill"
                    else:
                        fault = "clean"
                    ep_rng = np.random.default_rng([202604, seed, ep, int(p_err * 100)])
                    res = _run_noisy_vlm_episode(AnalyticH2Backend(), ep_rng, mode, fault)
                    s_ok += int(res["success"])
                    s_irrev += int(res["irrev_fail"])
                    s_probes += res["probes"]
                    if fault in ("false_fill", "missed_swap", "false_remove"):
                        fault_total += 1
                        fault_healed += int(res["healed"])
                    elif fault == "secret_refill":
                        refill_total += 1
                        refill_detected += int(res["healed"])
                succ_seeds.append(s_ok / episodes_per_seed)
                irrev_seeds.append(s_irrev / episodes_per_seed)
                probe_seeds.append(s_probes / episodes_per_seed)

            results[level_key][mode] = {
                "success_mean": round(float(np.mean(succ_seeds)), 4),
                "success_std": round(float(np.std(succ_seeds, ddof=1)), 4),
                "irrev_fail_mean": round(float(np.mean(irrev_seeds)), 4),
                "probes_mean": round(float(np.mean(probe_seeds)), 3),
                "vlm_fault_diagnosis_acc": round(fault_healed / fault_total, 4) if fault_total else None,
                "secret_refill_diagnosis_acc": round(refill_detected / refill_total, 4) if refill_total else None,
            }
    return results


def main() -> None:
    t0 = time.perf_counter()
    summary = {
        "suite1_multimodal": run_suite1_multimodal(),
        "suite2_large_k": run_suite2_large_k(),
        "suite3_compound_detachment": run_suite3_compound_detachment(),
        "suite4_noisy_vlm": run_suite4_noisy_vlm(),
        "elapsed_s": 0.0,
    }
    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out_path = ROOT / "results" / "physmem_v2_stress_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
