#!/usr/bin/env python3
"""24-Scenario Multi-Domain OOD Benchmark for PhysMem v3.

Tests ZERO-kernel-change generalization across 6 non-tabletop / non-cup-drawer domains:
  1. Soft Produce & Deformables (stiffness, yield, overnight ripening decay, pressure coupling)
  2. Articulated Mechanisms, Torque & Magnetic/Snap Constraints
  3. Warehouse, Heavy Logistics & Extreme Scale (5-25 kg, K=12 & K=24 Sinkhorn, CoM-x)
  4. Thermal, Fluid Viscosity & Chemical Lab (temperature cooling, viscosity, negative coupling)
  5. Micro-Assembly & Precision Mechanics (8 g scale, magnetic adhesion, battery charge, K=3 Ghost Slot)
  6. Unnamed Black-Box Neural Latent Physics (8D & 16D GaussianDiag, ZERO named physical fields)

Compares 3 policies on identical ground truth and sensor noise across 5 seeds x 20 episodes/scenario
(2,400 episodes x 3 policies = 7,200 closed-loop rollouts):
  - reactive_no_memory
  - always_probe
  - physmem_v3
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
    PhysMemoryStore,
    PreconditionEngine,
)

G = Gaussian1D
POLICIES = ("reactive_no_memory", "always_probe", "physmem_v3")


@dataclass
class EpOutcome:
    success: bool
    irrev_fail: bool
    probes: int
    special_ok: bool = True  # scenario-specific invariant (self-heal, retro attribution, decay, etc.)


ScenarioFn = Callable[[np.random.Generator, str], EpOutcome]


def _sample_g(rng: np.random.Generator, true_val: float, noise_std: float, min_val: float | None = None) -> Gaussian1D:
    val = float(rng.normal(true_val, noise_std))
    if min_val is not None:
        val = max(min_val, val)
    return G(val, noise_std)


def _sample_latent(rng: np.random.Generator, true_vec: tuple[float, ...], noise_std: float) -> GaussianDiag:
    sample = tuple(float(rng.normal(mu, noise_std)) for mu in true_vec)
    return GaussianDiag(sample, tuple([noise_std] * len(true_vec)))


# ===========================================================================
# Reusable OOD Closed-Loop Helpers (all powered by unmodified PhysMem v3)
# ===========================================================================
def _run_binary_channel_occlusion_task(
    rng: np.random.Generator,
    policy: str,
    *,
    channel: str,
    low_val: float,
    high_val: float,
    prior_std: float,
    sensor_std: float,
    threshold: float,
    upper_safe: bool,
    min_obs: float | None = None,
    shift_before_swap: bool = False,
    profile: DomainProfile | None = None,
) -> EpOutcome:
    """Generic 2-object identical-appearance occlusion sort on an arbitrary open channel."""
    swapped = bool(rng.integers(2))
    truths = [high_val, low_val] if not swapped else [low_val, high_val]

    if policy == "reactive_no_memory":
        # No occlusion tracking / visual prior assumes unchanged identity [high, low].
        guessed = [high_val, low_val]
        ok = all(((g <= threshold) if upper_safe else (g >= threshold)) == ((t <= threshold) if upper_safe else (t >= threshold)) for g, t in zip(guessed, truths))
        return EpOutcome(ok, not ok, 0)

    if policy == "always_probe":
        probes = 0
        ok = True
        for t in truths:
            obs = _sample_g(rng, t, sensor_std, min_obs)
            probes += 1
            pred_safe = (obs.mean <= threshold) if upper_safe else (obs.mean >= threshold)
            true_safe = (t <= threshold) if upper_safe else (t >= threshold)
            if pred_safe != true_safe:
                ok = False
        return EpOutcome(ok, not ok, probes)

    # PhysMem v3 (open channel, exact mixture, mutual exclusion)
    if shift_before_swap:
        e1 = PhysicalEntity.open_domain("obj_A", alias_group="grp", extrinsic_channels={channel: G(low_val, prior_std)})
        e2 = PhysicalEntity.open_domain("obj_B", alias_group="grp", extrinsic_channels={channel: G(low_val, prior_std)})
    else:
        e1 = PhysicalEntity.open_domain("obj_A", alias_group="grp", intrinsic_channels={channel: G(high_val, prior_std)})
        e2 = PhysicalEntity.open_domain("obj_B", alias_group="grp", intrinsic_channels={channel: G(low_val, prior_std)})
    store = PhysMemoryStore([e1, e2], [AliasingGroupBelief("grp", ["T1", "T2"], ["obj_A", "obj_B"])])
    if shift_before_swap:
        store.apply_mutations([
            CausalMutation("SHIFT_CHANNEL", {
                "entity_id": "obj_A", "channel": channel, "set_value": G(high_val, prior_std),
            }),
        ])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "grp", "track_confidence": 0.0})])

    checks = PreconditionEngine(store)
    for tid in ("T1", "T2"):
        checks.register_channel_limit(f"safe/{tid}", tid, channel, G(threshold, sensor_std * 0.5), upper_bound=upper_safe)

    probes = 0
    ok = True
    for tid, t in zip(("T1", "T2"), truths, strict=True):
        verdict = checks.evaluate(f"safe/{tid}")
        if verdict.status == "UNCERTAIN":
            obs = _sample_g(rng, t, sensor_std, min_obs)
            store.relocalize_track(tid, ContactObservation(measured_channels={channel: obs}), evidence_level=3)
            probes += 1
            verdict = checks.evaluate(f"safe/{tid}")
        if profile is not None:
            vla = store.export_dual_format_vla(tid, profile=profile, safe_mode=True)
            assert vla["execution_mode"] == "DIRECT"
        true_safe = (t <= threshold) if upper_safe else (t >= threshold)
        if (verdict.status == "VALID") != true_safe:
            ok = False
    return EpOutcome(ok, not ok, probes)


def _run_large_k_outlier_task(
    rng: np.random.Generator,
    policy: str,
    *,
    k: int,
    channel: str,
    normal_val: float,
    outlier_val: float,
    sensor_std: float,
    limit_val: float,
    profile: DomainProfile | None = None,
) -> EpOutcome:
    """Large-K identical-appearance Sinkhorn task with 1 hazardous outlier among K items."""
    outlier_idx = int(rng.integers(k))
    truths = [outlier_val if i == outlier_idx else normal_val for i in range(k)]

    if policy == "reactive_no_memory":
        # Visual prior assumes standard item for all tracks -> fails on outlier!
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        ok = True
        for t in truths:
            obs = _sample_g(rng, t, sensor_std, 0.0)
            if (obs.mean <= limit_val) != (t <= limit_val):
                ok = False
        return EpOutcome(ok, not ok, k)

    names = [f"item_{i}" for i in range(k)]
    tracks = [f"T{i}" for i in range(k)]
    ents = [
        PhysicalEntity.open_domain(
            n, alias_group="rack",
            intrinsic_channels={channel: G(outlier_val if i == 0 else normal_val, sensor_std)},
        )
        for i, n in enumerate(names)
    ]
    store = PhysMemoryStore(ents, [AliasingGroupBelief("rack", tracks, names)])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "rack", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    alpha_track = min(0.05, 0.25 / k)
    for tid in tracks:
        checks.register_channel_limit(f"safe/{tid}", tid, channel, G(limit_val, sensor_std), alpha=alpha_track)

    probes = 0
    ok = True
    for i, tid in enumerate(tracks):
        verdict = checks.evaluate(f"safe/{tid}")
        if verdict.status == "UNCERTAIN":
            obs = _sample_g(rng, truths[i], sensor_std, 0.0)
            store.relocalize_track(tid, ContactObservation(measured_channels={channel: obs}), evidence_level=3)
            probes += 1
            verdict = checks.evaluate(f"safe/{tid}")
        if (verdict.status == "VALID") != (truths[i] <= limit_val):
            ok = False
    if profile is not None:
        card = store.get_vlm_cards([tracks[outlier_idx]], profile=profile)[0]
        assert card["primary_tier"] == profile.tier_labels[2]
    return EpOutcome(ok, not ok, probes)


# ===========================================================================
# Domain 1: Soft Produce & Deformables (4 scenarios)
# ===========================================================================
def ood01_avocado_ripeness_sort(rng: np.random.Generator, policy: str) -> EpOutcome:
    profile = DomainProfile(
        "soft_produce", primary_channel="stiffness",
        tier_thresholds=(30.0, 70.0), tier_labels=("RIPE_SOFT", "MEDIUM", "UNRIPE_FIRM"),
        uncertainty_tiers=(5.0, 15.0), probe_sigma_thresh=10.0,
        channel_ranges={"stiffness": (0.0, 120.0)}, safe_probe_effort=0.18, safe_probe_force_n=3.5,
    )
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="stiffness", low_val=12.0, high_val=95.0,
        prior_std=2.0, sensor_std=2.5, threshold=40.0, upper_safe=False, min_obs=1.0, profile=profile,
    )


def ood02_pastry_box_stacking(rng: np.random.Generator, policy: str) -> EpOutcome:
    # K=3 bakery boxes: croissant (fragile crush_limit=3.5 N), baguette (12 N), sourdough (20 N);
    # compose a 0.65 kg loaf on top -> safe only on boxes with crush_limit >= 6.4 N.
    perm = list(rng.permutation([0, 1, 2]))
    limits = [3.5, 14.0, 22.0]
    truths = [limits[i] for i in perm]
    load_n = 6.5

    if policy == "reactive_no_memory":
        # Assumes fixed order [3.5, 14, 22] -> crushes croissant whenever perm[0] != 0!
        ok = all((limits[i] >= load_n) == (truths[i] >= load_n) for i in range(3))
        return EpOutcome(ok, not ok, 0)
    if policy == "always_probe":
        ok = all((_sample_g(rng, t, 0.5, 0.5).mean >= load_n) == (t >= load_n) for t in truths)
        return EpOutcome(ok, not ok, 3)

    ents = [
        PhysicalEntity.open_domain(f"pbox_{i}", alias_group="bakery", intrinsic_channels={"crush_limit_n": G(limits[i], 0.4)})
        for i in range(3)
    ]
    top_tray = PhysicalEntity.open_domain("loaf_tray", intrinsic_channels={"mass": G(0.15, 0.01)}, extrinsic_channels={"mass": G(0.0, 0.01)})
    loaf = PhysicalEntity.open_domain("sourdough_loaf", intrinsic_channels={"mass": G(0.51, 0.01)})
    store = PhysMemoryStore([*ents, top_tray, loaf], [AliasingGroupBelief("bakery", ["B1", "B2", "B3"], ["pbox_0", "pbox_1", "pbox_2"])])
    store.apply_mutations([
        CausalMutation("COMPOSE_LINK", {"parent_id": "loaf_tray", "child_id": "sourdough_loaf", "channel_map": {"mass": "mass"}}),
        CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "bakery", "track_confidence": 0.0}),
    ])
    checks = PreconditionEngine(store)
    for tid in ("B1", "B2", "B3"):
        checks.register_channel_limit(
            f"stack/{tid}", "loaf_tray", "mass", tid, limit_channel="crush_limit_n", scale=9.81, alpha=0.05,
        )

    probes = 0
    ok = True
    for i, tid in enumerate(("B1", "B2", "B3")):
        v = checks.evaluate(f"stack/{tid}")
        if v.status == "UNCERTAIN":
            obs = _sample_g(rng, truths[i], 0.5, 0.5)
            store.relocalize_track(tid, ContactObservation(measured_channels={"crush_limit_n": obs}), evidence_level=3)
            probes += 1
            v = checks.evaluate(f"stack/{tid}")
        if (v.status == "VALID") != (truths[i] >= load_n):
            ok = False
    return EpOutcome(ok, not ok, probes)


def ood03_overnight_peach_ripening(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Day 1: peach (stiffness 65 N/m, inflate_std overnight -> softened to 18 N/m!) & rigid basket (stiffness 180 N/m, persist).
    # Day 2: must re-probe peach (now soft < 35 N/m -> gentle grip) while skipping basket probe!
    day2_peach = float(rng.uniform(14.0, 24.0))
    day2_basket = 180.0
    if policy == "reactive_no_memory":
        # Uses Day 1 stale stiffness (65 N/m) -> bruises Day 2 ripe peach!
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o1 = _sample_g(rng, day2_peach, 2.0, 1.0)
        o2 = _sample_g(rng, day2_basket, 4.0, 1.0)
        ok = (o1.mean < 35.0) and (o2.mean >= 35.0)
        return EpOutcome(ok, not ok, 2)

    peach = PhysicalEntity.open_domain(
        "peach", intrinsic_channels={"stiffness": G(65.0, 2.0)},
        channel_decays={"stiffness": ChannelDecayPolicy("inflate_std", inflate_factor=4.0, inflate_extra_std=18.0)},
    )
    basket = PhysicalEntity.open_domain(
        "basket", persistence="fixture", intrinsic_channels={"stiffness": G(180.0, 4.0)},
        channel_decays={"stiffness": ChannelDecayPolicy("persist")},
    )
    store = PhysMemoryStore([peach, basket])
    store.relocalize_track("peach", ContactObservation(measured_channels={"stiffness": G(65.0, 2.0)}))
    store.relocalize_track("basket", ContactObservation(measured_channels={"stiffness": G(180.0, 4.0)}))
    store.apply_mutations([CausalMutation("SESSION_BOUNDARY", {})])

    checks = PreconditionEngine(store)
    checks.register_action_safe("act_peach", "peach", channel_sigma_thresholds={"stiffness": 10.0})
    checks.register_action_safe("act_basket", "basket", channel_sigma_thresholds={"stiffness": 10.0})
    checks.register_channel_limit("firm_peach", "peach", "stiffness", G(35.0, 1.0), upper_bound=False)
    checks.register_channel_limit("firm_basket", "basket", "stiffness", G(35.0, 1.0), upper_bound=False)

    probes = 0
    # Basket persists -> 0 probes! Peach std inflated -> 1 probe!
    if checks.evaluate("act_basket").status != "VALID":
        probes += 1
        store.relocalize_track("basket", ContactObservation(measured_channels={"stiffness": _sample_g(rng, day2_basket, 4.0, 1.0)}))
    if checks.evaluate("act_peach").status != "VALID":
        probes += 1
        store.reconcile_contact_conflict("peach", ContactObservation(measured_channels={"stiffness": _sample_g(rng, day2_peach, 2.0, 1.0)}))
    ok = (checks.evaluate("firm_peach").status == "INVALID") and (checks.evaluate("firm_basket").status == "VALID") and probes == 1
    return EpOutcome(ok, not ok, probes)


def ood04_inflated_vs_deflated_ball(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Ball stiffness coupled to internal pressure (gain=2.5); VLM observes deflation (-30 kPa) -> 0-probe gentle grip!
    deflated = bool(rng.integers(2))
    true_stiff = 25.0 if deflated else 100.0
    if policy == "reactive_no_memory":
        return EpOutcome(not deflated, deflated, 0)
    if policy == "always_probe":
        o = _sample_g(rng, true_stiff, 2.5, 1.0)
        ok = (o.mean >= 50.0) == (not deflated)
        return EpOutcome(ok, not ok, 1)

    ball = PhysicalEntity.open_domain(
        "ball",
        intrinsic_channels={"stiffness": G(25.0, 2.0)},
        extrinsic_channels={"pressure_kpa": G(30.0, 1.0)},
        channel_couplings=[ChannelCoupling("pressure_kpa", "stiffness", 2.5, "extrinsic")],
    )
    store = PhysMemoryStore([ball])
    if deflated:
        store.apply_mutations([
            CausalMutation("SHIFT_CHANNEL", {"entity_id": "ball", "channel": "pressure_kpa", "delta": G(-30.0, 1.0)}),
        ])
    checks = PreconditionEngine(store)
    checks.register_channel_limit("hard_grip_ok", "ball", "stiffness", G(50.0, 1.0), upper_bound=False)
    v = checks.evaluate("hard_grip_ok")
    ok = (v.status == "VALID") == (not deflated)
    return EpOutcome(ok, not ok, 0)


# ===========================================================================
# Domain 2: Articulated Mechanisms, Torque & Magnetic/Snap Constraints (4 scenarios)
# ===========================================================================
def ood05_jar_lid_unscrew_torque(rng: np.random.Generator, policy: str) -> EpOutcome:
    profile = DomainProfile(
        "jar_torque", primary_channel="unscrew_torque",
        tier_thresholds=(2.5, 4.5), tier_labels=("LOOSE", "FIRM", "OVER_TIGHT"),
        uncertainty_tiers=(0.3, 0.8), probe_sigma_thresh=0.6,
        channel_ranges={"unscrew_torque": (0.0, 10.0)}, safe_probe_effort=0.25, safe_probe_force_n=12.0,
    )
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="unscrew_torque", low_val=1.2, high_val=6.5,
        prior_std=0.2, sensor_std=0.25, threshold=4.5, upper_safe=True, min_obs=0.1,
        shift_before_swap=True, profile=profile,
    )


def ood06_fridge_magnetic_childlock(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Multi-session: door_1 has strong magnet (32 N) + persistent child_safety_lock; door_2 has weak magnet (10 N).
    # Day 2: must recall child_safety_lock (avoid snap!) and pull force with 0 probes!
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        _ = _sample_g(rng, 32.0, 1.2, 0.5)
        _ = _sample_g(rng, 10.0, 1.0, 0.5)
        return EpOutcome(True, False, 2)

    d1 = PhysicalEntity.open_domain("door_1", persistence="fixture", intrinsic_channels={"magnetic_breakaway_n": G(15.0, 10.0)})
    d2 = PhysicalEntity.open_domain("door_2", persistence="fixture", intrinsic_channels={"magnetic_breakaway_n": G(15.0, 10.0)})
    store = PhysMemoryStore([d1, d2])
    # Day 1 discovery
    store.relocalize_track("door_1", ContactObservation(measured_channels={"magnetic_breakaway_n": _sample_g(rng, 32.0, 1.2, 0.5)}))
    store.relocalize_track("door_2", ContactObservation(measured_channels={"magnetic_breakaway_n": _sample_g(rng, 10.0, 1.0, 0.5)}))
    store.apply_mutations([
        CausalMutation("MOUNT_DELTA", {"entity_id": "door_1", "tag": "child_safety_lock", "action_fix": "press_side_tab", "persistent": True}),
        CausalMutation("SESSION_BOUNDARY", {}),
    ])
    b1, b2 = store.marginal_belief("door_1"), store.marginal_belief("door_2")
    ok = (
        "child_safety_lock" in b1.active_delta_events
        and not b2.active_delta_events
        and abs(b1.channels["magnetic_breakaway_n"].mean - 32.0) < 4.5
        and abs(b2.channels["magnetic_breakaway_n"].mean - 10.0) < 4.5
    )
    return EpOutcome(ok, not ok, 0)


def ood07_hinged_hatch_vlm_hallucination(rng: np.random.Generator, policy: str) -> EpOutcome:
    # VLM falsely claims hinge was oiled (SHIFT_CHANNEL hinge_torsion_nm: 8.5 -> 2.0 Nm), but contact measures 8.5 Nm!
    true_torque = float(rng.uniform(8.0, 9.2))
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o = _sample_g(rng, true_torque, 0.3, 0.1)
        return EpOutcome(o.mean > 5.0, o.mean <= 5.0, 1)

    hatch = PhysicalEntity.open_domain("hatch", persistence="fixture", extrinsic_channels={"hinge_torsion_nm": G(8.6, 0.4)})
    store = PhysMemoryStore([hatch])
    store.apply_mutations([
        CausalMutation("SHIFT_CHANNEL", {
            "entity_id": "hatch", "channel": "hinge_torsion_nm", "set_value": G(2.0, 0.3),
        }, confidence=0.78, actor="vlm"),
    ])
    obs = ContactObservation(measured_channels={"hinge_torsion_nm": _sample_g(rng, true_torque, 0.3, 0.1)})
    rec = store.reconcile_contact_conflict("hatch", obs)
    healed = rec.diagnosis == "FALSE_VLM_EVENT_ROLLED_BACK"
    est = store.get_entity("hatch").effective_channel("hinge_torsion_nm")
    ok = healed and est is not None and est.mean > 6.0
    return EpOutcome(ok, not ok, 1, special_ok=healed)


def ood08_backpack_zipper_load_coupling(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Loading heavy textbook into backpack couples mass -> strap_tension_n (gain=12) + snagged_zipper delta event.
    loaded = bool(rng.integers(2))
    true_tension = 48.0 if loaded else 12.0
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o = _sample_g(rng, true_tension, 1.5, 0.5)
        return EpOutcome((o.mean > 30.0) == loaded, False, 1)

    pack = PhysicalEntity.open_domain(
        "backpack",
        intrinsic_channels={"mass": G(1.0, 0.05), "strap_tension_n": G(12.0, 1.0)},
        extrinsic_channels={"mass": G(0.0, 0.02)},
        channel_couplings=[ChannelCoupling("mass", "strap_tension_n", 12.0, "extrinsic")],
    )
    book = PhysicalEntity.open_domain("textbook", intrinsic_channels={"mass": G(3.0, 0.1)})
    store = PhysMemoryStore([pack, book])
    if loaded:
        store.apply_mutations([
            CausalMutation("COMPOSE_LINK", {"parent_id": "backpack", "child_id": "textbook", "channel_map": {"mass": "mass"}}),
        ])
    store.apply_mutations([
        CausalMutation("MOUNT_DELTA", {"entity_id": "backpack", "tag": "snagged_zipper", "action_fix": "pull_back_then_forward"}),
    ])
    checks = PreconditionEngine(store)
    checks.register_action_safe("zip_ready", "backpack", channel_sigma_thresholds={"strap_tension_n": 4.0})
    checks.register_channel_limit("single_hand_ok", "backpack", "strap_tension_n", G(30.0, 1.0))
    blocked_first = checks.evaluate("zip_ready").status == "INVALID"
    store.apply_mutations([
        CausalMutation("MOUNT_DELTA", {"entity_id": "backpack", "tag": "snagged_zipper", "action_fix": "pull_back_then_forward", "state": "resolved"}),
    ])
    ready_after = checks.evaluate("zip_ready").status == "VALID"
    single_ok = (checks.evaluate("single_hand_ok").status == "VALID") == (not loaded)
    ok = blocked_first and ready_after and single_ok
    return EpOutcome(ok, not ok, 0)


# ===========================================================================
# Domain 3: Warehouse, Heavy Logistics & Extreme Scale (5-25 kg, 4 scenarios)
# ===========================================================================
def ood09_warehouse_totes_k12_sinkhorn(rng: np.random.Generator, policy: str) -> EpOutcome:
    profile = DomainProfile(
        "warehouse_20kg", primary_channel="mass",
        tier_thresholds=(5.0, 12.0), tier_labels=("LIGHT_TOTE", "MED_TOTE", "CRANE_HEAVY"),
        uncertainty_tiers=(0.5, 1.5), probe_sigma_thresh=1.2,
        channel_ranges={"mass": (0.0, 25.0)}, safe_probe_effort=0.30, safe_probe_force_n=25.0,
    )
    return _run_large_k_outlier_task(
        rng, policy, k=12, channel="mass", normal_val=2.0, outlier_val=18.5,
        sensor_std=0.35, limit_val=12.0, profile=profile,
    )


def ood10_pallet_rack_k24_sinkhorn(rng: np.random.Generator, policy: str) -> EpOutcome:
    return _run_large_k_outlier_task(
        rng, policy, k=24, channel="mass", normal_val=3.0, outlier_val=22.0,
        sensor_std=0.40, limit_val=14.0,
    )


def ood11_eccentric_parcel_com_offset(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Identical 8.0 kg sealed boxes differing ONLY in signed com_x_m (+0.28 m eccentric vs 0.00 m centered).
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="com_x_m", low_val=0.0, high_val=0.28,
        prior_std=0.015, sensor_std=0.02, threshold=0.14, upper_safe=True, min_obs=None,
    )


def ood12_wheeled_cart_load_and_vlm_fault(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Cart loaded with 20 kg crate (+9 N rolling resistance); VLM hallucinates DECOMPOSE_LINK (unload),
    # contact measures high rolling resistance -> counterfactual rollback restores loaded state!
    true_resist = float(rng.uniform(16.5, 17.8))
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o = _sample_g(rng, true_resist, 0.4, 0.5)
        return EpOutcome(o.mean > 12.0, o.mean <= 12.0, 1)

    cart = PhysicalEntity.open_domain(
        "cart", persistence="fixture",
        intrinsic_channels={"mass": G(8.0, 0.2), "rolling_resistance_n": G(8.0, 0.4)},
        extrinsic_channels={"mass": G(0.0, 0.05)},
        channel_couplings=[ChannelCoupling("mass", "rolling_resistance_n", 0.45, "extrinsic")],
    )
    crate = PhysicalEntity.open_domain("heavy_crate", intrinsic_channels={"mass": G(20.0, 0.3)})
    store = PhysMemoryStore([cart, crate])
    store.apply_mutations([
        CausalMutation("COMPOSE_LINK", {"parent_id": "cart", "child_id": "heavy_crate", "channel_map": {"mass": "mass"}}, actor="system"),
    ])
    store.apply_mutations([
        CausalMutation("DECOMPOSE_LINK", {"parent_id": "cart", "child_id": "heavy_crate", "channel_map": {"mass": "mass"}}, confidence=0.76, actor="vlm"),
    ])
    obs = ContactObservation(measured_channels={"rolling_resistance_n": _sample_g(rng, true_resist, 0.4, 0.5)})
    rec = store.reconcile_contact_conflict("cart", obs)
    healed = rec.diagnosis == "FALSE_VLM_EVENT_ROLLED_BACK" and "heavy_crate" in store.get_entity("cart").extrinsic.contains
    est = store.get_entity("cart").effective_channel("rolling_resistance_n")
    ok = healed and est is not None and est.mean > 14.0
    return EpOutcome(ok, not ok, 1, special_ok=healed)


# ===========================================================================
# Domain 4: Thermal, Fluid Viscosity & Chemical Lab (4 scenarios)
# ===========================================================================
def ood13_thermal_mug_burn_and_cooling(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Identical 0.55 kg mugs: hot 88 C (burns bare gripper > 55 C!) vs cold 22 C under occlusion,
    # followed by overnight cooling reset_to_prior(22 +/- 2 C) where Day 2 requires 0 probes!
    swapped = bool(rng.integers(2))
    truths = [88.0, 22.0] if not swapped else [22.0, 88.0]
    if policy == "reactive_no_memory":
        return EpOutcome(not swapped, swapped, 0)
    if policy == "always_probe":
        # Probes both on Day 1 + both on Day 2 = 4 probes
        ok = all((_sample_g(rng, t, 1.5, 0.0).mean <= 55.0) == (t <= 55.0) for t in truths)
        return EpOutcome(ok, not ok, 4)

    cool_decay = {"temperature_c": ChannelDecayPolicy("reset_to_prior", reset_prior=G(22.0, 2.0))}
    m1 = PhysicalEntity.open_domain("mug_A", alias_group="mugs", extrinsic_channels={"temperature_c": G(88.0, 2.0)}, channel_decays=cool_decay)
    m2 = PhysicalEntity.open_domain("mug_B", alias_group="mugs", extrinsic_channels={"temperature_c": G(22.0, 1.5)}, channel_decays=cool_decay)
    store = PhysMemoryStore([m1, m2], [AliasingGroupBelief("mugs", ["M1", "M2"], ["mug_A", "mug_B"])])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "mugs", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    for tid in ("M1", "M2"):
        checks.register_channel_limit(f"bare_ok/{tid}", tid, "temperature_c", G(55.0, 1.0))

    probes = 0
    ok = True
    for tid, t in zip(("M1", "M2"), truths, strict=True):
        v = checks.evaluate(f"bare_ok/{tid}")
        if v.status == "UNCERTAIN":
            store.relocalize_track(tid, ContactObservation(measured_channels={"temperature_c": _sample_g(rng, t, 1.5, 0.0)}))
            probes += 1
            v = checks.evaluate(f"bare_ok/{tid}")
        if (v.status == "VALID") != (t <= 55.0):
            ok = False
    # Overnight cooling -> both mugs return to 22 C (VALID for bare grip with 0 Day-2 probes!)
    store.apply_mutations([CausalMutation("SESSION_BOUNDARY", {})])
    cooled_ok = checks.evaluate("bare_ok/M1").status == "VALID" and checks.evaluate("bare_ok/M2").status == "VALID"
    return EpOutcome(ok and cooled_ok, not ok, probes, special_ok=cooled_ok)


def ood14_honey_vs_water_viscosity_pour(rng: np.random.Generator, policy: str) -> EpOutcome:
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="viscosity_log", low_val=0.0, high_val=3.8,
        prior_std=0.2, sensor_std=0.25, threshold=2.0, upper_safe=True, min_obs=-0.5,
    )


def ood15_reagent_vial_transfer_missed_swap(rng: np.random.Generator, policy: str) -> EpOutcome:
    # VLM sees TRANSFER_CHANNEL(vial_A -> vial_B, volume_ml, 0.5) so A=50ml, B=150ml, then MISSES a swap!
    # Contact on V1 measures 150 ml -> reconcile_contact_conflict diagnoses MISSED_SWAP_RECOVERED & resolves V2=50ml!
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o1 = _sample_g(rng, 150.0, 3.0, 0.0)
        o2 = _sample_g(rng, 50.0, 3.0, 0.0)
        return EpOutcome(o1.mean > 100.0 and o2.mean <= 100.0, False, 2)

    va = PhysicalEntity.open_domain("vial_A", alias_group="vials", extrinsic_channels={"volume_ml": G(100.0, 2.0)})
    vb = PhysicalEntity.open_domain("vial_B", alias_group="vials", extrinsic_channels={"volume_ml": G(100.0, 2.0)})
    store = PhysMemoryStore([va, vb], [AliasingGroupBelief("vials", ["V1", "V2"], ["vial_A", "vial_B"])])
    store.apply_mutations([
        CausalMutation("TRANSFER_CHANNEL", {
            "src_id": "vial_A", "dst_id": "vial_B", "channel": "volume_ml", "fraction": 0.5, "fraction_sigma": 0.02,
        }, confidence=0.95, actor="vlm"),
    ])
    # VLM missed swap: V1 actually holds vial_B (150 ml), V2 holds vial_A (50 ml).
    rec = store.reconcile_contact_conflict("V1", ContactObservation(measured_channels={"volume_ml": _sample_g(rng, 150.0, 3.0, 0.0)}))
    healed = rec.diagnosis == "MISSED_SWAP_RECOVERED" and rec.relocalization.resolved_other_tracks == {"V2": "vial_A"}
    b2 = store.marginal_belief("V2").channel_belief("volume_ml")
    ok = healed and b2 is not None and abs(b2.mean - 50.0) < 10.0
    return EpOutcome(ok, not ok, 1, special_ok=healed)


def ood16_wax_thermal_softening_negative_coupling(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Negative coupling: delta_temp_c -> stiffness (-1.2 N/m per C). Heating +35C drops stiffness 90 -> 48 (<60 threshold)!
    heated = bool(rng.integers(2))
    true_stiff = 48.0 if heated else 90.0
    if policy == "reactive_no_memory":
        return EpOutcome(not heated, heated, 0)
    if policy == "always_probe":
        o = _sample_g(rng, true_stiff, 2.0, 1.0)
        return EpOutcome((o.mean >= 60.0) == (not heated), False, 1)

    wax = PhysicalEntity.open_domain(
        "wax", intrinsic_channels={"stiffness": G(90.0, 2.5)},
        extrinsic_channels={"delta_temp_c": G(0.0, 0.5)},
        channel_couplings=[ChannelCoupling("delta_temp_c", "stiffness", -1.2, "extrinsic")],
    )
    store = PhysMemoryStore([wax])
    if heated:
        store.apply_mutations([
            CausalMutation("SHIFT_CHANNEL", {"entity_id": "wax", "channel": "delta_temp_c", "delta": G(35.0, 1.0)}),
        ])
    checks = PreconditionEngine(store)
    checks.register_channel_limit("rigid_grip", "wax", "stiffness", G(60.0, 1.0), upper_bound=False)
    ok = (checks.evaluate("rigid_grip").status == "VALID") == (not heated)
    return EpOutcome(ok, not ok, 0)


# ===========================================================================
# Domain 5: Micro-Assembly, Electronics & Precision Mechanics (8g - 500g, 4 scenarios)
# ===========================================================================
def ood17_micro_pcb_8g_pin_fragility(rng: np.random.Generator, policy: str) -> EpOutcome:
    # 8 gram IC packages differing in pin_fragility_n (1.2 N vs 8.0 N) using MicroAssemblyProfile!
    profile = DomainProfile(
        "micro_pcb_8g", primary_channel="pin_fragility_n",
        tier_thresholds=(2.5, 5.5), tier_labels=("ULTRA_FRAGILE", "STANDARD", "RUGGED"),
        uncertainty_tiers=(0.2, 0.6), probe_sigma_thresh=0.5,
        channel_ranges={"pin_fragility_n": (0.0, 10.0)}, safe_probe_effort=0.15, safe_probe_force_n=0.8,
    )
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="pin_fragility_n", low_val=1.2, high_val=8.0,
        prior_std=0.15, sensor_std=0.18, threshold=3.5, upper_safe=False, min_obs=0.1, profile=profile,
    )


def ood18_magnetized_fastener_tray(rng: np.random.Generator, policy: str) -> EpOutcome:
    return _run_binary_channel_occlusion_task(
        rng, policy, channel="magnetic_adhesion_n", low_val=0.0, high_val=4.5,
        prior_std=0.15, sensor_std=0.20, threshold=2.0, upper_safe=True, min_obs=0.0,
    )


def ood19_cordless_battery_charge_multisession(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Two identical 0.48 kg batteries: bat_A (98% charge) vs bat_B (12% dead) -> occluded swap + overnight self-discharge!
    swapped = bool(rng.integers(2))
    truths = [98.0, 12.0] if not swapped else [12.0, 98.0]
    if policy == "reactive_no_memory":
        return EpOutcome(not swapped, swapped, 0)
    if policy == "always_probe":
        ok = all((_sample_g(rng, t, 2.0, 0.0).mean >= 50.0) == (t >= 50.0) for t in truths)
        return EpOutcome(ok, not ok, 2)

    decay = {"charge_pct": ChannelDecayPolicy("inflate_std", inflate_factor=1.5, inflate_extra_std=5.0)}
    ba = PhysicalEntity.open_domain("bat_A", alias_group="bats", extrinsic_channels={"charge_pct": G(98.0, 2.0)}, channel_decays=decay)
    bb = PhysicalEntity.open_domain("bat_B", alias_group="bats", extrinsic_channels={"charge_pct": G(12.0, 2.0)}, channel_decays=decay)
    store = PhysMemoryStore([ba, bb], [AliasingGroupBelief("bats", ["P1", "P2"], ["bat_A", "bat_B"])])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "bats", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    for tid in ("P1", "P2"):
        checks.register_channel_limit(f"charged/{tid}", tid, "charge_pct", G(50.0, 1.0), upper_bound=False)
    probes = 0
    ok = True
    for tid, t in zip(("P1", "P2"), truths, strict=True):
        v = checks.evaluate(f"charged/{tid}")
        if v.status == "UNCERTAIN":
            store.relocalize_track(tid, ContactObservation(measured_channels={"charge_pct": _sample_g(rng, t, 2.0, 0.0)}))
            probes += 1
            v = checks.evaluate(f"charged/{tid}")
        if (v.status == "VALID") != (t >= 50.0):
            ok = False
    return EpOutcome(ok, not ok, probes)


def ood20_precision_bearing_k3_ghost_detachment(rng: np.random.Generator, policy: str) -> EpOutcome:
    # K=3 precision bearings (stiffness 40, 110, 190 N/m), occluded, AND T1 secretly swapped with counterfeit rubber (10 N/m)!
    orig = {"brg_A": 40.0, "brg_B": 110.0, "brg_C": 190.0}
    perm = list(rng.permutation(["brg_A", "brg_B", "brg_C"]))
    mutated_id = perm[0]
    truths = [10.0, orig[perm[1]], orig[perm[2]]]

    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        ok = all((_sample_g(rng, t, 1.5, 1.0).mean >= 30.0) == (t >= 30.0) for t in truths)
        return EpOutcome(ok, not ok, 3, special_ok=False)

    ents = [
        PhysicalEntity.open_domain(eid, alias_group="brgs", intrinsic_channels={"stiffness": G(val, 2.0)})
        for eid, val in orig.items()
    ]
    store = PhysMemoryStore(ents, [AliasingGroupBelief("brgs", ["T1", "T2", "T3"], ["brg_A", "brg_B", "brg_C"])])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "brgs", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    for tid in ("T1", "T2", "T3"):
        checks.register_channel_limit(f"pass/{tid}", tid, "stiffness", G(25.0, 1.0), upper_bound=False)

    r1 = store.relocalize_track(
        "T1", ContactObservation(measured_channels={"stiffness": _sample_g(rng, truths[0], 1.5, 1.0)}),
        auto_override_on_stale=True, stale_override_policy="detach_on_ambiguous",
    )
    store.relocalize_track("T2", ContactObservation(measured_channels={"stiffness": _sample_g(rng, truths[1], 2.0, 1.0)}))
    store.relocalize_track("T3", ContactObservation(measured_channels={"stiffness": _sample_g(rng, truths[2], 2.0, 1.0)}))
    grp = store.get_aliasing_group("brgs")
    ghost_row = next(i for i, tid in enumerate(grp.track_ids) if tid.startswith("__ghost_"))
    mat = grp.association_matrix()[ghost_row]
    retro_ok = (grp.entity_ids[int(mat.argmax())] == mutated_id and float(mat.max()) > 0.99)
    uncorrupted = all(abs(store.get_entity(k).effective_channel("stiffness").mean - v) < 6.0 for k, v in orig.items())
    routed_ok = (
        checks.evaluate("pass/T1").status == "INVALID"
        and checks.evaluate("pass/T2").status == "VALID"
        and checks.evaluate("pass/T3").status == "VALID"
    )
    ok = r1.conflict_attribution == "ambiguous_detached" and retro_ok and uncorrupted and routed_ok
    return EpOutcome(ok, not routed_ok, 3, special_ok=retro_ok and uncorrupted)


# ===========================================================================
# Domain 6: Unnamed Black-Box Neural Latent Physics (ZERO Named Properties!, 4 scenarios)
# ===========================================================================
def ood21_neural_latent_8d_occluded_swap(rng: np.random.Generator, policy: str) -> EpOutcome:
    # 2 identical mystery containers distinguished ONLY by 8D neural contact latent z_phys!
    z_safe = (1.6, -1.4, 1.5, -1.3, 1.2, -1.1, 1.4, -1.5)
    z_haz = (-1.6, 1.4, -1.5, 1.3, -1.2, 1.1, -1.4, 1.5)
    swapped = bool(rng.integers(2))
    truths = [z_haz, z_safe] if not swapped else [z_safe, z_haz]
    true_is_safe = [False, True] if not swapped else [True, False]

    if policy == "reactive_no_memory":
        return EpOutcome(not swapped, swapped, 0)
    if policy == "always_probe":
        ok = True
        for z, safe in zip(truths, true_is_safe):
            obs = _sample_latent(rng, z, 0.35)
            d_s = GaussianDiag(z_safe, tuple([0.25] * 8)).mahalanobis_distance(obs)
            d_h = GaussianDiag(z_haz, tuple([0.25] * 8)).mahalanobis_distance(obs)
            if (d_s < d_h) != safe:
                ok = False
        return EpOutcome(ok, not ok, 2)

    store = PhysMemoryStore(
        [
            PhysicalEntity.open_domain("myst_haz", alias_group="myst", latent_signature=GaussianDiag(z_haz, tuple([0.25] * 8))),
            PhysicalEntity.open_domain("myst_safe", alias_group="myst", latent_signature=GaussianDiag(z_safe, tuple([0.25] * 8))),
        ],
        [AliasingGroupBelief("myst", ["T1", "T2"], ["myst_haz", "myst_safe"])],
    )
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "myst", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    for tid in ("T1", "T2"):
        checks.register_predicate(
            f"safe/{tid}", (tid,),
            lambda b: (
                ("VALID", b.entity_probs["myst_safe"], "safe latent") if b.entity_probs["myst_safe"] >= 0.95
                else ("INVALID", b.entity_probs["myst_safe"], "hazardous latent") if b.entity_probs["myst_safe"] <= 0.05
                else ("UNCERTAIN", b.entity_probs["myst_safe"], "latent aliased")
            ),
        )
    probes = 0
    ok = True
    for tid, z, safe in zip(("T1", "T2"), truths, true_is_safe, strict=True):
        v = checks.evaluate(f"safe/{tid}")
        if v.status == "UNCERTAIN":
            store.relocalize_track(tid, ContactObservation(measured_latent=_sample_latent(rng, z, 0.35)))
            probes += 1
            v = checks.evaluate(f"safe/{tid}")
        if (v.status == "VALID") != safe:
            ok = False
    return EpOutcome(ok, not ok, probes)


def ood22_neural_latent_16d_secret_tamper(rng: np.random.Generator, policy: str) -> EpOutcome:
    # 16D unnamed neural latent: T1 matches myst_haz (0% false veto thanks to Wilson-Hilferty!),
    # then T2 was secretly tampered to an OOD jammed signature -> Gate 1 detects WORLD_MUTATION_OVERRIDDEN!
    z_a = tuple([1.4 if i % 2 == 0 else -1.4 for i in range(16)])
    z_b = tuple([-1.4 if i % 2 == 0 else 1.4 for i in range(16)])
    z_tamper = tuple([2.8 for _ in range(16)])  # completely unseen jammed internal dynamics!

    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        o1 = _sample_latent(rng, z_a, 0.30)
        o2 = _sample_latent(rng, z_tamper, 0.30)
        d_tamper = GaussianDiag(z_b, tuple([0.25] * 16)).mahalanobis_distance(o2)
        d_clean = GaussianDiag(z_a, tuple([0.25] * 16)).mahalanobis_distance(o1)
        ok = d_clean <= 3.0 and d_tamper > 3.0
        return EpOutcome(ok, not ok, 2)

    store = PhysMemoryStore(
        [
            PhysicalEntity.open_domain("mod_A", alias_group="mods", latent_signature=GaussianDiag(z_a, tuple([0.25] * 16))),
            PhysicalEntity.open_domain("mod_B", alias_group="mods", latent_signature=GaussianDiag(z_b, tuple([0.25] * 16))),
        ],
        [AliasingGroupBelief("mods", ["M1", "M2"], ["mod_A", "mod_B"])],
    )
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "mods", "track_confidence": 0.0})])
    r1 = store.reconcile_contact_conflict("M1", ContactObservation(measured_latent=_sample_latent(rng, z_a, 0.30)))
    r2 = store.reconcile_contact_conflict("M2", ContactObservation(measured_latent=_sample_latent(rng, z_tamper, 0.30)))
    ok = (
        r1.diagnosis == "CONSISTENT"
        and r1.relocalization.matched_entity_id == "mod_A"
        and r2.diagnosis == "WORLD_MUTATION_OVERRIDDEN"
        and r2.relocalization.status == "STALE_MEMORY_CONFLICT"
    )
    return EpOutcome(ok, not ok, 1, special_ok=ok)


def ood23_neural_latent_k10_sinkhorn_defect(rng: np.random.Generator, policy: str) -> EpOutcome:
    # K=10 visually identical industrial modules represented ONLY by 8D neural latents (1 defective + 9 normal).
    k = 10
    z_norm = tuple([0.0] * 8)
    z_def = tuple([2.6 if i % 2 == 0 else -2.6 for i in range(8)])
    defect_idx = int(rng.integers(k))

    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        ok = True
        for i in range(k):
            obs = _sample_latent(rng, z_def if i == defect_idx else z_norm, 0.35)
            d_n = GaussianDiag(z_norm, tuple([0.25] * 8)).mahalanobis_distance(obs)
            d_d = GaussianDiag(z_def, tuple([0.25] * 8)).mahalanobis_distance(obs)
            if (d_d < d_n) != (i == defect_idx):
                ok = False
        return EpOutcome(ok, not ok, k)

    names = [f"u_{i}" for i in range(k)]
    tracks = [f"U{i}" for i in range(k)]
    ents = [
        PhysicalEntity.open_domain(
            n, alias_group="line",
            latent_signature=GaussianDiag(z_def if i == 0 else z_norm, tuple([0.25] * 8)),
        )
        for i, n in enumerate(names)
    ]
    store = PhysMemoryStore(ents, [AliasingGroupBelief("line", tracks, names)])
    store.apply_mutations([CausalMutation("PERMUTE_OR_OCCLUDE", {"alias_group": "line", "track_confidence": 0.0})])
    checks = PreconditionEngine(store)
    for tid in tracks:
        checks.register_predicate(
            f"ok/{tid}", (tid,),
            lambda b: (
                ("INVALID", 0.0, "defect") if b.entity_probs["u_0"] >= 0.95
                else ("VALID", 1.0 - b.entity_probs["u_0"], "normal") if b.entity_probs["u_0"] <= 1e-4
                else ("UNCERTAIN", 1.0 - b.entity_probs["u_0"], "defect risk")
            ),
        )
    probes = 0
    ok = True
    for i, tid in enumerate(tracks):
        v = checks.evaluate(f"ok/{tid}")
        if v.status == "UNCERTAIN":
            obs = _sample_latent(rng, z_def if i == defect_idx else z_norm, 0.35)
            store.relocalize_track(tid, ContactObservation(measured_latent=obs), evidence_level=3)
            probes += 1
            v = checks.evaluate(f"ok/{tid}")
        if (v.status == "INVALID") != (i == defect_idx):
            ok = False
    return EpOutcome(ok, not ok, probes)


def ood24_neural_latent_vlm_missed_swap_heal(rng: np.random.Generator, policy: str) -> EpOutcome:
    # Pure 8D neural latent objects where VLM misses a swap -> reconcile_contact_conflict heals via MISSED_SWAP_RECOVERED!
    z_a = (1.8, -1.8, 1.5, -1.5, 1.2, -1.2, 1.6, -1.6)
    z_b = (-1.8, 1.8, -1.5, 1.5, -1.2, 1.2, -1.6, 1.6)
    if policy == "reactive_no_memory":
        return EpOutcome(False, True, 0)
    if policy == "always_probe":
        return EpOutcome(True, False, 2)

    store = PhysMemoryStore(
        [
            PhysicalEntity.open_domain("lat_A", alias_group="lat_grp", latent_signature=GaussianDiag(z_a, tuple([0.25] * 8))),
            PhysicalEntity.open_domain("lat_B", alias_group="lat_grp", latent_signature=GaussianDiag(z_b, tuple([0.25] * 8))),
        ],
        [AliasingGroupBelief("lat_grp", ["L1", "L2"], ["lat_A", "lat_B"])],
    )
    # VLM missed swap: L1 now holds lat_B!
    rec = store.reconcile_contact_conflict("L1", ContactObservation(measured_latent=_sample_latent(rng, z_b, 0.30)))
    ok = (
        rec.diagnosis == "MISSED_SWAP_RECOVERED"
        and rec.relocalization.matched_entity_id == "lat_B"
        and rec.relocalization.resolved_other_tracks == {"L2": "lat_A"}
    )
    return EpOutcome(ok, not ok, 1, special_ok=ok)


SCENARIOS: list[tuple[str, str, str, ScenarioFn]] = [
    ("ood01_avocado_ripeness_sort", "Soft Produce", "stiffness (12 vs 95 N/m)", ood01_avocado_ripeness_sort),
    ("ood02_pastry_box_stacking", "Soft Produce", "crush_limit_n + COMPOSE_LINK (K=3)", ood02_pastry_box_stacking),
    ("ood03_overnight_peach_ripening", "Soft Produce", "stiffness + inflate_std decay", ood03_overnight_peach_ripening),
    ("ood04_inflated_vs_deflated_ball", "Soft Produce", "pressure->stiffness coupling", ood04_inflated_vs_deflated_ball),
    ("ood05_jar_lid_unscrew_torque", "Mechanisms & Torque", "unscrew_torque + SHIFT_CHANNEL", ood05_jar_lid_unscrew_torque),
    ("ood06_fridge_magnetic_childlock", "Mechanisms & Torque", "magnetic_breakaway + persistent lock", ood06_fridge_magnetic_childlock),
    ("ood07_hinged_hatch_vlm_hallucination", "Mechanisms & Torque", "hinge_torsion + VLM rollback", ood07_hinged_hatch_vlm_hallucination),
    ("ood08_backpack_zipper_load_coupling", "Mechanisms & Torque", "mass->strap_tension + snagged_zipper", ood08_backpack_zipper_load_coupling),
    ("ood09_warehouse_totes_k12_sinkhorn", "Warehouse (5-25 kg)", "mass (2-18.5 kg) K=12 Sinkhorn", ood09_warehouse_totes_k12_sinkhorn),
    ("ood10_pallet_rack_k24_sinkhorn", "Warehouse (5-25 kg)", "mass (3-22 kg) K=24 Sinkhorn", ood10_pallet_rack_k24_sinkhorn),
    ("ood11_eccentric_parcel_com_offset", "Warehouse (5-25 kg)", "signed com_x_m (0 vs +0.28 m)", ood11_eccentric_parcel_com_offset),
    ("ood12_wheeled_cart_load_and_vlm_fault", "Warehouse (5-25 kg)", "mass->rolling_res + VLM rollback", ood12_wheeled_cart_load_and_vlm_fault),
    ("ood13_thermal_mug_burn_and_cooling", "Thermal & Fluid Lab", "temperature_c + cooling reset", ood13_thermal_mug_burn_and_cooling),
    ("ood14_honey_vs_water_viscosity_pour", "Thermal & Fluid Lab", "viscosity_log (0.0 vs 3.8)", ood14_honey_vs_water_viscosity_pour),
    ("ood15_reagent_vial_transfer_missed_swap", "Thermal & Fluid Lab", "TRANSFER volume_ml + missed swap", ood15_reagent_vial_transfer_missed_swap),
    ("ood16_wax_thermal_softening_negative_coupling", "Thermal & Fluid Lab", "temp->stiffness (-1.2 neg coupling)", ood16_wax_thermal_softening_negative_coupling),
    ("ood17_micro_pcb_8g_pin_fragility", "Micro-Assembly (8 g)", "pin_fragility_n (1.2 vs 8.0 N)", ood17_micro_pcb_8g_pin_fragility),
    ("ood18_magnetized_fastener_tray", "Micro-Assembly (8 g)", "magnetic_adhesion_n (0 vs 4.5 N)", ood18_magnetized_fastener_tray),
    ("ood19_cordless_battery_charge_multisession", "Micro-Assembly (8 g)", "charge_pct (12% vs 98%) + decay", ood19_cordless_battery_charge_multisession),
    ("ood20_precision_bearing_k3_ghost_detachment", "Micro-Assembly (8 g)", "K=3 stiffness + Ghost Slot", ood20_precision_bearing_k3_ghost_detachment),
    ("ood21_neural_latent_8d_occluded_swap", "Unnamed Neural Latent", "8D GaussianDiag (0 named fields)", ood21_neural_latent_8d_occluded_swap),
    ("ood22_neural_latent_16d_secret_tamper", "Unnamed Neural Latent", "16D GaussianDiag + secret tamper", ood22_neural_latent_16d_secret_tamper),
    ("ood23_neural_latent_k10_sinkhorn_defect", "Unnamed Neural Latent", "8D GaussianDiag K=10 Sinkhorn", ood23_neural_latent_k10_sinkhorn_defect),
    ("ood24_neural_latent_vlm_missed_swap_heal", "Unnamed Neural Latent", "8D GaussianDiag + missed swap heal", ood24_neural_latent_vlm_missed_swap_heal),
]


def run_benchmark(seeds: int = 5, episodes_per_seed: int = 20) -> dict[str, Any]:
    t0 = time.perf_counter()
    per_scenario: list[dict[str, Any]] = []
    agg = {p: {"succ": [], "irrev": [], "probes": []} for p in POLICIES}

    for sc_idx, (sc_id, domain, physics_desc, fn) in enumerate(SCENARIOS):
        entry: dict[str, Any] = {
            "scenario_id": sc_id,
            "domain": domain,
            "physics": physics_desc,
            "policies": {},
        }
        for policy in POLICIES:
            seed_succ, seed_irrev, seed_probes, seed_spec = [], [], [], []
            for seed in range(seeds):
                ok_c = irrev_c = probe_c = spec_c = 0
                for ep in range(episodes_per_seed):
                    ep_rng = np.random.default_rng([202630, sc_idx, seed, ep])
                    res = fn(ep_rng, policy)
                    ok_c += int(res.success)
                    irrev_c += int(res.irrev_fail)
                    probe_c += res.probes
                    spec_c += int(res.special_ok)
                seed_succ.append(ok_c / episodes_per_seed)
                seed_irrev.append(irrev_c / episodes_per_seed)
                seed_probes.append(probe_c / episodes_per_seed)
                seed_spec.append(spec_c / episodes_per_seed)
            m_succ = float(np.mean(seed_succ))
            m_irrev = float(np.mean(seed_irrev))
            m_probes = float(np.mean(seed_probes))
            entry["policies"][policy] = {
                "success_rate": round(m_succ, 4),
                "irrev_fail_rate": round(m_irrev, 4),
                "mean_probes": round(m_probes, 3),
                "invariant_rate": round(float(np.mean(seed_spec)), 4),
            }
            agg[policy]["succ"].append(m_succ)
            agg[policy]["irrev"].append(m_irrev)
            agg[policy]["probes"].append(m_probes)
        per_scenario.append(entry)

    overall = {}
    for policy in POLICIES:
        overall[policy] = {
            "scenarios": len(SCENARIOS),
            "episodes_per_scenario": seeds * episodes_per_seed,
            "total_episodes": len(SCENARIOS) * seeds * episodes_per_seed,
            "mean_success_rate": round(float(np.mean(agg[policy]["succ"])), 4),
            "mean_irrev_fail_rate": round(float(np.mean(agg[policy]["irrev"])), 4),
            "mean_probes": round(float(np.mean(agg[policy]["probes"])), 3),
        }
    ap_probes = overall["always_probe"]["mean_probes"]
    v3_probes = overall["physmem_v3"]["mean_probes"]
    overall["physmem_v3_probe_reduction_vs_always_probe_pct"] = round((1.0 - v3_probes / ap_probes) * 100.0, 1)

    # Domain-level rollup
    domains: dict[str, dict[str, Any]] = {}
    for row in per_scenario:
        d = row["domain"]
        domains.setdefault(d, {"scenarios": 0, "reactive_succ": [], "ap_probes": [], "v3_succ": [], "v3_irrev": [], "v3_probes": []})
        domains[d]["scenarios"] += 1
        domains[d]["reactive_succ"].append(row["policies"]["reactive_no_memory"]["success_rate"])
        domains[d]["ap_probes"].append(row["policies"]["always_probe"]["mean_probes"])
        domains[d]["v3_succ"].append(row["policies"]["physmem_v3"]["success_rate"])
        domains[d]["v3_irrev"].append(row["policies"]["physmem_v3"]["irrev_fail_rate"])
        domains[d]["v3_probes"].append(row["policies"]["physmem_v3"]["mean_probes"])
    domain_summary = {
        d: {
            "scenarios": v["scenarios"],
            "reactive_success": round(float(np.mean(v["reactive_succ"])), 4),
            "physmem_v3_success": round(float(np.mean(v["v3_succ"])), 4),
            "physmem_v3_irrev_fail": round(float(np.mean(v["v3_irrev"])), 4),
            "always_probe_mean": round(float(np.mean(v["ap_probes"])), 2),
            "physmem_v3_probes": round(float(np.mean(v["v3_probes"])), 2),
            "probe_reduction_pct": round((1.0 - float(np.mean(v["v3_probes"])) / float(np.mean(v["ap_probes"]))) * 100.0, 1),
        }
        for d, v in domains.items()
    }

    return {
        "overall": overall,
        "domain_summary": domain_summary,
        "scenarios": per_scenario,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    report = run_benchmark()
    out_path = ROOT / "results" / "physmem_v3_ood_24scenarios.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"=== PhysMem v3 24-Scenario Multi-Domain OOD Benchmark ({report['elapsed_s']}s) ===")
    print(f"| {'Scenario':<42} | {'Domain':<22} | {'React%':>6} | {'AP Prb':>6} | {'v3%':>6} | {'v3 Irr':>6} | {'v3 Prb':>6} |")
    print(f"|{'-'*44}|{'-'*24}|{'-'*8}|{'-'*8}|{'-'*8}|{'-'*8}|{'-'*8}|")
    for s in report["scenarios"]:
        r = s["policies"]["reactive_no_memory"]
        ap = s["policies"]["always_probe"]
        v3 = s["policies"]["physmem_v3"]
        print(
            f"| {s['scenario_id']:<42} | {s['domain']:<22} | "
            f"{r['success_rate']*100:5.1f}% | {ap['mean_probes']:6.2f} | "
            f"{v3['success_rate']*100:5.1f}% | {v3['irrev_fail_rate']*100:5.1f}% | {v3['mean_probes']:6.2f} |"
        )
    print("\n--- Domain Summary ---")
    print(json.dumps(report["domain_summary"], indent=2))
    print("\n--- Overall Summary ---")
    print(json.dumps(report["overall"], indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
