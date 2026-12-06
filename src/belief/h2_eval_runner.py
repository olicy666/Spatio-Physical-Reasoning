"""Paired H2 episodes and seed-level inference with no simulator dependencies."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum
from typing import Literal, Protocol

import numpy as np

from .phys_memory import (
    AliasingGroupBelief,
    CausalMutation,
    ContactObservation,
    ExtrinsicState,
    Gaussian1D,
    IntrinsicCore,
    PhysicalEntity,
    PhysMemoryStore,
    PreconditionEngine,
)

SCENARIOS = (
    "A1_tracked_swap",
    "A2_occluded_swap",
    "A3_secret_refill",
    "B_multisession_drawer",
)
FULL_METHOD = "physmem_full"
GRAVITY = 9.81
PROBE_MASS_STD = 0.055
EMPTY_CUP_CRUSH_LIMIT_N = 8.4
FILLED_CUP_CRUSH_LIMIT_N = 18.0
DAMPING_STD = 0.045
RAIL_LOAD_COUPLING = 0.60
CUP_PRIOR = Gaussian1D(0.45, 0.35)
DRAWER_PRIOR = Gaussian1D(0.25, 0.08)
UNKNOWN_CONTENT = Gaussian1D(0.40, 0.38)
EMPTY_CONTENT = Gaussian1D(0.0, 0.01)
BOX_RATING = Gaussian1D(5.2, 0.25)
LATCH_DELTA = "mid_stroke_latch"
CUP_TRACKS = ("track_1", "track_2")


@dataclass(frozen=True)
class Method:
    memory: bool = True
    always_probe: bool = False
    hard_identity: bool = False
    propagate_events: bool = True
    mutual_exclusion: bool = True
    conflict_veto: bool = True

    @property
    def conflict_threshold(self) -> float:
        return 3.0 if self.conflict_veto else 1e9


METHODS = {
    "reactive_no_history": Method(memory=False),
    "always_probe_asid": Method(memory=False, always_probe=True),
    "hard_id_no_matrix_w": Method(hard_identity=True),
    "physmem_no_event_prop": Method(propagate_events=False),
    "physmem_no_mutual_excl": Method(mutual_exclusion=False),
    "physmem_no_conflict_veto": Method(conflict_veto=False),
    FULL_METHOD: Method(),
}


@dataclass(frozen=True)
class CupTruth:
    entity_id: str
    mass_kg: float
    shell_mass_kg: float = 0.17
    crush_limit_n: float = FILLED_CUP_CRUSH_LIMIT_N
    alias_group: str = "opaque_cup"


@dataclass(frozen=True)
class SupportTruth:
    entity_id: str
    true_load_limit_n: float


@dataclass(frozen=True)
class DrawerTruth:
    entity_id: str
    intrinsic_damping: float
    has_latch: bool
    tool_mass_kg: float = 0.0
    session: int = 1

    @property
    def effective_damping(self) -> float:
        return self.intrinsic_damping + RAIL_LOAD_COUPLING * self.tool_mass_kg


@dataclass(frozen=True)
class CupProbeOutcome:
    obs: ContactObservation
    irrev_fail: bool = False
    fail_reason: str = "none"


@dataclass(frozen=True)
class CupLiftOutcome:
    obs: ContactObservation
    lifted: bool
    effort_used: float
    irrev_fail: bool = False
    fail_reason: str = "none"


@dataclass(frozen=True)
class CupPlaceOutcome:
    placed: bool
    irrev_fail: bool = False
    fail_reason: str = "none"


@dataclass(frozen=True)
class DrawerProbeOutcome:
    obs: ContactObservation
    hit_mid_stroke_stop: bool


@dataclass(frozen=True)
class DrawerExecOutcome:
    opened: bool
    hit_latch_jam: bool
    obs: ContactObservation
    effort_used: float
    irrev_fail: bool = False
    fail_reason: str = "none"


class H2PhysicsBackend(Protocol):
    def probe_cup(self, cup_spec: CupTruth, rng: np.random.Generator) -> CupProbeOutcome: ...

    def lift_cup(
        self, cup_spec: CupTruth, est_mass_kg: float, est_sigma_kg: float, rng: np.random.Generator,
    ) -> CupLiftOutcome: ...

    def place_cup_on_support(
        self, cup_spec: CupTruth, lift_outcome: CupLiftOutcome, target_support: SupportTruth,
    ) -> CupPlaceOutcome: ...

    def probe_drawer(
        self, drawer_spec: DrawerTruth, rng: np.random.Generator,
    ) -> DrawerProbeOutcome: ...

    def open_drawer(
        self, drawer_spec: DrawerTruth, est_damping: float, est_sigma_damping: float,
        unlock_latch_first: bool, rng: np.random.Generator,
    ) -> DrawerExecOutcome: ...


def effort_for_mass(mass_kg: float, sigma_kg: float) -> float:
    force = (mass_kg + 1.15 * sigma_kg + 0.16) * GRAVITY
    return float(np.clip((force - 3.8) / 20.0, 0.14, 0.96))


def effort_for_damping(damping: float, sigma: float) -> float:
    return float(np.clip(0.42 + 0.47 * (damping + 1.15 * sigma), 0.42, 0.92))


class AnalyticH2Backend:
    """Force-limit and contact-noise model using the shared physical truth."""

    def __init__(self) -> None:
        self._crushed_supports: set[str] = set()

    @staticmethod
    def _mass_obs(cup: CupTruth, rng: np.random.Generator) -> ContactObservation:
        mass = max(0.08, float(rng.normal(cup.mass_kg, PROBE_MASS_STD)))
        return ContactObservation(measured_mass=Gaussian1D(mass, PROBE_MASS_STD))

    @staticmethod
    def _damping_obs(drawer: DrawerTruth, rng: np.random.Generator) -> ContactObservation:
        damping = float(np.clip(rng.normal(drawer.effective_damping, DAMPING_STD), 0.0, 1.0))
        return ContactObservation(measured_damping=Gaussian1D(damping, DAMPING_STD))

    def probe_cup(self, cup_spec: CupTruth, rng: np.random.Generator) -> CupProbeOutcome:
        crushed = 6.5 > cup_spec.crush_limit_n
        return CupProbeOutcome(self._mass_obs(cup_spec, rng), crushed, "cup_crush" if crushed else "none")

    def lift_cup(
        self, cup_spec: CupTruth, est_mass_kg: float, est_sigma_kg: float, rng: np.random.Generator,
    ) -> CupLiftOutcome:
        effort = effort_for_mass(est_mass_kg, est_sigma_kg)
        obs = self._mass_obs(cup_spec, rng)
        if 3.2 + 16.5 * effort > cup_spec.crush_limit_n:
            return CupLiftOutcome(obs, False, effort, True, "cup_crush")
        supported_mass = (3.8 + 20.0 * effort) / GRAVITY - 0.16
        if cup_spec.mass_kg - supported_mass > 0.35:
            return CupLiftOutcome(obs, False, effort, fail_reason="lift_stall")
        return CupLiftOutcome(obs, True, effort)

    def place_cup_on_support(
        self, cup_spec: CupTruth, lift_outcome: CupLiftOutcome, target_support: SupportTruth,
    ) -> CupPlaceOutcome:
        if not lift_outcome.lifted or lift_outcome.irrev_fail:
            return CupPlaceOutcome(False, lift_outcome.irrev_fail, lift_outcome.fail_reason)
        if (target_support.entity_id in self._crushed_supports
                or cup_spec.mass_kg * GRAVITY > target_support.true_load_limit_n):
            self._crushed_supports.add(target_support.entity_id)
            return CupPlaceOutcome(False, True, "box_crush")
        return CupPlaceOutcome(True)

    def probe_drawer(
        self, drawer_spec: DrawerTruth, rng: np.random.Generator,
    ) -> DrawerProbeOutcome:
        return DrawerProbeOutcome(self._damping_obs(drawer_spec, rng), drawer_spec.has_latch)

    def open_drawer(
        self, drawer_spec: DrawerTruth, est_damping: float, est_sigma_damping: float,
        unlock_latch_first: bool, rng: np.random.Generator,
    ) -> DrawerExecOutcome:
        effort = effort_for_damping(est_damping, est_sigma_damping)
        obs = self._damping_obs(drawer_spec, rng)
        if drawer_spec.has_latch and not unlock_latch_first:
            snapped = effort > 0.72
            return DrawerExecOutcome(False, True, obs, effort, snapped, "latch_snap" if snapped else "latch_jam")
        opened = effort >= 0.37 + 0.47 * drawer_spec.effective_damping
        return DrawerExecOutcome(opened, False, obs, effort, fail_reason="none" if opened else "drawer_stall")


@dataclass(frozen=True)
class EpisodeSpec:
    scenario: str
    seed: int
    ep_idx: int
    cups: tuple[CupTruth, ...]  # Physical truth in post-swap track order.
    box: SupportTruth
    tray: SupportTruth
    filled_cup: str | None = None
    steel_mass_kg: float | None = None
    swapped: bool = False
    track_confidence: float = 0.0
    discovery_cup: CupTruth | None = None
    drawers: tuple[DrawerTruth, ...] = ()
    tool_mass_kg: float = 0.0

    def noise(self, stage: int, target: int, action: Action) -> np.random.Generator:
        return np.random.default_rng([
            self.seed, self.ep_idx, SCENARIOS.index(self.scenario), stage, target, action, 1,
        ])


class Action(IntEnum):
    PROBE = 0
    LIFT = 1
    RETRY_LIFT = 2
    OPEN = 3
    ASSIGN = 4


def make_episode_spec(scenario: str, seed: int, ep_idx: int) -> EpisodeSpec:
    if scenario not in SCENARIOS or min(seed, ep_idx) < 0:
        raise ValueError("Expected a valid scenario, nonnegative seed and nonnegative episode index")
    is_drawer = scenario == SCENARIOS[3]
    rng = np.random.default_rng([seed, ep_idx, int(is_drawer), 0])
    box = SupportTruth("box_fragile", float(rng.uniform(4.8, 5.6)))
    tray = SupportTruth("tray_sturdy", 28.0)
    if is_drawer:
        discovery = CupTruth("cup_s1", 0.17, crush_limit_n=EMPTY_CUP_CRUSH_LIMIT_N)
        refilled = replace(discovery, mass_kg=0.95, crush_limit_n=FILLED_CUP_CRUSH_LIMIT_N)
        drawers = (
            DrawerTruth("drawer_1", float(rng.uniform(0.70, 0.88)), True),
            DrawerTruth("drawer_2", float(rng.uniform(0.15, 0.28)), False),
        )
        return EpisodeSpec(
            scenario, seed, ep_idx, (refilled,), box, tray,
            discovery_cup=discovery, drawers=drawers, tool_mass_kg=0.85,
        )

    shell = float(rng.uniform(0.16, 0.18))
    steel = float(rng.uniform(0.72, 0.92))
    filled = int(rng.integers(2))
    swapped = bool(rng.integers(2))
    confidence = float(rng.uniform(0.93, 1.0)) if scenario == SCENARIOS[0] else 0.0
    empty_mass = float(rng.uniform(0.85, 1.05)) if scenario == SCENARIOS[2] else shell
    masses = [empty_mass, empty_mass]
    masses[filled] = shell + steel
    cups = tuple(
        CupTruth(
            entity_id, mass, shell,
            FILLED_CUP_CRUSH_LIMIT_N if mass > 0.50 else EMPTY_CUP_CRUSH_LIMIT_N,
        )
        for entity_id, mass in zip(("cup_A", "cup_B"), masses, strict=True)
    )
    return EpisodeSpec(
        scenario, seed, ep_idx, cups[::-1] if swapped else cups, box, tray,
        filled_cup=cups[filled].entity_id, steel_mass_kg=steel, swapped=swapped, track_confidence=confidence,
    )


@dataclass
class EpisodeResult:
    scenario: str
    method: str
    seed: int
    ep_idx: int
    success: bool = True
    irrev_fail: bool = False
    fail_reason: str = "none"
    probes: int = 0
    vlm_wakeups: int = 0
    precond_cache_hits: int = 0
    precond_recomputations: int = 0
    stale_conflict_detected: bool = False
    elapsed_s: float = 0.0
    discovery_probes: int = 0
    discovery_fail_reason: str = "none"
    aliasing_std_before_probe: dict[str, float] = field(default_factory=dict)
    lift_retries: int = 0
    lift_mass_estimates: dict[str, list[Gaussian1D]] = field(default_factory=dict)
    pre_lift_routes: dict[str, str] = field(default_factory=dict)
    cup_routes: dict[str, str] = field(default_factory=dict)
    drawer_efforts: dict[str, float] = field(default_factory=dict)

    @property
    def precond_cache_hit_rate(self) -> float:
        lookups = self.precond_cache_hits + self.precond_recomputations
        return self.precond_cache_hits / lookups if lookups else 0.0

    def fail(self, reason: str, irreversible: bool = False) -> None:
        if self.success or (irreversible and not self.irrev_fail):
            self.fail_reason = reason
        self.success = False
        self.irrev_fail |= irreversible

    def wakeup(self, **flags: bool) -> None:
        self.vlm_wakeups += PreconditionEngine.evaluate_wakeup(**flags) != "SILENT_COMMITTED_EXEC"


def _entity(
    entity_id: str, persistence: Literal["fixture", "container", "rigid_payload"], mass: Gaussian1D,
    *, group: str = "",
    load: Gaussian1D = Gaussian1D(18.0, 0.5), content: Gaussian1D = EMPTY_CONTENT,
    damping: Gaussian1D | None = None,
) -> PhysicalEntity:
    return PhysicalEntity(
        entity_id, entity_id, group, persistence,
        IntrinsicCore(mass, Gaussian1D(0.50, 0.10), load, damping),
        ExtrinsicState(content_mass=content), rail_load_coupling=RAIL_LOAD_COUPLING,
    )


def _event(store: PhysMemoryStore, op: str, **params: object) -> None:
    store.apply_mutations([CausalMutation(op, params)])


def _cup_memory(spec: EpisodeSpec, method: Method, result: EpisodeResult) -> PhysMemoryStore:
    group_name = "opaque_cup"
    entity_ids = ("cup_A", "cup_B")
    shell_prior = Gaussian1D(0.17, 0.012)
    assert spec.steel_mass_kg is not None and spec.filled_cup is not None
    entities = [_entity(name, "container", shell_prior, group=group_name) for name in entity_ids]
    entities.append(_entity("steel_block", "rigid_payload", Gaussian1D(spec.steel_mass_kg, 0.012)))
    store = PhysMemoryStore(entities)
    if method.propagate_events:
        _event(store, "FILL", dst_id=spec.filled_cup, src_id="steel_block")
        result.wakeup(causal_event_commit=True)
    else:
        _event(store, "OBSERVE_VISUAL_PRIOR", entity_id=spec.filled_cup, content_mass=UNKNOWN_CONTENT)

    confidence = spec.track_confidence
    observed_swap = confidence > 0.0 and spec.swapped
    permutation = dict(zip(CUP_TRACKS, CUP_TRACKS[::-1], strict=True)) if observed_swap else None
    if method.hard_identity:
        # Blind tracking ties keep the old correspondence. Singleton groups allow physical vetoes.
        assigned = entity_ids[::-1] if observed_swap else entity_ids
        for name, track in zip(assigned, CUP_TRACKS, strict=True):
            alias = f"opaque_cup_{track}"
            proxy = replace(store.get_entity(name), entity_id=alias, alias_group=alias)
            store.register_entity(proxy)
            store.register_aliasing_group(AliasingGroupBelief(alias, [track], [alias]))
    elif confidence == 0.0 and not method.mutual_exclusion:
        # Moment-match each row of W into an independent marginal at the occlusion boundary.
        association = AliasingGroupBelief(group_name, CUP_TRACKS, entity_ids)
        association.apply_swap_or_occlusion(confidence)
        for track in CUP_TRACKS:
            mass = association.marginal_belief(track, store.entities).mass
            alias = f"opaque_cup_{track}"
            content = Gaussian1D(max(0.0, mass.mean - shell_prior.mean), mass.std)
            store.register_entity(_entity(alias, "container", shell_prior, group=alias, content=content))
            store.register_aliasing_group(AliasingGroupBelief(alias, [track], [alias]))
    else:
        store.register_aliasing_group(AliasingGroupBelief(group_name, CUP_TRACKS, entity_ids))
        _event(store, "SWAP_OR_OCCLUDE", alias_group=group_name,
               track_confidence=confidence, track_permutation=permutation)
    return store


def _observe_cup(
    store: PhysMemoryStore, track: str, obs: ContactObservation, method: Method,
    result: EpisodeResult, *, evidence_level: int,
) -> Gaussian1D:
    contact = store.relocalize_track(
        track, obs, evidence_level=evidence_level,
        conflict_mahalanobis_thresh=method.conflict_threshold,
        auto_override_on_stale=method.conflict_veto,
    )
    stale = contact.status == "STALE_MEMORY_CONFLICT"
    result.stale_conflict_detected |= stale
    result.wakeup(expectation_violation=stale)
    return store.marginal_belief(track).mass


def _mass(obs: ContactObservation) -> Gaussian1D:
    if obs.measured_mass is None:
        raise ValueError("Cup contact did not provide a mass observation")
    return obs.measured_mass


def _damping(obs: ContactObservation) -> Gaussian1D:
    if obs.measured_damping is None:
        raise ValueError("Drawer contact did not provide a damping observation")
    return obs.measured_damping


def _cup_tasks(
    backend: H2PhysicsBackend, spec: EpisodeSpec, method: Method, result: EpisodeResult,
    store: PhysMemoryStore | None, tracks: tuple[str, ...], stage: int,
) -> None:
    engine = PreconditionEngine(store) if store is not None else None
    if engine is not None and store is not None:
        store.register_entity(_entity(spec.box.entity_id, "fixture", Gaussian1D(0.1, 0.03), load=BOX_RATING))
        for track in tracks:
            engine.register_action_safe(f"lift/{track}", track)
            engine.register_stack_safe(f"stack/{track}", track, spec.box.entity_id)
            result.aliasing_std_before_probe[track] = store.marginal_belief(track).mass_std_aliasing

    fragile_track = tracks[int(spec.noise(stage, 0, Action.ASSIGN).integers(len(tracks)))]
    plans: dict[str, tuple[Gaussian1D, bool]] = {}

    def box_is_safe(track: str, estimate: Gaussian1D) -> bool:
        if engine is not None:
            return engine.evaluate(f"stack/{track}").status == "VALID"
        if method.always_probe:
            return estimate.scale(GRAVITY).prob_leq(BOX_RATING) >= 0.95
        return track == fragile_track

    for index, (track, cup) in enumerate(zip(tracks, spec.cups, strict=True)):
        estimate = CUP_PRIOR
        probe_needed = method.always_probe
        if engine is not None and store is not None:
            belief = store.marginal_belief(track)
            estimate = belief.mass
            probe_needed = engine.evaluate(f"lift/{track}").status != "VALID"
            result.wakeup(aliasing_spike=probe_needed and belief.mass_std_aliasing > 0.18)
        if probe_needed:
            probe = backend.probe_cup(cup, spec.noise(stage, index, Action.PROBE))
            result.probes += 1
            if probe.irrev_fail:
                result.fail(probe.fail_reason, True)
                continue
            estimate = _mass(probe.obs)
            if store is not None:
                estimate = _observe_cup(store, track, probe.obs, method, result, evidence_level=3)
        plans[track] = (estimate, box_is_safe(track, estimate))

    for index, (track, cup) in enumerate(zip(tracks, spec.cups, strict=True)):
        if track not in plans:
            continue
        estimate, use_box = plans[track]
        result.pre_lift_routes[track] = (spec.box if use_box else spec.tray).entity_id
        lift = backend.lift_cup(cup, estimate.mean, estimate.std, spec.noise(stage, index, Action.LIFT))
        contact = _mass(lift.obs)
        result.lift_mass_estimates[track] = [contact]
        if not lift.irrev_fail and store is not None:
            if estimate.mahalanobis_distance(contact) > method.conflict_threshold:
                estimate = _observe_cup(store, track, lift.obs, method, result, evidence_level=3)
            use_box = box_is_safe(track, estimate)
        if not lift.lifted and not lift.irrev_fail and (method.memory or method.always_probe):
            # A safe stall permits one motion retry using measured load, independent of the placement veto.
            result.lift_retries += 1
            # Increase the vertical force limit by at least 4 N if the stalled trace was saturated.
            retry_force = 3.8 + 20.0 * (lift.effort_used + 0.20)
            retry_mass = max(contact.mean, retry_force / GRAVITY - 0.16 - 1.15 * contact.std)
            lift = backend.lift_cup(cup, retry_mass, contact.std, spec.noise(stage, index, Action.RETRY_LIFT))
            result.lift_mass_estimates[track].append(_mass(lift.obs))
            if not lift.irrev_fail and store is not None:
                if estimate.mahalanobis_distance(_mass(lift.obs)) > method.conflict_threshold:
                    estimate = _observe_cup(store, track, lift.obs, method, result, evidence_level=3)
                    use_box = box_is_safe(track, estimate)
        if not lift.lifted or lift.irrev_fail:
            result.fail(lift.fail_reason, lift.irrev_fail)
            continue
        support = spec.box if use_box else spec.tray
        result.cup_routes[track] = support.entity_id
        placement = backend.place_cup_on_support(cup, lift, support)
        if not placement.placed or placement.irrev_fail:
            result.fail(placement.fail_reason, placement.irrev_fail)
        elif use_box != (cup.mass_kg * GRAVITY <= spec.box.true_load_limit_n):
            result.fail("wrong_support")

    if engine is not None:
        result.precond_cache_hits = engine.cache_hits
        result.precond_recomputations = engine.recomputations


def _mount_latch(store: PhysMemoryStore, drawer: str) -> None:
    _event(store, "MOUNT_DELTA", entity_id=drawer, tag=LATCH_DELTA,
           action_fix="unlock_latch", persistent=True, evidence_level=4)


def _drawer_tasks(
    backend: H2PhysicsBackend, spec: EpisodeSpec, method: Method, result: EpisodeResult,
) -> PhysMemoryStore | None:
    assert spec.discovery_cup is not None
    store = None
    if method.memory:
        fixtures = [
            _entity(d.entity_id, "fixture", Gaussian1D(1.0, 0.10), damping=Gaussian1D(0.45, 0.38))
            for d in spec.drawers
        ]
        cup = spec.discovery_cup.entity_id
        store = PhysMemoryStore([
            *fixtures, _entity(cup, "container", Gaussian1D(0.17, 0.012)),
            _entity("heavy_tool", "rigid_payload", Gaussian1D(spec.tool_mass_kg, 0.01)),
        ])

    def discovery_failure(reason: str) -> None:
        if result.discovery_fail_reason == "none":
            result.discovery_fail_reason = reason

    # All methods receive the same discovery demonstration. Only memory policies retain evidence.
    for index, drawer in enumerate(spec.drawers):
        probe = backend.probe_drawer(drawer, spec.noise(1, index, Action.PROBE))
        result.discovery_probes += 1
        estimate = _damping(probe.obs)
        opened = backend.open_drawer(
            drawer, estimate.mean, estimate.std, probe.hit_mid_stroke_stop, spec.noise(1, index, Action.OPEN),
        )
        if not opened.opened:
            discovery_failure(opened.fail_reason)
        if store is not None:
            store.relocalize_track(drawer.entity_id, probe.obs, evidence_level=4)
            if opened.opened:
                store.relocalize_track(drawer.entity_id, opened.obs, evidence_level=4)
            if probe.hit_mid_stroke_stop:
                _mount_latch(store, drawer.entity_id)
    if store is not None and method.propagate_events:
        _event(store, "LOAD_DRAWER", drawer_id=spec.drawers[1].entity_id, obj_id="heavy_tool")

    cup_probe = backend.probe_cup(spec.discovery_cup, spec.noise(1, 2, Action.PROBE))
    result.discovery_probes += 1
    if cup_probe.irrev_fail:
        discovery_failure(cup_probe.fail_reason)
    else:
        estimate = _mass(cup_probe.obs)
        lift = backend.lift_cup(spec.discovery_cup, estimate.mean, estimate.std, spec.noise(1, 2, Action.LIFT))
        if not lift.lifted or lift.irrev_fail:
            discovery_failure(lift.fail_reason)
        if store is not None:
            store.relocalize_track(spec.discovery_cup.entity_id, cup_probe.obs, evidence_level=4)
    if store is not None:
        _event(store, "SESSION_BOUNDARY", container_content_prior=UNKNOWN_CONTENT)

    for index, drawer in enumerate(spec.drawers):
        drawer = replace(drawer, session=2, tool_mass_kg=spec.tool_mass_kg if index == 1 else 0.0)
        estimate, unlock = DRAWER_PRIOR, False
        if store is not None:
            belief = store.marginal_belief(drawer.entity_id)
            assert belief.damping is not None
            estimate = belief.damping
            unlock = LATCH_DELTA in belief.active_delta_events
        if method.always_probe:
            probe = backend.probe_drawer(drawer, spec.noise(2, index, Action.PROBE))
            result.probes += 1
            estimate, unlock = _damping(probe.obs), probe.hit_mid_stroke_stop
        opened = backend.open_drawer(
            drawer, estimate.mean, estimate.std, unlock, spec.noise(2, index, Action.OPEN),
        )
        result.drawer_efforts[drawer.entity_id] = opened.effort_used
        if not opened.opened or opened.irrev_fail:
            result.fail(opened.fail_reason, opened.irrev_fail or opened.hit_latch_jam)
        if store is not None and not opened.irrev_fail and opened.opened:
            store.relocalize_track(drawer.entity_id, opened.obs, evidence_level=3)
    return store


def run_episode(backend: H2PhysicsBackend, spec: EpisodeSpec, method_name: str) -> EpisodeResult:
    start = time.perf_counter()
    method = METHODS[method_name]
    result = EpisodeResult(spec.scenario, method_name, spec.seed, spec.ep_idx)
    if method.memory:
        result.wakeup(stage_boundary=True)
    if spec.discovery_cup is not None:
        store = _drawer_tasks(backend, spec, method, result)
        _cup_tasks(backend, spec, method, result, store, (spec.discovery_cup.entity_id,), 2)
    else:
        store = _cup_memory(spec, method, result) if method.memory else None
        _cup_tasks(backend, spec, method, result, store, CUP_TRACKS, 1)
    result.elapsed_s = time.perf_counter() - start
    return result


# Two-sided 95% Student critical values for df=1..30. Larger df use the same
# incomplete-beta CDF as the paired test, inverted by bisection.
_T95 = (
    12.7062047364, 4.3026527297, 3.1824463053, 2.7764451052, 2.5705818356,
    2.4469118511, 2.3646242516, 2.3060041352, 2.2621571629, 2.2281388520,
    2.2009851601, 2.1788128297, 2.1603686565, 2.1447866879, 2.1314495456,
    2.1199052992, 2.1098155778, 2.1009220402, 2.0930240544, 2.0859634473,
    2.0796138447, 2.0738730679, 2.0686576104, 2.0638985616, 2.0595385528,
    2.0555294386, 2.0518305165, 2.0484071418, 2.0452296421, 2.0422724563,
)


def _beta_fraction(a: float, b: float, x: float) -> float:
    # Modified Lentz algorithm for the incomplete beta continued fraction.
    tiny = 1e-300

    def nonzero(value: float) -> float:
        return value if abs(value) >= tiny else math.copysign(tiny, value)

    c = 1.0
    d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0))
    product = d
    for m in range(1, 501):
        two_m = 2 * m
        even = m * (b - m) * x / ((a + two_m - 1) * (a + two_m))
        odd = -(a + m) * (a + b + m) * x / ((a + two_m) * (a + two_m + 1))
        for coefficient in (even, odd):
            d = 1.0 / nonzero(1.0 + coefficient * d)
            c = nonzero(1.0 + coefficient / c)
            change = d * c
            product *= change
        if abs(change - 1.0) <= 3e-14:
            return product
    raise ArithmeticError("Incomplete beta continued fraction did not converge")


def _two_sided_t_probability(t: float, df: int) -> float:
    if t == 0.0:
        return 1.0
    x = df / (df + t * t)
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    a, b = 0.5 * df, 0.5
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        p = factor * _beta_fraction(a, b, x) / a
    else:
        p = 1.0 - factor * _beta_fraction(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, p))


def _t95(df: int) -> float:
    if df <= len(_T95):
        return _T95[df - 1]
    lo, hi = 0.0, 3.0
    for _ in range(48):
        mid = (lo + hi) * 0.5
        if _two_sided_t_probability(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def summarize_seed_means(values: Sequence[float]) -> dict:
    n = len(values)
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    return {
        "seed_means": list(values), "mean": mean, "std": std,
        "ci95": _t95(n - 1) * std / math.sqrt(n) if n > 1 else None,
    }


def paired_seed_comparison(method: Sequence[float], full: Sequence[float]) -> dict:
    differences = [a - b for a, b in zip(method, full, strict=True)]
    stats = summarize_seed_means(differences)
    n = len(differences)
    mean, std = stats["mean"], stats["std"]
    if n == 1:
        pvalue = None
    elif std == 0.0:
        pvalue = 1.0 if mean == 0.0 else 0.0
    else:
        pvalue = _two_sided_t_probability(abs(mean) * math.sqrt(n) / std, n - 1)
    return {**stats, "p_value": pvalue}


METRICS = (
    "success", "irrev_fail", "probes", "lift_retries", "vlm_wakeups", "precond_cache_hits",
    "precond_recomputations", "precond_cache_hit_rate", "stale_conflict_detected", "elapsed_s",
)
PAIRED_METRICS = ("success", "irrev_fail", "probes")


def evaluate_benchmark(
    backend_for_episode: Callable[[EpisodeSpec], H2PhysicsBackend],
    *, seeds: Sequence[int], episodes_per_scenario: int, scenarios: Sequence[str] = SCENARIOS,
    methods: Sequence[str] = tuple(METHODS),
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or episodes_per_scenario < 1:
        raise ValueError("Use distinct nonnegative seeds and at least one episode per scenario")
    if (not scenarios or len(set(scenarios)) != len(scenarios) or set(scenarios) - set(SCENARIOS)
            or not methods or len(set(methods)) != len(methods) or set(methods) - METHODS.keys()):
        raise ValueError("Use distinct, supported scenarios and methods")

    records = []
    summary: dict = {}
    paired: dict = {}
    for scenario in scenarios:
        cells = {method: {metric: [] for metric in METRICS} for method in methods}
        for seed in seeds:
            by_method: dict[str, list[EpisodeResult]] = {method: [] for method in methods}
            for ep_idx in range(episodes_per_scenario):
                spec = make_episode_spec(scenario, seed, ep_idx)
                for method in methods:
                    record = run_episode(backend_for_episode(spec), spec, method)
                    by_method[method].append(record)
                    records.append({**asdict(record), "precond_cache_hit_rate": record.precond_cache_hit_rate})
            for method, episodes in by_method.items():
                for metric in METRICS:
                    cells[method][metric].append(statistics.fmean(getattr(e, metric) for e in episodes))
        summary[scenario] = {
            method: {metric: summarize_seed_means(values) for metric, values in metrics.items()}
            for method, metrics in cells.items()
        }
        if FULL_METHOD in cells:
            paired[scenario] = {
                method: {
                    metric: paired_seed_comparison(metrics[metric], cells[FULL_METHOD][metric])
                    for metric in PAIRED_METRICS
                }
                for method, metrics in cells.items() if method != FULL_METHOD
            }
    return {
        "schema_version": 1,
        "seeds": list(seeds),
        "episodes_per_scenario": episodes_per_scenario,
        "scenarios": list(scenarios),
        "methods": list(methods),
        "summary": summary,
        "paired_vs_physmem_full": paired,
        "episodes": records,
    }
