"""Identity-bound physical beliefs and typed causal updates."""

from __future__ import annotations

import itertools
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from pathlib import Path
from threading import RLock
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray


class PhysMemError(ValueError):
    """Invalid PhysMem input, snapshot, or transaction."""


def _number(value: Any, name: str, lower: float = -math.inf, upper: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PhysMemError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise PhysMemError(f"{name} must be finite") from exc
    if not math.isfinite(number) or not lower <= number <= upper:
        raise PhysMemError(f"{name} must be finite and in [{lower}, {upper}]")
    return number


def _integer(value: Any, name: str, lower: int, upper: float = math.inf) -> None:
    if type(value) is not int or not lower <= value <= upper:
        raise PhysMemError(f"{name} must be an integer in [{lower}, {upper}]")


def _string(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise PhysMemError(f"{name} must be a nonempty string")


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise PhysMemError(f"{name} must be a bool")
    return value


def _strings(values: Any, name: str) -> None:
    if not isinstance(values, list):
        raise PhysMemError(f"{name} must be a list")
    for value in values:
        _string(value, name)


@dataclass(frozen=True)
class Gaussian1D:
    mean: float
    std: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _number(self.mean, "mean"))
        object.__setattr__(self, "std", _number(self.std, "std", 0.0))
        if self.std == 0.0:
            raise PhysMemError("std must be positive")

    @property
    def variance(self) -> float:
        return self.std * self.std

    @property
    def precision(self) -> float:
        inverse_std = 1.0 / self.std
        return inverse_std * inverse_std

    def fuse(self, other: Gaussian1D) -> Gaussian1D:
        _gaussian(other, "other")
        sharp, broad = (self, other) if self.std <= other.std else (other, self)
        ratio = sharp.std / broad.std
        weight = ratio * ratio / (1.0 + ratio * ratio)
        return Gaussian1D(
            (1.0 - weight) * sharp.mean + weight * broad.mean,
            sharp.std / math.hypot(1.0, ratio),
        )

    def add_independent(self, other: Gaussian1D) -> Gaussian1D:
        _gaussian(other, "other")
        return Gaussian1D(self.mean + other.mean, math.hypot(self.std, other.std))

    def subtract_independent(self, other: Gaussian1D, min_mean: float | None = 0.0) -> Gaussian1D:
        _gaussian(other, "other")
        diff = self.mean - other.mean
        mean = diff if min_mean is None else max(_number(min_mean, "min_mean"), diff)
        return Gaussian1D(mean, math.hypot(self.std, other.std))

    def scale(self, factor: float, extra_std: float = 0.0) -> Gaussian1D:
        factor = _number(factor, "factor")
        return Gaussian1D(
            self.mean * factor,
            math.hypot(abs(factor) * self.std, _number(extra_std, "extra_std", 0.0)),
        )

    def prob_leq(self, limit: Gaussian1D) -> float:
        _gaussian(limit, "limit")
        distance = self._standardized_difference(limit)
        return 0.5 * (1.0 + math.erf(distance / math.sqrt(2.0)))

    def mahalanobis_distance(self, obs: Gaussian1D) -> float:
        _gaussian(obs, "obs")
        return abs(self._standardized_difference(obs))

    def log_marginal_likelihood(self, obs: Gaussian1D) -> float:
        distance = self.mahalanobis_distance(obs)
        scale = max(self.std, obs.std)
        log_std = math.log(scale) + math.log(math.hypot(self.std / scale, obs.std / scale))
        return -0.5 * (math.log(math.tau) + distance * distance) - log_std

    def _standardized_difference(self, other: Gaussian1D) -> float:
        std = math.hypot(self.std, other.std)
        difference = other.mean - self.mean
        if math.isfinite(std) and math.isfinite(difference):
            return difference / std
        scale = max(self.std, other.std)
        return (other.mean / scale - self.mean / scale) / math.hypot(
            self.std / scale, other.std / scale
        )


EXACT_MAX_K = 6
SINKHORN_MAX_K = 64

InferenceMode = Literal["auto", "exact", "sinkhorn"]
StaleOverridePolicy = Literal["in_place", "detach_on_ambiguous"]
ConflictAttribution = Literal["none", "confident_in_place", "ambiguous_in_place", "ambiguous_detached"]
DiagnosisKind = Literal[
    "CONSISTENT",
    "MISSED_SWAP_RECOVERED",
    "FALSE_VLM_EVENT_ROLLED_BACK",
    "WORLD_MUTATION_OVERRIDDEN",
    "UNRESOLVED_CONFLICT",
]


@dataclass(frozen=True)
class GaussianMixture1D:
    """Exact 1D Gaussian mixture preserving multimodal identity uncertainty."""

    components: tuple[tuple[float, Gaussian1D], ...]

    def __post_init__(self) -> None:
        if isinstance(self.components, (str, bytes)) or not isinstance(self.components, Sequence):
            raise PhysMemError("components must be a nonempty sequence of (weight, Gaussian1D) pairs")
        parsed: list[tuple[float, Gaussian1D]] = []
        for entry in self.components:
            if not isinstance(entry, Sequence) or len(entry) != 2:
                raise PhysMemError("Each mixture component must be a (weight, Gaussian1D) pair")
            weight = _number(entry[0], "component weight", 0.0, 1.0)
            if weight == 0.0:
                raise PhysMemError("Mixture component weights must be positive")
            gaussian = _gaussian(entry[1], "component gaussian")
            parsed.append((weight, gaussian))
        if not parsed:
            raise PhysMemError("GaussianMixture1D requires at least one component")
        if not math.isclose(math.fsum(weight for weight, _ in parsed), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise PhysMemError("Mixture component weights must sum to 1.0")
        object.__setattr__(self, "components", tuple(parsed))

    @classmethod
    def from_weighted(cls, values: Sequence[Gaussian1D], weights: Sequence[float]) -> GaussianMixture1D:
        if len(values) != len(weights) or not values:
            raise PhysMemError("values and weights must be nonempty and of equal length")
        active = [
            (_number(weight, "weight", 0.0, 1.0), _gaussian(value, "value"))
            for value, weight in zip(values, weights, strict=True)
            if _number(weight, "weight", 0.0, 1.0) > 0.0
        ]
        if not active:
            raise PhysMemError("At least one component must have positive weight")
        total = math.fsum(weight for weight, _ in active)
        if total <= 0.0 or not math.isfinite(total):
            raise PhysMemError("Mixture weights must have positive finite sum")
        return cls(tuple((weight / total, value) for weight, value in active))

    def moment_match(self) -> tuple[Gaussian1D, float, float]:
        weights = [weight for weight, _ in self.components]
        values = [value for _, value in self.components]
        return _mixture(values, weights)

    @property
    def total_gaussian(self) -> Gaussian1D:
        return self.moment_match()[0]

    @property
    def mean(self) -> float:
        return self.moment_match()[0].mean

    @property
    def std(self) -> float:
        return self.moment_match()[0].std

    @property
    def variance(self) -> float:
        return self.moment_match()[0].variance

    @property
    def within_std(self) -> float:
        return self.moment_match()[1]

    @property
    def aliasing_std(self) -> float:
        return self.moment_match()[2]

    def scale(self, factor: float, extra_std: float = 0.0) -> GaussianMixture1D:
        return GaussianMixture1D(tuple(
            (weight, value.scale(factor, extra_std))
            for weight, value in self.components
        ))

    def prob_leq(self, limit: Gaussian1D | GaussianMixture1D) -> float:
        if isinstance(limit, Gaussian1D):
            if len(self.components) == 1:
                return self.components[0][1].prob_leq(limit)
            total = math.fsum(weight * value.prob_leq(limit) for weight, value in self.components)
            return min(1.0, max(0.0, total))
        if isinstance(limit, GaussianMixture1D):
            if len(self.components) == 1 and len(limit.components) == 1:
                return self.components[0][1].prob_leq(limit.components[0][1])
            total = math.fsum(
                wa * wb * ga.prob_leq(gb)
                for wa, ga in self.components
                for wb, gb in limit.components
            )
            return min(1.0, max(0.0, total))
        raise PhysMemError("limit must be a Gaussian1D or GaussianMixture1D")

    def cdf(self, x: float) -> float:
        x = _number(x, "x")
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        total = math.fsum(
            weight * 0.5 * (1.0 + math.erf(((x - value.mean) / value.std) * inv_sqrt2))
            if math.isfinite((x - value.mean) / value.std)
            else weight * (1.0 if x >= value.mean else 0.0)
            for weight, value in self.components
        )
        return min(1.0, max(0.0, total))

    def quantile(self, q: float) -> float:
        q = _number(q, "q", 0.0, 1.0)
        if q == 0.0 or q == 1.0:
            raise PhysMemError("q must be strictly in (0, 1)")
        lo = min(value.mean - 8.0 * value.std for _, value in self.components)
        hi = max(value.mean + 8.0 * value.std for _, value in self.components)
        span = max(hi - lo, 1.0)
        while self.cdf(lo) > q:
            lo -= span
            span *= 2.0
        while self.cdf(hi) < q:
            hi += span
            span *= 2.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) < q:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def mode_separation_sigma(self, min_weight: float = 0.05) -> float:
        min_w = _number(min_weight, "min_weight", 0.0, 1.0)
        active = [value for weight, value in self.components if weight >= min_w]
        if len(active) < 2:
            return 0.0
        return max(
            left.mahalanobis_distance(right)
            for i, left in enumerate(active)
            for right in active[i + 1:]
        )

    def is_multimodal(self, min_weight: float = 0.05, separation_sigma: float = 2.0) -> bool:
        thresh = _number(separation_sigma, "separation_sigma", 0.0)
        return self.mode_separation_sigma(min_weight=min_weight) >= thresh


def _wilson_hilferty_z(chi2: float, dim: int) -> float:
    """Map chi-squared residual in D dims to a 1D equivalent upper-tail z-score."""
    if dim <= 1:
        return math.sqrt(max(0.0, chi2))
    if chi2 <= 0.0:
        return 0.0
    two_over_9d = 2.0 / (9.0 * dim)
    z = ((chi2 / dim) ** (1.0 / 3.0) - (1.0 - two_over_9d)) / math.sqrt(two_over_9d)
    return max(0.0, z)


@dataclass(frozen=True)
class GaussianDiag:
    """Diagonal multivariate Gaussian for unnamed neural latent contact physics."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        if isinstance(self.mean, (str, bytes)) or not isinstance(self.mean, Sequence):
            raise PhysMemError("GaussianDiag mean must be a nonempty sequence of numbers")
        if isinstance(self.std, (str, bytes)) or not isinstance(self.std, Sequence):
            raise PhysMemError("GaussianDiag std must be a nonempty sequence of positive numbers")
        if len(self.mean) == 0 or len(self.mean) != len(self.std):
            raise PhysMemError("GaussianDiag mean and std must be nonempty and of equal length")
        means = tuple(_number(v, "mean") for v in self.mean)
        stds = tuple(_number(v, "std", 0.0) for v in self.std)
        if any(s == 0.0 for s in stds):
            raise PhysMemError("GaussianDiag std entries must be positive")
        object.__setattr__(self, "mean", means)
        object.__setattr__(self, "std", stds)

    @property
    def dim(self) -> int:
        return len(self.mean)

    def _check_dim(self, other: GaussianDiag) -> None:
        if not isinstance(other, GaussianDiag):
            raise PhysMemError("Expected a GaussianDiag")
        if self.dim != other.dim:
            raise PhysMemError(f"GaussianDiag dimension mismatch: {self.dim} vs {other.dim}")

    def fuse(self, other: GaussianDiag) -> GaussianDiag:
        self._check_dim(other)
        fused = [
            Gaussian1D(m1, s1).fuse(Gaussian1D(m2, s2))
            for m1, s1, m2, s2 in zip(self.mean, self.std, other.mean, other.std, strict=True)
        ]
        return GaussianDiag(tuple(g.mean for g in fused), tuple(g.std for g in fused))

    def scale_std(self, factor: float, extra_std: float = 0.0) -> GaussianDiag:
        factor = _number(factor, "factor", 0.0)
        extra = _number(extra_std, "extra_std", 0.0)
        if factor == 0.0 and extra == 0.0:
            raise PhysMemError("scale_std must keep std positive")
        return GaussianDiag(self.mean, tuple(math.hypot(s * factor, extra) for s in self.std))

    def raw_mahalanobis_distance(self, obs: GaussianDiag) -> float:
        self._check_dim(obs)
        return math.hypot(*(
            Gaussian1D(m1, s1).mahalanobis_distance(Gaussian1D(m2, s2))
            for m1, s1, m2, s2 in zip(self.mean, self.std, obs.mean, obs.std, strict=True)
        ))

    def mahalanobis_distance(self, obs: GaussianDiag) -> float:
        """Dimension-calibrated equivalent 1D z-score so Gate 1 thresholds stay invariant to D."""
        raw = self.raw_mahalanobis_distance(obs)
        return _wilson_hilferty_z(raw * raw, self.dim)

    def log_marginal_likelihood(self, obs: GaussianDiag) -> float:
        self._check_dim(obs)
        return math.fsum(
            Gaussian1D(m1, s1).log_marginal_likelihood(Gaussian1D(m2, s2))
            for m1, s1, m2, s2 in zip(self.mean, self.std, obs.mean, obs.std, strict=True)
        )


@dataclass(frozen=True)
class ChannelDecayPolicy:
    """Cross-session evolution rule for an open-vocabulary physical channel."""

    mode: Literal["persist", "reset_to_prior", "inflate_std"] = "persist"
    reset_prior: Gaussian1D | None = None
    inflate_factor: float = 1.0
    inflate_extra_std: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("persist", "reset_to_prior", "inflate_std"):
            raise PhysMemError("Invalid ChannelDecayPolicy mode")
        if self.reset_prior is not None:
            _gaussian(self.reset_prior, "reset_prior")
        if self.mode == "reset_to_prior" and self.reset_prior is None:
            raise PhysMemError("reset_to_prior policy requires a reset_prior Gaussian1D")
        object.__setattr__(self, "inflate_factor", _number(self.inflate_factor, "inflate_factor", 0.0))
        object.__setattr__(self, "inflate_extra_std", _number(self.inflate_extra_std, "inflate_extra_std", 0.0))


@dataclass(frozen=True)
class ChannelCoupling:
    """Linear cross-channel physical coupling: target += gain * source."""

    source_channel: str
    target_channel: str
    gain: float
    source_scope: Literal["extrinsic", "intrinsic", "effective"] = "extrinsic"

    def __post_init__(self) -> None:
        _string(self.source_channel, "source_channel")
        _string(self.target_channel, "target_channel")
        if self.source_channel == self.target_channel:
            raise PhysMemError("ChannelCoupling cannot couple a channel to itself")
        object.__setattr__(self, "gain", _number(self.gain, "gain"))
        if self.source_scope not in ("extrinsic", "intrinsic", "effective"):
            raise PhysMemError("Invalid ChannelCoupling source_scope")


@dataclass(frozen=True)
class DomainProfile:
    """Pluggable robot/domain calibration profile decoupling scaling from the core store."""

    name: str
    primary_channel: str = "mass"
    tier_thresholds: tuple[float, float] = (0.35, 0.78)
    tier_labels: tuple[str, str, str] = ("LIGHT", "MEDIUM", "HEAVY")
    uncertainty_tiers: tuple[float, float] = (0.10, 0.22)
    probe_sigma_thresh: float = 0.18
    channel_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    hazard_tags: tuple[str, ...] = ("tilt", "fragile")
    prereq_tags: tuple[str, ...] = ("latch",)
    safe_probe_effort: float = 0.22
    safe_probe_force_n: float = 6.5

    def __post_init__(self) -> None:
        _string(self.name, "profile.name")
        _string(self.primary_channel, "profile.primary_channel")
        if len(self.tier_thresholds) != 2 or self.tier_thresholds[0] >= self.tier_thresholds[1]:
            raise PhysMemError("tier_thresholds must be two ascending floats")
        if len(self.tier_labels) != 3 or any(not isinstance(s, str) or not s for s in self.tier_labels):
            raise PhysMemError("tier_labels must be three nonempty strings")
        if len(self.uncertainty_tiers) != 2 or self.uncertainty_tiers[0] >= self.uncertainty_tiers[1]:
            raise PhysMemError("uncertainty_tiers must be two ascending floats")
        _number(self.probe_sigma_thresh, "probe_sigma_thresh", 0.0)
        _number(self.safe_probe_effort, "safe_probe_effort", 0.0, 1.0)
        _number(self.safe_probe_force_n, "safe_probe_force_n", 0.0)

    def tier_for(self, mean: float) -> str:
        if mean < self.tier_thresholds[0]:
            return self.tier_labels[0]
        return self.tier_labels[1] if mean < self.tier_thresholds[1] else self.tier_labels[2]

    def uncertainty_tier_for(self, std: float) -> str:
        if std < self.uncertainty_tiers[0]:
            return "LOW"
        return "MEDIUM" if std < self.uncertainty_tiers[1] else "HIGH"


def _gaussian(value: Any, name: str) -> Gaussian1D:
    if not isinstance(value, Gaussian1D):
        raise PhysMemError(f"{name} must be a Gaussian1D")
    return value


def _mass_tier(mean: float) -> str:
    if mean < 0.35:
        return "LIGHT"
    return "MEDIUM" if mean < 0.78 else "HEAVY"


@dataclass
class IntrinsicCore:
    shell_mass: Gaussian1D
    friction: Gaussian1D
    load_limit_n: Gaussian1D
    joint_damping: Gaussian1D | None = None

    def __post_init__(self) -> None:
        _gaussian(self.shell_mass, "shell_mass")
        _gaussian(self.friction, "friction")
        _gaussian(self.load_limit_n, "load_limit_n")
        if self.joint_damping is not None:
            _gaussian(self.joint_damping, "joint_damping")


@dataclass
class ExtrinsicState:
    content_mass: Gaussian1D = Gaussian1D(0.0, 0.01)
    com_offset_z: Gaussian1D = Gaussian1D(0.0, 0.05)
    spill_hazard: float = 0.0
    contains: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _gaussian(self.content_mass, "content_mass")
        _gaussian(self.com_offset_z, "com_offset_z")
        self.spill_hazard = _number(self.spill_hazard, "spill_hazard", 0.0, 1.0)
        _strings(self.contains, "contains")
        if len(set(self.contains)) != len(self.contains):
            raise PhysMemError("contains must have unique entity IDs")


@dataclass
class DeltaEventRecord:
    tag: str
    action_fix: str
    state: Literal["active", "resolved"] = "active"
    persistent: bool = False
    mounted_at_seq: int = 0
    evidence_level: int = 3

    def __post_init__(self) -> None:
        _string(self.tag, "tag")
        _string(self.action_fix, "action_fix")
        if self.state not in ("active", "resolved"):
            raise PhysMemError("Invalid delta event state")
        _boolean(self.persistent, "persistent")
        _integer(self.mounted_at_seq, "mounted_at_seq", 0)
        _integer(self.evidence_level, "evidence_level", 1, 4)


@dataclass
class PhysicalEntity:
    entity_id: str
    name: str
    alias_group: str
    persistence: Literal["fixture", "container", "rigid_payload"]
    intrinsic: IntrinsicCore
    extrinsic: ExtrinsicState = field(default_factory=ExtrinsicState)
    delta_events: dict[str, DeltaEventRecord] = field(default_factory=dict)
    evidence_level: int = 1
    admitted_to_persistent: bool = False
    rail_load_coupling: float = 4.0
    version: int = 1
    history_log: list[str] = field(default_factory=list)
    intrinsic_channels: dict[str, Gaussian1D] = field(default_factory=dict)
    extrinsic_channels: dict[str, Gaussian1D] = field(default_factory=dict)
    channel_decays: dict[str, ChannelDecayPolicy] = field(default_factory=dict)
    channel_couplings: list[ChannelCoupling] = field(default_factory=list)
    latent_signature: GaussianDiag | None = None
    latent_decay: Literal["persist", "reset", "inflate"] = "persist"
    latent_reset_prior: GaussianDiag | None = None
    latent_inflate_factor: float = 2.5

    @classmethod
    def open_domain(
        cls,
        entity_id: str,
        *,
        name: str | None = None,
        alias_group: str = "",
        persistence: Literal["fixture", "container", "rigid_payload"] = "rigid_payload",
        intrinsic_channels: Mapping[str, Gaussian1D] | None = None,
        extrinsic_channels: Mapping[str, Gaussian1D] | None = None,
        channel_decays: Mapping[str, ChannelDecayPolicy] | None = None,
        channel_couplings: Sequence[ChannelCoupling] = (),
        latent_signature: GaussianDiag | None = None,
        latent_decay: Literal["persist", "reset", "inflate"] = "persist",
        latent_reset_prior: GaussianDiag | None = None,
        latent_inflate_factor: float = 2.5,
        shell_mass: Gaussian1D = Gaussian1D(0.5, 0.05),
        friction: Gaussian1D = Gaussian1D(0.45, 0.08),
        load_limit_n: Gaussian1D = Gaussian1D(50.0, 2.0),
        joint_damping: Gaussian1D | None = None,
        evidence_level: int = 1,
        admitted_to_persistent: bool = False,
    ) -> PhysicalEntity:
        """Create a domain-agnostic entity using arbitrary open channels and/or neural latents."""
        return cls(
            entity_id=entity_id,
            name=entity_id if name is None else name,
            alias_group=alias_group,
            persistence=persistence,
            intrinsic=IntrinsicCore(shell_mass, friction, load_limit_n, joint_damping),
            extrinsic=ExtrinsicState(),
            evidence_level=evidence_level,
            admitted_to_persistent=admitted_to_persistent,
            rail_load_coupling=0.0,
            intrinsic_channels=dict(intrinsic_channels or {}),
            extrinsic_channels=dict(extrinsic_channels or {}),
            channel_decays=dict(channel_decays or {}),
            channel_couplings=list(channel_couplings),
            latent_signature=latent_signature,
            latent_decay=latent_decay,
            latent_reset_prior=latent_reset_prior,
            latent_inflate_factor=latent_inflate_factor,
        )

    def __post_init__(self) -> None:
        _string(self.entity_id, "entity_id")
        _string(self.name, "name")
        if not isinstance(self.alias_group, str):
            raise PhysMemError("alias_group must be a string")
        if self.persistence not in ("fixture", "container", "rigid_payload"):
            raise PhysMemError("Invalid entity persistence")
        if not isinstance(self.intrinsic, IntrinsicCore) or not isinstance(self.extrinsic, ExtrinsicState):
            raise PhysMemError("Invalid entity intrinsic or extrinsic state")
        self.intrinsic.__post_init__()
        self.extrinsic.__post_init__()
        if not isinstance(self.delta_events, dict):
            raise PhysMemError("delta_events must be a dict")
        for tag, event in self.delta_events.items():
            if not isinstance(event, DeltaEventRecord) or tag != event.tag:
                raise PhysMemError("delta event key must match the event tag")
            event.__post_init__()
        _integer(self.evidence_level, "evidence_level", 1, 4)
        _boolean(self.admitted_to_persistent, "admitted_to_persistent")
        self.rail_load_coupling = _number(self.rail_load_coupling, "rail_load_coupling", 0.0)
        _integer(self.version, "version", 1)
        _strings(self.history_log, "history_log")
        if not isinstance(self.intrinsic_channels, dict) or not isinstance(self.extrinsic_channels, dict):
            raise PhysMemError("intrinsic_channels and extrinsic_channels must be dicts")
        for ch, val in self.intrinsic_channels.items():
            _string(ch, "intrinsic_channel name")
            _gaussian(val, f"intrinsic_channels[{ch!r}]")
        for ch, val in self.extrinsic_channels.items():
            _string(ch, "extrinsic_channel name")
            _gaussian(val, f"extrinsic_channels[{ch!r}]")
        if not isinstance(self.channel_decays, dict):
            raise PhysMemError("channel_decays must be a dict")
        for ch, policy in self.channel_decays.items():
            _string(ch, "channel_decays key")
            if not isinstance(policy, ChannelDecayPolicy):
                raise PhysMemError("channel_decays values must be ChannelDecayPolicy")
            policy.__post_init__()
        if not isinstance(self.channel_couplings, list):
            raise PhysMemError("channel_couplings must be a list")
        for coupling in self.channel_couplings:
            if not isinstance(coupling, ChannelCoupling):
                raise PhysMemError("channel_couplings entries must be ChannelCoupling")
            coupling.__post_init__()
        if self.latent_signature is not None and not isinstance(self.latent_signature, GaussianDiag):
            raise PhysMemError("latent_signature must be a GaussianDiag")
        if self.latent_decay not in ("persist", "reset", "inflate"):
            raise PhysMemError("Invalid latent_decay mode")
        if self.latent_reset_prior is not None and not isinstance(self.latent_reset_prior, GaussianDiag):
            raise PhysMemError("latent_reset_prior must be a GaussianDiag")
        self.latent_inflate_factor = _number(self.latent_inflate_factor, "latent_inflate_factor", 1.0)

    def _base_channel(self, name: str) -> Gaussian1D | None:
        in_i = name in self.intrinsic_channels
        in_e = name in self.extrinsic_channels
        if in_i and in_e:
            return self.intrinsic_channels[name].add_independent(self.extrinsic_channels[name])
        if in_i:
            return self.intrinsic_channels[name]
        if in_e:
            return self.extrinsic_channels[name]
        if name == "mass":
            return self.effective_mass
        if name == "shell_mass":
            return self.intrinsic.shell_mass
        if name == "content_mass":
            return self.extrinsic.content_mass
        if name == "friction":
            return self.intrinsic.friction
        if name == "load_limit_n":
            return self.intrinsic.load_limit_n
        if name in ("joint_damping", "damping"):
            return self.effective_damping
        if name == "com_offset_z":
            return self.extrinsic.com_offset_z
        return None

    def _coupling_offset(self, target_channel: str) -> Gaussian1D | None:
        total: Gaussian1D | None = None
        for coupling in self.channel_couplings:
            if coupling.target_channel != target_channel or coupling.gain == 0.0:
                continue
            src: Gaussian1D | None = None
            if coupling.source_scope == "extrinsic":
                src = self.extrinsic_channels.get(coupling.source_channel)
                if src is None and coupling.source_channel == "mass":
                    src = self.extrinsic.content_mass
            elif coupling.source_scope == "intrinsic":
                src = self.intrinsic_channels.get(coupling.source_channel)
                if src is None and coupling.source_channel == "mass":
                    src = self.intrinsic.shell_mass
            else:
                src = self._base_channel(coupling.source_channel)
            if src is None:
                continue
            delta = src.scale(coupling.gain)
            total = delta if total is None else total.add_independent(delta)
        return total

    def effective_channel(self, name: str) -> Gaussian1D | None:
        """Read any open-vocabulary or built-in physical channel with cross-channel couplings."""
        base = self._base_channel(name)
        if base is None:
            return None
        offset = self._coupling_offset(name)
        return base if offset is None else base.add_independent(offset)

    def open_channel_names(self) -> tuple[str, ...]:
        names = dict.fromkeys((*self.intrinsic_channels, *self.extrinsic_channels))
        return tuple(names)

    @property
    def effective_mass(self) -> Gaussian1D:
        if "mass" in self.intrinsic_channels or "mass" in self.extrinsic_channels:
            val = self.effective_channel("mass")
            assert val is not None
            return val
        return self.intrinsic.shell_mass.add_independent(self.extrinsic.content_mass)

    @property
    def effective_damping(self) -> Gaussian1D | None:
        if "joint_damping" in self.intrinsic_channels or "joint_damping" in self.extrinsic_channels:
            return self.effective_channel("joint_damping")
        damping = self.intrinsic.joint_damping
        if damping is None or self.rail_load_coupling == 0.0:
            return damping
        return damping.add_independent(self.extrinsic.content_mass.scale(self.rail_load_coupling))

    @property
    def mass_tier(self) -> str:
        return _mass_tier(self.effective_mass.mean)

    @property
    def active_delta_events(self) -> list[DeltaEventRecord]:
        return [event for event in self.delta_events.values() if event.state == "active"]


@dataclass
class MarginalPhysicalBelief:
    track_id: str
    alias_group: str
    mass: Gaussian1D
    mass_std_within: float
    mass_std_aliasing: float
    friction: Gaussian1D
    load_limit_n: Gaussian1D
    com_offset_z: Gaussian1D
    damping: Gaussian1D | None
    spill_hazard: float
    top_entity_id: str
    top_entity_prob: float
    entity_probs: dict[str, float]
    is_ambiguous: bool
    active_delta_events: list[str]
    mass_mixture: GaussianMixture1D | None = None
    load_limit_mixture: GaussianMixture1D | None = None
    damping_mixture: GaussianMixture1D | None = None
    is_multimodal: bool = False
    channels: dict[str, Gaussian1D] = field(default_factory=dict)
    channel_mixtures: dict[str, GaussianMixture1D] = field(default_factory=dict)
    channel_aliasing_std: dict[str, float] = field(default_factory=dict)
    latent_mean: tuple[float, ...] | None = None
    latent_std_total: tuple[float, ...] | None = None
    latent_std_aliasing: tuple[float, ...] | None = None

    def channel_belief(self, name: str) -> Gaussian1D | None:
        if name in self.channels:
            return self.channels[name]
        if name == "mass":
            return self.mass
        if name == "friction":
            return self.friction
        if name == "load_limit_n":
            return self.load_limit_n
        if name in ("joint_damping", "damping"):
            return self.damping
        if name == "com_offset_z":
            return self.com_offset_z
        return None

    def channel_mixture(self, name: str) -> GaussianMixture1D | None:
        if name in self.channel_mixtures:
            return self.channel_mixtures[name]
        if name == "mass":
            return self.mass_mixture
        if name == "load_limit_n":
            return self.load_limit_mixture
        if name in ("joint_damping", "damping"):
            return self.damping_mixture
        val = self.channel_belief(name)
        return GaussianMixture1D(((1.0, val),)) if val is not None else None


def _mixture(values: Sequence[Gaussian1D], weights: Sequence[float]) -> tuple[Gaussian1D, float, float]:
    # Preserve identical means exactly, even when the weights are rounded.
    mean = values[0].mean
    if any(value.mean != mean for value in values[1:]):
        mean = math.fsum(weight * value.mean for weight, value in zip(weights, values, strict=True))
    roots = [math.sqrt(weight) for weight in weights]
    within = math.hypot(*(root * value.std for root, value in zip(roots, values, strict=True)))
    aliasing = math.hypot(*(root * (value.mean - mean) for root, value in zip(roots, values, strict=True)))
    return Gaussian1D(mean, math.hypot(within, aliasing)), within, aliasing


def _marginal(
    track_id: str,
    alias_group: str,
    entities: Sequence[PhysicalEntity],
    weights: Sequence[float],
) -> MarginalPhysicalBelief:
    candidates = [(entity, weight) for entity, weight in zip(entities, weights, strict=True) if weight > 0.0]
    supported, probs = zip(*candidates)
    top, top_prob = max(candidates, key=lambda candidate: candidate[1])
    mass_values = [entity.effective_mass for entity in supported]
    load_values = [entity.intrinsic.load_limit_n for entity in supported]
    mass_mix = GaussianMixture1D.from_weighted(mass_values, probs)
    load_mix = GaussianMixture1D.from_weighted(load_values, probs)
    mass, within, aliasing = _mixture(mass_values, probs)
    damping = [entity.effective_damping for entity in supported]
    # Damping applies only if every possible identity has a damping channel.
    present_damping = [value for value in damping if value is not None]
    has_damping = len(present_damping) == len(probs)
    damping_mix = GaussianMixture1D.from_weighted(present_damping, probs) if has_damping else None

    # Open-vocabulary channels shared by all supported candidate entities.
    shared_channel_names: list[str] = []
    if supported:
        common = set(supported[0].open_channel_names())
        for ent in supported[1:]:
            common &= set(ent.open_channel_names())
        shared_channel_names = [ch for ch in supported[0].open_channel_names() if ch in common]
    open_channels: dict[str, Gaussian1D] = {}
    open_mixtures: dict[str, GaussianMixture1D] = {}
    open_aliasing: dict[str, float] = {}
    any_open_multimodal = False
    for ch in shared_channel_names:
        ch_vals = [ent.effective_channel(ch) for ent in supported]
        if any(v is None for v in ch_vals):
            continue
        typed_vals = [v for v in ch_vals if v is not None]
        ch_mix = GaussianMixture1D.from_weighted(typed_vals, probs)
        ch_tot, _, ch_alias = _mixture(typed_vals, probs)
        open_channels[ch] = ch_tot
        open_mixtures[ch] = ch_mix
        open_aliasing[ch] = ch_alias
        if ch_mix.is_multimodal():
            any_open_multimodal = True

    # Neural latent contact signature mixture (when all supported entities share same-dim latent).
    latent_mean: tuple[float, ...] | None = None
    latent_std_total: tuple[float, ...] | None = None
    latent_std_aliasing: tuple[float, ...] | None = None
    latent_multimodal = False
    latents = [ent.latent_signature for ent in supported]
    if all(lat is not None for lat in latents):
        typed_latents = [lat for lat in latents if lat is not None]
        dim = typed_latents[0].dim
        if all(lat.dim == dim for lat in typed_latents):
            means_d, totals_d, alias_d = [], [], []
            for d_idx in range(dim):
                g_tot, _, g_alias = _mixture(
                    [Gaussian1D(lat.mean[d_idx], lat.std[d_idx]) for lat in typed_latents],
                    probs,
                )
                means_d.append(g_tot.mean)
                totals_d.append(g_tot.std)
                alias_d.append(g_alias)
            latent_mean = tuple(means_d)
            latent_std_total = tuple(totals_d)
            latent_std_aliasing = tuple(alias_d)
            active_latents = [lat for lat, w in zip(typed_latents, probs, strict=True) if w >= 0.05]
            if len(active_latents) >= 2:
                latent_multimodal = any(
                    left.mahalanobis_distance(right) >= 2.0
                    for i, left in enumerate(active_latents)
                    for right in active_latents[i + 1:]
                )

    is_multimodal = mass_mix.is_multimodal() or any_open_multimodal or latent_multimodal
    is_ambiguous = top_prob < 0.85 and (aliasing > 0.05 or any_open_multimodal or latent_multimodal)
    return MarginalPhysicalBelief(
        track_id=track_id,
        alias_group=alias_group,
        mass=mass,
        mass_std_within=within,
        mass_std_aliasing=aliasing,
        friction=_mixture([entity.intrinsic.friction for entity in supported], probs)[0],
        load_limit_n=_mixture(load_values, probs)[0],
        com_offset_z=_mixture([entity.extrinsic.com_offset_z for entity in supported], probs)[0],
        damping=_mixture(present_damping, probs)[0] if has_damping else None,
        spill_hazard=min(1.0, math.fsum(entity.extrinsic.spill_hazard * w for entity, w in candidates)),
        top_entity_id=top.entity_id,
        top_entity_prob=top_prob,
        entity_probs={entity.entity_id: w for entity, w in zip(entities, weights, strict=True)},
        is_ambiguous=is_ambiguous,
        active_delta_events=list(dict.fromkeys(event.tag for entity in supported for event in entity.active_delta_events)),
        mass_mixture=mass_mix,
        load_limit_mixture=load_mix,
        damping_mixture=damping_mix,
        is_multimodal=is_multimodal,
        channels=open_channels,
        channel_mixtures=open_mixtures,
        channel_aliasing_std=open_aliasing,
        latent_mean=latent_mean,
        latent_std_total=latent_std_total,
        latent_std_aliasing=latent_std_aliasing,
    )


def _logsumexp_1d(values: NDArray[np.float64]) -> float:
    maximum = float(np.max(values))
    if not math.isfinite(maximum):
        return -math.inf
    return maximum + math.log(float(np.sum(np.exp(values - maximum))))


def _peel_forced_singletons(log_matrix: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
    """Arc-consistency peeling on square bipartite support for exact Sinkhorn convergence."""
    work = log_matrix.copy()
    k = work.shape[0]
    changed = True
    while changed:
        changed = False
        finite = np.isfinite(work)
        row_counts = finite.sum(axis=1)
        col_counts = finite.sum(axis=0)
        if np.any(row_counts == 0) or np.any(col_counts == 0):
            return work, False
        for r in range(k):
            if row_counts[r] == 1:
                c = int(np.flatnonzero(finite[r])[0])
                others = finite[:, c].copy()
                others[r] = False
                if np.any(others):
                    work[others, c] = -math.inf
                    changed = True
        if changed:
            continue
        for c in range(k):
            if col_counts[c] == 1:
                r = int(np.flatnonzero(finite[:, c])[0])
                others = finite[r, :].copy()
                others[c] = False
                if np.any(others):
                    work[r, others] = -math.inf
                    changed = True
    finite = np.isfinite(work)
    if np.any(finite.sum(axis=1) == 0) or np.any(finite.sum(axis=0) == 0):
        return work, False
    return work, True


def _sinkhorn_scale(
    log_affinity: NDArray[np.float64],
    row_targets: NDArray[np.float64],
    col_targets: NDArray[np.float64],
    *,
    max_iters: int = 400,
    tol: float = 1e-11,
) -> tuple[NDArray[np.float64], bool]:
    """Log-domain Sinkhorn-Knopp scaling with exact zero-support preservation."""
    active_rows = row_targets > 1e-15
    active_cols = col_targets > 1e-15
    n_rows, n_cols = log_affinity.shape
    out = np.zeros((n_rows, n_cols), dtype=np.float64)
    if not np.any(active_rows) or not np.any(active_cols):
        return out, True

    sub = log_affinity[np.ix_(active_rows, active_cols)].copy()
    r_tgt = row_targets[active_rows]
    c_tgt = col_targets[active_cols]
    r_tgt = r_tgt * (math.fsum(c_tgt) / math.fsum(r_tgt))

    if sub.shape[0] == sub.shape[1] and np.allclose(r_tgt, c_tgt[0], rtol=0.0, atol=1e-12) and np.allclose(c_tgt, c_tgt[0], rtol=0.0, atol=1e-12):
        sub, feasible = _peel_forced_singletons(sub)
        if not feasible:
            return out, False

    finite = np.isfinite(sub)
    if np.any(finite.sum(axis=1) == 0) or np.any(finite.sum(axis=0) == 0):
        return out, False

    log_r = np.log(r_tgt)
    log_c = np.log(c_tgt)
    log_m = sub
    converged = False
    for _ in range(max_iters):
        for i in range(log_m.shape[0]):
            lse = _logsumexp_1d(log_m[i])
            if not math.isfinite(lse):
                return out, False
            log_m[i] += log_r[i] - lse
        for j in range(log_m.shape[1]):
            lse = _logsumexp_1d(log_m[:, j])
            if not math.isfinite(lse):
                return out, False
            log_m[:, j] += log_c[j] - lse
        mat = np.where(np.isfinite(log_m), np.exp(np.clip(log_m, -745.0, 0.0)), 0.0)
        row_err = float(np.max(np.abs(mat.sum(axis=1) - r_tgt)))
        col_err = float(np.max(np.abs(mat.sum(axis=0) - c_tgt)))
        if max(row_err, col_err) <= tol:
            converged = True
            break
    mat = np.where(np.isfinite(log_m), np.exp(np.clip(log_m, -745.0, 0.0)), 0.0)
    row_err = float(np.max(np.abs(mat.sum(axis=1) - r_tgt)))
    col_err = float(np.max(np.abs(mat.sum(axis=0) - c_tgt)))
    if not converged and max(row_err, col_err) > 1e-6:
        return out, False
    out[np.ix_(active_rows, active_cols)] = np.minimum(mat, 1.0)
    return out, True


def _validate_doubly_stochastic(matrix: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    if (
        matrix.shape != (k, k)
        or not np.isfinite(matrix).all()
        or np.any((matrix < -1e-12) | (matrix > 1.0 + 1e-12))
    ):
        raise PhysMemError("Association matrix must be a finite KxK matrix with entries in [0, 1]")
    clipped = np.clip(matrix, 0.0, 1.0)
    if (
        not np.allclose(clipped.sum(axis=1), np.ones(k), rtol=0.0, atol=1e-9)
        or not np.allclose(clipped.sum(axis=0), np.ones(k), rtol=0.0, atol=1e-9)
    ):
        raise PhysMemError("Association matrix rows and columns must each sum to 1.0")
    return clipped


class AliasingGroupBelief:
    """Joint distribution over bijections (exact K! for K<=6, Sinkhorn for K<=64)."""

    def __init__(
        self,
        alias_group: str,
        track_ids: Sequence[str],
        entity_ids: Sequence[str],
        perm_probs: Sequence[float] | NDArray[np.float64] | None = None,
        *,
        inference_mode: InferenceMode = "auto",
        assoc_matrix: Sequence[Sequence[float]] | NDArray[np.float64] | None = None,
    ) -> None:
        _string(alias_group, "alias_group")
        if inference_mode not in ("auto", "exact", "sinkhorn"):
            raise PhysMemError("inference_mode must be 'auto', 'exact', or 'sinkhorn'")
        if isinstance(track_ids, str) or isinstance(entity_ids, str):
            raise PhysMemError("Track and entity IDs must be sequences of IDs")
        self.alias_group = alias_group
        try:
            self.track_ids = list(track_ids)
            self.entity_ids = list(entity_ids)
        except TypeError as exc:
            raise PhysMemError("Track and entity IDs must be sequences of IDs") from exc
        _strings(self.track_ids, "track_ids")
        _strings(self.entity_ids, "entity_ids")
        k = len(self.track_ids)
        if k < 1 or len(self.entity_ids) != k:
            raise PhysMemError("An aliasing group needs at least 1 track and the same number of entities")
        if len(set(self.track_ids)) != k or len(set(self.entity_ids)) != k:
            raise PhysMemError("Track and entity IDs must each be unique")

        if perm_probs is not None and assoc_matrix is not None:
            raise PhysMemError("Specify either perm_probs or assoc_matrix, not both")

        if inference_mode == "auto":
            if assoc_matrix is not None:
                resolved_mode: Literal["exact", "sinkhorn"] = "sinkhorn"
            elif k <= EXACT_MAX_K:
                resolved_mode = "exact"
            else:
                resolved_mode = "sinkhorn"
        else:
            resolved_mode = inference_mode

        self.inference_mode: Literal["exact", "sinkhorn"] = resolved_mode
        if resolved_mode == "exact":
            if k > EXACT_MAX_K:
                raise PhysMemError(f"Exact permutation inference requires 1 to {EXACT_MAX_K} tracks")
            if assoc_matrix is not None:
                raise PhysMemError("Exact mode does not accept assoc_matrix")
            self.permutations = tuple(itertools.permutations(range(k)))
            self._indices = np.asarray(self.permutations, dtype=np.intp)
            self._assoc: NDArray[np.float64] | None = None
            if perm_probs is None:
                self.perm_probs = np.zeros(len(self.permutations), dtype=np.float64)
                self.perm_probs[0] = 1.0
            else:
                try:
                    probs = np.array(perm_probs, dtype=np.float64, copy=True)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise PhysMemError("Invalid permutation weights") from exc
                if (
                    probs.shape != (len(self.permutations),)
                    or not np.isfinite(probs).all()
                    or np.any((probs < 0.0) | (probs > 1.0))
                    or not math.isclose(math.fsum(probs), 1.0, rel_tol=0.0, abs_tol=1e-12)
                ):
                    raise PhysMemError("Permutation weights must form a probability distribution")
                self.perm_probs = probs
        else:
            if k > SINKHORN_MAX_K:
                raise PhysMemError(f"Sinkhorn aliasing groups support at most {SINKHORN_MAX_K} tracks")
            if perm_probs is not None:
                raise PhysMemError("Sinkhorn mode does not accept perm_probs; pass assoc_matrix instead")
            self.permutations = ()
            self._indices = np.empty((0, k), dtype=np.intp)
            self.perm_probs = np.empty(0, dtype=np.float64)
            if assoc_matrix is None:
                self._assoc = np.eye(k, dtype=np.float64)
            else:
                try:
                    mat = np.array(assoc_matrix, dtype=np.float64, copy=True)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise PhysMemError("Invalid association matrix") from exc
                self._assoc = _validate_doubly_stochastic(mat, k)

    def association_matrix(self) -> NDArray[np.float64]:
        if self.inference_mode == "sinkhorn":
            assert self._assoc is not None
            return self._assoc.copy()
        k = len(self.track_ids)
        matrix = np.stack([
            np.bincount(column, weights=self.perm_probs, minlength=k)
            for column in self._indices.T
        ])
        return np.minimum(matrix, 1.0)

    def apply_swap_or_occlusion(
        self, track_confidence: float, track_permutation: dict[str, str] | None = None,
    ) -> None:
        rho = _number(track_confidence, "track_confidence", 0.0, 1.0)
        old_indices: list[int] | None = None
        if track_permutation is not None:
            ids = set(self.track_ids)
            if (
                not isinstance(track_permutation, dict)
                or set(track_permutation) != ids
                or any(not isinstance(value, str) for value in track_permutation.values())
                or set(track_permutation.values()) != ids
            ):
                raise PhysMemError("track_permutation must be a bijection of the group's tracks")
            old_at_new = {new: old for old, new in track_permutation.items()}
            old_indices = [self.track_ids.index(old_at_new[track]) for track in self.track_ids]

        if self.inference_mode == "sinkhorn":
            assert self._assoc is not None
            k = len(self.track_ids)
            matrix = self._assoc[old_indices, :].copy() if old_indices is not None else self._assoc.copy()
            if rho < 1.0:
                matrix = rho * matrix + (1.0 - rho) / k
            log_mat = np.where(matrix > 0.0, np.log(np.maximum(matrix, 1e-300)), -math.inf)
            ones = np.ones(k, dtype=np.float64)
            projected, ok = _sinkhorn_scale(log_mat, ones, ones)
            self._assoc = projected if ok else _validate_doubly_stochastic(matrix, k)
            return

        probs = self.perm_probs
        if old_indices is not None:
            indices = {perm: i for i, perm in enumerate(self.permutations)}
            transported = np.empty_like(probs)
            for perm, prob in zip(self.permutations, probs, strict=True):
                transported[indices[tuple(perm[i] for i in old_indices)]] = prob
            probs = transported
        if rho < 1.0:
            probs = rho * probs + (1.0 - rho) / len(self.permutations)
            probs /= math.fsum(probs)
        self.perm_probs = probs

    def marginal_belief(
        self, track_id: str, entities: Mapping[str, PhysicalEntity],
    ) -> MarginalPhysicalBelief:
        try:
            row = self.track_ids.index(track_id)
            members = [entities[entity_id] for entity_id in self.entity_ids]
        except (ValueError, KeyError) as exc:
            raise PhysMemError(f"Unknown track or group member for {track_id!r}") from exc
        return _marginal(track_id, self.alias_group, members, self.association_matrix()[row].tolist())


@dataclass
class ContactObservation:
    """Measured channels (built-in, open-vocabulary, or neural latent) and optional hook input."""

    measured_mass: Gaussian1D | None = None
    measured_damping: Gaussian1D | None = None
    measured_friction: Gaussian1D | None = None
    raw_payload: dict[str, Any] | None = None
    measured_channels: dict[str, Gaussian1D] | None = None
    measured_latent: GaussianDiag | None = None

    def __post_init__(self) -> None:
        for name in ("measured_mass", "measured_damping", "measured_friction"):
            value = getattr(self, name)
            if value is not None:
                _gaussian(value, name)
        if self.raw_payload is not None and not isinstance(self.raw_payload, dict):
            raise PhysMemError("raw_payload must be a dict")
        if self.measured_channels is not None:
            if not isinstance(self.measured_channels, dict):
                raise PhysMemError("measured_channels must be a dict")
            for ch, val in self.measured_channels.items():
                _string(ch, "measured_channels key")
                _gaussian(val, f"measured_channels[{ch!r}]")
        if self.measured_latent is not None and not isinstance(self.measured_latent, GaussianDiag):
            raise PhysMemError("measured_latent must be a GaussianDiag")

    def has_measurements(self) -> bool:
        return (
            self.measured_mass is not None
            or self.measured_damping is not None
            or self.measured_friction is not None
            or bool(self.measured_channels)
            or self.measured_latent is not None
        )


@dataclass
class RelocalizationResult:
    status: Literal["ACCEPTED", "AMBIGUOUS", "STALE_MEMORY_CONFLICT", "DIRECT_UPDATED"]
    track_id: str
    matched_entity_id: str | None
    top_prob: float
    log_margin: float
    candidate_mahalanobis: dict[str, float]
    vetoed_entity_ids: list[str]
    resolved_other_tracks: dict[str, str]
    stale_override_triggered: bool
    conflict_attribution: ConflictAttribution = "none"
    detached_entity_id: str | None = None


@dataclass
class ReconciliationResult:
    diagnosis: DiagnosisKind
    relocalization: RelocalizationResult
    rolled_back_seq: int | None = None
    dropped_mutation_op: str | None = None
    injected_swap_group: str | None = None
    replayed_seqs: list[int] = field(default_factory=list)
    candidate_distances: dict[str, float] = field(default_factory=dict)


Likelihood = Callable[[PhysicalEntity, ContactObservation], tuple[float, float]]


def _gaussian_likelihood(entity: PhysicalEntity, obs: ContactObservation) -> tuple[float, float]:
    channels: list[tuple[Gaussian1D | None, Gaussian1D | None]] = [
        (entity.effective_mass, obs.measured_mass),
        (entity.effective_damping, obs.measured_damping),
        (entity.intrinsic.friction, obs.measured_friction),
    ]
    if obs.measured_channels:
        for ch, measured in obs.measured_channels.items():
            channels.append((entity.effective_channel(ch), measured))
    scores, distances = [], []
    for expected, measured in channels:
        if measured is not None:
            if expected is None:
                return -math.inf, math.inf
            scores.append(expected.log_marginal_likelihood(measured))
            distances.append(expected.mahalanobis_distance(measured))
    if obs.measured_latent is not None:
        if entity.latent_signature is None or entity.latent_signature.dim != obs.measured_latent.dim:
            return -math.inf, math.inf
        scores.append(entity.latent_signature.log_marginal_likelihood(obs.measured_latent))
        distances.append(entity.latent_signature.mahalanobis_distance(obs.measured_latent))
    return sum(scores), math.hypot(*distances)


def _score_contact(entity: PhysicalEntity, obs: ContactObservation, hook: Likelihood | None) -> tuple[float, float]:
    if hook is None:
        return _gaussian_likelihood(entity, obs)
    try:
        log_lik, distance = hook(deepcopy(entity), deepcopy(obs))
        log_lik, distance = float(log_lik), float(distance)
    except Exception as exc:
        raise PhysMemError("Contact likelihood hook failed") from exc
    if math.isnan(log_lik) or log_lik == math.inf or math.isnan(distance) or distance < 0.0:
        raise PhysMemError("Invalid contact likelihood or Mahalanobis distance")
    return log_lik, distance


def _update_from_contact(
    entity: PhysicalEntity, obs: ContactObservation, level: int, *, fresh: bool = False,
) -> bool:
    updated = False
    intrinsic, extrinsic = entity.intrinsic, entity.extrinsic
    if obs.measured_mass is not None:
        if entity.persistence == "container":
            residual = obs.measured_mass.subtract_independent(intrinsic.shell_mass)
            extrinsic.content_mass = residual if fresh else extrinsic.content_mass.fuse(residual)
            if fresh:
                extrinsic.contains.clear()
            updated = True
        elif entity.persistence == "rigid_payload":
            residual = obs.measured_mass.subtract_independent(extrinsic.content_mass)
            intrinsic.shell_mass = residual if fresh else intrinsic.shell_mass.fuse(residual)
            updated = True
    if entity.persistence == "fixture" and obs.measured_damping is not None:
        residual = obs.measured_damping
        if entity.rail_load_coupling > 0.0:
            residual = residual.subtract_independent(extrinsic.content_mass.scale(entity.rail_load_coupling))
        prior = intrinsic.joint_damping
        intrinsic.joint_damping = residual if fresh or prior is None else prior.fuse(residual)
        updated = True
    if obs.measured_friction is not None:
        intrinsic.friction = obs.measured_friction if fresh else intrinsic.friction.fuse(obs.measured_friction)
        updated = True
    if obs.measured_channels:
        for ch, measured in obs.measured_channels.items():
            offset = entity._coupling_offset(ch)
            residual = measured if offset is None else measured.subtract_independent(offset, min_mean=None)
            if ch in entity.extrinsic_channels:
                if ch in entity.intrinsic_channels:
                    ext_res = residual.subtract_independent(entity.intrinsic_channels[ch], min_mean=None)
                else:
                    ext_res = residual
                entity.extrinsic_channels[ch] = ext_res if fresh else entity.extrinsic_channels[ch].fuse(ext_res)
            else:
                prior_ch = entity.intrinsic_channels.get(ch)
                entity.intrinsic_channels[ch] = residual if (fresh or prior_ch is None) else prior_ch.fuse(residual)
            updated = True
    if obs.measured_latent is not None:
        if fresh or entity.latent_signature is None:
            entity.latent_signature = obs.measured_latent
        else:
            entity.latent_signature = entity.latent_signature.fuse(obs.measured_latent)
        updated = True
    if updated or not fresh:
        entity.evidence_level = max(entity.evidence_level, level)
        entity.admitted_to_persistent = True
    return updated


@dataclass
class CausalMutation:
    op: str
    params: dict[str, Any]
    confidence: float = 1.0
    actor: str = "system"

    def __post_init__(self) -> None:
        _string(self.op, "op")
        if not isinstance(self.params, dict) or any(not isinstance(key, str) for key in self.params):
            raise PhysMemError("Mutation params must be a dict with string keys")
        self.confidence = _number(self.confidence, "confidence", 0.0, 1.0)
        _string(self.actor, "actor")


@dataclass
class MutationReceipt:
    seq: int
    mutations: list[CausalMutation]
    touched_entities: list[str]
    results: list[RelocalizationResult]


@dataclass
class _State:
    entities: dict[str, PhysicalEntity] = field(default_factory=dict)
    groups: dict[str, AliasingGroupBelief] = field(default_factory=dict)
    track_groups: dict[str, str] = field(default_factory=dict)
    track_aliases: dict[str, str] = field(default_factory=dict)

    def entity(self, entity_id: str) -> PhysicalEntity:
        _string(entity_id, "entity_id")
        try:
            return self.entities[entity_id]
        except KeyError as exc:
            raise PhysMemError(f"Unknown entity {entity_id!r}") from exc

    def group(self, alias_group: str) -> AliasingGroupBelief:
        _string(alias_group, "alias_group")
        try:
            return self.groups[alias_group]
        except KeyError as exc:
            raise PhysMemError(f"Unknown aliasing group {alias_group!r}") from exc

    def track_group(self, track_id: str) -> AliasingGroupBelief | None:
        _string(track_id, "track_id")
        name = self.track_groups.get(track_id)
        return self.groups[name] if name is not None else None

    def direct_entity(self, track_id: str) -> PhysicalEntity:
        _string(track_id, "track_id")
        target_id = self.track_aliases.get(track_id, track_id)
        entity = self.entity(target_id)
        group = self.groups.get(entity.alias_group)
        if group is not None and target_id in group.entity_ids:
            raise PhysMemError(f"Use a track ID from aliasing group {group.alias_group!r}")
        return entity

    def register_entity(self, entity: PhysicalEntity, *, restoring: bool = False) -> None:
        if not isinstance(entity, PhysicalEntity):
            raise PhysMemError("Expected a PhysicalEntity")
        entity = deepcopy(entity)
        entity.__post_init__()
        if entity.admitted_to_persistent and entity.evidence_level < 3 and not restoring:
            raise PhysMemError("A new admitted entity requires verified L3 or L4 evidence")
        if (
            entity.entity_id in self.entities
            or entity.entity_id in self.track_groups
            or entity.entity_id in self.track_aliases
        ):
            raise PhysMemError(f"Duplicate entity or track ID {entity.entity_id!r}")
        self.entities[entity.entity_id] = entity

    def register_group(self, group: AliasingGroupBelief) -> None:
        if not isinstance(group, AliasingGroupBelief):
            raise PhysMemError("Expected an AliasingGroupBelief")
        if group.inference_mode == "exact":
            group = AliasingGroupBelief(
                group.alias_group, group.track_ids, group.entity_ids, group.perm_probs,
                inference_mode="exact",
            )
        else:
            group = AliasingGroupBelief(
                group.alias_group, group.track_ids, group.entity_ids,
                inference_mode="sinkhorn", assoc_matrix=group.association_matrix(),
            )
        if group.alias_group in self.groups:
            raise PhysMemError(f"Duplicate aliasing group {group.alias_group!r}")
        for entity_id in group.entity_ids:
            if self.entity(entity_id).alias_group != group.alias_group:
                raise PhysMemError(f"Entity {entity_id!r} belongs to another aliasing group")
        for track_id in group.track_ids:
            if (
                track_id in self.track_groups
                or track_id in self.track_aliases
                or (track_id in self.entities and track_id not in group.entity_ids)
            ):
                raise PhysMemError(f"Duplicate track ID {track_id!r}")
        self.groups[group.alias_group] = group
        self.track_groups.update(dict.fromkeys(group.track_ids, group.alias_group))

    def marginal(self, track_id: str) -> MarginalPhysicalBelief:
        group = self.track_group(track_id)
        if group is not None:
            return group.marginal_belief(track_id, self.entities)
        entity = self.direct_entity(track_id)
        return _marginal(track_id, entity.alias_group, [entity], [1.0])

    def delta_descriptions(self, belief: MarginalPhysicalBelief) -> list[str]:
        return list(dict.fromkeys(
            f"{event.tag}->{event.action_fix}"
            for entity_id, weight in belief.entity_probs.items() if weight > 0.0
            for event in self.entities[entity_id].active_delta_events
        ))

    def _add_object(self, dst: PhysicalEntity, src: PhysicalEntity, mass: Gaussian1D) -> None:
        if src.entity_id in dst.extrinsic.contains:
            raise PhysMemError(f"{dst.entity_id!r} already contains {src.entity_id!r}")
        pending = [src.entity_id]
        visited: set[str] = set()
        while pending:
            entity_id = pending.pop()
            if entity_id == dst.entity_id:
                raise PhysMemError("Containment cannot form a cycle")
            if entity_id not in visited:
                visited.add(entity_id)
                pending.extend(self.entity(entity_id).extrinsic.contains)
        dst.extrinsic.content_mass = dst.extrinsic.content_mass.add_independent(mass)
        dst.extrinsic.contains.append(src.entity_id)
        dst.evidence_level = max(dst.evidence_level, 2)

    @staticmethod
    def _remove_object(dst: PhysicalEntity, src: PhysicalEntity) -> None:
        if src.entity_id not in dst.extrinsic.contains:
            raise PhysMemError(f"{dst.entity_id!r} does not contain {src.entity_id!r}")
        dst.extrinsic.content_mass = dst.extrinsic.content_mass.subtract_independent(src.effective_mass)
        dst.extrinsic.contains.remove(src.entity_id)
        dst.evidence_level = max(dst.evidence_level, 2)

    def _fill(
        self, confidence: float, /, *, dst_id: str, src_id: str | None = None,
        payload_mass: Gaussian1D | None = None, com_shift_z: float | None = None,
        spill_hazard: float | None = None, unknown_payload: bool = False,
    ) -> list[str]:
        dst = self.entity(dst_id)
        state = dst.extrinsic
        uncertain = _boolean(unknown_payload, "unknown_payload") or confidence < 0.7
        if src_id is not None:
            if payload_mass is not None:
                raise PhysMemError("FILL accepts either src_id or payload_mass")
            src = self.entity(src_id)
            self._add_object(dst, src, src.effective_mass)
        elif payload_mass is not None:
            state.content_mass = state.content_mass.add_independent(_gaussian(payload_mass, "payload_mass"))
            dst.evidence_level = max(dst.evidence_level, 2)
        elif not uncertain:
            raise PhysMemError("FILL requires a known source, payload mass, or an uncertain payload")
        if uncertain:
            state.content_mass = state.content_mass.scale(1.0, extra_std=0.30)
        if com_shift_z is not None:
            shift = _number(com_shift_z, "com_shift_z")
            state.com_offset_z = Gaussian1D(state.com_offset_z.mean + shift, state.com_offset_z.std)
        if spill_hazard is not None:
            state.spill_hazard = _number(spill_hazard, "spill_hazard", 0.0, 1.0)
        return [dst_id]

    def _remove(self, *, dst_id: str, src_id: str | None = None, empty_all: bool = False) -> list[str]:
        dst = self.entity(dst_id)
        if _boolean(empty_all, "empty_all"):
            if src_id is not None:
                raise PhysMemError("REMOVE accepts either src_id or empty_all")
            dst.extrinsic = ExtrinsicState(Gaussian1D(0.0, 0.015), Gaussian1D(0.0, 0.03))
            dst.evidence_level = max(dst.evidence_level, 2)
        elif src_id is not None:
            self._remove_object(dst, self.entity(src_id))
        else:
            raise PhysMemError("REMOVE requires src_id or empty_all")
        return [dst_id]

    def _pour(
        self, *, src_id: str, dst_id: str, fraction: float, fraction_sigma: float = 0.0,
        is_liquid: bool = False,
    ) -> list[str]:
        src, dst = self.entity(src_id), self.entity(dst_id)
        if src_id == dst_id:
            raise PhysMemError("POUR requires distinct source and destination entities")
        fraction = _number(fraction, "fraction", 0.0, 1.0)
        if fraction == 0.0:
            raise PhysMemError("fraction must be positive")
        spread = _number(fraction_sigma, "fraction_sigma", 0.0)
        liquid = _boolean(is_liquid, "is_liquid")
        mass = src.extrinsic.content_mass
        delta = mass.scale(fraction, spread * max(mass.mean, 0.1))
        src.extrinsic.content_mass = mass.subtract_independent(delta)
        dst.extrinsic.content_mass = dst.extrinsic.content_mass.add_independent(delta)
        if liquid:
            dst.extrinsic.spill_hazard = max(dst.extrinsic.spill_hazard, src.extrinsic.spill_hazard)
            if fraction >= 0.95:
                src.extrinsic.spill_hazard = 0.0
        src.evidence_level = max(src.evidence_level, 2)
        dst.evidence_level = max(dst.evidence_level, 2)
        return [src_id, dst_id]

    def _drawer_load(self, load: bool, /, *, drawer_id: str, obj_id: str) -> list[str]:
        drawer, obj = self.entity(drawer_id), self.entity(obj_id)
        if drawer.persistence != "fixture" or drawer.intrinsic.joint_damping is None:
            raise PhysMemError("Drawer operations require a fixture with joint damping")
        if load:
            self._add_object(drawer, obj, obj.effective_mass)
        else:
            self._remove_object(drawer, obj)
        return [drawer_id]

    def _swap(
        self, *, alias_group: str, track_confidence: float, track_permutation: dict[str, str] | None = None,
    ) -> list[str]:
        group = self.group(alias_group)
        group.apply_swap_or_occlusion(track_confidence, track_permutation)
        return group.entity_ids.copy()

    def _mount_delta(
        self, seq: int, /, *, entity_id: str, tag: str, action_fix: str,
        state: Literal["active", "resolved"] = "active", persistent: bool | None = None,
        evidence_level: int = 3,
    ) -> list[str]:
        entity = self.entity(entity_id)
        _string(tag, "tag")
        existing = entity.delta_events.get(tag)
        if persistent is None:
            persistent = existing.persistent if existing is not None else False
        entity.delta_events[tag] = DeltaEventRecord(tag, action_fix, state, persistent, seq, evidence_level)
        return [entity_id]

    def _visual_prior(
        self, *, entity_id: str, shell_mass: Gaussian1D | None = None,
        content_mass: Gaussian1D | None = None, friction: Gaussian1D | None = None,
        load_limit_n: Gaussian1D | None = None, joint_damping: Gaussian1D | None = None,
        spill_hazard: float | None = None, force: bool = False,
    ) -> list[str]:
        entity = self.entity(entity_id)
        core = entity.intrinsic
        _boolean(force, "force")
        core_update = IntrinsicCore(
            core.shell_mass if shell_mass is None else shell_mass,
            core.friction if friction is None else friction,
            core.load_limit_n if load_limit_n is None else load_limit_n,
            core.joint_damping if joint_damping is None else joint_damping,
        )
        if force or not entity.admitted_to_persistent:
            entity.intrinsic = core_update
        state = entity.extrinsic
        entity.extrinsic = replace(
            state,
            content_mass=state.content_mass if content_mass is None else content_mass,
            spill_hazard=state.spill_hazard if spill_hazard is None else spill_hazard,
        )
        return [entity_id]

    def _shift_channel(
        self, confidence: float, /, *, entity_id: str, channel: str,
        delta: Gaussian1D | None = None, set_value: Gaussian1D | None = None,
        scope: Literal["extrinsic", "intrinsic"] = "extrinsic",
        unknown_change: bool = False, extra_std: float = 0.30, force: bool = False,
    ) -> list[str]:
        entity = self.entity(entity_id)
        _string(channel, "channel")
        if scope not in ("extrinsic", "intrinsic"):
            raise PhysMemError("scope must be 'extrinsic' or 'intrinsic'")
        _boolean(force, "force")
        uncertain = _boolean(unknown_change, "unknown_change") or confidence < 0.7
        pad = _number(extra_std, "extra_std", 0.0)
        if delta is not None and set_value is not None:
            raise PhysMemError("SHIFT_CHANNEL accepts either delta or set_value, not both")
        if delta is None and set_value is None and not uncertain:
            raise PhysMemError("SHIFT_CHANNEL requires delta, set_value, or unknown_change")
        if scope == "intrinsic" and entity.admitted_to_persistent and not force:
            return [entity_id]
        target_map = entity.extrinsic_channels if scope == "extrinsic" else entity.intrinsic_channels
        if set_value is not None:
            updated = _gaussian(set_value, "set_value")
        elif delta is not None:
            delta_g = _gaussian(delta, "delta")
            base = target_map.get(channel)
            updated = delta_g if base is None else base.add_independent(delta_g)
        else:
            base = target_map.get(channel)
            if base is None:
                raise PhysMemError(f"Unknown channel {channel!r} on {entity_id!r} for unknown_change")
            updated = base
        if uncertain and pad > 0.0:
            updated = updated.scale(1.0, extra_std=pad)
        target_map[channel] = updated
        entity.evidence_level = max(entity.evidence_level, 2)
        return [entity_id]

    def _compose_link(
        self, compose: bool, /, *, parent_id: str, child_id: str,
        channel_map: dict[str, str] | None = None,
    ) -> list[str]:
        parent, child = self.entity(parent_id), self.entity(child_id)
        mapping = {"mass": "mass"} if channel_map is None else channel_map
        if not isinstance(mapping, dict) or not mapping:
            raise PhysMemError("channel_map must be a nonempty dict[child_ch, parent_ch]")
        if compose:
            if child_id in parent.extrinsic.contains:
                raise PhysMemError(f"{parent_id!r} already contains {child_id!r}")
            pending = [child_id]
            visited: set[str] = set()
            while pending:
                eid = pending.pop()
                if eid == parent_id:
                    raise PhysMemError("Containment cannot form a cycle")
                if eid not in visited:
                    visited.add(eid)
                    pending.extend(self.entity(eid).extrinsic.contains)
            for src_ch, dst_ch in mapping.items():
                _string(src_ch, "source channel")
                _string(dst_ch, "destination channel")
                src_val = child.effective_channel(src_ch)
                if src_val is None:
                    raise PhysMemError(f"Child {child_id!r} lacks channel {src_ch!r}")
                if dst_ch == "mass" and dst_ch not in parent.extrinsic_channels and dst_ch not in parent.intrinsic_channels:
                    parent.extrinsic.content_mass = parent.extrinsic.content_mass.add_independent(src_val)
                else:
                    base = parent.extrinsic_channels.get(dst_ch)
                    parent.extrinsic_channels[dst_ch] = src_val if base is None else base.add_independent(src_val)
            parent.extrinsic.contains.append(child_id)
        else:
            if child_id not in parent.extrinsic.contains:
                raise PhysMemError(f"{parent_id!r} does not contain {child_id!r}")
            for src_ch, dst_ch in mapping.items():
                _string(src_ch, "source channel")
                _string(dst_ch, "destination channel")
                src_val = child.effective_channel(src_ch)
                if src_val is None:
                    raise PhysMemError(f"Child {child_id!r} lacks channel {src_ch!r}")
                if dst_ch == "mass" and dst_ch not in parent.extrinsic_channels:
                    parent.extrinsic.content_mass = parent.extrinsic.content_mass.subtract_independent(src_val)
                else:
                    if dst_ch not in parent.extrinsic_channels:
                        raise PhysMemError(f"Parent {parent_id!r} lacks extrinsic channel {dst_ch!r}")
                    parent.extrinsic_channels[dst_ch] = parent.extrinsic_channels[dst_ch].subtract_independent(
                        src_val, min_mean=None,
                    )
            parent.extrinsic.contains.remove(child_id)
        parent.evidence_level = max(parent.evidence_level, 2)
        return [parent_id]

    def _transfer_channel(
        self, *, src_id: str, dst_id: str, channel: str, fraction: float,
        fraction_sigma: float = 0.0, scope: Literal["extrinsic", "intrinsic"] = "extrinsic",
        min_mean: float = 0.0, propagate_hazard: bool = False,
    ) -> list[str]:
        src, dst = self.entity(src_id), self.entity(dst_id)
        if src_id == dst_id:
            raise PhysMemError("TRANSFER_CHANNEL requires distinct source and destination entities")
        _string(channel, "channel")
        fraction = _number(fraction, "fraction", 0.0, 1.0)
        if fraction == 0.0:
            raise PhysMemError("fraction must be positive")
        spread = _number(fraction_sigma, "fraction_sigma", 0.0)
        min_val = _number(min_mean, "min_mean")
        _boolean(propagate_hazard, "propagate_hazard")
        if scope not in ("extrinsic", "intrinsic"):
            raise PhysMemError("scope must be 'extrinsic' or 'intrinsic'")
        src_map = src.extrinsic_channels if scope == "extrinsic" else src.intrinsic_channels
        dst_map = dst.extrinsic_channels if scope == "extrinsic" else dst.intrinsic_channels
        if channel not in src_map:
            raise PhysMemError(f"Source {src_id!r} lacks {scope} channel {channel!r}")
        amount = src_map[channel]
        delta = amount.scale(fraction, spread * max(abs(amount.mean), 0.1))
        src_map[channel] = amount.subtract_independent(delta, min_mean=min_val)
        dst_base = dst_map.get(channel)
        dst_map[channel] = delta if dst_base is None else dst_base.add_independent(delta)
        if propagate_hazard:
            dst.extrinsic.spill_hazard = max(dst.extrinsic.spill_hazard, src.extrinsic.spill_hazard)
            if fraction >= 0.95:
                src.extrinsic.spill_hazard = 0.0
        src.evidence_level = max(src.evidence_level, 2)
        dst.evidence_level = max(dst.evidence_level, 2)
        return [src_id, dst_id]

    def _session_boundary(
        self, *, container_content_prior: Gaussian1D = Gaussian1D(0.40, 0.38),
    ) -> list[str]:
        prior = _gaussian(container_content_prior, "container_content_prior")
        for entity in self.entities.values():
            if entity.admitted_to_persistent:
                entity.delta_events = {tag: event for tag, event in entity.delta_events.items() if event.persistent}
                if entity.persistence == "container":
                    entity.extrinsic = ExtrinsicState(content_mass=prior)
                    entity.evidence_level = 1
            else:
                damping = Gaussian1D(5.0, 6.0) if entity.intrinsic.joint_damping is not None else None
                entity.intrinsic = IntrinsicCore(
                    Gaussian1D(0.55, 0.35), Gaussian1D(0.42, 0.20), Gaussian1D(5.0, 5.0), damping,
                )
                entity.extrinsic = ExtrinsicState(
                    content_mass=prior if entity.persistence == "container" else Gaussian1D(0.0, 0.01),
                    com_offset_z=Gaussian1D(0.0, 0.25),
                )
                entity.delta_events.clear()
                entity.evidence_level = 1

            # Apply open-channel decay policies independently of tabletop persistence archetypes.
            for ch, policy in entity.channel_decays.items():
                if policy.mode == "persist":
                    continue
                if policy.mode == "reset_to_prior":
                    assert policy.reset_prior is not None
                    if ch in entity.extrinsic_channels:
                        entity.extrinsic_channels[ch] = policy.reset_prior
                        entity.evidence_level = 1
                    elif ch in entity.intrinsic_channels:
                        entity.intrinsic_channels[ch] = policy.reset_prior
                        entity.evidence_level = 1
                elif policy.mode == "inflate_std":
                    if ch in entity.extrinsic_channels:
                        cur = entity.extrinsic_channels[ch]
                        entity.extrinsic_channels[ch] = Gaussian1D(
                            cur.mean, math.hypot(cur.std * policy.inflate_factor, policy.inflate_extra_std),
                        )
                        entity.evidence_level = 1
                    elif ch in entity.intrinsic_channels:
                        cur = entity.intrinsic_channels[ch]
                        entity.intrinsic_channels[ch] = Gaussian1D(
                            cur.mean, math.hypot(cur.std * policy.inflate_factor, policy.inflate_extra_std),
                        )
                        entity.evidence_level = 1

            # Apply neural latent signature session decay.
            if entity.latent_signature is not None:
                if entity.latent_decay == "reset" and entity.latent_reset_prior is not None:
                    entity.latent_signature = entity.latent_reset_prior
                    entity.evidence_level = 1
                elif entity.latent_decay == "inflate":
                    entity.latent_signature = entity.latent_signature.scale_std(entity.latent_inflate_factor)
                    entity.evidence_level = 1
                elif not entity.admitted_to_persistent and entity.latent_reset_prior is not None:
                    entity.latent_signature = entity.latent_reset_prior
                    entity.evidence_level = 1

        for group in self.groups.values():
            if any(self.entities[entity_id].persistence != "fixture" for entity_id in group.entity_ids):
                group.apply_swap_or_occlusion(0.0)
        return list(self.entities)

    def _detach_ambiguous_track(
        self, group: AliasingGroupBelief, row: int, track_id: str,
        template_id: str, obs: ContactObservation, seq: int,
    ) -> tuple[list[str], str]:
        template = self.entities[template_id]
        base = f"{track_id}__detached_{seq}"
        detached_id = base
        suffix = 1
        while detached_id in self.entities or detached_id in self.track_groups or detached_id in self.track_aliases:
            detached_id = f"{base}_{suffix}"
            suffix += 1
        ghost_base = f"__ghost_{track_id}_{seq}"
        ghost_id = ghost_base
        suffix = 1
        while ghost_id in self.entities or ghost_id in self.track_groups or ghost_id in self.track_aliases:
            ghost_id = f"{ghost_base}_{suffix}"
            suffix += 1
        detached = PhysicalEntity(
            entity_id=detached_id,
            name=f"{template.name} (detached {track_id})",
            alias_group="",
            persistence=template.persistence,
            intrinsic=deepcopy(template.intrinsic),
            extrinsic=ExtrinsicState(),
            evidence_level=4,
            admitted_to_persistent=True,
            rail_load_coupling=template.rail_load_coupling,
            version=1,
            history_log=[f"{seq} DETACHED_FROM {group.alias_group}"],
            intrinsic_channels=deepcopy(template.intrinsic_channels),
            extrinsic_channels=deepcopy(template.extrinsic_channels),
            channel_decays=deepcopy(template.channel_decays),
            channel_couplings=deepcopy(template.channel_couplings),
            latent_signature=deepcopy(template.latent_signature),
            latent_decay=template.latent_decay,
            latent_reset_prior=deepcopy(template.latent_reset_prior),
            latent_inflate_factor=template.latent_inflate_factor,
        )
        _update_from_contact(detached, obs, 4, fresh=True)
        self.entities[detached_id] = detached
        self.track_groups.pop(track_id)
        group.track_ids[row] = ghost_id
        self.track_groups[ghost_id] = group.alias_group
        self.track_aliases[track_id] = detached_id
        return [detached_id], detached_id

    def _handle_stale_conflict(
        self, group: AliasingGroupBelief, row: int, track_id: str,
        prior_matrix: NDArray[np.float64], distances: dict[str, float],
        vetoed: list[str], obs: ContactObservation, *,
        auto_override_on_stale: bool, stale_override_policy: StaleOverridePolicy, seq: int,
    ) -> tuple[list[str], RelocalizationResult]:
        top = int(prior_matrix[row].argmax())
        top_prob = float(prior_matrix[row, top])
        k = len(group.entity_ids)
        log_margin = math.inf if k == 1 else 0.0
        if not auto_override_on_stale:
            return [], RelocalizationResult(
                "STALE_MEMORY_CONFLICT", track_id, None, top_prob, log_margin,
                distances, vetoed, {}, False, "none", None,
            )

        confident = top_prob >= 0.85 or k == 1
        if not confident and stale_override_policy == "detach_on_ambiguous":
            touched, detached_id = self._detach_ambiguous_track(
                group, row, track_id, group.entity_ids[top], obs, seq,
            )
            return touched, RelocalizationResult(
                "STALE_MEMORY_CONFLICT", track_id, None, top_prob, log_margin,
                distances, vetoed, {}, True, "ambiguous_detached", detached_id,
            )

        entity = self.entities[group.entity_ids[top]]
        override = _update_from_contact(entity, obs, 4, fresh=True)
        touched: list[str] = []
        attribution: ConflictAttribution = "none"
        if override:
            attribution = "confident_in_place" if confident else "ambiguous_in_place"
            top_cols = prior_matrix.argmax(axis=1)
            confident_rows = np.flatnonzero((prior_matrix.max(axis=1) >= 0.90) & (top_cols != top))
            if group.inference_mode == "exact":
                prior = group.perm_probs
                compatible = (group._indices[:, row] == top) & np.all(
                    group._indices[:, confident_rows] == top_cols[confident_rows], axis=1,
                )
                posterior = compatible.astype(np.float64) / int(compatible.sum())
                touched = group.entity_ids.copy() if not np.array_equal(prior, posterior) else [entity.entity_id]
                group.perm_probs = posterior
            else:
                posterior_mat = np.zeros((k, k), dtype=np.float64)
                posterior_mat[row, top] = 1.0
                used_rows = {row}
                used_cols = {top}
                for r_idx in confident_rows.tolist():
                    c_idx = int(top_cols[r_idx])
                    if r_idx not in used_rows and c_idx not in used_cols:
                        posterior_mat[r_idx, c_idx] = 1.0
                        used_rows.add(r_idx)
                        used_cols.add(c_idx)
                rem_rows = [i for i in range(k) if i not in used_rows]
                rem_cols = [j for j in range(k) if j not in used_cols]
                if rem_rows:
                    val = 1.0 / len(rem_rows)
                    for r_idx in rem_rows:
                        for c_idx in rem_cols:
                            posterior_mat[r_idx, c_idx] = val
                changed_assoc = not np.allclose(prior_matrix, posterior_mat, rtol=0.0, atol=1e-12)
                group._assoc = posterior_mat
                touched = group.entity_ids.copy() if changed_assoc else [entity.entity_id]
        return touched, RelocalizationResult(
            "STALE_MEMORY_CONFLICT", track_id, None, top_prob, log_margin,
            distances, vetoed, {}, override, attribution, None,
        )

    def _contact_sinkhorn(
        self, group: AliasingGroupBelief, row: int, track_id: str,
        prior_matrix: NDArray[np.float64], scores: list[tuple[float, float]],
        distances: dict[str, float], vetoed: list[str], obs: ContactObservation, *,
        evidence_level: int, margin_threshold: float, auto_override_on_stale: bool,
        stale_override_policy: StaleOverridePolicy, seq: int,
    ) -> tuple[list[str], RelocalizationResult]:
        k = len(group.entity_ids)
        veto_set = set(vetoed)
        passes = np.array([entity_id not in veto_set for entity_id in group.entity_ids], dtype=bool)
        row_prior = prior_matrix[row]
        supported_cols = np.flatnonzero((row_prior > 1e-9) & passes)
        if supported_cols.size == 0:
            return self._handle_stale_conflict(
                group, row, track_id, prior_matrix, distances, vetoed, obs,
                auto_override_on_stale=auto_override_on_stale,
                stale_override_policy=stale_override_policy, seq=seq,
            )

        best_ll = max(scores[c][0] for c in supported_cols)
        if best_ll == -math.inf:
            raise PhysMemError("Contact likelihood gives zero support to every surviving identity")
        row_log_post = np.full(k, -math.inf, dtype=np.float64)
        for c in supported_cols:
            row_log_post[c] = math.log(float(row_prior[c])) + (scores[c][0] - best_ll)
        row_lse = _logsumexp_1d(row_log_post)
        q_row = np.where(np.isfinite(row_log_post), np.exp(row_log_post - row_lse), 0.0)
        q_row /= math.fsum(q_row)

        # Capacity-constrained rectangular Sinkhorn preserves exact Bayes on row and mutual exclusion on others.
        posterior_mat = np.zeros((k, k), dtype=np.float64)
        posterior_mat[row] = q_row
        feasible = True
        if k > 1:
            other_rows = [i for i in range(k) if i != row]
            other_prior = prior_matrix[other_rows, :]
            col_caps = np.maximum(0.0, 1.0 - q_row)
            other_log = np.where(other_prior > 0.0, np.log(np.maximum(other_prior, 1e-300)), -math.inf)
            row_tgts = np.ones(k - 1, dtype=np.float64)
            rem_mat, ok = _sinkhorn_scale(other_log, row_tgts, col_caps)
            if ok:
                posterior_mat[other_rows, :] = rem_mat
            else:
                full_log = np.where(prior_matrix > 0.0, np.log(np.maximum(prior_matrix, 1e-300)), -math.inf)
                full_log[row, :] = -math.inf
                for c in supported_cols:
                    full_log[row, c] = math.log(float(row_prior[c])) + (scores[c][0] - best_ll)
                ones = np.ones(k, dtype=np.float64)
                posterior_mat, feasible = _sinkhorn_scale(full_log, ones, ones)

        if not feasible:
            return self._handle_stale_conflict(
                group, row, track_id, prior_matrix, distances, vetoed, obs,
                auto_override_on_stale=auto_override_on_stale,
                stale_override_policy=stale_override_policy, seq=seq,
            )

        association_changed = not np.allclose(prior_matrix, posterior_mat, rtol=0.0, atol=1e-12)
        group._assoc = posterior_mat
        post_row = posterior_mat[row]
        ranked_cols = np.argsort(post_row)[::-1]
        best_col = int(ranked_cols[0])
        if k == 1 or post_row[ranked_cols[1]] <= 1e-300:
            margin = math.inf
        else:
            margin = math.log(float(post_row[best_col])) - math.log(float(post_row[ranked_cols[1]]))
        accepted = margin >= margin_threshold
        matched = group.entity_ids[best_col] if accepted else None
        touched = group.entity_ids.copy() if association_changed else []
        if matched is not None:
            _update_from_contact(self.entities[matched], obs, evidence_level)
            if not association_changed:
                touched.append(matched)
        resolved = {
            other: group.entity_ids[int(posterior_mat[i].argmax())]
            for i, other in enumerate(group.track_ids)
            if i != row and not other.startswith("__ghost_") and prior_matrix[i].max() < 0.90 <= posterior_mat[i].max()
        }
        return touched, RelocalizationResult(
            "ACCEPTED" if accepted else "AMBIGUOUS", track_id, matched, float(post_row[best_col]),
            margin, distances, vetoed, resolved, False, "none", None,
        )

    def contact(
        self, *, track_id: str, obs: ContactObservation, evidence_level: int = 4,
        conflict_mahalanobis_thresh: float = 3.0, min_log_margin: float = 1.5,
        auto_override_on_stale: bool = False,
        stale_override_policy: StaleOverridePolicy = "in_place",
        likelihood_fn: Likelihood | None = None,
        seq: int = 0,
    ) -> tuple[list[str], RelocalizationResult]:
        _integer(evidence_level, "evidence_level", 3, 4)
        conflict_threshold = _number(conflict_mahalanobis_thresh, "conflict_mahalanobis_thresh", 0.0)
        margin_threshold = _number(min_log_margin, "min_log_margin", 0.0)
        _boolean(auto_override_on_stale, "auto_override_on_stale")
        if stale_override_policy not in ("in_place", "detach_on_ambiguous"):
            raise PhysMemError("stale_override_policy must be 'in_place' or 'detach_on_ambiguous'")
        if not isinstance(obs, ContactObservation):
            raise PhysMemError("obs must be a ContactObservation")
        obs.__post_init__()
        if likelihood_fn is None and not obs.has_measurements():
            raise PhysMemError("A contact requires a measured channel or a likelihood hook")
        group = self.track_group(track_id)
        if group is None:
            entity = self.direct_entity(track_id)
            _, distance = _score_contact(entity, obs, likelihood_fn)
            stale_direct = distance > conflict_threshold and auto_override_on_stale
            _update_from_contact(entity, obs, evidence_level, fresh=stale_direct)
            return [entity.entity_id], RelocalizationResult(
                "DIRECT_UPDATED", track_id, entity.entity_id, 1.0, math.inf,
                {entity.entity_id: distance},
                [entity.entity_id] if distance > conflict_threshold else [],
                {},
                stale_direct,
                "confident_in_place" if stale_direct else "none",
                None,
            )

        row = group.track_ids.index(track_id)
        prior_matrix = group.association_matrix()
        scores = [_score_contact(self.entities[entity_id], obs, likelihood_fn) for entity_id in group.entity_ids]
        distances = {entity_id: score[1] for entity_id, score in zip(group.entity_ids, scores, strict=True)}
        vetoed = [entity_id for entity_id, distance in distances.items() if distance > conflict_threshold]

        if group.inference_mode == "sinkhorn":
            return self._contact_sinkhorn(
                group, row, track_id, prior_matrix, scores, distances, vetoed, obs,
                evidence_level=evidence_level, margin_threshold=margin_threshold,
                auto_override_on_stale=auto_override_on_stale,
                stale_override_policy=stale_override_policy, seq=seq,
            )

        veto_set = set(vetoed)
        candidates = group._indices[:, row]
        prior = group.perm_probs
        passes = np.array([entity_id not in veto_set for entity_id in group.entity_ids])[candidates]

        if not np.any((prior > 1e-9) & passes):
            return self._handle_stale_conflict(
                group, row, track_id, prior_matrix, distances, vetoed, obs,
                auto_override_on_stale=auto_override_on_stale,
                stale_override_policy=stale_override_policy, seq=seq,
            )

        supported = np.flatnonzero((prior > 0.0) & passes)
        # Center scores before adding log-priors to retain prior ratios even for very small likelihoods.
        best_score = max(scores[candidates[index]][0] for index in supported)
        if best_score == -math.inf:
            raise PhysMemError("Contact likelihood gives zero support to every surviving identity")
        log_posts = [
            math.log(prior[index]) + (scores[candidates[index]][0] - best_score)
            for index in supported
        ]
        ranked = sorted(zip(log_posts, supported, strict=True), key=lambda pair: pair[0], reverse=True)
        best, best_index = ranked[0]
        margin = best - ranked[1][0] if len(ranked) > 1 else math.inf
        weights = [math.exp(value - best) for value in log_posts]
        posterior = np.zeros_like(prior)
        posterior[supported] = np.array(weights) / math.fsum(weights)
        association_changed = not np.array_equal(prior, posterior)
        group.perm_probs = posterior
        matrix = group.association_matrix()
        accepted = margin >= margin_threshold
        matched = group.entity_ids[candidates[best_index]] if accepted else None
        touched = group.entity_ids.copy() if association_changed else []
        if matched is not None:
            _update_from_contact(self.entities[matched], obs, evidence_level)
            if not association_changed:
                touched.append(matched)
        resolved = {
            other: group.entity_ids[int(matrix[i].argmax())]
            for i, other in enumerate(group.track_ids)
            if i != row and not other.startswith("__ghost_") and prior_matrix[i].max() < 0.90 <= matrix[i].max()
        }
        return touched, RelocalizationResult(
            "ACCEPTED" if accepted else "AMBIGUOUS", track_id, matched, float(matrix[row].max()),
            margin, distances, vetoed, resolved, False, "none", None,
        )

    def apply(
        self, mutation: CausalMutation, seq: int,
    ) -> tuple[list[str], RelocalizationResult | None]:
        op, params = mutation.op, mutation.params
        if op == "RECORD_CONTACT_MEASUREMENT":
            # The typed event schema carries measurements. Custom hooks use relocalize_track.
            if "likelihood_fn" in params:
                raise PhysMemError("Custom likelihood hooks must use relocalize_track")
            return self.contact(**params, seq=seq)
        handlers = {
            "FILL": lambda: self._fill(mutation.confidence, **params),
            "REMOVE": lambda: self._remove(**params),
            "POUR": lambda: self._pour(**params),
            "LOAD_DRAWER": lambda: self._drawer_load(True, **params),
            "UNLOAD_DRAWER": lambda: self._drawer_load(False, **params),
            "SWAP_OR_OCCLUDE": lambda: self._swap(**params),
            "PERMUTE_OR_OCCLUDE": lambda: self._swap(**params),
            "SHIFT_CHANNEL": lambda: self._shift_channel(mutation.confidence, **params),
            "COMPOSE_LINK": lambda: self._compose_link(True, **params),
            "DECOMPOSE_LINK": lambda: self._compose_link(False, **params),
            "TRANSFER_CHANNEL": lambda: self._transfer_channel(**params),
            "MOUNT_DELTA": lambda: self._mount_delta(seq, **params),
            "OBSERVE_VISUAL_PRIOR": lambda: self._visual_prior(**params),
            "SESSION_BOUNDARY": lambda: self._session_boundary(**params),
        }
        if op not in handlers:
            raise PhysMemError(f"Unsupported causal mutation {op!r}")
        return handlers[op](), None


def _encode_entity(entity: PhysicalEntity) -> dict[str, Any]:
    data = asdict(entity)
    # Keep v1/v2 snapshots compact and byte-identical when v3 open-channel fields are unused.
    for opt_key in (
        "intrinsic_channels", "extrinsic_channels", "channel_decays",
        "channel_couplings", "latent_signature", "latent_reset_prior",
    ):
        if not data[opt_key]:
            del data[opt_key]
    if "latent_signature" not in data and "latent_reset_prior" not in data:
        del data["latent_decay"]
        del data["latent_inflate_factor"]
    return data


def _encode_group(group: AliasingGroupBelief) -> dict[str, Any]:
    if group.inference_mode == "exact":
        return {
            "alias_group": group.alias_group,
            "track_ids": group.track_ids,
            "entity_ids": group.entity_ids,
            "perm_probs": group.perm_probs.tolist(),
        }
    return {
        "alias_group": group.alias_group,
        "track_ids": group.track_ids,
        "entity_ids": group.entity_ids,
        "inference_mode": "sinkhorn",
        "assoc_matrix": group.association_matrix().tolist(),
    }


def _encode_state(state: _State) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "entities": [_encode_entity(entity) for entity in state.entities.values()],
        "aliasing_groups": [_encode_group(group) for group in state.groups.values()],
    }
    if state.track_aliases:
        payload["track_aliases"] = dict(state.track_aliases)
    return payload


def _decode_gaussians(data: dict[str, Any], names: Sequence[str]) -> dict[str, Any]:
    return {
        key: Gaussian1D(**value) if key in names and value is not None else value
        for key, value in data.items()
    }


def _decode_state(data: dict[str, Any]) -> _State:
    state = _State()
    for entity in data["entities"]:
        record = dict(entity)
        record["intrinsic"] = IntrinsicCore(**_decode_gaussians(
            record["intrinsic"], ("shell_mass", "friction", "load_limit_n", "joint_damping"),
        ))
        record["extrinsic"] = ExtrinsicState(**_decode_gaussians(
            record["extrinsic"], ("content_mass", "com_offset_z"),
        ))
        record["delta_events"] = {key: DeltaEventRecord(**value) for key, value in record["delta_events"].items()}
        if "intrinsic_channels" in record:
            record["intrinsic_channels"] = {k: Gaussian1D(**v) for k, v in record["intrinsic_channels"].items()}
        if "extrinsic_channels" in record:
            record["extrinsic_channels"] = {k: Gaussian1D(**v) for k, v in record["extrinsic_channels"].items()}
        if "channel_decays" in record:
            record["channel_decays"] = {
                k: ChannelDecayPolicy(**_decode_gaussians(v, ("reset_prior",)))
                for k, v in record["channel_decays"].items()
            }
        if "channel_couplings" in record:
            record["channel_couplings"] = [ChannelCoupling(**c) for c in record["channel_couplings"]]
        if record.get("latent_signature") is not None:
            record["latent_signature"] = GaussianDiag(**record["latent_signature"])
        if record.get("latent_reset_prior") is not None:
            record["latent_reset_prior"] = GaussianDiag(**record["latent_reset_prior"])
        state.register_entity(PhysicalEntity(**record), restoring=True)
    for group in data["aliasing_groups"]:
        state.register_group(AliasingGroupBelief(**group))
    aliases = data.get("track_aliases", {})
    if not isinstance(aliases, dict):
        raise PhysMemError("track_aliases must be a dict")
    for track_id, entity_id in aliases.items():
        _string(track_id, "track_alias key")
        _string(entity_id, "track_alias entity_id")
        if entity_id not in state.entities:
            raise PhysMemError(f"track_alias references unknown entity {entity_id!r}")
        if track_id in state.track_groups:
            raise PhysMemError(f"track_alias collides with active group track {track_id!r}")
        state.track_aliases[track_id] = entity_id
    return state


def _encode_receipt(receipt: MutationReceipt) -> dict[str, Any]:
    data = asdict(receipt)
    for mutation in data["mutations"]:
        if mutation["op"] == "RECORD_CONTACT_MEASUREMENT" and isinstance(mutation["params"].get("obs"), dict):
            obs = mutation["params"]["obs"]
            if obs.get("measured_channels") is None:
                obs.pop("measured_channels", None)
            if obs.get("measured_latent") is None:
                obs.pop("measured_latent", None)
    for result in data["results"]:
        if result["log_margin"] == math.inf:
            result["log_margin"] = "inf"
        for entity_id, distance in result["candidate_mahalanobis"].items():
            if distance == math.inf:
                result["candidate_mahalanobis"][entity_id] = "inf"
    return data


def _decode_nonnegative(value: Any, name: str) -> float:
    return math.inf if value == "inf" else _number(value, name, 0.0)


def _decode_receipt(data: dict[str, Any]) -> MutationReceipt:
    mutations = []
    for mutation in data["mutations"]:
        params = _decode_gaussians(mutation["params"], (
            "payload_mass", "shell_mass", "content_mass", "friction", "load_limit_n",
            "joint_damping", "container_content_prior", "delta", "set_value",
        ))
        if mutation["op"] == "RECORD_CONTACT_MEASUREMENT":
            obs_dict = _decode_gaussians(
                params["obs"], ("measured_mass", "measured_damping", "measured_friction"),
            )
            if obs_dict.get("measured_channels") is not None:
                obs_dict["measured_channels"] = {
                    k: Gaussian1D(**v) for k, v in obs_dict["measured_channels"].items()
                }
            if obs_dict.get("measured_latent") is not None:
                obs_dict["measured_latent"] = GaussianDiag(**obs_dict["measured_latent"])
            params["obs"] = ContactObservation(**obs_dict)
        mutations.append(CausalMutation(**(mutation | {"params": params})))
    results = []
    for serialized in data["results"]:
        result = RelocalizationResult(**serialized)
        if result.status not in ("ACCEPTED", "AMBIGUOUS", "STALE_MEMORY_CONFLICT", "DIRECT_UPDATED"):
            raise PhysMemError("Invalid relocalization status")
        _string(result.track_id, "track_id")
        if result.matched_entity_id is not None:
            _string(result.matched_entity_id, "matched_entity_id")
        result.top_prob = _number(result.top_prob, "top_prob", 0.0, 1.0)
        result.log_margin = _decode_nonnegative(result.log_margin, "log_margin")
        result.candidate_mahalanobis = {
            entity_id: _decode_nonnegative(distance, "Mahalanobis distance")
            for entity_id, distance in result.candidate_mahalanobis.items()
        }
        _strings(result.vetoed_entity_ids, "vetoed_entity_ids")
        for track_id, entity_id in result.resolved_other_tracks.items():
            _string(track_id, "resolved track_id")
            _string(entity_id, "resolved entity_id")
        _boolean(result.stale_override_triggered, "stale_override_triggered")
        if result.conflict_attribution not in ("none", "confident_in_place", "ambiguous_in_place", "ambiguous_detached"):
            raise PhysMemError("Invalid conflict_attribution")
        if result.detached_entity_id is not None:
            _string(result.detached_entity_id, "detached_entity_id")
        results.append(result)
    _integer(data["seq"], "seq", 1)
    _strings(data["touched_entities"], "touched_entities")
    return MutationReceipt(**(data | {"mutations": mutations, "results": results}))


class PhysMemoryStore:
    """Transactional store. Ungrouped tracks use their entity IDs."""

    def __init__(
        self, entities: Sequence[PhysicalEntity] = (), aliasing_groups: Sequence[AliasingGroupBelief] = (),
    ) -> None:
        self._lock = RLock()
        self._state = _State()
        for entity in entities:
            self._state.register_entity(entity)
        for group in aliasing_groups:
            self._state.register_group(group)
        self._snapshots = [self._state]
        self._audit_log: list[MutationReceipt] = []
        self._rollback_epoch = 0
        self._applying = False

    @property
    def seq(self) -> int:
        with self._lock:
            return len(self._audit_log)

    @property
    def audit_log(self) -> list[MutationReceipt]:
        with self._lock:
            return deepcopy(self._audit_log)

    @property
    def entities(self) -> dict[str, PhysicalEntity]:
        with self._lock:
            return deepcopy(self._state.entities)

    @property
    def aliasing_groups(self) -> dict[str, AliasingGroupBelief]:
        with self._lock:
            return deepcopy(self._state.groups)

    def get_entity(self, entity_id: str) -> PhysicalEntity:
        with self._lock:
            return deepcopy(self._state.entity(entity_id))

    def get_aliasing_group(self, alias_group: str) -> AliasingGroupBelief:
        with self._lock:
            return deepcopy(self._state.group(alias_group))

    def marginal_belief(self, track_id: str) -> MarginalPhysicalBelief:
        with self._lock:
            return self._state.marginal(track_id)

    def _check_write(self) -> None:
        if self._applying:
            raise PhysMemError("Cannot modify a store from inside its transaction")

    def _commit(self, state: _State, receipt: MutationReceipt) -> None:
        self._audit_log.append(receipt)
        self._snapshots.append(state)
        self._state = state

    def _register(self, value: PhysicalEntity | AliasingGroupBelief) -> None:
        with self._lock:
            self._check_write()
            stage = deepcopy(self._state)
            if isinstance(value, PhysicalEntity):
                stage.register_entity(value)
                touched = [value.entity_id]
            else:
                stage.register_group(value)
                touched = value.entity_ids.copy()
                for entity_id in touched:
                    stage.entities[entity_id].version += 1 if self._audit_log else 0
            if self._audit_log:
                self._commit(stage, MutationReceipt(len(self._audit_log) + 1, [], touched, []))
            else:
                self._snapshots[0] = self._state = stage

    def register_entity(self, entity: PhysicalEntity) -> None:
        self._register(entity)

    def register_aliasing_group(self, group: AliasingGroupBelief) -> None:
        self._register(group)

    def _apply_batch(
        self, mutations: Sequence[CausalMutation], likelihood_fn: Likelihood | None = None,
    ) -> MutationReceipt:
        with self._lock:
            self._check_write()
            self._applying = True
            try:
                seq = len(self._audit_log) + 1
                stage = deepcopy(self._state)
                batch = deepcopy(list(mutations))
                touched: dict[str, None] = {}
                results: list[RelocalizationResult] = []
                for mutation in batch:
                    if not isinstance(mutation, CausalMutation):
                        raise PhysMemError("Expected a CausalMutation")
                    mutation.__post_init__()
                    if likelihood_fn is None:
                        changed, result = stage.apply(mutation, seq)
                    else:
                        changed, result = stage.contact(**mutation.params, likelihood_fn=likelihood_fn, seq=seq)
                    if result is not None:
                        results.append(result)
                    event = "STALE_MEMORY_CONFLICT" if result and result.stale_override_triggered else mutation.op
                    for entity_id in changed:
                        entity = stage.entities[entity_id]
                        entity.version += 1
                        entity.history_log.append(f"{seq} {event}")
                        touched[entity_id] = None
                receipt = MutationReceipt(seq, batch, list(touched), results)
                response = deepcopy(receipt)
                self._commit(stage, receipt)
                return response
            except PhysMemError:
                raise
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                raise PhysMemError(f"Invalid causal mutation: {exc}") from exc
            finally:
                self._applying = False

    def apply_mutations(self, mutations: Sequence[CausalMutation]) -> MutationReceipt:
        return self._apply_batch(mutations)

    def relocalize_track(
        self, track_id: str, obs: ContactObservation, *, evidence_level: int = 4,
        conflict_mahalanobis_thresh: float = 3.0, min_log_margin: float = 1.5,
        auto_override_on_stale: bool = False,
        stale_override_policy: StaleOverridePolicy = "in_place",
        likelihood_fn: Likelihood | None = None,
    ) -> RelocalizationResult:
        params: dict[str, Any] = {
            "track_id": track_id,
            "obs": obs,
            "evidence_level": evidence_level,
            "conflict_mahalanobis_thresh": conflict_mahalanobis_thresh,
            "min_log_margin": min_log_margin,
            "auto_override_on_stale": auto_override_on_stale,
        }
        if stale_override_policy != "in_place":
            params["stale_override_policy"] = stale_override_policy
        mutation = CausalMutation("RECORD_CONTACT_MEASUREMENT", params)
        return self._apply_batch([mutation], likelihood_fn).results[0]

    def _session_start_index(self) -> int:
        for index in range(len(self._audit_log) - 1, -1, -1):
            if any(m.op == "SESSION_BOUNDARY" for m in self._audit_log[index].mutations):
                return index + 1
        return 0

    def _recent_group_contacts(self, alias_group: str, exclude_track: str) -> list[tuple[str, ContactObservation]]:
        start = self._session_start_index()
        recorded: dict[str, ContactObservation] = {}
        for receipt in self._audit_log[start:]:
            for mutation in receipt.mutations:
                if mutation.op in ("SWAP_OR_OCCLUDE", "PERMUTE_OR_OCCLUDE") and mutation.params.get("alias_group") == alias_group:
                    recorded.clear()
                elif mutation.op == "RECORD_CONTACT_MEASUREMENT":
                    tid = mutation.params.get("track_id")
                    if isinstance(tid, str) and tid != exclude_track and self._state.track_groups.get(tid) == alias_group:
                        obs = mutation.params.get("obs")
                        if isinstance(obs, ContactObservation):
                            recorded[tid] = obs
        return list(recorded.items())

    @staticmethod
    def _best_surviving_distance(result: RelocalizationResult) -> float:
        vetoed = set(result.vetoed_entity_ids)
        surviving = [d for eid, d in result.candidate_mahalanobis.items() if eid not in vetoed]
        return min(surviving) if surviving else math.inf

    @staticmethod
    def _contacts_consistent(
        state: _State,
        contacts: Sequence[tuple[str, ContactObservation]],
        threshold: float,
        likelihood_fn: Likelihood | None,
    ) -> bool:
        for tid, prior_obs in contacts:
            grp = state.track_group(tid)
            if grp is None:
                ent = state.direct_entity(tid)
                _, dist = _score_contact(ent, prior_obs, likelihood_fn)
                if dist > threshold:
                    return False
                continue
            row = grp.track_ids.index(tid)
            mat = grp.association_matrix()[row]
            supported = [
                _score_contact(state.entities[eid], prior_obs, likelihood_fn)[1]
                for eid, weight in zip(grp.entity_ids, mat, strict=True)
                if weight > 1e-6
            ]
            if not supported or min(supported) > threshold:
                return False
        return True

    def reconcile_contact_conflict(
        self,
        track_id: str,
        obs: ContactObservation,
        *,
        evidence_level: int = 4,
        conflict_mahalanobis_thresh: float = 3.0,
        min_log_margin: float = 1.5,
        recover_mahalanobis_thresh: float = 2.8,
        lookback_steps: int = 8,
        suspect_actors: Sequence[str] | None = None,
        stale_override_policy: StaleOverridePolicy = "detach_on_ambiguous",
        auto_override_on_stale: bool = True,
        likelihood_fn: Likelihood | None = None,
    ) -> ReconciliationResult:
        """Diagnose contact conflicts via counterfactual missed-swap and VLM-event rollback."""
        _integer(lookback_steps, "lookback_steps", 0)
        recover_thresh = _number(recover_mahalanobis_thresh, "recover_mahalanobis_thresh", 0.0)
        conflict_thresh = _number(conflict_mahalanobis_thresh, "conflict_mahalanobis_thresh", 0.0)
        suspect_actor_set = set(suspect_actors) if suspect_actors is not None else None
        rollback_ops = {
            "FILL", "REMOVE", "POUR", "LOAD_DRAWER", "UNLOAD_DRAWER",
            "OBSERVE_VISUAL_PRIOR", "SWAP_OR_OCCLUDE", "PERMUTE_OR_OCCLUDE",
            "SHIFT_CHANNEL", "COMPOSE_LINK", "DECOMPOSE_LINK", "TRANSFER_CHANNEL",
        }

        with self._lock:
            self._check_write()
            trial_state = deepcopy(self._state)
            _, probe_result = trial_state.contact(
                track_id=track_id, obs=obs, evidence_level=evidence_level,
                conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                auto_override_on_stale=False, likelihood_fn=likelihood_fn, seq=len(self._audit_log) + 1,
            )
            direct_conflict = (
                probe_result.status == "DIRECT_UPDATED"
                and bool(probe_result.vetoed_entity_ids)
            )
            if probe_result.status != "STALE_MEMORY_CONFLICT" and not direct_conflict:
                committed = self.relocalize_track(
                    track_id, obs, evidence_level=evidence_level,
                    conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                    auto_override_on_stale=False, likelihood_fn=likelihood_fn,
                )
                return ReconciliationResult("CONSISTENT", committed)

            candidate_distances: dict[str, float] = {}
            group = self._state.track_group(track_id)
            prior_contacts = self._recent_group_contacts(group.alias_group, track_id) if group is not None else []
            direct_prior_entity = (
                group.entity_ids[int(group.association_matrix()[group.track_ids.index(track_id)].argmax())]
                if group is not None else self._state.direct_entity(track_id).entity_id
            )

            # Hypothesis A: missed occlusion / swap within the aliasing group.
            best_swap_dist = math.inf
            swap_valid = False
            if group is not None and len(group.entity_ids) >= 2:
                swap_stage = deepcopy(self._state)
                swap_stage.apply(
                    CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": group.alias_group, "track_confidence": 0.0}),
                    len(self._audit_log) + 1,
                )
                _, swap_res = swap_stage.contact(
                    track_id=track_id, obs=obs, evidence_level=evidence_level,
                    conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                    auto_override_on_stale=False, likelihood_fn=likelihood_fn, seq=len(self._audit_log) + 2,
                )
                if swap_res.status in ("ACCEPTED", "AMBIGUOUS"):
                    d_swap = self._best_surviving_distance(swap_res)
                    candidate_distances["missed_swap"] = d_swap
                    if d_swap <= recover_thresh and self._contacts_consistent(
                        swap_stage, prior_contacts, conflict_thresh, likelihood_fn,
                    ):
                        best_swap_dist = d_swap
                        swap_valid = True

            # Hypothesis B: single-receipt excision of a recent suspect VLM/unverified causal event.
            start_idx = max(self._session_start_index(), len(self._audit_log) - lookback_steps)
            best_rb: tuple[float, int, int, str, bool, list[int]] | None = None
            for idx in range(len(self._audit_log) - 1, start_idx - 1, -1):
                receipt = self._audit_log[idx]
                suspect_muts = [
                    m for m in receipt.mutations
                    if m.op in rollback_ops and (
                        (m.actor in suspect_actor_set) if suspect_actor_set is not None
                        else (m.actor != "system" or m.confidence < 1.0)
                    )
                ]
                if not suspect_muts:
                    continue
                rb_stage = deepcopy(self._snapshots[receipt.seq - 1])
                replayed_seqs: list[int] = []
                replay_failed = False
                for follow in self._audit_log[idx + 1:]:
                    if not follow.mutations:
                        # Skip pure registration receipts only if impossible; re-register entities/groups from snapshot diff.
                        for eid in follow.touched_entities:
                            if eid in self._snapshots[follow.seq].entities and eid not in rb_stage.entities:
                                rb_stage.register_entity(self._snapshots[follow.seq].entities[eid], restoring=True)
                        for gname, grp in self._snapshots[follow.seq].groups.items():
                            if gname not in rb_stage.groups:
                                rb_stage.register_group(grp)
                        replayed_seqs.append(follow.seq)
                        continue
                    try:
                        for mut in follow.mutations:
                            _, f_res = rb_stage.apply(mut, follow.seq)
                            if mut.op == "RECORD_CONTACT_MEASUREMENT" and f_res is not None:
                                if f_res.status == "STALE_MEMORY_CONFLICT" or (
                                    f_res.status == "DIRECT_UPDATED" and bool(f_res.vetoed_entity_ids)
                                ):
                                    replay_failed = True
                                    break
                        if replay_failed:
                            break
                        replayed_seqs.append(follow.seq)
                    except PhysMemError:
                        # Dependent mutation on dropped receipt cannot replay; if it was a contact, reject hypothesis.
                        if any(m.op == "RECORD_CONTACT_MEASUREMENT" for m in follow.mutations):
                            replay_failed = True
                            break
                if replay_failed:
                    continue
                try:
                    _, rb_res = rb_stage.contact(
                        track_id=track_id, obs=obs, evidence_level=evidence_level,
                        conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                        auto_override_on_stale=False, likelihood_fn=likelihood_fn, seq=len(self._audit_log) + 1,
                    )
                except PhysMemError:
                    continue
                if rb_res.status in ("ACCEPTED", "AMBIGUOUS", "DIRECT_UPDATED"):
                    if rb_res.status == "DIRECT_UPDATED" and rb_res.vetoed_entity_ids:
                        continue
                    d_rb = self._best_surviving_distance(rb_res)
                    label = f"rollback_seq_{receipt.seq}_{suspect_muts[0].op}"
                    candidate_distances[label] = d_rb
                    if d_rb <= recover_thresh:
                        low_conf_direct = (
                            direct_prior_entity in receipt.touched_entities
                            and any(m.confidence < 0.85 for m in suspect_muts)
                        )
                        cand_tuple = (
                            d_rb, -int(low_conf_direct), -receipt.seq,
                            suspect_muts[0].op, low_conf_direct, replayed_seqs,
                        )
                        if best_rb is None or cand_tuple < best_rb:
                            best_rb = cand_tuple

            # Choose winning counterfactual diagnosis.
            use_rollback = False
            use_swap = False
            if swap_valid and best_rb is not None:
                d_rb, _, _, _, low_conf_direct, _ = best_rb
                if d_rb + 0.25 < best_swap_dist or (abs(d_rb - best_swap_dist) <= 0.25 and low_conf_direct):
                    use_rollback = True
                else:
                    use_swap = True
            elif swap_valid:
                use_swap = True
            elif best_rb is not None:
                use_rollback = True

            if use_swap and group is not None:
                self.apply_mutations([
                    CausalMutation("SWAP_OR_OCCLUDE", {"alias_group": group.alias_group, "track_confidence": 0.0}),
                ])
                committed = self.relocalize_track(
                    track_id, obs, evidence_level=evidence_level,
                    conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                    auto_override_on_stale=False, likelihood_fn=likelihood_fn,
                )
                return ReconciliationResult(
                    "MISSED_SWAP_RECOVERED", committed,
                    injected_swap_group=group.alias_group,
                    candidate_distances=candidate_distances,
                )

            if use_rollback and best_rb is not None:
                _, _, neg_seq, dropped_op, _, replay_targets = best_rb
                target_seq = -neg_seq
                tail_receipts = [deepcopy(self._audit_log[s - 1]) for s in replay_targets]
                tail_snapshots = {s: deepcopy(self._snapshots[s]) for s in replay_targets}
                self.rollback_to(target_seq - 1)
                applied_seqs: list[int] = []
                for follow in tail_receipts:
                    if not follow.mutations:
                        snap = tail_snapshots[follow.seq]
                        for eid in follow.touched_entities:
                            if eid in snap.entities and eid not in self._state.entities:
                                self.register_entity(snap.entities[eid])
                        for gname, grp in snap.groups.items():
                            if gname not in self._state.groups:
                                self.register_aliasing_group(grp)
                        applied_seqs.append(follow.seq)
                        continue
                    try:
                        self.apply_mutations(follow.mutations)
                        applied_seqs.append(follow.seq)
                    except PhysMemError:
                        continue
                committed = self.relocalize_track(
                    track_id, obs, evidence_level=evidence_level,
                    conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                    auto_override_on_stale=False, likelihood_fn=likelihood_fn,
                )
                return ReconciliationResult(
                    "FALSE_VLM_EVENT_ROLLED_BACK", committed,
                    rolled_back_seq=target_seq,
                    dropped_mutation_op=dropped_op,
                    replayed_seqs=applied_seqs,
                    candidate_distances=candidate_distances,
                )

            # Hypothesis C: genuine unobserved world mutation (e.g., A3 secret refill).
            committed = self.relocalize_track(
                track_id, obs, evidence_level=evidence_level,
                conflict_mahalanobis_thresh=conflict_thresh, min_log_margin=min_log_margin,
                auto_override_on_stale=auto_override_on_stale,
                stale_override_policy=stale_override_policy,
                likelihood_fn=likelihood_fn,
            )
            return ReconciliationResult(
                "WORLD_MUTATION_OVERRIDDEN" if committed.stale_override_triggered else "UNRESOLVED_CONFLICT",
                committed,
                candidate_distances=candidate_distances,
            )

    def rollback_to(self, seq: int) -> None:
        """Restore a committed snapshot and discard its descendants."""
        with self._lock:
            self._check_write()
            _integer(seq, "seq", 0, len(self._audit_log))
            if seq != len(self._audit_log):
                self._state = self._snapshots[seq]
                del self._snapshots[seq + 1:]
                del self._audit_log[seq:]
                # A new commit can reuse entity versions from the discarded branch.
                self._rollback_epoch += 1

    def save_json(self, path: str | Path) -> None:
        tmp: str | None = None
        try:
            target = Path(path)
            with self._lock:
                uses_v3 = any(
                    any(
                        ent.intrinsic_channels or ent.extrinsic_channels or ent.channel_decays
                        or ent.channel_couplings or ent.latent_signature is not None
                        for ent in state.entities.values()
                    )
                    for state in self._snapshots
                )
                uses_v2 = any(
                    any(g.inference_mode == "sinkhorn" for g in state.groups.values()) or bool(state.track_aliases)
                    for state in self._snapshots
                )
                schema_version = 3 if uses_v3 else (2 if uses_v2 else 1)
                data = {
                    "schema_version": schema_version,
                    "seq": len(self._audit_log),
                    "snapshots": [_encode_state(state) for state in self._snapshots],
                    "audit_log": [_encode_receipt(receipt) for receipt in self._audit_log],
                }
            fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, target)
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise PhysMemError(f"Could not save PhysMem snapshot: {exc}") from exc
        finally:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)

    @classmethod
    def load_json(cls, path: str | Path) -> PhysMemoryStore:
        try:
            with Path(path).open(encoding="utf-8") as stream:
                data = json.load(stream)
            _integer(data["schema_version"], "schema_version", 1, 3)
            seq = data["seq"]
            _integer(seq, "seq", 0)
            if len(data["snapshots"]) != seq + 1 or len(data["audit_log"]) != seq:
                raise PhysMemError("Snapshot count does not match the audit sequence")
            store = cls()
            store._snapshots = [_decode_state(state) for state in data["snapshots"]]
            store._audit_log = [_decode_receipt(receipt) for receipt in data["audit_log"]]
            if any(receipt.seq != index for index, receipt in enumerate(store._audit_log, 1)):
                raise PhysMemError("Nonconsecutive audit sequence")
            store._state = store._snapshots[-1]
            return store
        except PhysMemError:
            raise
        except (OSError, TypeError, ValueError, OverflowError, KeyError, AttributeError) as exc:
            raise PhysMemError(f"Could not load PhysMem snapshot: {exc}") from exc

    def get_vlm_cards(
        self, track_ids: Sequence[str] | None = None, *, include_multimodal: bool = False,
        profile: DomainProfile | None = None,
    ) -> list[dict[str, Any]]:
        _boolean(include_multimodal, "include_multimodal")
        if profile is not None and not isinstance(profile, DomainProfile):
            raise PhysMemError("profile must be a DomainProfile")
        with self._lock:
            state = self._state
            if track_ids is None:
                grouped_entities = {entity_id for group in state.groups.values() for entity_id in group.entity_ids}
                aliased_entities = set(state.track_aliases.values())
                visible_group_tracks = [t for t in state.track_groups if not t.startswith("__ghost_")]
                standalone = (
                    entity_id for entity_id in state.entities
                    if entity_id not in grouped_entities and entity_id not in aliased_entities
                )
                track_ids = [*visible_group_tracks, *state.track_aliases, *standalone]
            cards = []
            for track_id in track_ids:
                belief = state.marginal(track_id)
                primary = belief.channel_belief(profile.primary_channel) if profile is not None else belief.mass
                if primary is None:
                    primary = belief.mass
                if profile is None:
                    if primary.std < 0.10:
                        uncertainty_tier = "LOW"
                    elif primary.std < 0.22:
                        uncertainty_tier = "MEDIUM"
                    else:
                        uncertainty_tier = "HIGH"
                    primary_tier = _mass_tier(primary.mean)
                else:
                    uncertainty_tier = profile.uncertainty_tier_for(primary.std)
                    primary_tier = profile.tier_for(primary.mean)
                card: dict[str, Any] = {
                    "track_id": track_id,
                    "alias_group": belief.alias_group,
                    "mass_tier": primary_tier,
                    "uncertainty_tier": uncertainty_tier,
                    "spill_hazard": round(belief.spill_hazard, 3),
                    "is_ambiguous": belief.is_ambiguous,
                    "delta_event": state.delta_descriptions(belief),
                }
                if profile is not None:
                    card["domain_profile"] = profile.name
                    card["primary_channel"] = profile.primary_channel
                    card["primary_tier"] = primary_tier
                    if belief.channels:
                        card["channels"] = {
                            ch: {"mean": round(val.mean, 4), "std": round(val.std, 4)}
                            for ch, val in belief.channels.items()
                        }
                    if belief.latent_mean is not None:
                        card["latent_dim"] = len(belief.latent_mean)
                if include_multimodal:
                    card["is_multimodal"] = belief.is_multimodal
                    card["mass_modes"] = [
                        {
                            "entity_id": eid,
                            "weight": round(weight, 4),
                            "mean_kg": round(state.entities[eid].effective_mass.mean, 4),
                            "std_kg": round(state.entities[eid].effective_mass.std, 4),
                        }
                        for eid, weight in belief.entity_probs.items()
                        if weight > 0.0
                    ]
                cards.append(card)
            return cards

    def export_dual_format_vla(
        self, track_id: str, *, safe_mode: bool = False, profile: DomainProfile | None = None,
    ) -> dict[str, Any]:
        _boolean(safe_mode, "safe_mode")
        if profile is not None and not isinstance(profile, DomainProfile):
            raise PhysMemError("profile must be a DomainProfile")
        with self._lock:
            belief = self._state.marginal(track_id)
            constraints = ", ".join(self._state.delta_descriptions(belief)) or "none"
            level = min(
                self._state.entities[entity_id].evidence_level
                for entity_id, probability in belief.entity_probs.items() if probability > 0.0
            )
            primary_name = profile.primary_channel if profile is not None else "mass"
            mass_modes = [
                {
                    "entity_id": eid,
                    "weight": round(weight, 4),
                    "mean_kg": round(self._state.entities[eid].effective_mass.mean, 4),
                    "std_kg": round(self._state.entities[eid].effective_mass.std, 4),
                }
                for eid, weight in belief.entity_probs.items()
                if weight > 0.0
            ]
        primary = belief.channel_belief(primary_name) or belief.mass
        primary_mix = belief.channel_mixture(primary_name) or GaussianMixture1D(((1.0, primary),))
        events = belief.active_delta_events
        hazard_tags = profile.hazard_tags if profile is not None else ("tilt", "fragile")
        prereq_tags = profile.prereq_tags if profile is not None else ("latch",)
        probe_thresh = profile.probe_sigma_thresh if profile is not None else 0.18
        has_tilt = belief.spill_hazard >= 0.35 or any(
            any(tag in event for tag in hazard_tags) for event in events
        )
        has_latch = any(any(tag in event for tag in prereq_tags) for event in events)
        if events:
            execution_mode = "RESOLVE_DELTA"
        elif belief.is_multimodal or belief.is_ambiguous or primary.std > probe_thresh:
            execution_mode = "PROBE_REQUIRED"
        else:
            execution_mode = "DIRECT"

        if profile is None:
            mass = belief.mass
            vector = [
                (mass.mean - 0.10) / 1.35,
                mass.std / 0.50,
                (belief.com_offset_z.mean + 0.35) / 0.75,
                (belief.friction.mean - 0.20) / 0.55,
                float(has_tilt),
                float(has_latch),
            ]
            safe_probe_params = {
                "grip_effort_norm": 0.22,
                "lift_height_m": 0.015,
                "max_force_n": 6.5,
            }
            grip_effort = 0.16 + 0.80 * (mass.mean - 0.12) / 1.25
            clamped_grip = (
                safe_probe_params["grip_effort_norm"]
                if (safe_mode and execution_mode == "PROBE_REQUIRED")
                else round(min(0.95, max(0.15, grip_effort)), 3)
            )
            structured_text = (
                f"[{track_id}] tier={_mass_tier(mass.mean)} "
                f"(m={mass.mean:.2f}+/-{mass.std:.2f}kg, mu={belief.friction.mean:.2f}), "
                f"level=L{level}, delta_event=[{constraints}]"
            )
        else:
            lo, hi = profile.channel_ranges.get(primary_name, (0.0, max(profile.tier_thresholds[1] * 1.5, 1.0)))
            span = max(hi - lo, 1e-6)
            norm_mean = (primary.mean - lo) / span
            norm_std = primary.std / span
            vector = [
                norm_mean,
                norm_std,
                (belief.com_offset_z.mean + 0.35) / 0.75,
                (belief.friction.mean - 0.20) / 0.55,
                float(has_tilt),
                float(has_latch),
            ]
            safe_probe_params = {
                "grip_effort_norm": profile.safe_probe_effort,
                "lift_height_m": 0.015,
                "max_force_n": profile.safe_probe_force_n,
            }
            grip_effort = 0.15 + 0.80 * min(1.0, max(0.0, norm_mean))
            clamped_grip = (
                profile.safe_probe_effort
                if (safe_mode and execution_mode == "PROBE_REQUIRED")
                else round(min(0.95, max(0.15, grip_effort)), 3)
            )
            structured_text = (
                f"[{track_id}] profile={profile.name} {primary_name}_tier={profile.tier_for(primary.mean)} "
                f"({primary_name}={primary.mean:.3f}+/-{primary.std:.3f}), "
                f"level=L{level}, delta_event=[{constraints}]"
            )

        out: dict[str, Any] = {
            "structured_text": structured_text,
            "normalized_vector": [round(min(1.0, max(0.0, value)), 4) for value in vector],
            "skill_params": {
                "grip_effort_norm": clamped_grip,
                "max_tilt_deg": 10.0 if has_tilt else 35.0,
                "unlock_latch_first": has_latch,
            },
            "execution_mode": execution_mode,
            "mass_modes": mass_modes,
            "risk_quantiles_kg": {
                "q05": round(primary_mix.quantile(0.05), 4),
                "q50": round(primary_mix.quantile(0.50), 4),
                "q95": round(primary_mix.quantile(0.95), 4),
            },
            "safe_probe_params": safe_probe_params,
        }
        if belief.channels:
            out["open_channels"] = {
                ch: {"mean": round(v.mean, 4), "std": round(v.std, 4)}
                for ch, v in belief.channels.items()
            }
        if belief.latent_mean is not None:
            out["latent_mean"] = [round(v, 4) for v in belief.latent_mean]
        return out


VerdictStatus = Literal["VALID", "INVALID", "UNCERTAIN"]
WakeupTrigger = Literal[
    "SILENT_COMMITTED_EXEC", "STAGE_BOUNDARY", "ALIASING_SPIKE",
    "EXPECTATION_VIOLATION", "CAUSAL_EVENT_COMMIT",
]


@dataclass
class PreconditionVerdict:
    name: str
    status: VerdictStatus
    probability: float
    reason: str
    recomputed: bool
    dep_versions: dict[str, int]


@dataclass(frozen=True)
class _Precondition:
    tracks: tuple[str, ...]
    evaluate: Callable[..., tuple[VerdictStatus, float, str]]


class PreconditionEngine:
    """Evaluate and cache preconditions against the current store snapshot."""

    def __init__(self, store: PhysMemoryStore) -> None:
        self._store = store
        self._rules: dict[str, _Precondition] = {}
        self._cache: dict[str, tuple[int, PreconditionVerdict]] = {}
        self.cache_hits = 0
        self.recomputations = 0

    def _register(self, name: str, rule: _Precondition) -> None:
        _string(name, "name")
        for track_id in rule.tracks:
            _string(track_id, "track_id")
        with self._store._lock:
            self._rules[name] = rule
            self._cache.pop(name, None)

    def register_predicate(
        self,
        name: str,
        tracks: Sequence[str],
        predicate_fn: Callable[..., tuple[VerdictStatus, float, str]],
    ) -> None:
        """Register an arbitrary domain-agnostic safety/feasibility predicate with O(1) caching."""
        if isinstance(tracks, str) or not isinstance(tracks, Sequence) or not tracks:
            raise PhysMemError("tracks must be a nonempty sequence of track IDs")
        if not callable(predicate_fn):
            raise PhysMemError("predicate_fn must be callable")
        self._register(name, _Precondition(tuple(tracks), predicate_fn))

    def register_channel_limit(
        self,
        name: str,
        subject_track: str,
        channel: str,
        limit: str | Gaussian1D,
        *,
        limit_channel: str | None = None,
        scale: float = 1.0,
        alpha: float = 0.05,
        upper_bound: bool = True,
    ) -> None:
        """General probabilistic inequality check on any open-vocabulary channel."""
        _string(channel, "channel")
        scale = _number(scale, "scale")
        alpha = _number(alpha, "alpha", 0.0, 0.5)
        _boolean(upper_bound, "upper_bound")
        if alpha == 0.5 or scale == 0.0:
            raise PhysMemError("Channel limit checks require alpha < 0.5 and nonzero scale")

        if isinstance(limit, Gaussian1D):
            fixed_limit = _gaussian(limit, "limit")
            tracks: tuple[str, ...] = (subject_track,)

            def evaluate(subject: MarginalPhysicalBelief) -> tuple[VerdictStatus, float, str]:
                mix = subject.channel_mixture(channel)
                if mix is None:
                    return "UNCERTAIN", 0.5, f"channel {channel!r} unavailable"
                scaled = mix.scale(scale)
                prob = scaled.prob_leq(fixed_limit) if upper_bound else 1.0 - scaled.prob_leq(fixed_limit)
                if prob >= 1.0 - alpha:
                    return "VALID", prob, f"{channel} within safe bound"
                if prob <= alpha:
                    return "INVALID", prob, f"{channel} violates safe bound"
                return "UNCERTAIN", prob, f"{channel} margin is uncertain"

            self._register(name, _Precondition(tracks, evaluate))
        else:
            _string(limit, "limit track")
            target_ch = channel if limit_channel is None else limit_channel
            _string(target_ch, "limit_channel")
            tracks = (subject_track, limit)

            def evaluate_pair(
                subject: MarginalPhysicalBelief, bound: MarginalPhysicalBelief,
            ) -> tuple[VerdictStatus, float, str]:
                mix = subject.channel_mixture(channel)
                lim_mix = bound.channel_mixture(target_ch)
                if mix is None or lim_mix is None:
                    return "UNCERTAIN", 0.5, f"channel {channel!r}/{target_ch!r} unavailable"
                scaled = mix.scale(scale)
                prob = scaled.prob_leq(lim_mix) if upper_bound else 1.0 - scaled.prob_leq(lim_mix)
                if prob >= 1.0 - alpha:
                    return "VALID", prob, f"{channel} within {target_ch} bound"
                if prob <= alpha:
                    return "INVALID", prob, f"{channel} violates {target_ch} bound"
                return "UNCERTAIN", prob, f"{channel} margin to {target_ch} is uncertain"

            self._register(name, _Precondition(tracks, evaluate_pair))

    def register_stack_safe(
        self, name: str, top_track: str, bottom_track: str, alpha: float = 0.05, gravity: float = 9.81,
    ) -> None:
        alpha = _number(alpha, "alpha", 0.0, 0.5)
        gravity = _number(gravity, "gravity", 0.0)
        if alpha == 0.5 or gravity == 0.0:
            raise PhysMemError("Stack checks require alpha < 0.5 and positive gravity")

        def evaluate(top: MarginalPhysicalBelief, bottom: MarginalPhysicalBelief) -> tuple[VerdictStatus, float, str]:
            top_mix = top.mass_mixture or GaussianMixture1D(((1.0, top.mass),))
            bottom_mix = bottom.load_limit_mixture or GaussianMixture1D(((1.0, bottom.load_limit_n),))
            probability = top_mix.scale(gravity).prob_leq(bottom_mix)
            if probability >= 1.0 - alpha:
                return "VALID", probability, "load within safe limit"
            if probability <= alpha:
                return "INVALID", probability, "load exceeds safe limit"
            return "UNCERTAIN", probability, "margin to load limit is uncertain"

        self._register(name, _Precondition((top_track, bottom_track), evaluate))

    def register_action_safe(
        self, name: str, track_id: str, sigma_mass_thresh: float = 0.18,
        irrev_risk_thresh: float = 0.25,
        irrev_risk_fn: Callable[[MarginalPhysicalBelief], float] | None = None,
        *,
        reject_multimodal: bool = True,
        channel_sigma_thresholds: Mapping[str, float] | None = None,
        latent_aliasing_thresh: float | None = None,
    ) -> None:
        sigma_threshold = _number(sigma_mass_thresh, "sigma_mass_thresh", 0.0)
        risk_threshold = _number(irrev_risk_thresh, "irrev_risk_thresh", 0.0, 1.0)
        _boolean(reject_multimodal, "reject_multimodal")
        ch_thresholds: dict[str, float] = {}
        if channel_sigma_thresholds is not None:
            for ch, thresh in channel_sigma_thresholds.items():
                _string(ch, "channel_sigma_thresholds key")
                ch_thresholds[ch] = _number(thresh, f"sigma threshold for {ch!r}", 0.0)
        lat_thresh = (
            None if latent_aliasing_thresh is None
            else _number(latent_aliasing_thresh, "latent_aliasing_thresh", 0.0)
        )
        if irrev_risk_fn is not None and not callable(irrev_risk_fn):
            raise PhysMemError("irrev_risk_fn must be callable")

        def evaluate(belief: MarginalPhysicalBelief) -> tuple[VerdictStatus, float, str]:
            if belief.active_delta_events:
                return "INVALID", 0.0, f"active delta events: {', '.join(belief.active_delta_events)}"
            risk = belief.spill_hazard
            if irrev_risk_fn is not None:
                risk = max(risk, _number(irrev_risk_fn(belief), "irreversible risk", 0.0, 1.0))
            if reject_multimodal and belief.is_multimodal:
                return "UNCERTAIN", 1.0 - risk, "multimodal identity belief requires probing"
            if ch_thresholds:
                for ch, thresh in ch_thresholds.items():
                    val = belief.channel_belief(ch)
                    if val is None or val.std > thresh:
                        return "UNCERTAIN", 1.0 - risk, f"channel {ch!r} uncertainty exceeds threshold"
            elif belief.mass.std > sigma_threshold:
                return "UNCERTAIN", 1.0 - risk, "mass uncertainty exceeds threshold"
            if lat_thresh is not None and belief.latent_std_aliasing is not None:
                if math.hypot(*belief.latent_std_aliasing) > lat_thresh:
                    return "UNCERTAIN", 1.0 - risk, "latent aliasing uncertainty exceeds threshold"
            if risk > risk_threshold:
                return "UNCERTAIN", 1.0 - risk, "irreversible risk exceeds threshold"
            return "VALID", 1.0 - risk, "uncertainty and irreversible risk within thresholds"

        self._register(name, _Precondition((track_id,), evaluate))

    def evaluate(self, name: str) -> PreconditionVerdict:
        _string(name, "name")
        with self._store._lock:
            if name not in self._rules:
                raise PhysMemError(f"Unknown precondition {name!r}")
            rule = self._rules[name]
            state = self._store._state
            epoch = self._store._rollback_epoch
            versions: dict[str, int] = {}
            for track_id in rule.tracks:
                group = state.track_group(track_id)
                if group is None:
                    ent = state.direct_entity(track_id)
                    versions[ent.entity_id] = ent.version
                else:
                    for entity_id in group.entity_ids:
                        versions[entity_id] = state.entities[entity_id].version
            cached = self._cache.get(name)
            if cached is not None and cached[0] == epoch and cached[1].dep_versions == versions:
                self.cache_hits += 1
                return replace(cached[1], recomputed=False, dep_versions=versions)
            status, probability, reason = rule.evaluate(*(state.marginal(track) for track in rule.tracks))
            verdict = PreconditionVerdict(name, status, probability, reason, True, versions)
            self._cache[name] = (epoch, verdict)
            self.recomputations += 1
            return replace(verdict, dep_versions=versions.copy())

    @staticmethod
    def evaluate_wakeup(
        *, stage_boundary: bool = False, aliasing_spike: bool = False,
        expectation_violation: bool = False, causal_event_commit: bool = False,
    ) -> WakeupTrigger:
        """Return the first active trigger in stage/aliasing/expectation/causal order."""
        triggers: tuple[tuple[bool, WakeupTrigger], ...] = (
            (stage_boundary, "STAGE_BOUNDARY"),
            (aliasing_spike, "ALIASING_SPIKE"),
            (expectation_violation, "EXPECTATION_VIOLATION"),
            (causal_event_commit, "CAUSAL_EVENT_COMMIT"),
        )
        for flag, trigger in triggers:
            if _boolean(flag, trigger):
                return trigger
        return "SILENT_COMMITTED_EXEC"



