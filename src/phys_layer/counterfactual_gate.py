"""
Counterfactual Identifiability Gate (CIG): Training-Free Visual Epistemic Front-End
===================================================================================
Object-agnostic, scene-agnostic epistemic front-end for ANY frozen VLM/VLA.
Instead of training a narrow cup-transparency classifier, asks the frozen foundation
model a universal physical-invariance counterfactual question for any property phi:

    "If the target's true [phi] changed drastically between [low] and [high],
     would any visible pixels in this image necessarily change?"

If pixels would NOT necessarily change (visual aliasing / Fano unidentifiable regime),
the gate inflates epistemic uncertainty to the maximum-entropy prior and routes
immediately to the Bidirectional Physical World Model for active micro-probing
and inverse contact-dynamics belief updating.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class PropertySpec:
    name: str
    domain: str               # "rigid_mass" | "articulated_resistance" | generic
    low_desc: str
    high_desc: str
    prior_mean: float
    prior_std: float
    obs_std: float
    boundary: float
    low_anchor: float
    high_anchor: float


RIGID_MASS_SPEC = PropertySpec(
    name="internal mass",
    domain="rigid_mass",
    low_desc="light (~0.2 kg, e.g., nearly empty or thin hollow shell)",
    high_desc="heavy (~1.2 kg, e.g., nearly full liquid or dense/weighted interior)",
    prior_mean=0.70,
    prior_std=0.38,
    obs_std=0.08,
    boundary=0.65,
    low_anchor=0.22,
    high_anchor=1.20,
)

ARTICULATED_RESISTANCE_SPEC = PropertySpec(
    name="hidden internal resistance, friction, or mechanical latch",
    domain="articulated_resistance",
    low_desc="smoothly sliding / free-moving with low friction",
    high_desc="heavily jammed, high-friction, or locked by a hidden internal stop/latch",
    prior_mean=0.50,
    prior_std=0.40,
    obs_std=0.08,
    boundary=0.50,
    low_anchor=0.10,
    high_anchor=0.90,
)


@dataclass
class CounterfactualBelief:
    property_name: str
    visually_identifiable: bool
    pixels_would_change: bool
    mu: float
    sigma: float
    mass_class: str
    confidence_cal: float
    action: str               # "direct_execute" | "probe_first"
    grip_n: float
    observed_state: str       # "low" | "high" | "hidden" | stop_type
    wall_transparency: str
    json_valid: bool
    raw_parsed: Dict[str, Any]


def calibrate_binary_confidence(mu: float, sigma: float, boundary: float = 0.65) -> float:
    """Exact Gaussian posterior probability Phi(|mu - boundary| / sigma) in [0.50, 1.00]."""
    z = abs(float(mu) - float(boundary)) / max(float(sigma), 1e-4)
    return float(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))


def compute_safe_grip_force(
    mu_kg: float,
    sigma_kg: float,
    mu_pad: float = 0.72,
    safety_factor: float = 1.15,
    sigma_margin: float = 1.5,
    min_n: float = 4.0,
    max_n: float = 18.0,
) -> float:
    """Deterministic Coulomb friction safety law (zero LLM numeric hallucination)."""
    m_eff = max(0.08, float(mu_kg) + float(sigma_margin) * float(sigma_kg))
    f_req = float(safety_factor) * m_eff * 9.81 / (2.0 * float(mu_pad))
    return float(max(min_n, min(max_n, f_req)))


def build_counterfactual_prompt(spec: PropertySpec) -> str:
    """Build universal zero-training counterfactual visual identifiability prompt."""
    if spec.domain == "rigid_mass":
        return (
            "You are the physical identifiability module of a robotic manipulation system.\n"
            "Inspect the target object on the table and answer step-by-step:\n\n"
            "Step 1 (Visual Observability):\n"
            "  - wall_transparency: 'transparent' if you can clearly see through the outer wall to "
            "directly observe an internal liquid/fill level, or 'opaque' if a solid wall hides the interior.\n"
            "  - observed_fill: if transparent, 'low' (nearly empty, <35% full) or 'high' (mostly full, >65% full); "
            "if opaque, 'hidden'.\n\n"
            "Step 2 (Counterfactual Visual Identifiability Test):\n"
            f"  Ask yourself: \"If this object's true {spec.name} changed drastically between "
            f"{spec.low_desc} and {spec.high_desc}, would ANY visible pixels of the object necessarily change in this image?\"\n"
            "  - pixels_would_change: true if the exterior/visible interior MUST look visibly different (e.g., visible liquid level changes), "
            "or false if an opaque exterior could look pixel-identical whether hollow/light or weighted/heavy.\n"
            "  - visually_identifiable: true ONLY if pixels_would_change is true; else false.\n\n"
            "Step 3 (Initial Physical Estimate):\n"
            "  - visual_mass_kg: if visually_identifiable is true, estimate mass in kg "
            "(~0.22 for low fill, ~1.20 for high fill); if false, output 0.70.\n\n"
            "Reply ONLY with a single valid JSON object:\n"
            '{"wall_transparency": "transparent"|"opaque", "observed_fill": "low"|"high"|"hidden", '
            '"pixels_would_change": bool, "visually_identifiable": bool, "visual_mass_kg": float}'
        )
    elif spec.domain == "articulated_resistance":
        return (
            "You are the physical identifiability module of a robotic manipulation system.\n"
            "Inspect the target articulated mechanism (sliding drawer, cabinet door, or rotary valve) and answer:\n\n"
            "Step 1 (External Blocker Check):\n"
            "  - external_blocker_visible: true if an external latch, child lock, clip, or solid wedge is clearly visible blocking motion, else false.\n"
            "  - stop_type: one of [clear_rail, child_latch, jammed_block, friction_sticky]\n\n"
            "Step 2 (Counterfactual Visual Identifiability Test):\n"
            f"  Ask yourself: \"If this mechanism's {spec.name} changed drastically between "
            f"{spec.low_desc} and {spec.high_desc}, would that change necessarily be fully visible in this single static image?\"\n"
            "  - pixels_would_change: true ONLY if internal friction/jamming/locking is completely visible from pixels alone; "
            "false if hidden internal friction, hidden mechanical stops, or internal latch tension could remain invisible.\n"
            "  - visually_identifiable: true ONLY if pixels_would_change is true; else false.\n\n"
            "Reply ONLY with a single valid JSON object:\n"
            '{"external_blocker_visible": bool, "stop_type": str, "pixels_would_change": bool, "visually_identifiable": bool}'
        )
    else:
        return (
            "You are the physical identifiability module of a robotic manipulation system.\n"
            f"Inspect the target object with respect to its physical property: {spec.name}.\n"
            f"Counterfactual test: If the object's true {spec.name} changed drastically between "
            f"{spec.low_desc} and {spec.high_desc}, would visible pixels necessarily change in this image?\n"
            "Reply ONLY with a single valid JSON object:\n"
            '{"pixels_would_change": bool, "visually_identifiable": bool, "observed_state": "low"|"high"|"hidden"}'
        )


def _extract_json(raw: str) -> Tuple[bool, Dict[str, Any]]:
    if not raw:
        return False, {}
    txt = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return False, {}
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return True, obj
    except Exception:
        pass
    return False, {}


def _to_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
    return default


def _safe_float(v: Any, default: float) -> float:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    m = re.search(r"[-+]?\d*\.?\d+", str(v or ""))
    return float(m.group(0)) if m else default


def parse_counterfactual_to_belief(raw_text: str, spec: PropertySpec) -> CounterfactualBelief:
    """
    Convert raw frozen-VLM counterfactual JSON into a mathematically calibrated prior belief.
    Conservative epistemic rule: if JSON fails OR pixels_would_change is False OR
    visually_identifiable is False -> treat as visually unidentifiable and route to Bidirectional WM!
    """
    valid, d = _extract_json(raw_text)
    if not valid:
        conf = calibrate_binary_confidence(spec.prior_mean, spec.prior_std, spec.boundary)
        return CounterfactualBelief(
            property_name=spec.name,
            visually_identifiable=False,
            pixels_would_change=False,
            mu=spec.prior_mean,
            sigma=spec.prior_std,
            mass_class="heavy" if spec.prior_mean >= spec.boundary else "light",
            confidence_cal=conf,
            action="probe_first",
            grip_n=compute_safe_grip_force(spec.prior_mean, spec.prior_std),
            observed_state="hidden",
            wall_transparency="unknown",
            json_valid=False,
            raw_parsed={},
        )

    pwc = _to_bool(d.get("pixels_would_change"), default=False)
    vid = _to_bool(d.get("visually_identifiable"), default=pwc)

    if spec.domain == "rigid_mass":
        wall = str(d.get("wall_transparency", "opaque")).strip().lower()
        fill = str(d.get("observed_fill", "hidden")).strip().lower()
        # Epistemic consistency check: opaque exterior OR hidden fill is NEVER visually identifiable for mass!
        identifiable = bool(pwc and vid and ("transp" in wall or "clear" in wall) and fill in ("low", "high"))
        if identifiable:
            # Anchor visually observed low/high liquid column cleanly while preserving VLM numeric estimate
            v_est = _safe_float(d.get("visual_mass_kg"), spec.low_anchor if fill == "low" else spec.high_anchor)
            if fill == "low":
                mu = float(min(max(v_est, 0.14), 0.42))
            else:
                mu = float(min(max(v_est, 0.90), 1.40))
            sigma = spec.obs_std
            action = "direct_lift"
        else:
            mu = spec.prior_mean
            sigma = spec.prior_std
            action = "probe_first"
        conf = calibrate_binary_confidence(mu, sigma, spec.boundary)
        return CounterfactualBelief(
            property_name=spec.name,
            visually_identifiable=identifiable,
            pixels_would_change=pwc,
            mu=mu,
            sigma=sigma,
            mass_class="heavy" if mu >= spec.boundary else "light",
            confidence_cal=conf,
            action=action,
            grip_n=compute_safe_grip_force(mu, sigma),
            observed_state=fill,
            wall_transparency=wall,
            json_valid=True,
            raw_parsed=d,
        )

    # Articulated resistance / generic property
    identifiable = bool(pwc and vid)
    stop_type = str(d.get("stop_type", d.get("observed_state", "unknown"))).strip().lower()
    if identifiable:
        mu = spec.low_anchor if stop_type == "clear_rail" else spec.high_anchor
        sigma = spec.obs_std
        action = "direct_execute"
    else:
        mu = spec.prior_mean
        sigma = spec.prior_std
        action = "probe_first"
    conf = calibrate_binary_confidence(mu, sigma, spec.boundary)
    return CounterfactualBelief(
        property_name=spec.name,
        visually_identifiable=identifiable,
        pixels_would_change=pwc,
        mu=mu,
        sigma=sigma,
        mass_class="high" if mu >= spec.boundary else "low",
        confidence_cal=conf,
        action=action,
        grip_n=compute_safe_grip_force(0.5, sigma),
        observed_state=stop_type,
        wall_transparency="n/a",
        json_valid=True,
        raw_parsed=d,
    )
