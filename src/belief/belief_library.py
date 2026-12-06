"""Explicit Object-ID Physical Belief Library & Causal Event Propagation.

Maintains per-object physical state:
- Base physical core: (phi_base, sigma_base) = ([mass, com_z_rel, friction], [sigma_m, sigma_cz, sigma_mu])
- Event-driven incremental attributes: delta_event (e.g., 'tilt_limit_10deg', 'mid_stroke_latch_6cm')
- Evidence level tag (Level 1 Visual Prior / Level 2 Event History / Level 3 TTI+VLM / Level 4 Safe Probe)
- Causal event propagation (filling, emptying, tracked swap with occlusion-aware sigma inflation)
- Dual-format VLA / parameterized skill exporter (structured text tier + normalized vector).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class ObjectBeliefRecord:
    obj_id: str
    name: str
    obj_type: str  # "movable" or "fixture"
    mass_kg: float = 0.55
    sigma_mass_kg: float = 0.35
    com_z_rel: float = 0.0
    sigma_com: float = 0.25
    friction: float = 0.42
    sigma_mu: float = 0.20
    damping: float = 5.0
    sigma_damping: float = 6.0
    delta_event: List[str] = field(default_factory=list)
    evidence_level: int = 1  # 1=Visual, 2=History, 3=OnlineVerify/VLM, 4=SafeProbe
    evidence_source: str = "init"
    track_confidence: float = 1.0
    history_log: List[str] = field(default_factory=list)

    def mass_tier(self) -> str:
        if self.mass_kg < 0.35:
            return "LIGHT"
        if self.mass_kg < 0.78:
            return "MEDIUM"
        return "HEAVY"

    def to_dual_format_vla(self) -> Dict[str, Any]:
        """Dual-format output for off-the-shelf VLA (pi0/OpenVLA) or parameterized skill library."""
        constraints = ", ".join(self.delta_event) if self.delta_event else "none"
        text_prompt = (
            f"[{self.obj_id}:{self.name}] tier={self.mass_tier()} "
            f"(m={self.mass_kg:.2f}+/-{self.sigma_mass_kg:.2f}kg, mu={self.friction:.2f}), "
            f"level=L{self.evidence_level}, delta_event=[{constraints}]"
        )
        # Normalized low-dim vector [m_norm, sigma_m_norm, com_norm, mu_norm, fragile_flag, latch_flag]
        m_n = float(np.clip((self.mass_kg - 0.10) / 1.35, 0.0, 1.0))
        sm_n = float(np.clip(self.sigma_mass_kg / 0.50, 0.0, 1.0))
        cz_n = float(np.clip((self.com_z_rel + 0.35) / 0.75, 0.0, 1.0))
        mu_n = float(np.clip((self.friction - 0.20) / 0.55, 0.0, 1.0))
        has_tilt = 1.0 if any("tilt" in e or "fragile" in e for e in self.delta_event) else 0.0
        has_latch = 1.0 if any("latch" in e for e in self.delta_event) else 0.0
        return {
            "structured_text": text_prompt,
            "normalized_vector": [round(v, 4) for v in [m_n, sm_n, cz_n, mu_n, has_tilt, has_latch]],
            "skill_params": {
                "grip_effort_norm": round(float(np.clip(0.16 + 0.80 * (self.mass_kg - 0.12) / 1.25, 0.15, 0.95)), 3),
                "max_tilt_deg": 10.0 if has_tilt > 0.5 else 35.0,
                "unlock_latch_first": bool(has_latch > 0.5),
            },
        }


class ExplicitBeliefLibrary:
    """Shared explicit physical belief bus across all 4 evidence levels."""

    def __init__(self):
        self.records: Dict[str, ObjectBeliefRecord] = {}
        self.global_log: List[str] = []

    def register(self, rec: ObjectBeliefRecord) -> None:
        self.records[rec.obj_id] = rec

    def get(self, obj_id: str) -> ObjectBeliefRecord:
        return self.records[obj_id]

    def update_from_visual_prior(
        self,
        obj_id: str,
        mass_kg: float,
        sigma_mass_kg: float,
        delta_event: Optional[str] = None,
    ) -> None:
        rec = self.records[obj_id]
        rec.mass_kg = float(np.clip(mass_kg, 0.08, 2.0))
        rec.sigma_mass_kg = float(np.clip(sigma_mass_kg, 0.03, 0.60))
        rec.evidence_level = 1
        rec.evidence_source = "VLM calibrated visual prior"
        if delta_event and delta_event.lower() not in ("none", "null", ""):
            if delta_event not in rec.delta_event:
                rec.delta_event.append(delta_event)
        msg = f"L1 Visual Prior -> {obj_id}({rec.name}): m={rec.mass_kg:.2f}+/-{rec.sigma_mass_kg:.2f}kg, delta={rec.delta_event}"
        rec.history_log.append(msg)
        self.global_log.append(msg)

    def propagate_fill_event(self, obj_id: str, added_mass_kg: float, added_sigma_kg: float = 0.05) -> None:
        """Level 2 causal propagation: observed heavy/light content placed inside opaque container."""
        rec = self.records[obj_id]
        # Empty container shell ~0.17 +/- 0.04 kg + observed added payload
        shell_mass, shell_sig = 0.17, 0.04
        rec.mass_kg = float(shell_mass + added_mass_kg)
        rec.sigma_mass_kg = float(np.hypot(shell_sig, added_sigma_kg))
        rec.evidence_level = 2
        rec.evidence_source = f"L2 causal fill (+{added_mass_kg:.2f}kg)"
        msg = f"L2 Event[FILL] -> {obj_id}({rec.name}): m={rec.mass_kg:.2f}+/-{rec.sigma_mass_kg:.2f}kg (zero-probe!)"
        rec.history_log.append(msg)
        self.global_log.append(msg)

    def propagate_swap_event(self, id_a: str, id_b: str, track_confidence: float = 0.95) -> None:
        """Level 2 causal tracking across swap; inflates sigma cleanly if tracking confidence drops!"""
        ra, rb = self.records[id_a], self.records[id_b]
        ra.track_confidence = min(ra.track_confidence, track_confidence)
        rb.track_confidence = min(rb.track_confidence, track_confidence)
        if track_confidence >= 0.85:
            # Identity cleanly preserved -> propagate small tracking noise only
            ra.sigma_mass_kg = float(np.hypot(ra.sigma_mass_kg, 0.02))
            rb.sigma_mass_kg = float(np.hypot(rb.sigma_mass_kg, 0.02))
            msg = f"L2 Event[SWAP tracked conf={track_confidence:.2f}] -> IDs ({id_a}, {id_b}) preserved cleanly"
        else:
            # Tracking ambiguity / heavy occlusion -> explicitly inflate sigma to force escalation!
            ra.sigma_mass_kg = max(ra.sigma_mass_kg, 0.36)
            rb.sigma_mass_kg = max(rb.sigma_mass_kg, 0.36)
            msg = f"L2 Event[SWAP OCCLUDED conf={track_confidence:.2f}] -> inflated sigma>=0.36kg to block blind grasp!"
        ra.history_log.append(msg)
        rb.history_log.append(msg)
        self.global_log.append(msg)

    def mount_anomaly_delta(self, obj_id: str, anomaly_tag: str, action_fix: str) -> None:
        """Level 3 VLM anomaly wakeup: mount structured incremental constraint delta_event."""
        rec = self.records[obj_id]
        entry = f"{anomaly_tag}->{action_fix}"
        if entry not in rec.delta_event:
            rec.delta_event.append(entry)
        rec.evidence_level = 3
        rec.evidence_source = "L3 VLM anomaly wakeup"
        msg = f"L3 Wakeup[delta_event] -> {obj_id}({rec.name}): mounted '{entry}'"
        rec.history_log.append(msg)
        self.global_log.append(msg)

    def update_from_safe_probe(self, obj_id: str, measured_mass_kg: float, measured_sigma_kg: float) -> None:
        """Level 4 quantitative update from world-model inverse head after safe probe."""
        rec = self.records[obj_id]
        rec.mass_kg = float(measured_mass_kg)
        rec.sigma_mass_kg = float(measured_sigma_kg)
        rec.evidence_level = 4
        rec.evidence_source = "L4 inverse head measurement"
        msg = f"L4 Probe[InverseHead] -> {obj_id}({rec.name}): m={rec.mass_kg:.2f}+/-{rec.sigma_mass_kg:.2f}kg"
        rec.history_log.append(msg)
        self.global_log.append(msg)

    def reset_for_new_session(self) -> None:
        """Persist fixed-fixture constraints (e.g. drawer latch), reset movable container uncertainty."""
        for rec in self.records.values():
            if rec.obj_type == "movable":
                rec.sigma_mass_kg = max(rec.sigma_mass_kg, 0.35)
                rec.evidence_level = 1

    def export_snapshot(self) -> Dict[str, Any]:
        return {oid: rec.to_dual_format_vla() for oid, rec in self.records.items()}
