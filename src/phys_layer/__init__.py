"""
PhysBelief Physical Intuition Layer
===================================
Training-Free Counterfactual Identifiability Gate (CIG)
  + Zero-RGB Bidirectional 3D Contact World Model (Forward Risk + VoI Gate + Inverse Dynamics)
  + Compliant-Onset Surprise-Adaptive Physical Memory (PhysMem)
  + Zero-Oracle Tactile-Verified Articulated Hypothesis Recovery.

Zero backbone weight edits. Zero task-specific cup/transparency classifiers.
"""
from .counterfactual_gate import (
    ARTICULATED_RESISTANCE_SPEC,
    RIGID_MASS_SPEC,
    CounterfactualBelief,
    PropertySpec,
    build_counterfactual_prompt,
    calibrate_binary_confidence,
    compute_safe_grip_force,
    parse_counterfactual_to_belief,
)
try:
    from .bidirectional_layer import (
        BidirectionalPhysLayer,
        PhysicalBeliefState,
        PhysicalMemoryStore,
        effort_for_mass,
    )
except ImportError:  # pragma: no cover - optional torch runtime
    BidirectionalPhysLayer = None  # type: ignore[assignment]
    PhysicalBeliefState = None  # type: ignore[assignment]
    PhysicalMemoryStore = None  # type: ignore[assignment]
    effort_for_mass = None  # type: ignore[assignment]

try:
    from .compliant_controller import (
        ART_WAKEUP_V2_PROMPT,
        move_to_home_transit,
        parse_stop_hypotheses,
        run_compliant_onset_lift,
        run_safe_articulated_recovery,
    )
except ImportError:  # pragma: no cover - optional mujoco/torch runtime
    ART_WAKEUP_V2_PROMPT = None  # type: ignore[assignment]
    move_to_home_transit = None  # type: ignore[assignment]
    parse_stop_hypotheses = None  # type: ignore[assignment]
    run_compliant_onset_lift = None  # type: ignore[assignment]
    run_safe_articulated_recovery = None  # type: ignore[assignment]

__all__ = [
    "PropertySpec",
    "RIGID_MASS_SPEC",
    "ARTICULATED_RESISTANCE_SPEC",
    "CounterfactualBelief",
    "build_counterfactual_prompt",
    "parse_counterfactual_to_belief",
    "calibrate_binary_confidence",
    "compute_safe_grip_force",
    "PhysicalBeliefState",
    "PhysicalMemoryStore",
    "BidirectionalPhysLayer",
    "effort_for_mass",
    "move_to_home_transit",
    "run_compliant_onset_lift",
    "ART_WAKEUP_V2_PROMPT",
    "parse_stop_hypotheses",
    "run_safe_articulated_recovery",
]
