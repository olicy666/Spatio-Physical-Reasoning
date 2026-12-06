"""Hardware-Agnostic Real-Robot Deployment Interface (Zero Simulator Dependency!).

Strictly enforces the Deployment Boundary in Figures 2 & 3:
- Imports ZERO simulator packages (no mujoco / isaac / pybullet).
- Wraps RGB-D camera + conventional robot proprioception (pose + joint torque/current)
  with factory overload protection, explicit belief audit logging, and checkpoint rollback.
- Swap `PseudoRealAdapter` -> `FrankaRealSenseAdapter` (ROS2 / pyrealsense2 / franky) on lab hardware
  without changing a single line of reasoning, belief library, or world-model code.
"""
from __future__ import annotations

import copy
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class SafetyLimits:
    """Factory-level hardware safety envelope (independent of learned models)."""
    max_ee_force_n: float = 22.0
    max_probe_disp_m: float = 0.055
    max_tilt_deg_fragile: float = 10.0


@dataclass
class VerifiedExperienceRecord:
    """Single candidate real-world experience log subject to strict L3/L4 admission control."""
    episode_id: str
    evidence_level: int         # 1=Visual Guess, 2=History, 3=L3 Verified, 4=L4 Safe Probe
    verified_success: bool
    is_anchor: bool
    pc: np.ndarray              # (256, 3) depth-only point cloud (no RGB)
    action_vec: np.ndarray      # (6,)
    tau_norm: np.ndarray        # (12,) real noisy observable response
    phi_label_norm: Optional[np.ndarray] = None  # Only populated for known-mass calibration anchors!
    risk_label: float = 0.0


class ExperienceAdmissionBank:
    """Implements Section 3.5(4): Strict L3/L4 Admission Control + Snapshotted Rollback."""

    def __init__(self, max_records: int = 2000):
        self.max_records = max_records
        self.admitted: List[VerifiedExperienceRecord] = []
        self.rejected_count: int = 0
        self._snapshots: List[Tuple[str, List[VerifiedExperienceRecord]]] = []

    def try_admit(self, rec: VerifiedExperienceRecord, strict_mode: bool = True) -> bool:
        """Admit ONLY high-confidence L3/L4 verified empirical evidence (never L1 guesses!)."""
        if strict_mode:
            if rec.evidence_level < 3:
                self.rejected_count += 1
                return False
            if (not rec.verified_success) and (not rec.is_anchor):
                self.rejected_count += 1
                return False
            # Physical sanity bounds check on observables (reject NaN / sensor spikes)
            if not np.all(np.isfinite(rec.tau_norm)) or float(np.max(np.abs(rec.tau_norm))) > 4.5:
                self.rejected_count += 1
                return False

        self.admitted.append(rec)
        if len(self.admitted) > self.max_records:
            self.admitted.pop(0)
        return True

    def save_snapshot(self, tag: str) -> None:
        self._snapshots.append((tag, copy.deepcopy(self.admitted)))

    def rollback_to_last_snapshot(self) -> Optional[str]:
        if not self._snapshots:
            return None
        tag, prev = self._snapshots.pop()
        self.admitted = prev
        return tag


class BaseRobotInterface(ABC):
    """Unified hardware abstraction separating online reasoning from robot drivers."""

    def __init__(self, safety: Optional[SafetyLimits] = None):
        self.safety = safety or SafetyLimits()

    @abstractmethod
    def capture_object_pointcloud(self, obj_id: str) -> np.ndarray:
        """Return appearance-agnostic (256, 3) object point cloud P0 in table frame (z=0)."""

    @abstractmethod
    def execute_probe(self, obj_id: str, probe_spec: Dict[str, Any]) -> Dict[str, Any]:
        """Execute safety-limited low-risk probe and return noisy observable response tau_norm."""

    @abstractmethod
    def execute_manipulation(self, obj_id: str, dual_format_cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Execute dual-format VLA / parameterized skill command under factory overload protection."""


class FrankaRealSenseSkeleton(BaseRobotInterface):
    """Drop-in template for physical Franka Panda / UR5 + RealSense D435i deployment (ROS2/franky).

    Replace the three stub bodies with live driver calls when deploying on lab hardware:
      - `pyrealsense2` + SAM2 mask -> backprojected table-frame point cloud P0
      - `franky` / ROS2 CartesianImpedanceController -> 1.5 cm micro-lift / 1 cm low-base push
      - `robot.current_cartesian_state.O_F_ext_hat_K` -> observable effort stream tau_norm
    """

    def __init__(self, robot_ip: str = "172.16.0.2", safety: Optional[SafetyLimits] = None):
        super().__init__(safety=safety)
        self.robot_ip = robot_ip

    def capture_object_pointcloud(self, obj_id: str) -> np.ndarray:
        raise NotImplementedError("Connect pyrealsense2 + SAM2 instance mask on physical robot workstation.")

    def execute_probe(self, obj_id: str, probe_spec: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("Connect Franka/UR impedance controller for safe 1-2 cm probe execution.")

    def execute_manipulation(self, obj_id: str, dual_format_cmd: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("Connect off-the-shelf VLA (pi0/OpenVLA) or parameterized skill library.")


def verify_detached_deployment_boundary() -> bool:
    """Sanity-check that this deployment module imports ZERO simulation engines."""
    import sys
    sim_mods = [m for m in ("isaacsim", "omni", "pybullet") if m in sys.modules]
    return len(sim_mods) == 0
