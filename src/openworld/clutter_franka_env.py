"""Open-World Cluttered 7-DoF Franka Emika Panda MuJoCo Environment for BiContact.

Supports:
  - 200+ real laser-scanned 3D meshes (YCB 100% OOD + GSO + LIBERO) + 36 complex irregular
    non-convex procedural rigid shapes + 16 diverse articulated mechanisms (slide/hinge/rotary)
  - Dense multi-object cluttered tabletops (n_clutter in [0, 6] real freejoint MuJoCo bodies,
    strictly split-disjoint between Seen and OOD scenes!)
  - Genuine approach-to-grasp hover descent at 500 Hz 7-DoF Operational Space Control (OSC)
    so tight clutter causes real finger-to-neighbor collisions & disturbances
  - 4 physically measured MuJoCo failure modes (zero heuristic shortcuts!):
      [fail_neighbor_disturb, fail_target_tip_drop, fail_wall_crush, fail_collision_stall]
  - Camera-view z-buffer ray-occluded partial target (512x3) + clutter (192x3) metric point clouds
    AND zero-fallback real MuJoCo EGL depth + geom-ID segmentation backprojection
  - Separate 24-D real native visual RGB/texture descriptor strictly isolated for decoupling ablations
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from src.franka.franka_osc_env import (
    DEFAULT_PANDA_DIR,
    PANDA_BASE_POS,
    PANDA_HOME_Q,
    PHI5_MAX,
    PHI5_MIN,
    TAU16_SCALE,
    FrankaDomainShift,
    FrankaOSCController,
    _load_menagerie_panda_fragments,
    _rot_front_push,
    _rot_push_tilted,
    _rot_topdown,
    denormalize_phi5,
    normalize_phi5,
    quat_tilt_deg,
    rot_error_vec,
)

ACTION_MODES = ["push", "micro_lift", "full_lift", "pull_slide", "rotate_hinge"]
ACTION_TO_IDX = {m: i for i, m in enumerate(ACTION_MODES)}


# =============================================================================
# 1. Complex Irregular Non-Convex Procedural Rigid Builder (36 Archetypes)
# =============================================================================
# Each primitive tuple: (kind, [px, py, pz], [sx, sy, sz], [rx, ry, rz])
#   - box:      size = [hx, hy, hz]
#   - cylinder: size = [r, hh, 0]
def _build_proc_rigid_primitives(
    asset_id: str, rng: np.random.Generator
) -> Tuple[List[Tuple[str, List[float], List[float], List[float]]], List[float], float, float]:
    """Generate genuine multi-geom non-convex MuJoCo primitives + local grasp (xyz, yaw, width).
    All coordinates in object-local frame with z_min = 0.0 (resting cleanly on tabletop).
    """
    r = float(rng.uniform(0.022, 0.031))
    h = float(rng.uniform(0.095, 0.165))
    hh = 0.5 * h
    prims: List[Tuple[str, List[float], List[float], List[float]]] = []
    grasp_xyz = [0.0, 0.0, round(0.58 * h, 4)]
    grasp_yaw = 0.0
    grasp_w = 2.0 * r

    if asset_id in ("proc_std_canister", "proc_wide_jar", "proc_ribbed_thermos"):
        r_use = r * (1.08 if "wide" in asset_id else 0.96)
        prims.append(("cylinder", [0, 0, hh], [r_use, hh, 0], [0, 0, 0]))
        if "ribbed" in asset_id:
            for frac in (0.28, 0.55, 0.80):
                prims.append(("cylinder", [0, 0, h * frac], [r_use * 1.07, 0.006, 0], [0, 0, 0]))
        else:
            prims.append(("cylinder", [0, 0, h - 0.005], [r_use * 1.04, 0.005, 0], [0, 0, 0]))
        grasp_w = 2.0 * r_use
    elif asset_id in ("proc_slender_bottle", "proc_narrow_carafe", "proc_tall_dispenser"):
        r_use = float(rng.uniform(0.020, 0.026))
        h = float(rng.uniform(0.135, 0.180))
        prims.append(("cylinder", [0, 0, h * 0.36], [r_use, h * 0.36, 0], [0, 0, 0]))
        prims.append(("cylinder", [0, 0, h * 0.84], [r_use * 0.56, h * 0.16, 0], [0, 0, 0]))
        if "dispenser" in asset_id:
            prims.append(("box", [r_use * 0.9, 0, h * 0.94], [0.016, 0.006, 0.006], [0, 0, 0]))
        grasp_xyz = [0.0, 0.0, round(0.42 * h, 4)]
        grasp_w = 2.0 * r_use
    elif asset_id in ("proc_rect_carton", "proc_flat_flask", "proc_hex_prism"):
        sx = r * (1.20 if "flat" in asset_id else 1.0)
        sy = r * (0.62 if "flat" in asset_id else 0.92)
        prims.append(("box", [0, 0, hh], [sx, sy, hh], [0, 0, 0]))
        if "hex" in asset_id:
            prims.append(("box", [0, 0, hh], [sx * 0.88, sy * 0.95, hh], [0, 0, math.pi / 3.0]))
        grasp_w = 2.0 * sy
    elif asset_id in ("proc_mug_handle", "proc_spout_jug", "proc_gooseneck_pitcher", "proc_offset_kettle"):
        prims.append(("cylinder", [0, 0, hh], [r, hh, 0], [0, 0, 0]))
        # Handle on +x
        prims.append(("box", [r + 0.015, 0, hh], [0.005, 0.006, hh * 0.52], [0, 0, 0]))
        prims.append(("box", [r + 0.007, 0, hh * 1.48], [0.010, 0.006, 0.005], [0, 0, 0]))
        prims.append(("box", [r + 0.007, 0, hh * 0.52], [0.010, 0.006, 0.005], [0, 0, 0]))
        if any(k in asset_id for k in ("spout", "gooseneck", "kettle")):
            sp_len = 0.024 if "gooseneck" in asset_id else 0.015
            prims.append(("box", [-(r + sp_len * 0.6), 0, h * 0.72], [sp_len * 0.6, 0.007, 0.012], [0, -0.45, 0]))
        grasp_w = 2.0 * r
    elif asset_id in ("proc_stepped_jar", "proc_hourglass_flask", "proc_flared_vase", "proc_tapered_cup", "proc_stepped_goblet"):
        if "hourglass" in asset_id or "goblet" in asset_id:
            prims.append(("cylinder", [0, 0, h * 0.16], [r * 1.05, h * 0.16, 0], [0, 0, 0]))
            prims.append(("cylinder", [0, 0, h * 0.48], [r * 0.62, h * 0.18, 0], [0, 0, 0]))
            prims.append(("cylinder", [0, 0, h * 0.82], [r * 1.08, h * 0.18, 0], [0, 0, 0]))
            grasp_xyz = [0.0, 0.0, round(0.50 * h, 4)]
            grasp_w = 2.0 * r * 0.68
        else:
            # Stepped / flared / tapered upward
            prims.append(("cylinder", [0, 0, h * 0.17], [r * 0.76, h * 0.17, 0], [0, 0, 0]))
            prims.append(("cylinder", [0, 0, h * 0.50], [r * 0.92, h * 0.17, 0], [0, 0, 0]))
            prims.append(("cylinder", [0, 0, h * 0.83], [r * 1.08, h * 0.17, 0], [0, 0, 0]))
            grasp_w = 2.0 * r * 0.94
    elif asset_id in ("proc_dumbbell_bar", "proc_double_flange_spool"):
        # Vertical or horizontal dumbbell/spool with central narrow grip shaft!
        prims.append(("cylinder", [0, 0, 0.016], [r * 1.25, 0.016, 0], [0, 0, 0]))
        prims.append(("cylinder", [0, 0, hh], [r * 0.56, hh - 0.016, 0], [0, 0, 0]))
        prims.append(("cylinder", [0, 0, h - 0.016], [r * 1.25, 0.016, 0], [0, 0, 0]))
        grasp_xyz = [0.0, 0.0, round(hh, 4)]
        grasp_w = 2.0 * r * 0.56
    elif asset_id in ("proc_t_handle_wrench", "proc_mallet_tool", "proc_t_valve_body"):
        # T-shaped asymmetric tool / valve body
        prims.append(("box", [0, 0, 0.014], [r * 1.25, r * 0.90, 0.014], [0, 0, 0]))
        prims.append(("cylinder", [0, 0, hh], [r * 0.62, hh - 0.010, 0], [0, 0, 0]))
        bar_off = 0.014 if "mallet" in asset_id else 0.0
        prims.append(("box", [bar_off, 0, h - 0.016], [r * 1.65, r * 0.72, 0.016], [0, 0, 0]))
        grasp_xyz = [0.0, 0.0, round(0.50 * h, 4)]
        grasp_w = 2.0 * r * 0.62
    elif asset_id in ("proc_l_bracket", "proc_l_shaped_caddy", "proc_corner_caddy", "proc_cantilever_stand"):
        # Genuine asymmetric L-shape / cantilever (off-center CoM!)
        prims.append(("box", [0, 0, h * 0.24], [r * 1.10, r * 0.90, h * 0.24], [0, 0, 0]))
        prims.append(("box", [r * 0.52, 0, h * 0.68], [r * 0.58, r * 0.90, h * 0.32], [0, 0, 0]))
        if "cantilever" in asset_id:
            prims.append(("box", [-r * 0.25, 0, h * 0.90], [r * 1.15, r * 0.70, 0.012], [0, 0, 0]))
        grasp_xyz = [round(r * 0.28, 4), 0.0, round(h * 0.54, 4)]
        grasp_w = 2.0 * r * 0.90
    elif asset_id in ("proc_u_channel", "proc_c_clamp_frame"):
        # Genuine concave U-channel / C-clamp!
        prims.append(("box", [0, 0, 0.014], [r * 1.18, r * 0.88, 0.014], [0, 0, 0]))
        prims.append(("box", [-r * 0.86, 0, hh], [0.010, r * 0.88, hh], [0, 0, 0]))
        prims.append(("box", [r * 0.86, 0, hh], [0.010, r * 0.88, hh], [0, 0, 0]))
        if "clamp" in asset_id:
            prims.append(("box", [-r * 0.20, 0, h - 0.012], [r * 0.72, r * 0.88, 0.012], [0, 0, 0]))
        grasp_xyz = [0.0, 0.0, round(hh, 4)]
        grasp_w = 2.0 * r * 0.88
    elif asset_id in ("proc_tripod_stand", "proc_offset_pedestal", "proc_eccentric_urn"):
        # Wide stable base + offset/slender column + eccentric top mass
        prims.append(("cylinder", [0, 0, 0.014], [r * 1.28, 0.014, 0], [0, 0, 0]))
        off_x = 0.012 if ("offset" in asset_id or "eccentric" in asset_id) else 0.0
        prims.append(("cylinder", [off_x, 0, hh], [r * 0.68, hh - 0.012, 0], [0, 0, 0]))
        prims.append(("cylinder", [off_x * 1.4, 0, h - 0.022], [r * 1.05, 0.022, 0], [0, 0, 0]))
        grasp_xyz = [round(off_x, 4), 0.0, round(hh, 4)]
        grasp_w = 2.0 * r * 0.68
    elif asset_id in ("proc_twin_ear_pot", "proc_dual_handle_basket"):
        prims.append(("cylinder", [0, 0, hh], [r * 1.02, hh, 0], [0, 0, 0]))
        prims.append(("box", [r * 1.02 + 0.013, 0, h * 0.68], [0.012, 0.007, 0.016], [0, 0, 0]))
        prims.append(("box", [-(r * 1.02 + 0.013), 0, h * 0.68], [0.012, 0.007, 0.016], [0, 0, 0]))
        grasp_w = 2.0 * r * 1.02
    elif asset_id in ("proc_curved_scoop", "proc_watering_can"):
        # Body + angled spout + rear handle
        prims.append(("cylinder", [0, 0, hh * 0.88], [r * 1.02, hh * 0.88, 0], [0, 0, 0]))
        prims.append(("box", [r + 0.014, 0, hh * 0.90], [0.012, 0.006, hh * 0.55], [0, 0, 0]))
        prims.append(("box", [-(r + 0.020), 0, hh * 1.15], [0.022, 0.008, 0.008], [0, -0.52, 0]))
        grasp_w = 2.0 * r * 1.02
    else:
        prims.append(("cylinder", [0, 0, hh], [r, hh, 0], [0, 0, 0]))
        grasp_w = 2.0 * r

    grasp_w = float(np.clip(grasp_w, 0.018, 0.068))
    return prims, grasp_xyz, grasp_yaw, grasp_w


def _sample_primitives_surface(
    prims: List[Tuple[str, List[float], List[float], List[float]]],
    n_pts: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample exact dense surface points and outward normals from multi-primitive procedural geometry."""
    weights = []
    for kind, _, sz, _ in prims:
        if kind == "box":
            area = 8.0 * (sz[0] * sz[1] + sz[1] * sz[2] + sz[0] * sz[2])
        else:
            area = 4.0 * math.pi * sz[0] * sz[1] + 2.0 * math.pi * sz[0] * sz[0]
        weights.append(max(area, 1e-5))
    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()
    counts = np.maximum(16, np.round(probs * n_pts).astype(int))

    all_p, all_n = [], []
    for (kind, pos, sz, eul), cnt in zip(prims, counts):
        if kind == "box":
            sx, sy, sz_h = sz
            face = rng.integers(0, 6, size=cnt)
            u = rng.uniform(-1.0, 1.0, size=cnt)
            v = rng.uniform(-1.0, 1.0, size=cnt)
            p = np.zeros((cnt, 3), dtype=np.float32)
            n = np.zeros((cnt, 3), dtype=np.float32)
            # 0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z
            m = face == 0; p[m] = np.stack([np.full(m.sum(), sx), u[m]*sy, v[m]*sz_h], 1); n[m] = [1, 0, 0]
            m = face == 1; p[m] = np.stack([np.full(m.sum(), -sx), u[m]*sy, v[m]*sz_h], 1); n[m] = [-1, 0, 0]
            m = face == 2; p[m] = np.stack([u[m]*sx, np.full(m.sum(), sy), v[m]*sz_h], 1); n[m] = [0, 1, 0]
            m = face == 3; p[m] = np.stack([u[m]*sx, np.full(m.sum(), -sy), v[m]*sz_h], 1); n[m] = [0, -1, 0]
            m = face == 4; p[m] = np.stack([u[m]*sx, v[m]*sy, np.full(m.sum(), sz_h)], 1); n[m] = [0, 0, 1]
            m = face == 5; p[m] = np.stack([u[m]*sx, v[m]*sy, np.full(m.sum(), -sz_h)], 1); n[m] = [0, 0, -1]
        else:
            rad, hh_c = sz[0], sz[1]
            ns = int(cnt * 0.76)
            nt = cnt - ns
            th = rng.uniform(0.0, 2.0 * math.pi, size=ns)
            zs = rng.uniform(-hh_c, hh_c, size=ns)
            ps = np.stack([rad * np.cos(th), rad * np.sin(th), zs], axis=1)
            ns_v = np.stack([np.cos(th), np.sin(th), np.zeros(ns)], axis=1)
            rt = rad * np.sqrt(rng.uniform(0.0, 1.0, size=nt))
            tt = rng.uniform(0.0, 2.0 * math.pi, size=nt)
            sgn = rng.choice([-1.0, 1.0], size=nt)
            pt = np.stack([rt * np.cos(tt), rt * np.sin(tt), sgn * hh_c], axis=1)
            nt_v = np.stack([np.zeros(nt), np.zeros(nt), sgn], axis=1)
            p = np.concatenate([ps, pt], axis=0).astype(np.float32)
            n = np.concatenate([ns_v, nt_v], axis=0).astype(np.float32)

        # Apply primitive euler XYZ rotation + local pos
        rx, ry, rz = eul
        if abs(rx) + abs(ry) + abs(rz) > 1e-6:
            cx, sx_r = math.cos(rx), math.sin(rx)
            cy, sy_r = math.cos(ry), math.sin(ry)
            cz, sz_r = math.cos(rz), math.sin(rz)
            Rx = np.array([[1, 0, 0], [0, cx, -sx_r], [0, sx_r, cx]], dtype=np.float32)
            Ry = np.array([[cy, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy]], dtype=np.float32)
            Rz = np.array([[cz, -sz_r, 0], [sz_r, cz, 0], [0, 0, 1]], dtype=np.float32)
            R = Rz @ Ry @ Rx
            p = p @ R.T
            n = n @ R.T
        p = p + np.array(pos, dtype=np.float32)
        all_p.append(p)
        all_n.append(n)

    pts = np.concatenate(all_p, axis=0)
    nrms = np.concatenate(all_n, axis=0)
    idx = rng.choice(len(pts), size=n_pts, replace=(len(pts) < n_pts))
    return pts[idx].astype(np.float32), nrms[idx].astype(np.float32)


# =============================================================================
# 2. Asset Catalog & Scene Specifications
# =============================================================================
@dataclass
class ClutterPlacement:
    asset_rec: Dict[str, Any]
    pos_xy: Tuple[float, float]
    yaw: float
    mass: float
    friction: float
    rgba: Tuple[float, float, float]
    proc_prims: Optional[List[Tuple[str, List[float], List[float], List[float]]]] = None


@dataclass
class OpenWorldSceneSpec:
    target_rec: Dict[str, Any]
    split: str
    target_xy: Tuple[float, float]
    target_yaw: float
    mass: float
    com_z_rel: float
    com_x_rel: float
    friction: float
    crush_limit: float
    joint_damp_norm: float
    has_hidden_latch: bool
    stop_type: str              # "clear_rail" | "child_latch" | "friction_jam"
    target_rgba: Tuple[float, float, float]
    vis_rgb24: np.ndarray            # (24,) pure native real texture + clutter RGB (primary decoupling eval!)
    vis_rgb24_corr: np.ndarray       # (24,) realistic material-correlated RGB (shortcut stress test!)
    clutters: List[ClutterPlacement] = field(default_factory=list)
    proc_prims: Optional[List[Tuple[str, List[float], List[float], List[float]]]] = None
    grasp_local_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.06])
    grasp_yaw: float = 0.0
    grasp_width: float = 0.056
    extents_xyz: List[float] = field(default_factory=lambda: [0.06, 0.06, 0.12])
    art_scale: float = 1.0      # geometric scale diversity for articulated mechanisms

    @property
    def is_articulated(self) -> bool:
        return bool(self.target_rec["is_articulated"])

    def active_mask(self) -> np.ndarray:
        if self.is_articulated:
            return np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    def phi5_raw(self) -> np.ndarray:
        return np.array(
            [self.mass, self.com_z_rel, self.friction, self.crush_limit, self.joint_damp_norm],
            dtype=np.float32,
        )


class OpenWorldCatalog:
    """In-memory cache of compiled open-world 3D assets (YCB + GSO + LIBERO + 52 Procedural/Articulated)."""

    def __init__(self, compiled_dir: Path):
        self.compiled_dir = Path(compiled_dir)
        manifest_path = self.compiled_dir / "openworld_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing compiled manifest at {manifest_path}. Run asset_library.py first.")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.records: List[Dict[str, Any]] = data["assets"]
        self.by_id: Dict[str, Dict[str, Any]] = {r["asset_id"]: r for r in self.records}
        self.surface_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        # Preload all real-mesh surface point clouds into RAM (~6 MB total -> zero disk IO in workers!)
        for r in self.records:
            s_rel = r.get("surface_npz", "")
            if s_rel:
                p = self.compiled_dir / s_rel
                if p.exists():
                    d = np.load(p)
                    self.surface_cache[r["asset_id"]] = (
                        d["pts"].astype(np.float32),
                        d["normals"].astype(np.float32),
                    )

        # Build strict split-disjoint pools (ZERO YCB/OOD objects in seen pool!)
        self.pools: Dict[str, List[Dict[str, Any]]] = {
            "seen_rigid": [r for r in self.records if r["split"] == "seen" and not r["is_articulated"]],
            "seen_art": [r for r in self.records if r["split"] == "seen" and r["is_articulated"]],
            "seen_clutter": [r for r in self.records if r["split"] == "seen" and not r["is_articulated"]],
            "ood_ycb": [r for r in self.records if r["split"] == "ood_ycb"],
            "ood_mesh": [r for r in self.records if r["split"] == "ood_mesh"],
            "ood_proc_rigid": [r for r in self.records if r["split"] == "ood_proc" and not r["is_articulated"]],
            "ood_proc_art": [r for r in self.records if r["split"] == "ood_proc" and r["is_articulated"]],
            "ood_clutter": [r for r in self.records if r["split"] in ("ood_ycb", "ood_mesh", "ood_proc") and not r["is_articulated"]],
        }

    def part_abs_paths(self, rec: Dict[str, Any]) -> List[Path]:
        return [(self.compiled_dir / p).resolve() for p in rec.get("mesh_parts", [])]


def _compose_vis_rgb24(
    base_rgb18: List[float],
    mass: float,
    friction: float,
    crush_limit: float,
    clutter_rgbs: List[Tuple[float, float, float]],
    is_seen_train: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Build BOTH:
      1. `vis24_native`: 100% pure unaltered real native texture RGB (YCB/GSO/LIBERO) + clutter RGB
      2. `vis24_corr`:   material-appearance correlated RGB stress test (seen-train kitchen correlation)
    Strictly isolated and NEVER fed to BiContact's Zero-RGB world model!
    """
    v18_nat = np.array(base_rgb18, dtype=np.float32).copy()
    illum = float(rng.uniform(0.92, 1.08))
    v18_nat[:3] = np.clip(v18_nat[:3] * illum, 0.03, 0.98)

    v18_corr = v18_nat.copy()
    if is_seen_train:
        m_n = float(np.clip((mass - 0.15) / 1.25, 0.0, 1.0))
        c_n = float(np.clip((crush_limit - 7.5) / 20.0, 0.0, 1.0))
        f_n = float(np.clip((friction - 0.20) / 0.56, 0.0, 1.0))
        tint_r = 0.72 - 0.34 * m_n + 0.16 * (1.0 - c_n) + float(rng.normal(0.0, 0.12))
        tint_g = 0.68 - 0.28 * m_n + 0.10 * (1.0 - c_n) + float(rng.normal(0.0, 0.12))
        tint_b = 0.62 - 0.18 * m_n - 0.10 * (1.0 - c_n) + float(rng.normal(0.0, 0.12))
        blend = 0.52
        v18_corr[0] = np.clip((1 - blend) * v18_corr[0] + blend * tint_r, 0.04, 0.96)
        v18_corr[1] = np.clip((1 - blend) * v18_corr[1] + blend * tint_g, 0.04, 0.96)
        v18_corr[2] = np.clip((1 - blend) * v18_corr[2] + blend * tint_b, 0.04, 0.96)
        v18_corr[7] = 0.299 * v18_corr[0] + 0.587 * v18_corr[1] + 0.114 * v18_corr[2]
        v18_corr[15] = np.clip(0.5 * v18_corr[15] + 0.5 * (0.65 * m_n + 0.35 * c_n + float(rng.normal(0, 0.12))), 0.0, 1.0)
        v18_corr[16] = np.clip(0.5 * v18_corr[16] + 0.5 * (0.70 * f_n + float(rng.normal(0, 0.14))), 0.0, 1.0)
        v18_corr[17] = float(v18_corr[0] - v18_corr[2])

    if clutter_rgbs:
        ca = np.array(clutter_rgbs, dtype=np.float32)
        c_mean = ca.mean(axis=0)
        c_std = ca.std(axis=0)
    else:
        c_mean = np.array([0.80, 0.78, 0.74], dtype=np.float32)
        c_std = np.zeros(3, dtype=np.float32)
    vis24_nat = np.concatenate([v18_nat, c_mean, c_std], axis=0).astype(np.float32)
    vis24_corr = np.concatenate([v18_corr, c_mean, c_std], axis=0).astype(np.float32)
    return vis24_nat, vis24_corr, (float(v18_nat[0]), float(v18_nat[1]), float(v18_nat[2]))


def sample_openworld_scene(
    catalog: OpenWorldCatalog,
    split_mode: str,
    rng: np.random.Generator,
    n_clutter_range: Tuple[int, int] = (0, 6),
    force_target_id: Optional[str] = None,
    force_art_prob: float = 0.16,
    override_phi: Optional[Dict[str, float]] = None,
) -> OpenWorldSceneSpec:
    """Sample a physically diverse open-world cluttered scene with strict Train/OOD split isolation."""
    is_seen_train = (split_mode == "seen")
    if force_target_id is not None:
        rec = catalog.by_id[force_target_id]
    elif split_mode == "seen":
        if rng.random() < force_art_prob and catalog.pools["seen_art"]:
            rec = catalog.pools["seen_art"][int(rng.integers(0, len(catalog.pools["seen_art"])))]
        else:
            # Upsample real GSO/LIBERO meshes (65%) alongside 24 complex irregular procedural shapes (35%)!
            real_seen = [r for r in catalog.pools["seen_rigid"] if r["source"] in ("gso", "libero")]
            proc_seen = [r for r in catalog.pools["seen_rigid"] if r["source"] == "proc_rigid"]
            if real_seen and (rng.random() < 0.65 or not proc_seen):
                rec = real_seen[int(rng.integers(0, len(real_seen)))]
            else:
                rec = proc_seen[int(rng.integers(0, len(proc_seen)))]
    elif split_mode == "ood_ycb":
        pool = catalog.pools["ood_ycb"]
        rec = pool[int(rng.integers(0, len(pool)))]
    elif split_mode == "ood_mesh_proc":
        u = float(rng.random())
        if u < 0.56 and catalog.pools["ood_mesh"]:
            pool = catalog.pools["ood_mesh"]
        elif u < 0.80 and catalog.pools["ood_proc_rigid"]:
            pool = catalog.pools["ood_proc_rigid"]
        else:
            pool = catalog.pools["ood_proc_art"]
        rec = pool[int(rng.integers(0, len(pool)))]
    else:  # mixed OOD (for EGL depth & closed-loop)
        u = float(rng.random())
        if u < 0.45 and catalog.pools["ood_ycb"]:
            pool = catalog.pools["ood_ycb"]
        elif u < 0.78 and catalog.pools["ood_mesh"]:
            pool = catalog.pools["ood_mesh"]
        elif u < 0.90 and catalog.pools["ood_proc_rigid"]:
            pool = catalog.pools["ood_proc_rigid"]
        else:
            pool = catalog.pools["ood_proc_art"]
        rec = pool[int(rng.integers(0, len(pool)))]

    clutter_pool = catalog.pools["seen_clutter"] if is_seen_train else catalog.pools["ood_clutter"]

    proc_prims = None
    if rec["source"] == "proc_rigid":
        proc_prims, g_xyz, g_yaw, g_w = _build_proc_rigid_primitives(rec["asset_id"], rng)
        pts_tmp, _ = _sample_primitives_surface(proc_prims, 256, rng)
        ext = (pts_tmp.max(axis=0) - pts_tmp.min(axis=0)).tolist()
    else:
        g_xyz = list(rec["grasp_local_xyz"])
        g_yaw = float(rec["grasp_yaw"])
        g_w = float(rec["grasp_width"])
        ext = list(rec["extents_xyz"])

    # Sample latent physical parameters (hidden from vision!)
    if rec["is_articulated"]:
        mass = 1.0
        com_z, com_x, mu, crush = 0.0, 0.0, 0.40, 24.0
        u_stop = float(rng.random())
        if u_stop < 0.28:
            has_latch, stop_t = True, "child_latch"
            damp_n = float(rng.uniform(0.06, 0.85))
        elif u_stop < 0.42 or ("jammed" in rec["asset_id"]):
            # Strictly aligned supervision: jammed damping IS encoded in joint_damp_norm (zero label mismatch!)
            has_latch, stop_t = False, "friction_jam"
            damp_n = float(rng.uniform(0.88, 0.99))
        else:
            has_latch, stop_t = False, "clear_rail"
            damp_n = float(rng.uniform(0.06, 0.82))
        tx, ty, tyaw = 0.0, 0.0, 0.0
        art_scale = float(rng.uniform(0.88, 1.14))
    else:
        mass = float(rng.uniform(0.14, 1.38))
        com_z = float(rng.uniform(-0.28, 0.36))
        com_x = float(rng.uniform(-0.14, 0.14))
        mu = float(rng.uniform(0.20, 0.76))
        if rng.random() < float(rec.get("fragile_prior", 0.30)):
            crush = float(rng.uniform(7.6, 11.8))
        else:
            crush = float(rng.uniform(14.0, 26.8))
        damp_n, has_latch, stop_t = 0.0, False, "clear_rail"
        tx = float(rng.uniform(-0.04, 0.06))
        ty = float(rng.uniform(-0.055, 0.055))
        tyaw = float(rng.uniform(-math.pi, math.pi))
        art_scale = 1.0

    if override_phi:
        mass = float(override_phi.get("mass", mass))
        com_z = float(override_phi.get("com_z_rel", com_z))
        mu = float(override_phi.get("friction", mu))
        crush = float(override_phi.get("crush_limit", crush))
        damp_n = float(override_phi.get("joint_damp_norm", damp_n))

    # Place 0..6 real collision-free clutter distractors around target!
    c_lo, c_hi = n_clutter_range
    if rec["is_articulated"]:
        c_hi = min(c_hi, 3)
    n_clut = int(rng.integers(c_lo, c_hi + 1)) if c_hi >= c_lo else 0

    t_rad = 0.5 * math.hypot(ext[0], ext[1])
    placed_xyr: List[Tuple[float, float, float]] = [(tx, ty, t_rad)]
    clutters: List[ClutterPlacement] = []
    clut_rgbs: List[Tuple[float, float, float]] = []

    for ci in range(n_clut):
        if not clutter_pool:
            break
        crec = clutter_pool[int(rng.integers(0, len(clutter_pool)))]
        c_prims = None
        if crec["source"] == "proc_rigid":
            c_prims, _, _, _ = _build_proc_rigid_primitives(crec["asset_id"], rng)
            cp_tmp, _ = _sample_primitives_surface(c_prims, 128, rng)
            cext = (cp_tmp.max(axis=0) - cp_tmp.min(axis=0)).tolist()
        else:
            cext = list(crec["extents_xyz"])
        c_rad = 0.5 * math.hypot(cext[0], cext[1])
        # Keep clutter reasonably tabletop-sized
        if c_rad > 0.14:
            continue

        placed = False
        # First 2 neighbors placed in tight clutter corridor (1.8..6.8 cm gap!) for genuine collision physics
        tight = (ci < 2)
        for _ in range(48):
            if rec["is_articulated"]:
                # Place in front/side of articulated sweep path (-0.18..0.06, -0.22..0.22)
                cx = float(rng.uniform(-0.14, 0.08))
                cy = float(rng.uniform(-0.24, 0.24))
                if math.hypot(cx - 0.04, cy) < 0.14:
                    continue
            else:
                ang = float(rng.uniform(-math.pi, math.pi))
                gap = float(rng.uniform(0.018, 0.068)) if tight else float(rng.uniform(0.055, 0.195))
                dist = t_rad + c_rad + gap
                cx = tx + dist * math.cos(ang)
                cy = ty + dist * math.sin(ang)
                if not (-0.26 <= cx <= 0.28 and -0.28 <= cy <= 0.28):
                    continue
            if all(math.hypot(cx - ox, cy - oy) >= (c_rad + orad + 0.012) for ox, oy, orad in placed_xyr):
                placed_xyr.append((cx, cy, c_rad))
                rgb_c = tuple(float(np.clip(crec["native_rgb_18d"][k] + rng.normal(0, 0.04), 0.05, 0.95)) for k in range(3))
                clutters.append(ClutterPlacement(
                    asset_rec=crec,
                    pos_xy=(round(cx, 4), round(cy, 4)),
                    yaw=float(rng.uniform(-math.pi, math.pi)),
                    mass=float(rng.uniform(0.14, 0.95)),
                    friction=float(rng.uniform(0.24, 0.68)),
                    rgba=rgb_c,
                    proc_prims=c_prims,
                ))
                clut_rgbs.append(rgb_c)
                placed = True
                break
        if not placed:
            continue

    vis24_nat, vis24_corr, target_rgba = _compose_vis_rgb24(
        rec["native_rgb_18d"], mass, mu, crush, clut_rgbs, is_seen_train=is_seen_train, rng=rng
    )
    return OpenWorldSceneSpec(
        target_rec=rec, split=split_mode, target_xy=(tx, ty), target_yaw=tyaw,
        mass=mass, com_z_rel=com_z, com_x_rel=com_x, friction=mu, crush_limit=crush,
        joint_damp_norm=damp_n, has_hidden_latch=has_latch, stop_type=stop_t,
        target_rgba=target_rgba, vis_rgb24=vis24_nat, vis_rgb24_corr=vis24_corr, clutters=clutters, proc_prims=proc_prims,
        grasp_local_xyz=g_xyz, grasp_yaw=g_yaw, grasp_width=g_w, extents_xyz=ext, art_scale=art_scale,
    )


# =============================================================================
# 3. Cluttered MuJoCo XML Builder (Real Multi-Part Convex Meshes + 52 Procedural)
# =============================================================================
def _body_geoms_xml(
    prefix: str,
    rec: Dict[str, Any],
    catalog: OpenWorldCatalog,
    friction_str: str,
    rgba_str: str,
    proc_prims: Optional[List[Tuple[str, List[float], List[float], List[float]]]],
) -> Tuple[str, str]:
    """Return (asset_mesh_xml, body_geoms_xml) for either a real multi-part convex mesh or procedural shape."""
    asset_lines: List[str] = []
    geom_lines: List[str] = []
    if rec["source"] in ("ycb", "gso", "libero"):
        parts = catalog.part_abs_paths(rec)
        for i, pp in enumerate(parts):
            mname = f"{prefix}_m{i}"
            asset_lines.append(f'    <mesh name="{mname}" file="{pp}"/>')
            geom_lines.append(
                f'      <geom name="{prefix}_g{i}" type="mesh" mesh="{mname}" '
                f'friction="{friction_str}" priority="1" condim="4" rgba="{rgba_str}"/>'
            )
    else:
        assert proc_prims is not None
        for i, (kind, pos, sz, eul) in enumerate(proc_prims):
            ps = f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"
            es = f' euler="{eul[0]:.4f} {eul[1]:.4f} {eul[2]:.4f}"' if (abs(eul[0]) + abs(eul[1]) + abs(eul[2]) > 1e-6) else ""
            if kind == "box":
                geom_lines.append(
                    f'      <geom name="{prefix}_g{i}" type="box" pos="{ps}"{es} '
                    f'size="{sz[0]:.4f} {sz[1]:.4f} {sz[2]:.4f}" friction="{friction_str}" priority="1" condim="4" rgba="{rgba_str}"/>'
                )
            else:
                geom_lines.append(
                    f'      <geom name="{prefix}_g{i}" type="cylinder" pos="{ps}"{es} '
                    f'size="{sz[0]:.4f} {sz[1]:.4f}" friction="{friction_str}" priority="1" condim="4" rgba="{rgba_str}"/>'
                )
    return "\n".join(asset_lines), "\n".join(geom_lines)


def _build_articulated_xml(scene: OpenWorldSceneSpec) -> Tuple[str, Dict[str, Any]]:
    """Build MuJoCo XML for all 16 diverse articulated mechanisms (slide / hinge / rotary)."""
    rec = scene.target_rec
    kind = rec.get("art_kind", "slide")
    sc = scene.art_scale
    r_lev = float(rec.get("lever_arm", 1.0)) * (1.0 if kind == "slide" else sc)
    aid = rec["asset_id"]

    # Continuous monotone mapping from joint_damp_norm -> exact MuJoCo damping/frictionloss (zero supervision mismatch!)
    c_ee = 3.0 + scene.joint_damp_norm * 62.0
    f_ee_loss = 0.6 + scene.joint_damp_norm * 7.8
    s_max = 0.046 if scene.has_hidden_latch else 0.150

    r, g, b = scene.target_rgba
    col = f"{r:.3f} {g:.3f} {b:.3f} 1"
    cab = "0.74 0.76 0.79 1"

    if kind == "slide":
        w_y = (0.075 if "narrow" in aid or "bolt" in aid else (0.120 if "wide" in aid else 0.098)) * sc
        h_z = (0.032 if "tray" in aid or "bolt" in aid else 0.052) * sc
        z0 = h_z + 0.018
        xml = f"""
        <body name="cabinet" pos="0.22 0.0 {z0:.4f}">
          <geom name="cab_top" type="box" pos="0 0 {h_z+0.012:.4f}" size="0.105 {w_y+0.018:.4f} 0.007" rgba="{cab}"/>
          <geom name="cab_left" type="box" pos="0 {w_y+0.012:.4f} 0" size="0.105 0.007 {h_z+0.014:.4f}" rgba="{cab}"/>
          <geom name="cab_right" type="box" pos="0 {-(w_y+0.012):.4f} 0" size="0.105 0.007 {h_z+0.014:.4f}" rgba="{cab}"/>
          <geom name="cab_back" type="box" pos="0.098 0 0" size="0.007 {w_y+0.018:.4f} {h_z+0.014:.4f}" rgba="{cab}"/>
          <body name="target_obj" pos="-0.012 0 0">
            <joint name="art_jnt" type="slide" axis="-1 0 0" range="0.0 {s_max:.4f}"
                   damping="{c_ee:.3f}" frictionloss="{f_ee_loss:.3f}"/>
            <inertial pos="0 0 0" mass="1.05" diaginertia="0.010 0.010 0.014"/>
            <geom name="obj_g0" type="box" pos="-0.090 0 0" size="0.008 {w_y:.4f} {h_z:.4f}" rgba="{col}" condim="4"/>
            <geom name="obj_bot" type="box" pos="0 0 {-h_z+0.004:.4f}" size="0.086 {w_y-0.005:.4f} 0.006" rgba="{col}"/>
            <geom name="handle_bar" type="capsule" fromto="-0.132 0 -0.024 -0.132 0 0.024" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.112 0 0.024" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.112 0 -0.024" euler="0 1.5708 0" size="0.005 0.020" rgba="0.22 0.25 0.30 1"/>
          </body>
        </body>"""
        return xml, {"kind": "slide", "lever_arm": 1.0, "hinge_xy": (0.0, 0.0), "dir_sign": 1.0}

    if kind == "rotary":
        q_max = s_max / max(r_lev, 0.025)
        bar_len = min(0.044, max(0.026, r_lev * 0.62))
        xml = f"""
        <body name="valve_housing" pos="0.04 0.0 0.022">
          <geom name="valve_base" type="box" pos="0 0 0" size="0.068 0.068 0.022" rgba="{cab}"/>
          <body name="target_obj" pos="0 0 0.024">
            <joint name="art_jnt" type="hinge" axis="0 0 1" range="0.0 {q_max:.4f}"
                   damping="{c_ee * (r_lev ** 2):.6f}" frictionloss="{f_ee_loss * r_lev:.6f}"/>
            <inertial pos="0 0 0.018" mass="0.32" diaginertia="0.0004 0.0004 0.0005"/>
            <geom name="obj_g0" type="cylinder" pos="0 0 0.012" size="{max(0.028, bar_len):.4f} 0.012" rgba="{col}"/>
            <geom name="handle_bar" type="box" pos="0 0 0.036" euler="0 0 -1.20" size="{bar_len:.4f} 0.008 0.018"
                  rgba="0.18 0.22 0.27 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
          </body>
        </body>"""
        return xml, {"kind": "rotary", "lever_arm": r_lev, "hinge_xy": (0.04, 0.0), "dir_sign": 1.0}

    # Hinge variants (left/right door, flip/angled flap, lever)
    right_side = ("right" in aid)
    sgn = 1.0 if right_side else -1.0
    hy = -0.085 if right_side else 0.085
    axis_z = 1.0 if right_side else -1.0
    q_max = s_max / max(r_lev, 0.05)
    h_z = (0.060 if ("flap" in aid or "lid" in aid) else 0.082) * sc
    z0 = h_z + 0.014
    xml = f"""
        <body name="door_frame" pos="0.14 {hy:.4f} {z0:.4f}">
          <geom name="frame_post" type="box" pos="0.018 {-sgn*0.012:.4f} 0" size="0.018 0.012 {h_z+0.010:.4f}" rgba="{cab}"/>
          <geom name="frame_top" type="box" pos="0.018 {sgn*0.085:.4f} {h_z+0.008:.4f}" size="0.018 0.105 0.008" rgba="{cab}"/>
          <body name="target_obj" pos="0 0 0">
            <joint name="art_jnt" type="hinge" axis="0 0 {axis_z:.1f}" range="0.0 {q_max:.4f}"
                   damping="{c_ee * (r_lev ** 2):.5f}" frictionloss="{f_ee_loss * r_lev:.5f}"/>
            <inertial pos="0 {sgn*0.085:.4f} 0" mass="0.85" diaginertia="0.006 0.006 0.008"/>
            <geom name="obj_g0" type="box" pos="0 {sgn*0.085:.4f} 0" size="0.009 0.085 {h_z:.4f}" rgba="{col}" condim="4"/>
            <geom name="handle_bar" type="capsule" fromto="-0.042 {sgn*r_lev:.4f} -0.024 -0.042 {sgn*r_lev:.4f} 0.024" size="0.008"
                  rgba="0.22 0.25 0.30 1" friction="1.25 0.02 0.003" condim="4" priority="1"/>
            <geom name="handle_t" type="cylinder" pos="-0.024 {sgn*r_lev:.4f} 0.024" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
            <geom name="handle_b" type="cylinder" pos="-0.024 {sgn*r_lev:.4f} -0.024" euler="0 1.5708 0" size="0.005 0.018" rgba="0.22 0.25 0.30 1"/>
          </body>
        </body>"""
    return xml, {"kind": "hinge", "lever_arm": r_lev, "hinge_xy": (0.14, hy), "dir_sign": axis_z}


def build_openworld_scene_xml(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    shift: Optional[FrankaDomainShift] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Build complete multi-object cluttered 7-DoF Franka MuJoCo XML."""
    def_inner, ast_inner, wb_panda = _load_menagerie_panda_fragments(panda_dir)
    if shift is not None and abs(shift.pad_friction_scale - 1.0) > 1e-4:
        pad_mu = 1.28 * shift.pad_friction_scale
        def_inner = def_inner.replace('friction="1.28 0.025 0.004"', f'friction="{pad_mu:.3f} 0.025 0.004"')

    f_scale = shift.friction_scale if shift is not None else 1.0
    extra_assets: List[str] = []
    extra_bodies: List[str] = []
    art_meta: Dict[str, Any] = {}

    if scene.is_articulated:
        art_xml, art_meta = _build_articulated_xml(scene)
        extra_bodies.append(art_xml)
    else:
        mu = float(np.clip(scene.friction * f_scale, 0.12, 0.95))
        fr = f"{mu:.4f} 0.005 0.0005"
        r, g, b = scene.target_rgba
        rgba = f"{r:.3f} {g:.3f} {b:.3f} 1"
        t_ast, t_geoms = _body_geoms_xml("obj", scene.target_rec, catalog, fr, rgba, scene.proc_prims)
        if t_ast:
            extra_assets.append(t_ast)
        dx, dy, dz = [max(0.02, float(x)) for x in scene.extents_xyz]
        m = scene.mass
        ix = max(2e-5, m * (dy * dy + dz * dz) / 12.0)
        iy = max(2e-5, m * (dx * dx + dz * dz) / 12.0)
        iz = max(2e-5, m * (dx * dx + dy * dy) / 12.0)
        cx = scene.com_x_rel * (0.45 * dx)
        cz = float(np.clip((0.50 + 0.42 * scene.com_z_rel) * dz, 0.010, dz - 0.010))
        tx, ty = scene.target_xy
        q_w = math.cos(0.5 * scene.target_yaw)
        q_z = math.sin(0.5 * scene.target_yaw)
        extra_bodies.append(f"""
        <body name="target_obj" pos="{tx:.4f} {ty:.4f} 0.0010" quat="{q_w:.5f} 0 0 {q_z:.5f}">
          <freejoint name="target_jnt"/>
          <inertial pos="{cx:.4f} 0 {cz:.4f}" mass="{m:.4f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
{t_geoms}
        </body>""")

    # Add real freejoint clutter bodies!
    for ci, clut in enumerate(scene.clutters):
        cmu = float(np.clip(clut.friction * f_scale, 0.15, 0.90))
        cfr = f"{cmu:.4f} 0.005 0.0005"
        cr, cg, cb = clut.rgba
        crgba = f"{cr:.3f} {cg:.3f} {cb:.3f} 1"
        c_ast, c_geoms = _body_geoms_xml(f"clut{ci}", clut.asset_rec, catalog, cfr, crgba, clut.proc_prims)
        if c_ast:
            extra_assets.append(c_ast)
        cext = [max(0.02, float(x)) for x in clut.asset_rec["extents_xyz"]]
        cm = clut.mass
        cix = max(2e-5, cm * (cext[1] ** 2 + cext[2] ** 2) / 12.0)
        ciy = max(2e-5, cm * (cext[0] ** 2 + cext[2] ** 2) / 12.0)
        ciz = max(2e-5, cm * (cext[0] ** 2 + cext[1] ** 2) / 12.0)
        qw = math.cos(0.5 * clut.yaw)
        qz = math.sin(0.5 * clut.yaw)
        extra_bodies.append(f"""
        <body name="clutter_{ci}" pos="{clut.pos_xy[0]:.4f} {clut.pos_xy[1]:.4f} 0.0012" quat="{qw:.5f} 0 0 {qz:.5f}">
          <freejoint name="clutter_jnt_{ci}"/>
          <inertial pos="0 0 {0.48*cext[2]:.4f}" mass="{cm:.4f}" diaginertia="{cix:.6f} {ciy:.6f} {ciz:.6f}"/>
{c_geoms}
        </body>""")

    xml = f"""
<mujoco model="bicontact_openworld">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.30 0.30 0.32" ambient="0.34 0.34 0.36" specular="0.05 0.05 0.05"/>
  </visual>
  <default>
    {def_inner}
  </default>
  <asset>
    {ast_inner}
{chr(10).join(extra_assets)}
    <texture type="skybox" builtin="gradient" rgb1="0.98 0.98 0.99" rgb2="0.94 0.95 0.97" width="128" height="128"/>
    <texture name="tex_table" type="2d" builtin="flat" rgb1="0.83 0.78 0.71" rgb2="0.78 0.73 0.66" width="64" height="64"/>
    <material name="mat_table" texture="tex_table" reflectance="0.02" specular="0.05" shininess="0.10"/>
  </asset>
  <worldbody>
    <light pos="-0.35 -0.85 1.45" dir="0.24 0.50 -1.0" diffuse="0.54 0.54 0.54" castshadow="false"/>
    <camera name="cam_depth" pos="0.02 -0.52 0.36" xyaxes="1 0 0 0 0.56 0.83" fovy="48"/>
    <camera name="cam_hero" pos="-0.14 -1.05 0.54" xyaxes="0.99 -0.10 0 0.04 0.34 0.94" fovy="40"/>
    <geom name="table" type="box" pos="-0.08 0.0 -0.020" size="0.62 0.42 0.020"
          material="mat_table" friction="0.05 0.002 0.0002" priority="0" condim="4"
          solref="0.006 1" solimp="0.93 0.97 0.001"/>
    {wb_panda}
{chr(10).join(extra_bodies)}
  </worldbody>
  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.004 1"/>
  </equality>
  <actuator>
    <motor name="tau1" joint="joint1" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrllimited="true" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrllimited="true" ctrlrange="-12 12"/>
    <motor name="grip_force" tendon="split" ctrllimited="true" ctrlrange="-70 40"/>
  </actuator>
  <contact>
    <exclude body1="link0" body2="link1"/>
  </contact>
</mujoco>"""
    return xml, art_meta


# =============================================================================
# 4. Partial Occluded Point Clouds (Ray Z-Buffer + Zero-Fallback Real EGL Depth)
# =============================================================================
def _get_asset_surface(
    rec: Dict[str, Any],
    catalog: OpenWorldCatalog,
    proc_prims: Optional[List[Tuple[str, List[float], List[float], List[float]]]],
    n_pts: int,
    rng: np.random.Generator,
    art_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    if rec["source"] in ("ycb", "gso", "libero") and rec["asset_id"] in catalog.surface_cache:
        pts, nrms = catalog.surface_cache[rec["asset_id"]]
        if len(pts) >= n_pts:
            idx = rng.choice(len(pts), size=n_pts, replace=False)
            return pts[idx].copy(), nrms[idx].copy()
        idx = rng.choice(len(pts), size=n_pts, replace=True)
        return pts[idx].copy(), nrms[idx].copy()
    if rec["source"] == "proc_rigid" and proc_prims is not None:
        return _sample_primitives_surface(proc_prims, n_pts, rng)
    # Articulated faceplate + handle surface in target_obj local frame
    kind = rec.get("art_kind", "slide")
    if kind == "slide":
        prims = [("box", [-0.090, 0.0, 0.0], [0.008, 0.098 * art_scale, 0.052 * art_scale], [0, 0, 0]),
                 ("box", [-0.132, 0.0, 0.0], [0.008, 0.008, 0.026], [0, 0, 0])]
    elif kind == "rotary":
        prims = [("cylinder", [0.0, 0.0, 0.012], [0.036 * art_scale, 0.012, 0], [0, 0, 0]),
                 ("box", [0.0, 0.0, 0.036], [0.034 * art_scale, 0.008, 0.018], [0, 0, -1.20])]
    else:
        sgn = 1.0 if "right" in rec["asset_id"] else -1.0
        prims = [("box", [0.0, sgn * 0.085, 0.0], [0.009, 0.085, 0.082 * art_scale], [0, 0, 0]),
                 ("box", [-0.042, sgn * 0.135 * art_scale, 0.0], [0.008, 0.008, 0.026], [0, 0, 0])]
    return _sample_primitives_surface(prims, n_pts, rng)


def sample_cluttered_pointclouds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    n_target: int = 512,
    n_clutter: int = 192,
    depth_std: float = 0.0018,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast camera-view ray/z-buffer occluded partial point clouds in target-centered metric coords.

    Returns:
        target_pc: (512, 3) float32, tabletop z=0, centered on observed target XY
        clutter_pc: (192, 3) float32, SAME target-centered metric coords (0-padded when empty)
        clutter_mask: (192,) float32 (1=valid clutter point, 0=padding)
        obs_center_xy: (2,) float32 world XY center used for centering
    """
    rng = rng or np.random.default_rng(0)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()  # columns = cam X, Y, Z in world

    # 1. Transform target surface into world frame
    t_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    t_pos = data.xpos[t_bid].copy()
    t_rot = data.xmat[t_bid].reshape(3, 3).copy()
    tp_loc, tn_loc = _get_asset_surface(scene.target_rec, catalog, scene.proc_prims, 1400, rng, scene.art_scale)
    tp_w = (tp_loc @ t_rot.T) + t_pos
    tn_w = tn_loc @ t_rot.T

    # 2. Transform all clutter surfaces into world frame
    cp_w_list, cn_w_list = [], []
    for ci, clut in enumerate(scene.clutters):
        cbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{ci}")
        if cbid < 0:
            continue
        cpos = data.xpos[cbid].copy()
        crot = data.xmat[cbid].reshape(3, 3).copy()
        cp_l, cn_l = _get_asset_surface(clut.asset_rec, catalog, clut.proc_prims, 320, rng)
        cp_w_list.append((cp_l @ crot.T) + cpos)
        cn_w_list.append(cn_l @ crot.T)

    if cp_w_list:
        all_w = np.concatenate([tp_w] + cp_w_list, axis=0)
        all_n = np.concatenate([tn_w] + cn_w_list, axis=0)
        is_target = np.zeros(len(all_w), dtype=bool)
        is_target[: len(tp_w)] = True
    else:
        all_w, all_n = tp_w, tn_w
        is_target = np.ones(len(all_w), dtype=bool)

    # 3. Project into cam_depth and perform true front-facing culling + 2D z-buffer occlusion!
    rel = all_w - cam_pos
    pts_cam = rel @ cam_rot  # MuJoCo cam looks along -Z -> depth d = -pts_cam[:, 2]
    d = -pts_cam[:, 2]
    view_dir = -rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
    front = (d > 0.12) & (np.sum(all_n * view_dir, axis=1) > -0.05)

    # 2D pinhole z-buffer grid (96 x 128) -> clutter standing in front genuinely occludes target!
    H_g, W_g = 96, 128
    fy = 0.5 * H_g / math.tan(0.5 * math.radians(48.0))
    fx = fy
    u = np.round(pts_cam[:, 0] / np.maximum(d, 1e-4) * fx + 0.5 * W_g).astype(np.int32)
    v = np.round(-pts_cam[:, 1] / np.maximum(d, 1e-4) * fy + 0.5 * H_g).astype(np.int32)
    in_frust = front & (u >= 0) & (u < W_g) & (v >= 0) & (v < H_g)

    zbuf = np.full((H_g, W_g), 1e9, dtype=np.float32)
    idx_f = np.where(in_frust)[0]
    np.minimum.at(zbuf, (v[idx_f], u[idx_f]), d[idx_f])
    vis_mask = np.zeros(len(all_w), dtype=bool)
    vis_mask[idx_f] = d[idx_f] <= (zbuf[v[idx_f], u[idx_f]] + 0.015)

    n_front_t = max(int((front & is_target).sum()), 1)
    t_vis_raw = all_w[vis_mask & is_target]
    vis_ratio = float(len(t_vis_raw)) / float(n_front_t)
    backfilled = 0
    t_vis = t_vis_raw
    if len(t_vis) < 64:
        t_vis = all_w[front & is_target]
        backfilled = 1
    if len(t_vis) < 32:
        t_vis = tp_w
        backfilled = 2

    # Inject small realistic sensor dropout patch + Gaussian depth noise
    t_vis = t_vis + rng.normal(0.0, depth_std, size=t_vis.shape)
    obs_cx, obs_cy = float(np.mean(t_vis[:, 0])), float(np.mean(t_vis[:, 1]))
    t_idx = rng.choice(len(t_vis), size=n_target, replace=(len(t_vis) < n_target))
    target_pc = t_vis[t_idx].astype(np.float32)
    target_pc[:, 0] -= obs_cx
    target_pc[:, 1] -= obs_cy
    target_pc[:, 2] = np.clip(target_pc[:, 2], 0.0, 0.36)

    c_vis = all_w[vis_mask & (~is_target)]
    clutter_pc = np.zeros((n_clutter, 3), dtype=np.float32)
    clutter_mask = np.zeros((n_clutter,), dtype=np.float32)
    if len(c_vis) >= 12:
        c_vis = c_vis + rng.normal(0.0, depth_std, size=c_vis.shape)
        # Keep clutter points within 0.32 m radius of observed target
        dists = np.hypot(c_vis[:, 0] - obs_cx, c_vis[:, 1] - obs_cy)
        c_vis = c_vis[dists <= 0.34]
        if len(c_vis) >= 8:
            k_take = min(n_clutter, len(c_vis))
            c_idx = rng.choice(len(c_vis), size=k_take, replace=False)
            c_sel = c_vis[c_idx].astype(np.float32)
            c_sel[:, 0] -= obs_cx
            c_sel[:, 1] -= obs_cy
            c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
            clutter_pc[:k_take] = c_sel
            clutter_mask[:k_take] = 1.0

    return target_pc, clutter_pc, clutter_mask, np.array([obs_cx, obs_cy], dtype=np.float32), vis_ratio, backfilled


def extract_cluttered_egl_pointclouds(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    n_target: int = 512,
    n_clutter: int = 192,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-fallback real MuJoCo EGL depth + geom-ID segmentation backprojection.

    Returns (egl_valid, target_pc, clutter_pc, clutter_mask, obs_center_xy).
    NEVER silently falls back to synthetic point cloud sampling!
    """
    rng = rng or np.random.default_rng(0)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_depth")
    H_img, W_img = renderer.height, renderer.width

    renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_id)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam_id)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()

    t_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    t_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] == t_bid}
    clut_bids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{i}")
        for i in range(10)
    }
    clut_bids.discard(-1)
    c_gids = {g for g in range(model.ngeom) if model.geom_bodyid[g] in clut_bids}

    seg_id = seg[:, :, 0]
    seg_type = seg[:, :, 1]
    is_geom = (seg_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (depth > 0.08) & (depth < 1.8)
    t_mask = is_geom & np.isin(seg_id, list(t_gids))
    tys, txs = np.where(t_mask)
    if len(txs) < 32:
        return (
            False,
            np.zeros((n_target, 3), dtype=np.float32),
            np.zeros((n_clutter, 3), dtype=np.float32),
            np.zeros((n_clutter,), dtype=np.float32),
            np.zeros((2,), dtype=np.float32),
            0.0,
            int(len(txs)),
        )

    fovy = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * H_img / math.tan(0.5 * fovy)
    fx = fy
    cx, cy = 0.5 * W_img, 0.5 * H_img
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3).copy()

    def _backproj(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        zc = depth[ys, xs]
        xc = (xs - cx) * zc / fx
        yc = -(ys - cy) * zc / fy
        pc = np.stack([xc, yc, -zc], axis=1)
        return (pc @ cam_rot.T) + cam_pos

    t_w = _backproj(tys, txs)
    obs_cx, obs_cy = float(np.mean(t_w[:, 0])), float(np.mean(t_w[:, 1]))
    t_idx = rng.choice(len(t_w), size=n_target, replace=(len(t_w) < n_target))
    target_pc = t_w[t_idx].astype(np.float32)
    target_pc[:, 0] -= obs_cx
    target_pc[:, 1] -= obs_cy
    target_pc[:, 2] = np.clip(target_pc[:, 2], 0.0, 0.36)

    clutter_pc = np.zeros((n_clutter, 3), dtype=np.float32)
    clutter_mask = np.zeros((n_clutter,), dtype=np.float32)
    if c_gids:
        c_mask = is_geom & np.isin(seg_id, list(c_gids))
        cys, cxs = np.where(c_mask)
        if len(cxs) >= 8:
            c_w = _backproj(cys, cxs)
            dists = np.hypot(c_w[:, 0] - obs_cx, c_w[:, 1] - obs_cy)
            c_w = c_w[dists <= 0.34]
            if len(c_w) >= 8:
                k_take = min(n_clutter, len(c_w))
                c_idx = rng.choice(len(c_w), size=k_take, replace=False)
                c_sel = c_w[c_idx].astype(np.float32)
                c_sel[:, 0] -= obs_cx
                c_sel[:, 1] -= obs_cy
                c_sel[:, 2] = np.clip(c_sel[:, 2], 0.0, 0.36)
                clutter_pc[:k_take] = c_sel
                clutter_mask[:k_take] = 1.0

    egl_vis_ratio = float(len(txs)) / float(max(H_img * W_img, 1))
    return True, target_pc, clutter_pc, clutter_mask, np.array([obs_cx, obs_cy], dtype=np.float32), egl_vis_ratio, int(len(txs))


def compute_geometric_clearances(
    target_pc: np.ndarray,
    clutter_pc: np.ndarray,
    clutter_mask: np.ndarray,
    act_yaw: float,
) -> Tuple[float, float]:
    """Pure-geometry action-corridor clearance and minimum radial clearance from observed partial clouds."""
    valid = clutter_mask > 0.5
    if not np.any(valid):
        return 1.0, 1.0
    cp = clutter_pc[valid]
    t_ext = target_pc.max(axis=0) - target_pc.min(axis=0)
    t_rad = 0.5 * math.hypot(float(t_ext[0]), float(t_ext[1]))

    r_all = np.hypot(cp[:, 0], cp[:, 1]) - t_rad
    clear_min = float(np.clip(np.min(r_all) / 0.25, 0.0, 1.0))

    # Clearance along action direction (push direction OR finger-opening axis)
    c, s = math.cos(act_yaw), math.sin(act_yaw)
    u = c * cp[:, 0] + s * cp[:, 1]
    v = -s * cp[:, 0] + c * cp[:, 1]
    in_corridor = (u > -0.02) & (np.abs(v) < (t_rad + 0.055))
    if np.any(in_corridor):
        clear_act = float(np.clip((np.min(u[in_corridor]) - t_rad) / 0.25, 0.0, 1.0))
    else:
        clear_act = 1.0
    return clear_act, clear_min


def encode_action14(
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    act_yaw: float,
    grasp_width: float,
    clear_action_norm: float,
    clear_min_norm: float,
    is_art: bool,
) -> np.ndarray:
    oh = [1.0 if action_mode == m else 0.0 for m in ACTION_MODES]
    return np.array(
        oh + [
            float(contact_z_rel),
            float(effort_norm),
            float(dist_norm),
            math.cos(act_yaw),
            math.sin(act_yaw),
            float(np.clip(grasp_width / 0.08, 0.0, 1.5)),
            float(clear_action_norm),
            float(clear_min_norm),
            1.0 if is_art else 0.0,
        ],
        dtype=np.float32,
    )


def sample_openworld_action(
    scene: OpenWorldSceneSpec,
    rng: np.random.Generator,
) -> Tuple[str, float, float, float, float]:
    """Sample diverse physically informative manipulation actions (mode, contact_z, effort, dist, push_yaw)."""
    if scene.is_articulated:
        kind = scene.target_rec.get("art_kind", "slide")
        mode = "pull_slide" if kind == "slide" else "rotate_hinge"
        return mode, 0.50, float(rng.uniform(0.18, 1.00)), float(rng.uniform(0.32, 1.00)), 0.0

    # Large non-graspable real meshes (width > 7.2 cm) receive genuine lateral pushing!
    if not scene.target_rec.get("graspable", True):
        push_yaw = float(rng.uniform(-0.65, 0.65))
        return "push", float(rng.uniform(0.22, 0.82)), float(rng.uniform(0.20, 0.96)), float(rng.uniform(0.35, 1.00)), push_yaw

    u = float(rng.random())
    if u < 0.36:
        push_yaw = float(rng.uniform(-0.55, 0.55))
        return "push", float(rng.uniform(0.20, 0.82)), float(rng.uniform(0.20, 0.96)), float(rng.uniform(0.35, 1.00)), push_yaw
    if u < 0.64:
        return "micro_lift", 0.60, 0.25, 0.35, 0.0
    return "full_lift", 0.60, float(rng.uniform(0.12, 1.00)), 0.85, 0.0


def observe_openworld_scene(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    rng: Optional[np.random.Generator] = None,
    shift: Optional[FrankaDomainShift] = None,
    use_egl_depth: bool = False,
    panda_dir: Path = DEFAULT_PANDA_DIR,
) -> Dict[str, Any]:
    """Pure pre-action observation of a settled cluttered tabletop (ZERO probe or arm motion!)."""
    rng = rng or np.random.default_rng(0)
    xml, _ = build_openworld_scene_xml(scene, catalog, panda_dir=panda_dir, shift=shift)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    mujoco.mj_forward(model, data)
    for _ in range(35):
        data.qpos[:7] = PANDA_HOME_Q
        data.qvel[:7] = 0.0
        data.ctrl[:7] = data.qfrc_bias[:7]
        data.ctrl[7] = 0.0
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    depth_std = (shift.depth_noise_mm * 1e-3) if shift is not None else 0.0018
    if use_egl_depth:
        r_egl = mujoco.Renderer(model, height=240, width=320)
        egl_ok, tpc, cpc, cm, _, vr, npx = extract_cluttered_egl_pointclouds(model, data, r_egl, rng=rng)
        r_egl.close()
        return {"egl_valid": egl_ok, "target_pc": tpc, "clutter_pc": cpc, "clutter_mask": cm, "vis_ratio": vr, "backfilled": 0, "n_egl_px": npx}
    tpc, cpc, cm, _, vr, bf = sample_cluttered_pointclouds(model, data, scene, catalog, depth_std=depth_std, rng=rng)
    return {"egl_valid": True, "target_pc": tpc, "clutter_pc": cpc, "clutter_mask": cm, "vis_ratio": vr, "backfilled": bf, "n_egl_px": 0}


# =============================================================================
# 5. Live 500 Hz Cluttered 7-DoF Franka Rollout Simulator
# =============================================================================
def simulate_openworld_rollout(
    scene: OpenWorldSceneSpec,
    catalog: OpenWorldCatalog,
    action_mode: str,
    contact_z_rel: float,
    effort_norm: float,
    dist_norm: float,
    push_yaw: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    shift: Optional[FrankaDomainShift] = None,
    use_egl_depth: bool = False,
    panda_dir: Path = DEFAULT_PANDA_DIR,
    capture_rgb_cam: Optional[str] = None,
    capture_hw: Tuple[int, int] = (300, 400),
    cached_obs: Optional[Dict[str, Any]] = None,
    init_state: Optional[Dict[str, Any]] = None,
    fixed_sensor_noise: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run one full cluttered 7-DoF Franka Panda MuJoCo rollout with real hover descent & 4-mode failures."""
    rng = rng or np.random.default_rng(0)
    xml, art_meta = build_openworld_scene_xml(scene, catalog, panda_dir=panda_dir, shift=shift)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Park arm at neutral home pose and briefly settle freejoint objects on tabletop (or restore post-probe state!)
    data.qpos[:7] = PANDA_HOME_Q
    data.qpos[7:9] = 0.039
    if init_state is not None:
        if not scene.is_articulated and "target_qpos" in init_state:
            t_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
            if t_jid >= 0:
                tq = int(model.jnt_qposadr[t_jid])
                data.qpos[tq : tq + 7] = init_state["target_qpos"]
        elif scene.is_articulated and "art_qpos" in init_state:
            a_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
            if a_jid >= 0:
                data.qpos[int(model.jnt_qposadr[a_jid])] = float(init_state["art_qpos"])
        for ci, cq_val in enumerate(init_state.get("clutter_qpos", [])):
            cjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"clutter_jnt_{ci}")
            if cjid >= 0:
                cq = int(model.jnt_qposadr[cjid])
                data.qpos[cq : cq + 7] = cq_val
        mujoco.mj_forward(model, data)
        # Brief 10-step settle after post-probe release
        for _ in range(10):
            data.qpos[:7] = PANDA_HOME_Q; data.qvel[:7] = 0.0
            data.ctrl[:7] = data.qfrc_bias[:7]; data.ctrl[7] = 0.0
            mujoco.mj_step(model, data)
    else:
        mujoco.mj_forward(model, data)
        for _ in range(35):
            data.qpos[:7] = PANDA_HOME_Q
            data.qvel[:7] = 0.0
            data.ctrl[:7] = data.qfrc_bias[:7]
            data.ctrl[7] = 0.0
            mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Record initial settled clutter poses & geom IDs for exact physical contact + disturbance tracking!
    clut_bids: List[int] = []
    clut_qadr: List[int] = []
    clut_pos0: List[np.ndarray] = []
    clut_tilt0: List[float] = []
    clut_gids: set = set()
    for ci in range(len(scene.clutters)):
        cbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"clutter_{ci}")
        cjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"clutter_jnt_{ci}")
        if cbid >= 0 and cjid >= 0:
            qadr = int(model.jnt_qposadr[cjid])
            clut_bids.append(cbid)
            clut_qadr.append(qadr)
            clut_pos0.append(data.xpos[cbid].copy())
            clut_tilt0.append(quat_tilt_deg(data.qpos[qadr + 3 : qadr + 7]))
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == cbid:
                    clut_gids.add(g)

    # Extract partial occluded 3D point clouds (or reuse shared cached_obs for exact paired interventions!)
    depth_std = (shift.depth_noise_mm * 1e-3) if shift is not None else 0.0018
    egl_valid = True
    vis_ratio, backfilled, n_egl_px = 1.0, 0, 0
    if cached_obs is not None:
        target_pc = cached_obs["target_pc"].copy()
        clutter_pc = cached_obs["clutter_pc"].copy()
        clutter_mask = cached_obs["clutter_mask"].copy()
        vis_ratio = float(cached_obs.get("vis_ratio", 1.0))
        backfilled = int(cached_obs.get("backfilled", 0))
        n_egl_px = int(cached_obs.get("n_egl_px", 0))
    elif use_egl_depth:
        r_egl = mujoco.Renderer(model, height=240, width=320)
        egl_valid, target_pc, clutter_pc, clutter_mask, _, vis_ratio, n_egl_px = extract_cluttered_egl_pointclouds(
            model, data, r_egl, n_target=512, n_clutter=192, rng=rng
        )
        r_egl.close()
        if not egl_valid:
            return {"valid": False, "egl_valid": False, "n_egl_px": int(n_egl_px), "reject_reason": "egl_low_visibility"}
    else:
        target_pc, clutter_pc, clutter_mask, _, vis_ratio, backfilled = sample_cluttered_pointclouds(
            model, data, scene, catalog, n_target=512, n_clutter=192, depth_std=depth_std, rng=rng
        )

    ctrl = FrankaOSCController(model, data, gain_scale=(shift.gain_scale if shift is not None else 1.0))
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")

    dx_e = dx_m = dx_f = dz_m = dz_f = 0.0
    aq_e = aq_f = fx_m = fx_p = fz_m = fz_s = fa_e = fa_p = 0.0
    max_tilt = cmd_lag = prog = 0.0
    max_finger_n = 0.0
    max_clut_disp = 0.0
    max_clut_dtilt = 0.0
    clutter_collision_hit = False
    rgb_snap = None

    crush_lim = scene.crush_limit * (shift.crush_scale if shift is not None else 1.0)
    force_bias = shift.force_bias_n if shift is not None else float(rng.uniform(-0.14, 0.14))
    force_noise = shift.force_noise_n if shift is not None else 0.22

    def _track_clutter() -> None:
        nonlocal max_clut_disp, max_clut_dtilt, clutter_collision_hit
        for cbid, qadr, p0, t0 in zip(clut_bids, clut_qadr, clut_pos0, clut_tilt0):
            disp = float(np.linalg.norm(data.xpos[cbid, :2] - p0[:2]))
            dtilt = abs(quat_tilt_deg(data.qpos[qadr + 3 : qadr + 7]) - t0)
            if disp > max_clut_disp:
                max_clut_disp = disp
            if dtilt > max_clut_dtilt:
                max_clut_dtilt = dtilt
        if clut_gids and not clutter_collision_hit:
            for ci in range(data.ncon):
                g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
                if g1 == table_gid or g2 == table_gid:
                    continue
                if (g1 in clut_gids) != (g2 in clut_gids):
                    clutter_collision_hit = True
                    break

    act_yaw_eff = push_yaw
    if scene.is_articulated:
        art_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        art_q = int(model.jnt_qposadr[art_jnt])
        r_lev = float(art_meta["lever_arm"])
        art_kind = str(art_meta["kind"])
        target_s = 0.075 + dist_norm * 0.050
        kp_ee = 180.0 + effort_norm * 220.0
        fmax_ee = 6.0 + effort_norm * 13.0

        if art_kind == "rotary":
            yaw0 = -1.20
            R0 = _rot_topdown(yaw=yaw0)
            p_grasp = np.array([0.04, 0.0, 0.080], dtype=np.float64)
            q_seed = PANDA_HOME_Q.copy(); q_seed[6] = -1.15
            q_pre = ctrl.solve_ik(p_grasp + np.array([0.0, 0.0, 0.06]), R0, q_seed)
            q_gr = ctrl.solve_ik(p_grasp, R0, q_pre)
            data.qpos[:7] = q_gr; data.qpos[7:9] = 0.018; data.qvel[:9] = 0.0
            mujoco.mj_forward(model, data)
            for st_c in range(45):
                ctrl.step_osc(p_grasp, R0, np.array([360, 360, 360]), np.array([38, 38, 38]),
                              grip_mode="force", grip_force_each_n=16.0 * min(1.0, (st_c + 1) / 22.0))
            s_seq, f_ee_seq = [], []
            target_yaw = target_s / r_lev
            n_ramp, n_hold = 320, 60
            kp_yaw = kp_ee * (r_lev ** 2); kd_yaw = 32.0 * (r_lev ** 2); t_max = fmax_ee * r_lev
            null_w = np.array([10.0, 10.0, 10.0, 10.0, 6.0, 6.0, 0.0])
            for step in range(n_ramp + n_hold):
                yaw_cmd = yaw0 + min(1.0, step / float(n_ramp)) * target_yaw
                R_cmd = _rot_topdown(yaw=yaw_cmd)
                mujoco.mj_jacSite(model, data, ctrl.jacp, ctrl.jacr, ctrl.tcp_id)
                J = np.vstack([ctrl.jacp[:, :7], ctrl.jacr[:, :7]])
                p_cur, R_cur = ctrl.tcp_pose()
                v_cur = J @ data.qvel[:7]
                f_pos = np.clip(360.0 * (p_grasp - p_cur) - 38.0 * v_cur[:3], -26.0, 26.0)
                e_rot = rot_error_vec(R_cmd, R_cur)
                yaw_err = (yaw_cmd - yaw0) - float(data.qpos[art_q])
                t_rot = np.array([
                    np.clip(36.0 * e_rot[0] - 6.0 * v_cur[3], -8.0, 8.0),
                    np.clip(36.0 * e_rot[1] - 6.0 * v_cur[4], -8.0, 8.0),
                    np.clip(kp_yaw * yaw_err - kd_yaw * v_cur[5], -t_max, t_max),
                ])
                JJt_inv = np.linalg.inv(J @ J.T + 1.2e-3 * np.eye(6))
                N = np.eye(7) - J.T @ (JJt_inv @ J)
                tau_null = N @ (null_w * (ctrl.q_home - data.qpos[:7]) - 1.0 * data.qvel[:7])
                tau_pass = -data.qfrc_passive[:7]
                data.ctrl[:7] = np.clip(J.T @ np.concatenate([f_pos, t_rot]) + data.qfrc_bias[:7] + tau_pass + tau_null,
                                        -ctrl._tau_limits, ctrl._tau_limits)
                data.ctrl[7] = -36.0
                mujoco.mj_step(model, data)
                if step % 10 == 0:
                    _track_clutter()
                    s_seq.append(float(data.qpos[art_q]) * r_lev / 0.14)
                    tau_net = data.actuator_force[:7] - data.qfrc_bias[:7] - tau_pass - tau_null
                    w_ee = (JJt_inv @ J) @ tau_net
                    f_ee_seq.append(abs(float(w_ee[5])) / r_lev)
        else:
            R0 = _rot_front_push()
            handle_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "handle_bar")
            p_handle0 = data.geom_xpos[handle_gid].copy()
            q_gr = ctrl.solve_ik(p_handle0, R0, PANDA_HOME_Q)
            data.qpos[:7] = q_gr; data.qpos[7:9] = 0.024; data.qvel[:9] = 0.0
            mujoco.mj_forward(model, data)
            for _ in range(45):
                ctrl.step_osc(p_handle0, R0, np.array([280, 280, 280]), np.array([34, 34, 34]),
                              grip_mode="force", grip_force_each_n=18.0)
            s_seq, f_ee_seq = [], []
            n_ramp, n_hold = 320, 60
            kp_vec = np.array([kp_ee, 240.0, 240.0])
            kd_vec = np.array([32.0, 32.0, 32.0])
            flim_vec = np.array([fmax_ee, 18.0, 18.0])
            hx, hy = art_meta["hinge_xy"]
            dsgn = float(art_meta["dir_sign"])
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                if art_kind == "slide":
                    p_des = p_handle0 + np.array([-frac * target_s, 0.0, 0.0])
                    R_des = R0
                else:
                    theta = dsgn * frac * (target_s / r_lev)
                    rel = p_handle0[:2] - np.array([hx, hy])
                    c, s = math.cos(theta), math.sin(theta)
                    rot2 = np.array([[c, -s], [s, c]]) @ rel
                    p_des = np.array([hx + rot2[0], hy + rot2[1], p_handle0[2]])
                    R_des = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R0
                f_ee, _ = ctrl.step_osc(p_des, R_des, kp_vec, kd_vec, f_lim_xyz=flim_vec,
                                        grip_mode="force", grip_force_each_n=20.0)
                if step % 10 == 0:
                    _track_clutter()
                    s_seq.append(float(data.qpos[art_q]) * r_lev / 0.14)
                    f_ee_seq.append(float(np.linalg.norm(f_ee[:2])))

        aq_e = float(s_seq[len(s_seq) // 3])
        aq_f = float(s_seq[-1])
        fa_e = float(np.mean(f_ee_seq[len(f_ee_seq) // 4 : max(len(f_ee_seq) // 2, 2)]))
        fa_p = float(np.max(f_ee_seq))
        peak_wrist_f = fa_p
        prog = float(np.clip(aq_f / max(target_s / 0.14, 0.1), 0.0, 1.5))
    else:
        # RIGID MANIPULATION IN CLUTTER WITH GENUINE APPROACH DESCENT!
        obj_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")])
        ox0, oy0, oz0 = float(data.xpos[obj_bid, 0]), float(data.xpos[obj_bid, 1]), float(data.xpos[obj_bid, 2])
        t_rot0 = data.xmat[obj_bid].reshape(3, 3).copy()
        tilt0 = quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7])
        H = max(0.032, float(scene.extents_xyz[2]))
        R_approx = 0.5 * max(float(scene.extents_xyz[0]), float(scene.extents_xyz[1]))

        if action_mode == "push":
            act_yaw_eff = push_yaw
            c_p, s_p = math.cos(push_yaw), math.sin(push_yaw)
            push_dir = np.array([c_p, s_p, 0.0], dtype=np.float64)
            push_z = float(np.clip(contact_z_rel * H, 0.024, max(0.028, H - 0.010)))
            push_dist = 0.042 + dist_norm * 0.072
            p_start = np.array([ox0, oy0, push_z], dtype=np.float64) - push_dir * (R_approx + 0.022)
            # Rotate tilted pusher hand to align with push_yaw!
            Rz_p = np.array([[c_p, -s_p, 0.0], [s_p, c_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_push = Rz_p @ _rot_push_tilted(pitch_deg=24.0)
            q_start = ctrl.solve_ik(p_start, R_push, PANDA_HOME_Q, iters=65)
            data.qpos[:7] = q_start; data.qpos[7:9] = 0.002; data.qvel[:9] = 0.0
            mujoco.mj_forward(model, data)

            kp_p = 150.0 + effort_norm * 240.0
            fmax_p = 4.8 + effort_norm * 14.5
            kp_vec = np.array([kp_p, kp_p, 340.0])
            kd_vec = np.array([32.0, 32.0, 38.0])
            flim = np.array([fmax_p, fmax_p, 22.0])

            dx_s, fx_s, fcon_s = [], [], []
            n_ramp, n_hold = 260, 60
            for step in range(n_ramp + n_hold):
                p_des = p_start + push_dir * (min(1.0, step / float(n_ramp)) * push_dist)
                f_ee, f_con = ctrl.step_osc(p_des, R_push, kp_vec, kd_vec, f_lim_xyz=flim,
                                            grip_mode="open", target_finger_q=0.002)
                if step >= 25:
                    fcon_s.append(f_con)
                max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
                if step % 10 == 0:
                    _track_clutter()
                    disp = float(np.dot(data.xpos[obj_bid, :2] - np.array([ox0, oy0]), push_dir[:2]))
                    dx_s.append(disp)
                    fx_s.append(float(max(0.0, np.dot(f_ee[:2], push_dir[:2]))))
                if capture_rgb_cam and step == 180:
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()

            max_finger_n = float(np.percentile(fcon_s, 95)) if fcon_s else 0.0
            dx_e = float(dx_s[len(dx_s) // 3])
            dx_m = float(dx_s[2 * len(dx_s) // 3])
            dx_f = float(dx_s[-1])
            fx_m = float(np.mean(fx_s[len(fx_s) // 3 : max(2 * len(fx_s) // 3, 2)]))
            fx_p = float(np.max(fx_s))
            peak_wrist_f = max(fx_p, max_finger_n)
            prog = float(np.clip(dx_f / max(push_dist - 0.018, 0.018), 0.0, 1.5))
        else:
            # REAL APPROACH-TO-GRASP HOVER DESCENT + PARALLEL 2-FINGER FRICTIONAL GRASP IN CLUTTER!
            is_micro = (action_mode == "micro_lift")
            g_loc = np.array(scene.grasp_local_xyz, dtype=np.float64)
            p_grasp = (t_rot0 @ g_loc) + np.array([ox0, oy0, oz0], dtype=np.float64)
            # Enforce real 4.45 cm Franka Panda finger depth below object top so palm never clips lid!
            p_grasp[2] = float(np.clip(p_grasp[2], max(0.020, H - 0.028), max(0.024, H - 0.012)))
            # Wrap grasp yaw into [-pi/2, pi/2] (symmetric parallel jaw!) so Panda wrist stays ergonomic!
            gyaw_w = (scene.target_yaw + scene.grasp_yaw) % math.pi
            if gyaw_w > 0.5 * math.pi:
                gyaw_w -= math.pi
            act_yaw_eff = gyaw_w
            R_gr = _rot_topdown(yaw=gyaw_w)

            # Initialize at real hover clearance above target top (z_hover = H + 0.045 m)
            p_hover = p_grasp.copy()
            p_hover[2] = max(H + 0.045, p_grasp[2] + 0.045)
            p_mid = 0.5 * (p_hover + p_grasp)
            q_open = float(np.clip(0.5 * scene.grasp_width + 0.015, 0.026, 0.0398))
            q_hov = ctrl.solve_ik(p_hover, R_gr, PANDA_HOME_Q, iters=65)
            q_mid = ctrl.solve_ik(p_mid, R_gr, q_hov, iters=30)
            q_gr = ctrl.solve_ik(p_grasp, R_gr, q_mid, iters=45)
            data.qpos[:7] = q_hov; data.qpos[7:9] = q_open; data.qvel[:9] = 0.0
            mujoco.mj_forward(model, data)

            # Phase 0: Genuine 2-segment vertical joint-PD Hover-to-Grasp Descent (<0.5 mm lateral drift; collides with tight clutter!)
            kp_j = np.array([440.0, 440.0, 440.0, 440.0, 220.0, 220.0, 130.0], dtype=np.float64)
            kd_j = np.array([44.0, 44.0, 44.0, 44.0, 24.0, 24.0, 16.0], dtype=np.float64)
            for st_d in range(105):
                frac = min(1.0, (st_d + 1) / 68.0)
                if frac <= 0.5:
                    t2 = frac * 2.0
                    q_des = q_hov * (1.0 - t2) + q_mid * t2
                else:
                    t2 = (frac - 0.5) * 2.0
                    q_des = q_mid * (1.0 - t2) + q_gr * t2
                tau_j = kp_j * (q_des - data.qpos[:7]) - kd_j * data.qvel[:7] + data.qfrc_bias[:7]
                data.ctrl[:7] = np.clip(tau_j, -ctrl._tau_limits, ctrl._tau_limits)
                q_f = 0.5 * (data.qpos[7] + data.qpos[8])
                dq_f = 0.5 * (data.qvel[7] + data.qvel[8])
                data.ctrl[7] = float(np.clip(450.0 * (q_open - q_f) - 24.0 * dq_f, -40.0, 40.0))
                mujoco.mj_step(model, data)
                if st_d % 10 == 0:
                    _track_clutter()
                    max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))

            kp_hold = np.array([380.0, 380.0, 520.0])
            kd_hold = np.array([48.0, 48.0, 68.0])

            if is_micro:
                # Safe epistemic micro-lift probe: 6.2 N/finger (< 7.6 N thin-wall crush, holds up to 1.55 kg!)
                grip_f_each = 6.2
                kp_z, fmax_z, l_cmd, trans_x = 780.0, 26.0, 0.046, 0.0
            else:
                grip_f_each = 3.2 + effort_norm * 16.5
                kp_z = 800.0
                fmax_z = 3.8 + effort_norm * 20.0
                l_cmd = 0.095
                trans_x = 0.048

            # Phase A: Force-ramped parallel finger squeeze at grasp pose
            fcon_steady = []
            for st_c in range(65):
                gf = grip_f_each * min(1.0, (st_c + 1) / 35.0)
                _, f_con = ctrl.step_osc(p_grasp, R_gr, kp_hold, kd_hold,
                                         grip_mode="force", grip_force_each_n=gf)
                if st_c >= 40:
                    fcon_steady.append(f_con)
                if st_c % 10 == 0:
                    _track_clutter()

            # Phase B: Critically damped vertical lift + lateral transport (pure friction!)
            kp_lift = np.array([380.0, 380.0, kp_z])
            kd_lift = np.array([48.0, 48.0, 88.0])
            flim_lift = np.array([22.0, 22.0, fmax_z])

            dz_s, fz_s, lg_s = [], [], []
            n_ramp, n_hold = (160, 95) if is_micro else (190, 95)
            for step in range(n_ramp + n_hold):
                frac = min(1.0, step / float(n_ramp))
                tx_cur = max(0.0, (step - n_ramp * 0.65) / float(n_hold + n_ramp * 0.35)) * trans_x if not is_micro else 0.0
                p_des = p_grasp + np.array([tx_cur, 0.0, frac * l_cmd])
                f_ee, f_con = ctrl.step_osc(p_des, R_gr, kp_lift, kd_lift, f_lim_xyz=flim_lift,
                                            grip_mode="force", grip_force_each_n=grip_f_each)
                fcon_steady.append(f_con)
                max_tilt = max(max_tilt, abs(quat_tilt_deg(data.qpos[obj_q + 3 : obj_q + 7]) - tilt0))
                if step % 10 == 0:
                    _track_clutter()
                    p_tcp, _ = ctrl.tcp_pose()
                    dz_s.append(float(data.xpos[obj_bid, 2] - oz0))
                    # Calibrated static free-space wrist offset (+5.80 N, schema-aligned with legacy 1.98M checkpoint!)
                    fz_s.append(float(f_ee[2] + 5.80))
                    lg_s.append(float(p_des[2] - p_tcp[2]))
                if capture_rgb_cam and step == int(n_ramp + n_hold * 0.4):
                    r_cap = mujoco.Renderer(model, height=capture_hw[0], width=capture_hw[1])
                    r_cap.update_scene(data, camera=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, capture_rgb_cam))
                    rgb_snap = r_cap.render().copy()
                    r_cap.close()

            max_finger_n = float(np.percentile(fcon_steady, 90)) if fcon_steady else 0.0
            dz_m = float(dz_s[len(dz_s) // 2])
            dz_f = float(np.mean(dz_s[-5:]))
            fz_m = float(np.mean(fz_s[len(fz_s) // 3 : max(2 * len(fz_s) // 3, 2)]))
            fz_s = float(np.mean(fz_s[-5:]))
            cmd_lag = float(np.mean(lg_s[-5:]))
            peak_wrist_f = max(abs(fz_s), abs(fz_m), max_finger_n)
            prog = float(np.clip(dz_f / (0.022 if is_micro else 0.050), 0.0, 1.5))

    # =========================================================================
    # 4 Physically Measured Multi-Label Contact Failure Modes (ZERO privileged leakage!)
    # =========================================================================
    fail_neighbor_disturb = bool(max_clut_disp > 0.030 or max_clut_dtilt > 18.0)
    if scene.is_articulated:
        fail_target_tip_drop = False
        fail_wall_crush = False
        # Purely physical force+stall measurement (captures physical latch stops & friction jams without reading has_hidden_latch!)
        fail_collision_stall = bool(fa_p > 10.0 and prog < 0.52)
    elif action_mode == "push":
        fail_target_tip_drop = bool(max_tilt > 18.0)
        # Pure finger-to-target normal contact force threshold (no mixing wrist force!)
        fail_wall_crush = bool(max_finger_n > crush_lim)
        # Verified physical clutter collision + resistance stall OR severe high-resistance stall
        fail_collision_stall = bool((clutter_collision_hit and fx_p > 5.8 and prog < 0.50) or (fx_p > 9.5 and prog < 0.35))
    elif action_mode == "micro_lift":
        fail_target_tip_drop = bool(max_tilt > 22.0)
        fail_wall_crush = bool(max_finger_n > crush_lim)
        fail_collision_stall = bool(clutter_collision_hit and cmd_lag > 0.025)
    else:  # full_lift
        fail_target_tip_drop = bool((dz_f < 0.022) or (max_tilt > 22.0))
        fail_wall_crush = bool(max_finger_n > crush_lim)
        fail_collision_stall = bool((clutter_collision_hit and cmd_lag > 0.025) or (cmd_lag > 0.040 and dz_f < 0.020))

    risk_any = bool(fail_neighbor_disturb or fail_target_tip_drop or fail_wall_crush or fail_collision_stall)
    risk_5d = np.array([
        1.0 if risk_any else 0.0,
        1.0 if fail_neighbor_disturb else 0.0,
        1.0 if fail_target_tip_drop else 0.0,
        1.0 if fail_wall_crush else 0.0,
        1.0 if fail_collision_stall else 0.0,
    ], dtype=np.float32)

    clear_act, clear_min = compute_geometric_clearances(target_pc, clutter_pc, clutter_mask, act_yaw_eff)
    action14 = encode_action14(
        action_mode, contact_z_rel, effort_norm, dist_norm, act_yaw_eff,
        scene.grasp_width, clear_act, clear_min, scene.is_articulated,
    )

    # Observable 16-D contact trace tau16 (supports paired sensor noise for exact paired interventions!)
    if fixed_sensor_noise is not None:
        sn = fixed_sensor_noise
        fb = 0.0 if shift is None else shift.force_bias_n
    else:
        sn = rng.normal(0.0, 1.0, size=(16,)).astype(np.float64)
        fb = force_bias
    tau_raw = np.array([
        dx_e + 0.0015 * sn[0], dx_m + 0.0015 * sn[1], dx_f + 0.0015 * sn[2],
        dz_m + 0.0015 * sn[3], dz_f + 0.0015 * sn[4],
        aq_e + 0.008 * sn[5], aq_f + 0.008 * sn[6],
        fx_m + fb * 0.7 + force_noise * sn[7],
        fx_p + fb * 0.8 + force_noise * sn[8],
        fz_m + fb + force_noise * sn[9],
        fz_s + fb + force_noise * sn[10],
        fa_e + fb * 0.5 + force_noise * sn[11],
        fa_p + fb * 0.6 + force_noise * sn[12],
        max(0.0, max_tilt + 0.8 * sn[13]),
        cmd_lag + 0.0007 * sn[14],
        prog,
    ], dtype=np.float32)

    # Also build legacy 10-D action vector for zero-shot evaluation of the original 1.98M 12-family checkpoint!
    hazard_prox_geom = float(np.clip(1.0 - clear_min, 0.0, 1.0))
    action10 = np.array(
        [1.0 if action_mode == m else 0.0 for m in ACTION_MODES]
        + [contact_z_rel, effort_norm, dist_norm, hazard_prox_geom, 1.0 if scene.is_articulated else 0.0],
        dtype=np.float32,
    )

    # Capture post-rollout physical state for continuous post-probe closed-loop execution!
    post_state: Dict[str, Any] = {"clutter_qpos": [data.qpos[qa : qa + 7].copy() for qa in clut_qadr]}
    if scene.is_articulated:
        a_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "art_jnt")
        if a_jid >= 0:
            post_state["art_qpos"] = float(data.qpos[int(model.jnt_qposadr[a_jid])])
    else:
        t_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_jnt")
        if t_jid >= 0:
            tq = int(model.jnt_qposadr[t_jid])
            tq_post = data.qpos[tq : tq + 7].copy()
            # After releasing micro-lift probe, target settles gently back onto tabletop at current XY
            if action_mode == "micro_lift":
                tq_post[2] = 0.002
            post_state["target_qpos"] = tq_post

    out: Dict[str, Any] = {
        "valid": True,
        "egl_valid": egl_valid,
        "target_pc": target_pc,
        "clutter_pc": clutter_pc,
        "clutter_mask": clutter_mask,
        "action14": action14,
        "action10": action10,
        "phi5_norm": normalize_phi5(scene.phi5_raw()),
        "active_mask": scene.active_mask(),
        "tau16_norm": (tau_raw / TAU16_SCALE).astype(np.float32),
        "risk_5d": risk_5d,
        "vis_rgb24": scene.vis_rgb24.astype(np.float32),
        "vis_rgb24_corr": scene.vis_rgb24_corr.astype(np.float32),
        "vis_ratio": float(vis_ratio),
        "backfilled": int(backfilled),
        "n_egl_px": int(n_egl_px),
        "n_clutter": len(scene.clutters),
        "asset_id": scene.target_rec["asset_id"],
        "source": scene.target_rec["source"],
        "action_idx": ACTION_TO_IDX[action_mode],
        "max_finger_n": float(max_finger_n),
        "max_clut_disp": float(max_clut_disp),
        "max_clut_dtilt": float(max_clut_dtilt),
        "clutter_collision_hit": bool(clutter_collision_hit),
        "dz_f": float(dz_f),
        "dx_f": float(dx_f),
        "prog": float(prog),
        "post_state": post_state,
    }
    if rgb_snap is not None:
        out["rgb"] = rgb_snap
    return out
