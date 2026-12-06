#!/usr/bin/env python3
"""Record the H2 occluded swap and secret refill comparisons in MuJoCo."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.belief.phys_memory import Gaussian1D

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = Path(os.environ.get("SPR_WORK_DIR", str(ROOT)))
DEFAULT_OUT_DIR = BASE_DIR / "renders" / "demo6_physmem"
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "franka_world_model_best.pt"
BOX_XY, TRAY_XY = (0.16, -0.13), (0.16, 0.115)
BOX_TOP, TRAY_TOP = 0.041, 0.011
CAMERA_POS, CAMERA_TARGET = (0.58, -0.44, 0.42), (0.06, -0.01, 0.08)
CAMERA_NAME = "cam_demo6"
WALL_YIELD_N, BOX_YIELD_N, CONFLICT_THRESHOLD = 8.0, 5.2, 3.0
STICK_TOLERANCE_MM = 0.05
SWAP_BASE_HALF_Y = 0.008
SWAP_RELEASE_GAP = 0.040
SWAP_RELEASE_ROLL_DEG = 16.0
SILVER_RIM = "0.82 0.86 0.91 1.0"
NOSLIP_ITERATIONS = 4
TRACKS = ("track_1", "track_2")
ENTITIES = ("cup_A", "cup_B")
GROUP = "opaque_cup"
WALL_JOINTS = ("h2_wall_0_L", "h2_wall_0_R")
BOX_JOINT = "h2_box_deflection"
MASS_KG = {"6a": (0.17, 1.12), "6b": (0.95, 1.02)}
FILE_STEMS = {
    "6a": "demo6a_h2_a2_occluded_swap",
    "6b": "demo6b_h2_a3_secret_refill",
}
FPS, FRAME_STRIDE = 30, 10
PANE_W, PANE_H, DIV_W = 600, 440, 4
TOP_H, SUB_H, BOT_H = 52, 28, 84
CANVAS_W, CANVAS_H = 2 * PANE_W + DIV_W, TOP_H + SUB_H + PANE_H + BOT_H
VIEW_TOP, HUD_TOP = TOP_H + SUB_H, CANVAS_H - BOT_H
QA_KEYS = ("start", "probe_or_stall", "critical_contact", "final_outcome")
RED, TEAL, AMBER = (185, 28, 28), (15, 118, 110), (180, 83, 9)
IDENTITY_W = ((1.0, 0.0), (0.0, 1.0))
UNIFORM_W = ((0.5, 0.5), (0.5, 0.5))
SWAPPED_W = ((0.0, 1.0), (1.0, 0.0))
SWAP_START = "Pre-swap FILL: cup A=heavy, cup B=empty"
SWAP_HARD_ID = "Blind swap ignored | Stale Hard-ID T1=A"
SWAP_UNKNOWN = "Blind swap (conf 0.0) | IDs unknown"
REFILL_START = ("Stored FILL: cup A=heavy, cup B=empty", "Occluded tracks | IDs unknown")


def numbers(values) -> str:
    return " ".join(f"{value:.12g}" for value in values)


def xml_sha256(xml: str) -> str:
    return hashlib.sha256(xml.encode("utf-8")).hexdigest()


def camera_xyaxes() -> tuple[float, ...]:
    def unit(v):
        return tuple(x / math.hypot(*v) for x in v)

    zx, zy, zz = unit(tuple(p - t for p, t in zip(CAMERA_POS, CAMERA_TARGET, strict=True)))
    rx, ry, _ = unit((-zy, zx, 0.0))
    return rx, ry, 0.0, -zz * ry, zz * rx, zx * ry - zy * rx


def add_geom(parent, name, pos, size, rgba, *, visual=False, shape="box", **attrs):
    if visual:
        attrs.update(contype="0", conaffinity="0")
    return ET.SubElement(parent, "geom", {
        "name": name, "type": shape, "pos": numbers(pos), "size": numbers(size),
        "rgba": rgba, **attrs,
    })


def add_cup(world, contact, index, total_mass, yielding, radius, half_height, *, narrow_base):
    body_name = f"h2_cup_{index}"
    cup = ET.SubElement(world, "body", {
        "name": body_name, "pos": numbers((0.02, (-0.085, 0.085)[index], half_height + 0.0003)),
    })
    ET.SubElement(cup, "freejoint", name=f"h2_cup_joint_{index}")
    panel_mass = 0.035
    mass = total_mass - 2 * panel_mass
    ixx = mass * (3 * radius**2 + 4 * half_height**2) / 12
    ET.SubElement(cup, "inertial", pos="0 0 0", mass=numbers((mass,)),
                  diaginertia=numbers((ixx, ixx, 0.5 * mass * radius**2)))
    slate, rim = "0.24 0.28 0.34 1.0", "0.38 0.43 0.50 1.0"
    if narrow_base:
        add_geom(cup, f"{body_name}_base", (0, 0, -half_height + 0.005),
                 (radius * 0.92, SWAP_BASE_HALF_Y, 0.004), slate,
                 friction="0.56 0.005 0.0005", condim="4")
        for end, sign in (("front", -1), ("back", 1)):
            add_geom(cup, f"{body_name}_core_{end}", (sign * radius * 0.81, 0, -0.004),
                     (0.002, SWAP_BASE_HALF_Y, half_height * 0.78), slate, visual=True)
    else:
        add_geom(cup, f"{body_name}_base", (0, 0, -half_height + 0.004), (radius * 0.96, 0.004),
                 slate, shape="cylinder", friction="0.56 0.005 0.0005", condim="4")

    panel_h = half_height * 0.78
    for side, sign in (("L", -1), ("R", 1)):
        wall_name = f"wall_{index}_{side}"
        wall = ET.SubElement(cup, "body", name=wall_name,
                             pos=numbers((0, sign * (radius - 0.0045), -0.004)))
        if yielding:
            ET.SubElement(wall, "joint", name=f"h2_wall_{index}_{side}", type="slide",
                          axis=f"0 {-sign} 0", range="0.0 0.020", frictionloss="8.0",
                          solreffriction="0.0012 1", solimpfriction="0.99 0.998 0.0001",
                          damping="1.2", stiffness="160.0")
        ET.SubElement(wall, "inertial", pos="0 0 0", mass=numbers((panel_mass,)),
                      diaginertia="0.00004 0.00004 0.00002")
        add_geom(wall, f"{wall_name}_panel", (0, 0, 0), (radius * 0.92, 0.0045, panel_h),
                 slate, contype="1", conaffinity="1", friction="1.25 0.01 0.002",
                 condim="4", priority="1")
        if narrow_base:
            # These feet carry the load and move with the walls as the stance closes.
            foot_h = (half_height - panel_h - 0.004) / 2
            add_geom(wall, f"{wall_name}_foot", (0, 0, -panel_h - foot_h),
                     (radius * 0.92, 0.0045, foot_h), slate,
                     friction="0.56 0.005 0.0005", condim="4")

        inward = -sign * (0.0065 if narrow_base else radius * 0.44)
        x_offset = radius * (0.86 if side == "L" else 0.89)
        for end, direction in (("front", -1), ("back", 1)):
            add_geom(wall, f"{wall_name}_{end}", (direction * x_offset, inward, 0),
                     (0.003, 0.0075 if narrow_base else radius * 0.50, panel_h), slate, visual=True)
        if narrow_base:
            add_geom(wall, f"{wall_name}_rim", (0, 0, panel_h),
                     (radius * 0.95, 0.005, 0.002), SILVER_RIM, material="demo6_silver_rim", visual=True)
        else:
            add_geom(wall, f"{wall_name}_rim", (0, inward * 0.75, panel_h),
                     (radius * 0.95, radius * 0.56, 0.0045), rim, visual=True)

    if yielding:
        left, right = f"wall_{index}_L", f"wall_{index}_R"
        for body1, body2 in ((body_name, left), (body_name, right), (left, right)):
            ET.SubElement(contact, "exclude", body1=body1, body2=body2)


def add_supports(world):
    bx, by = BOX_XY
    cardboard, kraft = "0.72 0.54 0.34 1", "0.82 0.66 0.44 1"
    box = ET.SubElement(world, "body", name="h2_box", pos=numbers((bx, by, 0)))
    add_geom(box, "h2_box_base", (0, 0, 0.003), (0.045, 0.048, 0.003), cardboard, visual=True)
    add_geom(box, "h2_box_core", (0, 0, 0.0085), (0.040, 0.043, 0.0025),
             "0.36 0.25 0.17 1", visual=True)
    lid = ET.SubElement(box, "body", name="h2_box_lid", pos=numbers((0, 0, BOX_TOP - 0.005)),
                        gravcomp="1")
    ET.SubElement(lid, "joint", name=BOX_JOINT, type="slide", axis="0 0 1",
                  range="-0.030 0.000", frictionloss="5.2", solreffriction="0.0012 1",
                  solimpfriction="0.99 0.998 0.0001", stiffness="15.0", damping="18.0",
                  solreflimit="0.004 1", solimplimit="0.99 0.999 0.0001")
    ET.SubElement(lid, "inertial", pos="0 0 0", mass="0.08", diaginertia="0.0001 0.0001 0.0001")
    lid_geom = add_geom(lid, "h2_box_top", (0, 0, 0), (0.045, 0.048, 0.005), cardboard,
                        friction="0.60 0.005 0.0005", condim="4")
    # The lid is the only collision surface on the box and must clear the tabletop at the stop.
    lid_geom.set("contype", "2")
    lid_geom.set("conaffinity", "1")
    add_geom(lid, "h2_box_tape", (0, 0, 0.0052), (0.044, 0.009, 0.0003), kraft, visual=True)
    for side, x, y, sx, sy in (
        ("front", -0.043, 0, 0.0015, 0.047),
        ("back", 0.043, 0, 0.0015, 0.047),
        ("left", 0, -0.046, 0.043, 0.0015),
        ("right", 0, 0.046, 0.043, 0.0015),
    ):
        add_geom(lid, f"h2_box_skirt_{side}", (x, y, -0.015), (sx, sy, 0.015),
                 cardboard, visual=True)

    tx, ty = TRAY_XY
    add_geom(world, "h2_tray_top", (tx, ty, TRAY_TOP / 2), (0.054, 0.096, TRAY_TOP / 2),
             "0.36 0.42 0.46 1", friction="0.60 0.005 0.0005", condim="4")
    for edge, y in (("near", ty - 0.094), ("far", ty + 0.094)):
        add_geom(world, f"h2_tray_{edge}", (tx, y, TRAY_TOP + 0.002), (0.053, 0.002, 0.002),
                 "0.24 0.29 0.34 1", visual=True)


def build_demo_xml(demo: str, base_xml: str, radius=0.027, half_height=0.057) -> str:
    """Replace the benchmark props before compiling either side's model."""
    root = ET.fromstring(base_xml)
    world, contact = root.find("worldbody"), root.find("contact")
    assert world is not None and contact is not None
    option = root.find("option")
    assert option is not None
    # NoSlip removes regularization drift from sticking Coulomb friction constraints.
    option.set("noslip_iterations", str(NOSLIP_ITERATIONS))
    root.set("model", f"demo{demo}_physmem")
    target = world.find("./body[@name='target_obj']")
    hazard = world.find("./body[@name='hazard_cup']")
    assert target is not None and hazard is not None
    world.remove(target)
    # Retain the backend's hazard trace channels with a stationary offstage body.
    hazard.set("pos", "-0.62 0.34 0.0563")
    hazard.set("gravcomp", "1")
    for geom in hazard.findall("geom"):
        geom.attrib.update(rgba="0 0 0 0", contype="0", conaffinity="0")
    ET.SubElement(world, "camera", {
        "name": CAMERA_NAME, "pos": numbers(CAMERA_POS), "xyaxes": numbers(camera_xyaxes()),
        "fovy": "40",
    })
    if demo == "6a":
        option.set("cone", "pyramidal")
        assets = root.find("asset")
        if assets is None:
            assets = ET.SubElement(root, "asset")
        ET.SubElement(assets, "material", name="demo6_silver_rim", rgba=SILVER_RIM,
                      specular="0.65", shininess="0.55")
    for index, mass in enumerate(MASS_KG[demo]):
        add_cup(world, contact, index, mass, demo == "6a" and index == 0, radius, half_height,
                narrow_base=demo == "6a")
    if demo == "6a":
        # Resolve each sliding wall against the main pad. The four auxiliary
        # overlapping pad boxes otherwise add redundant friction constraints.
        if world.find(".//geom[@name='left_pad_main']") is not None:
            for side, finger in (("L", "left"), ("R", "right")):
                wall = f"wall_0_{side}"
                for finger_body in ("left_finger", "right_finger"):
                    ET.SubElement(contact, "exclude", body1=finger_body, body2=wall)
                ET.SubElement(contact, "pair", geom1=f"{finger}_pad_main", geom2=f"{wall}_panel",
                              friction="0.70 0.70 0.025 0.004 0.004", condim="3",
                              solref="0.005 1", solimp="0.95 0.99 0.001")
    add_supports(world)
    return ET.tostring(root, encoding="unicode")


def validate_scene(demo: str, xml: str) -> None:
    root = ET.fromstring(xml)
    assert root.find("option").get("noslip_iterations") == str(NOSLIP_ITERATIONS)
    world = root.find("worldbody")
    cups = [world.find(f"./body[@name='h2_cup_{i}']") for i in range(2)]
    for cup, expected_mass in zip(cups, MASS_KG[demo], strict=True):
        assert math.isclose(sum(float(i.attrib["mass"]) for i in cup.iter("inertial")), expected_mass)
    for part in ("geom", "body"):
        left, right = ([{k: v for k, v in el.attrib.items() if k != "name"}
                        for el in cup.findall(f".//{part}")] for cup in cups)
        assert left == right, f"Cup exterior mismatch ({part})"
    wall_joints = [j for cup in cups for j in cup.findall(".//joint")]
    if demo == "6a":
        assert root.find("option").get("cone") == "pyramidal"
        assert [(j.get("name"), j.get("axis")) for j in wall_joints] == list(
            zip(WALL_JOINTS, ("0 1 0", "0 -1 0"), strict=True)
        )
        for joint in wall_joints:
            assert joint.attrib.items() >= {
                "type": "slide", "range": "0.0 0.020", "frictionloss": "8.0",
                "solreffriction": "0.0012 1", "solimpfriction": "0.99 0.998 0.0001",
                "damping": "1.2", "stiffness": "160.0",
            }.items()
        exclusions = {frozenset(el.attrib.values()) for el in root.findall("./contact/exclude")}
        assert exclusions >= {frozenset(pair) for pair in (
            ("h2_cup_0", "wall_0_L"), ("h2_cup_0", "wall_0_R"), ("wall_0_L", "wall_0_R"),
        )}
        pairs = {p.get("geom1"): p.get("geom2") for p in root.findall("./contact/pair")}
        if world.find(".//geom[@name='left_pad_main']") is not None:
            assert pairs.get("left_pad_main") == "wall_0_L_panel"
            assert pairs.get("right_pad_main") == "wall_0_R_panel"
    else:
        assert not wall_joints
    lid = world.find(".//body[@name='h2_box_lid']")
    assert lid.find("joint").attrib.items() >= {
        "name": BOX_JOINT, "type": "slide", "axis": "0 0 1", "range": "-0.030 0.000",
        "frictionloss": "5.2", "solreffriction": "0.0012 1", "solimpfriction": "0.99 0.998 0.0001",
        "stiffness": "15.0", "damping": "18.0",
    }.items()
    skirts = [g for g in lid.findall("geom") if g.attrib["name"].startswith("h2_box_skirt_")]
    assert len(skirts) == 4 and all(g.get("contype") == g.get("conaffinity") == "0" for g in skirts)
    assert world.find(f"./camera[@name='{CAMERA_NAME}']").get("xyaxes") == numbers(camera_xyaxes())


# The same prop builder supports a dependency-free dry run without Panda mesh assets.
DRY_BASE_XML = """<mujoco><option/><worldbody><body name="target_obj"/>
<body name="hazard_cup"><freejoint name="hazard_jnt"/>
<inertial mass="0.24" pos="0 0 0" diaginertia="0.00032 0.00032 0.00011"/>
</body></worldbody><contact/></mujoco>"""


def demo_episode(demo):
    from src.belief.h2_eval_runner import (
        BOX_RATING, EMPTY_CUP_CRUSH_LIMIT_N, FILLED_CUP_CRUSH_LIMIT_N, CupTruth, make_episode_spec,
    )

    scenario = "A2_occluded_swap" if demo == "6a" else "A3_secret_refill"
    base = make_episode_spec(scenario, seed=0, ep_idx=0)
    entities = ENTITIES[::-1] if demo == "6a" else ENTITIES
    cups = tuple(
        CupTruth(entity, mass, crush_limit_n=EMPTY_CUP_CRUSH_LIMIT_N if mass == 0.17
                 else FILLED_CUP_CRUSH_LIMIT_N)
        for entity, mass in zip(entities, MASS_KG[demo], strict=True)
    )
    assert BOX_RATING.mean == BOX_YIELD_N
    return replace(base, cups=cups, box=replace(base.box, true_load_limit_n=BOX_RATING.mean),
                   filled_cup="cup_A", steel_mass_kg=0.95 if demo == "6a" else 0.78,
                   swapped=demo == "6a", track_confidence=0.0)


def demo_memory(episode, hard_id):
    from src.belief.h2_eval_runner import BOX_RATING, _entity
    from src.belief.phys_memory import (
        AliasingGroupBelief, CausalMutation, Gaussian1D, PhysMemoryStore, PreconditionEngine,
    )

    groups = tuple(f"{GROUP}_{track}" for track in TRACKS) if hard_id else (GROUP, GROUP)
    store = PhysMemoryStore([
        *(_entity(entity, "container", Gaussian1D(0.17, 0.012), group=group)
          for entity, group in zip(ENTITIES, groups, strict=True)),
        _entity("steel_block", "rigid_payload", Gaussian1D(episode.steel_mass_kg, 0.012)),
        _entity(episode.box.entity_id, "fixture", Gaussian1D(0.1, 0.03), load=BOX_RATING),
    ])
    store.apply_mutations([CausalMutation("FILL", {"src_id": "steel_block", "dst_id": episode.filled_cup})])
    if hard_id:
        for group, track, entity in zip(groups, TRACKS, ENTITIES, strict=True):
            store.register_aliasing_group(AliasingGroupBelief(group, [track], [entity]))
    else:
        store.register_aliasing_group(AliasingGroupBelief(GROUP, TRACKS, ENTITIES))
        store.apply_mutations([CausalMutation("SWAP_OR_OCCLUDE", {
            "alias_group": GROUP, "track_confidence": episode.track_confidence,
        })])
    engine = PreconditionEngine(store)
    for track in TRACKS:
        engine.register_action_safe(f"lift/{track}", track)
        engine.register_stack_safe(f"stack/{track}", track, episode.box.entity_id)
    return store, engine


@dataclass(frozen=True)
class Hud:
    badge: str
    line1: str
    line2: str
    color: tuple[int, int, int] = TEAL
    matrix: tuple[tuple[float, float], ...] = IDENTITY_W
    d_m: float | None = None
    stack: str = "UNCERTAIN"
    track: int | None = None


@dataclass(frozen=True)
class Frame:
    rgb: Any
    hud: Hud
    time: float = 0.0
    grip_n: float = 0.0
    wall_mm: tuple[float, ...] = ()
    box_mm: float = 0.0


def model_hash(mj, model, np) -> str:
    buffer = np.empty(mj.mj_sizeModel(model), dtype=np.uint8)
    mj.mj_saveModel(model, None, buffer)
    return hashlib.sha256(buffer).hexdigest()


class Rollout:
    def __init__(self, demo, xml, backend, episode, ours):
        import numpy as np

        self.demo, self.backend, self.episode, self.ours = demo, backend, episode, ours
        self.np, self.mj = np, backend._mujoco
        self.cups = [backend._cup_object(truth) for truth in episode.cups]
        self.session = backend._session_type(xml)
        self.xml_hash = xml_sha256(xml)
        self.model_hash = model_hash(self.mj, self.session.model, np)
        self.initial_hash = self.state_hash()
        self.store, self.engine = demo_memory(episode, hard_id=demo == "6a" and not ours)
        self.frames: list[Frame] = []
        self.markers: dict[str, int] = {}
        self.estimates: list[dict] = []
        self.probes = dict.fromkeys(TRACKS, 0)
        self.routes: dict[str, str] = {}
        self.final_outcome = ""
        self.conflict: dict = {}
        self.phase1_hash: str | None = None
        self.wall_addresses = tuple(self.address(name) for name in WALL_JOINTS) if demo == "6a" else ()
        self.box_address = self.address(BOX_JOINT)
        self.wall_peak = (0.0,) * len(self.wall_addresses)
        self.box_peak = 0.0
        self.last_step = -1
        self.grip_n = 0.0
        self.lift_start: tuple[int, float] | None = None
        self.lift_dz_peak = 0.0
        self.lift_tilt_peak = 0.0
        self.probe_frame_dz = 0.0
        self.renderer = self.mj.Renderer(self.session.model, height=PANE_H, width=PANE_W)
        self.attach_capture()

    def address(self, joint):
        return int(self.session.model.joint(joint).qposadr[0])

    def state_hash(self):
        model, data = self.session.model, self.session.data
        state_spec = self.mj.mjtState.mjSTATE_INTEGRATION
        state = self.np.empty(self.mj.mj_stateSize(model, state_spec))
        self.mj.mj_getState(model, data, state, state_spec)
        return hashlib.sha256(state.tobytes()).hexdigest()

    def deformation(self):
        qpos = self.session.data.qpos
        return tuple(1000 * float(qpos[a]) for a in self.wall_addresses), -1000 * float(qpos[self.box_address])

    def matrix(self):
        return tuple(tuple(float(self.store.marginal_belief(track).entity_probs.get(entity, 0.0))
                           for entity in ENTITIES) for track in TRACKS)

    def phase(self, badge, line1, line2, *, track=None, color=TEAL):
        self.hud = Hud(badge, line1, line2, color, self.matrix(), self.conflict.get("d_M"),
                       self.engine.evaluate("stack/track_2").status, track)

    def capture(self, *, key=None, force=False):
        data, model = self.session.data, self.session.model
        step = round(data.time / model.opt.timestep)
        if not force and step == self.last_step:
            return
        self.last_step = step
        wall, box = self.deformation()
        self.wall_peak = tuple(max(old, new) for old, new in zip(self.wall_peak, wall, strict=True))
        self.box_peak = max(self.box_peak, box)
        lift_dz = 0.0
        if self.lift_start is not None:
            index, z0 = self.lift_start
            lift_dz = float(self.cup_pos(index)[2] - z0)
            self.lift_dz_peak = max(self.lift_dz_peak, lift_dz)
            self.lift_tilt_peak = max(self.lift_tilt_peak, self.cup_tilt(index))
        if step % FRAME_STRIDE and not force:
            return
        hud = self.hud
        if self.demo == "6a" and not self.ours and min(wall) > 12:
            hud = replace(hud, badge="CUP CRUSHED!", color=RED)
        if (self.demo == "6a" and hud.badge == "SAFE MICRO-LIFT" and self.grip_n == 6.5
                and lift_dz > self.probe_frame_dz):
            self.probe_frame_dz = lift_dz
            key = "probe_or_stall"
        if self.demo == "6b" and box >= 28:
            hud = replace(hud, badge="BOX CRUSHED!", color=RED)
            if "critical_contact" not in self.markers:
                key = "critical_contact"
        if key:
            self.markers[key] = len(self.frames)
        self.renderer.update_scene(data, camera=CAMERA_NAME)
        self.frames.append(Frame(self.renderer.render(), hud, float(data.time), self.grip_n, wall, box))

    def mark(self, key):
        self.capture(key=key, force=True)

    def attach_capture(self):
        session = self.session
        step_osc = session.ctrl.step_osc
        set_active_body = session._set_active_body

        def select_body(name):
            body_id = set_active_body(name)
            # The original contact-force reader only considers the parent geoms.
            # Include the side panels, which are child bodies in both variants.
            model = session.model
            session.ctrl.obj_gids.update(
                g for g, body in enumerate(model.geom_bodyid) if model.body_parentid[body] == body_id
            )
            return body_id

        def recorded_step(*args, **kwargs):
            result = step_osc(*args, **kwargs)
            self.grip_n = kwargs.get("grip_force_each_n", 0.0) if kwargs.get("grip_mode") == "force" else 0.0
            self.capture()
            return result

        def recorded_pose_step(_phase, _info):
            if round(session.data.time / session.model.opt.timestep) != self.last_step:
                self.grip_n = 0.0
                self.capture()

        session._set_active_body = select_body
        session.ctrl.step_osc = recorded_step
        session.frame_cb = recorded_pose_step
        session.frame_stride = 1

    def cup_pos(self, index):
        return self.session.data.body(f"h2_cup_{index}").xpos

    def cup_tilt(self, index):
        return self.backend._tilt_deg(self.session.data.body(f"h2_cup_{index}").xquat)

    def cup_footprint_bottom(self, index):
        model, data = self.session.model, self.session.data
        bottoms = []
        for name in (f"h2_cup_{index}_base", f"wall_{index}_L_foot", f"wall_{index}_R_foot"):
            geom = data.geom(name)
            z_extent = abs(geom.xmat.reshape(3, 3)[2]) @ model.geom(name).size
            bottoms.append(float(geom.xpos[2] - z_extent))
        return min(bottoms)

    def action(self, index, name, effort):
        from src.belief.h2_eval_runner import Action
        from src.belief.phys_memory import ContactObservation

        track = TRACKS[index]
        expected = self.store.marginal_belief(track).mass
        probing = name == "probe"
        action = {"probe": Action.PROBE, "lift": Action.LIFT, "retry": Action.RETRY_LIFT}[name]
        rng = self.episode.noise(1, index, action)
        self.session.rng = rng
        obj = self.cups[index]
        self.lift_start = (index, float(self.cup_pos(index)[2]))
        self.lift_dz_peak = self.lift_tilt_peak = 0.0
        if probing:
            self.probes[track] += 1
            trace = self.backend._rigid_trace(self.session, obj, index, "micro_lift", effort, 0.35)
        else:
            trace = self.backend._run_gated_full_lift(self.session, obj, index, effort, 0.75)
        self.lift_start = None
        estimate = self.backend._contact_estimate(obj, trace, 0, rng)
        wall, box = self.deformation()
        self.estimates.append({
            "track": track, "action": name, "mass_kg": asdict(estimate),
            "prior_mass_kg": asdict(expected), "d_M": expected.mahalanobis_distance(estimate),
            "effort": effort, "grip_command_n": 6.5 if probing else grip_for_effort(effort),
            "grip_contact_p90_n": trace["max_finger_n"], "lift_dz_m": trace["dz_f"],
            "lift_peak_dz_m": float(self.lift_dz_peak), "peak_tilt_deg": float(self.lift_tilt_peak),
            "trace_fail_reason": trace["fail_reason"], "wall_crush_mm": wall, "box_crush_mm": box,
        })
        print(f"  {'right' if self.ours else 'left'} {track} {name}: {estimate.mean:.3f} kg "
              f"(sigma {estimate.std:.3f}), dz {trace['dz_f'] * 1000:.1f} mm", flush=True)
        return ContactObservation(measured_mass=estimate)

    def move_held(self, index, xy, top, effort, *, release_gap=None, release_roll_deg=0.0):
        session, np = self.session, self.np
        tcp, rotation = (value.copy() for value in session.ctrl.tcp_pose())
        offset = self.cup_pos(index).copy() - tcp
        # Leave room for OSC tracking error above the yielding lid. Opening
        # the fingers transfers the load without pushing down on the box.
        if release_gap is None:
            release_gap = 0.008 if top == BOX_TOP else 0.002
        landing = np.array([*xy, top + self.cups[index].half_height + release_gap]) - offset
        clearance = max(tcp[2], landing[2] + 0.074)
        hover = np.array([*landing[:2], clearance])
        kp, kd = np.array([1400., 1400., 1100.]), np.array([82., 82., 72.])
        force_limits = np.array([60., 60., 16.])
        roll_start = 0.0
        release_roll = math.radians(release_roll_deg)
        for goal, steps, roll_end in (
            (np.array([*tcp[:2], clearance]), 110, 0.0), (hover, 260, 0.0), (hover, 45, 0.0),
            (landing, 220, release_roll), (landing, 380 if release_roll else 65, release_roll),
        ):
            start = session.ctrl.tcp_pose()[0].copy()
            for step in range(1, steps + 1):
                u = step / steps
                alpha = u * u * (3.0 - 2.0 * u)
                target_pos = start + alpha * (goal - start)
                target_rotation = rotation
                if roll_end:
                    angle = roll_start + alpha * (roll_end - roll_start)
                    c, s = math.cos(angle), math.sin(angle)
                    target_rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ rotation
                if roll_start:
                    # Correct the final height from the held cup's actual feet.
                    tcp_z = session.ctrl.tcp_pose()[0][2]
                    target_pos[2] = tcp_z + top + release_gap - self.cup_footprint_bottom(index)
                session.ctrl.step_osc(
                    target_pos, target_rotation, kp, kd,
                    kp_rot=75., kd_rot=14., f_lim_xyz=force_limits,
                    grip_mode="force", grip_force_each_n=grip_for_effort(effort),
                )
            roll_start = roll_end

    def release(self, settle=180):
        session, np = self.session, self.np
        session.open_and_retract(z_lift=0.12, steps_open=50, steps_up=92)
        hold, rotation = (value.copy() for value in session.ctrl.tcp_pose())
        kp, kd = np.array([700., 700., 650.]), np.array([56., 56., 50.])
        for _ in range(settle):
            session.ctrl.step_osc(hold, rotation, kp, kd, grip_mode="open", target_finger_q=0.039)

    def supported(self, index, box):
        model = self.session.model
        cup_id = model.body(f"h2_cup_{index}").id
        surface_id = model.geom("h2_box_top" if box else "h2_tray_top").id
        cup_bodies = (cup_id, *self.np.flatnonzero(model.body_parentid == cup_id))
        return self.cup_tilt(index) < 12.0 and any(
            self.backend._cup_contacts(self.session, body, surface_id) for body in cup_bodies
        )

    def place(self, index, effort, box):
        trace = self.estimates[-1]
        assert trace["lift_dz_m"] >= 0.022 and trace["trace_fail_reason"] == "none", trace
        xy = BOX_XY if box else (TRAY_XY[0], TRAY_XY[1] + (0.042, -0.042)[index])
        destination = "fragile box" if box else "sturdy tray"
        self.phase(f"T{index + 1} TO {destination.upper()}",
                   f"Carrying T{index + 1} to the {destination}", self.hud.line2, track=index,
                   color=self.hud.color)
        self.move_held(index, xy, BOX_TOP if box else TRAY_TOP, effort)
        self.release(settle=300 if box else 140)
        assert self.supported(index, box), self.cup_pos(index).tolist()
        assert math.dist(self.cup_pos(index)[:2], xy) < 0.035, self.cup_pos(index).tolist()
        self.routes[TRACKS[index]] = (self.episode.box if box else self.episode.tray).entity_id

    def summary(self):
        wall, box = self.deformation()
        assert model_hash(self.mj, self.session.model, self.np) == self.model_hash, "MuJoCo model changed"
        for index, track in enumerate(TRACKS):
            if track in self.routes:
                assert self.supported(index, self.routes[track] == self.episode.box.entity_id), track
        return {
            "xml_sha256": self.xml_hash, "static_model_sha256": self.model_hash,
            "initial_state_sha256": self.initial_hash, "phase1_state_sha256": self.phase1_hash,
            "probes": sum(self.probes.values()), "probes_by_track": self.probes,
            "association_before": self.association_before, "association_after": self.matrix(),
            "aliasing_std_before_kg": self.aliasing_before,
            "wall_crush_mm": dict(zip(WALL_JOINTS, wall, strict=True)) if wall else {},
            "wall_peak_crush_mm": dict(zip(WALL_JOINTS, self.wall_peak, strict=True)) if wall else {},
            "box_crush_mm": box, "box_peak_crush_mm": self.box_peak,
            "world_model_estimates": self.estimates, "conflict": self.conflict,
            "routes": self.routes, "final_outcome": self.final_outcome,
            "final_cups_xyz_m": {track: self.cup_pos(i).tolist() for i, track in enumerate(TRACKS)},
            "final_cups_tilt_deg": {track: self.cup_tilt(i) for i, track in enumerate(TRACKS)},
        }


def grip_for_effort(effort):
    return 3.2 + 16.5 * effort


def lift_effort(belief: Gaussian1D) -> float:
    from src.belief.h2_eval_runner import effort_for_mass

    return effort_for_mass(belief.mean, max(0.04, belief.std))


def track_one_probe(rollout, matched, other):
    r = rollout
    assert r.engine.evaluate("lift/track_1").status == "UNCERTAIN"
    r.phase("SAFE MICRO-LIFT", "Occlusion spreads identity over A and B",
            f"Aliasing SD {r.aliasing_before['track_1']:.3f} kg  |  One 6.5 N probe", track=0, color=AMBER)
    obs = r.action(0, "probe", 0.40)
    if r.demo == "6a":
        assert max(r.wall_peak) < 1.5, r.wall_peak
    contact = r.store.relocalize_track("track_1", obs, evidence_level=3)
    assert contact.status == "ACCEPTED" and contact.matched_entity_id == matched, contact
    assert contact.resolved_other_tracks == {"track_2": other}, contact
    assert r.engine.evaluate("lift/track_2").status == "VALID"
    r.phase("IDENTITIES RESOLVED", f"T1 = {matched[-1]}  /  T2 = {other[-1]}",
            f"Zero-RGB mass {obs.measured_mass.mean:.2f} kg  |  T2 needs no probe")


def run_swap(r):
    prior = r.store.marginal_belief("track_1").mass
    if not r.ours:
        effort = lift_effort(prior)
        assert r.association_before == IDENTITY_W and math.isclose(prior.mean, 1.12)
        assert grip_for_effort(effort) >= 10.5
        r.action(0, "lift", effort)
        assert min(r.deformation()[0]) > 18, r.deformation()[0]
        assert r.estimates[-1]["lift_dz_m"] >= 0.022, r.estimates[-1]
        # Put the narrowed stance past its balance point with the held pose.
        # Opening the fingers lets gravity and tabletop contact finish the fall.
        r.move_held(0, (0.02, -0.085), 0.0, effort,
                    release_gap=SWAP_RELEASE_GAP, release_roll_deg=SWAP_RELEASE_ROLL_DEG)
        r.estimates[-1]["release_clearance_m"] = r.cup_footprint_bottom(0)
        r.estimates[-1]["release_tilt_deg"] = float(r.cup_tilt(0))
        r.phase("CUP CRUSHED!", "Heavy grip pinched both walls",
                "Releasing 4 cm above the table", track=0, color=RED)
        r.release(settle=300)
        r.final_outcome = "cup_crushed"
        r.phase("CUP CRUSHED!", "Stale T1 = A commanded heavy grip",
                "Cup toppled | Narrow silver rim", color=RED)
        r.mark("crush_released")
        return

    assert r.association_before == UNIFORM_W
    track_one_probe(r, "cup_B", "cup_A")
    assert r.matrix() == SWAPPED_W
    r.capture(force=True)
    for index, track in enumerate(TRACKS):
        box = r.engine.evaluate(f"stack/{track}").status == "VALID"
        assert box == (index == 0)
        effort = lift_effort(r.store.marginal_belief(track).mass)
        if index == 0:
            assert effort == 0.14
        r.phase(f"LIFT T{index + 1}", f"PhysMem commands {grip_for_effort(effort):.1f} N per finger",
                "T1 is empty" if box else "T2 is heavy | No second probe", track=index)
        r.action(index, "lift", effort)
        r.place(index, effort, box=box)
        if box:
            r.mark("box_placed")
    r.final_outcome = "both_cups_placed"
    r.phase("BOTH CUPS PLACED", "Empty T1 on box | Heavy T2 on tray",
            "1 probe total  |  Cup walls and box intact")


def run_refill(r):
    from src.belief.h2_eval_runner import GRAVITY, effort_for_mass

    assert r.association_before == UNIFORM_W
    track_one_probe(r, "cup_A", "cup_B")
    assert r.matrix() == IDENTITY_W
    effort = lift_effort(r.store.marginal_belief("track_1").mass)
    r.phase("LIFT T1", "T1 reassociated with the filled cup A", r.hud.line2, track=0)
    r.action(0, "lift", effort)
    r.place(0, effort, box=False)

    stack_before = r.engine.evaluate("stack/track_2")
    assert stack_before.status == "VALID", stack_before
    prior = r.store.marginal_belief("track_2").mass
    light_effort = lift_effort(prior)
    assert light_effort == 0.14
    r.phase("GENTLE LIFT T2", f"Memory expects {prior.mean:.2f} kg  |  5.5 N grip",
            "Vertical liftoff check before lateral motion", track=1, color=AMBER)
    obs = r.action(1, "lift", light_effort)
    stalled = r.estimates[-1]
    assert stalled["lift_peak_dz_m"] < 0.020 and stalled["peak_tilt_deg"] < 8, stalled
    assert stalled["trace_fail_reason"] == "none", stalled
    stalled["outcome"] = "lift_stall"
    r.phase1_hash = r.state_hash()
    decision = r.store.relocalize_track("track_2", obs, auto_override_on_stale=r.ours)
    d_m = decision.candidate_mahalanobis["cup_B"]
    assert d_m > CONFLICT_THRESHOLD and decision.status == "STALE_MEMORY_CONFLICT", decision
    assert decision.stale_override_triggered == r.ours, decision
    stack_after = r.engine.evaluate("stack/track_2")
    assert stack_after.status == ("INVALID" if r.ours else "VALID"), stack_after
    r.conflict = {
        "status": decision.status, "d_M": d_m, "threshold": CONFLICT_THRESHOLD,
        "override": decision.stale_override_triggered, "stack_before": asdict(stack_before),
        "stack_after": asdict(stack_after), "mass_before_kg": asdict(prior),
        "mass_after_kg": asdict(r.store.marginal_belief("track_2").mass),
    }
    r.phase("LIFT STALLED", f"Expected {prior.mean:.2f} kg  |  Measured {obs.measured_mass.mean:.2f} kg",
            "Stale memory overridden" if r.ours else "Conflict ignored  |  Stale box route retained",
            track=1, color=AMBER if r.ours else RED)
    r.mark("probe_or_stall")
    r.release(settle=30)
    # Match the H2 retry rule: a stalled, force-limited lift needs extra vertical headroom.
    mass = obs.measured_mass
    retry_force = 3.8 + 20.0 * (light_effort + 0.24)
    retry_mass = max(mass.mean, retry_force / GRAVITY - 0.16 - 1.15 * mass.std)
    effort = effort_for_mass(retry_mass, mass.std)
    r.phase("RETRY T2", "Contact load sets retry effort on both sides", r.hud.line2, track=1,
            color=TEAL if r.ours else RED)
    r.action(1, "retry", effort)
    r.place(1, effort, box=stack_after.status == "VALID")
    r.final_outcome = "diverted_to_tray" if r.ours else "box_crushed"
    r.phase("BOTH CUPS ON TRAY" if r.ours else "BOX CRUSHED!",
            "Heavy T2 diverted to the tray" if r.ours else "Heavy T2 landed on the fragile box",
            "Cardboard box intact" if r.ours else "Box remains collapsed under the load",
            color=TEAL if r.ours else RED)


def record_rollout(demo, xml, backend, episode, ours):
    r = Rollout(demo, xml, backend, episode, ours)
    try:
        r.association_before = r.matrix()
        r.aliasing_before = {track: r.store.marginal_belief(track).mass_std_aliasing for track in TRACKS}
        if demo == "6a" and not ours:
            r.phase("STALE HARD ID", SWAP_START, SWAP_HARD_ID, track=0, color=RED)
        elif demo == "6a":
            r.phase("OCCLUDED TRACKS", SWAP_START, SWAP_UNKNOWN, color=AMBER)
        else:
            r.phase("OCCLUDED TRACKS", *REFILL_START, color=AMBER)
        r.mark("start")
        r.frames.extend([r.frames[-1]] * (FPS // 2))
        if demo == "6a":
            run_swap(r)
        else:
            run_refill(r)
        r.session.move_to_pose(r.np.array([-0.12, 0.0, 0.30]), backend._rot_topdown(yaw=0.0),
                               steps=120, finger_q=0.039)
        r.mark("final_outcome")
        return r.frames, r.markers, r.summary()
    finally:
        r.renderer.close()


def verify_pair(demo, left, right):
    assert left["xml_sha256"] == right["xml_sha256"], "Left/right XML differs"
    assert left["static_model_sha256"] == right["static_model_sha256"], "Compiled models differ"
    assert left["initial_state_sha256"] == right["initial_state_sha256"], "Initial states differ"
    assert right["probes_by_track"] == {"track_1": 1, "track_2": 0}, right["probes_by_track"]
    assert right["box_peak_crush_mm"] < STICK_TOLERANCE_MM, right["box_peak_crush_mm"]
    if demo == "6a":
        assert left["probes"] == 0
        clearance = left["world_model_estimates"][0]["release_clearance_m"]
        assert abs(clearance - SWAP_RELEASE_GAP) < 0.010, clearance
        assert min(left["wall_crush_mm"].values()) > 18, left["wall_crush_mm"]
        assert left["final_cups_tilt_deg"]["track_1"] > 60, left["final_cups_tilt_deg"]
        assert max(right["wall_peak_crush_mm"].values()) < 1.5, right["wall_peak_crush_mm"]
        assert right["final_cups_tilt_deg"]["track_1"] < 2, right["final_cups_tilt_deg"]
        assert left["box_peak_crush_mm"] < STICK_TOLERANCE_MM, left["box_peak_crush_mm"]
    else:
        assert left["probes_by_track"] == right["probes_by_track"]
        assert left["phase1_state_sha256"] == right["phase1_state_sha256"], "A3 common phase differs"
        assert left["world_model_estimates"][:3] == right["world_model_estimates"][:3], "A3 evidence differs"
        assert 28 <= left["box_crush_mm"] <= 30.5, left["box_crush_mm"]


@lru_cache(maxsize=8)
def font(size):
    from PIL import ImageFont

    # Same font search order as record_flagship_comparison_videos.py.
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_text_checked(draw, pos, text, face, color, max_x, max_y):
    if not text:
        return
    for size in range(getattr(face, "size", 11), 8, -1):
        bounds = draw.textbbox(pos, text, font=face)
        if bounds[2] <= max_x and bounds[3] <= max_y:
            draw.text(pos, text, font=face, fill=color)
            return
        face = face.font_variant(size=size - 1) if hasattr(face, "font_variant") else font(size - 1)
    raise ValueError(f"HUD text does not fit at {pos}: {text!r}")


def draw_threshold_bar(draw, box, value, limit, scale, tick, *, active=True):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=3, fill=(30, 41, 59))
    fill_x = x0 + round((x1 - x0) * min(1, max(0, value / scale)))
    color = (148, 163, 184) if not active else ((220, 38, 38) if value > limit else (20, 184, 166))
    if fill_x > x0:
        draw.rounded_rectangle((x0, y0, fill_x, y1), radius=3, fill=color)
    stop = x0 + round((x1 - x0) * limit / scale)
    draw.line((stop, y0 - 2, stop, y1 + 2), fill=tick, width=2)


def draw_grip_gauge(draw, box, grip_n, track):
    x0, y0, x1, y1 = box
    draw_text_checked(draw, (x0, y0), f"Grip {grip_n:.1f} N", font(11), "white", x1, y1)
    draw_threshold_bar(draw, (x0, y0 + 22, x1, y0 + 31), grip_n, WALL_YIELD_N, 13.5,
                       (250, 204, 21), active=track == 0)
    draw_text_checked(draw, (x0, y0 + 41), "Yield 8.0 N", font(11),
                      (250, 204, 21), x1, y1)


def draw_matrix(draw, x, y, matrix, hard_id):
    draw.text((x, y), "Hard ID" if hard_id else "Matrix W", fill="white", font=font(11))
    for col, label in enumerate(("A", "B")):
        draw.text((x + 24 + col * 29, y + 15), label, fill="#cbd5e1", font=font(11))
    for row, weights in enumerate(matrix):
        yy = y + 30 + row * 17
        draw.text((x, yy), f"T{row + 1}", fill="#cbd5e1", font=font(11))
        for col, weight in enumerate(weights):
            xx = x + 19 + col * 29
            fill = (36, round(49 + weight * 93), round(69 + weight * 65))
            draw.rounded_rectangle((xx, yy, xx + 26, yy + 15), radius=3, fill=fill)
            draw.text((xx + 2, yy), f"{weight:.1f}", fill="white", font=font(11))


def draw_conflict(draw, box, frame):
    x0, y0, x1, y1 = box
    d_m, stack = frame.hud.d_m, frame.hud.stack
    distance = "pending" if d_m is None else f"{d_m:.2f}σ"
    draw_text_checked(draw, (x0, y0), f"d_M {distance}  |  threshold 3.0σ",
                      font(11), "white", x1, y1)
    draw_threshold_bar(draw, (x0, y0 + 18, x1 - 1, y0 + 25), d_m or 0,
                       CONFLICT_THRESHOLD, 8.0, (248, 113, 113))
    status = "INVALID → TRAY" if stack == "INVALID" else stack
    tint = {"VALID": TEAL, "INVALID": RED, "UNCERTAIN": AMBER}[stack]
    draw.rounded_rectangle((x0, y0 + 34, x0 + 96, y0 + 52), radius=5, fill=tint)
    draw_text_checked(draw, (x0 + 4, y0 + 35), status, font(11), "white", x0 + 93, y1)
    draw_text_checked(draw, (x0 + 106, y0 + 35), f"Crush {max(0, frame.box_mm):.1f} mm",
                      font(11), "white", x1, y1)
    draw_text_checked(draw, (x0, y0 + 54), "stack_safe(T2, Box)", font(11), "#cbd5e1", x1, y1)


def compose_frame(demo, left, right):
    from PIL import Image, ImageDraw

    title, sub, baseline = {
        "6a": ("H2 / A2   Occluded Blind Swap",
               "Visually identical cups  |  Track identity changes behind occlusion",
               "Hard-ID w/o Matrix W"),
        "6b": ("H2 / A3   Environment Mutation / Secret Refill",
               "A cached empty-cup belief meets a new load  |  Same physics and motion through the stall",
               "PhysMem w/o Conflict Veto"),
    }[demo]
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw_text_checked(draw, (14, 7), title, font(16), "white", CANVAS_W - 14, 28)
    draw_text_checked(draw, (14, 29), sub, font(12), "#cbd5e1", CANVAS_W - 14, TOP_H)
    draw.rectangle((PANE_W, TOP_H, PANE_W + DIV_W - 1, CANVAS_H - 1), fill="#334155")
    for x, frame, header, tint, accent in (
        (0, left, baseline, "#7f1d1d", "#fca5a5"),
        (PANE_W + DIV_W, right, "PhysMem (Ours)", "#115e59", "#5eead4"),
    ):
        rgb = frame.rgb if isinstance(frame.rgb, Image.Image) else Image.fromarray(frame.rgb)
        canvas.paste(rgb, (x, VIEW_TOP))
        draw.rectangle((x, TOP_H, x + PANE_W - 1, VIEW_TOP - 1), fill=tint)
        draw_text_checked(draw, (x + 12, TOP_H + 6), header, font(13), "white", x + PANE_W - 12, VIEW_TOP)
        hud = frame.hud
        badge_x1 = x + PANE_W - 10
        badge_x0 = badge_x1 - math.ceil(draw.textlength(hud.badge, font=font(12))) - 16
        draw.rounded_rectangle((badge_x0, VIEW_TOP + 10, badge_x1, VIEW_TOP + 34), radius=5, fill=hud.color)
        draw_text_checked(draw, (badge_x0 + 8, VIEW_TOP + 14), hud.badge, font(12), "white",
                          badge_x1 - 4, VIEW_TOP + 33)
        if hud.badge in ("CUP CRUSHED!", "BOX CRUSHED!"):
            draw.rectangle((x + 2, VIEW_TOP + 2, x + PANE_W - 3, HUD_TOP - 3), outline=RED, width=4)
        widget_x = x + PANE_W - 226
        for y, line, color, size in (
            (12, hud.line1, "white", 12), (36, hud.line2, accent, 12),
            (58, f"Sim {frame.time:.2f}s  |  Identical MuJoCo XML", "#94a3b8", 11),
        ):
            draw_text_checked(draw, (x + 12, HUD_TOP + y), line, font(size), color,
                              widget_x - 8, CANVAS_H - 5)
        widget = (widget_x, HUD_TOP + 7, x + PANE_W - 8, CANVAS_H - 7)
        draw.rounded_rectangle(widget, radius=5, fill="#1a2537", outline="#475569")
        wx0, wy0, wx1, wy1 = widget
        if demo == "6a":
            draw_matrix(draw, wx0 + 6, wy0 + 3, hud.matrix, hard_id=x == 0)
            draw_grip_gauge(draw, (wx0 + 106, wy0 + 6, wx1 - 6, wy1 - 3), frame.grip_n, hud.track)
        else:
            draw_conflict(draw, (wx0 + 6, wy0 + 3, wx1 - 5, wy1), frame)
    draw.line((0, HUD_TOP, CANVAS_W, HUD_TOP), fill="#334155", width=2)
    return canvas


def qa_indices(demo, left_marks, right_marks, frame_count):
    probe = right_marks["probe_or_stall"]
    critical = (max(left_marks["crush_released"], right_marks["box_placed"]) if demo == "6a"
                else left_marks["critical_contact"])
    indices = (0, probe, critical, frame_count - 1)
    assert tuple(sorted(set(indices))) == indices, indices
    return dict(zip(QA_KEYS, indices, strict=True))


def contact_sheet(frames):
    from PIL import Image, ImageDraw

    gutter, label_h = 8, 26
    tile_w, tile_h = CANVAS_W, CANVAS_H + label_h
    sheet = Image.new("RGB", (2 * tile_w + 3 * gutter, 2 * tile_h + 3 * gutter), "#0b1220")
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(QA_KEYS):
        x = gutter + i % 2 * (tile_w + gutter)
        y = gutter + i // 2 * (tile_h + gutter)
        draw.text((x + 7, y + 5), label, font=font(13), fill="#e2e8f0")
        sheet.paste(frames[label], (x, y + label_h))
    return sheet


def write_demo(demo, directory, left, right, left_marks, right_marks):
    import imageio_ffmpeg

    count = max(len(left), len(right)) + round(FPS * 1.2)
    count = max(count, FPS * 14)
    indices = qa_indices(demo, left_marks, right_marks, count)
    frame_keys = {index: label for label, index in indices.items()}
    snapshots = {}
    writer = imageio_ffmpeg.write_frames(
        str(directory / f"{FILE_STEMS[demo]}.mp4"), (CANVAS_W, CANVAS_H), fps=FPS, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=1,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)
    previous = None
    try:
        for i in range(count):
            pair = (min(i, len(left) - 1), min(i, len(right) - 1))
            if pair != previous:
                canvas = compose_frame(demo, left[pair[0]], right[pair[1]])
                rgb = canvas.tobytes()
                previous = pair
            writer.send(rgb)
            if i in frame_keys:
                snapshots[frame_keys[i]] = canvas
    finally:
        writer.close()
    contact_sheet(snapshots).save(directory / f"qa_demo{demo}.png")
    return count, indices


def write_showcase(directory):
    import imageio_ffmpeg

    path = directory / "demo6_physmem_h2_showcase.mp4"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(directory / f"{FILE_STEMS['6a']}.mp4"),
        "-i", str(directory / f"{FILE_STEMS['6b']}.mp4"),
        "-filter_complex", "concat=n=2:v=1:a=0", "-an", "-c:v", "libx264", "-crf", "18",
        "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS), "-movflags", "+faststart", str(path),
    ], check=True)


def render(args):
    sys.path.insert(0, str(ROOT))
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    from scripts.run_franka_h2_physmem_benchmark import (
        BOX_TOP as H2_BOX_TOP, BOX_XY as H2_BOX_XY, DEFAULT_CHECKPOINT as H2_CHECKPOINT,
        TRAY_TOP as H2_TRAY_TOP, TRAY_XY as H2_TRAY_XY, FrankaMuJoCoH2Backend,
    )

    assert (BOX_TOP, BOX_XY, TRAY_TOP, TRAY_XY, DEFAULT_CHECKPOINT) == (
        H2_BOX_TOP, H2_BOX_XY, H2_TRAY_TOP, H2_TRAY_XY, H2_CHECKPOINT,
    )
    backend = FrankaMuJoCoH2Backend(args.wm_ckpt, args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.wm_ckpt), "device": str(backend.device), "fps": FPS, "demos": {}}
    with tempfile.TemporaryDirectory(prefix=".demo6-", dir=args.out_dir) as temp_dir:
        directory = Path(temp_dir)
        for demo in args.demos:
            episode = demo_episode(demo)
            obj = backend._cup_object(episode.cups[0])
            base_xml = backend._build_scene(obj, panda_dir=backend._panda_dir)
            xml = build_demo_xml(demo, base_xml, obj.radius, obj.half_height)
            validate_scene(demo, xml)
            print(f"Demo {demo}  |  XML sha256 {xml_sha256(xml)}", flush=True)
            left, left_marks, left_summary = record_rollout(demo, xml, backend, episode, ours=False)
            right, right_marks, right_summary = record_rollout(demo, xml, backend, episode, ours=True)
            verify_pair(demo, left_summary, right_summary)
            count, indices = write_demo(demo, directory, left, right, left_marks, right_marks)
            summary["demos"][demo] = {
                "scenario": episode.scenario, "true_masses_kg": dict(zip(TRACKS, MASS_KG[demo], strict=True)),
                "xml_sha256_left": left_summary["xml_sha256"], "xml_sha256_right": right_summary["xml_sha256"],
                "xml_identical": True, "frames": count, "duration_s": count / FPS, "qa_frames": indices,
                "left": left_summary, "right": right_summary,
            }
            del left, right
        if len(args.demos) == len(FILE_STEMS):
            write_showcase(directory)
        (directory / "demo6_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        for path in sorted(directory.iterdir(), key=lambda p: p.name == "demo6_summary.json"):
            path.replace(args.out_dir / path.name)
    print(f"Wrote Demo 6 outputs to {args.out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", nargs="+", choices=tuple(FILE_STEMS), default=list(FILE_STEMS))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--wm-ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run-xml", action="store_true", help="Validate scene structure without MuJoCo or Torch")
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Demo 6 must run with Python assertions enabled")
    args.demos = list(dict.fromkeys(args.demos))
    if args.dry_run_xml:
        for demo in args.demos:
            xml = build_demo_xml(demo, DRY_BASE_XML)
            validate_scene(demo, xml)
            print(f"{demo} XML structure OK  |  sha256 {xml_sha256(xml)}")
    else:
        render(args)


if __name__ == "__main__":
    main()
