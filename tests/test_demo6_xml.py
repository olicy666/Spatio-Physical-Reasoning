"""Local checks for the Demo 6 builder, memory and split-screen composition."""
from __future__ import annotations

import math
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import record_demo6_physmem as demo6

ROOT = Path(__file__).resolve().parents[1]


class Demo6Tests(unittest.TestCase):
    def test_dry_run_without_site_packages(self):
        run = subprocess.run(
            [sys.executable, "-S", "scripts/record_demo6_physmem.py", "--dry-run-xml"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        self.assertIn("6a XML structure OK", run.stdout)
        self.assertIn("6b XML structure OK", run.stdout)

    def test_deterministic_xml_and_common_props(self):
        supports = []
        for demo in ("6a", "6b"):
            xml = demo6.build_demo_xml(demo, demo6.DRY_BASE_XML)
            demo6.validate_scene(demo, xml)
            self.assertEqual(xml, demo6.build_demo_xml(demo, demo6.DRY_BASE_XML))
            root = ET.fromstring(xml)
            supports.append([
                ET.tostring(root.find(f"./worldbody/{query}"))
                for query in ("body[@name='h2_box']", "geom[@name='h2_tray_top']")
            ])
            for i in range(2):
                cup = root.find(f"./worldbody/body[@name='h2_cup_{i}']")
                self.assertEqual(len(cup.findall("freejoint")), 1)
                if demo == "6b":
                    self.assertEqual(cup.find("geom").get("type"), "cylinder")
        self.assertEqual(*supports)

    def test_a2_support_feet_and_silver_rims_move_inward(self):
        root = ET.fromstring(demo6.build_demo_xml("6a", demo6.DRY_BASE_XML))
        cups = [root.find(f"./worldbody/body[@name='h2_cup_{i}']") for i in range(2)]
        exteriors = [[{k: v for k, v in g.attrib.items() if k != "name"} for g in cup.iter("geom")]
                     for cup in cups]
        self.assertEqual(*exteriors)
        self.assertEqual(float(cups[0].find("geom").get("size").split()[1]), 0.008)
        for part in ("foot", "rim", "front", "back"):
            before, after = [], []
            for wall, inward in zip(cups[0].findall("body"), (0.020, -0.020), strict=True):
                geom = wall.find(f"geom[@name='{wall.get('name')}_{part}']")
                pos = [float(x) + float(y) for x, y in zip(wall.get("pos").split(), geom.get("pos").split())]
                _, sy, sz = map(float, geom.get("size").split())
                before.extend((pos[1] - sy, pos[1] + sy))
                after.extend((pos[1] + inward - sy, pos[1] + inward + sy))
                if part == "foot":
                    self.assertAlmostEqual(pos[2] - sz, -0.057)
                    self.assertNotEqual(geom.get("contype"), "0")
                elif part == "rim":
                    self.assertEqual(geom.get("rgba"), "0.82 0.86 0.91 1.0")
            width = max(after) - min(after)
            self.assertLess(width, 0.5 * (max(before) - min(before)))
            if part in ("foot", "rim"):
                self.assertLess(width, 0.017)

    def test_camera_basis(self):
        rx, ry, rz, ux, uy, uz = demo6.camera_xyaxes()
        right, up = (rx, ry, rz), (ux, uy, uz)
        self.assertAlmostEqual(math.hypot(*right), 1.0)
        self.assertAlmostEqual(math.hypot(*up), 1.0)
        self.assertAlmostEqual(sum(x * y for x, y in zip(right, up)), 0.0)
        back = (ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux)
        expected = tuple(p - t for p, t in zip(demo6.CAMERA_POS, demo6.CAMERA_TARGET))
        for value, distance in zip(back, expected):
            self.assertAlmostEqual(value, distance / math.hypot(*expected))

    def test_swap_memory_preserves_hard_id_and_resolves_full_policy(self):
        from src.belief.phys_memory import ContactObservation, Gaussian1D

        episode = demo6.demo_episode("6a")
        hard, hard_engine = demo6.demo_memory(episode, hard_id=True)
        self.assertAlmostEqual(hard.marginal_belief("track_1").mass.mean, 1.12)
        self.assertEqual(hard_engine.evaluate("lift/track_1").status, "VALID")
        full, full_engine = demo6.demo_memory(episode, hard_id=False)
        self.assertEqual(full.get_aliasing_group(demo6.GROUP).association_matrix().tolist(),
                         [[0.5, 0.5], [0.5, 0.5]])
        self.assertAlmostEqual(full.marginal_belief("track_1").mass_std_aliasing, 0.475)
        contact = full.relocalize_track("track_1", ContactObservation(measured_mass=Gaussian1D(0.18, 0.05)))
        self.assertEqual(contact.resolved_other_tracks, {"track_2": "cup_A"})
        self.assertEqual(full_engine.evaluate("lift/track_2").status, "VALID")
        self.assertEqual(full_engine.evaluate("stack/track_1").status, "VALID")

    def test_refill_conflict_flips_only_the_veto_policy(self):
        from src.belief.phys_memory import ContactObservation, Gaussian1D

        episode = demo6.demo_episode("6b")
        for veto in (False, True):
            with self.subTest(veto=veto):
                store, engine = demo6.demo_memory(episode, hard_id=False)
                known = store.relocalize_track("track_1", ContactObservation(measured_mass=Gaussian1D(0.92, 0.05)))
                self.assertEqual(known.resolved_other_tracks, {"track_2": "cup_B"})
                self.assertEqual(engine.evaluate("stack/track_2").status, "VALID")
                stall = store.relocalize_track("track_2", ContactObservation(measured_mass=Gaussian1D(0.78, 0.10)),
                                               auto_override_on_stale=veto)
                self.assertEqual(stall.status, "STALE_MEMORY_CONFLICT")
                self.assertGreater(stall.candidate_mahalanobis["cup_B"], demo6.CONFLICT_THRESHOLD)
                self.assertEqual(engine.evaluate("stack/track_2").status, "INVALID" if veto else "VALID")

    def test_hud_and_four_composed_qa_frames(self):
        from PIL import Image

        pane = Image.new("RGB", (demo6.PANE_W, demo6.PANE_H), "#ece5cf")
        left = demo6.Frame(pane, demo6.Hud("CUP CRUSHED!", "Stale association", "Heavy grip",
                                          color=demo6.RED, d_m=4.0, stack="VALID", track=0),
                           grip_n=10.8, box_mm=29.8)
        right = demo6.Frame(pane, demo6.Hud("CONTACT", "Contact observation", "New assignment",
                                           matrix=demo6.SWAPPED_W, d_m=4.0, stack="INVALID", track=0),
                            grip_n=6.5)
        for demo in ("6a", "6b"):
            with self.subTest(demo=demo):
                frame = demo6.compose_frame(demo, left, right)
                self.assertEqual(frame.size, (demo6.CANVAS_W, demo6.CANVAS_H))
                self.assertNotEqual(frame.getpixel((5, demo6.TOP_H)), frame.getpixel((demo6.PANE_W + 8, demo6.TOP_H)))
                left_marks = {"crush_released": 65, "critical_contact": 70}
                right_marks = {"probe_or_stall": 30, "box_placed": 70}
                indices = demo6.qa_indices(demo, left_marks, right_marks, 120)
                self.assertEqual(tuple(indices.values()), (0, 30, 70, 119))
                sheet = demo6.contact_sheet(dict.fromkeys(indices, frame))
                self.assertEqual(sheet.size, (2 * demo6.CANVAS_W + 24, 2 * (demo6.CANVAS_H + 26) + 24))

    def test_hud_draws_full_labels_and_shrinks_to_fit(self):
        from PIL import Image, ImageDraw

        pane = Image.new("RGB", (demo6.PANE_W, demo6.PANE_H))
        surface = Image.new("RGB", (demo6.CANVAS_W, demo6.CANVAS_H))
        draw = ImageDraw.Draw(surface)
        draw.text = Mock(wraps=draw.text)
        starts = {
            "6a": ((demo6.SWAP_START, demo6.SWAP_HARD_ID), (demo6.SWAP_START, demo6.SWAP_UNKNOWN)),
            "6b": (demo6.REFILL_START, demo6.REFILL_START),
        }
        for demo, lines in starts.items():
            with self.subTest(demo=demo), patch.object(ImageDraw, "Draw", return_value=draw):
                draw.text.reset_mock()
                for pair in lines:
                    self.assertTrue(all(len(line) <= 42 for line in pair))
                left = demo6.Frame(pane, demo6.Hud("CONTACT", *lines[0], stack="VALID"), grip_n=10.8)
                right = demo6.Frame(pane, demo6.Hud("CONFLICT", *lines[1], stack="INVALID", d_m=8.25),
                                    box_mm=30.0)
                demo6.compose_frame(demo, left, right)
                drawn = [call.args[1] for call in draw.text.call_args_list]
                widget_labels = ("Yield 8.0 N",) if demo == "6a" else ("INVALID → TRAY", "Crush 30.0 mm")
                for label in (*lines[0], *lines[1], *widget_labels):
                    self.assertIn(label, drawn)
                self.assertTrue(all("…" not in text and "..." not in text for text in drawn))
        draw.text.reset_mock()
        label = "Crush 30.0 mm"
        max_width = draw.textbbox((0, 0), label, font=demo6.font(11))[2]
        demo6.draw_text_checked(draw, (0, 0), label, demo6.font(24), "white", max_width, 35)
        self.assertEqual(draw.text.call_args.args[1], label)
        self.assertLess(draw.text.call_args.kwargs["font"].size, 24)
