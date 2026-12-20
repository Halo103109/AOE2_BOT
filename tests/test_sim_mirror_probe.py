"""Offline unit tests for tools/sim_mirror_probe.py."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest import mock

from sim import Rules, battlefield
from sim.map import Grid
from sim.model import Order, Slot
from sim.world import World
from tools import sim_mirror_probe as probe

STANDARD_RULES = Path(__file__).resolve().parents[1] / "sim" / "standard.json"


class MirrorProbeTests(unittest.TestCase):
    def test_reflection_and_position_tolerance(self):
        self.assertEqual(probe.unmirror_point((12.5, 4.0), 68, False), (12.5, 4.0))
        self.assertEqual(probe.unmirror_point((55.5, 4.0), 68, True), (12.5, 4.0))
        self.assertEqual(probe.unmirror_cell((67, 3), 68, True), (0, 3))

        e_fwd = [{"tick": 1, "event": "start", "actor": 1, "pos": (10.0, 5.0), "verb": "move"}]
        e_rev_tiny = [{"tick": 1, "event": "start", "actor": 1, "pos": (58.0 + 1e-7, 5.0), "verb": "move"}]
        e_rev_big = [{"tick": 1, "event": "start", "actor": 1, "pos": (58.0 + 1e-3, 5.0), "verb": "move"}]
        self.assertIsNone(probe._compare_events(e_fwd, e_rev_tiny, 0, 68, pos_tol=1e-5, num_tol=1e-9))
        diff = probe._compare_events(e_fwd, e_rev_big, 0, 68, pos_tol=1e-5, num_tol=1e-9)
        self.assertIsNotNone(diff)
        self.assertEqual(diff["fields"], ["pos"])

    def test_short_primary_and_auto_fallback(self):
        summary = probe.run_probe("auto", seed=17, seconds=18, max_wall_s=30.0)
        self.assertEqual(summary["mode"], "auto")
        self.assertEqual([r["case"] for r in summary["runs"]], ["primary", "ffa"])
        primary, ffa = summary["runs"]
        self.assertEqual(primary["status"], "matched")
        self.assertEqual(primary["ticks_checked"], 36)
        self.assertEqual(primary["config"]["teams"], [None, None])
        self.assertEqual(primary["config"]["strategies"], ["balanced", "balanced"])
        self.assertEqual(primary["config"]["limit_s"], 4200)
        self.assertIsNone(primary["divergence"])
        self.assertEqual(ffa["status"], "matched")
        self.assertEqual(ffa["config"]["teams"], [None, None, None])
        self.assertEqual(ffa["config"]["strategies"], ["balanced", "rush", "boom"])

    def test_detects_even_footprint_elevation_divergence(self):
        width, height = 16, 16
        rows = ["." * width for _ in range(height)]
        h_fwd = [[1] * width for _ in range(height)]
        # Knight tile (8, 7) and west half of farm footprint (9, 8) are at height 2;
        # east half (10, 8) stays at height 1.
        h_fwd[7][8] = 2
        h_fwd[8][9] = 2
        h_rev = [list(reversed(row)) for row in h_fwd]

        rules = Rules.load(STANDARD_RULES)
        systems = {"battlefield": {"elevation": {"high_multiplier": 1.15, "low_multiplier": 0.85}}}

        def make_world(reverse: bool) -> tuple[World, int, int]:
            grid = Grid(rows, heights=h_rev if reverse else h_fwd)
            slots = [
                Slot(1, None, facing=-1 if reverse else 1),
                Slot(2, None, facing=1 if reverse else -1),
            ]
            w = World(grid, slots, seed=17, rules=rules, hz=2, trace=True, systems=systems)
            k_pos = (width - 8.5, 7.5) if reverse else (8.5, 7.5)
            f_pos = (width - 10.0, 8.0) if reverse else (10.0, 8.0)
            kid = w.spawn(1, "knight", k_pos)
            fid = w.spawn(2, "farm", f_pos)
            return w, kid, fid

        def run_pair():
            w0, k0, f0 = make_world(False)
            w1, k1, f1 = make_world(True)
            # Issue attack using each seat's public contact handle.
            h0 = w0.contact_id(1, f0)
            h1 = w1.contact_id(1, f1)
            w0.issue({1: (Order(k0, "attack", h0),)})
            w1.issue({1: (Order(k1, "attack", h1),)})

            cursor = len(w0.events)
            diff = None
            for _ in range(6):
                w0.step()
                w1.step()
                diff = probe._compare_events(w0.events, w1.events, cursor, width, pos_tol=1e-5, num_tol=1e-9)
                if diff is not None:
                    break
                cursor = len(w0.events)
            return w0, w1, f0, f1, diff

        # Explicitly reproduce the legacy single-cell grid.elevation(point) bias and probe diagnosis.
        with mock.patch("sim.battlefield._elevation_at", new=lambda grid, point: grid.elevation(point)):
            w0, w1, f0, f1, diff = run_pair()

            self.assertIsNotNone(diff)
            self.assertEqual(diff["forward"]["event"], "damage")
            self.assertIn("damage", diff["fields"])
            self.assertGreater(diff["forward"]["damage"], diff["mirrored"]["damage"])

            context, diagnosis = probe._collect_context(w0, w1, diff, width)
            self.assertIsNotNone(diagnosis)
            self.assertIn("Elevation modifier mismatch", diagnosis)
            farm_ctx = context["entities"][str(f0)]
            self.assertEqual(farm_ctx["forward"]["elevation"], 1)
            self.assertEqual(farm_ctx["mirrored"]["elevation"], 2)
            self.assertEqual(farm_ctx["forward"]["cell_elevation"], 1)
            self.assertEqual(farm_ctx["mirrored"]["cell_elevation"], 2)

        # With repaired symmetric boundary sampling restored, both directions deal identical damage.
        w0, w1, f0, f1, diff = run_pair()
        self.assertIsNone(diff)
        fwd_damage = [e for e in w0.events if e["event"] == "damage"]
        rev_damage = [e for e in w1.events if e["event"] == "damage"]
        self.assertGreater(len(fwd_damage), 0)
        self.assertEqual(len(fwd_damage), len(rev_damage))
        self.assertEqual([e["damage"] for e in fwd_damage], [e["damage"] for e in rev_damage])
        self.assertEqual(fwd_damage[0]["damage"], 11.5)
        self.assertEqual(battlefield._elevation_at(w0.grid, w0.units[f0].pos), 1.25)
        self.assertEqual(battlefield._elevation_at(w1.grid, w1.units[f1].pos), 1.25)

    def test_cli_json_and_validation(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = probe.main(["--case", "primary", "--seconds", "12", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "primary")
        self.assertEqual(payload["runs"][0]["schema"], "sim.mirror_probe.v1")
        self.assertEqual(payload["runs"][0]["ticks_checked"], 24)

        with self.assertRaises(ValueError):
            probe.build_case("unknown")
        with self.assertRaises(ValueError):
            probe.run_probe("primary", seconds=0)


if __name__ == "__main__":
    unittest.main()
