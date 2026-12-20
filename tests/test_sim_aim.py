"""Core-facing diagnostics stay tiny. Historical panel verification needs no installed game."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest

import sim
from sim import Rules
from tools.sim_aim import PLAN, ROOT, class_grid, clock_grid, kernel_digest, probe, replay
from tools.sim_landing import Layout, fleet_setup


def table(profile, name):
    path = ROOT / "experiments/aim" / (profile+"-v1") / (name+".csv")
    with path.open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


class AimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.frozen = kernel_digest(Path(sim.__file__).parent) == PLAN["kernel_sha256"]

    def test_moving_target_and_first_tick_impact_are_different_events(self):
        # Never make a newer kernel reproduce the historical ordering of aim and movement.
        recorded = table("reference", "projectiles")
        near = {(r["mode"], r["hz"], r["wait_s"]): r for r in recorded if r["band"] == "near"}
        self.assertEqual(near["instant", "4", "0"]["hit"], "1")
        self.assertEqual(near["flight", "4", "0"]["hit"], "0")
        self.assertEqual(near["flight", "4", "0.25"]["hit"], "1")
        self.assertEqual(near["flight", "8", "0"]["hit"], "1")
        if not self.frozen:
            return
        def trial(mode, hz=4, wait=0):
            return probe(self.rules, "fire_ship", hz, "near", 1.45, "across", wait, mode=mode)
        instant, flight = trial("instant"), trial("flight")
        self.assertEqual((instant["delay"], instant["hit"]), (0, 1))
        self.assertEqual((flight["delay"], flight["hit"]), (1, 0))
        self.assertAlmostEqual(flight["shift"], 1.45 * 2 / 4)
        self.assertEqual(flight["prior_inside"], 1)
        self.assertEqual(trial("flight", wait=.25)["hit"], 1)
        self.assertEqual(trial("flight", hz=8)["hit"], 1)

    def test_stationary_damage_and_flat_ablations(self):
        grid = table("reference", "classes")
        self.assertEqual(len(grid), 18)
        self.assertTrue(all(r["hit"] == "1" and float(r["hp"]) > 0 and float(r["shift"]) == 0 for r in grid))
        rows = [r for r in grid if r["weapon"] == "fire_ship" and r["target"] == "transport"]
        self.assertNotEqual(rows[0]["hp"], rows[1]["hp"])
        self.assertEqual(rows[0]["delay"], rows[1]["delay"])
        if self.frozen:
            self.assertEqual([str(r["hp"]) for r in class_grid(self.rules)], [r["hp"] for r in grid])

    def test_shot_clock_and_censoring(self):
        rows = [{k: (v if k == "mode" else int(v)) for k, v in row.items()}
                for row in table("reference", "timing")]
        self.assertEqual(len(rows), 20)
        for row in rows:
            n = row["hz"] * PLAN["clock_seconds"]
            self.assertEqual(row["launches"], 1 + (n-1)//row["reload_ticks"])
            self.assertEqual(row["impacts"] + row["missed"] + row["inflight"], row["launches"])
        self.assertTrue(all(r["inflight"] > 0 for r in rows if r["mode"] == "flight"))
        self.assertTrue(all(r["inflight"] == 0 for r in rows if r["mode"] == "instant"))
        if self.frozen:
            self.assertEqual(rows, list(clock_grid(self.rules)))

    def test_no_subtick_wait_or_unsupported_target_motion(self):
        self.assertRaises(ValueError, probe, self.rules, "galley", 4, "far", 1.45, "away", .1)
        self.assertRaises(ValueError, probe, self.rules, "galley", 4, "far", 1.45, "still", 0)
        self.assertRaises(ValueError, probe, self.rules, "galley", 4, "far", 1.45, "away", 0, target="galley")
        self.assertRaises(ValueError, probe, self.rules, "galley", 4, "far", 1.45, "away", 0, mode="unknown")

    def test_actual_firing_stream_leaves_input_pristine(self):
        delayed = [r for r in table("reference", "replay") if r["wave"] == "delayed"]
        self.assertEqual(sum(int(r["full_damage"]) for r in delayed), 468)
        if not self.frozen:
            return
        case = Layout("landing", 265101, "east", wave="delayed")
        world = fleet_setup(case, self.rules)
        checksum = world.checksum()
        rows, totals, _ = replay(world, case)
        self.assertEqual(world.checksum(), checksum)
        self.assertGreater(len(rows), 0)
        self.assertEqual(totals["hits"], len(rows))
        self.assertEqual(totals["hp"], sum(r["full_damage"] for r in rows))

    def test_original_trajectory_diagnostics(self):
        for profile, expected in (("reference", 156), ("imperial", 272)):
            base = ROOT / "experiments/aim" / (profile+"-v1")
            result = json.loads((base/"report.json").read_text(encoding="utf8"))
            self.assertEqual(result["kernel_sha256"], PLAN["kernel_sha256"])
            self.assertEqual(result["kernel"], PLAN["kernel_commit"])
            self.assertEqual(result["replay"]["groups"]["delayed"]["fired"], expected)
            for table, metadata in result["tables"].items():
                text = (base/(table+".csv")).read_text(encoding="utf8")
                self.assertEqual(metadata["sha256"], sha256(text.encode()).hexdigest())
                self.assertEqual(metadata["rows"], len(list(csv.DictReader(text.splitlines()))))
            with (base/"replay.csv").open(encoding="utf8") as handle:
                rows = [r for r in csv.DictReader(handle) if r["wave"] == "delayed"]
            self.assertEqual(len(rows), expected)
            self.assertTrue(all(r["full_damage"] == "3" for r in rows))
            if profile == "imperial":
                self.assertEqual(Counter(r["delay"] for r in rows), {"1": 128, "2": 66, "3": 76, "4": 2})
                self.assertEqual(sum(int(r["prior_inside"]) for r in rows), 128)
                self.assertTrue(all(r["outcome"] == "displaced" and float(r["shift"]) > float(r["radius"])
                                    for r in rows))
            else:
                self.assertTrue(all(r["outcome"] == "instant" for r in rows))


if __name__ == "__main__":
    unittest.main()
