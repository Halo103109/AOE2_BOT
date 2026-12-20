"""Tiny deterministic controls plus integrity checks for the offline LAND panel."""
from collections import defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from tools.sim_land import PLAN, PROTOCOL, Trial, branch, contrast, save, setup, trials
from tools.sim_land_control import Siege, micro


class LandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.seed = PLAN["pilot"][0]

    def test_crossed_axes_seed_disjoint_and_mirror(self):
        self.assertFalse(set(PLAN["pilot"]) & set(PLAN["panel"]))
        for kind, n in (("micro", 72), ("siege", 48)):
            cases = list(trials(kind, "panel"))
            self.assertEqual(len(set(cases)), n)
            t = cases[0]
            w, mirror = setup(t, self.rules), setup(replace(t, heading="west"), self.rules)
            self.assertEqual([row[::-1] for row in w.grid.rows], list(mirror.grid.rows))
            for a, b in zip(w.units.values(), mirror.units.values(), strict=True):
                self.assertEqual(a.kind, b.kind)
                self.assertNotEqual(a.owner, b.owner)
                self.assertAlmostEqual(a.x + b.x, 40)
                self.assertAlmostEqual(a.y, b.y)

    def test_last_seen_and_allied_objects_are_not_attack_targets(self):
        t = Trial("siege", self.seed, "east", defender=True)
        view = setup(t, self.rules).observe(t.slots[0])
        ai = Siege(t.lane, "coordinated", self.rules.types, 3)
        self.assertTrue(any(o.verb == "attack" for o in ai(view)))
        blind = replace(view, visible=(), memory=view.visible)
        friendly = replace(view, allies=t.slots)
        for inactive in (blind, friendly):
            self.assertFalse(any(o.verb == "attack" for o in ai(inactive)))
        t = Trial("micro", self.seed, "east", 9, "near")
        view = setup(t, self.rules).observe(t.slots[0])
        self.assertTrue(any(o.verb == "attack" for o in micro(view, t.lane, "focus", 44)))
        blind = replace(view, visible=(), memory=view.visible)
        self.assertFalse(any(o.verb == "attack" for o in micro(blind, t.lane, "focus", 44)))

    def test_zero_threat_and_replay_independent_of_branch_order(self):
        t = Trial("micro", self.seed, "west", 3, "none", 6)
        snap = setup(t, self.rules)
        original = snap.checksum()
        retreat = branch(snap, t, "withdraw")
        assault = branch(snap, t, "assault")
        self.assertEqual(retreat, branch(snap, t, "withdraw"))
        self.assertEqual(original, snap.checksum())
        for row in (retreat, assault):
            self.assertEqual(row["pike_to_knight_hp"], 0)
            self.assertEqual(row["bow_pairs"], 0)
        self.assertEqual(retreat["returned"], 6)
        self.assertEqual(assault["returned"], 0)

    def test_stuck_detector_does_not_mistake_reload_for_blockage(self):
        t = Trial("siege", self.seed, "east", blocked=True)
        snap = setup(t, self.rules)
        stuck, rescued = [branch(snap, t, name) for name in ("barracks", "reroute")]
        self.assertEqual(stuck["first_order"], "barracks")
        self.assertIsNone(stuck["first_hit_s"])
        self.assertIsNone(stuck["first_structure_s"])
        self.assertGreater(stuck["stuck_s"], rescued["stuck_s"])
        self.assertEqual(rescued["retarget"], "site")
        self.assertGreaterEqual(rescued["retask_s"], PLAN["siege"]["stuck_s"])
        self.assertGreater(rescued["first_structure_s"], rescued["retask_s"])
        t = replace(t, blocked=False)
        free = branch(setup(t, self.rules), t, "reroute")
        self.assertIsNone(free["retask_s"])
        self.assertEqual(free["first_damage"], "barracks")
        self.assertEqual(free["stuck_s"], 0)

    def test_real_prepaid_queue_and_wood_delivery(self):
        t = Trial("siege", self.seed, "west", production=True)
        w = setup(t, self.rules)
        self.assertEqual(w.counts["queued"], 5)
        direct, market, raid = [branch(w, t, arm) for arm in ("barracks", "market", "raid")]
        self.assertGreater(direct["interrupted_cost"], market["interrupted_cost"])
        self.assertLess(direct["militia_trained"], market["militia_trained"])
        self.assertLess(raid["wood_delivered"], direct["wood_delivered"])
        idle = replace(t, production=False)
        self.assertEqual(branch(setup(idle, self.rules), idle, "barracks")["interrupted_cost"], 0)

    def test_paired_contrast_includes_nulls_and_fails_on_missing_counterfactual(self):
        t = Trial("siege", self.seed, "east")
        first = dict(vars(t), arm="a", snapshot="start", damage=None, hp=12)
        second = dict(first, arm="b", hp=10, damage=5)
        result = contrast([first, second], "a", "b", ["hp", "damage"])
        self.assertEqual(result["metrics"]["hp"]["delta"], -2)
        self.assertEqual(result["metrics"]["damage"]["n"], 0)
        self.assertIsNone(result["metrics"]["damage"]["delta"])
        for rows in ([first], [first, second, second], [first, dict(second, snapshot="another")]):
            self.assertRaises(ValueError, contrast, rows, "a", "b", ["hp"])

    def test_prevent_overwrite(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            save(folder, {"test.csv": "fixed\n"}, False)
            save(folder, {"test.csv": "fixed\n"}, True)
            self.assertRaises(ValueError, save, folder, {"test.csv": "new\n"}, False)
            self.assertEqual((folder / "test.csv").read_text(), "fixed\n")

    def test_saved_panel_has_one_fork_per_arm_and_no_missing_layout(self):
        # Historical evidence is self-contained. No current installed files required.
        for version in ("reference-v1", "castle-v1"):
            base = PROTOCOL.parent / version
            meta = json.loads((base/"report.json").read_text(encoding="utf8"))
            self.assertEqual(meta["seeds"], PLAN["panel"])
            self.assertEqual(meta["version"], PLAN["version"])
            for kind in ("micro", "siege"):
                data = (base/(kind + ".csv")).read_text(encoding="utf8")
                self.assertEqual(meta[kind]["sha256"], sha256(data.encode()).hexdigest())
                cases = defaultdict(list)
                for row in csv.DictReader(data.splitlines()):
                    key = tuple(row[k] for k in Trial.__dataclass_fields__)
                    cases[key].append(row)
                expected = {tuple(str(v) for v in vars(t).values()) for t in trials(kind, "panel")}
                self.assertEqual(set(cases), expected)
                for rows in cases.values():
                    self.assertEqual([r["arm"] for r in rows], PLAN[kind]["arms"])
                    self.assertEqual(len({r["snapshot"] for r in rows}), 1)
                    for column in PLAN[kind]["endpoints"]:
                        self.assertIn(column, rows[0])


if __name__ == "__main__":
    unittest.main()
