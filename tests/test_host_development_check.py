"""Historical interruptions remain failures outside the explicit comparison."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
from unittest import TestCase

from tools import host_development_check as check


class DevelopmentTests(TestCase):
    def setUp(self):
        self.ref = json.loads(check.RECEIPT.read_bytes())
        self.rows = self.ref["samples"]

    def test_frozen_evidence_includes_two_interruptions(self):
        check.verify(self.ref, self.rows, historical=True)
        self.assertEqual({k for k, v in self.rows.items() if v["failure"]}, set(check.STOPS))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            check.verify(self.ref, self.rows)
        check.verify(self.ref, {"k-official": self.rows["k-official"]})
        scripts = {}
        for key, row in self.rows.items():
            self.assertFalse(row["training_eligible"])
            self.assertEqual(row["status"], "running")
            self.assertEqual(row["tick"], check.STOPS[key][0] if key in check.STOPS else 3600)
            for k, seat in row["seats"].items():
                sample = seat["sample"]
                self.assertEqual(sample, check.CASES[key].scripts[int(k)-1])
                h = seat["host"]
                self.assertEqual(scripts.setdefault(sample, h["script"]), h["script"])
                self.assertGreater(h["completed"]["trained/villager"], 0)
                self.assertGreater(h["completed"]["constructed/smith"], 0)
                self.assertTrue(h["approximation_tags"])
                self.assertEqual(seat["operations"].keys(), set(check.TRACK))
                self.assertLess(seat["events"]["research/feudal"], seat["events"]["reached_age/2"])
            self.assertLessEqual(max(t for seat in row["seats"].values()
                                     for t in seat["events"].values()), row["tick"])
        self.assertEqual(set(scripts), set(check.multi.startup.OPENINGS))
        official = self.rows["k-official"]["seats"]["2"]
        self.assertGreater(official["operations"]["up-projectile-target"], 0)
        self.assertGreater(official["host"]["accepted"]["builder/finish"], 0)
        self.assertTrue(any(k.startswith("incoming/") for k in official["events"]))

    def test_unexpected_stops_and_changed_digests_are_rejected(self):
        with self.assertRaises(ValueError):
            check.verify(dict(self.ref, samples_sha256="bad"), self.rows, historical=True)
        for key, field, value in (("core-immortal", "failure", "wrong reason"),
                                  ("core-immortal", "finished_window", True),
                                  ("rehoboam-official", "tick", 0),
                                  ("k-official", "training_eligible", True),
                                  ("k-official", "failure", "unexpected")):
            rows = deepcopy(self.rows)
            rows[key][field] = value
            with self.assertRaises(ValueError):
                check.verify(check.packet(rows), rows, historical=True)

    def test_queue_and_labor_measurements_are_distinct(self):
        def worker(inside=0, cargo=0):
            return NS(kind="villager", finished=True, inside=inside, cargo=cargo, order=NS(verb="idle"))
        tc = NS(kind="town_center", queue=("villager", "feudal"))
        v = NS(age=1, hz=2, stock=(500, 0, 0, 0), own=[tc, worker(), worker(9), worker(0, 1)])
        row = {}
        check.measure(v, v, 2, row)
        tc.queue = ("feudal",)
        check.measure(v, v, 3, row)
        facts = row["timing"]
        self.assertEqual((facts["first_500_food"], facts["feudal_ahead"], facts["feudal_front"]),
                         (1, 1, 3))
        self.assertEqual((facts["idle_outside"], facts["sheltered"], facts["return_idle"],
                          facts["total_workers"], facts["readings"]), (1, 1, 1, 3, 1))
