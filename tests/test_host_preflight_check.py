"""Structural coverage is independent of dynamic instruction counts and gameplay."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_preflight_check as check


class PreflightTests(TestCase):
    def setUp(self):
        self.ref = json.loads(check.RECEIPT.read_bytes())
        self.rows = self.ref["samples"]

    def test_zero_ticks_and_seat_specific_coverage(self):
        check.verify(self.ref, self.rows)
        self.assertTrue(self.ref["static_only"])
        self.assertFalse(self.ref["training_eligible"])
        seen, roles = set(), 0
        for scenario in self.rows.values():
            for seat in scenario["seats"].values():
                name = seat["sample"]
                seen.add(name)
                roles += 1
                self.assertGreater(seat["references"], seat["rules"])
                self.assertGreater(seat["signatures"], 100)
                self.assertEqual(len(seat["script"]), 64)
                self.assertEqual(len(seat["counts_sha256"]), 64)
                self.assertEqual(seat["denied_resource_actions"], 4 if name == "rehoboam180k" else 0)
                for gap in seat["gaps"]:
                    self.assertEqual(set(gap), {"reason", "side", "operation", "first_rule", "count"})
                    self.assertTrue(0 <= gap["first_rule"] < seat["rules"])
                    self.assertGreater(gap["count"], 0)
                if name == "official":
                    self.assertEqual({g["operation"] for g in seat["gaps"]},
                                     {"build-wall", "can-build-wall", "build-gate",
                                      "can-build-gate", "xs-script-call"})
                    self.assertTrue(any(g["reason"] == "unresolved XS" for g in seat["gaps"]))
                else:
                    self.assertFalse(seat["gaps"])
        self.assertEqual(seen, set(check.multi.startup.OPENINGS))
        self.assertEqual(roles, 15)
        self.assertNotEqual(self.rows["four"]["seats"]["4"]["rules"],
                            self.rows["k-official"]["seats"]["2"]["rules"])
        self.assertEqual(set(self.rows["manual"]["seats"]), {"3"})

    def test_only_the_four_wall_signatures_leave_the_gap_set(self):
        current = deepcopy(self.rows)
        for layout in current.values():
            for seat in layout["seats"].values():
                seat["gaps"] = [g for g in seat["gaps"] if g["reason"] == "unresolved XS"]
        check.verify(self.ref, current, after_walls=True)
        with self.assertRaises(ValueError):
            check.verify(self.ref, self.rows, after_walls=True)
        current["k-official"]["seats"]["2"]["gaps"].clear()
        with self.assertRaises(ValueError):
            check.verify(self.ref, current, after_walls=True)

    def test_changed_package_and_false_claims_fail_verification(self):
        key = "four"
        check.verify(self.ref, {key: self.rows[key]})
        tampered = deepcopy(self.rows[key])
        tampered["seats"]["3"]["rules"] += 1
        with self.assertRaises(ValueError):
            check.verify(self.ref, {key: tampered})
        with self.assertRaises(ValueError):
            check.verify(dict(self.ref, training_eligible=True), self.rows)
        with self.assertRaises(ValueError):
            check.verify(self.ref, {})
        self.rows[key]["scanned_ticks"] = 1
        with self.assertRaises(ValueError):
            check.verify(check.packet(self.rows), self.rows)
