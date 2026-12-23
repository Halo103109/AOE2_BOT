from copy import deepcopy
import json
from unittest import TestCase

from tools import host_reaction_check as probe


class OriginalResponseTests(TestCase):
    def setUp(self):
        self.data = json.loads(probe.RECEIPT.read_bytes())

    def test_dodge_and_forced_attempt_are_independent_of_hit(self):
        probe.check(self.data)
        for rate in ("2/", "8/"):
            for weapon in ("archer", "skirmisher", "scorpion"):
                self.assertEqual(self.data["samples"][rate+weapon]["original"]["loss"], 0)
            for branch in ("late", "original"):
                rock = self.data["samples"][rate+"mangonel"][branch]
                self.assertEqual(rock["response"], "dodge")
                self.assertGreater(rock["loss"], 0)

    def test_reject_wrong_rule_rejected_move_and_missing_control(self):
        for field, value in (("fired", [11]), ("settings", [0, 0]), ("orders", []),
                             ("reasons", ["blocked"]), ("tags", []), ("loss", 4)):
            bad = deepcopy(self.data)
            bad["samples"]["8/archer"]["original"][field] = value
            with self.assertRaises(ValueError):
                probe.check(bad)
        for key in ("calibrated", "training_eligible"):
            with self.assertRaises(ValueError):
                probe.check(self.data | {key: True})
        del self.data["samples"]["2/mangonel"]
        with self.assertRaises(ValueError):
            probe.check(self.data)
