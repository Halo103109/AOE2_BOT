from copy import deepcopy
import json
from unittest import TestCase

from tools import host_group_check as probe


class PriorityTests(TestCase):
    def setUp(self):
        self.data = json.loads(probe.RECEIPT.read_bytes())

    def test_first_hit_and_attribution(self):
        probe.check(self.data)
        for name, branches in self.data["samples"].items():
            self.assertEqual(branches["off"]["targets"], ["house"])
            self.assertEqual(branches["on"]["targets"], ["palisade" if name == "official" else "lumber_camp"])
            self.assertEqual(branches["on"]["loss"], [0, 1])
        base = self.data["samples"]["rehoboam180k"]["base"]
        self.assertEqual((base["orders"], base["loss"]), ([], [1, 0]))

    def test_reject_unpaired_or_misattributed_hits(self):
        for mode, key, value in (("base", "orders", ["attack"]), ("base", "role", "group"),
                                 ("off", "state", "different"), ("on", "fired", []),
                                 ("on", "sn", 1), ("on", "reasons", ["refused"]),
                                 ("on", "loss", [1, 0]), ("on", "targets", ["house"]),
                                 ("on", "tags", [])):
            data = deepcopy(self.data)
            data["samples"]["rehoboam180k"][mode][key] = value
            with self.subTest(mode=mode, key=key), self.assertRaises(ValueError):
                probe.check(data)

    def test_original_strict_failures_are_separate(self):
        for field, value in (("ok", True), ("accepted", {"attack": 1}), ("digest", "different")):
            data = deepcopy(self.data)
            data["strict"]["samples"]["official"][field] = value
            with self.assertRaises(ValueError):
                probe.check(data)
        for key in ("calibrated", "training_eligible"):
            with self.assertRaises(ValueError):
                probe.check(self.data | {key: True})
            with self.assertRaises(ValueError):
                probe.check(self.data | {"strict": self.data["strict"] | {key: True}})
        del self.data["samples"]["official"]["off"]
        with self.assertRaises(ValueError):
            probe.check(self.data)
