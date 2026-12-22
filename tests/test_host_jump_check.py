"""Check the control-flow receipt without loading private scripts."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_jump_check as jumps


class JumpChecks(TestCase):
    def setUp(self):
        self.sample = json.loads(jumps.RECEIPT.read_bytes())

    def test_original_packages_and_both_guard_outcomes(self):
        jumps.check(self.sample)
        reference = json.loads(jumps.fields.RECEIPT.read_bytes())["evidence"]["source"]
        for name, data in self.sample["inventory"].items():
            self.assertEqual(data["script"], reference[name]["script"])
            expected = {"rehoboam180k": 134, "official": 12}.get(name, 0)
            self.assertEqual(sum(data["positions"].values()), expected)
        with self.assertRaises(ValueError):
            jumps.check(self.sample, historical=True)

    def test_prevent_false_success_and_mixed_evidence(self):
        for flag in ("training_eligible", "isolated"):
            with self.assertRaises(ValueError):
                jumps.check(dict(self.sample, **{flag: not self.sample[flag]}))
        broken = deepcopy(self.sample)
        broken["indirect"][1]["after"] = 3
        with self.assertRaisesRegex(ValueError, "indirect"):
            jumps.check(broken)
        broken = deepcopy(self.sample)
        broken["official"]["disabled"].pop()
        with self.assertRaisesRegex(ValueError, "fallback"):
            jumps.check(broken)
        broken = deepcopy(self.sample)
        broken["official"]["scans"][0]["steps"] += 1
        with self.assertRaisesRegex(ValueError, "fallback"):
            jumps.check(broken)
