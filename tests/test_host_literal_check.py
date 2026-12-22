"""The alias counterexample is a one-step control check, never a training result."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_literal_check as probe


class LiteralChecks(TestCase):
    def setUp(self):
        self.sample = json.loads(probe.RECEIPT.read_bytes())

    def test_jump_unit_and_class_have_distinct_meanings(self):
        probe.check(self.sample)
        with self.assertRaises(ValueError):
            probe.check(self.sample, historical=True)
        sample = deepcopy(self.sample)
        sample["jump"].update(destination=83, villager_class=83)
        probe.check(sample, historical=True)
        with self.assertRaises(ValueError):
            probe.check(sample)

    def test_prevent_weak_probes(self):
        for key, value in (("villager_class", 83), ("villager", 904), ("destination", 83),
                           ("script", "x"*64), ("steps", 2), ("approximations", ["fallback"])):
            sample = deepcopy(self.sample)
            sample["jump"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "resolution"):
                probe.check(sample)
        for key in ("training_eligible", "isolated"):
            with self.assertRaises(ValueError):
                probe.check(dict(self.sample, **{key: not self.sample[key]}))

    def test_do_not_mix_packages(self):
        row = self.sample["inventory"]["mirror010f"]
        row["script"] = self.sample["jump"]["script"]
        with self.assertRaisesRegex(ValueError, "package"):
            probe.check(self.sample)
