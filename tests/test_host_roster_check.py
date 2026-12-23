"""Public roster paired diagnostics, without redistributing game files."""
import json
from unittest import TestCase

from tools import host_roster_check as roster


def sample():
    return json.loads(roster.RECEIPT.read_bytes())


class RosterChecks(TestCase):
    def test_three_pairs_have_six_frozen_seats_and_no_fit(self):
        data = sample()
        roster.check(data)
        self.assertEqual(roster.startup.digest(data),
                         "90aece69bc46707458374b3e92565b81ac8e8efec87aedfb90028a0e5b3d4264")
        self.assertEqual(len(data["cases"]), 3)
        for key, pair in data["cases"].items():
            for name, before in pair["off"]["seats"].items():
                after = pair["on"]["seats"][name]
                # These fixed observations do not imply future decisions should agree.
                self.assertEqual(before["orders"], after["orders"])
                self.assertEqual(before["calls"]-after["calls"], sum(before["unavailable_facts"].values()))
                self.assertEqual(len(after["top"]), 6)
                self.assertGreater(after["calls"], 0)

    def test_rejects_unmatched_inputs_or_clock(self):
        for field in ("layout", "input", "announced", "status", "tick"):
            data = sample()
            pair = data["cases"]["k-official"]
            pair["on"][field] = pair["off"][field] if field in ("input", "announced") else None
            with self.subTest(field=field), self.assertRaises(ValueError):
                roster.check(data)

    def test_unknown_or_untested_fact_cannot_be_marked_resolved(self):
        data = sample()
        data["cases"]["k-official"]["on"]["seats"]["net075"]["unavailable_facts"][roster.FACTS[0]] = 1
        with self.assertRaises(ValueError):
            roster.check(data)
        data = sample()
        for v in data["cases"]["core-immortal"]["off"]["seats"].values():
            v["unavailable_facts"] = dict.fromkeys(roster.FACTS, 0)
        with self.assertRaises(ValueError):
            roster.check(data)

    def test_rejects_extra_slot_and_claimed_training_data(self):
        for field in ("training_eligible", "calibrated", "player"):
            data = sample()
            if field == "player":
                data["cases"]["rehoboam-official"]["on"]["seats"]["observer"] = {}
            else:
                data[field] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                roster.check(data)
