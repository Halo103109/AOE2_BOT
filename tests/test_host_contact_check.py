"""Check the public evidence without requiring either private ZIP or game data."""
from copy import deepcopy
import json
from unittest import TestCase

from tools import host_contact_check as probe

K0, K1 = probe.TAGS


class PairedContactTests(TestCase):
    def setUp(self):
        self.data = json.loads(probe.RECEIPT.read_bytes())

    def test_effects_and_tradeoffs(self):
        probe.check(self.data)
        cases = self.data["cases"]
        for case in ("bow_tower", "no_ram", "passing_ram", "guarded_ram"):
            a, b = (cases[case][tag] for tag in probe.TAGS)
            self.assertEqual(a["exit_tick"] - b["exit_tick"], 1)
            self.assertEqual((a["actor_hp_lost"], b["actor_hp_lost"]), (0, 0))
        supported = cases["engaged_ram"]
        self.assertEqual(supported[K1]["ram_detected"], 1)
        self.assertIsNone(supported[K1]["report"])
        self.assertEqual(supported[K0]["exit_tick"], supported[K1]["exit_tick"])
        self.assertEqual(cases["worker"][K1]["target_hp_lost"], 15)
        self.assertEqual([cases["under_fire"][k]["actor_hp_lost"] for k in probe.TAGS], [0, 8])
        self.assertEqual([cases["under_fire"][k]["target_hp_lost"] for k in probe.TAGS], [0, 15])

    def test_reject_different_scope_and_incomplete_pairs(self):
        for key, value in (("calibrated", True), ("training_eligible", True), ("isolated", False),
                           ("hz", 8), ("seed", 0), ("states", {}), ("scripts", {K1: "only"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.check(self.data | {key: value})
        for remove in (("bow_tower", K1), ("no_ram", K0), ("under_fire", None)):
            case, name = remove
            bad = deepcopy(self.data)
            if name:
                del bad["cases"][case][name]
            else:
                del bad["cases"][case]
            with self.assertRaises(ValueError):
                probe.check(bad)

    def test_reject_false_intervention_or_mismatched_report(self):
        for case, name, values in (
                ("bow_tower", K0, {"report": self.data["cases"]["bow_tower"][K1]["report"]}),
                ("no_ram", K1, {"exit_tick": 16}), ("guarded_ram", K1, {"ram_detected": 0}),
                ("passing_ram", K1, {"ram_detected": 1}), ("engaged_ram", K1, {"verb": "attack"}),
                ("worker", K0, {"target_hp_lost": 1}), ("under_fire", K1, {"accepted": 1})):
            bad = deepcopy(self.data)
            bad["cases"][case][name].update(values)
            with self.subTest(case=case, name=name), self.assertRaises(ValueError):
                probe.check(bad)
        for case, field, value in (("bow_tower", "upgrade", 4), ("worker", "target_id", -1),
                                   ("under_fire", "under", 0), ("guarded_ram", "reason", 2),
                                   ("passing_ram", "tower_distance", 900)):
            bad = deepcopy(self.data)
            bad["cases"][case][K1]["report"][field] = value
            with self.subTest(case=case, field=field), self.assertRaises(ValueError):
                probe.check(bad)
