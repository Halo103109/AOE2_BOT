"""Offline unit tests and counterexamples for training.apprentice.order_stats."""
from copy import deepcopy
import json
from random import Random
import re
from unittest import TestCase

from training.apprentice.order_stats import summarize


class TestOrderStats(TestCase):
    def test_single_step_json_list_and_purity(self):
        out = summarize([(0, "keep", False)])
        self.assertEqual(out, dict(
            decision_steps=1, issued_orders=0, withdraw_orders=0, attack_orders=0,
            withdraw_to_attack_segments=0, attack_withdraw_switches=0,
            trailing_unissued_steps=1, has_attack_order=0, has_withdraw_to_attack=0,
        ))
        self.assertTrue(all(type(v) is int for v in out.values()))
        raw = json.loads('[[0, "withdraw", true], [10, "attack_economy", true], [25, "keep", false]]')
        before = deepcopy(raw)
        got = summarize(raw)
        self.assertEqual(raw, before)
        self.assertEqual(got, summarize([(0, "withdraw", True), (10, "attack_economy", True), (25, "keep", False)]))
        self.assertEqual((got["issued_orders"], got["withdraw_to_attack_segments"], got["trailing_unissued_steps"],
                          got["has_attack_order"], got["has_withdraw_to_attack"]), (2, 1, 1, 1, 1))

    def test_reengage_segments_and_merged_attack_kinds(self):
        seq = [(0, "withdraw", True), (5, "withdraw", True), (10, "attack_threat", True),
               (15, "attack_eco_building", True), (20, "withdraw", True), (25, "guard", True),
               (30, "flank", True), (35, "keep", False), (40, "attack_cavalry", True), (45, "withdraw", True)]
        self.assertEqual(summarize(seq), dict(
            decision_steps=10, issued_orders=9, withdraw_orders=4, attack_orders=3,
            withdraw_to_attack_segments=2, attack_withdraw_switches=0,
            trailing_unissued_steps=0, has_attack_order=1, has_withdraw_to_attack=1,
        ))

    def test_switches_and_keep_guard_flank_policy(self):
        for seq, want in (
            ([(0, "attack_threat", True), (100, "withdraw", True), (500, "attack_economy", True)], (1, 1)),
            ([(0, "withdraw", True), (1, "attack_a", True), (2, "withdraw", True)], (1, 1)),
            ([(0, "attack_a", True), (1, "withdraw", True), (2, "attack_b", True), (3, "withdraw", True)], (2, 1)),
            ([(0, "withdraw", True), (1, "attack_a", True), (2, "withdraw", True), (3, "attack_b", True)], (2, 2)),
        ):
            r = summarize(seq)
            self.assertEqual((r["attack_withdraw_switches"], r["withdraw_to_attack_segments"]), want)
        for seq in (
            [(0, "attack_a", True), (1, "keep", False), (2, "withdraw", True), (3, "keep", False), (4, "attack_b", True)],
            [(0, "attack_a", True), (1, "withdraw", True), (2, "guard", True), (3, "attack_b", True)],
            [(0, "attack_a", True), (1, "guard", True), (2, "attack_b", True)],
            [(0, "withdraw", True), (1, "guard", True), (2, "withdraw", True)],
            [(0, "attack_a", True), (1, "flank", True), (2, "attack_b", True)],
            [(0, "attack_a", True), (1, "withdraw", False), (2, "attack_b", True)],
            [(0, "withdraw", True), (1, "attack_a", False), (2, "withdraw", True)],
        ):
            self.assertEqual(summarize(seq)["attack_withdraw_switches"], 0, seq)
        no_w = summarize([(0, "withdraw", False), (1, "attack_a", True)])
        no_a = summarize([(0, "withdraw", True), (1, "attack_a", False), (2, "guard", False), (3, "flank", False)])
        self.assertEqual((no_w["withdraw_orders"], no_w["withdraw_to_attack_segments"], no_w["has_attack_order"]), (0, 0, 1))
        self.assertEqual((no_a["attack_orders"], no_a["has_attack_order"], no_a["trailing_unissued_steps"]), (0, 0, 3))

    def test_invalid_inputs_rejected(self):
        bad_inputs = [
            None, [], ((0, "keep", False),), "abc", {}, ((0, "keep", False) for _ in range(1)),
            [None], ["abc"], [{0, "keep", False}], [(0, "keep")], [(0, "keep", False, 1)],
            [{"tick": 0, "name": "keep", "issued": False}], [(-1, "keep", False)], [(False, "keep", False)],
            [(True, "keep", False)], [(0.0, "keep", False)], [("0", "keep", False)],
            [(2, "keep", False), (2, "withdraw", True)], [(3, "keep", False), (1, "withdraw", True)],
            [(0, "", False)], [(0, "move", True)], [(0, "attack", True)], [(0, "attack_", True)],
            [(0, "attack_ ", True)], [(0, "attack__", True)], [(0, "attack_a b", True)], [(0, "attack_a\n", True)],
            [(0, "KEEP", False)], [(0, None, False)], [(0, "withdraw", 1)], [(0, "withdraw", 0)],
            [(0, "withdraw", None)], [(0, "keep", True)], [(0, "attack_a", True), (1, "keep", True)],
        ]
        for bad in bad_inputs:
            with self.assertRaises(ValueError, msg=repr(bad)):
                summarize(bad)

    def test_multiseed_oracle_and_reversal_symmetry(self):
        names = ("keep", "guard", "withdraw", "flank", "attack_threat", "attack_economy", "attack_building")
        for seed in range(25):
            rng, seq = Random(seed), []
            tick = rng.randint(0, 5)
            for _ in range(rng.randint(1, 30)):
                name = rng.choice(names)
                seq.append((tick, name, False if name == "keep" else rng.choice((False, True))))
                tick += rng.randint(1, 7)
            out = summarize(seq)
            tags = ["W" if (i and n == "withdraw") else ("A" if (i and n.startswith("attack_")) else None) for _, n, i in seq]
            exp_sw = sum(tags[k:k + 3] in (["A", "W", "A"], ["W", "A", "W"]) for k in range(len(tags) - 2))
            self.assertEqual(out["attack_withdraw_switches"], exp_sw)
            self.assertEqual(out["withdraw_to_attack_segments"], len(re.findall(r"W+A+", "".join(t for t in tags if t))))
            self.assertEqual(summarize([(k, n, i) for k, (_, n, i) in enumerate(reversed(seq))])["attack_withdraw_switches"], exp_sw)
            self.assertEqual(out["trailing_unissued_steps"], len(seq) - 1 - max((k for k, (_, _, i) in enumerate(seq) if i), default=-1))
            self.assertTrue(all(type(v) is int for v in out.values()) and out["has_withdraw_to_attack"] <= out["has_attack_order"])
