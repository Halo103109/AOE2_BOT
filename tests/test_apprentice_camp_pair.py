"""Synthetic offline tests for paired E03/E04 camp choice uncertainty."""
from __future__ import annotations

import copy
import json
import random
import unittest

from training.apprentice import camp_pair as P, camp_score as S


def _item(resource, i, group, imm, dly, label, tie_broken, dominates, tie=10):
    topic = S.TOPIC[resource]
    x = {"workers": i, "stone": int(resource == "stone")} if topic == "E04" else {"workers": i}
    net = {"none": [0, 0, 0, 0], "immediate": imm, "delayed": dly}
    orig = dict(resource=resource, i=i, mirror=False, topic=topic, trainable=True, failure=None,
                features=x, label=label, tie_margin=tie, tie_broken=tie_broken, dominates_all=dominates,
                arms={a: {"net_vs_none": list(n), "score": sum(n)} for a, n in net.items()})
    row = dict(topic=topic, group=group, x=dict(x), legal=list(S.ARMS), label=label)
    return dict(row=row, evidence={"original": orig, "failure": None})


def _wood(i, group, imm, dly, label, tie_broken, dominates):
    return _item("wood", i, group, [0, imm, 0, 0], [0, dly, 0, 0], label, tie_broken, dominates)


def _e03_unequal():
    # g1 has 3 items, g2 has 1 item -> each group carries weight 1/2.
    return [
        _wood(1, "g1", 50, 30, "immediate", False, True),
        _wood(2, "g1", -20, -10, "none", False, True),
        _wood(3, "g1", 25, 18, "delayed", True, False),
        _wood(4, "g2", 100, 60, "immediate", False, True),
    ]


def _e04_ore_shift():
    # Gold/stone net values reverse sign between ore weight 0.5 and weights 1, 2.
    return [
        _item("gold", 7, "ga", [0, -100, 140, 0], [0, -100, 120, 0], "immediate", False, False),
        _item("stone", 8, "gb", [0, -100, 0, 160], [0, -100, 0, 100], "immediate", False, False),
        _item("gold", 9, "gc", [0, -100, 150, 0], [0, -100, 110, 0], "immediate", False, False),
    ]


class CampPairTests(unittest.TestCase):
    def test_equal_baseline_zero_delta_and_pure(self):
        items = _e03_unequal()
        before = copy.deepcopy(items)
        choices = ["immediate", "none", "delayed", "immediate"]
        random.seed(123)
        state = random.getstate()
        out = P.compare(items, choices, choices, seed=5, draws=400)
        self.assertEqual(items, before)
        self.assertEqual(random.getstate(), state)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["schema"], out["topic"], out["groups"], out["samples"]),
                         (P.SCHEMA, "E03", 2, 4))
        stats = list(out["mean_net"].values()) + [out["build_rate"]]
        for w in out["by_ore_weight"].values():
            stats.extend(w.values())
        for st in stats:
            self.assertEqual(st["candidate"], st["baseline"])
            self.assertEqual((st["delta"], st["lo"], st["hi"]), (0.0, 0.0, 0.0))
            self.assertEqual((st["positive"], st["negative"], st["tied"]), (0, 0, 2))

    def test_unequal_group_sizes_order_and_swap(self):
        items = _e03_unequal()
        cand = ["immediate", "immediate", "none", "delayed"]  # g1 mean +10, g2 +60 -> 35
        base = ["none", "none", "none", "immediate"]          # g1 mean 0, g2 +100 -> 50
        out = P.compare(items, cand, base, seed=11, draws=500)
        wood = out["mean_net"]["wood"]
        self.assertAlmostEqual(wood["candidate"], 35.0, places=9)
        self.assertAlmostEqual(wood["baseline"], 50.0, places=9)
        self.assertAlmostEqual(wood["delta"], -15.0, places=9)  # pooled would be -2.5
        self.assertEqual((wood["positive"], wood["negative"], wood["tied"]), (1, 1, 0))
        self.assertTrue(-40.0 <= wood["lo"] <= wood["delta"] <= wood["hi"] <= 10.0)
        self.assertEqual(out["equal_value"], out["by_ore_weight"]["1"])
        self.assertEqual(out["by_ore_weight"]["0.5"], out["equal_value"])
        self.assertEqual(out["by_ore_weight"]["2"], out["equal_value"])
        self.assertEqual(out["equal_value"]["gain_vs_none"], wood)
        self.assertAlmostEqual(out["equal_value"]["strict_loss_rate"]["delta"], 1 / 6, places=9)
        self.assertAlmostEqual(out["build_rate"]["delta"], 1 / 3, places=9)  # (2/3+1)/2 - (0+1)/2
        # Row permutation invariance and side-swap mirror.
        perm = [3, 1, 0, 2]
        self.assertEqual(out, P.compare([items[i] for i in perm], [cand[i] for i in perm],
                                        [base[i] for i in perm], seed=11, draws=500))
        rev = P.compare(items, base, cand, seed=11, draws=500)
        self.assertAlmostEqual(rev["mean_net"]["wood"]["delta"], -wood["delta"], places=9)
        self.assertAlmostEqual(rev["mean_net"]["wood"]["lo"], -wood["hi"], places=9)
        self.assertAlmostEqual(rev["mean_net"]["wood"]["hi"], -wood["lo"], places=9)

    def test_optimal_beats_tolerated_label(self):
        # Tie margin 10 makes delayed (18 vs 25) and none (0 vs 8) the labels, not optimal.
        items = [
            _wood(1, "g1", 25, 18, "delayed", True, False),
            _wood(2, "g2", 8, 5, "none", True, False),
        ]
        labels = [it["row"]["label"] for it in items]
        optimal = ["immediate", "immediate"]
        out = P.compare(items, optimal, labels, seed=7, draws=400)
        self.assertEqual(out["label_agreement"], {"candidate": 0.0, "baseline": 1.0})
        self.assertEqual(out["label_not_best_rate"]["1"], 1.0)
        gain = out["equal_value"]["gain_vs_none"]
        self.assertAlmostEqual(gain["delta"], 7.5, places=9)  # (7 + 8) / 2
        self.assertGreater(gain["lo"], 0.0)
        self.assertEqual((gain["positive"], gain["negative"], gain["tied"]), (2, 0, 0))

    def test_ore_valuation_reverses_conclusion(self):
        items = _e04_ore_shift()
        cand = ["immediate"] * 3
        base = ["none"] * 3
        out = P.compare(items, cand, base, seed=13, draws=600)
        self.assertEqual(out["mean_net"]["wood"]["delta"], -100.0)
        self.assertAlmostEqual(out["mean_net"]["gold"]["delta"], 290 / 3, places=9)
        self.assertAlmostEqual(out["mean_net"]["stone"]["delta"], 160 / 3, places=9)
        self.assertEqual(out["build_rate"]["delta"], 1.0)
        w = out["by_ore_weight"]
        # At 0.5: values -30, -20, -25 -> all negative; at 1: +40, +60, +50; at 2: +180, +220, +200.
        self.assertLess(w["0.5"]["gain_vs_none"]["hi"], 0.0)
        self.assertEqual(w["0.5"]["strict_loss_rate"]["delta"], 1.0)
        self.assertEqual(w["0.5"]["strict_loss_rate"]["lo"], 1.0)
        self.assertGreater(w["1"]["gain_vs_none"]["lo"], 0.0)
        self.assertEqual(w["1"]["strict_loss_rate"]["delta"], 0.0)
        self.assertGreater(w["2"]["gain_vs_none"]["lo"], w["1"]["gain_vs_none"]["hi"])

    def test_invalid_choices_and_inputs_rejected(self):
        items = _e03_unequal()
        good = ["none"] * 4
        for bad in (["build"] + good[1:], [0] + good[1:], [True] + good[1:], good[:3], tuple(good)):
            with self.assertRaises(ValueError):
                P.compare(items, bad, good)
            with self.assertRaises(ValueError):
                P.compare(items, good, bad)
        # Single group cannot bootstrap; bad item and bad bootstrap params raise.
        with self.assertRaises(ValueError):
            P.compare(items[:3], ["none"] * 3, ["immediate"] * 3)
        broken = copy.deepcopy(items)
        broken[0]["row"] = None
        with self.assertRaises(ValueError):
            P.compare(broken, good, good)
        for kw in ({"seed": True}, {"seed": 1.5}, {"draws": 0}, {"draws": False}):
            with self.assertRaises(ValueError):
                P.compare(items, good, good, **kw)


if __name__ == "__main__":
    unittest.main()
