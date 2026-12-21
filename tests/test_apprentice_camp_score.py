"""Offline tests for the E03/E04 camp choice scorer; hand-computed values, one real pilot sample."""
from __future__ import annotations

import copy
import json
import unittest

from training.apprentice import camp_score as S

WOOD = {"wood": 1}


def item(resource, i, group, imm, dly, label, tie_broken, dominates, tie=10):
    """Evidence written out by hand; label fields are given, not recomputed."""
    topic = S.TOPIC[resource]
    x = {"workers": i, "stone": int(resource == "stone")} if topic == "E04" else {"workers": i}
    net = {"none": [0, 0, 0, 0], "immediate": imm, "delayed": dly}
    original = dict(resource=resource, i=i, mirror=False, topic=topic, trainable=True, failure=None,
                    features=x, label=label, tie_margin=tie, tie_broken=tie_broken, dominates_all=dominates,
                    arms={a: {"net_vs_none": list(n), "score": sum(n)} for a, n in net.items()})
    row = dict(topic=topic, group=group, x=dict(x), legal=["none", "immediate", "delayed"], label=label)
    return dict(row=row, evidence={"original": original, "failure": None})


def wood(i, group, imm, dly, label, tie_broken, dominates):
    return item("wood", i, group, [0, imm, 0, 0], [0, dly, 0, 0], label, tie_broken, dominates)


def e03():
    # g1 holds three cases, g2 one; scores (none, immediate, delayed), tie 10.
    return [wood(1, "g1", 50, 30, "immediate", False, True),   # best immediate 50
            wood(2, "g1", -20, -10, "none", False, True),      # best none 0
            wood(3, "g1", 25, 18, "delayed", True, False),     # 18 >= 25 - 10: tolerated, not best
            wood(4, "g2", 100, 60, "immediate", False, True)]  # best immediate 100


def e04():
    return [item("gold", 7, "ga", [0, -100, 140, 0], [0, -100, 120, 0], "immediate", False, False),
            item("stone", 8, "gb", [0, -100, 0, 160], [0, -100, 0, 100], "immediate", False, False)]


class HandComputedTests(unittest.TestCase):
    def test_group_weighting_differs_from_pooled_mean(self):
        items = e03()
        before = copy.deepcopy(items)
        out = S.summarize(items, ["immediate", "immediate", "none", "delayed"])
        self.assertEqual(items, before)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["topic"], out["groups"], out["samples"]), ("E03", 2, 4))
        self.assertEqual(out["action_counts"], {"none": 1, "immediate": 2, "delayed": 1})
        self.assertEqual(out["action_share"], {"none": round(1 / 6, 6), "immediate": round(1 / 3, 6), "delayed": 0.5})
        self.assertEqual(out["label_counts"], {"none": 1, "immediate": 2, "delayed": 1})
        self.assertEqual(out["confusion"]["immediate"], {"delayed": 1, "immediate": 1})
        self.assertEqual(out["label_agreement"], round(1 / 6, 6))  # g1 1/3, g2 0
        self.assertEqual(out["mean_net"], {"food": 0.0, "wood": 35.0, "gold": 0.0, "stone": 0.0})
        eq = out["equal_value"]
        # Per-sample losses 0, 20, 25 | 40 -> (15 + 40) / 2; pooled would be 21.25.
        self.assertEqual(eq["opportunity_loss"], 27.5)
        self.assertEqual(eq["gain_vs_none"], 35.0)                    # (10 + 60) / 2
        self.assertEqual(eq["gain_vs_immediate"], round(-145 / 6, 6))  # (-25/3 - 40) / 2
        self.assertEqual(eq["strict_loss_rate"], round(1 / 6, 6))
        self.assertEqual(eq["suboptimal_rate"], round(5 / 6, 6))      # (2/3 + 1) / 2
        # Ore weight cannot matter for a lumber camp.
        self.assertEqual(out["by_ore_weight"]["0.5"], eq)
        self.assertEqual(out["by_ore_weight"]["2"], eq)

    def test_tolerated_label_is_not_always_optimal(self):
        out = S.summarize(e03(), ["immediate", "none", "immediate", "immediate"])
        eq = out["equal_value"]
        self.assertEqual(out["label_agreement"], round(2 / 3 / 2 + 0.5, 6))
        self.assertEqual(eq["opportunity_loss"], 0.0)  # beats the tolerated label on case 3
        self.assertEqual(eq["label_opportunity_loss"], round(7 / 6, 6))  # 7 / 3 in g1, 0 in g2
        self.assertEqual(eq["label_not_best_rate"], round(1 / 6, 6))
        self.assertEqual(out["label_tolerance"]["tie_margins"], [10])
        self.assertIn("not guaranteed optimal", out["label_tolerance"]["note"])

    def test_ore_weight_sensitivity(self):
        out = S.summarize(e04(), ["immediate", "none"])
        w = out["by_ore_weight"]
        self.assertEqual(out["equal_value"], w["1"])
        self.assertEqual(out["mean_net"], {"food": 0.0, "wood": -50.0, "gold": 70.0, "stone": 0.0})
        # gold immediate: -30 / 40 / 180; stone arms imm -20 / 60 / 220, chosen none = 0.
        self.assertEqual([w[k]["opportunity_loss"] for k in ("0.5", "1", "2")], [15.0, 30.0, 110.0])
        self.assertEqual([w[k]["gain_vs_none"] for k in ("0.5", "1", "2")], [-15.0, 20.0, 90.0])
        self.assertEqual([w[k]["gain_vs_immediate"] for k in ("0.5", "1", "2")], [10.0, -30.0, -110.0])
        self.assertEqual([w[k]["strict_loss_rate"] for k in ("0.5", "1", "2")], [0.5, 0.0, 0.0])
        self.assertEqual([w[k]["label_opportunity_loss"] for k in ("0.5", "1", "2")], [25.0, 0.0, 0.0])
        self.assertEqual([w[k]["label_not_best_rate"] for k in ("0.5", "1", "2")], [1.0, 0.0, 0.0])


def _set(path, value):
    def apply(items):
        obj = items[0]
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
    return apply


ARM = ("evidence", "original", "arms", "immediate")


class RejectionTests(unittest.TestCase):
    def test_bad_inputs_raise(self):
        good = ["none"] * 4
        for name, choices, mutate in [
            ("empty", [], lambda items: items.clear()),
            ("length", ["none"] * 3, None),
            ("illegal choice", ["build"] + good[1:], None),
            ("non-str choice", [0] + good[1:], None),
            ("tuple choices", tuple(good), None),
            ("row none", good, _set(("row",), None)),
            ("legal", good, _set(("row", "legal"), ["none", "immediate"])),
            ("topic", good, _set(("row", "topic"), "E05")),
            ("mixed topic", good + ["none"], lambda items: items.append(e04()[0])),
            ("features", good, _set(("row", "x", "workers"), 99)),
            ("row label", good, _set(("row", "label"), "delayed")),
            ("evidence label", good, _set(("evidence", "original", "label"), "delayed")),
            ("tie_broken", good, _set(("evidence", "original", "tie_broken"), True)),
            ("dominates", good, _set(("evidence", "original", "dominates_all"), False)),
            ("failure", good, _set(("evidence", "failure"), "mirror disagreement")),
            ("untrainable", good, _set(("evidence", "original", "trainable"), False)),
            ("mirrored", good, _set(("evidence", "mirrored"), {"label": "none", "features": {"workers": 1}})),
            ("score sum", good, _set(ARM + ("score",), 49)),
            ("nan", good, _set(ARM + ("net_vs_none",), [0, float("nan"), 0, 0])),
            ("inf score", good, _set(ARM + ("score",), float("inf"))),
            ("float", good, _set(ARM + ("net_vs_none",), [0, 50.0, 0, 0])),
            ("bool", good, _set(ARM + ("net_vs_none",), [False, 50, 0, 0])),
            ("short", good, _set(ARM + ("net_vs_none",), [0, 50, 0])),
            ("off resource", good, lambda items: items[0]["evidence"]["original"]["arms"]["immediate"].update(
                net_vs_none=[5, 45, 0, 0], score=50)),
            ("baseline", good, lambda items: items[0]["evidence"]["original"]["arms"]["none"].update(
                net_vs_none=[0, 1, 0, 0], score=1)),
            ("missing arm", good, lambda items: items[0]["evidence"]["original"]["arms"].pop("delayed")),
            ("tie", good, _set(("evidence", "original", "tie_margin"), -1)),
            ("duplicate", good + ["none"], lambda items: items.append(copy.deepcopy(items[0]))),
        ]:
            with self.subTest(name):
                items = e03()
                if mutate:
                    mutate(items)
                with self.assertRaises(ValueError):
                    S.summarize(items, choices)

    def test_one_case_spans_resources_but_not_groups(self):
        items = e04()
        items[1]["evidence"]["original"]["i"] = 7
        with self.assertRaises(ValueError):  # gold #7 in ga, stone #7 in gb
            S.summarize(items, ["none", "none"])
        items[1]["row"]["group"] = "ga"
        self.assertEqual(S.summarize(items, ["none", "none"])["groups"], 1)

    def test_gold_cannot_carry_stone(self):
        items = e04()[:1]
        items[0]["evidence"]["original"]["arms"]["immediate"].update(net_vs_none=[0, -100, 100, 40], score=40)
        with self.assertRaises(ValueError):
            S.summarize(items, ["none"])


class RealSampleTest(unittest.TestCase):
    def test_pilot_group_replays(self):
        from training.apprentice import camp_set, camp_teacher

        self.assertEqual(S.ARMS, tuple(camp_teacher.LEGAL))
        self.assertEqual(S.PREFERENCE, camp_teacher.PREFERENCE)
        self.assertEqual(S.TOPIC, camp_teacher.TOPIC)
        spec = camp_set.design("pilot")[0]
        items = [it for it in camp_set.generate(spec) if it["row"] is not None
                 and it["row"]["topic"] == "E04"]
        self.assertTrue(items)
        for policy in ("none", "immediate"):
            choices = [policy] * len(items)  # fixed before evidence is read
            out = S.summarize(items, choices)
            json.dumps(out, allow_nan=False)
            self.assertEqual((out["topic"], out["groups"], out["samples"]), ("E04", 1, len(items)))
            self.assertEqual(out["action_counts"][policy], len(items))
            eq = out["equal_value"]
            self.assertLessEqual(eq["label_opportunity_loss"], max(out["label_tolerance"]["tie_margins"]))
            if policy == "none":
                self.assertEqual(eq["gain_vs_none"], 0.0)
                self.assertEqual(eq["strict_loss_rate"], 0.0)
            else:
                self.assertEqual(eq["gain_vs_immediate"], 0.0)
                self.assertEqual(out["mean_net"]["food"], 0.0)


if __name__ == "__main__":
    unittest.main()
