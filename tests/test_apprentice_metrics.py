"""Synthetic tests for training/apprentice/metrics.py; reads no archive or real data."""
from __future__ import annotations

from copy import deepcopy
import json
from random import Random
import unittest

from training.apprentice.metrics import ILLEGAL, compare


def row(group, label, legal=("hold", "push", "raid"), topic="tempo", **x):
    return dict(topic=topic, group=group, x=x or {"food": 1, "wood": 2},
                legal=list(legal), label=label)


def synthetic(seed, groups=6, per=(3, 9), legal=("hold", "push", "raid", "wall")):
    rng = Random(seed)
    rows = []
    for g in range(groups):
        for _ in range(rng.randint(*per)):
            opts = rng.sample(legal, rng.randint(1, len(legal)))
            rows.append(row(f"g{g}", rng.choice(opts), opts, food=rng.randint(0, 9), wood=0))
    return rows


def assert_json_types(case, value):
    if isinstance(value, dict):
        for k, v in value.items():
            case.assertIsInstance(k, str)
            assert_json_types(case, v)
    elif isinstance(value, list):
        for v in value:
            assert_json_types(case, v)
    else:
        case.assertTrue(value is None or type(value) in (str, int, float, bool), value)


class HandCounted(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row("a", "hold"), row("a", "push"), row("a", "push"),
            row("b", "raid"), row("b", "hold", legal=("hold",)),
        ]
        self.pred = ["hold", "raid", "push", "fly", "hold"]
        self.base = ["push", "push", "push", "raid", "hold"]
        self.out = compare(self.rows, self.pred, self.base, draws=200)

    def test_counts_rates_and_confusion(self):
        out, c = self.out, self.out["all"]["candidate"]
        self.assertEqual((out["topic"], out["features"]), ("tempo", ["food", "wood"]))
        self.assertEqual(out["classes"], ["hold", "push", "raid"])
        self.assertEqual((out["single_legal"], out["single_legal_share"]), (1, 0.2))
        self.assertEqual((out["all"]["samples"], out["all"]["groups"]), (5, 2))
        self.assertEqual(out["all"]["support"], {"hold": 2, "push": 2, "raid": 1})
        self.assertEqual((c["hits"], c["accuracy"]), (3, 0.6))
        self.assertEqual(c["recall"], {"hold": 1.0, "push": 0.5, "raid": 0.0})
        self.assertEqual(c["macro_recall"], 0.5)
        self.assertEqual((c["illegal"], c["illegal_rate"], c["illegal_values"]), (1, 0.2, {"fly": 1}))
        self.assertEqual(c["confusion"]["raid"][ILLEGAL], 1)
        self.assertEqual(c["confusion"]["push"], {"hold": 0, "push": 1, "raid": 1, ILLEGAL: 0})
        self.assertEqual(sum(sum(r.values()) for r in c["confusion"].values()), 5)
        b = out["all"]["baseline"]
        self.assertEqual((b["hits"], b["macro_recall"], b["illegal"]), (4, 0.833333, 0))

    def test_multi_legal_subset_and_group_weighting(self):
        m = self.out["multi_legal"]
        self.assertEqual((m["samples"], m["groups"], m["support"]["hold"]), (4, 2, 1))
        self.assertEqual((m["candidate"]["hits"], m["candidate"]["accuracy"]), (2, 0.5))
        p = self.out["all"]["paired"]
        # group a: 2/3 vs 2/3; group b: 1/2 vs 2/2 -> group-equal means 7/12 vs 5/6
        self.assertEqual(p["candidate_group_accuracy"], 0.583333)
        self.assertEqual(p["baseline_group_accuracy"], 0.833333)
        self.assertEqual(p["group_accuracy_delta"], -0.25)
        self.assertEqual(p["macro_recall_delta"], -0.333333)
        self.assertEqual((p["groups_better"], p["groups_tied"], p["groups_worse"]), (0, 1, 1))
        lo, hi = p["group_accuracy_delta_ci95"]
        self.assertTrue(-0.5 <= lo <= -0.25 <= hi <= 0.0)

    def test_strict_json_and_inputs_untouched(self):
        rows, pred = deepcopy(self.rows), list(self.pred)
        out = compare(rows, pred, self.base, draws=50)
        self.assertEqual((rows, pred), (self.rows, self.pred))
        assert_json_types(self, out)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertIn("not evidence", out["scope"])


class Boundaries(unittest.TestCase):
    def test_unsupported_class_left_out_of_macro(self):
        rows = [row("a", "hold"), row("b", "push")]
        out = compare(rows, ["hold", "hold"], ["push", "push"], draws=20)["all"]
        self.assertEqual(out["unsupported"], ["raid"])
        self.assertIsNone(out["candidate"]["recall"]["raid"])
        self.assertEqual(out["candidate"]["macro_recall"], 0.5)

    def test_all_single_legal(self):
        rows = [row(g, "hold", legal=("hold",)) for g in "abc"]
        out = compare(rows, ["hold"] * 3, ["push"] * 3, draws=20)
        self.assertEqual(out["single_legal_share"], 1.0)
        self.assertEqual(out["all"]["baseline"]["illegal"], 3)
        m = out["multi_legal"]
        self.assertEqual((m["samples"], m["groups"], m["paired"]), (0, 0, None))
        self.assertIsNone(m["candidate"]["accuracy"])
        self.assertIsNone(m["candidate"]["macro_recall"])
        self.assertEqual(m["unsupported"], ["hold"])
        json.dumps(out, allow_nan=False)

    def test_single_group_has_no_interval(self):
        rows = [row("a", "hold"), row("a", "push")]
        p = compare(rows, ["hold", "hold"], ["push", "push"])["all"]["paired"]
        self.assertEqual((p["draws"], p["group_accuracy_delta_ci95"]), (0, None))
        self.assertEqual(p["group_accuracy_delta"], 0.0)

    def test_repeated_labels_are_fine(self):
        rows = [row(f"g{i % 3}", "push") for i in range(9)]
        out = compare(rows, ["push"] * 9, ["hold"] * 9, draws=30)["all"]
        self.assertEqual(out["support"]["push"], 9)
        self.assertEqual(out["paired"]["group_accuracy_delta_ci95"], [1.0, 1.0])

    def test_rejects_bad_input(self):
        good = [row("a", "hold"), row("b", "push")]
        cases = {
            "empty": ([], [], []),
            "length": (good, ["hold"], ["hold", "hold"]),
            "non-str prediction": (good, ["hold", None], ["hold", "hold"]),
            "duplicate legal": ([row("a", "hold", legal=("hold", "hold"))], ["hold"], ["hold"]),
            "empty legal": ([row("a", "hold", legal=())], ["hold"], ["hold"]),
            "label outside legal": ([row("a", "fly")], ["hold"], ["hold"]),
            "empty group": ([row("", "hold")], ["hold"], ["hold"]),
            "mixed topic": ([row("a", "hold"), row("b", "hold", topic="raid")], ["hold"] * 2, ["hold"] * 2),
            "feature drift": ([row("a", "hold"), row("b", "hold", food=1)], ["hold"] * 2, ["hold"] * 2),
            "bool feature": ([row("a", "hold", food=True)], ["hold"], ["hold"]),
            "float feature": ([row("a", "hold", food=1.0)], ["hold"], ["hold"]),
            "sentinel action": ([row("a", ILLEGAL, legal=(ILLEGAL,))], [ILLEGAL], [ILLEGAL]),
        }
        missing = row("a", "hold")
        del missing["group"]
        extra = dict(row("a", "hold"), seat=1)
        cases["missing group"] = ([missing], ["hold"], ["hold"])
        cases["extra key"] = ([extra], ["hold"], ["hold"])
        for name in ("map_id", "seed", "seat", "player_slot", "group", "object_id", "Label", "push"):
            leak = row("a", "hold")
            leak["x"] = {"food": 1, name: 1}
            cases[f"feature {name}"] = ([leak], ["hold"], ["hold"])
        for name, (rows, pred, base) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                compare(rows, pred, base)
        for kw in (dict(draws=0), dict(draws=True), dict(seed=1.5)):
            with self.subTest(kw), self.assertRaises(ValueError):
                compare(good, ["hold"] * 2, ["hold"] * 2, **kw)


class SyntheticSeeds(unittest.TestCase):
    def test_mirror_order_and_seed_properties(self):
        for seed in range(6):
            rows = synthetic(seed)
            rng = Random(100 + seed)
            pred = [r["label"] if rng.random() < 0.7 else r["legal"][0] for r in rows]
            base = [rng.choice(r["legal"] + ["fly"]) for r in rows]
            out = compare(rows, pred, base, seed=seed, draws=300)
            self.assertEqual(out, compare(rows, pred, base, seed=seed, draws=300))
            swap = compare(rows, base, pred, seed=seed, draws=300)
            order = list(range(len(rows)))
            rng.shuffle(order)
            shuffled = compare([rows[i] for i in order], [pred[i] for i in order],
                               [base[i] for i in order], seed=seed, draws=300)
            self.assertEqual(shuffled, out)
            for block in ("all", "multi_legal"):
                a, b = out[block], swap[block]
                self.assertEqual(a["candidate"], b["baseline"])
                pa, pb = a["paired"], b["paired"]
                self.assertEqual(pa["group_accuracy_delta"], -pb["group_accuracy_delta"])
                self.assertEqual(pa["groups_better"], pb["groups_worse"])
                for key in ("group_accuracy_delta_ci95", "macro_recall_delta_ci95"):
                    self.assertAlmostEqual(pa[key][0], -pb[key][1], places=5)
                    lo, hi = pa[key]
                    point = pa[key.replace("_ci95", "")]
                    self.assertLessEqual(lo, hi)
                    self.assertTrue(lo - 1e-6 <= point <= hi + 1e-6, (seed, block, key))
                self.assertEqual(sum(a["support"].values()), a["samples"])
                self.assertEqual(a["candidate"]["illegal"], 0)
                fly = sum(base[i] == "fly" for i in range(len(rows))
                          if block == "all" or len(rows[i]["legal"]) > 1)
                self.assertEqual(a["baseline"]["illegal"], fly)
                self.assertEqual(a["baseline"]["illegal_values"].get("fly", 0), fly)

    def test_perfect_copy_beats_constant_and_ties_itself(self):
        for seed in range(4):
            rows = synthetic(seed, groups=10)
            labels = [r["label"] for r in rows]
            first = [r["legal"][0] for r in rows]
            p = compare(rows, labels, first, seed=seed, draws=400)["multi_legal"]["paired"]
            self.assertGreater(p["group_accuracy_delta_ci95"][0], 0.0)
            self.assertEqual(p["groups_worse"], 0)
            same = compare(rows, first, first, seed=seed, draws=50)["all"]["paired"]
            self.assertEqual(same["group_accuracy_delta_ci95"], [0.0, 0.0])
            self.assertEqual(same["macro_recall_delta_ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
