"""Synthetic unit tests for training/apprentice/shift.py."""
from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
import json
from math import sqrt
from random import Random
import unittest

from training.apprentice.shift import compare
from training.apprentice.tree import fit, predict


def row(group, legal=("hold", "raid"), topic="E03", label=..., **x):
    out = {
        "topic": topic,
        "group": group,
        "x": x if x else {"food": 10, "wood": 5},
        "legal": list(legal),
    }
    if label is not ...:
        out["label"] = label
    return out


def synthetic(seed, groups=8, per=(1, 6), legal_pool=("hold", "push", "raid", "wall"),
              shift=(0, 0, 0), topic="L03"):
    rng = Random(seed)
    rows = []
    for g in range(groups):
        for _ in range(rng.randint(*per)):
            opts = rng.sample(legal_pool, rng.randint(1, len(legal_pool)))
            rows.append(row(
                f"g{g}",
                legal=opts,
                topic=topic,
                label=rng.choice(opts),
                a=rng.randint(-4, 4) + shift[0],
                b=rng.randint(0, 10) + shift[1],
                c=3 + shift[2],
            ))
    return rows


def assert_json_types(case, value):
    if isinstance(value, dict):
        for k, v in value.items():
            case.assertIs(type(k), str)
            assert_json_types(case, v)
    elif isinstance(value, list):
        for v in value:
            assert_json_types(case, v)
    else:
        case.assertTrue(value is None or type(value) in (str, int, float, bool), value)


class EvilInt(int):
    pass


class EvilStr(str):
    pass


class EvilList(list):
    pass


class EvilDict(dict):
    pass


class HandCounted(unittest.TestCase):
    def setUp(self):
        # Reference: 2 groups of unequal sizes (3 rows in r0, 1 row in r1).
        # Group-equal ref for food: r0 mean=(0+2+4)/3=2, r1 mean=6 => mean=4.
        # Group-equal ref var for food:
        #   r0 within = ((0-2)^2 + 0 + (4-2)^2)/3 = 8/3, between = (2-4)^2 = 4 => 20/3
        #   r1 within = 0, between = (6-4)^2 = 4 => 4
        #   var = (20/3 + 4)/2 = 16/3, std = sqrt(16/3) = 4/sqrt(3) ~= 2.309401
        # Reference wood is constant = 5.
        self.ref = [
            row("r0", legal=("hold", "raid"), label="hold", food=0, wood=5),
            row("r0", legal=("hold", "raid"), label="raid", food=2, wood=5),
            row("r0", legal=("hold",), label="hold", food=4, wood=5),
            row("r1", legal=("raid", "hold"), label="raid", food=6, wood=5),
        ]
        # Rollout: 2 groups of unequal sizes (3 rows in u0, 1 row in u1).
        # u0:
        #   (food=-1, wood=5, legal=[raid, hold]) -> below min food, seen legal set
        #   (food=6,  wood=5, legal=[hold])       -> boundary in-range, seen legal set
        #   (food=7,  wood=6, legal=[hold, flee]) -> above max food & wood, unseen legal set & action
        # u1:
        #   (food=3,  wood=5, legal=[raid])       -> in-range, unseen legal set (action 'raid' was seen)
        # Group-equal rates:
        #   unseen_legal_set_rate: u0=1/3, u1=1 => 2/3 ~= 0.666667
        #   any_feature_out_of_range_rate: u0=2/3, u1=0 => 1/3 ~= 0.333333
        #   out_of_distribution_rate: u0=2/3, u1=1 => 5/6 ~= 0.833333
        #   food below_min= (1/3 + 0)/2 = 1/6, above_max=(1/3 + 0)/2 = 1/6, oor=1/3
        #   food roll_mean: u0=(-1+6+7)/3=4, u1=3 => 3.5; delta=-0.5; z=-0.5/(4/sqrt(3))=-sqrt(3)/8
        #   wood below_min=0, above_max=(1/3 + 0)/2 = 1/6, oor=1/6
        #   wood roll_mean: u0=(5+5+6)/3=16/3, u1=5 => 31/6; delta=1/6; z=None (constant in ref)
        self.roll = [
            row("u0", legal=("raid", "hold"), food=-1, wood=5),
            row("u0", legal=("hold",), food=6, wood=5),
            row("u0", legal=("hold", "flee"), food=7, wood=6),
            row("u1", legal=("raid",), food=3, wood=5),
        ]
        self.out = compare(self.ref, self.roll)

    def test_counts_rates_and_group_equal_weighting(self):
        out = self.out
        self.assertIn("not evidence", out["scope"])
        self.assertEqual(out["topic"], "E03")
        self.assertEqual(out["features"], ["food", "wood"])
        self.assertEqual(out["reference"], {
            "decisions": 4, "groups": 2, "actions": ["hold", "raid"], "legal_sets": 2,
        })
        self.assertEqual(out["rollout"], {
            "decisions": 4, "groups": 2, "actions": ["flee", "hold", "raid"], "legal_sets": 4,
        })
        self.assertEqual(out["unseen_legal_set_rate"], 0.666667)
        self.assertEqual(out["unseen_legal_sets"], [["flee", "hold"], ["raid"]])
        self.assertEqual(out["unseen_actions"], ["flee"])
        self.assertEqual(out["any_feature_out_of_range_rate"], 0.333333)
        self.assertEqual(out["out_of_distribution_rate"], 0.833333)

        food = out["by_feature"]["food"]
        self.assertEqual(food["reference_min"], 0)
        self.assertEqual(food["reference_max"], 6)
        self.assertEqual(food["reference_mean"], 4.0)
        self.assertEqual(food["reference_std"], round(4.0 / sqrt(3.0), 6))
        self.assertEqual(food["rollout_min"], -1)
        self.assertEqual(food["rollout_max"], 7)
        self.assertEqual(food["rollout_mean"], 3.5)
        self.assertEqual(food["mean_delta"], -0.5)
        self.assertEqual(food["standardized_mean_shift"], round(-sqrt(3.0) / 8.0, 6))
        self.assertEqual(food["below_min_rate"], 0.166667)
        self.assertEqual(food["above_max_rate"], 0.166667)
        self.assertEqual(food["out_of_range_rate"], 0.333333)
        self.assertFalse(food["constant_in_reference"])

        wood = out["by_feature"]["wood"]
        self.assertEqual(wood["reference_min"], 5)
        self.assertEqual(wood["reference_max"], 5)
        self.assertEqual(wood["reference_mean"], 5.0)
        self.assertEqual(wood["reference_std"], 0.0)
        self.assertEqual(wood["rollout_min"], 5)
        self.assertEqual(wood["rollout_max"], 6)
        self.assertEqual(wood["rollout_mean"], 5.166667)
        self.assertEqual(wood["mean_delta"], 0.166667)
        self.assertIsNone(wood["standardized_mean_shift"])
        self.assertEqual(wood["below_min_rate"], 0.0)
        self.assertEqual(wood["above_max_rate"], 0.166667)
        self.assertEqual(wood["out_of_range_rate"], 0.166667)
        self.assertTrue(wood["constant_in_reference"])

    def test_label_is_optional_and_completely_ignored(self):
        ref_no_label = [{k: v for k, v in r.items() if k != "label"} for r in self.ref]
        ref_weird_label = [dict(r, label=None if i % 2 else "not_even_legal")
                           for i, r in enumerate(self.ref)]
        roll_with_label = [dict(r, label="ghost") for r in self.roll]
        roll_mixed_label = [dict(self.roll[0], label=123), *self.roll[1:]]

        for ref_v in (self.ref, ref_no_label, ref_weird_label):
            for roll_v in (self.roll, roll_with_label, roll_mixed_label):
                self.assertEqual(compare(ref_v, roll_v), self.out)

    def test_strict_json_and_inputs_untouched(self):
        ref_copy, roll_copy = deepcopy(self.ref), deepcopy(self.roll)
        out = compare(ref_copy, roll_copy)
        self.assertEqual((ref_copy, roll_copy), (self.ref, self.roll))
        assert_json_types(self, out)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)


class BoundariesAndDuplicates(unittest.TestCase):
    def test_identical_data_and_natural_duplicates(self):
        ref = [
            row("g0", legal=("hold", "raid"), food=1, wood=3),
            row("g0", legal=("hold", "raid"), food=1, wood=3),  # exact duplicate state
            row("g1", legal=("hold", "raid"), food=5, wood=3),
        ]
        out = compare(ref, deepcopy(ref))
        self.assertEqual(out["unseen_legal_set_rate"], 0.0)
        self.assertEqual(out["unseen_legal_sets"], [])
        self.assertEqual(out["unseen_actions"], [])
        self.assertEqual(out["any_feature_out_of_range_rate"], 0.0)
        self.assertEqual(out["out_of_distribution_rate"], 0.0)
        self.assertEqual(out["by_feature"]["food"]["mean_delta"], 0.0)
        self.assertEqual(out["by_feature"]["food"]["standardized_mean_shift"], 0.0)
        self.assertEqual(out["by_feature"]["wood"]["mean_delta"], 0.0)
        self.assertIsNone(out["by_feature"]["wood"]["standardized_mean_shift"])
        self.assertTrue(out["by_feature"]["wood"]["constant_in_reference"])

    def test_constant_feature_never_divides_by_zero(self):
        ref = [row("g0", food=4, wood=0)]
        same = compare(ref, [row("h0", food=4, wood=0)])
        shifted = compare(ref, [row("h0", food=4, wood=-2), row("h1", food=9, wood=3)])
        for res in (same, shifted):
            for feat in ("food", "wood"):
                self.assertTrue(res["by_feature"][feat]["constant_in_reference"])
                self.assertEqual(res["by_feature"][feat]["reference_std"], 0.0)
                self.assertIsNone(res["by_feature"][feat]["standardized_mean_shift"])
            json.dumps(res, allow_nan=False)
        self.assertEqual(same["any_feature_out_of_range_rate"], 0.0)
        self.assertEqual(shifted["any_feature_out_of_range_rate"], 1.0)
        self.assertEqual(shifted["by_feature"]["food"]["above_max_rate"], 0.5)
        self.assertEqual(shifted["by_feature"]["wood"]["below_min_rate"], 0.5)
        self.assertEqual(shifted["by_feature"]["wood"]["above_max_rate"], 0.5)
        self.assertEqual(shifted["by_feature"]["wood"]["out_of_range_rate"], 1.0)

    def test_single_group_non_constant_reference_has_finite_std(self):
        ref = [row("only", food=0), row("only", food=10)]
        roll = [row("u", food=10), row("u", food=20)]
        out = compare(ref, roll)
        food = out["by_feature"]["food"]
        self.assertFalse(food["constant_in_reference"])
        self.assertEqual(food["reference_mean"], 5.0)
        self.assertEqual(food["reference_std"], 5.0)
        self.assertEqual(food["rollout_mean"], 15.0)
        self.assertEqual(food["standardized_mean_shift"], 2.0)
        self.assertEqual(food["out_of_range_rate"], 0.5)

    def test_exact_boundary_values_are_in_range(self):
        ref = [row("r0", food=-3), row("r1", food=7)]
        roll = [row("u0", food=-3), row("u0", food=7)]
        out = compare(ref, roll)
        self.assertEqual(out["any_feature_out_of_range_rate"], 0.0)
        self.assertEqual(out["by_feature"]["food"]["out_of_range_rate"], 0.0)
        off = compare(ref, [row("u0", food=-4), row("u1", food=8)])
        self.assertEqual(off["any_feature_out_of_range_rate"], 1.0)
        self.assertEqual(off["by_feature"]["food"]["below_min_rate"], 0.5)
        self.assertEqual(off["by_feature"]["food"]["above_max_rate"], 0.5)

    def test_duplicating_group_preserves_all_group_equal_metrics(self):
        ref = [
            row("r0", legal=("hold", "raid"), food=1, wood=2),
            row("r0", legal=("hold",), food=3, wood=2),
            row("r1", legal=("hold", "raid"), food=7, wood=8),
        ]
        roll = [
            row("u0", legal=("hold", "flee"), food=0, wood=9),
            row("u1", legal=("hold",), food=4, wood=5),
            row("u1", legal=("raid",), food=8, wood=1),
        ]
        base = compare(ref, roll)
        ref_dup = ref + [deepcopy(r) for r in ref if r["group"] == "r0"] * 4
        roll_dup = roll + [deepcopy(r) for r in roll if r["group"] == "u1"] * 3
        dup = compare(ref_dup, roll_dup)
        self.assertEqual(dup["reference"]["decisions"], len(ref_dup))
        self.assertEqual(dup["rollout"]["decisions"], len(roll_dup))
        self.assertEqual(dup["reference"]["groups"], base["reference"]["groups"])
        self.assertEqual(dup["rollout"]["groups"], base["rollout"]["groups"])
        for key in ("unseen_legal_set_rate", "unseen_legal_sets", "unseen_actions",
                    "any_feature_out_of_range_rate", "out_of_distribution_rate", "by_feature"):
            self.assertEqual(dup[key], base[key])

    def test_large_integers_precision_and_overflow_guard(self):
        big = 10 ** 15
        ref = [row("r0", x1=big), row("r1", x1=big + 2)]
        roll = [row("u0", x1=big + 3), row("u1", x1=big + 5)]
        out = compare(ref, roll)["by_feature"]["x1"]
        self.assertEqual(out["reference_std"], 1.0)
        self.assertEqual(out["mean_delta"], 3.0)
        self.assertEqual(out["standardized_mean_shift"], 3.0)

        huge = 10 ** 200
        res = compare([row("r0", x1=0), row("r0", x1=huge)],
                      [row("u0", x1=huge // 2), row("u0", x1=3 * huge // 2)])
        self.assertEqual(res["by_feature"]["x1"]["standardized_mean_shift"], 1.0)
        self.assertEqual(res["by_feature"]["x1"]["out_of_range_rate"],
                         res["any_feature_out_of_range_rate"])
        json.dumps(res, allow_nan=False)

        with self.assertRaises(ValueError):
            compare([row("r0", x1=10 ** 400)], [row("u0", x1=10 ** 400)])

    def test_shared_group_names_diverging_between_reference_and_rollout(self):
        ref = [
            row("g0", legal=("hold", "raid"), food=10),
            row("g0", legal=("hold", "raid"), food=20),
            row("g1", legal=("hold", "raid"), food=10),
            row("g1", legal=("hold", "raid"), food=20),
        ]
        # Independent rollout on the same scenarios: g0 stays in range, g1 drifts away.
        roll = [
            row("g0", legal=("hold", "raid"), food=15),
            row("g1", legal=("hold", "raid"), food=30),
            row("g1", legal=("hold", "raid"), food=40),
            row("g1", legal=("hold", "raid"), food=50),
        ]
        out = compare(ref, roll)
        self.assertEqual(out["reference"]["groups"], 2)
        self.assertEqual(out["rollout"]["groups"], 2)
        self.assertEqual(out["any_feature_out_of_range_rate"], 0.5)
        self.assertEqual(out["by_feature"]["food"]["out_of_range_rate"], 0.5)
        self.assertEqual(out["by_feature"]["food"]["rollout_mean"], 27.5)
        self.assertEqual(out["by_feature"]["food"]["standardized_mean_shift"], 2.5)


class Validation(unittest.TestCase):
    def test_rejects_empty_mismatch_and_malicious_types(self):
        good = [row("g0", legal=("hold", "raid"), food=1, wood=2)]
        bad_sides = [
            ("empty list", []),
            ("none", None),
            ("tuple", tuple(good)),
            ("dict", {"rows": good}),
            ("set", set()),
            ("str", "rows"),
            ("generator", (r for r in good)),
            ("list subclass", EvilList(good)),
            ("non-dict row", [None]),
            ("tuple row", [("E03", "g0", {"food": 1}, ["hold"])]),
            ("dict subclass row", [EvilDict(good[0])]),
            ("missing topic", [{k: v for k, v in good[0].items() if k != "topic"}]),
            ("missing group", [{k: v for k, v in good[0].items() if k != "group"}]),
            ("missing x", [{k: v for k, v in good[0].items() if k != "x"}]),
            ("missing legal", [{k: v for k, v in good[0].items() if k != "legal"}]),
            ("extra key", [dict(good[0], extra=1)]),
            ("empty topic", [row("g0", topic="", food=1, wood=2)]),
            ("blank topic", [row("g0", topic="   ", food=1, wood=2)]),
            ("int topic", [row("g0", topic=1, food=1, wood=2)]),
            ("str subclass topic", [row("g0", topic=EvilStr("E03"), food=1, wood=2)]),
            ("empty group", [row("", food=1, wood=2)]),
            ("blank group", [row("\t\n", food=1, wood=2)]),
            ("none group", [row(None, food=1, wood=2)]),
            ("str subclass group", [row(EvilStr("g0"), food=1, wood=2)]),
            ("empty x", [dict(good[0], x={})]),
            ("list x", [dict(good[0], x=[1, 2])]),
            ("dict subclass x", [dict(good[0], x=EvilDict(food=1, wood=2))]),
            ("blank feature key", [dict(good[0], x={" ": 1})]),
            ("int feature key", [dict(good[0], x={1: 1})]),
            ("str subclass feature key", [dict(good[0], x={EvilStr("food"): 1})]),
            ("bool feature", [row("g0", food=True, wood=2)]),
            ("float feature", [row("g0", food=1.0, wood=2)]),
            ("nan feature", [row("g0", food=float("nan"), wood=2)]),
            ("inf feature", [row("g0", food=float("inf"), wood=2)]),
            ("str feature", [row("g0", food="1", wood=2)]),
            ("none feature", [row("g0", food=None, wood=2)]),
            ("fraction feature", [row("g0", food=Fraction(1, 1), wood=2)]),
            ("decimal feature", [row("g0", food=Decimal(1), wood=2)]),
            ("int subclass feature", [row("g0", food=EvilInt(1), wood=2)]),
            ("empty legal", [row("g0", legal=(), food=1, wood=2)]),
            ("tuple legal", [dict(good[0], legal=("hold", "raid"))]),
            ("set legal", [dict(good[0], legal={"hold", "raid"})]),
            ("str legal", [dict(good[0], legal="hold")]),
            ("list subclass legal", [dict(good[0], legal=EvilList(["hold"]))]),
            ("duplicate legal", [row("g0", legal=("hold", "hold"), food=1, wood=2)]),
            ("blank action", [row("g0", legal=("hold", "  "), food=1, wood=2)]),
            ("int action", [row("g0", legal=("hold", 2), food=1, wood=2)]),
            ("unhashable dict action", [row("g0", legal=("hold", {}), food=1, wood=2)]),
            ("unhashable list action", [row("g0", legal=(["hold"],), food=1, wood=2)]),
            ("str subclass action", [row("g0", legal=(EvilStr("hold"),), food=1, wood=2)]),
            ("mixed topic inside", [good[0], row("g1", topic="E04", food=1, wood=2)]),
            ("mixed schema inside", [good[0], row("g1", food=1, gold=2)]),
        ]
        for reserved in ("topic", "group", "x", "legal", "label"):
            bad_sides.append((f"reserved {reserved}", [dict(good[0], x={reserved: 1, "food": 1})]))

        for name, bad in bad_sides:
            with self.subTest(side="reference", case=name), self.assertRaises(ValueError):
                compare(bad, good)
            with self.subTest(side="rollout", case=name), self.assertRaises(ValueError):
                compare(good, bad)

        with self.assertRaises(ValueError):
            compare([], [])

    def test_rejects_cross_side_topic_and_schema_mismatch(self):
        ref = [row("r0", topic="E03", food=1, wood=2)]
        with self.assertRaises(ValueError):
            compare(ref, [row("u0", topic="E04", food=1, wood=2)])
        with self.assertRaises(ValueError):
            compare(ref, [row("u0", topic="E03", food=1)])
        with self.assertRaises(ValueError):
            compare(ref, [row("u0", topic="E03", food=1, wood=2, gold=3)])
        with self.assertRaises(ValueError):
            compare(ref, [row("u0", topic="E03", food=1, gold=2)])


class SyntheticInvariants(unittest.TestCase):
    def test_multiseed_order_mirror_affine_bounds_and_tree_compatibility(self):
        for seed in range(12):
            ref = synthetic(seed, groups=8, legal_pool=("hold", "push", "raid"))
            roll = synthetic(
                100 + seed,
                groups=7,
                legal_pool=("hold", "push", "raid", "wall"),
                shift=(seed % 3 - 1, 2, seed % 2),
            )
            out = compare(ref, roll)
            assert_json_types(self, out)
            self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

            # Tree compatibility: reference rows fit a tree that predicts on rollout rows.
            model = fit(ref, max_depth=3, min_leaf=2)
            for r in roll:
                self.assertIn(predict(model, r["x"], r["legal"]), r["legal"])

            # Row order, x key order, and legal order invariance.
            rng = Random(500 + seed)
            ref_perm = [
                dict(r, x=dict(reversed(list(r["x"].items()))),
                     legal=rng.sample(r["legal"], len(r["legal"])))
                for r in rng.sample(ref, len(ref))
            ]
            roll_perm = [
                dict(r, x=dict(reversed(list(r["x"].items()))),
                     legal=rng.sample(r["legal"], len(r["legal"])))
                for r in rng.sample(roll, len(roll))
            ]
            self.assertEqual(compare(ref_perm, roll_perm), out)

            # Mirror negation: x -> -x flips deltas, z-shifts, and min/max sides.
            neg = lambda rows: [dict(r, x={k: -v for k, v in r["x"].items()}) for r in rows]
            mir = compare(neg(ref), neg(roll))
            self.assertEqual(mir["unseen_legal_set_rate"], out["unseen_legal_set_rate"])
            self.assertEqual(mir["any_feature_out_of_range_rate"], out["any_feature_out_of_range_rate"])
            self.assertEqual(mir["out_of_distribution_rate"], out["out_of_distribution_rate"])
            for f in out["features"]:
                a, b = out["by_feature"][f], mir["by_feature"][f]
                self.assertEqual(b["reference_std"], a["reference_std"])
                self.assertEqual(b["mean_delta"], -a["mean_delta"])
                if a["constant_in_reference"]:
                    self.assertIsNone(b["standardized_mean_shift"])
                else:
                    self.assertEqual(b["standardized_mean_shift"], -a["standardized_mean_shift"])
                self.assertEqual(b["below_min_rate"], a["above_max_rate"])
                self.assertEqual(b["above_max_rate"], a["below_min_rate"])
                self.assertEqual(b["out_of_range_rate"], a["out_of_range_rate"])

            # Positive affine transform: x -> 3*x + 7 preserves z-shifts and all rates.
            aff = lambda rows: [dict(r, x={k: 3 * v + 7 for k, v in r["x"].items()}) for r in rows]
            scaled = compare(aff(ref), aff(roll))
            self.assertEqual(scaled["any_feature_out_of_range_rate"],
                             out["any_feature_out_of_range_rate"])
            for f in out["features"]:
                a, s = out["by_feature"][f], scaled["by_feature"][f]
                self.assertEqual(s["standardized_mean_shift"], a["standardized_mean_shift"])
                self.assertEqual(s["out_of_range_rate"], a["out_of_range_rate"])
                self.assertEqual(s["below_min_rate"], a["below_min_rate"])
                self.assertEqual(s["above_max_rate"], a["above_max_rate"])

            # Mathematical probability bounds.
            per_oor = [out["by_feature"][f]["out_of_range_rate"] for f in out["features"]]
            for f in out["features"]:
                st = out["by_feature"][f]
                self.assertTrue(0.0 <= st["out_of_range_rate"] <= 1.0)
                self.assertAlmostEqual(
                    st["below_min_rate"] + st["above_max_rate"],
                    st["out_of_range_rate"],
                    places=5,
                )
            any_oor = out["any_feature_out_of_range_rate"]
            unseen = out["unseen_legal_set_rate"]
            ood = out["out_of_distribution_rate"]
            self.assertGreaterEqual(any_oor + 1e-6, max(per_oor))
            self.assertLessEqual(any_oor - 1e-6, min(1.0, sum(per_oor)))
            self.assertGreaterEqual(ood + 1e-6, max(unseen, any_oor))
            self.assertLessEqual(ood - 1e-6, min(1.0, unseen + any_oor))


if __name__ == "__main__":
    unittest.main()
