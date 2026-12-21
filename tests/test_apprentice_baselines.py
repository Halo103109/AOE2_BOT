"""Offline synthetic tests for training.apprentice.baselines."""
from __future__ import annotations

from collections import Counter
import copy
from enum import IntEnum
from fractions import Fraction
import inspect
import itertools
import json
from pathlib import Path
import random
import unittest

import training.apprentice
from training.apprentice.baselines import check, fit, predict
from training.apprentice.metrics import compare


class _SubInt(int):
    pass


class _EnumInt(IntEnum):
    ONE = 1


def row(group, label, legal=("hold", "raid", "wall"), topic="scout", **x):
    return {
        "topic": topic,
        "group": group,
        "x": x if x else {"food": 100, "wood": 50},
        "legal": list(legal),
        "label": label,
    }


def oracle_predict(rows, legal, *, mask_only=False):
    """Independent exact-Fraction reference implementation."""
    sizes = Counter(r["group"] for r in rows)
    glob = {}
    by_mask = {}
    for r in rows:
        w = Fraction(1, sizes[r["group"]])
        a = r["label"]
        glob[a] = glob.get(a, Fraction(0)) + w
        m = tuple(sorted(r["legal"]))
        bucket = by_mask.setdefault(m, {})
        bucket[a] = bucket.get(a, Fraction(0)) + w
    if mask_only:
        bucket = by_mask.get(tuple(sorted(legal)))
        if bucket is not None:
            return min(legal, key=lambda a: (-bucket.get(a, Fraction(0)), a))
    return min(legal, key=lambda a: (-glob.get(a, Fraction(0)), a))


def assert_strict_json_primitives(case, value):
    if isinstance(value, dict):
        for k, v in value.items():
            case.assertIs(type(k), str)
            assert_strict_json_primitives(case, v)
    elif isinstance(value, list):
        for v in value:
            assert_strict_json_primitives(case, v)
    else:
        case.assertIn(type(value), (str, int))


class NamespaceAndSignature(unittest.TestCase):
    def test_namespace_package_has_no_init(self):
        root = Path(__file__).resolve().parents[1] / "training" / "apprentice"
        self.assertFalse((root / "__init__.py").exists())
        self.assertIsNone(getattr(training.apprentice, "__file__", None))

    def test_predict_signature_excludes_x_label_and_group(self):
        sig = inspect.signature(predict)
        self.assertEqual(list(sig.parameters), ["model", "legal", "mask_only"])
        self.assertEqual(sig.parameters["mask_only"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(sig.parameters["mask_only"].default, False)
        model = fit([row("g1", "raid", ["hold", "raid"])])
        with self.assertRaises(TypeError):
            predict(model, ["hold", "raid"], True)
        with self.assertRaises(TypeError):
            predict(model, {"food": 100, "wood": 50}, ["hold", "raid"])
        for bad_kw in ({"x": {"food": 1}}, {"group": "g1"}, {"label": "raid"}):
            with self.assertRaises(TypeError):
                predict(model, ["hold", "raid"], **bad_kw)


class HandCalculable(unittest.TestCase):
    def test_single_step_hand_calculated_weights_and_decisions(self):
        # 3 groups:
        #   g1 (size 1): weight 1   -> legal={hold, raid}, label=raid
        #   g2 (size 2): weight 1/2 -> legal={hold, raid}, label=hold
        #                weight 1/2 -> legal={hold, wall}, label=wall
        #   g3 (size 3): weight 1/3 -> legal={hold, wall}, label=hold
        #                weight 1/3 -> legal={hold, wall}, label=hold
        #                weight 1/3 -> legal={hold, wall}, label=wall
        # Global weights (sum = 3):
        #   hold = 1/2 + 2/3 = 7/6
        #   raid = 1
        #   wall = 1/2 + 1/3 = 5/6
        # Mask {hold, raid}: raid = 1, hold = 1/2 -> mask_only picks raid (global picks hold!)
        # Mask {hold, wall}: wall = 5/6, hold = 2/3 -> mask_only picks wall (global picks hold!)
        rows = [
            row("g1", "raid", ["raid", "hold"]),
            row("g2", "hold", ["hold", "raid"]),
            row("g2", "wall", ["wall", "hold"]),
            row("g3", "hold", ["hold", "wall"]),
            row("g3", "hold", ["wall", "hold"]),
            row("g3", "wall", ["hold", "wall"]),
        ]
        model = fit(rows)
        self.assertIs(check(model), model)
        self.assertEqual(model["topic"], "scout")
        self.assertEqual(model["groups"], 3)
        self.assertEqual(model["global"], [["hold", "7/6"], ["raid", "1"], ["wall", "5/6"]])
        self.assertEqual(
            model["by_mask"],
            [
                {"legal": ["hold", "raid"], "support": [["raid", "1"], ["hold", "1/2"]]},
                {"legal": ["hold", "wall"], "support": [["wall", "5/6"], ["hold", "2/3"]]},
            ],
        )
        # Global favors hold on both menus; mask_only flips to raid / wall.
        for menu in (["hold", "raid"], ["raid", "hold"]):
            self.assertEqual(predict(model, menu), "hold")
            self.assertEqual(predict(model, menu, mask_only=True), "raid")
        for menu in (["hold", "wall"], ["wall", "hold"]):
            self.assertEqual(predict(model, menu), "hold")
            self.assertEqual(predict(model, menu, mask_only=True), "wall")
        # Unseen menu {raid, wall} falls back to global (raid 1 > wall 5/6).
        for menu in (["wall", "raid"], ["raid", "wall"]):
            self.assertEqual(predict(model, menu), "raid")
            self.assertEqual(predict(model, menu, mask_only=True), "raid")

    def test_exact_rational_ties_break_by_python_str_order(self):
        # 1/3 + 1/3 + 1/3 == 1/2 + 1/2 == 1 (would risk float drift without exact rationals).
        rows = [
            row("a1", "zeta", ["alpha", "zeta"]),
            row("a1", "zeta", ["alpha", "zeta"]),
            row("a1", "zeta", ["alpha", "zeta"]),
            row("b1", "beta", ["alpha", "beta", "zeta"]),
            row("b1", "alpha", ["alpha", "beta", "zeta"]),
            row("b2", "alpha", ["alpha", "beta", "zeta"]),
            row("b2", "beta", ["alpha", "beta", "zeta"]),
        ]
        # Global: alpha = 1, beta = 1, zeta = 1 (all tied at 1).
        # Mask {alpha, beta, zeta}: alpha = 1, beta = 1 (tied at 1).
        model = fit(rows)
        self.assertEqual(model["global"], [["alpha", "1"], ["beta", "1"], ["zeta", "1"]])
        for perm in itertools.permutations(["zeta", "beta", "alpha"]):
            self.assertEqual(predict(model, list(perm)), "alpha")
            self.assertEqual(predict(model, list(perm), mask_only=True), "alpha")
        for perm in itertools.permutations(["zeta", "beta"]):
            self.assertEqual(predict(model, list(perm)), "beta")
            self.assertEqual(predict(model, list(perm), mask_only=True), "beta")

    def test_mask_tie_uses_str_order_not_global_frequency(self):
        # Globally "gamma" has weight 3 > "alpha" 1, but inside {alpha, gamma} they tie 1 vs 1.
        rows = [
            row("g1", "alpha", ["alpha", "gamma"]),
            row("g2", "gamma", ["alpha", "gamma"]),
            row("g3", "gamma", ["gamma", "hold"]),
            row("g4", "gamma", ["gamma", "hold"]),
        ]
        model = fit(rows)
        self.assertEqual(predict(model, ["gamma", "alpha"]), "gamma")
        self.assertEqual(predict(model, ["gamma", "alpha"], mask_only=True), "alpha")


class MaskLeakageNegativeExample(unittest.TestCase):
    def test_cyclic_legal_mask_leakage_hits_100pct_without_features(self):
        # Pure-noise / constant features x, but each 2-action menu uniquely signals the teacher's label:
        #   {a, b} -> b,  {b, c} -> c,  {a, c} -> a
        # All three actions tie globally (1/3 each, str tie-break a > b > c), so global majority hits
        # only 1/3 (misses {a,b} and {b,c}), while mask_only=True hits 100% on held-out groups without x.
        pairs = [(["a", "b"], "b"), (["b", "c"], "c"), (["a", "c"], "a")]
        train, holdout = [], []
        for g in range(6):
            for legal, label in pairs:
                menu = list(reversed(legal)) if g % 2 else list(legal)
                train.append(row(f"train_{g}", label, menu, topic="leak_demo", food=10, wood=10))
        for g in range(4):
            for legal, label in pairs:
                menu = list(reversed(legal)) if (g + 1) % 2 else list(legal)
                holdout.append(row(f"val_{g}", label, menu, topic="leak_demo", food=10, wood=10))

        model = fit(train)
        global_preds = [predict(model, r["legal"], mask_only=False) for r in holdout]
        mask_preds = [predict(model, r["legal"], mask_only=True) for r in holdout]

        report = compare(holdout, mask_preds, global_preds, seed=7, draws=100)
        self.assertEqual(report["all"]["candidate"]["accuracy"], 1.0)
        self.assertEqual(report["all"]["candidate"]["illegal"], 0)
        self.assertAlmostEqual(report["all"]["baseline"]["accuracy"], 1 / 3, places=5)
        self.assertEqual(report["all"]["baseline"]["illegal"], 0)
        self.assertGreater(report["all"]["paired"]["group_accuracy_delta"], 0.6)

    def test_dominant_global_action_beaten_by_mask_leakage_on_holdout(self):
        # "hold" is the strict global majority (weight 2 per group vs 1 each for build/defend/raid),
        # yet every 2-action menu {hold, X} always chooses X, and {hold, build, defend, raid} chooses hold.
        # On held-out groups, global majority picks "hold" everywhere (40%), while mask_only hits 100%.
        template = [
            (["hold", "build"], "build"),
            (["hold", "defend"], "defend"),
            (["hold", "raid"], "raid"),
            (["hold", "build", "defend", "raid"], "hold"),
            (["hold", "build", "defend", "raid"], "hold"),
        ]
        train = [row(f"tr_{g}", label, legal, topic="mask_leak", food=g, wood=g * 2)
                 for g in range(5) for legal, label in template]
        holdout = [row(f"va_{g}", label, list(reversed(legal)), topic="mask_leak", food=99, wood=99)
                   for g in range(4) for legal, label in template]
        model = fit(train)
        global_preds = [predict(model, r["legal"], mask_only=False) for r in holdout]
        mask_preds = [predict(model, r["legal"], mask_only=True) for r in holdout]
        report = compare(holdout, mask_preds, global_preds, seed=11, draws=100)
        self.assertEqual(report["all"]["candidate"]["accuracy"], 1.0)
        self.assertEqual(report["all"]["baseline"]["accuracy"], 0.4)
        self.assertEqual(report["all"]["paired"]["group_accuracy_delta"], 0.6)


class NovelMenusAndFallback(unittest.TestCase):
    def test_free_combination_novel_menus_and_unseen_actions(self):
        # Train only on disjoint 2-action menus {a, b} and {c, d}.
        rows = [
            row("g1", "b", ["a", "b"]),
            row("g2", "b", ["a", "b"]),
            row("g3", "a", ["a", "b"]),
            row("g4", "d", ["c", "d"]),
            row("g5", "c", ["c", "d"]),
            row("g6", "c", ["c", "d"]),
            row("g7", "c", ["c", "d"]),
        ]
        # Global weights: c=3, b=2, a=1, d=1.
        model = fit(rows)
        # Novel combinations never seen in training fall back to global weights.
        for menu, expected in (
            (["a", "c"], "c"),
            (["b", "d"], "b"),
            (["a", "d"], "a"),  # tied at 1 -> str earliest "a"
            (["a", "b", "c", "d"], "c"),
            (["d"], "d"),
        ):
            for perm in itertools.permutations(menu):
                p = list(perm)
                self.assertEqual(predict(model, p, mask_only=False), expected)
                self.assertEqual(predict(model, p, mask_only=True), expected)

        # Mix of seen and unseen actions: any seen action beats unseen even if unseen sorts earlier.
        for menu in (["00_unseen", "d"], ["d", "00_unseen"], ["zz_unseen", "d"]):
            self.assertEqual(predict(model, menu, mask_only=False), "d")
            self.assertEqual(predict(model, menu, mask_only=True), "d")

        # Brand-new menu with zero seen actions: deterministic earliest Python str, never legal[0].
        for perm in itertools.permutations(["zeta", "alpha", "mu"]):
            p = list(perm)
            self.assertEqual(predict(model, p, mask_only=False), "alpha")
            self.assertEqual(predict(model, p, mask_only=True), "alpha")


class GroupWeighting(unittest.TestCase):
    def test_large_group_does_not_overpower_multiple_small_groups(self):
        # One huge group (50 rows -> total weight 1) vs two tiny groups (1 row each -> total weight 2).
        rows = [row("big", "wait", ["raid", "wait"], gold=i) for i in range(50)]
        rows += [row("s1", "raid", ["raid", "wait"], gold=1),
                 row("s2", "raid", ["wait", "raid"], gold=2)]
        model = fit(rows)
        self.assertEqual(model["global"], [["raid", "2"], ["wait", "1"]])
        self.assertEqual(predict(model, ["wait", "raid"], mask_only=False), "raid")
        self.assertEqual(predict(model, ["wait", "raid"], mask_only=True), "raid")

    def test_cross_mask_group_row_dilution_and_whole_group_duplication(self):
        # Group "big" has 10 rows total: 1 in {a, b} (weight 1/10 -> a) and 9 in {c, d} (weight 9/10 -> c).
        # Group "small" has 2 rows total: 1 in {a, b} (weight 1/2 -> b) and 1 in {c, d} (weight 1/2 -> d).
        rows = [row("big", "a", ["a", "b"])]
        rows += [row("big", "c", ["c", "d"]) for _ in range(9)]
        rows += [row("small", "b", ["a", "b"]), row("small", "d", ["c", "d"])]
        model = fit(rows)
        self.assertEqual(predict(model, ["a", "b"], mask_only=True), "b")  # 1/2 > 1/10
        self.assertEqual(predict(model, ["c", "d"], mask_only=True), "c")  # 9/10 > 1/2
        # Duplicating all rows of "small" 5x keeps its total weight at 1 and leaves model identical.
        duped = rows + [copy.deepcopy(r) for r in rows if r["group"] == "small"] * 4
        self.assertEqual(fit(duped), model)


class DeterminismJsonAndMultiSeed(unittest.TestCase):
    def test_json_roundtrip_and_immutability(self):
        rows = [
            row("g1", "raid", ["wall", "raid", "hold"]),
            row("g1", "hold", ["hold", "raid"]),
            row("g2", "wall", ["wall", "hold"]),
        ]
        rows_snap = copy.deepcopy(rows)
        model = fit(rows)
        self.assertEqual(rows, rows_snap)
        assert_strict_json_primitives(self, model)
        encoded = json.dumps(model, allow_nan=False, sort_keys=True)
        reloaded = json.loads(encoded)
        self.assertEqual(reloaded, model)
        self.assertIs(check(reloaded), reloaded)

        model_snap = copy.deepcopy(model)
        menu = ["wall", "raid"]
        menu_snap = list(menu)
        for mask_only in (False, True):
            self.assertEqual(
                predict(model, menu, mask_only=mask_only),
                predict(reloaded, menu, mask_only=mask_only),
            )
        self.assertEqual(model, model_snap)
        self.assertEqual(menu, menu_snap)

    def test_multi_seed_order_mirror_invariance_and_oracle_parity(self):
        actions = ["a", "b", "c", "d", "e"]
        extra_actions = ["a", "b", "c", "d", "e", "x_new", "0_new"]
        for seed in range(12):
            rng = random.Random(seed)
            rows = []
            for g in range(rng.randint(2, 10)):
                for _ in range(rng.randint(1, 7)):
                    legal = rng.sample(actions, rng.randint(1, len(actions)))
                    label = rng.choice(legal)
                    rows.append(row(
                        f"G{g}", label, legal, topic=f"t{seed}",
                        gold=rng.randint(-50, 50), wood=rng.randint(0, 100),
                    ))
            model = fit(rows)
            self.assertEqual(json.loads(json.dumps(model, allow_nan=False)), model)

            # Row order, legal order, x key order, mirrored x values, and full duplication:
            shuffled = copy.deepcopy(rows)
            rng.shuffle(shuffled)
            for r in shuffled:
                rng.shuffle(r["legal"])
                r["x"] = {k: -v for k, v in reversed(list(r["x"].items()))}
            self.assertEqual(fit(shuffled), model)
            self.assertEqual(fit(rows + copy.deepcopy(rows)), model)

            # Check predictions against exact oracle across seen, novel and unseen menus:
            for _ in range(25):
                menu = rng.sample(extra_actions, rng.randint(1, 5))
                rev = list(reversed(menu))
                for mask_only in (False, True):
                    got = predict(model, menu, mask_only=mask_only)
                    self.assertIn(got, menu)
                    self.assertEqual(got, predict(model, rev, mask_only=mask_only))
                    self.assertEqual(got, oracle_predict(rows, menu, mask_only=mask_only))


class Validation(unittest.TestCase):
    def test_fit_rejects_empty_malformed_and_illegal_rows(self):
        good = [row("g1", "raid", ["hold", "raid"], food=1, wood=2)]
        bad_inputs = [
            [],
            {},
            None,
            "not a list",
            tuple(good),
            ["not a dict"],
            [dict(good[0], extra=1)],
            [{k: v for k, v in good[0].items() if k != "label"}],
            [row("", "raid", ["hold", "raid"])],
            [row("   ", "raid", ["hold", "raid"])],
            [row("g1", "raid", ["hold", "raid"], topic="")],
            [row("g1", "raid", ["hold", "raid"], topic="  ")],
            good + [row("g2", "raid", ["hold", "raid"], topic="other", food=1, wood=2)],
            [dict(good[0], x={})],
            [dict(good[0], x=[1])],
            [dict(good[0], x={"": 1})],
            [dict(good[0], x={"food": True})],
            [dict(good[0], x={"food": 1.5})],
            [dict(good[0], x={"food": "1"})],
            [dict(good[0], x={"food": _SubInt(1)})],
            [dict(good[0], x={"food": _EnumInt.ONE})],
            [dict(good[0], x={"group": 1})],
            [dict(good[0], x={"map_id": 1})],
            [dict(good[0], x={"rngSeed": 7})],
            [dict(good[0], x={"seatNo": 0})],
            [dict(good[0], x={"objectId": 9})],
            [dict(good[0], x={"action_label": 2})],
            good + [row("g2", "raid", ["hold", "raid"], food=1)],
            [row("g1", "raid", legal=[])],
            [row("g1", "raid", legal=["raid", "raid"])],
            [row("g1", "raid", legal=["", "raid"])],
            [row("g1", "raid", legal=["   ", "raid"])],
            [row("g1", "raid", legal=[1, "raid"])],
            [dict(good[0], legal=("hold", "raid"))],
            [row("g1", "flee", legal=["hold", "raid"])],
            [dict(good[0], label=1)],
        ]
        for bad in bad_inputs:
            with self.assertRaises(ValueError):
                fit(bad)

    def test_predict_rejects_bad_legal_and_mask_only(self):
        model = fit([row("g1", "raid", ["hold", "raid"])])
        for bad_legal in ([], None, "raid", ("hold", "raid"), ["raid", "raid"], ["", "raid"],
                          ["   ", "raid"], [1, "raid"]):
            with self.assertRaises(ValueError):
                predict(model, bad_legal)
        for bad_flag in (1, 0, "true", None, []):
            with self.assertRaises(ValueError):
                predict(model, ["hold", "raid"], mask_only=bad_flag)

    def test_check_and_predict_reject_malformed_and_mutated_models(self):
        model = fit([
            row("g1", "raid", ["hold", "raid"]),
            row("g2", "hold", ["hold", "wall"]),
        ])
        mutations = [
            lambda m: m.pop("groups"),
            lambda m: m.update(extra=1),
            lambda m: m.update(kind="wrong"),
            lambda m: m.update(version=2),
            lambda m: m.update(version=True),
            lambda m: m.update(version=_SubInt(1)),
            lambda m: m.update(topic=""),
            lambda m: m.update(groups=0),
            lambda m: m.update(groups=True),
            lambda m: m.update(groups=3),  # sum(global) != groups
            lambda m: m.update({"global": []}),
            lambda m: m.update({"global": [("hold", "1"), ("raid", "1")]}),
            lambda m: m.update({"global": [["raid", "1"], ["hold", "1"]]}),  # bad tie order
            lambda m: m.update({"global": [["hold", "2/2"], ["raid", "1"]]}),  # non-canonical
            lambda m: m.update({"global": [["hold", "0"], ["raid", "2"]]}),
            lambda m: m.update({"global": [["hold", "-1"], ["raid", "3"]]}),
            lambda m: m.update({"global": [["hold", "1/0"], ["raid", "1"]]}),
            lambda m: m.update({"global": [["hold", "x"], ["raid", "1"]]}),
            lambda m: m.update({"global": [["hold", 1], ["raid", "1"]]}),
            lambda m: m.update({"global": [["hold", "1"], ["hold", "1"]]}),
            lambda m: m.update(by_mask=[]),
            lambda m: m.update(by_mask={"0": {}}),
            lambda m: m["by_mask"][0].update(extra=1),
            lambda m: m["by_mask"][0].update(legal=["raid", "hold"]),  # unsorted legal
            lambda m: m["by_mask"].reverse(),  # unsorted by_mask
            lambda m: m["by_mask"].append(copy.deepcopy(m["by_mask"][0])),  # duplicate mask
            lambda m: m["by_mask"][0].update(support=[["wall", "1"]]),  # action not in legal
            lambda m: m["by_mask"][0].update(support=[["hold", "1"]]),  # sum != global
        ]
        for mutate in mutations:
            broken = copy.deepcopy(model)
            mutate(broken)
            with self.assertRaises(ValueError):
                check(broken)
            with self.assertRaises(ValueError):
                predict(broken, ["hold", "raid"])
        for non_dict in ([], None, "model"):
            with self.assertRaises(ValueError):
                check(non_dict)
            with self.assertRaises(ValueError):
                predict(non_dict, ["hold", "raid"])

    def test_predict_rechecks_in_place_mutation_after_caching(self):
        model = fit([row("g1", "raid", ["hold", "raid"])])
        self.assertEqual(predict(model, ["hold", "raid"], mask_only=True), "raid")
        model["by_mask"][0]["support"] = [["wall", "1"]]
        with self.assertRaises(ValueError):
            predict(model, ["hold", "raid"], mask_only=True)

        model2 = fit([row("g1", "raid", ["hold", "raid"])])
        self.assertEqual(predict(model2, ["hold", "raid"]), "raid")
        model2["version"] = _SubInt(1)
        with self.assertRaises(ValueError):
            predict(model2, ["hold", "raid"])


if __name__ == "__main__":
    unittest.main()
