"""Offline synthetic tests for training.apprentice.mirror_check."""
from __future__ import annotations

from copy import deepcopy
from enum import IntEnum
import json
from pathlib import Path
import random
import unittest

import training.apprentice
from training.apprentice import mirror_check as mc


class _Int(int):
    pass


class _Enum(IntEnum):
    ONE = 1


def _row(topic="knight", group="g1", x=None, legal=None, label="raid"):
    return {
        "topic": topic,
        "group": group,
        "x": {"riders": 4, "spears": 0, "tc_range": 6} if x is None else x,
        "legal": ["front", "raid", "withdraw"] if legal is None else legal,
        "label": label,
    }


def _pair(**kw):
    row = _row(**kw)
    return row, deepcopy(row)


class LayoutTest(unittest.TestCase):
    def test_namespace_package_without_init(self):
        self.assertIsNone(getattr(training.apprentice, "__file__", None))
        root = Path(__file__).resolve().parents[1] / "training" / "apprentice"
        self.assertFalse((root / "__init__.py").exists())


class CleanTest(unittest.TestCase):
    def test_identical_mirrors_are_ok_and_serialisable(self):
        pairs = [_pair(group="g1"), _pair(group="g2"),
                 _pair(topic="boom", group="g1", x={"farms": 3}, legal=["eco", "army"], label="eco")]
        before = deepcopy(pairs)
        result = mc.compare(pairs)
        self.assertEqual(pairs, before)
        self.assertTrue(result["ok"])
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual((result["pairs"], result["distinct_pairs"], result["duplicate_pairs"]), (3, 3, 0))
        self.assertEqual(result["features_equal"], 3)
        self.assertEqual(result["counts"], dict.fromkeys(mc.KINDS, 0))
        self.assertEqual((result["groups"], result["anomalous_groups"]), (2, 0))
        self.assertEqual(result["first_index"], {})
        self.assertEqual(list(result["topics"]), ["boom", "knight"])
        knight = result["topics"]["knight"]
        self.assertEqual(knight["features"], ["riders", "spears", "tc_range"])
        self.assertEqual((knight["pairs"], knight["groups"], knight["feature_diff"]), (2, 2, {}))
        self.assertEqual(result["topics"]["boom"]["pairs"], 1)

    def test_generator_and_list_pairs_accepted(self):
        result = mc.compare(list(p) for p in [_pair(), _pair(group="g2")])
        self.assertTrue(result["ok"])
        self.assertEqual(result["pairs"], 2)

    def test_output_holds_no_raw_rows(self):
        a, b = _pair(group="secret-group", label="withdraw")
        b["x"]["riders"] = 9
        text = json.dumps(mc.compare([(a, b)]))
        self.assertNotIn("secret-group", text)
        self.assertNotIn("withdraw", text)


class DriftTest(unittest.TestCase):
    def test_feature_drift_counts_names_and_max_gap(self):
        pairs = [_pair(group=g) for g in ("g1", "g2", "g3")]
        pairs[1][1]["x"]["riders"] = 1
        pairs[2][1]["x"]["riders"] = 9
        pairs[2][1]["x"]["tc_range"] = 4
        result = mc.compare(pairs)
        self.assertFalse(result["ok"])
        self.assertEqual(result["counts"]["feature_mismatch"], 2)
        self.assertEqual(result["features_equal"], 1)
        self.assertEqual(result["topics"]["knight"]["feature_diff"],
                         {"riders": {"pairs": 2, "max_abs": 5}, "tc_range": {"pairs": 1, "max_abs": 2}})
        self.assertEqual(result["first_index"], {"feature_mismatch": 1})
        self.assertEqual(result["anomalous_groups"], 2)

    def test_legal_order_only(self):
        a, b = _pair()
        b["legal"] = ["withdraw", "raid", "front"]
        result = mc.compare([_pair(group="g0"), (a, b)])
        self.assertFalse(result["ok"])
        self.assertEqual(result["counts"]["legal_order_only"], 1)
        self.assertEqual(result["counts"]["legal_set_mismatch"], 0)
        self.assertEqual(result["first_index"], {"legal_order_only": 1})

    def test_legal_set_mismatch_with_label_is_not_same_observation(self):
        a, b = _pair(label="front")
        b["legal"], b["label"] = ["raid", "withdraw"], "raid"
        result = mc.compare([(a, b)])
        self.assertEqual(result["counts"]["legal_set_mismatch"], 1)
        self.assertEqual(result["counts"]["legal_order_only"], 0)
        self.assertEqual(result["counts"]["label_mismatch"], 1)
        self.assertEqual(result["counts"]["same_observation_label_mismatch"], 0)

    def test_same_observation_different_label(self):
        a, b = _pair()
        b["label"] = "withdraw"
        result = mc.compare([(a, b)])
        self.assertEqual(result["counts"]["label_mismatch"], 1)
        self.assertEqual(result["counts"]["same_observation_label_mismatch"], 1)
        self.assertEqual(result["features_equal"], 1)
        self.assertEqual(result["first_index"],
                         {"label_mismatch": 0, "same_observation_label_mismatch": 0})

    def test_reordered_legal_still_counts_as_same_observation(self):
        a, b = _pair()
        b["legal"], b["label"] = ["withdraw", "raid", "front"], "front"
        counts = mc.compare([(a, b)])["counts"]
        self.assertEqual((counts["legal_order_only"], counts["same_observation_label_mismatch"]), (1, 1))

    def test_label_drift_with_feature_drift_is_not_same_observation(self):
        a, b = _pair()
        b["x"]["spears"], b["label"] = 2, "front"
        counts = mc.compare([(a, b)])["counts"]
        self.assertEqual((counts["label_mismatch"], counts["same_observation_label_mismatch"]), (1, 0))

    def test_groups_counted_once_across_pairs_and_topics(self):
        pairs = [_pair(group="g1"), _pair(group="g1"), _pair(group="g2"),
                 _pair(topic="boom", group="g1", x={"farms": 1}, legal=["eco"], label="eco")]
        pairs[0][1]["label"] = "front"
        pairs[1][1]["x"]["riders"] = 0
        pairs[3][1]["x"]["farms"] = 2
        result = mc.compare(pairs)
        self.assertEqual((result["groups"], result["anomalous_groups"]), (2, 1))
        self.assertEqual(result["topics"]["knight"]["anomalous_groups"], 1)
        self.assertEqual(result["topics"]["boom"]["anomalous_groups"], 1)
        self.assertEqual(result["first_index"]["feature_mismatch"], 1)


class DuplicateTest(unittest.TestCase):
    def test_repeated_pair_counted_once(self):
        a, b = _pair()
        b["label"] = "front"
        result = mc.compare([(a, b), (deepcopy(a), deepcopy(b)), (a, b)])
        self.assertEqual((result["pairs"], result["distinct_pairs"], result["duplicate_pairs"]), (3, 1, 2))
        self.assertEqual(result["counts"]["label_mismatch"], 1)
        self.assertEqual(result["first_index"]["duplicate_pairs"], 1)
        self.assertEqual(result["topics"]["knight"]["duplicate_pairs"], 2)

    def test_duplicates_do_not_change_ok(self):
        result = mc.compare([_pair(), _pair()])
        self.assertTrue(result["ok"])
        self.assertEqual(result["duplicate_pairs"], 1)

    def test_same_rows_in_other_group_or_order_are_distinct(self):
        reordered = _pair(legal=["raid", "front", "withdraw"])
        result = mc.compare([_pair(group="g1"), _pair(group="g2"), reordered])
        self.assertEqual((result["distinct_pairs"], result["duplicate_pairs"]), (3, 0))


class InvalidTest(unittest.TestCase):
    def assertRejected(self, pairs, fragment=""):
        with self.assertRaises(ValueError) as ctx:
            mc.compare(pairs)
        self.assertIn(fragment, str(ctx.exception))

    def test_topic_group_and_feature_set_must_match(self):
        a, b = _pair()
        self.assertRejected([_pair(), (a, dict(b, topic="boom"))], "pair 1 topic")
        self.assertRejected([(a, dict(b, group="g9"))], "pair 0 group")
        self.assertRejected([(a, dict(b, x={"riders": 4, "spears": 0}))], "feature sets differ")
        self.assertRejected([_pair(), _pair(x={"riders": 4})], "earlier rows of topic")

    def test_topics_may_have_their_own_feature_sets(self):
        other = _pair(topic="boom", x={"farms": 1})
        self.assertTrue(mc.compare([_pair(), other])["ok"])

    def test_bad_containers(self):
        for pairs in (None, 5, "ab", b"ab", {"a": 1}, _row()):
            self.assertRejected(pairs)
        self.assertRejected([], "empty")
        self.assertRejected(iter([]), "empty")
        a, b = _pair()
        for pair in (a, (a,), (a, b, b), {"o": a, "m": b}, "ab", None):
            self.assertRejected([pair], "pair 0")
        self.assertRejected([(a, a)], "same row object")

    def test_bad_rows(self):
        base = _row()
        bad = [
            None, [], {k: v for k, v in base.items() if k != "label"}, dict(base, extra=1),
            dict(base, topic=""), dict(base, topic=" knight"), dict(base, group=7),
            dict(base, x={}), dict(base, x=[("riders", 4)]),
            dict(base, x={"riders": True}), dict(base, x={"riders": 4.0}),
            dict(base, x={"riders": _Int(4)}), dict(base, x={"riders": _Enum.ONE}),
            dict(base, x={"riders": None}), dict(base, x={"": 1}), dict(base, x={3: 1}),
            dict(base, legal=[]), dict(base, legal=("raid",)), dict(base, legal=["raid", "raid"]),
            dict(base, legal=["raid", ""]), dict(base, legal=["raid", 1]),
            dict(base, label="charge"), dict(base, label=None),
        ]
        for row in bad:
            with self.subTest(row=row):
                self.assertRejected([(row, _row())], "pair 0 original")
                self.assertRejected([(_row(), deepcopy(row))], "pair 0 mirror")

    def test_forbidden_feature_names(self):
        for name in ("group", "group_id", "groupId", "map_size", "mapSeed", "seed2", "rng",
                     "seat", "seatNo", "slot", "unit_id", "objectID", "objid", "label",
                     "last_action", "legal_count", "topic"):
            with self.subTest(name=name):
                self.assertRejected([_pair(x={"riders": 1, name: 0})], "looks like")
        allowed = {"idle_villagers": 1, "width": 2, "valid_targets": 3, "riders": 4}
        self.assertTrue(mc.compare([_pair(x=allowed)])["ok"])

    def test_error_reports_index_of_late_pair(self):
        pairs = [_pair(group=f"g{i}") for i in range(5)]
        pairs[3][1]["x"]["riders"] = "4"
        self.assertRejected(pairs, "pair 3 mirror")


class RandomisedTest(unittest.TestCase):
    """Synthetic mirrors with planted drift; expectations derived independently."""

    def _run(self, seed):
        rng = random.Random(seed)
        actions = ["front", "raid", "withdraw", "wall", "scout"]
        pairs, expect, gaps, bad = [], dict.fromkeys(mc.KINDS, 0), {}, set()
        for i in range(rng.randint(20, 60)):
            group = f"g{rng.randrange(8)}"
            legal = rng.sample(actions, rng.randint(2, 5))
            a = _row(group=group, x={"riders": rng.randint(-5, 9), "spears": rng.randint(0, 9)},
                     legal=legal, label=rng.choice(legal))
            b = deepcopy(a)
            kind = rng.choice(["none", "none", "feature", "order", "set", "label"])
            if kind == "feature":
                delta = rng.choice([-3, -1, 2, 7])
                b["x"]["spears"] += delta
                expect["feature_mismatch"] += 1
                gaps["spears"] = max(gaps.get("spears", 0), abs(delta))
            elif kind == "order":
                b["legal"] = list(reversed(legal))
                expect["legal_order_only"] += 1
            elif kind == "set":
                b["legal"] = legal + [f"extra{i}"]
                expect["legal_set_mismatch"] += 1
            elif kind == "label":
                b["label"] = next(x for x in legal if x != a["label"])
                expect["label_mismatch"] += 1
                expect["same_observation_label_mismatch"] += 1
            if kind != "none":
                bad.add(group)
            pairs.append((a, b))
        return pairs, expect, gaps, bad

    def test_planted_drift_recovered_over_seeds(self):
        for seed in range(25):
            with self.subTest(seed=seed):
                pairs, expect, gaps, bad = self._run(seed)
                result = mc.compare(pairs)
                self.assertEqual(result["duplicate_pairs"], 0)
                self.assertEqual(result["counts"], expect)
                self.assertEqual(result["ok"], not any(expect.values()))
                self.assertEqual(result["anomalous_groups"], len(bad))
                diff = result["topics"]["knight"]["feature_diff"]
                self.assertEqual({k: v["max_abs"] for k, v in diff.items()}, gaps)
                swapped = mc.compare((b, a) for a, b in pairs)
                self.assertEqual(swapped["counts"], expect)
                doubled = mc.compare(pairs + [(deepcopy(a), deepcopy(b)) for a, b in pairs])
                self.assertEqual(doubled["counts"], expect)
                self.assertEqual(doubled["duplicate_pairs"], len(pairs))


if __name__ == "__main__":
    unittest.main()
