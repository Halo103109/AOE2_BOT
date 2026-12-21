"""Offline synthetic tests for training.apprentice.ambiguity."""
from __future__ import annotations

from copy import deepcopy
from enum import IntEnum
from fractions import Fraction
import itertools
import json
from pathlib import Path
import random
import unittest

import training.apprentice
from tools.teacher_schedule import Point
from training.apprentice import ambiguity, quota


class _CustomInt(int):
    pass


class _EnumInt(IntEnum):
    ONE = 1


class _CustomStr(str):
    pass


class _CustomList(list):
    pass


class _CustomDict(dict):
    pass


_UNSET = object()


def _row(
    topic: object = "knight",
    group: object = "g1",
    x: object = _UNSET,
    legal: object = _UNSET,
    label: object = "raid",
) -> dict:
    return {
        "topic": topic,
        "group": group,
        "x": {"riders": 4, "spears": 0} if x is _UNSET else x,
        "legal": ["raid", "withdraw"] if legal is _UNSET else legal,
        "label": label,
    }


def _assert_json_roundtrip(test: unittest.TestCase, report: dict) -> dict:
    encoded = json.dumps(report, allow_nan=False, sort_keys=True)
    decoded = json.loads(encoded)
    test.assertEqual(decoded, report)
    return report


def _brute_force_ceilings(rows: list[dict]) -> tuple[float, float]:
    """Enumerate every deterministic f(x, ordered legal) -> legal action on one topic."""
    group_sizes: dict[str, int] = {}
    state_legals: dict[tuple, tuple[str, ...]] = {}
    parsed: list[tuple[tuple, str, str]] = []
    for r in rows:
        skey = (tuple(sorted(r["x"].items())), tuple(r["legal"]))
        state_legals[skey] = tuple(r["legal"])
        group_sizes[r["group"]] = group_sizes.get(r["group"], 0) + 1
        parsed.append((skey, r["group"], r["label"]))

    ordered_states = list(state_legals)
    n_rows = len(parsed)
    n_groups = len(group_sizes)
    best_dec = Fraction(0)
    best_grp = Fraction(0)
    for choice in itertools.product(*(state_legals[s] for s in ordered_states)):
        policy = dict(zip(ordered_states, choice))
        dec_hits = 0
        grp_hits = Fraction(0)
        for skey, grp, lbl in parsed:
            if policy[skey] == lbl:
                dec_hits += 1
                grp_hits += Fraction(1, group_sizes[grp])
        dec_acc = Fraction(dec_hits, n_rows)
        grp_acc = grp_hits / n_groups
        if dec_acc > best_dec:
            best_dec = dec_acc
        if grp_acc > best_grp:
            best_grp = grp_acc
    return float(best_dec), float(best_grp)


class NamespaceAndContractTests(unittest.TestCase):
    def test_namespace_package_has_no_init(self):
        root = Path(__file__).resolve().parents[1] / "training" / "apprentice"
        self.assertFalse((root / "__init__.py").exists())
        self.assertIsNone(getattr(training.apprentice, "__file__", None))

    def test_read_only_and_json_roundtrip(self):
        rows = [
            _row("knight", "g1", {"riders": 4, "spears": 1}, ["raid", "withdraw"], "raid"),
            _row("knight", "g2", {"spears": 1, "riders": 4}, ["raid", "withdraw"], "withdraw"),
        ]
        snapshot = deepcopy(rows)
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        self.assertEqual(rows, snapshot)
        self.assertEqual(report["schema"], ambiguity.SCHEMA)
        self.assertEqual(report["max_examples"], ambiguity.DEFAULT_MAX_EXAMPLES)

        topic = report["topics"]["knight"]
        self.assertEqual(len(topic["conflict_examples"]), 1)
        example = topic["conflict_examples"][0]
        self.assertEqual(set(example), {"state_sha256", "label_counts"})
        self.assertEqual(len(example["state_sha256"]), 64)
        self.assertTrue(all(ch in "0123456789abcdef" for ch in example["state_sha256"]))
        self.assertEqual(
            example["state_sha256"],
            ambiguity.state_sha256({"riders": 4, "spears": 1}, ["raid", "withdraw"]),
        )
        self.assertEqual(example["label_counts"], {"raid": 1, "withdraw": 1})


class DuplicateAndCounterexampleTests(unittest.TestCase):
    def test_natural_duplicates_without_conflict(self):
        rows = [
            _row("worker", "g1", {"food": 100, "wood": 50}, ["food", "wood"], "food"),
            _row("worker", "g1", {"food": 100, "wood": 50}, ["food", "wood"], "food"),
            _row("worker", "g2", {"wood": 50, "food": 100}, ["food", "wood"], "food"),
            _row("worker", "g2", {"food": 200, "wood": 10}, ["food", "wood"], "wood"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["worker"]
        self.assertEqual(t["features"], ["food", "wood"])
        self.assertEqual(t["decisions"], 4)
        self.assertEqual(t["groups"], 2)
        self.assertEqual(t["states"], 2)
        self.assertEqual(t["repeated_states"], 1)
        self.assertEqual(t["conflicting_states"], 0)
        self.assertEqual(t["conflicting_decisions"], 0)
        self.assertEqual(t["max_decision_accuracy"], 1.0)
        self.assertEqual(t["max_group_accuracy"], 1.0)
        self.assertEqual(t["conflict_examples"], [])

    def test_single_row_single_legal(self):
        rows = [_row("only", "g1", {"k": 0}, ["stay"], "stay")]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["only"]
        self.assertEqual(t["decisions"], 1)
        self.assertEqual(t["groups"], 1)
        self.assertEqual(t["states"], 1)
        self.assertEqual(t["repeated_states"], 0)
        self.assertEqual(t["conflicting_states"], 0)
        self.assertEqual(t["conflicting_decisions"], 0)
        self.assertEqual(t["max_decision_accuracy"], 1.0)
        self.assertEqual(t["max_group_accuracy"], 1.0)
        self.assertEqual(t["conflict_examples"], [])

    def test_group_is_not_model_input_cross_group_conflict(self):
        rows = [
            _row("knight", "match_a", {"riders": 4, "spears": 2}, ["raid", "withdraw"], "raid"),
            _row("knight", "match_b", {"riders": 4, "spears": 2}, ["raid", "withdraw"], "withdraw"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["knight"]
        self.assertEqual(t["states"], 1)
        self.assertEqual(t["repeated_states"], 1)
        self.assertEqual(t["conflicting_states"], 1)
        self.assertEqual(t["conflicting_decisions"], 2)
        self.assertEqual(t["max_decision_accuracy"], 0.5)
        self.assertEqual(t["max_group_accuracy"], 0.5)

    def test_within_group_conflict_and_three_way_labels(self):
        rows = [
            _row("tactics", "g1", {"hp": 50}, ["hold", "push", "retreat"], "hold"),
            _row("tactics", "g1", {"hp": 50}, ["hold", "push", "retreat"], "hold"),
            _row("tactics", "g1", {"hp": 50}, ["hold", "push", "retreat"], "push"),
            _row("tactics", "g1", {"hp": 50}, ["hold", "push", "retreat"], "push"),
            _row("tactics", "g1", {"hp": 50}, ["hold", "push", "retreat"], "retreat"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["tactics"]
        self.assertEqual(t["decisions"], 5)
        self.assertEqual(t["groups"], 1)
        self.assertEqual(t["states"], 1)
        self.assertEqual(t["repeated_states"], 1)
        self.assertEqual(t["conflicting_states"], 1)
        self.assertEqual(t["conflicting_decisions"], 5)
        self.assertEqual(t["max_decision_accuracy"], 0.4)
        self.assertEqual(t["max_group_accuracy"], 0.4)
        self.assertEqual(
            t["conflict_examples"],
            [
                {
                    "state_sha256": ambiguity.state_sha256({"hp": 50}, ["hold", "push", "retreat"]),
                    "label_counts": {"hold": 2, "push": 2, "retreat": 1},
                }
            ],
        )

    def test_ordered_legal_distinguishes_states_while_x_key_order_does_not(self):
        rows = [
            _row("nav", "g1", {"a": 1, "b": 2}, ["east", "west"], "east"),
            _row("nav", "g2", {"b": 2, "a": 1}, ["west", "east"], "west"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["nav"]
        self.assertEqual(t["states"], 2)
        self.assertEqual(t["repeated_states"], 0)
        self.assertEqual(t["conflicting_states"], 0)
        self.assertEqual(t["conflicting_decisions"], 0)
        self.assertEqual(t["max_decision_accuracy"], 1.0)
        self.assertEqual(t["max_group_accuracy"], 1.0)
        self.assertEqual(
            ambiguity.state_sha256({"a": 1, "b": 2}, ["east", "west"]),
            ambiguity.state_sha256({"b": 2, "a": 1}, ["east", "west"]),
        )
        self.assertNotEqual(
            ambiguity.state_sha256({"a": 1, "b": 2}, ["east", "west"]),
            ambiguity.state_sha256({"a": 1, "b": 2}, ["west", "east"]),
        )

    def test_negative_large_ints_and_unicode_strings(self):
        x = {"差值": -10**18, "上限": 10**18, "零": 0}
        legal = ["前进", "撤退"]
        rows = [
            _row("骑兵", "局-1", x, legal, "前进"),
            _row("骑兵", "局-2", dict(reversed(list(x.items()))), legal, "撤退"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["骑兵"]
        self.assertEqual(t["conflicting_states"], 1)
        self.assertEqual(t["conflict_examples"][0]["state_sha256"], ambiguity.state_sha256(x, legal))
        self.assertEqual(t["conflict_examples"][0]["label_counts"], {"前进": 1, "撤退": 1})

    def test_compatible_with_quota_multi_plan_ambiguity(self):
        p1 = Point(villagers=4, age_status=0, food=3, wood=1, stone=0, gold=0, unallocated=0)
        p2 = Point(villagers=4, age_status=0, food=1, wood=3, stone=0, gold=0, unallocated=0)
        rows = quota.rows([p1, p2])
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["quota"]
        self.assertEqual(t["decisions"], 8)
        self.assertEqual(t["groups"], 1)
        self.assertGreaterEqual(t["conflicting_states"], 1)
        self.assertLess(t["max_decision_accuracy"], 1.0)
        self.assertEqual(t["max_decision_accuracy"], t["max_group_accuracy"])


class WeightingCeilingDifferenceTests(unittest.TestCase):
    def test_decision_ceiling_higher_and_optimal_action_flips_under_group_weight(self):
        # g_big has 10 rows at S0 labeled "raid" (group weight 10/10 = 1).
        # g_s1 and g_s2 each have 1 row at S0 labeled "withdraw" (group weight 1 + 1 = 2).
        # Best decision-weighted classifier picks "raid": 10/12 = 5/6.
        # Best group-weighted classifier picks "withdraw": (0 + 1 + 1) / 3 = 2/3
        # (whereas evaluating "raid" on groups would only score 1/3!).
        s0 = {"riders": 4, "spears": 1}
        rows = [
            *(_row("knight", "g_big", s0, ["raid", "withdraw"], "raid") for _ in range(10)),
            _row("knight", "g_s1", s0, ["raid", "withdraw"], "withdraw"),
            _row("knight", "g_s2", s0, ["raid", "withdraw"], "withdraw"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["knight"]
        self.assertEqual(t["decisions"], 12)
        self.assertEqual(t["groups"], 3)
        self.assertEqual(t["states"], 1)
        self.assertEqual(t["repeated_states"], 1)
        self.assertEqual(t["conflicting_states"], 1)
        self.assertEqual(t["conflicting_decisions"], 12)
        self.assertEqual(t["max_decision_accuracy"], float(Fraction(10, 12)))
        self.assertEqual(t["max_group_accuracy"], float(Fraction(2, 3)))
        self.assertGreater(t["max_decision_accuracy"], t["max_group_accuracy"])
        self.assertEqual(
            (t["max_decision_accuracy"], t["max_group_accuracy"]),
            _brute_force_ceilings(rows),
        )

    def test_group_ceiling_higher_than_decision_ceiling(self):
        # g_big has 10 conflicting rows at S0 (5 "a", 5 "b") -> accuracy 0.5 on g_big.
        # g_s1 and g_s2 each have 1 pure row at distinct states S1, S2 -> accuracy 1.0 each.
        # Decision ceiling: (5 + 1 + 1) / 12 = 7/12.
        # Group ceiling: (0.5 + 1.0 + 1.0) / 3 = 5/6.
        rows = [
            *(_row("eco", "g_big", {"v": 0}, ["a", "b"], "a") for _ in range(5)),
            *(_row("eco", "g_big", {"v": 0}, ["a", "b"], "b") for _ in range(5)),
            _row("eco", "g_s1", {"v": 1}, ["a", "b"], "a"),
            _row("eco", "g_s2", {"v": 2}, ["a", "b"], "a"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        t = report["topics"]["eco"]
        self.assertEqual(t["states"], 3)
        self.assertEqual(t["repeated_states"], 1)
        self.assertEqual(t["conflicting_states"], 1)
        self.assertEqual(t["conflicting_decisions"], 10)
        self.assertEqual(t["max_decision_accuracy"], float(Fraction(7, 12)))
        self.assertEqual(t["max_group_accuracy"], float(Fraction(5, 6)))
        self.assertGreater(t["max_group_accuracy"], t["max_decision_accuracy"])
        self.assertEqual(
            (t["max_decision_accuracy"], t["max_group_accuracy"]),
            _brute_force_ceilings(rows),
        )

    def test_equal_group_sizes_make_both_ceilings_identical(self):
        rows = [
            _row("t", "g1", {"k": 1}, ["a", "b"], "a"),
            _row("t", "g1", {"k": 2}, ["a", "b"], "b"),
            _row("t", "g2", {"k": 1}, ["a", "b"], "b"),
            _row("t", "g2", {"k": 2}, ["a", "b"], "b"),
            _row("t", "g3", {"k": 1}, ["a", "b"], "a"),
            _row("t", "g3", {"k": 3}, ["a", "b"], "a"),
        ]
        t = ambiguity.audit(rows)["topics"]["t"]
        self.assertEqual(t["max_decision_accuracy"], float(Fraction(5, 6)))
        self.assertEqual(t["max_group_accuracy"], float(Fraction(5, 6)))

    def test_uniform_duplication_of_one_group_keeps_group_ceiling_invariant(self):
        base = [
            _row("t", "g1", {"k": 1}, ["a", "b"], "a"),
            _row("t", "g1", {"k": 2}, ["a", "b"], "a"),
            _row("t", "g2", {"k": 1}, ["a", "b"], "b"),
        ]
        replicated = [
            *(deepcopy(r) for _ in range(5) for r in base if r["group"] == "g1"),
            *(deepcopy(r) for r in base if r["group"] == "g2"),
        ]
        rep_base = ambiguity.audit(base)["topics"]["t"]
        rep_dup = ambiguity.audit(replicated)["topics"]["t"]
        self.assertEqual(rep_base["max_group_accuracy"], rep_dup["max_group_accuracy"])
        self.assertNotEqual(rep_base["max_decision_accuracy"], rep_dup["max_decision_accuracy"])
        self.assertEqual(
            (rep_dup["max_decision_accuracy"], rep_dup["max_group_accuracy"]),
            _brute_force_ceilings(replicated),
        )

    def test_brute_force_oracle_crosscheck_across_seeds(self):
        states_pool = [
            ({"f1": 0, "f2": 0}, ["a", "b", "c"]),
            ({"f1": 0, "f2": 1}, ["a", "b", "c"]),
            ({"f1": 1, "f2": 0}, ["b", "a"]),
            ({"f1": 1, "f2": 0}, ["a", "b"]),
        ]
        for seed in range(25):
            rng = random.Random(1000 + seed)
            n_groups = rng.randint(1, 6)
            rows = []
            for g in range(n_groups):
                count = rng.randint(1, 8)
                for _ in range(count):
                    x, legal = rng.choice(states_pool)
                    # Permute x key order randomly to mix dict ordering too.
                    items = list(x.items())
                    rng.shuffle(items)
                    rows.append(
                        _row(
                            topic="oracle",
                            group=f"g{g}",
                            x=dict(items),
                            legal=list(legal),
                            label=rng.choice(legal),
                        )
                    )
            expected_dec, expected_grp = _brute_force_ceilings(rows)
            t = ambiguity.audit(rows)["topics"]["oracle"]
            self.assertEqual(t["max_decision_accuracy"], expected_dec, f"seed={seed}")
            self.assertEqual(t["max_group_accuracy"], expected_grp, f"seed={seed}")


class TopicSeparationAndInvarianceTests(unittest.TestCase):
    def test_topics_are_separated_for_states_schemas_and_group_weights(self):
        # Shared group "m1" has 10 rows in topic_a and 1 row in topic_b;
        # shared (x, ordered legal) has opposite labels across topics -> zero conflict in topic_b.
        rows = [
            *(_row("topic_a", "m1", {"k": 1}, ["go", "stay"], "go") for _ in range(10)),
            _row("topic_a", "m2", {"k": 1}, ["go", "stay"], "stay"),
            _row("topic_b", "m1", {"k": 1}, ["go", "stay"], "stay"),
            _row("topic_c", "m1", {"food": 50, "wood": 80}, ["food", "wood"], "wood"),
        ]
        report = _assert_json_roundtrip(self, ambiguity.audit(rows))
        self.assertEqual(list(report["topics"]), ["topic_a", "topic_b", "topic_c"])

        ta = report["topics"]["topic_a"]
        self.assertEqual(ta["decisions"], 11)
        self.assertEqual(ta["groups"], 2)
        self.assertEqual(ta["conflicting_states"], 1)
        self.assertEqual(ta["max_decision_accuracy"], float(Fraction(10, 11)))
        # In topic_a, m1 has 10 rows (weight 10/10=1), m2 has 1 row (weight 1/1=1) -> max = 1/2.
        # If topic_b's row had leaked into m1's size, m1 would have size 11 and ceiling would be wrong!
        self.assertEqual(ta["max_group_accuracy"], 0.5)

        tb = report["topics"]["topic_b"]
        self.assertEqual(tb["decisions"], 1)
        self.assertEqual(tb["groups"], 1)
        self.assertEqual(tb["conflicting_states"], 0)
        self.assertEqual(tb["max_decision_accuracy"], 1.0)
        self.assertEqual(tb["max_group_accuracy"], 1.0)
        self.assertEqual(tb["conflict_examples"], [])

        tc = report["topics"]["topic_c"]
        self.assertEqual(tc["features"], ["food", "wood"])
        self.assertEqual(tc["conflicting_states"], 0)

    def test_row_order_dict_key_order_and_group_rename_invariance(self):
        base = [
            _row("a", "g1", {"x1": 1, "x2": 2, "x3": 3}, ["act1", "act2", "act3"], "act1"),
            _row("a", "g1", {"x1": 1, "x2": 2, "x3": 3}, ["act1", "act2", "act3"], "act2"),
            _row("a", "g2", {"x1": 1, "x2": 2, "x3": 3}, ["act1", "act2", "act3"], "act3"),
            _row("a", "g2", {"x1": 9, "x2": 0, "x3": 1}, ["act1", "act2"], "act1"),
            _row("a", "g3", {"x1": 9, "x2": 0, "x3": 1}, ["act1", "act2"], "act2"),
            _row("b", "g1", {"hp": 10, "ap": 5}, ["hit", "run"], "hit"),
            _row("b", "g2", {"hp": 10, "ap": 5}, ["hit", "run"], "run"),
        ]
        baseline = json.dumps(ambiguity.audit(base), sort_keys=False, allow_nan=False)

        for seed in range(10):
            rng = random.Random(2000 + seed)
            groups = ["g1", "g2", "g3"]
            renamed = [f"ren_{seed}_{i}" for i in range(len(groups))]
            rng.shuffle(renamed)
            gmap = dict(zip(groups, renamed))

            transformed = []
            for r in base:
                x_items = list(r["x"].items())
                rng.shuffle(x_items)
                row_items = [
                    ("topic", r["topic"]),
                    ("group", gmap[r["group"]]),
                    ("x", dict(x_items)),
                    ("legal", list(r["legal"])),
                    ("label", r["label"]),
                ]
                rng.shuffle(row_items)
                transformed.append(dict(row_items))
            rng.shuffle(transformed)
            encoded = json.dumps(ambiguity.audit(transformed), sort_keys=False, allow_nan=False)
            self.assertEqual(encoded, baseline, f"seed={seed}")

    def test_conflict_examples_capping_and_deterministic_ranking(self):
        rows = []
        # Create 8 distinct conflicting states with varying severities:
        # s0: 5 "a", 4 "b" -> 4 unavoidable misses, 9 decisions
        # s1: 3 "a", 3 "b" -> 3 unavoidable misses, 6 decisions
        # s2..s7: 1 "a", 1 "b" -> 1 unavoidable miss, 2 decisions (tie-broken by sha256 asc)
        for _ in range(5):
            rows.append(_row("t", "g1", {"id_val": 0}, ["a", "b"], "a"))
        for _ in range(4):
            rows.append(_row("t", "g1", {"id_val": 0}, ["a", "b"], "b"))
        for _ in range(3):
            rows.append(_row("t", "g1", {"id_val": 1}, ["a", "b"], "a"))
            rows.append(_row("t", "g1", {"id_val": 1}, ["a", "b"], "b"))
        for k in range(2, 8):
            rows.append(_row("t", "g1", {"id_val": k}, ["a", "b"], "a"))
            rows.append(_row("t", "g1", {"id_val": k}, ["a", "b"], "b"))

        rep_default = ambiguity.audit(rows)
        t_def = rep_default["topics"]["t"]
        self.assertEqual(t_def["conflicting_states"], 8)
        self.assertEqual(len(t_def["conflict_examples"]), 5)
        self.assertEqual(
            t_def["conflict_examples"][0],
            {
                "state_sha256": ambiguity.state_sha256({"id_val": 0}, ["a", "b"]),
                "label_counts": {"a": 5, "b": 4},
            },
        )
        self.assertEqual(
            t_def["conflict_examples"][1],
            {
                "state_sha256": ambiguity.state_sha256({"id_val": 1}, ["a", "b"]),
                "label_counts": {"a": 3, "b": 3},
            },
        )
        # Remaining 3 examples must be the smallest 3 sha256 digests among id_val 2..7.
        tied_digests = sorted(ambiguity.state_sha256({"id_val": k}, ["a", "b"]) for k in range(2, 8))
        self.assertEqual(
            [e["state_sha256"] for e in t_def["conflict_examples"][2:]],
            tied_digests[:3],
        )

        rep_two = ambiguity.audit(rows, max_examples=2)
        self.assertEqual(len(rep_two["topics"]["t"]["conflict_examples"]), 2)
        self.assertEqual(rep_two["topics"]["t"]["conflict_examples"], t_def["conflict_examples"][:2])

        rep_zero = ambiguity.audit(rows, max_examples=0)
        self.assertEqual(rep_zero["topics"]["t"]["conflict_examples"], [])
        self.assertEqual(rep_zero["topics"]["t"]["conflicting_states"], 8)

    def test_ranking_tiebreak_by_distinct_label_count_and_many_group_sizes(self):
        # Two states with identical (misses=2, decisions=4):
        # s_3way has 3 distinct labels ({"a": 2, "b": 1, "c": 1}) -> ranked ahead of
        # s_2way which has 2 distinct labels ({"a": 2, "b": 2}).
        rows = [
            _row("t", "g1", {"k": 0}, ["a", "b", "c"], "a"),
            _row("t", "g1", {"k": 0}, ["a", "b", "c"], "a"),
            _row("t", "g1", {"k": 0}, ["a", "b", "c"], "b"),
            _row("t", "g1", {"k": 0}, ["a", "b", "c"], "c"),
            _row("t", "g2", {"k": 1}, ["a", "b", "c"], "a"),
            _row("t", "g2", {"k": 1}, ["a", "b", "c"], "a"),
            _row("t", "g2", {"k": 1}, ["a", "b", "c"], "b"),
            _row("t", "g2", {"k": 1}, ["a", "b", "c"], "b"),
        ]
        examples = ambiguity.audit(rows)["topics"]["t"]["conflict_examples"]
        self.assertEqual(
            [e["state_sha256"] for e in examples],
            [
                ambiguity.state_sha256({"k": 0}, ["a", "b", "c"]),
                ambiguity.state_sha256({"k": 1}, ["a", "b", "c"]),
            ],
        )

        # Many groups with distinct sizes 1..40 all sharing one conflicting state.
        many = []
        expected_w_a = Fraction(0)
        expected_w_b = Fraction(0)
        for m in range(1, 41):
            grp = f"g{m}"
            # Put 1 "a" and (m - 1) "b" rows when m >= 2, else 1 "a".
            many.append(_row("scale", grp, {"k": 7}, ["a", "b"], "a"))
            expected_w_a += Fraction(1, m)
            for _ in range(m - 1):
                many.append(_row("scale", grp, {"k": 7}, ["a", "b"], "b"))
            expected_w_b += Fraction(m - 1, m)
        rep = _assert_json_roundtrip(self, ambiguity.audit(many))
        t = rep["topics"]["scale"]
        total_decisions = 40 * 41 // 2
        self.assertEqual(t["decisions"], total_decisions)
        self.assertEqual(t["groups"], 40)
        self.assertEqual(t["max_decision_accuracy"], float(Fraction(total_decisions - 40, total_decisions)))
        self.assertEqual(t["max_group_accuracy"], float(max(expected_w_a, expected_w_b) / 40))


class StrictValidationTests(unittest.TestCase):
    def test_invalid_rows_container_and_max_examples(self):
        valid = [_row()]
        for bad_rows in (None, [], (), {}, "rows", (r for r in valid), _CustomList(valid)):
            with self.assertRaises(ValueError):
                ambiguity.audit(bad_rows)  # type: ignore[arg-type]

        for bad_cap in (-1, True, False, 1.0, "5", None, _CustomInt(2)):
            with self.assertRaises(ValueError):
                ambiguity.audit(valid, max_examples=bad_cap)  # type: ignore[arg-type]

    def test_invalid_row_structure_and_keys(self):
        valid = _row()
        bad_cases = [
            None,
            ["topic", "group", {}, ["a"], "a"],
            _CustomDict(valid),
            {k: v for k, v in valid.items() if k != "label"},
            {**valid, "extra": 1},
            {k: v for k, v in valid.items() if k != "group"} | {"split": "train"},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                ambiguity.audit([bad])  # type: ignore[list-item]
            # Also rejected when appearing after a valid row.
            with self.assertRaises(ValueError):
                ambiguity.audit([valid, bad])  # type: ignore[list-item]

    def test_invalid_text_fields(self):
        bad_texts = ("", "   ", " a", "a ", "\n", "a\tb", "a\x00b", "a\x7fb", None, 123, _CustomStr("a"))
        for bad in bad_texts:
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(topic=bad)])  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(group=bad)])  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(legal=[bad, "raid"], label="raid")])  # type: ignore[list-item]
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(x={bad: 1})])  # type: ignore[dict-item]
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(label=bad)])  # type: ignore[arg-type]

    def test_invalid_x_values_and_feature_schema(self):
        for bad_x in (None, {}, [], _CustomDict({"a": 1})):
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(x=bad_x)])  # type: ignore[arg-type]

        for bad_val in (True, False, 1.0, float("nan"), "1", None, _CustomInt(1), _EnumInt.ONE):
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(x={"riders": bad_val})])  # type: ignore[dict-item]

        # Inconsistent feature keys within the same topic must raise.
        with self.assertRaises(ValueError):
            ambiguity.audit([
                _row("knight", "g1", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "raid"),
                _row("knight", "g2", {"riders": 4}, ["raid", "withdraw"], "raid"),
            ])
        with self.assertRaises(ValueError):
            ambiguity.audit([
                _row("knight", "g1", {"riders": 4, "spears": 0}, ["raid", "withdraw"], "raid"),
                _row("knight", "g2", {"riders": 4, "pikes": 0}, ["raid", "withdraw"], "raid"),
            ])

    def test_invalid_legal_and_label(self):
        for bad_legal in (None, [], ("raid",), {"raid"}, "raid", _CustomList(["raid"])):
            with self.assertRaises(ValueError):
                ambiguity.audit([_row(legal=bad_legal, label="raid")])  # type: ignore[arg-type]

        # Duplicate action in legal.
        with self.assertRaises(ValueError):
            ambiguity.audit([_row(legal=["raid", "withdraw", "raid"], label="raid")])

        # Label not in legal.
        with self.assertRaises(ValueError):
            ambiguity.audit([_row(legal=["raid", "withdraw"], label="front")])

    def test_state_sha256_validation(self):
        with self.assertRaises(ValueError):
            ambiguity.state_sha256({}, ["a"])
        with self.assertRaises(ValueError):
            ambiguity.state_sha256({"a": True}, ["a"])  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            ambiguity.state_sha256({"a": 1}, [])
        with self.assertRaises(ValueError):
            ambiguity.state_sha256({"a": 1}, ["a", "a"])


if __name__ == "__main__":
    unittest.main()
