"""Offline synthetic tests for training.apprentice.quota. No external files or models."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import unittest

from tools.teacher_schedule import GOODS, Point, unique_fixed
from training.apprentice import quota as q


FORBIDDEN_FEATURE_KEYS = {
    "group",
    "map",
    "seed",
    "seat",
    "seat_id",
    "player",
    "object_id",
    "unit_id",
    "label",
    "action",
    "target",
    "next",
    "order",
    "plan",
    "book",
    "civ",
}


def assert_row_contract(case: unittest.TestCase, row: dict[str, object]) -> None:
    case.assertEqual(set(row.keys()), set(q.ROW_KEYS))
    case.assertEqual(len(row), 5)
    case.assertEqual(row["topic"], "quota")
    case.assertIs(type(row["topic"]), str)
    case.assertIs(type(row["group"]), str)
    case.assertTrue(row["group"])

    x = row["x"]
    case.assertIsInstance(x, dict)
    case.assertEqual(tuple(x.keys()), q.FEATURE_KEYS)
    case.assertTrue(FORBIDDEN_FEATURE_KEYS.isdisjoint(x.keys()))
    for key, value in x.items():
        case.assertIs(type(key), str)
        case.assertTrue(key)
        case.assertIs(type(value), int)

    legal = row["legal"]
    case.assertIsInstance(legal, list)
    case.assertEqual(legal, list(q.ACTIONS))
    case.assertEqual(len(legal), len(set(legal)))
    case.assertTrue(all(type(a) is str and bool(a) for a in legal))

    label = row["label"]
    case.assertIs(type(label), str)
    case.assertIn(label, legal)


class ApprenticeQuotaTests(unittest.TestCase):
    def test_namespace_package_has_no_init_file(self) -> None:
        pkg_dir = Path(q.__file__).resolve().parent
        self.assertEqual(pkg_dir.name, "apprentice")
        self.assertFalse((pkg_dir / "__init__.py").exists())

    def test_single_villager_all_resources_and_ages(self) -> None:
        for age_status in (0, 100, 200, 300):
            age = 1 + age_status // 100
            for idx, good in enumerate(GOODS):
                # Point positional order is (villagers, age_status, food, wood, stone, gold, unallocated).
                counts = {"food": 0, "wood": 0, "stone": 0, "gold": 0}
                counts[good] = 1
                point = Point(1, age_status, counts["food"], counts["wood"], counts["stone"], counts["gold"], 0)
                with self.subTest(age=age, good=good, idx=idx):
                    emitted = q.rows([point])
                    self.assertEqual(len(emitted), 1)
                    row = emitted[0]
                    assert_row_contract(self, row)
                    self.assertEqual(row["group"], f"age{age}-v1")
                    self.assertEqual(row["label"], good)
                    self.assertEqual(row["x"]["age"], age)
                    self.assertEqual(row["x"]["villagers"], 1)
                    self.assertEqual(row["x"]["assigned"], 0)
                    self.assertEqual(row["x"]["remaining"], 1)
                    self.assertEqual(row["x"]["progress_pm"], 0)
                    for g in GOODS:
                        self.assertEqual(row["x"][g], 0)
                        self.assertEqual(row["x"][f"{g}_pm"], 0)

                    rolled = q.rollout(age, 1, lambda x, legal, chosen=good: chosen)
                    self.assertEqual(rolled, point.fixed())

    def test_stone_and_gold_are_read_by_name_not_point_position(self) -> None:
        # Point(V, A, F, W, S, G, U) -> stone=4, gold=1
        point = Point(8, 200, 2, 1, 4, 1, 0)
        emitted = q.rows([point])
        self.assertEqual(len(emitted), 8)
        counts = Counter(r["label"] for r in emitted)
        self.assertEqual(counts, Counter({"food": 2, "wood": 1, "gold": 1, "stone": 4}))
        self.assertEqual(dict(counts), point.fixed())

    def test_conservation_balanced_prefix_and_exact_rollout_replay(self) -> None:
        points = [
            Point(7, 0, 5, 2, 0, 0, 0),
            Point(12, 100, 5, 4, 1, 2, 0),
            Point(35, 200, 14, 10, 4, 7, 0),
            Point(120, 300, 45, 35, 10, 30, 0),
        ]
        for point in points:
            age = 1 + point.age_status // 100
            target = point.fixed()
            emitted = q.rows([point])
            self.assertEqual(len(emitted), point.villagers)

            # Verify fresh legal lists and exact step-by-step transition conservation.
            self.assertEqual(len({id(r["legal"]) for r in emitted}), len(emitted))
            state = q.initial(age, point.villagers)
            lookup: dict[tuple[tuple[str, int], ...], str] = {}
            for step, row in enumerate(emitted):
                assert_row_contract(self, row)
                self.assertEqual(row["group"], q.group_id(age, point.villagers))
                self.assertEqual(row["x"], q.features(state))
                key = tuple(row["x"].items())
                self.assertNotIn(key, lookup)
                lookup[key] = row["label"]
                state = q.advance(state, row["label"])
                self.assertEqual(state.assigned, step + 1)
                self.assertEqual(state.remaining, point.villagers - step - 1)
                # Proven prefix upper bound: c_r <= ceil((step + 1) * T_r / V).
                for good in GOODS:
                    hi = ((step + 1) * target[good] + point.villagers - 1) // point.villagers
                    self.assertLessEqual(state.counts()[good], hi)
                    self.assertLessEqual(state.counts()[good], target[good])
            self.assertTrue(state.done)
            self.assertEqual(state.counts(), target)

            # Replaying via rollout using ONLY observable (x, legal) reproduces the exact quota.
            replayed = q.rollout(age, point.villagers, lambda x, legal, m=lookup: m[tuple(x.items())])
            self.assertEqual(replayed, target)

    def test_conflicting_plans_share_group_and_preserve_ambiguity(self) -> None:
        plan_a = Point(10, 0, 8, 2, 0, 0, 0)
        plan_b = Point(10, 0, 2, 8, 0, 0, 0)
        plan_c = Point(10, 0, 3, 3, 2, 2, 0)
        emitted = q.rows([plan_a, plan_b, plan_c])
        self.assertEqual(len(emitted), 30)
        groups = {r["group"] for r in emitted}
        self.assertEqual(groups, {"age1-v10"})

        # Step 0 has identical observable x across all three conflicting plans, but differing labels.
        step0 = [r for r in emitted if r["x"]["assigned"] == 0]
        self.assertEqual(len(step0), 3)
        self.assertEqual(step0[0]["x"], step0[1]["x"])
        self.assertEqual(step0[1]["x"], step0[2]["x"])
        self.assertEqual(step0[0]["legal"], list(q.ACTIONS))
        self.assertEqual({r["label"] for r in step0}, {"food", "wood"})

        # Whole-group splitting keeps all conflicting rows on one side of any split.
        other = Point(10, 100, 5, 5, 0, 0, 0)
        combined = q.rows([plan_a, plan_b, other])
        by_group: dict[str, list[dict[str, object]]] = {}
        for row in combined:
            by_group.setdefault(str(row["group"]), []).append(row)
        self.assertEqual(set(by_group), {"age1-v10", "age2-v10"})
        self.assertEqual(len(by_group["age1-v10"]), 20)
        self.assertEqual(len(by_group["age2-v10"]), 10)

    def test_duplicate_points_deduplicate_and_match_unique_fixed(self) -> None:
        p1 = Point(6, 0, 4, 2, 0, 0, 0)
        p2 = Point(6, 0, 3, 3, 0, 0, 0)
        p3 = Point(12, 100, 6, 4, 0, 2, 0)
        self.assertEqual(q.rows([p1, p1]), q.rows([p1]))
        self.assertEqual(q.rows([p3, p2, p1, p2]), q.rows([p1, p2, p3]))

        synthetic_books = {
            "plan_one": {"points": (Point(0, 0, 0, 0, 0, 0, 0), p1, Point(9, 50, 5, 4, 0, 0, 0), p3)},
            "plan_two": {"points": (p1, p2, Point(12, 100, 4, 4, 0, 2, 2))},
        }
        fixed = unique_fixed(synthetic_books)
        self.assertEqual(fixed, [p2, p1, p3])
        from_unique = q.rows(fixed)
        from_gen = q.rows(p for p in (p3, p1, p2, p1))
        self.assertEqual(from_unique, from_gen)
        self.assertEqual(len(from_unique), 6 + 6 + 12)

    def test_rollout_inference_isolation_partial_start_and_mutation_safety(self) -> None:
        seen_inputs: list[tuple[dict[str, int], list[str]]] = []

        def mutating_round_robin(x: dict[str, int], legal: list[str]) -> str:
            seen_inputs.append((dict(x), list(legal)))
            chosen = legal[x["assigned"] % len(legal)]
            # Adversarial mutation of received containers must not affect rollout state.
            x["villagers"] = -999
            x["target"] = 123
            legal.clear()
            legal.append("invalid")
            return chosen

        final = q.rollout(2, 9, mutating_round_robin)
        self.assertEqual(final, {"food": 3, "wood": 2, "gold": 2, "stone": 2})
        self.assertEqual(sum(final.values()), 9)
        self.assertEqual(len(seen_inputs), 9)
        for step, (x, legal) in enumerate(seen_inputs):
            self.assertEqual(tuple(x.keys()), q.FEATURE_KEYS)
            self.assertEqual(x["assigned"], step)
            self.assertEqual(x["remaining"], 9 - step)
            self.assertEqual(legal, list(q.ACTIONS))

        # Partial starting assignment rolls out only remaining villagers.
        calls = 0

        def always_gold(x: dict[str, int], legal: list[str]) -> str:
            nonlocal calls
            calls += 1
            return "gold"

        partial = q.rollout(3, 10, always_gold, assigned={"food": 4, "wood": 3})
        self.assertEqual(calls, 3)
        self.assertEqual(partial, {"food": 4, "wood": 3, "gold": 3, "stone": 0})

        # Already complete assignment invokes policy 0 times and preserves exact counts.
        done = q.rollout(4, 5, lambda x, legal: self.fail("should not call policy"), assigned={"stone": 5})
        self.assertEqual(done, {"food": 0, "wood": 0, "gold": 0, "stone": 5})

    def test_state_and_features_are_independent_of_assignment_order(self) -> None:
        start = q.initial(2, 6)
        path_a = q.advance(q.advance(q.advance(start, "food"), "wood"), "gold")
        path_b = q.advance(q.advance(q.advance(start, "gold"), "food"), "wood")
        self.assertEqual(path_a, path_b)
        self.assertEqual(q.features(path_a), q.features(path_b))
        self.assertEqual(q.legal_actions(path_a), q.legal_actions(path_b))

    def test_empty_and_boundary_inputs(self) -> None:
        self.assertEqual(q.rows([]), [])
        self.assertEqual(q.rows(()), [])
        self.assertEqual(q.legal_actions(q.State(1, 3, food=3)), [])

        # All villagers on a single resource still keeps all 4 actions legal at every step.
        all_stone = Point(5, 300, 0, 0, 5, 0, 0)
        emitted = q.rows([all_stone])
        self.assertEqual(len(emitted), 5)
        self.assertTrue(all(r["legal"] == list(q.ACTIONS) for r in emitted))
        self.assertTrue(all(r["label"] == "stone" for r in emitted))

    def test_negative_and_invalid_inputs_are_rejected(self) -> None:
        # Non-fixed Points from teacher_schedule.
        for bad_point in (
            Point(0, 0, 0, 0, 0, 0, 0),        # origin
            Point(7, 35, 2, 1, 3, 1, 0),       # transition
            Point(7, 100, 1, 2, 1, 1, 2),      # requires_allocator
        ):
            with self.subTest(bad_point=bad_point):
                self.assertRaises(ValueError, q.rows, [bad_point])

        # Wrong container or element types for rows().
        for bad_points in ("quota", b"quota", {"points": []}, [None], [{"food": 1}], [(1, 0, 1, 0, 0, 0, 0)]):
            with self.subTest(bad_points=bad_points):
                self.assertRaises(ValueError, q.rows, bad_points)

        # Invalid State / initial / group_id arguments (including bool masquerading as int).
        for kwargs in (
            dict(age=0, villagers=1),
            dict(age=5, villagers=1),
            dict(age=True, villagers=1),
            dict(age=1, villagers=0),
            dict(age=1, villagers=-2),
            dict(age=1, villagers=True),
            dict(age=1, villagers=5.0),
            dict(age=1, villagers=3, food=-1),
            dict(age=1, villagers=3, wood=True),
            dict(age=1, villagers=3, food=2, wood=2),
        ):
            with self.subTest(state_kwargs=kwargs):
                self.assertRaises(ValueError, q.State, **kwargs)

        self.assertRaises(ValueError, q.initial, 1, 5, assigned="bad")
        self.assertRaises(ValueError, q.initial, 1, 5, assigned={"unallocated": 1})
        self.assertRaises(ValueError, q.initial, 1, 5, assigned={"food": -1})
        self.assertRaises(ValueError, q.initial, 1, 5, assigned={"food": True})
        self.assertRaises(ValueError, q.initial, 1, 5, assigned={"food": 6})
        self.assertRaises(ValueError, q.group_id, 0, 5)
        self.assertRaises(ValueError, q.group_id, 1, 0)

        # Invalid advance() and rollout() calls.
        start = q.initial(1, 2)
        done = q.State(1, 2, food=2)
        self.assertRaises(ValueError, q.advance, "not-a-state", "food")
        self.assertRaises(ValueError, q.advance, done, "food")
        for bad_action in ("", "unallocated", "FISH", None, 0, True):
            self.assertRaises(ValueError, q.advance, start, bad_action)
            self.assertRaises(ValueError, q.rollout, 1, 2, lambda x, legal, a=bad_action: a)
        self.assertRaises(ValueError, q.rollout, 1, 2, "not-callable")
        self.assertRaises(ValueError, q.features, "not-a-state")
        self.assertRaises(ValueError, q.legal_actions, "not-a-state")

    def test_multiseed_random_synthetic_quotas_conserve_and_satisfy_bounds(self) -> None:
        total_points = 0
        for seed in (7, 19, 42, 101, 2026):
            rng = random.Random(seed)
            batch: list[Point] = []
            for _ in range(25):
                age_status = rng.choice((0, 100, 200, 300))
                villagers = rng.randint(1, 80)
                cuts = sorted(rng.randint(0, villagers) for _ in range(3))
                f, w, g, s = cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], villagers - cuts[2]
                # Point takes (V, A, F, W, S, G, U).
                batch.append(Point(villagers, age_status, f, w, s, g, 0))
            unique = sorted(
                set(batch),
                key=lambda p: (p.age_status, p.villagers, *(p.fixed()[k] for k in GOODS)),
            )
            emitted = q.rows(batch)
            self.assertEqual(len(emitted), sum(p.villagers for p in unique))
            offset = 0
            for point in unique:
                chunk = emitted[offset : offset + point.villagers]
                offset += point.villagers
                age = 1 + point.age_status // 100
                target = point.fixed()
                expected_group = q.group_id(age, point.villagers)
                state = q.initial(age, point.villagers)
                for step, row in enumerate(chunk):
                    assert_row_contract(self, row)
                    self.assertEqual(row["group"], expected_group)
                    self.assertEqual(row["x"], q.features(state))
                    state = q.advance(state, row["label"])
                    for good in GOODS:
                        hi = ((step + 1) * target[good] + point.villagers - 1) // point.villagers
                        self.assertLessEqual(state.counts()[good], hi)
                        self.assertLessEqual(state.counts()[good], target[good])
                self.assertTrue(state.done)
                self.assertEqual(state.counts(), target)
                total_points += 1
        self.assertGreaterEqual(total_points, 100)


if __name__ == "__main__":
    unittest.main()
