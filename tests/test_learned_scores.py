from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import re
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")
FORBIDDEN_OPS = {
    "defconst",
    "load",
    "load-random",
    "include",
    "up-jump-rule",
    "up-jump-direct",
    "up-jump-dynamic",
    "up-get-rule-id",
    "up-log-data",
    "chat-local-to-self",
    "chat-to-all",
    "chat-to-allies",
    "chat-to-enemies",
    "chat-to-player",
    "up-chat-data-to-self",
    "up-chat-data-to-all",
    "set-strategic-number",
    "train",
    "research",
    "build",
    "disable-self",
}


@dataclass(frozen=True)
class FakeActor:
    mode: str
    sha256: str
    features: tuple[str, ...]
    actions: tuple[str, ...]
    weights: tuple[tuple[int, ...], ...]
    scale: int = 1024

    def scores(self, observed: dict[str, int]) -> tuple[int, ...]:
        totals = list(self.weights[0])
        for feature, row in zip(self.features[1:], self.weights[1:]):
            field, threshold = feature.split(">=", 1)
            if observed[field] >= int(threshold):
                for idx, delta in enumerate(row):
                    totals[idx] += delta
        return tuple(totals)


def parse_rules(text: str) -> list[tuple[list[tuple], list[tuple]]]:
    stack: list[list] = [[]]
    for line in text.splitlines():
        if line.strip().startswith(";"):
            continue
        for token in TOKEN_RE.findall(line):
            if token == "(":
                stack.append([])
            elif token == ")":
                if len(stack) == 1 or not stack[-1]:
                    raise AssertionError("unbalanced parentheses")
                stack[-2].append(tuple(stack.pop()))
            else:
                stack[-1].append(token)
    if len(stack) != 1 or not stack[0]:
        raise AssertionError("incomplete or empty PER script")

    rules: list[tuple[list[tuple], list[tuple]]] = []
    for form in stack[0]:
        if not isinstance(form, tuple) or form[0] != "defrule" or form.count("=>") != 1:
            raise AssertionError(f"unexpected top-level form: {form!r}")
        sep = form.index("=>")
        rules.append((list(form[1:sep]), list(form[sep + 1 :])))
    return rules


def eval_fact(node: tuple, goals: dict[int, int], truth: dict[tuple, bool]) -> bool:
    op = node[0]
    if op == "goal":
        return goals.get(int(node[1]), -1) == int(node[2])
    if op == "not":
        return not eval_fact(node[1], goals, truth)
    return truth[node]


def run_rules(rules: list[tuple[list[tuple], list[tuple]]], goals: dict[int, int], truth: dict[tuple, bool]) -> None:
    for facts, actions in rules:
        if not all(eval_fact(fact, goals, truth) for fact in facts):
            continue
        for action in actions:
            op = action[0]
            slot = int(action[1])
            if op == "set-goal":
                goals[slot] = int(action[2])
            elif op == "up-modify-goal":
                op_code = action[2]
                delta = int(action[3])
                if op_code == "c:+":
                    goals[slot] = goals.get(slot, -1) + delta
                elif op_code == "c:-":
                    goals[slot] = goals.get(slot, -1) - delta
                else:
                    raise AssertionError(f"unsupported modifier: {action!r}")
            else:
                raise AssertionError(f"unexpected action: {action!r}")


@contextmanager
def loaded_module(actors: dict[str, FakeActor], predicates: dict[str, tuple[str, ...]]):
    actor_mod = ModuleType("tools.learned_actor")

    def fake_load_actor(mode: str) -> FakeActor:
        if mode not in actors:
            raise ValueError(f"unsupported mode: {mode}")
        return actors[mode]

    actor_mod.load_actor = fake_load_actor

    facts_mod = ModuleType("tools.learned_facts")

    def fake_predicate(feature: str) -> tuple[str, ...]:
        if feature not in predicates:
            raise ValueError(f"unknown feature: {feature}")
        return predicates[feature]

    facts_mod.predicate = fake_predicate

    import tools

    had_attr = hasattr(tools, "learned_scores")
    orig_attr = getattr(tools, "learned_scores", None)
    try:
        with patch.dict(
            sys.modules,
            {
                "tools.learned_actor": actor_mod,
                "tools.learned_facts": facts_mod,
            },
        ):
            sys.modules.pop("tools.learned_scores", None)
            module = importlib.import_module("tools.learned_scores")
            yield module
    finally:
        if had_attr:
            setattr(tools, "learned_scores", orig_attr)
        elif hasattr(tools, "learned_scores"):
            delattr(tools, "learned_scores")


def make_fixture() -> tuple[dict[str, FakeActor], dict[str, tuple[str, ...]]]:
    five_actions = ("knight", "pikeman", "crossbowman", "elite_skirmisher", "wait")
    eight_actions = (
        "knight",
        "pikeman",
        "crossbowman",
        "elite_skirmisher",
        "spearman",
        "archer",
        "skirmisher",
        "wait",
    )
    actors = {
        "general": FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("bias", "food>=60", "seen_knight>=1"),
            actions=five_actions,
            weights=(
                (970, 0, -451, -250, -1250),
                (151, 503, -1107, 0, 223),
                (44, 1820, -244, -145, -36),
            ),
        ),
        "crowd": FakeActor(
            mode="crowd",
            sha256="b" * 64,
            features=("bias", "food>=60", "ready_pikeman>=1"),
            actions=five_actions,
            weights=(
                (1335, -100, -601, -120, -1234),
                (515, -57, -1240, 138, 215),
                (-1066, 2762, 961, -687, -435),
            ),
        ),
        "lines": FakeActor(
            mode="lines",
            sha256="c" * 64,
            features=(
                "bias",
                "food>=60",
                "foundation_archery-range>=1",
                "foundation_barracks>=1",
                "available_spearman>=1",
            ),
            actions=eight_actions,
            weights=(
                (1045, 253, -240, -297, -240, -1258, -756, -1697),
                (225, 270, -1082, -192, 771, -1934, 744, -228),
                (0, 0, 0, 0, 0, 0, 0, 0),
                (0, 0, -602, -439, 0, -468, 470, -358),
                (369, -563, 380, 62, 368, 53, -258, 33),
            ),
        ),
    }
    predicates = {
        "food>=60": ("(food-amount >= 60)",),
        "seen_knight>=1": (
            "(up-compare-goal 12001 c:> 0)",
            "(players-unit-type-count target-player 38 >= 1)",
        ),
        "ready_pikeman>=1": ("(research-completed ri-pikeman)",),
        "foundation_archery-range>=1": (
            "(building-type-count archery-range < 1)",
            "(building-type-count-total archery-range >= 1)",
        ),
        "foundation_barracks>=1": (
            "(building-type-count barracks < 1)",
            "(building-type-count-total barracks >= 1)",
        ),
        "available_spearman>=1": (
            "(not (research-completed ri-pikeman))",
            "(can-train 93)",
        ),
    }
    return actors, predicates


class LearnedScoresTests(unittest.TestCase):
    def test_constants_and_static_constraints(self) -> None:
        actors, predicates = make_fixture()
        with loaded_module(actors, predicates) as mod:
            self.assertEqual(mod.MODES, {"general": 1, "crowd": 2, "lines": 3})
            self.assertEqual(
                mod.SLOTS,
                {
                    "knight": 12010,
                    "pikeman": 12011,
                    "crossbowman": 12012,
                    "elite_skirmisher": 12013,
                    "spearman": 12014,
                    "archer": 12015,
                    "skirmisher": 12016,
                    "wait": 12017,
                },
            )
            script = mod.render()

        self.assertTrue(script.isascii())
        self.assertNotIn("\r", script)
        self.assertTrue(script.endswith("\n"))
        self.assertNotIn("#", script)
        for line in script.splitlines():
            self.assertLess(len(line.encode("ascii")), 240)

        rules = parse_rules(script)
        # general: 1 bias + 2 features, crowd: 1 + 2, lines: 1 + 3 (all-zero feature omitted)
        self.assertEqual(len(rules), 10)

        written_goals: set[int] = set()
        for facts, actions in rules:
            self.assertLessEqual(len(facts) + len(actions), 16)
            self.assertEqual(facts[0][0], "goal")
            self.assertEqual(facts[0][1], "12000")
            self.assertIn(facts[0][2], {"1", "2", "3"})
            for clause in (*facts, *actions):
                self.assertNotIn(clause[0], FORBIDDEN_OPS)
            for action in actions:
                self.assertIn(action[0], {"set-goal", "up-modify-goal"})
                goal_id = int(action[1])
                written_goals.add(goal_id)
                if action[0] == "up-modify-goal":
                    self.assertIn(action[2], {"c:+", "c:-"})
                    self.assertGreater(int(action[3]), 0)

        self.assertEqual(written_goals, set(range(12010, 12018)))

    def test_exact_integer_scores_modes_and_reset_semantics(self) -> None:
        actors, predicates = make_fixture()
        with loaded_module(actors, predicates) as mod:
            slots = mod.SLOTS
            rules = parse_rules(mod.render())

        # Mode 0 (disabled) and -1 (game default): no rules fire and no goals change.
        for inactive_mode in (0, -1, 4):
            goals = {12000: inactive_mode, **{slot: -1 for slot in slots.values()}}
            run_rules(rules, goals, {})
            self.assertEqual(
                {slot: goals[slot] for slot in slots.values()},
                {slot: -1 for slot in slots.values()},
            )

        # Evaluate mode 3 (lines, 8 actions) from game-start default -1.
        lines_obs = {
            "food": 80,
            "foundation_archery-range": 1,
            "foundation_barracks": 1,
            "available_spearman": 1,
        }
        lines_truth = {
            ("food-amount", ">=", "60"): True,
            ("building-type-count", "barracks", "<", "1"): True,
            ("building-type-count-total", "barracks", ">=", "1"): True,
            ("research-completed", "ri-pikeman"): False,
            ("can-train", "93"): True,
        }
        goals = {12000: 3, **{slot: -1 for slot in slots.values()}}
        run_rules(rules, goals, lines_truth)
        expected_lines = actors["lines"].scores(lines_obs)
        for action, expected in zip(actors["lines"].actions, expected_lines):
            self.assertEqual(goals[slots[action]], expected)

        # Switch to mode 1 (general, 5 actions) reusing dirty goals from mode 3:
        # unused slots 12014..12016 must be reset to -1073741824, zero bias resets cleanly.
        gen_obs = {"food": 0, "seen_knight": 0}
        gen_truth = {
            ("food-amount", ">=", "60"): False,
            ("up-compare-goal", "12001", "c:>", "0"): True,
            ("players-unit-type-count", "target-player", "38", ">=", "1"): False,
        }
        goals[12000] = 1
        run_rules(rules, goals, gen_truth)
        expected_gen = actors["general"].scores(gen_obs)
        for action, expected in zip(actors["general"].actions, expected_gen):
            self.assertEqual(goals[slots[action]], expected)
        for unused in ("spearman", "archer", "skirmisher"):
            self.assertEqual(goals[slots[unused]], -1073741824)

        # Multi-condition feature fires only when all predicate conditions hold.
        gen_obs_active = {"food": 100, "seen_knight": 2}
        gen_truth_active = {
            ("food-amount", ">=", "60"): True,
            ("up-compare-goal", "12001", "c:>", "0"): True,
            ("players-unit-type-count", "target-player", "38", ">=", "1"): True,
        }
        run_rules(rules, goals, gen_truth_active)
        for action, expected in zip(actors["general"].actions, actors["general"].scores(gen_obs_active)):
            self.assertEqual(goals[slots[action]], expected)

        # Mode 2 (crowd, 5 actions).
        crowd_obs = {"food": 60, "ready_pikeman": 1}
        crowd_truth = {
            ("food-amount", ">=", "60"): True,
            ("research-completed", "ri-pikeman"): True,
        }
        goals = {12000: 2, **{slot: -1 for slot in slots.values()}}
        run_rules(rules, goals, crowd_truth)
        for action, expected in zip(actors["crowd"].actions, actors["crowd"].scores(crowd_obs)):
            self.assertEqual(goals[slots[action]], expected)
        for unused in ("spearman", "archer", "skirmisher"):
            self.assertEqual(goals[slots[unused]], -1073741824)

    def test_rejects_invalid_actor_weights_and_predicates(self) -> None:
        base_actors, base_predicates = make_fixture()

        # Float weights are rejected (no float arithmetic allowed).
        bad_float = dict(base_actors)
        bad_float["general"] = FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("bias", "food>=60"),
            actions=("knight", "wait"),
            weights=((1.5, 0), (10, -10)),  # type: ignore[arg-type]
        )
        with loaded_module(bad_float, base_predicates) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Bool weights are rejected.
        bad_bool = dict(base_actors)
        bad_bool["general"] = FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("bias",),
            actions=("knight", "wait"),
            weights=((True, 0),),  # type: ignore[arg-type]
        )
        with loaded_module(bad_bool, base_predicates) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Missing bias first feature is rejected.
        bad_bias = dict(base_actors)
        bad_bias["general"] = FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("food>=60",),
            actions=("knight", "wait"),
            weights=((10, -10),),
        )
        with loaded_module(bad_bias, base_predicates) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Unknown action or missing wait is rejected.
        bad_action = dict(base_actors)
        bad_action["general"] = FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("bias",),
            actions=("militia", "wait"),
            weights=((10, -10),),
        )
        with loaded_module(bad_action, base_predicates) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Rule exceeding 16 top-level operations is rejected (1 gate + 8 conds + 8 actions = 17).
        too_many_conds = dict(base_predicates)
        too_many_conds["food>=60"] = tuple(f"(food-amount >= {60 + i})" for i in range(8))
        with loaded_module(base_actors, too_many_conds) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Line >= 240 bytes is rejected.
        too_long = dict(base_predicates)
        too_long["food>=60"] = ("(" + "a" * 240 + ")",)
        with loaded_module(base_actors, too_long) as mod:
            with self.assertRaises(ValueError):
                mod.render()

        # Non-tuple or malformed predicate return is rejected.
        for bad_return in (["(food-amount >= 60)"], (), ("(food-amount >= 60)\n(true)",), ("food-amount >= 60",)):
            bad_pred = dict(base_predicates)
            bad_pred["food>=60"] = bad_return  # type: ignore[assignment]
            with loaded_module(base_actors, bad_pred) as mod:
                with self.assertRaises(ValueError):
                    mod.render()


if __name__ == "__main__":
    unittest.main()
