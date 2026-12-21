from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
import unittest
from unittest.mock import patch

from tools import (
    learned_actor,
    learned_facts,
    learned_priority,
    learned_scores,
    native_inventory,
    native_per_scan,
    xs_collect,
)

TOKEN_RE = re.compile(r'"[^"\r\n]*"|\(|\)|[^\s()"]+')
LOGICAL_OPS = frozenset(("not", "and", "or", "nand", "nor", "xor", "xnor"))
FORBIDDEN_OPS = {
    "defconst",
    "load",
    "load-random",
    "include",
    "up-jump-rule",
    "up-jump-direct",
    "up-jump-dynamic",
    "up-get-rule-id",
    "up-get-fact",
    "enable-timer",
    "disable-timer",
    "timer-triggered",
    "up-log-data",
    "chat-local-to-self",
    "chat-to-all",
    "chat-to-allies",
    "chat-to-enemies",
    "chat-to-player",
    "up-chat-data-to-self",
    "up-chat-data-to-all",
    "set-strategic-number",
    "up-modify-sn",
    "train",
    "research",
    "build",
    "disable-self",
}

UNIT_IDS = learned_facts.UNITS
TECH_IDS = learned_priority.TECH
UPGRADE_OF = {
    "spearman": "pikeman",
    "archer": "crossbowman",
    "skirmisher": "elite_skirmisher",
}
BUILDINGS = ("barracks", "archery-range", "stable")


@dataclass(frozen=True)
class FakeActor:
    mode: str
    sha256: str
    features: tuple[str, ...]
    actions: tuple[str, ...]
    weights: tuple[tuple[int, ...], ...]
    scale: int = 1024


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


def count_clause_elements(node: tuple) -> int:
    op = node[0]
    if op in LOGICAL_OPS:
        return 1 + sum(count_clause_elements(child) for child in node[1:])
    return 1


def walk_ops(node: tuple) -> list[str]:
    ops = [node[0]]
    for child in node[1:]:
        if isinstance(child, tuple):
            ops.extend(walk_ops(child))
    return ops


def eval_fact(node: tuple, goals: dict[int, int], truth: dict[tuple, bool]) -> bool:
    op = node[0]
    if op == "true":
        return True
    if op == "goal":
        return goals.get(int(node[1]), -1) == int(node[2])
    if op == "not":
        return not eval_fact(node[1], goals, truth)
    if op == "and":
        return eval_fact(node[1], goals, truth) and eval_fact(node[2], goals, truth)
    if op == "or":
        return eval_fact(node[1], goals, truth) or eval_fact(node[2], goals, truth)
    return truth[node]


def run_rules(
    rules: list[tuple[list[tuple], list[tuple]]],
    goals: dict[int, int],
    truth: dict[tuple, bool],
    xs_handlers: dict[str, Callable[[dict[int, int]], None]],
    calls: list[str] | None = None,
) -> None:
    for facts, actions in rules:
        if not all(eval_fact(fact, goals, truth) for fact in facts):
            continue
        for action in actions:
            op = action[0]
            if op == "set-goal":
                goals[int(action[1])] = int(action[2])
            elif op == "xs-script-call":
                raw_name = action[1]
                if not (raw_name.startswith('"') and raw_name.endswith('"')):
                    raise AssertionError(f"xs-script-call name must be quoted: {action!r}")
                fn_name = raw_name[1:-1]
                if calls is not None:
                    calls.append(fn_name)
                handler = xs_handlers.get(fn_name)
                if handler is not None:
                    handler(goals)
            else:
                raise AssertionError(f"unexpected action: {action!r}")


def build_reference_xs(
    actors: dict[str, learned_actor.Actor],
    active: tuple[tuple[int, str], ...],
) -> dict[str, Callable[[dict[int, int]], None]]:
    mode_to_actor = {xs_collect.MODES[mode]: actor for mode, actor in actors.items()}
    feature_to_goal = {feature: goal for goal, feature in active}

    def ab_ppo_reset(goals: dict[int, int]) -> None:
        for goal_id, _ in active:
            goals[goal_id] = 0
        goals[xs_collect.RECEIPT_GOAL] = 1

    def ab_ppo_score(goals: dict[int, int]) -> None:
        if goals.get(xs_collect.RECEIPT_GOAL, -1) != 1:
            return
        actor = mode_to_actor.get(goals.get(xs_collect.MODE_GOAL, -1))
        if actor is None:
            return
        action_index = {name: idx for idx, name in enumerate(actor.actions)}
        totals = list(actor.weights[0])
        for feature, row in zip(actor.features[1:], actor.weights[1:]):
            goal_id = feature_to_goal.get(feature)
            if goal_id is not None and goals.get(goal_id, 0) == 1:
                for idx, delta in enumerate(row):
                    totals[idx] += delta
        for action, slot in learned_scores.SLOTS.items():
            idx = action_index.get(action)
            goals[slot] = totals[idx] if idx is not None else learned_scores.UNUSED_SCORE
        goals[xs_collect.RECEIPT_GOAL] = 2

    return {
        xs_collect.RESET_CALL: ab_ppo_reset,
        xs_collect.SCORE_CALL: ab_ppo_score,
    }


def make_world_facts(
    *,
    food: int = 0,
    wood: int = 0,
    gold: int = 0,
    own: dict[str, int] | None = None,
    seen: dict[str, int] | None = None,
    ready: set[str] | None = None,
    complete: dict[str, int] | None = None,
    total_buildings: dict[str, int] | None = None,
    can_train: set[str] | None = None,
    can_research: set[str] | None = None,
) -> tuple[dict[tuple, bool], dict[str, int]]:
    own = own or {}
    seen = seen or {}
    ready = ready or set()
    complete = complete or {}
    total_buildings = total_buildings or dict(complete)
    can_train = can_train or set()
    can_research = can_research or set()

    truth: dict[tuple, bool] = {}
    for res, amount, cuts in (
        ("food", food, (60, 100, 160, 210, 300)),
        ("wood", wood, (35, 60, 120, 230, 350)),
        ("gold", gold, (45, 75, 90, 130, 165, 220)),
    ):
        for cut in cuts:
            truth[(f"{res}-amount", ">=", str(cut))] = amount >= cut

    for unit, uid in UNIT_IDS.items():
        for cut in (1, 3, 6):
            truth[("unit-type-count", str(uid), ">=", str(cut))] = own.get(unit, 0) >= cut
            truth[("players-unit-type-count", "target-player", str(uid), ">=", str(cut))] = (
                seen.get(unit, 0) >= cut
            )
        truth[("can-train", str(uid))] = unit in can_train

    for unit, tid in TECH_IDS.items():
        truth[("research-completed", str(tid))] = unit in ready
        truth[("can-research", str(tid))] = unit in can_research

    for bld in BUILDINGS:
        comp = complete.get(bld, 0)
        tot = total_buildings.get(bld, comp)
        truth[("building-type-count", bld, ">=", "1")] = comp >= 1
        truth[("building-type-count", bld, "<", "1")] = comp < 1
        truth[("building-type-count-total", bld, ">=", "1")] = tot >= 1

    obs: dict[str, int] = {"food": food, "wood": wood, "gold": gold}
    for unit in UNIT_IDS:
        obs[f"own_{unit}"] = own.get(unit, 0)
        obs[f"seen_{unit}"] = seen.get(unit, 0)
    for unit in TECH_IDS:
        obs[f"ready_{unit}"] = int(unit in ready)
    for bld in BUILDINGS:
        comp = complete.get(bld, 0)
        tot = total_buildings.get(bld, comp)
        obs[f"complete_{bld}"] = int(comp >= 1)
        obs[f"foundation_{bld}"] = int(comp < 1 and tot >= 1)
    for unit in UNIT_IDS:
        if unit in TECH_IDS:
            avail = ((unit not in ready) and (unit in can_research)) or (
                (unit in ready) and (unit in can_train)
            )
        elif unit in UPGRADE_OF:
            avail = (UPGRADE_OF[unit] not in ready) and (unit in can_train)
        else:
            avail = unit in can_train
        obs[f"available_{unit}"] = int(avail)

    return truth, obs


def obs_for_actor(actor: learned_actor.Actor, full_obs: dict[str, int]) -> dict[str, int]:
    fields = {feat.partition(">=")[0] for feat in actor.features[1:]}
    return {field: full_obs[field] for field in fields}


class XsCollectTests(unittest.TestCase):
    def test_production_render_structure_and_budget(self) -> None:
        self.assertEqual(xs_collect.MODE_GOAL, 12000)
        self.assertEqual(xs_collect.RECEIPT_GOAL, 12027)
        self.assertEqual(xs_collect.FEATURE_BASE, 12100)
        self.assertEqual(xs_collect.MODES, {"general": 1, "crowd": 2, "lines": 3})
        self.assertEqual(xs_collect.SLOTS, learned_scores.SLOTS)
        self.assertEqual(xs_collect.TECH, learned_priority.TECH)

        script = xs_collect.render()
        self.assertTrue(script.isascii())
        self.assertNotIn("\r", script)
        self.assertTrue(script.endswith("\n"))
        self.assertNotIn("#", script)
        self.assertNotIn(";", script)
        self.assertNotIn("ri-", script)

        for line in script.splitlines():
            self.assertLess(len(line.encode("ascii")), 255)

        raw = script.encode("ascii")
        lex = native_per_scan.inspect_per(raw)
        inv = native_inventory.checked(raw)
        self.assertEqual(lex["rules"], 76)
        self.assertEqual(lex["xs"], 2)
        self.assertEqual(lex["loads"], 0)
        self.assertEqual(lex["direct"], 0)
        self.assertEqual(inv["rules"], 76)
        self.assertLessEqual(inv["max_elements"], 32)
        self.assertEqual(inv["footprints"]["jumps"], 0)
        self.assertEqual(inv["footprints"]["direct_orders"], 0)

        rules = parse_rules(script)
        self.assertEqual(len(rules), 76)

        # First rule: unconditional reset receipt=0 and abPpoReset.
        self.assertEqual(
            rules[0],
            (
                [("true",)],
                [
                    ("set-goal", "12027", "0"),
                    ("xs-script-call", '"abPpoReset"'),
                ],
            ),
        )
        # Second-to-last rule: call abPpoScore only when receipt == 1.
        self.assertEqual(
            rules[-2],
            (
                [("goal", "12027", "1")],
                [("xs-script-call", '"abPpoScore"')],
            ),
        )
        # Last rule: clear mode goal 12000 whenever receipt != 2.
        self.assertEqual(
            rules[-1],
            (
                [("not", ("goal", "12027", "2"))],
                [("set-goal", "12000", "0")],
            ),
        )

        # Every rule respects DE 32-element budget, no forbidden ops, valid goal ranges.
        written_goals: set[int] = set()
        for facts, actions in rules:
            elements = sum(count_clause_elements(c) for c in (*facts, *actions))
            self.assertLessEqual(elements, 32)
            for clause in (*facts, *actions):
                for op in walk_ops(clause):
                    self.assertNotIn(op, FORBIDDEN_OPS)
            for action in actions:
                self.assertIn(action[0], {"set-goal", "xs-script-call"})
                if action[0] == "set-goal":
                    goal_id = int(action[1])
                    self.assertTrue(1 <= goal_id <= 16000)
                    written_goals.add(goal_id)

        active = xs_collect.active_features()
        self.assertEqual(len(active), 73)
        expected_feature_goals = {goal_id for goal_id, _ in active}
        self.assertEqual(written_goals, {12000, 12027} | expected_feature_goals)
        # Disjoint from diplomacy (12001..12003), score slots (12010..12017),
        # priority scratch (12018..12026), and micro guard (12030..12031).
        reserved = set(range(12001, 12004)) | set(range(12010, 12027)) | {12030, 12031}
        self.assertTrue(written_goals.isdisjoint(reserved))

        # Verify numeric tech IDs appear in the 9 tech-bearing feature rules.
        self.assertIn("(research-completed 197)", script)
        self.assertIn("(can-research 197)", script)
        self.assertIn("(research-completed 100)", script)
        self.assertIn("(can-research 100)", script)
        self.assertIn("(research-completed 98)", script)
        self.assertIn("(can-research 98)", script)

    def test_production_skips_all_zero_feature_preserving_indices(self) -> None:
        features = learned_facts.FEATURES
        self.assertEqual(len(features), 74)
        zero_index = features.index("foundation_archery-range>=1")
        self.assertEqual(zero_index, 65)

        active = xs_collect.active_features()
        expected = tuple(
            (12100 + idx, feat)
            for idx, feat in enumerate(features)
            if idx != zero_index
        )
        self.assertEqual(active, expected)
        self.assertNotIn(12165, {g for g, _ in active})
        self.assertEqual(active[64], (12164, "foundation_barracks>=1"))
        self.assertEqual(active[65], (12166, "foundation_stable>=1"))
        self.assertEqual(active[-1], (12173, "available_skirmisher>=1"))

        rules = parse_rules(xs_collect.render())
        feature_rules = rules[1:-2]
        self.assertEqual(len(feature_rules), 73)
        emitted_goals = [int(actions[0][1]) for _, actions in feature_rules]
        self.assertEqual(emitted_goals, [g for g, _ in expected])
        self.assertTrue(all(actions == [("set-goal", str(g), "1")] for (_, actions), (g, _) in zip(feature_rules, expected)))

    def test_synthetic_all_zero_skip_and_single_model_nonzero(self) -> None:
        fake_features = (
            "food>=60",
            "wood>=35",
            "gold>=45",
            "own_knight>=1",
            "seen_knight>=1",
            "ready_pikeman>=1",
        )
        fake_predicates = {
            "food>=60": ("(food-amount >= 60)",),
            "wood>=35": ("(wood-amount >= 35)",),
            "gold>=45": ("(gold-amount >= 45)",),
            "own_knight>=1": ("(unit-type-count 38 >= 1)",),
            "seen_knight>=1": ("(players-unit-type-count target-player 38 >= 1)",),
            "ready_pikeman>=1": ("(research-completed ri-pikeman)",),
        }
        # index 0 (food>=60): nonzero only in general
        # index 1 (wood>=35): all zero across all 3 models -> SKIP
        # index 2 (gold>=45): nonzero only in crowd
        # index 3 (own_knight>=1): absent from all 3 models -> SKIP
        # index 4 (seen_knight>=1): nonzero only in lines
        # index 5 (ready_pikeman>=1): nonzero in general and lines
        actors = {
            "general": FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=60", "wood>=35", "ready_pikeman>=1"),
                actions=("knight", "wait"),
                weights=((10, -10), (5, 0), (0, 0), (0, -3)),
            ),
            "crowd": FakeActor(
                mode="crowd",
                sha256="b" * 64,
                features=("bias", "wood>=35", "gold>=45"),
                actions=("knight", "wait"),
                weights=((0, 0), (0, 0), (-7, 0)),
            ),
            "lines": FakeActor(
                mode="lines",
                sha256="c" * 64,
                features=("bias", "wood>=35", "seen_knight>=1", "ready_pikeman>=1"),
                actions=("knight", "wait"),
                weights=((1, 2), (0, 0), (0, 9), (4, 0)),
            ),
        }
        with (
            patch.object(learned_facts, "FEATURES", fake_features),
            patch.object(learned_facts, "predicate", side_effect=lambda f: fake_predicates[f]),
            patch.object(learned_actor, "load_actor", side_effect=lambda m: actors[m]),
        ):
            active = xs_collect.active_features()
            self.assertEqual(
                active,
                (
                    (12100, "food>=60"),
                    (12102, "gold>=45"),
                    (12104, "seen_knight>=1"),
                    (12105, "ready_pikeman>=1"),
                ),
            )
            script = xs_collect.render()

        self.assertNotIn("12101", script)
        self.assertNotIn("12103", script)
        self.assertIn("(research-completed 197)", script)
        self.assertNotIn("ri-", script)
        rules = parse_rules(script)
        self.assertEqual(len(rules), 1 + 4 + 2)

    def test_collection_semantics_and_reference_scoring_all_modes(self) -> None:
        actors = {mode: learned_actor.load_actor(mode) for mode in xs_collect.MODES}
        active = xs_collect.active_features()
        rules = parse_rules(xs_collect.render())
        xs_handlers = build_reference_xs(actors, active)

        worlds = [
            # All false / empty world (with foundation_archery-range set to verify skipped feature)
            make_world_facts(total_buildings={"archery-range": 1}),
            # Rich mixed world with researchable upgrades, foundations, and base units
            make_world_facts(
                food=210,
                wood=125,
                gold=165,
                own={"knight": 3, "spearman": 6, "archer": 1, "skirmisher": 2},
                seen={"knight": 6, "crossbowman": 3, "pikeman": 1, "skirmisher": 4},
                ready={"pikeman"},
                complete={"barracks": 1, "stable": 2},
                total_buildings={"barracks": 1, "archery-range": 1, "stable": 2},
                can_train={"knight", "pikeman", "spearman", "archer", "skirmisher"},
                can_research={"crossbowman", "elite_skirmisher"},
            ),
            # Upgraded world: crossbowman & elite_skirmisher researched, base units blocked
            make_world_facts(
                food=350,
                wood=400,
                gold=250,
                own={"pikeman": 6, "crossbowman": 3, "elite_skirmisher": 1},
                seen={"elite_skirmisher": 6, "spearman": 3, "archer": 1},
                ready={"pikeman", "crossbowman", "elite_skirmisher"},
                complete={"barracks": 1, "archery-range": 1},
                total_buildings={"barracks": 1, "archery-range": 1, "stable": 1},
                can_train={"spearman", "archer", "skirmisher", "crossbowman", "elite_skirmisher"},
                can_research={"pikeman", "crossbowman", "elite_skirmisher"},
            ),
            # Boundary world right below/at thresholds (59/60, 34/35, 44/45, foundation overridden by complete)
            make_world_facts(
                food=60,
                wood=35,
                gold=75,
                own={"knight": 1, "archer": 3},
                seen={"knight": 3, "crossbowman": 6},
                ready=set(),
                complete={"barracks": 1},
                total_buildings={"barracks": 2, "stable": 1},
                can_train={"knight", "spearman"},
                can_research={"pikeman"},
            ),
        ]

        # Start with dirty feature goals (all 1) and dirty score slots to prove reset works.
        goals: dict[int, int] = {g: 1 for g in range(12100, 12174)}
        goals[12165] = 777  # Skipped feature goal must never be overwritten by PER or active reset.
        for slot in learned_scores.SLOTS.values():
            goals[slot] = 99999

        for truth, full_obs in worlds:
            for mode, mode_id in xs_collect.MODES.items():
                goals[12000] = mode_id
                calls: list[str] = []
                run_rules(rules, goals, truth, xs_handlers, calls)

                self.assertEqual(calls, ["abPpoReset", "abPpoScore"])
                self.assertEqual(goals[12027], 2)
                self.assertEqual(goals[12000], mode_id)
                self.assertEqual(goals[12165], 777)

                # Every active feature bit must match the exact observation threshold.
                for goal_id, feature in active:
                    field, threshold = feature.split(">=", 1)
                    expected_bit = 1 if full_obs[field] >= int(threshold) else 0
                    self.assertEqual(
                        goals[goal_id],
                        expected_bit,
                        f"mismatch for {feature} (goal {goal_id})",
                    )

                # Reference XS scoring must match Actor.scores() exactly.
                actor = actors[mode]
                expected_scores = actor.scores(obs_for_actor(actor, full_obs))
                expected_by_action = dict(zip(actor.actions, expected_scores))
                for action, slot in learned_scores.SLOTS.items():
                    want = expected_by_action.get(action, learned_scores.UNUSED_SCORE)
                    self.assertEqual(goals[slot], want, f"{mode} slot {action}")

    def test_receipt_gate_and_fallback_clears_mode(self) -> None:
        actors = {mode: learned_actor.load_actor(mode) for mode in xs_collect.MODES}
        active = xs_collect.active_features()
        rules = parse_rules(xs_collect.render())
        truth, _ = make_world_facts(food=300, wood=350, gold=220, can_train={"knight"})
        base_xs = build_reference_xs(actors, active)

        # 1. XS missing / abPpoReset no-op, even with stale receipt=2 from a prior tick:
        #    Rule 0 clears 12027 to 0 before calling abPpoReset, feature rules skip,
        #    abPpoScore is never called, and 12000 is cleared to 0.
        goals = {
            12000: 3,
            12027: 2,
            12100: -1,
            **{slot: -1 for slot in learned_scores.SLOTS.values()},
        }
        calls: list[str] = []
        run_rules(rules, goals, truth, {}, calls)
        self.assertEqual(calls, ["abPpoReset"])
        self.assertEqual(goals[12027], 0)
        self.assertEqual(goals[12000], 0)
        self.assertEqual(goals[12100], -1)
        for slot in learned_scores.SLOTS.values():
            self.assertEqual(goals[slot], -1)

        # 2. abPpoReset succeeds (receipt=1), but abPpoScore fails/no-op (receipt stays 1):
        #    12000 is cleared to 0 so AB-Core keeps its original queue.
        goals = {12000: 2, 12027: 2, **{slot: -1 for slot in learned_scores.SLOTS.values()}}
        calls = []
        run_rules(
            rules,
            goals,
            truth,
            {xs_collect.RESET_CALL: base_xs[xs_collect.RESET_CALL]},
            calls,
        )
        self.assertEqual(calls, ["abPpoReset", "abPpoScore"])
        self.assertEqual(goals[12027], 1)
        self.assertEqual(goals[12000], 0)
        self.assertEqual(goals[12100], 1)
        for slot in learned_scores.SLOTS.values():
            self.assertEqual(goals[slot], -1)

        # 3. abPpoReset succeeds, abPpoScore writes an unexpected receipt (e.g. 99 != 2):
        #    12000 is still cleared to 0.
        goals = {12000: 1, 12027: 0}
        run_rules(
            rules,
            goals,
            truth,
            {
                xs_collect.RESET_CALL: base_xs[xs_collect.RESET_CALL],
                xs_collect.SCORE_CALL: lambda g: g.__setitem__(12027, 99),
            },
        )
        self.assertEqual(goals[12027], 99)
        self.assertEqual(goals[12000], 0)

        # 4. Invalid mode (0, -1, 4): abPpoScore refuses to score or set receipt=2,
        #    and the final rule resets 12000 to 0 while leaving score slots untouched.
        for bad_mode in (0, -1, 4):
            goals = {12000: bad_mode, **{slot: -5 for slot in learned_scores.SLOTS.values()}}
            calls = []
            run_rules(rules, goals, truth, base_xs, calls)
            self.assertEqual(calls, ["abPpoReset", "abPpoScore"])
            self.assertEqual(goals[12027], 1)
            self.assertEqual(goals[12000], 0)
            for slot in learned_scores.SLOTS.values():
                self.assertEqual(goals[slot], -5)

    def test_rejects_invalid_actors_predicates_and_limits(self) -> None:
        base_actors = {mode: learned_actor.load_actor(mode) for mode in xs_collect.MODES}

        # Unknown feature in an actor must be rejected.
        bad_feat_actors = dict(base_actors)
        bad_feat_actors["general"] = FakeActor(
            mode="general",
            sha256="a" * 64,
            features=("bias", "mystery_feature>=1"),
            actions=("knight", "wait"),
            weights=((0, 0), (1, 0)),
        )
        with patch.object(learned_actor, "load_actor", side_effect=lambda m: bad_feat_actors[m]):
            with self.assertRaises(ValueError):
                xs_collect.render()

        # Non-int (float/bool) weights must be rejected.
        for bad_weight in (1.5, True):
            bad_w_actors = dict(base_actors)
            bad_w_actors["general"] = FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=60"),
                actions=("knight", "wait"),
                weights=((0, 0), (bad_weight, 0)),  # type: ignore[arg-type]
            )
            with patch.object(learned_actor, "load_actor", side_effect=lambda m: bad_w_actors[m]):
                with self.assertRaises(ValueError):
                    xs_collect.render()

        # Unresolved technology alias must be rejected.
        with patch.object(
            learned_facts,
            "predicate",
            side_effect=lambda f: ("(research-completed ri-halberdier)",)
            if f == "food>=60"
            else learned_facts.branches(f)[0],
        ):
            with self.assertRaises(ValueError):
                xs_collect.render()

        # Line >= 255 bytes must be rejected (4 spaces indent + 251 bytes == 255).
        orig_predicate = learned_facts.predicate
        with patch.object(
            learned_facts,
            "predicate",
            side_effect=lambda f: ("(" + "a" * 249 + ")",) if f == "food>=60" else orig_predicate(f),
        ):
            with self.assertRaises(ValueError):
                xs_collect.render()

        # Rule exceeding 32 nested elements must be rejected (1 gate + 31 fact elements + 1 action = 33).
        deep_31 = "(not " * 30 + "(food-amount >= 60)" + ")" * 30
        with patch.object(
            learned_facts,
            "predicate",
            side_effect=lambda f: (deep_31,) if f == "food>=60" else orig_predicate(f),
        ):
            with self.assertRaises(ValueError):
                xs_collect.render()

        # Exactly 32 nested elements is accepted (1 gate + 30 fact elements + 1 action = 32).
        deep_30 = "(not " * 29 + "(food-amount >= 60)" + ")" * 29
        with patch.object(
            learned_facts,
            "predicate",
            side_effect=lambda f: (deep_30,) if f == "food>=60" else orig_predicate(f),
        ):
            ok_script = xs_collect.render()
            self.assertEqual(native_inventory.checked(ok_script.encode("ascii"))["max_elements"], 32)

        # Goal range overflow above 16000 must be rejected.
        huge_features = tuple(f"food>={i}" for i in range(4000))
        with patch.object(learned_facts, "FEATURES", huge_features):
            with self.assertRaises(ValueError):
                xs_collect.active_features()


if __name__ == "__main__":
    unittest.main()
