from __future__ import annotations

from dataclasses import dataclass
import random
import re
import unittest
from unittest.mock import patch

from tools import learned_actor, learned_facts, learned_scores, xs_scores

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
TOKEN_RE = re.compile(r"==|[A-Za-z][A-Za-z0-9]*|[0-9]+|[(){};=+\-,]|\S")


@dataclass(frozen=True)
class DeclStmt:
    name: str
    value: int


@dataclass(frozen=True)
class ArithStmt:
    name: str
    op: str
    delta: int


@dataclass(frozen=True)
class IfGoalStmt:
    goal: int
    expected: int
    body: tuple[object, ...]


@dataclass(frozen=True)
class SetGoalStmt:
    goal: int
    value: str | int


@dataclass(frozen=True)
class CallStmt:
    target: str


@dataclass(frozen=True)
class FuncDef:
    name: str
    body: tuple[object, ...]
    line_count: int


@dataclass(frozen=True)
class FakeActor:
    mode: str
    sha256: str
    features: tuple[str, ...]
    actions: tuple[str, ...]
    weights: tuple[tuple[int, ...], ...]
    scale: int = 1024


class StrictXsParser:
    """Recursive-descent parser enforcing the exact agreed XS subset."""

    def __init__(self, source: str) -> None:
        if not source.isascii() or "\r" in source or not source.endswith("\n"):
            raise AssertionError("XS source must be ASCII LF with trailing newline")
        for forbidden in ("//", "/*", "#", '"', "'", "_", "else", "return"):
            if forbidden in source:
                raise AssertionError(f"forbidden construct {forbidden!r} in XS source")
        for idx, line in enumerate(source.splitlines(), start=1):
            if len(line) > 200:
                raise AssertionError(f"line {idx} exceeds 200 chars ({len(line)})")

        self.tokens: list[tuple[str, int]] = []
        for line_no, line in enumerate(source.splitlines(), start=1):
            for match in TOKEN_RE.finditer(line):
                self.tokens.append((match.group(0), line_no))
        self.pos = 0
        self.defined: set[str] = set()

    def _peek(self, offset: int = 0) -> str | None:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return None
        return self.tokens[idx][0]

    def _next(self) -> tuple[str, int]:
        if self.pos >= len(self.tokens):
            raise AssertionError("unexpected EOF")
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, expected: str) -> int:
        tok, line_no = self._next()
        if tok != expected:
            raise AssertionError(f"line {line_no}: expected {expected!r}, got {tok!r}")
        return line_no

    def _parse_ident(self) -> str:
        tok, line_no = self._next()
        if not IDENT_RE.match(tok):
            raise AssertionError(f"line {line_no}: invalid identifier {tok!r}")
        if tok in {"void", "int", "if", "else", "return"}:
            raise AssertionError(f"line {line_no}: keyword used as identifier {tok!r}")
        return tok

    def _parse_signed_int(self) -> int:
        sign = 1
        if self._peek() == "-":
            self._next()
            sign = -1
        tok, line_no = self._next()
        if not tok.isdigit():
            raise AssertionError(f"line {line_no}: expected decimal int, got {tok!r}")
        if len(tok) > 1 and tok.startswith("0"):
            raise AssertionError(f"line {line_no}: non-canonical integer literal {tok!r}")
        val = sign * int(tok)
        if not (INT32_MIN <= val <= INT32_MAX):
            raise AssertionError(f"line {line_no}: int literal out of 32-bit range: {val}")
        return val

    def _parse_positive_int(self) -> int:
        tok, line_no = self._next()
        if not tok.isdigit():
            raise AssertionError(f"line {line_no}: expected positive int literal, got {tok!r}")
        val = int(tok)
        if val <= 0 or (len(tok) > 1 and tok.startswith("0")):
            raise AssertionError(f"line {line_no}: expected positive decimal int, got {tok!r}")
        if val > INT32_MAX:
            raise AssertionError(f"line {line_no}: positive literal exceeds INT32_MAX: {val}")
        return val

    def _parse_block(self, locals_seen: set[str]) -> tuple[tuple[object, ...], int]:
        self._expect("{")
        stmts: list[object] = []
        while self._peek() != "}":
            stmts.append(self._parse_stmt(locals_seen))
        end_line = self._expect("}")
        return tuple(stmts), end_line

    def _parse_stmt(self, locals_seen: set[str]) -> object:
        head = self._peek()
        if head == "int":
            self._next()
            name = self._parse_ident()
            if name in locals_seen:
                raise AssertionError(f"duplicate local variable declaration: {name}")
            self._expect("=")
            value = self._parse_signed_int()
            self._expect(";")
            locals_seen.add(name)
            return DeclStmt(name, value)

        if head == "if":
            self._next()
            self._expect("(")
            self._expect("xsGetGoal")
            self._expect("(")
            goal = self._parse_signed_int()
            if goal < 0:
                raise AssertionError(f"negative goal id in xsGetGoal: {goal}")
            self._expect(")")
            self._expect("==")
            expected = self._parse_signed_int()
            self._expect(")")
            body, _ = self._parse_block(locals_seen)
            return IfGoalStmt(goal, expected, body)

        if head == "xsSetGoal":
            self._next()
            self._expect("(")
            goal = self._parse_signed_int()
            if goal < 0:
                raise AssertionError(f"negative goal id in xsSetGoal: {goal}")
            self._expect(",")
            if self._peek() is not None and IDENT_RE.match(self._peek() or ""):
                val: str | int = self._parse_ident()
                if val not in locals_seen:
                    raise AssertionError(f"undeclared variable in xsSetGoal: {val}")
            else:
                val = self._parse_signed_int()
            self._expect(")")
            self._expect(";")
            return SetGoalStmt(goal, val)

        if head is not None and IDENT_RE.match(head):
            if self._peek(1) == "(":
                target = self._parse_ident()
                if target not in self.defined:
                    raise AssertionError(f"call to undefined or later function: {target}")
                self._expect("(")
                self._expect(")")
                self._expect(";")
                return CallStmt(target)
            lhs = self._parse_ident()
            if lhs not in locals_seen:
                raise AssertionError(f"assignment to undeclared variable: {lhs}")
            self._expect("=")
            rhs = self._parse_ident()
            if rhs != lhs:
                raise AssertionError(f"arithmetic must modify same variable: {lhs} vs {rhs}")
            op, line_no = self._next()
            if op not in {"+", "-"}:
                raise AssertionError(f"line {line_no}: expected '+' or '-', got {op!r}")
            delta = self._parse_positive_int()
            self._expect(";")
            return ArithStmt(lhs, op, delta)

        raise AssertionError(f"unexpected statement starting with {head!r}")

    def parse(self) -> dict[str, FuncDef]:
        funcs: dict[str, FuncDef] = {}
        while self._peek() is not None:
            start_line = self._expect("void")
            name = self._parse_ident()
            if name in funcs or name in {"xsGetGoal", "xsSetGoal"}:
                raise AssertionError(f"duplicate or reserved function name: {name}")
            self._expect("(")
            self._expect(")")
            locals_seen: set[str] = set()
            body, end_line = self._parse_block(locals_seen)
            funcs[name] = FuncDef(name=name, body=body, line_count=end_line - start_line + 1)
            self.defined.add(name)
        if not funcs:
            raise AssertionError("empty XS program")
        return funcs


class XsVm:
    """Exact 32-bit signed integer interpreter for the parsed XS subset."""

    def __init__(self, funcs: dict[str, FuncDef]) -> None:
        self.funcs = funcs
        self.reads: list[int] = []
        self.writes: list[tuple[int, int]] = []

    def call(self, func_name: str, goals: dict[int, int]) -> None:
        self.reads = []
        self.writes = []
        self._exec_func(func_name, goals)

    def _exec_func(self, func_name: str, goals: dict[int, int]) -> None:
        env: dict[str, int] = {}
        self._exec_stmts(self.funcs[func_name].body, goals, env)

    def _exec_stmts(
        self,
        stmts: tuple[object, ...],
        goals: dict[int, int],
        env: dict[str, int],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, DeclStmt):
                env[stmt.name] = stmt.value
            elif isinstance(stmt, ArithStmt):
                cur = env[stmt.name]
                nxt = cur + stmt.delta if stmt.op == "+" else cur - stmt.delta
                if not (INT32_MIN <= nxt <= INT32_MAX):
                    raise AssertionError(f"32-bit signed int overflow: {cur} {stmt.op} {stmt.delta}")
                env[stmt.name] = nxt
            elif isinstance(stmt, IfGoalStmt):
                self.reads.append(stmt.goal)
                if goals.get(stmt.goal, -1) == stmt.expected:
                    self._exec_stmts(stmt.body, goals, env)
            elif isinstance(stmt, SetGoalStmt):
                val = env[stmt.value] if isinstance(stmt.value, str) else stmt.value
                goals[stmt.goal] = val
                self.writes.append((stmt.goal, val))
            elif isinstance(stmt, CallStmt):
                self._exec_func(stmt.target, goals)
            else:
                raise AssertionError(f"unknown stmt: {stmt!r}")


def _feature_bits(observed: dict[str, int]) -> dict[int, int]:
    bits: dict[int, int] = {}
    for idx, feat in enumerate(learned_facts.FEATURES):
        field, cut_text = feat.split(">=", 1)
        if field in observed and observed[field] >= int(cut_text):
            bits[xs_scores.FEATURE_BASE + idx] = 1
    return bits


def _fields_for(actor: learned_actor.Actor) -> tuple[str, ...]:
    seen: list[str] = []
    for feat in actor.features[1:]:
        field = feat.split(">=", 1)[0]
        if field not in seen:
            seen.append(field)
    return tuple(seen)


def _sample_observed(rng: random.Random, fields: tuple[str, ...]) -> dict[str, int]:
    obs: dict[str, int] = {}
    for field in fields:
        if field in {"food", "wood", "gold"}:
            obs[field] = rng.choice([0, 30, 35, 45, 60, 75, 90, 100, 120, 130, 160, 165, 210, 220, 230, 300, 350, 500])
        elif field.startswith(("own_", "seen_")):
            obs[field] = rng.choice([0, 1, 2, 3, 5, 6, 10])
        else:
            obs[field] = rng.choice([0, 1])
    return obs


class XsScoresRealPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = xs_scores.render()
        cls.funcs = StrictXsParser(cls.source).parse()
        cls.actors = {mode: learned_actor.load_actor(mode) for mode in xs_scores.MODES}

    def test_structure_limits_and_no_cli(self) -> None:
        self.assertTrue(self.source.isascii())
        self.assertNotIn("\r", self.source)
        self.assertTrue(self.source.endswith("\n"))
        for line in self.source.splitlines():
            self.assertLessEqual(len(line), 200)

        self.assertEqual(
            list(self.funcs),
            ["abPpoReset", "abGeneral", "abCrowd", "abLines", "abPpoScore"],
        )
        for name, fn in self.funcs.items():
            self.assertLess(fn.line_count, 100, msg=f"{name} has {fn.line_count} lines")

        # Feature index 65 (foundation_archery-range>=1) is all-zero across all 3 models:
        # Goal 12165 must be skipped everywhere without shifting 12166..12173.
        zero_idx = learned_facts.FEATURES.index("foundation_archery-range>=1")
        self.assertEqual(zero_idx, 65)
        self.assertNotIn("12165", self.source)
        self.assertIn("12164", self.source)
        self.assertIn("12166", self.source)
        self.assertIn("12173", self.source)

        # Ensure module exposes no CLI runner.
        self.assertFalse(hasattr(xs_scores, "main"))
        self.assertFalse(hasattr(xs_scores, "argparse"))

    def test_reset_clears_exact_used_features_and_sets_receipt_last(self) -> None:
        vm = XsVm(self.funcs)
        goals = {xs_scores.FEATURE_BASE + i: 1 for i in range(len(learned_facts.FEATURES))}
        goals[xs_scores.MODE_GOAL] = 3
        goals[xs_scores.RECEIPT_GOAL] = 0
        for slot in learned_scores.SLOTS.values():
            goals[slot] = 777

        vm.call("abPpoReset", goals)

        expected_cleared = [
            xs_scores.FEATURE_BASE + i
            for i in range(len(learned_facts.FEATURES))
            if i != 65
        ]
        self.assertEqual(len(expected_cleared), 73)
        self.assertEqual(
            vm.writes,
            [(g, 0) for g in expected_cleared] + [(xs_scores.RECEIPT_GOAL, 1)],
        )
        self.assertEqual(vm.reads, [])
        # Unused feature 12165, mode 12000, and score slots 12010..12017 are untouched.
        self.assertEqual(goals[12165], 1)
        self.assertEqual(goals[xs_scores.MODE_GOAL], 3)
        for slot in learned_scores.SLOTS.values():
            self.assertEqual(goals[slot], 777)

    def test_exact_scores_for_all_three_models_and_single_feature_impulses(self) -> None:
        vm = XsVm(self.funcs)
        rng = random.Random(20261221)
        slots = learned_scores.SLOTS

        for mode, mode_id in xs_scores.MODES.items():
            actor = self.actors[mode]
            fields = _fields_for(actor)
            action_idx = {a: i for i, a in enumerate(actor.actions)}

            # 1) Extremes + 150 random valid observations per mode.
            samples = [
                {f: 0 for f in fields},
                {f: 999 for f in fields},
                *(_sample_observed(rng, fields) for _ in range(150)),
            ]
            for obs in samples:
                goals = {xs_scores.MODE_GOAL: mode_id, xs_scores.RECEIPT_GOAL: 0}
                for slot in slots.values():
                    goals[slot] = 999999
                vm.call("abPpoReset", goals)
                self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 1)
                for feat_goal, bit in _feature_bits(obs).items():
                    goals[feat_goal] = bit

                vm.call("abPpoScore", goals)

                # All 8 score slots written strictly before receipt 12027 = 2.
                self.assertEqual(vm.writes[-1], (xs_scores.RECEIPT_GOAL, 2))
                self.assertEqual(
                    [g for g, _ in vm.writes[:-1]],
                    list(slots.values()),
                )

                # Each feature goal read at most once per scoring call.
                feature_reads = [g for g in vm.reads if g >= xs_scores.FEATURE_BASE]
                self.assertEqual(len(feature_reads), len(set(feature_reads)))
                self.assertNotIn(12165, feature_reads)

                expected = actor.scores(obs)
                for action, slot in slots.items():
                    want = expected[action_idx[action]] if action in action_idx else xs_scores.UNUSED_SCORE
                    self.assertEqual(goals[slot], want, msg=f"mode={mode}, action={action}")

            # 2) Single-feature impulse check across all 74 FEATURES.
            bias_by_slot = {
                slot: (actor.weights[0][action_idx[action]] if action in action_idx else xs_scores.UNUSED_SCORE)
                for action, slot in slots.items()
            }
            feat_rows = dict(zip(actor.features[1:], actor.weights[1:]))
            for idx, feat in enumerate(learned_facts.FEATURES):
                goals = {xs_scores.MODE_GOAL: mode_id, xs_scores.RECEIPT_GOAL: 0}
                vm.call("abPpoReset", goals)
                goals[xs_scores.FEATURE_BASE + idx] = 1
                vm.call("abPpoScore", goals)
                self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 2)
                row = feat_rows.get(feat)
                for action, slot in slots.items():
                    want = bias_by_slot[slot]
                    if row is not None and action in action_idx:
                        want += row[action_idx[action]]
                    self.assertEqual(goals[slot], want, msg=f"mode={mode}, feat={feat}, action={action}")

    def test_non_one_feature_values_do_not_trigger(self) -> None:
        vm = XsVm(self.funcs)
        actor = self.actors["lines"]
        action_idx = {a: i for i, a in enumerate(actor.actions)}

        for non_one in (-1, 0, 2, 100):
            goals = {xs_scores.MODE_GOAL: 3, xs_scores.RECEIPT_GOAL: 0}
            vm.call("abPpoReset", goals)
            for idx in range(len(learned_facts.FEATURES)):
                goals[xs_scores.FEATURE_BASE + idx] = non_one
            vm.call("abPpoScore", goals)
            self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 2)
            for action, slot in learned_scores.SLOTS.items():
                self.assertEqual(goals[slot], actor.weights[0][action_idx[action]])

    def test_illegal_modes_receipt_gating_and_mode_switch_timing(self) -> None:
        vm = XsVm(self.funcs)
        slots = learned_scores.SLOTS

        # 1) Calling abPpoScore when receipt != 1 does nothing, even with valid mode.
        for bad_receipt in (-1, 0, 2, 3, 99):
            goals = {
                xs_scores.MODE_GOAL: 3,
                xs_scores.RECEIPT_GOAL: bad_receipt,
                **{slot: 12345 + idx for idx, slot in enumerate(slots.values())},
            }
            vm.call("abPpoScore", goals)
            self.assertEqual(vm.writes, [])
            self.assertEqual(vm.reads, [xs_scores.RECEIPT_GOAL])
            self.assertEqual(goals[xs_scores.RECEIPT_GOAL], bad_receipt)
            for idx, slot in enumerate(slots.values()):
                self.assertEqual(goals[slot], 12345 + idx)

        # 2) Calling abPpoScore when receipt == 1 but mode is invalid does nothing;
        #    receipt stays 1 and scores are untouched.
        for bad_mode in (-1, 0, 4, 99):
            goals = {
                xs_scores.MODE_GOAL: bad_mode,
                xs_scores.RECEIPT_GOAL: 0,
                **{slot: -77 - idx for idx, slot in enumerate(slots.values())},
            }
            vm.call("abPpoReset", goals)
            self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 1)
            vm.call("abPpoScore", goals)
            self.assertEqual(vm.writes, [])
            self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 1)
            for idx, slot in enumerate(slots.values()):
                self.assertEqual(goals[slot], -77 - idx)

        # 3) Second abPpoScore call without reset is ignored (receipt is already 2).
        goals = {xs_scores.MODE_GOAL: 3, xs_scores.RECEIPT_GOAL: 0}
        vm.call("abPpoReset", goals)
        goals[12100] = 1
        vm.call("abPpoScore", goals)
        self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 2)
        first_scores = {slot: goals[slot] for slot in slots.values()}

        # Mutate features and mode without calling abPpoReset -> abPpoScore must be a no-op.
        goals[xs_scores.MODE_GOAL] = 1
        goals[12101] = 1
        vm.call("abPpoScore", goals)
        self.assertEqual(vm.writes, [])
        self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 2)
        self.assertEqual({slot: goals[slot] for slot in slots.values()}, first_scores)

        # 4) Mode switch lines -> general with proper reset:
        #    stale feature 12173 cleared, unused slots 12014..12016 reset to -1073741824.
        goals = {xs_scores.MODE_GOAL: 3, xs_scores.RECEIPT_GOAL: 0}
        vm.call("abPpoReset", goals)
        goals[12173] = 1
        vm.call("abPpoScore", goals)
        self.assertNotEqual(goals[12014], xs_scores.UNUSED_SCORE)

        goals[xs_scores.MODE_GOAL] = 1
        goals[xs_scores.RECEIPT_GOAL] = 0
        vm.call("abPpoReset", goals)
        self.assertEqual(goals[12173], 0)
        self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 1)
        vm.call("abPpoScore", goals)
        self.assertEqual(goals[xs_scores.RECEIPT_GOAL], 2)
        for unused in ("spearman", "archer", "skirmisher"):
            self.assertEqual(goals[slots[unused]], xs_scores.UNUSED_SCORE)


class XsScoresSyntheticAndValidationTests(unittest.TestCase):
    def _fixture(self) -> tuple[tuple[str, ...], dict[str, FakeActor]]:
        features = ("food>=60", "wood>=35", "gold>=45", "own_knight>=1")
        five = ("knight", "pikeman", "crossbowman", "elite_skirmisher", "wait")
        eight = (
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
                features=("bias", "food>=60", "wood>=35", "gold>=45"),
                actions=five,
                weights=(
                    (10, -20, 0, 5, -1),
                    (3, 0, -4, 0, 2),
                    (0, 0, 0, 0, 0),
                    (7, -8, 9, -10, 11),
                ),
            ),
            "crowd": FakeActor(
                mode="crowd",
                sha256="b" * 64,
                features=("bias", "food>=60", "wood>=35"),
                actions=five,
                weights=(
                    (1, 2, 3, 4, 5),
                    (-6, 7, -8, 9, -10),
                    (0, 0, 0, 0, 0),
                ),
            ),
            "lines": FakeActor(
                mode="lines",
                sha256="c" * 64,
                features=("bias", "food>=60", "wood>=35", "gold>=45", "own_knight>=1"),
                actions=eight,
                weights=(
                    (1, 2, 3, 4, 5, 6, 7, 8),
                    (0, 0, 0, 0, 0, 0, 0, 0),
                    (0, 0, 0, 0, 0, 0, 0, 0),
                    (0, 0, 0, 0, 0, 0, 0, 0),
                    (100, -100, 50, -50, 25, -25, 10, -10),
                ),
            ),
        }
        return features, actors

    def test_skips_all_zero_feature_preserving_indices_and_mode_specific_zeros(self) -> None:
        features, actors = self._fixture()
        with (
            patch.object(learned_facts, "FEATURES", features),
            patch.object(learned_actor, "load_actor", side_effect=lambda m: actors[m]),
        ):
            src = xs_scores.render()

        funcs = StrictXsParser(src).parse()
        # wood>=35 is index 1 (Goal 12101) and zero across all 3 models -> skipped.
        # gold>=45 is index 2 (Goal 12102) -> keeps 12102!
        # own_knight>=1 is index 3 (Goal 12103) -> keeps 12103!
        self.assertNotIn("12101", src)
        self.assertIn("12100", src)
        self.assertIn("12102", src)
        self.assertIn("12103", src)

        vm = XsVm(funcs)
        goals = {12000: 3, 12027: 0, 12100: 1, 12101: 1, 12102: 1, 12103: 1}
        vm.call("abPpoReset", goals)
        self.assertEqual(
            vm.writes,
            [(12100, 0), (12102, 0), (12103, 0), (12027, 1)],
        )
        self.assertEqual(goals[12101], 1)

        # In lines mode, only 12103 has nonzero weights; 12100 and 12102 are not read.
        goals[12100] = 1
        goals[12102] = 1
        goals[12103] = 1
        vm.call("abPpoScore", goals)
        self.assertEqual(goals[12027], 2)
        self.assertEqual([g for g in vm.reads if g >= 12100], [12103])
        self.assertEqual(goals[12010], 101)
        self.assertEqual(goals[12011], -98)
        self.assertEqual(goals[12017], -2)

        # In general mode, 12100 and 12102 are read, 12103 is not.
        goals[12000] = 1
        goals[12027] = 0
        vm.call("abPpoReset", goals)
        goals[12100] = 1
        goals[12102] = 1
        vm.call("abPpoScore", goals)
        self.assertEqual([g for g in vm.reads if g >= 12100], [12100, 12102])
        self.assertEqual(goals[12010], 20)
        self.assertEqual(goals[12011], -28)
        self.assertEqual(goals[12012], 5)
        self.assertEqual(goals[12013], -5)
        self.assertEqual(goals[12014], xs_scores.UNUSED_SCORE)
        self.assertEqual(goals[12017], 12)

    def test_wraps_long_if_lines_and_chunks_large_reset_cleanly(self) -> None:
        many_features = tuple(f"food>={i}" for i in range(110))
        eight = tuple(learned_scores.SLOTS.keys())
        big = 200_000_000
        # 8 actions with 9-digit weights exceed 200 chars on one line -> must wrap.
        actors = {
            "general": FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=0"),
                actions=eight,
                weights=(
                    (1, -2, 3, -4, 5, -6, 7, -8),
                    (big, -big, big, -big, big, -big, big, -big),
                ),
            ),
            "crowd": FakeActor(
                mode="crowd",
                sha256="b" * 64,
                features=("bias",),
                actions=("wait",),
                weights=((0,),),
            ),
            "lines": FakeActor(
                mode="lines",
                sha256="c" * 64,
                features=("bias", *many_features),
                actions=("wait",),
                weights=((0,), *((1,) for _ in many_features)),
            ),
        }
        with (
            patch.object(learned_facts, "FEATURES", many_features),
            patch.object(learned_actor, "load_actor", side_effect=lambda m: actors[m]),
        ):
            src = xs_scores.render()

        funcs = StrictXsParser(src).parse()
        for name, fn in funcs.items():
            if name == "abPpoReset" or name.startswith("abReset"):
                self.assertLess(fn.line_count, 100)
            else:
                self.assertLessEqual(fn.line_count, 900)

        vm = XsVm(funcs)
        goals = {12000: 1, 12027: 0, **{12100 + i: 1 for i in range(110)}}
        vm.call("abPpoReset", goals)
        self.assertEqual(vm.writes[-1], (12027, 1))
        self.assertEqual(len(vm.writes), 111)
        for i in range(110):
            self.assertEqual(goals[12100 + i], 0)

        goals[12100] = 1
        vm.call("abPpoScore", goals)
        self.assertEqual(goals[12027], 2)
        self.assertEqual(goals[12010], 1 + big)
        self.assertEqual(goals[12011], -2 - big)
        self.assertEqual(goals[12017], -8 - big)

    def test_validation_rejects_bad_weights_overflow_and_schema(self) -> None:
        features, base_actors = self._fixture()

        def assert_rejected(bad_general: FakeActor) -> None:
            actors = dict(base_actors)
            actors["general"] = bad_general
            with (
                patch.object(learned_facts, "FEATURES", features),
                patch.object(learned_actor, "load_actor", side_effect=lambda m: actors[m]),
            ):
                with self.assertRaises(ValueError):
                    xs_scores.render()

        # Float weight rejected (no float inference).
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=60"),
                actions=("knight", "wait"),
                weights=((1.5, 0), (1, -1)),  # type: ignore[arg-type]
            )
        )
        # Bool weight rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias",),
                actions=("knight", "wait"),
                weights=((True, 0),),  # type: ignore[arg-type]
            )
        )
        # Conservative 32-bit overflow rejected (sum of abs >= 1 << 30).
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=60"),
                actions=("knight", "wait"),
                weights=((600_000_000, 0), (-500_000_000, 0)),
            )
        )
        # Exact boundary 1 << 30 rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias",),
                actions=("knight", "wait"),
                weights=((1 << 30, 0),),
            )
        )
        # Missing bias rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("food>=60",),
                actions=("knight", "wait"),
                weights=((1, 2),),
            )
        )
        # Unknown feature not in FEATURES rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "stone>=100"),
                actions=("knight", "wait"),
                weights=((1, 2), (3, 4)),
            )
        )
        # Unknown action not in SLOTS rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias",),
                actions=("militia", "wait"),
                weights=((1, 2),),
            )
        )
        # Missing wait rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias",),
                actions=("knight",),
                weights=((1,),),
            )
        )
        # Mode mismatch rejected.
        assert_rejected(
            FakeActor(
                mode="crowd",
                sha256="a" * 64,
                features=("bias",),
                actions=("wait",),
                weights=((1,),),
            )
        )
        # Weight matrix row/column mismatch rejected.
        assert_rejected(
            FakeActor(
                mode="general",
                sha256="a" * 64,
                features=("bias", "food>=60"),
                actions=("wait",),
                weights=((1,),),
            )
        )


if __name__ == "__main__":
    unittest.main()
