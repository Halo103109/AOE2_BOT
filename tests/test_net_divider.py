"""Standalone interpreter and exhaustive proofs for tools.net_divider."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from fractions import Fraction
import math
import random
import re
import struct
import unittest

from tools.net_divider import (
    MAX_BIN,
    MAX_DIVISOR,
    MAX_GOAL,
    MIN_DIVISOR,
    MIN_GOAL,
    chunks,
)

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

_ACTION_RE = re.compile(
    r"^\(up-modify-goal ([1-9][0-9]*) (c:max|c:min|c:\*|c:\+|c:-|c:/) (-?(?:0|[1-9][0-9]*))\)$"
)


def _check_int32(value: int, context: str) -> int:
    if value < INT32_MIN or value > INT32_MAX:
        raise OverflowError(f"{context}: signed 32-bit overflow ({value})")
    return value


def div_half_up_away(a: int, b: int) -> int:
    """Exact integer round-to-nearest with ties away from zero (ROUND_HALF_UP)."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    if a >= 0:
        return (2 * a + b) // (2 * b)
    return -((2 * (-a) + b) // (2 * b))


def div_half_up_pos_inf(a: int, b: int) -> int:
    """Exact integer round-to-nearest with ties toward +infinity (floor(a/b + 1/2))."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    return (2 * a + b) // (2 * b)


def div_ties_to_even(a: int, b: int) -> int:
    """Exact integer round-to-nearest with ties to even (ROUND_HALF_EVEN)."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    q, r = divmod(a, b)
    twice_r = 2 * r
    if twice_r < b:
        return q
    if twice_r > b:
        return q + 1
    return q if q % 2 == 0 else q + 1


def div_trunc(a: int, b: int) -> int:
    """Exact integer truncating division toward zero (C/C++ signed integer /)."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    if a >= 0:
        return a // b
    return -((-a) // b)


def div_floor(a: int, b: int) -> int:
    """Exact integer floor division toward -infinity (Python //)."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    return a // b


def div_float_ties_to_even(a: int, b: int) -> int:
    """IEEE-754 float64 round-to-nearest ties-to-even."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    return round(a / b)


def div_float_half_up_away(a: int, b: int) -> int:
    """IEEE-754 float64 round-to-nearest ties away from zero."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    q = a / b
    return int(math.floor(q + 0.5)) if q >= 0.0 else -int(math.floor(-q + 0.5))


def div_float_half_up_pos_inf(a: int, b: int) -> int:
    """IEEE-754 float64 round-to-nearest ties toward +infinity."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    return int(math.floor(a / b + 0.5))


def div_float32_ties_to_even(a: int, b: int) -> int:
    """IEEE-754 float32 round-to-nearest ties-to-even."""
    if b <= 0:
        raise ValueError("divisor must be positive")
    f32 = struct.unpack("<f", struct.pack("<f", a / b))[0]
    return round(f32)


DIV_MODES = {
    "half_up_away": div_half_up_away,
    "half_up_pos_inf": div_half_up_pos_inf,
    "ties_to_even": div_ties_to_even,
    "float_ties_to_even": div_float_ties_to_even,
    "float_half_up_away": div_float_half_up_away,
    "float_half_up_pos_inf": div_float_half_up_pos_inf,
    "float32_ties_to_even": div_float32_ties_to_even,
    "trunc": div_trunc,
    "floor": div_floor,
}

NEAREST_INTEGER_MODES = ("half_up_away", "half_up_pos_inf", "ties_to_even")
NEAREST_FLOAT_MODES = (
    "float_ties_to_even",
    "float_half_up_away",
    "float_half_up_pos_inf",
    "float32_ties_to_even",
)
ALL_NEAREST_MODES = NEAREST_INTEGER_MODES + NEAREST_FLOAT_MODES


def parse_actions(
    actions: tuple[str, ...],
    expected_goal: int,
    *,
    require_max_zero: bool = True,
) -> list[tuple[str, int]]:
    """Parse and validate a single-goal constant-integer PER action sequence."""
    if type(actions) is not tuple:
        raise TypeError(f"actions must be a tuple, got {type(actions).__name__}")
    parsed: list[tuple[str, int]] = []
    for idx, line in enumerate(actions):
        if type(line) is not str:
            raise TypeError(f"action[{idx}] must be str, got {type(line).__name__}")
        match = _ACTION_RE.match(line)
        if match is None:
            raise ValueError(f"disallowed PER action syntax at [{idx}]: {line!r}")
        goal_id = int(match.group(1))
        op = match.group(2)
        operand = int(match.group(3))
        if goal_id != expected_goal:
            raise ValueError(
                f"action[{idx}] targets goal {goal_id}, expected {expected_goal}"
            )
        _check_int32(operand, f"action[{idx}] operand")
        if op == "c:max" and require_max_zero and operand != 0:
            raise ValueError(f"action[{idx}] c:max operand must be 0, got {operand}")
        if op == "c:/" and operand <= 0:
            raise ValueError(f"action[{idx}] c:/ divisor must be > 0, got {operand}")
        parsed.append((op, operand))
    return parsed


def execute_parsed(
    ops: list[tuple[str, int]],
    initial: int,
    mode: str,
) -> tuple[int, list[tuple[str, int, int, int]]]:
    """Execute parsed PER ops under signed 32-bit arithmetic with full trace.

    Returns ``(final_value, trace)`` where each trace item is
    ``(op, operand, value_before, value_after)``.
    """
    if mode not in DIV_MODES:
        raise ValueError(f"unknown division mode: {mode!r}")
    div_fn = DIV_MODES[mode]
    val = _check_int32(initial, "initial value")
    trace: list[tuple[str, int, int, int]] = []
    for idx, (op, operand) in enumerate(ops):
        before = val
        if op == "c:max":
            val = max(val, operand)
        elif op == "c:min":
            val = min(val, operand)
        elif op == "c:*":
            val = val * operand
        elif op == "c:+":
            val = val + operand
        elif op == "c:-":
            val = val - operand
        elif op == "c:/":
            val = div_fn(val, operand)
        else:
            raise AssertionError(f"unexpected operator {op!r}")
        _check_int32(val, f"step {idx} ({op} {operand})")
        trace.append((op, operand, before, val))
    return val, trace


def execute_actions(
    actions: tuple[str, ...],
    goal: int,
    initial: int,
    mode: str,
) -> int:
    """Parse and run PER actions on a single goal under ``mode``."""
    ops = parse_actions(actions, expected_goal=goal)
    final, _ = execute_parsed(ops, initial, mode)
    return final


def target_bin(n: int, d: int) -> int:
    return max(0, min(MAX_BIN, n // d))


class _IntSubclass(int):
    pass


class TestInterpreterSelfCheck(unittest.TestCase):
    """Verify the standalone interpreter's integer rounding and guards."""

    def test_integer_rounding_matches_exact_fraction_and_decimal(self) -> None:
        for b in (1, 2, 3, 4, 5, 7, 10, 20, 30, 200):
            for a in range(-4 * b, 4 * b + 1):
                exact = Fraction(a, b)
                self.assertEqual(div_ties_to_even(a, b), round(exact))
                # Compare against Decimal for terminating binary/decimal denominators.
                if b in (1, 2, 4, 5, 10, 20, 200):
                    dec = Decimal(a) / Decimal(b)
                    self.assertEqual(
                        div_half_up_away(a, b),
                        int(dec.to_integral_value(rounding=ROUND_HALF_UP)),
                    )
                    self.assertEqual(
                        div_ties_to_even(a, b),
                        int(dec.to_integral_value(rounding=ROUND_HALF_EVEN)),
                    )
                # Explicit half-integer tie checks for half_up variants.
                if (2 * a) % b == 0 and a % b != 0:
                    # Exact half-integer (k + 0.5)
                    self.assertEqual(div_half_up_pos_inf(a, b), (a // b) + 1)
                    expected_away = (a // b) + 1 if a > 0 else (a // b)
                    self.assertEqual(div_half_up_away(a, b), expected_away)

    def test_interpreter_rejects_disallowed_ops_and_overflow(self) -> None:
        bad_sequences = [
            ("(up-modify-goal 10 c:= 5)",),
            ("(up-modify-goal 10 c:z/ 2)",),
            ("(up-modify-goal 10 g:+ 11)",),
            ("(up-modify-goal 10 s:= 363)",),
            ("(up-modify-goal 11 c:max 0)",),
            ("(up-modify-goal 10 c:max 1)",),
            ("(up-modify-goal 10 c:/ 0)",),
            ("(up-modify-goal 10 c:/ -2)",),
            ("(up-compare-goal 10 c:> 0)",),
            ("(set-goal 10 0)",),
            (" (up-modify-goal 10 c:max 0)",),
        ]
        for seq in bad_sequences:
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                parse_actions(seq, expected_goal=10)

        with self.assertRaises(OverflowError):
            ops = parse_actions(("(up-modify-goal 10 c:* 2)",), expected_goal=10)
            execute_parsed(ops, INT32_MAX, "ties_to_even")
        with self.assertRaises(OverflowError):
            ops = parse_actions(("(up-modify-goal 10 c:- 1)",), expected_goal=10)
            execute_parsed(ops, INT32_MIN, "ties_to_even")


class TestNetDividerInterfaceAndSyntax(unittest.TestCase):
    def test_valid_boundary_goals_and_divisors(self) -> None:
        for goal in (MIN_GOAL, 12126, MAX_GOAL):
            seq1 = chunks(goal, 1)
            self.assertIs(type(seq1), tuple)
            self.assertEqual(
                seq1,
                (
                    f"(up-modify-goal {goal} c:max 0)",
                    f"(up-modify-goal {goal} c:min 15)",
                ),
            )
            parse_actions(seq1, expected_goal=goal)

            for d in (2, 10, 15, MAX_DIVISOR):
                seq = chunks(goal, d)
                self.assertIs(type(seq), tuple)
                self.assertTrue(all(type(item) is str for item in seq))
                # First two steps always clamp raw value to [0, 15 * d].
                self.assertEqual(seq[0], f"(up-modify-goal {goal} c:max 0)")
                self.assertEqual(seq[1], f"(up-modify-goal {goal} c:min {15 * d})")
                ops = parse_actions(seq, expected_goal=goal)
                self.assertEqual(
                    ops,
                    [
                        ("c:max", 0),
                        ("c:min", 15 * d),
                        ("c:*", 2),
                        ("c:-", d - 1),
                        ("c:/", 2 * d),
                    ],
                )

    def test_rejects_invalid_types_and_ranges(self) -> None:
        bad_types: tuple[object, ...] = (
            True,
            False,
            1.0,
            10.0,
            "10",
            None,
            [10],
            _IntSubclass(10),
        )
        for bad in bad_types:
            with self.subTest(arg="goal", bad=repr(bad)):
                with self.assertRaises(TypeError):
                    chunks(bad, 10)  # type: ignore[arg-type]
            with self.subTest(arg="divisor", bad=repr(bad)):
                with self.assertRaises(TypeError):
                    chunks(10, bad)  # type: ignore[arg-type]

        for bad_goal in (-100, -1, 0, MAX_GOAL + 1, 100_000):
            with self.subTest(bad_goal=bad_goal), self.assertRaises(ValueError):
                chunks(bad_goal, 10)

        for bad_div in (-10, -1, 0, MAX_DIVISOR + 1, 1000):
            with self.subTest(bad_div=bad_div), self.assertRaises(ValueError):
                chunks(10, bad_div)


class TestNetDividerMathematicalProof(unittest.TestCase):
    def test_exhaustive_domain_all_divisors_all_nearest_modes(self) -> None:
        """Exhaustively prove correctness and invariants for all d=1..100, x=0..15*d."""
        goal = 12126
        for d in range(MIN_DIVISOR, MAX_DIVISOR + 1):
            actions = chunks(goal, d)
            ops = parse_actions(actions, expected_goal=goal)
            self.assertEqual(ops[0], ("c:max", 0))
            self.assertEqual(ops[1], ("c:min", MAX_BIN * d))

            for x in range(0, MAX_BIN * d + 1):
                expected = target_bin(x, d)
                first_val, trace = execute_parsed(ops, x, "ties_to_even")
                self.assertEqual(first_val, expected)

                # Verify intermediate clamping and mathematical distance bound.
                self.assertEqual(trace[0][3], x)
                self.assertEqual(trace[1][3], x)
                if d >= 2:
                    div_op, den, num, quotient = trace[-1]
                    self.assertEqual(div_op, "c:/")
                    self.assertEqual(den, 2 * d)
                    self.assertEqual(num, 2 * x + 1 - d)
                    self.assertEqual(quotient, expected)
                    # Negative numerator happens ONLY when 2*x < d - 1 (subset of x < d).
                    self.assertEqual(num < 0, 2 * x < d - 1)
                    if num < 0:
                        self.assertLess(x, d)
                    if x >= d:
                        self.assertGreater(num, 0)
                    # Exact integer proof of |num / den - expected| <= (d - 1) / (2 * d) < 1/2:
                    # |num - expected * den| <= d - 1  <=>  2 * |num - expected * den| <= den - 2 < den.
                    diff = abs(num - expected * den)
                    self.assertLessEqual(diff, d - 1)
                    self.assertLess(2 * diff, den)

                # Check every other nearest-integer and floating-point nearest mode.
                for mode in ALL_NEAREST_MODES:
                    if mode == "ties_to_even":
                        continue
                    got, _ = execute_parsed(ops, x, mode)
                    self.assertEqual(got, expected, f"d={d} x={x} mode={mode}")

    def test_signed_int32_boundaries_and_brute_force_samples(self) -> None:
        """Verify signed 32-bit extremes, edges around 0 and 15*d, and random samples."""
        rng = random.Random(20260420)
        goal = 16384
        for d in range(MIN_DIVISOR, MAX_DIVISOR + 1):
            actions = chunks(goal, d)
            ops = parse_actions(actions, expected_goal=goal)
            samples = [
                INT32_MIN,
                INT32_MIN + 1,
                -1_000_000_000,
                -15 * d - 1,
                -15 * d,
                -d - 1,
                -d,
                -2,
                -1,
                0,
                1,
                d - 1,
                d,
                d + 1,
                15 * d - 1,
                15 * d,
                15 * d + 1,
                16 * d,
                100_000,
                1_000_000_000,
                INT32_MAX - 1,
                INT32_MAX,
            ]
            samples.extend(rng.randint(INT32_MIN, INT32_MAX) for _ in range(64))
            for n in samples:
                expected = target_bin(n, d)
                for mode in ALL_NEAREST_MODES:
                    got, trace = execute_parsed(ops, n, mode)
                    self.assertEqual(got, expected, f"d={d} n={n} mode={mode}")
                    # Clamped range [0, 15 * d] after first two steps.
                    self.assertGreaterEqual(trace[1][3], 0)
                    self.assertLessEqual(trace[1][3], MAX_BIN * d)

    def test_naive_division_fails_under_nearest_rounding(self) -> None:
        """Show why raw c:/ d fails when c:/ rounds to nearest for every d >= 2."""
        goal = 12126
        for d in range(2, MAX_DIVISOR + 1):
            naive = (
                f"(up-modify-goal {goal} c:max 0)",
                f"(up-modify-goal {goal} c:min {15 * d})",
                f"(up-modify-goal {goal} c:/ {d})",
            )
            # At n = d - 1, true bin is 0, but (d - 1) / d >= 0.5 rounds to 1.
            n = d - 1
            self.assertEqual(target_bin(n, d), 0)
            self.assertEqual(execute_actions(naive, goal, n, "half_up_away"), 1)
            self.assertEqual(execute_actions(naive, goal, n, "half_up_pos_inf"), 1)
            # For d >= 3, (d - 1) / d > 0.5 strictly, so ties-to-even also fails at d - 1;
            # for d == 2, 1/2 ties to 0, while 3/2 = 1.5 ties to 2 != 1.
            tie_fail_n = 3 if d == 2 else d - 1
            self.assertNotEqual(
                execute_actions(naive, goal, tie_fail_n, "ties_to_even"),
                target_bin(tie_fail_n, d),
            )

    def test_not_applicable_to_truncating_or_floor_division(self) -> None:
        """Prove this sequence MUST NOT be used if engine c:/ truncates or floors."""
        goal = 12126
        # For d == 1, no division is emitted, so trunc/floor still match.
        for n in (-1, 0, 7, 15, 16, INT32_MIN, INT32_MAX):
            self.assertEqual(
                execute_actions(chunks(goal, 1), goal, n, "trunc"),
                target_bin(n, 1),
            )
            self.assertEqual(
                execute_actions(chunks(goal, 1), goal, n, "floor"),
                target_bin(n, 1),
            )

        # For EVERY d in 2..100, truncating and floor division fail at n = d and n = 15 * d.
        for d in range(2, MAX_DIVISOR + 1):
            actions = chunks(goal, d)
            ops = parse_actions(actions, expected_goal=goal)
            for mode in ("trunc", "floor"):
                got_d, _ = execute_parsed(ops, d, mode)
                self.assertEqual(got_d, 0)
                self.assertNotEqual(got_d, target_bin(d, d))

                got_cap, _ = execute_parsed(ops, MAX_BIN * d, mode)
                self.assertEqual(got_cap, MAX_BIN - 1)
                self.assertNotEqual(got_cap, target_bin(MAX_BIN * d, d))

        # Concrete project divisors: food/wood (d=10) and gold (d=15).
        self.assertEqual(execute_actions(chunks(goal, 10), goal, 10, "trunc"), 0)
        self.assertEqual(execute_actions(chunks(goal, 10), goal, 150, "trunc"), 14)
        self.assertEqual(execute_actions(chunks(goal, 15), goal, 15, "trunc"), 0)
        self.assertEqual(execute_actions(chunks(goal, 15), goal, 225, "trunc"), 14)


if __name__ == "__main__":
    unittest.main()
