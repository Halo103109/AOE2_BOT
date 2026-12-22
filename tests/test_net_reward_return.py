"""Unit tests for tools.net_reward_return (synthetic margins only)."""

from __future__ import annotations

import math
import unittest

from tools.net_reward_return import potential, trajectory

BAD_NUMBERS = (True, False, None, "1", 1j, math.nan, math.inf, -math.inf, 10**400)


class PotentialTests(unittest.TestCase):
    def test_formula_sign_and_bound(self) -> None:
        self.assertEqual(potential(0), 0.0)
        self.assertAlmostEqual(potential(300), 0.25 * math.tanh(1))
        self.assertAlmostEqual(potential(50, scale=100), 0.25 * math.tanh(0.5))
        self.assertEqual(potential(-120), -potential(120))
        self.assertLess(potential(100), potential(200))
        self.assertEqual(potential(1e308, scale=1e-300), 0.25)

    def test_rejects_bad_input(self) -> None:
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    potential(bad)
                with self.assertRaises(ValueError):
                    potential(1, scale=bad)
        for scale in (0, 0.0, -300):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                potential(1, scale=scale)


class TrajectoryTests(unittest.TestCase):
    def test_truncated_result(self) -> None:
        margins = [0, 150, -60]
        result = trajectory(margins)
        phi = [potential(margin) for margin in margins]
        self.assertEqual(
            list(result), ["steps", "total", "start", "end", "terminal", "outcome"]
        )
        self.assertEqual(result["steps"], [phi[1] - phi[0], phi[2] - phi[1]])
        self.assertAlmostEqual(result["total"], phi[2] - phi[0])
        self.assertEqual((result["start"], result["end"]), (phi[0], phi[2]))
        self.assertIs(result["terminal"], False)
        self.assertIsNone(result["outcome"])
        self.assertEqual(margins, [0, 150, -60])

    def test_holding_an_advantage_pays_nothing(self) -> None:
        for margin in (240, -240):
            for length in (2, 10_000):
                with self.subTest(margin=margin, length=length):
                    result = trajectory([margin] * length)
                    self.assertEqual(result["steps"], [0.0] * (length - 1))
                    self.assertEqual(result["total"], 0.0)

    def test_returning_to_the_start_pays_nothing(self) -> None:
        for laps in (1, 1_000):
            with self.subTest(laps=laps):
                result = trajectory([40] + [310, -170, 40] * laps)
                self.assertTrue(any(result["steps"]))
                self.assertAlmostEqual(result["total"], 0.0, places=12)

    def test_splitting_steps_keeps_the_total(self) -> None:
        for outcome in (None, -1, 0, 1):
            with self.subTest(outcome=outcome):
                coarse = trajectory([-100, 400], outcome=outcome)
                fine = trajectory(list(range(-100, 401)), outcome=outcome)
                self.assertAlmostEqual(coarse["total"], fine["total"], places=12)

    def test_real_draw_differs_from_truncation(self) -> None:
        margins = [0, 200, 200]
        cut = trajectory(margins)
        draw = trajectory(margins, outcome=0)
        self.assertAlmostEqual(cut["total"], potential(200))
        self.assertEqual(cut["end"], potential(200))
        self.assertEqual(draw["steps"], [potential(200), -potential(200)])
        self.assertEqual(draw["total"], 0.0)
        self.assertEqual(draw["end"], 0.0)
        self.assertIs(draw["terminal"], True)
        self.assertEqual(draw["outcome"], 0)

    def test_terminal_total_ignores_length_and_path(self) -> None:
        for outcome in (-1, 0, 1):
            short = trajectory([90, 0], outcome=outcome)
            long = trajectory([90] + [500, -500] * 2_000, outcome=outcome)
            with self.subTest(outcome=outcome):
                self.assertAlmostEqual(short["total"], outcome - potential(90))
                self.assertAlmostEqual(short["total"], long["total"], places=12)

    def test_outcome_changes_only_the_last_step(self) -> None:
        margins = [10, 80, -30, 700]
        cut = trajectory(margins)
        for outcome in (-1, 0, 1):
            with self.subTest(outcome=outcome):
                result = trajectory(margins, outcome=outcome)
                self.assertEqual(result["steps"][:-1], cut["steps"][:-1])
                self.assertEqual(result["steps"][-1], outcome - potential(-30))

    def test_win_and_loss_outrank_any_truncation(self) -> None:
        for start in (-1e9, -300, 0, 300, 1e9):
            with self.subTest(start=start):
                win = trajectory([start, -1e9], outcome=1)["total"]
                loss = trajectory([start, 1e9], outcome=-1)["total"]
                self.assertGreater(win, trajectory([start, 1e9])["total"])
                self.assertLess(loss, trajectory([start, -1e9])["total"])

    def test_swapping_sides_negates_the_return(self) -> None:
        margins = [25, -90, 410]
        flipped = [-margin for margin in margins]
        for outcome in (None, 1):
            with self.subTest(outcome=outcome):
                ours = trajectory(margins, outcome=outcome)
                theirs = trajectory(flipped, outcome=None if outcome is None else -outcome)
                self.assertEqual(ours["steps"], [-step for step in theirs["steps"]])
                self.assertEqual(ours["total"], -theirs["total"])

    def test_scale_is_applied(self) -> None:
        result = trajectory([0, 50], scale=100)
        self.assertEqual(result["total"], potential(50, scale=100))

    def test_rejects_bad_margins(self) -> None:
        for bad in (None, 5, "12", (1, 2), {1: 2}, iter([1, 2]), [], [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trajectory(bad)
        for bad in BAD_NUMBERS:
            for margins in ([bad, 1], [1, bad], [1, bad, 1]):
                for outcome in (None, 1):
                    with self.subTest(margins=margins, outcome=outcome):
                        with self.assertRaises(ValueError):
                            trajectory(margins, outcome=outcome)

    def test_rejects_bad_outcome_and_scale(self) -> None:
        for bad in (True, False, 1.0, 0.0, 2, -2, "1", math.nan, [1]):
            with self.subTest(outcome=bad), self.assertRaises(ValueError):
                trajectory([0, 1], outcome=bad)
        for bad in (*BAD_NUMBERS, 0, -1):
            with self.subTest(scale=bad), self.assertRaises(ValueError):
                trajectory([0, 1], scale=bad)


if __name__ == "__main__":
    unittest.main()
