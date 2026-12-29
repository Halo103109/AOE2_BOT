"""Sensitivity of terminal credit to frequency, with no games and no optimizer."""
from dataclasses import replace
from math import isclose
from unittest import TestCase

from opening_policy.credit import CLOCK, FIXED, FULL, SCHEDULES, Wake, review
from training.loop.rewards import gae, terminal


def wake(tick, **kwargs):
    return replace(Wake("test", 1, 1, "frozen", tick, 10, 0., True), **kwargs)


class CreditTests(TestCase):
    def test_fixed_is_identical_to_existing_gae_for_arbitrary_values(self):
        values = [.27, -.5, .3, -.3]
        points = [wake(i, critic=v) for i, v in zip([0, 2, 81, 900], values)]
        for label in ("win", "draw", "loss"):
            rows = review(points, target=label, stop_tick=1200, schedule=FIXED).rows
            advantages, targets = gae([0., 0., 0., 2 * terminal(label) - 1],
                                      values + [0.], [1.] * 4, lam=.95)
            self.assertEqual([r.advantage for r in rows], advantages)
            self.assertEqual([r.value_target for r in rows], targets)

    def test_thirty_minutes_same_clock_different_frequency(self):
        for spacing, steps in ((15, 120), (3, 600)):
            seq = [wake(sec * 10) for sec in range(0, 1801, spacing)]
            for schedule, expected in ((FIXED, .95 ** steps), (CLOCK, .25), (FULL, 1.)):
                rows = review(seq, target="win", stop_tick=18010, schedule=schedule).rows
                self.assertTrue(isclose(rows[0].terminal_coefficient, expected, rel_tol=1e-12))
                self.assertTrue(isclose(rows[0].advantage, expected, rel_tol=1e-12))
                self.assertEqual(rows[-1].terminal_coefficient, 1.)
                self.assertEqual(rows[-1].seconds, 1.)

    def test_full_return_at_every_wake(self):
        seq = [wake(0, critic=.1), wake(8, critic=.7, choice=False), wake(9, critic=-.1)]
        for label, expected in (("win", 1.), ("draw", 0.), ("loss", -1.)):
            result = review(seq, target=label, stop_tick=42, schedule=FULL)
            self.assertEqual([r.choice for r in result.rows], [True, False, True])
            for r, p in zip(result.rows, seq):
                self.assertAlmostEqual(r.value_target, expected)
                self.assertAlmostEqual(r.advantage, expected - p.critic)

    def test_irregular_clock_and_last_residual_are_distinct(self):
        seq = [wake(0, critic=.3), wake(9000, critic=.6), wake(13500, critic=-.2)]
        rows = review(seq, target="loss", stop_tick=99999, schedule=CLOCK).rows
        self.assertAlmostEqual(rows[1].advantage, -.2 - .6 + 2 ** (-.5) * (-1 + .2))
        self.assertAlmostEqual(rows[0].advantage, .6 - .3 + .5 * rows[1].advantage)
        self.assertAlmostEqual(rows[0].terminal_coefficient, 2 ** -1.5)
        self.assertNotAlmostEqual(rows[0].advantage, -rows[0].terminal_coefficient)

    def test_unresolved_keeps_identity_but_supplies_no_labels(self):
        for schedule in SCHEDULES:
            r = review([wake(0), wake(3)], target="unresolved", stop_tick=8, schedule=schedule)
            self.assertEqual((r.wake_count, r.stream, r.rows), (2, wake(0).stream, ()))
        with self.assertRaises(ValueError):
            review([wake(0)], target="fault", stop_tick=10, schedule=CLOCK)

    def test_wrong_timeline_generation_policy_and_nonfinite_critic(self):
        for bad in (wake(0), wake(10), wake(3, match="other"), wake(3, seat=2),
                    wake(3, policy="later"), wake(3, generation=2), wake(3, hz=1),
                    wake(3, critic=float("nan")), wake(3, choice=1)):
            for label in ("win", "unresolved"):
                with self.assertRaises(ValueError):
                    review([wake(0), bad], target=label, stop_tick=10, schedule=CLOCK)
        with self.assertRaises(ValueError):
            review([], target="loss", stop_tick=8, schedule=FULL)
