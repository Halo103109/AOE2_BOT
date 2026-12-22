"""Hand-derived cases for the scalar order oracle; standard library only."""
import random
import unittest

from tools.net_wave_oracle import simulate

DENSE = [1000, 1000, 1000]
ZERO = [0, 0, 0]


class Dense(unittest.TestCase):
    def test_bow_first_then_bows(self):
        # TC at 25/50/75; bow 0-35, bows 35-70 and 70-105 (20 s inside the window).
        self.assertEqual(simulate(DENSE, ZERO, 4, 0), dict(
            tc_idle=0, villagers=3, followup=55, bows=2, skirms=0,
            first_start=0, first_done=35, next_start=35, next_done=70))

    def test_skirm_first_then_bows(self):
        out = simulate(DENSE, ZERO, 7, 0)
        self.assertEqual((out['first_done'], out['next_start'], out['next_done']), (26, 26, 61))
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (1, 1, 35 + 29))

    def test_exact_completion_at_90(self):
        # Paid villager finishes at 15, then 40, 65 and exactly 90.
        out = simulate(DENSE, ZERO, 4, 15, 20)
        self.assertEqual(out['villagers'], 4)
        self.assertEqual(simulate(DENSE, ZERO, 4, 16)['villagers'], 3)
        # Busy 0-20, bow 20-55, follow-up bow 55-90 completes on the boundary.
        self.assertEqual((out['first_start'], out['first_done'], out['next_done']), (20, 55, 90))
        self.assertEqual((out['bows'], out['followup']), (2, 35))
        self.assertIsNone(simulate(DENSE, ZERO, 4, 0, 21)['next_done'])

    def test_phase_bounds(self):
        self.assertEqual(simulate(DENSE, ZERO, 4, 25)['villagers'], 3)  # 25, 50, 75
        self.assertEqual(simulate(DENSE, ZERO, 4, 1)['villagers'], 4)   # 1, 26, 51, 76


class Queue(unittest.TestCase):
    def test_busy_delays_first(self):
        out = simulate(DENSE, ZERO, 4, 0, 35)
        self.assertEqual((out['first_start'], out['first_done']), (35, 70))
        self.assertEqual((out['next_start'], out['next_done']), (70, None))
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (1, 0, 20))
        out = simulate(DENSE, ZERO, 7, 0, 35)
        self.assertEqual((out['first_done'], out['bows'], out['skirms'], out['followup']),
                         (61, 0, 1, 29))

    def test_busy_skirm_and_partial_followup(self):
        # Busy 0-20, skirm 20-46, bow 46-81, then 9 s of the next bow.
        out = simulate(DENSE, ZERO, 7, 15, 20)
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (1, 1, 44))

    def test_busy_does_not_count_as_first(self):
        out = simulate([1000, 25, 45], ZERO, 4, 0, 1)
        self.assertEqual((out['first_start'], out['first_done'], out['bows']), (1, 36, 1))
        self.assertEqual((out['next_start'], out['followup']), (None, 0))


class ZeroIncome(unittest.TestCase):
    def test_reserve_food_after_first(self):
        out = simulate([69, 26, 0], ZERO, 7, 0)
        self.assertEqual((out['tc_idle'], out['villagers'], out['skirms']), (65, 1, 1))
        self.assertEqual((out['next_start'], out['next_done']), (None, None))
        out = simulate([68, 26, 0], ZERO, 7, 0)
        self.assertEqual((out['tc_idle'], out['villagers']), (90, 0))

    def test_paid_villager_still_completes(self):
        out = simulate([68, 26, 0], ZERO, 7, 10)
        self.assertEqual((out['tc_idle'], out['villagers']), (80, 1))
        out = simulate([0, 25, 45], ZERO, 4, 25, 35)
        self.assertEqual((out['tc_idle'], out['villagers'], out['bows']), (65, 1, 1))

    def test_minimum_stock(self):
        out = simulate([0, 25, 45], ZERO, 4, 0)
        self.assertEqual((out['tc_idle'], out['villagers'], out['followup']), (90, 0, 0))
        self.assertEqual(simulate([19, 26, 0], ZERO, 7, 0)['skirms'], 1)


class Accrual(unittest.TestCase):
    def test_income_arrives_at_end_of_second(self):
        # 49 food + 1/s: affordable after t=0, then 25 s idle after each villager.
        out = simulate([49, 25, 45], [60, 0, 0], 4, 0)
        self.assertEqual((out['tc_idle'], out['villagers']), (1 + 25 + 14, 2))

    def test_fractional_income_rounds_up(self):
        out = simulate([50, 25, 45], [0, 25, 45], 4, 0)  # 60 s for either resource
        self.assertEqual((out['next_start'], out['followup'], out['tc_idle']), (60, 30, 65))
        out = simulate([50, 25, 45], [0, 24, 45], 4, 0)  # 62.5 s of wood -> 63
        self.assertEqual((out['next_start'], out['followup']), (63, 27))

    def test_dense_income_never_idles(self):
        out = simulate([50, 25, 45], [120, 60, 90], 4, 0)
        self.assertEqual((out['tc_idle'], out['villagers'], out['bows']), (0, 3, 2))

    def test_invariants(self):
        rng = random.Random(33)
        for _ in range(500):
            first = rng.choice((4, 7))
            stock = [rng.randint(19, 160), rng.randint(26, 150), rng.randint(45, 180)]
            income = [rng.randint(0, 400) for _ in range(3)]
            phase, busy = rng.randint(0, 25), rng.randint(0, 35)
            out = simulate(stock, income, first, phase, busy)
            self.assertEqual(out['first_start'], busy)
            self.assertEqual(out['first_done'], busy + (35 if first == 4 else 26))
            self.assertEqual(out['skirms'], int(first == 7))
            self.assertEqual(out['bows'] - int(first == 4), out['followup'] // 35)
            self.assertLessEqual(out['followup'], 90 - out['first_done'])
            work = 90 - out['tc_idle']
            self.assertLessEqual(phase + 25*(out['villagers'] - (phase > 0)), work)
            self.assertLess(work - phase - 25*(out['villagers'] - (phase > 0)), 25)
            self.assertEqual(out, simulate(tuple(stock), tuple(income), first, phase, busy))


class Rejects(unittest.TestCase):
    def test_invalid_inputs(self):
        cases = [
            (([True, 26, 0], ZERO, 7, 0), {}),
            (([19, 26, 0], [0, False, 0], 7, 0), {}),
            ((DENSE, ZERO, True, 0), {}),
            ((DENSE, ZERO, 4, False), {}),
            ((DENSE, ZERO, 4, 0), {'busy': True}),
            (([-1, 26, 0], ZERO, 7, 0), {}),
            ((DENSE, [0, -1, 0], 4, 0), {}),
            ((DENSE, ZERO, 4, -1), {}),
            ((DENSE, ZERO, 4, 26), {}),
            ((DENSE, ZERO, 4, 0), {'busy': -1}),
            ((DENSE, ZERO, 4, 0), {'busy': 36}),
            (([1000, 1000], ZERO, 4, 0), {}),
            ((DENSE, [0, 0, 0, 0], 4, 0), {}),
            (('abc', ZERO, 4, 0), {}),
            (([19.0, 26, 0], ZERO, 7, 0), {}),
            ((DENSE, ZERO, 5, 0), {}),
            ((DENSE, ZERO, 4.0, 0), {}),
            ((DENSE, ZERO, 4, 1.0), {}),
            (([18, 26, 0], ZERO, 7, 0), {}),
            (([19, 25, 0], ZERO, 7, 0), {}),
            (([0, 24, 45], ZERO, 4, 0), {}),
            (([0, 25, 44], ZERO, 4, 0), {}),
        ]
        for args, kw in cases:
            with self.subTest(args=args, kw=kw), self.assertRaises(ValueError):
                simulate(*args, **kw)


if __name__ == '__main__':
    unittest.main()
