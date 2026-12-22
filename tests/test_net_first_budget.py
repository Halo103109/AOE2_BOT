"""Hand-derived cases for the low-wood first-order economy reference; stdlib only."""
import random
import unittest

from tools.net_first_budget import simulate

DENSE = [1000, 1000, 1000]
ZERO = [0, 0, 0]


def run(stock, income, order, phase=0, busy=0, **kw):
    return simulate(stock, income, order, phase=phase, busy=busy, **kw)


class WholeSeconds(unittest.TestCase):
    def test_dense_bow_first(self):
        # Villagers paid at 0/25/50/75, three done; bow 0-35, follow-up bows 35-70 and 70-105 (20 s inside).
        self.assertEqual(run(DENSE, ZERO, 4), dict(
            tc_idle=0, villagers=3, bows=2, skirms=0, followup=55, house_delay=None,
            remaining60=(800*60, 925*60, 865*60)))

    def test_dense_skirm_first(self):
        # Skirm 0-26, bows 26-61 and 61-96 (29 s inside the window).
        out = run(DENSE, ZERO, 7)
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (1, 1, 64))
        self.assertEqual(out['remaining60'], ((1000-19-200)*60, (1000-26-50)*60, 910*60))

    def test_completion_exactly_at_window_end(self):
        # Paid villager ends at 15, then 40, 65 and exactly 90.
        self.assertEqual(run(DENSE, ZERO, 4, 15)['villagers'], 4)
        self.assertEqual(run(DENSE, ZERO, 4, 16)['villagers'], 3)
        # Busy 0-20, bow 20-55, follow-up 55-90 lands on the boundary.
        out = run(DENSE, ZERO, 4, 0, 20)
        self.assertEqual((out['bows'], out['followup']), (2, 35))
        self.assertEqual(run(DENSE, ZERO, 4, 0, 21)['bows'], 1)
        self.assertEqual(run(DENSE, ZERO, 4, 25, seconds=25)['villagers'], 1)
        self.assertEqual(run(DENSE, ZERO, 4, 25, seconds=24)['villagers'], 0)

    def test_busy_unit_not_counted(self):
        out = run(DENSE, ZERO, 4, 0, 35)  # busy 0-35, bow 35-70, follow-up 70-105
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (1, 0, 20))
        out = run(DENSE, ZERO, 7, 0, 35)  # skirm 35-61, bow 61-96
        self.assertEqual((out['bows'], out['skirms'], out['followup']), (0, 1, 29))

    def test_short_window(self):
        out = run(DENSE, ZERO, 7, seconds=1)
        self.assertEqual((out['tc_idle'], out['villagers'], out['skirms']), (0, 0, 0))
        out = run(DENSE, ZERO, 7, seconds=1, house_due=0)
        self.assertEqual(out['house_delay'], 0)
        self.assertEqual(out['remaining60'][1], (1000-26-25)*60)


class Limits(unittest.TestCase):
    def test_minimum_stock_for_each_order(self):
        out = run([0, 25, 45], ZERO, 4)
        self.assertEqual(out, dict(tc_idle=90, villagers=0, bows=1, skirms=0, followup=0,
                                   house_delay=None, remaining60=(0, 0, 0)))
        out = run([19, 26, 0], ZERO, 7)
        self.assertEqual((out['skirms'], out['remaining60']), (1, (0, 0, 0)))

    def test_phase_and_busy_bounds(self):
        self.assertEqual(run(DENSE, ZERO, 4, 25)['villagers'], 3)  # 25, 50, 75
        self.assertEqual(run(DENSE, ZERO, 4, 1)['villagers'], 4)   # 1, 26, 51, 76
        out = run([0, 25, 45], ZERO, 4, 25, 35)
        self.assertEqual((out['tc_idle'], out['villagers'], out['bows']), (65, 1, 1))

    def test_paid_villager_counts_without_food(self):
        out = run([19, 26, 0], ZERO, 7, 10)
        self.assertEqual((out['tc_idle'], out['villagers']), (80, 1))

    def test_house_due_at_last_second(self):
        out = run([0, 50, 45], ZERO, 4, house_due=89)
        self.assertEqual((out['house_delay'], out['remaining60']), (0, (0, 0, 0)))
        out = run([0, 49, 45], ZERO, 4, house_due=89)
        self.assertEqual((out['house_delay'], out['remaining60']), (1, (0, 24*60, 0)))

    def test_sixtieth_accrual(self):
        # 1/60 wood per second: 24 wood + 60 s reaches the 25 wood house exactly.
        out = run([0, 49, 45], [0, 1, 0], 4, house_due=0)
        self.assertEqual(out['house_delay'], 60)
        self.assertEqual(out['remaining60'], (0, 30, 0))
        out = run([0, 49, 45], [0, 1, 0], 4, house_due=0, seconds=60)
        self.assertEqual((out['house_delay'], out['remaining60']), (60, (0, 24*60 + 60, 0)))

    def test_food_income_between_villagers(self):
        # 49 food + 1/s: first villager paid at t=1, then 25 s idle until 75 food.
        out = run([49, 25, 45], [60, 0, 0], 4)
        self.assertEqual((out['tc_idle'], out['villagers']), (1 + 25 + 14, 2))


class Arrears(unittest.TestCase):
    def test_unpaid_house_truncates_to_window_end(self):
        out = run([0, 25, 45], ZERO, 4, house_due=10)
        self.assertEqual((out['house_delay'], out['remaining60']), (80, (0, 0, 0)))
        out = run([0, 25, 45], ZERO, 4, house_due=10, seconds=30)
        self.assertEqual(out['house_delay'], 20)

    def test_owed_house_blocks_followup_until_paid(self):
        # 1 wood/s. House owed from 0, paid at 25. Bow 0-35; at 35 only 10 wood,
        # follow-up paid at 50 and done at 85, the next one paid at 85 spends the gold.
        out = run([0, 25, 135], [0, 60, 0], 4, house_due=0)
        self.assertEqual(out, dict(tc_idle=90, villagers=0, bows=2, skirms=0, followup=35 + 5,
                                   house_delay=25, remaining60=(0, 15*60, 0)))
        # Without the house: bows 35-70 and 70-105, then gold runs out.
        out = run([0, 25, 135], [0, 60, 0], 4)
        self.assertEqual((out['bows'], out['followup'], out['remaining60']),
                         (2, 55, (0, 40*60, 0)))

    def test_tc_ignores_owed_house(self):
        out = run([1019, 26, 0], ZERO, 7, house_due=0)
        self.assertEqual((out['tc_idle'], out['villagers'], out['house_delay']), (0, 3, 90))

    def test_first_order_cannot_borrow(self):
        with self.assertRaises(ValueError):
            run([0, 24, 45], [0, 6000, 0], 4)
        with self.assertRaises(ValueError):
            run([18, 26, 0], [6000, 0, 0], 7)


class Priority(unittest.TestCase):
    STOCK = [19 + 50, 26 + 25, 45]  # skirm, one villager, then 25 wood + 45 gold

    def test_house_before_tc_and_range_at_t0(self):
        out = run(self.STOCK, ZERO, 7, house_due=0)
        self.assertEqual(out, dict(tc_idle=65, villagers=1, bows=0, skirms=1, followup=0,
                                   house_delay=0, remaining60=(0, 0, 45*60)))

    def test_house_beats_bow_in_same_second(self):
        # Skirm 0-26; at 26 the house takes the last 25 wood ahead of the bow.
        out = run(self.STOCK, ZERO, 7, house_due=26)
        self.assertEqual((out['bows'], out['followup'], out['house_delay']), (0, 0, 0))
        self.assertEqual(out['remaining60'], (0, 0, 45*60))

    def test_bow_paid_before_later_house(self):
        out = run(self.STOCK, ZERO, 7, house_due=27)
        self.assertEqual((out['bows'], out['followup'], out['house_delay']), (1, 35, 63))
        self.assertEqual(out['remaining60'], (0, 0, 0))
        self.assertEqual(run(self.STOCK, ZERO, 7)['remaining60'], (0, 0, 0))

    def test_house_tc_and_bow_pay_in_same_second(self):
        # Phase ends at 1, villagers paid at 1 and 26; skirm 0-26, bow paid at 26.
        stock = [19 + 100, 26 + 25 + 25, 45]
        out = run(stock, ZERO, 7, 1, 0, house_due=26)
        self.assertEqual(out, dict(tc_idle=39, villagers=3, bows=1, skirms=1, followup=35,
                                   house_delay=0, remaining60=(0, 0, 0)))
        # One wood short: house and villager are paid, the bow waits forever.
        out = run([119, 75, 45], ZERO, 7, 1, 0, house_due=26)
        self.assertEqual((out['villagers'], out['followup'], out['house_delay']), (3, 0, 0))
        self.assertEqual(out['remaining60'], (0, 24*60, 45*60))


class Invariants(unittest.TestCase):
    def test_random(self):
        rng = random.Random(34)
        for _ in range(400):
            order = rng.choice((4, 7))
            stock = [rng.randint(19, 160), rng.randint(26, 120), rng.randint(45, 180)]
            income = [rng.randint(0, 300) for _ in range(3)]
            phase, busy = rng.randint(0, 25), rng.randint(0, 35)
            seconds = rng.randint(1, 120)
            due = rng.choice([None, rng.randint(0, seconds - 1)])
            out = run(stock, income, order, phase, busy, house_due=due, seconds=seconds)
            done = busy + (35 if order == 4 else 26) <= seconds
            self.assertEqual(out['skirms'], int(order == 7 and done))
            self.assertEqual(out['bows'] - int(order == 4 and done), out['followup'] // 35)
            self.assertLessEqual(out['followup'], max(0, seconds - busy - (35 if order == 4 else 26)))
            self.assertTrue(all(v >= 0 for v in out['remaining60']))
            if due is not None:
                self.assertTrue(0 <= out['house_delay'] <= seconds - due)
            self.assertEqual(out, run(tuple(stock), tuple(income), order, phase, busy,
                                      house_due=due, seconds=seconds))


class Rejects(unittest.TestCase):
    def test_invalid_values(self):
        cases = [
            ([True, 26, 0], ZERO, 7, {}),
            ([19, 26, 0], [0, False, 0], 7, {}),
            ([-1, 26, 0], ZERO, 7, {}),
            (DENSE, [0, -1, 0], 4, {}),
            ([1000, 1000], ZERO, 4, {}),
            (DENSE, [0, 0, 0, 0], 4, {}),
            ('abc', ZERO, 4, {}),
            ({0: 1, 1: 2, 2: 3}, ZERO, 4, {}),
            ([19.0, 26, 0], ZERO, 7, {}),
            (DENSE, ZERO, 5, {}),
            (DENSE, ZERO, True, {}),
            (DENSE, ZERO, 4.0, {}),
            (DENSE, ZERO, 4, {'phase': -1}),
            (DENSE, ZERO, 4, {'phase': 26}),
            (DENSE, ZERO, 4, {'phase': 1.0}),
            (DENSE, ZERO, 4, {'phase': False}),
            (DENSE, ZERO, 4, {'busy': -1}),
            (DENSE, ZERO, 4, {'busy': 36}),
            (DENSE, ZERO, 4, {'busy': True}),
            (DENSE, ZERO, 4, {'house_due': -1}),
            (DENSE, ZERO, 4, {'house_due': 90}),
            (DENSE, ZERO, 4, {'house_due': 10, 'seconds': 10}),
            (DENSE, ZERO, 4, {'house_due': 1.0}),
            (DENSE, ZERO, 4, {'house_due': True}),
            (DENSE, ZERO, 4, {'seconds': 0}),
            (DENSE, ZERO, 4, {'seconds': True}),
            (DENSE, ZERO, 4, {'seconds': 90.0}),
            ([18, 26, 0], ZERO, 7, {}),
            ([19, 25, 0], ZERO, 7, {}),
            ([0, 24, 45], ZERO, 4, {}),
            ([0, 25, 44], ZERO, 4, {}),
        ]
        for stock, income, order, kw in cases:
            kw = {'phase': 0, 'busy': 0, **kw}
            with self.subTest(stock=stock, order=order, kw=kw), self.assertRaises(ValueError):
                simulate(stock, income, order, **kw)

    def test_phase_and_busy_are_required_keywords(self):
        with self.assertRaises(TypeError):
            simulate(DENSE, ZERO, 4, 0, 0)
        with self.assertRaises(TypeError):
            simulate(DENSE, ZERO, 4, phase=0)


if __name__ == '__main__':
    unittest.main()
