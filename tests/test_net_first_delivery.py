"""Hand-derived and cross-checked cases for lumpy deliveries; stdlib only."""
import random
import unittest

from tools import net_first_budget as base
from tools.net_first_delivery import schedules, simulate

DENSE = [1000, 1000, 1000]
EMPTY = [[0, 0, 0]]*90
WOOD = [0, 60, 0]  # one wood per second


def plan(income, period=1, offset=1, wood_stop=0):
    return schedules(income, period=period, offset=offset, wood_stop=wood_stop)


def run(stock, deliveries, order=4, phase=0, busy=0, **kw):
    return simulate(stock, deliveries, order, phase=phase, busy=busy, **kw)


class Schedules(unittest.TestCase):
    def test_fractions_carry_over(self):
        table = plan([60, 30, 1])
        self.assertEqual(table[:4], [[1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0]])
        self.assertEqual([t for t, row in enumerate(table) if row[2]], [59])

    def test_batches_and_undelivered_tail(self):
        table = plan([100, 60, 0], 30, 10)
        self.assertEqual({t: row for t, row in enumerate(table) if any(row)},
                         {9: [16, 10, 0], 39: [50, 30, 0], 69: [50, 30, 0]})

    def test_wood_stop_is_not_made_up(self):
        table = plan([60, 60, 60], 30, 30, 40)
        self.assertEqual([table[t] for t in (29, 59, 89)],
                         [[30, 0, 30], [30, 20, 30], [30, 30, 30]])
        self.assertEqual(plan(WOOD, wood_stop=89), EMPTY[:89] + [[0, 1, 0]])
        self.assertEqual(plan(WOOD, wood_stop=90), EMPTY)

    def test_random_totals(self):
        rng = random.Random(35)
        for _ in range(300):
            income = [rng.randint(0, 500) for _ in range(3)]
            period, stop = rng.randint(1, 30), rng.randint(0, 90)
            offset = rng.randint(1, period)
            total, last = [0, 0, 0], 0
            for second, row in enumerate(plan(income, period, offset, stop), 1):
                if second >= offset and (second - offset) % period == 0:
                    last = second
                total = [a + b for a, b in zip(total, row)]
                self.assertEqual(total, [income[0]*last//60, income[1]*max(0, last - stop)//60,
                                         income[2]*last//60])


class MatchesOriginal(unittest.TestCase):
    def check(self, whole):
        rng = random.Random(36)
        for _ in range(600):
            order = rng.choice((4, 7))
            stock = [rng.randint(19, 160), rng.randint(26, 80), rng.randint(45, 180)]
            income = [rng.randint(0, 5)*60 if whole else rng.randint(0, 300) for _ in range(3)]
            kw = dict(phase=rng.randint(0, 25), busy=rng.randint(0, 35),
                      house_due=rng.choice([None, rng.randint(0, 89)]))
            want = base.simulate(stock, income, order, **kw)
            if not whole:  # costs are whole, so only the undelivered fraction differs
                want['remaining60'] = tuple(v//60*60 for v in want['remaining60'])
            self.assertEqual(simulate(stock, plan(income), order, **kw), want)
            cut = base.simulate(stock, [income[0], 0, income[2]], order, **kw)
            if not whole:
                cut['remaining60'] = tuple(v//60*60 for v in cut['remaining60'])
            self.assertEqual(simulate(stock, plan(income, wood_stop=90), order, **kw), cut)

    def test_whole_units_per_second(self):
        self.check(True)

    def test_fractional_income(self):
        self.check(False)


class Counterfactuals(unittest.TestCase):
    def test_low_wood_batch_delays_followup(self):
        # Smooth: bows paid at 35 and 70. Batches at 10/40/70 s: paid at 40 and 75.
        out = run([0, 25, 135], plan(WOOD))
        self.assertEqual((out['bows'], out['followup'], out['remaining60'][1]), (2, 55, 40*60))
        out = run([0, 25, 135], plan(WOOD, 30, 10))
        self.assertEqual((out['bows'], out['followup'], out['remaining60'][1]), (2, 50, 20*60))

    def test_house_arrears(self):
        # Smooth: house at 25, bow 50-85. Batches: house at 40, bow at 70, unfinished.
        out = run([0, 25, 90], plan(WOOD), house_due=0)
        self.assertEqual((out['house_delay'], out['bows'], out['followup']), (25, 2, 35))
        out = run([0, 25, 90], plan(WOOD, 30, 10), house_due=0)
        self.assertEqual(out, dict(tc_idle=90, villagers=0, bows=1, skirms=0, followup=20,
                                   house_delay=40, remaining60=(0, 20*60, 0)))

    def test_partial_and_full_wood_stop(self):
        # A 20 s outage moves the house from 25 to 45 and the bow from 50 to 70.
        out = run([0, 25, 90], plan(WOOD, wood_stop=20), house_due=0)
        self.assertEqual((out['house_delay'], out['bows'], out['followup']), (45, 1, 20))
        out = run([0, 25, 90], plan([60, 60, 0], 30, 10, 90), house_due=5)
        # Food 10/40/70 s still arrives: 40 at t=40 is short, 70 at t=70 pays one villager.
        self.assertEqual(out, dict(tc_idle=70, villagers=0, bows=1, skirms=0, followup=0,
                                   house_delay=85, remaining60=(20*60, 0, 45*60)))

    def test_delivery_is_spendable_next_second(self):
        table = [[0, 25, 0]] + EMPTY[1:]
        self.assertEqual(run([0, 25, 45], table, house_due=0)['house_delay'], 1)
        out = run([0, 25, 45], EMPTY[1:] + [[0, 25, 0]], house_due=89)
        self.assertEqual((out['house_delay'], out['remaining60']), (1, (0, 25*60, 0)))


class Rejects(unittest.TestCase):
    def test_simulate(self):
        def bad(row):
            return EMPTY[1:] + [row]
        cases = [(DENSE, d, 4, {}) for d in (
            EMPTY[1:], EMPTY + EMPTY[:1], None, iter(EMPTY), [0, 0, 0], bad([0, 0]), bad(None),
            bad([0, -1, 0]), bad([0, 1.0, 0]), bad([0, True, 0]))]
        cases += [(s, EMPTY, 4, {}) for s in (
            [0, 24, 45], [1000, 1000], [-1, 25, 45], [0, 25.0, 45], [True, 25, 45])]
        cases += [(DENSE, EMPTY, o, {}) for o in (5, True, 4.0, None)]
        cases += [(DENSE, EMPTY, 4, kw) for kw in (
            {'phase': 26}, {'phase': -1}, {'busy': 36}, {'busy': True},
            {'house_due': 90}, {'house_due': -1}, {'house_due': 1.0})]
        for stock, table, order, kw in cases:
            with self.subTest(stock=stock, order=order, kw=kw), self.assertRaises(ValueError):
                run(stock, table, order, **kw)
        # Deliveries cannot fund the first order.
        with self.assertRaises(ValueError):
            run([0, 0, 45], [[0, 100, 0]]*90)

    def test_schedules(self):
        for args in (([0, 0],), ([0, -1, 0],), ([0, 1.0, 0],), ([True, 0, 0],),
                     (WOOD, 0), (WOOD, 31), (WOOD, True), (WOOD, 5, 0), (WOOD, 5, 6),
                     (WOOD, 5, 1.0), (WOOD, 5, 5, -1), (WOOD, 5, 5, 91), (WOOD, 5, 5, False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan(*args)


if __name__ == '__main__':
    unittest.main()
