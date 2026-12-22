"""Unit tests for tools.net_first_stress; standard library only."""

import json
import unittest

from tools.net_first_budget import simulate
from tools.net_first_stress import summarize
from tools.net_wave_oracle import simulate as wave_simulate


def make_raw(stock, workers=(0, 0, 0), prefix=(10, 0, 6, 4, 0, 0)):
    return list(prefix) + list(stock) + list(workers)


class ExactCases(unittest.TestCase):
    def test_hand_derived_mixed_deltas_and_none_exclusion(self):
        # Stock [50, 50, 90], income [0, 1, 0] (1/60 wood/s), phase=0, busy=0:
        # Order 4 leaves (50, 25, 45) -> 1 vil (tc_idle=65); order 7 leaves (31, 24, 90)
        # -> 0 vils (tc_idle=90). due=None: 4 queues followup at 35 (35s), 7 waits until
        # t=60 (30s). due=0: 4 pays house at 0 (delay=0), 7 pays at 60 (delay=60, +60).
        # due=36: 4 spends 25w on bow at 35 -> house unpaid (delay=54); 7 skips bow at
        # 26..35 and pays house at 60 (delay=24, delta=-30).
        out = summarize(
            tuple(make_raw((50, 50, 90), (0, 1, 0))),
            rates=(0, 1, 0), phases=(0,), backlog=(0,), due=(None, 0, 36),
        )
        self.assertTrue(out['affordable'])
        self.assertEqual((out['case_count'], out['stock'], out['income']), (3, [50, 50, 90], [0, 1, 0]))
        self.assertEqual(out['deltas']['tc_idle'],
                         dict(count=3, mean=25.0, min=25, max=25, positive=3, negative=0))
        self.assertEqual(out['deltas']['villagers'],
                         dict(count=3, mean=-1.0, min=-1, max=-1, positive=0, negative=3))
        self.assertEqual(out['deltas']['followup'],
                         dict(count=3, mean=-40 / 3, min=-35, max=0, positive=0, negative=2))
        self.assertEqual(out['deltas']['house_delay'],
                         dict(count=2, mean=15.0, min=-30, max=60, positive=1, negative=1))
        self.assertEqual(out['worst_house_delay'],
                         dict(phase=0, busy=0, house_due=0, archer=0, skirmisher=60, delta=60))
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_earlier_followup_bow_drives_worst_house_delay(self):
        # Stock [69, 51, 45], zero income: order 7 finishes at 26 and grabs 25w for a
        # follow-up bow when due=27, leaving the house unpaid (delay=63 vs archer 0).
        out = summarize(make_raw((69, 51, 45)), phases=(0, 5), backlog=(0,), due=(None, 26, 27))
        self.assertEqual(out['case_count'], 6)
        self.assertEqual(out['deltas']['followup'],
                         dict(count=6, mean=70 / 3, min=0, max=35, positive=4, negative=0))
        self.assertEqual(out['deltas']['house_delay'],
                         dict(count=4, mean=31.5, min=0, max=63, positive=2, negative=0))
        worst = out['worst_house_delay']
        # Tie between phase=0 and phase=5 keeps the first case in grid order.
        self.assertEqual(worst, dict(phase=0, busy=0, house_due=27, archer=0, skirmisher=63, delta=63))
        a = simulate([69, 51, 45], [0, 0, 0], 4, phase=0, busy=0, house_due=27)
        s = simulate([69, 51, 45], [0, 0, 0], 7, phase=0, busy=0, house_due=27)
        self.assertEqual((a['house_delay'], s['house_delay']), (worst['archer'], worst['skirmisher']))


class Boundaries(unittest.TestCase):
    def test_minimum_stock_unaffordable_and_none_only_due(self):
        empty = dict(count=0, mean=None, min=None, max=None, positive=0, negative=0)
        ok = summarize(make_raw((19, 26, 45)), phases=(0,), backlog=(0,), due=(None,))
        self.assertTrue(ok['affordable'])
        self.assertEqual((ok['case_count'], ok['worst_house_delay']), (1, None))
        self.assertEqual(ok['deltas']['house_delay'], empty)

        for stock in ((18, 26, 45), (19, 25, 45), (19, 26, 44), (0, 0, 0)):
            with self.subTest(stock=stock):
                out = summarize(make_raw(stock, workers=(20, 20, 20)))
                self.assertFalse(out['affordable'])
                self.assertEqual((out['case_count'], out['worst_house_delay']), (0, None))
                self.assertEqual(out['deltas'], {k: empty for k in out['deltas']})

    def test_extreme_bounds_and_zero_rates(self):
        out = summarize(make_raw((19, 51, 45), (5, 5, 5)),
                        rates=(0, 0, 0), phases=(0, 25), backlog=(0, 35), due=(0, 89))
        self.assertEqual((out['case_count'], out['income']), (8, [0, 0, 0]))
        self.assertEqual(out['deltas']['house_delay']['count'], 8)
        self.assertIsNotNone(out['worst_house_delay'])


class IndependentReference(unittest.TestCase):
    def test_matches_per_second_references_on_field_samples(self):
        samples = [
            [12, 0, 9, 6, 0, 0, 105, 32, 215, 12, 13, 8],  # 0.7.1 lowered_wood
            [14, 0, 9, 4, 0, 1, 64, 32, 156, 14, 12, 7],   # 0.7.0 tight wood & food
            [14, 0, 10, 6, 0, 0, 176, 27, 190, 12, 13, 8], # 0.7.1 27 wood
        ]
        for raw in samples:
            with self.subTest(raw=raw):
                out = summarize(raw)
                stock = raw[6:9]
                income = [w * r for w, r in zip(raw[9:12], (16, 18, 18))]
                self.assertTrue(out['affordable'])
                self.assertEqual(out['case_count'], 26 * 4 * 5)
                ref = {k: [] for k in ('tc_idle', 'villagers', 'followup', 'house_delay')}
                for phase in range(26):
                    for busy in (0, 10, 20, 35):
                        wa = wave_simulate(stock, income, 4, phase, busy)
                        ws = wave_simulate(stock, income, 7, phase, busy)
                        for due in (None, 0, 10, 25, 60):
                            a = simulate(stock, income, 4, phase=phase, busy=busy, house_due=due)
                            s = simulate(stock, income, 7, phase=phase, busy=busy, house_due=due)
                            if due is None:
                                for k in ('tc_idle', 'villagers', 'followup'):
                                    self.assertEqual((a[k], s[k]), (wa[k], ws[k]))
                            else:
                                ref['house_delay'].append(s['house_delay'] - a['house_delay'])
                            for k in ('tc_idle', 'villagers', 'followup'):
                                ref[k].append(s[k] - a[k])
                for k, vals in ref.items():
                    self.assertEqual(out['deltas'][k]['count'], len(vals))
                    self.assertAlmostEqual(out['deltas'][k]['mean'], sum(vals) / len(vals), places=12)
                    self.assertEqual(out['deltas'][k]['min'], min(vals))
                    self.assertEqual(out['deltas'][k]['max'], max(vals))
                    self.assertEqual(out['deltas'][k]['positive'], sum(v > 0 for v in vals))
                    self.assertEqual(out['deltas'][k]['negative'], sum(v < 0 for v in vals))
                worst = out['worst_house_delay']
                self.assertIsNotNone(worst)
                self.assertIsNotNone(worst['house_due'])
                self.assertEqual(worst['delta'], out['deltas']['house_delay']['max'])


class Validation(unittest.TestCase):
    def test_invalid_inputs_raise_value_error(self):
        good = make_raw((100, 50, 100), (10, 10, 8))
        bad_cases = [
            ('0' * 12, {}), ([0] * 11, {}), ([0] * 13, {}), ([-1] + [0] * 11, {}),
            ([0, 0, -1, -1, -1, -1, 100, 50, 100, 10, 10, 8], {}),
            ([True] + [0] * 11, {}), ([0.0] + [0] * 11, {}),
            (good, dict(rates=(16, 18))), (good, dict(rates=(16, -1, 18))),
            (good, dict(rates=(16, True, 18))), (good, dict(phases=())),
            (good, dict(phases=(-1,))), (good, dict(phases=(26,))),
            (good, dict(phases=(0, 0))), (good, dict(phases=(False,))),
            (good, dict(backlog=())), (good, dict(backlog=(-1,))),
            (good, dict(backlog=(36,))), (good, dict(backlog=(10, 10))),
            (good, dict(due=())), (good, dict(due=(-1,))), (good, dict(due=(90,))),
            (good, dict(due=(None, None))), (good, dict(due=(10, 10))),
            (good, dict(due=(True,))),
            # Unaffordable stock must still reject invalid grid/rate parameters.
            ([0] * 12, dict(rates=(-1, 18, 18))), ([0] * 12, dict(phases=(26,))),
            ([0] * 12, dict(backlog=(36,))), ([0] * 12, dict(due=(90,))),
        ]
        for raw, kw in bad_cases:
            with self.subTest(raw=raw, kw=kw), self.assertRaises(ValueError):
                summarize(raw, **kw)

    def test_keyword_only_parameters(self):
        with self.assertRaises(TypeError):
            summarize(make_raw((100, 50, 100)), (16, 18, 18))


if __name__ == '__main__':
    unittest.main()
