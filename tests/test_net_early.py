"""Paired, grouped early order labels must not leak across sets."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from tools import net_early as e


def data():
    sample = dict(dealt=30, received=10, margin=20, seconds=23, kills=0, losses=0)
    return dict(schema=e.SCHEMA, split='train', part=0, engine=e.drill.report.ENGINE,
                fingerprint=e.drill.arena.PROFILE, systems_sha256=e.drill.report.SYSTEMS,
                limit_s=e.drill.HORIZON,
                values=dict(e.drill.report.VALUES, spearman=dict(cost=[26, 19, 0, 0], seconds=22),
                            scout=dict(cost=[80, 0, 0, 0], seconds=30)),
                rows=[{'case': c, '4': [dict(sample), dict(sample)], '7': [dict(sample), dict(sample)],
                       'paired': 0} for c in e.entries('train', 0)])


class EarlyPairs(unittest.TestCase):
    def test_grouped(self):
        known, seeds = set(), set()
        for panel in e.drill.design().values():
            for case in panel:
                known.update(tuple(case['own']+case[k]) for k in ('known', 'actual'))
        for key, panel in e.design().items():
            self.assertEqual(len(panel), 64)
            self.assertEqual(sum(c['noisy'] for c in panel), 32)
            for c in panel:
                a, b = c['own']
                self.assertTrue(a > 2*b and 4 <= a <= 15 and c['known'][1] >= 2)
                for k in ('known', 'actual'):
                    roster = tuple(c['own'] + c[k])
                    self.assertNotIn(roster, known)
                    self.assertNotEqual(roster[:4], e.RESERVED)
                known.update(tuple(c['own']+c[k]) for k in ('known', 'actual'))
                self.assertEqual(len(set(c['seeds'])), 4)
                self.assertFalse(seeds.intersection(c['seeds']))
                seeds.update(c['seeds'])
            entries = list(e.entries(*key))
            self.assertEqual(len(entries), 256)
            self.assertEqual([c['seed'] for c in entries[:4]], panel[0]['seeds'])
        self.assertEqual(len(seeds)*4, 77824)
        for key in [('train', True), ('test', 16), ('valid', -1), ('pilot', 1)]:
            with self.assertRaises(ValueError):
                list(e.entries(*key))

    def test_tamper(self):
        original = data()
        e.verify(original, 'train', 0)
        for k, v in (('losses', -1), ('dealt', 0), ('received', float('nan')), ('seconds', 100)):
            trial = deepcopy(original)
            trial['rows'][0]['4'][0][k] = v
            with self.assertRaises(ValueError):
                e.verify(trial, 'train', 0)
        original['rows'].pop()
        with self.assertRaises(ValueError):
            e.verify(original, 'train', 0)

    def test_short_is_not_a_partition(self):
        with patch.object(e.drill, 'play_entries', return_value=data()) as simulator:
            e.run('sim', 'rules', 'train', 0, limit=3)
            self.assertEqual(len(simulator.call_args.args[-1]), 3)
