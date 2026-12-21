import unittest

from tools import net_arena as arena, net_arena_report as report, net_drill as d


class TestDrill(unittest.TestCase):
    def test_rosters_separated_and_valid(self):
        visible, hidden = set(), set()
        self.assertEqual(len(d.design()), 38)
        for (split, part), batch in d.design().items():
            self.assertLess(part, d.SPLITS[split])
            self.assertEqual(len(batch), 64)
            self.assertEqual(sum(c['noisy'] for c in batch), 32)
            for case in batch:
                a, s = case['own']
                self.assertLess(2 * s, a)
                self.assertGreaterEqual(case['known'][1], 2)
                self.assertGreater(sum(case['actual']), 0)
                if not case['noisy']:
                    self.assertEqual(case['actual'], case['known'])
                visible.add(tuple(case['own'] + case['known']))
                hidden.add(tuple(case['own'] + case['actual']))
        self.assertEqual(len(visible), 2432)
        self.assertEqual(len(hidden), 2432)

    def test_protocol(self):
        rows = [{'case': c, '4': [{'margin': 1}] * 2, '7': [{'margin': 2}] * 2,
                 'paired': 1} for c in d.design()['train', 0]]
        doc = dict(schema=d.PROTOCOL, split='train', part=0, engine=report.ENGINE,
                   fingerprint=arena.PROFILE, systems_sha256=report.SYSTEMS,
                   limit_s=d.HORIZON, rows=rows)
        d.verify(doc, 'train', 0)
        with self.assertRaises(ValueError):
            d.verify(doc, 'valid', 0)
        rows[0]['paired'] = 0
        with self.assertRaises(ValueError):
            d.verify(doc, 'train', 0)
