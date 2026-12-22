import copy
import unittest
import numpy as np

from tools import net_wave as pairs, net_wave_oracle
from training import net_wave as panel


class TestWave(unittest.TestCase):
    def test_separation(self):
        rosters, views, seeds = set(), set(), set()
        for split, n in pairs.SPLITS.items():
            self.assertEqual(panel.WAVE_SIZE[split], n*pairs.BATCH)
            for j in range(n):
                rows = list(pairs.entries(split, j))
                self.assertEqual(len(rows), pairs.BATCH*4)
                for i in range(0, len(rows), 4):
                    q = rows[i:i+4]
                    view = pairs.features(q[0]['visible'], q[0]['known'])
                    self.assertNotIn(view, views)
                    views.add(view)
                    keys = {tuple(r['own']+r[k]) for r in q for k in ('actual', 'known')}
                    self.assertFalse(keys & rosters)
                    rosters.update(keys)
                    for row in q:
                        self.assertNotIn(row['seed'], seeds)
                        seeds.add(row['seed'])
        self.assertEqual(len(seeds)*4, 57344)

    def test_blind_formation(self):
        rows = [dict(case=e, paired=0.5*i) for i, e in enumerate(pairs.entries('train', 0))][:8]
        blob = panel.wave_pack(rows)
        raw = np.array(list(panel.WAVE_ROW.iter_unpack(blob)))
        p = panel.wave_panel(raw, 'train')
        self.assertEqual(p['x'].shape, (64, 12))
        self.assertEqual(p['x'].min(), 0)
        self.assertLessEqual(p['x'].max(), 15)
        self.assertEqual(tuple(p['x'][0, :6]), pairs.features(rows[0]['case']['visible'], rows[0]['case']['known']))
        self.assertTrue(np.all(p['targets'][:32, 0] == .75))
        self.assertTrue(np.all(p['gate']))
        self.assertEqual(set(panel.wave_controls(p)), {'archer', 'always', 'ratio'})
        b = copy.deepcopy(rows)
        b[0]['case']['own'][1] += 1
        with self.assertRaises(ValueError):
            panel.wave_pack(b)
        with self.assertRaises(ValueError):
            panel.wave_panel(np.concatenate((raw, raw)), 'train')
        with self.assertRaises(ValueError):
            panel.wave_decode(blob, 'valid')

    def test_scheduler(self):
        rng = np.random.default_rng(733)
        stock = rng.integers((19, 26, 45), (170, 105, 150), size=(55, 3))
        income = rng.integers(0, 160, size=(55, 3))
        busy = rng.integers(0, 36, size=55)
        busy[:3] = [0, 35, 20]
        income[:3] = 0
        stock[2] = [200, 100, 200]
        for unit in (4, 7):
            pred = panel.wave_budget(stock, income, unit, busy)
            for i in range(len(stock)):
                for phase in range(26):
                    ref = net_wave_oracle.simulate(stock[i].tolist(), income[i].tolist(),
                                                   unit, phase, int(busy[i]))
                    for k, a in pred.items():
                        got = a[i, phase] if a.ndim == 2 else a[i]
                        self.assertEqual(int(got), ref[k], (k, i, phase, unit))
            with self.assertRaises(ValueError):
                panel.wave_budget(stock, income, unit, busy+36)
