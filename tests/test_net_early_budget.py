"""Independently tick the early order scheduler with integer resource accrual."""
import unittest

import numpy as np
from training import net_early_budget as b


def tick(stock, income, first, phase):
    # Deliberately independent of the training constants and closed-form derivation.
    food, wood, gold = [int(x)*60 for x in stock]
    f, w, g = map(int, income)
    if first == 4:
        wood -= 25*60
        gold -= 45*60
        ar = 35
    else:
        food -= 19*60
        wood -= 26*60
        ar = 26
    assert min(food, wood, gold) >= 0
    idle = spare = done = bows = skirms = 0
    current = first
    for _ in range(90):
        if phase == 0 and food >= 3000:
            phase = 25
            food -= 3000
        if ar == 0 and wood >= 1500 and gold >= 2700:
            ar, current = 35, 4
            wood -= 1500
            gold -= 2700
        idle += not phase
        spare += not ar
        food, wood, gold = food+f, wood+w, gold+g
        done += phase == 1
        bows += ar == 1 and current == 4
        skirms += ar == 1 and current == 7
        phase -= phase > 0
        ar -= ar > 0
    return idle, done, spare, bows, skirms


class Timing(unittest.TestCase):
    def test_all_phases(self):
        stock, income, _ = b.early_economics(8, 'train')
        stock[:4] = [[25, 26, 45], [69, 35, 45], [68, 35, 45], [62, 30, 109]]
        income[:4] = [[0, 0, 0], [120, 0, 90], [121, 72, 0], [270, 200, 170]]
        for unit in (4, 7):
            out = b.early_budget(stock, income, unit)
            for i, (s, r) in enumerate(zip(stock, income, strict=True)):
                for phase in range(26):
                    actual = (out['tc_idle'][i, phase], out['villagers'][i, phase],
                              out['range_idle'][i], out['bows'][i], out['skirms'][i])
                    self.assertEqual(actual, tick(s, r, unit, phase))

    def test_payment(self):
        for food in (68, 69):
            out = b.early_budget([[food, 26, 0]], [[0, 0, 0]], 7)
            self.assertEqual(out['villagers'][0, 0], int(food == 69))
            self.assertEqual(out['villagers'][0, 25], int(food == 69) + 1)
        for stock in ([0, 26, 100], [25, 25, 100], [-1, 26, 100], [25., 26, 100]):
            with self.assertRaises(ValueError):
                b.early_budget([stock], [[0, 0, 0]], 7)

    def test_first_external_order(self):
        import json
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / 'experiments/teachers'
        case = json.loads((path/'ab-net-069-early.json').read_bytes())
        game = json.loads((path/case['source']).read_bytes())
        self.assertEqual(case['frames_sha256'], game['trace']['sha256'])
        order = case['order']
        stock = [order[k] for k in ('food', 'wood', 'gold')]
        income = case['model_assumptions']['income_per_min']
        self.assertEqual(stock, [62, 30, 109])
        self.assertEqual(order['seconds'] - case['preceding']['seconds'], 3)
        out = case['predictions']
        diff = []
        for flow in income:
            row = []
            for phase in case['model_assumptions']['phases']:
                a, s = (tick(stock, flow, u, phase) for u in (4, 7))
                row.append(s[0]-a[0])
                self.assertEqual(a[1], s[1])
            diff.append(row)
        self.assertEqual(diff, out['delays'])
        self.assertEqual(int(np.sum(diff)), out['total_extra_idle'])
        self.assertEqual(int(np.count_nonzero(diff)), out['affected'])
        self.assertEqual((out['affected'], out['N'], out['total_extra_idle']), (22, 260, 36))

    def test_groups(self):
        s, r, _ = b.early_economics(64, 'valid')
        self.assertTrue(((s[:, 0] < 75) | (s[:, 1] < 35)).all())
        self.assertTrue((s >= [25, 26, 45]).all())
        self.assertTrue(((s[:, 0] >= 69).reshape(-1, 32).sum(1) == 20).all())
        out = b.early_impact(s, r)
        self.assertTrue((out['idle'] >= 0).all() and (out['fewer'] >= 0).all())
        self.assertTrue((out['worst'] >= out['idle']).all())
