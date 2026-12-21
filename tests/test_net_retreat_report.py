import json
from pathlib import Path
import unittest

import numpy as np

from tools import net_pressure, net_retreat_report as fire


ROOT = Path(__file__).resolve().parents[1] / 'experiments' / 'teachers'


class VerifiedPanels(unittest.TestCase):
    def test_second_seat_matches_its_order_and_checkpoints(self):
        d = json.loads((ROOT / 'ab-net-067-arabia-01.json').read_bytes())
        trace = d['trace']
        self.assertEqual(trace['summary']['seat'], d['result']['winner'])
        self.assertEqual(d['setup']['players'][1]['ai'], 'AB-NetD 0.6.7')
        self.assertEqual(len(d['checkpoints']), len(trace['checkpoint_frames']))
        self.assertEqual(trace['frames'] * 67 * 4, trace['bytes'])
        self.assertTrue(all(s['network']['slot'] == 2 for s in d['checkpoints']))
        self.assertEqual(trace['dual']['primary'], trace['summary'])
        self.assertEqual(d['pressure'], net_pressure.summarize(d['checkpoints']))
        self.assertEqual(trace['resource_bins']['half_up'], 0)
        self.assertEqual(trace['resource_bins']['floor'], trace['dual']['drift'])
        self.assertEqual(trace['resource_bins']['changed'], 0)
        for obs, order in zip(trace['dual']['issues'], trace['outcome']['orders'], strict=True):
            self.assertEqual(obs['seconds'], order['seconds'])
            self.assertEqual(obs['following'][0]['live'], 0)
            self.assertEqual(obs['following'][1]['total'], 1)
            self.assertEqual(obs['following'][6]['live'], 1)
            self.assertEqual(obs['following'][6]['seconds'], obs['seconds'] + order['first_gain_s'])

    def test_selection_checks_and_no_promotion(self):
        d = json.loads((ROOT / 'ab-net-068-train.json').read_bytes())
        self.assertEqual(d['selected'], min(d['candidates'], key=lambda r: (r['key'], r['step'])))
        e = d['test']
        self.assertEqual(e['paired_trials'], e['n'] * 6)
        self.assertTrue(all(v['low'] > 0 for v in e['intervals'].values()))
        self.assertTrue(all(v['relative'] >= -.02 for v in e['groups'].values()))
        self.assertLess(4 * e['totals']['model']['villagers'], 3 * e['totals']['attack']['villagers'])
        self.assertFalse(e['eligible'])
        self.assertEqual(d['mode'], 'observe')

    def test_group_comparison_counts_units_separately(self):
        x = np.zeros((12, 12), dtype=int)
        for i in range(12):
            x[i, i % 4] = x[i, i % 3 + 4] = 8
        y = np.zeros((12, 4))
        y[:, 3] = .5
        y[0, 3] = -.5
        case = {'samples': [{'stay': dict(lost=3, kills=1, villagers=1),
                             'leave': dict(lost=0, kills=0, villagers=0)}] * 6}
        decision = np.arange(12) > 0
        totals, groups, effects = fire.summary([case] * 12, dict(x=x, targets=y,
                                                                gate=np.ones(12, bool)), decision)
        self.assertEqual(totals['model']['regret'], 0.)
        self.assertEqual(totals['model']['lost'], 18)
        self.assertEqual(totals['model']['villagers'], 6)
        self.assertEqual(totals['model']['withdrawals'], 11)
        self.assertEqual(groups['scout']['n'], 3)
        self.assertEqual(effects['model'].sum(), 5.5)
