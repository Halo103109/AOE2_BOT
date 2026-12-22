"""Control integrity and acceptance failures of the two-step comparison."""
from copy import deepcopy
import unittest

from tests.test_net_reward_job import candidate, demo
from tools import net_reward_report as report


def cases():
    rows = []
    for i in range(4):
        row = demo(i % 2 == 0)
        # Make paths that differ only by a masked-out action identical.
        row['reference'] = []
        for a in range(12):
            for b in range(4):
                ai, bi = report.locked.canonical(row, a, b)
                row['reference'].append(4*ai+bi)
        row['workers'] = [5]*48
        row['delivered'] = [210]*48
        row['troops'] = [int(i%2 == 0)]*32 + [3]*16
        rows.append((dict(seed=i, family='a' if i%2 else 'b', split='test'), row))
    return rows


class RewardReport(unittest.TestCase):
    def setUp(self):
        self.cases = cases()
        self.primary = report.play(self.cases, [(9,1), (8,2)]*2)
        self.keep = report.play(self.cases, [(3,3)]*4)
        self.production = report.play(self.cases, [(7,3)]*4)
        self.controls = {report.PROPOSED:self.primary, report.BASELINE:self.keep,
                         'worker':self.production}

    def test_fixed_aliases(self):
        empty = self.cases[1][1]
        self.assertEqual(report.fixed('worker_protect_protect', empty), (7,3))
        self.assertEqual(report.fixed('army_attack_attack', empty), (8,0))
        with self.assertRaises(ValueError):
            report.play(self.cases, [(1,1)]*4)
        for name in report.FIXED:
            self.assertEqual(len(report.play(self.cases,[report.fixed(name,r)
                                                          for _,r in self.cases])), 4)

    def test_prediction_never_reads_assessment(self):
        visible = [(j,{k:r[k] for k in ('x','next_x','first_mask','second_mask')})
                   for j,r in self.cases]
        self.assertEqual(report.choices({'q':candidate()}, visible)['q'], [(0,0),(3,3)]*2)

    def test_paired_and_production(self):
        v = report.compare(self.controls, draws=10)
        self.assertTrue(v['passed_numerical_checks'])
        self.assertEqual(v['authority'], 'none')
        self.assertEqual(v['ci95'][report.BASELINE]['mean'], 20.5)
        self.assertEqual(v['policy']['worker']['overall']['production']['army_skipped'], 4)
        self.assertEqual(v['policy'][report.BASELINE]['overall']['no_choice_second'], 2)
        self.assertEqual(self.primary[0]['values'], dict(save=5,worker=21,army=37))
        self.assertEqual(self.primary[1]['values'], dict(save=15,worker=31,army=34))

    def test_diagnostic(self):
        # Here every proxy ties, but the late ledger can distinguish the alternatives.
        d = report.diagnostic(self.cases, self.primary, report.PROPOSED)['overall']
        self.assertEqual(d['alignment']['proxy_only'], 4)
        self.assertEqual(d['alignment']['ambiguous'], 4)
        self.assertEqual(d['gaps']['total'], 11.5)
        self.assertEqual(d['gaps']['production'], 0.)
        self.assertEqual(d['gaps']['second'], 1.5)

    def test_equivalent_views(self):
        self.assertEqual(report.observability(self.cases)['states'], 2)
        self.assertEqual(report.observability(self.cases)['floor'], 0.)
        self.cases[0][1]['reference'][0] = 500
        self.assertEqual(report.observability(self.cases)['floor'], (47-3)/4)

    def test_problems(self):
        altered = deepcopy(self.controls)
        altered[report.PROPOSED][0]['workers'] = 4
        v = report.compare(altered, draws=10)
        self.assertEqual(v['problems'], ['family:b:workers'])
        altered[report.PROPOSED] = deepcopy(altered['worker'])
        v = report.compare(altered, draws=10)
        self.assertFalse(v['passed_numerical_checks'])
        self.assertIn('constant-policy', v['problems'])
        self.assertIn('lower-bound:worker', v['problems'])
        self.controls['worker'].reverse()
        with self.assertRaises(ValueError):
            report.compare(self.controls, draws=10)
