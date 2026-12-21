"""Grouped holdout comparisons, order controls and reusable XS parameters."""
import json
import unittest

import numpy as np

from tests.test_net_early_learning import synth
from tools import net_early_report as report, net_early_xs
from training import net_early as train


class Assessment(unittest.TestCase):
    def test_formation_intervals(self):
        # If individual rows were resampled, neither endpoint could land on a whole group.
        values = [20.]*32+[-10.]*32
        result = report.interval(values)
        self.assertEqual((result['groups'], result['mean'], result['low'], result['high']), (2, 5, -10, 20))
        for bad in (values[:-1], [], [np.nan]*32):
            with self.assertRaises(ValueError):
                report.interval(bad)

    def test_report_isolation(self):
        data = train.early_decode(train.early_serialize(list(synth('valid'))), 'valid')
        controls = train.early_controls(data)
        with self.assertRaises(ValueError):
            report.outcomes(data, controls['unrestricted'])
        for name in ('archer', 'reserve', 'gatherers'):
            result = report.outcomes(data, controls[name])
            self.assertFalse(result['eligible'])
            self.assertEqual(result['intervals'][name]['mean'], 0)
            self.assertEqual(result['totals'][name], result['totals']['model'])
            json.dumps(result, allow_nan=False)

    def test_relocation(self):
        params = dict(w1=[[1]*12], b1=[0], w2=[[0], [0], [0], [2]], b2=[0]*4)
        src = net_early_xs.render(params)
        self.assertIn('void abEarly()', src)
        self.assertIn('xsGetGoal(12400)', src)
        self.assertIn('xsSetGoal(12415, ', src)
        self.assertEqual(net_early_xs.decode(src), params)
        with self.assertRaises(ValueError):
            net_early_xs.decode(src.replace('12400', '12300'))
