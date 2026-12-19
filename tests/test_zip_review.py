import json
import unittest

import numpy as np

from training.zip_battle import REPORT, SIDES, check
from training.zip_review import DELTA, ENDPOINTS, REVIEW, audit, consistent, load, resample


class PairedReview(unittest.TestCase):
    def test_stratified_bootstrap_keeps_stratum_size(self):
        matrix = np.array([[2, 2, 2], [-1, -1, -1]])
        report = resample(matrix, 123, 253)
        self.assertEqual(report['mean'], .5)
        self.assertEqual(report['bootstrap'], [.5, .5])
        self.assertEqual(report['normal'], [.5, .5])
        self.assertEqual(report['lower'], 3)
        self.assertEqual(report['higher'], 3)
        for bad in (np.array([[1], [2]]), np.array([[np.nan, 1.0]]), np.arange(6)):
            self.assertRaises(ValueError, resample, bad, 12, 8)

    def test_reject_inconsistent_statistics(self):
        pairs = np.array([[1., -1, 2., -2.]])
        self.assertRaises(ValueError, consistent, pairs, dict(delta=0, ci95=[0, 0]), 31)

    def test_observations_verify_without_game_or_raw_checkpoints(self):
        data = json.loads(REPORT.read_text())
        self.assertEqual(check(data['defense'], data['ffa']), data['decision'])
        samples = load(DELTA)
        self.assertEqual(audit(samples, data), json.loads(REVIEW.read_text()))
        for key in SIDES:
            totals = data['totals'][key]
            self.assertEqual(totals['scans'], 346*79872)
            self.assertEqual(totals['decisions'], 24*79872)
            self.assertEqual(totals['decisions'], totals['wait']+totals['research']+totals['train'])
        self.assertTrue((np.abs(samples['ffa']) <= 1).all())
        for k in ('points', 'exposed'):
            self.assertTrue((np.abs(samples['defense'][:, :, ENDPOINTS.index(k)]) <= 1).all())
