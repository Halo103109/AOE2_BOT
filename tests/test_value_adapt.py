"""No PyTorch, engine or private data. Cross-check family resampling independently."""
from copy import deepcopy
from math import log
from random import Random
import unittest
from unittest.mock import patch

from training.loop import evaluation
from training.loop.protocol import digest
from value_adapt import paired


class Paired(unittest.TestCase):
    def setUp(self):
        self.dev = dict(task='value', split='dev', rows=[
            dict(id=digest(i), match=digest(['match', i]), family=family, target=target,
                 seat=1, tick=i, weight=weight, x=[float(i)])
            for i, (family, target, weight) in enumerate([
                ('b', 'win', 1.), ('a', 'unresolved', 17.), ('b', 'win', 3.), ('c', 'draw', 1.)])])
        self.warm = [[.8, .1, .05, .05], [.1, .2, .4, .3], [.1, .6, .2, .1], [.1, .6, .2, .1]]
        self.cold = [[.25]*4]*4
        self.rows = self.measure()
        self.scores = {k: evaluation._summarize([dict(family=r['family'], target=r['target'],
                                                       weight=r['weight'], probs=r[k]) for r in self.rows])
                       for k in paired.ARMS}

    def measure(self, change=None):
        def predict(model, data):
            records = [(deepcopy(row), dict(v=prob)) for row, prob in zip(data['rows'], model, strict=True)]
            return change(records) if change and model is self.cold else records

        with patch.object(evaluation, '_predict', side_effect=predict):
            return paired.predictions(self.warm, self.cold, self.dev)

    def test_weight_inside_family_and_equal_family_vote(self):
        result = paired.summarize(self.rows, self.scores)
        self.assertEqual((result['direction'], result['draws'], result['seed']), ('cold-minus-warm', 2000, 17))
        for metric in ('brier', 'log_loss'):
            def loss(p, i):
                return sum((q-(j == i))**2 for j, q in enumerate(p)) if metric == 'brier' else -log(p[i])
            diffs = [loss(c, i)-loss(w, i) for c, w, i in zip(self.cold, self.warm, [0, 3, 0, 1])]
            families = [diffs[1], (diffs[0]+3*diffs[2])/4, diffs[3]]
            rng = Random(17)
            draws = sorted(sum(rng.choices(families, k=3))/3 for _ in range(2000))
            actual = result[metric]
            self.assertEqual((actual['n'], actual['families']), (4, 3))
            for key, value in dict(delta=sum(families)/3, low=draws[50], high=draws[1950]).items():
                self.assertAlmostEqual(actual[key], value, places=14)

    def test_row_drift_length_order_duplicates_and_score_substitution(self):
        for field, other in dict(x=[.42], family='another', weight=2., target='loss', seat=2,
                                 id=digest('other'), tick=1, match=digest('new')).items():
            def drift(records):
                records[0][0][field] = other
                return records
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'different dev rows'):
                self.measure(drift)
        for change in (lambda r: r[::-1], lambda r: r[:-1], lambda r: r+r[:1]):
            with self.assertRaises(ValueError):
                self.measure(change)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            paired.summarize(self.rows+self.rows[:1], self.scores)
        with patch.dict(self.dev, split='calibration'), self.assertRaisesRegex(ValueError, 'expected value dev'):
            self.measure()
        with patch.dict(self.scores['cold'], log_loss=0.), self.assertRaisesRegex(ValueError, 'disagree'):
            paired.summarize(self.rows, self.scores)
        with patch.dict(self.rows[0], cold=[float('nan')]*4), self.assertRaisesRegex(ValueError, 'probabilities'):
            paired.summarize(self.rows, self.scores)
