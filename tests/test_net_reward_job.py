"""The GPU receives only development observations, legal choices and feedback."""
from copy import deepcopy
import json
import unittest
import zlib

import numpy as np

from tools import net_reward_freeze as freeze, net_reward_job as job
from training import net_reward_panel as panel


def demo(force=True):
    x = [0.]*20
    x[0] = float(force)
    nx = x[:-1]+[1.]
    return dict(x=x, next_x=[nx[:] for _ in range(12)],
                first_mask=[force or i >= 8 or i%4 == 3 for i in range(12)],
                second_mask=[[force or i >= 8 or b == 3 for b in range(4)] for i in range(12)],
                r0=[[0.]*3 for _ in range(12)],
                r1=[[[0.]*3 for _ in range(4)] for _ in range(12)],
                validation=[[i*4+b for b in range(4)] for i in range(12)])


def fake(outputs):
    return [np.zeros((32, 20)).tolist(), [0.]*32,
            np.zeros((outputs, 32)).tolist(), [0.]*outputs]


def candidate():
    return dict(first=fake(12), second=fake(4))


class RewardJob(unittest.TestCase):
    def setUp(self):
        self.rows = [({'split':s, 'family':'undisclosed'}, demo(v))
                     for s in job.SPLITS for v in (True, False)]
        self.meta = {'plan':'A'}
        self.info, self.files = job.inputs(self.rows, self.meta)
        self.data = {s: panel.unpack_rows(self.files[s+'.bin'], s) for s in job.SPLITS}

    def test_payload(self):
        self.assertEqual(set(self.files), {'net_076.ipynb', 'train.bin', 'valid.bin', 'sources.json'})
        self.assertNotIn('validation', self.data['train'])
        self.assertIn('validation', self.data['valid'])
        for split in job.SPLITS:
            self.assertNotIn('undisclosed', zlib.decompress(self.files[split+'.bin']).decode())
        nb = json.loads(self.files['net_076.ipynb'])
        self.assertEqual(len(nb['cells']), 6)
        for cell in nb['cells'][1:]:
            compile(''.join(cell['source']), 'cell', 'exec')
        self.assertIn(self.info['job'], ''.join(nb['cells'][2]['source']))
        self.assertEqual((self.info, self.files), job.inputs(self.rows, self.meta))
        self.rows[0][1]['x'][0] = 5.
        self.assertNotEqual(self.info['job'], job.inputs(self.rows, self.meta)[0]['job'])

    def test_no_leak(self):
        with self.assertRaises(ValueError):
            job.inputs(self.rows+[({'split':'test'}, demo())], self.meta)
        with self.assertRaises(ValueError):
            panel.unpack_rows(self.files['valid.bin'], 'train')
        with self.assertRaises(ValueError):
            panel.unpack_rows(self.files['valid.bin'], 'test')
        self.rows[0][1]['reference'] = [1.]*48
        with self.assertRaises(ValueError):
            job.inputs(self.rows, self.meta)

    def test_masks_and_dimensions(self):
        x = self.data['valid']
        model = candidate()
        a, b = panel.decisions(model, x)
        self.assertEqual((a.tolist(), b.tolist()), ([0,3], [0,3]))
        self.assertEqual(panel.assess_valid(model,x)['mean'], 7.5)
        self.assertEqual(freeze.canonical(self.rows[1][1], 0, 0), (3,3))
        for invalid in (('first_mask', [False]*12), ('second_mask', [[1]*4]*12), ('x', [0.]*12)):
            r = demo()
            r[invalid[0]] = invalid[1]
            with self.assertRaises(ValueError):
                panel.unpack_rows(panel.pack_rows([({'split':'train'}, r)],'train'),'train')
        with self.assertRaises(ValueError):
            panel.decisions(dict(first=fake(4), second=fake(12)), x)

    def test_backup_uses_legal_max_and_feedback(self):
        x = self.data['train']
        m = fake(4)
        m[3] = [23., -1., 5., 3.]
        x['r0'][1, 3] = [.1, .2, .3]
        for method, now in zip(panel.METHODS, (.1,.2,.3)):
            targets = panel.backup(x, m, method)
            self.assertEqual(targets.shape, (2,12))
            self.assertEqual(targets[0, 0], 23.)
            self.assertAlmostEqual(targets[1, 3], 3.+now)
        with self.assertRaises(ValueError):
            panel.backup(x, fake(12), panel.METHODS[0])

    def test_only_observed(self):
        v = self.data['valid']
        m = candidate()
        m['first'][3][9] = 2
        m['second'][3][1] = 1
        v['validation'][:] = np.nan
        v['r0'][:] = v['r1'][:] = np.nan
        v['next_x'][:,:9,:] = np.nan
        a, b = panel.decisions(m, v)
        self.assertEqual((a.tolist(), b.tolist()), ([9,9], [1,1]))

    def test_threshold_uses_feedback_not_validation(self):
        with self.assertRaises(ValueError):
            freeze.threshold(self.rows)
        train = self.rows[:2]
        for _, r in train:
            r['r1'][8][2][2] = .1
        baseline = freeze.threshold(train)
        self.assertEqual(freeze.simple(baseline, demo()), (8,2))
        self.assertEqual(freeze.simple(baseline, demo(False)), (8,2))

    def test_development_options(self):
        with self.assertRaises(ValueError):
            freeze.training_options(self.rows)
        train = self.rows[:2]
        train[0][1]['r1'][8][2][2] = .1
        scores = freeze.training_options(train)['undisclosed']
        self.assertEqual(scores['loss72'], {'save+worker+army':2})
        self.assertEqual(scores['capital108'], {'save+worker+army':1, 'army':1})

    def test_freeze(self):
        task = self.info['job']
        smoke = dict(resume_exact=True, backup_exact=True, backup_max_error=1e-7, trials=9, job=task)
        models = [candidate() for _ in range(9)]
        models[5]['first'][3][9] = 2.
        metrics = [panel.assess_valid(m, self.data['valid']) for m in models]
        summary = dict(job=task, id=['ab.reward.q.v1',task,[list(t) for t in panel.TRIALS],
                                    32,64,400,100], step=800,
                       environment=dict(gpu='test',cuda='test'),
                       history=[dict(step=n,loss=[.01]*9) for n in range(100,801,100)],
                       metrics=metrics, selected=panel.winners(metrics))
        self.assertEqual(summary['selected'], {'loss72':0, 'capital72':5, 'capital108':6})
        freeze.verify(summary, models, smoke, task, self.data)
        for path, v in ((('step',), 799), (('metrics',0,'mean'), 22.),
                        (('selected','capital108'), 7), (('history',3,'loss'), [float('inf')]*9)):
            changed = deepcopy(summary)
            target = changed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = v
            with self.assertRaises(ValueError):
                freeze.verify(changed, models, smoke, task, self.data)
        models[0]['first'][0][0][19] = 1.
        with self.assertRaises(ValueError):
            freeze.verify(summary, models, smoke, task, self.data)
