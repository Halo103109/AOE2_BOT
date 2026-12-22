"""Frozen next-stage policies select from observations, never from future outcomes."""
import unittest

import numpy as np

from tests.test_net_reward_job import demo, fake
from tools import net_credit_holdout, net_credit_job as job, net_credit_report as report
from training import net_credit_panel as panel, net_reward_panel as old


def sample(split):
    rows = [({'split':split},demo(force)) for force in (True,False)]
    return old.unpack_rows(old.pack_rows(rows,split),split)


class Credit(unittest.TestCase):
    def test_fresh(self):
        plan = net_credit_holdout.protocol()
        known = report.source.batch.protocol()['jobs']
        self.assertEqual(len(plan['jobs']),120)
        self.assertEqual(set(j['split'] for j in plan['jobs']),{'test'})
        self.assertFalse({r['seed'] for r in known}&{r['seed'] for r in plan['jobs']})

    def test_feedback(self):
        d = sample('train')
        d['r1'][0,0,:,2] = [.6,.1,.8,.9]
        d['r1'][1,0,:,2] = [.6,.1,.8,.9]
        actor = fake(4)
        actor[3] = [.4,.5,.2,.1]
        got = panel.feedback(d,actor)
        self.assertEqual(got['actions'][0,0],1)
        self.assertEqual(got['observed'][0,0],.1)
        self.assertEqual(got['actions'][1,0],3)
        self.assertEqual(got['observed'][1,0],.9)
        self.assertEqual(got['relative'][1,0],0.)
        self.assertEqual(got['bootstrap'][0,0],.5)
        self.assertAlmostEqual(got['relative'][0].sum(),0.)
        self.assertLess(job.check_targets(d,{17:actor}),1e-10)

    def test_observation_change_is_allowed_but_utility_cannot_change_choice(self):
        d = sample('train')
        actor = fake(4)
        x = panel.feedback(d,actor)
        d['r1'][:,:,2,:] = 123.
        z = panel.feedback(d,actor)
        for key in x:
            np.testing.assert_array_equal(x[key],z[key])

    def test_pack_and_verify(self):
        later = {s:fake(4) for s in panel.SEEDS}
        b = {k:panel.pack(sample(k),later,k) for k in ('train','valid')}
        datasets = {k:panel.arrays(raw,k) for k,raw in b.items()}
        self.assertEqual(set(datasets['train']),{'x','first_mask','targets'})
        self.assertEqual(set(datasets['valid']),{'x','first_mask','validation'})
        with self.assertRaises(ValueError):
            panel.arrays(b['valid'],'train')
        with self.assertRaises(ValueError):
            panel.pack(sample('valid'),later,'train')
        with self.assertRaises(ValueError):
            panel.pack(sample('valid'),later,'test')
        task, nb = job.program(b)
        self.assertEqual(len(nb['cells']),6)
        self.assertEqual(job.program(b)[0],task)
        candidates = [fake(12) for _ in panel.LANES]
        smoke = dict(job=task,trials=9,steps=40,resume_exact=True)
        params = ['ab.credit.fit.v1',task,[list(t) for t in panel.LANES],400,64,100]
        run = dict(job=task,id=params,environment=dict(cuda='smoke',gpu='smoke'),
                   primary=['relative',17],step=400,
                   history=[dict(step=i,loss=[0.]*9) for i in range(100,401,100)],
                   metrics=[panel.validate_first(m,datasets['valid'],s)
                            for m,(_,s) in zip(candidates,panel.LANES)])
        report.verify(task,datasets,run,smoke,candidates)
        run['primary'] = ['observed',41]
        with self.assertRaises(ValueError):
            report.verify(task,datasets,run,smoke,candidates)
        run['primary'] = ['relative',17]
        candidates[0][3][9] = 2.
        with self.assertRaises(ValueError):
            report.verify(task,datasets,run,smoke,candidates)

    def test_hidden_purchases_use_only_legal_actions_at_the_start(self):
        from tools.net_reward_delay_report import opening_choices

        x = [0.]*20
        first = fake(12)
        first[3][0] = 100.  # Cannot attack with no army.
        self.assertEqual(opening_choices([x], first), ['hold'])
        first[3][7] = 1.
        self.assertEqual(opening_choices([x, x], first), ['now_worker']*2)
        first[3][8] = 2.
        self.assertEqual(opening_choices([x], first), ['now_army'])
        for col in (0, 1, 7, 19):
            other = x.copy()
            other[col] = 1.
            with self.assertRaises(ValueError):
                opening_choices([other], first)
        with self.assertRaises(ValueError):
            opening_choices([], first)

    def test_original_bias(self):
        d = sample('train')
        d['r1'][:,8,:,2] = .1
        rows = report.diagnostic(d,dict(first=fake(12),second=fake(4)),['a','a'])
        self.assertEqual(rows['a']['target_miss'],2)
        self.assertEqual(rows['a']['observed'],{'army':2})
        self.assertEqual(rows['a']['trained'],{'save':2})
