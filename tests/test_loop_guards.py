"""Adversarial, wholly synthetic reports. These are not match observations."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from loop_cases import SIM
from test_loop_pool import synthetic_summaries
from test_loop_study import fixture_plan
from training.loop import archive, guards, study
from training.loop.experiment import Experiment
from training.loop.protocol import digest


class Partition(dict):
    """Only the metadata that head admission reads before the patched validation."""
    index = {'chunks': [1]}


class Imitation(unittest.TestCase):
    def test_delegate_and_rare_response(self):
        row = dict(opportunities=6, top_accuracy=.8)
        report = dict(nontrivial_fraction=.7, nontrivial_accuracy=.9, always_base_accuracy=.85,
                      override=row, screen_switch=dict(opportunities=0, top_accuracy=None))
        self.assertFalse(guards.imitation(report))
        self.assertEqual(guards.imitation(report, screen=True), ['no-examples/screen_switch'])
        report.update(nontrivial_accuracy=.85, screen_switch=row, override=dict(row, top_accuracy=.5))
        self.assertEqual(guards.imitation(report, screen=True),
                         ['no-gain-over-delegating', 'most-choices-missed/override'])
        self.assertIn('no-choice', guards.imitation(dict(report, nontrivial_fraction=0)))


@SIM
class Audits(unittest.TestCase):
    def setUp(self):
        plan = fixture_plan()
        plan['policy']['dev_per_update'] = 2
        self.study = study.Study(plan)
        self.pool = self.study.pool()

    def compare(self, *, step=2, wins=('candidate',), unresolved=False, payment=True, kl=False):
        jobs = self.study.audit_jobs(step)
        rows = synthetic_summaries(self.pool, jobs)
        for r in rows:
            j = r['job']
            label = j['subject']
            identity = digest(label)
            r.update(hash=identity, status='timeout' if unresolved else 'win',
                     ending='timeout' if unresolved else 'conquest',
                     winners=[] if unresolved else [j['seat'] if label in wins else j['against']])
            r['subject'].update(accepted_trace=identity, paid_trace=identity if payment else digest(0),
                                target='unresolved' if unresolved else 'win' if label in wins else 'loss')
            r['opponent']['target'] = 'unresolved' if unresolved else 'loss' if label in wins else 'win'
        return guards.policy(step, self.pool, jobs, rows, {}, dict(model={}, kl_stop=kl, curve=[]),
                             self.study.limits, tactics=False)

    def test_first_update_alias_and_new_control(self):
        ok = self.compare(step=1)
        self.assertEqual(ok['decision'], 'keep-frozen-reward')
        self.assertEqual(ok['comparisons']['imitation'], ok['observed'])
        self.assertEqual(set(self.compare()['comparisons']), {'behavior', 'rule', 'imitation', 'base'})

    def test_holds_cumulative_and_control_regression(self):
        for name in ('base', 'rule', 'imitation'):
            with self.subTest(name):
                review = self.compare(wins=(name,))
                self.assertEqual(review['decision'], 'stop')
                self.assertIn('regression/'+name, review['hold'])
                self.assertNotIn('regression/behavior', review['hold'])

    def test_inconclusive_or_no_executed_effect(self):
        held = self.compare(unresolved=True)
        self.assertEqual(held['decision'], 'insufficient-evidence')
        self.assertIn('terminal-coverage/candidate', held['hold'])
        self.assertIn('no-production-difference', self.compare(payment=False)['hold'])
        self.assertIn('policy-shift', self.compare(kl=True)['hold'])

    def test_unqualified_opponent_never_opens_test(self):
        with TemporaryDirectory() as path:
            ex = Experiment(self.study, path)
            with patch.object(ex, '_qualified', return_value={'records': [dict(strong=False)]}), \
                 patch.object(ex, '_reference', side_effect=AssertionError('test opened')):
                with self.assertRaisesRegex(ValueError, 'unqualified'):
                    ex.assess()
            self.assertFalse((ex.home/'validation').exists())

    def test_held_clone_cannot_force_policy(self):
        with TemporaryDirectory() as path:
            ex = Experiment(self.study, path)
            model = dict(reference=self.study.reference, phases=['clone'])
            assessment = dict(model=digest(model), dataset='test')
            root = ex.home/'heads'/'clone'
            archive.write(root/'gate.json.gz', dict(model=archive.write(root/'model.json.gz', model),
                assessment=archive.write(root/'assessment.json.gz', assessment), hold=['insufficient']))
            with patch.object(ex, '_dataset', return_value={}), \
                 patch('training.loop.shards.dataset_id', return_value='test'), \
                 patch.object(ex, '_record', side_effect=AssertionError('unexpected sampling')):
                with self.assertRaisesRegex(ValueError, 'imitation held'):
                    ex.update(1)

    def test_failed_head_does_not_suppress_policy_fit(self):
        try:
            from training.loop.learner import InsufficientSupport
        except ImportError:
            self.skipTest('torch unavailable')
        with TemporaryDirectory() as path:
            ex = Experiment(self.study, path)
            def prepare(task):
                if task == 'q':
                    raise InsufficientSupport('tied siblings')
                return [task]
            def train(task, source):
                self.assertEqual(source, [task])
                if task == 'clone':
                    archive.write(ex.home/'heads'/'clone'/'gate.json.gz', dict(hold=[]))
                return digest(task)
            with patch.object(ex, '_head_data', side_effect=prepare), \
                 patch.object(ex, '_fit_head', side_effect=train):
                self.assertEqual(ex.fit_heads(), dict(clone=digest('clone'), value=digest('value'),
                                                      held={'q': 'tied siblings'}))
            self.assertFalse((ex.home/'imitation.json.gz').exists())
            with patch.object(ex, '_head_data', side_effect=ValueError('invalid data')), \
                 patch.object(ex, '_fit_head', side_effect=AssertionError('allocated optimizer')):
                with self.assertRaisesRegex(ValueError, 'invalid data'):
                    ex.fit_heads()

    def test_only_q_accepts_branch_provenance(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch unavailable')
        with TemporaryDirectory() as path:
            ex = Experiment(self.study, path)
            for task, source, wrong in (('q', 'sim-branch', 'sim'), ('clone', 'sim', 'sim-branch')):
                ds = Partition(split='train')
                stats = dict(source=source, samples=8, censored=0, episodes=4)
                if task == 'q':
                    stats.update(families=64, comparable=4, refused=0, undecided=0, unverified=0,
                                 contrasts=64, contrast_families=64)
                # These stand-ins have no archive. test_loop_q_integrity covers its checks.
                with patch.object(ex, '_dataset', return_value=ds), patch.object(ex, '_separate'), \
                     patch('training.loop.data.validate', return_value=stats), \
                     patch('training.loop.data.compatible'), patch('training.loop.learner.prepare'):
                    self.assertEqual(ex._head_data(task), [ds, ds])
                    stats['source'] = wrong
                    with self.assertRaisesRegex(ValueError, 'need simulator'):
                        ex._head_data(task)
