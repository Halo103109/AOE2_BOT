"""Audits on hand-authored outcomes and frozen functions. No fit or optimizer step."""
from importlib.util import find_spec
import unittest

from loop_cases import played, ENGINE, REFERENCE, SIM, complete, micro, scenario
from training.loop import data, evaluation, metrics
from training.loop.branches import intervene
from training.loop.predict import Frozen
from training.loop.protocol import digest
from training.loop.rewards import CASES, audit, gae, terminal
from training.loop.runner import Binding
from training.loop.splits import partition


class OutcomeTests(unittest.TestCase):
    def test_unresolved_bounds_and_cluster_weighting(self):
        rows = [dict(family='a', target='win', probs=[1, 0, 0, 0])]*10
        rows.append(dict(family='b', target='unresolved', probs=[1, 0, 0, 0]))
        rep = metrics.outcomes(rows)
        self.assertEqual(rep['families'], 2)
        self.assertAlmostEqual(rep['brier'], 1.)
        self.assertEqual(rep['unresolved_rate'], .5)
        self.assertAlmostEqual(rep['win_bounds'][0], .5)
        self.assertAlmostEqual(rep['win_bounds'][1], 1.)
        bounds = metrics.tournament([dict(family='a', candidate='win', baseline='loss'),
                                     dict(family='b', candidate='unresolved', baseline='unresolved')], draws=100)
        self.assertEqual(bounds['pessimistic']['delta'], 0.)
        self.assertEqual(bounds['optimistic']['delta'], 1.)
        with self.assertRaisesRegex(ValueError, 'failures'):
            terminal('crash')
        with self.assertRaisesRegex(ValueError, 'probabilities'):
            metrics.outcomes([dict(rows[0], probs=[.5, .5, .5, .5])])

    def test_long_match_does_not_outweigh_short_mirror(self):
        same = dict(family='one', probs=[.5, 0., .5, 0.], baseline=0.)
        rows = [dict(same, target='win', weight=1., candidate=1.)]
        rows += [dict(same, target='loss', weight=.25, candidate=0.) for _ in range(4)]
        outcomes = metrics.outcomes(rows)
        self.assertAlmostEqual(outcomes['bins'][5]['observed'], .5)
        self.assertEqual(outcomes['win_bounds'], [.5, .5])
        self.assertAlmostEqual(metrics.paired(rows, draws=100)['delta'], .5)
        with self.assertRaisesRegex(ValueError, 'weight'):
            metrics.outcomes([dict(rows[0], weight=-1)])

    def test_terminal_gae_and_noninferiority(self):
        advantage, ret = gae([0., 0., -1.], [.6, -.1, .3, 0.], [1., 1., 1.], lam=1.)
        for v in ret:
            self.assertAlmostEqual(v, -1.)
        self.assertAlmostEqual(advantage[0], -1.6)
        cases = [dict(case=k, candidate='draw', reference='draw') for k in CASES]
        self.assertTrue(audit(cases)['noninferior'])
        self.assertFalse(audit(cases[:-1])['complete'])
        cases[3].update(candidate='unresolved')
        self.assertFalse(audit(cases)['noninferior'])


def split_key(split):
    return next('fixture-'+str(i) for i in range(200) if partition('fixture-'+str(i), 'test') == split)


@SIM
@unittest.skipUnless(find_spec('torch'), 'install torch to test the offline learner')
class BoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from training.loop.networks import Networks
        cls.net = Networks(4, seed=200)
        cls.weights = cls.net.export(REFERENCE, phases=('clone', 'q', 'value'))
        # Force high probability on the synthetic knight's legal attack.
        bias = cls.weights['tensors']['actor.2.bias']
        bias[:-1] = [-15.]*len(bias[:-1])
        bias[12] = 15.

    def run_case(self, decisive=True, split='train'):
        k = digest(self.weights)
        subject = dict(kind='network', sha256=k, sample=True, tactics=True)
        return micro(scenario(decisive=decisive), subject,
                     bindings={k: Binding(k, lambda: Frozen(self.weights))}, family=split_key(split))

    def dataset(self, task, decisive=True, split='train'):
        run = self.run_case(decisive, split)
        key = digest(self.weights) if task == 'ppo' else None
        if task == 'q':
            rows = intervene(run, 1, [12, 13])
        else:
            rows = data.episode(complete(run), 1, task, behavior=key)
        return data.dataset(task, episodes=[rows], split=split, reference=REFERENCE,
                            salt=run.salt, engine=ENGINE, behavior=key)

    def test_no_stale_policy_and_no_unresolved_rewards(self):
        from training.loop.learner import _ppo_check
        ds = self.dataset('ppo')
        self.assertEqual(ds['rows'][0]['action'], 12)
        self.assertEqual(ds['rows'][0]['reward'], 1.)
        self.assertAlmostEqual(ds['rows'][0]['return'], 1.)
        restored = type(self.net).restore(self.weights)
        kl = _ppo_check(restored, ds['rows'], 'cpu', 4, origin=True)
        self.assertAlmostEqual(kl, 0., places=5)
        before = ds['rows'][0]['probability']
        ds['rows'][0]['probability'] = .2
        with self.assertRaisesRegex(ValueError, 'sampling probabilities'):
            _ppo_check(restored, ds['rows'], 'cpu', 4, origin=True)
        with self.assertRaisesRegex(ValueError, 'distribution'):
            data.validate(ds)
        ds['rows'][0]['probability'] = before
        ds['rows'][0]['reward'] = 9.
        with self.assertRaisesRegex(ValueError, 'targets changed'):
            data.validate(ds)
        censored = self.dataset('ppo', decisive=False)
        self.assertEqual(censored['rows'], [])
        self.assertEqual(data.validate(censored)['censored'], 1)
        run = complete(self.run_case())
        with self.assertRaisesRegex(ValueError, 'on-policy'):
            data.episode(run, 1, 'ppo', behavior=digest('another actor'))

    def test_disjoint_components_and_checkpoint_guard(self):
        import torch
        from training.loop.learner import Fit, combine, prepare, _dump_optimizer, _restore_optimizer
        from training.loop.networks import Networks
        value = Networks(4, seed=201).export(REFERENCE, phases=('value',), temperature=2.)
        q = Networks(4, seed=202).export(REFERENCE, phases=('q',))
        model = combine(self.weights, value, q)
        for k, v in model['tensors'].items():
            src = {'reference': value, 'actor': self.weights, 'intervention': q}[k.split('.')[0]]
            self.assertEqual(v, src['tensors'][k])
        self.assertEqual(model['temperature'], 2.)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            combine(self.weights, value, dict(q, reference=digest('bad')))
        settings = Fit(epochs=2, batch=8, seed=0, width=4, architecture='summary')
        with self.assertRaisesRegex(ValueError, 'wrong source'):
            prepare(self.dataset('value'), settings)
        with self.assertRaisesRegex(ValueError, 'training partition'):
            prepare(self.dataset('value', split='dev'), settings)
        params = list(self.net.actor.parameters())
        opt = torch.optim.AdamW(params, foreach=False)
        empty = _dump_optimizer(opt, params)
        _restore_optimizer(opt, params, empty, 0)
        with self.assertRaisesRegex(ValueError, 'counter'):
            _restore_optimizer(opt, params, empty, 1)
        self.assertEqual(self.net.export(REFERENCE)['phases'], [])

    def q_report(self, spec):
        ds = self.dataset('q', split='dev')
        with self.assertRaisesRegex(ValueError, 'without its reference results'):
            evaluation.q_report(spec, ds, draws=100)
        return evaluation.q_report(spec, ds, draws=100, games=played(ds))

    def test_v_policy_and_q_heldout_reports(self):
        train = self.dataset('value')
        held = self.dataset('value', split='dev')
        with self.assertRaisesRegex(ValueError, 'partition'):
            evaluation.calibrate(self.weights, train)
        with self.assertRaisesRegex(ValueError, 'raw V'):
            evaluation.calibrate(self.weights, self.dataset('value', split='calibration'))
        with self.assertRaisesRegex(ValueError, 'leaks'):
            data.compatible(train, held)  # same artificial seed, relabelled family
        baseline = dict(schema='ab.loop.baseline.v1', features=list(evaluation.LINEAR),
                        prior=[.25]*4, linear=[[0.]*4 for _ in range(len(evaluation.LINEAR)+1)],
                        engine=ENGINE, salt='test', reference=REFERENCE)
        report = evaluation.value_report(self.weights, held, baseline, draws=100)
        self.assertAlmostEqual(report['scores']['prior']['brier'], .75)
        self.assertEqual(set(report['by_phase']), {'early'})
        policy = evaluation.policy_report(self.weights, self.dataset('clone', split='dev'))
        self.assertEqual(policy['nontrivial_fraction'], 1.)
        q = self.q_report(self.weights)
        self.assertEqual(q['paired_starts'], 1)
        self.assertEqual(q['sampled_actions'], 2)
        self.assertGreater(q['legal_actions'], q['sampled_actions'])
        self.assertEqual(q['choices_differ'], 0)
        self.assertEqual(q['sample_regret']['delta'], 0.)
        self.assertIsNone(terminal('unresolved'))

    def test_unsimulated_first_choice_is_not_the_best_tested_choice(self):
        from copy import deepcopy
        spec = deepcopy(self.weights)
        # Only 12 and 13 have been played. Force Q to prefer action 0.
        spec['tensors']['intervention.2.bias'][0] = 20.
        report = self.q_report(spec)
        self.assertEqual(report['top_covered']['q'], 0)
        self.assertEqual(report['informative_families'], 0)
        self.assertEqual(report['sample_regret']['delta'], 0.)
        self.assertEqual(report['menu_gain']['base']['pessimistic']['delta'], 0.)
        self.assertEqual(report['menu_gain']['policy']['pessimistic']['delta'], -1.)
        self.assertEqual(report['menu_gain']['policy']['optimistic']['delta'], 0.)


if __name__ == '__main__':
    unittest.main()
