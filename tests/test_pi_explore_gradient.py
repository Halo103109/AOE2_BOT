"""Bounded numerical unit test. No simulator, training corpus or external model."""
from copy import deepcopy
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from pi_explore import fit, plan, policy
from pi_ppo import __main__ as producer, update
from training.loop import archive, data, predict
from training.loop.protocol import digest
import pi_ppo_checks as checks
from test_loop_credit import ENGINE, REFERENCE, SALT, played


DEVICE = os.environ.get('PI_EXPLORE_TEST_DEVICE', 'cpu')


def fixture(spec, temperature):
    """Two public synthetic families, one choice and one forced menu per trajectory."""
    scorer = predict.Frozen(spec)
    policy.ActorTemperature(temperature).attach(scorer.net)
    episodes = []
    for i, target in enumerate(('loss', 'win')):
        run = played(target, [0., 0.], number=i)
        run.players[1]['sha256'] = digest(spec)
        first, single = run.decisions
        first['state']['tables']['options'][1][0][0] = 1.
        single.update(mask=[True]+[False]*(predict.N-1))
        single['state']['choices'] = [0]
        single['state']['tables']['options'] = single['state']['tables']['options'][:1]
        for row, a in zip(run.decisions, (i, 0), strict=True):
            out = scorer.infer(row['x'], row['mask'], state=row['state'])
            row.update(action=a, suggested=a, behavior=digest(spec), outputs=out, probability=out['pi'][a])
        episodes.append(data.episode(run, 1, 'ppo', behavior=digest(spec)))
    return data.dataset('ppo', episodes=episodes, reference=REFERENCE, engine=ENGINE, salt=SALT,
                        split='train', behavior=digest(spec))


@unittest.skipUnless(find_spec('torch') or DEVICE != 'cpu', 'optional Torch gradient check')
class Gradient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if DEVICE not in ('cpu', 'cuda'):
            raise ValueError('expected cpu or cuda')
        producer.runtime(DEVICE)
        from training.loop import learner
        if DEVICE == 'cuda':
            checks.environment(learner.torch)
        cls.learner = learner
        cls.spec = learner.Structured(8, [], seed=0).export(REFERENCE, phases=['clone'], temperature=3.)
        cls.cfg = learner.Fit(epochs=2, batch=4, width=8, seed=17, device=DEVICE, lr=.0001, max_kl=.02)

    def test_masked_actor_ratio_and_unscaled_nonzero_critic(self):
        critic, pi = [], []
        for temperature in plan.ARMS.values():
            rows = fixture(self.spec, temperature)['rows']
            scores, kl = policy.score(self.spec, rows, self.cfg, temperature, origin=True)
            self.assertLess(kl, 1.e-6)
            for row, (_, p, ratio) in zip(rows, scores, strict=True):
                self.assertAlmostEqual(ratio, 1., delta=1.e-5)
                self.assertTrue(all(x == 0. for x, ok in zip(p, row['mask']) if not ok))
                self.assertEqual(sum(x > 0 for x in p), sum(row['mask']))
            self.assertEqual([sum(r['mask']) for r in rows], [2, 1, 2, 1])
            critic.append([r['value'] for r in rows])
            pi.append(scores[0][1][0])
        self.assertTrue(any(critic[0]))
        self.assertEqual(*critic)
        self.assertLess(abs(pi[1]-.5), abs(pi[0]-.5))

    def test_adamw_interruption_and_orphan_publication(self):
        for temperature in plan.ARMS.values():
            with self.subTest(temperature=temperature), TemporaryDirectory() as temp:
                ds = fixture(self.spec, temperature)
                stats = data.validate(ds)
                self.assertEqual(stats['source'], 'synthetic')
                with self.assertRaisesRegex(ValueError, 'wrong source'):
                    self.learner.prepare(ds, self.cfg, self.spec)
                # Only the synthetic source boundary is substituted. Keep
                # support, PPO, AdamW, exports and archive validation real.
                with patch.object(self.learner, 'validate_data', return_value=stats):
                    self.check_resume(Path(temp), ds, stats, temperature)

    def check_resume(self, root, ds, stats, temperature):
        ex = NS(_settings=lambda *args: self.cfg, budget=Mock())

        def context(name):
            return NS(initial=self.spec, previous=None, behavior=digest(self.spec), step=1, temperature=temperature,
                      outcomes=dict(hold=[]), refused=0, sample=digest([ds, temperature]),
                      fit=root/name/'fit.json.gz', final=root/name/'fit/final.json.gz')

        def run(c, create=True):
            return fit.fit(ex, c, ds, stats, create=create)

        full = context('continuous')
        with checks.trace(self.learner, self.cfg) as trace:
            state, report = run(full)
        checks.check_update(report, DEVICE, positions=2, steps=2, max_kl=self.cfg.max_kl)
        checks.check_trace(trace, self.spec, state)
        self.assertNotEqual(update.parameters(self.spec)['policy'], update.parameters(state['model'])['policy'])

        interrupted = context('resumed')
        write = archive.write

        def stop_before_receipt(path, item):
            if path.name == 'saved-000001.json.gz':
                raise InterruptedError
            return write(path, item)

        with checks.trace(self.learner, self.cfg) as resumed:
            with patch.object(archive, 'write', stop_before_receipt), self.assertRaises(InterruptedError):
                run(interrupted)
            self.assertEqual(len(resumed), 1)
            self.assertEqual(run(interrupted), (state, report))
        checks.check_trace(resumed, self.spec, state)
        for path in full.final.parent.iterdir():
            self.assertEqual(path.read_bytes(), (interrupted.final.parent/path.name).read_bytes())

        def orphan(name, last):
            c = context(name)
            for path in full.final.parent.glob('*-000001.json.gz'):
                archive.write(c.final.parent/path.name, archive.read(path))
            archive.write(c.final.parent/'epoch-000002.json.gz', last)
            return c

        with patch.object(self.learner.torch.optim.AdamW, 'step', side_effect=AssertionError('extra update')):
            valid = orphan('last', state)
            self.assertEqual(run(valid), (state, report))
            with patch.object(archive, 'write', side_effect=AssertionError('verify wrote')):
                self.assertEqual(run(valid, create=False), (state, report))

            bad = deepcopy(state)
            bad['model'] = dict(self.spec, phases=['clone', 'ppo'])
            bad['curve'][-1]['decision_kl'] = .01
            update._validate(valid, ds, self.cfg, stats, bad, state['plan'])
            frozen = deepcopy(state)
            frozen['model']['tensors']['reference.outcomes.bias'][0] += 1.
            wrong_opt = deepcopy(state)
            wrong_opt['optimizer'][0]['step'] += 1
            for reason, record in [('KL mismatch', bad), ('unrelated weights', frozen),
                                   ('AdamW counter', wrong_opt),
                                   ('temperature', dict(state, actor_temperature=3.-temperature)),
                                   ('sampler', dict(state, sample=digest('unrelated')))]:
                c = orphan(reason, record)
                with self.assertRaisesRegex(ValueError, reason):
                    run(c)
                self.assertFalse((c.final.parent/'saved-000002.json.gz').exists())
                self.assertFalse(c.final.exists() or c.fit.exists())


if __name__ == '__main__':
    unittest.main()
