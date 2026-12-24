"""Referee networks on invented data. Weights never move here unless training tests are switched on.

AOE2_REFEREE_TRAINING_TESTS=1 also runs the real optimizer acceptance. Use it on
the training machine only.
"""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from training.loop.protocol import digest
from training.referee_value import contract, evaluate, fixture, inputs, store, study

HAS_TORCH = find_spec('torch') is not None
TRAINING = os.environ.get('AOE2_REFEREE_TRAINING_TESTS') == '1'
if HAS_TORCH:
    import torch
    from training.referee_value import learner, model
    from training.referee_value.predict import Predictor

    class Still(torch.optim.AdamW):
        """Counts steps and keeps valid state without changing a weight."""
        def step(self, closure=None):
            for p in (p for g in self.param_groups for p in g['params']):
                s = self.state[p]
                s.setdefault('step', torch.tensor(0.))
                s['step'] = s['step']+1
                for k in ('exp_avg', 'exp_avg_sq'):
                    s.setdefault(k, torch.zeros_like(p))


@unittest.skipUnless(HAS_TORCH, 'PyTorch not installed')
class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        cls.package = fixture.write(cls.tmp/'package', *fixture.build(dict(train=8, dev=3, calibration=3, test=3)))
        cls.examples = contract.load(cls.package)
        cls.train = cls.examples.split('train').natural()
        cls.spec = inputs.fit_spec(cls.train)

    def nets(self):
        """Random weights. The linear model starts at zero, so perturb it."""
        for architecture in model.ARCHITECTURES:
            net = model.Referee(inputs.sizes(self.spec), architecture=architecture, width=16, seed=3)
            if architecture == 'linear':
                rng = torch.Generator().manual_seed(1)
                with torch.no_grad():
                    for p in net.parameters():
                        p.normal_(0, .1, generator=rng)
            yield net.eval()

    def probs(self, net, examples, view='history'):
        return evaluate.probabilities(model.logits(net, inputs.encode(self.spec, examples, view)))


class Symmetry(Case):
    def test_swap_exchanges_win_and_loss_and_keeps_draw(self):
        other = self.examples.swapped()
        for net in self.nets():
            for view in inputs.VIEWS:
                a, b = self.probs(net, self.examples, view), self.probs(net, other, view)
                np.testing.assert_allclose(a, b[:, ::-1], atol=1.e-6)
                np.testing.assert_allclose(a.sum(1), 1., atol=1.e-12)
                self.assertGreater(np.abs(a[:, 0]-a[:, 2]).max(), 1.e-3)

    def test_equal_seats_have_equal_chances(self):
        x = self.examples.take(np.arange(len(self.examples)) < 20)
        for a in (x.values, x.mask, x.grid, x.grid_mask):
            a[:, 1] = a[:, 0]
        x.own = [[p[0], p[0]] for p in x.own]
        for net in self.nets():
            p = self.probs(net, x)
            np.testing.assert_allclose(p[:, 0], p[:, 2], atol=1.e-6)

    def test_mirrored_map(self):
        for turn in (lambda g: g[..., ::-1], lambda g: g[..., ::-1, :], lambda g: g.swapaxes(-1, -2)):
            x = self.examples.take(np.ones(len(self.examples), bool))
            x.grid, x.grid_mask = turn(x.grid).copy(), turn(x.grid_mask).copy()
            for net in self.nets():
                np.testing.assert_allclose(self.probs(net, x), self.probs(net, self.examples), atol=1.e-6)

    def test_grid_and_trends_matter_only_where_allowed(self):
        shared = list(self.nets())[1]
        x = self.examples.take(np.ones(len(self.examples), bool))
        x.grid[:, 0] += 3
        self.assertGreater(np.abs(self.probs(shared, x)-self.probs(shared, self.examples)).max(), 1.e-5)
        y = self.examples.take(np.ones(len(self.examples), bool))
        y.values[:, :, self.spec['trend']] *= 5
        np.testing.assert_array_equal(self.probs(shared, y, 'snapshot'), self.probs(shared, self.examples, 'snapshot'))
        self.assertGreater(np.abs(self.probs(shared, y)-self.probs(shared, self.examples)).max(), 1.e-5)


class Artifacts(Case):
    def settings(self, **changes):
        return learner.Fit(**dict(dict(architecture='shared', view='history', seed=0, epochs=2, batch=64,
                                       width=8, every=1), **changes))

    def binding(self):
        return study.Study(self.package, study.fixture_plan(), self.tmp/'unused').binding(self.train)

    def test_initialization_is_fixed_and_shared_by_both_views(self):
        torch.manual_seed(99)
        before = torch.random.get_rng_state()
        a, b, c = (model.Referee(inputs.sizes(self.spec), architecture='shared', width=8, seed=s).state_dict()
                   for s in (5, 5, 6))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertFalse(all(torch.equal(a[k], c[k]) for k in a))
        self.assertEqual(learner.order(1, 2, 50), learner.order(1, 2, 50))
        self.assertNotEqual(learner.order(1, 2, 50), learner.order(1, 3, 50))

    def test_objective_reaches_every_weight(self):
        """One backward pass and no update."""
        x = model.tensors(inputs.encode(self.spec, self.train, 'history'))
        y = torch.as_tensor(self.train.target)
        w = torch.as_tensor(contract.weights(self.train.meta)*len(self.train), dtype=torch.float32)
        for net in self.nets():
            learner.objective(net, x, y, w).backward()
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                and bool(p.grad.any()) for p in net.parameters()))

    def test_fit_bookkeeping_and_resume_identity_without_updates(self):
        states = []
        with patch.object(torch.optim, 'AdamW', Still):
            whole = learner.fit(self.train, self.spec, self.settings(), self.binding(), checkpoint=states.append)
            self.assertEqual([s['epoch'] for s in states], [1, 2])
            self.assertEqual(digest(whole['model']['tensors']), whole['initial'])
            first = json.loads(json.dumps(states[0]))
            again = learner.fit(self.train, self.spec, self.settings(), self.binding(), resume=first)
            self.assertEqual(digest(whole), digest(again))
            for bad in (dict(settings=self.settings(view='snapshot')), dict(settings=self.settings(seed=1)),
                        dict(settings=self.settings(epochs=3)),
                        dict(binding=dict(self.binding(), data='0'*64))):
                args = dict(dict(settings=self.settings(), binding=self.binding()), **bad)
                with self.assertRaisesRegex(ValueError, 'different fit protocol'):
                    learner.fit(self.train, self.spec, args['settings'], args['binding'], resume=first)
            broken = deepcopy(first)
            broken['optimizer'][0]['step'] = 1
            with self.assertRaisesRegex(ValueError, 'AdamW counter'):
                learner.fit(self.train, self.spec, self.settings(), self.binding(), resume=broken)
        for part in (self.examples.split('train'), self.examples.split('dev').natural()):
            with self.assertRaisesRegex(ValueError, 'only natural training'):
                learner.fit(part, self.spec, self.settings(), self.binding())

    def test_restore_is_exact_and_refuses_damage(self):
        net = list(self.nets())[1]
        spec = model.export(net, view='history', width=16, seed=3, spec=self.spec, binding=self.binding(), trained={})
        back = model.restore(json.loads(json.dumps(spec)))
        np.testing.assert_array_equal(self.probs(net, self.train), self.probs(back, self.train))
        for change in (lambda a: a.update(schema='x'), lambda a: a.update(extra=1), lambda a: a.update(temperature=2.),
                       lambda a: a['tensors'].popitem(), lambda a: a['binding'].pop('package'),
                       lambda a: a['tensors']['head.2.bias'].__setitem__(0, float('nan'))):
            bad = deepcopy(spec)
            change(bad)
            with self.assertRaises(ValueError):
                model.restore(bad)

    def test_prediction_reports_what_it_cannot_judge(self):
        nets = [model.Referee(inputs.sizes(self.spec), architecture='shared', width=16, seed=s) for s in (0, 1)]
        artifacts = [model.export(n, view='history', width=16, seed=s, spec=self.spec, binding=self.binding(),
                                  trained={}) for s, n in enumerate(nets)]
        predict = Predictor(artifacts)
        x = self.examples.split('dev')
        x.own[0] = [dict(x.own[0][0], **{'controller.version': 'gamma'}), x.own[0][1]]
        x.values[1, 0, x.manifest.names.index('stock.food')] = 1.e7
        out = predict(x)
        self.assertEqual((out[0]['status'], out[0]['reasons'], out[0]['probabilities']),
                         ('unsupported', ['own.controller.version'], None))
        self.assertEqual((out[1]['status'], out[1]['reasons']), ('out-of-range', ['stock.food']))
        self.assertAlmostEqual(sum(out[1]['probabilities'].values()), 1.)
        self.assertGreater(out[1]['uncertainty']['seed_spread'], 0)
        self.assertFalse(out[1]['calibrated'])
        self.assertTrue(out[1]['synthetic'])
        self.assertIsNotNone(out[1]['unresolved'])
        head, frames, labels = deepcopy(fixture.build(dict(dev=2)))
        head['engine'] = 'newer'
        other = contract.load(fixture.write(self.tmp/'engine', head, frames, labels), ('dev',))
        with self.assertRaisesRegex(ValueError, 'engine'):
            predict(other)
        with self.assertRaisesRegex(ValueError, 'one variant'):
            Predictor([artifacts[0], artifacts[0]])


class Flow(Case):
    def test_stages_with_unmoved_weights(self):
        """Fit bookkeeping, calibration, comparison and the one-time final, with no weight update."""
        out = self.tmp/'flow'
        run = study.Study(self.package, study.fixture_plan(epochs=1, seeds=[0, 1], draws=100), out)
        with patch.object(torch.optim, 'AdamW', Still):
            run.fit()
            run.fit()       # a restart reuses the published checkpoints
        run.calibrate()
        with patch.object(contract, 'load', side_effect=AssertionError('sealed split read')):
            chosen = run.compare()
        # Equal, unmoved linear models cannot beat each other.
        self.assertEqual(chosen['contrasts']['linear-history - linear-snapshot']['verdict'], 'undetermined')
        self.assertFalse(chosen['gate']['eligible'])
        self.assertIn('synthetic-data', chosen['gate']['reasons'])
        self.assertFalse((out/'holdout').exists())
        final = run.final()
        self.assertEqual(final['selected'], chosen['selected'])
        self.assertEqual({k for k in final['coverage']['splits']}, {'test'})
        self.assertEqual(run.final()['receipt'], final['receipt'])
        json.dumps(study.summary(final), allow_nan=False)
        # A package without the sealed split, or one that repeats known openings, spends nothing.
        spent = sorted(p.name for p in (out/'holdout').iterdir())
        for name, sizes, seed, message in (('none', dict(dev=1), 0, 'no sealed split'),
                                           ('repeat', dict(test=3), 9, 'repeats known openings')):
            other = fixture.write(self.tmp/name, *fixture.build(sizes, minutes=1, seed=seed))
            with self.assertRaisesRegex(ValueError, message):
                run.final(other)
        self.assertEqual(sorted(p.name for p in (out/'holdout').iterdir()), spent)
        other = study.Study(self.package, study.fixture_plan(epochs=1, seeds=[0], draws=100), out)
        with patch.object(torch.optim, 'AdamW', Still):
            other.fit()
        other.calibrate()
        other.compare()
        with self.assertRaisesRegex(ValueError, 'already spent'):
            other.final()
        rows = run.predictor()(self.examples.split('dev'))
        self.assertTrue(all(r['calibrated'] for r in rows))

        # The command line reaches the same immutable files.
        from tools import referee_value as cli
        plan, target = self.tmp/'plan.json', self.tmp/'predictions.json.gz'
        plan.write_text(json.dumps(run.plan))
        common = [str(self.package), '--plan', str(plan), '--out', str(out)]
        for stage, extra in (('inspect', []), ('calibrate', []), ('compare', []), ('final', []),
                             ('predict', ['--input', str(self.package), '--output', str(target)])):
            with redirect_stdout(io.StringIO()) as text:
                self.assertEqual(cli.main([stage, *common, *extra]), 0)
            json.loads(text.getvalue())
        self.assertEqual(digest(store.read(target)), digest(rows))

    def test_held_data_never_reaches_the_optimizer(self):
        run = study.Study(self.package, study.load_plan(), self.tmp/'held')
        with patch.object(learner, 'fit', side_effect=AssertionError('optimizer reached')):
            with self.assertRaisesRegex(ValueError, 'fit held: .*too-few-openings/train'):
                run.fit()
        self.assertFalse((self.tmp/'held').exists())


@unittest.skipUnless(HAS_TORCH and TRAINING, 'real optimizer acceptance runs on the training machine')
class Training(unittest.TestCase):
    def test_acceptance(self):
        from tools import referee_value as cli
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as text:
            code = cli.main(['acceptance', str(Path(tmp)/'run'), '--confirm-training'])
        self.assertEqual(code, 0, text.getvalue())


if __name__ == '__main__':
    unittest.main()
