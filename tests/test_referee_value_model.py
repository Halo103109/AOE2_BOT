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
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_referee_value import outlier, stranger
from training.loop.protocol import digest
from training.referee_data import registry
from training.referee_value import contract, evaluate, fixture, handoff, inputs, store, study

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
        cls.package = fixture.write(cls.tmp/'package', *fixture.build(dict(train=8, dev=3, calibration=3)))
        cls.examples = contract.load(cls.package, synthetic=True)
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
        return study.Study(self.package, study.fixture_plan(), self.tmp/'unused', synthetic=True).binding(self.train)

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
        self.assertEqual({r['draw_supported'] for r in out}, {True})
        # A binding without the fitted counts is an older model: unknown, not supported.
        for fitted, shown in ((dict(draw_families=0), False), (dict(draw_families=1), True), (None, None)):
            coverage = dict(self.binding()['coverage'], fitted=fitted)
            if fitted is None:
                del coverage['fitted']
            changed = [dict(a, binding=dict(a['binding'], coverage=coverage)) for a in artifacts]
            self.assertEqual({r['draw_supported'] for r in Predictor(changed)(x)}, {shown})
        head, frames, labels = deepcopy(fixture.build(dict(dev=2)))
        head['producer']['files']['fixture.py'] = digest('older exporter')
        other = contract.load(fixture.write(self.tmp/'older', head, frames, labels), ('dev',), synthetic=True)
        with self.assertRaisesRegex(ValueError, 'producer'):
            predict(other)
        # Public data has no frozen collection, and an older model never said.
        unsaid = [dict(a, binding={k: v for k, v in a['binding'].items() if k != 'proof'}) for a in artifacts]
        proven = [dict(a, binding=dict(a['binding'], proof=dict(study='a'))) for a in artifacts]
        for made, shown in ((artifacts, False), (unsaid, None), (proven, True)):
            self.assertEqual({r['proof_bound'] for r in Predictor(made)(x)}, {shown})
        with self.assertRaisesRegex(ValueError, 'one variant'):
            Predictor([artifacts[0], artifacts[0]])


class Flow(Case):
    """Fit bookkeeping, calibration, comparison and the one-time final, with no weight update."""
    def staged(self, package, out, registry=None, collection=None, **changes):
        run = study.Study(package, study.fixture_plan(**dict(dict(epochs=1, seeds=[0], draws=100), **changes)), out,
                          synthetic=True, registry=registry, collection=collection)
        with patch.object(torch.optim, 'AdamW', Still):
            run.fit()
            run.fit()       # a restart reuses the published checkpoints
        run.calibrate()
        return run

    def test_stages_with_unmoved_weights(self):
        out, book = self.tmp/'flow', registry.create(self.tmp/'registry')
        sealed = fixture.write(self.tmp/'sealed', *fixture.build(dict(test=3), seal=book.id))
        with handoff.Watch(sealed) as watch:
            run = self.staged(self.package, out, book, seeds=[0, 1])
            chosen = run.compare()
            with self.assertRaisesRegex(ValueError, 'no holdout authorization'):
                run.final(sealed)
            # A package without sealed games, one that repeats known openings, or one of another registry spends nothing.
            repeated = fixture.build(dict(test=3), minutes=1, seed=9, seal=book.id)
            repeated[0]['matches'][0]['opening'] = repeated[0]['matches'][1]['opening'] = \
                run.manifest.raw['matches'][0]['opening']
            for name, content, message in (
                    ('none', fixture.build(dict(dev=1), minutes=1), 'no sealed split'),
                    ('repeat', repeated, 'repeats known openings'),
                    ('foreign', fixture.build(dict(test=3), minutes=1, seal='0'*64), 'another study registry')):
                with self.assertRaisesRegex(ValueError, message):
                    run.authorize(fixture.write(self.tmp/name, *content))
            self.assertFalse((book.root/'claims').exists())
            run.authorize(sealed)
        self.assertEqual(watch.opened, [])
        # Equal, unmoved linear models cannot beat each other.
        self.assertEqual(chosen['contrasts']['linear-history - linear-snapshot']['verdict'], 'undetermined')
        self.assertEqual(chosen['gate']['eligible'], False)
        self.assertIn('synthetic-data', chosen['gate']['reasons'])
        self.assertFalse(any('support' in r for r in chosen['gate']['reasons']))
        self.assertEqual({s['share'] for s in chosen['support'].values()}, {1.})
        final = run.final(sealed)
        self.assertEqual((final['selected'], set(final['coverage']['splits'])), (chosen['selected'], {'test'}))
        json.dumps(study.summary(final), allow_nan=False)

        # The same selection may be read back from anywhere, without opening a sealed row again.
        shutil.copytree(out, self.tmp/'copied')
        (self.tmp/'copied'/run.id/'final.json.gz').unlink()
        with handoff.Watch(sealed) as watch:
            again = study.Study(self.package, run.plan, self.tmp/'copied', synthetic=True, registry=book.root)
            self.assertEqual(digest(again.final(sealed)), digest(final))
            # Another selection is refused in the same folder and in a new one.
            for folder in (out, self.tmp/'elsewhere'):
                other = self.staged(self.package, folder, book, seeds=[1])
                other.compare()
                with self.assertRaisesRegex(ValueError, 'already spent'):
                    other.authorize(sealed)
                with self.assertRaisesRegex(ValueError, 'no holdout authorization'):
                    other.final(sealed)
        self.assertEqual(watch.opened, [])
        for place in (None, out/'registry'):
            with self.assertRaisesRegex(ValueError, 'registry'):
                study.Study(self.package, run.plan, out, synthetic=True, registry=place).final(sealed)
        inside = registry.create(out/'registry')
        with self.assertRaisesRegex(ValueError, 'apart from the results'):
            study.Study(self.package, run.plan, out, synthetic=True, registry=inside).final(sealed)

        # The command line reaches the same immutable files.
        from tools import referee_value as cli
        rows = run.predictor()(self.examples.split('dev'))
        self.assertTrue(all(r['calibrated'] for r in rows))
        plan, target = self.tmp/'plan.json', self.tmp/'predictions.json.gz'
        plan.write_text(json.dumps(run.plan))
        common = [str(self.package), '--synthetic', '--plan', str(plan), '--out', str(out), '--registry', str(book.root)]
        for stage, extra in (('inspect', []), ('calibrate', []), ('compare', []),
                             ('authorize', ['--holdout', str(sealed)]), ('final', ['--holdout', str(sealed)]),
                             ('predict', ['--input', str(self.package), '--output', str(target)])):
            with redirect_stdout(io.StringIO()) as text:
                self.assertEqual(cli.main([stage, *common, *extra]), 0)
            json.loads(text.getvalue())
        self.assertEqual(digest(store.read(target)), digest(rows))

        # A model exchanged after the comparison is not what was selected.
        path = next((out/run.id).glob('fits/linear-snapshot-s0/calibrated.json.gz'))
        changed = dict(store.read(path), temperature=2.)
        path.unlink()
        store.write(path, changed)
        with self.assertRaisesRegex(ValueError, 'models changed after the selection'):
            run.final(sealed)

    def test_comparison_scores_exactly_what_the_predictor_answers(self):
        strange = fixture.write(self.tmp/'strange', *fixture.build(dict(train=8, dev=3, calibration=3),
                                                                  policies=dict(dev=('gamma', 'delta'))))
        run = self.staged(strange, self.tmp/'strange-out')
        report = run.compare()
        rows = run.predictor('shared-history')(run.data()['dev'])
        self.assertEqual({(r['status'], r['probabilities']) for r in rows}, {('unsupported', None)})
        self.assertEqual((report['selected'], report['models'], report['contrasts']), (None, {}, {}))
        self.assertEqual({s['refused'] for s in report['support'].values()}, {len(rows)})
        self.assertLessEqual({'no-supported-prediction/dev', 'support-coverage/dev'}, set(report['gate']['reasons']))
        json.dumps(study.summary(report), allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'nothing was selected'):
            run.authorize(self.tmp/'nowhere')
        # One opening of three is unknown: the others are scored, and the gate says so.
        head, frames, labels = fixture.build(dict(train=8, dev=3, calibration=3))
        lost = next(m['family'] for m in head['matches'] if m['split'] == 'dev')
        head['controller']['versions'].append(dict(version='gamma', type='fixed'))
        for f in frames:
            if f['family'] == lost:
                f['context']['players'][0]['controller']['version'] = 'gamma'
        run = self.staged(fixture.write(self.tmp/'partly', head, frames, labels), self.tmp/'partly-out')
        report = run.compare()
        support = report['support'][report['selected']]
        self.assertAlmostEqual(support['share'], 2/3)
        answered = [r for r in run.predictor()(run.data()['dev']) if r['probabilities']]
        self.assertEqual(support['ok']+support['out_of_range'], len(answered))
        self.assertEqual(report['models'][report['selected']][0]['log_loss']['families'], 2)
        self.assertIn('support-coverage/dev', report['gate']['reasons'])
        self.assertNotIn('no-supported-prediction/dev', report['gate']['reasons'])

    def test_calibration_needs_support_too(self):
        package = fixture.write(self.tmp/'uncalibrated', *fixture.build(
            dict(train=8, dev=3, calibration=3), policies=dict(calibration=('gamma', 'delta'))))
        with self.assertRaisesRegex(ValueError, 'calibration held: no-supported-prediction/calibration'):
            self.staged(package, self.tmp/'uncalibrated-out')

    def test_calibration_rests_on_enough_answered_openings(self):
        package = fixture.write(self.tmp/'thin', *stranger(dict(train=8, dev=3, calibration=3), 'calibration'))
        need = dict(train=2, dev=2, calibration=3, test=2)
        with self.assertRaisesRegex(ValueError, 'calibration held: too-few-supported-openings/calibration'):
            self.staged(package, self.tmp/'thin-out', min_families=need, min_support=.6)
        self.assertEqual(list((self.tmp/'thin-out').rglob('calibrated.json.gz')), [])
        run = self.staged(package, self.tmp/'thin-out', min_support=.6)
        for t in run.calibrate().values():
            self.assertEqual((t['families'], t['frames']), (2, 48))
        run = self.staged(self.package, self.tmp/'thin-out', min_families=need)
        self.assertEqual({t['families'] for t in run.calibrate().values()}, {3})

    def test_event_frames_are_reported_apart_and_decide_nothing(self):
        def built(outlier):
            head, frames, labels = fixture.build(dict(train=8, dev=3, calibration=3))
            for f in (f for f in frames if f['split'] == 'dev' and f['tick'] == 5*60*fixture.HZ):
                f['sample_reason'] = 'event_before:battle'
                f['players'][0]['values'][fixture.NAMES.index('stock.stone')] += outlier
            return head, frames, labels
        reports = []
        for i, outlier in enumerate((0, 30)):
            run = self.staged(fixture.write(self.tmp/f'events-{i}', *built(outlier)), self.tmp/f'events-out-{i}')
            reports.append(run.compare())
        a, b = reports
        natural = a['support']['linear-snapshot']['natural']['frames']
        self.assertEqual(a['models']['prior'][0]['frames']+a['events']['prior'][0]['frames'], natural)
        self.assertEqual(set(a['events']), {'prior', *(study.name(*v) for v in study.VARIANTS)})
        self.assertEqual(digest([a['models'], a['selected'], a['contrasts']]),
                         digest([b['models'], b['selected'], b['contrasts']]))

    def test_formal_selection_must_pass_its_gate_before_it_may_spend(self):
        # A finished collection stands behind the package from the start, and every artifact names its proof.
        proof = dict(study='s', collection='c', schedule='p')
        with patch.object(study.readiness, 'bind', return_value=dict(proof=proof, holds=[])):
            run = self.staged(self.package, self.tmp/'formal', collection=self.tmp/'collection')
        self.assertEqual(run.compare()['proof'], proof)
        self.assertEqual({a['binding']['proof']['schedule'] for a in run._calibrated()['linear-snapshot']}, {'p'})
        object.__setattr__(run.manifest, 'synthetic', False)
        with patch.object(run, '_declared', side_effect=AssertionError('sealed games named')), \
                self.assertRaisesRegex(ValueError, 'selection failed on dev'):
            run.authorize(self.tmp/'any')

    def test_held_data_never_reaches_the_optimizer(self):
        run = study.Study(self.package, study.load_plan(), self.tmp/'held', synthetic=True)
        with patch.object(learner, 'fit', side_effect=AssertionError('optimizer reached')):
            with self.assertRaisesRegex(ValueError, 'fit held: .*too-few-openings/train'):
                run.fit()
        self.assertFalse((self.tmp/'held').exists())


def fits(folder):
    """{case: every variant fitted on the same budget and binding}. The cases differ in outlying numbers only."""
    out, bound = {}, None
    for name, change in (('plain', lambda f, s: None), ('refused', outlier('refused')), ('fitted', outlier('fitted'))):
        package = fixture.write(folder/name, *stranger(dict(train=4, dev=3, calibration=3), 'train', change))
        run = study.Study(package, study.fixture_plan(min_support=.6), folder/'out', synthetic=True)
        train, spec, reasons = run.prepare()
        assert not reasons, reasons
        bound = bound or run.binding(train)
        out[name] = {study.name(*v): learner.fit(train, spec, run.settings(*v, 0), bound) for v in study.VARIANTS}
    return out


class RefusedNumbers(Case):
    def test_objective_and_state_ignore_them_without_updates(self):
        with TemporaryDirectory() as tmp, patch.object(torch.optim, 'AdamW', Still):
            out = fits(Path(tmp))
        for key, state in out['plain'].items():
            self.assertEqual(digest(state), digest(out['refused'][key]))
            self.assertNotEqual(state['plan']['spec'], out['fitted'][key]['plan']['spec'])


@unittest.skipUnless(HAS_TORCH and TRAINING, 'real optimizer acceptance runs on the training machine')
class Training(unittest.TestCase):
    def test_acceptance(self):
        from tools import referee_value as cli
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as text:
            code = cli.main(['acceptance', str(Path(tmp)/'run'), '--confirm-training'])
        self.assertEqual(code, 0, text.getvalue())

    def test_refused_numbers_leave_every_fitted_weight_alone(self):
        with TemporaryDirectory() as tmp:
            out = fits(Path(tmp))
        for key, state in out['plain'].items():
            self.assertNotEqual(digest(state['model']['tensors']), state['initial'])
            self.assertEqual(digest(state), digest(out['refused'][key]))
            self.assertNotEqual(digest(state['model']['tensors']), digest(out['fitted'][key]['model']['tensors']))


if __name__ == '__main__':
    unittest.main()
