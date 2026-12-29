"""Original two-round fixture. No simulator, GPU, optimizer steps or production inputs."""
from contextlib import ExitStack, redirect_stdout
import gzip
from io import StringIO
import json
from math import log
from pathlib import Path
from struct import pack, unpack
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from pi_ppo import __main__ as producer, parents, plan, update
from pi_ppo.cycle import Cycle
from pi_ppo_4628 import bridge
from pi_ppo_resume import __main__ as cli, cycle
from training.loop import archive, league, predict, shards, stages, strata
from training.loop.protocol import digest, encode, sealed, unseal
from test_loop_pool import synthetic_summaries
from test_loop_stages import load_learner


ULP = 2.**-24  # spacing between consecutive FP32 probabilities just above 0.5
STEP = 2.**-10
KL = 2.**-19
KEY = 'actor.compare.fixture'


class Rows(dict):
    index = dict(chunks=[])


def rewrite(path, **fields):
    """Even a locally self-consistent seal must not be sufficient."""
    path.write_bytes(gzip.compress(encode(sealed(dict(archive.read(path), **fields)))))


class NumericGate(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(device='cuda', max_kl=.02)
        self.state = dict(kl_stop=False, curve=[dict(decision_kl=KL, grad_norm_max=.5)])
        self.change = dict(device='cuda', threshold=plan.MIN_DELTA, positions=2, changed=1,
                           mean_abs=STEP/2, max_abs=STEP, origin_kl=0., decision_kl=KL)

    def test_fp32_reduction_order_with_fixed_inputs(self):
        # Equal real sums, two FP32 orders. Compute the probabilities and KL, don't perturb reports.
        def fp32(x):
            return unpack('f', pack('f', x))[0]

        def measure(reordered):
            def score(x, rows, cfg, *, origin):
                z = fp32(fp32(4.-4.)+x) if reordered else fp32(fp32(4.+x)-4.)
                mask = [True, True]
                p = fp32(predict.softmax([z, 0.], mask)[0])
                kl = -.5*(log(2*p)+log(2*(1.-p)))
                return [('menu', mask, [p, 1.-p])], kl
            with patch.object(update, '_score', score):
                return update.policy_change(0., dict(self.state, model=2.**-8+2.**-22), [], self.cfg)

        old, new = measure(False), measure(True)
        self.assertEqual((old['max_abs'], new['max_abs']), (STEP, STEP+ULP))
        self.assertEqual((old['changed'], new['changed']), (1, 1))
        self.assertNotEqual(digest(old), digest(new))
        self.assertEqual(set(cycle.compare(old, new, self.state, self.cfg)), {'decision_kl', 'mean_abs', 'max_abs'})

    def test_each_float_is_checked_both_ways_and_discrete_fields_are_exact(self):
        for key in cycle.FLOATS:
            near = dict(self.change, **{key: self.change[key]+ULP})
            self.assertEqual(cycle.compare(self.change, near, self.state, self.cfg), {key: ULP})
            for diff in (2.e-6, float('nan'), float('inf'), -1.):
                bad = dict(self.change, **{key: self.change[key]+diff})
                for a, b in [(self.change, bad), (bad, self.change)]:
                    with self.subTest(key=key, diff=diff), self.assertRaises(ValueError):
                        cycle.compare(a, b, self.state, self.cfg)
        for edit in (dict(device='cpu'), dict(threshold=1.01e-6), dict(changed=True), dict(positions=2.),
                     dict(positions=3), dict(changed=1.), dict(changed=3), dict(extra=0.), dict(max_abs=1.1)):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                cycle.compare(self.change, dict(self.change, **edit), self.state, self.cfg)
        for key in self.change:
            incomplete = self.change.copy()
            del incomplete[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                cycle.compare(incomplete, self.change, self.state, self.cfg)

    def test_crossing_threshold_cannot_be_rounded_away_even_with_another_change(self):
        # 16 and 17 FP32 spacings straddle 1e-6. Count after thresholding each position.
        for other in (0., STEP):
            def measure(d):
                def score(spec, rows, cfg, *, origin):
                    probs = [0., 0.] if origin else [d, other]
                    return [(i, [True, True], [.5+x, .5-x]) for i, x in enumerate(probs)], KL
                with patch.object(update, '_score', score):
                    return update.policy_change({}, dict(self.state, model={}), [], self.cfg)

            low, high = measure(16*ULP), measure(17*ULP)
            self.assertEqual(high['changed'], low['changed']+1)
            self.assertEqual(high['mean_abs']-low['mean_abs'], ULP/2)
            with self.assertRaisesRegex(ValueError, 'changed'):
                cycle.compare(low, high, self.state, self.cfg)

    def test_near_kl_requires_same_stop_and_both_reports_must_match_curve(self):
        self.state['curve'][0]['decision_kl'] = self.cfg.max_kl
        edge = dict(self.change, decision_kl=self.cfg.max_kl)
        stopped = dict(edge, decision_kl=self.cfg.max_kl+ULP)
        for a, b in ((edge, stopped), (stopped, edge)):
            with self.assertRaisesRegex(ValueError, 'KL mismatch'):
                cycle.compare(a, b, self.state, self.cfg)
        with self.assertRaisesRegex(ValueError, 'KL mismatch'):
            cycle.compare(self.change, self.change, self.state, self.cfg)

    def test_binding_reads_actual_cuda_properties(self):
        props = SimpleNamespace(name='fixture', major=8, minor=9, uuid='fixture-uuid')
        cuda = SimpleNamespace(current_device=lambda: 2, get_device_properties=lambda index: {2: props}[index])
        torch = SimpleNamespace(cuda=cuda, __version__='fixture', version=SimpleNamespace(cuda='fixture-build'))
        with patch.dict(sys.modules, torch=torch):
            self.assertEqual(cycle.target(), dict(device='cuda', index=2, name='fixture', capability=[8, 9],
                                                 uuid_sha256=digest(props.uuid), torch='fixture', cuda='fixture-build'))


class History(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        learner = load_learner(stack)
        self.cfg = bridge.protocol(plan, 'cuda', 8, 1)
        self.warm = dict(schema='fixture', reference=self.cfg['reference'], width=64, temperature=1.,
                         phases=['clone'], tensors={KEY: [0]}, features='fixture', layout={}, vocab={})
        self.cfg.update(torch=learner.torch.__version__, warm=digest(self.warm))
        self.old = dict(self.cfg, bridge=cycle.BRIDGE)
        self.pool = SimpleNamespace(engine=self.cfg['engine'], identity=digest('pool'))
        self.study = SimpleNamespace(engine=self.cfg['engine'], reference=self.cfg['reference'],
                                     book={}, rules={}, limits=league.Limits(draws=100), pool=lambda _: self.pool)
        self.epsilon = 0.
        self.fault = None
        self.device = dict(name='fixture-a', device='cuda', index=0)
        self.created, self.forwards = [], []
        self.rows = [dict(id=str(i), mask=mask, weight=1., advantage=i) for i, mask in enumerate(
            ([True, False, True], [True, True], [True]))]

        def samples(ex, c):
            return (Rows(task='ppo', reference=self.cfg['reference'], behavior=c.behavior, rows=self.rows),
                    dict(source='sim', samples=len(self.rows)))

        def collect(root, pool, jobs, options, budget, *, create):
            if create:
                self.created.append((jobs[0]['stage'], jobs[0]['seed']))
            if options['tasks']:
                return [], []
            rows = synthetic_summaries(pool, jobs)
            if root.parent.name == 'round-000002':
                for row in rows:
                    if row['job']['subject'] == 'candidate' and self.fault == 'stall':
                        row['subject']['no_production'] = True
                    if row['job']['subject'] == 'behavior' and self.fault == 'regression':
                        row['subject']['target'] = 'win'
            return rows, []

        native_fit = update.fit

        def checkpoint(ex, c, ds, stats, *, create):
            if not create:
                return native_fit(ex, c, ds, stats, create=False)
            self.created.append(('checkpoint', c.step))
            cfg = ex._settings('ppo', c.step)
            protocol = learner.protocol(ds, cfg, c.initial)
            if c.previous:
                protocol['prior_update'] = digest(c.previous)
            curve, prior = [], None
            for epoch in range(1, cfg.epochs+1):
                updates = (c.previous['updates'] if c.previous else 0)+epoch
                curve.append(dict(epoch=epoch, updates=updates, decision_kl=KL, loss=.125, grad_norm_max=.5))
                model = dict(c.initial, phases=['clone', 'ppo'], tensors={KEY: [c.step]})
                state = dict(epoch=epoch, model=model, plan=protocol, counts=stats, updates=updates, curve=curve,
                             optimizer=[dict(step=updates, exp_avg=[.25], exp_avg_sq=[.5])],
                             kl_stop=False, finished=epoch == cfg.epochs)
                key = archive.write(c.final.parent/f'epoch-{epoch:06}.json.gz', state)
                prior = archive.write(c.final.parent/f'saved-{epoch:06}.json.gz',
                                      dict(epoch=epoch, state=key, previous=prior, sample=c.sample))
            archive.write(c.final, state)
            return state, []

        def restore(spec):
            step = spec['tensors'][KEY][0]
            p = .5+step*(STEP+self.epsilon)
            if self.fault == 'successor' and step == 3:
                p += ULP
            logits, critic, model = MagicMock(), MagicMock(), MagicMock()
            logits.device.type = critic.device.type = 'cuda'
            if self.fault == 'cpu':
                logits.device.type = 'cpu'
            first = [p, 1.-p, 0.] if self.fault == 'illegal' else [p, 0., 1.-p]
            logits.softmax.return_value.tolist.return_value = [first, [.5, .5, 0.], [1., 0., 0.]]
            model.to.return_value.eval.return_value.outputs.return_value = dict(logits=logits, critic=critic)
            return model

        def check(observer, rows, device, size, *, origin):
            self.assertEqual((device, size), ('cuda', 8))
            logits = observer.outputs(rows, 'ppo')['logits']
            self.forwards.append((origin, logits.softmax(-1).tolist()[0][0]))
            return (0. if origin else KL)+self.epsilon

        for obj, name, func in [(stages, '_samples', samples), (parents, 'collect', collect),
                                (update, 'fit', checkpoint), (learner.Structured, 'restore', restore),
                                (learner, '_ppo_check', check), (cycle, 'target', lambda: dict(self.device))]:
            stack.enter_context(patch.object(obj, name, side_effect=func))
        stack.enter_context(patch.object(shards, 'build'))
        stack.enter_context(patch.object(strata, 'report', return_value={'hold': []}))
        for obj, name in [(predict, 'validate'), (learner, 'validate'), (learner, '_parts'),
                          (learner, '_restore_optimizer'), (learner, 'prepare')]:
            stack.enter_context(patch.object(obj, name))
        stack.enter_context(patch.object(learner.torch, 'optim', MagicMock(), create=True))
        stack.enter_context(patch.object(learner, 'fit', side_effect=AssertionError('no training')))
        self.seed(self.root)

    def seed(self, root):
        self.root = root
        self.native = Cycle(self.root, self.study, self.warm, self.old, None)
        producer._prepare(self.root, self.old, True)
        self.baseline = self.native.execute('run', 2)
        self.tip = self.baseline['rounds'][-1]['review']
        self.first = self.root/'round-000001'
        self.second = self.root/'round-000002'
        self.third = self.root/'round-000003'
        self.created.clear()
        self.forwards.clear()

    def resume(self, action='verify', count=2, receipt=None):
        reader = cycle.Resume(self.root, self.study, self.warm, self.cfg, None, history=2,
                              review=self.tip, receipt=receipt)
        return reader.execute(action, count)

    def test_original_exact_then_one_ulp_invalidates_fit_review_and_prior(self):
        with patch.object(archive, 'write', side_effect=AssertionError('read only')):
            self.assertEqual(self.native.execute('verify', 2), self.baseline)
            exact = self.resume()
            self.assertEqual(exact['rounds'], self.baseline['rounds'])
            self.assertFalse(unseal(exact['compatibility'])['rounds'][0]['recheck']['delta'])
            self.device['name'], self.epsilon = 'fixture-b', ULP
            with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
                self.native.execute('verify', 2)
            self.forwards.clear()
            checked = self.resume()
        self.assertEqual(self.forwards, [(True, .5), (False, .5+STEP+ULP),
                                         (True, .5+STEP+ULP), (False, .5+2*(STEP+ULP))])
        self.assertEqual(checked['rounds'], self.baseline['rounds'])
        proof = unseal(checked['compatibility'])
        self.assertEqual(proof['target'], self.device)
        self.assertEqual(proof['rounds'][1]['prior'], proof['rounds'][0]['review'])
        for r in proof['rounds']:
            self.assertEqual(r['recheck']['delta'], dict(origin_kl=ULP, decision_kl=ULP,
                                                         max_abs=ULP, mean_abs=ULP/2))
        fresh = proof['rounds'][0]['recheck']['actual']
        fit = dict(archive.read(self.first/'fit.json.gz'), policy_change=fresh)
        review = dict(archive.read(self.first/'dev/review.json.gz'), fit=digest(fit), policy_change=fresh)
        sample = dict(archive.read(self.second/'sample.json.gz'), prior=digest(review))
        for i, name, value in [(0, 'fit', fit), (0, 'review', review), (1, 'sample', sample)]:
            self.assertNotEqual(digest(value), proof['rounds'][i][name])
        self.assertFalse(self.created)

    def test_only_third_round_is_new_and_every_restart_rechecks_prefix(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*.gz')}
        self.epsilon = ULP
        key = self.resume()['compatibility']['sha256']
        extended = self.resume('run', 3, key)
        sample = archive.read(self.third/'sample.json.gz')
        final = archive.read(self.third/'fit/final.json.gz')
        self.assertEqual(sample['protocol'], digest(dict(self.cfg, compatibility=key)))
        self.assertEqual(sample['prior'], self.tip)
        self.assertEqual(final['plan']['prior_update'], digest(archive.read(self.second/'fit/final.json.gz')))
        self.assertEqual([r['updates'] for r in extended['rounds']], [3, 6, 9])
        self.assertEqual([stage for stage, _ in self.created], ['ppo', 'checkpoint', 'audit'])
        self.assertEqual(self.created[1], ('checkpoint', 3))
        self.created.clear()
        self.assertEqual(self.resume('run', 3, key), extended)
        self.assertEqual(self.resume('verify', 3, key), extended)
        self.fault = 'successor'
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            self.resume('verify', 3, key)
        self.fault = None
        self.assertFalse(self.created)
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        sidecar = self.root/'pi-ppo-resume.json.gz'
        self.assertEqual(archive.read(sidecar, key), unseal(extended['compatibility']))
        rewrite(sidecar, target=dict(self.device, index=1))
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.resume('run', 3, key)
        sidecar.unlink()
        with self.assertRaisesRegex(ValueError, 'missing compatibility'):
            self.resume('run', 3, key)

    def test_no_repair_on_missing_evidence_or_wrong_target(self):
        key = self.resume()['compatibility']['sha256']
        with self.assertRaisesRegex(ValueError, 'verify history'):
            self.resume('run', 3)
        self.device.update(index=1)
        with self.assertRaisesRegex(ValueError, 'incompatible target'):
            self.resume('run', 3, key)
        self.device.update(index=0)
        self.epsilon = ULP
        with self.assertRaisesRegex(ValueError, 'incompatible target'):
            self.resume('run', 3, key)
        self.epsilon = 0.
        for name in ('sample', 'fit', 'fit/saved-000002', 'fit/final', 'dev/review'):
            file = self.first/(name+'.json.gz')
            content = file.read_bytes()
            file.unlink()
            with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                self.resume('run', 3, key)
            self.assertFalse(file.exists())
            file.write_bytes(content)
        self.assertFalse(self.created or self.third.exists())

    def test_resealed_tampering_and_wrong_protocol(self):
        for path, edits in [(self.root/'pi-ppo.json.gz', dict(bridge=self.cfg['bridge'])),
                            (self.first/'fit/epoch-000001.json.gz', dict(optimizer=[])),
                            (self.first/'fit/final.json.gz', dict(model=self.warm)),
                            (self.first/'fit.json.gz', dict(hold=['no-policy-update'])),
                            (self.first/'dev/review.json.gz', dict(decision='stop')),
                            (self.second/'sample.json.gz', dict(prior=digest('new'), data=digest('swapped')))]:
            content = path.read_bytes()
            rewrite(path, **edits)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.resume()
            path.write_bytes(content)
        # Even replacing both copies of one tolerated value and repairing the fit pointer fails.
        fit, review = self.second/'fit.json.gz', self.second/'dev/review.json.gz'
        change = dict(archive.read(fit)['policy_change'], origin_kl=ULP)
        rewrite(fit, policy_change=change)
        rewrite(review, policy_change=change, fit=digest(archive.read(fit)))
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.resume()

    def test_no_device_fallback_illegal_mass_or_changed_audit(self):
        key = self.resume()['compatibility']['sha256']
        for fault, reason in [('cpu', 'wrong device'), ('illegal', 'illegal policy action'),
                              ('stall', 'digest'), ('regression', 'digest')]:
            self.fault = fault
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                self.resume('run', 3, key)
            self.assertFalse(self.third.exists() or self.created)

    def test_production_and_regression_holds_stop_before_third_round(self):
        home = self.root
        for fault, hold in [('stall', 'military-stall'), ('regression', 'possible-regression')]:
            self.fault = fault
            root = home/fault
            root.mkdir()
            self.epsilon = 0.
            self.seed(root)
            self.epsilon = ULP
            key = self.resume()['compatibility']['sha256']
            result = self.resume('run', 3, key)
            self.assertEqual(result['status'], 'held')
            self.assertIn(hold, result['rounds'][-1]['hold'])
            self.assertEqual(result['next_behavior'], result['rounds'][0]['candidate'])
            self.assertFalse(self.created or self.third.exists())

    def test_invalid_gradient_is_rejected_before_numerical_comparison(self):
        folder = self.first/'fit'
        file = folder/'epoch-000003.json.gz'
        curve = archive.read(file)['curve']
        curve[-1]['grad_norm_max'] = -1.
        rewrite(file, curve=curve)
        rewrite(folder/'saved-000003.json.gz', state=digest(archive.read(file)))
        with self.assertRaisesRegex(ValueError, 'invalid PPO curve'):
            self.resume()
        self.assertFalse(self.forwards)

    def test_verify_cli_uses_the_bound_reader_and_read_only_output(self):
        args = ['verify', '--engine', 'unused', '--profile', 'unused', '--result', 'unused',
                '--out', str(self.root), '--history', '2', '--rounds', '2', '--review', self.tip,
                '--batch', '8', '--workers', '1']
        def bind(study, result, config):
            return self.warm, dict(config, warm=digest(self.warm))

        with (patch.object(cli.probe, 'check', return_value=(self.study, None)),
              patch.object(producer, 'runtime', return_value=self.cfg['torch']), patch.object(cli, 'Budget'),
              patch.object(bridge, 'bind', side_effect=bind),
              patch.object(archive, 'write', side_effect=AssertionError('read only')),
              redirect_stdout(StringIO()) as log):
            self.assertEqual(cli.main(args), 0)
        report = unseal(json.loads(log.getvalue()))
        self.assertEqual(unseal(report['compatibility'])['review'], self.tip)
