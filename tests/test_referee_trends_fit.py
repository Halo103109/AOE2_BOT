"""Short CPU exercise. Replace only the Linux reader by public, in-memory V4 measurements."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from referee_trends import __main__ as cli, gaps, measured, paired, trial
from tests.test_referee_trends import cache_result, invoke, observations, seat
from training.loop.protocol import digest
from training.referee_data import package, schema
from training.referee_value import store

NUMERICAL = find_spec('numpy') and find_spec('torch')


class _Public:
    def __init__(self, value):
        self.value = value
        self.match = value['match']
        self.inputs = self

    def read(self):
        return self.value

    def check(self):
        pass


def sample():
    from training.referee_value import fixture
    frozen = SimpleNamespace(engine=schema.V4.build, rules=schema.V4.rule['fingerprint'],
                             entries={k: dict(controller=dict(kind='base'), strategy=k)
                                      for k in ('rule', 'pressure')})
    report = dict(evidence_checked=True, reservation_checked=True, version=schema.V4.package,
                  build=frozen.engine, feature_schema=schema.FEATURE_SCHEMA, cache_found=True,
                  prefixes={s: digest(s) for s in trial.ROLES}, splits={}, cache_requested=True,
                  diagnostic_code=digest('fixture'), gaps=gaps(dict.fromkeys(trial.ROLES, 8)))
    coverage = {s: measured.Coverage() for s in trial.ROLES}
    labels = {s: Counter(decided=0, draw=0, unresolved=0, invalid=0) for s in trial.ROLES}
    tickets = []
    for split, i, family in fixture.openings(dict.fromkeys(trial.ROLES, 8)):
        for mirror in range(4):
            job, summary, evidence = observations([0, 300, 540, 600])
            job.update(family=family)
            job['case']['game']['cap'] = 60
            for row in evidence['decisions']:
                pop = 12+i+row['seat']*3+row['counter']*(1+mirror)
                row.update(seat(row['tick'], row['seat'], pop, row['counter']))
            winner = None if (i+mirror) % 7 == 0 else 1+(i+mirror) % 2
            summary.update(status='win' if winner else 'draw', winners=[winner] if winner else [])
            labels[split]['decided' if winner else 'draw'] += 1
            game = paired.parent(job, summary, evidence, hz=2, period=15)
            key = digest([family, mirror])
            record = dict(match=key, snapshot=digest([key, 'snapshot']), hash=digest([key, 'session']),
                          family=family, split=split, seed=int(family.split('-')[1]))
            result = cache_result(game, record, frozen)
            result['match'].update(world=digest([key, 'world']), opening=digest([family, mirror]))
            for r in result['labels']:
                r['evidence'].update(world=result['match']['world'], status=summary['status'], winners=summary['winners'])
                r.update(outcome=('win' if r['perspective'] == winner else 'loss') if winner else 'draw')
            if mirror == 1:
                for f in result['frames']:
                    f['players'].reverse()
                result['frames'][0]['context']['players'].reverse()
            coverage[split].add(game, record, result, frozen)
            tickets.append(_Public(result))
    package.check_matches([t.match for t in tickets], fixture.SALT)
    for s, c in coverage.items():
        report['splits'][s] = dict(families=8, parents=32, natural_families=8, outcomes=labels[s],
                                   global_measurements=dict(c.report(), files_digest=digest(c.matches)),
                                   unresolved_share=0.)
    return report, tickets


class StepEvidence(unittest.TestCase):
    def test_gradient_must_be_new_since_previous_checkpoint(self):
        from referee_trends.checkpoints import _progress

        def state(n, moment):
            return dict(initial=digest('init'), epoch=n, updates=n, model=dict(tensors=dict(w=[n])),
                        optimizer=[dict(exp_avg_sq=[[moment]])])

        first = state(4, .02)
        carry = .02*.999**4
        with self.assertRaisesRegex(ValueError, 'nonzero gradient'):
            _progress('snapshot', state(8, carry), first)
        with self.assertRaisesRegex(ValueError, 'invalid AdamW'):
            _progress('snapshot', state(8, -.01), first)
        after = state(8, carry+.25*(1-.999**4))
        self.assertAlmostEqual(_progress('snapshot', after, first)['weighted_rms_grad_norm'], .5)


@unittest.skipUnless(NUMERICAL, 'existing CPU torch and numpy required')
class PublicExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paper, cls.tickets = sample()

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root/'run'
        self.report = deepcopy(self.paper)

        def reader(args, accepted, retained):
            self.assertEqual(accepted, self.report['prefixes'])
            retained.extend(self.tickets)
            return self.report
        self.enterContext(patch.object(cli, '_review', reader))
        self.args = [str(self.root/'input'), '--cache', str(self.root/'measured')]
        for split, token in self.report['prefixes'].items():
            self.args.extend(['--'+split, token])
        code, ready = invoke('prepare', *self.args)
        self.assertEqual((code, ready['status']), (0, 'EVIDENCE_READY'))
        self.fit = ['fit', *self.args, '--out', str(self.out), '--evidence', ready['evidence']]

    def test_incomplete_and_changed_evidence_blocks_before_optimization(self):
        from training.referee_value import learner
        with patch.object(learner, 'fit', side_effect=AssertionError('unexpected optimization')):
            for split in trial.ROLES:
                for field, value in [('natural_families', 7), ('parents', 31), ('unresolved_share', .125)]:
                    with patch.dict(self.report['splits'][split], {field: value}):
                        code, r = invoke(*self.fit)
                        self.assertEqual(code, 3)
                        self.assertIn(split, r['holds'][0])
                facts = self.report['splits'][split]['global_measurements']
                with patch.dict(facts, missing_positions=[2]):
                    code, r = invoke(*self.fit)
                    self.assertEqual((code, r['holds']), (3, ['missing-global-measurements/'+split]))
                with patch.dict(facts['windows_s'][300], anchor_not_saved=1):
                    code, r = invoke(*self.fit)
                    self.assertIn('unsaved-global-anchor/'+split+'/300', r['holds'])
                with patch.dict(facts, files_digest=digest('new file')):
                    code, r = invoke(*self.fit)
                    self.assertEqual((code, r['holds']), (3, ['missing-or-different-reviewed-evidence']))
            self.assertFalse(self.out.exists())
            code, r = invoke(*self.fit[:-2])
            self.assertEqual((code, r['holds']), (3, ['missing-or-different-reviewed-evidence']))
            code, r = invoke(*self.fit, '--out', str(self.root/'measured'/'inside'))
            self.assertEqual(code, 3)
            self.assertIn('separate', r['reason'])

    def test_four_views_have_identical_static_columns_and_no_rate_leaks(self):
        from referee_trends.experiment import specification
        from training.referee_value import contract
        base = dict(names=schema.V4.names, excluded=[n.endswith('.x') for n in schema.V4.names])
        masks = {a: specification(base, a)['excluded'] for a in trial.ARMS}
        for i, name in enumerate(schema.V4.names):
            if contract.window(name) is None:
                self.assertEqual({v[i] for v in masks.values()}, {base['excluded'][i]})
            else:
                self.assertEqual(not masks['population'][i], name.endswith('.population.used'))
                self.assertFalse(masks['history'][i])
                if name.endswith(('.asset.price', '.unit.military.surviving_value')):
                    self.assertFalse(masks['economy_army'][i])
                if name.endswith(('.population.used', '.age.current', '.tech.completed', '.control.exclusive_cells')):
                    self.assertTrue(masks['economy_army'][i])

    def test_support_is_checked_before_first_update(self):
        fake = []
        for t in self.tickets:
            if t.match['split'] == 'dev' and len(fake) < 4:
                fake.append(self.enterContext(patch.dict(t.value['frames'][0]['context']['map'], width=9999)))
        code, r = invoke(*self.fit)
        self.assertEqual((code, r['status']), (3, 'BLOCKED'))
        self.assertIn('support-coverage/dev', r['holds'])
        self.assertFalse(self.out.exists())

    def test_cuda_unavailable_or_not_repeatable_never_falls_back(self):
        import torch
        from training.referee_value import learner

        with patch.object(learner, 'fit', side_effect=AssertionError('unexpected optimization')):
            for available, reason in [(False, 'CUDA requested but unavailable'), (True, 'CUBLAS_WORKSPACE_CONFIG')]:
                with patch.object(torch.cuda, 'is_available', return_value=available), \
                        patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=''):
                    code, r = invoke(*self.fit, '--device', 'cuda')
                self.assertEqual((code, r['status'], r['real_fit']), (3, 'BLOCKED', False))
                self.assertIn(reason, r['reason'])
                self.assertFalse(self.out.exists())

    def test_cuda_runtime_records_resources_and_restores_flags_on_error(self):
        import torch
        from referee_trends import experiment

        gpu = SimpleNamespace(name='fixture', major=8, minor=0, total_memory=1024)
        matmul = SimpleNamespace(allow_tf32=True)
        cudnn = SimpleNamespace(version=lambda: 9000, allow_tf32=True, benchmark=True)
        before = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
        with (patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8'),
              patch.object(torch.cuda, 'is_available', return_value=True),
              patch.object(torch.cuda, 'current_device', return_value=2),
              patch.object(torch.cuda, 'get_device_properties', return_value=gpu),
              patch.object(torch.backends.cuda, 'matmul', matmul),
              patch.object(torch.backends, 'cudnn', cudnn),
              self.assertRaisesRegex(RuntimeError, 'fixture interruption'),
              experiment._runtime('cuda') as runtime):
            self.assertEqual((runtime['gpu'], runtime['index'], runtime['memory_bytes']), ('fixture', 2, 1024))
            self.assertEqual(runtime['capability'], [8, 0])
            self.assertEqual(runtime['cublas'], ':4096:8')
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(matmul.allow_tf32 or cudnn.allow_tf32 or cudnn.benchmark)
            raise RuntimeError('fixture interruption')
        self.assertTrue(matmul.allow_tf32 and cudnn.allow_tf32 and cudnn.benchmark)
        self.assertEqual((torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()), before)

    def test_device_binds_run_only_and_unresolved_is_never_an_example(self):
        from referee_trends import checkpoints, experiment
        from training.referee_value import learner

        for split in trial.ROLES:
            ticket = next(t for t in self.tickets if t.match['split'] == split)
            stats = self.report['splits'][split]
            old = ticket.value['labels'][0]['outcome']
            stats['outcomes']['draw' if old == 'draw' else 'decided'] -= 1
            stats['outcomes']['unresolved'] += 1
            stats['unresolved_share'] = 1/32
            for label in ticket.value['labels']:
                self.enterContext(patch.dict(label, outcome='unresolved'))
        ready = trial.prepare(self.report, self.tickets)
        data, base, coverage, holds = experiment._supported(ready['source']['audit'], self.tickets,
                                                            json.loads(trial.PLAN.read_bytes()))
        self.assertFalse(holds)
        for split, part in data.items():
            self.assertEqual((coverage[split]['matches'], coverage[split]['included']['matches']), (32, 31))
            self.assertTrue((part.target >= 0).all())
            self.assertEqual(len(part), 124)
        specs = {a: experiment.specification(base, a) for a in trial.ARMS}
        with experiment._runtime('cpu') as runtime:
            cpu = experiment._protocol(ready, data, specs, coverage, runtime)
            cuda = experiment._protocol(ready, data, specs, coverage, dict(runtime, device='cuda'))
        for field in ('source', 'evidence', 'data', 'binding', 'support', 'rows', 'initial'):
            self.assertEqual(cpu[field], cuda[field])
        self.assertEqual(len(set(cpu['data'].values())), 3)
        for arm in trial.ARMS:
            self.assertEqual(cpu['fits'][arm]['spec'], cuda['fits'][arm]['spec'])
            self.assertEqual(cuda['fits'][arm]['settings'], dict(cpu['fits'][arm]['settings'], device='cuda'))
        journal = checkpoints.Journal(self.out, 0, cuda)
        with patch.object(learner, 'fit', side_effect=RuntimeError('stop before optimization')) as fit, \
                self.assertRaisesRegex(RuntimeError, 'stop before optimization'):
            experiment._train(journal, data['train'], specs, None)
        self.assertEqual(fit.call_args.args[2].device, 'cuda')
        for other in (cpu, dict(cuda, runtime=dict(cuda['runtime'], torch='different')),
                      dict(cuda, data=dict(cuda['data'], dev=digest('different')))):
            with self.assertRaisesRegex(ValueError, 'digest'):
                checkpoints.Journal(self.out, 1, other)
        with self.assertRaisesRegex(ValueError, 'protocol'):
            checkpoints.Journal(self.out, 1, dict(cuda, fits=cpu['fits']))

    def test_cuda_logits_must_match_same_weights_within_tolerance(self):
        import numpy as np
        from referee_trends import experiment
        from training.referee_value import inputs, model

        artifact = dict(spec={}, view='history')
        ref = np.array([[0., 1., -1.]])
        result = ref + [1.e-6, 2.e-5, -2.e-5]
        with patch.object(inputs, 'encode'), patch.object(model, 'restore'), \
                patch.object(model, 'logits', side_effect=[result, ref, ref+.01, ref]) as predict:
            chosen, error = experiment._logits(artifact, object(), 'cuda')
            self.assertIs(chosen, result)
            self.assertAlmostEqual(error, 2.e-5)
            self.assertEqual([c.kwargs['device'] for c in predict.call_args_list], ['cuda', 'cpu'])
            self.assertIs(predict.call_args_list[0].args[1], predict.call_args_list[1].args[1])
            with self.assertRaisesRegex(ValueError, 'outside tolerance'):
                experiment._logits(artifact, object(), 'cuda')

    def test_full_cli_pause_resume_seals_and_holdout_roles(self):
        import torch
        from referee_trends import checkpoints
        from training.referee_value import evaluate, learner
        calls = []
        original_fit, original_temp, original_score = learner.fit, evaluate.temperature, evaluate.score

        def fit(train, spec, settings, binding, **kwargs):
            self.assertEqual({r['split'] for r in train.meta}, {'train'})
            self.assertEqual(settings.device, 'cpu')
            calls.append(('train', settings.view, (kwargs.get('resume') or {}).get('epoch')))
            return original_fit(train, spec, settings, binding, **kwargs)

        def calibrate(logits, target, meta):
            self.assertEqual({r['split'] for r in meta}, {'calibration'})
            calls.append(('calibration',))
            return original_temp(logits, target, meta)

        def score(p, dev, *args, **kwargs):
            self.assertTrue((self.out/checkpoints.MODELS).is_file())
            self.assertEqual({r['split'] for r in dev.meta}, {'dev'})
            self.assertTrue(evaluate.on_schedule(dev).all())
            calls.append(('dev',))
            return original_score(p, dev, *args, **kwargs)

        self.enterContext(patch.object(learner, 'fit', fit))
        self.enterContext(patch.object(evaluate, 'temperature', calibrate))
        self.enterContext(patch.object(evaluate, 'score', score))
        original_threads = torch.get_num_threads()
        code, pause = invoke(*self.fit, '--limit-checkpoints', '1')
        self.assertEqual(code, 0, pause.get('reason'))
        self.assertEqual((pause['status'], pause['checkpoints']), ('PAUSED', 1))
        self.assertEqual(pause['budget'], trial.BUDGET)
        self.assertEqual(pause['runtime']['device'], 'cpu')
        self.assertEqual(pause['runtime']['torch'], str(torch.__version__))
        self.assertEqual(pause['runtime']['threads'], 1)
        self.assertTrue(pause['research_only'])
        self.assertIsNone(pause['probability_scores'])
        self.assertFalse((self.out/checkpoints.MODELS).exists())
        first = self.out/checkpoints.NAMES[1]
        before = first.read_bytes()
        state = store.read(first, pause['tip'])['state']
        self.assertEqual(pause['progress'][0]['before'], state['initial'])
        self.assertEqual(pause['progress'][0]['after'], digest(state['model']['tensors']))
        with self.assertRaisesRegex(ValueError, 'nonzero gradient'):
            checkpoints._progress('snapshot', dict(state, optimizer=[dict(exp_avg_sq=[[0.]])]), None)
        with self.assertRaisesRegex(ValueError, 'unchanged'):
            checkpoints._progress('snapshot', state, state)
        self.assertEqual(invoke(*self.fit)[0], 3)
        first.write_bytes(b'damaged checkpoint')
        self.assertEqual(invoke(*self.fit, '--resume')[0], 3)
        self.assertEqual(first.read_bytes(), b'damaged checkpoint')
        first.write_bytes(before)
        code, wrong = invoke(*self.fit, '--resume', '--expect-tip', digest('another checkpoint'))
        self.assertEqual((code, wrong['status']), (3, 'BLOCKED'))
        self.assertIn('checkpoint digest', wrong['reason'])
        code, r = invoke(*self.fit, '--device', 'cpu', '--resume', '--expect-tip', pause['tip'])
        self.assertEqual(code, 0, r.get('reason'))
        self.assertEqual((r['status'], r['new_checkpoints']), ('EXPERIMENT_COMPLETE', 7))
        self.assertEqual(calls[1], ('train', 'snapshot', 4))
        self.assertEqual(Counter(a[0] for a in calls), {'train': 5, 'calibration': 4, 'dev': 5})
        self.assertEqual(torch.get_num_threads(), original_threads)
        self.assertFalse(r['formal_admission'] or r['training_eligible'] or r['production'])
        self.assertIsNone(r['selection'])
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual((r['run'], r['data']), (pause['run'], pause['data']))
        self.assertEqual(len(r['progress']), 8)
        self.assertEqual(r['progress'][:1], pause['progress'])
        for step in r['progress']:
            self.assertGreater(step['weighted_rms_grad_norm'], 0.)
            self.assertTrue(step['nonzero_gradient'] and step['parameters_changed'])
            self.assertNotEqual(step['before'], step['after'])
        scores = r['probability_scores']
        self.assertIsNone(scores['cpu_logit_tolerance'])
        self.assertEqual(set(scores['metrics']), {'prior', *trial.ARMS})
        self.assertEqual(scores['bootstrap']['unit'], 'opening-family')
        for split in trial.ROLES:
            self.assertEqual(scores['support'][split]['scorable']['supported_families'], 8)
            self.assertEqual(scores['support'][split]['usable_history']['600'], 32)
        self.assertEqual(len(scores['paired']), 9)
        for key, item in scores['metrics'].items():
            self.assertEqual(item['brier']['families'], 8)
            self.assertEqual(item['matches'], 32)
            self.assertEqual(item['frames'], 128)
            self.assertIsNotNone(item['log_loss']['low'])
            self.assertEqual(set(item['reliability']), {'win', 'loss', 'draw'})
            if key != 'prior':
                self.assertLess(scores['details'][key]['max_swap_error'], 1.e-5)
        sealed = store.read(self.out/checkpoints.MODELS, r['models_sha256'])
        models = sealed['models']
        self.assertEqual(len({digest(a['trained']) for a in models.values()}), 1)
        self.assertEqual(len({digest(a['tensors']) for a in models.values()}), 4)
        self.assertTrue(all(a['binding']['proof'] is None for a in models.values()))
        self.assertTrue(all(a['calibration']['after'] <= a['calibration']['before'] for a in models.values()))
        code, check = invoke('verify', str(self.out), '--seal', r['seal'])
        self.assertEqual((code, check['status']), (0, 'VERIFIED'))
        self.assertIsNone(check['restored'])
        self.assertEqual(check['progress'], r['progress'])
        code, check = invoke('verify', str(self.out), '--seal', r['seal'], '--device', 'cpu')
        self.assertEqual(code, 0, check.get('reason'))
        self.assertEqual(check['data'], r['data'])
        restored = check['restored']
        self.assertEqual((restored['updates'], restored['runtime']['device']), (0, 'cpu'))
        self.assertTrue(restored['weights_checked'] and restored['optimizer_checked'])
        self.assertEqual(restored['arms'], list(trial.ARMS))
        with patch.object(torch.cuda, 'is_available', return_value=False):
            code, refused = invoke('verify', str(self.out), '--seal', r['seal'], '--device', 'cuda')
            self.assertEqual(code, 3)
            self.assertIn('CUDA requested but unavailable', refused['reason'])
        self.assertEqual(invoke('verify', str(self.out), '--seal', '0'*64)[0], 3)
        calls.clear()
        code, repeated = invoke(*self.fit, '--resume')
        self.assertEqual((code, repeated['seal'], repeated['new_checkpoints']), (0, r['seal'], 0))
        self.assertFalse(calls)
        (self.out/checkpoints.MODELS).write_bytes(b'changed')
        self.assertEqual(invoke('verify', str(self.out), '--seal', r['seal'])[0], 3)
        self.assertEqual(invoke(*self.fit, '--resume')[0], 3)
        self.assertFalse(calls)
