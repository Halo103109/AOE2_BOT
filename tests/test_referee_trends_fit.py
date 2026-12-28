"""Short CPU exercise. Replace only the Linux reader by public, in-memory V4 measurements."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from importlib.util import find_spec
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
        self.assertIsNone(pause['probability_scores'])
        self.assertFalse((self.out/checkpoints.MODELS).exists())
        first = self.out/checkpoints.NAMES[1]
        before = first.read_bytes()
        self.assertEqual(invoke(*self.fit)[0], 3)
        first.write_bytes(b'damaged checkpoint')
        self.assertEqual(invoke(*self.fit, '--resume')[0], 3)
        self.assertEqual(first.read_bytes(), b'damaged checkpoint')
        first.write_bytes(before)
        code, wrong = invoke(*self.fit, '--resume', '--expect-tip', digest('another checkpoint'))
        self.assertEqual((code, wrong['status']), (3, 'BLOCKED'))
        self.assertIn('checkpoint digest', wrong['reason'])
        code, r = invoke(*self.fit, '--resume', '--expect-tip', pause['tip'])
        self.assertEqual(code, 0, r.get('reason'))
        self.assertEqual((r['status'], r['new_checkpoints']), ('EXPERIMENT_COMPLETE', 7))
        self.assertEqual(calls[1], ('train', 'snapshot', 4))
        self.assertEqual(Counter(a[0] for a in calls), {'train': 5, 'calibration': 4, 'dev': 5})
        self.assertEqual(torch.get_num_threads(), original_threads)
        self.assertFalse(r['formal_admission'] or r['training_eligible'] or r['production'])
        self.assertIsNone(r['selection'])
        self.assertEqual(first.read_bytes(), before)
        scores = r['probability_scores']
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
        self.assertEqual(invoke('verify', str(self.out), '--seal', '0'*64)[0], 3)
        calls.clear()
        code, repeated = invoke(*self.fit, '--resume')
        self.assertEqual((code, repeated['seal'], repeated['new_checkpoints']), (0, r['seal'], 0))
        self.assertFalse(calls)
        (self.out/checkpoints.MODELS).write_bytes(b'changed')
        self.assertEqual(invoke('verify', str(self.out), '--seal', r['seal'])[0], 3)
        self.assertEqual(invoke(*self.fit, '--resume')[0], 3)
        self.assertFalse(calls)
