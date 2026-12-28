"""Only public hand-written software fixtures. No fitting, engine or real archives."""
from copy import deepcopy
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from qprefix import __main__ as cli, evidence, plan, research, scoring
from tests.qprefix_cases import Archives, game, invoke, sparse
from tests import test_continuity as toy
from tests.test_rolling import Double as RollingDouble
from training import loop
from training.loop import branches, comparison, data, integrity, predict
from training.loop.protocol import digest, sealed
from training.referee_data import schema


class Forecast:
    """Both highest predictions tie. Exactly one has been tried."""
    def __init__(self, spec):
        self.spec = spec

    def infer(self, x, mask, *, state):
        assert state['choices'] == [0, 1, 2, 3]
        return dict(q=[.2, .6, .9, .9]+[None]*(len(mask)-4))


class Double(RollingDouble):
    @staticmethod
    def Fit(**kwargs):
        return SimpleNamespace(clip=.2, entropy=.01, critic=.5, norm=1., max_kl=.03, **kwargs)

    def __init__(self):
        self.calls = []
        self.updates = []

    @staticmethod
    def support_q(counts, split, settings):
        assert not comparison.holds(counts, split, min_families=settings.min_families,
                                    max_censored=settings.max_censored)

    @staticmethod
    def protocol(ds, cfg, initial):
        return dict(schema='ab.loop.fit.v2', data=digest(ds), phase='q', settings=vars(cfg),
                    torch='fixture-only', initial=initial)

    @staticmethod
    def _fresh_start(*args):
        return dict(RollingDouble._fresh_start(), schema='ab.loop.structured.v2', vocab={'intervention': ['train']})

    def prepare(self, ds, cfg, *, games):
        assert {g['job']['split'] for g in games} == {'train'}
        assert all('dev-only' not in str(r['state']['tables']['options']) for r in ds['rows'])
        counts = data.validate(ds, for_fit=True)
        self.support_q(counts, ds['split'], cfg)
        integrity.admit(ds, games)
        return counts

    def fit(self, ds, cfg, *, games, resume, checkpoint):
        self.calls.append((ds['split'], cfg.device, cfg.seed, cfg.epochs, cfg.batch, cfg.width, cfg.lr))
        counts = self.prepare(ds, cfg, games=games)
        model = dict(self._fresh_start(), phases=['q'], reference=ds['reference'], width=cfg.width)
        curve = resume['curve'][:] if resume else []
        if resume:
            self._restore_optimizer(None, [], resume['optimizer'], resume['updates'])
        steps = (len(ds['rows'])+cfg.batch-1)//cfg.batch
        for i in range(len(curve)+1, cfg.epochs+1):
            self.updates.extend(range((i-1)*steps+1, i*steps+1))
            curve.append(dict(epoch=i, updates=i*steps, loss=1/i, grad_norm_max=.2, decision_kl=None))
            state = dict(plan=self.protocol(ds, cfg, None), model=dict(model, step=i), curve=curve[:], epoch=i,
                         updates=i*steps, finished=i == cfg.epochs, kl_stop=False, counts=counts, optimizer=[i*steps])
            checkpoint(state)
        return state


class Commands(Archives):
    def test_cuda_audit_resume_and_reuse_without_cross_device_restart(self):
        # Protocol only. Device residency and numerical parity need a real accelerator.
        self.populate('train', 12, cases=sparse)
        self.populate('dev', 6, cases=sparse)
        args = self.freeze(12, 6)
        gpu = [*args, '--device', 'cuda']
        code, audit = invoke('audit', *gpu)
        self.assertEqual((code, audit['status']), (0, 'RESEARCH_READY'))
        cpu = invoke('audit', *args)[1]
        expected = deepcopy(cpu)
        expected['budget']['learner']['device'] = 'cuda'
        self.assertEqual(audit, expected)
        gpu.extend(['--audit', digest(audit)])
        fake = Double()
        rich = SimpleNamespace(StructuredScorer=Mock(return_value=Forecast({})))
        with patch.object(loop, 'learner', fake, create=True), patch.dict(sys.modules, {'training.loop.rich': rich}):
            code, error = invoke('fit', *args, '--audit', digest(audit))
            self.assertEqual(code, 3)
            self.assertIn('audit digest', error['reason'])
            with patch.object(fake, 'prepare', side_effect=ValueError('CUDA requested but unavailable')):
                code, error = invoke('fit', *gpu)
                self.assertEqual((code, error['status']), (3, 'BLOCKED'))
                self.assertIn('CUDA requested but unavailable', error['reason'])
                self.assertFalse((self.dest/'qprefix').exists())
            code, paused = invoke('fit', *gpu, '--max-epochs', '1')
            self.assertEqual((code, paused['updates']), (75, 1))
            self.assertEqual(paused['fit']['plan']['settings']['device'], 'cuda')
            pin = paused['checkpoint']
            for completed in (False, True):
                code, error = invoke('fit', *args, '--audit', digest(cpu))
                self.assertEqual(code, 3)
                self.assertIn('Q fit identity', error['reason'])
                code, report = invoke('fit', *gpu, '--checkpoint', pin)
                self.assertEqual((code, report['reused'], report['new_updates']),
                                 (0, completed, 0 if completed else 7))
                self.assertEqual(report['fit']['checkpoints'][0], pin)
                self.assertFalse(report['formal_admission'] or report['deployment'])
                self.assertEqual(report['fit']['plan']['torch'], 'fixture-only')
                self.assertEqual(rich.StructuredScorer.call_args.kwargs, dict(device='cuda'))
                self.assertEqual(fake.updates, list(range(1, 9)))
            self.assertEqual(fake.calls, [('train', 'cuda', 2311, 8, 256, 64, .0004)]*2)
        code, checked = invoke('verify', *gpu, '--report', digest(report), stdin=sealed(report))
        self.assertEqual((code, checked['status'], checked['new_updates']), (0, 'SCORES_VERIFIED', 0))
        report['fit']['plan']['settings']['device'] = 'cpu'
        code, error = invoke('verify', *gpu, '--report', digest(report), stdin=sealed(report))
        self.assertEqual(code, 3)
        self.assertIn('binding', error['reason'])

    def test_prefix_to_score_and_independent_recalculation(self):
        self.populate('train', 12)
        self.populate('dev', 8, proof=lambda pos: pos < 24)
        partial = self.freeze(train=8)
        code, audit = invoke('audit', *partial)
        self.assertEqual((code, audit['status']), (3, 'BLOCKED'))
        train, dev = (audit['partitions'][split] for split in plan.SPLITS)
        self.assertEqual([train['support'][k] for k in ('comparable', 'contrasts', 'contrast_families', 'proved')],
                         [46, 14, 4, 32])
        self.assertEqual(train['coverage']['total']['attempted'], 178)
        self.assertEqual(train['missing_proof_positions'], list(range(33, 49)))
        self.assertEqual((audit['missing_train_contrast_families'], audit['minimum_new_train_parents']), (4, 16))
        self.assertEqual(audit['reasons'], ['few-contrast-openings/train', 'unproved-forks/train'])
        windows = audit['train_window']
        self.assertEqual([x['seed'] for x in windows], [2366009, 2366010, 2366011, 2366013])
        self.assertEqual([p for x in windows for p in x['missing_parent_positions']], list(range(33, 49)))
        self.assertTrue(all(x['support'] is x['contrast_observed'] is None and not x['proved'] for x in windows))
        self.assertEqual([dev['support'][k] for k in ('comparable', 'contrasts', 'contrast_families', 'proved')],
                         [40, 8, 4, 24])
        self.assertEqual((dev['undecided_denominator'], dev['undecided_rate']), (42, 2/42))
        self.assertEqual(dev['coverage']['total']['labels'], 120)
        with patch.object(research, 'train', side_effect=AssertionError('must not fit')):
            self.assertEqual(invoke('fit', *partial, '--audit', digest(audit)), (3, audit))

        args = self.freeze()
        code, audit = invoke('audit', *args)
        self.assertEqual((code, audit['status'], audit['reasons']), (0, 'RESEARCH_READY', []))
        self.assertFalse(audit['formal_admission'] or audit['deployment'])
        self.assertEqual(audit['partitions']['train']['support']['contrast_families'], 8)
        for window in audit['train_window']:
            self.assertEqual(window['proved'], 4)
            self.assertEqual(window['support']['contrasts'], 1)
            self.assertTrue(window['contrast_observed'])
            self.assertEqual(window['missing_proof_positions'], [])
        self.assertEqual(audit['partitions']['dev'], dev)
        self.assertIn('small-dev-contrast-sample', audit['warnings'])
        fake = Double()
        with patch.object(loop, 'learner', fake, create=True), patch.object(predict, 'Frozen', Forecast):
            code, error = invoke('fit', *args, '--audit', 'f'*64)
            self.assertEqual(code, 3)
            self.assertIn('audit digest', error['reason'])
            args.extend(['--audit', digest(audit)])
            with patch.object(scoring.predict, 'Frozen', side_effect=AssertionError('premature score')):
                code, paused = invoke('fit', *args, '--max-epochs', '2')
            self.assertEqual((code, paused['status'], paused['updates']), (75, 'INCOMPLETE', 2))
            self.assertNotIn('dev', paused)
            code, result = invoke('fit', *args, '--checkpoint', paused['checkpoint'])
            self.assertEqual(code, 0, result.get('reason'))
            self.assertEqual((result['new_updates'], result['resumed']), (6, True))
            self.assertEqual(result['fit']['checkpoints'][:2], paused['fit']['checkpoints'])
            with patch.object(fake, 'fit', side_effect=AssertionError('already complete')):
                code, cached = invoke('fit', *args)
            self.assertEqual((code, cached['reused'], cached['new_updates']), (0, True, 0))
            for key in ('fit', 'dev', 'scores', 'checkpoint'):
                self.assertEqual(cached[key], result[key])
        self.assertEqual(fake.updates, list(range(1, 9)))
        self.assertEqual(fake.calls, [('train', 'cpu', 2311, 8, 256, 64, .0004)]*2)
        self.assertEqual((code, result['status']), (0, 'RESEARCH_ONLY'))
        self.assertFalse(result['formal_admission'] or result['deployment'])
        self.assertNotIn('tensors', str(result))
        report = result['dev']
        self.assertEqual(report['informative_families'], 4)
        self.assertEqual(report['pair_accuracy']['families'], 4)
        self.assertEqual(report['pair_accuracy']['n'], 8)
        self.assertEqual(report['sampled_regret']['n'], 40)
        self.assertEqual(report['menu_gain']['rule']['pessimistic']['n'], 48)
        self.assertNotIn('policy', report['menu_gain'])
        self.assertEqual(report['top_label_coverage'], dict(all=0, some=40, none=0, unscored=8))
        self.assertEqual(report['top_actions'], dict(labelled=40, untried=40, refused=0))
        self.assertEqual(len(report['pair_accuracy_sensitivity']['leave_one_family_out']), 4)
        code, checked = invoke('verify', *args, '--report', digest(result), stdin=sealed(result))
        self.assertEqual((code, checked['status']), (0, 'SCORES_VERIFIED'))
        self.assertEqual((checked['dev'], checked['new_updates']), (digest(report), 0))
        result['dev']['informative_families'] += 1
        code, error = invoke('verify', *args, '--report', digest(result), stdin=sealed(result))
        self.assertEqual(code, 3)
        self.assertIn('report differs', error['reason'])
        self.assertFalse((self.dest/'models').exists())

    def test_late_proofs_do_not_cover_holes_even_with_eight_contrasts(self):
        self.populate('train', 13, proof=lambda i: i != 47)
        self.populate('dev', 8, proof=lambda i: i != 23)
        code, audit = invoke('audit', *self.freeze(train=13))
        self.assertEqual(code, 3)
        self.assertEqual(audit['reasons'], ['unproved-forks/dev', 'unproved-forks/train'])
        self.assertEqual(audit['partitions']['train']['missing_proof_positions'], [48])
        self.assertEqual(audit['partitions']['dev']['missing_proof_positions'], [24])
        self.assertEqual(audit['minimum_new_train_parents'], 0)
        window = audit['train_window'][-1]
        self.assertEqual((window['seed'], window['accepted_parents'], window['proved']), (2366013, 4, 3))
        self.assertEqual(window['missing_proof_positions'], [48])
        self.assertEqual(window['missing_parent_positions'], [])

    def test_empty_and_censored_and_refused(self):
        self.populate('train', 1, cases=lambda *_: None)
        self.populate('dev', 1, cases=lambda _, k: 'unresolved' if k < 2 else 'same-payment')
        code, result = invoke('audit', *self.freeze(1, 1))
        self.assertEqual(code, 3)
        train, dev = (result['partitions'][k] for k in plan.SPLITS)
        self.assertIsNone(train['dataset'])
        self.assertIsNone(train['undecided_rate'])
        self.assertEqual(train['untriggered_parents'], 4)
        self.assertEqual((dev['support']['samples'], dev['support']['refused']), (0, 6))
        self.assertEqual((dev['undecided_rate'], dev['undecided_denominator']), (1., 2))
        self.assertIn('unresolved-over-limit/dev', result['reasons'])
        self.assertIn('no-intervention-opportunities/train', result['reasons'])

    def test_fully_proved_but_one_new_family_without_contrasts(self):
        from tests.qprefix_cases import pattern

        def seven(split, slot):
            return 'equal' if slot == 88 else pattern(split, slot)

        self.populate('train', 12, cases=seven)
        self.populate('dev', 6)
        args = self.freeze(12, 6)
        code, result = invoke('audit', *args)
        self.assertEqual(code, 3)
        self.assertEqual(result['reasons'], ['few-contrast-openings/train'])
        self.assertEqual(result['minimum_new_train_parents'], 4)
        self.assertEqual(result['partitions']['train']['support']['proved'], 48)
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual([w['contrast_observed'] for w in result['train_window']], [True, True, True, False])
        self.assertEqual(result['train_window'][-1]['support']['comparable'], 1)
        with patch.object(research, 'train', side_effect=AssertionError('held CUDA fit')):
            code, held = invoke('fit', *args, '--device', 'cuda', '--audit', digest(result))
        self.assertEqual((code, held['reasons'], held['partitions']), (3, result['reasons'], result['partitions']))

    def test_shared_terminal_across_splits_is_blocked_even_if_each_archive_checks_out(self):
        def shared(summary, evidence, stored, i):
            if i == 0:
                group = stored['q'][0]
                group[0]['final'] = digest('one recording')
                summary['probes'][0]['attempts'] = digest([branches.attempt_record(r) for r in group])

        for split in plan.SPLITS:
            self.populate(split, 1, alter=shared)
        code, error = invoke('audit', *self.freeze(1, 1))
        self.assertEqual(code, 3)
        self.assertIn('different-opening-for-one-recording', error['reason'])

    def test_extra_partitions_rejected_before_opening_any_game(self):
        from rolling import snapshot
        from tests.test_rolling import tiny

        body = dict(selected=dict(train=[], dev=[], calibration=[]))
        with tiny(self.dest).open(source=self.new) as store:
            store.save(store.folder('snapshots')/(digest(body)+'.json.gz'), body)
        with patch.object(snapshot, 'verify', side_effect=AssertionError('must not open')):
            code, error = invoke('audit', '--store', str(self.dest), '--snapshot', digest(body))
            self.assertEqual(code, 3)
            self.assertIn('only train and dev', error['reason'])


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        from training.referee_data import collection
        s = plan.frozen()
        s['common']['profile'] = toy.PROFILE
        with patch.object(collection, 'PUBLIC_RULES', toy.PROFILE['rules']):
            self.frozen, _ = toy.control(s, schema.V4)
        self.job = self.frozen.jobs('dev')[0]
        self.summary, self.ev, self.stored = game(self.frozen, self.job, 0)
        self.group = self.stored['q'][0]

    def check_parent(self):
        from continuity.source import check_game
        self.summary.update(recording=digest(self.stored), evidence=digest(self.ev))
        check_game(self.frozen, self.job, self.summary, self.ev, self.stored, self.frozen.settings('dev'))

    def test_wrong_parent_or_intervention_or_menu_is_not_an_arm(self):
        self.check_parent()
        for field, bad in [('parent', digest('wrong')), ('seat', 2), ('start', digest('wrong')),
                           ('mask', [True]*predict.N), ('continuation', digest('wrong')),
                           ('decision', digest('wrong')), ('action', 39)]:
            with self.subTest(field=field), patch.dict(self.group[0], {field: bad}):
                with self.assertRaises(ValueError):
                    self.check_parent()
        with patch.dict(self.group[0], source='synthetic'):
            with self.assertRaisesRegex(ValueError, 'another parent'):
                self.check_parent()
        self.group.pop()
        with self.assertRaisesRegex(ValueError, 'contradicts its probe'):
            self.check_parent()

    def test_actual_debit_and_terminal_cause(self):
        r = self.group[0]
        evidence._execution(r)
        with patch.dict(r['execution'], ending='timeout'):
            with self.assertRaisesRegex(ValueError, 'cause'):
                evidence._execution(r)
        with patch.dict(r['execution'], schema=branches.LEGACY_EXECUTION):
            with self.assertRaisesRegex(ValueError, 'v3'):
                evidence._execution(r)
        with patch.dict(r['execution'], charged=0, turns=[[0, digest('order'), comparison.NOTHING, []]]):
            with self.assertRaisesRegex(ValueError, 'payment count'):
                evidence._execution(r)
        r['execution']['turns'][0][2] = 'x'*64
        with self.assertRaisesRegex(ValueError, 'turn digest'):
            evidence._execution(r)
        with self.assertRaisesRegex(ValueError, 'v3'):
            evidence._execution(dict(r, execution=None))

    def test_refund_first_divergence_and_unresolved_do_not_produce_contrasts(self):
        # The only win is also the only refused arm. The two losses still
        # provide a paid comparison, never a discriminatory opening.
        self.group[0]['execution']['turns'][0][-1] = ['refunded-payment']
        labels, (report,) = branches.paired_labels(self.group)
        self.assertEqual([r['target'] for r in labels], ['loss', 'loss'])
        self.assertFalse(comparison.separated(branches.intervention_audit(self.group, report)))
        self.group[1].update(target='unresolved', score=None)
        self.group[1]['execution']['ending'] = 'timeout'
        labels, (report,) = branches.paired_labels(self.group)
        self.assertFalse(labels)
        self.assertTrue(report['censored'])

    def test_unpriced_or_refused_choice_is_separate_from_an_untried_choice(self):
        self.group[2]['execution']['turns'][0][-1] = ['refunded-payment']
        ds = data.dataset('q', episodes=[self.group], reference=self.frozen.body['reference'],
                          engine=self.frozen.engine, salt=self.frozen.salt, split='dev')
        with patch.object(predict, 'Frozen', Forecast):
            report = scoring.compare(ds, scoring.predictions({}, ds), 100)
        self.assertEqual(report['top_actions'], dict(labelled=0, untried=1, refused=1))
        self.assertEqual(report['top_label_coverage'], dict(all=0, some=0, none=1, unscored=0))

    def test_unknown_winner_contributes_bounds_and_never_a_fake_label(self):
        ds = data.dataset('q', episodes=self.stored['q'], reference=self.frozen.body['reference'],
                          engine=self.frozen.engine, salt=self.frozen.salt, split='dev')
        with patch.object(predict, 'Frozen', Forecast):
            scores = scoring.predictions({}, ds)
        for entry, group in zip(scores, self.stored['q'], strict=True):
            known = {r['action'] for r in group}
            for pair in entry['menu']:
                pair[1] = .4 if pair[0] in known else .9
        report = scoring.compare(ds, scores, 100)
        self.assertEqual(report['top_label_coverage'], dict(all=0, some=0, none=2, unscored=0))
        self.assertEqual(report['top_actions'], dict(labelled=0, untried=2, refused=0))
        self.assertEqual(report['pair_accuracy']['delta'], .5)
        self.assertIsNone(report['pair_accuracy_sensitivity']['leave_one_family_out'])
        for arm, bounds in [('base', [0., 1.]), ('rule', [-1., 0.])]:
            self.assertEqual([report['menu_gain'][arm][k]['delta'] for k in ('pessimistic', 'optimistic')], bounds)
        self.assertEqual(len(ds['rows']), 6)
        for change in ('missing legal score', 'nonfinite', 'illegal', 'duplicate', 'other start', 'other split'):
            altered = deepcopy(scores)
            if change == 'missing legal score':
                altered[0]['menu'].pop()
            elif change == 'nonfinite':
                altered[0]['menu'][0][1] = float('nan')
            elif change == 'illegal':
                altered[0]['menu'].append([39, 1.])
            elif change == 'duplicate':
                altered[0]['menu'][2][0] = 1
            elif change == 'other start':
                altered.reverse()
            with self.subTest(change=change), self.assertRaises(ValueError):
                scoring.compare(dict(ds, split='train') if change == 'other split' else ds, altered, 100)


class PublicPlan(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'Linux command environment')
    def test_cuda_command_preserves_the_callers_visibility_mask(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='2'), patch.object(cli, '__name__', '__main__'):
            invoke('plan', '--device', 'cuda')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '2')
            invoke('plan')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_device_is_explicit_and_only_changes_the_fit_device(self):
        cpu = plan.proposal()
        self.assertEqual(invoke('plan', '--device', 'cpu'), (0, cpu))
        self.assertEqual(cpu['budget']['learner']['device'], 'cpu')
        cpu['budget']['learner']['device'] = 'cuda'
        self.assertEqual(invoke('plan', '--device', 'cuda'), (0, cpu))
        with self.assertRaisesRegex(ValueError, 'unsupported Q device'):
            plan.proposal(device='auto')
        with self.assertRaises(SystemExit):
            invoke('plan', '--device', 'auto')

    def test_no_fit_for_unapproved_snapshot_or_report_with_another_budget(self):
        with self.assertRaisesRegex(ValueError, 'held'):
            research.train(None, dict(status='BLOCKED'), None, None)
        budget = plan.proposal()['budget']
        audit = dict(status='RESEARCH_READY', reasons=[], budget=budget,
                     partitions={'train': dict(dataset=digest('train'))}, **plan.RESEARCH)
        protocol = dict(schema='ab.loop.fit.v2', phase='q', data=digest('train'),
                        settings=vars(Double.Fit(**budget['learner'])),
                        torch='fixture', initial=None)
        receipt = dict(plan=protocol, model=digest('model'), epochs=8, curve=[], updates=8)
        for key, value in [('device', 'cuda'), ('epochs', 1), ('seed', 99), ('min_families', 4),
                           ('norm', 2.), ('extra', 1)]:
            with self.subTest(field=key), patch.dict(protocol, settings=dict(protocol['settings'], **{key: value})):
                with self.assertRaisesRegex(ValueError, 'binding'):
                    research.result(audit, {}, receipt, [])
        with self.assertRaisesRegex(ValueError, 'budget'):
            research.result(audit, {'train': dict(rows=[{}])}, receipt, [])

    def test_frozen_positions_and_budget(self):
        code, body = invoke('plan')
        self.assertEqual(code, 0)
        self.assertEqual(body['train'], dict(positions=[33, 48], seeds=[2366009, 2366010, 2366011, 2366013],
                                             max_new_parents=16, review_after=48))
        self.assertTrue(set(body['train']['seeds']).isdisjoint(body['dev']['seeds']))
        self.assertEqual(body['budget']['proof_parents'], dict(train=48, dev=24))
        cfg = body['budget']['learner']
        self.assertEqual((cfg['min_families'], cfg['max_censored']), (8, .1))
        self.assertFalse(body['formal_admission'] or body['deployment'])
