"""Public invented Q menus, CPU inference and a handwritten checkpoint. No fit or games."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import json
import math
import sys
import unittest
from unittest.mock import patch

from qdiagnose import measure
from tests.loop_cases import ENGINE, REFERENCE, executed, q_audit
from training.loop import actions, data, predict, representation as rep, rewards, splits
from training.loop.protocol import digest, sealed, unseal

if sys.platform == 'linux':
    from tests.qprefix_cases import Archives, sparse
else:
    Archives = unittest.TestCase

CPU = unittest.skipUnless(find_spec('torch'), 'structured CPU scorer requires Torch')
SALT = 'qdiagnose-fixture'
FAMILIES = [f'family-{i}' for i in range(20) if splits.partition(f'family-{i}', SALT) == 'train']


def group(targets, *, family=0, parent=0, legal=(0, 1, 2, 3), seat=1):
    name = FAMILIES[family]
    a = q_audit(family=name, seed=family, split='train', match=digest([name, parent]), seat=seat, targets=targets)
    mask = [k in legal for k in range(max(len(actions.ACTIONS), max(legal)+1))]
    tables = {k: [] for k in rep.TABLES}
    for key in ('context', 'history', 'options'):
        desc = rep.TABLES[key]
        for k in legal if key == 'options' else [0]:
            tags = ['']*len(desc.tags)
            if key == 'options' and k < len(actions.ACTIONS):
                tags[:2] = actions.ACTIONS[k]
            tables[key].append(rep.row(key, [0]*len(desc.columns), tags))
    state = dict(schema=rep.SCHEMA_ID, tables=tables, choices=list(legal), map=[[0.]*(rep.GRID**2)]*len(rep.CHANNELS))
    shared = {k: a[k] for k in ('family', 'seed', 'split', 'seat', 'tick', 'start', 'continuation', 'source')}
    return [dict(t, **shared, parent=a['match'], decision=digest([t['match'], seat]), expert=1, suggested=0,
                 x=[0.]*(predict.STATE-1)+[1.], state=state, mask=mask, score=rewards.terminal(t['target']))
            for t in a['attempts']]


def dataset(groups):
    return data.dataset('q', episodes=groups, reference=REFERENCE, engine=ENGINE, salt=SALT, split='train')


def frozen(train, *, constant=False):
    from training.loop import rich
    net = rich.Structured(8, rich.vocabulary(train['rows']), seed=71).eval().requires_grad_(False)
    if constant:
        for p in net.parameters():
            p.zero_()
    return net


class Statistics(unittest.TestCase):
    @unittest.skipUnless(sys.platform == 'linux', 'rolling reads require Linux')
    def test_extra_partition_refused_before_any_recording_or_model(self):
        from pathlib import Path
        from unittest.mock import Mock
        from qdiagnose import reader
        from rolling import snapshot

        store = Mock(root=Path('synthetic-store'))
        for extra in ('calibration', 'test'):
            body = dict(selected={'train': [], 'dev': [], extra: []})
            key = digest(body)
            store.load = Mock(return_value=body)
            report = dict(snapshot=key, audit=digest('audit'),
                          fit=dict(model=digest('model'), plan=dict(settings=dict(device='cpu'))))
            with self.subTest(extra=extra), patch.object(snapshot, 'verify', side_effect=AssertionError('read')), \
                    self.assertRaisesRegex(ValueError, 'only train and dev'):
                reader.diagnose(store, sealed(report), snapshot=key, audit=report['audit'],
                                report=digest(report), model=report['fit']['model'])
            store.load.assert_called_once_with(store.root/'snapshots'/(key+'.json.gz'), key)

    def test_half_credit_only_on_unequal_outcomes(self):
        r = measure.ranking([.6, .6000005, .2], {0: 1., 1: .5, 2: .5})
        self.assertEqual([r[k] for k in ('correct', 'wrong', 'tied', 'equal_outcome')], [1, 0, 1, 1])
        self.assertEqual(r['accuracy'], .75)
        self.assertAlmostEqual(r['pairs'][0]['margin'], -5.e-7)
        self.assertIsNone(r['pairs'][-1]['credit'])
        self.assertIsNone(measure.ranking([0., 1.], {0: .5, 1: .5})['accuracy'])
        self.assertIsNone(measure.ranking([], {})['mean_margin'])

    def test_cross_parent_seat_split_or_changed_labels_fail_closed(self):
        groups = [group(('win', 'loss')), group(('loss', 'win'), parent=1, seat=2)]
        ds = dataset(groups)
        for field in ('seat', 'parent', 'start', 'state', 'score'):
            bad = deepcopy(groups)
            bad[0][1][field] = bad[1][1][field] if field != 'state' else {}
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure._align(ds, bad)
        with self.assertRaisesRegex(ValueError, 'training branches'):
            measure._align(ds, list(reversed(groups)))
        for other in (dict(ds, rows=[]), dict(ds, split='dev'), dict(ds, split='test'), dict(ds, task='value')):
            with self.assertRaisesRegex(ValueError, 'nonempty Q train'):
                measure._align(other, [])
        with self.assertRaisesRegex(ValueError, 'no training labels'):
            measure.aggregate([], [])

    def test_family_votes_are_not_raw_counts(self):
        def start(family, scores, values, weight):
            loss = dict.fromkeys(measure.TERMS, 1.)
            return dict(family=family, ranking=measure.ranking(scores, dict(enumerate(values))),
                        labels=[dict(weight=weight, loss=loss, tied_loss=loss)]*len(values), native_objective=weight)

        rows = [start('A', [.9, .6, .1], [1., .5, 0.], 7/12),
                start('A', [.2, .8], [0., 1.], 7/8),
                start('B', [.7, .3], [0., 1.], 7/4)]
        stats = measure.aggregate(rows, ['A', 'B'])
        self.assertEqual(stats['raw'], dict(correct=4, wrong=1, tied=0, equal_outcome=0))
        self.assertEqual(stats['family_weighted']['accuracy'], .5)
        self.assertEqual(stats['per_family']['A']['loss_mass'], .5)
        self.assertEqual(stats['per_family']['A']['accuracy_contribution'], .5)
        self.assertEqual(stats['fixed_without_family']['A']['accuracy'], 0.)
        self.assertEqual(stats['fixed_without_family']['B']['accuracy'], 1.)


@CPU
class Forward(unittest.TestCase):
    def test_all_three_terms_match_native_and_preserve_inputs(self):
        import torch
        groups = [group(('win', 'loss', 'draw')), group(('draw', 'draw'), parent=1),
                  group(('loss', 'win'), family=1, seat=2)]
        ds = dataset(groups)
        net = frozen(ds)
        before = digest([ds, groups]), {k: p.clone() for k, p in net.named_parameters()}
        rng = torch.random.get_rng_state()
        out = measure.fixed(ds, groups, net)
        self.assertEqual(before[0], digest([ds, groups]))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(before[1][k], p) and p.grad is None for k, p in net.named_parameters()))
        native = net.objective('q', ds['rows']).item()
        stats = out['diagnostics']
        self.assertAlmostEqual(stats['family_weighted']['loss']['total'], native, places=5)
        for key in measure.TERMS:
            total = sum(r['contribution'][key] for r in stats['per_family'].values())
            self.assertAlmostEqual(total, stats['family_weighted']['loss'][key])
        for s in out['starts']:
            for r in s['labels']:
                self.assertAlmostEqual(r['q'], r['wdl'][0]+.5*r['wdl'][1])
                self.assertAlmostEqual(r['loss']['absolute_mse'], (r['q']-r['score'])**2)
                self.assertAlmostEqual(r['loss']['relative_mse'], (r['relative_q']-r['relative_score'])**2)
                self.assertAlmostEqual(r['loss']['wdl_ce'], -math.log(r['wdl'][('win', 'draw', 'loss').index(
                    r['target'])]), places=6)
                self.assertAlmostEqual(r['tied_loss']['relative_mse'], r['relative_score']**2)
        self.assertEqual(stats['raw']['equal_outcome'], 1)
        self.assertEqual(stats['informative_starts'], 2)

    def test_same_payment_unresolved_unknown_tags_slots_and_complete_menu(self):
        full = group(('win', 'loss', 'draw'), legal=(0, 1, 2, 40))
        full[2]['execution'] = executed(full[2], paid='item-1')
        same = group(('win', 'loss'), family=1)
        for arm in same:
            arm['execution'] = executed(arm, paid='same')
        options = same[0]['state']['tables']['options']
        options[0][1][0], options[1][1][0] = 'unseen-a', 'unseen-b'
        options[3] = deepcopy(options[2])
        pending = group(('win', 'unresolved'), family=2)
        groups = [full, same, pending]
        ds = dataset(groups)
        out = measure.fixed(ds, groups, frozen(ds, constant=True))
        labelled, refused, undecided = out['starts']
        self.assertEqual(labelled['menu']['full_first'], [0, 1, 2, 40])
        self.assertEqual(labelled['menu']['labelled_first'], [0, 1])
        self.assertEqual(labelled['menu']['options'][-1]['category'], 'unknown')
        self.assertEqual(labelled['menu']['options'][2]['refusal'], 'no-executed-difference')
        self.assertEqual(labelled['ranking']['accuracy'], .5)
        self.assertEqual([r['target'] for r in labelled['labels']], ['win', 'loss'])
        self.assertEqual(refused['labels'], [])
        self.assertEqual(undecided['labels'], [])
        self.assertIsNone(undecided['ranking']['accuracy'])
        self.assertEqual(refused['menu']['collisions']['descriptor'], [[2, 3]])
        self.assertEqual(refused['menu']['collisions']['encoded_input'], [[0, 1], [2, 3]])
        self.assertEqual(refused['menu']['collisions']['projection'], [[0, 1, 2, 3]])
        self.assertEqual(refused['menu']['options'][1]['unknown_fields'], ['line'])
        coverage = out['coverage']
        counts = coverage['total']['arms']
        keys = ('legal', 'attempted', 'accepted_order', 'charged', 'unresolved', 'undecided', 'refused', 'labelled')
        self.assertEqual([counts[k] for k in keys], [12, 7, 7, 7, 1, 2, 3, 2])
        self.assertEqual(coverage['total']['families']['attempted'], 3)
        self.assertEqual(coverage['total']['families']['labelled'], 1)
        self.assertEqual(coverage['total']['untried_per_legal'], 5/12)
        self.assertEqual(coverage['total']['refused_per_attempt'], 3/7)
        self.assertIsNone(coverage['by_category']['unknown']['refused_per_attempt'])
        self.assertEqual(coverage['full_first_label_coverage'], dict(all=0, some=1, none=2))
        self.assertEqual(out['diagnostics']['sensitivity_status'], 'INDETERMINATE')
        self.assertIsNone(out['diagnostics']['fixed_without_family'][FAMILIES[0]]['accuracy'])

    def test_untried_and_refunded_top_do_not_replace_labelled_first(self):
        from qdiagnose import coverage
        rows = group(('win', 'loss', 'draw'))
        rows[0]['execution'] = executed(rows[0], paid='')
        rows[2]['execution']['turns'][0][3] = ['refunded-payment']
        ds = dataset([rows])
        net = frozen(ds)
        menu = coverage.menu(ds['audits'][0], rows[0], [.2, .4, .9, .9], net.intervention.encode)
        self.assertEqual((menu['full_first'], menu['labelled_first']), ([2, 3], [1]))
        counts = coverage.summarize([dict(family=FAMILIES[0], menu=menu)], FAMILIES)['total']
        for stage, expected in dict(accepted_order=3, charged=2, clean_divergent_debit=1,
                                    first_refused=1, first_untried=1, first_labelled=0, labelled=2).items():
            self.assertEqual(counts['arms'][stage], expected, stage)
        self.assertEqual(counts['refusals'], {'refunded-payment': 1})

    def test_equal_results_have_loss_but_no_ranking(self):
        groups = [group(('draw', 'draw'))]
        ds = dataset(groups)
        report = measure.fixed(ds, groups, frozen(ds))['diagnostics']
        self.assertEqual(report['ranking_status'], 'INDETERMINATE')
        self.assertIsNone(report['family_weighted']['accuracy'])
        self.assertIsNone(report['family_weighted']['tied_accuracy'])
        self.assertGreater(report['family_weighted']['loss']['wdl_ce'], 0.)


def handwritten(store, audit, parts, datasets):
    """Synthetic zero tensors and zero moments, never an update or a call to recovery."""
    from continuity import learning
    from qprefix import research
    from qprefix.plan import RESEARCH
    from training.loop import learner, rich

    train = datasets['train']
    cfg = learning.settings(parts['train'], 'q', device='cpu')
    plan = learner.protocol(train, cfg, None)
    binding = dict(schema='ab.qprefix.fit.v1', audit=digest(audit), snapshot=audit['snapshot'], plan=plan, **RESEARCH)
    net = rich.Structured(cfg.width, rich.vocabulary(train['rows'])).eval().requires_grad_(False)
    for p in net.parameters():
        p.zero_()
    model = net.export(train['reference'], phases=['q'])
    moments = [dict(step=cfg.epochs, exp_avg=p.tolist(), exp_avg_sq=p.tolist()) for p in net.intervention.parameters()]
    folder = store.folder('qprefix')
    history, curve = [], []
    for i in range(1, cfg.epochs+1):
        curve.append(dict(epoch=i, updates=i, loss=10./i, grad_norm_max=1., decision_kl=None))
        state_id = digest(['only-a-receipt', i])
        if i == cfg.epochs:
            state = dict(plan=plan, counts=data.validate(train, for_fit=True), model=model, optimizer=moments,
                         prior=list(history), epoch=i, updates=i, finished=True, kl_stop=False, curve=curve)
            store.save(folder/'checkpoint.json.gz', dict(binding=binding, state=state))
            state_id = digest(state)
        rec = dict(epoch=i, updates=i, checkpoint=state_id, fit=digest(binding), finished=i == cfg.epochs)
        store.save(folder/f'epoch-{i}.json.gz', rec)
        history.append(digest(rec))
    fit = dict(plan=plan, curve=curve, checkpoints=history, model=digest(model), epochs=cfg.epochs, updates=cfg.epochs)
    scores = [dict(start=a['start'], seat=a['seat'], menu=[[k, .5] for k in a['legal']])
              for a in datasets['dev']['audits']]
    return research.result(audit, datasets, fit, scores)


@unittest.skipUnless(sys.platform == 'linux', 'rolling reads require Linux')
@CPU
class Command(Archives):
    def test_pinned_archive_read_only_even_on_faults(self):
        from qdiagnose import __main__ as cli, reader
        from qprefix import evidence
        from rolling.store import Store
        from tests.test_rolling import tiny
        from training.loop import learner
        from training.open_parallel import safeio

        self.populate('train', 12, cases=sparse)
        self.populate('dev', 6, cases=sparse)
        args = self.freeze(12, 6)
        snapshot = args[-1]
        with tiny(self.dest).open() as store:
            audit, parts, ds = evidence.inspect(store, snapshot)
            report = handwritten(store, audit, parts, ds)
        pins = dict(snapshot=snapshot, audit=digest(audit), report=digest(report), model=report['fit']['model'])

        def inventory():
            return {path: (Store.stamp(path), safeio.describe(path))
                    for path in self.dest.rglob('*') if path.is_file()}

        before = inventory()
        for owner, method in ((Store, 'save'), (Store, 'folder'), (Store, '_publish'),
                              (learner, 'fit'), (learner, '_fresh_start'), (learner.torch.optim, 'AdamW')):
            self.enterContext(patch.object(owner, method, side_effect=AssertionError(method)))
        self.enterContext(patch('rolling.store.Store', tiny))
        with io.TextIOWrapper(io.BytesIO()) as stdout, redirect_stdout(stdout), redirect_stderr(io.StringIO()) as err, \
                patch('sys.stdin', io.StringIO(json.dumps(sealed(report)))):
            code = cli.main([*args, '--audit', pins['audit'], '--report', pins['report'], '--model', pins['model']])
            self.assertEqual(code, 0, err.getvalue())
            out = unseal(json.loads(stdout.buffer.getvalue()))
        self.assertEqual(out['weights'], 'final-only')
        self.assertEqual(out['available_epochs'], [8])
        self.assertEqual(len(out['epoch_receipts']), 8)
        self.assertEqual(out['pre_update_batch_log'], report['fit']['curve'])
        self.assertNotEqual(out['diagnostics']['family_weighted']['loss']['total'], report['fit']['curve'][-1]['loss'])
        self.assertEqual(out['dataset'], digest(ds['train']))
        self.assertEqual(out['diagnostics']['informative_families'], 8)
        self.assertEqual(out['coverage']['total']['arms']['labelled'], 24)
        self.assertEqual(len(out['coverage']['by_family']), 12)
        self.assertEqual((out['new_updates'], out['formal_admission'], out['deployment']), (0, False, False))
        self.assertNotIn('tensors', str(out))
        self.assertNotIn('optimizer', str(out))
        self.assertNotIn('dev-only', str(out))

        with tiny(self.dest).open() as store:
            for pin in pins:
                with self.subTest(pin=pin), self.assertRaises(ValueError):
                    reader.diagnose(store, sealed(report), **dict(pins, **{pin: digest('another')}))
            with patch.object(evidence, 'inspect', return_value=(audit, parts, ds)):
                for key, value in [('data', digest(ds['dev'])), ('settings', dict(report['fit']['plan']['settings'],
                                                                                 seed=99))]:
                    bad = deepcopy(report)
                    bad['fit']['plan'][key] = value
                    with self.subTest(plan=key), self.assertRaisesRegex(ValueError, 'fit binding'):
                        reader.diagnose(store, sealed(bad), **dict(pins, report=digest(bad)))
            fit = report['fit']
            original = store.load(self.dest/'qprefix/checkpoint.json.gz')
            for field, value in [('prior', []), ('finished', False), ('counts', {}), ('model', {})]:
                def altered(path, key=None):
                    if path.name == 'checkpoint.json.gz':
                        return dict(original, state=dict(original['state'], **{field: value}))
                    return Store.load(store, path, key)
                with self.subTest(field=field), patch.object(store, 'load', altered), self.assertRaisesRegex(
                        ValueError, 'different final Q state'):
                    reader._checkpoint(store, audit, fit, ds['train'], {})
            names = set(safeio.children(self.dest/'qprefix'))
            with patch.object(safeio, 'children', return_value=names-{'epoch-8.json.gz'}), \
                    self.assertRaisesRegex(ValueError, 'missing or unexpected'):
                reader._checkpoint(store, audit, fit, ds['train'], {})
            changed = dict(fit, checkpoints=fit['checkpoints'][:-1]+[digest('other epoch')])
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                reader._checkpoint(store, audit, changed, ds['train'], {})
            state = original['state']
            for key, value in [('vocab', {}), ('reference', digest('other')), ('phases', ['value'])]:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'other Q model'):
                    reader._restore(dict(state, model=dict(state['model'], **{key: value})),
                                    ds['train'], parts['train'], 'cpu')
            with self.assertRaisesRegex(ValueError, 'optimizer length'):
                reader._restore(dict(state, optimizer=[]), ds['train'], parts['train'], 'cpu')
        self.assertEqual(inventory(), before)
