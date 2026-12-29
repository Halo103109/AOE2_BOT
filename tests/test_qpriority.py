"""Invented observations and receipts only. No simulator, model or private dataset."""
from __future__ import annotations

from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from qpriority import __main__ as cli, selection
from tests.loop_cases import executed
from tests.test_qdiagnose import group
from training.loop import actions, branches, observation, representation
from training.loop.protocol import digest, sealed, unseal

if sys.platform == 'linux':
    from qpriority import batch, report, source
    from tests.qprefix_cases import Archives
    from tests.test_rolling import approved, tiny


BUDGET = dict(parents=2, branches=6, cpu_seconds=600, memory_mib=2048)


def menu(row):
    for k, (values, tags) in zip(row['state']['choices'], row['state']['tables']['options'], strict=True):
        tags[:2] = actions.ACTIONS[k]
        if k in (2, 3):
            tags[3:5] = ['train', actions.ACTIONS[k][0]]
            for key in ('immediate_line', 'bows' if k == 2 else 'screens'):
                values[representation.TABLES['options'].columns.index(key)] = .2


def invent(summary, ev, stored, pos):
    for row in ev['decisions']:
        menu(row)
    body = ev['snapshot']['body']
    for frame, row in zip(body['tape'][1:], ev['decisions'], strict=True):
        frame['decisions'] = digest([row])
    ev['snapshot'] = sealed(body)
    for task in ('clone', 'value'):
        stored[task][0][1]['receipt'] = ev['snapshot']['sha256']


def fake_pair(train, point, action):
    anchor = train.groups[point['start']][0]
    r = deepcopy(anchor)
    match = digest([r['parent'], r['tick'], [[r['seat'], action]]])
    r.update(action=action, match=match, decision=digest([match, r['seat'], r['tick'], point['counter']]),
             final=digest([match, 'new']), order_digest=digest(['new', action]), target='loss', score=0.)
    r['execution'] = executed(r)
    return [deepcopy(anchor), r]


class MenuTests(unittest.TestCase):
    def setUp(self):
        self.row = selection.visible(group(('win', 'loss'))[0])
        menu(self.row)

    def test_public_protocol_requires_no_directory(self):
        with io.TextIOWrapper(io.BytesIO()) as output, redirect_stdout(output):
            self.assertEqual(cli.main(['plan']), 0)
            p = unseal(json.loads(output.buffer.getvalue()))
        self.assertFalse(p['training_eligible'] or p['deployment'])
        self.assertEqual(p['split'], 'train')

    def test_order_collision_and_waiting_are_not_immediate_alternatives(self):
        r = self.row
        r['x'][observation.FIELDS.index('visible_screens')-len(observation.FIELDS)] = .2
        p = selection.describe(r, 3, 3)
        self.assertEqual(p['scene'], 'screens')
        self.assertTrue(p['menu'][3]['counter'])
        k, = set(range(4))-set(p['fixed'])
        opt = r['state']['tables']['options'][k]
        opt[0][representation.TABLES['options'].columns.index('immediate_line')] = 0.
        opt[0][representation.TABLES['options'].columns.index('waiting_for_site')] = 1.
        p = selection.describe(r, 3, 3)
        self.assertEqual(list(selection._offers(p)), [])
        other = r['state']['tables']['options'][5-k]
        opt[0][:], opt[1][2:] = other[0], other[1][2:]
        self.assertFalse(list(selection._offers(selection.describe(r, 3, 3))))

    def test_only_original_features_and_exact_action_descriptors(self):
        for field in ('final', 'target', 'orders', 'execution', 'opponent'):
            self.assertEqual(selection.visible(dict(self.row, **{field: object()})), self.row)
        for mutate in (lambda r: r['mask'].__setitem__(2, False), lambda r: r.update(suggested=9),
                       lambda r: r['state'].update(schema='old'),
                       lambda r: r['state']['tables']['options'][1][1].__setitem__(0, 'scout')):
            bad = deepcopy(self.row)
            mutate(bad)
            with self.assertRaises(ValueError):
                selection.describe(bad, 1, 3)

    def test_family_and_action_limits_leave_budget_unused(self):
        p = selection.describe(self.row, 42, 3)
        points = [dict(p, parent=str(n), start=str(n), family='one', position=n, tick=n) for n in range(8)]
        for families in (False, True):
            if families:
                for i, point in enumerate(points):
                    point.update(family=str(i))
            self.assertEqual(len(selection.allocate(points, BUDGET)['selected']), 1)
        self.assertEqual(selection.allocate(points, dict(BUDGET, branches=2))['selected'], [])

    def test_strict_budget(self):
        for key, limit in selection.LIMITS.items():
            for x in (False, 0, -1, .5, limit+1):
                with self.subTest(key=key, x=x), self.assertRaises(ValueError):
                    selection.budget(**dict(BUDGET, **{key: x}))
        with self.assertRaises(ValueError):
            selection.budget(**dict(BUDGET, cpu_seconds=1))

    @unittest.skipUnless(sys.platform == 'linux', 'Linux resource ceilings')
    def test_limits_bound_the_actual_process_without_raising_lower_limits(self):
        with patch.object(batch.guard, 'memory', return_value=1), self.assertRaises(batch.guard.Paused):
            batch.constrain(BUDGET)
        with patch.object(batch.guard, 'memory', return_value=4 << 30), \
                patch.object(batch.guard, 'cpu_slots', return_value=2), \
                patch.object(batch.os, 'sched_getaffinity', return_value={2, 7}), \
                patch.object(batch.os, 'sched_setaffinity') as affinity, patch.dict(batch.os.environ), \
                patch.object(batch.resource, 'getrlimit', side_effect=[(-1, -1), (50, 100)]), \
                patch.object(batch.resource, 'setrlimit') as limit:
            batch.constrain(BUDGET)
            affinity.assert_called_once_with(0, {2})
            limit.assert_any_call(batch.resource.RLIMIT_AS, (2 << 30, 2 << 30))
            limit.assert_any_call(batch.resource.RLIMIT_CPU, (50, 50))


@unittest.skipUnless(sys.platform == 'linux', 'safe prefix reads require Linux')
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One immutable, train-only fixture. Every test gets its own empty result directory.
        fixture = Archives()
        fixture.splits = ('train',)
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.populate('train', 2, cases=lambda split, i: 'same-payment' if i % 2 == 0 else 'equal',
                         alter=invent)
        cls.new = fixture.new
        cls.accepted = approved(cls.new, train=2)['train'][1]
        cls.train = source.Train(cls.new, 2, cls.accepted)
        cls.plan = cls.train.proposal(BUDGET)

    def setUp(self):
        self.dest = Path(self.enterContext(TemporaryDirectory()))
        self.jobs = self.plan['allocation']['selected']
        self.points = [next(p for p in self.train.points if p['start'] == j['start']) for j in self.jobs]
        self.pairs = [fake_pair(self.train, p, job['challenge']) for p, job in zip(self.points, self.jobs)]
        self.enterContext(patch.object(batch, 'Store', tiny))
        self.enterContext(patch.object(batch, '_check_limits'))
        self.enterContext(patch.object(batch.time, 'process_time', return_value=1.))
        self.enterContext(patch.object(batch.engines, 'admit'))
        self.enterContext(patch.object(batch.pool, 'build_id', return_value=self.train.binding['code']))
        self.native = self.enterContext(patch.object(batch, 'native', side_effect=fake_pair))

    def run_slot(self, checkpoint='new', plan=None):
        p = plan or self.plan
        return batch.process(self.train, p, self.dest, checkpoint, authorize=digest(p))

    def test_readonly_commands_and_exact_train_paths(self):
        args = ['--home', str(self.new), '--families', '2', '--accepted', self.accepted]
        for k, v in BUDGET.items():
            args.extend(['--'+k.replace('_', '-'), str(v)])
        for mode, expected in [('select', 0), ('replay', 3)]:
            with io.TextIOWrapper(io.BytesIO()) as output, redirect_stdout(output):
                self.assertEqual(cli.main([mode, *args]), expected)
                r = unseal(json.loads(output.buffer.getvalue()))
                self.assertEqual(digest(r) if mode == 'select' else r['plan'], digest(self.plan))
        for path in self.train.inputs.stamps:
            self.assertFalse({'dev', 'calibration', 'test', 'sealed'}.intersection(path.parts))
        self.native.assert_not_called()
        self.assertFalse(batch.engines.admit.called)

    def test_fixed_equal_budget_and_no_lookahead(self):
        self.assertEqual(len(self.jobs), 2)
        self.assertEqual(len({j['family'] for j in self.jobs}), 2)
        self.assertEqual(len({j['challenge'] for j in self.jobs}), 2)
        self.assertEqual(self.plan['allocation']['native_branches'], 4)
        self.assertEqual(self.plan['allocation']['branches_per_policy'], 6)
        # Change future outcomes, paid orders and verdicts without changing the selector's inputs.
        with patch.object(self.train, 'groups', {}):
            self.assertEqual(self.train.proposal(BUDGET), self.plan)
        before = {p: p.stat().st_mtime_ns for p in self.new.rglob('*')}
        result = report.analyze(self.train, self.plan, [])
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual(len(result['pending']), 2)
        self.assertIsNone(result['candidate_minus_control'])
        self.assertEqual(result['archive']['total']['arms']['untried'], 16)
        self.assertEqual(result['archive']['total']['contrasts'], 0)
        self.assertEqual(result['archive']['total']['comparable'], 8)
        self.assertEqual(result['archive']['total']['refusals']['no-executed-difference'], 16)
        self.assertEqual(result['archive']['total']['refusals']['no-comparable-alternative'], 8)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.new.rglob('*')})
        self.native.assert_not_called()
        result = report.analyze(self.train, self.plan, self.pairs)
        self.assertEqual(result['status'], 'INDETERMINATE')
        self.assertEqual(result['novel_contrast_families'], 2)
        self.assertEqual(result['candidate_minus_control']['contrast_families'], 2)
        for policy in result['paired'].values():
            self.assertEqual(policy['total']['arms']['attempted'], 6)
            self.assertEqual(policy['total']['paid_rate'], 1.)
            self.assertEqual(len(policy['by_family']), 2)
            self.assertEqual(len(policy['by_parent']), 2)
        self.assertFalse(result['training_eligible'] or result['formal_admission'] or result['deployment'])

    def test_wrong_payment_same_ending_duplicate_and_undecided(self):
        def candidate(arm):
            return report.analyze(self.train, self.plan, [[anchor, arm]])['paired']['candidate']
        anchor, fresh = self.pairs[0]
        same = dict(fresh, target=anchor['target'], score=anchor['score'])
        self.assertEqual(candidate(same)['total']['comparable'], 1)
        self.assertFalse(candidate(same)['starts'][0]['novel_contrast'])
        repeat = candidate(dict(same, final=anchor['final']))
        self.assertEqual(repeat['total']['duplicate_rate'], 1/3)
        self.assertFalse(repeat['starts'][0]['novel_comparison'])
        unpaid = candidate(dict(fresh, execution=executed(fresh, paid='same')))
        self.assertEqual(unpaid['total']['comparable'], 0)
        without_line = candidate(dict(fresh, execution=executed(fresh, paid='')))
        self.assertFalse(without_line['starts'][0]['novel_comparison'])
        # A repeat of the displaced arm is absent from the candidate group.
        dropped = next(r for r in self.train.groups[anchor['start']] if r['action'] == self.jobs[0]['dropped'])
        alias = candidate(dict(fresh, final=dropped['final']))['starts'][0]
        self.assertTrue(alias['repeats_known_final'])
        self.assertFalse(alias['novel_comparison'])
        r = dict(fresh, target='unresolved', score=None)
        r['execution'] = executed(r)
        undecided = candidate(r)['total']
        self.assertEqual((undecided['undecided'], undecided['arms']['labelled']), (1, 0))
        for reason in ('refunded-payment', 'unpriced-order'):
            bad = deepcopy(fresh)
            bad['execution']['turns'][0][3] = [reason]
            self.assertEqual(candidate(bad)['total']['refusals'][reason], 1)
        bad = deepcopy(fresh)
        bad['execution']['charged'] = 0
        with self.assertRaises(ValueError):
            candidate(bad)
        bad = deepcopy(fresh)
        bad['execution']['line_paid_digest'] = digest('other')
        with self.assertRaises(ValueError):
            candidate(bad)

    def test_holdout_drift_anchor_contradiction_and_out_of_order(self):
        for field, value in [('split', 'dev'), ('split', 'calibration'), ('split', 'test'),
                             ('split', 'sealed'), ('seed', 1), ('seat', 9), ('family', 'other'),
                             ('continuation', digest('other')), ('start', digest('other')),
                             ('final', self.pairs[0][0]['final']), ('score', 1.)]:
            pairs = deepcopy(self.pairs)
            pairs[0][1][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                report.analyze(self.train, self.plan, pairs)
        for pairs in (self.pairs[::-1], self.pairs*2, [self.pairs[0]]*2):
            with self.assertRaises(ValueError):
                report.analyze(self.train, self.plan, pairs)
        self.pairs[0][0]['execution']['accepted_digest'] = digest('drift')
        with self.assertRaisesRegex(ValueError, 'anchor'):
            report.analyze(self.train, self.plan, self.pairs)

    def test_native_boundary_without_stepping_a_game(self):
        point, choice = self.points[0], self.jobs[0]
        with patch.object(batch, 'Runner') as ctor, patch.object(branches, 'intervene') as intervene:
            run = ctor.return_value
            run.match, run.partition = point['parent'], 'train'
            body = self.train.document(point)['snapshot']['body']
            run.tape = body['tape'][:point['frames']]
            run.snapshot.return_value = dict(sha256=point['start'])
            orders = {r['action']: ['issued', r['action']] for r in self.pairs[0]}
            run.preview.return_value = dict(self.pairs[0][0], orders=orders)
            intervene.return_value = self.pairs[0]
            # Test the adapter without the outer fake native function.
            self.original_native(self.train, point, choice['challenge'])
            intervene.assert_called_once_with(run, point['seat'], [point['fixed'][0], choice['challenge']])
            self.assertEqual(run.step.call_count, point['frames'])
            run.snapshot.return_value = dict(sha256=digest('other'))
            with self.assertRaises(ValueError):
                self.original_native(self.train, point, choice['challenge'])
            self.assertEqual(intervene.call_count, 1)
            run.snapshot.return_value = dict(sha256=point['start'])
            orders[choice['challenge']] = ['other']
            with self.assertRaisesRegex(ValueError, 'issued orders'):
                self.original_native(self.train, point, choice['challenge'])

    def test_explicit_authorization_resume_readonly_replay_and_rollback(self):
        with self.assertRaises(ValueError):
            batch.process(self.train, self.plan, self.dest, 'new', authorize='no')
        with self.assertRaises(ValueError):
            self.run_slot(plan=dict(self.plan, binding={}))
        self.native.assert_not_called()
        first = self.run_slot()
        self.assertEqual(first['completed'], 1)
        inspection = batch.process(self.train, self.plan, self.dest, None)
        self.assertEqual(inspection['observed_checkpoint'], first['checkpoint'])
        self.assertNotIn('paired', inspection)
        self.assertIsNone(first['candidate_minus_control'])
        with self.assertRaises(ValueError):
            self.run_slot()
        with self.assertRaises(ValueError):
            self.run_slot(first['checkpoint'], self.train.proposal(dict(BUDGET, memory_mib=512)))
        last = self.run_slot(first['checkpoint'])
        self.assertEqual((last['completed'], last['cpu_seconds_reserved'], last['native_branches']), (2, 600, 4))
        for r in (self.run_slot(last['checkpoint']),
                  batch.process(self.train, self.plan, self.dest, last['checkpoint'])):
            self.assertEqual(r['new_native_branches'], 0)
            self.assertEqual(r['paired'], last['paired'])
        with self.assertRaises(ValueError):
            self.run_slot(first['checkpoint'])
        self.assertEqual(self.native.call_count, 2)

    def test_interruption_cannot_spend_twice(self):
        first = self.run_slot()
        self.native.side_effect = MemoryError()
        with self.assertRaises(MemoryError):
            self.run_slot(first['checkpoint'])
        with self.assertRaisesRegex(ValueError, 'interrupted reservation'):
            self.run_slot(first['checkpoint'])
        self.assertEqual(self.native.call_count, 2)

    def test_prefix_acceptance_and_engine_drift(self):
        with self.assertRaises(ValueError):
            source.Train(self.new, 2, digest('dev'))
        with patch.object(batch.pool, 'build_id', return_value={}):
            with self.assertRaisesRegex(ValueError, 'code drift'):
                self.run_slot()
        self.native.assert_not_called()
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_missing_full_proof_and_modified_allocation(self):
        original = source.Prefix.read

        def missing(part, path, expected=None):
            if 'replayed-forks' in Path(path).parts:
                raise FileNotFoundError()
            return original(part, path, expected)

        with patch.object(source.Prefix, 'read', missing), self.assertRaisesRegex(ValueError, 'proof'):
            source.Train(self.new, 2, self.accepted)
        altered = deepcopy(self.plan)
        altered['allocation']['selected'].reverse()
        with self.assertRaisesRegex(ValueError, 'plan drift'):
            report.analyze(self.train, altered, list(reversed(self.pairs)))

    if sys.platform == 'linux':
        original_native = staticmethod(batch.native)
