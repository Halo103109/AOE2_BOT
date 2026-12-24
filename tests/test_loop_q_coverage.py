"""Terminal evidence and attempt coverage of hand-written forks. No simulator, torch, fit or game."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, REFERENCE, SIM, executed, micro, scenario
import test_loop_credit as credit
import test_loop_support as support
from tools import loop_support
from training.loop import archive, comparison, data, evaluation, games, shards
from training.loop.branches import conflicts, execution_group, intervene, paired_labels
from training.loop.protocol import digest
from training.loop.rewards import terminal
from training.loop.splits import partition

SALT = credit.SALT
SPLIT_FAMILIES = {s: [f for f in (f'cover-{i}' for i in range(400)) if partition(f, SALT) == s][:6]
                  for s in ('train', 'dev')}
SEEDS = {f: i for i, f in enumerate(sum(SPLIT_FAMILIES.values(), []))}


def group(targets, *, opening=0, start=0, seat=1, legal=2, split='dev', final=None):
    """Siblings of one start. targets[k] is the ending of action k."""
    family = SPLIT_FAMILIES[split][opening]
    parent, tick = digest([family, 'match']), 60+start
    with patch.object(credit, 'MASK', [k < legal for k in range(credit.ACTION_COUNT)]):
        base = dict(credit.siblings('win', 0)[0], state=credit.seat_state(), mask=credit.MASK)
    rows = []
    for k, target in enumerate(targets):
        match = digest([parent, tick, [(seat, k)]])
        rows.append(dict(base, start=digest([family, start]), tick=tick, seat=seat, family=family,
                         seed=SEEDS[family], parent=parent, match=match, split=split, action=k,
                         target=target, score=terminal(target), stop=tick+30, decision=digest([match, seat]),
                         order_digest=digest(['order', k]), final=final or digest([match, target])))
        rows[-1]['execution'] = executed(rows[-1])
    return rows


def shared(rows, final, *, stop=None):
    """Only the first arm of this start is the named recording. Receipts follow the new clock."""
    rows[0]['final'] = final
    for r in rows:
        r['stop'] = stop or r['stop']
        r['execution'] = executed(r)
    return rows


def dataset(*groups, split='dev'):
    return data.dataset('q', episodes=groups, reference=REFERENCE, engine=ENGINE, salt=SALT, split=split)


def disk(root, parts, *, legacy=False):
    chunks = []
    for ds in parts:
        a, key = ds['audits'][0], digest(ds)
        archive.write(Path(root)/f'{key}.json.gz', ds)
        stats = data.validate(ds)
        if legacy:
            stats = dict(stats, families=stats['attempted_families'])
            del stats['attempted_families']
        chunks.append(dict({k: a[k] for k in ('family', 'match', 'seed', 'split', 'source')},
                           key=key, groups=len({(r['start'], r['seat']) for r in ds['rows']}),
                           stats=stats, audits=ds['audits']))
    index = dict(schema=shards.SCHEMA, task='q', reference=REFERENCE, engine=ENGINE,
                 salt=SALT, split=parts[0]['split'], behavior=None, chunks=chunks,
                 untriggered=[], results=digest([c['key'] for c in chunks]))
    return shards.DiskData(root, index)


class Scripted:
    """Prefers higher action numbers. Stands in for a frozen model."""
    def __init__(self, spec):
        pass

    def infer(self, x, mask, *, state=None):
        n = sum(mask)
        return dict(q=[k/100 if ok else None for k, ok in enumerate(mask)],
                    pi=[1/n if ok else 0. for ok in mask])


def q_report(ds):
    spec = dict(phases=['q'], reference=REFERENCE)
    with patch.object(evaluation, 'Frozen', Scripted):
        return evaluation.q_report(spec, ds, draws=100)


def cover(*groups, split='dev'):
    return evaluation.q_coverage(dataset(*groups, split=split)['audits'], split)


class EvidenceTests(unittest.TestCase):
    def refused(self, reason, rows):
        with self.assertRaisesRegex(ValueError, 'contradictory terminal evidence/'+reason):
            paired_labels(rows)
        with self.assertRaisesRegex(ValueError, reason):
            dataset(rows)

    def test_reported_fixture_yields_no_label(self):
        rows = credit.siblings('win', 0)
        for r in rows:
            r['final'] = digest('one session')
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            paired_labels(rows)
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            data.dataset('q', episodes=[rows], reference=REFERENCE, engine=ENGINE, salt=SALT, split='train')
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            paired_labels(iter(rows))
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            data.dataset('q', episodes=[iter(rows)], reference=REFERENCE, engine=ENGINE, salt=SALT, split='train')

    def test_complete_session_cannot_be_an_independent_opening_or_cross_split(self):
        same = digest('one exact recording')
        train = dataset(group(('win', 'win'), split='train', final=same), split='train')
        dev = dataset(group(('loss', 'loss'), final=same))
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            data.compatible(train, dev)
        dev = dataset(group(('win', 'win'), final=same))
        with self.assertRaisesRegex(ValueError, 'different-opening-for-one-recording'):
            data.compatible(train, dev)
        with self.assertRaisesRegex(ValueError, 'different-opening-for-one-recording'):
            dataset(group(('win', 'win'), final=same), group(('win', 'win'), opening=1, final=same))
        # Different actions may share an order digest across different games.
        # Different terminal recordings of different genuine openings remain independent.
        train = dataset(group(('win', 'loss'), split='train'), split='train')
        dev = dataset(group(('win', 'loss')))
        self.assertEqual(data.compatible(train, dev)['families'], 2)
        a = shared(group(('win', 'win')), same)
        ds = dataset(a, shared(group(('win', 'win'), start=1), same, stop=a[0]['stop']))
        self.assertEqual((data.validate(ds)['families'], data.validate(ds)['samples']), (1, 4))

    def test_one_recording_has_one_stop_and_one_result(self):
        same = digest('one session')
        for pair in (('win', 'loss'), ('draw', 'loss'), ('win', 'unresolved')):
            with self.subTest(pair=pair):
                self.refused('different-result-for-one-seat', group(pair, final=same))
        rows = group(('win', 'win'), final=same)
        rows[1]['stop'] += 1
        self.refused('different-stop', rows)

    def test_censored_siblings_do_not_hide_a_contradiction(self):
        rows = group(('win', 'loss', 'unresolved'), legal=3)
        rows[1]['final'] = rows[0]['final']
        self.refused('different-result-for-one-seat', rows)

    def test_other_actions_may_reach_the_same_ending(self):
        for end in ('win', 'draw', 'loss', 'unresolved'):
            with self.subTest(end=end):
                # Two payments with one ending are evidence. One recording told twice is not.
                ds = dataset(group((end, end)))
                self.assertEqual(data.validate(ds)['samples'], 0 if end == 'unresolved' else 2)
                self.assertTrue(all(r['relative_score'] == 0 for r in ds['rows']))
                ds = dataset(group((end, end), final=digest('alias')))
                stats = data.validate(ds)
                self.assertEqual((stats['samples'], stats['comparable']), (0, 0))
                self.assertEqual(ds['audits'][0]['comparison']['refused'],
                                 {} if end == 'unresolved' else
                                 {'0': 'no-comparable-alternative', '1': 'duplicate-recording'})

    def test_seats_of_one_recording_may_win_and_lose(self):
        same = digest('one session')
        ds = dataset(shared(group(('win', 'win')), same), shared(group(('loss', 'loss'), seat=2), same))
        self.assertEqual(data.validate(ds)['samples'], 4)
        self.assertEqual(evaluation.q_coverage(ds['audits'], 'dev')['consistency']['status'], 'consistent')
        with self.assertRaisesRegex(ValueError, 'different-kind-of-ending'):
            dataset(group(('win', 'win'), final=same), group(('draw', 'draw'), seat=2, final=same))

    def test_starts_are_compared_with_each_other(self):
        same = digest('one session')
        a = shared(group(('win', 'win')), same)
        b = shared(group(('loss', 'loss'), start=1), same, stop=a[0]['stop'])
        with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
            dataset(a, b)

    def test_stored_data_is_checked_again(self):
        ds = dataset(group(('win', 'loss')), group(('win', 'unresolved'), opening=1))
        for i in (0, 1):
            altered = deepcopy(ds)
            trials = altered['audits'][i]['attempts']
            trials[1]['final'] = trials[0]['final']
            for r in altered['rows']:
                if r['start'] == altered['audits'][i]['start']:
                    r['final'] = trials[0]['final']
            with self.subTest(group=i), self.assertRaisesRegex(
                    ValueError, 'contradictory terminal|inconsistent-comparison'):
                data.validate(altered)

    def test_shards_are_compared_with_each_other(self):
        same = digest('one session')
        parts = [dataset(shared(group((end, end), opening=i), same)) for i, end in enumerate(('win', 'loss'))]
        with TemporaryDirectory() as tmp:
            chunks = []
            for ds in parts:
                a, key = ds['audits'][0], digest(ds)
                archive.write(Path(tmp)/f'{key}.json.gz', ds)
                chunks.append(dict({k: a[k] for k in ('family', 'match', 'seed', 'split', 'source')},
                                   key=key, groups=1, stats=data.validate(ds), audits=ds['audits']))
            index = dict(schema=shards.SCHEMA, task='q', reference=REFERENCE, engine=ENGINE, split='dev',
                         salt=SALT, behavior=None, chunks=chunks, untriggered=[], results=digest('r'))
            with self.assertRaisesRegex(ValueError, 'different-result-for-one-seat'):
                data.validate(shards.DiskData(tmp, index))
            index['chunks'] = chunks[:1]
            self.assertEqual(data.validate(shards.DiskData(tmp, index))['samples'], 2)

    def test_absent_checksums_are_not_evidence(self):
        trials = [dict(seat=1, target=t, stop=9) for t in ('win', 'loss')]
        self.assertEqual(conflicts(trials), [])
        rows = group(('win', 'loss'))
        rows[0]['final'] = None
        with self.assertRaisesRegex(ValueError, 'invalid branch label'):
            paired_labels(rows)


    def test_deterministic_branch_id_cannot_change_recording_or_result_across_datasets(self):
        original = group(('win', 'loss'), start=4)
        base = dataset(original)
        for changes, expected in (
                (dict(target='loss', score=terminal('loss'), final=digest('another complete recording')),
                 'different-result-for-one-branch'),
                (dict(final=digest('another complete recording')), 'different-final-for-one-branch'),
                (dict(stop=original[0]['stop']+1), 'different-stop')):
            revised = deepcopy(original)
            revised[0].update(changes)
            other = dataset(revised)
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                data.compatible(base, other)
        revised = deepcopy(original)
        revised[0].update(final=digest('different bytes and clock'), stop=original[0]['stop']+1)
        self.assertIn('different-stop-for-one-branch', {reason for reason, _, _ in
                      conflicts(original+revised)})
        # One index already refuses duplicate parent games. Separate indexes
        # must also be comparable without merging their shard rows.
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            one, two = disk(a, [base]), disk(b, [dataset(revised)])
            with self.assertRaisesRegex(ValueError, 'different-final-for-one-branch'):
                data.compatible(one, two)
            repeated = deepcopy(one.index)
            repeated['chunks'] += repeated['chunks']
            with self.assertRaisesRegex(ValueError, 'duplicate games'):
                data.validate(shards.DiskData(a, repeated))

    def test_disguised_start_cannot_recount_same_parent_clock_and_seat(self):
        a = group(('win', 'unresolved'), start=5)
        b = deepcopy(a)
        for r in b:
            r['start'] = digest('relabeled start')
        with self.assertRaisesRegex(ValueError, 'different-start-for-one-intervention'):
            dataset(a, b)
        with self.assertRaisesRegex(ValueError, 'different-start-for-one-intervention'):
            data.compatible(dataset(a), dataset(b))
        audits = [dataset(a)['audits'][0], dataset(b)['audits'][0]]
        for complete in (True, False):
            with self.subTest(complete=complete):
                observed = deepcopy(audits)
                if not complete:
                    observed[1].pop('attempts')
                out = evaluation.q_coverage(observed, 'dev', salt=SALT)
                self.assertEqual((out['recorded_starts'], out['unknown_starts'], out['total']['starts'],
                                  out['total']['attempted'], out['total']['labels']), (2, 2, 0, 0, 0))
                self.assertIsNone(out['total']['attempted_share'])
                self.assertEqual(out['consistency']['status'], 'conflict')
                self.assertIn('different-start-for-one-intervention',
                              [v['reason'] for v in out['consistency']['conflicts']])
        independent = dataset(a, group(('win', 'loss'), start=6), group(('loss', 'win'), start=5, seat=2))
        self.assertEqual(evaluation.q_coverage(independent['audits'], 'dev')['total']['starts'], 3)

    def test_third_alias_without_attempts_still_conflicts_with_two_complete_aliases(self):
        first = dataset(group(('win', 'unresolved'), start=5))['audits'][0]
        second = dict(deepcopy(first), start=digest('alias two'))
        third = dict(deepcopy(first), start=digest('alias three'))
        third.pop('attempts')
        out = evaluation.q_coverage([first, second, third], 'dev', salt=SALT)
        self.assertEqual((out['recorded_starts'], out['unknown_starts'], out['total']['starts'],
                          out['total']['attempted'], out['total']['labels']), (3, 3, 0, 0, 0))
        self.assertEqual((out['consistency']['status'], out['consistency']['contradictory_starts']),
                         ('conflict', 3))
        clashes = [v for v in out['consistency']['conflicts']
                   if v['reason'] == 'different-start-for-one-intervention']
        self.assertEqual(len(clashes), 1)
        self.assertEqual({t['start'] for t in clashes[0]['trials']},
                         {a['start'] for a in (first, second, third)})
        missing, = (t for t in clashes[0]['trials'] if t['start'] == third['start'])
        self.assertIsNone(missing['target'])
        self.assertIsNone(missing['stop'])
        self.assertEqual(out['unknown_reasons'],
                         {'conflicting-intervention-identity': 2, 'no-attempts': 1})

    def test_labeled_families_align_in_memory_disk_and_prepare(self):
        groups = [group(('win', 'loss'), start=i, split='train') for i in range(9)]
        censored = group(('win', 'unresolved'), opening=1, split='train')
        ds = dataset(*groups, censored, split='train')
        counts = data.validate(ds)
        self.assertEqual((counts['families'], counts['attempted_families'], counts['censored']), (1, 2, 1))
        parts = [dataset(*groups, split='train'), dataset(censored, split='train')]
        with TemporaryDirectory() as root, TemporaryDirectory() as old:
            current, legacy = disk(root, parts), disk(old, parts, legacy=True)
            for source in (ds, current, legacy):
                same = data.validate(source)
                self.assertEqual((same['families'], same['attempted_families'],
                                  same['samples'], same['censored']), (1, 2, 18, 1))
                # Fixtures stay synthetic. Exercise only the gate after
                # validation with the real recomputed counts.
                from importlib.util import find_spec
                if find_spec('torch'):
                    from training.loop import learner
                    with patch.object(learner, 'validate_data', return_value=same):
                        with self.assertRaisesRegex(learner.InsufficientSupport, 'independent openings'):
                            learner.prepare(source, learner.Fit(epochs=1, batch=8, seed=1))
            corrupt = deepcopy(legacy.index)
            corrupt['chunks'][1]['stats']['families'] = 2
            with self.assertRaisesRegex(ValueError, 'shard counts changed'):
                data.validate(shards.DiskData(old, corrupt))
        # V and clone retain unresolved episodes as labeled rows; PPO does not.
        for task, expected in (('value', 10), ('clone', 10), ('ppo', 8), ('q', 8)):
            with self.subTest(task=task):
                status = data.validate(credit.recorded(task, 2))
                self.assertEqual((status['families'], status['attempted_families']), (expected, 10))


class CoverageTests(unittest.TestCase):
    def test_protect_opening_identity_even_with_distinct_starts(self):
        a, b = dataset(group(('win', 'loss')), group(('win', 'loss'), opening=1, start=1))['audits']
        for dimension in ('seed', 'match'):
            changed = deepcopy(b)
            changed[dimension] = a[dimension]
            if dimension == 'match':
                for t in changed['attempts']:
                    t['match'] = digest([changed['match'], changed['tick'], [(changed['seat'], t['action'])]])
            out = evaluation.q_coverage([a, changed], 'dev', salt=SALT)
            self.assertEqual(out['unknown_reasons'], {'conflicting-opening-identity': 2})
            self.assertEqual(out['total']['labels'], 0)
            self.assertIsNone(out['total']['families'])

    def test_report_second_label_count_protection(self):
        ds = dataset(group(('win', 'loss')))
        coverage = evaluation.q_coverage(ds['audits'], 'dev')
        coverage['total']['labels'] -= 1
        with patch.object(evaluation, 'q_coverage', return_value=coverage):
            with self.assertRaisesRegex(ValueError, 'labels and intervention audits disagree'):
                q_report(ds)

    def test_censored_trials_stay_in_the_denominator(self):
        ds = dataset(group(('win', 'loss')), group(('win', 'unresolved'), opening=1, legal=4))
        out = q_report(ds)
        # The ranking still describes the labeled start alone.
        self.assertEqual((out['sampled_actions'], out['legal_actions'], out['paired_starts']), (2, 2, 1))
        self.assertEqual((out['informative_starts'], out['pair_accuracy']['delta']), (1, 0.))
        c = out['coverage']
        self.assertEqual((c['status'], c['split']), ('complete', 'dev'))
        self.assertEqual(c['total'], dict(
            starts=2, legal=6, attempted=4, natural=3, unresolved=1, contradictory=0, censored_groups=1,
            rejected_groups=0, refused_groups=0, unverified_groups=0, labels=2, legacy_labels=0, attempted_share=4/6, families=2, labeled_families=1,
            opening_mean_share=.75))
        one, three = c['actions']['1'], c['actions']['3']
        self.assertEqual([one[k] for k in ('legal', 'attempted', 'natural', 'unresolved',
                                           'censored_groups', 'labels')], [2, 2, 1, 1, 1, 1])
        self.assertEqual([three[k] for k in ('legal', 'attempted', 'attempted_share', 'censored_groups')],
                         [1, 0, 0., 0])
        self.assertEqual(json.loads(json.dumps(c)), c)

    def test_no_labels_still_have_an_audit(self):
        ds = dataset(*(group(('unresolved',)*2, opening=i, legal=4) for i in range(2)))
        self.assertEqual(ds['rows'], [])
        out = evaluation.q_coverage(ds['audits'], 'dev')
        total = out['total']
        self.assertEqual([total[k] for k in ('legal', 'attempted', 'natural', 'unresolved', 'censored_groups',
                                             'labels', 'labeled_families')], [8, 4, 0, 4, 2, 0, 0])
        self.assertEqual((total['attempted_share'], out['consistency']['status']), (.5, 'consistent'))
        with self.assertRaisesRegex(ValueError, 'empty data'):
            q_report(ds)

    def test_missing_history_is_unknown(self):
        out = evaluation.q_coverage(None, 'dev')
        self.assertEqual((out['status'], out['recorded_starts']), ('missing', None))
        self.assertEqual(set(out['total'].values()), {None})
        self.assertEqual(out['consistency']['status'], 'unknown')
        empty = evaluation.q_coverage([], 'dev')
        self.assertEqual((empty['status'], empty['recorded_starts'], empty['total']['attempted_share']),
                         ('empty', 0, None))

    def test_incomplete_audits_never_claim_a_share(self):
        good, bad = dataset(group(('win', 'loss')), group(('win', 'loss'), opening=1))['audits']
        lost = dict(legal='no-legal-menu', attempts='no-attempts', start='no-identity',
                    family='no-identity', split='no-identity', count='incomplete-siblings',
                    censored='inconsistent-audit')
        cases = [({k: v for k, v in bad.items() if k != name}, why) for name, why in lost.items()]
        cases += [(dict(bad, attempts=bad['attempts'][:1]), 'incomplete-siblings'),
                  (dict(bad, attempts=[dict(t, final=None) for t in bad['attempts']]), 'no-terminal-evidence'),
                  (dict(bad, legal=[0]), 'inconsistent-audit')]
        for audit, why in cases:
            with self.subTest(why=why, keys=sorted(audit)):
                out = evaluation.q_coverage([good, audit], 'dev')
                self.assertEqual((out['status'], out['unknown_starts'], out['unknown_reasons']),
                                 ('partial', 1, {why: 1}))
                self.assertIsNone(out['total']['attempted_share'])
                self.assertIsNone(out['total']['opening_mean_share'])
                self.assertTrue(all(a['attempted_share'] is None for a in out['actions'].values()))
                self.assertEqual((out['total']['attempted'], out['total']['labels']), (2, 2))
                self.assertEqual(out['consistency']['status'], 'unknown')
                # Only an identified opening leaves the other opening's share intact.
                known = out['families'][good['family']]['attempted_share']
                self.assertEqual(known, 1. if audit.get('family') else None)

    def test_malformed_audit_identity_and_receipts_are_never_coverage(self):
        good = dataset(group(('win', 'loss')))['audits'][0]
        edits = [
            dict(seat=-1), dict(seat=True), dict(seed=True), dict(tick=True),
            dict(start=[]), dict(match=None), dict(continuation='unbound'),
            dict(legal=[-1, 0, 1]), dict(legal=[1, 2]), dict(legal=[0, True]),
            dict(count=True), dict(censored=0), dict(bounds={}),
            dict(attempts=[None]), dict(attempts=[None, None]), dict(attempts=3),
        ]
        for change in (dict(action=-1), dict(action=True), dict(stop=0),
                       dict(stop=True), dict(match=None), dict(match=digest('wrong')),
                       dict(order_digest=good['attempts'][0]['order_digest']),
                       dict(final=[]), dict(target=[]), dict(target='failure')):
            edits.append(dict(attempts=[good['attempts'][0], dict(good['attempts'][1], **change)]))
        for edited in edits:
            with self.subTest(edited=list(edited)):
                audit = dict(good, **edited)
                out = evaluation.q_coverage([audit], 'dev', salt=SALT)
                self.assertEqual((out['status'], out['unknown_starts']), ('partial', 1))
                self.assertIsNone(out['total']['attempted_share'])
                self.assertEqual(out['total']['labels'], 0)
                self.assertNotEqual(out['consistency']['status'], 'consistent')
                # Even the strict formal path must never accept the same receipt.
                ds = dataset(group(('win', 'loss')))
                ds['audits'][0] = audit
                with self.assertRaises(ValueError):
                    data.validate(ds)
        for malformed in (3, [None], [{'start': []}]):
            out = evaluation.q_coverage(malformed, 'dev')
            self.assertEqual((out['status'], out['unknown_starts'], out['total']['labels']), ('partial', 1, 0))

    def test_complete_recording_alias_cannot_add_two_independent_families(self):
        same = digest('same complete session')
        a, b = (dataset(group(('win', 'win'), opening=i, final=same))['audits'][0] for i in range(2))
        out = evaluation.q_coverage(iter([a, b]), 'dev', salt=SALT)
        self.assertEqual(out['consistency']['status'], 'conflict')
        self.assertEqual(out['consistency']['conflicts'][0]['reason'], 'different-opening-for-one-recording')
        self.assertEqual(out['total']['labels'], 0)
        self.assertIsNone(out['total']['families'])
        self.assertIsNone(out['total']['labeled_families'])
        self.assertIsNone(out['total']['opening_mean_share'])
        self.assertIsNone(out['total']['attempted_share'])

    def test_unbound_receipt_cannot_falsely_contradict_a_verified_sibling_set(self):
        a, b = dataset(group(('win', 'loss')), group(('win', 'loss'), opening=1))['audits']
        b['seat'] = -1
        b['attempts'][1]['final'] = a['attempts'][0]['final']
        out = evaluation.q_coverage([a, b], 'dev')
        self.assertEqual((out['status'], out['consistency']['status']), ('partial', 'unknown'))
        self.assertEqual(out['total']['labels'], 2)
        self.assertEqual(out['consistency']['contradictory_starts'], 0)

    def test_contradictions_are_listed_apart_from_labels(self):
        audits = dataset(group(('win', 'loss')), group(('win', 'loss'), opening=1))['audits']
        audits[0]['attempts'][1]['final'] = audits[0]['attempts'][0]['final']
        audits[0]['comparison'] = comparison.compare(audits[0]['attempts'])
        out = evaluation.q_coverage(audits, 'dev')
        self.assertEqual([out['total'][k] for k in ('attempted', 'natural', 'contradictory',
                                                    'rejected_groups', 'labels')], [4, 2, 2, 1, 2])
        self.assertEqual(out['families'][audits[0]['family']]['labels'], 0)
        seen = out['consistency']
        self.assertEqual((seen['status'], seen['contradictory_starts'], len(seen['conflicts'])),
                         ('conflict', 1, 1))
        self.assertEqual([t['target'] for t in seen['conflicts'][0]['trials']], ['win', 'loss'])

    def test_busy_openings_are_not_more_openings(self):
        busy = [group(('win', 'loss'), start=i, legal=2) for i in range(5)]
        out = cover(*busy, group(('win', 'loss'), opening=1, legal=4))
        self.assertEqual((out['total']['starts'], out['total']['families']), (6, 2))
        self.assertEqual((out['total']['attempted_share'], out['total']['opening_mean_share']), (12/14, .75))
        self.assertEqual((out['actions']['0']['attempted'], out['actions']['0']['attempted_families']), (6, 2))
        self.assertEqual(out['families'][SPLIT_FAMILIES['dev'][0]]['starts'], 5)

    def test_partitions_are_never_pooled(self):
        train, dev = (dataset(group(('win', 'loss'), split=s), split=s)['audits'] for s in ('train', 'dev'))
        with self.assertRaisesRegex(ValueError, 'mixed partitions'):
            evaluation.q_coverage(train+dev, 'dev')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluation.q_coverage(dev+dev, 'dev')

    def test_synthetic_forks_still_cannot_be_fitted(self):
        with self.assertRaisesRegex(ValueError, 'wrong source'):
            data.validate(dataset(group(('win', 'loss'), split='train'), split='train'), for_fit=True)


@SIM
class RealExecutionTests(unittest.TestCase):
    """Public short old-pin runs, no fitting or production qualification."""
    def runner(self, decisive=True):
        return micro(scenario(decisive=decisive),
                     subject=dict(kind='base', scope='period', tactics=True), period=3)

    def build(self, run, rows):
        return data.dataset('q', episodes=[rows], reference=REFERENCE, engine=ENGINE,
                            salt=run.salt, split=run.partition)

    def test_real_equal_receipts_and_no_payments_not_false_outcomes(self):
        run = self.runner()
        before = run.snapshot()
        rows = intervene(run, 1, [10, 11])  # same attack, different production mandate
        self.assertEqual(run.snapshot(), before)
        self.assertEqual([r['target'] for r in rows], ['win', 'win'])
        self.assertEqual(rows[0]['final'], rows[1]['final'])
        # One game under two production names is not a comparison.
        labels, (report,) = paired_labels(rows)
        self.assertEqual((labels, report['comparison']['status']), ([], 'refused'))
        self.assertEqual(report['comparison']['refused'],
                         {'10': 'no-comparable-alternative', '11': 'duplicate-recording'})
        self.assertEqual(execution_group(rows, run.session.tick),
                         dict(status='complete', production=True, accepted_variants=1,
                              paid_variants=1, line_paid_variants=1))
        for r in rows:
            e = r['execution']
            self.assertEqual((e['submitted'], e['accepted'], e['rejected'], e['paid'], e['line_paid']),
                             (1, 1, 0, 0, 0))
        ds = self.build(run, rows)
        execution = evaluation.q_coverage(ds['audits'], run.partition)['execution']
        self.assertEqual((execution['observed_attempts'], execution['attempts_with_accepted_orders'],
                          execution['attempts_with_payments'], execution['no_accepted_difference_groups'],
                          execution['production_no_payment_difference_groups']), (2, 2, 0, 1, 1))
        self.assertEqual(data.validate(ds)['samples'], 0)
        # Without receipts the endings still count, but nothing shows what was compared.
        old = deepcopy(rows)
        for r in old:
            r.pop('execution')
        ds = self.build(run, old)
        result = evaluation.q_coverage(ds['audits'], run.partition)
        self.assertEqual([result['total'][k] for k in ('natural', 'labels', 'unverified_groups')], [2, 0, 1])
        self.assertEqual((result['execution']['status'], result['execution']['unknown_groups']),
                         ('partial', 1))

    def test_actual_paid_production_and_nonproduction_coverage(self):
        run = self.runner()
        active = intervene(run, 1, [12, 13])
        self.assertEqual([r['execution']['line_paid'] for r in active], [1, 1])
        self.assertEqual(execution_group(active, 0)['paid_variants'], 2)
        ds = self.build(run, active)
        effect = evaluation.q_coverage(ds['audits'], run.partition)['execution']
        self.assertEqual((effect['paid_lines'], effect['production_payment_difference_groups']), (2, 1))
        posture = intervene(run, 1, [10, 30])
        self.assertEqual([r['execution']['production'] for r in posture], [False, False])
        ds = self.build(run, posture)
        effect = evaluation.q_coverage(ds['audits'], run.partition)['execution']
        self.assertEqual((effect['nonproduction_groups'], effect['production_no_payment_difference_groups'],
                          effect['no_accepted_difference_groups']), (1, 0, 0))
        self.assertEqual(data.validate(ds)['samples'], 0)  # truly unresolved sibling, not payment gate

    def test_actual_engine_rejection_is_not_an_accepted_order_or_payment(self):
        from training.loop.runner import Binding
        from sim.model import Order

        class Locked:
            def __call__(self, view):
                producer = next(u.id for u in view.own if u.kind == 'range')
                # A wrong facility's knight request receives an actual engine
                # rejection; the independent legitimate attack can still win.
                return (Order(producer, 'train', item='knight'),)

        key = digest('public-locked-producer')
        run = micro(scenario(decisive=True), period=3, bindings={key: Binding(key, Locked)},
                    subject=dict(kind='base', scope='period', tactics=True, bottom=key))
        rows = intervene(run, 1, [10, 11])
        self.assertEqual([r['target'] for r in rows], ['win', 'win'])
        self.assertEqual([(r['execution']['submitted'], r['execution']['accepted'],
                           r['execution']['rejected'], r['execution']['paid']) for r in rows],
                         [(2, 1, 1, 0), (2, 1, 1, 0)])
        ds = self.build(run, rows)
        effect = evaluation.q_coverage(ds['audits'], run.partition)['execution']
        self.assertEqual((effect['submitted_commands'], effect['accepted_commands'],
                          effect['rejected_commands'], effect['paid_train_research']), (4, 2, 2, 0))
        self.assertEqual(data.validate(ds)['samples'], 0)

    def test_partial_window_and_malformed_execution_not_claimed(self):
        run = self.runner(decisive=False)
        rows = intervene(run, 1, [0, 1], until=1)
        self.assertTrue(all(not r['execution']['complete'] for r in rows))
        ds = self.build(run, rows)
        self.assertEqual(evaluation.q_coverage(ds['audits'], run.partition)['execution']['status'], 'partial')
        for mutation in (dict(accepted=999), dict(paid=True), dict(paid_digest='unverified'),
                         dict(line_paid=999), dict(stop=0), dict(production=True)):
            altered = deepcopy(ds)
            altered['audits'][0]['attempts'][0]['execution'].update(mutation)
            out = evaluation.q_coverage(altered['audits'], run.partition)
            self.assertEqual(out['unknown_reasons'], {'invalid-execution-evidence': 1})
            self.assertEqual(out['execution']['observed_groups'], 0)
            with self.assertRaisesRegex(ValueError, 'invalid-execution-evidence'):
                data.validate(altered)

    def test_clock_probe_reports_actual_window_instead_of_claiming_payment(self):
        run = self.runner()
        pool = SimpleNamespace(engine=ENGINE, identity=ENGINE)
        # Fix the actual clock's legal alternative selection for this public
        # micro test. Everything afterwards is the real runner and ledger.
        with patch.object(games, 'setup', return_value=(run, {})), \
                patch.object(games, '_alternatives', return_value=[10, 11]):
            result = games.play(pool, dict(seat=1, against=2, family=run.family, seed=run.seed,
                                           split=run.partition, salt=run.salt), tasks=['q'],
                                probes=[0], alternatives=2, source='synthetic')
        item = result['summary']['probes'][0]
        self.assertEqual((item['trigger'], item['status'], item['execution']['paid_variants']),
                         ('clock', 'branched', 1))
        ds = self.build(run, result['inputs']['q'][0])
        self.assertEqual(evaluation.q_coverage(ds['audits'], run.partition)['execution']
                         ['production_no_payment_difference_groups'], 1)
        self.assertEqual(data.validate(ds)['samples'], 0)
        a = ds['audits'][0]
        self.assertEqual(item['comparison'], a['comparison'])
        chunk = dict({k: a[k] for k in ('match', 'family', 'seed')}, groups=0,
                     stats=data.validate(ds), audits=ds['audits'])
        summary = result['summary']
        loop_support._check_endings([chunk], {summary['match']: summary}, run.partition,
                                    run.salt, max(a['legal'])+1)
        changed = deepcopy(summary)
        changed['probes'][0]['execution']['paid_variants'] = 2
        with self.assertRaisesRegex(ValueError, 'execution differs from its recorded probe'):
            loop_support._check_endings([chunk], {summary['match']: changed}, run.partition,
                                        run.salt, max(a['legal'])+1)


class SupportCoverageTests(unittest.TestCase):
    """The hand-written study of the support tests, with full audits in its Q indexes."""
    setUp, fill, head = (getattr(support.SupportTests, k) for k in ('setUp', 'fill', 'head'))

    def detailed(self, change=None):
        def edit(task, split, body):
            if task != 'q':
                return
            if change:
                change(split, body)
        return edit

    def test_each_partition_has_its_own_coverage(self):
        self.fill(edit=self.detailed(), ends=lambda j: ('win', 'unresolved') if support.order(j) == 0
                  else ('win', 'loss'))
        q = self.head('q')['coverage']
        self.assertEqual(sorted(q), ['dev', 'train'])
        for split, starts, families in (('train', 16, 4), ('dev', 8, 2)):
            total = q[split]['total']
            self.assertEqual((q[split]['status'], total['starts'], total['families'], total['censored_groups'],
                              total['labels'], total['attempted_share']),
                             ('complete', starts, families, 4, 2*starts-8, .5))

    def test_old_and_absent_indexes_are_unknown(self):
        def legacy(task, split, body):
            if task == 'q':
                for c in body['chunks']:
                    a = c['audits'][0]
                    c['audits'][0] = dict(match=a['match'], family=a['family'], censored=a['censored'],
                                          attempts=[dict(target=t['target']) for t in a['attempts']])
        self.fill(splits=('train',), edit=legacy)
        report = loop_support.report(self.home)
        q = report['heads']['q']['coverage']
        self.assertEqual((q['train']['status'], q['train']['unknown_starts']), ('partial', 16))
        self.assertIsNone(q['train']['total']['attempted_share'])
        self.assertEqual((q['dev']['status'], q['dev']['games'], q['dev']['total']['attempted']),
                         ('missing', None, None))
        self.assertNotIn('q', report['fit_heads'])

    def broken(self, change):
        self.fill(edit=self.detailed(lambda split, body: change(body) if split == 'train' else None))
        out = loop_support.report(self.home)
        self.assertEqual(out['heads']['q']['coverage']['train']['status'], 'invalid')
        self.assertIsNone(out['heads']['q']['coverage']['train']['total']['labels'])
        self.assertNotIn('q', out['fit_heads'])
        return out['errors']['train/q']

    def test_contradictory_siblings_invalidate_the_index(self):
        def change(body):
            trials = body['chunks'][0]['audits'][0]['attempts']
            trials[1]['final'] = trials[0]['final']
        self.assertIn('different-result-for-one-seat', self.broken(change))

    def test_a_branch_equal_to_its_parent_game_has_the_same_result(self):
        def change(body):
            results = archive.read(self.home/'reference'/'train'/'results.json.gz')
            parent, = [s for s in results if s['match'] == body['chunks'][0]['match']]
            for t in body['chunks'][0]['audits'][0]['attempts'][:1]:
                t.update(final=parent['hash'], target='draw')
        self.assertIn('contradictory terminal evidence', self.broken(change))

    def test_valid_branch_equal_to_its_own_parent_does_not_block_q(self):
        def change(split, body):
            results = archive.read(self.home/'reference'/split/'results.json.gz')
            parent, = [s for s in results if s['match'] == body['chunks'][0]['match']]
            a = body['chunks'][0]['audits'][0]
            trial, = [t for t in a['attempts'] if t['target'] == parent['subject']['target']]
            trial['final'] = parent['hash']
        self.fill(edit=self.detailed(change))
        report = loop_support.report(self.home)
        self.assertIn('q', report['fit_heads'])
        self.assertEqual(report['heads']['q']['coverage']['train']['consistency']['status'], 'consistent')

    def test_index_labels_must_match_the_attempts(self):
        def change(body):
            body['chunks'][0]['stats']['samples'] = 1
        self.assertIn('index labels disagree', self.broken(change))

    def test_cross_partition_conflict_or_alias_cannot_predict_q_ready(self):
        for other in ('same', 'opposite'):
            with self.subTest(other=other), TemporaryDirectory() as tmp:
                self.home = Path(tmp)/'study'
                archive.write(self.home/'protocol.json.gz', support.FROZEN)
                seen = {}
                def edit(task, split, body):
                    if task != 'q':
                        return
                    a = body['chunks'][0]['audits'][0]
                    if split == 'train':
                        seen['receipt'] = dict(a['attempts'][0])
                    if split == 'dev':
                        receipt = a['attempts'][0 if other == 'same' else 1]
                        receipt.update(final=seen['receipt']['final'], stop=seen['receipt']['stop'])
                self.fill(edit=edit)
                result = loop_support.report(self.home)
                self.assertNotIn('q', result['fit_heads'])
                self.assertEqual(result['heads']['q']['status'], 'invalid')
                reason = 'different-opening-for-one-recording' if other == 'same' else 'different-result-for-one-seat'
                for split in ('train', 'dev'):
                    self.assertIn(reason, result['errors'][split+'/q'])
                    self.assertIsNone(result['heads']['q']['coverage'][split]['total']['labels'])

    def test_bad_receipts_and_legacy_history_cannot_predict_q_ready(self):
        changes = dict(
            stop=lambda a: a['attempts'][0].update(stop=0),
            duplicate_order=lambda a: a['attempts'][1].update(order_digest=a['attempts'][0]['order_digest']),
            negative_action=lambda a: a['attempts'][0].update(action=-1),
            negative_seat=lambda a: a.update(seat=-1),
            no_delegate=lambda a: a.update(legal=[1, 2, 3]),
            missing_match=lambda a: a['attempts'][0].pop('match'),
            bad_attempts=lambda a: a.update(attempts=[None]),
            scalar_attempts=lambda a: a.update(attempts=3),
            bad_start=lambda a: a.update(start=[]),
            wrong_probe=lambda a: a.update(start=digest('unrecorded-probe')),
            legacy=lambda a: [a.pop(k) for k in ('start', 'seat', 'legal', 'tick', 'continuation')])
        for name, change in changes.items():
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                self.home = Path(tmp)/'study'
                archive.write(self.home/'protocol.json.gz', support.FROZEN)
                def edit(task, split, body):
                    if task == 'q' and split == 'train':
                        change(body['chunks'][0]['audits'][0])
                self.fill(edit=edit)
                report = loop_support.report(self.home)
                q = report['heads']['q']
                self.assertNotIn('q', report['fit_heads'])
                self.assertIn(q['status'], ('invalid', 'held'))
                coverage = q['coverage']['train']
                self.assertIn(coverage['status'], ('invalid', 'partial'))
                self.assertIsNone(coverage['total']['attempted_share'])
                self.assertIn('clone', report['fit_heads'])


if __name__ == '__main__':
    unittest.main()
