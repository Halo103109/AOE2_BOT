"""Stratified V diagnostics on hand-written endings and a constant, unfitted V. No match or fit."""
from copy import deepcopy
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, REFERENCE
from test_loop_credit import played
from test_loop_stages import weights
from training.loop import archive, data, evaluation, metrics, shards, value_strata
from training.loop.experiment import Experiment
from training.loop.predict import Frozen
from training.loop.protocol import OUTCOMES, digest
from training.loop.splits import partition

SALT = 'value-strata'
CASE = dict(name='duel', game=dict(teams=[None, None], limit_s=3), lineup=['@', '?'])
SPLITS = {s: [n for n in range(400) if partition(f'opening-{n}', SALT) == s] for s in ('train', 'dev', 'test')}
PRIOR = dict(schema='ab.loop.baseline.v1', features=list(evaluation.LINEAR), prior=[.25]*4,
             linear=[[0.]*4 for _ in range(len(evaluation.LINEAR)+1)],
             engine=ENGINE, salt=SALT, reference=REFERENCE)
GAINS = {'prior_brier', 'prior_log_loss', 'logistic_brier', 'logistic_log_loss'}


def model(**probs):
    """The same probabilities for every observation."""
    spec = weights(REFERENCE)
    spec['phases'] = ['clone', 'value']
    spec['tensors']['reference.2.bias'] = [log(max(probs.get(k, 0.), 1.e-30)) for k in OUTCOMES]
    return spec


HALF = model(win=.5, loss=.5)


def batch(ending, *, split='dev', openings=8, foes=('A', 'B'), mirrors=(False,), cases=(CASE,), steps=2):
    """(dataset, summaries). ending(opening index, foe, reverse) names the subject's result."""
    episodes, games = [], []
    for i, seed in enumerate(SPLITS[split][:openings]):
        for case in cases:
            for foe in foes:
                for reverse in mirrors:
                    end, family = ending(i, foe, reverse), f'opening-{seed}'
                    run = played(end, [0.]*steps, number=len(games), family=family, seed=seed, split=split)
                    episodes.append(data.episode(run, 1, 'value'))
                    games.append(dict(match=run.match, engine=ENGINE, source='synthetic', subject=dict(target=end),
                                      job=dict(case=case, opponent=foe, reverse=reverse, family=family, seed=seed,
                                               split=split, salt=SALT, seat=1, against=2)))
    ds = data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE, salt=SALT, split=split)
    return ds, games


def by_foe(i, foe, reverse):
    return 'win' if foe == 'A' else 'loss'


def report(ds, games=None, spec=HALF, **options):
    return evaluation.value_report(spec, ds, PRIOR, draws=100, games=games, **options)


class StrataTests(unittest.TestCase):
    def test_pooled_calibration_hides_an_opponent_gap(self):
        ds, games = batch(by_foe)
        out = report(ds, games, known=['A', 'B'])
        self.assertTrue(out['beats_both'])
        pooled = out['scores']['v']
        self.assertAlmostEqual(pooled['win_ece'], 0.)
        self.assertAlmostEqual(pooled['brier'], .5)
        self.assertAlmostEqual(pooled['log_loss'], log(2))
        self.assertAlmostEqual(out['gain']['prior_brier']['low'], .25)
        self.assertAlmostEqual(out['gain']['logistic_log_loss']['low'], log(2))
        s = out['strata']
        self.assertEqual((s['role'], s['split']), ('diagnostic-only', 'dev'))
        self.assertEqual(s['mapping'], dict(trajectories=16, mapped=16, unmapped={}))
        self.assertIsNone(s['unmapped'])
        for foe, label in (('A', 'win'), ('B', 'loss')):
            row = s['by_opponent'][foe]
            self.assertEqual((row['families'], row['games'], row['decisions']), (8, 8, 16))
            self.assertEqual(row['support'][label], dict(games=8, families=8))
            self.assertAlmostEqual(row['reliability']['win']['ece'], .5)
            self.assertAlmostEqual(row['reliability']['loss']['ece'], .5)
            self.assertAlmostEqual(row['brier'], .5)
            self.assertEqual((row['comparison']['status'], set(row['comparison']['gain'])), ('compared', GAINS))
            self.assertAlmostEqual(row['comparison']['gain']['prior_brier']['low'], .25)
        # Each opening met both opponents, so neither the case nor the opening shows the gap.
        self.assertAlmostEqual(s['by_case']['duel']['reliability']['win']['ece'], 0.)
        self.assertAlmostEqual(s['by_opening'][ds['rows'][0]['family']]['reliability']['win']['ece'], 0.)
        self.assertEqual(set(s['by_matchup']), {'duel/A', 'duel/B'})

    def test_an_ordinary_mixture_is_not_flagged(self):
        ds, games = batch(lambda i, foe, reverse: ('win', 'loss')[(i+(foe == 'B')) % 2])
        s = report(ds, games)['strata']
        for foe in 'AB':
            self.assertAlmostEqual(s['by_opponent'][foe]['reliability']['win']['ece'], 0.)
        # A gap is described, never turned into a hold or an eligibility decision.
        gap = report(*batch(by_foe))['strata']
        self.assertEqual(set(gap), set(s))
        self.assertTrue({'hold', 'eligible', 'reasons'}.isdisjoint(gap))

    def test_mirrors_stay_one_opening(self):
        ds, games = batch(lambda i, foe, reverse: 'win' if reverse else 'loss', foes=('A',), mirrors=(False, True))
        s = report(ds, games)['strata']
        row = s['by_opponent']['A']
        self.assertEqual((row['families'], row['games']), (8, 16))
        self.assertEqual((row['support']['win'], row['support']['loss']), (dict(games=8, families=8),)*2)
        self.assertAlmostEqual(row['reliability']['win']['ece'], 0.)
        self.assertEqual(set(s['by_side']), {'original', 'mirrored'})
        for side in s['by_side'].values():
            self.assertEqual((side['families'], side['games']), (8, 8))
            self.assertAlmostEqual(side['reliability']['win']['ece'], .5)

    def test_unequal_openings_and_empty_classes(self):
        # Opening 0 has two games against A, the others one. Each opening keeps one vote.
        ds, games = batch(lambda i, foe, reverse: 'win' if i == 0 else 'loss', foes=('A',), mirrors=(False, True))
        keep = {g['match'] for g in games if not g['job']['reverse'] or g['job']['seed'] == SPLITS['dev'][0]}
        episodes = [([r for r in ds['rows'] if r['match'] == a['match']], a)
                    for a in ds['audits'] if a['match'] in keep]
        ds = data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE, salt=SALT, split='dev')
        row = report(ds, games)['strata']['by_opponent']['A']
        self.assertEqual((row['families'], row['games'], row['support']['win']), (8, 9, dict(games=2, families=1)))
        self.assertAlmostEqual(row['win_bounds'][0], 1/8)
        self.assertAlmostEqual(row['reliability']['win']['ece'], 3/8)
        self.assertEqual(row['support']['draw'], dict(games=0, families=0))
        self.assertEqual(set(row['reliability']), set(OUTCOMES))
        # Probability on a class that never occurred is still an error of that class.
        drawn = report(ds, games, model(win=.5, draw=.25, loss=.25))['strata']['by_opponent']['A']
        self.assertAlmostEqual(drawn['reliability']['draw']['ece'], .25)

    def test_every_class_matches_the_existing_win_bins(self):
        rows = [dict(family=f'f{i%5}', weight=1.+i % 3, target=OUTCOMES[i % 4],
                     probs=[i/40, 1-i/40, 0., 0.]) for i in range(41)]
        old, new = metrics.outcomes(rows), metrics.reliability(rows)
        filled = [b for b in old['bins'] if b['weight']]
        self.assertEqual(len(new['win']['bins']), len(filled))
        for a, b in zip(filled, new['win']['bins'], strict=True):
            self.assertEqual((a['n'], a['families']), (b['n'], b['families']))
            for k in ('weight', 'predicted', 'observed'):
                self.assertAlmostEqual(a[k], b[k])
        for c in new.values():
            self.assertAlmostEqual(sum(b['weight'] for b in c['bins']), 1.)

    def test_few_openings_have_no_interval(self):
        ds, games = batch(by_foe, openings=value_strata.MIN_FAMILIES-1, mirrors=(False, True))
        out = report(ds, games)
        self.assertEqual(out['strata']['by_opponent']['A']['games'], 14)
        for table in ('by_opponent', 'by_case', 'by_side', 'by_opening'):
            for row in out['strata'][table].values():
                self.assertEqual(row['comparison'], dict(status='insufficient-families', gain=None))
        # The existing report keeps its own rule.
        self.assertTrue(out['beats_both'])

    def test_unresolved_stays_its_own_label(self):
        ds, games = batch(lambda i, foe, reverse: 'unresolved' if foe == 'B' and i < 4 else 'win')
        out = report(ds, games)
        a, b = (out['strata']['by_opponent'][k] for k in 'AB')
        self.assertEqual((a['unresolved_rate'], a['support']['unresolved']['games']), (0., 0))
        self.assertAlmostEqual(b['unresolved_rate'], .5)
        self.assertEqual(b['support']['unresolved'], dict(games=4, families=4))
        self.assertEqual(b['support']['draw']['games'], 0)
        self.assertEqual([round(v, 9) for v in b['win_bounds']], [.5, 1.])
        self.assertAlmostEqual(b['reliability']['unresolved']['ece'], .5)
        self.assertEqual(out['counts']['censored'], 4)

    def test_unseen_opponents_are_named_not_inferred(self):
        ds, games = batch(by_foe, split='test', foes=('A', 'C'))
        s = report(ds, games, known=['A', 'B'])['strata']
        self.assertEqual({k: v['seen_in_training'] for k, v in s['by_opponent'].items()}, dict(A=True, C=False))
        s = report(ds, games)['strata']
        self.assertEqual({v['seen_in_training'] for v in s['by_opponent'].values()}, {None})


class MappingTests(unittest.TestCase):
    def test_no_metadata_is_unknown_and_changes_nothing_else(self):
        ds, games = batch(by_foe)
        before, saved = digest(ds), deepcopy(games)
        full, bare = report(ds, games), report(ds)
        self.assertEqual((digest(ds), games), (before, saved))
        s = bare['strata']
        self.assertEqual(s['mapping'], dict(trajectories=16, mapped=0, unmapped={'no-results': 16}))
        self.assertEqual((s['by_opponent'], s['by_case'], s['by_matchup'], s['by_side']), ({},)*4)
        self.assertEqual((s['unmapped']['games'], len(s['by_opening'])), (16, 8))
        for out in (full, bare):
            out.pop('strata')
        self.assertEqual(full, bare)

    def test_unreliable_jobs_are_never_guessed(self):
        ds, games = batch(by_foe)

        def edit(k, change):
            def apply(rows):
                change(rows[k])
            return apply
        changes = {
            'missing-game': lambda rows: rows.pop(0),
            'repeated-game': lambda rows: rows.append(deepcopy(rows[0])),
        }
        for name, change in dict(
                family=lambda g: g['job'].update(family='opening-1'), seed=lambda g: g['job'].update(seed=1),
                split=lambda g: g['job'].update(split='test'), salt=lambda g: g['job'].update(salt='other'),
                seat=lambda g: g['job'].update(seat=2), source=lambda g: g.update(source='sim'),
                engine=lambda g: g.update(engine=digest('other')), target=lambda g: g['subject'].update(target='draw'),
                reverse=lambda g: g['job'].update(reverse=None), opponent=lambda g: g['job'].pop('opponent'),
                case=lambda g: g['job'].update(case=None), job=lambda g: g.pop('job')).items():
            changes['conflicting-game/'+name] = edit(0, change)
        for name, change in changes.items():
            with self.subTest(name):
                rows = deepcopy(games)
                change(rows)
                s = report(ds, rows)['strata']
                self.assertEqual(s['mapping'], dict(trajectories=16, mapped=15, unmapped={name.split('/')[0]: 1}))
                self.assertEqual((s['by_opponent']['A']['games'], s['by_opponent']['B']['games']), (7, 8))
                self.assertEqual((s['unmapped']['games'], s['unmapped']['support']['win']['games']), (1, 1))

    def test_other_partitions_never_mix(self):
        ds, games = batch(by_foe)
        _, other = batch(by_foe, split='test', foes=('C',))
        # Results of another partition cannot add a group or a game.
        fresh = [dict(g, match=digest(['test', g['match']])) for g in other]
        self.assertEqual(report(ds, games+fresh)['strata'], report(ds, games)['strata'])
        train, rows = batch(by_foe, split='train')
        with self.assertRaisesRegex(ValueError, 'partition'):
            report(train, rows)
        with self.assertRaisesRegex(ValueError, 'held partition'):
            value_strata.report([{}], train, rows)

    def test_group_names_never_reach_the_model(self):
        ds, games = batch(by_foe)
        seen = []
        infer = Frozen.infer

        def spy(self, x, mask, *, state=None):
            seen.append(digest([x, mask, state]))
            return infer(self, x, mask, state=state)
        with patch.object(Frozen, 'infer', spy):
            report(ds, games, known=['A'])
        self.assertEqual(seen, [digest([r['x'], r['mask'], r['state']]) for r in ds['rows']])
        self.assertTrue({'opponent', 'case', 'reverse', 'job'}.isdisjoint(ds['rows'][0]))


class Stub(Experiment):
    """Real reports and archive. Partitions are published by hand."""
    def __init__(self, folder):
        limits = SimpleNamespace(draws=100)
        study = SimpleNamespace(id=digest('study'), reference=REFERENCE, engine=ENGINE, limits=limits,
                                config=dict(name='synthetic', known=['A', 'B'],
                                            settings=dict(economy_s=3, period=15)),
                                seeds={k: v[:8] for k, v in SPLITS.items()}, population=lambda split: dict(split=split))
        super().__init__(study, folder)

    def publish(self, split, **options):
        ds, games = batch(by_foe, split=split, **options)
        root = self.home/'reference'/split
        archive.write(root/'results.json.gz', games)
        chunks = []
        for a in ds['audits']:
            rows = [r for r in ds['rows'] if r['match'] == a['match']]
            part = data.dataset('value', episodes=[(rows, a)], reference=REFERENCE, engine=ENGINE,
                                salt=SALT, split=split)
            key = archive.write(root/'datasets'/'value'/f'{digest(part)}.json.gz', part)
            chunks.append(dict({k: a[k] for k in ('family', 'match', 'seed', 'split', 'source')}, key=key,
                               groups=1, stats=data.validate(part), audits=part['audits']))
        archive.write(root/'datasets'/'value'/'index.json.gz', dict(
            schema=shards.SCHEMA, task='value', reference=REFERENCE, engine=ENGINE, split=split, salt=SALT,
            behavior=None, chunks=chunks, untriggered=[], results=digest(games)))

    def _dataset(self, split, task):
        return shards.open_index(self.home/'reference'/split/'datasets'/'value')


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ex = Stub(Path(folder.name))

    def test_development_assessment_reads_its_own_results(self):
        self.ex.publish('dev')
        with patch.object(self.ex, '_fit', return_value=dict(model=HALF)), \
                patch.object(self.ex, '_value_artifacts', return_value=(HALF, PRIOR)):
            groups = [None, self.ex._dataset('dev', 'value'), None]
            key = self.ex._fit_head('value', groups)
            self.assertEqual(self.ex._fit_head('value', groups), key)
        saved = archive.read(self.ex.home/'heads'/'value'/'assessment.json.gz')
        s = saved['strata']
        self.assertEqual((saved['model'], s['split'], s['mapping']['mapped']), (key, 'dev', 16))
        self.assertAlmostEqual(s['by_opponent']['A']['reliability']['win']['ece'], .5)
        self.assertTrue(s['by_opponent']['A']['seen_in_training'])
        self.assertFalse((self.ex.home/'reference'/'test').exists())

    def test_changed_results_are_refused(self):
        self.ex.publish('dev')
        path = self.ex.home/'reference'/'dev'/'results.json.gz'
        rows = archive.read(path)
        rows[0]['job']['opponent'] = 'B'
        path.unlink()
        archive.write(path, rows)
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.ex._value_report(HALF, self.ex._dataset('dev', 'value'), PRIOR)

    def test_frozen_test_reports_only_its_partition(self):
        self.ex.publish('train')
        self.ex.publish('dev')
        self.ex.publish('test', foes=('A', 'C'))
        train = self.ex._dataset('train', 'value')
        archive.write(self.ex.home/'heads'/'value'/'baselines.json.gz', dict(PRIOR, train=shards.dataset_id(train)))
        with patch.object(evaluation, 'policy_report', return_value='pi') as pi, \
                patch.object(evaluation, 'q_report', return_value='q') as q:
            held = self.ex._assess(HALF, 'test', self.ex.home/'validation'/'held.json.gz')
        self.assertEqual((held['clone'], held['q'], pi.call_count, q.call_count), ('pi', 'q', 1, 1))
        s = held['value']['strata']
        self.assertEqual((s['split'], s['mapping']['trajectories']), ('test', 16))
        self.assertEqual({k: v['seen_in_training'] for k, v in s['by_opponent'].items()}, dict(A=True, C=False))
        self.assertEqual(set(s['by_opening']), {f'opening-{n}' for n in SPLITS['test'][:8]})

    def test_unqualified_opponents_still_keep_the_test_closed(self):
        with patch.object(self.ex, 'freeze'), \
                patch.object(self.ex, '_qualified', return_value=dict(records=[dict(strong=False)])), \
                patch.object(self.ex, '_reference', side_effect=AssertionError('test opened')), \
                patch.object(self.ex, '_value_report', side_effect=AssertionError('test reported')):
            with self.assertRaisesRegex(ValueError, 'unqualified'):
                self.ex.assess()
        self.assertFalse((self.ex.home/'validation').exists())


if __name__ == '__main__':
    unittest.main()
