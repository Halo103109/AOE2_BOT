"""Stratified V diagnostics on hand-written endings and a constant, unfitted V. No match or fit."""
from copy import deepcopy
from math import log
from importlib.util import find_spec
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from loop_cases import ENGINE, REFERENCE, SIM, simulator_available
from test_loop_credit import played
from test_loop_stages import weights
from training.loop import archive, data, evaluation, games as game_api, metrics, shards, value_strata
from training.loop.experiment import Experiment
from training.loop.observation import FIELDS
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


def batch(ending, *, split='dev', openings=8, foes=('A', 'B'), mirrors=(False,), cases=(CASE,),
          steps=2, seat_ending=None):
    """(dataset, summaries). ending(opening index, foe, reverse) names the subject's result."""
    episodes, games = [], []
    for i, seed in enumerate(SPLITS[split][:openings]):
        for case in cases:
            for row in game_api.layouts(case):
                seat, against = 1+row.index('@'), 1+row.index('?')
                for foe in foes:
                    for reverse in mirrors:
                        end = ending(i, foe, reverse) if seat_ending is None else seat_ending(i, foe, reverse, seat)
                        family = f'opening-{seed}'
                        run = played(end, [0.]*steps, number=len(games), family=family, seed=seed, split=split)
                        run.players = {seat: run.players[1]}
                        for r in run.decisions:
                            r['seat'] = seat
                        episodes.append(data.episode(run, seat, 'value'))
                        games.append(dict(match=run.match, engine=ENGINE, source='synthetic', subject=dict(target=end),
                                          job=dict(case=case, opponent=foe, reverse=reverse, family=family, seed=seed,
                                                   split=split, salt=SALT, seat=seat, against=against)))
    ds = data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE, salt=SALT, split=split)
    return ds, games


def by_foe(i, foe, reverse):
    return 'win' if foe == 'A' else 'loss'


def report(ds, games=None, spec=HALF, **options):
    # Hand-written math fixtures supply their own explicit, synthetic-only
    # attribution for testing the diagnostics. The production evaluator does
    # NOT infer opponent identity merely from caller-supplied summaries.
    if games is not None and not isinstance(ds, shards.DiskData):
        where, reasons, invalid = value_strata.locate(ds, games)
        games = value_strata.Attribution(shards.dataset_id(ds), where, reasons, invalid, 'synthetic-fixture')
    return evaluation.value_report(spec, ds, PRIOR, draws=100, games=games, **options)


class StrataTests(unittest.TestCase):
    def test_variable_length_games_have_a_separate_equal_game_phase_view(self):
        for long_target in ('loss', 'unresolved'):
            with self.subTest(long_target=long_target):
                episodes = []
                for seed in SPLITS['dev'][:8]:
                    for n, label in ((14, 'win'), (48, long_target)):
                        run = played(label, [0.]*n, number=len(episodes), family=f'opening-{seed}',
                                     seed=seed, split='dev')
                        run.session.tick = n*300
                        for i, row in enumerate(run.decisions):
                            row['tick'] = i*300
                            row['x'] = list(row['x'])
                            row['x'][-len(FIELDS)+FIELDS.index('minutes')] = i*2.5/60
                        episodes.append(data.episode(run, 1, 'value'))
                ds = data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE,
                                  salt=SALT, split='dev')
                before = digest(ds)
                first = [row for row in ds['rows'] if row['tick'] == 0]
                self.assertEqual(len({digest([r['x'], r['state']]) for r in first}), 1)
                self.assertAlmostEqual(sum(r['weight'] for r in first if r['target'] == 'win')/
                                       sum(r['weight'] for r in first), 48/62)
                out = report(ds, spec=model(**{'win': .5, long_target: .5}))
                self.assertAlmostEqual(out['scores']['v']['win_ece'], 0.)
                self.assertGreater(out['by_phase']['early']['win_ece'], .2)
                balanced = out['strata']['phase_equal']
                self.assertEqual(balanced['role'], 'diagnostic-only')
                self.assertEqual(balanced['population']['games'], 16)
                begin = balanced['first_observed']['summary']
                self.assertAlmostEqual(begin['win_bounds'][0], .5)
                self.assertAlmostEqual(begin['reliability']['win']['ece'], 0.)
                for phase in balanced['by_phase'].values():
                    self.assertEqual(phase['coverage']['observed']['games'], 16)
                    self.assertAlmostEqual(phase['summary']['win_bounds'][0], .5)
                    self.assertAlmostEqual(phase['summary']['reliability']['win']['ece'], 0.)
                self.assertEqual(digest(ds), before)

    def test_unobserved_late_states_are_absent_not_invented(self):
        episodes = []
        for seed in SPLITS['dev'][:8]:
            for n, label in ((2, 'win'), (14, 'loss')):
                run = played(label, [0.]*n, number=len(episodes), family=f'opening-{seed}',
                             seed=seed, split='dev')
                run.session.tick = n*300
                for i, row in enumerate(run.decisions):
                    row['tick'] = i*300
                    row['x'] = list(row['x'])
                    row['x'][-len(FIELDS)+FIELDS.index('minutes')] = i*2.5/60
                episodes.append(data.episode(run, 1, 'value'))
        ds = data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE,
                          salt=SALT, split='dev')
        late = report(ds)['strata']['phase_equal']['by_phase']['late']
        self.assertEqual((late['coverage']['observed']['games'], late['coverage']['absent']['games']),
                         (8, 8))
        self.assertEqual(late['summary']['support']['win']['games'], 0)
        self.assertEqual(late['summary']['win_bounds'], [0., 0.])
        tiny = report(*batch(by_foe, openings=2))['strata']['phase_equal']['by_phase']['late']
        self.assertIsNone(tiny['summary'])
        self.assertEqual(tiny['coverage']['observed']['decisions'], 0)

    def test_ece_interval_uses_independent_family_clusters_not_mirror_count(self):
        ending = lambda i, foe, reverse: 'win' if i < 4 else 'loss'
        ds, games = batch(ending, foes=('A',))
        single = report(ds, games)['strata']['reliability']['win']
        repeated = report(*batch(ending, foes=('A',), mirrors=(False, True)))['strata']['reliability']['win']
        self.assertAlmostEqual(single['ece'], 0.)
        self.assertEqual(single['support_status'], 'estimated')
        self.assertEqual(single['interval']['families'], 8)
        self.assertEqual(single['interval']['unit'], 'opening-family')
        self.assertGreater(single['interval']['high'], 0.)
        self.assertEqual((single['support_families'], single['observed_label_families']), (8, 4))
        targets = {r['family']: int(r['target'] == 'win') for r in ds['rows']}
        rng, ordered = Random(17), [targets[k] for k in sorted(targets)]
        exact = sorted(abs(sum(rng.choices(ordered, k=8))/8-.5) for _ in range(100))
        self.assertAlmostEqual(single['interval']['low'], exact[2])
        self.assertAlmostEqual(single['interval']['high'], exact[97])
        self.assertAlmostEqual(single['interval']['low'], repeated['interval']['low'])
        self.assertAlmostEqual(single['interval']['high'], repeated['interval']['high'])
        sparse = report(*batch(ending, openings=1, foes=('A',),
                               mirrors=(False, True)))['strata']
        for group in (sparse['reliability'], *[g['reliability'] for g in sparse['by_opening'].values()]):
            self.assertEqual(group['win']['support_status'], 'insufficient-families')
            self.assertIsNone(group['win']['interval'])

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
    def test_raw_even_synthetic_in_memory_claims_are_not_archive_proof(self):
        ds, games = batch(by_foe)
        out = evaluation.value_report(HALF, ds, PRIOR, draws=100, games=games)
        self.assertEqual(out['strata']['mapping'], dict(trajectories=16, mapped=0, unmapped={'unverified-results': 16}))
        self.assertEqual(out['strata']['by_opponent'], {})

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

    def test_malformed_unrelated_claims_do_not_crash_or_change_pooled_report(self):
        ds, games = batch(by_foe)
        original = report(ds, games)
        actual = report(ds, games+[None, [], {'match': None}, {'match': []}, {'match': 'not-a-digest'}])
        self.assertEqual(actual['strata']['mapping']['invalid_records'], {'invalid-summary': 2, 'invalid-match': 3})
        self.assertEqual(actual['strata']['mapping']['mapped'], 16)
        for key in ('scores', 'gain', 'beats_both', 'by_phase', 'counts'):
            self.assertEqual(actual[key], original[key])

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


class CalibrationTests(unittest.TestCase):
    def dataset(self, targets):
        seeds = [i for i in range(400) if partition(f'opening-{i}', SALT) == 'calibration']
        episodes = [data.episode(played(target, [0.], number=i, seed=seed,
                     family=f'opening-{seed}', split='calibration'), 1, 'value')
                    for i, (target, seed) in enumerate(zip(targets, seeds))]
        return data.dataset('value', episodes=episodes, reference=REFERENCE, engine=ENGINE,
                            salt=SALT, split='calibration')

    def check_calibration(self, spec, ds, temperature, boundary):
        counts = data.validate(ds)
        # These are intentionally synthetic. The real source gate rejects
        # them; only test numerical calibration after the audited guard.
        with self.assertRaisesRegex(ValueError, 'raw V'):
            evaluation.calibrate(spec, ds)
        with patch.object(evaluation, '_check', return_value=dict(counts, source='sim')):
            new, record = evaluation.calibrate(spec, ds)
            evaluation.check_cached_temperature(spec, ds, new['temperature'])
            self.assertEqual((new['temperature'], record['boundary']), (temperature, boundary))
            with self.assertRaisesRegex(ValueError, 'raw V'):
                evaluation.calibrate(new, ds)
        self.assertEqual(set(new), set(spec))
        self.assertEqual({k:v for k,v in new.items() if k != 'temperature'},
                         {k:v for k,v in spec.items() if k != 'temperature'})
        scorer = Frozen(new)
        expected = []
        for row in ds['rows']:
            p = scorer.infer(row['x'], row['mask'], state=row['state'])['v']
            expected.append(row['weight']*evaluation._loss(p, row['target'])['log_loss'])
        self.assertAlmostEqual(record['after'], sum(expected)/len(expected), places=7)
        return new, scorer

    def test_summary_extreme_logits_match_deployed_temperature_and_bounds(self):
        ds = self.dataset(['win', 'loss'])
        spec = deepcopy(HALF)
        spec['tensors']['reference.2.bias'] = [200., -200., 0., -200.]
        new, scorer = self.check_calibration(spec, ds, 8., 'upper')
        row = ds['rows'][0]
        probs = scorer.infer(row['x'], row['mask'], state=row['state'])['v']
        self.assertAlmostEqual(probs[2], 1.3887943864771146e-11, places=19)
        raw = Frozen(spec)
        self.assertEqual(raw.value_probabilities(raw.value_logits([row]), 8.)[0], probs)
        weak = deepcopy(spec)
        weak['tensors']['reference.2.bias'] = [.01, 0., 0., 0.]
        self.check_calibration(weak, self.dataset(['win','win']), .125, 'lower')
        held, _ = batch(by_foe)
        with self.assertRaisesRegex(ValueError, 'partition'):
            evaluation.calibrate(spec, held)

    @unittest.skipUnless(find_spec('torch'), 'install CPU torch for structured scoring')
    def test_structured_extreme_logits_same_float_precision_as_deployment(self):
        import torch
        from training.loop.rich import Structured, vocabulary
        ds = self.dataset(['win', 'loss'])
        net = Structured(8, vocabulary(ds['rows']), seed=7)
        with torch.no_grad():
            net.reference.outcomes.weight.zero_()
            net.reference.outcomes.bias.copy_(torch.tensor([200., -200., 0., -200.]))
        spec = net.export(REFERENCE, phases=['value'])
        _, scorer = self.check_calibration(spec, ds, 8., 'upper')
        row = ds['rows'][0]
        probs = scorer.infer(row['x'], row['mask'], state=row['state'])['v']
        raw = Frozen(spec)
        self.assertEqual(raw.value_probabilities(raw.value_logits([row]), 8.)[0], probs)
        self.assertAlmostEqual(probs[2], 1.3887943864771146e-11, places=17)

    @unittest.skipUnless(find_spec('torch'), 'install CPU torch for structured scoring')
    def test_structured_temperature_overflow_never_wins_the_grid(self):
        import torch
        from training.loop.rich import Structured, vocabulary
        ds = self.dataset(['loss', 'win'])
        # Two legal public synthetic observations. One has a nonzero context
        # coordinate. Make the reference head's finite logits differ by a
        # large amount without fitting a model or fabricating predictions.
        ds['rows'][0]['state']['tables']['context'][0][0][0] = 1.
        counts = data.validate(ds)
        net = Structured(8, vocabulary(ds['rows']), seed=7)
        with torch.no_grad():
            for p in net.reference.parameters():
                p.zero_()
            enc = net.reference.encode
            enc.projections['context'][0].weight[0, 0] = 1.
            enc.projections['context'][2].weight[0, 0] = 1.
            enc.fuse[0].weight[0, 0] = 1.
            enc.fuse[1].weight.fill_(1.)
            enc.fuse[3].weight[0, 0] = 1.
            enc.fuse[4].weight.fill_(1.)
            net.reference.outcomes.weight[0, 0] = 5.e37
            net.reference.outcomes.bias[0] = .1
        spec = net.export(REFERENCE, phases=['value'])
        scorer = Frozen(spec)
        logits = scorer.value_logits(ds['rows'])
        self.assertTrue(bool(torch.isfinite(logits).all()))
        self.assertGreater(float(logits[0, 0]), 1.e38)
        self.assertAlmostEqual(float(logits[1, 0]), .1)
        self.assertFalse(evaluation.valid_probabilities(scorer.value_probabilities(logits, .125)[0], 4))
        with self.assertRaisesRegex(ValueError, 'non-finite structured inference'):
            Frozen(dict(spec, temperature=.125)).many(ds['rows'])
        with patch.object(evaluation, '_check', return_value=dict(counts, source='sim')):
            new, record = evaluation.calibrate(spec, ds)
            evaluation.check_cached_temperature(spec, ds, new['temperature'])
            with self.assertRaisesRegex(ValueError, 'cached V temperature'):
                evaluation.check_cached_temperature(spec, ds, .125)
        valid = [t for t in evaluation.TEMPERATURES if all(
                 evaluation.valid_probabilities(p, 4) for p in scorer.value_probabilities(logits, t))]
        self.assertEqual(record['selected_from'], list(evaluation.TEMPERATURES))
        self.assertEqual(record['invalid_temperatures'], sorted(set(evaluation.TEMPERATURES)-set(valid)))
        # On this fixture the best valid temperature is the smallest valid
        # grid point; the former implementation selected the invalid .125.
        self.assertEqual(new['temperature'], min(valid))
        deployed = Frozen(new).many(ds['rows'])
        expected = sum(r['weight']*evaluation._loss(z['v'], r['target'])['log_loss']
                       for r, z in zip(ds['rows'], deployed, strict=True))/len(deployed)
        self.assertAlmostEqual(record['after'], expected, places=7)
        self.assertEqual(record['boundary'], None)

        # The actual Experiment resume entry point must refuse a previously
        # sealed invalid temperature; never replace it or reselect using dev.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_train, _ = batch(by_foe, split='train', openings=1)
            ref = dict(PRIOR, train=shards.dataset_id(fake_train))
            archive.write(root/'baselines.json.gz', ref)
            archive.write(root/'calibration.json.gz', record)
            ex = SimpleNamespace(study=SimpleNamespace(reference=REFERENCE))
            with patch.object(evaluation, '_check', return_value=dict(counts, source='sim')), \
                    patch.object(evaluation, 'calibrate', side_effect=AssertionError('fit again')):
                restored, _ = Experiment._value_artifacts(ex, root, spec, fake_train, ds)
                self.assertEqual(restored['temperature'], new['temperature'])
                self.assertEqual(archive.read(root/'calibration.json.gz'), record)
                (root/'calibration.json.gz').unlink()  # construct the old, invalid test artifact
                archive.write(root/'calibration.json.gz', dict(record, temperature=.125))
                with self.assertRaisesRegex(ValueError, 'cached V temperature'):
                    Experiment._value_artifacts(ex, root, spec, fake_train, ds)
            self.assertEqual(archive.read(root/'calibration.json.gz')['temperature'], .125)

    def test_raw_temperature_invalid_distribution_fails_closed(self):
        ds = self.dataset(['win', 'loss'])
        counts = data.validate(ds)
        original = Frozen(HALF).value_probabilities
        for bad in ([float('nan')]*4, [0.]*4, [1.000001, 0., 0., 0.],
                    [.5, .5, .5, 0.], [True, 0., 0., 0.]):
            def predict(logits, temperature):
                return [bad]*len(logits) if temperature == 1. else original(logits, temperature)
            with self.subTest(bad=bad), patch.object(evaluation, '_check', return_value=dict(counts, source='sim')), \
                    patch.object(Frozen, 'value_probabilities', staticmethod(predict)):
                with self.assertRaisesRegex(ValueError, 'raw V temperature'):
                    evaluation.calibrate(HALF, ds)

    def test_sim_probe_missing_modules_only_and_does_not_hide_broken_import(self):
        for missing in ('sim', 'sim.rules', 'sim.session'):
            with self.subTest(missing=missing), patch('loop_cases.find_spec',
                side_effect=lambda name: None if name == missing else object()):
                self.assertFalse(simulator_available())
        with patch('loop_cases.find_spec', return_value=object()):
            self.assertTrue(simulator_available())
        def broken(name):
            if name == 'sim.rules':
                raise ImportError('actual module initialization failed')
            return object()
        with patch('loop_cases.find_spec', side_effect=broken), self.assertRaisesRegex(ImportError, 'failed'):
            simulator_available()


class Stub(Experiment):
    """Real schedule, archive, sharding and V dataset checks; game play is hand-written synthetic."""
    def __init__(self, folder):
        limits = SimpleNamespace(draws=100)
        self.jobs = {}
        self.fixture_pool = SimpleNamespace(identity=digest('pool'), engine=ENGINE, hosts={},
                                            entries={k: {} for k in ('rule', 'A', 'B', 'C')})
        study = SimpleNamespace(id=digest('study'), reference=REFERENCE, engine=ENGINE, limits=limits,
                                config=dict(name='synthetic', salt=SALT, known=['A', 'B'],
                                            settings=dict(economy_s=3, period=15)),
                                seeds={k: v[:8] for k, v in SPLITS.items()}, population=lambda split: dict(split=split),
                                pool=lambda: self.fixture_pool, reference_jobs=lambda split: self.jobs[split])
        super().__init__(study, folder)

    def publish(self, split, *, ending=by_foe, seat_ending=None, **options):
        ds, fixtures = batch(ending, split=split, seat_ending=seat_ending, **options)
        root = self.home/'reference'/split
        jobs = self.jobs[split] = list(game_api.schedule(options.get('cases', (CASE,)),
            SPLITS[split][:options.get('openings', 8)], ['rule'], options.get('foes', ('A', 'B')),
            salt=SALT, split=split, stage='reference', mirrors=options.get('mirrors', (False,))))
        by_match = {a['match']: ([r for r in ds['rows'] if r['match'] == a['match']], a) for a in ds['audits']}

        def fake_play(pool, job, **settings):
            sample, = (g for g in fixtures if all(g['job'][k] == job[k]
                for k in ('case', 'seed', 'opponent', 'reverse', 'seat', 'split')))
            match, target = sample['match'], sample['subject']['target']
            evidence = dict(match=match)
            winner = job['seat'] if target == 'win' else job['against']
            teams = job['case']['game']['teams']
            side = teams[winner-1]
            winners = [winner] if side is None else [i+1 for i, k in enumerate(teams) if k == side]
            summary = dict(sample, job=job, pool=pool.identity, hash=digest([job, 'final']), seconds=30,
                           status='win', winners=winners, ending='conquest',
                           probes=[], evidence=digest(evidence),
                           opponent=dict(target='loss' if target == 'win' else 'win'))
            return dict(summary=summary, inputs=dict(value=[by_match[match]]), evidence=evidence)

        with patch.object(archive, 'play', fake_play):
            results = archive.collect(root, self.fixture_pool, jobs, tasks=['value'])
        shards.build(root, 'value', results, reference=REFERENCE, engine=ENGINE, split=split, salt=SALT)
        return results

    def _dataset(self, split, task):
        if task == 'value':
            return super()._dataset(split, task)
        # Other heads are mocked only in the assessment-plumbing test below.
        return shards.open_index(self.home/'reference'/split/'datasets'/'value')


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ex = Stub(Path(folder.name))

    def test_verified_matchup_by_side_exposes_canceling_marginal_errors(self):
        self.ex.publish('dev', mirrors=(False, True),
                        ending=lambda i, foe, reverse: 'win' if (foe == 'A') != reverse else 'loss')
        ds = self.ex._dataset('dev', 'value')
        out = self.ex._value_report(HALF, ds, PRIOR)
        s = out['strata']
        self.assertEqual(s['mapping'], dict(trajectories=32, mapped=32, unmapped={}))
        self.assertEqual(s['mapping_evidence'], 'verified-archive')
        self.assertTrue(out['beats_both'])
        self.assertAlmostEqual(out['scores']['v']['win_ece'], 0.)
        for table in ('by_opponent', 'by_case', 'by_matchup', 'by_side', 'by_opening'):
            for row in s[table].values():
                self.assertAlmostEqual(row['reliability']['win']['ece'], 0.)
        self.assertEqual(set(s['by_matchup_side']), {f'duel/{foe}/{side}' for foe in ('A','B')
                                                    for side in ('original','mirrored')})
        for row in s['by_matchup_side'].values():
            self.assertEqual((row['families'], row['games']), (8, 8))
            self.assertAlmostEqual(row['reliability']['win']['ece'], .5)
            self.assertEqual(row['reliability']['win']['support_status'], 'estimated')
        bare = evaluation.value_report(HALF, ds, PRIOR, draws=100)
        self.assertEqual((bare['strata']['by_matchup_side'], bare['strata']['by_case_seat']), ({}, {}))
        for key in ('scores', 'gain', 'beats_both', 'by_phase', 'counts'):
            self.assertEqual(out[key], bare[key])

    def test_verified_team_rotation_is_not_one_seat(self):
        team = dict(name='open-team', game=dict(teams=[1, 1, 2], limit_s=3),
                    lineup=['@', 'rule', '?'])
        self.ex.publish('dev', cases=(team,), foes=('A',), seat_ending=lambda i, foe, rev, seat:
                        'win' if seat == 1 else 'loss')
        ds = self.ex._dataset('dev', 'value')
        s = self.ex._value_report(HALF, ds, PRIOR)['strata']
        self.assertEqual(s['mapping'], dict(trajectories=16, mapped=16, unmapped={}))
        self.assertEqual(set(s['by_case_seat']), {'open-team/seat-1', 'open-team/seat-2'})
        self.assertAlmostEqual(s['by_case']['open-team']['reliability']['win']['ece'], 0.)
        for row in s['by_case_seat'].values():
            self.assertEqual(row['families'], 8)
            self.assertAlmostEqual(row['reliability']['win']['ece'], .5)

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

    def test_changed_results_leave_only_unknown_attribution(self):
        self.ex.publish('dev')
        ds = self.ex._dataset('dev', 'value')
        before = self.ex._value_report(HALF, ds, PRIOR)
        path = self.ex.home/'reference'/'dev'/'results.json.gz'
        rows = archive.read(path)
        rows[0]['job']['opponent'] = 'B'
        path.unlink()
        archive.write(path, rows)
        # Existing dataset admission still rejects altered digests. Only an
        # already-opened dataset's additional diagnostic degrades to unknown.
        with self.assertRaisesRegex(ValueError, 'digest'):
            self.ex._dataset('dev', 'value')
        after = self.ex._value_report(HALF, ds, PRIOR)
        self.assertEqual(after['strata']['mapping'], dict(trajectories=16, mapped=0, unmapped={'invalid-results': 16}))
        self.assertEqual({k: v for k, v in after.items() if k != 'strata'},
                         {k: v for k, v in before.items() if k != 'strata'})

    def reindex(self, root, results):
        path, index = root/'results.json.gz', root/'datasets'/'value'/'index.json.gz'
        manifest = archive.read(index)
        path.unlink()
        index.unlink()
        archive.write(path, results)
        manifest['results'] = digest(results)
        archive.write(index, manifest)

    def test_resealed_results_with_swapped_complete_jobs_cannot_invert_v_groups(self):
        # Exact public counterexample: collect -> build -> real Experiment._dataset
        # accepts the resealed aggregate, while original individual archives stay put.
        actual = self.ex.publish('dev', openings=1)
        ds = self.ex._dataset('dev', 'value')
        before = self.ex._value_report(HALF, ds, PRIOR)
        self.assertEqual(before['strata']['mapping']['mapped'], 2)
        self.assertEqual(before['strata']['mapping_evidence'], 'verified-archive')
        self.assertEqual(before['strata']['by_opponent']['A']['support']['win']['games'], 1)
        self.assertEqual(before['strata']['by_opponent']['B']['support']['loss']['games'], 1)
        corrupt = deepcopy(actual)
        corrupt[0]['job'], corrupt[1]['job'] = corrupt[1]['job'], corrupt[0]['job']
        self.reindex(self.ex.home/'reference'/'dev', corrupt)
        after = self.ex._value_report(HALF, self.ex._dataset('dev', 'value'), PRIOR)
        self.assertEqual(after['strata']['mapping'], dict(trajectories=2, mapped=0, unmapped={'artifact-identity': 2}))
        self.assertEqual(after['strata']['by_opponent'], {})
        self.assertEqual(after['strata']['unmapped']['games'], 2)
        for key in ('counts', 'scores', 'gain', 'beats_both', 'by_phase'):
            self.assertEqual(after[key], before[key])

    def test_missing_conflicting_and_resealed_recording_preserve_aggregate(self):
        for defect, reason in (('summary-missing', 'missing-summary'), ('summary-altered', 'conflicting-summary'),
                              ('recording-missing', 'missing-recording'), ('recording-altered', 'conflicting-recording'),
                              ('recording-resealed-and-referenced', 'conflicting-recording')):
            with self.subTest(defect=defect), TemporaryDirectory() as tmp:
                ex = Stub(tmp)
                actual = ex.publish('dev', openings=1)
                before = ex._value_report(HALF, ex._dataset('dev', 'value'), PRIOR)
                root = ex.home/'reference'/'dev'
                folder = root/'games'/actual[0]['artifact']
                summary, recording = folder/'summary.json.gz', folder/'recording.json.gz'
                if defect == 'summary-missing':
                    summary.unlink()
                elif defect == 'summary-altered':
                    changed = archive.read(summary)
                    changed['job']['opponent'] = 'B'
                    summary.unlink()
                    archive.write(summary, changed)
                elif defect == 'recording-missing':
                    recording.unlink()
                else:
                    changed = archive.read(recording)
                    changed['value'][0][0][0]['x'][0] = .1
                    recording.unlink()
                    new_key = archive.write(recording, changed)
                    if defect == 'recording-resealed-and-referenced':
                        # Matching digests on summary/cache are still insufficient:
                        # the reconstructed recording must equal the original shard.
                        actual[0]['recording'] = new_key
                        summary.unlink()
                        archive.write(summary, actual[0])
                        self.reindex(root, actual)
                after = ex._value_report(HALF, ex._dataset('dev', 'value'), PRIOR)
                self.assertEqual(after['strata']['mapping'], dict(trajectories=2, mapped=1, unmapped={reason: 1}))
                self.assertEqual(set(after['strata']['by_opponent']), {'B'})
                for key in ('counts', 'scores', 'gain', 'beats_both', 'by_phase'):
                    self.assertEqual(after[key], before[key])

    def test_resealed_duplicate_and_malformed_unrelated_claims_do_not_change_gate(self):
        for malformed in (None, {'match': []}, {'match': None}, 'junk', 'duplicate'):
            with self.subTest(malformed=malformed), TemporaryDirectory() as tmp:
                ex = Stub(tmp)
                actual = ex.publish('dev', openings=1)
                before = ex._value_report(HALF, ex._dataset('dev', 'value'), PRIOR)
                root = ex.home/'reference'/'dev'
                actual.append(deepcopy(actual[0]) if malformed == 'duplicate' else malformed)
                self.reindex(root, actual)
                with self.assertRaises(ValueError):  # Never weaken the existing league/dataset checks.
                    ex._dataset('dev', 'value')
                # Exercise the additional diagnosis on a valid already loaded
                # shard collection, separately from the admission guard.
                ds = shards.open_index(root/'datasets'/'value')
                after = ex._value_report(HALF, ds, PRIOR)
                if malformed == 'duplicate':
                    self.assertEqual(after['strata']['mapping']['unmapped'], {'repeated-game': 1})
                else:
                    self.assertEqual(after['strata']['mapping']['mapped'], 2)
                    self.assertEqual(sum(after['strata']['mapping']['invalid_records'].values()), 1)
                for key in ('counts', 'scores', 'gain', 'beats_both', 'by_phase'):
                    self.assertEqual(after[key], before[key])

    def test_raw_summaries_cannot_authorize_a_disk_dataset_mapping(self):
        actual = self.ex.publish('dev', openings=1)
        ds = self.ex._dataset('dev', 'value')
        out = report(ds, actual)
        self.assertEqual(out['strata']['mapping'], dict(trajectories=2, mapped=0, unmapped={'unverified-results': 2}))

    def test_missing_or_changed_schedule_makes_every_attribution_unknown(self):
        for corrupt, reason in ((False, 'missing-schedule'), (True, 'invalid-schedule')):
            with self.subTest(corrupt=corrupt), TemporaryDirectory() as tmp:
                ex = Stub(tmp)
                ex.publish('dev', openings=1)
                ds = ex._dataset('dev', 'value')
                before = ex._value_report(HALF, ds, PRIOR)
                path = ex.home/'reference'/'dev'/'schedule.json.gz'
                old = archive.read(path)
                path.unlink()
                if corrupt:
                    old['jobs'][0]['opponent'] = 'C'
                    archive.write(path, old)
                after = ex._value_report(HALF, ds, PRIOR)
                self.assertEqual(after['strata']['mapping'], dict(trajectories=2, mapped=0, unmapped={reason: 2}))
                self.assertEqual({k: v for k, v in after.items() if k != 'strata'},
                                 {k: v for k, v in before.items() if k != 'strata'})

    def test_invalid_deflate_payload_is_unknown_not_a_failed_pooled_report(self):
        from zlib import error as DeflateError
        # Valid gzip header, invalid compressed DEFLATE block (reserved type).
        corrupt = b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff' + b'\x07' + b'\x00'*20
        for kind, reason, mapped in (('recording', 'conflicting-recording', 1),
                                     ('summary', 'conflicting-summary', 1),
                                     ('schedule', 'invalid-schedule', 0),
                                     ('results', 'invalid-results', 0)):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                ex = Stub(tmp)
                actual = ex.publish('dev', openings=1)
                ds = ex._dataset('dev', 'value')
                before = ex._value_report(HALF, ds, PRIOR)
                root = ex.home/'reference'/'dev'
                folder = root/'games'/actual[0]['artifact'] if mapped else root
                path = folder/(kind+'.json.gz')
                path.write_bytes(corrupt)
                with self.assertRaises(DeflateError):
                    archive.read(path)
                # Only the additional diagnosis on an already admitted dataset
                # degrades. We do not bypass or relax dataset admission.
                after = ex._value_report(HALF, ds, PRIOR)
                self.assertEqual(after['strata']['mapping'],
                                 dict(trajectories=2, mapped=mapped, unmapped={reason: 2-mapped}))
                self.assertEqual({k: v for k, v in after.items() if k != 'strata'},
                                 {k: v for k, v in before.items() if k != 'strata'})

    def test_current_partition_never_follows_a_recording_outside_it(self):
        actual = self.ex.publish('dev', openings=1)
        ds = self.ex._dataset('dev', 'value')
        root = self.ex.home/'reference'/'dev'
        original = root/'games'/actual[0]['artifact']/'recording.json.gz'
        outside = root.parent/'unrelated'/'recording.json.gz'
        outside.parent.mkdir()
        original.rename(outside)
        try:
            original.symlink_to(outside)
        except OSError as exc:
            self.skipTest(f'cannot create fixture symlink: {type(exc).__name__}')
        opened = []
        read = archive.read
        def spy(path, *args):
            opened.append(path.resolve())
            return read(path, *args)
        with patch.object(archive, 'read', spy):
            out = self.ex._value_report(HALF, ds, PRIOR)
        self.assertEqual(out['strata']['mapping'], dict(trajectories=2, mapped=1, unmapped={'conflicting-recording': 1}))
        self.assertTrue(opened and all(p.is_relative_to(root.resolve()) for p in opened))
        self.assertFalse(any(p.name == 'evidence.json.gz' for p in opened))

    def test_frozen_test_reports_only_its_partition(self):
        self.ex.publish('train')
        self.ex.publish('dev')
        self.ex.publish('test', foes=('A', 'C'))
        train = self.ex._dataset('train', 'value')
        archive.write(self.ex.home/'heads'/'value'/'baselines.json.gz', dict(PRIOR, train=shards.dataset_id(train)))
        # This plumbing fixture represents a real legacy publication shape:
        # an authenticated clone model/assessment, with no menu proof field.
        # Missing the whole assessment is not evidence of a legacy study.
        clone = self.ex.home/'heads'/'clone'
        old_model = dict(phases=['clone'], reference=REFERENCE)
        key = archive.write(clone/'model.json.gz', old_model)
        old_assessment = dict(model=key, dataset=shards.dataset_id(self.ex._dataset('dev', 'value')))
        assessed = archive.write(clone/'assessment.json.gz', old_assessment)
        archive.write(clone/'gate.json.gz', dict(model=key, assessment=assessed, hold=[]))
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

    @SIM
    def test_public_tiny_synthetic_dev_record_binds_without_a_fit(self):
        from test_loop_study import FixturesOnly, fixture_plan
        from training.loop import study
        with TemporaryDirectory() as tmp:
            s = study.Study(fixture_plan())  # existing three-second public fixture
            ex = FixturesOnly(s, tmp)
            root = ex.home/'reference'/'dev'
            summaries = ex._record(root, s.pool(), s.reference_jobs('dev'), tasks=('value',))
            shards.build(root, 'value', summaries, reference=s.reference, engine=s.engine,
                         split='dev', salt=s.config['salt'])
            ds = ex._dataset('dev', 'value')
            spec = dict(weights(s.reference), phases=['value'])
            prior = dict(PRIOR, reference=s.reference, engine=s.engine, salt=s.config['salt'])
            out = ex._value_report(spec, ds, prior)
            self.assertEqual(out['counts']['source'], 'synthetic')
            self.assertEqual(out['strata']['mapping']['mapped'], len(summaries))
            self.assertEqual(set(out['strata']['by_opponent']), set(s.config['known']))
            self.assertFalse((ex.home/'reference'/'test').exists())
            self.assertFalse((ex.home/'heads').exists())


if __name__ == '__main__':
    unittest.main()
