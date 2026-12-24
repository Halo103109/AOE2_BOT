"""Hand-written match results only. No simulator, network, fit or sampled game."""
from copy import deepcopy
import json
from statistics import fmean
import unittest

from loop_cases import ENGINE, REFERENCE
from training.loop import games, strata
from training.loop.protocol import digest

DUEL = dict(name='duel', game=dict(teams=[1, 2], limit_s=3), lineup=['@', '?'])
TEAM = dict(name='team', game=dict(teams=[1, 1, 2, 2], limit_s=3), lineup=['@', 'base', '?', 'economy'])
SEEDS = games.allocate(20, dict(train=4), 'study')['train']
VALUE = dict(win=1., draw=0., loss=-1.)


def played(result, *, cases=(DUEL,), foes=('economy', 'pressure'), seeds=SEEDS):
    """Summaries in the shape of games.play. result(job) names the subject's ending."""
    rows = []
    for j in games.schedule(cases, seeds, ['behavior'], foes, salt='study', split='train', stage='ppo'):
        end = result(j)
        rows.append(dict(
            job=j, pool=REFERENCE, engine=ENGINE, source='synthetic', match=digest(['match', j]),
            status={'draw': 'draw', 'unresolved': 'timeout'}.get(end, 'win'),
            ending='timeout' if end == 'unresolved' else 'conquest',
            winners={'win': [j['seat']], 'loss': [j['against']]}.get(end, []),
            subject=dict(target=end, income=50), evidence=REFERENCE, hash=ENGINE,
            opponent=dict(target={'win': 'loss', 'loss': 'win'}.get(end, end), income=50)))
    return rows


def by_seed(*endings):
    return lambda j: endings[SEEDS.index(j['seed'])]


def stratum(rows, name):
    return [s for s in rows if s['job']['case']['name']+'/'+s['job']['opponent'] == name]


class ReportTests(unittest.TestCase):
    def test_opponent_identity_alone_is_not_support(self):
        # Both endings exist overall. Neither opponent shows any difference.
        out = strata.report(played(lambda j: 'win' if j['opponent'] == 'economy' else 'loss'))
        self.assertEqual(out['informative_strata'], [])
        self.assertEqual(out['hold'], ['no-outcome-contrast'])
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_one_informative_stratum_is_enough(self):
        out = strata.report(played(lambda j: 'win' if j['opponent'] == 'economy'
                                   else by_seed('win', 'loss', 'loss', 'draw')(j)))
        self.assertEqual((out['informative_strata'], out['hold']), (['duel/pressure'], []))
        row = out['strata']['duel/pressure']
        self.assertEqual([row[k] for k in ('games', 'win', 'draw', 'loss', 'unresolved')], [8, 2, 2, 4, 0])
        self.assertEqual((row['mean_return'], row['openings_differ'], row['split_families']), (-.25, True, 0))

    def test_mirrors_that_disagree_are_a_difference(self):
        out = strata.report(played(lambda j: 'win' if j['reverse'] else 'loss', foes=['economy']))
        self.assertEqual((out['informative_strata'], out['hold']), (['duel/economy'], []))
        # The audit still shows that only the side separates these results.
        row = out['strata']['duel/economy']
        self.assertEqual((row['openings_differ'], row['split_families']), (False, 4))

    def test_thin_stratum_holds_even_beside_a_good_one(self):
        def ending(j):
            if j['opponent'] == 'economy':
                return by_seed('win', 'loss', 'win', 'loss')(j)
            return by_seed('win', *['unresolved']*3)(j)
        rows = played(ending)
        out = strata.report(rows)
        self.assertEqual((out['informative_strata'], out['hold']),
                         (['duel/economy'], ['too-few-openings/duel/pressure']))
        row = out['strata']['duel/pressure']
        self.assertEqual((row['families'], row['labeled_families'], row['unresolved']), (4, 1, 6))
        self.assertEqual(out['unresolved'], 6)
        with self.assertRaisesRegex(ValueError, 'too few independent openings in duel/pressure'):
            strata.offsets(rows)

    def test_unresolved_is_audited_but_never_a_difference(self):
        out = strata.report(played(by_seed('win', 'win', 'win', 'unresolved'), foes=['economy']))
        self.assertEqual(out['hold'], ['no-outcome-contrast'])
        self.assertEqual((out['unresolved'], out['strata']['duel/economy']['mean_return']), (2, 1.))
        none = strata.report(played(lambda j: 'unresolved', foes=['economy']))
        self.assertEqual(none['hold'], ['too-few-openings/duel/economy', 'no-outcome-contrast'])
        self.assertIsNone(none['strata']['duel/economy']['mean_return'])


class OffsetTests(unittest.TestCase):
    def test_mean_of_the_other_openings(self):
        rows = played(by_seed('win', 'loss', 'draw', 'win'), foes=['economy'])
        out = strata.offsets(rows)
        expected = dict(zip(SEEDS, (0., 2/3, 1/3, 0.), strict=True))
        self.assertEqual(set(out), {s['match'] for s in rows})
        for s in rows:
            self.assertAlmostEqual(out[s['match']], expected[s['job']['seed']])

    def test_own_opening_never_reaches_its_offset(self):
        first = played(by_seed('win', 'loss', 'draw', 'win'), cases=[DUEL, TEAM])
        second = played(by_seed('loss', 'loss', 'draw', 'win'), cases=[DUEL, TEAM])
        a, b = strata.offsets(first), strata.offsets(second)
        changed = {s['job']['seed'] for s in first if a[s['match']] != b[s['match']]}
        self.assertEqual(changed, set(SEEDS[1:]))

    def test_other_strata_never_reach_an_offset(self):
        rows = played(by_seed('win', 'loss', 'draw', 'win'), cases=[DUEL, TEAM])
        joint = strata.offsets(rows)
        for name in strata.report(rows)['strata']:
            alone = strata.offsets(stratum(rows, name))
            self.assertEqual(alone, {k: joint[k] for k in alone})

    def test_seats_and_mirrors_are_one_opening(self):
        # The first opening wins 3 of its 4 team games. It counts once, as +0.5.
        def ending(j):
            if j['seed'] == SEEDS[0]:
                return 'loss' if j['seat'] == 1 and j['reverse'] else 'win'
            return 'loss'
        rows = played(ending, cases=[TEAM], foes=['pressure'])
        self.assertEqual(len(rows), 16)
        out = strata.offsets(rows)
        for s in rows:
            self.assertAlmostEqual(out[s['match']], -1. if s['job']['seed'] == SEEDS[0] else -.5)

    def test_unresolved_games_have_no_offset_and_no_score(self):
        def ending(j):
            return 'unresolved' if j['seed'] == SEEDS[0] and j['reverse'] else by_seed(
                'win', 'loss', 'loss', 'loss')(j)
        rows = played(ending, foes=['economy'])
        out = strata.offsets(rows)
        cut = [s['match'] for s in rows if s['status'] == 'timeout']
        self.assertEqual((len(cut), len(out)), (1, 7))
        self.assertNotIn(cut[0], out)
        # The remaining game carries the whole opening at +1, not a diluted .5.
        self.assertAlmostEqual(out[next(s['match'] for s in rows if s['job']['seed'] == SEEDS[1])], -1/3)

    def test_removes_opponent_strength_and_keeps_real_differences(self):
        rows = played(lambda j: 'win' if j['opponent'] == 'economy'
                      else by_seed('win', 'loss', 'loss', 'loss')(j))
        out = strata.offsets(rows)

        def shifted(name):
            return [VALUE[s['subject']['target']]-out[s['match']] for s in stratum(rows, name)]
        self.assertEqual(set(shifted('duel/economy')), {0.})
        self.assertAlmostEqual(max(shifted('duel/pressure')), 2.)
        self.assertAlmostEqual(fmean(shifted('duel/pressure')), 0.)


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.rows = played(by_seed('win', 'loss', 'draw', 'unresolved'))

    def refused(self, message, change):
        rows = deepcopy(self.rows)
        change(rows)
        for function in (strata.report, strata.offsets):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, message):
                function(rows)

    def test_duplicates_and_empty_batches(self):
        self.refused('no recorded games', lambda rows: rows.clear())
        self.refused('duplicate game', lambda rows: rows.append(rows[0]))
        self.refused('duplicate game', lambda rows: rows[1].update(match=rows[0]['match']))
        self.refused('duplicate game', lambda rows: rows[1].update(job=rows[0]['job']))

    def test_results_must_agree_with_the_referee(self):
        self.refused('inconsistent winner', lambda rows: rows[0]['subject'].update(target='loss'))
        self.refused('inconsistent winner', lambda rows: rows[0]['opponent'].update(target='win'))
        self.refused('inconsistent winner', lambda rows: rows[-1]['subject'].update(target='draw'))
        self.refused('valid match outcome', lambda rows: rows[0].update(status='error', winners=[]))
        self.refused('allied competitors', lambda rows: (
            rows[0].update(winners=[1, 2]), rows[0]['opponent'].update(target='win')))

    def test_openings_and_cases_keep_one_meaning(self):
        self.refused('changed its seed', lambda rows: rows[0]['job'].update(seed=999))
        self.refused('shared by two', lambda rows: rows[0]['job'].update(family='renamed'))
        other = dict(DUEL, game=dict(DUEL['game'], limit_s=9))
        self.refused('another setup', lambda rows: rows[0]['job'].update(case=other))

    def test_one_subject_and_one_recording_only(self):
        for key in ('pool', 'engine', 'source'):
            self.refused('mixed', lambda rows: rows[0].update({key: 'other'}))
        for key in ('subject', 'stage', 'split', 'salt'):
            self.refused('mixed', lambda rows: rows[0]['job'].update({key: 'other'}))

    def test_order_and_unrelated_referee_fields_do_not_matter(self):
        before = deepcopy(self.rows)
        rows = [s for s in self.rows if s['status'] != 'timeout']
        plain = strata.offsets(rows)
        self.assertEqual(self.rows, before)
        noisy = [dict(s, seconds=i, economy=dict(income=i), subject=dict(s['subject'], income=i, workers=9))
                 for i, s in enumerate(reversed(rows))]
        self.assertEqual(strata.offsets(noisy), plain)
        self.assertEqual(strata.report(noisy)['strata'], strata.report(rows)['strata'])
        self.assertEqual({type(v) for v in plain.values()}, {float})


if __name__ == '__main__':
    unittest.main()
