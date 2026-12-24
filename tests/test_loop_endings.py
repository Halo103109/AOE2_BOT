"""A result that the clock decided is never a training win, loss or draw.

The scenes are real but last seconds. They run unchanged on every supported simulator.
"""
from copy import deepcopy
import unittest

from loop_cases import ENGINE, REFERENCE, SIM, complete, micro, scenario
from test_loop_study import fixture_plan
from training.loop.actions import ACTIONS
from training.loop import archive, comparison, data, games, integrity, league, shards, strata, study
from training.loop.branches import intervene, paired_labels
from training.loop.protocol import NATURAL, digest, label, outcome, recorded
from training.loop.runner import Binding

KEY = digest('always attack')
LEARNER = dict(kind='network', sha256=KEY, sample=True, tactics=True)
ATTACK = ACTIONS.index(('base', 'attack'))


class Attack:
    """A menu policy that sends the army forward whenever it may."""
    sha256 = KEY

    def infer(self, x, mask, state=None):
        pick = ATTACK if mask[ATTACK] else 0
        return dict(pi=[float(i == pick) for i in range(len(mask))], critic=0.)


def fight(config, **options):
    return complete(micro(config, subject=LEARNER, bindings={KEY: Binding(KEY, Attack)}, **options))


def quitter(at):
    """An external seat that resigns by the ordinary public order."""
    def create():
        from sim.model import Order

        def act(view):
            return (Order(view.own[0].id, 'resign'),) if view.tick >= at and view.own else ()
        return act
    return Binding(digest(['resign', at]), create)


def clock(tiebreak, limit=6, **options):
    """Two sides that both survive to the limit. Seat 1 owns more, so points favour it."""
    config = scenario(limit, **options)
    config['systems'] = dict(endgame=dict(victory=config.pop('victory', 'conquest'),
                                          time=dict(limit_s=limit, tiebreak=tiebreak)))
    return config


class LabelTests(unittest.TestCase):
    def test_only_a_recorded_natural_cause_gives_a_result(self):
        for cause in NATURAL:
            self.assertEqual([label('win', [1], s, cause) for s in (1, 2)], ['win', 'loss'])
            self.assertEqual(label('draw', [], 1, cause), 'draw')
        for status, winners, cause in (('win', [1], 'score'), ('draw', [], 'score'), ('draw', [], 'time'),
                                       ('timeout', [], 'timeout'), ('win', [1], 'a later rule')):
            self.assertEqual([label(status, winners, s, cause) for s in (1, 2)], ['unresolved']*2)
        self.assertEqual(comparison.SETTLED, NATURAL)

    def test_missing_or_contradictory_causes_are_refused(self):
        for status, winners in (('win', [1]), ('draw', [])):
            with self.assertRaisesRegex(ValueError, 'no terminal cause'):
                label(status, winners, 1, None)
            with self.assertRaisesRegex(ValueError, 'contradicts'):
                label(status, winners, 1, 'timeout')
        for args in (('win', [1], 1, 'time'), ('timeout', [], 1, 'conquest'), ('timeout', [], 1, 'score')):
            with self.assertRaisesRegex(ValueError, 'contradicts'):
                label(*args)
        for bad in ('', 3, ['conquest'], True):
            with self.assertRaisesRegex(ValueError, 'invalid terminal cause'):
                label('win', [1], 1, bad)
        for args in (('error', [], 1, 'conquest'), ('win', [], 1, 'conquest'), ('draw', [1], 1, 'conquest'),
                     ('running', [], 1, None)):
            with self.assertRaisesRegex(ValueError, 'valid match outcome'):
                label(*args)

    def test_a_record_without_a_cause_can_only_stay_unresolved(self):
        self.assertEqual(recorded(dict(status='timeout', winners=[]), 1), 'unresolved')
        with self.assertRaisesRegex(ValueError, 'no terminal cause'):
            recorded(dict(status='win', winners=[1]), 1)
        self.assertEqual(outcome('win', [1], 1), 'win')  # what the engine displayed is still readable


@SIM
class EngineEndings(unittest.TestCase):
    def check(self, run, status, cause, labels):
        self.assertTrue(run.session.done)
        self.assertEqual((run.session.turn.status, run.ending, [run.label(s) for s in (1, 2)]),
                         (status, cause, labels))

    def test_the_clock_never_names_a_winner(self):
        for tiebreak, status, cause in (('timeout', 'timeout', 'timeout'), ('score', 'win', 'score'),
                                        ('draw', 'draw', 'time')):
            with self.subTest(tiebreak):
                run = fight(clock(tiebreak))
                self.check(run, status, cause, ['unresolved']*2)
                rows, audit = data.episode(run, 1, 'value')
                self.assertEqual((audit['target'], audit['ending'], {r['target'] for r in rows}),
                                 ('unresolved', cause, {'unresolved'}))
                rows, audit = data.episode(run, 1, 'ppo', behavior=KEY)
                self.assertEqual((rows, audit['target']), ([], 'unresolved'))
        # Without the endgame module the world itself runs out of time.
        self.check(complete(micro(scenario(6))), 'timeout', 'timeout', ['unresolved']*2)

    def test_natural_endings_keep_their_result(self):
        run = fight(scenario(60, decisive=True))
        self.check(run, 'win', 'last_standing', ['win', 'loss'])
        # Points at the clock change nothing for a game that ends by itself, even on the last tick.
        for limit in (60, run.session.time):
            again = fight(clock('score', limit, decisive=True))
            self.check(again, 'win', 'last_standing', ['win', 'loss'])
            self.assertEqual(again.session.time, run.session.time)
        self.assertEqual(data.episode(run, 1, 'value')[1]['ending'], 'last_standing')
        rows, audit = data.episode(run, 1, 'ppo', behavior=KEY)
        self.assertEqual((rows[-1]['reward'], audit['target']), (1., 'win'))

    def resigned(self, first, second):
        slots, bindings = {}, {}
        for seat, at in ((1, first), (2, second)):
            slots[seat] = dict(kind='hold')
            if at is not None:
                bound = quitter(at)
                slots[seat], bindings[bound.sha256] = dict(kind='external', sha256=bound.sha256), bound
        from training.loop.runner import Runner
        return complete(Runner(clock('score', 30), slots, mode='scenario', seed=81, family='synthetic-micro',
                               salt='test', source='synthetic', interval=3, engine=ENGINE, bindings=bindings))

    def test_resignation_is_natural_for_either_side_and_for_both(self):
        self.check(self.resigned(None, 6), 'win', 'resign', ['win', 'loss'])
        self.check(self.resigned(6, None), 'win', 'resign', ['loss', 'win'])
        self.check(self.resigned(6, 6), 'draw', 'resign', ['draw']*2)

    def test_forks_that_reach_the_clock_carry_no_label(self):
        for tiebreak in ('score', 'draw', 'timeout'):
            run = micro(clock(tiebreak), subject=dict(kind='base', scope='period', tactics=True))
            legal = [i for i, ok in enumerate(run.preview(1)['mask']) if ok][:2]
            batch = intervene(run, 1, legal)
            self.assertEqual({r['target'] for r in batch}, {'unresolved'})
            labels, (audit,) = paired_labels(batch)
            self.assertEqual((labels, audit['censored'], audit['comparison']['status']), ([], True, 'undecided'))


@SIM
class ArchiveTests(unittest.TestCase):
    """The ordinary recording path, with a real book whose clock rule is the only difference."""
    @classmethod
    def setUpClass(cls):
        from sim.match import openings
        plan = fixture_plan()
        # The first side is one age ahead and leads on points. A range gives the menu a real choice.
        plan['cases'][0]['game'].update(ages=[2, 1], stock=[400]*4)
        cls.study = study.Study(plan)
        cls.pool, cls.jobs = cls.study.pool(), cls.study.reference_jobs('train')[:2]
        cls.games = {}
        for tiebreak in ('timeout', 'score', 'draw'):
            book = deepcopy(openings())
            book['start'].append(['range', 8.5, -.5])
            book['systems'] = dict(endgame=dict(time=dict(tiebreak=tiebreak), score=dict(weights=dict(age=1))))
            cls.games[tiebreak] = [games.play(cls.pool, j, tasks=('value', 'clone', 'q'), probes=[0], book=book,
                                              economy_s=3, source='synthetic') for j in cls.jobs]

    def test_labels_change_but_physics_and_statistics_do_not(self):
        plain = self.games['timeout']
        for tiebreak, ends in (('score', {'score'}), ('draw', {'time'})):
            for a, b in zip(plain, self.games[tiebreak], strict=True):
                s, t = a['summary'], b['summary']
                self.assertEqual((s['ending'], t['ending'] in ends), ('timeout', True))
                self.assertNotEqual(t['status'], 'timeout')  # the engine's own words are kept
                for role in ('subject', 'opponent'):
                    self.assertEqual(s[role], t[role])
                    self.assertEqual(t[role]['target'], 'unresolved')
                self.assertEqual((s['economy'], s['seconds']), (t['economy'], t['seconds']))
                self.assertEqual([p['comparison']['status'] for p in t['probes']], ['undecided'])
        self.assertEqual({(g['summary']['status'], *g['summary']['winners']) for g in self.games['score']}, {('win', 1)})

    def test_every_consumer_counts_them_as_unresolved(self):
        rows = [g['summary'] for g in self.games['score']+self.games['draw']]
        for batch in (self.games['score'], self.games['draw']):
            league.verify(self.pool, self.jobs, [g['summary'] for g in batch])
            self.assertEqual({v for f in strata._strata([g['summary'] for g in batch]).values()
                              for g in f.values() for v in g.values()}, {None})
        self.assertTrue(all(recorded(s, s['job']['seat']) == 'unresolved' for s in rows))
        for s in rows:
            for change in (dict(subject=dict(s['subject'], target='win'), opponent=dict(s['opponent'], target='loss')),
                           dict(ending=None), dict(ending='timeout')):
                with self.assertRaises(ValueError):
                    league.verify(self.pool, [s['job']], [dict(s, **change)])

    def test_qualification_and_league_shares_follow_the_label(self):
        jobs = list(games.schedule(self.study.config['cases'], self.study.seeds['qualification'],
                                   ['screen-pressure'], ['base'], salt=self.study.config['salt'], split='dev',
                                   stage='qualification'))
        won = self.games['score'][0]['summary']
        rows = [dict(won, job=j, match=digest(j), winners=[j['seat']]) for j in jobs]
        record, = league.qualify(self.pool, jobs, rows, self.study.limits)['records']
        self.assertEqual((record['unresolved'], record['strong']), (1., False))
        natural = [dict(r, ending='conquest', subject=dict(r['subject'], target='win'),
                        opponent=dict(r['opponent'], target='loss')) for r in rows]
        record, = league.qualify(self.pool, jobs, natural, self.study.limits)['records']
        self.assertEqual(record['unresolved'], 0.)

    def test_data_without_a_cause_stays_readable_but_cannot_be_fitted(self):
        ds = data.dataset('value', episodes=[e for g in self.games['score'] for e in g['inputs']['value']],
                          reference=REFERENCE, engine=self.pool.engine, salt=self.study.config['salt'], split='train')
        self.assertEqual(data.validate(ds)['censored'], len(self.jobs))
        for ending, target, fits in (('score', 'win', False), ('conquest', 'unresolved', False)):
            bad = deepcopy(ds)
            for r in (*bad['audits'], *bad['rows']):
                r['target'] = target
            for a in bad['audits']:
                a['ending'] = ending
            with self.assertRaisesRegex(ValueError, 'terminal cause'):
                data.validate(bad)
        old = deepcopy(ds)
        for r in (*old['audits'], *old['rows']):
            r.update(target='win', source='sim')
            r.pop('ending', None)
        data.validate(old)
        with self.assertRaisesRegex(ValueError, 'terminal cause'):
            data.validate(old, for_fit=True)
        for a in old['audits']:
            a['ending'] = 'conquest'
        data.validate(old, for_fit=True)

    def test_an_index_has_to_repeat_the_recorded_cause(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as path:
            results = []
            for g in deepcopy(self.games['score']):
                s = g['summary']
                s.update(artifact=digest(s['job']))
                s['recording'] = archive.write(f"{path}/games/{s['artifact']}/recording.json.gz", g['inputs'])
                results.append(s)
            ds = shards.build(path, 'value', results, reference=REFERENCE, engine=self.pool.engine, split='train',
                              salt=self.study.config['salt'])
            integrity.check_games(ds.index, results)
            other = [dict(s, ending='another rule') for s in results]
            with self.assertRaisesRegex(ValueError, 'disagrees with its games'):
                integrity.check_games(dict(ds.index, results=digest(other)), other)


if __name__ == '__main__':
    unittest.main()
