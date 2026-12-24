"""An opponent is strong only against every declared anchor. Hand-written results only."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from loop_cases import ENGINE, REFERENCE
from training.loop import games, league
from training.loop.pool import builtin
from training.loop.protocol import digest
from training.loop.rewards import CASES

DUEL = dict(name='mock', game=dict(teams=[1, 2], limit_s=3), lineup=['@', '?'])
TEAM = dict(name='mock-team', game=dict(teams=[1, 1, 2, 2], limit_s=3), lineup=['@', 'base', '?', 'economy'])
SEEDS = games.allocate(20, dict(dev=2, test=2), 'study')
LIMITS = league.Limits(draws=100, min_cases=1, min_families=2)
RIVALS = ('screen-pressure', 'stable-pressure')
ANCHORS = ('base', 'pressure')


def make_pool(identity=REFERENCE):
    return SimpleNamespace(engine=ENGINE, identity=identity, entries=builtin(),
                           policy_id=lambda name: digest(['policy', name]))


def results(pool, jobs, lost=lambda job: False, source='sim'):
    """The subject wins unless told otherwise. The sim label never leaves memory."""
    rows = []
    for j in jobs:
        won = not lost(j)
        rows.append(dict(
            job=j, pool=pool.identity, engine=pool.engine, source=source, match=digest(j),
            evidence=REFERENCE, hash=ENGINE, status='win', ending='conquest',
            winners=[j['seat'] if won else j['against']],
            subject=dict(target='win' if won else 'loss', military=4, cases=list(CASES), changes=1,
                         opportunities=1, no_production=False, refused=0),
            opponent=dict(target='loss' if won else 'win'),
            economy=dict(second=1, workers=3, military=4, income=50, losses=0)))
    return rows


def trials(cases=(DUEL, TEAM), anchors=ANCHORS):
    return list(games.schedule(cases, SEEDS['dev'], RIVALS, anchors, salt='study', split='dev',
                               stage='qualification'))


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool()
        self.jobs = trials()
        self.games = results(self.pool, self.jobs)
        self.evidence = league.qualify(self.pool, self.jobs, self.games, LIMITS)

    def blocked(self, evidence, pool=None):
        """Whether review refuses the challenge opponents under this evidence."""
        pool = pool or make_pool(digest('league pool'))    # its identity differs in real runs too
        jobs = list(league.slate([DUEL, TEAM], SEEDS['test'], salt='study', split='test',
                                 contenders=['rule', 'base'], common=['economy'], challenges=RIVALS))
        out = league.review(pool, jobs, results(pool, jobs), candidate='rule', controls=['base'],
                            qualification=evidence, limits=LIMITS)
        self.assertEqual(out['eligible'], not out['reasons'])
        return 'unqualified-opponent' in out['reasons']

    def altered(self, change, **match):
        """Copy the evidence and edit the single record that has these fields."""
        out = deepcopy(self.evidence)
        found = [r for r in out['records'] if all(r[k] == v for k, v in match.items())]
        self.assertEqual(len(found), 1)
        change(out['records'], found[0])
        return out

    ONE = dict(name='stable-pressure', case='mock-team', anchor='pressure')

    def test_every_anchor_is_declared_and_passed(self):
        self.assertEqual(self.evidence['anchors'], {n: self.pool.policy_id(n) for n in ANCHORS})
        self.assertEqual(len(self.evidence['records']), 8)
        self.assertTrue(all(r['strong'] is True for r in self.evidence['records']))
        self.assertFalse(self.blocked(self.evidence))

    def test_one_passed_anchor_does_not_cover_a_lost_one(self):
        def lost(j):
            return (j['subject'], j['case']['name'], j['opponent']) == tuple(self.ONE.values())
        evidence = league.qualify(self.pool, self.jobs, results(self.pool, self.jobs, lost), LIMITS)
        weak = [r for r in evidence['records'] if not r['strong']]
        self.assertEqual([{k: r[k] for k in self.ONE} for r in weak], [self.ONE])
        self.assertTrue(self.blocked(evidence))

    def test_missing_or_repeated_records_are_refused(self):
        self.assertTrue(self.blocked(self.altered(lambda rows, r: rows.remove(r), **self.ONE)))
        self.assertTrue(self.blocked(self.altered(lambda rows, r: rows.append(dict(r)), **self.ONE)))
        self.assertTrue(self.blocked(dict(self.evidence, records=[])))
        self.assertTrue(self.blocked(dict(self.evidence, anchors={}, records=[])))

    def test_unscheduled_scene_or_anchor_leaves_a_gap(self):
        partial = trials(cases=[DUEL])+trials(cases=[TEAM], anchors=['base'])
        evidence = league.qualify(self.pool, partial, results(self.pool, partial), LIMITS)
        self.assertTrue(all(r['strong'] for r in evidence['records']))
        self.assertEqual(set(evidence['anchors']), set(ANCHORS))
        self.assertTrue(self.blocked(evidence))

    def test_identity_source_and_setting_must_match(self):
        edits = dict(policy=digest('other'), anchor_policy=digest('other'), origin='verified-script',
                     source='synthetic', setting=digest(DUEL))
        for key, value in edits.items():
            with self.subTest(field=key):
                self.assertTrue(self.blocked(self.altered(lambda _, r: r.update({key: value}), **self.ONE)))
        moved = make_pool()
        moved.policy_id = lambda name: digest(['policy', name, name == 'pressure'])
        self.assertTrue(self.blocked(self.evidence, moved))
        host = make_pool()
        host.entries['stable-pressure']['origin'] = 'host-diagnostic'
        evidence = league.qualify(host, self.jobs, results(host, self.jobs), LIMITS)
        self.assertTrue(self.blocked(evidence, host))

    def test_a_strong_flag_needs_its_own_numbers(self):
        def forge(field, value):
            return lambda _, r: r.update({field: value}, strong=True)
        weak = dict(self.evidence['records'][0]['score'], low=.2)
        for field, value in (('score', weak), ('score', dict(weak, low=1., families=1)),
                             ('unresolved', .5), ('produced', .5)):
            with self.subTest(field=field, value=value):
                self.assertTrue(self.blocked(self.altered(forge(field, value), **self.ONE)))
        for flag in (False, 1, 'yes'):
            with self.subTest(flag=flag):
                self.assertTrue(self.blocked(self.altered(lambda _, r: r.update(strong=flag), **self.ONE)))

    def test_synthetic_games_never_qualify_anyone(self):
        rows = results(self.pool, self.jobs, source='synthetic')
        evidence = league.qualify(self.pool, self.jobs, rows, LIMITS)
        self.assertFalse(any(r['strong'] for r in evidence['records']))
        self.assertTrue(self.blocked(evidence))

    def test_evidence_without_declared_anchors_is_not_read(self):
        with self.assertRaisesRegex(ValueError, 'wrong qualification'):
            self.blocked(dict(self.evidence, schema='ab.loop.qualify.v1'))


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool()
        self.jobs = trials()
        # One real loss, so that a forged flag has something to hide.
        self.games = results(self.pool, self.jobs, lambda j: j['subject'] == 'stable-pressure'
                             and j['opponent'] == 'pressure')
        self.evidence = league.qualify(self.pool, self.jobs, self.games, LIMITS)

    def check(self, *, pool=None, jobs=None, rows=None, evidence=None, limits=LIMITS):
        return league.verify_qualification(pool or self.pool, jobs or self.jobs, rows or self.games,
                                           self.evidence if evidence is None else evidence, limits)

    def test_saved_evidence_is_reproduced(self):
        stored = json.loads(json.dumps(self.evidence))
        self.assertEqual(self.check(evidence=stored), self.evidence)

    def test_edited_evidence_is_refused(self):
        def edit(change):
            out = deepcopy(self.evidence)
            change(out)
            return out
        weak = next(i for i, r in enumerate(self.evidence['records']) if not r['strong'])
        edits = dict(
            dropped=lambda e: e['records'].pop(weak),
            repeated=lambda e: e['records'].append(e['records'][0]),
            reordered=lambda e: e['records'].reverse(),
            flag=lambda e: e['records'][weak].update(strong=True),
            number_as_flag=lambda e: e['records'][weak].update(strong=0),
            source=lambda e: e['records'][0].update(source='synthetic'),
            anchor=lambda e: e['anchors'].pop('pressure'),
            opening=lambda e: e['families'].pop(),
            results=lambda e: e.update(results=REFERENCE),
            schedule=lambda e: e.update(schedule=REFERENCE),
            extra=lambda e: e.update(note='approved'))
        for name, change in edits.items():
            with self.subTest(edit=name), self.assertRaisesRegex(ValueError, 'does not match'):
                self.check(evidence=edit(change))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.check(evidence={})

    def test_changed_games_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.check(rows=results(self.pool, self.jobs))        # losses rewritten as wins
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.check(rows=results(self.pool, self.jobs, source='synthetic'))
        with self.assertRaisesRegex(ValueError, 'missing games'):
            self.check(rows=self.games[:-1])
        with self.assertRaisesRegex(ValueError, 'mixed simulator sources'):
            self.check(rows=[dict(self.games[0], source='synthetic'), *self.games[1:]])
        with self.assertRaisesRegex(ValueError, 'mismatched game'):
            self.check(rows=[dict(self.games[0], pool=digest('elsewhere')), *self.games[1:]])

    def test_another_schedule_pool_or_threshold_is_refused(self):
        jobs = [j for j in self.jobs if j['opponent'] == 'base']
        rows = [s for s in self.games if s['job']['opponent'] == 'base']
        easy = league.qualify(self.pool, jobs, rows, LIMITS)
        self.assertTrue(all(r['strong'] for r in easy['records']))
        with self.assertRaisesRegex(ValueError, 'missing games'):
            self.check(rows=rows, evidence=easy)                  # the planned jobs still name both
        with self.assertRaisesRegex(ValueError, 'mismatched game'):
            self.check(pool=make_pool(digest('league pool')))
        loose = league.Limits(draws=100, min_cases=1, min_families=2, max_timeout=.5)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.check(limits=loose)


if __name__ == '__main__':
    unittest.main()
