"""One-step synthetic fixtures for version locking, scheduling and replay."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from loop_cases import SIM, REFERENCE, ENGINE, micro
from training.loop import archive, games, league, siege
from training.loop.pool import Pool, builtin, entry
from training.loop.protocol import digest
from training.loop.rewards import CASES
from training.loop.runner import Runner
from training.loop.splits import RESERVED_SEEDS, partition


DUEL = dict(name='mock', game=dict(teams=[1, 2], limit_s=3), lineup=['@', '?'])
TEAM = dict(name='mock-team', game=dict(teams=[1, 1, 2, 2], limit_s=3),
            lineup=['@', 'base', '?', 'economy'])


def synthetic_summaries(pool, jobs):
    result = []
    for j in jobs:
        won = j['subject'] == 'rule'
        summary = dict(job=j, pool=pool.identity, engine=pool.engine, source='synthetic',
                       match=digest(j), evidence=REFERENCE, hash=ENGINE,
                       subject=dict(target='win' if won else 'loss', military=4, cases=list(CASES),
                                    changes=1, opportunities=1, no_production=False, refused=0),
                       opponent=dict(target='loss' if won else 'win'),
                       status='win', winners=[j['seat'] if won else j['against']], ending='conquest',
                       economy=dict(second=1, workers=3, military=4, income=50, losses=0))
        result.append(summary)
    return result


class ScheduleTest(unittest.TestCase):
    def test_group_assignment_and_frozen_seeds(self):
        pools = games.allocate(806999, dict(train=12, dev=9, test=5, calibration=4), 'split')
        all_seeds = [s for batch in pools.values() for s in batch]
        self.assertTrue(RESERVED_SEEDS.isdisjoint(all_seeds))
        self.assertEqual(len(set(all_seeds)), 30)
        for name, seeds in pools.items():
            self.assertTrue(all(partition(games.family(s), 'split') == name for s in seeds))

    def test_allies_rotate_but_solo_seats_do_not(self):
        self.assertEqual(list(games.layouts(TEAM)), [TEAM['lineup'], ['base', '@', '?', 'economy']])
        case = dict(name='uneven', game=dict(teams=[1, 1, 2]), lineup=['?', 'rule', '@'])
        self.assertEqual(len(list(games.layouts(case))), 1)
        ffa = dict(name='ffa', game=dict(teams=[None]*6), lineup=['@', 'base', '?', 'rule', 'base', 'rule'])
        self.assertEqual(len(list(games.layouts(ffa))), 1)
        with self.assertRaisesRegex(ValueError, 'oppose'):
            list(games.layouts(dict(TEAM, lineup=['@', '?', 'rule', 'rule'])))

    def test_league_order_and_no_promotion_from_synthetic_wins(self):
        import types
        actors = builtin()
        pool = types.SimpleNamespace(engine=ENGINE, identity=REFERENCE, entries=actors, policy_id=digest)
        seeds = games.allocate(20, dict(dev=2, test=2), 'study')
        jobs = list(league.slate([DUEL, TEAM], seeds['test'], salt='study', split='test',
                                 contenders=['rule', 'base'], common=['pressure'], challenges=['economy']))
        order = [j['stage'] for j in jobs]
        self.assertEqual(order, ['common']*24+['mutual']*12+['challenge']*24)
        trials = list(games.schedule([DUEL, TEAM], seeds['dev'], ['economy'], ['base'],
                                     salt='study', split='dev', stage='qualification'))
        limits = league.Limits(draws=100, min_cases=1, min_families=2)
        quals = league.qualify(pool, trials, synthetic_summaries(pool, trials), limits)
        self.assertFalse(any(q['strong'] for q in quals['records']))
        summaries = synthetic_summaries(pool, jobs)
        kw = dict(candidate='rule', controls=['base'], qualification=quals, limits=limits)
        assessment = league.review(pool, jobs, summaries, **kw)
        self.assertFalse(assessment['eligible'])
        self.assertIn('diagnostic-only', assessment['reasons'])
        self.assertIn('unqualified-opponent', assessment['reasons'])
        result = assessment['comparisons']['base']
        self.assertEqual(result['outcomes']['pessimistic']['delta'], 1.)
        self.assertTrue(result['reward']['complete'])
        self.assertIn('no-production-difference/base', assessment['reasons'])
        self.assertIn('no-accepted-order-difference/base', assessment['reasons'])
        # Changing only model IDs or proposals is not an execution difference.
        changed = deepcopy(summaries)
        for row in changed:
            row['subject'].update(accepted_trace=REFERENCE, paid_trace=ENGINE)
            row['hash'] = digest(row['job'])
        stats = league.review(pool, jobs, changed, **kw)['comparisons']['base']['effect']
        self.assertGreater(stats['session_changed'], 0)
        self.assertEqual(stats['accepted_changed'], 0)
        self.assertEqual(stats['production_changed'], 0)
        for row in changed:
            row['subject'].update(accepted_trace=row['hash'], paid_trace=row['hash'])
        stats = league.review(pool, jobs, changed, **kw)['comparisons']['base']['effect']
        self.assertEqual(stats['accepted_changed'], stats['pairs'])
        self.assertEqual(stats['production_changed'], stats['pairs'])
        # A siege plan with escorts lost its own comparison. It is held whatever it wins here.
        for escorts, held in ((0, False), (4, True)):
            own = deepcopy(actors)
            for name in ('rule', 'base'):
                own[name]['controller']['siege'] = siege.plan('hold', escorts)
            trial = types.SimpleNamespace(**dict(vars(pool), entries=own))
            reasons = league.review(trial, jobs, summaries, **kw)['reasons']
            self.assertEqual('experimental-siege-plan' in reasons, held)
            self.assertNotIn('control-authority/base', reasons)
        with self.assertRaisesRegex(ValueError, 'missing games'):
            league.review(pool, jobs, summaries[:-1], **kw)
        with self.assertRaisesRegex(ValueError, 'schedule'):
            league.review(pool, jobs[1:], summaries[1:], **kw)
        tamper = deepcopy(summaries)
        tamper[0]['subject']['target'] = 'draw'
        with self.assertRaisesRegex(ValueError, 'winner'):
            league.review(pool, jobs, tamper, **kw)


@SIM
class PoolTest(unittest.TestCase):
    def test_mid_game_economic_stats_and_actual_activation(self):
        a, b, c = micro(), micro(), micro()
        a.step({1: 0}, ticks=3)
        b.step({1: 3}, ticks=3)
        c.step({1: 2}, ticks=3)
        stats = [games._outcomes(run, 1) for run in (a, b, c)]
        self.assertTrue(all(s['target'] is None for s in stats))
        self.assertEqual(stats[0]['paid'], 0)
        self.assertEqual(stats[1]['paid'], 1)
        self.assertEqual(stats[1]['changes'], stats[2]['changes'])
        self.assertEqual(len({s['paid_trace'] for s in stats}), 3)
        self.assertEqual(len({s['accepted_trace'] for s in stats}), 3)
        # The measurement clock falls before the horizon. It must not look
        # for an outcome or turn the remaining simulation into a draw.
        pool = Pool(builtin())
        seeds = games.allocate(4, dict(train=1), 's')['train']
        case = dict(DUEL, game=dict(teams=[1, 2], limit_s=6, interval=3))
        job = next(games.schedule([case], seeds, ['rule'], ['pressure'], salt='s',
                                  split='train', stage='reference'))
        row = games.play(pool, job, source='synthetic', economy_s=3)['summary']
        self.assertEqual(row['economy']['second'], 3)
        self.assertNotIn('target', row['economy'])
        self.assertEqual(row['subject']['target'], 'unresolved')

    def test_no_unverified_original_or_holdout_renaming(self):
        entries = builtin()
        entries['self-declared'] = entry('class', 'verified-script', sha256=digest('missing'))
        with self.assertRaisesRegex(ValueError, 'trusted teacher'):
            Pool(entries)
        entries = builtin()
        entries['renamed'] = dict(entries['pressure'], family='something')
        p = Pool(entries)
        with self.assertRaisesRegex(ValueError, 'holdout'):
            p.independence(['pressure'], ['renamed'])
        p.independence(['pressure', 'economy'], ['screen-pressure'])

    def test_per_subset_pins_exact_bytes_and_replays(self):
        raw = b'(defrule (can-train villager) => (train villager))'
        key = sha256(raw).hexdigest()
        entries = builtin()
        entries['sample'] = entry('synthetic', 'per-subset', sha256=key)
        with self.assertRaisesRegex(ValueError, 'PER bytes'):
            Pool(entries, scripts={key: raw+b' '})
        p = Pool(entries, scripts={key: raw})
        config, players, bindings = p.bind({1: 'base', 2: 'sample'}, DUEL['game'], seed=1)
        run = Runner(config, players, seed=1, family='synthetic', salt='test', source='synthetic',
                     bindings=bindings, engine=p.engine)
        run.step()
        self.assertEqual(run.ledger.rows[-1]['issued'][0]['item'], 'villager')
        self.assertEqual(Runner.restore(run.snapshot(), bindings).snapshot(), run.snapshot())

    def test_recording_idempotent_recovery_and_censoring(self):
        with tempfile.TemporaryDirectory() as root:
            p = Pool(builtin())
            seeds = games.allocate(4, dict(train=1), 's')['train']
            jobs = list(games.schedule([DUEL], seeds, ['rule'], ['pressure'], salt='s',
                                       split='train', stage='reference', mirrors=(False,)))
            progress = []
            kw = dict(tasks=('clone', 'q', 'value'), probes=[0, 12], source='synthetic',
                      economy_s=3, progress=progress.append)
            first = archive.collect(root, p, jobs, **kw)
            again = archive.collect(root, p, jobs, **kw)
            self.assertEqual(digest(first), digest(again))
            self.assertEqual([v['cached'] for v in progress], [False, True])
            s = again[0]
            self.assertEqual(s['subject']['target'], 'unresolved')
            self.assertEqual([r['status'] for r in s['probes']], ['no-alternative', 'not-reached'])
            self.assertEqual(archive.restore_at(root, p, s).session.checksum, s['hash'])
            rows = games.assemble('value', archive.records(root, again), reference=REFERENCE, salt='s',
                                  engine=p.engine, split='train')
            self.assertEqual(rows['rows'][0]['target'], 'unresolved')
            with self.assertRaisesRegex(ValueError, 'no decision'):
                games.assemble('q', archive.records(root, again), reference=REFERENCE,
                               salt='s', engine=p.engine, split='train')
            with self.assertRaisesRegex(ValueError, 'digest'):
                archive.write(Path(root)/'results.json.gz', ['stale'])


if __name__ == '__main__':
    unittest.main()
