"""Plan checks and IO smoke tests only. Never sample a training game or update weights."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, REFERENCE, declared, siege_profile
from training.loop import archive, data, engines, shards, study
from training.loop.experiment import Experiment
from training.loop.protocol import digest
from training.loop.registry import Registry
from training.loop.splits import RESERVED_SEEDS, partition


# Studies that name AOE2_sim a4d23fc2 and the castle-push profile.
LATER_PLANS = ('siege-hold-v2.json', 'reference-pilot-v1.json', 'reference-pilot-v2.json')


def fixture_plan(book=None):
    p = study.load_plan()
    p.update(name='synthetic', known=['pressure'], unseen=['screen-pressure'], anchors=['base'])
    p['cases'] = [dict(name='tiny', lineup=['@', '?'], game=dict(teams=[None, None], limit_s=3))]
    p['settings'].update(economy_s=3, probes=[0])
    p['gate'].update(min_families=2, draws=100)
    p['families'] = {k: 2 for k in p['families']}
    p['policy'].update(families_per_update=2, updates=2, dev_per_update=1)
    p['learner'].update(min_families=2, device='cpu', width=8)
    return declared(p, book)


class FixturesOnly(Experiment):
    def _record(self, root, pool, jobs, **kwargs):
        return super()._record(root, pool, jobs, source='synthetic', **kwargs)


@SIM
class ProtocolTest(unittest.TestCase):
    def test_plan_is_pure_and_never_reuses_holdouts(self):
        p = declared(study.load_plan())
        a = study.Study(p)
        b = study.Study(p)
        self.assertEqual(a.id, b.id)
        numbers = [n for family in a.seeds.values() for n in family]
        self.assertEqual(len(set(numbers)), len(numbers))
        self.assertTrue(RESERVED_SEEDS.isdisjoint(numbers))
        self.assertTrue(all(partition('opening-'+str(n), p['salt']) == 'test'
                            for group in ('test', 'league') for n in a.seeds[group]))
        plan = a.describe()
        self.assertEqual(plan['status'], 'configuration-only')
        self.assertEqual(plan['max_full_games'], sum(plan['schedule'].values()))
        self.assertEqual(plan['max_continuations'], 7776)
        self.assertEqual(plan['schedule']['audit'], sum(len(a.audit_jobs(i)) for i in range(1, 9)))
        controls = {'candidate', 'behavior', 'base', 'rule'}
        self.assertEqual({j['subject'] for j in a.audit_jobs(1)}, controls)
        self.assertEqual({j['subject'] for j in a.audit_jobs(2)}, controls | {'imitation'})
        self.assertEqual({j['opponent'] for j in a.policy_jobs(4)},
                         {*p['known'], 'behavior', 'imitation', 'historical'})
        with tempfile.TemporaryDirectory() as path:
            run = Experiment(a, path)
            self.assertEqual(run.status()['artifacts'], [])
            self.assertFalse(any(Path(path).iterdir()))
        p['unseen'] = [p['known'][0]]
        with self.assertRaisesRegex(ValueError, 'holdout'):
            study.Study(p)

    def test_profile_and_teacher_are_checked_without_starting_games(self):
        p = fixture_plan()
        p['cases'][0]['game'].update(civs=['missing', ''])
        with self.assertRaisesRegex(ValueError, 'civilization'):
            study.Study(p)
        p = fixture_plan()
        p['teach'] = 'range-pressure'
        with self.assertRaisesRegex(ValueError, 'control bottom'):
            study.Study(p)
        p = fixture_plan()
        p['cases'][0].update(lineup=['@', 'missing', '?'], game=dict(teams=[1, 1, 2], limit_s=3))
        with self.assertRaisesRegex(ValueError, 'participant'):
            study.Study(p)

    def test_study_reservations_and_tamper(self):
        p = fixture_plan()
        with tempfile.TemporaryDirectory() as path:
            run = Experiment(study.Study(p), path)
            run.freeze()
            run.freeze()
            saved = archive.read(run.home/'protocol.json.gz', run.study.id)
            self.assertEqual(saved['plan'], p)
            alt = deepcopy(p)
            alt['settings']['period'] = 30
            changed = Experiment(study.Study(alt), path)
            with self.assertRaisesRegex(ValueError, 'digest'):
                changed.freeze()
            run.study.config['settings']['lam'] = .8
            with self.assertRaisesRegex(ValueError, 'changed'):
                run.freeze()

    def test_bounded_shards_do_not_turn_timeout_or_fixture_into_reward(self):
        with tempfile.TemporaryDirectory() as path:
            run = FixturesOnly(study.Study(fixture_plan()), path)
            with patch.object(run, 'fit_heads', side_effect=AssertionError('must not fit')):
                result = run.cycle()
            self.assertFalse(result['eligible'])
            self.assertFalse((run.home/'validation').exists())
            self.assertFalse((run.home/'heads').exists())
            self.assertEqual(result['counts']['train']['q']['samples'], 0)
            ds = run._dataset('train', 'value')
            summary = data.validate(ds)
            self.assertEqual(summary['censored'], 4)
            self.assertEqual(summary['families'], 2)
            rows = list(ds['rows'])
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(ds.index['chunks']), 4)
            self.assertEqual({c['groups'] for c in ds.index['chunks']}, {1})
            self.assertEqual(sum(r['weight'] for r in rows), 4.)
            self.assertEqual(data.compatible(ds, run._dataset('dev', 'value'))['families'], 4)
            with self.assertRaisesRegex(ValueError, 'source'):
                data.validate(ds, for_fit=True)
            with self.assertRaisesRegex(ValueError, 'consistent records'):
                data.validate(run._dataset('train', 'q'))
            self.assertFalse(any(q['strong'] for q in run.qualify()['records']))
            self.assertIsNone(run.registry.current())

    def test_parallel_worker_cache_order(self):
        with tempfile.TemporaryDirectory() as path:
            s = study.Study(fixture_plan())
            run = FixturesOnly(s, path, workers=2)
            schedule = s.reference_jobs('calibration')[:2]
            a = run._record(run.home, s.pool(), schedule)
            run.workers = 1
            b = run._record(run.home, s.pool(), schedule)
            self.assertEqual(digest(a), digest(b))
            self.assertEqual([r['job'] for r in b], schedule)

    def test_cli_plan_and_schema_no_side_effects(self):
        from training.loop.__main__ import main
        folder = Path(__file__).resolve().parents[1]/'experiments/learning'
        with tempfile.TemporaryDirectory() as path, tempfile.TemporaryDirectory() as other, \
                patch('training.loop.__main__.emit') as emit:
            old = ['plan', '--data-root', path]
            new = [*old, '--profile', str(siege_profile(Path(other))), '--plan']
            if engines.kernel() in engines.UNDECLARED:
                # The default plan names no engine and belongs here. A plan for a later engine does not.
                main(old)
                self.assertEqual(emit.call_args.args[0]['status'], 'configuration-only')
                self.assertIsNone(emit.call_args.args[0]['simulator'])
                for name in LATER_PLANS:
                    with self.assertRaisesRegex(ValueError, 'needs AOE2_sim a4d23fc2'):
                        main([*new, str(folder/name)])
            else:
                with self.assertRaisesRegex(ValueError, 'belongs to an earlier simulator'):
                    main(old)
                for name in LATER_PLANS:
                    main([*new, str(folder/name)])
                    self.assertEqual(emit.call_args.args[0]['status'], 'configuration-only')
                    self.assertEqual(emit.call_args.args[0]['simulator'], study.load_plan(folder/name)['engine'])
                    with self.assertRaisesRegex(ValueError, 'see --profile'):
                        main([*old, '--plan', str(folder/name)])
            main(['schema'])
            self.assertIn('matchups', emit.call_args.args[0]['tables'])
            self.assertFalse(list(Path(path).iterdir()))


class PersistenceTest(unittest.TestCase):
    def test_per_game_q_shards_match_unsplit_family_and_sibling_weights(self):
        from types import SimpleNamespace
        # Unequal number of Q starts per game and alternatives per start.
        # One whole game with no usable labels contributes no extra mass.
        samples, parts, all_rows = {}, [], []
        for k, (family, counts) in enumerate([('a', [2, 3]), ('a', [3]), ('b', [4]), ('a', [])]):
            batch = [dict(family=family, seat=1, start=f'{k}/{i}', action=n)
                     for i, count in enumerate(counts) for n in range(count)]
            all_rows.extend(batch)
            parts.append(dict(key=k, stats=dict(samples=len(batch)), groups=len(counts), family=family))
            samples[k] = dict(rows=[dict(r, weight=w) for r, w in
                                    zip(batch, data._weights(batch, 'q'), strict=True)])
        source = SimpleNamespace(index=dict(chunks=parts), shard=lambda desc: samples[desc['key']])
        items = shards.Rows(source)
        self.assertEqual(items.effective, 2)
        self.assertEqual(len(items), len(all_rows))
        for r, expected in zip(items, data._weights(all_rows, 'q'), strict=True):
            self.assertAlmostEqual(r['weight'], expected)
        a = list(shards.batches(items, 3, Random(82)))
        b = list(shards.batches(items, 3, Random(82)))
        self.assertEqual(a, b)
        self.assertCountEqual([r for block in a for r in block], list(items))
        self.assertEqual([p['key'] for p in parts], list(range(len(parts))))

    @unittest.skipUnless(find_spec('torch'), 'install torch for release evidence validation')
    def test_review_blocks_missing_q_support_and_reused_openings(self):
        from training.loop.networks import Networks
        from training.loop.registry import readiness
        from training.loop.rewards import REWARD
        model = Networks(2).export(REFERENCE, phases=['clone', 'ppo', 'q', 'value'])
        k = digest(model)
        engine = digest('fixture')
        league = dict(schema='ab.loop.review.v1', reward=REWARD, engine=engine, artifact=k,
                      sources=['sim'], partitions=['test'], eligible=True, reasons=[],
                      limits={'max_timeout': .1}, openings=['reserved-league'])
        held = dict(schema='ab.loop.assess.v1', reference=REFERENCE, engine=engine, model=k,
                    split='test', openings=['reserved-assessment'])
        for task in ('clone', 'value', 'q'):
            held[task] = dict(model=k, counts=dict(source='sim-branch' if task == 'q' else 'sim',
                              families=64, episodes=64, censored=0))
        held['q']['counts'].update(comparable=64, refused=0, undecided=0, unverified=0)
        held['value'].update(scores={'v': {'win_ece': .01}}, beats_both=True)
        held['q'].update(choices_differ=40, informative_families=35, uniform_gain=dict(families=35, low=.01),
                         menu_gain={b: dict(pessimistic=dict(families=64, low=0.)) for b in ('base', 'rule')},
                         gain={b: dict(families=64, low=.01) for b in ('base', 'rule')})
        held['clone'].update(nontrivial_fraction=.2)
        def gate():
            return readiness(model, league, held, max_ece=.05, min_families=32)
        self.assertTrue(gate()['eligible'])
        # Neither an old assessment nor repeated recordings can hide behind their totals.
        counts = held['q']['counts']
        for change, reason in ((dict(unverified=1), 'unverified-comparison/q'),
                               (dict(comparable=0, refused=64), 'unverified-comparison/q'),
                               (dict(comparable=8, refused=52, undecided=4), 'insufficient-coverage/q')):
            held['q']['counts'] = dict(counts, **change)
            self.assertIn(reason, gate()['reasons'])
        held['q']['counts'] = {k: counts[k] for k in ('source', 'families', 'episodes', 'censored')}
        self.assertIn('unverified-comparison/q', gate()['reasons'])
        held['q']['counts'] = counts
        held['q']['uniform_gain']['low'] = 0.
        self.assertIn('unproven-action-ranking', gate()['reasons'])
        held['q']['menu_gain']['base']['pessimistic']['low'] = -.2
        self.assertIn('unproven-full-menu/base', gate()['reasons'])
        held['q']['informative_families'] = 1
        self.assertIn('insufficient-action-contrasts', gate()['reasons'])
        held['q']['counts'].update(censored=10)
        self.assertIn('insufficient-coverage/q', gate()['reasons'])
        held['q']['choices_differ'] = 0
        self.assertIn('indistinguishable-outcomes', gate()['reasons'])
        held['openings'] = league['openings']
        self.assertIn('reused-holdout', gate()['reasons'])

    def test_stream_shuffle_once_and_partial_batch(self):
        batches = list(shards.batches(iter(range(125)), 16, Random(7)))
        self.assertEqual(sorted(i for b in batches for i in b), list(range(125)))
        self.assertEqual(len(batches[-1]), 13)

    @unittest.skipUnless(find_spec('torch'), 'install torch to test the offline learner')
    def test_registry_append_only_restore_and_stale_champion_rejection(self):
        from training.loop.networks import Networks
        with tempfile.TemporaryDirectory() as directory:
            reg = Registry(directory)
            # Isolate ledger mechanics in a temporary registry. No public release or fit.
            for i in range(2):
                spec = Networks(2, seed=i).export(REFERENCE)
                key = digest(spec)
                archive.write(reg.root/'models'/f'{key}.json.gz', spec)
                reg._append('promote', reg.history(), key, reason='ledger fixture', report=None)
            first, second = reg.history()
            self.assertEqual(reg.current(), second['new'])
            with self.assertRaisesRegex(ValueError, 'changed'):
                reg.rollback(first['new'], expected=None, reason='stale')
            with self.assertRaisesRegex(ValueError, 'never'):
                reg.rollback(digest('absent'), expected=second['new'], reason='absent')
            reg.rollback(first['new'], expected=second['new'], reason='fixture reversal')
            self.assertEqual(reg.current(), first['new'])
            self.assertEqual(len(reg.history()), 3)


if __name__ == '__main__':
    unittest.main()
