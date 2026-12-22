"""Plan checks and IO smoke tests only. Never sample a training game or update weights."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

from loop_cases import SIM, REFERENCE
from training.loop import archive, data, shards, study
from training.loop.experiment import Experiment
from training.loop.protocol import digest
from training.loop.registry import Registry
from training.loop.splits import RESERVED_SEEDS, partition


def fixture_plan():
    p = study.load_plan()
    p.update(name='synthetic', known=['pressure'], unseen=['screen-pressure'], anchors=['base'])
    p['cases'] = [dict(name='tiny', lineup=['@', '?'], game=dict(teams=[None, None], limit_s=3))]
    p['settings'].update(economy_s=3, probes=[0])
    p['gate'].update(min_families=2, draws=100)
    p['families'] = {k: 2 for k in p['families']}
    p['policy'].update(families_per_update=2, updates=2, dev_per_update=1)
    p['learner'].update(min_families=2, device='cpu', width=8)
    return p


class FixturesOnly(Experiment):
    def _record(self, root, pool, jobs, **kwargs):
        return super()._record(root, pool, jobs, source='synthetic', **kwargs)


@SIM
class ProtocolTest(unittest.TestCase):
    def test_plan_is_pure_and_never_reuses_holdouts(self):
        p = study.load_plan()
        a = study.Study(p)
        b = study.Study(p)
        self.assertEqual(a.id, b.id)
        numbers = [n for family in a.seeds.values() for n in family]
        self.assertEqual(len(set(numbers)), len(numbers))
        self.assertTrue(RESERVED_SEEDS.isdisjoint(numbers))
        self.assertTrue(all(partition('opening-'+str(n), p['salt']) == 'test'
                            for group in ('test', 'league') for n in a.seeds[group]))
        self.assertEqual(a.describe()['status'], 'configuration-only')
        with tempfile.TemporaryDirectory() as path:
            run = Experiment(a, path)
            self.assertEqual(run.status()['artifacts'], [])
            self.assertFalse(any(Path(path).iterdir()))
        p['unseen'] = [p['known'][0]]
        with self.assertRaisesRegex(ValueError, 'holdout'):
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
        with tempfile.TemporaryDirectory() as path, patch('training.loop.__main__.emit') as emit:
            main(['plan', '--data-root', path])
            self.assertEqual(emit.call_args.args[0]['status'], 'configuration-only')
            main(['schema'])
            self.assertIn('matchups', emit.call_args.args[0]['tables'])
            self.assertFalse(list(Path(path).iterdir()))


class PersistenceTest(unittest.TestCase):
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
