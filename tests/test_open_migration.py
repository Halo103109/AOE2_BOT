"""Only public plans and invented records. No match, model, live archive or SIM checkout."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tools import loop_open_compare as pair, loop_open_migrate as move, loop_open_study as tool
from training.loop import archive, engines, games, protocol, study
from training.loop.protocol import digest
from training.open_data import gate, migration, proofs, sheet
from training.referee_data import collection, package, schema
from training.referee_value import readiness

OLD, NEW = sheet.load(), sheet.load(migration.TARGET)
CELL = migration.plans(NEW)[0]
FORMAL = migration.plans(NEW)[-1]


class Plans(unittest.TestCase):
    def test_independent_recalibration_with_same_rules_and_controls(self):
        report = migration.preflight()
        self.assertEqual(report, json.loads((pair.ROOT/'docs/rl-open-migration-preflight.json').read_bytes()))
        self.assertEqual(digest(dict(report, status='registered')), migration.CONTRACT)
        self.assertEqual(report['status'], 'plans-only')
        self.assertFalse(report['training_eligible'])
        self.assertEqual(engines.settings(NEW['common']['engine']), schema.PIN_V4)
        self.assertEqual(readiness.build(schema.V4), schema.V4.build)
        self.assertEqual(OLD['common']['profile'], NEW['common']['profile'])
        for k in ('source', 'target'):
            self.assertEqual(report[k]['openings'], 924)
            self.assertEqual([part['tasks'] for part in report[k]['parts']], [64]*4+[832])
        self.assertEqual(len(migration.candidates(NEW)), 10)
        for a, b in zip(migration.candidates(OLD), migration.candidates(NEW), strict=True):
            self.assertEqual({k for k in a if a[k] != b[k]}, {'name', 'salt', 'first_seed', 'engine'})
            if 'purpose' in b:
                self.assertEqual(b['purpose'], study.PILOT)
            else:
                self.assertEqual(sheet.owner(b)[0], NEW)
        for name in ('smoke', *pair.CELLS):
            a, b = (pair.plan(arm, name) for arm in pair.PINS)
            self.assertEqual(dict(a, engine=schema.PIN_V4), b)
            self.assertEqual(b['purpose'], study.PILOT)
            self.assertEqual(sheet.jobs(a), sheet.jobs(b))
            self.assertTrue(migration.seeds(migration.allocation(NEW)).isdisjoint(
                n for group in study.assignments(b).values() for n in group))

    def test_cross_sheet_and_cross_partition_collisions(self):
        for key in ('first_seed', 'name', 'salt'):
            other = deepcopy(NEW)
            other['matrix']['cells'][1][key] = OLD['formal'][key]
            with self.assertRaisesRegex(ValueError, 'shared'):
                migration.separate(OLD, other)
        parts = migration.allocation(NEW)
        sealed = parts[FORMAL['name']]['referee'][0]
        with self.assertRaisesRegex(ValueError, 'not one of its studies'):
            sheet.claim(dict(CELL, salt='another', name='reused', first_seed=sealed))
        parts[FORMAL['name']]['referee'][0] = parts[CELL['name']]['calibration'][0]
        with self.assertRaisesRegex(ValueError, 'repeated opening'):
            migration.seeds(parts)
        with self.assertRaisesRegex(ValueError, 'mixed package'):
            package.check_seal(['dev', 'test'], None)
        with self.assertRaisesRegex(ValueError, 'wrong partition'):
            list(games.schedule(CELL['cases'], study.assignments(CELL)['dev'], ['rule'], ['pressure'],
                                salt=CELL['salt'], split='train', stage='reference'))
        with patch.object(sheet, 'jobs', return_value=[{'same': True}]):
            with self.assertRaisesRegex(ValueError, 'duplicate job'):
                migration.separate(OLD, NEW)

    def test_no_undeclared_new_engine_or_crossed_build(self):
        self.assertNotIn(schema.PIN_V4['kernel'], engines.UNDECLARED)
        for key in schema.PIN_V4:
            bad = dict(schema.PIN_V4, **{key: '0'*len(schema.PIN_V4[key])})
            with self.assertRaisesRegex(ValueError, 'engine_not_registered'):
                schema.version_for(bad)
        for plan, wrong in ((CELL, schema.V2), (CELL, schema.V3), (migration.plans(OLD)[0], schema.V4)):
            with self.assertRaisesRegex(ValueError, 'unregistered_producer'):
                collection.Frozen(dict(plan=plan, openings=study.assignments(plan), profile=plan['profile'],
                                       engine=wrong.build, entries={}, pool=''))
        bogus = dict(schema.V2.sources, sim=schema.PIN_V4['build'])
        self.assertIsNone(proofs.producer(dict(plan=CELL, engine=digest(bogus)), dict(code=bogus)))
        with self.assertRaisesRegex(ValueError, 'not one of its studies'):
            sheet.claim(dict(FORMAL, engine=schema.PIN_V2))

    def test_compare_reports_first_divergent_beat_and_missing_tail(self):
        first = dict(issued=[[0, 'x'], [6, 'y'], [12, 'z']], menus=[[0, 1]], production_paid=[])
        other = dict(issued=[[0, 'x'], [6, 'z']], menus=[[0, 1]], production_paid=[[0, [20, 0, 0, 0]]])
        diff = pair.compare(first, other)
        self.assertIsNone(diff['menus']['first_difference'])
        self.assertEqual(diff['issued']['first_difference'], dict(index=1, old=[6, 'y'], new=[6, 'z']))
        self.assertIsNone(diff['production_paid']['first_difference']['old'])

    def test_timing_requires_matching_resources_and_expected_forks(self):
        rows = [dict(channels=pair.compare(dict(forks=[]), dict(forks=[])))]
        arms = {arm: dict(times=dict(collect=dict(workers=2, degraded=False))) for arm in pair.PINS}
        self.assertEqual(pair.verdict(rows, arms, 'smoke', 2), 'NO_FORK')
        self.assertEqual(pair.verdict(rows, arms, '3000-parents', 2), 'MATCHED')
        arms['new']['times']['collect']['workers'] = 1
        self.assertEqual(pair.verdict(rows, arms, '3000-parents', 2), 'RESOURCE_MISMATCH')
        rows[0]['channels']['frames'] = dict(first_difference={'index': 0})
        self.assertEqual(pair.verdict(rows, arms, '3000-parents', 2), 'DIFFERENT')


class Isolation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.old, self.new = self.root/'old', self.root/'new'
        self.old.mkdir()

    def test_refuse_reuse_nested_and_redirected_root_before_write(self):
        (self.root/'alias').symlink_to(self.old, target_is_directory=True)
        for dest in (self.old, self.old/'inner', self.root/'alias/new', self.root/'alias'):
            with self.assertRaises(ValueError):
                move.destination(self.old, dest, self.root/'engine', self.root/'profile')
        self.assertEqual(list(self.old.iterdir()), [])
        self.assertFalse(self.new.exists())

    def test_only_the_registered_build_may_freeze_and_nothing_can_fit(self):
        base = tool._base(self.new)
        run = NS(base=base, home=base/'sample', study=NS(config=CELL, id=digest('unit'), engine=schema.V4.build))
        with self.assertRaisesRegex(ValueError, 'register a new data root'):
            gate.permit(run, 'freeze')
        self.assertFalse(self.new.exists())
        record = dict(migration.preflight(), status='registered', previous=dict(studies={'unit': {}}),
                      studies={digest(CELL): run.study.id, digest(FORMAL): digest('formal')},
                      producer=dict(revision=migration.producer_revision(), sources=pair.transfer.sources()))
        archive.write(base/migration.MARKER, record)
        gate.permit(run, 'freeze')
        gate.permit(run, 'play')
        with patch.object(migration, 'producer_sources', return_value={}):
            with self.assertRaisesRegex(ValueError, 'other migration'):
                gate.permit(run, 'play')
        run.study.id = digest('other')
        with self.assertRaisesRegex(ValueError, 'other migration'):
            gate.permit(run, 'play')
        run.study.config = migration.plans(OLD)[0]
        with self.assertRaisesRegex(ValueError, 'dedicated'):
            gate.permit(run, 'freeze')
        run.study.config, run.study.id = FORMAL, digest('formal')
        with self.assertRaisesRegex(ValueError, 'never selected'):
            gate.permit(run, 'fit', ['clone'])
        with self.assertRaisesRegex(ValueError, 'no admission'):
            gate._admitted(NEW, base, run.home, run.study.id, {'clone'})
        archive.write(base/'openings/42.json.gz', {})
        with self.assertRaisesRegex(ValueError, 'foreign reservation'):
            gate.permit(run, 'freeze')

    def test_original_proof_still_valid_but_never_for_new_code(self):
        job = sheet.jobs(CELL)[0]
        summary = dict(match=digest('match'), ending='timeout', probes=[])
        evidence = dict(snapshot=protocol.sealed(dict(branch=summary['match'], tape=[])),
                        decisions=[], branches=[], probes=[])
        old = dict(plan=migration.plans(OLD)[0], engine=schema.V2.build)
        new = dict(plan=CELL, engine=schema.V4.build)
        prior = dict(code=schema.V2.sources)
        legacy = proofs.expected(old, prior, job, summary, proofs.FORKS, evidence)
        path = Path('pilot/replayed-forks')/(digest(job)+'.json.gz')
        archive.write(self.old/path, legacy)
        archive.write(self.new/path, legacy)
        self.assertEqual(proofs.producer(old, prior), migration.LEGACY)
        self.assertIsNone(proofs.problem(self.old, old, prior, job, summary, proofs.FORKS, lambda: evidence))
        why = proofs.problem(self.new, new, dict(code=schema.V4.sources), job, summary, proofs.FORKS, lambda: evidence)
        self.assertIn('study', why)
        self.assertIn('code', why)

    def test_original_lease_resumes_without_becoming_a_new_claim(self):
        from training.open_parallel import ledger, shard

        def desk(root, name, code):
            base = tool._base(root)
            binding = dict(study=digest(name), code=code)
            home = base/(name+'-'+binding['study'][:16])
            home.mkdir(parents=True)
            return ledger.Desk(base, home), binding

        def lease(where, binding, ident):
            sid = f'shard-{ident:04}-0123456789ab'
            body = dict(schema=shard.TASK_SCHEMA, shard_id=sid, binding=binding, tasks=[dict(ordinal=1)])
            shard._save_record(where, protocol, dict(schema=shard.RECORD_SCHEMA, state='open', shard_id=sid,
                                                     task_body=body, task_seal=digest(body)))

        old, first = desk(self.old, OLD['formal']['name'], schema.V2.sources)
        new, second = desk(self.new, FORMAL['name'], schema.V4.sources)
        lease(old, first, 1)
        before = gate._stamp([self.old])
        self.assertFalse(shard.open_positions(new, protocol, second))
        with self.assertRaisesRegex(ValueError, 'another study'):
            shard.open_positions(old, protocol, second)
        lease(new, second, 1)
        # The serial entry point shares the same desk. A non-overlapping split remains possible.
        run = NS(base=new.home.parent, home=new.home, _permit=lambda stage: None,
                 study=NS(id=second['study'], frozen=dict(plan=FORMAL, openings=study.assignments(FORMAL))))
        with patch.object(tool.pilot, 'build_id', return_value=second['code']):
            with self.assertRaisesRegex(ValueError, 'leased'), tool._writer(NEW, run, NS(split='train', upto=1)):
                self.fail('duplicate claim')
            with tool._writer(NEW, run, NS(split='dev', upto=1)):
                with self.assertRaisesRegex(ValueError, 'another coordinator'):
                    ledger.Desk(run.base, new.home).open('duplicate', second)
        lease(new, second, 2)
        with self.assertRaisesRegex(ValueError, 'overlapping active shard lease'):
            shard.open_positions(new, protocol, second)
        self.assertEqual(set(shard.open_positions(old, protocol, first)), {1})
        self.assertEqual(gate._stamp([self.old]), before)

    def test_history_measurement_cannot_start_another_job(self):
        from training.open_parallel import bench

        def stage(cmd, cwd, log):
            count = int(log.stem != 'history')
            self.assertEqual('--branches' in cmd, log.stem != 'collect')
            return dict(parallel=dict(jobs_started=count, jobs_completed=count, observed_workers=count,
                        degraded=False, peak={}, phases=dict(survey=1), published=[1]*count, lost=[], waiting=[],
                        outside=[], unverified=[], reused=[], stopped=None)), dict(seconds=1)

        with patch.object(bench, '_call', side_effect=stage):
            report = pair.measure('new', 'sim', 'profile', self.root, 1, 1)
        self.assertEqual([item['workers'] for item in report.values()], [1, 1, 0])
