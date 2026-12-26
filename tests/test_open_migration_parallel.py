"""Public v2 contracts and an invented selection. No simulator, games or training."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.loop_open_parallel import package
from training.loop import archive, protocol, study
from training.loop.protocol import digest
from training.open_data import decision, gate, migration, sheet as sheets
from training.referee_data import schema

package()
from open_parallel import coordinator, guard, ledger, safeio, shard, source  # noqa: E402


class MigratedTests(unittest.TestCase):
    def setUp(self):
        root = self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, HOME=str(root)))
        self.prod = prod = source.Source()
        self.base = root/'training/rl-loop'
        self.marker = self.base/migration.MARKER
        self.sheet = sheet = sheets.load(migration.TARGET)
        cells = {c['name']: None for c in sheet['matrix']['cells']}
        self.cell = next(iter(cells))
        cells[self.cell] = dict(parents=dict(status='pass'), q=dict(status='pass'))
        step = decision.decide(sheet, cells)
        for tool in (prod.tool, gate._tool()):
            self.enterContext(patch.object(tool, '_diagnose', return_value=(step, schema.V4.sources)))
        self.enterContext(patch.object(prod.pool, 'build_id', return_value=schema.V4.sources))
        self.enterContext(patch.object(prod.pilot, 'build_id', return_value=schema.V4.sources))
        self.enterContext(patch.object(guard, 'foreign', return_value=[]))
        for name in shard.PROFILE_FILES:
            (root/name).write_bytes(b'{}')

        # Use a stand-in Study with the real allocation, native freeze, reservation
        # checks, prepare, gate, registration verification, order and claim.
        self.studies = {}
        for plan in migration.candidates(sheet):
            frozen = dict(plan=plan, engine=schema.V4.build, openings=study.assignments(plan),
                          pool=digest('pool'), entries={}, rules={}, book={}, profile=plan['profile'], incumbent=None)
            self.studies[digest(plan)] = SimpleNamespace(
                id=digest(frozen), config=plan, frozen=frozen, seeds=frozen['openings'], engine=frozen['engine'],
                pool=lambda: SimpleNamespace(identity=digest('pool'), engine=schema.V4.build, entries={}),
                reference_jobs=lambda split, f=frozen: [j for j in prod.pilot._jobs(f) if j['split'] == split],
                book={}, rules={})
        ref = prod.pilot.reference
        self.enterContext(patch.object(ref, 'use_engine'))
        self.enterContext(patch.object(ref, 'build', lambda p, profile: self.studies[digest(p)]))
        preflight = json.loads((source.OWN/'docs/rl-open-migration-preflight.json').read_bytes())
        self.record = dict(preflight, status='registered', previous=dict(studies={'unit': {}}),
                           studies={k: v.id for k, v in self.studies.items()},
                           producer=dict(revision=prod.revision, sources=migration.producer_sources()))
        archive.write(self.marker, self.record)
        plan = sheets.formal(sheet, self.cell, step['mode'])
        run = self.run_for(plan)
        self.home = run.home
        selected = gate.selection(sheet, run.study.id, step, schema.V4.sources)
        selection = archive.write(run.home/'open'/gate.SELECTION, selected)
        self.freeze(run)
        seeds = migration.allocation(sheet)[plan['name']]['referee']
        sealed = protocol.save(run.home/'open'/prod.tool.SEALED, dict(seeds=seeds))
        self.registration = dict(schema=prod.tool.REGISTRATION, sheet=digest(sheet), study=run.study.id,
                                 decision=step, cell=self.cell, mode=step['mode'], selection=selection,
                                 sealed=sealed, migration=self.record)
        archive.write(run.home/'open'/gate.REGISTRATION, self.registration)

    def run_for(self, plan):
        return self.prod.tool.Experiment(self.studies[digest(plan)], self.base)

    def freeze(self, run):
        run.freeze()
        pilot, frozen = self.prod.pilot, run.study.frozen
        archive.write(run.home/'pilot/order.json.gz',
                      dict(pilot._order(frozen, pilot._jobs(frozen)), code=schema.V4.sources))

    def part(self, name='formal', **kwargs):
        return source.Part(self.prod, self.base, sheet=migration.TARGET, part=name,
                           engine=self.root, profile=self.root, **kwargs)

    def test_formal_claim_and_resume(self):
        original = archive.read
        with patch.object(safeio, 'reader', wraps=safeio.reader) as reader:
            part = self.part()
            self.assertEqual(shard._registration_binding(part)['registration_digest'], digest(self.registration))
            for action in (part.claim, part.claim, self.part(for_worker=True).claim):
                reader.reset_mock()
                action()
                reader.assert_any_call(self.marker, safeio.stamp(self.marker.stat()))
        self.assertIs(archive.read, original)
        with part.history.gate_reads():
            self.assertEqual(archive.read(self.marker, digest(self.record)), self.record)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                archive.read(self.marker, digest('other'))
            for path in (self.marker.with_suffix('.bak'), self.home/migration.MARKER,
                         self.base/'openings/..'/migration.MARKER):
                with self.assertRaisesRegex(ValueError, 'unexpected history gate path'):
                    archive.read(path)

    def test_cell_checks_the_same_marker_before_and_after_claim(self):
        self.freeze(self.run_for(sheets.cell(self.sheet, self.cell)))
        part = self.part(self.cell)
        with patch.object(safeio, 'reader', wraps=safeio.reader) as reader:
            part.claim()
            reader.assert_any_call(self.marker, safeio.stamp(self.marker.stat()))
        self.replace_marker()
        with self.assertRaisesRegex(ValueError, 'changed'):
            part.claim()
        self.part(self.cell).claim()

    def replace_marker(self):
        pending = self.root/'new-marker'
        pending.write_bytes(self.marker.read_bytes())
        pending.replace(self.marker)

    def test_same_bytes_replaced_during_prepare_or_cached_claim(self):
        ref = self.prod.pilot.reference
        prepare = ref.prepare

        def replace(*args, **kwargs):
            run = prepare(*args, **kwargs)
            self.replace_marker()
            return run

        with patch.object(ref, 'prepare', replace), self.assertRaisesRegex(ValueError, 'changed'):
            self.part()
        part = self.part()
        part.claim()
        self.replace_marker()
        with self.assertRaisesRegex(ValueError, 'changed'):
            part.claim()
        part = self.part()
        part.claim()
        self.marker.unlink()
        # The native handoff fallback is never sufficient on an authority.
        self.assertEqual(migration.guard(part.run, freeze=False), self.record)
        with self.assertRaises(FileNotFoundError):
            part.claim()
        with self.assertRaises(FileNotFoundError):
            self.part()

    def test_swap_at_open_and_changed_registration_cannot_pass_a_warm_gate(self):
        part = self.part()
        part.claim()
        original = os.open
        swapped = []

        def race(name, flags, *args, **kwargs):
            if name == migration.MARKER and not swapped:
                self.assertTrue(flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK)
                self.replace_marker()
                swapped.append(name)
            return original(name, flags, *args, **kwargs)

        with patch.object(os, 'open', race), patch.object(gzip, 'GzipFile') as decode:
            with self.assertRaisesRegex(ValueError, 'changed before read'):
                part.claim()
            decode.assert_not_called()
        self.assertEqual(swapped, [migration.MARKER])
        part = self.part()
        part.claim()
        reg = self.home/'open'/gate.REGISTRATION
        reg.unlink()
        archive.write(reg, dict(self.registration, migration=dict(self.record, previous=dict(studies={'x': {}}))))
        with self.assertRaisesRegex(ValueError, 'changed'):
            part.claim()

    def test_redirected_corrupt_or_wrong_marker(self):
        raw = self.marker.read_bytes()
        saved = self.root/'original'
        self.marker.rename(saved)
        for redirect in (lambda: self.marker.symlink_to(saved), lambda: os.mkfifo(self.marker)):
            redirect()
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                self.part()
            self.marker.unlink()
        self.marker.hardlink_to(saved)
        with self.assertRaisesRegex(ValueError, 'linked migration marker'):
            self.part()
        self.marker.unlink()
        self.marker.write_bytes(b'not gzip')
        with self.assertRaises(gzip.BadGzipFile):
            self.part()
        self.marker.write_bytes(gzip.compress(json.dumps(dict(body=self.record, sha256=digest({}))).encode()))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.part()
        # Even a separately valid record cannot replace the registered provenance.
        self.marker.unlink()
        archive.write(self.marker, dict(self.record, previous=dict(studies={'other': {}})))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            self.part()
        self.marker.write_bytes(raw)
        self.base.rename(self.root/'saved-root')
        self.base.symlink_to(self.root/'saved-root', target_is_directory=True)
        with self.assertRaises(OSError):
            self.part()

    def test_resealed_wrong_contract_build_or_study_even_with_matching_registration(self):
        reg = self.home/'open'/gate.REGISTRATION
        for key in ('schema', 'sources', 'revision', 'studies', 'previous'):
            with self.subTest(key=key):
                bad = deepcopy(self.record)
                if key in ('revision', 'sources'):
                    bad['producer'][key] = '0'*40 if key == 'revision' else {}
                else:
                    bad[key] = 'other' if key == 'schema' else {'studies': {}}
                self.marker.unlink()
                reg.unlink()
                archive.write(self.marker, bad)
                archive.write(reg, dict(self.registration, migration=bad))
                with self.assertRaisesRegex(ValueError, 'other migration'):
                    self.part()

    def failure_pack(self, part, spec):
        """Return a failed attempt, never a recording, so no replay worker can start."""
        manifest, seal = shard._read_task_pack(spec['output'], protocol, spec['task_seal'])
        self.assertEqual({m['path'] for m in manifest['tar']['members']}, set(source.COPIES))
        self.assertNotIn('migration', manifest['registration'])
        task, = manifest['tasks']
        pos = task['ordinal']
        failed = dict(job=part.jobs[pos-1], pool=part.frozen['pool'], error='ValueError', reason='fixture')
        prefix = shard._expected_item_prefix(task)
        stage = self.root/'stage'
        folder = part.folder(pos)
        schedule, failure = folder.parents[1]/source.SCHEDULE, folder/f'failed-{digest(failed)}.json.gz'
        archive.write(stage/schedule, part.schedule(task['split']))
        archive.write(stage/failure, failed)
        result = self.root/f'result-{pos}'
        result.mkdir()
        paths = [schedule, failure]
        tar = shard._pack_tar(result/shard.RESULT_TAR, {f'{prefix}/{p}': stage/p for p in paths})
        item = {k: task[k] for k in ('ordinal', 'split', 'split_ordinal', 'job', 'artifact',
                                     'attempt', 'require_fork_replay')}
        body = {k: manifest[k] for k in ('shard_id', 'study_folder', 'binding', 'registration',
                                         'engine', 'profile', 'producer')}
        body.update(schema=shard.RESULT_SCHEMA, task_seal=seal, complete=True, tar=tar,
                    items=[dict(item, state='failed', files=sorted(map(str, paths)))])
        return dict(result=str(result), seal=shard._dump_sealed(result/shard.RESULT_INDEX, protocol, body))

    def test_export_and_import_recheck_between_packs_and_resume(self):
        self.enterContext(patch.object(shard, '_check_profile', return_value={}))
        opts = dict(engine=self.root, profile=self.root, limits=coordinator.Limits(
            1, worker_gib=.01, reserve_gib=.01, disk_gib=0))
        exports = [dict(output=str(self.root/f'pack-{i}'), positions=[i]) for i in (1, 2)]
        desk = ledger.Desk(self.base, self.home)

        def replace(row):
            if row['stage'] in ('shard-export', 'shard-import') and row['index'] == 0:
                self.replace_marker()

        with self.assertRaisesRegex(ValueError, 'changed'):
            shard.export_shards(self.part(), {}, packs=exports, say=replace, **opts)
        self.assertEqual([Path(p['output']).exists() for p in exports], [True, False])
        self.assertEqual(len(shard._load_records(desk, protocol)), 1)
        resumed = self.part()
        self.assertEqual(resumed.history.stats['load'], 'identity-changed')
        done = shard.export_shards(resumed, {}, packs=exports, **opts)
        self.assertEqual([p['status'] for p in done['packs']], ['duplicate', 'exported'])
        packs = [self.failure_pack(resumed, spec) for spec in done['packs']]
        warm = self.part()
        self.assertEqual(warm.history.stats['load'], 'authenticated')
        with self.assertRaisesRegex(ValueError, 'changed'):
            shard.import_shards(warm, {}, packs=packs, say=replace, **opts)
        self.assertEqual([r['state'] for r in shard._load_records(desk, protocol)], ['imported', 'open'])
        self.assertFalse((self.home/warm.folder(2)).exists())
        done = shard.import_shards(self.part(), {}, packs=packs, **opts)
        self.assertEqual([p['status'] for p in done['packs']], ['duplicate', 'imported'])
        self.assertEqual((done['failed'], done['ready']), ([1, 2], []))
