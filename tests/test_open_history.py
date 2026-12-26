"""Hand-written archives with real schedules, seat rows, Q execution and both proof roles.

No simulator or match. Run with PYTHONPATH=tests python3 -B -m unittest tests.test_open_history
or use PYTHONPATH=tests python3 -B -m tests.bench_open_history for cross-process counters.
"""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import threading
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_referee_collection as cases
from tests.test_open_study import small
from tools.loop_open_parallel import package
from training.loop import archive, pool, proof, protocol
from training.loop.protocol import digest
from training.open_data import gate, proofs, sheet as sheets
from training.referee_data import collection, schema

code = package()
from open_parallel import cache, coordinator, history, ledger, local, report, shard, source  # noqa: E402


def fixture(root, n=2, profile=schema.V3):
    sheet = small(1)
    sheet['matrix']['rules'].update(min_contrast_families=1, min_outcome_families=0)
    sheet['matrix']['families'] = dict.fromkeys(sheet['matrix']['families'], 1)
    cell = sheet['matrix']['cells'][0]['name']
    path = root/'open-study-test.json'
    path.write_text(json.dumps(sheet))
    producer = source.Source()
    base = root/'data/training/rl-loop'

    def freeze(plan):
        frozen = collection.Frozen(cases.protocol(plan, engine=profile.build))
        home = base/frozen.name
        order = dict(producer.pilot._order(frozen.body, producer.pilot._jobs(frozen.body)), code=profile.sources)
        archive.write(home/'protocol.json.gz', frozen.body)
        archive.write(home/'pilot/order.json.gz', order)
        for sp in source.SPLITS:
            archive.write(home/'reference'/sp/source.SCHEDULE, dict(
                pool=frozen.pool, entries=frozen.entries, engine=frozen.engine,
                jobs=frozen.jobs(sp), settings=frozen.settings(sp)))
        return home

    diagnostic = freeze(sheets.cell(sheet, cell))
    add(diagnostic, 0, 6)
    step, code_id = producer.tool.diagnosis(sheet, base)
    assert step['status'] == 'selected' and step['mode'] == 'full', step
    home = freeze(sheets.formal(sheet, cell, step['mode']))
    selection = gate.selection(sheet, collection.Frozen.open(home).id, step, code_id)
    archive.write(home/'open'/gate.SELECTION, selection)
    protocol.save(home/'open'/producer.tool.SEALED, {})
    archive.write(home/'open'/gate.REGISTRATION, dict(
        schema=producer.tool.REGISTRATION, sheet=digest(sheet), study=selection['study'], decision=step,
        cell=cell, mode=step['mode'], selection=digest(selection), sealed=digest({})))
    add(home, 0, n)
    return home, diagnostic


def add(home, start, stop):
    frozen = collection.Frozen.open(home)
    order = archive.read(home/'pilot/order.json.gz')
    for identity, job in frozen.planned()[start:stop]:
        root = home/'reference'/job['split']
        summary = cases.record(root, frozen, identity, job, cases.snapshot(frozen, job, menu=2))
        folder = root/'games'/identity['key']
        summary.update(economy=None, diagnostics={})
        for side in ('subject', 'opponent'):
            summary[side].update(dict.fromkeys(('military', 'losses', 'workers', 'income', 'issued', 'paid',
                                               'completed', 'refused', 'accepted_trace', 'paid_trace'), 0))
        (folder/'summary.json.gz').unlink()
        archive.write(folder/'summary.json.gz', summary)
        ev = archive.read(folder/'evidence.json.gz')
        for role, name in source.FOLDERS.items():
            archive.write(home/'pilot'/name/f'{digest(job)}.json.gz',
                          proofs.expected(frozen.body, order, job, summary, role, ev))


@contextmanager
def world(root):
    """Replace only the simulator side of inspection and use a private temporary authority."""
    def cell(part, name, **kw):
        return source.Part(part.source, part.base, sheet=part.path, part=name, session=part.session,
                           read_cache=part._read_cache)

    def schedule(part, split):
        if split not in part._schedules:
            part._schedules[split] = archive.read(part.home/'reference'/split/source.SCHEDULE)
        return part._schedules[split]

    with ExitStack() as stack:
        for scope in (patch.dict(os.environ, HOME=str(root)), patch.object(sheets, 'FOLDER', root),
                      patch.object(collection, 'PUBLIC_RULES', digest(cases.RULES)),
                      patch.object(pool, 'build_id', lambda: schema.V3.sources),
                      patch.object(proof, 'reopen', lambda *a: None),
                      patch.object(source.Part, 'cell', cell), patch.object(source.Part, 'schedule', schedule),
                      patch.object(source.Part, 'options', lambda p, sp: schedule(p, sp)['settings']),
                      patch.object(source.Part, 'pool', lambda p: SimpleNamespace(
                          identity=p.frozen['pool'], engine=p.frozen['engine'], entries=p.frozen['entries']))):
            stack.enter_context(scope)
        yield


def open_part(root, **kw):
    gate._KEPT.clear()  # each call must stand on its own
    return source.Part(source.Source(source.OWN), root/'data/training/rl-loop',
                       sheet=root/'open-study-test.json', part='formal', **kw)


@contextmanager
def locked(part, kind=source.GAME):
    c = coordinator.Coordinator(part, dict(sheet=str(part.path), part='formal'), kind,
                                engine='.', profile='.', limits=coordinator.Limits(
                                    1, worker_gib=.01, reserve_gib=.01, disk_gib=0))
    c.desk.open('test', part.binding())
    try:
        yield c
    finally:
        c.desk.close()


def survey(root, kind=source.GAME):
    part = open_part(root)
    with locked(part, kind) as c:
        c._survey()
        if kind == source.GAME:
            for pos in part.recorded():
                for role in source.FOLDERS:
                    part.proved(pos, role, describe=c.evidence.describe_path)
        else:
            assert not c._todo()
        c._unmoved()
    return part


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(world(self.root))
        self.home, self.cell = fixture(self.root)
        self.desk = ledger.Desk(self.home.parent, self.home).folder
        self.note = self.desk/history.NAME

    def test_incremental(self):
        part = survey(self.root)
        self.assertEqual(part.history.stats['games_full'], 2)
        self.assertTrue(self.note.is_file())
        warm = survey(self.root)
        self.assertEqual(warm.history.stats['games_hit'], 2)
        self.assertEqual(warm.history.stats['diagnosis_hits'], 1)
        self.assertEqual(part.step(), warm.step())
        self.assertEqual(part.progress(), warm.progress())
        add(self.home, 2, 4)
        grown = survey(self.root)
        self.assertEqual((grown.history.stats['games_hit'], grown.history.stats['games_full']), (2, 2))

    def test_status_worker_and_replay_are_read_only(self):
        part = survey(self.root)
        baseline = report.status(part), shard.shard_status(part)
        before = self.note.read_bytes()
        with patch.object(source.Part, 'proof', side_effect=AssertionError('parsed history')):
            worker = open_part(self.root, for_worker=True)
            self.assertEqual(worker.history.stats['diagnosis_hits'], 1)
            with patch.object(proofs, 'problem', side_effect=AssertionError('decoded certified proof')):
                self.assertEqual((report.status(worker), shard.shard_status(worker)), baseline)
                self.assertEqual(worker.history.stats['report_hits'], 2)
            for role in source.FOLDERS:
                self.assertEqual(survey(self.root, role).history.stats['games_hit'], 2)
        self.assertEqual(self.note.read_bytes(), before)

    def test_status_rechecks_changed_proofs_without_certifying_them(self):
        part = survey(self.root)
        before = self.note.read_bytes()
        path = self.home/part.proof_path(1, source.FORKS)
        path.unlink()
        archive.write(path, dict(branches=False))
        reader = open_part(self.root)
        with patch.object(proofs, 'problem', wraps=proofs.problem) as check:
            state = shard.shard_status(reader)['progress']['splits']['train']
            self.assertEqual(check.call_count, 2)
            self.assertEqual(state['replayed-forks'], state['played']-1)
        self.assertEqual(self.note.read_bytes(), before)

    def test_neither_a_digest_nor_a_rewritten_journal_mints_a_hit(self):
        survey(self.root)
        _, data = self.note.read_bytes().split(b'\n', 1)
        body = json.loads(data)
        body['cells'][self.cell.name]['parents']['status'] = 'fail'
        self.note.write_bytes(digest(body).encode()+b'\n'+cache._encode(body))
        for reason, damage in (
                ('invalid-mac', lambda: None),
                ('invalid-mac', lambda: self.note.write_bytes(b'torn')),
                ('journal-changed', lambda: (self.desk/'events.jsonl').unlink()),
                ('journal-changed', lambda: self._rewrite_journal()),
                ('missing', self.note.unlink)):
            with self.subTest(reason):
                damage()
                part = survey(self.root)
                self.assertEqual(part.history.stats['load'], reason)
                self.assertEqual(part.history.stats['games_full'], 2)
                self.assertEqual(part.step()['status'], 'selected')
                self.assertTrue(part.history.stats['written'])
        with (self.desk/'events.jsonl').open('ab') as f:
            f.write(b'{"event":"later"}\n')
        self.assertEqual(survey(self.root).history.stats['games_hit'], 2)

    def _rewrite_journal(self):
        path = self.desk/'events.jsonl'
        raw = path.read_bytes()
        path.write_bytes(raw.replace(b'"run": "test"', b'"run": "fake"', 1))
        self.assertNotEqual(path.read_bytes(), raw)

    def test_same_size_and_mtime_for_every_input(self):
        part = survey(self.root)
        folder = part.recorded()[1]
        for path in [*(folder/n for n in source.FILES),
                     *(self.home/part.proof_path(1, role) for role in source.FOLDERS),
                     folder.parents[1]/source.SCHEDULE,
                     *(self.home/n for n in source.COPIES), self.home/'open'/gate.SELECTION,
                     self.home/'open'/gate.REGISTRATION, self.home/'open'/part.source.tool.SEALED,
                     next(self.cell.glob('reference/train/games/*/recording.json.gz')),
                     next(self.cell.glob('reference/train/games/*/evidence.json.gz')),
                     next(self.cell.glob('pilot/replayed-forks/*.json.gz'))]:
            with self.subTest(path):
                raw, st = path.read_bytes(), path.stat()
                path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
                try:
                    if 'open' in path.parts:
                        invalid = open_part(self.root)
                        self.assertEqual(invalid.history.stats['load'], 'identity-changed')
                        with self.assertRaises((ValueError, OSError)):
                            invalid.source.tool.registered(invalid.sheet, invalid.home)
                    else:
                        with self.assertRaises((ValueError, OSError, EOFError)):
                            survey(self.root)
                finally:
                    path.write_bytes(raw)
                    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))

    def test_inventory_replacement_and_missing_proof(self):
        pos = 1
        part = survey(self.root)
        pf = self.home/part.proof_path(pos, source.PARENT)
        extra = pf.with_name('foreign.json.gz')
        extra.write_bytes(pf.read_bytes())
        with self.assertRaisesRegex(ValueError, 'unexpected history'):
            survey(self.root)
        extra.unlink()
        original = pf.read_bytes()
        pf.unlink()
        with self.assertRaisesRegex(ValueError, 'proof missing'):
            survey(self.root)
        pf.write_bytes(original)
        new = survey(self.root)
        self.assertEqual(new.history.stats['games_full'], 1)
        folder = new.recorded()[pos]
        folder.rename(self.root/'old')
        shutil.copytree(self.root/'old', folder)
        self.assertEqual(survey(self.root).history.stats['games_full'], 1)
        ev = folder/'evidence.json.gz'
        ev.unlink()
        ev.symlink_to(self.root/'old'/ev.name)
        with self.assertRaisesRegex(ValueError, 'unsafe history'):
            survey(self.root)

    def test_proof_added_to_unproved_game_is_checked(self):
        pf = next(self.home.glob('pilot/replayed/*.json.gz'))
        raw = pf.read_bytes()
        pf.unlink()
        survey(self.root)
        archive.write(pf, dict(branches=False))
        with self.assertRaisesRegex(ValueError, 'no proof'):
            survey(self.root)
        pf.write_bytes(raw)
        self.assertEqual(survey(self.root).history.stats['games_full'], 1)

    def test_version_change_and_missing_private_key(self):
        first = survey(self.root)
        with patch.object(history, 'verifier', return_value=digest('other verifier')):
            self.assertEqual(open_part(self.root).history.stats['load'], 'identity-changed')
        with patch.object(source.Source, 'describe', return_value=dict(revision='other producer')):
            self.assertEqual(open_part(self.root).history.stats['load'], 'identity-changed')
        with patch.object(pool, 'build_id', return_value=dict(schema.V3.sources, sim=digest('other sim'))):
            with self.assertRaisesRegex(ValueError, 'another producer or simulator'):
                survey(self.root)
        self.assertEqual(first.binding(), open_part(self.root).binding())
        next(self.root.glob('*.key')).unlink()
        self.assertEqual(survey(self.root).history.stats['load'], 'no-local-key')
        self.assertEqual(survey(self.root).history.stats['games_hit'], 2)

    def test_aba_during_audit_and_change_before_publication(self):
        actual = source.Part.inspect_and_row
        def replace(part, pos, *args, **kw):
            result = actual(part, pos, *args, **kw)
            path = part.home/part.folder(pos)/'recording.json.gz'
            st, original = path.stat(), path.read_bytes()
            path.write_bytes(b'x'*len(original))
            path.write_bytes(original)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
            return result
        with patch.object(source.Part, 'inspect_and_row', replace), self.assertRaisesRegex(ValueError, 'changed'):
            survey(self.root)
        self.assertFalse(self.note.exists())
        part = survey(self.root)
        with locked(part) as c:
            c._survey()
            (self.home/part.proof_path(1, source.FORKS)).unlink()
            with self.assertRaisesRegex(ValueError, 'changed'):
                c._unmoved()

    def test_only_publisher_extensions_are_allowed_and_guarded(self):
        part = survey(self.root)
        with locked(part) as c:
            self.assertEqual(set(c._survey()), {1, 2})
            add(self.home, 2, 3)
            with self.assertRaisesRegex(ValueError, 'after publication'):
                c._unmoved()
            folder = part.folder(3)
            proof_names = [part.proof_path(3, role) for role in source.FOLDERS]
            part.history.published([*(folder/n for n in source.FILES), *proof_names])
            c._unmoved()
            (self.home/proof_names[-1]).write_bytes(b'altered')
            with self.assertRaisesRegex(ValueError, 'after publication'):
                c._unmoved()

    def test_low_space_and_unsafe_key_never_authorize_reuse(self):
        with patch.object(coordinator, '_disk_free', return_value=0):
            self.assertEqual(survey(self.root).history.stats['games_full'], 2)
        self.assertFalse(self.note.exists())
        self.assertIsNone(local.key())
        survey(self.root)
        key = next(self.root.glob('*.key'))
        key.chmod(0o644)
        self.assertIsNone(local.key())
        before = self.note.read_bytes()
        self.assertEqual(survey(self.root).history.stats['games_full'], 2)
        self.assertEqual(self.note.read_bytes(), before)

    def test_reader_during_interrupted_atomic_write(self):
        survey(self.root)
        before = self.note.read_bytes()
        add(self.home, 2, 3)
        readings = []
        def interrupted(tmp, path):
            self.assertEqual(self.note, path)
            reader = threading.Thread(target=lambda: readings.append(local.read(path, history.LIMIT)))
            reader.start()
            reader.join()
            raise OSError('interrupted')
        with patch.object(os, 'replace', interrupted):
            self.assertTrue(survey(self.root).history.stats['write_failed'])
        self.assertEqual(readings, [before])
        self.assertEqual(self.note.read_bytes(), before)
        self.assertFalse(list(self.desk.glob('.audit-*')))
        self.assertEqual(survey(self.root).history.stats['games_full'], 1)

    def test_replay_receipt_needs_local_authentication_and_exact_journal(self):
        part = open_part(self.root)
        with locked(part) as c:
            c._survey()
            seal = digest('pack')
            folder = shard._receipts(c.desk, 'example', seal)
            folder.mkdir(parents=True)
            facts = shard._receipt_facts(c, dict(ordinal=1, split='train', job=part.keys[0],
                                                 require_fork_replay=True),
                                         {'reference/evidence.json.gz': dict(sha256=digest('ev'))},
                                         True, source.FORKS, digest('proof'), seal, shard._verifier())
            note = dict(position=1, pid=42, result_seal=seal, exit=0)
            c.desk.add('verify_done', ok=True, **note)
            note.update(run=c.desk.run, finished_at='now')
            body = shard._receipt(c, facts, note)
            def read(value, expected=facts):
                shard._dump_sealed(folder/'0001.json', protocol, value)
                return shard._replayed_before(folder, expected, protocol, shard._own_replays(c.desk))
            self.assertEqual(read(body), note)
            self.assertIsNone(read(dict(body, replay=dict(note, finished_at='forged'))))
            self.assertIsNone(read(dict(facts, replay=note)))  # public seal plus a real journal row
            self.assertIsNone(read(body, dict(facts, replay_branches=False)))
            c.desk.add('later')
            self.assertEqual(read(body), note)
            self._rewrite_journal()
            self.assertIsNone(read(body))

    def test_export_import_and_duplicate_on_a_warm_prefix(self):
        """Exercise real pack handling and publication with a hand-written replay answer."""
        self.enterContext(patch.object(source.Part, 'claim', lambda p: None))
        self.enterContext(patch.object(coordinator.guard, 'foreign', return_value=[]))
        self.enterContext(patch.object(shard, '_check_profile', return_value={}))
        for name in shard.PROFILE_FILES:
            (self.root/name).write_bytes(b'{}')
        args = dict(engine=self.root, profile=self.root, limits=coordinator.Limits(
            1, worker_gib=.01, reserve_gib=.01, disk_gib=0))
        part = open_part(self.root)
        pack = self.root/'pack'
        exported = shard.export_shard(part, {}, output=pack, positions=[3], **args)
        manifest = ledger.load(pack/shard.TASK_INDEX)['body']
        self.assertEqual({m['path'] for m in manifest['tar']['members']}, set(source.COPIES))
        task, = manifest['tasks']
        remote = self.root/'remote'/self.home.name
        shutil.copytree(self.home, remote)
        add(remote, 2, 3)
        folder = part.folder(3)
        paths = [folder.parents[1]/source.SCHEDULE, *(folder/n for n in source.FILES)]
        if task['require_fork_replay']:
            paths.append(part.proof_path(3, source.FORKS))
        result = self.root/'result'
        result.mkdir()
        prefix = shard._expected_item_prefix(task)
        tar = shard._pack_tar(result/shard.RESULT_TAR, {f'{prefix}/{p}': remote/p for p in paths})
        item = {k: task[k] for k in ('ordinal', 'split', 'split_ordinal', 'job', 'artifact', 'attempt',
                                     'require_fork_replay')}
        body = {k: manifest[k] for k in ('shard_id', 'study_folder', 'binding', 'registration',
                                         'engine', 'profile', 'producer')}
        body.update(schema=shard.RESULT_SCHEMA, task_seal=exported['task_seal'], complete=True, tar=tar,
                    items=[dict(item, state='played', files=sorted(map(str, paths)))])
        seal = shard._dump_sealed(result/shard.RESULT_INDEX, protocol, body)
        seen = []

        def reply(coord, prefix, tasks, accept, **kw):
            task, = tasks
            item, = task['items']
            seen.append(item['position'])
            proof_doc = archive.read(remote/part.proof_path(3, source.FORKS))
            row = dict(position=3, result_seal=seal, pid=42, exit=0, processor_seconds=0.)
            coord.desk.add('verify_done', ok=True, **row)
            accept(task, dict(position=3, ok=True, state='played', files=item['game_files'],
                              replay_branches=True, proof_role=source.FORKS, proof_digest=digest(proof_doc)), row)
            return [], 1

        self.enterContext(patch.object(coordinator.Coordinator, '_run_replays', reply))
        warm = open_part(self.root)
        out = shard.import_shard(warm, {}, result_dir=result, seal=seal, **args)
        self.assertEqual((out['published'], out['verified_replay']['with_forks']), ([3], [3]))
        self.assertEqual(warm.history.stats['games_hit'], 2)
        again = open_part(self.root)
        self.assertTrue(shard.import_shard(again, {}, result_dir=result, seal=seal, **args)['duplicate'])
        self.assertEqual((seen, again.history.stats['games_full']), ([3], 1))
        for path in [*paths, part.proof_path(3, source.FORKS)]:
            self.assertEqual(ledger.describe(self.home/path), ledger.describe(remote/path))

    def test_new_stage_with_identical_files_still_requires_payment_and_fork_replay(self):
        p = survey(self.root)
        stage = self.root/'stage'
        p.prepare_stage(stage)
        folder = p.folder(1)
        names = [folder.parents[1]/source.SCHEDULE, *(folder/n for n in source.FILES)]
        for path in names:
            (stage/path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.home/path, stage/path)
        files = {str(n): ledger.describe(stage/n) for n in names}
        with patch.object(proof, 'prove', side_effect=ValueError('replay required')) as verify:
            with self.assertRaisesRegex(ValueError, 'replay required'):
                shard.verify_staged_game(p, 1, stage, files, require_fork_replay=False)
            self.assertTrue(verify.call_args.kwargs['branches'])
        rec = stage/folder/'recording.json.gz'
        recording = archive.read(rec)
        recording['q'][0][0]['execution']['charged'] += 1
        rec.unlink()
        summary = stage/folder/'summary.json.gz'
        doc = dict(archive.read(summary), recording=archive.write(rec, recording))
        summary.unlink()
        archive.write(summary, doc)
        with self.assertRaises(ValueError):
            p.check_game(1, stage, {str(n): ledger.describe(stage/n) for n in names})


class EarlierProofTests(unittest.TestCase):
    def test_registered_legacy_nine_field_history(self):
        with TemporaryDirectory() as tmp, world(Path(tmp)), patch.object(
                pool, 'build_id', return_value=schema.V2.sources):
            root = Path(tmp)
            home, _ = fixture(root, profile=schema.V2)
            pf = next(home.glob('pilot/replayed-forks/*.json.gz'))
            self.assertEqual(set(archive.read(pf)), shard.BASE_PROOF_KEYS)
            cold, warm = survey(root), survey(root)
            self.assertEqual(cold.step(), warm.step())
            self.assertEqual(cold.progress(), warm.progress())
            self.assertEqual(warm.history.stats['games_hit'], 2)
            value = archive.read(pf)
            pf.unlink()
            archive.write(pf, dict(value, frames=True))
            with self.assertRaisesRegex(ValueError, 'no proof'):
                survey(root)


if __name__ == '__main__':
    unittest.main()
