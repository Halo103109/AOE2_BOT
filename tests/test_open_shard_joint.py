"""No engine. Real formal history, packages and coordinator with handwritten replay answers."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_open_history as h
from tools import loop_open_parallel as cli
from training.loop import archive, protocol
from open_parallel import coordinator, guard, history, ledger, safeio, shard, source


# Each child receives just one replay unit. These hand-written answers exercise the
# production join and publication path, not the simulator or independent replay itself.
ANSWER = """
from pathlib import Path
import json,sys
task = Path(sys.argv[-1])
t = json.loads(task.read_bytes())
p = t['piece']
pos = t['positions'][0]
answers = json.loads(Path(sys.argv[1]).read_bytes())[str(pos)]
key = str(p.get('choice_idx', 'parent'))
item = dict(position=pos, ok=True, job=t['job'], piece=p, **answers[key])
task.with_name('result.json').write_text(json.dumps(dict(kind=t['kind'], items=[item])))
"""


class ReadTests(unittest.TestCase):
    def test_swap_after_inventory_and_at_open(self):
        for mode in ('symlink', 'parent', 'fifo', 'file', 'in-place'):
            with self.subTest(mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root/'inside'/'proof'
                path.parent.mkdir()
                path.write_bytes(b'good')
                other = root/'outside'
                other.mkdir()
                (other/path.name).write_bytes(b'fake')
                stats = dict(hashes=0, bytes=0, hash_seconds=0.)
                self.assertEqual(history.Snapshot(lambda: [path], stats).files[path], ledger.describe(path))
                opened = os.open
                changed = []

                def swap(name, flags, *a, **kw):
                    if name == path.name and not changed:
                        changed.append(name)
                        self.assertTrue(flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK)
                        if mode == 'parent':
                            path.parent.rename(root/'old')
                            path.parent.symlink_to(other)
                        elif mode == 'in-place':
                            st = path.stat()
                            path.write_bytes(b'fake')
                            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
                        else:
                            path.rename(root/'old')
                            if mode == 'fifo':
                                os.mkfifo(path)
                            elif mode == 'file':
                                path.write_bytes(b'fake')
                            else:
                                path.symlink_to(other/path.name)
                    return opened(name, flags, *a, **kw)

                with patch.object(os, 'open', swap), patch.object(safeio, 'file_digest') as consume:
                    with self.assertRaises((ValueError, OSError)):
                        history.Snapshot(lambda: [path], stats)
                    self.assertEqual(changed, [path.name])
                    consume.assert_not_called()

    def test_gate_direct_reads_use_inventory_and_restore_producer(self):
        with TemporaryDirectory() as tmp, h.world(Path(tmp)):
            root = Path(tmp)
            home, cell = h.fixture(root)
            part = h.open_part(root)
            outside = root/'unregistered.json.gz'
            outside.write_bytes(b'inert placeholder')
            producer = part.source
            old = producer.archive.read
            with part.history.gate_reads():
                self.assertEqual(producer.archive.read(home/'protocol.json.gz'), part.frozen)
                self.assertTrue(producer.tool._file_desc(cell/'protocol.json.gz'))
                with patch.object(safeio, 'reader') as consume:
                    for read in (producer.tool.load, producer.archive.read, producer.gate._tool()._file_desc):
                        with self.assertRaisesRegex(ValueError, 'unexpected history gate path'):
                            read(outside)
                    consume.assert_not_called()
            self.assertIs(producer.archive.read, old)

    def test_never_hash_unregistered_or_sealed_files(self):
        with TemporaryDirectory() as tmp, h.world(Path(tmp)):
            root = Path(tmp)
            home, cell = h.fixture(root)
            for target in (cell/'reference/test/games/x', cell/'pilot/unknown',
                           cell/'reference/train/games'/('a'*64)/'summary.json.gz',
                           cell.parent/(cell.name[:-16]+'unknown')/'protocol.json.gz',
                           home/'reference/test/games/x', home/'open/unknown',
                           home/'pilot/replayed/unknown.json.gz'):
                with self.subTest(target):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(b'inert placeholder')
                    seen = []
                    read = safeio.reader

                    @contextmanager
                    def track(path, *args):
                        seen.append(path)
                        with read(path, *args) as f:
                            yield f

                    with patch.object(safeio, 'reader', track), self.assertRaises(ValueError):
                        h.survey(root)
                    self.assertNotIn(target, seen)
                    target.unlink()
                    d = target.parent
                    while not any(d.iterdir()):
                        d.rmdir()
                        d = d.parent


class JointTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.enterContext(h.world(root))
        self.home, _ = h.fixture(root, n=0)
        h.add(self.home, 4, 5)
        self.desk = ledger.Desk(self.home.parent, self.home)
        self.enterContext(patch.object(source.Part, 'claim', lambda p: None))
        self.enterContext(patch.object(guard, 'foreign', return_value=[]))
        self.enterContext(patch.object(shard, '_check_profile', return_value={}))
        self.enterContext(patch.object(coordinator, 'POLL', .01))
        for name in shard.PROFILE_FILES:
            (root/name).write_bytes(b'{}')
        self.args = dict(engine=root, profile=root, limits=coordinator.Limits(
            2, worker_gib=.01, reserve_gib=.01, disk_gib=0))
        self.answers = root/'answers.json'
        self.launch = [sys.executable, '-B', '-c', ANSWER, str(self.answers)]
        self.specs = [dict(output=str(root/f'pack-{i}'), positions=[i]) for i in (1, 2)]

    def export(self, **kw):
        return shard.export_shards(h.open_part(self.root), {}, packs=self.specs, **self.args, **kw)

    def returns(self):
        exported = self.export()['packs']
        remote = self.root/'remote'/self.home.name
        shutil.copytree(self.home, remote)
        h.add(remote, 0, 2)
        part = h.open_part(self.root)
        packs, answers = [], {}
        for pos, spec in enumerate(exported, 1):
            manifest = ledger.load(Path(spec['output'])/shard.TASK_INDEX)['body']
            task, = manifest['tasks']
            folder = part.folder(pos)
            paths = [folder.parents[1]/source.SCHEDULE, *(folder/n for n in source.FILES)]
            if task['require_fork_replay']:
                paths.append(part.proof_path(pos, source.FORKS))
            result = self.root/f'result-{pos}'
            result.mkdir()
            prefix = shard._expected_item_prefix(task)
            tar = shard._pack_tar(result/shard.RESULT_TAR, {f'{prefix}/{p}': remote/p for p in paths})
            item = {k: task[k] for k in ('ordinal', 'split', 'split_ordinal', 'job', 'artifact',
                                         'attempt', 'require_fork_replay')}
            body = {k: manifest[k] for k in ('shard_id', 'study_folder', 'binding', 'registration',
                                             'engine', 'profile', 'producer')}
            body.update(schema=shard.RESULT_SCHEMA, task_seal=spec['task_seal'], complete=True, tar=tar,
                        items=[dict(item, state='played', files=sorted(map(str, paths)))])
            seal = shard._dump_sealed(result/shard.RESULT_INDEX, protocol, body)
            packs.append(dict(result=str(result), seal=seal))
            proof = archive.read(remote/part.proof_path(pos, source.PARENT))
            group, = archive.read(remote/folder/'evidence.json.gz')['branches']
            answers[pos] = {str(i): dict(row_digest=protocol.digest(row)) for i, row in enumerate(group)}
            answers[pos]['parent'] = dict(found={k: proof[k] for k in shard.BASE_PROOF_KEYS})
        ledger.dump(self.answers, answers)
        return packs

    def receive(self, packs, say=None):
        return shard.import_shards(h.open_part(self.root), {}, packs=packs, **self.args, say=say,
                                   launch=self.launch, branch_parallel=True)

    def test_cli_reversed_join_and_duplicate(self):
        packs = self.returns()[::-1]
        manifest = self.root/'in.json'
        ledger.dump(manifest, packs)
        args = ['shard-import-batch', '--engine', self.root, '--profile', self.root,
                '--data-root', self.root, '--sheet', self.root/'open-study-test.json',
                '--workers', '2', '--branch-parallel', '--manifest', manifest,
                '--worker-gib', '.01', '--reserve-gib', '.01', '--disk-gib', '0']
        part = h.open_part(self.root)
        with patch.object(source, 'Part', return_value=part), patch.object(cli, 'emit') as emit, \
                patch.object(cli, 'progress'), patch.object(shard, '_registration_binding',
                                                           wraps=shard._registration_binding) as reg:
            self.assertEqual(cli.main(list(map(str, args)), launch=self.launch), 0)
            self.assertEqual(reg.call_count, 1)
        done = emit.call_args.args[0]
        self.assertEqual([p['published'] for p in done['packs']], [[], [1, 2]])
        for pack in done['packs']:
            replay = pack['verified_replay']
            self.assertEqual((replay['branch_parallel'], replay['activity']['tasks']), (True, 3))
            self.assertLessEqual(replay['observed_workers'], 2)
        self.assertEqual([p['status'] for p in self.receive(packs)['packs']], ['duplicate']*2)
        rows = ledger.events(self.desk.folder)[0]
        self.assertEqual([r['position'] for r in rows if r['event'] == 'verify_started'], [2]*3+[1]*3)
        self.assertEqual([r['position'] for r in rows if r['event'] == 'published'], [1, 1, 2, 2])

    def test_changed_arm_refuses_one_pack_without_publishing_the_other(self):
        packs = self.returns()
        answers = ledger.load(self.answers)
        answers['1']['0']['row_digest'] = protocol.digest('changed payment or ending')
        ledger.dump(self.answers, answers)
        refused = self.receive(packs)
        self.assertEqual([r['status'] for r in refused['packs']], ['refused', 'imported'])
        self.assertIn('fork ended differently', refused['packs'][0]['reason'])
        self.assertEqual((refused['waiting'], refused['ready']), ([2], []))
        self.assertFalse(any(r['event'] == 'published' for r in ledger.events(self.desk.folder)[0]))

    def test_paused_group_has_one_authenticated_receipt_and_no_repeat(self):
        packs = self.returns()[::-1]
        count = 0

        def stop(row):
            nonlocal count
            if row['stage'] == 'verify-started':
                count += 1
                if count == 3:
                    os.kill(os.getpid(), signal.SIGINT)

        paused = self.receive(packs, stop)
        self.assertEqual((paused['status'], paused['unprocessed']), ('paused', [1]))
        self.assertEqual(paused['packs'][0]['paused']['replayed'], [2])
        self.assertFalse(any(r['event'] == 'published' for r in ledger.events(self.desk.folder)[0]))
        done = self.receive(packs)
        self.assertEqual(done['packs'][0]['verified_replay']['reused'], [2])
        self.assertEqual(done['ready'], [1, 2])
        events = ledger.events(self.desk.folder)[0]
        self.assertEqual(sum(r['event'] == 'verify_started' for r in events), 6)
        self.assertEqual(sum(r['event'] == 'published' for r in events), 4)

    def test_busy_authority_fork_prevents_import_even_on_one_worker(self):
        packs = self.returns()
        claim = self.desk.claim('shard-verify', h.open_part(self.root).keys[1], suffix='forks_branch-p000-c001')
        self.args['limits'].workers = 1
        with guard.lock(claim):
            stopped = self.receive(packs)
            self.assertEqual((stopped['stopped'], stopped['unprocessed']), ('worker-held', [0, 1]))
        self.assertFalse(any(r['event'] == 'verify_started' for r in ledger.events(self.desk.folder)[0]))

    def tamper(self, stage, target, *, remove=False):
        def say(row):
            if row['stage'] == stage and row['index'] == 0:
                if remove:
                    target.unlink()
                else:
                    st = target.stat()
                    data = target.read_bytes()
                    target.write_bytes(data[:-1]+bytes([data[-1]^1]))
                    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
        return say

    def interrupted(self, stage, target, **kw):
        say = self.tamper(stage, target, **kw)
        if stage == 'shard-export':
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.export(say=say)
            self.assertEqual([Path(s['output']).exists() for s in self.specs], [True, False])
            self.assertEqual(len(shard._load_records(self.desk, protocol)), 1)
        else:
            packs = self.returns()
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.receive(packs, say)
            self.assertEqual([r['state'] for r in shard._load_records(self.desk, protocol)], ['imported', 'open'])
            part = h.open_part(self.root)
            self.assertTrue((self.home/part.folder(1)/'summary.json.gz').is_file())
            self.assertFalse((self.home/part.folder(2)).exists())

    def test_export_old_proof(self):
        self.interrupted('shard-export', self.home/h.open_part(self.root).proof_path(5, source.FORKS))

    def test_export_binding(self):
        self.interrupted('shard-export', self.desk.folder/'binding.json')

    def test_export_profile(self):
        self.interrupted('shard-export', self.root/shard.PROFILE_FILES[0])

    def test_import_old_proof_removed(self):
        self.interrupted('shard-import', self.home/h.open_part(self.root).proof_path(5, source.PARENT), remove=True)

    def test_import_new_proof(self):
        self.interrupted('shard-import', self.home/h.open_part(self.root).proof_path(1, source.FORKS))

    def test_import_registration(self):
        self.interrupted('shard-import', self.home/'open/registration.json.gz')
