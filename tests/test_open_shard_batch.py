"""Offline batch acceptance. Synthetic recordings only, no simulator or study data.

The job source, game semantics and replay verdict are synthetic. The CLI, coordinator, locks, history,
archives, replay process management, receipts, resource guards, staging and publication are real.
"""
from __future__ import annotations

from argparse import Namespace
from datetime import datetime, timezone
import errno
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import loop_open_parallel as cli
from training.loop import archive, protocol
from training.loop.protocol import digest

code = cli.package()
from open_parallel import coordinator, guard, ledger, shard, source  # noqa: E402

# One short, isolated Python process per synthetic recording, including in single-worker mode.
CHECK = """
import gzip, hashlib, json, pathlib, sys
task = pathlib.Path(sys.argv[1])
work = json.loads(task.read_bytes())
item, = work['items']
base = pathlib.Path(item['item_stage'])
summary, = base.rglob('summary.json.gz')
doc = json.loads(gzip.decompress(summary.read_bytes()))['body']
record = json.loads(gzip.decompress(summary.with_name('recording.json.gz').read_bytes()))['body']
forks = item['require_fork_replay'] or bool(record['q'])
role = 'forks' if forks else 'parent'
proof = dict(role=role, recording=doc['recording'])
sha = hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
ok = record['paid'] == [item['position'], 10]
row = dict(position=item['position'], ok=ok, error='synthetic payment', state='played',
           replay_branches=forks, proof_role=role, proof_digest=sha, files=item['game_files'])
task.with_name('result.json').write_text(json.dumps(dict(kind=work['kind'], items=[row])))
"""
LAUNCH = [sys.executable, '-B', '-c', CHECK]
LIVE = dict(role='current', proof_contract='unit', code={}, loop='test', siege='test')
REG = dict(gate='v2', mode='full')


def expected(frozen, order, job, summary, role, evidence):
    return dict(role=role, recording=summary['recording'])


class Synthetic(source.Part):
    def __init__(self, root):
        self.base = Path(root)/'rl-loop'
        self.home = self.base/'study'
        self.source = Namespace(
            root=root, describe=lambda: LIVE, protocol=protocol, digest=digest, archive=archive,
            attach_session=lambda *a, **k: None, tool=Namespace(FORMAL='formal', Budget=lambda *a: None),
            pilot=Namespace(_later=lambda home: False), gate=object(), sheets=Namespace(FULL='full'),
            proofs=Namespace(expected=expected, differs=lambda a, b, whole: ['proof'] if a != b else []),
            base=lambda _: self.base)
        self.name, self.watch, self.session, self._read_cache = 'formal', None, None, None
        self.sheet = dict(formal=dict(fork_proof_families=dict(train=1)))
        self.order, self.frozen = dict(code={}), dict(plan=dict(engine={}), pool=digest('pool'))
        self._binding = dict(study=digest(self.frozen), code={})
        self.jobs = [dict(split=split, family=i, seed=i, opponent='unit', reverse=False, seat=1, against=2)
                     for i, split in enumerate(['train']*4+['dev']*2+['calibration']*2, 1)]
        self.keys = [digest(j) for j in self.jobs]
        self._folders = {}
        self._split_positions = {s: [i for i, j in enumerate(self.jobs, 1) if j['split'] == s] for s in source.SPLITS}
        self.prepare_stage(self.home)

    def claim(self):
        pass

    def others(self):
        return []

    def scope(self, upto, split):
        return (self._split_positions[split] if split else list(range(1, len(self.jobs)+1)))[:upto]

    def options(self, split):
        return {}

    def schedule(self, split):
        return dict(split=split)

    def state(self, position, home=None):
        return 'played' if ((home or self.home)/self.folder(position)/'summary.json.gz').is_file() else None

    def recorded(self):
        return {p: self.home/self.folder(p) for p in self.scope(None, None) if self.state(p)}

    def progress(self):
        return dict(played=len(self.recorded()))

    def proved(self, position, role, home=None, **_):
        path = (home or self.home)/self.proof_path(position, role)
        if not path.is_file():
            return False
        summary = archive.read(self.home/self.folder(position)/'summary.json.gz')
        source.require(archive.read(path) == expected(None, None, None, summary, role, None), 'wrong proof')
        return True

    def check_game(self, pos, stage, files):
        source.require(set(files) == self.manifest(pos, stage), 'wrong file set')
        summary = archive.read(stage/self.folder(pos)/'summary.json.gz')
        source.require(summary['job'] == self.jobs[pos-1], 'wrong job')
        return dict(state='played')


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.dict(os.environ, HOME=str(self.root)))
        self.part = Synthetic(self.root/'auth')
        self.desk = ledger.Desk(self.part.base, self.part.home)
        self.said = []
        self.options = dict(engine=self.root, profile=self.root, limits=coordinator.Limits(1, worker_gib=.05,
                            reserve_gib=.05, disk_gib=.01), launch=LAUNCH, say=self.said.append)
        for attr, value in (('_registration_binding', REG), ('_producer_binding', LIVE), ('_check_profile', {})):
            self.enterContext(patch.object(shard, attr, return_value=value))
        self.enterContext(patch.object(coordinator, 'POLL', .01))

    def exports(self, *positions):
        return [dict(output=str(self.root/f'task-{pos}'), positions=[pos]) for pos in positions]

    def export(self, packs):
        return shard.export_shards(self.part, {}, packs=packs, **self.options)

    def receive(self, *packs):
        return shard.import_shards(self.part, {}, packs=list(packs), **self.options)

    def records(self):
        return shard._load_records(self.desk, protocol)

    def events(self, name):
        return [r for r in ledger.events(self.desk.folder)[0] if r['event'] == name]

    def result(self, pack, error=None):
        task = ledger.load(Path(pack['output'])/shard.TASK_INDEX)['body']
        path = Path(pack['output']+'-result-'+str(error))
        path.mkdir()
        body = {k: task[k] for k in ('shard_id', 'study_folder', 'binding', 'registration', 'engine',
                                     'profile', 'producer')}
        files, items = {}, []
        for t in task['tasks']:
            pos = t['ordinal']
            folder = self.part.folder(pos)
            stage = self.root/'raw'/path.name/shard._expected_item_prefix(t)
            archive.write(stage/'reference'/t['split']/source.SCHEDULE, self.part.schedule(t['split']))
            q = [1, 2] if pos in (1, 2) else []
            rec = archive.write(stage/folder/'recording.json.gz', dict(q=q, paid=[pos, 0 if error == 'pay' else 10]))
            ev = dict.fromkeys(shard.EVIDENCE_KEYS)
            ev.update(branches=q, probes=[])
            summary = dict.fromkeys(shard.SUMMARY_KEYS)
            summary.update(job=self.part.jobs[pos-1], recording=rec, probes=[],
                           evidence=archive.write(stage/folder/'evidence.json.gz', ev))
            archive.write(stage/folder/'summary.json.gz', summary)
            if t['require_fork_replay'] and error != 'missing':
                proof = expected(None, None, None, summary, source.FORKS, ev)
                archive.write(stage/self.part.proof_path(pos, source.FORKS), {} if error == 'proof' else proof)
            rels = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
            files.update({shard._expected_item_prefix(t)+'/'+rel: stage/rel for rel in rels})
            item = {k: t[k] for k in ('ordinal', 'split', 'split_ordinal', 'job', 'artifact', 'attempt',
                                      'require_fork_replay')}
            items.append(dict(item, state='played', files=rels))
        body.update(schema=shard.RESULT_SCHEMA, task_seal=pack['task_seal'], complete=True, items=items,
                    tar=shard._pack_tar(path/shard.RESULT_TAR, files))
        if error == 'path':
            body['tar']['members'][0]['path'] = '../journal'
        if error == 'engine':
            body['engine'] = dict(wrong=True)
        seal = shard._dump_sealed(path/shard.RESULT_INDEX, protocol, body)
        return dict(result=str(path), seal=seal)

    def cli_batch(self, stage, packs, exit_code=0):
        manifest = self.root/'requests.json'
        ledger.dump(manifest, packs)
        argv = [stage, '--engine', str(self.root), '--profile', str(self.root), '--data-root', str(self.root),
                '--manifest', str(manifest), '--worker-gib', '.05', '--reserve-gib', '.05', '--disk-gib', '.01']
        lines = []
        with patch.object(source, 'Source', return_value=self.part.source) as producer, \
                patch.object(source, 'Part', return_value=self.part) as part, \
                patch.object(cli, 'progress', lines.append), patch.object(cli, 'emit') as emit, \
                patch.object(coordinator.Coordinator, '_survey', autospec=True,
                             side_effect=coordinator.Coordinator._survey) as survey:
            self.assertEqual(cli.main(argv, launch=LAUNCH), exit_code)
            self.assertEqual((producer.call_count, part.call_count, survey.call_count), (1, 1, 1))
        for name in ('shard-init', 'shard-history'):
            self.assertEqual(sum(r['stage'] == name for r in lines), 1)
        return emit.call_args.args[0]

    def test_single_and_batch_bytes_and_counts(self):
        # Give both arms a non-empty, already checked history and a published parent proof.
        warm = self.result(self.export(self.exports(5))['packs'][0])
        self.assertEqual(self.receive(warm)['ready'], [5])
        self.said.clear()
        shutil.copytree(self.root/'auth', self.root/'single')
        single = Synthetic(self.root/'single')
        requests = self.exports(1, 2)
        start = datetime(2026, 12, 26, tzinfo=timezone.utc)
        with patch.object(shard, '_utc_now', return_value=start):
            old = [shard.export_shard(single, {}, output=self.root/str(i), positions=[i], **self.options)
                   for i in (1, 2)]
            new = self.cli_batch('shard-export-batch', requests)
        self.assertEqual([x['stage'] for x in self.said].count('shard-history'), 2)
        for a, b in zip(old, new['packs'], strict=True):
            for key in ('tasks', 'positions', 'shard_id', 'task_seal'):
                self.assertEqual(a[key], b[key])
            for name in (shard.TASK_INDEX, shard.TASK_TAR):
                self.assertEqual((Path(a['output'])/name).read_bytes(), (Path(b['output'])/name).read_bytes())
        results = [self.result(p) for p in reversed(new['packs'])]
        for spec in results:
            shard.import_shard(single, {}, result_dir=spec['result'], seal=spec['seal'], **self.options)
        self.assertEqual([x['stage'] for x in self.said].count('shard-history'), 4)
        out = self.cli_batch('shard-import-batch', results)
        for report in (new, out):
            self.assertEqual((report['history']['recorded'], report['history']['proofs']), (1, 1))
            if __name__ == '__main__':
                timing = {k: report[k] for k in ('status', 'init_seconds', 'history', 'total_seconds')}
                timing['pack_seconds'] = [p['seconds'] for p in report['packs']]
                timing['replay_seconds'] = [p['verified_replay']['seconds'] for p in report['packs']
                                            if 'verified_replay' in p]
                print(json.dumps(timing))
        self.assertEqual((out['ready'], out['waiting'], out['pending_proofs']), ([1, 2], [], []))
        self.assertEqual([r['published'] for r in out['packs']], [[], [1, 2]])
        self.assertEqual([r['verified_replay']['with_forks'] for r in out['packs']], [[2], [1]])
        def snapshot(home):
            return {p.relative_to(home): p.read_bytes() for p in home.rglob('*') if p.is_file()}
        self.assertEqual(snapshot(single.home), snapshot(self.part.home))
        self.assertEqual([r['position'] for r in self.events('verify_done')], [5, 2, 1])
        self.assertTrue(all(r['pid'] != os.getpid() for r in self.events('verify_done')))
        self.assertEqual([r['status'] for r in self.receive(*results)['packs']], ['duplicate']*2)
        self.assertEqual(len(self.events('verify_done')), 3)
        self.assertEqual(len(self.events('published')), 6)

    def test_one_lock_throughout_and_receipts_only_after_local_replay(self):
        seen = []
        def locked(row):
            if row['stage'] in ('shard-export', 'shard-import'):
                self.assertIsNone(guard.lock(self.desk.folder/'coordinator.lock'))
                seen.append(row['stage'])
        self.options.update(say=locked)
        a, b = [self.result(p) for p in self.export(self.exports(1, 2))['packs']]
        with patch.object(coordinator.Coordinator, '_run_replays', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.receive(a, b)
        self.assertEqual(self.events('verify_done'), [])
        self.assertEqual([r['state'] for r in self.records()], ['open', 'open'])
        self.assertEqual(self.receive(a, a, b)['ready'], [1, 2])
        self.assertEqual(seen, ['shard-export']*2+['shard-import']*3)
        self.assertEqual([r['position'] for r in self.events('verify_done')], [1, 2])
        runs = {r['run'] for r in self.events('verify_done')}
        self.assertEqual(len(runs), 2)
        self.assertEqual({int(run.rpartition('-')[2]) for run in runs}, {os.getpid()})

    def test_preflight_and_lease_exclusion(self):
        a, b = self.exports(1, 2)
        for invalid in (dict(b, positions=[1]), dict(b, positions=[2, 2]), dict(b, split='dev'),
                        dict(b, split='test'), dict(b, positions=[9]), dict(b, count=1),
                        dict(b, output=a['output']), dict(b, output=a['output']+'/nested'),
                        dict(b, output=self.part.home/'forbidden'), dict(b, ttl_hours=0)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.export([a, invalid])
        with self.assertRaisesRegex(ValueError, 'mandatory'):
            self.export([dict(a, fork_replay='none')])
        self.assertEqual(self.records(), [])
        self.assertFalse(Path(a['output']).exists())
        with self.desk.open('other', self.part.binding()).held:
            with self.assertRaisesRegex(ValueError, 'another coordinator'):
                self.export([a, b])
        self.desk.close()
        packs = [dict(output=str(self.root/str(i)), count=1, split=s)
                 for i, s in enumerate(['train', 'dev', 'calibration', 'train'])]
        first = self.export(packs)
        self.assertEqual([p['positions'] for p in first['packs']], [[1], [5], [7], [2]])
        with self.assertRaisesRegex(ValueError, 'already leased'):
            self.export([a])
        self.assertEqual([p['status'] for p in self.export(packs)['packs']], ['duplicate']*4)
        self.assertEqual(len(self.records()), 4)
        with (Path(packs[1]['output'])/shard.TASK_TAR).open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'archive damaged'):
            self.export(packs)

    def test_export_pause_between_lease_and_rename(self):
        requests = self.exports(1, 2, 5)
        rename = os.rename
        def fail(src, dst):
            if str(dst) == requests[1]['output']:
                raise OSError(errno.ENOSPC, 'synthetic')
            rename(src, dst)
        with patch.object(os, 'rename', fail):
            out = self.cli_batch('shard-export-batch', requests, 75)
        self.assertEqual((out['resume_index'], out['status']), (1, 'paused'))
        pending = self.records()[1]
        self.assertTrue(pending['export_pending'])
        self.assertEqual(shard.open_positions(self.desk, protocol).keys(), {1, 2})
        out = self.export(requests)
        self.assertEqual([p['status'] for p in out['packs']], ['duplicate', 'recovered', 'exported'])
        self.assertEqual(out['packs'][1]['task_seal'], pending['task_seal'])
        self.assertEqual(len(self.records()), 3)

    def test_retry_does_not_silently_move_count_to_the_next_game(self):
        specs = [dict(output=self.root/f'p-{i}', count=1) for i in range(2)]
        pack = shard._pack_tar
        def second(path, files):
            if (self.root/'p-0').exists():
                raise OSError(errno.EDQUOT, 'synthetic')
            return pack(path, files)
        with patch.object(shard, '_pack_tar', second):
            self.assertEqual(self.export(specs)['status'], 'paused')
        shard.export_shard(self.part, {}, output=self.root/'other', count=1, **self.options)
        with self.assertRaisesRegex(ValueError, 'already leased'):
            self.export(specs)
        self.assertFalse((self.root/'p-1').exists())
        self.assertEqual(shard.open_positions(self.desk, protocol).keys(), {1, 2})

    def test_pending_attempt_after_power_loss_is_not_an_active_game(self):
        result = self.result(self.export(self.exports(1))['packs'][0])
        with patch.object(shard, '_drain_ordered_publication', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.receive(result)
        name = self.records()[0]['task_body']['tasks'][0]['attempt']
        # Model a crash one rename earlier. A complete task/result pair still has a temporary name.
        attempt = self.desk.folder/'attempts'/name
        pending = attempt.with_name(f'.pending-{name}-42')
        attempt.rename(pending)
        self.assertEqual(self.receive(result)['ready'], [1])
        self.assertFalse(pending.exists())
        self.assertEqual(len(self.events('verify_done')), 1)

    def test_full_journal_after_final_record_cannot_downgrade_import(self):
        a, b = [self.result(p) for p in self.export(self.exports(1, 2))['packs']]
        add = ledger.Desk.add
        def fail(desk, event, **facts):
            if event == 'shard_imported':
                raise OSError(errno.ENOSPC, 'synthetic')
            return add(desk, event, **facts)
        with patch.object(ledger.Desk, 'add', fail):
            self.assertEqual(self.receive(a, b)['status'], 'paused')
        self.assertEqual([r['state'] for r in self.records()], ['imported', 'open'])
        self.assertEqual(self.receive(a, b)['ready'], [1, 2])
        self.assertEqual(len(self.events('verify_done')), 2)

    def test_explicit_release_rejects_late_pack(self):
        with patch.object(shard, '_utc_now', return_value=datetime(2020, 1, 1, tzinfo=timezone.utc)):
            a, b = self.export(self.exports(1, 5))['packs']
        res = self.result(a)
        with self.assertRaisesRegex(ValueError, 'leased'):
            self.export([dict(output=self.root/'other', positions=[1])])
        done = shard.release_shard(self.part, {}, expired=True, **self.options)
        self.assertEqual(done['released'], [a['shard_id'], b['shard_id']])
        retry = self.export([dict(output=self.root/'retry', positions=[1])])['packs'][0]
        self.assertEqual(retry['tasks'][0]['attempt_number'], 2)
        self.assertEqual(self.receive(res)['status'], 'refused')
        self.assertEqual(self.events('verify_started'), [])

    def test_bad_pack_isolated_and_waiting_not_ready(self):
        a, b, c = self.export(self.exports(1, 2, 5))['packs']
        good = self.result(a)
        altered = self.result(a, 'tar')
        with (Path(altered['result'])/shard.RESULT_TAR).open('ab') as f:
            f.write(b'changed')
        bad = [dict(good, seal='0'*64), altered, *(self.result(a, why) for why in
                                                 ('missing', 'proof', 'engine', 'path', 'pay'))]
        out = self.cli_batch('shard-import-batch', [*bad, self.result(b), self.result(c)], 1)
        self.assertEqual([p['status'] for p in out['packs']], ['refused']*len(bad)+['imported']*2)
        self.assertEqual((out['ready'], out['waiting']), ([5], [2]))
        self.assertEqual(self.records()[0]['state'], 'open')
        self.assertEqual([r['position'] for r in self.events('verify_started')], [1, 2, 5])
        self.assertEqual(self.receive(good)['packs'][0]['published'], [1, 2])
        proof = self.part.home/self.part.proof_path(1, source.FORKS)
        proof.write_bytes(b'damaged')
        with self.assertRaises(gzip.BadGzipFile):
            self.export(self.exports(3))
        self.assertFalse(Path(self.exports(3)[0]['output']).exists())

    def test_resource_pause_does_not_inherit_publications(self):
        results = [self.result(p) for p in self.export(self.exports(1, 2, 5))['packs']]
        for target, name, reason in ((guard, 'memory', 'low-memory'), (guard, 'cpu_slots', 'low-cpu'),
                                     (coordinator, '_inodes_free', 'low-inodes')):
            with patch.object(target, name, return_value=0):
                self.assertEqual(self.receive(*results)['packs'][0]['stopped'], reason)
        self.assertEqual(self.events('verify_started'), [])
        free = coordinator._disk_free
        def after_first(path):
            return 0 if self.part.state(1) else free(path)
        with patch.object(coordinator, '_disk_free', after_first):
            out = self.receive(*results)
        self.assertEqual((out['status'], out['ready'], out['unprocessed']), ('paused', [1], [2]))
        self.assertEqual(out['packs'][1]['paused']['placed']['published'], [])
        self.assertEqual(self.receive(*results)['ready'], [1, 2, 5])
        self.assertEqual([r['published'] for r in self.records()], [[1], [2], [5]])

    def test_crash_after_game_before_proof(self):
        results = [self.result(p) for p in self.export(self.exports(1, 2))['packs']]
        with patch.object(shard, 'install_proof_attempt', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.receive(*results)
        self.assertEqual([r['state'] for r in self.records()], ['staging', 'open'])
        self.assertFalse((self.part.home/self.part.proof_path(1, source.FORKS)).exists())
        out = self.receive(*reversed(results))
        self.assertEqual(out['ready'], [1, 2])
        self.assertEqual(out['packs'][0]['waiting'], [2])
        self.assertEqual(out['packs'][1]['verified_replay']['reused'], [1])
        self.assertEqual(self.records()[0]['published'], [1, 2])
        self.assertEqual(len(self.events('published')), 4)
        self.assertEqual(len(self.events('verify_started')), 2)
        proof = self.part.home/self.part.proof_path(1, source.FORKS)
        proof.unlink()
        self.assertEqual(self.receive(results[0])['status'], 'refused')


if __name__ == '__main__':
    unittest.main()
