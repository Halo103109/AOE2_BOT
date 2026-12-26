"""Shard scheduling contracts with hand-written receipts only. No engine or games."""
from argparse import Namespace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_open_shard as base
from tests.loop_cases import q_audit
from training.loop import archive, branches, comparison, protocol
from training.loop.protocol import digest, sealed
from open_parallel import branching as br, coordinator, guard, ledger, local, shard, shard_branch as sb, source, space, worker


class ShardBranchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = dict(family='unit', seed=31, seat=1, against=2, split='train')
        self.key, self.match = digest(self.job), digest('parent')
        frozen = dict(pool=digest('pool'), engine=digest({}), plan=dict(engine={}))
        order = dict(jobs=[self.key], code={})
        pool = Namespace(identity=frozen['pool'], entries=[], engine=frozen['engine'])
        study = Namespace(pool=lambda: pool, reference_jobs=lambda sp: [self.job])
        prod = Namespace(archive=archive, protocol=protocol, digest=digest, _raw_archive_read=archive.read,
                         pilot=Namespace(_jobs=lambda f: [self.job]), branches=branches, comparison=comparison,
                         tool=Namespace(Experiment=lambda study, base: Namespace(study=study)),
                         proofs=None, proof=Namespace(planned_options=lambda *a: dict(tasks=['q'])))
        self.part = sb.RemotePart(prod, study, frozen, order, self.root/'study')
        self.task = dict(job=self.key, position=1, parent=1, kind=worker.SHARD_GAME,
                         claim=str(self.root/'claims/game.lock'), require_fork_replay=False)
        self.fixed = dict(binding=self.part.binding(), job=self.key, position=1)
        self.audit = q_audit(**{k: self.job[k] for k in ('family', 'seed', 'split')}, match=self.match,
                             targets=('win', 'loss', 'unresolved'))
        self.preview = dict(mask=[True]*3, x=[], state=[], expert=0, suggested=0)
        self.rows = [dict(r, **self.preview, seat=1, start=self.audit['start'], tick=60,
                          family='unit', seed=31, split='train', parent=self.match, source='sim-branch',
                          continuation=digest('rule'), score=branches.terminal(r['target']))
                     for r in self.audit['attempts']]

    def probe(self, parent):
        root = parent.folder/'probes'
        ready = dict(self.fixed, schema=br.PROBE_SCHEMA, probe_idx=0, status_idx=0, parent_match=self.match,
                     continuation=digest('rule'), tick=60, tape_frames=1, choices=[0, 1, 2], switch=False,
                     start_sha256=self.audit['start'], preview_digest=digest(self.preview))
        path = root/'probe-000.json.gz'
        archive.write(path, dict(ready, start=dict(sha256=self.audit['start']), preview=self.preview))
        ready.update(file=path.name, desc=ledger.describe(path))
        ledger.dump(root/'probe-000.ready.json', ready)
        return ready

    def finish_parent(self, game, parent, ready):
        meta = dict(self.fixed, schema=br.PARENT_COLLECT_SCHEMA, match=self.match,
                    continuation=digest('rule'), branched_count=1)
        probe = dict(status='branched', tick=60, choices=[0, 1, 2], tape_frames=1, start=self.audit['start'])
        summary = dict(self.part.frozen, job=self.job, hash=digest('final'), match=self.match, status='timeout',
                       ending='timeout', winners=[], subject=dict(target='unresolved'), opponent=dict(target='unresolved'))
        snap = sealed(dict(session=summary['hash'], tape=[{}, {}], execution=digest([[], []]), branch=self.match))
        doc = dict(meta, summary_base=summary, probes=[probe, dict(requested=90, status='not-reached')],
                   snapshot=snap, execution=[], jobs=[], decisions=[], non_q_inputs={})
        path = parent.folder/'parent.json.gz'
        archive.write(path, doc)
        done = dict(meta, status='ok', probes=[ready], file=path.name, desc=ledger.describe(path))
        ledger.dump(parent.folder/'parent.done.json', done)
        ledger.dump(parent.folder/'result.json', dict(kind=br.GAME_PARENT, job=self.key, parent=done))
        game.accept(parent)

    def finish_branch(self, game, attempt, choice):
        row = self.rows[choice]
        meta = dict(self.fixed, schema=br.BRANCH_COLLECT_SCHEMA, probe_idx=0, choice_idx=choice, action=choice,
                    tick=60, parent_match=self.match, start_sha256=row['start'])
        path = attempt.folder/'branch.json.gz'
        archive.write(path, dict(meta, row=row, continuation=row['continuation']))
        meta.update(file=path.name, desc=ledger.describe(path), match=row['match'], target=row['target'])
        ledger.dump(attempt.folder/'result.json', dict(job=self.key, kind=br.GAME_BRANCH, branch=meta))
        game.accept(attempt)

    def collect(self):
        ledger.dump(self.root/'task.json', self.task)
        game = sb.RemoteGame(self.part, self.root, self.task)
        parent = game.take()
        ready = self.probe(parent)
        self.assertFalse(game.advance())  # parent still running
        forks = [game.take() for _ in range(3)]
        self.assertFalse(game.advance())
        self.assertFalse(game.ready)
        self.assertEqual(len({w.task['claim'] for w in [parent, *forks]}), 4)
        for i in (2, 0):
            self.finish_branch(game, forks[i], i)
        self.finish_parent(game, parent, ready)
        self.assertFalse(game.advance())  # slow middle choice
        self.assertFalse((self.root/'result.json').exists())
        # Restart with a different pid. The unconfirmed middle branch alone is eligible.
        resumed = sb.RemoteGame(self.part, self.root, dict(self.task, parent=2))
        self.assertFalse(resumed.advance())
        self.assertEqual((resumed.reused, len(resumed.ready)), (3, 1))
        middle = resumed.take()
        self.assertEqual(middle.task['choice_idx'], 1)
        self.finish_branch(resumed, middle, 1)
        # The engine-dependent check belongs to the real integration test.
        with patch.object(self.part, 'check_game', return_value=dict(state='played')):
            done = resumed.advance()
        if self.task['require_fork_replay']:
            self.assertFalse(done)
            self.assertFalse((self.root/'result.json').exists())
            return resumed
        self.assertTrue(done)
        self.assertFalse(ledger.Attempt(self.root).changed())
        return br.plan_replay_branches(self.part, 1)

    def test_streaming_resume_preserves_order_payments_and_unknowns(self):
        plan = self.collect()
        self.assertEqual(plan['probes'][0]['choices'], [0, 1, 2])
        summary = self.part.summary(1)
        self.assertEqual(summary['subject']['target'], 'unresolved')
        self.assertEqual(summary['probes'][0]['execution']['paid_variants'], 3)
        self.assertEqual(summary['probes'][1]['status'], 'not-reached')
        self.assertEqual(archive.read(self.part.home/self.part.folder(1)/'recording.json.gz')['q'], [self.rows])
        self.assertEqual(ledger.load(self.root/'result.json')['kind'], worker.SHARD_GAME)

    def test_required_remote_proof_precedes_final_result(self):
        self.task['require_fork_replay'] = True
        game = self.collect()
        parent, *forks = [game.take() for _ in range(4)]
        for attempt in reversed(forks):
            task = attempt.task
            row = self.rows[task['choice_idx']]
            doc = dict(self.fixed, schema=br.BRANCH_REPLAY_SCHEMA, row=row, row_digest=digest(row),
                       **{k: task[k] for k in ('source_files', 'schedule_desc', 'choice_idx', 'probe_idx',
                                               'action', 'tick', 'start_sha256')})
            with patch.object(br, 'replay_branch_document', return_value=doc):
                branch = worker._branch_step(self.part, 1, attempt.folder, task)
            ledger.dump(attempt.folder/'result.json', dict(kind=br.FORKS_BRANCH, job=self.key, branch=branch))
            game.accept(attempt)
        self.assertFalse(game.advance())
        with patch.object(self.part.source.proof, 'prove', create=True, return_value=self.part.proof(1, source.PARENT)):
            found = worker._branch_step(self.part, 1, parent.folder, parent.task)
        ledger.dump(parent.folder/'result.json', dict(kind=br.FORKS_PARENT, job=self.key, parent=found))
        game.accept(parent)
        self.assertTrue(game.advance())
        attempt = ledger.Attempt(self.root)
        self.assertFalse(attempt.changed())
        rel = self.part.proof_path(1, source.FORKS)
        self.assertIn(str(rel), attempt.files)
        self.assertEqual(archive.read(attempt.stage/rel), self.part.proof(1, source.FORKS))

    def test_runner_charges_one_game_and_packs_only_the_checked_files(self):
        """Drive the real runner with subprocesses copying the hand-written checkpoints above."""
        from tools.loop_open_study import Budget
        self.collect()
        part, prod = self.part, self.part.source
        job, sheet = self.key, dict(name='unit')
        study = part.run.study
        study.id, study.frozen = digest(part.frozen), part.frozen
        for name in shard.PROFILE_FILES:
            (self.root/name).write_bytes(b'{}')
        prod.pilot.reference = Namespace(use_engine=lambda _: None, build=lambda *_: study,
                                         Path=Path, read=archive.read)
        prod.root, prod.loop, prod.changed, prod.gate = self.root, 'test', False, True
        prod.tool.Budget = Budget
        prod.sheets = Namespace(load=None, owner=lambda _: (sheet, 'cell', 'full'),
                                formal=lambda *_: part.frozen['plan'])
        prod.describe = lambda: {}
        prod.proofs = Namespace(SCHEMA='test', producer=lambda *_: 'current')
        prod.pool = Namespace(build_id=lambda: part.order['code'])
        pack = self.root/'task'
        pack.mkdir()
        task = dict(split='train', ordinal=1, split_ordinal=1, job=job, artifact=part.folder(1).name,
                    attempt=f'game-0001-{job[:16]}-1', attempt_number=1, retry=False,
                    fork_proof_mandatory=False, require_fork_replay=False, job_spec=self.job)
        meta = shard._pack_tar(pack/shard.TASK_TAR, {n: part.home/n for n in source.COPIES})
        body = dict(schema=shard.TASK_SCHEMA, shard_id='shard-0001-0123456789ab',
                    created_at='2026-01-01T00:00:00+00:00', expires_at=None, study_folder='test',
                    binding=part.binding(), protocol_digest=study.id, order_digest=digest(part.order),
                    registration=dict(sheet_name='unit', sheet_digest=digest(sheet), cell='cell',
                                      mode='full', study=study.id), engine={}, profile={}, retry_failed=False,
                    producer=dict(role='current', code={}, proof_contract='test', loop='test', changed=False),
                    tasks=[task], tar=meta)
        seal = shard._dump_sealed(pack/shard.TASK_INDEX, protocol, body)
        launch = [sys.executable, '-B', '-c', """
from pathlib import Path
import shutil, sys
run = Path(sys.argv[2]).parent
for p in (Path(sys.argv[1])/run.name).iterdir():
    if p.name == 'probes':
        shutil.copytree(p, run/p.name)
    elif p.name not in ('checked.json', 'task.json') and p.is_file():
        shutil.copyfile(p, run/p.name)
""", str(self.root)]
        limits = coordinator.Limits(2, disk_gib=0, reserve_gib=0, worker_gib=.01)
        with (patch.object(shard, '_check_profile', return_value={}),
              patch.object(sb.RemotePart, 'check_game', return_value=dict(state='played')),
              patch.object(guard, 'cpu_slots', return_value=1)):
            def run(dest, parallel=True, workers=2):
                limits.workers = workers
                return shard.run_shard(pack, seal=seal, engine=self.root, profile=self.root, producer=prod,
                                       work_dir=self.root/'work', output=self.root/dest, limits=limits,
                                       launch=launch, max_games=1, branch_parallel=parallel)

            self.check_remote_recovery(run, task)
            out = run('out')
            self.assertEqual((out['status'], out['started'], out['activity']['tasks']), ('completed', 1, 4))
            self.assertEqual((out['peak']['workers'], out['degradation_reasons']), (1, ['cpu']))
            self.assertEqual(run('again')['started'], 0)
        self.assertEqual(ledger.describe(self.root/'out/result.tar'), ledger.describe(self.root/'again/result.tar'))
        members = ledger.load(self.root/'out/result.json')['body']['tar']['members']
        self.assertEqual({Path(m['path']).name for m in members}, {source.SCHEDULE, *source.FILES})

    def check_remote_recovery(self, run, task):
        work = self.root/'work'
        old = work/'attempts'/task['attempt']
        old.mkdir(parents=True)
        marker = old/'fixture'
        marker.write_bytes(b'old')
        (work/'claims').mkdir()
        child = """
import fcntl, sys
with open(sys.argv[1], 'ab') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print('held', flush=True)
    sys.stdin.readline()
"""
        for unit in ('game_branch-p000-c002', 'forks_parent', 'shard-game'):
            path = work/'claims'/f'{unit}-{self.key}.lock'
            with subprocess.Popen([sys.executable, '-B', '-c', child, str(path)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True) as holder:
                self.assertEqual(holder.stdout.readline().strip(), 'held')
                try:
                    with patch.object(subprocess, 'Popen', side_effect=AssertionError('duplicate worker')):
                        for parallel, workers in ((False, 2), (True, 1), (True, 2)):
                            paused = run('blocked', parallel, workers)
                            self.assertEqual((paused['status'], paused['stopped'], paused['started']),
                                             ('paused', 'worker-held', 0))
                            self.assertEqual(marker.read_bytes(), b'old')
                            self.assertFalse(list(old.parent.glob('*.lost-*')))
                finally:
                    holder.stdin.close()
                    self.assertEqual(holder.wait(timeout=5), 0)

        # Enough space for metadata, too little for the checkpoint set of even one game.
        for metric, value, why in (('_inodes_free', coordinator.INODE_RESERVE+30, 'low-inodes'),
                                   ('_disk_free', 256 << 10, 'low-disk')):
            with patch.object(coordinator, metric, return_value=value), patch.object(
                    subprocess, 'Popen', side_effect=AssertionError('underfunded worker')):
                self.assertEqual(run('low')['stopped'], why)
                self.assertTrue(marker.is_file())

        # Capture an abrupt loss *after* real subprocess checkpoint writes but before assembly.
        def near_floor(_):
            return coordinator.INODE_RESERVE if len(list(old.glob('*/checked.json'))) == 4 else 1 << 30
        with patch.object(coordinator, '_inodes_free', near_floor):
            self.assertEqual(run('join')['stopped'], 'low-inodes')
            self.assertFalse((old/'result.json').exists())
            self.assertFalse((self.root/'join').exists())
        self.assertEqual(len(list(old.glob('*/checked.json'))), 4)
        with patch.object(coordinator, '_disk_free', lambda p: 8192 if p == self.root else 1 << 30):
            stopped = run('small-tar')
            self.assertEqual((stopped['stopped'], stopped['completed']), ('low-disk', [1]))
            self.assertFalse((self.root/'small-tar').exists())
        with patch.object(coordinator, '_inodes_free', lambda p: (
                coordinator.INODE_RESERVE+1 if p == self.root else 1 << 30)):
            self.assertEqual(run('small-index')['stopped'], 'low-inodes')
        def drop(_):
            return 0 if any(self.root.glob('.shard-result-*/result.tar')) else 1 << 30
        with patch.object(coordinator, '_disk_free', drop):
            self.assertEqual(run('mid-tar')['stopped'], 'low-disk')
            self.assertFalse(list(self.root.glob('.shard-result-*')))
        self.assertEqual(run('resumed', False, 1)['started'], 0)
        events = ledger.events(work)[0]
        self.assertEqual(sum(r['event'] == 'started' for r in events), 4)
        self.assertEqual(sum(r['event'] == 'completed' for r in events), 1)
        # A separate, empty work directory for the original uninterrupted positive control.
        work.rename(self.root/'recovery')

    def test_swapped_or_changed_remote_checkpoints_refused(self):
        ledger.dump(self.root/'task.json', self.task)
        game = sb.RemoteGame(self.part, self.root, self.task)
        parent = game.take()
        ready = self.probe(parent)
        self.finish_parent(game, parent, ready)
        game.advance()
        with self.assertRaisesRegex(ValueError, 'misplaced'):
            self.finish_branch(game, game.take(), 2)
        ledger.dump(parent.folder/'result.json', {})
        with self.assertRaisesRegex(ValueError, 'changed shard checkpoint'):
            sb.RemoteGame(self.part, self.root, self.task)

    def replies(self, plan):
        group = sb.SplitReplay(self.part, 1, plan)
        desk = ledger.Desk(self.root/'base', self.part.home)
        tasks = list(group.tasks(dict(kind=worker.SHARD_VERIFY, positions=[1]), desk))
        self.assertEqual(len({t['claim'] for t in tasks}), 4)
        answers = []
        for t in tasks:
            piece = t['piece']
            item = dict(piece=piece, position=1, job=self.key, ok=True)
            if 'choice_idx' in piece:
                item.update(row_digest=digest(self.rows[piece['choice_idx']]))
            else:
                item.update(found=self.part.proof(1, source.PARENT))
            answers.append((t, item, dict(pid=len(answers)+10)))
        return group, answers

    def test_no_proof_without_all_local_reports_even_if_parent_finishes_last(self):
        group, answers = self.replies(self.collect())
        for a in reversed(answers[1:]):
            self.assertIsNone(group.accept(*a))
        self.assertEqual(group.accept(*answers[0]), self.part.proof(1, source.FORKS))
        with self.assertRaisesRegex(ValueError, 'repeated'):
            group.accept(*answers[2])
        self.assertFalse((self.part.home/self.part.proof_path(1, source.FORKS)).exists())

    def test_changed_payment_incomplete_parent_foreign_receipt_and_reordered_choice(self):
        plan = self.collect()
        for bad in ('payment', 'parent', 'position', 'job', 'choice', 'wrong-type', 'extra'):
            with self.subTest(bad):
                group, answers = self.replies(plan)
                item = answers[1][1]
                if bad == 'payment':
                    item.update(row_digest=digest(dict(self.rows[0], execution={})))
                elif bad == 'parent':
                    answers[0][1]['found'].pop('ending')
                elif bad == 'position':
                    item.update(position=2)
                elif bad == 'job':
                    item.update(job=digest('other'))
                elif bad == 'choice':
                    item.update(piece=answers[2][1]['piece'])
                elif bad == 'wrong-type':
                    answers[0][1]['found']['probes'] = True
                else:
                    item.update(proof={})
                with self.assertRaises(ValueError):
                    for a in answers:
                        group.accept(*a)

    def test_aggregate_receipt_requires_whole_local_journal_record(self):
        pieces = {str(i): dict(position=1, unit=str(i), pid=i+10, result_seal=digest('bundle')) for i in range(4)}
        row = dict(position=1, pid=13, units=4, receipts=digest(pieces), result_seal=digest('bundle'))
        self.part.home.mkdir()
        desk = ledger.Desk(self.root/'base', self.part.home).open('r', {})
        self.addCleanup(desk.close)
        facts = dict(position=1, result_seal=row['result_seal'])
        note = dict(row, run='r', finished_at='now')

        coord = Namespace(desk=desk, audit_key=b'fixture-only')
        self.enterContext(patch.object(local, 'key', return_value=coord.audit_key))
        folder = desk.folder/'receipts'/'bundle'
        folder.mkdir(parents=True)

        def found(signed=True):
            body = shard._receipt(coord, facts, note) if signed else dict(facts, replay=note)
            shard._dump_sealed(folder/'0001.json', protocol, body)
            return shard._replayed_before(folder, facts, protocol, shard._own_replays(desk, digest))

        for piece in pieces.values():
            desk.add('verify_piece_done', ok=True, **piece)
        self.assertIsNone(found())
        desk.add('verify_done', ok=True, **row)
        self.assertIsNone(found(False))
        self.assertEqual(found(), note)
        note.pop('receipts')
        self.assertIsNone(found())

    def test_fences_and_extra_replay_bill(self):
        run = self.root/'worker'
        write = worker.fenced(archive, run)
        run.mkdir()
        (run/'sibling').symlink_to(self.root, target_is_directory=True)
        write(run/'own', {})
        for dest in (self.root/'other'/'proof', run/'..'/'published', self.root/'study'/'proof', run/'sibling'/'proof'):
            with self.assertRaises(ValueError):
                write(dest, {})
        room = space.Space(Namespace(limits=Namespace(workers=2)), space.Costs(4096))
        space.reserve_pieces(room, 8)
        self.assertGreaterEqual(room.need().inodes, 2*space.SCRATCH_FILES+8)
        self.assertGreaterEqual(room.need().size, 2*space.SCRATCH)
        room.done('pieces')
        self.assertEqual(room.need().size, 0)

    def test_cli_opt_in_and_no_replay_bypass(self):
        for stage, args in (('shard-run', ['--shard', 't', '--output', 'o', '--work-dir', 'w']),
                            ('shard-import', ['--data-root', 'd', '--result', 'r', '--verify-replay'])):
            argv = [stage, *args, '--engine', 'e', '--profile', 'p', '--seal', 's']
            self.assertFalse(base.cli.arguments(argv).branch_parallel)
            self.assertTrue(base.cli.arguments([*argv, '--branch-parallel']).branch_parallel)
        with self.assertRaisesRegex(ValueError, 'mandatory'):
            shard.import_shard(None, {}, engine='', profile='', result_dir='', seal='',
                               branch_parallel=True, verify_replay=False)
