"""The machine's limits during authoritative replays of imported games, and where their proofs end up.

GuardedReplayTests starts real processes that only pretend to replay, and decrees memory, disk and processors.
It shows what the guard does and says nothing about games. The other classes run the real commands on short
real games of AOE2_sim a4d23fc2, see test_open_shard.py. Only the resource readings are decreed there.
"""
from __future__ import annotations

from argparse import Namespace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

from tests import test_open_shard as base
from tests.loop_cases import SIM
from training.loop import archive

code = base.code
from open_parallel import coordinator, guard, ledger, shard, shard_branch  # noqa: E402  (the package exists only after the line above)

GIB = guard.GIB
PRETEND = '''import json, os, pathlib, sys, time
task = pathlib.Path(sys.argv[1]); t = json.loads(task.read_bytes()); act = t['act']; pos = t['positions'][0]
if act == 'hang': time.sleep(600)
if act == 'die': os.kill(os.getpid(), 9)
if act == 'error':
    (task.parent/'error.json').write_text(json.dumps(dict(error='MemoryError', reason='no memory'))); sys.exit(1)
if act == 'silent': sys.exit(0)
time.sleep(t.get('seconds', .3))
pos = pos if act != 'other' else pos+1
(task.parent/'result.json').write_text(json.dumps(dict(kind='shard-verify', items=[dict(position=pos, ok=act != 'bad')])))
if act == 'late-exit': sys.exit(3)
'''


def setUpModule():
    base.setUpModule()


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[0] != 'Z'
    except OSError:
        return False


class GuardedReplayTests(unittest.TestCase):
    """Coordinator._run_replays with real processes and a decreed machine."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)/'rl-loop/study'
        home.mkdir(parents=True)
        self.memory, self.disk, self.slots = 64*GIB, 64*GIB, 8
        self.host = h = coordinator.Coordinator.__new__(coordinator.Coordinator)
        with patch.object(guard, 'cpus', return_value=9):
            limits = coordinator.Limits(4, worker_gib=2, reserve_gib=1, disk_gib=5)
        h.__dict__.update(
            limits=limits, launch=[sys.executable, '-c', PRETEND], desk=ledger.Desk(home.parent, home).open('r', {}),
            part=Namespace(home=home, claim=lambda: None), say=lambda row: self.said.append(row), running={},
            branch_running={}, _helpers=[], halt=None, signals=0, processor=0., helper_processor=0., degraded_count=0,
            degradation_reasons=set(), _alone=lambda: None, _unmoved=lambda: None,
            peak=dict(together=0, one=0, threads=0, coordinator=0, total_rss=0, memory_left=99*GIB, disk_left=99*GIB))
        self.addCleanup(h.desk.close)
        self.said, self.taken = [], []
        for target, name, read in ((guard, 'memory', lambda: self.memory), (guard, 'cpu_slots', lambda: self.slots),
                                   (coordinator, '_disk_free', lambda _: self.disk)):
            p = patch.object(target, name, read)
            p.start()
            self.addCleanup(p.stop)

    def accept(self, payload, item, row):
        if not item['ok']:
            raise ValueError(f'game {item["position"]} is forged')
        self.taken.append(item['position'])

    def replay(self, *acts, on=None, **facts):
        """Run one pretended replay per act. on(stage, position) may change the machine meanwhile."""
        if on:
            self.host.say = lambda row: (self.said.append(row), on(row['stage'], row['position']))
        tasks = [dict(positions=[i], act=a, **facts) for i, a in enumerate(acts, 1)]
        lost, most = self.host._run_replays('shard-verify', tasks, self.accept, shard_id='s')
        self.nothing_left()
        return [(r['position'], r['why']) for r in lost], most, self.host.halt

    def nothing_left(self):
        pids = [r['pid'] for r in self.said if r['stage'] == 'verify-started']
        self.assertEqual([p for p in pids if alive(p)], [])
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual((self.host._helpers, list((self.host.desk.folder/'helpers').glob('*'))), ([], []))

    def started(self):
        return [r['position'] for r in self.said if r['stage'] == 'verify-started']

    def test_split_tasks_share_slots_and_only_complete_games_make_receipts(self):
        # Real subprocess accounting on plain integer work. No games, injected barriers or speed claim.
        from training.loop.protocol import digest
        self.host.part.source = Namespace(digest=digest)
        self.host.launch = [sys.executable, '-B', '-c', """
import json, os, pathlib, sys, time
folder = pathlib.Path(sys.argv[1]).parent
task = json.loads((folder/'task.json').read_bytes())
activity = folder/'activity.json'
span = dict(pid=os.getpid(), begin_ns=time.monotonic_ns())
activity.write_text(json.dumps(span))
begin = time.process_time_ns()
total = sum(i*i for i in range(task['cycles']))
span.update(end_ns=time.monotonic_ns(), cpu_ns=time.process_time_ns()-begin)
activity.write_text(json.dumps(span))
item = dict(position=task['positions'][0], ok=True, total=total)
(folder/'result.json').write_text(json.dumps(dict(kind='shard-verify', items=[item])))
"""]
        self.slots = 2
        tasks = [dict(kind='shard-verify', positions=[pos], piece=piece, cycles=cycles)
                 for pos in (1, 2)
                 for piece, cycles in [(dict(kind='forks_parent'), 4000000),
                                       *( (dict(kind='forks_branch', probe_idx=0, choice_idx=i,
                                                action=i, start_sha256=digest(pos)), 3000000 if i == 0 else 100000)
                                          for i in range(3))]]
        activity = shard_branch.Activity()
        lost, most = self.host._run_replays('shard-verify', tasks, self.accept, activity=activity,
                                            shard_id='s', result_seal='test')
        self.assertEqual((lost, most, sorted(self.taken)), ([], 2, [1]*4+[2]*4))
        self.assertEqual(shard._own_replays(self.host.desk, digest), {})
        report = activity.report()
        self.assertEqual((report['tasks'], report['measured']), (8, 8))
        self.assertLessEqual(report['peak'], 2)
        self.assertIn('cpu', self.host.degradation_reasons)
        self.assertTrue(all(t > 0 for t in report['processor_seconds'].values()))
        self.nothing_left()

    def test_a_machine_without_room_for_one_starts_none(self):
        for name, value, why in (('memory', 3*GIB-1, 'low-memory'), ('disk', 5*GIB-1, 'low-disk'), ('slots', 0, 'low-cpu')):
            with self.subTest(why), patch.object(self, name, value):
                self.host.halt = None
                self.assertEqual(self.host._shortage(), why)
                self.assertEqual(self.replay('ok', 'ok'), ([], 0, why))
        self.assertEqual((self.started(), self.taken), ([], []))
        # An import of failure records replays nothing, so only the disk counts.
        self.memory = self.slots = 0
        self.assertIsNone(self.host._shortage(replay=False))
        self.assertEqual(self.host._shortage(replay=False, extra_disk=60*GIB), 'low-disk')

    def test_room_for_one_two_and_four(self):
        for memory, slots, most in ((3*GIB, 8, 1), (5*GIB, 8, 2), (64*GIB, 8, 4), (64*GIB, 1, 1), (64*GIB, 3, 3)):
            with self.subTest(memory=memory//GIB, slots=slots):
                self.memory, self.slots, self.taken = memory, slots, []
                self.assertEqual(self.replay(*['ok']*5, seconds=.6), ([], most, None))
                self.assertEqual(sorted(self.taken), [1, 2, 3, 4, 5])

    def test_games_branches_and_replays_share_the_slots(self):
        idle = dict(now=2*GIB, peak=0, threads=1, begun=time.monotonic(), watch=lambda: None, kill=lambda why: None)
        self.host.running, self.host.branch_running = {7: Namespace(**idle)}, {(7, 0, 0): Namespace(**idle)}
        self.assertEqual(self.replay(*['ok']*4, seconds=.5), ([], 2, None))

    def test_a_shrinking_machine_starts_nothing_more_and_keeps_what_is_done(self):
        for name, value, why in (('memory', 2*GIB, 'low-memory'), ('disk', GIB, 'low-disk'), ('slots', 0, 'low-cpu')):
            with self.subTest(why):
                self.memory, self.disk, self.slots = 3*GIB, 64*GIB, 8
                self.host.halt, self.said, self.taken = None, [], []
                self.assertEqual(self.replay('ok', 'ok', 'ok', on=lambda stage, _: setattr(self, name, value)),
                                 ([], 1, why))
                self.assertEqual((self.started(), self.taken), ([1], [1]))

    def test_vanishing_memory_ends_the_last_replay_first_and_even_a_lone_one(self):
        def low(stage, position):
            self.memory = GIB//4 if stage == 'verify-started' and position == 2 else 64*GIB
        self.assertEqual(self.replay('ok', 'hang', 'ok', on=low, seconds=.5)[2], 'low-memory')
        rows = [r for r in self.said if r['stage'] == 'verify-lost']
        self.assertEqual(rows[0]['position'], 2)
        self.assertEqual((rows[0]['why'], rows[0]['exit']), ('low-memory', -signal.SIGKILL))
        self.assertNotIn(2, self.taken)
        self.host.halt, self.said, self.memory = None, [], 64*GIB
        self.assertEqual(self.replay('hang', on=lambda *_: setattr(self, 'memory', GIB//4)),
                         ([(1, 'low-memory')], 1, 'low-memory'))

    def test_deadline_death_error_and_missing_reports_are_no_verdict(self):
        for act, why in (('die', 'worker-died'), ('error', 'worker-error'), ('silent', 'worker-died'),
                         ('late-exit', 'worker-died'), ('other', 'worker-died')):
            with self.subTest(act):
                self.host.halt, self.taken, self.memory = None, [], 3*GIB
                self.assertEqual(self.replay('ok', act, 'ok'), ([(2, why)], 1, why))
                self.assertEqual(self.taken, [1])       # the third was not started any more
        self.host.halt, self.host.limits.job_minutes = None, .5/60
        begun = time.monotonic()
        self.assertEqual(self.replay('hang'), ([(1, 'timeout')], 1, 'timeout'))
        self.assertLess(time.monotonic()-begun, 10)
        rows = [r for r in ledger.events(self.host.desk.folder)[0] if r['event'] == 'verify_lost']
        self.assertTrue(all(r['shard_id'] == 's' and r['pid'] > 0 and r['reason'] for r in rows))

    def test_one_signal_lets_replays_finish_and_two_end_them(self):
        def once(stage, _):
            self.host.signals = 1
        self.memory = 3*GIB
        self.assertEqual((self.replay('ok', 'ok', on=once), self.taken), (([], 1, 'signal'), [1]))
        self.host.halt, self.host.signals = None, 0
        timer = threading.Timer(.5, lambda: setattr(self.host, 'signals', 2))
        timer.start()
        self.assertEqual(self.replay('hang'), ([(1, 'signal')], 1, 'signal'))

    def test_a_forged_game_ends_the_other_replays(self):
        with self.assertRaisesRegex(ValueError, 'game 2 is forged'):
            self.replay('hang', 'bad')
        self.nothing_left()

    def test_batches_keep_the_deadline_the_slots_and_the_memory_rule(self):
        """Checks of the study and dataset shards. One batch may always run, a second one needs room."""
        def tasks(*acts, **facts):
            return [dict(positions=[i], act=a, **facts) for i, a in enumerate(acts, 1)]
        launch, live = self.host._launch_helper, []
        self.host._launch_helper = lambda *a, **k: (launch(*a, **k), live.append(len(self.host._helpers)))[0]
        for memory, most in ((0, 1), (5*GIB, 2), (64*GIB, 3)):
            self.memory = memory
            live.clear()
            done = self.host._run_helpers('shard-verify', tasks('ok', 'ok', 'ok', seconds=.6))
            self.assertEqual(([p for _, _, p in done], max(live)), ([[1], [2], [3]], most))
            for folder, _, _ in done:
                shutil.rmtree(folder)
        self.host.limits.job_minutes = .5/60
        with self.assertRaisesRegex(ValueError, 'helper failed: timeout'):
            self.host._run_helpers('shard-verify', tasks('hang'))
        self.nothing_left()
        # A batch given up for memory runs again, and its result is no worse for it.
        self.host.limits.job_minutes, self.memory = 180., 64*GIB
        timer = threading.Timer(.3, lambda: setattr(self, 'memory', GIB//4))
        timer.start()
        done = self.host._run_helpers('shard-verify', tasks('ok', 'ok', seconds=1))
        self.assertEqual([p for _, _, p in done], [[1], [2]])
        self.assertIn('low-memory-evict', self.host.degradation_reasons)


class GuardedCase(base.ShardCase):
    def pack(self, *positions):
        """One root whose pack of these games came back from a remote host."""
        self.clone_frozen('auth')
        exp = self.shard_export('auth', 'task', '--positions', *map(str, positions))
        self.shard_id = exp['shard_id']
        self.seal = self.shard_run('task', exp['task_seal'], 'work', 'result')['result_seal']

    def bring(self, *extra, root='auth', result='result', seal=None, code=0, **world):
        return self.shard_import(root, result, seal or self.seal, *extra, code=code, world=self.world(**world))

    def key(self, position):
        home = self.formal_home('auth')
        jobs = code.source.Source(base.ROOT).pilot._jobs(archive.read(home/'protocol.json.gz'))
        return f'{jobs[position-1]["seed"]}-{int(jobs[position-1]["reverse"])}'

    def research(self, root='auth'):
        """Every byte that makes a study, an attempt or a lease."""
        desk = self.formal_desk(root)
        return self.snapshot_files(self.formal_home(root)), self.snapshot_files(desk/'attempts')

    def notes(self, root='auth'):
        return sorted(p.name for p in (self.formal_desk(root)/shard.RECEIPTS_DIR).rglob('*.json'))

    def events(self, *names, root='auth'):
        return [r for r in ledger.events(self.formal_desk(root))[0] if r['event'] in names]


@SIM
class PausedImportTests(GuardedCase):
    def test_without_room_for_one_replay_the_pack_waits_and_keeps_its_lease(self):
        self.pack(3, 4)
        clean = self.research()
        for workers, world, why in ((1, dict(memory_bytes=0), 'low-memory'), (2, dict(memory_bytes=0), 'low-memory'),
                                    (2, dict(disk_bytes=0), 'low-disk'), (1, dict(cpu_slots=0), 'low-cpu')):
            out = self.bring('--workers', workers, code=75, **world)
            self.assertEqual((out['status'], out['stopped'], out['lease'], out['changed'], out['paused']['remaining']),
                             ('paused', why, 'open', False, [3, 4]))
        self.assertEqual((self.events('verify_started'), self.research(), self.notes()), ([], clean, []))
        # Nobody else plays these games, and the end of the lease does not give them away.
        status = self.shard_status('auth')
        self.assertEqual((status['leased_positions'], status['shards'][0]['paused']['times']), ([3, 4], 4))
        path = self.formal_desk('auth')/shard.SHARDS_DIR/f'{self.shard_id}.json'
        shard._dump_sealed(path, code.source.Source(base.ROOT).protocol,
                           dict(ledger.load(path)['body'], expires_at='2020-01-01T00:00:00+00:00'))
        kept = self.shard_release('auth', '--expired')
        self.assertEqual((kept['released'], kept['kept_paused']), ([], [self.shard_id]))
        self.run_cli('parallel', 'collect', *self.auth_args('auth'), code=1)
        self.assertIn('leased by active offline shards', self.said)
        self.assertEqual(self.research(), clean)
        # A person may still decide otherwise, and then the late pack is refused as ever.
        self.assertEqual(self.shard_release('auth', '--shard', self.shard_id)['freed_positions'], [3, 4])
        self.bring(code=1)
        self.assertIn('released/revoked', self.said)


@SIM
class ResumedImportTests(GuardedCase):
    def interrupted(self, sign, position, **world):
        """Send this signal to a real import once the replay of that game runs. Returns (exit code, report)."""
        args = [sys.executable, '-B', str(base.HOST), str(self.world(**world)), 'parallel', 'shard-import',
                *self.auth_args('auth'), '--result', str(self.root/'result'), '--seal', self.seal]
        before = len(self.events('verify_started'))
        with open(self.root/'out', 'w+') as out, open(self.root/'err', 'w') as err:
            run = subprocess.Popen(args, env=self.env, stdout=out, stderr=err)
            try:
                until = time.monotonic()+120
                while not any(r['position'] == position for r in self.events('verify_started')[before:]):
                    self.assertLess(time.monotonic(), until)
                    self.assertIsNone(run.poll(), (self.root/'err').read_text()[-2000:])
                    time.sleep(.05)
                run.send_signal(sign)
                run.wait(120)
            finally:
                run.kill()
            out.seek(0)
            text = out.read()
        return run.returncode, json.loads(text.splitlines()[-1]) if text.strip() else None

    def test_every_interruption_keeps_the_finished_replay_and_only_the_rest_runs_again(self):
        self.pack(3, 4)
        clean = self.research()
        exit_code, out = self.interrupted(signal.SIGTERM, 3)
        self.assertEqual((exit_code, out['stopped'], out['paused']['replayed'], out['paused']['remaining']), (75, 'signal', [3], [4]))
        self.assertEqual((self.research(), self.notes()), (clean, ['0003.json']))
        # SIGKILL of the coordinator takes its replay along.
        self.assertEqual(self.interrupted(signal.SIGKILL, 4, slow={self.key(4): 60})[0], -signal.SIGKILL)
        pid, until = self.events('verify_started')[-1]['pid'], time.monotonic()+5
        while alive(pid) and time.monotonic() < until:
            time.sleep(.05)
        self.assertFalse(alive(pid))
        # A deadline and a killed replay are no verdict on the game.
        for extra, world, why in ((['--job-minutes', '.001'], {}, 'timeout'), ([], dict(prove_dies=[self.key(4)]), 'worker-died')):
            out = self.bring(*extra, code=75, **world)
            self.assertEqual((out['stopped'], [(r['position'], r['why']) for r in out['paused']['lost']], out['paused']['remaining']),
                             (why, [(4, why)], [4]))
        self.assertEqual((self.research(), self.notes()), (clean, ['0003.json']))
        done = self.bring()
        found = done['verified_replay']
        self.assertEqual((done['status'], done['waiting'], found['reused'], found['with_forks'], found['observed_workers']),
                         ('imported', [3, 4], [3], [3, 4], 1))
        self.assertEqual(([r['position'] for r in self.events('verify_done')], self.notes()), ([3, 4], []))
        # Also a single replay runs in a process of its own, never in the coordinator.
        pids = [r['pid'] for r in found['replays']]+[int(r['run'].rpartition('-')[2]) for r in self.events('verify_done')]
        self.assertEqual(len(set(pids)), 4)
        self.assertTrue(all(r['peak'] > 0 and r['exit'] == 0 for r in found['replays']))
        self.assertIsNone(self.shard_status('auth')['shards'][0]['paused'])
        print('real replays of 48 s games:', json.dumps([{k: r[k] for k in ('position', 'pid', 'peak', 'seconds',
              'processor_seconds')} for r in found['replays']]), file=sys.stderr)


@SIM
class LateForgeryTests(GuardedCase):
    def test_a_forged_last_game_leaves_nothing_of_the_sound_ones(self):
        self.pack(3, 4)
        clean = self.research()
        shutil.copytree(self.root/'result', self.root/'forged')

        def economy(extracted, body):
            it = body['items'][-1]
            path = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/reference/{it["split"]}/games/{it["artifact"]}/summary.json.gz'
            doc = archive.read(path)
            doc['economy'] = dict(second=10, workers=99, income=9999, military=50, losses=0, age=3, opportunities=1, completed=1)
            path.unlink()
            archive.write(path, doc)
        forged = base._repack_result(self.root/'forged', economy)
        # The sound pack is half replayed when the forged one arrives. That refusal costs it nothing.
        self.bring(code=75, prove_dies=[self.key(4)])
        self.bring(result='forged', seal=forged, code=1)
        self.assertIn('economy snapshot disagrees', self.said)
        self.assertEqual([(r['position'], r['ok']) for r in self.events('verify_done')][-2:], [(3, True), (4, False)])
        self.assertEqual((self.research(), self.notes()), (clean, ['0003.json']))
        self.assertEqual(self.shard_status('auth')['shards'][0]['paused']['result_seal'], self.seal)
        # A damaged note is no note.
        note = next((self.formal_desk('auth')/shard.RECEIPTS_DIR).rglob('0003.json'))
        note.write_bytes(note.read_bytes().replace(b'"proof_role": "', b'"proof_role": "x'))
        done = self.bring('--workers', 2)
        self.assertEqual((done['status'], done['verified_replay']['reused'], done['verified_replay']['observed_workers']),
                         ('imported', [], 2))
        self.assertEqual(self.bring()['status'], 'duplicate')


@SIM
class ProofOrderTests(GuardedCase):
    def test_a_local_game_fills_the_gap_and_the_waiting_proofs_follow_in_order(self):
        self.pack(3, 4)
        shutil.copytree(self.root/'auth', self.root/'single')
        self.assertEqual(self.bring()['waiting'], [3, 4])
        train = ['--split', 'train']
        clean = self.research()
        # A replay before the games are published neither fails nor spends the verified proofs.
        early = self.run_cli('parallel', 'replay', *self.auth_args('auth'), *train, '--branches')
        self.assertEqual((early['started'], [(p['position'], p['game']) for p in early['parallel']['proofs']['pending']]),
                         (0, [(3, 'not-published'), (4, 'not-published')]))
        self.assertEqual((self.research(), self.events('refused')), (clean, []))
        self.assertEqual([p['position'] for p in self.shard_status('auth')['shards'][0]['pending_proofs']], [3, 4])
        # The first game alone closes no gap. The second one does, and each proof follows its own game.
        first = self.run_cli('parallel', 'collect', *self.auth_args('auth'), *train, '--upto', '1')
        self.assertEqual((first['parallel']['proofs']['landed'], len(first['parallel']['proofs']['pending'])), ([], 2))
        # Its coordinator is killed when game 3 has its place and the proof of game 3 has not (four links per game).
        self.run_cli('parallel', 'collect', *self.auth_args('auth'), *train, world=self.world(dies_after_links=8), code=-9)
        proofs = self.formal_home('auth')/'pilot/replayed-forks'
        self.assertEqual((len(list(self.formal_home('auth').rglob('summary.json.gz'))), list(proofs.glob('*'))), (3, []))
        rest = self.run_cli('parallel', 'collect', *self.auth_args('auth'), *train)
        facts = rest['parallel']
        self.assertEqual((rest['started'], facts['published'], facts['reused'], facts['proofs']['pending']), (0, [4], [4], []))
        self.assertEqual([p['position'] for p in facts['proofs']['landed']], [3, 4])
        self.assertEqual([(r['kind'], r['position']) for r in self.events('published')][-4:],
                         [('game', 3), ('forks', 3), ('game', 4), ('forks', 4)])
        self.assertEqual(self.shard_status('auth')['shards'][0]['pending_proofs'], [])
        # The ordinary replay plays the two local games only.
        replay = self.run_cli('parallel', 'replay', *self.auth_args('auth'), *train, '--branches')
        self.assertEqual((replay['started'], replay['parallel']['published']), (2, [1, 2]))
        common = ['--part', 'formal', '--sheet', str(self.path), '--engine', self.engine, '--profile', str(self.profile),
                  '--data-root', str(self.root/'single'), *train]
        self.run_cli('original', 'collect', *common)
        self.run_cli('original', 'replay', *common, '--branches')
        same = code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))
        self.assertTrue(same['identical'], same)


if __name__ == '__main__':
    unittest.main()
