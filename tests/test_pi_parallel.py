"""Public, Linux, no Torch or simulator. Real forks, archives, proof.prove, measurements and CLI."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pi_match import contract, runtime
from tests.test_pi_match import game
from training.loop import archive, games, proof
from training.loop.protocol import digest, sealed, unseal

if sys.platform == 'linux':
    from training.open_parallel import guard
    from pi_parallel import __main__ as cli, runner
    from pi_parallel.store import PLAN, POSITIONS, Store, _authorized, _domain, exclusive, registration


class Tiny(runtime.Diagnostic):
    """The fixture is injected only in these tests. There is no mock hook on the command line."""
    def __init__(self, plan, engine, profile, result=None):
        assert plan['smoke'] and plan['fixtures'] and result is None
        self.plan = plan
        self.pool = SimpleNamespace(identity=digest('toy'), entries={}, engine='synthetic')
        self.models = {name: digest('test-'+name) for name in ('warm', 'cold')}
        self.settings = dict(source='diagnostic', tasks=[])
        self.binding = dict(plan=digest(plan), settings=digest(self.settings), models=self.models,
                            actors='test-only', threads=1, device='cpu', smoke=True, **contract.FLAGS)


class Capture:
    def __init__(self):
        self.buffer = BytesIO()


@unittest.skipUnless(sys.platform == 'linux', 'Linux resource guards')
class Parallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = registration(True)
        cls.template = game()

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.dict(os.environ))
        self.root = self.tmp/'out'
        self.check = Tiny(self.plan, None, None)
        self.pos = {digest(j): n for n, j in enumerate(self.plan['jobs'], 1)}
        self.opts = ['--engine', str(self.tmp/'engine'), '--profile', str(self.tmp/'profile'),
                     '--out', str(self.root)]
        for obj, field, value in (
                (runtime, 'Diagnostic', Tiny), (archive, 'play', self.play),
                (proof, 'reopen', self.reopen), (games, '_outcomes', lambda r, s: r.outcomes[s]),
                (runner, 'POLL', .01), (guard, 'cpu_slots', lambda: 6),
                (guard, 'memory', lambda: 16*guard.GIB)):
            self.stack.enter_context(patch.object(obj, field, value))

    def called(self, job, name):
        # Exclusive per-call files: duplicates fail even across independent worker processes.
        with (self.tmp/f'{self.pos[digest(job)]}.{name}').open('x') as f:
            f.write(str(os.getpid()))

    def play(self, pool, job, **settings):
        self.assertEqual(job['case']['game']['limit_s'], 18)
        self.called(job, 'play')
        s, doc = deepcopy(self.template)
        arm, match = job['subject'], digest(job)
        s.update(job=job, match=match, source='diagnostic', probes=[], diagnostics={},
                 pool=pool.identity, engine=pool.engine, hash=digest(['end', job]))
        d = doc['decisions'][0]
        d.update(family=job['family'], match=match, behavior=self.check.models.get(arm, 'base'))
        if arm == 'base':
            d.update(outputs=None, suggested=0)
        if arm == 'cold':
            s.update(status='win', ending='conquest', winners=[2])
            s['subject']['target'], s['opponent']['target'] = 'loss', 'win'
        body = dict(specification='same', session=s['hash'], source='diagnostic', branch=match,
                    execution=digest([doc['execution'], doc['jobs']]),
                    tape=[dict(forced=False, ticks=1), dict(forced=False, ticks=2)])
        doc.update(snapshot=sealed(body), branches=[], probes=[])
        s['evidence'] = digest(doc)
        return dict(summary=s, evidence=doc, inputs={})

    def reopen(self, pool, job, options, snapshot, match):
        # Only replace simulator construction. The original proof loop must exhaust the tape,
        # verify decisions, snapshot, terminal labels, outcomes and empty learning inputs.
        self.called(job, 'prove')
        folder = self.root/'stage'/str(self.pos[match])
        game_dir = next((folder/'games').iterdir())
        summary = archive.read(game_dir/'summary.json.gz')
        doc = archive.read(game_dir/'evidence.json.gz')
        turn = SimpleNamespace(status=summary['status'], winners=summary['winners'])
        run = SimpleNamespace(session=SimpleNamespace(turn=turn, time=summary['seconds']),
                              decisions=doc['decisions'], tape=[], ending=summary['ending'],
                              outcomes={1: summary['subject'], 2: summary['opponent']})
        run.step = lambda ticks: run.tape.append(dict(forced=False, ticks=ticks))
        run.snapshot = lambda: sealed(dict(snapshot['body'], tape=run.tape))
        return run, {}

    def command(self, *extra, expected=0):
        out, err = Capture(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(['smoke', *self.opts, *extra])
        self.assertEqual(code, expected, err.getvalue())
        self.stderr = err.getvalue()
        if not code:
            return unseal(json.loads(out.buffer.getvalue()))
        self.assertFalse(out.buffer.getvalue())

    def store(self):
        self.root.mkdir(exist_ok=True)
        return Store(self.root, self.check, create=True)

    def prepare(self, store, i):
        return self.check.prepare(store.stage/str(i), create=True)

    def test_exact_registration_and_cli_refuses_bad_inputs_before_model_or_output(self):
        self.assertEqual(digest(registration(False)), PLAN)
        self.assertEqual(len(PLAN), 64)
        for mode, options, code in (
                ('run', ['--plan', PLAN[1:], '--result', 'never'], 3),
                ('run', ['--plan', PLAN], 2), ('smoke', ['--workers', '5'], 2),
                ('smoke', ['--result', 'unused'], 2), ('smoke', ['--workers', '0'], 2),
                ('smoke', ['--worker-gib', 'nan'], 3), ('smoke', ['--job-minutes', 'inf'], 3),
                ('smoke', ['--disk-gib', '0'], 3)):
            with self.subTest(options=options):
                p = subprocess.run([sys.executable, '-B', '-m', 'pi_parallel', mode, *self.opts, *options],
                                   capture_output=True)
                self.assertEqual(p.returncode, code, p.stderr)
                self.assertFalse(self.root.exists())

    def test_real_forks_full_native_receipts_report_and_cold_restart(self):
        result = self.command('--workers', '4')
        self.assertEqual(result['resources']['peak']['active'], 4)
        self.assertEqual(len({event['pid'] for event in result['events']}), 12)
        self.assertTrue(1 <= result['resources']['peak']['overlap'] <= 4)
        self.assertTrue(all(e['end_ns'] >= e['start_ns'] for e in result['events']))
        self.assertEqual(len(list(self.tmp.glob('*.play'))), 12)
        for i in POSITIONS:
            self.assertEqual((self.tmp/f'{i}.play').read_bytes(), (self.tmp/f'{i}.prove').read_bytes())
        report = archive.read(self.root/'comparison.json.gz', result['comparison'])
        self.assertEqual(result['report'], report)
        self.assertEqual([r['position'] for r in report['games']], list(POSITIONS))
        self.assertTrue(all(r['replay']['frames'] == 2 and r['replay']['branches'] is False
                            for r in report['games']))
        self.assertEqual(report['natural_and_unresolved']['cold']['loss'], 4)
        self.assertEqual(report['natural_and_unresolved']['base']['unresolved'], 4)
        self.assertEqual(report['pairs_changed']['warm-base']['suggestions'], 4)
        self.assertEqual(report['pairs_changed']['warm-base']['accepted'], 0)
        self.assertEqual(report['scope'], 'software-only')
        self.assertEqual(len(report['pairs']), 4)
        for row in (report, result):
            self.assertFalse(any(row[k] for k in contract.FLAGS))
        # Reassemble only the tiny public test files to compare with the
        # original serial reporter, without launching any further replay.
        serial = self.check.prepare(self.tmp/'serial', create=True)
        shutil.copyfile(self.root/'parents/1/schedule.json.gz', serial/'schedule.json.gz')
        for i in POSITIONS:
            for name in ('games', 'proofs'):
                shutil.copytree(self.root/'parents'/str(i)/name, serial/name, dirs_exist_ok=True)
        self.assertEqual(digest(self.check.report(serial)), digest(report))
        before = {p: p.stat().st_mtime_ns for p in self.root.rglob('*')}
        with patch.object(os, 'fork', side_effect=AssertionError('unnecessary worker')):
            again = self.command()
            verified = runner.execute(Store(self.root, self.check, create=False),
                                      runner.Budget(self.root, runner.Limits()), self.fail, create=False)
            self.assertEqual(verified['comparison'], result['comparison'])
        self.assertEqual(again['comparison'], result['comparison'])
        self.assertEqual(again['events'], [])
        self.assertEqual(again['reused'], list(POSITIONS))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.rglob('*')})

    def test_kill_between_game_and_replay_and_between_proof_and_publish(self):
        with patch.object(proof, 'prove', lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)):
            self.command('--workers', '1', expected=3)
        first = self.root/'stage/1'
        self.assertTrue(list(first.glob('games/*/summary.json.gz')))
        self.assertFalse((self.root/'parents/1').exists())
        self.assertFalse((self.root/'comparison.json.gz').exists())
        log = next(self.root.glob('attempts/*/1.end.json.gz'))
        self.assertEqual(archive.read(log)['exit'], -signal.SIGKILL)
        stamp = log.read_bytes()
        store = self.store()
        self.check.one(self.prepare(store, 2), 2)
        # Crash between native link(2) and unlink(2).
        proof_file = store.stage/'2/proofs/2.json.gz'
        os.link(proof_file, proof_file.with_name('.partial-deadbeef'))
        (store.stage/'2/.partial-abcd1234').write_bytes(b'incomplete')
        result = self.command()
        self.assertEqual(result['recovered'], [2])
        self.assertEqual(len(result['events']), 11)
        row = next(e for e in result['events'] if e['position'] == 1)
        self.assertFalse(row['played_now'])
        self.assertTrue(row['replayed_now'])
        self.assertEqual(log.read_bytes(), stamp)
        self.assertTrue(any(p.is_file() and p.read_bytes() == b'incomplete' for p in store.attempts.iterdir()))

    def test_divergent_proof_is_not_published_and_failed_attempt_survives(self):
        with patch.object(proof, 'prove', return_value={'frames': 0}):
            self.command('--workers', '1', expected=3)
        failed = next(self.root.glob('attempts/*/1.error.json.gz'))
        self.assertIn('parent proof', archive.read(failed)['reason'])
        self.assertEqual(list((self.root/'parents').iterdir()), [])
        self.assertFalse((self.root/'stage/1/proofs/1.json.gz').exists())
        result = self.command()
        self.assertTrue(failed.is_file())
        self.assertEqual(sum(e['played_now'] for e in result['events']), 11)

    def test_ordinary_failed_game_drains_siblings_and_preserves_failure(self):
        def fail_one(pool, job, **opts):
            if job == self.plan['jobs'][0]:
                raise ValueError('synthetic rejection')
            return self.play(pool, job, **opts)

        with patch.object(archive, 'play', fail_one):
            self.command(expected=3)
        completed = {int(p.name) for p in (self.root/'parents').iterdir()}
        self.assertTrue({2, 3, 4} <= completed)
        self.assertNotIn(1, completed)
        failed = next(self.root.glob('stage/1/games/*/failed-*.json.gz'))
        failed_bytes = failed.read_bytes()
        result = self.command()
        self.assertEqual(result['reused'], sorted(completed))
        self.assertEqual(result['report']['games'][0]['prior_failures'], [failed.name])
        self.assertEqual(next(self.root.glob('parents/1/games/*/failed-*.json.gz')).read_bytes(), failed_bytes)

    def test_failed_publication_keeps_proof_and_refresh_catches_late_mutation(self):
        store = self.store()
        self.check.one(self.prepare(store, 1), 1)
        with self.assertRaisesRegex(ValueError, 'different receipt'):
            store.publish(1, expected='0'*64)
        self.assertFalse((store.parents/'1').exists())
        self.assertTrue((store.stage/'1/proofs/1.json.gz').is_file())
        store.recover(create=True, poll=lambda: None)
        for i in range(2, 13):
            self.check.one(self.prepare(store, i), i)
            store.publish(i)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            store.publish(1)
        # Change previously checked evidence after its position was committed.
        (store.pins/'1.json.gz').write_bytes(b'damaged')
        with self.assertRaises(OSError):
            store.finish(create=True, poll=lambda: None)
        self.assertFalse(store.final.exists())

    def test_pinned_parent_interrupted_before_rename_or_removed_before_final(self):
        store = self.store()
        self.check.one(self.prepare(store, 1), 1)
        with patch.object(Path, 'rename', side_effect=OSError('interrupted before rename')):
            with self.assertRaisesRegex(OSError, 'before rename'):
                store.publish(1)
        self.assertFalse((store.parents/'1').exists())
        self.assertTrue((store.pins/'1.json.gz').is_file())
        store = self.store()
        self.assertEqual(store.recover(create=True, poll=lambda: None), [1])
        (store.parents/'1').rename(self.tmp/'removed')
        with patch.object(os, 'fork', side_effect=AssertionError('duplicated lost parent')):
            self.command(expected=3)
        self.assertIn('missing verified evidence', self.stderr)

    def test_initial_binding_double_link_recovery_rejects_foreign_links(self):
        self.root.mkdir()
        (self.root/'.partial-start000').write_bytes(b'first unfinished binding')
        store = self.store()
        self.assertEqual(next(store.attempts.iterdir()).read_bytes(), b'first unfinished binding')
        marker = store.root/'binding.json.gz'
        os.link(marker, store.root/'.partial-a1b2c3d4')
        self.store()
        self.assertEqual(marker.stat().st_nlink, 1)
        os.link(marker, self.tmp/'external')
        self.command(expected=3)
        self.assertEqual(marker.stat().st_nlink, 2)

    def test_signal_stops_dispatch_and_does_not_report_incomplete_game(self):
        store = self.store()
        events = []

        def interrupt(event):
            events.append(event)
            if event['event'] == 'started':
                coord.stop()

        coord = runner.Coordinator(store, runner.Budget(self.root, runner.Limits()), interrupt)
        with self.assertRaisesRegex(guard.Paused, 'signal'):
            coord.run()
        self.assertEqual(len([e for e in events if e['event'] == 'started']), 1)
        self.assertEqual(coord.active, {})
        self.assertFalse(store.final.exists())
        self.assertEqual(list(store.parents.iterdir()), [])

    def test_existing_bad_proof_stops_before_dispatch_not_repaired(self):
        store = self.store()
        self.check.one(self.prepare(store, 3), 3)
        proof_path = store.stage/'3/proofs/3.json.gz'
        body = archive.read(proof_path)
        proof_path.unlink()
        archive.write(proof_path, dict(body, binding=digest('foreign')))
        bad = proof_path.read_bytes()
        with patch.object(os, 'fork', side_effect=AssertionError('started before validation')):
            self.command(expected=3)
        self.assertEqual(proof_path.read_bytes(), bad)
        self.assertFalse((store.parents/'3').exists())

    def test_tampered_final_and_missing_published_evidence_block_rerun(self):
        self.command()
        final = self.root/'comparison.json.gz'
        good = final.read_bytes()
        final.write_bytes(b'torn')
        self.command(expected=3)
        self.assertEqual(final.read_bytes(), b'torn')
        final.write_bytes(good)
        proof_path = self.root/'parents/5/proofs/5.json.gz'
        proof_path.unlink()
        self.command(expected=3)
        self.assertFalse(proof_path.exists())
        self.assertEqual(final.read_bytes(), good)

    def test_lock_conflicts_unsafe_paths_and_duplicate_slots(self):
        with exclusive(self.root, self.plan, [], create=True):
            self.command(expected=4)
            self.assertIn('output-busy', self.stderr)
        with self.assertRaisesRegex(ValueError, 'registered plan'):
            with exclusive(self.root, dict(smoke=False), [], create=True):
                self.fail('unauthorized plan')
        store = self.store()
        (store.parents/'1').mkdir()
        (store.stage/'1').mkdir()
        self.command(expected=3)
        self.assertIn('both staged and published', self.stderr)
        for target in (self.tmp/'rl-loop'/'test', self.tmp/'profile'/'out', self.tmp/'redirect'):
            if target.name == 'redirect':
                target.symlink_to(self.root)
            with self.assertRaises(ValueError):
                with exclusive(target, self.plan, [self.tmp/'profile'], create=True):
                    self.fail('redirected output')

    def test_changed_binding_schedule_or_extra_file_refused_before_new_work(self):
        store = self.store()
        self.check.one(self.prepare(store, 1), 1)
        with patch.object(os, 'fork', side_effect=AssertionError('new work after corruption')):
            with patch.dict(self.check.binding, threads=2):
                with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                    self.store()
            other = store.stage/'1/games/unregistered'
            other.mkdir()
            self.command(expected=3)
            self.assertIn('unexpected files', self.stderr)
            other.rmdir()
            schedule = store.stage/'1/schedule.json.gz'
            doc = archive.read(schedule)
            schedule.unlink()
            archive.write(schedule, dict(doc, jobs=doc['jobs'][::-1]))
            self.command(expected=3)
            self.assertIn('digest mismatch', self.stderr)

    def test_resource_stops_and_real_degradation(self):
        for target, name, value, error in (
                (guard, 'cpu_slots', 0, 'low-cpu'), (guard, 'memory', guard.GIB, 'low-memory'),
                (os, 'statvfs', SimpleNamespace(f_bavail=0, f_frsize=4096), 'low-disk'),
                (os, 'statvfs', SimpleNamespace(f_bavail=1 << 26, f_frsize=4096,
                                                f_files=10000, f_favail=1), 'low-inodes')):
            with patch.object(target, name, return_value=value):
                self.command(expected=4)
                self.assertIn(error, self.stderr)
                self.assertEqual(list(self.root.iterdir()), [])
        with patch.object(guard, 'cpu_slots', return_value=2):
            result = self.command()
        self.assertEqual(result['resources']['peak']['active'], 2)
        self.assertIn('low-cpu', result['resources']['degraded'])

    def test_memory_owed_to_running_children_and_timeout(self):
        budget = runner.Budget(self.tmp, runner.Limits())
        child = runner.Child(os.getpid(), runner.time.monotonic())
        with patch.object(guard, 'memory', return_value=4*guard.GIB), \
                patch.object(guard, 'usage', return_value=(32 << 20, 32 << 20, 1)):
            self.assertTrue(budget.room(start=True))
            self.assertFalse(budget.room([child], start=True))
        with patch.object(guard, 'usage', return_value=(0, 3*guard.GIB, 1)), \
                self.assertRaisesRegex(guard.Paused, 'worker-rss'):
            budget.room([child])
        child.started -= 181*60
        with self.assertRaisesRegex(guard.Paused, 'job-timeout'):
            budget.room([child])


@unittest.skipUnless(sys.platform == 'linux', 'Linux directory locks')
class Authority(unittest.TestCase):
    """Real kernel locks in a fresh public test namespace. No simulation or mocked lock calls."""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.out, self.other = self.tmp/'primary', self.tmp/'other'
        self.seal = digest(['software-only authority test', str(self.tmp)])
        self.assertNotEqual(self.seal, PLAN)
        self.domain = _domain(self.seal)
        self.assertFalse(os.path.lexists(self.domain))
        self.addCleanup(self.cleanup_domain)

    def cleanup_domain(self):
        if self.domain.is_symlink():
            self.domain.unlink()
        elif self.domain.exists():
            for marker in self.domain.iterdir():
                marker.rmdir()
            self.domain.rmdir()

    def contender(self, path, *, bind=False):
        # Independent interpreter, working directory and temporary/home settings.
        program = """
import sys
from pathlib import Path
events = []
sys.addaudithook(lambda name, args: events.append(name) if name.startswith('socket.') else None)
from pi_parallel.store import _authorized
from training.open_parallel.guard import Paused
try:
    with _authorized(Path(sys.argv[1]), sys.argv[2], bind=sys.argv[3]=='yes'):
        print('held')
except Paused as exc:
    print(exc.why)
except ValueError:
    print('blocked')
assert not events, events
"""
        env = dict(os.environ, HOME=str(self.tmp), TMPDIR=str(self.tmp),
                   PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        proc = subprocess.run([sys.executable, '-B', '-c', program, str(path), self.seal,
                               'yes' if bind else 'no'], cwd=self.tmp, env=env,
                              capture_output=True, timeout=20, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_live_and_released_lease_cannot_be_redirected_by_output_or_environment(self):
        self.assertEqual(self.contender(self.out), 'blocked')
        self.assertFalse(self.domain.exists() or self.out.exists())
        with _authorized(self.out, self.seal, bind=True):
            self.assertEqual(self.contender(self.other, bind=True), 'plan-busy')
            self.assertEqual(self.contender(self.out), 'plan-busy')
        self.assertEqual(self.contender(self.out), 'held')
        self.assertEqual(self.contender(self.out, bind=True), 'held')
        self.assertEqual(self.contender(self.other, bind=True), 'blocked')
        self.assertFalse(self.other.exists())
        self.other.mkdir()
        self.assertEqual(self.contender(self.other), 'blocked')
        self.assertEqual(list(self.other.iterdir()), [])
        with self.assertRaisesRegex(ValueError, 'primary output reserved'):
            with exclusive(self.out, dict(smoke=True), [], create=True):
                self.fail('short run entered the primary directory')

    def test_last_fork_retains_lock_after_coordinator_closes_its_descriptors(self):
        with _authorized(self.out, self.seal, bind=True):
            read, write = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(write)
                os.read(read, 1)
                os._exit(0)
            os.close(read)
        try:
            self.assertEqual(self.contender(self.other, bind=True), 'plan-busy')
        finally:
            os.close(write)
            _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)
        self.assertEqual(self.contender(self.out), 'held')

    def test_changed_inode_missing_domain_and_replaced_marker_fail_closed(self):
        with _authorized(self.out, self.seal, bind=True):
            pass
        self.out.rename(self.other)
        self.out.mkdir()
        self.assertEqual(self.contender(self.out, bind=True), 'blocked')
        self.out.rmdir()
        self.other.rename(self.out)
        self.cleanup_domain()
        self.assertEqual(self.contender(self.out), 'blocked')
        self.assertFalse(self.domain.exists())
        self.assertEqual(self.contender(self.out, bind=True), 'held')
        marker = next(self.out.iterdir())
        marker.rmdir()
        marker.symlink_to(self.tmp)
        self.assertEqual(self.contender(self.out), 'blocked')
        self.assertEqual(self.contender(self.out, bind=True), 'blocked')

    def test_unsafe_domain_nonempty_output_and_missing_marker_never_fall_back(self):
        self.domain.symlink_to(self.tmp)
        self.assertEqual(self.contender(self.out, bind=True), 'blocked')
        self.domain.unlink()
        self.domain.mkdir()
        self.domain.chmod(0o755)
        self.assertEqual(self.contender(self.out, bind=True), 'blocked')
        self.domain.chmod(0o700)
        self.out.mkdir()
        (self.out/'unrelated').write_text('keep')
        self.assertEqual(self.contender(self.out, bind=True), 'blocked')
        self.assertEqual((self.out/'unrelated').read_text(), 'keep')
        self.assertEqual(self.contender(self.other), 'blocked')
        self.assertFalse(self.other.exists())

    def test_cli_bind_cannot_select_a_different_plan_or_a_relative_path(self):
        for plan, path, flags in ((PLAN, 'relative', []), (PLAN[:-1], str(self.out), []),
                                  (PLAN, str(self.out), ['--check'])):
            p = subprocess.run([sys.executable, '-B', '-m', 'pi_parallel', 'bind', '--plan', plan,
                                '--out', path, *flags], capture_output=True)
            # A live primary may hold the real lock. A check must never initialize a new output.
            self.assertIn(p.returncode, (3, 4) if flags else (3,), p.stderr)
            self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
