"""Several workers and one coordinator must leave the study folder of the original one-process command.

The end-to-end classes run the real commands as processes in a world where only the clock runs, see
parallel_host.py. No match is simulated, so nothing here says anything about speed or about play. They need
AOE2_sim a4d23fc2 on PYTHONPATH. The classes are independent, run them side by side to save time.
"""
from argparse import Namespace
import fcntl
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
import zlib

from tests.loop_cases import SIM, siege_profile
from tests.test_open_study import CELLS, PLANS, ROOT, RULES, SHEET, games, small
from training.loop import archive, engines
from training.loop.protocol import digest
from training.open_data import decision, sheet as sheets

HOST = ROOT/'tests/parallel_host.py'
_spec = spec_from_file_location('loop_open_parallel', ROOT/'tools/loop_open_parallel.py')
cli = module_from_spec(_spec)
_spec.loader.exec_module(cli)
code = cli.package()
from open_parallel import guard, ledger  # noqa: E402  (the package exists only after the line above)

EARLIER = next(iter(code.source.EARLIER))
FEW = ['--worker-gib', '.15', '--reserve-gib', '.05', '--disk-gib', '.2']
WARM = '''import sys; sys.path[:0] = sys.argv[1:]
import ctypes, runpy, sim.match, sim.session, training.loop.experiment, training.loop.proof, training.referee_data.tasks
cli = runpy.run_path(sys.argv[1]+'/tools/loop_open_parallel.py')
sys.dont_write_bytecode = False
cli['package']().source.Source()'''


def setUpModule():
    """One throwaway bytecode cache for all processes of this run. Compiling took half of their time."""
    global CACHE
    temp = TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    CACHE = dict(PYTHONPYCACHEPREFIX=temp.name, HOME=temp.name)
    subprocess.run([sys.executable, '-c', WARM, str(ROOT)], env=dict(os.environ, **CACHE), capture_output=True)


class GuardTests(unittest.TestCase):
    def test_original_writers_are_recognized_and_readers_are_not(self):
        base = Path('/data/training/rl-loop')
        run = ['python3', '-B', '-m', 'tools.loop_open_study', 'collect', '--part', 'x', '--data-root']
        for args, writes in (([*run, '/data'], True), ([*run, '/other'], False), ([*run, 'data'], True), (run[:-1], True),
                             ([*run[:-1], '--data-root=/other'], False), ([*run[:4], 'status', '--data-root', '/data'], False),
                             (['python', '-m', 'training.loop', 'reference', '--data-root', '/data'], True),
                             (['python', '-m', 'training.loop'], False),
                             (['python', 'tools/loop_reference.py', '/data/training/rl-loop/s-1', '--split', 'dev'], True),
                             (['python', 'tools/loop_reference.py', '/other/training/rl-loop/s-1'], False),
                             (['grep', 'tools.loop_open_study', 'collect'], False)):
            command = guard._command(args)
            self.assertEqual(bool(command and not guard._elsewhere(*command, base)), writes, args)
        for cwd, other in (('/', False), ('/bot', True)):
            self.assertEqual(guard._elsewhere('loop_open_study', ['collect', '--data-root', 'data'], base, cwd), other)

    def test_a_lock_is_seen_without_touching_it(self):
        with TemporaryDirectory() as path:
            file = Path(path)/'a.lock'
            self.assertFalse(guard.held(file))
            first = guard.lock(file)
            self.assertTrue(guard.held(file))
            self.assertIsNone(guard.lock(file))
            first.close()
            self.assertFalse(guard.held(file))
            guard.lock(file).close()

    def test_limits_are_explicit_and_bounded(self):
        limits = code.coordinator.Limits
        self.assertEqual((limits().workers, limits().ahead, limits(1).ahead), (2, 2, 0))
        with patch.object(guard, 'cpus', return_value=9):
            self.assertEqual(limits(8).workers, 8)
            for bad in (dict(workers=9), dict(workers=0), dict(workers=2, ahead=0), dict(workers=2, ahead=9),
                        dict(worker_gib=0), dict(job_minutes=0)):
                with self.assertRaises(ValueError):
                    limits(**bad)

    def test_scarce_memory_or_disk_starts_nothing_and_gives_up_the_last_game(self):
        limits = code.coordinator.Limits(2, worker_gib=2, reserve_gib=1, disk_gib=0)
        ended = []
        host = code.coordinator.Coordinator.__new__(code.coordinator.Coordinator)
        host.__dict__.update(limits=limits, part=Namespace(home=ROOT), running={}, halt=None,
                             peak=dict(together=0, one=0, threads=0, coordinator=0, memory_left=9*guard.GIB))
        busy = {p: Namespace(now=guard.GIB, peak=0, threads=1, begun=time.monotonic(), watch=lambda: None,
                             kill=lambda why, p=p: ended.append((p, why))) for p in (3, 4)}
        for free, running, room, halt in ((4, {}, True, None), (2, {3: busy[3]}, False, None), (4, {3: busy[3]}, True, None),
                                          (2, {}, False, 'low-memory')):
            host.running, host.halt = running, None
            with patch.object(guard, 'memory', return_value=free*guard.GIB):
                self.assertEqual((host._room(), host.halt), (room, halt))
        with patch.object(guard, 'memory', return_value=guard.GIB//4):
            for host.running in ({3: busy[3]}, busy):       # a single game is left to finish
                host._measure()
        self.assertEqual((ended, host.peak['memory_left']), ([(4, 'low-memory')], guard.GIB//4))
        limits.disk = 1 << 60
        self.assertEqual((host._room(), host.halt), (False, 'low-disk'))

    def test_a_torn_event_is_counted_and_the_next_one_is_whole(self):
        with TemporaryDirectory() as path:
            base, home = Path(path)/'rl-loop', Path(path)/'rl-loop/study'
            home.mkdir(parents=True)
            desk = ledger.Desk(base, home).open('a', dict(study='s'))
            desk.add('start')
            desk.close()
            with (desk.folder/'events.jsonl').open('ab') as f:
                f.write(b'{"event": "sta')
            again = ledger.Desk(base, home).open('b', dict(study='s'))
            again.add('start')
            rows, torn = ledger.events(desk.folder)
            self.assertEqual(([r['run'] for r in rows], torn), (['a', 'b'], 1))
            with self.assertRaisesRegex(ValueError, 'another coordinator'):
                ledger.Desk(base, home).open('c', dict(study='s'))
            again.close()
            with self.assertRaisesRegex(ValueError, 'another study or other code'):
                ledger.Desk(base, home).open('c', dict(study='t'))


class StopRuleTests(unittest.TestCase):
    def test_more_finished_games_never_undo_the_stop_rule(self):
        """What allows the coordinator to stop starting games before the earlier ones are back."""
        source, stopped = random.Random(7), 0
        for _ in range(12):
            rows = games(source.choice(('win loss', 'win win win loss unresolved', 'win', 'unresolved win')))
            order, seen, before = source.sample(range(64), 64), set(), False
            for i in order:
                seen.add(i)
                now = [r if k in seen else dict(r, state='pending') for k, r in enumerate(rows)]
                after = decision.finished(decision.verdict(now, RULES, 2))
                self.assertFalse(before and not after)
                before = after
                stopped += after and len(seen) < 64
        self.assertGreater(stopped, 0)


class Case(unittest.TestCase):
    """A small sheet, its profile and separate data roots, on worlds that never move."""
    def setUp(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.producer, self.decreed = None, 0
        self.sheets(self.root/'sheets')
        self.engine = str(engines.package().parent)
        siege_profile(self.root)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')} | dict(CACHE, PYTHONPATH=self.engine)

    def sheets(self, folder, cells=2, known=None):
        folder.mkdir(exist_ok=True)
        sheet = small(cells)
        sheet['common']['known'] = known or sheet['common']['known']
        self.path, self.cell = folder/'open-study-unit.json', sheet['matrix']['cells'][0]['name']
        self.path.write_text(json.dumps(sheet), encoding='utf8')
        jobs = sheets.jobs(sheets.cell(sheet, self.cell))
        self.names, self.seeds = [f'{j["seed"]}-{int(j["reverse"])}' for j in jobs], [j['seed'] for j in jobs]

    def world(self, **decrees):
        self.decreed += 1
        path = self.root/f'world-{self.decreed}.json'
        path.write_text(json.dumps(dict(dict(sheets=str(self.path.parent), producer=self.producer or str(ROOT)), **decrees)))
        return path

    def command(self, who, world, stage, root, *args):
        more = ['--sheet', str(self.path), '--data-root', str(self.root/root)]
        more += [] if stage == 'status' else ['--engine', self.engine, '--profile', str(self.root)]
        if who == 'parallel':
            more += ['--producer', self.producer] if self.producer else []
            more += [] if stage == 'status' else FEW
        return [sys.executable, '-B', str(HOST), str(world), who, stage, *more, *map(str, args)]

    def call(self, who, stage, root, *args, world=None, code=0):
        done = subprocess.run(self.command(who, world or self.world(), stage, root, *args), env=self.env,
                              capture_output=True, text=True, timeout=240)
        if code is not None:
            self.assertEqual(done.returncode, code, done.stderr[-3000:])
        self.said = done.stderr
        if not done.stdout.strip():
            return None
        return json.loads(done.stdout if who == 'original' and stage == 'status' else done.stdout.splitlines()[-1])

    def home(self, root):
        return next((self.root/root/'training/rl-loop').glob(self.cell+'-*'))

    def desk(self, root):
        return self.root/root/'training/rl-loop-parallel'/self.home(root).name

    def files(self, root, folder='.'):
        """Content, time and inode of every file, so a rewritten file with equal content is noticed too."""
        home = self.home(root)/folder
        return {p.relative_to(home).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino)
                for p in home.rglob('*') if p.is_file()}

    def equal(self, *roots):
        found = [{k: v[0] for k, v in self.files(r).items()} for r in roots]
        for other in found[1:]:
            self.assertEqual(sorted(found[0]), sorted(other))
            self.assertEqual([k for k in other if other[k] != found[0][k]], [])
        return found[0]

    def freeze(self, *roots):
        """Freeze once and copy, before any game exists."""
        self.call('original', 'freeze', roots[0])
        for r in roots[1:]:
            shutil.copytree(self.root/roots[0], self.root/r)


class Recorded(Case):
    """Real recordings of the original command, handed to the coordinator as finished attempts of workers.

    Two opponents, so the frozen order is pressure, its mirror, range-pressure, its mirror. Game 3 has the
    opening, seat and mirror of game 1 and another controller.
    """
    def record(self, count, *roots):
        self.sheets(self.root/'sheets', known=['pressure', 'range-pressure'])
        self.freeze('o', *roots)
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', count)
        home = self.home('o')
        self.frozen, self.order = (archive.read(home/n) for n in code.source.COPIES)
        self.jobs = sheets.jobs(self.frozen['plan'])
        self.assertEqual([(j['opponent'], j['reverse']) for j in self.jobs[:4]],
                         [(n, m) for n in ('pressure', 'range-pressure') for m in (False, True)])
        self.settings = archive.read(home/'reference/train/schedule.json.gz')['settings']

    def folder(self, position):
        job = self.jobs[position-1]
        key = digest(dict(pool=self.frozen['pool'], job=job, options=self.settings))
        return Path('reference')/job['split']/'games'/key

    def put(self, home, position, game=None, **changes):
        """The recorded game under the name of this position. Another game only gets the outer names changed."""
        old, new = self.home('o')/self.folder(game or position), home/self.folder(position)
        shutil.copytree(old, new)
        if game or changes:
            summary = archive.read(new/'summary.json.gz')
            (new/'summary.json.gz').unlink()
            archive.write(new/'summary.json.gz', dict(summary, job=self.jobs[position-1], artifact=new.name, **changes))
        return new

    def stage(self, folder, position, game=None, **changes):
        for name in (*code.source.COPIES, 'reference/train/schedule.json.gz'):
            (folder/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.home('o')/name, folder/name)
        return self.put(folder, position, game, **changes)

    def report(self, stage):
        names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
        return {n: ledger.describe(stage/n) for n in names if n not in code.source.COPIES}

    def attempt(self, root, position, game=None, omit=None, n=1):
        """What a worker leaves behind. omit takes one file out of its result, not out of its folder."""
        key = digest(self.jobs[position-1])
        folder = self.desk(root)/'attempts'/f'game-{position:04}-{key[:16]}-{n}'
        self.stage(folder/'study', position, game)
        files = {k: v for k, v in self.report(folder/'study').items() if not omit or not k.endswith(omit)}
        ledger.dump(folder/'task.json', dict(
            kind='game', position=position, job=key, claim=str(self.desk(root)/'claims'/f'game-{key}.lock'),
            binding=dict(study=digest(self.frozen), code=self.order['code'])))
        ledger.dump(folder/'result.json', dict(job=key, kind='game', files=files, seconds=1.))

    def events(self, root, name):
        return [r for r in ledger.events(self.desk(root))[0] if r['event'] == name]


@SIM
class IdentityTests(Recorded):
    def test_only_the_exact_files_of_the_frozen_game_are_accepted(self):
        self.record(4)
        seed = next(i for i, j in enumerate(self.jobs, 1) if j['seed'] != self.jobs[0]['seed'] and j['split'] == 'train')
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', seed)
        self.addCleanup(sys.path.__setitem__, slice(None), list(sys.path))
        with patch.object(sheets, 'FOLDER', self.path.parent), patch.object(engines, 'checkout', lambda *_: None):
            producer = code.source.Source()
            part = code.source.Part(producer, self.home('o').parent, sheet=self.path, part=self.cell, engine=self.engine,
                                    profile=self.root)
            count = iter(range(100))

            def judge(position=1, game=None, change=None, files=None, **changes):
                stage = self.root/f'stage-{next(count)}'
                folder = self.stage(stage, position, game, **changes)
                if change:
                    change(folder)
                found = self.report(stage)
                return part.check_game(position, stage, files(found) if files else found)

            for i in range(1, 5):
                self.assertEqual((judge(i)['position'], judge(i)['state']), (i, 'played'))
            other = self.home('o')/self.folder(2)
            for name, reason, options in (
                    ('controller', 'other settings than the frozen game: players', dict(game=3)),
                    ('mirror', 'other settings than the frozen game: specification.reverse', dict(game=2)),
                    ('opening', 'other settings than the frozen game: family, specification', dict(game=seed)),
                    ('rows of another game', 'trajectory of another game', dict(
                        change=lambda f: shutil.copyfile(other/'recording.json.gz', f/'recording.json.gz'),
                        recording=archive.read(other/'summary.json.gz')['recording'])),
                    ('match', 'match identity mismatch|evidence of another game', dict(match=digest('other'))),
                    ('not reported', 'reported files are not exactly.*missing: .*evidence', dict(
                        files=lambda f: {k: v for k, v in f.items() if 'evidence' not in k})),
                    ('not there', 'staged files are not exactly.*missing: .*evidence', dict(
                        change=lambda f: (f/'evidence.json.gz').unlink())),
                    ('no summary', 'staged files are not exactly.*missing: .*summary', dict(
                        change=lambda f: (f/'summary.json.gz').unlink())),
                    ('one more', 'not expected: .*extra', dict(change=lambda f: (f/'extra').write_text('x'))),
                    ('a link', 'no ordinary files', dict(change=lambda f: (
                        (f/'evidence.json.gz').unlink(), (f/'evidence.json.gz').symlink_to(other/'evidence.json.gz')))),
                    ('another study', 'protocol.json.gz of another study', dict(change=lambda f: (
                        (f.parents[3]/'protocol.json.gz').unlink(),
                        archive.write(f.parents[3]/'protocol.json.gz', dict(self.frozen, salt='x'))))),
                    ('a failure beside it', 'not expected: .*failed-', dict(change=lambda f: self.failure(f)))):
                with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                    judge(**options)

            def lost(folder, **changes):
                shutil.rmtree(folder)
                self.failure(folder, **changes)
            self.assertEqual(judge(change=lost)['state'], 'failed')
            with self.assertRaisesRegex(ValueError, 'nor its failure record'):
                judge(change=lambda f: lost(f, pool='other'))

    def failure(self, folder, **changes):
        error = dict(dict(job=self.jobs[0], pool=self.frozen['pool'], error='RuntimeError', reason='x'), **changes)
        archive.write(folder/f'failed-{digest(error)}.json.gz', error)

    def test_a_refused_attempt_publishes_nothing_and_its_game_is_played_again(self):
        """Both real counterexamples of PR 99, with no new worker in the refusing calls."""
        self.record(3, 'p')
        args, before = ['--part', self.cell, '--upto', 3], self.files('p')
        self.attempt('p', 1, game=3)
        self.attempt('p', 2)
        self.attempt('p', 3)
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('other settings than the frozen game: players', self.said)
        self.attempt('p', 1, omit='evidence.json.gz', n=2)
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('the reported files are not exactly those of this job, missing: ', self.said)
        self.assertEqual((self.files('p'), self.events('p', 'started')), (before, []))
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['started'], done['parallel']['published'], done['parallel']['repaired']), (1, [1, 2, 3], []))
        self.equal('o', 'p')
        self.assertEqual(self.call('parallel', 'status', 'p', '--part', self.cell)['counts'], dict(published=3, refused=2))


@SIM
class RecoveryTests(Recorded):
    def test_an_incomplete_game_of_the_study_is_completed_and_a_wrong_one_is_named(self):
        """What a version without these checks could leave. No file that exists is written again."""
        self.record(3)
        args = ['--part', self.cell, '--upto', 3]
        shutil.copytree(self.root/'o', self.root/'p')
        place = self.home('p')/self.folder(1)
        (place/'evidence.json.gz').unlink()
        before = self.files('p')
        found = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((found['incomplete'], found['verdict']), ([1], None))
        self.call('parallel', 'replay', 'p', *args, code=1)
        self.assertIn('games [1] lack files, run collect first', self.said)
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['started'], done['stopped'], done['parallel']['repaired']), (1, 'repaired', [1]))
        after = self.files('p')
        self.assertEqual({k: after[k] for k in before}, before)
        self.equal('o', 'p')
        self.assertEqual([r['position'] for r in self.events('p', 'checked')], [2, 3])
        self.assertEqual(self.said.count('"stage": "checked"'), 2)
        # Now the recording of game 3 as game 1. It would count for the stop rule and is never overwritten.
        shutil.rmtree(place)
        self.put(self.home('p'), 1, game=3)
        before = self.files('p')
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertRegex(self.said, 'game 1 of the study is not the frozen one, nothing was changed.*: players')
        self.assertEqual((self.files('p'), len(self.events('p', 'started'))), (before, 1))

    def test_a_coordinator_that_dies_between_two_files_leaves_a_game_that_can_be_finished(self):
        self.record(2, 'p')
        args = ['--part', self.cell, '--upto', 2]
        self.attempt('p', 1)
        self.attempt('p', 2)
        # Something else in the place of one file is found before the first link.
        place = self.home('p')/self.folder(1)
        place.mkdir(parents=True)
        shutil.copyfile(self.home('o')/self.folder(2)/'recording.json.gz', place/'recording.json.gz')
        before = self.files('p')
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('exists with other content', self.said)
        self.assertEqual(self.files('p'), before)
        (place/'recording.json.gz').unlink()
        for links, there in ((2, ['evidence.json.gz']), (4, sorted(code.source.FILES))):
            self.call('parallel', 'collect', 'p', *args, code=-signal.SIGKILL, world=self.world(dies_after_links=links))
            self.assertEqual(sorted(p.name for p in place.iterdir()), there)
            self.assertEqual(self.events('p', 'published'), [])
        before = self.files('p')
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['started'], done['parallel']['published']), (0, [2]))
        self.assertEqual([(r['position'], r.get('recovered')) for r in self.events('p', 'published')], [(1, True), (2, None)])
        after = self.files('p')
        self.assertEqual({k: after[k] for k in before}, before)
        self.equal('o', 'p')
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['started'], 0)


class Route(Recorded):
    """All four cells of the real sheet in its order, two time limits of two cells each, at the size of a test."""
    def sheets(self, folder, cells=2, known=None):
        super().sheets(folder, cells, known)
        sheet = json.loads(self.path.read_text())
        sheet['matrix']['cells'] = [dict(c, limit_s=(60, 90)[i//2], probes=[(15, 20)[i % 2]])
                                    for i, c in enumerate(SHEET['matrix']['cells'])]
        self.path.write_text(json.dumps(sheet), encoding='utf8')

    def next(self, root):
        """What the original rules say, which believe every summary."""
        return self.call('original', 'status', root)['next']

    def seen(self, root, cell):
        found = self.call('parallel', 'status', root, '--part', cell)
        return found['decided'], found['incomplete'], found['unverified'], found['route']

    def of(self, cell, work, *args):
        """The same helper for another cell than the first."""
        first, self.cell = self.cell, cell
        try:
            return work(*args)
        finally:
            self.cell = first

    def decided(self, *roots):
        """The original command ends the first cell after four games, two of them at the clock. So the third is next."""
        self.freeze('o')
        self.late = self.world(timeout=[self.seeds[2]])
        done = self.call('original', 'collect', 'o', '--part', CELLS[0], world=self.late)
        self.assertEqual((done['started'], done['stopped'], self.next('o')), (4, 'cell-decided', CELLS[2]))
        for r in roots:
            shutil.copytree(self.root/'o', self.root/r)


@SIM
class RouteTests(Route):
    def test_a_wrong_or_incomplete_game_of_an_earlier_cell_starts_no_later_one(self):
        """The real counterexample of PR 110: game 3 published as game 1 fails the first cell and skips the second."""
        self.record(4)
        shutil.copytree(self.root/'o', self.root/'p')
        self.assertEqual(self.next('p'), CELLS[0])
        shutil.rmtree(self.home('p')/self.folder(1))
        self.put(self.home('p'), 1, game=3)
        self.assertEqual(self.next('p'), CELLS[2])
        before, later = self.files('p'), ['--part', CELLS[2], '--upto', 2]
        self.call('parallel', 'collect', 'p', *later, code=1)
        self.assertRegex(self.said, f'game 1 of {CELLS[0]} is not the frozen one, nothing was changed.*: players')
        for cell in (CELLS[0], CELLS[2]):       # the route is the same from wherever it is asked
            decided, _, unverified, route = self.seen('p', cell)
            self.assertEqual((route['status'], route['next'], list(route['blocked'])), ('blocked', None, [CELLS[0]]))
            self.assertIn(1, route['blocked'][CELLS[0]]['unverified'])
        self.assertEqual(self.seen('p', CELLS[0])[0], None)
        self.call('parallel', 'collect', 'p', '--part', CELLS[0], code=1)
        self.assertIn('game 1 of the study is not the frozen one', self.said)
        # Moved away, its place is open again. Another game lacks a file: unknown too, and no later cell may start.
        shutil.rmtree(self.home('p')/self.folder(1))
        self.put(self.home('p'), 1)
        (self.home('p')/self.folder(2)/'evidence.json.gz').unlink()
        self.call('parallel', 'collect', 'p', *later, code=1)
        self.assertIn(f'games [2] of {CELLS[0]} lack files', self.said)
        self.assertEqual(self.seen('p', CELLS[2])[3]['blocked'][CELLS[0]]['incomplete'], [2])
        self.assertEqual(self.of(CELLS[2], self.events, 'p', 'started'), [])
        self.assertFalse((self.of(CELLS[2], self.home, 'p')/'reference').exists())
        # Completed, it is judged again: undecided, so this cell goes on and the later one still waits.
        self.assertEqual(self.call('parallel', 'collect', 'p', '--part', CELLS[0])['parallel']['repaired'], [2])
        self.equal('o', 'p')
        self.assertEqual({k: v for k, v in self.files('p').items() if self.folder(3).name in k},
                         {k: v for k, v in before.items() if self.folder(3).name in k})
        decided, incomplete, unverified, route = self.seen('p', CELLS[0])
        self.assertEqual((decided, incomplete, unverified, route['next']), (False, [], [], CELLS[0]))
        self.call('parallel', 'collect', 'p', *later, code=1)
        self.assertIn(f'the rules do not allow this cell now, next: {CELLS[0]}', self.said)

    def test_a_cell_that_its_own_games_decided_leads_to_the_next_one(self):
        self.decided('p')
        self.assertEqual(self.seen('p', CELLS[0])[:3], (None, [], [1, 2, 3, 4]))    # nobody checked them yet
        args = ['--part', CELLS[2], '--upto', 2]
        self.call('original', 'collect', 'o', *args)
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['parallel']['published'], done['parallel']['unverified']), ([1, 2], []))
        self.equal('o', 'p')
        self.of(CELLS[2], self.equal, 'o', 'p')
        checked = [(r['study'], r['position']) for r in self.of(CELLS[2], self.events, 'p', 'checked')]
        self.assertEqual(checked, [(self.home('p').name, i) for i in (1, 2, 3, 4)])
        decided, _, unverified, route = self.seen('p', CELLS[0])
        self.assertEqual((decided, unverified, route['status'], route['next']), (True, [], 'collecting', CELLS[2]))
        self.assertEqual(self.seen('p', CELLS[2])[3], route)
        # Other bytes are checked again, whatever they say. Equal ones are not.
        path = self.home('p')/self.folder_of(2)/'evidence.json.gz'
        kept = path.read_bytes()
        path.write_bytes(gzip.compress(gzip.decompress(kept), 1))
        self.assertEqual(self.seen('p', CELLS[2])[3]['blocked'], {CELLS[0]: dict(incomplete=[], unverified=[2])})
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['started'], 0)
        self.assertEqual(len(self.of(CELLS[2], self.events, 'p', 'checked')), 5)
        path.write_bytes(kept[:-9])
        self.call('parallel', 'collect', 'p', '--part', CELLS[2], '--upto', 3, code=1)
        self.assertIn(f'game 2 of {CELLS[0]} is not the frozen one', self.said)
        self.assertEqual(len(self.of(CELLS[2], self.events, 'p', 'started')), 2)

    def folder_of(self, position):
        """Where the first cell of the original keeps this game."""
        jobs = sheets.jobs(sheets.cell(json.loads(self.path.read_text()), CELLS[0]))
        for path in self.home('o').glob('reference/*/games/*/summary.json.gz'):
            if archive.read(path)['job'] == jobs[position-1]:
                return path.parent.relative_to(self.home('o'))

    def test_files_that_change_during_a_call_end_it_before_the_next_start(self):
        self.decided('p')
        jobs = sheets.jobs(sheets.cell(json.loads(self.path.read_text()), CELLS[2]))
        world = self.world(waits={f'{jobs[0]["seed"]}-{int(jobs[0]["reverse"])}': str(self.root/'changed')})
        path = self.home('p')/self.folder_of(1)/'summary.json.gz'
        changed = path.read_bytes()+b'x'
        process = subprocess.Popen(self.command('parallel', world, 'collect', 'p', '--part', CELLS[2], '--upto', 3, '--workers', 1),
                                   env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.stderr.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        while json.loads(process.stderr.readline())['stage'] != 'started':
            pass
        path.write_bytes(changed)
        (self.root/'changed').touch()               # only now can the first game end
        self.assertIn(f'files changed after they were checked: game 1 of {CELLS[0]}', process.stderr.read())
        self.assertEqual(process.wait(60), 1)
        self.assertEqual([r['position'] for r in self.of(CELLS[2], self.events, 'p', 'started')], [1])
        self.assertFalse(list(self.of(CELLS[2], self.home, 'p').glob('reference/*/games')))


@SIM
class EqualTests(Case):
    def test_one_and_two_workers_leave_the_original_folder(self):
        self.freeze('o', 'one', 'two')
        part = ['--part', self.cell, '--split', 'train']
        self.call('original', 'collect', 'o', *part)
        self.call('original', 'replay', 'o', *part, '--branches')
        single = self.call('parallel', 'collect', 'one', *part, '--workers', 1)
        self.assertEqual((single['parallel']['peak']['workers'], single['parallel']['published']), (1, [1, 2, 3, 4]))
        # The first game is the slowest, so the second worker is ahead of it all the time.
        double = self.call('parallel', 'collect', 'two', *part, world=self.world(slow={self.names[0]: 6}))
        self.assertEqual((double['parallel']['peak']['workers'], double['parallel']['published']), (2, [1, 2, 3, 4]))
        self.assertEqual((double['started'], double['stopped'], double['parallel']['peak']['threads']), (4, None, 1))
        rows, _ = ledger.events(self.desk('two'))
        self.assertLess([r['position'] for r in rows if r['event'] == 'staged'].index(2), 1)
        before = self.files('two')
        for root, n in (('one', 1), ('two', 2)):
            done = self.call('parallel', 'replay', root, *part, '--branches', '--workers', n)
            self.assertEqual(done['splits']['train']['replayed-forks'], 4)
        self.assertEqual({k: v for k, v in self.files('two').items() if k in before}, before)
        files = self.equal('o', 'one', 'two')
        self.assertEqual(len([k for k in files if k.startswith('pilot/replayed-forks/')]), 4)
        self.assertTrue(any(k.startswith('reference/train/datasets/q/') for k in files))
        self.assertIn('reference/train/results.json.gz', files)
        # Nothing is left to do, and nothing is done twice.
        self.assertEqual(self.call('parallel', 'collect', 'two', *part)['started'], 0)
        self.assertEqual(self.call('parallel', 'replay', 'two', *part, '--branches')['started'], 0)
        self.assertEqual(self.call('parallel', 'status', 'two', '--part', self.cell)['counts'], dict(published=8))


@SIM
class BoundaryTests(Case):
    def test_the_stop_rule_ends_where_the_original_command_ends(self):
        """The second opening runs into its clock in both mirrors, so game 4 decides the cell while 5 is already played."""
        late, args = [self.seeds[2]], ['--part', self.cell]
        self.freeze('o', 'p')
        alone = self.call('original', 'collect', 'o', *args, world=self.world(timeout=late))
        self.assertEqual((alone['started'], alone['stopped']), (4, 'cell-decided'))
        done = self.call('parallel', 'collect', 'p', *args, world=self.world(timeout=late, slow={self.names[3]: 9}))
        self.assertEqual((done['stopped'], done['verdict']), ('cell-decided', alone['verdict']))
        self.assertEqual(done['parallel']['published'], [1, 2, 3, 4])
        extra = done['parallel']['outside']
        self.assertEqual([g['position'] for g in extra], list(range(5, 5+len(extra))))
        self.assertTrue(1 <= len(extra) <= 2, extra)                    # never more than --ahead
        self.equal('o', 'p')
        # The extra games keep their files, are named, and cannot come into the study later.
        found = self.call('parallel', 'status', 'p', *args)
        self.assertEqual(found['counts'], dict(published=4, outside=len(extra)))
        for a in found['attempts'][4:]:
            stage = self.desk('p')/'attempts'/a['attempt']/'study'
            self.assertEqual({n: ledger.describe(stage/n) for n in a['files']}, a['files'])
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('the rules do not allow this cell now', self.said)
        self.equal('o', 'p')

    def test_staged_games_that_decide_the_cell_stop_new_ones_at_once(self):
        """Games 3 and 4 are back and undecided while 2 still runs. Nothing after them is started."""
        self.freeze('p')
        fourth = digest(sheets.jobs(sheets.cell(json.loads(self.path.read_text()), self.cell))[3])
        back = self.desk('p')/f'attempts/game-0004-{fourth[:16]}-1/result.json'
        done = self.call('parallel', 'collect', 'p', '--part', self.cell, '--ahead', 5,
                         world=self.world(timeout=[self.seeds[2]], waits={self.names[1]: str(back)}))
        started = [r['position'] for r in ledger.events(self.desk('p'))[0] if r['event'] == 'started']
        self.assertEqual(done['parallel']['published'], [1, 2, 3, 4])
        self.assertEqual((sorted(started)[:4], len(started) <= 5), ([1, 2, 3, 4], True))
        self.assertEqual(done['stopped'], 'cell-decided')


@SIM
class CrashTests(Case):
    def start(self, *args, world):
        process = subprocess.Popen(self.command('parallel', world, 'collect', 'p', '--part', self.cell, *args), env=self.env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.stderr.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_a_killed_coordinator_leaves_no_worker_and_repeats_no_game(self):
        self.freeze('o', 'p')
        process, pids = self.start('--upto', 4, world=self.world(slow={self.names[1]: 120})), {}
        while True:     # until game 1 is published, 2 hangs and 3 waits for it in staging
            row = json.loads(process.stderr.readline())
            if row['stage'] == 'started':
                pids[row['position']] = row['pid']
            if row['stage'] == 'started' and row['position'] == 4:
                break
        process.kill()
        process.wait()
        until = time.monotonic()+10
        while any(Path(f'/proc/{pids[k]}').exists() for k in (2, 4)):
            self.assertLess(time.monotonic(), until, 'a worker outlived its coordinator')
            time.sleep(.1)
        before = self.files('p')
        self.assertEqual(sum(k.endswith('summary.json.gz') for k in before), 1)
        done = self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 4)
        self.assertEqual((done['started'], done['parallel']['published']), (2, [2, 3, 4]))
        after = self.files('p')
        self.assertEqual({k: after[k] for k in before}, before)         # same bytes, times and inodes
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', 4)
        self.equal('o', 'p')
        found = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual(found['counts'], dict(published=4, lost=2))
        self.assertEqual({a['why'] for a in found['attempts'] if a['state'] == 'lost'}, {'coordinator-gone'})

    def test_a_dead_or_late_worker_publishes_nothing_and_ends_the_call(self):
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 3]
        done = self.call('parallel', 'collect', 'p', *args, code=1, world=self.world(play_dies=[self.names[0]]))
        self.assertEqual((done['stopped'], done['parallel']['published']), ('worker-died', []))
        self.assertEqual([(g['position'], g['exit']) for g in done['parallel']['lost']], [(1, -signal.SIGKILL)])
        self.assertFalse(list(self.home('p').glob('reference/*/games')))
        done = self.call('parallel', 'collect', 'p', *args, '--job-minutes', .1, '--workers', 1, code=1,
                         world=self.world(slow={self.names[0]: 60}))
        self.assertEqual((done['stopped'], done['started']), ('timeout', 1))
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['parallel']['published'], done['started']), ([1, 2, 3], 2))      # 2 was kept

    def test_one_signal_lets_running_games_finish(self):
        self.freeze('p')
        process = self.start('--upto', 4, world=self.world(slow={n: 3 for n in self.names}))
        self.assertEqual([json.loads(process.stderr.readline())['stage'] for _ in range(2)], ['started']*2)
        process.send_signal(signal.SIGTERM)
        self.assertEqual(process.wait(60), 0)
        end = ledger.events(self.desk('p'))[0][-1]
        self.assertEqual((end['event'], end['stopped'], end['published'], end['lost']), ('end', 'signal', [1, 2], []))

    def test_a_failed_game_keeps_its_place_as_in_the_original(self):
        self.freeze('o', 'p')
        args, broken = ['--part', self.cell, '--upto', 3], self.world(play_fails=[self.names[1]])
        for who, root in (('original', 'o'), ('parallel', 'p')):
            done = self.call(who, 'collect', root, *args, world=broken)
            self.assertEqual((done['splits']['train']['played'], done['splits']['train']['failed']), (2, 1))
        self.equal('o', 'p')
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['started'], 0)
        for who, root in (('original', 'o'), ('parallel', 'p')):
            self.assertEqual(self.call(who, 'collect', root, *args, '--retry-failed')['started'], 1)
        self.equal('o', 'p')


@SIM
class RefusalTests(Case):
    def test_one_coordinator_one_claim_and_no_original_beside_it(self):
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 2]
        before = self.files('p')
        self.desk('p').mkdir(parents=True)
        with (self.desk('p')/'coordinator.lock').open('ab') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.call('parallel', 'collect', 'p', *args, code=1)
            self.assertIn('another coordinator works on', self.said)
        original = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(100)', 'tools/loop_open_study.py',
                                     'collect', '--data-root', str(self.root/'p')])
        try:
            self.call('parallel', 'collect', 'p', *args, code=1)
            self.assertIn(f'loop_open_study (pid {original.pid})', self.said)
        finally:
            original.kill()
            original.wait()
        # The same job twice: the second worker finds the claim held and leaves nothing.
        job = sheets.jobs(sheets.cell(json.loads(self.path.read_text()), self.cell))[0]
        claim = guard.lock(self.desk('p')/'claims'/f'game-{digest(job)}.lock')
        done = self.call('parallel', 'collect', 'p', *args, '--workers', 1, code=1)
        self.assertEqual([g['exit'] for g in done['parallel']['lost']], [75])
        self.assertEqual(self.files('p'), before)
        # Nor may a new call begin while that worker lives.
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('still runs', self.said)
        claim.close()
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['parallel']['published'], [1, 2])

    def test_changed_or_foreign_staged_files_are_never_published(self):
        self.freeze('p')
        # Game 1 dies while 2 finishes, so 2 stays in staging between two calls.
        self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 2, code=1,
                  world=self.world(play_dies=[self.names[0]]))
        attempt = next(self.desk('p').glob('attempts/game-0002-*'))
        task, result = (ledger.load(attempt/n) for n in ('task.json', 'result.json'))
        name = next(n for n in result['files'] if n.endswith('summary.json.gz'))
        kept, summary = (attempt/'study'/name).read_bytes(), archive.read(attempt/'study'/name)
        before = self.files('p')

        def refused(reason):
            again = attempt.with_name(attempt.name[:-1]+str(int(attempt.name[-1])+refused.n))
            shutil.copytree(attempt, again)
            refused.n += 1
            self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 2, code=1)
            self.assertIn(reason, self.said)
            self.assertEqual(self.files('p'), before)
            shutil.rmtree(again)
        refused.n = 1
        (attempt/'study'/name).write_bytes(kept[:-9])
        refused('staged files changed')
        # A summary that fits its own checksum and the worker's list, but not the recorded game.
        (attempt/'study'/name).unlink()
        archive.write(attempt/'study'/name, dict(summary, winners=[2 if summary['winners'] == [1] else 1]))
        ledger.dump(attempt/'result.json', dict(result, files=dict(result['files'], **{
            name: ledger.describe(attempt/'study'/name)})))
        refused('label without its terminal cause')
        (attempt/'study'/name).write_bytes(kept)
        ledger.dump(attempt/'result.json', dict(result, job=digest('other')))
        refused('result of another study')
        ledger.dump(attempt/'result.json', result)
        ledger.dump(attempt/'task.json', dict(task, binding=dict(task['binding'], study=digest('other'))))
        refused('result of another study')

    def test_a_worker_writes_only_into_its_own_folder(self):
        with TemporaryDirectory() as path:
            mine, written = Path(path)/'mine', []
            fence = code.worker.fenced(Namespace(write=lambda p, v: written.append(p)), mine)
            fence(mine/'a/b.json.gz', 1)
            for other in (Path(path)/'study/b.json.gz', mine/'../study/b.json.gz', mine):
                with self.assertRaisesRegex(ValueError, 'may not write'):
                    fence(other, 1)
            self.assertEqual(written, [mine/'a/b.json.gz'])

    def test_a_plan_file_may_not_be_a_cell_or_a_formal_study(self):
        sheet = json.loads(self.path.read_text())
        self.freeze('p')
        for plan, reason in ((sheets.cell(sheet, self.cell), 'is a cell of a sheet, use --part'),
                             (sheets.formal(sheet, self.cell, sheets.FULL), 'must be a pilot')):
            path = self.root/'plan.json'
            path.write_text(json.dumps(plan))
            args = ['--data-root', str(self.root/'p'), '--engine', self.engine, '--profile', str(self.root),
                    '--plan', str(path)]
            done = subprocess.run([sys.executable, '-B', str(HOST), str(self.world()), 'parallel', 'collect', *args],
                                  env=self.env, capture_output=True, text=True, timeout=120)
            self.assertIn(reason, done.stderr)
            done = subprocess.run([sys.executable, '-B', str(HOST), str(self.world()), 'bench', str(path), self.engine,
                                   str(self.root), str(self.root/'bench')], env=self.env, capture_output=True, text=True, timeout=120)
            self.assertIn(reason, done.stderr)
            self.assertFalse((self.root/'bench').exists())


@SIM
class ProofTests(Case):
    def test_a_replay_that_disagrees_leaves_no_proof(self):
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 2]
        for n in (1, 2):        # the budget counts starts, so two free workers still get one game
            done = self.call('parallel', 'collect', 'p', *args, '--max-games', 1)
            self.assertEqual((done['started'], done['stopped'], done['parallel']['published']),
                             (1, 'max-games' if n == 1 else None, [n]))
        done = self.call('parallel', 'replay', 'p', *args, code=1, world=self.world(prove_fails=[self.names[0]]))
        self.assertEqual((done['stopped'], done['parallel']['published'], done['parallel']['waiting']), ('worker-error', [], [2]))
        self.assertEqual(done['parallel']['lost'][0]['reason'], 'decreed failure')
        self.assertFalse((self.home('p')/'pilot/replayed').exists())
        done = self.call('parallel', 'replay', 'p', *args)      # a parent proof, and the waiting one is used
        self.assertEqual((done['started'], done['parallel']['published']), (1, [1, 2]))
        path = next((self.home('p')/'pilot/replayed').iterdir())
        record = archive.read(path)
        path.unlink()
        archive.write(path, dict(record, frames=1))
        self.call('parallel', 'replay', 'p', *args, code=1)
        self.assertIn('is no proof of this game', self.said)


@SIM
class EarlierProducerTests(Route):
    def checkout(self):
        """A clean sparse checkout of 52e5426e as the producer. Returns its folder, git command and environment."""
        old = self.root/'old'
        git = ['git', '-C', str(old)]
        env = dict(self.env, GIT_CONFIG_GLOBAL=os.devnull)
        made = subprocess.run(['git', 'clone', '-q', '-s', '-n', str(ROOT), str(old)], env=env, capture_output=True)
        if made.returncode or subprocess.run([*git, 'cat-file', '-e', EARLIER], env=env, capture_output=True).returncode:
            self.skipTest('the earlier revision is not in this clone')
        for step in (['sparse-checkout', 'set', 'training', 'tools', 'experiments'], ['checkout', '-q', '--detach', EARLIER]):
            subprocess.run([*git, *step], env=env, check=True, capture_output=True)
        self.producer = str(old)
        return old, git, env

    def test_the_same_counterexamples_are_refused_with_the_first_producer(self):
        _, git, env = self.checkout()
        self.record(3, 'p')
        args = ['--part', self.cell, '--upto', 3]
        for i, game in ((1, 3), (2, None), (3, None)):
            self.attempt('p', i, game=game)
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('other settings than the frozen game: players', self.said)
        done = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual((done['started'], done['parallel']['published']), (1, [1, 2, 3]))
        before = self.files('p')
        (self.home('p')/self.folder(2)/'evidence.json.gz').unlink()
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['parallel']['repaired'], [2])
        after = self.files('p')
        self.assertEqual([k for k in before if after[k] != before[k]], [(self.folder(2)/'evidence.json.gz').as_posix()])
        self.equal('o', 'p')
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_the_first_producer_starts_no_cell_after_one_that_is_not_proved(self):
        """Its own rules take any file that names the summary for a fork proof, here the proof of the parent game."""
        _, git, env = self.checkout()
        self.decided('p')
        args = ['--part', CELLS[2], '--upto', 1]
        self.call('original', 'replay', 'p', '--part', CELLS[0], '--upto', 1)
        proof = next((self.home('p')/'pilot/replayed').iterdir())
        false = proof.parent.with_name('replayed-forks')/proof.name
        false.parent.mkdir()
        shutil.copyfile(proof, false)
        self.assertEqual(self.next('p'), CELLS[2])
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('is no proof of this game', self.said)
        self.assertEqual(self.seen('p', CELLS[2])[3]['blocked'][CELLS[0]]['unverified'], [1, 2, 3, 4])
        self.assertEqual(self.of(CELLS[2], self.events, 'p', 'started'), [])
        false.unlink()
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['parallel']['published'], [1])
        self.assertEqual(self.seen('p', CELLS[0])[3]['next'], CELLS[2])
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_the_first_producer_continues_its_own_cells(self):
        """The checkout stays unchanged and leaves what its own command leaves."""
        old, git, env = self.checkout()
        self.freeze('o', 'p')
        args = ['--part', self.cell, '--upto', 3]
        self.call('original', 'collect', 'o', *args, '--max-games', 1)
        shutil.rmtree(self.root/'p')
        shutil.copytree(self.root/'o', self.root/'p')       # one game of the original command is already there
        before = self.files('p')
        self.call('original', 'collect', 'o', *args)
        self.assertEqual(self.call('parallel', 'collect', 'p', *args)['parallel']['published'], [2, 3])
        after = self.files('p')
        self.assertEqual({k: after[k] for k in before}, before)
        self.call('original', 'replay', 'o', *args, '--branches')
        self.call('parallel', 'replay', 'p', *args, '--branches')
        self.equal('o', 'p')
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')
        # This version may read those cells and never continue them.
        self.producer = None
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn(f'was frozen by revision {EARLIER}', self.said)
        self.equal('o', 'p')
        # A changed checkout is no producer.
        (old/'tools/loop_open_study.py').write_text('raise SystemExit\n')
        self.producer = str(old)
        self.call('parallel', 'status', 'p', '--part', self.cell, code=1)
        self.assertIn('has changed files', self.said)

    def test_real_counterexamples_with_resealed_cache_are_refused_and_early_stop_holds(self):
        """All 3 real P2 counterexamples on 52e5426e + a4d23fc2, plus true early-stop parity."""
        _, git, env = self.checkout()
        self.sheets(self.root/'sheets', known=['pressure', 'range-pressure'])
        self.freeze('d1', 'es_orig', 'es_par')
        self.call('parallel', 'collect', 'd1', '--part', CELLS[0], '--upto', 2)
        home = self.home('d1')
        self.assertFalse((self.desk('d1')/'index.json').exists())

        frozen = archive.read(home/'protocol.json.gz')
        order = archive.read(home/'pilot/order.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        binding = dict(study=digest(frozen), code=order['code'])
        b_sha = sha256(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        tag = dict(revision=EARLIER, loop=code.source.EARLIER[EARLIER], changed=False, has_proofs=False)

        def write_resealed_index(root_name, entries):
            h = self.home(root_name)
            desk = self.root/root_name/'training/rl-loop-parallel'/h.name
            desk.mkdir(parents=True, exist_ok=True)
            body = dict(schema='ab.open-parallel.index.v1', producer=tag, entries=entries)
            enc = json.dumps(body, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(',', ':')).encode('utf8')
            (desk/'index.json').write_text(json.dumps(dict(body=body, sha256=sha256(enc).hexdigest()),
                                                      sort_keys=True, indent=1), encoding='utf8')

        def make_entry(root_name, pos, row_patch=None, forks_valid=False):
            h = self.home(root_name)
            j = jobs[pos-1]
            k = digest(j)
            sched = archive.read(h/'reference'/j['split']/'schedule.json.gz')
            art = digest(dict(pool=sched['pool'], job=j, options=sched['settings']))
            f = h/'reference'/j['split']/'games'/art
            fp = h/'pilot/replayed-forks'/f'{k}.json.gz'
            pp = h/'pilot/replayed'/f'{k}.json.gz'
            inputs = dict(
                protocol=ledger.describe(h/'protocol.json.gz'), order=ledger.describe(h/'pilot/order.json.gz'),
                schedule=ledger.describe(h/'reference'/j['split']/'schedule.json.gz'),
                summary=ledger.describe(f/'summary.json.gz'), recording=ledger.describe(f/'recording.json.gz'),
                evidence=ledger.describe(f/'evidence.json.gz'),
                parent_proof=ledger.describe(pp) if pp.is_file() else None,
                forks_proof=ledger.describe(fp) if fp.is_file() else None,
                failed=[],
            )
            row = dict(position=pos, job=k, split=j['split'], family=j['family'], seed=j['seed'],
                       opponent=j['opponent'], reverse=j['reverse'], seat=j['seat'], state='played',
                       failures=[], natural=True, status='win', ending='conquest', seconds=18,
                       probes=[], sides=dict(subject=dict(target='win'), opponent=dict(target='loss')),
                       replayed=False, forks_replayed=forks_valid, trajectory='0'*64)
            if row_patch:
                row.update(row_patch)
            return dict(study=h.name, binding=b_sha, position=pos, job=k, split=j['split'],
                        artifact=art, inputs=inputs, row=row, has_trajectory=True,
                        parent_proof_valid=None, forks_proof_valid=forks_valid, forks_proof_trusted=forks_valid)

        # Counterexample 1: missing fork proof + resealed index.json claiming row.forks_replayed=True.
        shutil.copytree(self.root/'d1', self.root/'ce1')
        write_resealed_index('ce1', [make_entry('ce1', 1, forks_valid=True), make_entry('ce1', 2, forks_valid=True)])
        st1 = self.call('parallel', 'status', 'ce1', '--part', CELLS[0])
        self.assertEqual((st1['verdict']['unproved'], st1['unverified']), (2, []))
        rep1 = self.call('parallel', 'replay', 'ce1', '--part', CELLS[0], '--upto', 2, '--branches')
        self.assertEqual((rep1['started'], rep1['verdict']['unproved']), (2, 0))

        # Add real fork proofs to d1 for Counterexamples 2 & 3.
        self.call('parallel', 'replay', 'd1', '--part', CELLS[0], '--upto', 2, '--branches')
        base_st = self.call('parallel', 'status', 'd1', '--part', CELLS[0])
        self.assertEqual((base_st['verdict']['parents']['status'], base_st['decided'], base_st['route']['next']),
                         ('open', False, CELLS[0]))

        # Counterexample 2: two distinct trajectories + resealed index.json setting P2 trajectory = P1 trajectory.
        shutil.copytree(self.root/'d1', self.root/'ce2')
        write_resealed_index('ce2', [make_entry('ce2', 1, {'trajectory': 'a'*64}, forks_valid=True),
                                     make_entry('ce2', 2, {'trajectory': 'a'*64}, forks_valid=True)])
        st2 = self.call('parallel', 'status', 'ce2', '--part', CELLS[0])
        self.assertEqual((st2['verdict']['parents']['repeated'], st2['verdict']['parents']['status'],
                          st2['decided'], st2['route']['next']), ([], 'open', False, CELLS[0]))
        self.call('parallel', 'collect', 'ce2', '--part', CELLS[2], '--upto', 1, code=1)
        self.assertIn(f'the rules do not allow this cell now, next: {CELLS[0]}', self.said)

        # Counterexample 3: tampered fork proof (frames+1) + updated inputs.forks_proof SHA + resealed index.json.
        shutil.copytree(self.root/'d1', self.root/'ce3')
        pf = sorted((self.home('ce3')/'pilot/replayed-forks').iterdir())[0]
        rec = archive.read(pf)
        pf.unlink()
        archive.write(pf, dict(rec, frames=rec['frames']+1))
        write_resealed_index('ce3', [make_entry('ce3', 1, forks_valid=True), make_entry('ce3', 2, forks_valid=True)])
        st3 = self.call('parallel', 'status', 'ce3', '--part', CELLS[0])
        self.assertEqual((len(st3['unverified']), st3['verdict'], st3['route']['status']), (1, None, 'blocked'))
        self.call('parallel', 'replay', 'ce3', '--part', CELLS[0], '--upto', 2, '--branches', code=1)
        self.assertIn('is no proof of this game', self.said)
        # Removing the tampered proof allows legitimate replay to recover cleanly.
        pf.unlink()
        fixed3 = self.call('parallel', 'replay', 'ce3', '--part', CELLS[0], '--upto', 2, '--branches')
        self.assertEqual((fixed3['started'], fixed3['verdict']['unproved']), (1, 0))

        # True early-stop on 52e5426e still matches original even with a forged resealed index.json hiding failure.
        late = self.world(timeout=[self.seeds[0]])
        alone = self.call('original', 'collect', 'es_orig', '--part', CELLS[0], world=late)
        self.assertEqual((alone['stopped'], self.next('es_orig')), ('cell-decided', CELLS[2]))
        self.assertGreater(alone['started'], 2)
        self.call('parallel', 'collect', 'es_par', '--part', CELLS[0], '--max-games', 2, world=late)
        write_resealed_index('es_par', [make_entry('es_par', 1, {'natural': True, 'ending': 'conquest'}),
                                        make_entry('es_par', 2, {'natural': True, 'ending': 'conquest'})])
        done = self.call('parallel', 'collect', 'es_par', '--part', CELLS[0], world=late)
        self.assertEqual((done['stopped'], done['verdict']), ('cell-decided', alone['verdict']))
        self.equal('es_orig', 'es_par')
        self.assertEqual(self.call('parallel', 'status', 'es_par', '--part', CELLS[0])['route']['next'], CELLS[2])
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')


@SIM
class FormalTests(Case):
    def test_a_formal_study_needs_its_registration_for_every_start(self):
        self.sheets(self.root/'sheets', 1)
        self.freeze('p')
        self.call('parallel', 'collect', 'p', '--part', 'formal', code=1)
        self.assertIn('selected no formal study yet', self.said)
        self.call('parallel', 'collect', 'p', '--part', self.cell)
        self.call('parallel', 'replay', 'p', '--part', self.cell, '--branches')
        home = Path(self.call('original', 'freeze', 'p', '--part', 'formal')['home'])
        shutil.copytree(self.root/'p', self.root/'o')
        record = home/'open/registration.json.gz'
        kept = record.read_bytes()
        record.unlink()
        self.call('parallel', 'collect', 'p', '--part', 'formal', '--upto', 2, code=1)
        self.assertFalse((home/'reference').exists())
        record.write_bytes(kept)
        done = self.call('parallel', 'collect', 'p', '--part', 'formal', '--upto', 2)
        self.assertEqual((done['parallel']['published'], done['verdict']), ([1, 2], None))
        self.call('original', 'collect', 'o', '--part', 'formal', '--upto', 2)
        twin = self.root/'o/training/rl-loop'/home.name
        self.assertTrue(code.report.compare(archive, home, twin)['identical'])
        self.assertFalse((home/'heads').exists())


@SIM
class BenchTests(Case):
    def test_both_arms_are_kept_and_compared(self):
        plan = PLANS/'reference-pilot-v2.json'
        with patch.dict(self.env):
            done = subprocess.run([sys.executable, '-B', str(HOST), str(self.world(sheets=None)), 'bench', str(plan),
                                   self.engine, str(self.root), str(self.root/'bench')], env=self.env,
                                  capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        found = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual((found['status'], found['workers_seen'], found['comparison']['games'], found['comparison']['proofs']),
                         ('PASS', 2, 2, 2))
        homes = [Path(found['homes'][k]) for k in ('original', 'parallel')]
        victim = next(homes[1].glob('reference/train/games/*/evidence.json.gz'))
        victim.write_bytes(victim.read_bytes()+b'x')
        bad = code.report.compare(archive, *homes)
        self.assertEqual((bad['identical'], bad['different']), (False, [victim.relative_to(homes[1]).as_posix()]))


@SIM
class CacheSecurityTests(Route):
    def _resealed_index(self, root_name, entries, *, cell=None):
        """Write an attacker-resealed rl-loop-parallel/<study>/index.json with a valid outer SHA-256."""
        cell = cell or self.cell
        h = self.of(cell, self.home, root_name)
        desk = self.root/root_name/'training/rl-loop-parallel'/h.name
        desk.mkdir(parents=True, exist_ok=True)
        prod = code.source.Source(ROOT)
        tag = dict(revision=prod.revision, loop=prod.loop, changed=bool(prod.changed), has_proofs=True)
        body = dict(schema='ab.open-parallel.index.v1', producer=tag, entries=entries)
        enc = json.dumps(body, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(',', ':')).encode('utf8')
        path = desk/'index.json'
        path.write_text(json.dumps(dict(body=body, sha256=sha256(enc).hexdigest()), sort_keys=True, indent=1),
                        encoding='utf8')
        return path

    def _entry_for(self, root_name, pos, *, cell=None, row_patch=None, parent_valid=True, forks_valid=True):
        cell = cell or self.cell
        h = self.of(cell, self.home, root_name)
        frozen = archive.read(h/'protocol.json.gz')
        order = archive.read(h/'pilot/order.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        j = jobs[pos-1]
        k = digest(j)
        sched = archive.read(h/'reference'/j['split']/'schedule.json.gz')
        art = digest(dict(pool=sched['pool'], job=j, options=sched['settings']))
        f = h/'reference'/j['split']/'games'/art
        fp = h/'pilot/replayed-forks'/f'{k}.json.gz'
        pp = h/'pilot/replayed'/f'{k}.json.gz'
        binding = dict(study=digest(frozen), code=order['code'])
        b_sha = sha256(json.dumps(binding, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        inputs = dict(
            protocol=ledger.describe(h/'protocol.json.gz'), order=ledger.describe(h/'pilot/order.json.gz'),
            schedule=ledger.describe(h/'reference'/j['split']/'schedule.json.gz'),
            summary=ledger.describe(f/'summary.json.gz'), recording=ledger.describe(f/'recording.json.gz'),
            evidence=ledger.describe(f/'evidence.json.gz'),
            parent_proof=ledger.describe(pp) if pp.is_file() else None,
            forks_proof=ledger.describe(fp) if fp.is_file() else None,
            failed=[],
        )
        row = dict(position=pos, job=k, split=j['split'], family=j['family'], seed=j['seed'],
                   opponent=j['opponent'], reverse=j['reverse'], seat=j['seat'], state='played',
                   failures=[], natural=True, status='win', ending='conquest', seconds=18,
                   probes=[], sides=dict(subject=dict(target='win'), opponent=dict(target='loss')),
                   replayed=parent_valid, forks_replayed=forks_valid, rejected_proofs={}, trajectory='0'*64)
        if row_patch:
            row.update(row_patch)
        return dict(study=h.name, binding=b_sha, position=pos, job=k, split=j['split'], artifact=art,
                    inputs=inputs, row=row, has_trajectory=True, parent_proof_valid=parent_valid,
                    forks_proof_valid=forks_valid, forks_proof_trusted=forks_valid)

    def test_same_size_and_preserved_mtime_tamper_and_in_process_reuse(self):
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 2]
        first = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual(first['parallel']['published'], [1, 2])
        # No persistent index.json is created; each new process reads real original files once and reuses in-process.
        self.assertFalse((self.desk('p')/'index.json').exists())
        warm = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual(warm['started'], 0)
        self.assertEqual((warm['parallel']['verification']['checked_cached'],
                          warm['parallel']['verification']['checked_inspected'],
                          warm['parallel']['verification']['rows_computed']), (2, 0, 2))
        self.assertGreaterEqual(warm['parallel']['verification']['rows_cached'], 2)
        # Flip one byte in evidence.json.gz while preserving exact file size AND original mtime_ns.
        frozen = archive.read(self.home('p')/'protocol.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        settings = archive.read(self.home('p')/'reference/train/schedule.json.gz')['settings']
        key1 = digest(dict(pool=frozen['pool'], job=jobs[0], options=settings))
        ev = self.home('p')/'reference/train/games'/key1/'evidence.json.gz'
        raw = bytearray(ev.read_bytes())
        st = ev.stat()
        raw[-1] ^= 0xFF
        ev.write_bytes(bytes(raw))
        os.utime(ev, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertEqual((ev.stat().st_size, ev.stat().st_mtime_ns), (st.st_size, st.st_mtime_ns))
        status = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((status['unverified'], status['verdict'], status['route']['status']), ([1], None, 'blocked'))
        self.call('parallel', 'collect', 'p', *args, code=1)
        self.assertIn('game 1 of the study is not the frozen one', self.said)

    def test_cache_missing_corrupt_resealed_and_missing_events_never_alter_verdict(self):
        self.sheets(self.root/'sheets', known=['pressure', 'range-pressure'])
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 2]
        self.call('parallel', 'collect', 'p', *args)
        index_path = self.desk('p')/'index.json'
        # 1. Cache missing -> normal status from real files.
        self.assertFalse(index_path.exists())
        st0 = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((st0['unverified'], st0['verdict']['unproved'], st0['route']['next']), ([], 2, CELLS[0]))
        # 2. Cache corrupt -> ignored cleanly.
        index_path.write_bytes(b'{broken')
        st_corrupt = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((st_corrupt['unverified'], st_corrupt['verdict']['unproved']), ([], 2))
        # 3. Resealed index.json forging forks_replayed=True, colliding trajectories, and timeout ending -> ALL ignored.
        self._resealed_index('p', [
            self._entry_for('p', 1, row_patch={'trajectory': 'c'*64, 'ending': 'timeout', 'natural': False},
                            forks_valid=True),
            self._entry_for('p', 2, row_patch={'trajectory': 'c'*64, 'ending': 'timeout', 'natural': False},
                            forks_valid=True),
        ])
        st_forged = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((st_forged['unverified'], st_forged['verdict']['unproved'],
                          st_forged['verdict']['parents']['repeated'], st_forged['verdict']['parents']['unresolved'],
                          st_forged['decided'], st_forged['route']['next']),
                         ([], 2, [], 0, False, CELLS[0]))
        # 4. Missing events.jsonl alongside valid resealed index.json -> MUST stay blocked and force full re-inspect.
        (self.desk('p')/'events.jsonl').unlink()
        st_noev = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((st_noev['unverified'], st_noev['verdict'], st_noev['route']['status']),
                         ([1, 2], None, 'blocked'))
        rechecked = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual(rechecked['parallel']['verification']['checked_inspected'], 2)
        self.assertEqual([r['position'] for r in self.events('p', 'checked')], [1, 2])
        # 5. Recompressed evidence.json.gz with identical JSON + restored mtime -> forces full re-check.
        frozen = archive.read(self.home('p')/'protocol.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        settings = archive.read(self.home('p')/'reference/train/schedule.json.gz')['settings']
        key1 = digest(dict(pool=frozen['pool'], job=jobs[0], options=settings))
        ev = self.home('p')/'reference/train/games'/key1/'evidence.json.gz'
        st_ev = ev.stat()
        ev.write_bytes(gzip.compress(gzip.decompress(ev.read_bytes()), 1))
        os.utime(ev, ns=(st_ev.st_atime_ns, st_ev.st_mtime_ns))
        self.assertEqual(self.call('parallel', 'status', 'p', '--part', self.cell)['unverified'], [1])
        again = self.call('parallel', 'collect', 'p', *args)
        self.assertEqual(again['parallel']['verification']['checked_inspected'], 1)
        self.assertEqual(len(self.events('p', 'checked')), 3)

    def test_legitimate_proof_changes_and_tampered_proof_with_resealed_cache(self):
        self.freeze('p')
        args = ['--part', self.cell, '--upto', 2]
        self.call('parallel', 'collect', 'p', *args)
        self.assertEqual(self.call('parallel', 'status', 'p', '--part', self.cell)['verdict']['unproved'], 2)
        # Parent proof alone leaves fork proofs unproved.
        p_rep = self.call('parallel', 'replay', 'p', *args)
        self.assertEqual((p_rep['splits']['train']['replayed'], p_rep['verdict']['unproved']), (2, 2))
        # Fork proofs prove both games.
        f_rep = self.call('parallel', 'replay', 'p', *args, '--branches')
        self.assertEqual(f_rep['verdict']['unproved'], 0)
        self.assertEqual(self.call('parallel', 'replay', 'p', *args, '--branches')['started'], 0)
        # Legitimate gzip recompression of a valid fork proof (different bytes, same canonical JSON) stays valid.
        proof_path = sorted((self.home('p')/'pilot/replayed-forks').iterdir())[0]
        proof_path.write_bytes(gzip.compress(gzip.decompress(proof_path.read_bytes()), 1))
        st_recomp = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual((st_recomp['unverified'], st_recomp['verdict']['unproved']), ([], 0))
        self.assertEqual(self.call('parallel', 'replay', 'p', *args, '--branches')['started'], 0)
        # Legitimate removal of a fork proof is immediately noticed and regenerated cleanly.
        proof_path.unlink()
        self.assertEqual(self.call('parallel', 'status', 'p', '--part', self.cell)['verdict']['unproved'], 1)
        regen = self.call('parallel', 'replay', 'p', *args, '--branches')
        self.assertEqual((regen['started'], regen['verdict']['unproved']), (1, 0))
        # Tamper fork proof (frames+1) with restored mtime AND update/reseal index.json -> MUST refuse.
        st0 = proof_path.stat()
        rec = archive.read(proof_path)
        proof_path.unlink()
        archive.write(proof_path, dict(rec, frames=rec['frames']+1))
        os.utime(proof_path, ns=(st0.st_atime_ns, st0.st_mtime_ns))
        self._resealed_index('p', [self._entry_for('p', 1, forks_valid=True),
                                   self._entry_for('p', 2, forks_valid=True)])
        st_bad = self.call('parallel', 'status', 'p', '--part', self.cell)
        self.assertEqual(st_bad['verdict']['unproved'], 1)
        self.assertEqual(len(st_bad['verdict']['rejected_proofs']), 1)
        self.call('parallel', 'replay', 'p', *args, '--branches', code=1)
        self.assertIn('is no proof of this game', self.said)
        # Tamper parent proof + reseal index.json -> parent replay MUST refuse too.
        parent_proof = sorted((self.home('p')/'pilot/replayed').iterdir())[0]
        prec = archive.read(parent_proof)
        parent_proof.unlink()
        archive.write(parent_proof, dict(prec, frames=prec['frames']+1))
        self._resealed_index('p', [self._entry_for('p', 1, parent_valid=True),
                                   self._entry_for('p', 2, parent_valid=True)])
        self.call('parallel', 'replay', 'p', *args, code=1)
        self.assertIn('is no proof of this game', self.said)

    def test_formal_registration_and_partitions_resist_resealed_cache(self):
        Case.sheets(self, self.root/'sheets', 1)
        self.freeze('p')
        # Plant forged resealed cache on undecided cell -> formal study STILL refused.
        self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 2)
        self._resealed_index('p', [self._entry_for('p', 1, forks_valid=True),
                                   self._entry_for('p', 2, forks_valid=True)])
        self.call('parallel', 'collect', 'p', '--part', 'formal', code=1)
        self.assertIn('selected no formal study yet', self.said)
        # Complete genuine diagnosis & freeze formal study.
        self.call('parallel', 'collect', 'p', '--part', self.cell)
        self.call('parallel', 'replay', 'p', '--part', self.cell, '--branches')
        home = Path(self.call('original', 'freeze', 'p', '--part', 'formal')['home'])
        shutil.copytree(self.root/'p', self.root/'o')
        # Plant forged resealed cache claiming the diagnostic cell failed (repeated-games) ->
        # real registration gate reads original evidence directly and succeeds cleanly.
        self._resealed_index('p', [
            self._entry_for('p', 1, row_patch={'trajectory': 'e'*64, 'ending': 'timeout', 'natural': False}),
            self._entry_for('p', 2, row_patch={'trajectory': 'e'*64, 'ending': 'timeout', 'natural': False}),
        ])
        world = self.world(cpus=8, helper_min_bytes=0)
        for split in ('train', 'dev', 'calibration'):
            self.call('original', 'collect', 'o', '--part', 'formal', '--split', split)
            done = self.call('parallel', 'collect', 'p', '--part', 'formal', '--split', split,
                             '--workers', 4, world=world)
            self.assertTrue(done['splits'][split]['finished'])
        twin = self.root/'o/training/rl-loop'/home.name
        self.assertTrue(code.report.compare(archive, home, twin)['identical'])
        # Original Experiment._dataset full validation passes on every closed partition and task.
        self.addCleanup(sys.path.__setitem__, slice(None), list(sys.path))
        with patch.object(sheets, 'FOLDER', self.path.parent), patch.object(engines, 'checkout', lambda *_: None):
            producer = code.source.Source()
            part = code.source.Part(producer, home.parent, sheet=self.path, part='formal',
                                    engine=self.engine, profile=self.root)
            for split, tasks in (('train', ('value', 'clone', 'q')),
                                 ('dev', ('value', 'clone', 'q')),
                                 ('calibration', ('value',))):
                for task in tasks:
                    ds = part.run._dataset(split, task)
                    self.assertEqual((ds['split'], ds['task']), (split, task))
                self.assertEqual(sorted(p.name for p in (home/'reference'/split/'datasets').iterdir()), sorted(tasks))

    def test_helper_closure_errors_and_replaced_results_publish_nothing(self):
        self.freeze('o', 'p')
        part = ['--part', self.cell, '--split', 'train']
        self.call('original', 'collect', 'o', *part)
        # Record all 4 train games without closing the partition by collecting 3, then checking closure failures on game 4.
        self.call('parallel', 'collect', 'p', '--part', self.cell, '--split', 'train', '--upto', 3)
        self.call('parallel', 'collect', 'p', *part, '--workers', 2, code=1,
                  world=self.world(cpus=8, helper_min_bytes=0, closure_fails=True))
        self.assertIn('decreed closure failure', self.said)
        train_root = self.home('p')/'reference/train'
        for artifact in ('results.json.gz', 'counts.json.gz', 'datasets'):
            self.assertFalse((train_root/artifact).exists(), f'{artifact} published on closure crash')
        self.assertFalse(list((self.desk('p')/'helpers').glob('*')))
        # Now all 4 games are recorded, partition still unclosed; test every helper closure tamper mode.
        for mode, msg in (
                ('summary', 'closure helper summary mismatch'),
                ('omit', 'omitted assigned positions'),
                ('empty', 'missing shard fields|untriggered mismatch'),
                ('symlink', 'invalid or non-ordinary staged shard'),
                ('shard_row', 'unexpected staged shard path'),
                ('replace_file', 'artifact digest mismatch'),
                ('chunk_stats', 'closure helper metadata mismatch')):
            with self.subTest(mode):
                self.call('parallel', 'collect', 'p', *part, '--workers', 2, code=1,
                          world=self.world(cpus=8, helper_min_bytes=0, closure_tamper=mode))
                self.assertRegex(self.said, msg)
                for artifact in ('results.json.gz', 'counts.json.gz', 'datasets'):
                    self.assertFalse((train_root/artifact).exists(), f'{artifact} published on tamper={mode}')
                self.assertFalse(list((self.desk('p')/'helpers').glob('*')))
        # Genuine parallel closure then succeeds and matches original byte for byte.
        done = self.call('parallel', 'collect', 'p', *part, '--workers', 2,
                         world=self.world(cpus=8, helper_min_bytes=0))
        self.assertEqual((done['started'], done['splits']['train']['finished'],
                          done['parallel']['verification']['closure_workers']), (0, True, 2))
        self.equal('o', 'p')

    def test_helper_inspect_anomalies_and_forged_rows_are_rejected_or_ignored(self):
        self.sheets(self.root/'sheets', known=['pressure', 'range-pressure'])
        self.freeze('o')
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', 4)
        for mode, extra, msg in (
                ('fails', dict(inspect_fails=True), 'decreed inspect failure'),
                ('omit', dict(inspect_tamper='omit'), 'omitted assigned positions'),
                ('bad_artifact', dict(inspect_tamper='bad_artifact'), 'files changed during inspection')):
            with self.subTest(mode):
                name = f'ins_{mode}'
                shutil.copytree(self.root/'o', self.root/name)
                self.call('parallel', 'collect', name, '--part', self.cell, '--upto', 4, '--workers', 2, code=1,
                          world=self.world(cpus=8, helper_min_bytes=0, **extra))
                self.assertIn(msg, self.said)
                self.assertEqual(self.events(name, 'checked'), [])
                self.assertFalse(list((self.desk(name)/'helpers').glob('*')))
        # Even if an inspect helper injects forged rows & forks_proof_trusted, coordinator ignores them completely.
        shutil.copytree(self.root/'o', self.root/'ins_forged')
        done = self.call('parallel', 'collect', 'ins_forged', '--part', self.cell, '--upto', 4, '--workers', 2,
                         world=self.world(cpus=8, helper_min_bytes=0, inspect_tamper='forged_row'))
        self.assertEqual((done['started'], done['verdict']['unproved'],
                          done['verdict']['parents']['repeated'], done['verdict']['parents']['unresolved']),
                         (0, 4, [], 0))
        self.assertGreaterEqual(done['parallel']['verification']['inspect_workers'], 2)


@SIM
class ConcurrencyAndResourceTests(Case):
    def test_two_and_four_workers_match_original_byte_for_byte_and_report_metrics(self):
        self.sheets(self.root/'sheets', known=['pressure', 'range-pressure'])
        self.freeze('o', 'w2', 'w4', 'cold')
        part = ['--part', self.cell, '--split', 'train']
        self.call('original', 'collect', 'o', *part)
        self.call('original', 'replay', 'o', *part, '--branches')
        slow = {n: 1.5 for n in self.names[:8]}
        world = self.world(cpus=8, slow=slow, helper_min_bytes=0)
        c2 = self.call('parallel', 'collect', 'w2', *part, '--workers', 2, world=world)
        r2 = self.call('parallel', 'replay', 'w2', *part, '--branches', '--workers', 2, world=world)
        c4 = self.call('parallel', 'collect', 'w4', *part, '--workers', 4, world=world)
        r4 = self.call('parallel', 'replay', 'w4', *part, '--branches', '--workers', 4, world=world)
        self.equal('o', 'w2', 'w4')
        self.assertEqual((c2['parallel']['requested_workers'], c2['parallel']['observed_workers']), (2, 2))
        self.assertEqual((c4['parallel']['requested_workers'], c4['parallel']['observed_workers']), (4, 4))
        self.assertEqual((r2['parallel']['observed_workers'], r4['parallel']['observed_workers']), (2, 4))
        self.assertEqual((c4['parallel']['jobs_started'], c4['parallel']['jobs_completed']), (8, 8))
        self.assertEqual(c4['parallel']['verification']['closure_workers'], 4)
        self.assertGreater(c4['parallel']['peak']['disk_left'], 0)
        self.assertGreater(c4['parallel']['peak']['total_rss'], 0)
        self.assertGreater(c4['parallel']['simulation_seconds'], 0)
        self.assertGreater(c4['parallel']['worker_seconds'], 0)
        self.assertEqual(c4['parallel']['peak']['threads'], 1)
        self.assertFalse(list((self.desk('w4')/'helpers').glob('*')))
        # Parallel cold survey of 4 unchecked original games emits checked events in frozen order.
        self.call('original', 'collect', 'cold', '--part', self.cell, '--upto', 4)
        cold_world = self.world(cpus=8, helper_min_bytes=0)
        checked = self.call('parallel', 'collect', 'cold', '--part', self.cell, '--upto', 4, '--workers', 4,
                            world=cold_world)
        self.assertEqual(checked['started'], 0)
        self.assertGreaterEqual(checked['parallel']['verification']['inspect_workers'], 2)
        self.assertEqual([r['position'] for r in ledger.events(self.desk('cold'))[0] if r['event'] == 'checked'],
                         [1, 2, 3, 4])

    def test_four_workers_degrades_under_memory_pressure_and_stops_when_unsafe(self):
        self.freeze('o', 'deg', 'lowmem', 'lowdisk')
        args = ['--part', self.cell, '--upto', 4]
        self.call('original', 'collect', 'o', *args)
        gib = guard.GIB
        # 5.5 GiB free with worker_gib=2.0, reserve_gib=1.0 -> max 2 workers even when --workers 4 is requested.
        deg_world = self.world(cpus=8, memory_bytes=int(5.5*gib), slow={n: 1.2 for n in self.names[:4]})
        deg = self.call('parallel', 'collect', 'deg', *args, '--workers', 4,
                        '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1', world=deg_world)
        self.assertEqual((deg['parallel']['requested_workers'], deg['parallel']['degraded'], deg['parallel']['lost']),
                         (4, True, []))
        self.assertLessEqual(deg['parallel']['observed_workers'], 2)
        self.assertGreater(deg['parallel']['degraded_events'], 0)
        self.equal('o', 'deg')
        # 2.5 GiB free < 1.0 + 2.0 -> cannot safely run even 1 worker; stops cleanly with 0 starts.
        lm_world = self.world(cpus=8, memory_bytes=int(2.5*gib))
        lm = self.call('parallel', 'collect', 'lowmem', *args, '--workers', 4,
                       '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1', world=lm_world)
        self.assertEqual((lm['stopped'], lm['started'], lm['parallel']['observed_workers'], lm['parallel']['published']),
                         ('low-memory', 0, 0, []))
        self.assertFalse((self.home('lowmem')/'reference').exists())
        # 100 MiB disk < 5 GiB -> stops cleanly with 0 starts.
        ld_world = self.world(cpus=8, disk_bytes=100*1024*1024)
        ld = self.call('parallel', 'collect', 'lowdisk', *args, '--workers', 4,
                       '--disk-gib', '5.0', world=ld_world)
        self.assertEqual((ld['stopped'], ld['started'], ld['parallel']['observed_workers'], ld['parallel']['published']),
                         ('low-disk', 0, 0, []))
        self.assertFalse((self.home('lowdisk')/'reference').exists())


@SIM
class ScaleTests(unittest.TestCase):
    def test_832_formal_schedule_state_and_progress_stay_linear_and_fast(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        from training.loop import pool
        with TemporaryDirectory() as td:
            root = Path(td)
            profile = root/'profile'
            profile.mkdir()
            siege_profile(profile)
            plan = sheets.formal(SHEET, CELLS[0], sheets.FULL)
            jobs = sheets.jobs(plan)
            self.assertEqual(len(jobs), 832)
            with patch.object(engines, 'checkout', lambda *_: None):
                producer = code.source.Source(ROOT)
                study = producer.pilot.reference.build(plan, profile)
            base = root/'rl-loop'
            home = base/f'{plan["name"]}-{study.id[:16]}'
            archive.write(home/'protocol.json.gz', study.frozen)
            archive.write(home/'pilot/order.json.gz', dict(producer.pilot._order(study.frozen, jobs), code=pool.build_id()))
            train_jobs = study.reference_jobs('train')
            p_obj = study.pool()
            archive.write(home/'reference/train/schedule.json.gz', dict(
                jobs=train_jobs, pool=p_obj.identity, entries=p_obj.entries, engine=p_obj.engine,
                settings=dict(book=study.book, rules=study.rules, economy_s=600, period=15,
                              tasks=('value', 'clone', 'q'), probes=plan['settings']['probes'],
                              alternatives=plan['settings']['alternatives'], screen_probe=False)))
            part = code.source.Part.__new__(code.source.Part)
            part.source, part.base, part.name, part.home = producer, base, 'formal', home
            part.sheet, part.watch, part.run = None, None, None
            part.session = code.source.cache.SessionCache()
            part.frozen, part.order, part.jobs = study.frozen, archive.read(home/'pilot/order.json.gz'), jobs
            part.keys = [digest(j) for j in jobs]
            part._binding = dict(study=digest(part.frozen), code=part.order['code'])
            part._key_to_pos = {k: i for i, k in enumerate(part.keys, 1)}
            part._split_jobs = {sp: [j for j in jobs if j['split'] == sp] for sp in code.source.SPLITS}
            part._split_positions = {sp: [i for i, j in enumerate(jobs, 1) if j['split'] == sp] for sp in code.source.SPLITS}
            part._plans, part._pool, part._schedules, part._schedule_digests, part._folders = {}, None, {}, {}, {}
            part._verified_scheds = code.source.OrderedDict()
            part._read_cache = code.source.cache.ReadCache()
            part._claimed_order = None
            part._checked_sched_files = code.source.OrderedDict()
            t0 = time.perf_counter()
            rec = part.recorded()
            prog = part.progress()
            dt = time.perf_counter() - t0
            self.assertEqual(rec, {})
            self.assertEqual(sum(v['scheduled'] for v in prog['splits'].values()), 832)
            self.assertLess(dt, 10.0)


@SIM
class AtomicReadAndGateDedupTests(Route):
    checkout = EarlierProducerTests.checkout

    def test_atomic_read_cache_prevents_stale_sha_binding_on_small_and_large_files(self):
        """Reproduces the exact P2 ReadCache race (18 -> 19 mid-read -> restore 18) on small and large files."""
        self.record(2)
        game_dir = self.home('o')/self.folder(1)
        rc = code.source.cache.ReadCache()
        cache_mod = code.source.cache

        # --- Small file: isolated copy of real recorded summary.json.gz ---
        work = self.root/'atomic_small'
        work.mkdir()
        sum_path = work/'summary.json.gz'
        shutil.copyfile(game_dir/'summary.json.gz', sum_path)
        orig_bytes = sum_path.read_bytes()
        orig_doc = archive.read(sum_path)
        self.assertEqual(orig_doc['seconds'], 18)
        alt_path = work/'alt-summary.json.gz'
        archive.write(alt_path, dict(orig_doc, seconds=19))
        alt_bytes = alt_path.read_bytes()
        alt_path.unlink()

        # 1. Exact race: file replaced right after ledger.describe computes old SHA for 18.
        orig_describe = ledger.describe
        triggered = [False]

        def swap_after_describe(p):
            res = orig_describe(p)
            if not triggered[0] and Path(p) == sum_path:
                triggered[0] = True
                sum_path.write_bytes(alt_bytes)
            return res

        with patch.object(ledger, 'describe', side_effect=swap_after_describe):
            seen = rc.read(archive.read, sum_path)
        self.assertIn(seen['seconds'], (18, 19))
        # Restore exact original bytes (18): BOTH direct archive.read AND ReadCache MUST return 18!
        sum_path.write_bytes(orig_bytes)
        self.assertEqual(archive.read(sum_path)['seconds'], 18)
        self.assertEqual(rc.read(archive.read, sum_path)['seconds'], 18)

        # 2. Mid-parse replacement on standard archive.read (during _parse_sealed_bytes -> post-check detects & retries).
        rc2 = code.source.cache.ReadCache()
        orig_parse = cache_mod._parse_sealed_bytes
        parse_swapped = [False]

        def swap_during_parse(raw, unseal_fn, expected=None):
            res = orig_parse(raw, unseal_fn, expected)
            if not parse_swapped[0]:
                parse_swapped[0] = True
                sum_path.write_bytes(alt_bytes)
            return res

        with patch.object(cache_mod, '_parse_sealed_bytes', side_effect=swap_during_parse):
            retried = rc2.read(archive.read, sum_path)
        self.assertEqual(retried['seconds'], 19)
        sum_path.write_bytes(orig_bytes)
        self.assertEqual(archive.read(sum_path)['seconds'], 18)
        self.assertEqual(rc2.read(archive.read, sum_path)['seconds'], 18)

        # 3. Custom wrapped reader swapping 18 -> 19 mid-read: must NOT bind 19 to SHA(18), must retry & verify 19.
        rc3 = code.source.cache.ReadCache()
        reader_swapped = [False]

        def wrapped_reader(p, expected=None):
            if not reader_swapped[0]:
                reader_swapped[0] = True
                Path(p).write_bytes(alt_bytes)
            return archive.read(p, expected)

        got3 = rc3.read(wrapped_reader, sum_path)
        self.assertEqual(got3['seconds'], 19)
        sum_path.write_bytes(orig_bytes)
        self.assertEqual(rc3.read(wrapped_reader, sum_path)['seconds'], 18)

        # 4. Continuous concurrent replacement beyond retries must fail closed.
        rc4 = code.source.cache.ReadCache()
        flip = [0]

        def always_swap(p, expected=None):
            flip[0] += 1
            Path(p).write_bytes(alt_bytes if flip[0] % 2 else orig_bytes)
            return archive.read(p, expected)

        with self.assertRaisesRegex(ValueError, 'changed concurrently'):
            rc4.read(always_swap, sum_path)
        sum_path.write_bytes(orig_bytes)

        # 5. Stale caller-supplied desc/stamp hints are never trusted; normal updates, recompression & same-size mtime work.
        stale_desc = ledger.describe(sum_path)
        stale_stamp = cache_mod.stat_stamp(sum_path)
        sum_path.write_bytes(alt_bytes)
        self.assertEqual(rc.read(archive.read, sum_path, desc=stale_desc, stamp=stale_stamp)['seconds'], 19)
        # Recompress with different gzip level and restored mtime.
        st_alt = sum_path.stat()
        sum_path.write_bytes(gzip.compress(gzip.decompress(alt_bytes), compresslevel=1))
        os.utime(sum_path, ns=(st_alt.st_atime_ns, st_alt.st_mtime_ns))
        self.assertEqual(rc.read(archive.read, sum_path)['seconds'], 19)
        # Same-size preserved-mtime valid replacement (recompressed to identical size or exact byte-length sealed value).
        # Also verify 1-byte same-size preserved-mtime tamper is rejected immediately!
        sum_path.write_bytes(orig_bytes)
        self.assertEqual(rc.read(archive.read, sum_path)['seconds'], 18)
        st0 = sum_path.stat()
        corrupt = bytearray(orig_bytes)
        corrupt[-1] ^= 0xFF
        sum_path.write_bytes(bytes(corrupt))
        os.utime(sum_path, ns=(st0.st_atime_ns, st0.st_mtime_ns))
        with self.assertRaises((OSError, EOFError, ValueError, zlib.error)):
            rc.read(archive.read, sum_path)
        # Restore & verify expected digest mismatch on hit AND miss, plus put() poisoning refusal.
        sum_path.write_bytes(orig_bytes)
        good_sha = digest(orig_doc)
        self.assertEqual(rc.read(archive.read, sum_path)['seconds'], 18)
        self.assertEqual(rc.read(archive.read, sum_path, expected=good_sha)['seconds'], 18)
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            rc.read(archive.read, sum_path, expected='0'*64)
        with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
            rc.put(sum_path, dict(orig_doc, seconds=99))
        self.assertEqual(rc.read(archive.read, sum_path)['seconds'], 18)

        # --- Large files: evidence.json.gz AND recording.json.gz ---
        for fname in ('evidence.json.gz', 'recording.json.gz'):
            with self.subTest(large=fname):
                lrc = code.source.cache.ReadCache()
                lpath = work/fname
                shutil.copyfile(game_dir/fname, lpath)
                l_orig_bytes = lpath.read_bytes()
                l_orig_doc = archive.read(lpath)
                l_orig_sha = digest(l_orig_doc)
                l_alt_tmp = work/('alt-' + fname)
                l_alt_doc = dict(l_orig_doc, _marker='v2')
                archive.write(l_alt_tmp, l_alt_doc)
                l_alt_bytes = l_alt_tmp.read_bytes()
                l_alt_tmp.unlink()

                # Mid-parse swap on large file -> retries and binds strictly to new SHA.
                l_swapped = [False]

                def swap_large(raw, unseal_fn, expected=None):
                    res = orig_parse(raw, unseal_fn, expected)
                    if not l_swapped[0]:
                        l_swapped[0] = True
                        lpath.write_bytes(l_alt_bytes)
                    return res

                with patch.object(cache_mod, '_parse_sealed_bytes', side_effect=swap_large):
                    got_l = lrc.read(archive.read, lpath)
                self.assertEqual(got_l.get('_marker'), 'v2')
                lpath.write_bytes(l_orig_bytes)
                self.assertNotIn('_marker', lrc.read(archive.read, lpath))
                # Cache hit validates expected digest and refuses mismatch.
                self.assertNotIn('_marker', lrc.read(archive.read, lpath, expected=l_orig_sha))
                with self.assertRaisesRegex(ValueError, 'artifact digest mismatch'):
                    lrc.read(archive.read, lpath, expected='0'*64)
                # Gzip recompression with preserved mtime -> re-verifies cleanly.
                st_l = lpath.stat()
                lpath.write_bytes(gzip.compress(gzip.decompress(l_orig_bytes), compresslevel=1))
                os.utime(lpath, ns=(st_l.st_atime_ns, st_l.st_mtime_ns))
                self.assertEqual(digest(lrc.read(archive.read, lpath, expected=l_orig_sha)), l_orig_sha)
                # Same-size preserved-mtime 1-byte tamper -> rejected immediately.
                lpath.write_bytes(l_orig_bytes)
                self.assertEqual(digest(lrc.read(archive.read, lpath)), l_orig_sha)
                st_l0 = lpath.stat()
                l_bad = bytearray(l_orig_bytes)
                l_bad[-1] ^= 0xFF
                lpath.write_bytes(bytes(l_bad))
                os.utime(lpath, ns=(st_l0.st_atime_ns, st_l0.st_mtime_ns))
                with self.assertRaises((OSError, EOFError, ValueError, zlib.error)):
                    lrc.read(archive.read, lpath)

    def test_watch_rechecks_immediately_on_same_process_proof_and_input_changes(self):
        """Both native loop_open_study.Watch and open_parallel-patched Watch (current & 52e5426e) re-verify on proof edits."""
        # 1. Current producer: test BOTH unpatched native Watch AND open_parallel-patched Watch.
        self.freeze('cur')
        args = ['--part', self.cell, '--upto', 2]
        self.call('parallel', 'collect', 'cur', *args)
        self.call('parallel', 'replay', 'cur', *args)
        self.call('parallel', 'replay', 'cur', *args, '--branches')
        home = self.home('cur')
        pf = sorted((home/'pilot/replayed-forks').iterdir())[0]
        parent_pf = home/'pilot/replayed'/pf.name
        kept_proof = pf.read_bytes()
        parent_bytes = parent_pf.read_bytes()

        probe_cur = r'''
import gzip, json, os, sys
from pathlib import Path
from unittest.mock import patch
from importlib.util import module_from_spec, spec_from_file_location

root, sheet_path, home_str, cell, pf_str, parent_pf_str = sys.argv[1:7]
root, home, pf, parent_pf = Path(root), Path(home_str), Path(pf_str), Path(parent_pf_str)
kept_proof, parent_bytes = pf.read_bytes(), parent_pf.read_bytes()

from training.loop import archive
from training.open_data import sheet as sheets

def check_watch(w, label):
    v0 = w.verdict()
    assert v0['unproved'] == 0 and not v0['rejected_proofs'], (label, 'initial', v0)
    # 1. Legitimate removal of fork proof in same process -> MUST report unproved == 1!
    pf.unlink()
    v_removed = w.verdict()
    assert v_removed['unproved'] == 1, (label, 'removed', v_removed)
    # 2. Legitimate re-addition -> immediately unproved == 0!
    pf.write_bytes(kept_proof)
    v_restored = w.verdict()
    assert v_restored['unproved'] == 0, (label, 'restored', v_restored)
    # 3. Legitimate gzip recompression with restored mtime -> stays valid!
    st = pf.stat()
    pf.write_bytes(gzip.compress(gzip.decompress(kept_proof), compresslevel=1))
    os.utime(pf, ns=(st.st_atime_ns, st.st_mtime_ns))
    v_recomp = w.verdict()
    assert v_recomp['unproved'] == 0 and not v_recomp['rejected_proofs'], (label, 'recomp', v_recomp)
    # 4. Parent proof substituted as fork proof with restored mtime -> MUST be rejected!
    st2 = pf.stat()
    pf.write_bytes(parent_bytes)
    os.utime(pf, ns=(st2.st_atime_ns, st2.st_mtime_ns))
    v_wrong = w.verdict()
    assert v_wrong['unproved'] == 1 and len(v_wrong['rejected_proofs']) == 1, (label, 'wrong', v_wrong)
    # 5. Tampered fork proof (frames+1) with restored mtime -> MUST be rejected!
    rec = json.loads(gzip.decompress(kept_proof))['body']
    pf.unlink()
    archive.write(pf, dict(rec, frames=rec['frames']+1))
    os.utime(pf, ns=(st2.st_atime_ns, st2.st_mtime_ns))
    v_tampered = w.verdict()
    assert v_tampered['unproved'] == 1 and len(v_tampered['rejected_proofs']) == 1, (label, 'tampered', v_tampered)
    # Restore valid proof.
    pf.write_bytes(kept_proof)
    assert w.verdict()['unproved'] == 0, (label, 'final')

sheet = sheets.load(sheet_path)
# Native unpatched tools/loop_open_study.py Watch
spec = spec_from_file_location('native_los', root/'tools/loop_open_study.py')
native = module_from_spec(spec)
spec.loader.exec_module(native)
check_watch(native.Watch(sheet, cell, home), 'native-current')

# open_parallel-patched Watch
spec2 = spec_from_file_location('loop_open_parallel', root/'tools/loop_open_parallel.py')
cli2 = module_from_spec(spec2)
spec2.loader.exec_module(cli2)
pkg = cli2.package()
with patch.object(sheets, 'FOLDER', Path(sheet_path).parent):
    prod = pkg.source.Source(root)
    part = pkg.source.Part(prod, home.parent, sheet=sheet_path, part=cell)
    check_watch(part.watch, 'open-parallel-current')
print('OK_CUR')
'''
        r1 = subprocess.run(
            [sys.executable, '-B', '-c', probe_cur, str(ROOT), str(self.path), str(home), self.cell, str(pf), str(parent_pf)],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r1.returncode, 0, r1.stderr[-2000:])
        self.assertIn('OK_CUR', r1.stdout)

        # 2. Old frozen producer 52e5426e: open_parallel-patched Watch MUST also immediately detect proof removal & restore.
        old, git, env = self.checkout()
        self.freeze('old_w')
        self.call('parallel', 'collect', 'old_w', *args)
        self.call('parallel', 'replay', 'old_w', *args)
        self.call('parallel', 'replay', 'old_w', *args, '--branches')
        old_home = self.home('old_w')
        old_pf = sorted((old_home/'pilot/replayed-forks').iterdir())[0]
        old_parent = old_home/'pilot/replayed'/old_pf.name

        probe_old = r'''
import gzip, os, sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

root, old_root, sheet_path, home_str, cell, pf_str, parent_str = sys.argv[1:8]
root, old_root, home, pf, parent_pf = Path(root), Path(old_root), Path(home_str), Path(pf_str), Path(parent_str)
kept_proof, parent_bytes = pf.read_bytes(), parent_pf.read_bytes()

spec = spec_from_file_location('loop_open_parallel', root/'tools/loop_open_parallel.py')
cli = module_from_spec(spec)
spec.loader.exec_module(cli)
pkg = cli.package()

prod = pkg.source.Source(old_root)
prod.sheets.FOLDER = Path(sheet_path).parent
part = pkg.source.Part(prod, home.parent, sheet=sheet_path, part=cell)
w = part.watch
assert w.verdict()['unproved'] == 0
# Remove proof in same process -> same Watch instance MUST report unproved == 1!
pf.unlink()
assert w.verdict()['unproved'] == 1
# Re-add proof -> immediately unproved == 0!
pf.write_bytes(kept_proof)
assert w.verdict()['unproved'] == 0
# Substitute parent proof into replayed-forks/ -> Part.trusted / Part.proved MUST reject!
pos = part.keys.index(pf.name.removesuffix('.json.gz')) + 1
st = pf.stat()
pf.write_bytes(parent_bytes)
os.utime(pf, ns=(st.st_atime_ns, st.st_mtime_ns))
try:
    part.trusted(pos)
    raise AssertionError('parent proof as fork proof should fail')
except ValueError as e:
    assert 'is no proof of this game' in str(e), str(e)
pf.write_bytes(kept_proof)
part.trusted(pos)
assert w.verdict()['unproved'] == 0
print('OK_OLD')
'''
        r2 = subprocess.run(
            [sys.executable, '-B', '-c', probe_old, str(ROOT), str(old), str(self.path), str(old_home),
             self.cell, str(old_pf), str(old_parent)],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r2.returncode, 0, r2.stderr[-2000:])
        self.assertIn('OK_OLD', r2.stdout)
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_formal_worker_and_gate_dedup_with_52e5426e_and_current_producers(self):
        """Same-input controlled count & timing check: eliminates duplicate gate diagnosis while preserving strict checks."""
        old, git, env = self.checkout()
        Case.sheets(self, self.root/'sheets', 1)
        # Collect & fork-replay the 1 diagnostic cell using FROZEN old producer 52e5426e!
        self.freeze('d52e')
        self.call('original', 'collect', 'd52e', '--part', self.cell)
        self.call('original', 'replay', 'd52e', '--part', self.cell, '--branches')
        shutil.copytree(self.root/'d52e', self.root/'f_cur')
        shutil.copytree(self.root/'d52e', self.root/'f_52e')
        # Freeze formal study on f_52e with 52e5426e producer; freeze formal study on f_cur with CURRENT producer.
        self.call('original', 'freeze', 'f_52e', '--part', 'formal')
        self.producer = None
        formal_info = self.call('original', 'freeze', 'f_cur', '--part', 'formal')
        formal_home = Path(formal_info['home'])

        # 1. Controlled instrumentation on f_cur (current formal + 52e5426e cell) AND f_52e (52e5426e formal):
        probe = r'''
import gzip, json, os, sys, time
from collections import Counter
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

root, prod_root, sim, sheet_path, data_root, profile, mode = sys.argv[1:8]
gz = Counter()
orig_init = gzip.GzipFile.__init__
def spy_init(self, filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
    if (mode or 'rb').startswith('r'):
        gz['decompress'] += 1
    return orig_init(self, filename=filename, mode=mode, compresslevel=compresslevel, fileobj=fileobj, mtime=mtime)
gzip.GzipFile.__init__ = spy_init

spec = spec_from_file_location('loop_open_parallel', Path(root)/'tools/loop_open_parallel.py')
cli = module_from_spec(spec)
spec.loader.exec_module(cli)
pkg = cli.package()

counts = Counter()
prod = pkg.source.Source(Path(prod_root))
prod.sheets.FOLDER = Path(sheet_path).parent
import training.loop.engines as eng
eng.checkout = lambda *_: None

def spy_mod(prefix, mod):
    for fn in ('diagnosis', '_diagnose', 'decided', '_step', 'diagnosed', 'verdicts', 'registered', '_check_registered'):
        if hasattr(mod, fn):
            orig = getattr(mod, fn)
            def wrap(o=orig, k=f'{prefix}.{fn}'):
                def inner(*a, **kw):
                    counts[k] += 1
                    return o(*a, **kw)
                return inner
            setattr(mod, fn, wrap())
    if hasattr(mod, 'Watch'):
        o_rows = mod.Watch.rows
        def w_rows(self, o=o_rows):
            counts[f'{prefix}.Watch.rows'] += 1
            return o(self)
        mod.Watch.rows = w_rows

spy_mod('src', prod.tool)
if prod.gate is not None:
    gt = prod.gate._tool()
    spy_mod('gate', gt)
    o_per = prod.gate.permit
    def w_per(*a, **kw):
        counts['gate.permit'] += 1
        return o_per(*a, **kw)
    prod.gate.permit = w_per

base = prod.base(Path(data_root))
if mode == 'worker_cur':
    t0 = time.perf_counter()
    part = pkg.source.Part(prod, base, sheet=sheet_path, part='formal', engine=sim, profile=profile, for_worker=True)
    gz_init = gz['decompress']
    gz.clear()
    part.claim()
    dt = time.perf_counter() - t0
    gate_watch_patched = prod.gate._tool().Watch in prod._watch_patched
    print(json.dumps(dict(counts=dict(counts), gz_init=gz_init, gz_claim=gz['decompress'],
                          seconds=round(dt, 4), gate_watch_patched=gate_watch_patched)))
elif mode == 'cold_gate':
    sheet = prod.sheets.load(sheet_path)
    step = prod.tool.decided(sheet, base)
    plan, home = prod.tool._formal(sheet, base, step)
    run = prod.pilot.reference.prepare(home, 'train', plan=plan, engine=sim, profile=profile)
    # Clear gate cache and measure a cold gate.permit + warm gate.permit + tamper refusals!
    prod.gate._KEPT.clear()
    counts.clear()
    gz.clear()
    t0 = time.perf_counter()
    run._permit('reference')
    dt_cold = time.perf_counter() - t0
    cold_counts, cold_gz = dict(counts), gz['decompress']
    counts.clear()
    gz.clear()
    t1 = time.perf_counter()
    run._permit('reference')
    dt_warm = time.perf_counter() - t1
    warm_gz = gz['decompress']
    # Verify mutating decided() return value never poisons gate._KEPT.
    step_copy = prod.gate._tool().decided(sheet, base)
    step_copy['status'] = 'stopped'
    run._permit('reference')
    # Verify proof removal in diagnostic cell immediately blocks gate.permit!
    cell_dir = next(base.glob(sheet['matrix']['cells'][0]['name']+'-*'))
    pf = sorted((cell_dir/'pilot/replayed-forks').iterdir())[0]
    kept_pf = pf.read_bytes()
    pf.unlink()
    blocked_unlink = False
    try:
        run._permit('reference')
    except ValueError as e:
        blocked_unlink = 'selects another formal study, or none' in str(e)
    pf.write_bytes(kept_pf)
    run._permit('reference')
    # Verify same-size + preserved-mtime 1-byte tamper in diagnostic cell evidence immediately blocks!
    ev = next(cell_dir.glob('reference/train/games/*/evidence.json.gz'))
    kept_ev, st_ev = ev.read_bytes(), ev.stat()
    bad_ev = bytearray(kept_ev)
    bad_ev[-1] ^= 0xFF
    ev.write_bytes(bytes(bad_ev))
    os.utime(ev, ns=(st_ev.st_atime_ns, st_ev.st_mtime_ns))
    blocked_ev = False
    try:
        run._permit('reference')
    except Exception:
        blocked_ev = True
    ev.write_bytes(kept_ev)
    run._permit('reference')
    print(json.dumps(dict(cold_counts=cold_counts, cold_gz=cold_gz, warm_gz=warm_gz,
                          dt_cold=round(dt_cold, 4), dt_warm=round(dt_warm, 4),
                          blocked_unlink=blocked_unlink, blocked_ev=blocked_ev)))
elif mode == 'worker_52e':
    t0 = time.perf_counter()
    part = pkg.source.Part(prod, base, sheet=sheet_path, part='formal', engine=sim, profile=profile, for_worker=True)
    part.claim()
    dt = time.perf_counter() - t0
    print(json.dumps(dict(counts=dict(counts), gz=gz['decompress'], seconds=round(dt, 4))))
'''
        p_cur = subprocess.run(
            [sys.executable, '-B', '-c', probe, str(ROOT), str(ROOT), self.engine, str(self.path),
             str(self.root/'f_cur'), str(self.root), 'worker_cur'],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p_cur.returncode, 0, p_cur.stderr[-2000:])
        res_cur = json.loads(p_cur.stdout.splitlines()[-1])
        self.assertFalse(res_cur['gate_watch_patched'])
        self.assertEqual(res_cur['counts'].get('src._diagnose'), 1)
        self.assertEqual(res_cur['counts'].get('gate._diagnose', 0), 0)
        self.assertEqual(res_cur['counts'].get('src.diagnosed', 0), 0)
        self.assertEqual(res_cur['counts'].get('gate.diagnosed', 0), 0)
        self.assertEqual(res_cur['counts'].get('gate.Watch.rows', 0), 0)
        self.assertEqual(res_cur['counts'].get('src._check_registered'), 1)
        self.assertEqual(res_cur['counts'].get('gate._check_registered', 0), 0)
        self.assertEqual(res_cur['counts'].get('gate.permit'), 1)
        self.assertLessEqual(res_cur['gz_claim'], 2)

        p_gate = subprocess.run(
            [sys.executable, '-B', '-c', probe, str(ROOT), str(ROOT), self.engine, str(self.path),
             str(self.root/'f_cur'), str(self.root), 'cold_gate'],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p_gate.returncode, 0, p_gate.stderr[-2000:])
        res_gate = json.loads(p_gate.stdout.splitlines()[-1])
        self.assertEqual(res_gate['cold_counts'].get('gate._diagnose'), 1)
        self.assertEqual(res_gate['cold_counts'].get('gate.diagnosed', 0), 0)
        self.assertEqual(res_gate['cold_counts'].get('gate.Watch.rows'), 1)
        self.assertEqual(res_gate['warm_gz'], 0)
        self.assertTrue(res_gate['blocked_unlink'])
        self.assertTrue(res_gate['blocked_ev'])

        p_52e = subprocess.run(
            [sys.executable, '-B', '-c', probe, str(ROOT), str(old), self.engine, str(self.path),
             str(self.root/'f_52e'), str(self.root), 'worker_52e'],
            env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(p_52e.returncode, 0, p_52e.stderr[-2000:])
        res_52e = json.loads(p_52e.stdout.splitlines()[-1])
        self.assertEqual(res_52e['counts'].get('src._step'), 1)
        self.assertEqual(res_52e['counts'].get('src.verdicts'), 1)

        # 2. End-to-end formal collection parity with 52e5426e diagnostic cell (checked by 52e5426e first).
        shutil.copytree(self.root/'f_cur', self.root/'f_orig')
        self.producer = str(old)
        # Survey & record checked events for the 52e5426e cell (stops at allow() since cell is already decided).
        self.call('parallel', 'collect', 'f_cur', '--part', self.cell, code=1)
        self.producer = None
        self.call('original', 'collect', 'f_orig', '--part', 'formal', '--upto', 2)
        done = self.call('parallel', 'collect', 'f_cur', '--part', 'formal', '--upto', 2)
        self.assertEqual(done['parallel']['published'], [1, 2])
        twin = self.root/'f_orig/training/rl-loop'/formal_home.name
        self.assertTrue(code.report.compare(archive, formal_home, twin)['identical'])
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_part_claim_atomic_order_binding_races_on_both_producers(self):
        """Reproducible concurrency/TOCTOU regressions for Part.claim on old (no-gate 52e5426e) and current (with-gate) paths."""
        old, git, env = self.checkout()
        Case.sheets(self, self.root/'sheets', 1)
        # Prepare a synthetic small diagnostic cell on frozen 52e5426e (public unit sheet only, no formal/private records).
        self.freeze('c_52e')
        # Prepare a synthetic small diagnostic cell + preregistered formal study on current producer.
        self.producer = None
        self.freeze('c_cur')
        self.call('original', 'collect', 'c_cur', '--part', self.cell)
        self.call('original', 'replay', 'c_cur', '--part', self.cell, '--branches')
        self.call('original', 'freeze', 'c_cur', '--part', 'formal')

        probe = r'''
import gzip, io, json, os, random, sys, threading, time
from collections import Counter
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

root, prod_root, sim, sheet_path, data_root, profile, part_name = sys.argv[1:8]
spec = spec_from_file_location('loop_open_parallel', Path(root)/'tools/loop_open_parallel.py')
cli = module_from_spec(spec)
spec.loader.exec_module(cli)
pkg = cli.package()

gz_reads = Counter()
orig_gz_init = gzip.GzipFile.__init__
def spy_gz_init(self, filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
    if (mode or 'rb').startswith('r'):
        gz_reads['decompress'] += 1
    return orig_gz_init(self, filename=filename, mode=mode, compresslevel=compresslevel, fileobj=fileobj, mtime=mtime)
gzip.GzipFile.__init__ = spy_gz_init

prod = pkg.source.Source(Path(prod_root))
prod.sheets.FOLDER = Path(sheet_path).parent
import training.loop.engines as eng
eng.checkout = lambda *_: None

base = prod.base(Path(data_root))
part = pkg.source.Part(prod, base, sheet=sheet_path, part=part_name, engine=sim, profile=profile, for_worker=True)
order_path = part.home/'pilot/order.json.gz'
work_dir = Path(data_root)/f'_claim_synth_{part_name}'
work_dir.mkdir(parents=True, exist_ok=True)

orig_bytes = order_path.read_bytes()
orig_stat = order_path.stat()
orig_order = prod.archive.read(order_path)
assert len(orig_order['jobs']) >= 2

def atomic_replace(target, data, *, mtime_ns=None):
    tmp = target.with_name(f'.swap-{os.getpid()}-{time.monotonic_ns()}.tmp')
    tmp.write_bytes(data)
    if mtime_ns is not None:
        os.utime(tmp, ns=(mtime_ns, mtime_ns))
    os.replace(tmp, target)

def seal_bytes(doc, name):
    p = work_dir/name
    if p.exists():
        p.unlink()
    prod.archive.write(p, doc)
    data = p.read_bytes()
    p.unlink()
    return data

swapped_jobs = [orig_order['jobs'][1], orig_order['jobs'][0], *orig_order['jobs'][2:]]
swapped_bytes = seal_bytes(dict(orig_order, jobs=swapped_jobs), 'swapped.json.gz')
# Verify swapped_bytes is validly sealed and fails only on job-order mismatch.
check_p = work_dir/'_check_swap.json.gz'
check_p.write_bytes(swapped_bytes)
unsealed_swapped = prod.archive.read(check_p)
check_p.unlink()
assert unsealed_swapped['jobs'] == swapped_jobs and set(unsealed_swapped['jobs']) == set(orig_order['jobs'])
assert unsealed_swapped['study'] == orig_order['study'] and unsealed_swapped['code'] == orig_order['code']

# Construct a validly-sealed swapped-order archive with EXACT SAME compressed byte length as orig_bytes.
same_len_bytes = None
jobs_list = list(orig_order['jobs'])
for i in range(len(jobs_list)):
    for j in range(i + 1, len(jobs_list)):
        cand = list(jobs_list)
        cand[i], cand[j] = cand[j], cand[i]
        if cand == jobs_list:
            continue
        b = seal_bytes(dict(orig_order, jobs=cand), 'cand.json.gz')
        if len(b) == len(orig_bytes):
            same_len_bytes = b
            break
    if same_len_bytes is not None:
        break
if same_len_bytes is None:
    rng = random.Random(147)
    for _ in range(256):
        cand = list(jobs_list)
        rng.shuffle(cand)
        if cand == jobs_list:
            continue
        b = seal_bytes(dict(orig_order, jobs=cand), 'cand.json.gz')
        if len(b) == len(orig_bytes):
            same_len_bytes = b
            break
if same_len_bytes is None:
    # Deterministic valid gzip stream padded via RFC 1952 FEXTRA to exact same length if needed.
    raw_rec = gzip.decompress(swapped_bytes)
    for lvl in range(1, 10):
        buf = io.BytesIO()
        with gzip.GzipFile(filename='', fileobj=buf, mode='wb', mtime=0, compresslevel=lvl) as gz:
            gz.write(raw_rec)
        b = buf.getvalue()
        if len(b) == len(orig_bytes):
            same_len_bytes = b
            break
        if len(b) + 4 <= len(orig_bytes):
            pad = len(orig_bytes) - len(b) - 2
            hdr = bytearray(b[:10])
            hdr[3] |= 0x04
            extra = len(b'\x00' * pad).to_bytes(2, 'little') + (b'\x00' * pad)
            same_len_bytes = bytes(hdr) + extra + b[10:]
            break
assert same_len_bytes is not None and len(same_len_bytes) == len(orig_bytes)
check_p.write_bytes(same_len_bytes)
same_len_doc = prod.archive.read(check_p)
check_p.unlink()
assert same_len_doc['jobs'] != orig_order['jobs'] and set(same_len_doc['jobs']) == set(orig_order['jobs'])

recomp_bytes = gzip.compress(gzip.decompress(orig_bytes), compresslevel=1)
assert recomp_bytes != orig_bytes

def expect_order_error(fn, label):
    try:
        fn()
    except ValueError as e:
        allowed = ('frozen for other code or games', 'frozen for other games') if part_name == 'formal' else ('frozen for other code or games',)
        assert any(msg in str(e) for msg in allowed), (label, str(e))
        return
    raise AssertionError(f'{label}: expected order rejection')

orig_claim = prod.pilot._claim
orig_permit = part.run._permit
orig_archive_read = prod.pilot.archive.read
claim_calls = [0]
permit_calls = [0]

def counting_permit(stage, *a, **kw):
    permit_calls[0] += 1
    return orig_permit(stage, *a, **kw)

part.run._permit = counting_permit

# 1. Exact PR #146 TOCTOU: atomic replacement right after pilot._claim validates orig_bytes, before caching.
swapped_once = [False]
def swap_after_claim(run):
    jobs = orig_claim(run)
    if not swapped_once[0]:
        swapped_once[0] = True
        atomic_replace(order_path, swapped_bytes)
    return jobs

prod.pilot._claim = swap_after_claim
try:
    expect_order_error(part.claim, 'pre-cache-atomic-replace-1')
    assert part._claimed_order is None, 'must never cache unverified fingerprint'
finally:
    prod.pilot._claim = orig_claim
# Subsequent call with swapped_bytes still on disk MUST NOT skip full verification!
expect_order_error(part.claim, 'pre-cache-atomic-replace-2')
assert part._claimed_order is None

# 2. Real cross-thread concurrent atomic os.replace synchronized via threading.Event right after pilot._claim validates.
atomic_replace(order_path, orig_bytes, mtime_ns=orig_stat.st_mtime_ns)
part._claimed_order = None
ready = threading.Event()
done = threading.Event()
thread_err = []

def writer_thread():
    try:
        ready.wait(timeout=10)
        atomic_replace(order_path, swapped_bytes)
    except BaseException as e:
        thread_err.append(e)
    finally:
        done.set()

t = threading.Thread(target=writer_thread)
t.start()
triggered_t = [False]
def swap_via_thread(run):
    jobs = orig_claim(run)
    if not triggered_t[0]:
        triggered_t[0] = True
        ready.set()
        assert done.wait(timeout=10)
    return jobs

prod.pilot._claim = swap_via_thread
try:
    expect_order_error(part.claim, 'cross-thread-atomic-replace-1')
    assert part._claimed_order is None
finally:
    prod.pilot._claim = orig_claim
    t.join(timeout=10)
assert not thread_err, thread_err
expect_order_error(part.claim, 'cross-thread-atomic-replace-2')
assert part._claimed_order is None

# 3. Same-length + preserved-mtime_ns replacement (both pre-cache race AND post-cache replacement).
atomic_replace(order_path, orig_bytes, mtime_ns=orig_stat.st_mtime_ns)
part._claimed_order = None
sl_once = [False]
def swap_same_len_after_claim(run):
    jobs = orig_claim(run)
    if not sl_once[0]:
        sl_once[0] = True
        atomic_replace(order_path, same_len_bytes, mtime_ns=orig_stat.st_mtime_ns)
    return jobs

prod.pilot._claim = swap_same_len_after_claim
try:
    expect_order_error(part.claim, 'same-len-pre-cache-1')
    assert part._claimed_order is None
finally:
    prod.pilot._claim = orig_claim
st_sl = order_path.stat()
assert (st_sl.st_size, st_sl.st_mtime_ns) == (orig_stat.st_size, orig_stat.st_mtime_ns)
expect_order_error(part.claim, 'same-len-pre-cache-2')
assert part._claimed_order is None

# Restore valid orig_bytes -> claim succeeds and caches verified fingerprint -> then replace with same-length + preserved mtime.
atomic_replace(order_path, orig_bytes, mtime_ns=orig_stat.st_mtime_ns)
part.claim()
assert part._claimed_order is not None
atomic_replace(order_path, same_len_bytes, mtime_ns=orig_stat.st_mtime_ns)
st_sl2 = order_path.stat()
assert (st_sl2.st_size, st_sl2.st_mtime_ns) == (orig_stat.st_size, orig_stat.st_mtime_ns)
expect_order_error(part.claim, 'same-len-post-cache')
assert part._claimed_order is None

# 4. ABA swap during custom wrapped archive.read (disk=swapped -> temporarily orig during read -> back to swapped).
atomic_replace(order_path, swapped_bytes)
part._claimed_order = None
aba_once = [False]
def aba_reader(path, expected=None):
    p = Path(path)
    if not aba_once[0] and p.name == 'order.json.gz' and p.parent.resolve() == order_path.parent.resolve():
        aba_once[0] = True
        atomic_replace(order_path, orig_bytes)
        body = orig_archive_read(path, expected)
        atomic_replace(order_path, swapped_bytes)
        return body
    return orig_archive_read(path, expected)

prod.pilot.archive.read = aba_reader
try:
    expect_order_error(part.claim, 'aba-custom-reader-1')
    assert part._claimed_order is None
finally:
    prod.pilot.archive.read = orig_archive_read
expect_order_error(part.claim, 'aba-custom-reader-2')
assert part._claimed_order is None

# 5. Continuous concurrent replacement beyond MAX_CLAIM_RETRIES fails closed.
atomic_replace(order_path, orig_bytes)
part._claimed_order = None
flip = [0]
def always_flip_valid(run):
    jobs = orig_claim(run)
    flip[0] += 1
    atomic_replace(order_path, recomp_bytes if flip[0] % 2 else orig_bytes)
    return jobs

prod.pilot._claim = always_flip_valid
try:
    try:
        part.claim()
        raise AssertionError('continuous concurrent change must fail closed')
    except ValueError as e:
        assert 'changed concurrently during claim' in str(e), str(e)
    assert part._claimed_order is None
finally:
    prod.pilot._claim = orig_claim

# 6. Pre-cache replacement with a DIFFERENT valid gzip recompression re-verifies cleanly and binds to new SHA.
atomic_replace(order_path, orig_bytes)
part._claimed_order = None
recomp_once = [False]
def swap_to_recomp(run):
    jobs = orig_claim(run)
    if not recomp_once[0]:
        recomp_once[0] = True
        atomic_replace(order_path, recomp_bytes)
    return jobs

prod.pilot._claim = swap_to_recomp
try:
    part.claim()
    assert part._claimed_order is not None
finally:
    prod.pilot._claim = orig_claim
# Warm hit on recomp_bytes should do 0 pilot._claim and 0 gzip decompressions.
def counting_claim(run):
    claim_calls[0] += 1
    return orig_claim(run)
prod.pilot._claim = counting_claim
claim_calls[0] = 0
gz_reads.clear()
part.claim()
assert claim_calls[0] == 0 and gz_reads['decompress'] == 0

# 7. Restore original content, verify cold re-verification + 4 consecutive warm claims + warm-path checks.
atomic_replace(order_path, orig_bytes, mtime_ns=orig_stat.st_mtime_ns)
claim_calls[0] = 0
permit_calls[0] = 0
gz_reads.clear()
part.claim()
cold_claim_calls = claim_calls[0]
cold_permit_calls = permit_calls[0]
cold_gz = gz_reads['decompress']
assert cold_claim_calls == 1 and cold_permit_calls == 1, (cold_claim_calls, cold_permit_calls, cold_gz)
if part_name == 'formal':
    assert cold_gz >= 1, cold_gz
else:
    assert cold_gz == 1, cold_gz

claim_calls[0] = 0
permit_calls[0] = 0
gz_reads.clear()
for _ in range(4):
    part.claim()
warm_claim_calls = claim_calls[0]
warm_permit_calls = permit_calls[0]
warm_gz = gz_reads['decompress']
assert warm_claim_calls == 0 and warm_permit_calls == 4 and warm_gz == 0, (warm_claim_calls, warm_permit_calls, warm_gz)

# 8. Swap during warm fast-path (inside _permit) is detected immediately on post-permit check and rejected.
warm_swap_once = [False]
def swap_during_permit(stage, *a, **kw):
    res = counting_permit(stage, *a, **kw)
    if not warm_swap_once[0]:
        warm_swap_once[0] = True
        atomic_replace(order_path, same_len_bytes, mtime_ns=orig_stat.st_mtime_ns)
    return res

part.run._permit = swap_during_permit
try:
    expect_order_error(part.claim, 'warm-path-swap-during-permit')
    assert part._claimed_order is None
finally:
    part.run._permit = counting_permit

# Restore original bytes and verify _later refusal on warm path.
atomic_replace(order_path, orig_bytes, mtime_ns=orig_stat.st_mtime_ns)
part.claim()
heads_dir = part.home/'heads'
heads_dir.mkdir()
try:
    try:
        part.claim()
        raise AssertionError('later stage folder should block warm claim')
    except ValueError as e:
        assert 'a later stage already used this study' in str(e), str(e)
finally:
    heads_dir.rmdir()
part.claim()

# 9. On formal study (with gate), verify warm claim STILL enforces registration AND diagnostic cell proofs!
formal_checks = {}
if part_name == 'formal':
    assert prod.gate is not None
    reg_path = part.home/'open/registration.json.gz'
    kept_reg = reg_path.read_bytes()
    reg_path.unlink()
    try:
        try:
            part.claim()
            raise AssertionError('missing registration should block warm formal claim')
        except ValueError as e:
            formal_checks['missing_registration_blocked'] = 'not registered' in str(e)
    finally:
        reg_path.write_bytes(kept_reg)
    part.claim()

    cell_dir = next(base.glob(part.sheet['matrix']['cells'][0]['name']+'-*'))
    pf = sorted((cell_dir/'pilot/replayed-forks').iterdir())[0]
    kept_pf = pf.read_bytes()
    pf.unlink()
    try:
        try:
            part.claim()
            raise AssertionError('missing diagnostic fork proof should block warm formal claim')
        except ValueError as e:
            formal_checks['missing_proof_blocked'] = 'selects another formal study, or none' in str(e)
    finally:
        pf.write_bytes(kept_pf)
    part.claim()
    assert formal_checks == {'missing_registration_blocked': True, 'missing_proof_blocked': True}, formal_checks

prod.pilot._claim = orig_claim
part.run._permit = orig_permit
print(json.dumps(dict(
    producer=Path(prod_root).name, part=part_name, has_gate=prod.gate is not None,
    orig_len=len(orig_bytes), same_len=len(same_len_bytes),
    cold=dict(claim=cold_claim_calls, permit=cold_permit_calls, gz=cold_gz),
    warm4=dict(claim=warm_claim_calls, permit=warm_permit_calls, gz=warm_gz),
    formal_checks=formal_checks,
)))
'''
        for label, prod_root, data_name, pname, expect_gate in (
                ('old-52e-cell', old, 'c_52e', self.cell, False),
                ('cur-cell', ROOT, 'c_cur', self.cell, True),
                ('cur-formal', ROOT, 'c_cur', 'formal', True)):
            with self.subTest(label):
                r = subprocess.run(
                    [sys.executable, '-B', '-c', probe, str(ROOT), str(prod_root), self.engine,
                     str(self.path), str(self.root/data_name), str(self.root), pname],
                    env=self.env, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f'{label}:\n{r.stderr[-3000:]}')
                out = json.loads(r.stdout.splitlines()[-1])
                self.assertEqual(out['has_gate'], expect_gate)
                self.assertEqual(out['same_len'], out['orig_len'])
                self.assertEqual(out['cold']['claim'], 1)
                self.assertEqual(out['cold']['permit'], 1)
                if pname == 'formal':
                    self.assertGreaterEqual(out['cold']['gz'], 1)
                else:
                    self.assertEqual(out['cold']['gz'], 1)
                self.assertEqual(out['warm4'], dict(claim=0, permit=4, gz=0))
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_part_claim_synthetic_old_vs_new_read_counts_and_results(self):
        """Short public synthetic comparison: uncached baseline vs fixed atomic-bound Part.claim outcomes & read counts."""
        old, git, env = self.checkout()
        Case.sheets(self, self.root/'sheets', 1)
        self.freeze('cmp_52e')
        self.producer = None
        self.freeze('cmp_cur')
        self.call('original', 'collect', 'cmp_cur', '--part', self.cell)
        self.call('original', 'replay', 'cmp_cur', '--part', self.cell, '--branches')
        self.call('original', 'freeze', 'cmp_cur', '--part', 'formal')

        probe = r'''
import gzip, json, os, sys, time
from collections import Counter
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

root, prod_root, sim, sheet_path, data_root, profile, part_name = sys.argv[1:8]
spec = spec_from_file_location('loop_open_parallel', Path(root)/'tools/loop_open_parallel.py')
cli = module_from_spec(spec)
spec.loader.exec_module(cli)
pkg = cli.package()

gz_reads = Counter()
orig_gz_init = gzip.GzipFile.__init__
def spy_gz_init(self, filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
    if (mode or 'rb').startswith('r'):
        gz_reads['decompress'] += 1
    return orig_gz_init(self, filename=filename, mode=mode, compresslevel=compresslevel, fileobj=fileobj, mtime=mtime)
gzip.GzipFile.__init__ = spy_gz_init

prod = pkg.source.Source(Path(prod_root))
prod.sheets.FOLDER = Path(sheet_path).parent
import training.loop.engines as eng
eng.checkout = lambda *_: None

base = prod.base(Path(data_root))
part = pkg.source.Part(prod, base, sheet=sheet_path, part=part_name, engine=sim, profile=profile, for_worker=True)
order_path = part.home/'pilot/order.json.gz'
orig_bytes = order_path.read_bytes()
orig_order = prod.archive.read(order_path)

swapped_p = Path(data_root)/f'_cmp_swap_{part_name}.json.gz'
prod.archive.write(swapped_p, dict(orig_order, jobs=[orig_order['jobs'][1], orig_order['jobs'][0], *orig_order['jobs'][2:]]))
swapped_bytes = swapped_p.read_bytes()
swapped_p.unlink()

def atomic_replace(target, data):
    tmp = target.with_name(f'.cmp-{os.getpid()}-{time.monotonic_ns()}.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, target)

orig_claim = prod.pilot._claim
orig_permit = part.run._permit
counts = Counter()

def spy_claim(run):
    counts['pilot_claim'] += 1
    return orig_claim(run)

def spy_permit(stage, *a, **kw):
    counts['permit'] += 1
    return orig_permit(stage, *a, **kw)

prod.pilot._claim = spy_claim
part.run._permit = spy_permit

def run_uncached_claim():
    pkg.source.require(prod.pilot._claim(part.run) == part.jobs, 'the schedule differs from the frozen order')
    if prod.gate is None:
        part.run._permit('reference')
    pkg.source.require(not prod.pilot._later(part.home), 'a later stage already used this study')

def eval_sequence(claim_fn, reset_fn):
    outcomes = []
    # 1. Six consecutive valid claims (starting from identical warm gate state on the exact same order inode).
    atomic_replace(order_path, orig_bytes)
    orig_permit('reference')
    reset_fn()
    counts.clear()
    gz_reads.clear()
    for _ in range(6):
        claim_fn()
        outcomes.append('ok')
    valid_stats = dict(pilot_claim=counts['pilot_claim'], permit=counts['permit'], gz=gz_reads['decompress'])
    # 2. Pre-cache atomic swap right after orig_claim -> followed by another claim on swapped order.
    atomic_replace(order_path, orig_bytes)
    reset_fn()
    swapped_flag = [False]
    def racing_claim(run):
        counts['pilot_claim'] += 1
        jobs = orig_claim(run)
        if not swapped_flag[0]:
            swapped_flag[0] = True
            atomic_replace(order_path, swapped_bytes)
        return jobs
    prod.pilot._claim = racing_claim
    try:
        for step in ('raced_call', 'next_call_on_swapped'):
            try:
                claim_fn()
                outcomes.append(f'{step}:ok')
            except ValueError:
                outcomes.append(f'{step}:rejected')
    finally:
        prod.pilot._claim = spy_claim
    # 3. Restore original valid order -> 2 consecutive claims.
    atomic_replace(order_path, orig_bytes)
    for _ in range(2):
        claim_fn()
        outcomes.append('restored:ok')
    return outcomes, valid_stats

old_outcomes, old_stats = eval_sequence(run_uncached_claim, lambda: None)
new_outcomes, new_stats = eval_sequence(part.claim, lambda: setattr(part, '_claimed_order', None))
print(json.dumps(dict(old_outcomes=old_outcomes, new_outcomes=new_outcomes,
                      old_stats=old_stats, new_stats=new_stats)))
'''
        for label, prod_root, data_name, pname in (
                ('old-52e-cell', old, 'cmp_52e', self.cell),
                ('cur-formal', ROOT, 'cmp_cur', 'formal')):
            with self.subTest(label):
                r = subprocess.run(
                    [sys.executable, '-B', '-c', probe, str(ROOT), str(prod_root), self.engine,
                     str(self.path), str(self.root/data_name), str(self.root), pname],
                    env=self.env, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, f'{label}:\n{r.stderr[-3000:]}')
                res = json.loads(r.stdout.splitlines()[-1])
                # On valid + post-swap + restored sequences: new_outcomes match safe refusal baseline
                # (on the raced call itself, uncached returns ok since swap happened after its single read,
                # whereas fixed atomic claim detects post-read swap and rejects BOTH the raced call AND next call).
                self.assertEqual(res['old_outcomes'][:6], ['ok'] * 6)
                self.assertEqual(res['new_outcomes'][:6], ['ok'] * 6)
                self.assertEqual(res['old_outcomes'][7:], ['next_call_on_swapped:rejected', 'restored:ok', 'restored:ok'])
                self.assertEqual(res['new_outcomes'][6:], ['raced_call:rejected', 'next_call_on_swapped:rejected',
                                                           'restored:ok', 'restored:ok'])
                # Read counts over 6 consecutive valid claims: uncached=6 vs fixed=1 (permit still runs 6 times).
                self.assertEqual(res['old_stats'], dict(pilot_claim=6, permit=6, gz=6))
                self.assertEqual(res['new_stats'], dict(pilot_claim=1, permit=6, gz=1))
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')


@SIM
class BranchParallelTests(Route):
    """True intra-parent branch-level parallelism for collect and official replay (--branches)."""

    def sheets_two_probes(self, folder, cells=2, known=None, probes=(15, 30, 50), limit_s=60):
        self.sheets(folder, cells=cells, known=known)
        sheet = json.loads(self.path.read_text())
        for c in sheet['matrix']['cells']:
            c['probes'] = list(probes)
            c['limit_s'] = limit_s
        self.path.write_text(json.dumps(sheet), encoding='utf8')
        jobs = sheets.jobs(sheets.cell(sheet, self.cell))
        self.names, self.seeds = [f'{j["seed"]}-{int(j["reverse"])}' for j in jobs], [j['seed'] for j in jobs]

    def checkout_earlier(self):
        old = self.root/'old-52e'
        git = ['git', '-C', str(old)]
        env = dict(self.env, GIT_CONFIG_GLOBAL=os.devnull)
        made = subprocess.run(['git', 'clone', '-q', '-s', '-n', str(ROOT), str(old)], env=env, capture_output=True)
        if made.returncode or subprocess.run([*git, 'cat-file', '-e', EARLIER], env=env, capture_output=True).returncode:
            self.skipTest('the earlier revision is not in this clone')
        for step in (['sparse-checkout', 'set', 'training', 'tools', 'experiments'], ['checkout', '-q', '--detach', EARLIER]):
            subprocess.run([*git, *step], env=env, check=True, capture_output=True)
        self.producer = str(old)
        return old, git, env

    def test_branch_parallel_collect_and_replay_byte_equal_with_two_probes_and_multi_workers(self):
        """One parent with 2 reached probes (6 branches) + 1 not-reached probe: 1/2/4 workers & replay match byte-for-byte."""
        self.sheets_two_probes(self.root/'sheets', cells=1)
        self.freeze('o', 'w1', 'bp2', 'bp2_again', 'bp4')
        args = ['--part', self.cell, '--upto', 2]
        w_base = self.world(end_s=36)
        self.call('original', 'collect', 'o', *args, world=w_base)
        self.call('original', 'replay', 'o', *args, '--branches', world=w_base)

        # Single-worker compatibility path (--workers 1 ignores --branch-parallel and runs single-process).
        c1 = self.call('parallel', 'collect', 'w1', *args, '--workers', 1, '--branch-parallel', world=w_base)
        r1 = self.call('parallel', 'replay', 'w1', *args, '--branches', '--workers', 1, '--branch-parallel', world=w_base)
        self.assertFalse(c1['parallel']['branch_parallel'])
        self.assertEqual((c1['parallel']['observed_workers'], c1['parallel']['branch_jobs_started']), (1, 0))
        self.assertFalse(r1['parallel']['branch_parallel'])

        # 2 workers with branch-parallel on a single parent first (--upto 1), then second parent (--upto 2).
        bslow = {f'{self.names[0]}-p{p}-c{c}': .8 for p in (0, 1) for c in range(3)}
        w2 = self.world(end_s=36, branch_slow=bslow)
        c2_one = self.call('parallel', 'collect', 'bp2', '--part', self.cell, '--upto', 1,
                           '--workers', 2, '--branch-parallel', world=w2)
        self.assertTrue(c2_one['parallel']['branch_parallel'])
        self.assertEqual(c2_one['parallel']['published'], [1])
        self.assertEqual(c2_one['parallel']['observed_workers'], 2)
        self.assertGreaterEqual(c2_one['parallel']['observed_branch_workers'], 2)
        self.assertEqual((c2_one['parallel']['branch_jobs_started'], c2_one['parallel']['branch_jobs_completed']), (6, 6))
        self.assertGreater(c2_one['parallel']['phases']['branch_overlap'], 0)
        self.assertGreater(c2_one['parallel']['phase_cpu']['branch'], 0)
        self.assertGreater(c2_one['parallel']['phase_cpu']['parent'], 0)
        self.assertEqual(c2_one['parallel']['peak']['threads'], 1)
        self.assertGreater(c2_one['parallel']['peak']['total_rss'], 0)
        self.assertGreater(c2_one['parallel']['peak']['disk_left'], 0)

        r2_one = self.call('parallel', 'replay', 'bp2', '--part', self.cell, '--upto', 1, '--branches',
                           '--workers', 2, '--branch-parallel', world=w2)
        self.assertTrue(r2_one['parallel']['branch_parallel'])
        self.assertEqual(r2_one['parallel']['published'], [1])
        self.assertGreaterEqual(r2_one['parallel']['observed_branch_workers'], 2)
        self.assertEqual((r2_one['parallel']['branch_jobs_started'], r2_one['parallel']['branch_jobs_completed']), (6, 6))
        self.assertGreater(r2_one['parallel']['phases']['branch_overlap'], 0)

        # Finish position 2 as well.
        self.call('parallel', 'collect', 'bp2', *args, '--workers', 2, '--branch-parallel', world=w_base)
        self.call('parallel', 'replay', 'bp2', *args, '--branches', '--workers', 2, '--branch-parallel', world=w_base)

        # Same-seed rerun in fresh root produces byte-for-byte identical output.
        self.call('parallel', 'collect', 'bp2_again', *args, '--workers', 2, '--branch-parallel', world=w_base)
        self.call('parallel', 'replay', 'bp2_again', *args, '--branches', '--workers', 2, '--branch-parallel', world=w_base)

        # 4 workers with branch-parallel and global worker cap <= 4.
        w4 = self.world(end_s=36, cpus=8, branch_slow=bslow)
        c4 = self.call('parallel', 'collect', 'bp4', *args, '--workers', 4, '--branch-parallel', world=w4)
        r4 = self.call('parallel', 'replay', 'bp4', *args, '--branches', '--workers', 4, '--branch-parallel', world=w4)
        self.assertLessEqual(c4['parallel']['observed_workers'], 4)
        self.assertGreaterEqual(c4['parallel']['observed_branch_workers'], 3)
        self.assertLessEqual(r4['parallel']['observed_workers'], 4)
        self.assertGreaterEqual(r4['parallel']['observed_branch_workers'], 3)

        self.equal('o', 'w1', 'bp2', 'bp2_again', 'bp4')

        # Re-running on completed study starts 0 games and 0 branches and leaves files untouched.
        before = self.files('bp2')
        noop_c = self.call('parallel', 'collect', 'bp2', *args, '--workers', 2, '--branch-parallel', world=w_base)
        noop_r = self.call('parallel', 'replay', 'bp2', *args, '--branches', '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual((noop_c['started'], noop_c['parallel']['branch_jobs_started']), (0, 0))
        self.assertEqual((noop_r['started'], noop_r['parallel']['branch_jobs_started']), (0, 0))
        self.assertEqual(self.files('bp2'), before)

        # Verify strict contract fields (2 branched probes + 1 not-reached, refused comparison under still_engine).
        home = self.home('bp2')
        s1 = archive.read(next((home/'reference/train/games').glob('*/summary.json.gz')))
        self.assertEqual([p['status'] for p in s1['probes']], ['branched', 'branched', 'not-reached'])
        self.assertEqual(s1['probes'][0]['comparison']['status'], 'refused')

    def test_branch_crash_failure_timeout_and_zero_duplicate_recovery(self):
        """Branch SIGKILL, error, timeout, coordinator SIGKILL, and parent failure record + --retry-failed."""
        self.sheets_two_probes(self.root/'sheets', cells=1)
        self.freeze('o', 'p', 'pf_o', 'pf_p', 'kill')
        w_base = self.world(end_s=36)
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', 1, world=w_base)
        self.call('original', 'replay', 'o', '--part', self.cell, '--upto', 1, '--branches', world=w_base)

        # 1. Branch p1-c2 dies with SIGKILL -> 5 sibling branches & parent finish and are preserved, nothing published.
        die_key = f'{self.names[0]}-p1-c2'
        lost = self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 1,
                         '--workers', 2, '--branch-parallel', code=1,
                         world=self.world(end_s=36, branch_dies=[die_key]))
        self.assertEqual((lost['stopped'], lost['parallel']['published'], lost['parallel']['branch_jobs_lost']),
                         ('worker-died', [], 1))
        self.assertFalse(list(self.home('p').glob('reference/*/games')))
        attempt = next((self.desk('p')/'attempts').glob('game-0001-*'))
        self.assertTrue((attempt/'branches/p001-c002/run-1/worker.log').is_file())

        # Resume -> reuses verified parent + 5 completed branches, runs ONLY p1-c2 in run-2 (no overwrite!).
        resumed = self.call('parallel', 'collect', 'p', '--part', self.cell, '--upto', 1,
                            '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(resumed['parallel']['published'], [1])
        self.assertEqual(resumed['parallel']['parent_jobs_reused'], 1)
        self.assertEqual(resumed['parallel']['branch_jobs_reused'], 5)
        self.assertEqual((resumed['parallel']['branch_jobs_started'], resumed['parallel']['branch_jobs_completed']), (1, 1))
        self.assertTrue((attempt/'branches/p001-c002/run-1').is_dir())
        self.assertTrue((attempt/'branches/p001-c002/run-2/result.json').is_file())
        self.assertFalse((attempt/'branches/p000-c000/run-2').exists())

        # 1b. Branch timeout + duplicate claim refusal (both _recover 'still runs' and worker exit 75) preserve state.
        self.freeze('to', 'dup')
        to_lost = self.call('parallel', 'collect', 'to', '--part', self.cell, '--upto', 1,
                            '--workers', 2, '--branch-parallel', '--job-minutes', '.15', code=1,
                            world=self.world(end_s=36, branch_slow={die_key: 60}))
        self.assertEqual((to_lost['stopped'], to_lost['parallel']['published'], to_lost['parallel']['branch_jobs_lost']),
                         ('timeout', [], 1))
        # After run-1 exists, holding its claim lock refuses recovery with 'still runs'.
        job_key = digest(sheets.jobs(sheets.cell(json.loads(self.path.read_text()), self.cell))[0])
        b_claim = guard.lock(self.desk('to')/'claims'/f'game_branch-{job_key}-p001-c002.lock')
        try:
            self.call('parallel', 'collect', 'to', '--part', self.cell, '--upto', 1,
                      '--workers', 2, '--branch-parallel', code=1, world=w_base)
            self.assertIn('still runs', self.said)
        finally:
            b_claim.close()
        to_res = self.call('parallel', 'collect', 'to', '--part', self.cell, '--upto', 1,
                           '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual((to_res['parallel']['published'], to_res['parallel']['parent_jobs_reused'],
                          to_res['parallel']['branch_jobs_reused'], to_res['parallel']['branch_jobs_started']),
                         ([1], 1, 5, 1))
        # On a fresh root where run-1 does not exist yet, holding the branch claim makes the worker exit 75.
        dup_claim = guard.lock(self.desk('dup')/'claims'/f'game_branch-{job_key}-p001-c002.lock')
        try:
            held_lost = self.call('parallel', 'collect', 'dup', '--part', self.cell, '--upto', 1,
                                  '--workers', 2, '--branch-parallel', code=1, world=w_base)
            self.assertEqual([g['exit'] for g in held_lost['parallel']['branch_lost']], [75])
        finally:
            dup_claim.close()
        dup_res = self.call('parallel', 'collect', 'dup', '--part', self.cell, '--upto', 1,
                            '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual((dup_res['parallel']['published'], dup_res['parallel']['parent_jobs_reused'],
                          dup_res['parallel']['branch_jobs_reused'], dup_res['parallel']['branch_jobs_started']),
                         ([1], 1, 5, 1))

        # 2. Official replay branch raises error on p1-c2 -> no proof written, resume reuses parent + 5 branches!
        fail_key = f'{self.names[0]}-p1-c2'
        r_lost = self.call('parallel', 'replay', 'p', '--part', self.cell, '--upto', 1, '--branches',
                           '--workers', 2, '--branch-parallel', code=1,
                           world=self.world(end_s=36, branch_fails=[fail_key]))
        self.assertEqual((r_lost['stopped'], r_lost['parallel']['published'], r_lost['parallel']['branch_jobs_lost']),
                         ('worker-error', [], 1))
        self.assertFalse((self.home('p')/'pilot/replayed-forks').exists())
        r_res = self.call('parallel', 'replay', 'p', '--part', self.cell, '--upto', 1, '--branches',
                          '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(r_res['parallel']['published'], [1])
        self.assertEqual(r_res['parallel']['parent_jobs_reused'], 1)
        self.assertEqual(r_res['parallel']['branch_jobs_reused'], 5)
        self.assertEqual((r_res['parallel']['branch_jobs_started'], r_res['parallel']['branch_jobs_completed']), (1, 1))
        self.equal('o', 'p')

        # 3. Coordinator SIGKILLed mid-branch -> child branch workers immediately die, resume completes cleanly.
        slow_all = {f'{self.names[0]}-p{p}-c{c}': 120 for p in (0, 1) for c in range(3)}
        proc = subprocess.Popen(
            self.command('parallel', self.world(end_s=36, branch_slow=slow_all), 'collect', 'kill',
                         '--part', self.cell, '--upto', 1, '--workers', 2, '--branch-parallel'),
            env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.addCleanup(proc.stderr.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        bpids = []
        while len(bpids) < 2:
            row = json.loads(proc.stderr.readline())
            if row.get('stage') == 'branch_started':
                bpids.append(row['pid'])
        proc.kill()
        proc.wait()
        until = time.monotonic() + 10
        while any(Path(f'/proc/{pid}').exists() for pid in bpids):
            self.assertLess(time.monotonic(), until, 'branch worker outlived killed coordinator')
            time.sleep(.1)
        k_done = self.call('parallel', 'collect', 'kill', '--part', self.cell, '--upto', 1,
                           '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(k_done['parallel']['published'], [1])
        self.assertEqual(k_done['parallel']['parent_jobs_reused'], 1)
        k_rep = self.call('parallel', 'replay', 'kill', '--part', self.cell, '--upto', 1, '--branches',
                          '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(k_rep['parallel']['published'], [1])
        self.equal('o', 'kill')

        # 4. Deterministic parent failure keeps its place and retries only with --retry-failed.
        pf_world_o = self.world(end_s=36, play_fails=[self.names[1]])
        pf_world_p = self.world(end_s=36, parent_fails=[self.names[1]])
        self.call('original', 'collect', 'pf_o', '--part', self.cell, '--upto', 2, world=pf_world_o)
        pf_res = self.call('parallel', 'collect', 'pf_p', '--part', self.cell, '--upto', 2,
                           '--workers', 2, '--branch-parallel', world=pf_world_p)
        self.assertEqual((pf_res['splits']['train']['played'], pf_res['splits']['train']['failed']), (1, 1))
        self.equal('pf_o', 'pf_p')
        self.assertEqual(self.call('parallel', 'collect', 'pf_p', '--part', self.cell, '--upto', 2,
                                   '--workers', 2, '--branch-parallel', world=w_base)['started'], 0)
        self.call('original', 'collect', 'pf_o', '--part', self.cell, '--upto', 2, '--retry-failed', world=w_base)
        retried = self.call('parallel', 'collect', 'pf_p', '--part', self.cell, '--upto', 2,
                            '--workers', 2, '--branch-parallel', '--retry-failed', world=w_base)
        self.assertEqual((retried['started'], retried['parallel']['published']), (1, [2]))
        self.equal('pf_o', 'pf_p')

    def test_corrupted_and_swapped_parent_branch_refused_in_collect_and_replay(self):
        """Corrupted branch files and valid sealed branches swapped from another parent/probe state are refused."""
        self.sheets_two_probes(self.root/'sheets', cells=1)
        self.freeze('o', 'donor', 'tamper')
        w_base = self.world(end_s=36)
        self.call('original', 'collect', 'o', '--part', self.cell, '--upto', 1, world=w_base)
        self.call('original', 'replay', 'o', '--part', self.cell, '--upto', 1, '--branches', world=w_base)

        # Build a genuine branch artifact from Game 2 (different parent state / mirror).
        self.call('parallel', 'collect', 'donor', '--part', self.cell, '--upto', 2,
                  '--workers', 2, '--branch-parallel', world=w_base)
        donor_attempt = next((self.desk('donor')/'attempts').glob('game-0002-*'))
        donor_branch = donor_attempt/'branches/p000-c000/run-1/branch.json.gz'
        self.assertTrue(donor_branch.is_file())

        # Pause Game 1 in `tamper` with p1-c2 killed so p0-c0..p1-c1 are completed on disk.
        self.call('parallel', 'collect', 'tamper', '--part', self.cell, '--upto', 1,
                  '--workers', 2, '--branch-parallel', code=1,
                  world=self.world(end_s=36, branch_dies=[f'{self.names[0]}-p1-c2']))
        base_attempt = next((self.desk('tamper')/'attempts').glob('game-0001-*'))
        saved = self.root/'saved-attempt'
        shutil.copytree(base_attempt, saved)
        before_study = self.files('tamper')

        def expect_refused(mutate, expected_msg):
            for p in (self.desk('tamper')/'attempts').glob('game-0001-*'):
                shutil.rmtree(p)
            target = self.desk('tamper')/'attempts'/f'{base_attempt.name[:-1]}{expect_refused.n}'
            expect_refused.n += 1
            shutil.copytree(saved, target)
            mutate(target)
            self.call('parallel', 'collect', 'tamper', '--part', self.cell, '--upto', 1,
                      '--workers', 2, '--branch-parallel', code=1, world=w_base)
            self.assertIn(expected_msg, self.said)
            self.assertEqual(self.files('tamper'), before_study)
        expect_refused.n = 2

        # 1. Corrupt bytes of p0-c0 branch artifact.
        def corrupt_bytes(att):
            p = att/'branches/p000-c000/run-1/branch.json.gz'
            p.write_bytes(p.read_bytes()[:-8])
        expect_refused(corrupt_bytes, 'changed or corrupted')

        # 2. Swap in genuine sealed branch from ANOTHER parent state (Game 2) AND update result.json desc.
        def swap_other_parent(att):
            rdir = att/'branches/p000-c000/run-1'
            shutil.copyfile(donor_branch, rdir/'branch.json.gz')
            res = ledger.load(rdir/'result.json')
            res['branch']['desc'] = ledger.describe(rdir/'branch.json.gz')
            ledger.dump(rdir/'result.json', res)
        expect_refused(swap_other_parent, 'branch document identity mismatch')

        # 3. Swap in Probe 1's valid branch artifact into Probe 0 slot (same game, wrong parent snapshot!).
        def swap_other_probe(att):
            rdir = att/'branches/p000-c000/run-1'
            p1_file = att/'branches/p001-c000/run-1/branch.json.gz'
            shutil.copyfile(p1_file, rdir/'branch.json.gz')
            res = ledger.load(rdir/'result.json')
            res['branch']['desc'] = ledger.describe(rdir/'branch.json.gz')
            ledger.dump(rdir/'result.json', res)
        expect_refused(swap_other_probe, 'branch document identity mismatch')

        # 4. After refusals, next clean run skips refused attempts and publishes exact game!
        clean = self.call('parallel', 'collect', 'tamper', '--part', self.cell, '--upto', 1,
                          '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(clean['parallel']['published'], [1])

        # 5. Replay branch corruption / tampering refuses to write proof.
        self.call('parallel', 'replay', 'tamper', '--part', self.cell, '--upto', 1, '--branches',
                  '--workers', 2, '--branch-parallel', code=1,
                  world=self.world(end_s=36, branch_dies=[f'{self.names[0]}-p1-c2']))
        rep_att = next((self.desk('tamper')/'attempts').glob('forks-0001-*'))
        r_p0 = rep_att/'branches/p000-c000/run-1'
        r_p1 = rep_att/'branches/p001-c000/run-1/branch.json.gz'
        shutil.copyfile(r_p1, r_p0/'branch.json.gz')
        r_res = ledger.load(r_p0/'result.json')
        r_res['branch']['desc'] = ledger.describe(r_p0/'branch.json.gz')
        ledger.dump(r_p0/'result.json', r_res)
        self.call('parallel', 'replay', 'tamper', '--part', self.cell, '--upto', 1, '--branches',
                  '--workers', 2, '--branch-parallel', code=1, world=w_base)
        self.assertIn('replay branch content mismatch', self.said)
        self.assertFalse((self.home('tamper')/'pilot/replayed-forks').exists())

        # Clean replay after refusal succeeds and equals original byte-for-byte.
        rep_ok = self.call('parallel', 'replay', 'tamper', '--part', self.cell, '--upto', 1, '--branches',
                           '--workers', 2, '--branch-parallel', world=w_base)
        self.assertEqual(rep_ok['parallel']['published'], [1])
        self.equal('o', 'tamper')

    def test_early_stop_resource_degradation_and_global_worker_cap(self):
        """Early stop boundary, global cap across parents+branches, deterministic memory/disk degradation, eviction."""
        self.sheets_two_probes(self.root/'sheets', cells=1)
        self.freeze('es_o', 'es_p', 'deg2', 'deg1', 'lowmem', 'lowdisk')

        # 1. Early stop boundary matches original sequential command byte-for-byte.
        late = [self.seeds[2]]
        es_o = self.call('original', 'collect', 'es_o', '--part', self.cell,
                         world=self.world(end_s=36, timeout=late))
        self.assertEqual((es_o['started'], es_o['stopped']), (4, 'cell-decided'))
        es_p = self.call('parallel', 'collect', 'es_p', '--part', self.cell, '--workers', 2, '--branch-parallel',
                         world=self.world(end_s=36, timeout=late, parent_slow={self.names[3]: 4}))
        self.assertEqual((es_p['stopped'], es_p['verdict']), ('cell-decided', es_o['verdict']))
        self.assertEqual(es_p['parallel']['published'], [1, 2, 3, 4])
        self.equal('es_o', 'es_p')

        # 2. Deterministic memory degradation: --workers 4 with 5.5 GiB -> <= 2 workers; 3.5 GiB -> 1 worker.
        gib = guard.GIB
        bslow = {f'{self.names[0]}-p{p}-c{c}': .6 for p in (0, 1) for c in range(3)}
        deg2 = self.call('parallel', 'collect', 'deg2', '--part', self.cell, '--upto', 1,
                         '--workers', 4, '--branch-parallel',
                         '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1',
                         world=self.world(end_s=36, cpus=8, memory_bytes=int(5.5*gib), branch_slow=bslow))
        self.assertEqual((deg2['parallel']['requested_workers'], deg2['parallel']['degraded'], deg2['parallel']['lost']),
                         (4, True, []))
        self.assertLessEqual(deg2['parallel']['observed_workers'], 2)
        self.assertLessEqual(deg2['parallel']['observed_branch_workers'], 2)
        self.assertIn('memory', deg2['parallel']['degradation_reasons'])

        deg1 = self.call('parallel', 'collect', 'deg1', '--part', self.cell, '--upto', 1,
                         '--workers', 4, '--branch-parallel',
                         '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1',
                         world=self.world(end_s=36, cpus=8, memory_bytes=int(3.5*gib)))
        self.assertEqual((deg1['parallel']['observed_workers'], deg1['parallel']['degraded'], deg1['parallel']['lost']),
                         (1, True, []))
        self.assertEqual(deg1['parallel']['published'], [1])

        # 3. Unsafe memory (2.5 GiB) and unsafe disk (100 MiB) stop cleanly with 0 starts.
        lm = self.call('parallel', 'collect', 'lowmem', '--part', self.cell, '--upto', 1,
                       '--workers', 4, '--branch-parallel',
                       '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1',
                       world=self.world(end_s=36, cpus=8, memory_bytes=int(2.5*gib)))
        self.assertEqual((lm['stopped'], lm['started'], lm['parallel']['observed_workers']), ('low-memory', 0, 0))
        ld = self.call('parallel', 'collect', 'lowdisk', '--part', self.cell, '--upto', 1,
                       '--workers', 4, '--branch-parallel', '--disk-gib', '5.0',
                       world=self.world(end_s=36, cpus=8, disk_bytes=100*1024*1024))
        self.assertEqual((ld['stopped'], ld['started'], ld['parallel']['observed_workers']), ('low-disk', 0, 0))

        # 4. Low-memory eviction kills highest-index branch before its parent, preserving the last worker.
        with patch.object(guard, 'cpus', return_value=8):
            limits = code.coordinator.Limits(4, worker_gib=2, reserve_gib=1, disk_gib=0)
        ended = []
        host = code.coordinator.Coordinator.__new__(code.coordinator.Coordinator)
        host.__dict__.update(
            limits=limits, part=Namespace(home=ROOT), halt=None, degraded_count=0,
            degradation_reasons=set(),
            peak=dict(together=0, one=0, threads=0, coordinator=0, memory_left=9*gib),
            running={1: Namespace(now=gib, peak=0, threads=1, begun=time.monotonic(), watch=lambda: None,
                                  kill=lambda why: ended.append(('parent', 1, why)))},
            branch_running={
                (1, 0, 0): Namespace(now=gib, peak=0, threads=1, begun=time.monotonic(), watch=lambda: None,
                                     kill=lambda why: ended.append(('branch', (1, 0, 0), why))),
                (1, 0, 2): Namespace(now=gib, peak=0, threads=1, begun=time.monotonic(), watch=lambda: None,
                                     kill=lambda why: ended.append(('branch', (1, 0, 2), why))),
            },
        )
        with patch.object(guard, 'memory', return_value=gib//4):
            host._measure()
        self.assertEqual(ended, [('branch', (1, 0, 2), 'low-memory')])
        self.assertIn('low-memory-evict', host.degradation_reasons)

    def test_earlier_producer_52e5426e_branch_parallel_collect_and_replay(self):
        """Frozen earlier producer 52e5426e runs branch-parallel collect + replay byte-for-byte with clean checkout."""
        _, git, env = self.checkout_earlier()
        self.sheets_two_probes(self.root/'sheets', cells=1)
        self.freeze('o', 'bp')
        args = ['--part', self.cell, '--upto', 1]
        bslow = {f'{self.names[0]}-p{p}-c{c}': .6 for p in (0, 1) for c in range(3)}
        w = self.world(end_s=36, branch_slow=bslow)
        self.call('original', 'collect', 'o', *args, world=w)
        self.call('original', 'replay', 'o', *args, '--branches', world=w)
        c = self.call('parallel', 'collect', 'bp', *args, '--workers', 2, '--branch-parallel', world=w)
        r = self.call('parallel', 'replay', 'bp', *args, '--branches', '--workers', 2, '--branch-parallel', world=w)
        self.assertGreaterEqual(c['parallel']['observed_branch_workers'], 2)
        self.assertGreaterEqual(r['parallel']['observed_branch_workers'], 2)
        self.equal('o', 'bp')
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_replay_parent_receipt_tamper_rejected_on_recovery_for_current_and_52e5426e(self):
        """Tampered/incomplete re-sealed replay parent receipts are refused during recovery for both producers."""
        old, git, env = self.checkout_earlier()
        self.producer = None
        self.sheets_two_probes(self.root/'sheets', cells=1)
        for label, prod_dir in (('current', None), ('52e5426e', str(old))):
            with self.subTest(producer=label):
                self.producer = prod_dir
                w_base = self.world(end_s=36)
                orig_name, par_name = f'rp_o_{label}', f'rp_p_{label}'
                self.freeze(orig_name, par_name)
                self.call('original', 'collect', orig_name, '--part', self.cell, '--upto', 1, world=w_base)
                self.call('original', 'replay', orig_name, '--part', self.cell, '--upto', 1, '--branches', world=w_base)
                self.call('parallel', 'collect', par_name, '--part', self.cell, '--upto', 1,
                          '--workers', 2, '--branch-parallel', world=w_base)

                # Pause replay mid-flight by killing branch p1-c2 so parent/run-1 finishes and persists on disk.
                die_key = f'{self.names[0]}-p1-c2'
                lost = self.call('parallel', 'replay', par_name, '--part', self.cell, '--upto', 1, '--branches',
                                 '--workers', 2, '--branch-parallel', code=1,
                                 world=self.world(end_s=36, branch_dies=[die_key]))
                self.assertEqual((lost['stopped'], lost['parallel']['published']), ('worker-died', []))
                self.assertFalse((self.home(par_name)/'pilot/replayed-forks').exists())

                base_att = next((self.desk(par_name)/'attempts').glob('forks-0001-*'))
                saved = self.root/f'saved-replay-att-{label}'
                shutil.copytree(base_att, saved)

                def reseal_parent(att, mutate):
                    pdir = att/'parent/run-1'
                    pdoc = archive.read(pdir/'parent.json.gz')
                    mutate(pdoc)
                    (pdir/'parent.json.gz').unlink()
                    archive.write(pdir/'parent.json.gz', pdoc)
                    desc = ledger.describe(pdir/'parent.json.gz')
                    done = ledger.load(pdir/'parent.done.json')
                    done['desc'] = desc
                    ledger.dump(pdir/'parent.done.json', done)
                    if (pdir/'result.json').is_file():
                        res = ledger.load(pdir/'result.json')
                        res['parent']['desc'] = desc
                        ledger.dump(pdir/'result.json', res)

                def expect_refused(tag, mutate_att, expected_substr):
                    for p in (self.desk(par_name)/'attempts').glob('forks-0001-*'):
                        shutil.rmtree(p)
                    target = self.desk(par_name)/'attempts'/f'{base_att.name[:-1]}{expect_refused.n}'
                    expect_refused.n += 1
                    shutil.copytree(saved, target)
                    mutate_att(target)
                    self.call('parallel', 'replay', par_name, '--part', self.cell, '--upto', 1, '--branches',
                              '--workers', 2, '--branch-parallel', code=1, world=w_base)
                    self.assertIn(expected_substr, self.said, tag)
                    self.assertFalse((self.home(par_name)/'pilot/replayed-forks').exists(), tag)
                    self.assertFalse((target/'study').exists(), tag)
                    self.assertFalse((target/'result.json').exists(), tag)
                    rows, _ = ledger.events(self.desk(par_name))
                    self.assertTrue(any(r.get('event') == 'refused' and r.get('attempt') == target.name for r in rows), tag)
                expect_refused.n = 2

                expect_refused('drop_snapshot', lambda a: reseal_parent(a, lambda d: d['found'].pop('snapshot')), 'snapshot')
                expect_refused('only_two_fields',
                               lambda a: reseal_parent(a, lambda d: d.__setitem__(
                                   'found', {k: d['found'][k] for k in ('branches', 'probes')})),
                               'snapshot')
                expect_refused('extra_field',
                               lambda a: reseal_parent(a, lambda d: d['found'].__setitem__('extra', 'ambiguous')),
                               'extra')
                expect_refused('wrong_type_bool',
                               lambda a: reseal_parent(a, lambda d: d['found'].__setitem__('branches', 0)),
                               'branches')
                expect_refused('missing_done_partial',
                               lambda a: (a/'parent/run-1/parent.done.json').unlink(),
                               'missing ordinary file')

                # Next clean run skips refused attempts and publishes exact byte-for-byte official proof.
                clean = self.call('parallel', 'replay', par_name, '--part', self.cell, '--upto', 1, '--branches',
                                  '--workers', 2, '--branch-parallel', world=w_base)
                self.assertEqual(clean['parallel']['published'], [1])
                self.equal(orig_name, par_name)
        self.producer = None
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'], env=env, capture_output=True).stdout, b'')

    def test_four_parents_saturate_slots_at_probe_and_one_slot_fallback(self):
        """Four parents saturating 4 slots at probe 0 never exceed budget; 1 freed slot runs pos-1 branch; 1-slot fallback works."""
        self.sheets_two_probes(self.root/'sheets', cells=1, probes=(15, 50), limit_s=60)
        self.freeze('sat_o', 'sat_p', 'fb_o', 'fb_p')
        w_base = self.world(end_s=24)
        self.call('original', 'collect', 'sat_o', '--part', self.cell, '--upto', 4, world=w_base)

        gates = {str(pos): str(self.root/f'gate-p{pos}') for pos in range(1, 5)}
        w_sat = self.world(end_s=24, cpus=8, parent_after_probe_waits=gates,
                           branch_slow={f'{self.names[0]}-p0-c0': .4, f'{self.names[0]}-p0-c1': .4})
        proc = subprocess.Popen(
            self.command('parallel', w_sat, 'collect', 'sat_p', '--part', self.cell, '--upto', 4,
                         '--workers', 4, '--branch-parallel'),
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.stderr.close)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)

        def wait_events(pred, timeout=30.):
            until = time.monotonic() + timeout
            while time.monotonic() < until:
                rows, _ = ledger.events(self.desk('sat_p'))
                if pred(rows):
                    return rows
                if proc.poll() is not None:
                    break
                time.sleep(.05)
            rows, _ = ledger.events(self.desk('sat_p'))
            self.fail(f'timed out waiting for coordinator events; saw {[r.get("event") for r in rows]}')

        # 1. All 4 parents fill all 4 slots and simultaneously reach probe 0.
        rows = wait_events(lambda rs: (
            len({r['position'] for r in rs if r.get('event') == 'parent_started'}) == 4
            and len({r['position'] for r in rs if r.get('event') == 'probe_ready'}) == 4))
        self.assertEqual([r for r in rows if r.get('event') == 'parent_staged'], [])
        self.assertEqual([r for r in rows if r.get('event') == 'branch_started'], [])

        # 2. Release ONLY parent 4 -> 1 slot frees up -> Priority 1 immediately schedules pos-1's branch (0, 0)
        #    while parents 1, 2, 3 remain active (3 parents + 1 branch == 4, never over-budget!).
        Path(gates['4']).write_text('go', encoding='utf8')
        rows = wait_events(lambda rs: any(r.get('event') == 'branch_started' for r in rs))
        started_branches = [r for r in rows if r.get('event') == 'branch_started']
        self.assertEqual((started_branches[0]['position'], started_branches[0]['probe_idx'],
                          started_branches[0]['choice_idx']), (1, 0, 0))
        self.assertEqual([r['position'] for r in rows if r.get('event') == 'parent_staged'], [4])
        # Bounded 1-slot progress: after (1,0,0) completes, (1,0,1) starts in that same 1 freed slot.
        rows = wait_events(lambda rs: any(
            r.get('event') == 'branch_started' and (r['position'], r['probe_idx'], r['choice_idx']) == (1, 0, 1)
            for r in rs))
        self.assertEqual([r['position'] for r in rows if r.get('event') == 'parent_staged'], [4])

        # 3. Release remaining parents 1, 2, 3 and wait for clean completion.
        for pos in ('1', '2', '3'):
            Path(gates[pos]).write_text('go', encoding='utf8')
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, err[-3000:])
        sat_done = json.loads(out.splitlines()[-1])
        self.assertEqual(sat_done['parallel']['published'], [1, 2, 3, 4])
        self.assertEqual(sat_done['parallel']['observed_parent_workers'], 4)
        self.assertEqual(sat_done['parallel']['observed_workers'], 4)
        self.assertGreaterEqual(sat_done['parallel']['observed_branch_workers'], 2)
        self.assertGreater(sat_done['parallel']['phases']['parent_branch_overlap'], 0)
        self.assertGreater(sat_done['parallel']['phases']['branch_overlap'], 0)
        # Verify active worker count from events.jsonl never exceeded 4 at any point.
        all_rows, _ = ledger.events(self.desk('sat_p'))
        active, max_active = 0, 0
        for r in all_rows:
            ev = r.get('event')
            if ev in ('parent_started', 'branch_started'):
                active += 1
                max_active = max(max_active, active)
            elif ev in ('parent_staged', 'parent_lost', 'branch_staged', 'branch_lost'):
                active -= 1
        self.assertEqual((active, max_active), (0, 4))
        self.equal('sat_o', 'sat_p')

        # 4. Deterministic 1-slot fallback under --workers 4 --branch-parallel with memory for only 1 worker.
        gib = guard.GIB
        self.call('original', 'collect', 'fb_o', '--part', self.cell, '--upto', 2, world=w_base)
        fb = self.call('parallel', 'collect', 'fb_p', '--part', self.cell, '--upto', 2,
                       '--workers', 4, '--branch-parallel',
                       '--worker-gib', '2.0', '--reserve-gib', '1.0', '--disk-gib', '.1',
                       world=self.world(end_s=24, cpus=8, memory_bytes=int(3.5*gib)))
        self.assertEqual((fb['parallel']['observed_workers'], fb['parallel']['observed_parent_workers'],
                          fb['parallel']['observed_branch_workers'], fb['parallel']['degraded'],
                          fb['parallel']['published']),
                         (1, 1, 1, True, [1, 2]))
        self.assertIn('memory', fb['parallel']['degradation_reasons'])
        fb_rows, _ = ledger.events(self.desk('fb_p'))
        fb_active, fb_max = 0, 0
        for r in fb_rows:
            ev = r.get('event')
            if ev in ('parent_started', 'branch_started'):
                fb_active += 1
                fb_max = max(fb_max, fb_active)
            elif ev in ('parent_staged', 'parent_lost', 'branch_staged', 'branch_lost'):
                fb_active -= 1
        self.assertEqual((fb_active, fb_max), (0, 1))
        self.equal('fb_o', 'fb_p')


@SIM
class RealSimBranchParallelTests(Case):
    """Real AOE2_sim a4d23fc2 short recording (no clock-only stand-in): multi-probe branch concurrency & byte parity."""

    def test_real_short_recording_multi_probe_branch_parallel_collect_replay_and_bench(self):
        plan = json.loads((PLANS/'reference-pilot-v2.json').read_bytes())
        plan['cases'][0]['game']['limit_s'] = 120
        plan['settings']['probes'] = [30, 60, 180]
        plan['settings']['alternatives'] = 3
        plan['settings']['economy_s'] = 60
        plan_path = self.root/'short-real-pilot.json'
        plan_path.write_text(json.dumps(plan), encoding='utf8')
        world_path = self.world(real_sim=True)
        out = self.root/'real-bench'
        done = subprocess.run(
            [sys.executable, '-B', str(HOST), str(world_path), 'bench', str(plan_path),
             self.engine, str(self.root), str(out), '--branch-parallel', '--games', '1', '--workers', '2'],
            env=self.env, capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        report = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual(report['status'], 'PASS')
        self.assertTrue(report['comparison']['identical'])
        self.assertTrue(report['branch_parallel'])
        self.assertEqual(report['comparison']['games'], 1)
        self.assertEqual(report['comparison']['proofs'], 1)
        self.assertEqual(report['comparison']['forks'], 6)
        self.assertGreaterEqual(report['observed_workers'], 2)
        self.assertGreaterEqual(report['observed_branch_workers'], 2)
        for stage in ('collect', 'replay'):
            par = report['arms']['parallel'][stage]['parallel']
            self.assertGreaterEqual(par['observed_branch_workers'], 2, stage)
            self.assertEqual(par['branch_jobs_completed'], 6, stage)
            self.assertGreater(par['phases']['branch_overlap'], 0, stage)
            self.assertGreater(par['phase_cpu']['branch'], 0, stage)
            self.assertEqual(par['peak']['threads'], 1, stage)
        # Field-by-field verification of real probes, menus, payments, ending, recording and official proof.
        from training.open_data import proofs as open_proofs
        home = Path(report['homes']['parallel'])
        frozen = archive.read(home/'protocol.json.gz')
        order = archive.read(home/'pilot/order.json.gz')
        game_dir = next((home/'reference/train/games').iterdir())
        summary = archive.read(game_dir/'summary.json.gz')
        evidence = archive.read(game_dir/'evidence.json.gz', summary['evidence'])
        self.assertEqual([p['status'] for p in summary['probes']], ['branched', 'branched', 'not-reached'])
        self.assertEqual(len(evidence['branches']), 2)
        self.assertTrue(all(len(g) == 3 for g in evidence['branches']))
        # Probe 0 has real paid production differences (paid_variants >= 2).
        self.assertGreaterEqual(summary['probes'][0]['execution']['paid_variants'], 2)
        self.assertEqual(summary['ending'], 'timeout')
        self.assertIsNone(open_proofs.problem(
            home, frozen, order, summary['job'], summary, open_proofs.FORKS, lambda: evidence))

    def test_real_short_screen_probe_no_payment_difference_and_branched_parity(self):
        """Real AOE2_sim screen-switch probes: no-payment-difference (skip=15) & branched (skip=30) match games.play."""
        from types import SimpleNamespace
        from test_loop_mandate import bindings as mandate_bindings, scene as mandate_scene, start as mandate_start
        from training.loop import games as loop_games, response as loop_response
        from training.loop.protocol import digest as loop_digest
        from open_parallel import branching as op_branching

        producer = code.source.Source(ROOT)
        for skip, expected_status in ((15, 'no-payment-difference'), (30, 'branched')):
            with self.subTest(skip=skip):
                def make_run():
                    r = mandate_start(mandate_scene(limit=45))
                    while r.session.time < skip:
                        r.step()
                    return r

                r_ref = make_run()
                self.assertTrue(loop_response.intents(r_ref.preview(1)))
                self.assertFalse(loop_response.alternatives(r_ref.preview(1)))
                job = dict(seat=1, against=2, family=r_ref.family, seed=r_ref.seed, split=r_ref.partition,
                           salt=r_ref.salt, reverse=False, stage='reference',
                           opponent='pressure', subject='rule', actors=['rule', 'pressure'],
                           pair=loop_digest('pair'), case=dict(name='screen', lineup=['@', '?'], game={}))
                pool_obj = SimpleNamespace(engine=r_ref.engine, identity=loop_digest('pool'), entries={})
                opts = dict(tasks=('q',), probes=(), alternatives=5, period=15, stream=0,
                            rules=None, book=None, source='synthetic', gamma=1., lam=.95,
                            economy_s=30, screen_probe=True)
                with patch.object(loop_games, 'setup', return_value=(r_ref, mandate_bindings())):
                    ref = loop_games.play(pool_obj, job, **opts)
                self.assertEqual(ref['summary']['probes'][0]['status'], expected_status)

                # Now run via branching.run_collect_parent + run_collect_branch + assemble_collect_attempt.
                with TemporaryDirectory() as td:
                    tdir = Path(td)
                    key = loop_digest(job)
                    part_stub = SimpleNamespace(
                        source=producer, jobs=[job], keys=[key], frozen=dict(pool=pool_obj.identity),
                        pool=lambda p=pool_obj: p, options=lambda _s, o=opts: o,
                        binding=lambda: dict(study=loop_digest('s'), code=dict(loop='a', siege='b', sim='c')),
                        schedule=lambda _s: dict(jobs=[job], pool=pool_obj.identity, entries={},
                                                 engine=pool_obj.engine, settings=opts),
                        prepare_stage=lambda stage: stage.mkdir(parents=True, exist_ok=True),
                        folder=lambda _pos: Path('reference/train/games')/key,
                    )
                    parent_dir = tdir/'parent'
                    r_par = make_run()
                    with patch.object(loop_games, 'setup', return_value=(r_par, mandate_bindings())):
                        done = op_branching.run_collect_parent(part_stub, 1, parent_dir)
                    self.assertEqual(done['status'], 'ok')
                    probes_by_idx, branches_by_key = {}, {}
                    for p_idx in range(done['branched_count']):
                        pm = op_branching.verify_probe_ready(
                            part_stub, 1, parent_dir/'probes'/f'probe-{p_idx:03d}.ready.json', parent_dir)
                        probes_by_idx[p_idx] = pm
                        for c_idx, action in enumerate(pm['choices']):
                            bdir = tdir/f'b-{p_idx}-{c_idx}'
                            bdir.mkdir(parents=True)
                            task = dict(
                                kind=op_branching.GAME_BRANCH, position=1, job=key, probe_idx=p_idx,
                                choice_idx=c_idx, action=action, probe_root=pm['probe_root'],
                                probe_file=pm['path'], probe_desc=pm['desc'],
                                start_sha256=pm['start_sha256'], tick=pm['tick'],
                                tape_frames=pm['tape_frames'], preview_digest=pm['preview_digest'],
                            )
                            # Restore using mandate_start + tape prefix via _restore_natural_prefix patch.
                            r_b = make_run()
                            with patch.object(op_branching, '_restore_natural_prefix',
                                              return_value=(r_b, mandate_bindings())):
                                b_meta = op_branching.run_collect_branch(part_stub, 1, bdir, task)
                            ledger.dump(bdir/'result.json', dict(
                                job=key, kind=op_branching.GAME_BRANCH, branch=b_meta, seconds=.1))
                            meta_v, _ = op_branching.verify_collect_branch(part_stub, 1, pm, bdir)
                            branches_by_key[(p_idx, c_idx)] = meta_v

                    att_dir = tdir/'attempt'
                    att_dir.mkdir()
                    op_branching.assemble_collect_attempt(
                        part_stub, 1, att_dir, parent_dir, probes_by_idx, branches_by_key, total_seconds=.5)
                    stage = att_dir/'study'
                    gdir = stage/'reference/train/games'/key
                    assembled_ev = archive.read(gdir/'evidence.json.gz')
                    assembled_rec = archive.read(gdir/'recording.json.gz')
                    assembled_sum = archive.read(gdir/'summary.json.gz')
                    self.assertEqual(loop_digest(assembled_ev), loop_digest(ref['evidence']))
                    self.assertEqual(loop_digest(assembled_rec), loop_digest(ref['inputs']))
                    self.assertEqual(assembled_sum['probes'], ref['summary']['probes'])
                    self.assertEqual(assembled_sum['evidence'], ref['summary']['evidence'])
                    self.assertEqual(assembled_sum['probes'][0]['status'], expected_status)

    def test_real_45s_replay_parent_exact_contract_and_reverse_three_arm_parity_both_producers(self):
        """Real AOE2_sim 45s timeout recording: reverse 3-arm parity + exhaustive replay parent tamper rejection (52e5426e & current)."""
        old = self.root/'old-52e'
        git = ['git', '-C', str(old)]
        git_env = dict(self.env, GIT_CONFIG_GLOBAL=os.devnull)
        made = subprocess.run(['git', 'clone', '-q', '-s', '-n', str(ROOT), str(old)],
                              env=git_env, capture_output=True)
        if made.returncode or subprocess.run([*git, 'cat-file', '-e', EARLIER],
                                             env=git_env, capture_output=True).returncode:
            self.skipTest('the earlier revision is not in this clone')
        for step in (['sparse-checkout', 'set', 'training', 'tools', 'experiments'],
                     ['checkout', '-q', '--detach', EARLIER]):
            subprocess.run([*git, *step], env=git_env, check=True, capture_output=True)

        plan = json.loads((PLANS/'reference-pilot-v2.json').read_bytes())
        plan['cases'][0]['game']['limit_s'] = 45
        plan['settings']['probes'] = [30]
        plan['settings']['alternatives'] = 3
        plan['settings']['economy_s'] = 30
        plan_path = self.root/'short45-real.json'
        plan_path.write_text(json.dumps(plan), encoding='utf8')

        probe = r'''
import json, os, sys
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

root, prod_root, sim_dir, prof_dir, plan_file, work_dir, expect_v2 = sys.argv[1:8]
expect_v2 = expect_v2 == '1'
root, prod_root, work_dir = Path(root), Path(prod_root), Path(work_dir)

spec = spec_from_file_location('loop_open_parallel', root/'tools/loop_open_parallel.py')
cli = module_from_spec(spec)
spec.loader.exec_module(cli)
pkg = cli.package()
from open_parallel import ledger

prod = pkg.source.Source(prod_root)
# Bypass git-clone strict check only if outer env differs; real simulator a4d23fc2 runs unmodified.
import training.loop.engines as eng
eng.checkout = lambda *_: None

data_root = work_dir/'data'
data_root.mkdir(parents=True)
common = ['--plan', plan_file, '--engine', sim_dir, '--profile', prof_dir, '--data-root', str(data_root)]
prod.pilot.main(['freeze', *common])
prod.pilot.main(['collect', *common, '--upto', '1'])

base = prod.base(data_root)
part = pkg.source.Part(prod, base, plan=plan_file, engine=sim_dir, profile=prof_dir)
s = part.summary(1)
assert s['status'] == 'timeout' and s['ending'] == 'timeout', s
assert s['subject']['target'] == 'unresolved'
ev = prod.archive.read(part.home/part.folder(1)/'evidence.json.gz', s['evidence'])
branched = [p for p in ev['probes'] if p['status'] == 'branched']
assert len(branched) == 1 and len(branched[0]['choices']) == 3
assert all(r['target'] == 'unresolved' and r['execution']['ending'] == 'timeout' for r in ev['branches'][0])

# 1. Collect-side reverse 3-arm parity & parent snapshot invariance on exact same 45s real game.
c_par = work_dir/'c_par'
c_par.mkdir()
c_done = pkg.branching.run_collect_parent(part, 1, c_par)
assert c_done['status'] == 'ok' and c_done['branched_count'] == 1
pm = pkg.branching.verify_probe_ready(part, 1, c_par/'probes/probe-000.ready.json', c_par)
snap_before = ledger.describe(Path(pm['path']))
c_branches = {}
for c_idx in reversed(range(len(pm['choices']))):
    bdir = work_dir/f'c_br_{c_idx}'
    bdir.mkdir()
    btask = dict(
        probe_idx=0, choice_idx=c_idx, action=pm['choices'][c_idx],
        probe_root=pm['probe_root'], probe_file=pm['path'], probe_desc=pm['desc'],
        start_sha256=pm['start_sha256'], tick=pm['tick'],
        tape_frames=pm['tape_frames'], preview_digest=pm['preview_digest'],
    )
    bmeta = pkg.branching.run_collect_branch(part, 1, bdir, btask)
    ledger.dump(bdir/'result.json', dict(job=part.keys[0], kind=pkg.branching.GAME_BRANCH, branch=bmeta, seconds=0.1))
    meta_v, _ = pkg.branching.verify_collect_branch(part, 1, pm, bdir)
    c_branches[(0, c_idx)] = meta_v
assert ledger.describe(Path(pm['path'])) == snap_before, 'parent probe snapshot mutated'
c_att = work_dir/'c_att'
c_att.mkdir()
pkg.branching.assemble_collect_attempt(part, 1, c_att, c_par, {0: pm}, c_branches, total_seconds=0.5)
for fname in pkg.source.FILES:
    orig_f = part.home/part.folder(1)/fname
    new_f = c_att/'study'/part.folder(1)/fname
    assert ledger.describe(orig_f) == ledger.describe(new_f), f'collect mismatch on {fname}'

# 2. Replay positive control: original proof.prove + reverse 3-arm run_replay_branch -> exact match.
orig_prove = prod.proof.prove(part.home/'reference'/part.jobs[0]['split'], part.pool(), s,
                              branches=True, options=part.options(part.jobs[0]['split']))
wanted_proof = part.proof(1, pkg.source.FORKS)
if not expect_v2:
    assert orig_prove == wanted_proof
else:
    assert wanted_proof['schema'] == 'ab.loop.replay-proof.v2'
    assert all(prod.digest(wanted_proof[k]) == prod.digest(v) for k, v in orig_prove.items())

plan_br = pkg.branching.plan_replay_branches(part, 1)
source_files, schedule_desc, probe_plan = plan_br['source_files'], plan_br['schedule_desc'], plan_br['probes']
par_dir = work_dir/'r_par'
par_dir.mkdir()
pkg.branching.run_replay_parent(part, 1, par_dir, dict(
    source_files=source_files, schedule_desc=schedule_desc, probe_count=len(probe_plan)))
r_branches = {}
for c_idx in reversed(range(len(probe_plan[0]['choices']))):
    bdir = work_dir/f'r_br_{c_idx}'
    bdir.mkdir()
    rtask = dict(
        probe_idx=0, choice_idx=c_idx, action=probe_plan[0]['choices'][c_idx],
        start_sha256=probe_plan[0]['start_sha256'], tick=probe_plan[0]['tick'],
        tape_frames=probe_plan[0]['tape_frames'],
        source_files=source_files, schedule_desc=schedule_desc,
    )
    bmeta = pkg.branching.run_replay_branch(part, 1, bdir, rtask)
    ledger.dump(bdir/'result.json', dict(job=part.keys[0], kind=pkg.branching.FORKS_BRANCH, branch=bmeta, seconds=0.1))
    r_branches[(0, c_idx)] = dict(bmeta, run_dir=str(bdir))

att_ok = work_dir/'att_ok'
att_ok.mkdir()
pkg.branching.assemble_replay_attempt(
    part, 1, att_ok, par_dir, probe_plan, r_branches, source_files, schedule_desc)
ok_path = att_ok/'study'/part.proof_path(1, pkg.source.FORKS)
ok_proof = prod.archive.read(ok_path)
assert prod.digest(ok_proof) == prod.digest(wanted_proof) and ok_proof == wanted_proof
assert part.proved(1, pkg.source.FORKS, att_ok/'study')
if not expect_v2:
    ref_p = work_dir/'orig_proof.json.gz'
    prod.archive.write(ref_p, orig_prove)
    assert ledger.describe(ok_path) == ledger.describe(ref_p)
else:
    assert prod.proofs.problem(att_ok/'study', part.frozen, part.order, part.jobs[0], s,
                               pkg.source.FORKS, lambda: ev) is None

# 3. Exhaustive tamper matrix on re-sealed parent.json.gz + updated parent.done.json descriptor digest
#    (original recording, forks and source identity unchanged).
orig_pdoc = prod.archive.read(par_dir/'parent.json.gz')
core_keys = sorted(orig_pdoc['found'].keys())
cases = [
    ('drop_snapshot', lambda d, dn: d['found'].pop('snapshot'), 'snapshot'),
    ('only_two_fields',
     lambda d, dn: d.__setitem__('found', {k: d['found'][k] for k in ('branches', 'probes')}),
     'snapshot'),
]
for k in core_keys:
    if k != 'snapshot':
        cases.append((f'drop_{k}', lambda d, dn, k=k: d['found'].pop(k), k))
muts = dict(
    summary='0'*64,
    match='0'*64,
    snapshot='0'*64,
    ending='conquest',        # must never forge natural win on a real timeout game
    frames=orig_pdoc['found']['frames'] + 1,
    decisions=orig_pdoc['found']['decisions'] + 1,
    probes=orig_pdoc['found']['probes'] + 1,
    forks=1,
    branches=True,
)
assert set(muts) == set(core_keys)
for k, val in muts.items():
    cases.append((f'mutate_{k}', lambda d, dn, k=k, v=val: d['found'].__setitem__(k, v), k))
cases.extend([
    ('bool_as_int_branches', lambda d, dn: d['found'].__setitem__('branches', 0), 'branches'),
    ('bool_as_int_forks', lambda d, dn: d['found'].__setitem__('forks', False), 'forks'),
    ('extra_field', lambda d, dn: d['found'].__setitem__('extra', 'ambiguous'), 'extra'),
    ('extra_none_field', lambda d, dn: d['found'].__setitem__('note', None), 'note'),
    ('premature_v2_schema', lambda d, dn: d['found'].__setitem__('schema', 'ab.loop.replay-proof.v2'), 'schema'),
    ('premature_v2_groups', lambda d, dn: d['found'].__setitem__('groups', []), 'groups'),
    ('empty_found', lambda d, dn: d.__setitem__('found', {}), 'snapshot'),
    ('non_dict_found_list', lambda d, dn: d.__setitem__('found', ['bad']), 'replay parent content mismatch'),
    ('non_dict_found_none', lambda d, dn: d.__setitem__('found', None), 'replay parent content mismatch'),
    ('extra_outer_doc_key', lambda d, dn: d.__setitem__('ambiguous', 1), 'replay parent content mismatch'),
    ('extra_done_key', lambda d, dn: dn.__setitem__('ambiguous', 1), 'malformed replay parent record'),
])

rejected = []
for idx_c, (label, mut_fn, expect_sub) in enumerate(cases):
    pdir = work_dir/f'tpar_{idx_c}_{label}'
    pdir.mkdir()
    pdoc = prod.archive.read(par_dir/'parent.json.gz')
    done = ledger.load(par_dir/'parent.done.json')
    mut_fn(pdoc, done)
    prod.archive.write(pdir/'parent.json.gz', pdoc)
    done['desc'] = ledger.describe(pdir/'parent.json.gz')
    ledger.dump(pdir/'parent.done.json', done)

    # Both verify_replay_parent AND assemble_replay_attempt MUST reject!
    try:
        pkg.branching.verify_replay_parent(part, 1, pdir, source_files, schedule_desc, len(probe_plan))
        raise AssertionError(f'{label}: verify_replay_parent unexpectedly accepted')
    except ValueError as e:
        assert expect_sub in str(e), (label, expect_sub, str(e))

    adir = work_dir/f'tatt_{idx_c}_{label}'
    adir.mkdir()
    try:
        pkg.branching.assemble_replay_attempt(
            part, 1, adir, pdir, probe_plan, r_branches, source_files, schedule_desc)
        raise AssertionError(f'{label}: assemble_replay_attempt unexpectedly accepted')
    except ValueError as e:
        assert expect_sub in str(e), (label, expect_sub, str(e))
    assert not (adir/'study').exists() and not (adir/'result.json').exists(), label
    assert not (part.home/'pilot/replayed-forks').exists(), label
    assert not part.proved(1, pkg.source.FORKS), label
    rejected.append(label)

print(json.dumps(dict(
    producer=prod_root.name, expect_v2=expect_v2, ending=s['ending'],
    choices=branched[0]['choices'], core_keys=core_keys, rejected_count=len(rejected),
)))
'''
        for label, prod_root, expect_v2 in (('52e5426e', old, '0'), ('current', ROOT, '1')):
            with self.subTest(producer=label):
                wdir = self.root/f'real45-{label}'
                wdir.mkdir()
                clean_env = {k: v for k, v in self.env.items() if not k.startswith('GIT_')}
                r = subprocess.run(
                    [sys.executable, '-B', '-c', probe, str(ROOT), str(prod_root), self.engine,
                     str(self.root), str(plan_path), str(wdir), expect_v2],
                    env=clean_env, capture_output=True, text=True, timeout=180)
                self.assertEqual(r.returncode, 0, f'{label}:\n{r.stderr[-3000:]}')
                res = json.loads(r.stdout.splitlines()[-1])
                self.assertEqual(res['ending'], 'timeout')
                self.assertEqual(len(res['choices']), 3)
                self.assertGreaterEqual(res['rejected_count'], 29)
        self.assertEqual(subprocess.run([*git, 'status', '--porcelain', '--ignored'],
                                        env=git_env, capture_output=True).stdout, b'')

    def test_real_short_late_refund_refusal_positive_control_and_parent_snapshot_invariance(self):
        """Real AOE2_sim late refund (window stop tick 2, cancel tick 4) refuses refunded group; unrefunded control stays comparable."""
        from types import SimpleNamespace
        import loop_cases
        import loop_refunds
        from training.loop import games as loop_games
        from training.loop.protocol import digest as loop_digest
        from training.loop.runner import Binding, Runner
        from open_parallel import branching as op_branching

        producer = code.source.Source(ROOT)
        for case_name, cancel_tick, expected_status in (('late_refund', 4, 'refused'), ('unrefunded_control', None, 'comparable')):
            with self.subTest(case=case_name):
                key_bind = loop_digest(['house-late', cancel_tick, 6])
                bindings = {key_bind: Binding(key_bind, lambda c=cancel_tick: loop_refunds.House(c, 6))}

                def make_run():
                    return Runner(
                        loop_refunds.scene(),
                        {1: dict(kind='base', scope='period', bottom=key_bind), 2: dict(kind='hold')},
                        mode='scenario', seed=81, family='house', salt='test', source='sim',
                        interval=1, period=1, engine=loop_cases.ENGINE, bindings=bindings,
                    )

                r_ref = make_run()
                job = dict(seat=1, against=2, family=r_ref.family, seed=r_ref.seed, split=r_ref.partition,
                           salt=r_ref.salt, reverse=False, stage='reference',
                           opponent='hold', subject='base', actors=['base', 'hold'],
                           pair=loop_digest('pair'), case=dict(name='house', lineup=['@', '?'], game={}))
                pool_obj = SimpleNamespace(engine=r_ref.engine, identity=loop_digest('pool'), entries={})
                opts = dict(tasks=('q',), probes=(0,), alternatives=2, period=1, stream=0,
                            rules=None, book=None, source='sim', gamma=1., lam=.95,
                            economy_s=30, screen_probe=False)
                with patch.object(loop_games, 'setup', return_value=(r_ref, bindings)):
                    ref = loop_games.play(pool_obj, job, **opts)
                self.assertEqual(ref['summary']['probes'][0]['status'], 'branched')
                self.assertEqual(ref['summary']['probes'][0]['comparison']['status'], expected_status)
                self.assertTrue(all(r['execution']['stop'] == 2 for r in ref['evidence']['branches'][0]))
                if expected_status == 'refused':
                    choices = ref['summary']['probes'][0]['choices']
                    self.assertEqual(len(choices), 2)
                    self.assertEqual(ref['summary']['probes'][0]['comparison']['refused'],
                                     {str(a): 'refunded-payment' for a in choices})
                else:
                    self.assertEqual(ref['summary']['probes'][0]['comparison']['refused'], {})

                with TemporaryDirectory() as td:
                    tdir = Path(td)
                    jkey = loop_digest(job)
                    part_stub = SimpleNamespace(
                        source=producer, jobs=[job], keys=[jkey], frozen=dict(pool=pool_obj.identity),
                        pool=lambda p=pool_obj: p, options=lambda _s, o=opts: o,
                        binding=lambda: dict(study=loop_digest('s'), code=dict(loop='a', siege='b', sim='c')),
                        schedule=lambda _s: dict(jobs=[job], pool=pool_obj.identity, entries={},
                                                 engine=pool_obj.engine, settings=opts),
                        prepare_stage=lambda stage: stage.mkdir(parents=True, exist_ok=True),
                        folder=lambda _pos: Path('reference/train/games')/jkey,
                    )
                    parent_dir = tdir/'parent'
                    r_par = make_run()
                    snap_start = r_par.snapshot()['sha256']
                    with patch.object(loop_games, 'setup', return_value=(r_par, bindings)):
                        done = op_branching.run_collect_parent(part_stub, 1, parent_dir)
                    self.assertEqual((done['status'], done['branched_count']), ('ok', 1))
                    pm = op_branching.verify_probe_ready(part_stub, 1, parent_dir/'probes/probe-000.ready.json', parent_dir)
                    self.assertEqual(pm['start_sha256'], snap_start)
                    probe_desc_before = ledger.describe(Path(pm['path']))
                    branches_by_key = {}
                    for c_idx in reversed(range(len(pm['choices']))):
                        bdir = tdir/f'b-0-{c_idx}'
                        bdir.mkdir(parents=True)
                        btask = dict(
                            kind=op_branching.GAME_BRANCH, position=1, job=jkey, probe_idx=0,
                            choice_idx=c_idx, action=pm['choices'][c_idx], probe_root=pm['probe_root'],
                            probe_file=pm['path'], probe_desc=pm['desc'],
                            start_sha256=pm['start_sha256'], tick=pm['tick'],
                            tape_frames=pm['tape_frames'], preview_digest=pm['preview_digest'],
                        )
                        with patch.object(op_branching, '_restore_natural_prefix',
                                          return_value=(make_run(), bindings)):
                            b_meta = op_branching.run_collect_branch(part_stub, 1, bdir, btask)
                        ledger.dump(bdir/'result.json', dict(
                            job=jkey, kind=op_branching.GAME_BRANCH, branch=b_meta, seconds=.1))
                        meta_v, _ = op_branching.verify_collect_branch(part_stub, 1, pm, bdir)
                        branches_by_key[(0, c_idx)] = meta_v
                    self.assertEqual(ledger.describe(Path(pm['path'])), probe_desc_before)

                    att_dir = tdir/'attempt'
                    att_dir.mkdir()
                    op_branching.assemble_collect_attempt(
                        part_stub, 1, att_dir, parent_dir, {0: pm}, branches_by_key, total_seconds=.5)
                    gdir = att_dir/'study/reference/train/games'/jkey
                    assembled_ev = archive.read(gdir/'evidence.json.gz')
                    assembled_rec = archive.read(gdir/'recording.json.gz')
                    assembled_sum = archive.read(gdir/'summary.json.gz')
                    self.assertEqual(loop_digest(assembled_ev), loop_digest(ref['evidence']))
                    self.assertEqual(loop_digest(assembled_rec), loop_digest(ref['inputs']))
                    self.assertEqual(assembled_sum['probes'], ref['summary']['probes'])
                    self.assertEqual(assembled_sum['evidence'], ref['summary']['evidence'])
                    self.assertEqual(assembled_sum['probes'][0]['comparison']['status'], expected_status)


if __name__ == '__main__':
    unittest.main()
