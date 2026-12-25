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
    CACHE = dict(PYTHONPYCACHEPREFIX=temp.name)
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


if __name__ == '__main__':
    unittest.main()
