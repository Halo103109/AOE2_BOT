"""Several workers and one coordinator must leave the study folder of the original one-process command.

The end-to-end classes run the real commands as processes in a world where only the clock runs, see
parallel_host.py. No match is simulated, so nothing here says anything about speed or about play. They need
AOE2_sim a4d23fc2 on PYTHONPATH. The classes are independent, run them side by side to save time.
"""
from argparse import Namespace
import fcntl
import gzip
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


if __name__ == '__main__':
    unittest.main()
