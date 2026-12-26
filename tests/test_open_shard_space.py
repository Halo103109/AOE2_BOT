"""An import on a disk that is, or becomes, too small: what it asks for, when it stops and what it leaves.

The games are real: 60 s of the unmodified AOE2_sim a4d23fc2, collected by the real commands. Only the readings of
the file system are decreed. small_disk in parallel_host.py takes every block and inode that the import really
writes off a decreed rest, and a fault makes one real call fail. No real disk is ever filled.
These are the author's own tests. They show the guard, not the speed or the size of long games.
"""
from __future__ import annotations

from argparse import Namespace
import errno
import json
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests import test_open_shard as base
from tests.loop_cases import SIM
from tests.test_open_study import ROOT, small
from training.loop import archive

code = base.code
from open_parallel import coordinator, guard, ledger, shard, space  # noqa: E402

GIB, MIB = guard.GIB, 1 << 20
RESERVE = 5*GIB                                 # the ordinary --disk-gib, never lowered here
FLOOR = coordinator.INODE_RESERVE
DESK, HOME = 'training/rl-loop-parallel/open-reference*/', 'training/rl-loop/open-reference*/'
_PACK = {}


def setUpModule():
    base.setUpModule()


def pack():
    """One root with a formal study of real 60 s games, and the pack of its two games of train."""
    if _PACK:
        return _PACK['made']
    temp = TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    root = Path(temp.name).resolve()
    engine, profile = str(base.engines.package().parent), root/'profile'
    profile.mkdir()
    base.siege_profile(profile)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')} | dict(base.CACHE, PYTHONPATH=engine)
    s = small(1)
    s['common']['learner']['min_families'] = 1
    s['matrix']['cells'][0].update(limit_s=60, probes=[30])
    s['matrix']['rules'] = dict(max_unresolved=1.0, min_outcome_families=0, max_undecided=0.0, min_contrast_families=1)
    for stage in (s['matrix'], s['formal']):
        stage['families'].update(train=1, dev=1, calibration=1)
        stage['policy']['families_per_update'] = 1
    s['formal']['fork_proof_families'] = dict(train=1, dev=1)
    (root/'sheets').mkdir()
    sheet = root/'sheets/open-study-space.json'
    sheet.write_text(json.dumps(s), encoding='utf8')
    world = root/'world.json'
    world.write_text(json.dumps(dict(sheets=str(sheet.parent), producer=str(ROOT), real_sim=True)))
    common = ['--sheet', str(sheet), '--engine', engine, '--profile', str(profile), '--data-root', str(root/'auth')]
    cell = s['matrix']['cells'][0]['name']
    for args in (['freeze'], ['collect', '--part', cell], ['replay', '--part', cell, '--branches'],
                 ['freeze', '--part', 'formal']):
        base._run_host(world, env, 'original', *args, *common)
    exp, _ = base._run_host(world, env, 'parallel', 'shard-export', '--part', 'formal', *common, *base.FEW,
                            '--split', 'train', '--output', root/'task')
    res, _ = base._run_host(world, env, 'parallel', 'shard-run', '--shard', root/'task', '--seal', exp['task_seal'],
                            '--engine', engine, '--profile', profile, '--work-dir', root/'work',
                            '--output', root/'result', *base.FEW)
    assert exp['positions'] == [1, 2] and res['played'] == [1, 2]
    _PACK['made'] = Namespace(root=root, env=env, sheet=sheet, engine=engine, profile=profile, seal=res['result_seal'],
                              shard=exp['shard_id'], tar=ledger.load(root/'result/result.json')['body']['tar'])
    return _PACK['made']


class SpaceCase(unittest.TestCase):
    def setUp(self):
        if base.engines.kernel() in base.engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        self.p = pack()
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.auth = self.root/'auth'
        self.fresh()

    def fresh(self):
        shutil.rmtree(self.auth, ignore_errors=True)
        shutil.copytree(self.p.root/'auth', self.auth)
        self.clean = self.research()

    @property
    def home(self):
        return next(self.auth.glob(HOME))

    @property
    def desk(self):
        return next(self.auth.glob(DESK))

    def research(self):
        """Every byte that makes the study or an attempt."""
        return {p.relative_to(self.auth).as_posix(): p.read_bytes() for folder in (self.home, self.desk/'attempts')
                for p in sorted(folder.rglob('*')) if p.is_file()}

    def bring(self, *extra, disk=None, faults=(), code=0, result=None, **world):
        low = self.root/'low.json'
        low.unlink(missing_ok=True)
        decreed = dict(sheets=str(self.p.sheet.parent), producer=str(ROOT), real_sim=True, faults=list(faults), **world)
        if disk is not None:
            decreed['small_disk'] = dict(root=str(self.auth), low=str(low), **disk)
        path = self.root/'world.json'
        path.write_text(json.dumps(decreed))
        out, self.said = base._run_host(
            path, self.p.env, 'parallel', 'shard-import', '--part', 'formal', '--sheet', self.p.sheet,
            '--data-root', self.auth, '--engine', self.p.engine, '--profile', self.p.profile,
            '--worker-gib', '.15', '--reserve-gib', '.05', '--result', result or self.p.root/'result',
            '--seal', self.p.seal, *extra, code=code)
        self.low = json.loads(low.read_text()) if low.exists() else None
        return out

    def events(self, name):
        return [r for r in ledger.events(self.desk)[0] if r['event'] == name]

    def record(self):
        return ledger.load(self.desk/shard.SHARDS_DIR/f'{self.p.shard}.json')['body']

    def no_temporary_left(self):
        self.assertEqual([p.name for p in (self.desk/'helpers').glob('*')], [])
        self.assertEqual([p for folder in (self.home, self.desk) for p in folder.rglob('.*')], [])

    def paused(self, out, why, *, replayed, lease='open'):
        """It stopped for this reason, kept its lease and left nothing half done."""
        left = [p for p in (1, 2) if p not in replayed]
        self.assertEqual((out['status'], out['stopped'], out['lease'], self.record()['state']),
                         ('paused', why, lease, lease))
        self.assertEqual((out['paused']['replayed'], out['paused']['remaining']), (replayed, left))
        self.no_temporary_left()
        if lease == 'open':
            self.assertEqual((self.research(), out['published'], out['changed']), (self.clean, [], False))
        self.assertEqual(self.events('shard_refused'), [])

    def finishes(self, *, reused):
        """The same command with the same pack goes on, and every game was replayed no more often than needed."""
        done = self.bring()
        self.assertEqual((done['status'], done['verified_replay']['reused'], self.record()['state']),
                         ('imported', reused, 'imported'))
        self.assertEqual((self.record()['published'], self.record()['published_parent_proofs']
                          + self.record()['published_proofs']), ([1, 2], [1, 2]))
        self.assertTrue((self.home/'reference/train/counts.json.gz').is_file())
        self.no_temporary_left()
        return done


@SIM
class BatchParityTests(SpaceCase):
    """Dot only. Real 60-second recordings, two prior games and proofs, two independent authorities."""
    def test_two_singles_and_one_batch(self):
        self.finishes(reused=[])
        single = self.root/'single'
        shutil.copytree(self.auth, single)
        world = self.root/'real.json'
        ledger.dump(world, dict(sheets=str(self.p.sheet.parent), producer=str(ROOT), real_sim=True))
        common = ['--engine', self.p.engine, '--profile', self.p.profile, *base.FEW]

        def call(root, command, *args):
            study = [] if command == 'shard-run' else ['--data-root', root]
            out, log = base._run_host(world, self.p.env, 'parallel', command, '--sheet', self.p.sheet,
                                      *common, *study, *args)
            if study:
                self.assertEqual(log.count('"stage": "shard-history"'), 1)
            if command.endswith('-batch'):
                self.assertEqual(log.count('"stage": "shard-init"'), 1)
                self.assertEqual((out['history']['recorded'], out['history']['proofs']), (2, 2))
            return out

        manifest = self.root/'batch.json'
        ledger.dump(manifest, [dict(output=str(self.root/f'b-{p}'), positions=[p]) for p in (3, 4)])
        batch = call(self.auth, 'shard-export-batch', '--manifest', manifest)
        incoming = []
        for p, spec in zip((3, 4), batch['packs'], strict=True):
            first = call(single, 'shard-export', '--positions', p, '--output', self.root/f's-{p}')
            for key in ('tasks', 'shard_id', 'positions', 'require_fork_replay', 'registration'):
                self.assertEqual(first[key], spec[key])
            self.assertEqual((Path(first['output'])/shard.TASK_TAR).read_bytes(),
                             (Path(spec['output'])/shard.TASK_TAR).read_bytes())
            pair = []
            for task in (first, spec):
                folder = Path(task['output'])
                result = call(None, 'shard-run', '--shard', folder, '--seal', task['task_seal'],
                              '--output', str(folder)+'-out', '--work-dir', str(folder)+'-work')
                self.assertEqual(result['played'], [p])
                pair.append(dict(result=result['output'], seal=result['result_seal']))
            # Raw recordings, evidence, payments, summaries and supplied fork proofs.
            self.assertEqual(*(ledger.describe(Path(r['result'])/shard.RESULT_TAR) for r in pair))
            incoming.append(pair)

        for old, _ in reversed(incoming):
            call(single, 'shard-import', '--result', old['result'], '--seal', old['seal'])
        ledger.dump(manifest, [new for _, new in reversed(incoming)])
        done = call(self.auth, 'shard-import-batch', '--manifest', manifest)
        self.assertEqual(done['ready'], [3, 4])
        self.assertEqual([p['published'] for p in done['packs']], [[], [3, 4]])
        self.assertEqual([p['verified_replay']['with_forks'] for p in done['packs']], [[4], [3]])
        self.assertEqual([p['verified_replay']['reused'] for p in done['packs']], [[], []])
        self.assertEqual(done['packs'][1]['closed_splits'], ['dev'])
        self.assertTrue(code.report.compare(archive, self.home, next(single.glob(HOME)))['identical'])


@SIM
class FirstLookTests(SpaceCase):
    def test_the_whole_footprint_is_asked_for_before_the_first_byte(self):
        """A little more than the reserve and the archive is not enough. Exactly the bill is."""
        members = self.p.tar['members']
        real = sum(-(-m['size']//4096)*4096 for m in members)
        out = self.bring(disk=dict(bytes=RESERVE+self.p.tar['size']+4096), code=75)
        self.paused(out, 'low-disk', replayed=[])
        need = out['paused']['disk']
        self.assertGreater(need['needed_bytes'], real+2*(8192+4096))    # with the copies of the frozen protocol and order
        self.assertGreater(need['needed_inodes'], len(members))
        self.assertEqual((need['reserve_bytes'], need['reserve_inodes']), (RESERVE, FLOOR))
        enough = dict(bytes=RESERVE+need['needed_bytes'], inodes=FLOOR+need['needed_inodes'])
        for name, why in (('bytes', 'low-disk'), ('inodes', 'low-inodes')):
            self.paused(self.bring(disk=dict(enough, **{name: enough[name]-1}), code=75), why, replayed=[])
        self.assertEqual((self.events('verify_started'), self.record()['paused']['times']), ([], 3))
        self.assertEqual(self.bring(disk=enough)['status'], 'imported')
        self.assertEqual(self.record()['published'], [1, 2])
        # What was really written stayed inside the bill the whole time.
        self.assertGreaterEqual(self.low[0], RESERVE)
        self.assertGreaterEqual(self.low[1], FLOOR)
        self.no_temporary_left()


class Shrinking(SpaceCase):
    ROOMY = dict(bytes=RESERVE+50*MIB, inodes=FLOOR+5000)

    def drop(self, when, **taken):
        return dict(self.ROOMY, drops=[dict(when=when, **(taken or dict(bytes=60*MIB)))])


@SIM
class ShrinkingWhileUnpackingTests(Shrinking):
    def test_other_programs_take_the_disk_while_the_pack_is_unpacked_or_staged(self):
        for when, taken, why in (
                (DESK+'helpers/*/extracted/**/evidence.json.gz', dict(bytes=60*MIB), 'low-disk'),
                (DESK+'helpers/*/extracted/**/recording.json.gz', dict(inodes=5000), 'low-inodes'),
                (DESK+'helpers/*/stages/*/study/protocol.json.gz', dict(bytes=60*MIB), 'low-disk')):
            with self.subTest(when, why=why):
                self.paused(self.bring(disk=self.drop(when, **taken), code=75), why, replayed=[])
        self.assertEqual(self.events('verify_started'), [])

    def test_a_full_disk_or_a_signal_while_unpacking_then_the_same_lease_goes_on(self):
        before = self.record()
        for at, why in ((dict(op='fsync', match='*/extracted/*/recording*', errno=errno.ENOSPC), 'no-space'),
                        (dict(op='fsync', match='*/stages/*', errno=errno.EDQUOT), 'no-space'),
                        (dict(op='fsync', match='*/extracted/*/evidence*', signal=signal.SIGTERM), 'signal')):
            with self.subTest(at['match'], why=why):
                self.paused(self.bring(faults=[at], code=75), why, replayed=[])
        self.assertEqual({k: self.record()[k] for k in ('task_seal', 'created_at', 'expires_at', 'state')},
                         {k: before[k] for k in ('task_seal', 'created_at', 'expires_at', 'state')})
        self.finishes(reused=[])


@SIM
class ShrinkingBeforeCommitTests(Shrinking):
    def test_nothing_of_a_verified_pack_stays_when_the_room_goes_before_it_is_published(self):
        """The replays are done and kept. The attempts that were already made are taken back."""
        self.paused(self.bring(disk=self.drop(DESK+'helpers/*/proof_stages/**/*.json.gz'), code=75),
                    'low-disk', replayed=[1, 2])
        for kwargs, why in (
                (dict(disk=self.drop(DESK+'attempts/game-0002*')), 'low-disk'),
                (dict(faults=[dict(op='link', match='*/attempts/*/recording.json.gz', skip=1, errno=errno.ENOSPC)]), 'no-space'),
                (dict(faults=[dict(op='fsync', match='*/proof_stages/*', signal=signal.SIGTERM)]), 'signal')):
            with self.subTest(why, **{k: str(v) for k, v in kwargs.items()}):
                self.paused(self.bring(**kwargs, code=75), why, replayed=[1, 2])
        self.assertEqual((self.events('staged'), len(self.events('verify_started'))), ([], 2))
        self.finishes(reused=[1, 2])


@SIM
class ShrinkingWhilePublishingTests(Shrinking):
    def test_a_published_game_stays_and_the_next_call_publishes_only_the_rest(self):
        out = self.bring(disk=self.drop(HOME+'reference/train/games/*/summary.json.gz'), code=75)
        self.paused(out, 'low-disk', replayed=[1, 2], lease='staging')
        self.assertEqual((out['published'], out['published_parent_proofs']+out['published_proofs'], out['changed']),
                         ([1], [1], True))
        first = self.research()
        # The disk is full between two files of the last game. Without a summary that game does not exist yet.
        study = '*/rl-loop/*/reference/train/'
        out = self.bring(faults=[dict(op='link', match=study+'games/*/recording.json.gz', errno=errno.ENOSPC)], code=75)
        self.paused(out, 'no-space', replayed=[1, 2], lease='staging')
        self.assertEqual((out['published'], out['paused']['placed']['published']), ([], [1]))
        self.assertEqual(len(list(self.home.glob('reference/train/games/*/summary.json.gz'))), 1)
        # It goes in, but the datasets of the partition find no room.
        out = self.bring(faults=[dict(op='fsync', match=study+'.partial-*', errno=errno.ENOSPC)], code=75)
        self.paused(out, 'no-space', replayed=[1, 2], lease='staging')
        self.assertEqual((out['published'], out['paused']['placed']['published']), ([2], [1, 2]))
        self.finishes(reused=[1, 2])
        self.assertEqual({k: v for k, v in self.research().items() if k in first and k.startswith('training/rl-loop/')},
                         {k: v for k, v in first.items() if k.startswith('training/rl-loop/')})
        self.assertEqual([r['position'] for r in self.events('verify_done')], [1, 2])


@SIM
class ReceiptTests(SpaceCase):
    def test_a_pause_calls_only_proven_games_replayed(self):
        """Its own sound note counts. A damaged, a foreign and a rewritten one do not, and the game is played again."""
        broken = [dict(op='fsync', match='*/proof_stages/*', errno=errno.ENOSPC)]
        self.paused(self.bring(faults=broken, code=75), 'no-space', replayed=[1, 2])
        notes = {int(p.stem): p for p in (self.desk/shard.RECEIPTS_DIR).rglob('*.json')}
        sound = {pos: p.read_bytes() for pos, p in notes.items()}
        protocol = code.source.Source(ROOT).protocol
        body = ledger.load(notes[2])['body']

        def rewritten(**facts):
            shard._dump_sealed(notes[2], protocol, dict(body, **facts))
        cases = dict(
            damaged=lambda: notes[2].write_bytes(sound[2][:-40]),
            foreign=lambda: rewritten(replay=dict(body['replay'], run='20260101T000000Z-1')),
            other_code=lambda: rewritten(verifier='0'*64),
            other_proof=lambda: rewritten(proof_digest='0'*64),
            other_game=lambda: notes[2].write_bytes(sound[1]))
        for name, spoil in cases.items():
            with self.subTest(name):
                spoil()
                out = self.bring(memory_bytes=0, code=75)
                self.paused(out, 'low-memory', replayed=[1])
                self.assertEqual(out['paused']['doubtful'], [2])
        # With both notes sound no replay is due, so only the disk counts.
        notes[2].write_bytes(sound[2])
        out = self.bring(memory_bytes=0, disk=dict(bytes=RESERVE), code=75)
        self.paused(out, 'low-disk', replayed=[1, 2])
        cases['foreign']()
        self.finishes(reused=[1])
        self.assertEqual([r['position'] for r in self.events('verify_done')], [1, 2, 2])


class BillTests(unittest.TestCase):
    """No games: prices, readings and the small promises of the journal."""

    def test_prices_count_blocks_folders_and_no_archive(self):
        costs = space.Costs(4096)
        self.assertEqual((costs.file(0).size, costs.file(1).size, costs.file(4097).size, costs.file(1).inodes),
                         (4096, 8192, 12288, 1))
        found = costs.unpack([dict(path='items/a/x', size=1), dict(path='items/a/y', size=5000)])
        self.assertEqual((found.size, found.inodes), (8192+12288+2*4096, 4))
        value = dict(a=list(range(3000)))
        with TemporaryDirectory() as folder:
            archive.write(Path(folder)/'x.json.gz', value)
            self.assertGreaterEqual(space.packed(value), os.path.getsize(Path(folder)/'x.json.gz'))

    def test_a_file_system_without_inode_numbers_is_no_shortage(self):
        host = coordinator.Coordinator.__new__(coordinator.Coordinator)
        host.__dict__.update(limits=Namespace(disk=0), part=Namespace(home=ROOT), peak=dict(disk_left=0, memory_left=0))
        for inodes, why in ((None, None), (FLOOR+7, None), (FLOOR+6, 'low-inodes')):
            with patch.object(coordinator, '_inodes_free', return_value=inodes):
                self.assertEqual(host._shortage(extra_inodes=7, replay=False), why)

    def test_a_full_disk_leaves_no_half_note_and_frees_the_lock(self):
        with TemporaryDirectory() as folder:
            home = Path(folder)/'rl-loop/study'
            home.mkdir(parents=True)
            desk = ledger.Desk(home.parent, home).open('r', {})
            ledger.dump(desk.folder/'note.json', 1)
            with patch.object(os, 'fsync', side_effect=OSError(errno.ENOSPC, 'full')):
                with self.assertRaises(OSError):
                    ledger.dump(desk.folder/'note.json', 2)
            self.assertEqual((ledger.load(desk.folder/'note.json'), list(desk.folder.glob('.pending*'))), (1, []))
            log = desk.log

            class Full:
                def close(self):
                    log.close()
                    raise OSError(errno.ENOSPC, 'full')
            desk.log = Full()
            desk.close()
            self.assertFalse(guard.held(desk.folder/'coordinator.lock'))


if __name__ == '__main__':
    unittest.main()
