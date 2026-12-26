"""Offline cross-machine task sharding tests for frozen formal open studies.

Tests run real subprocesses via parallel_host.py on short real AOE2_sim a4d23fc2 games (real production,
real comparable Q-fork contrasts, organic formal `mode='full'` selection, real `proof.prove(..., branches=True)`).
Needs AOE2_sim a4d23fc2 on PYTHONPATH. Covers:
- Continuing a frozen formal study after its first 20 games across train/dev/calibration using two
  independent local roots/processes, out-of-order import, strict frozen publication order, real
  authoritative full-fork replay verification, byte-for-byte parity and identical formal quality/admission.
- Continuing a formal study whose diagnostic cell was recorded by the registered earlier producer 52e5426e.
- Disconnect/pause/worker-death/timeout resume on remote, authoritative lease expiry & revocation
  (zombie refusal), failed game attempt rules + --retry-failed, SIGKILL mid-import recovery, idempotent
  duplicate import, and overlap refusals across shards and local collect.
- Forgery & tamper refusals (forged Q fork with recomputed proof caught by real authoritative replay,
  swapped games, missing/extra/symlink/traversal/journal smuggling, wrong seals, conflicting duplicate
  shard_id, tampered historical bytes, missing/deleted events.jsonl, tampered registration/sealed schedule).
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
import unittest

from tests.loop_cases import SIM, siege_profile
from tests.test_open_study import ROOT, small
from training.loop import archive, engines
from training.loop.branches import attempt_record
from training.loop.protocol import digest, sealed
from training.open_data import proofs, sheet as sheets

HOST = ROOT/'tests/parallel_host.py'
_spec = spec_from_file_location('loop_open_parallel', ROOT/'tools/loop_open_parallel.py')
cli = module_from_spec(_spec)
_spec.loader.exec_module(cli)
code = cli.package()
from open_parallel import ledger, shard  # noqa: E402

EARLIER = next(iter(code.source.EARLIER))
FEW = ['--worker-gib', '.15', '--reserve-gib', '.05', '--disk-gib', '.2']
REAL_SHORT_END = 48
WARM = '''import sys; sys.path[:0] = sys.argv[1:]
import ctypes, runpy, sim.match, sim.session, training.loop.experiment, training.loop.proof, training.referee_data.tasks
cli = runpy.run_path(sys.argv[1]+'/tools/loop_open_parallel.py')
sys.dont_write_bytecode = False
cli['package']().source.Source()'''

_SHARED_FIXTURES = {}


def setUpModule():
    global CACHE
    temp = TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    CACHE = dict(PYTHONPYCACHEPREFIX=temp.name)
    subprocess.run([sys.executable, '-c', WARM, str(ROOT)], env=dict(os.environ, **CACHE), capture_output=True)


def _repack_result(result_dir, mutate_fn):
    """Unpack result.tar into a temp dir, run mutate_fn(extracted, body), repack and re-seal."""
    result_dir = Path(result_dir)
    body = ledger.load(result_dir/shard.RESULT_INDEX)['body']
    with TemporaryDirectory() as tmp:
        extracted = Path(tmp)/'x'
        extracted.mkdir()
        with tarfile.open(result_dir/shard.RESULT_TAR, 'r:') as tar:
            tar.extractall(extracted, filter='data')
        extra_tar_entries = mutate_fn(extracted, body)
        (result_dir/shard.RESULT_TAR).unlink()
        if extra_tar_entries is None:
            files_map = {p.relative_to(extracted).as_posix(): p
                         for p in extracted.rglob('*') if p.is_file()}
            body['tar'] = shard._pack_tar(result_dir/shard.RESULT_TAR, files_map)
        else:
            extra_tar_entries(result_dir/shard.RESULT_TAR, extracted, body)
        record = sealed(body)
        ledger.dump(result_dir/shard.RESULT_INDEX, record)
        return record['sha256']


def _run_host(world_path, env, who, stage, *args, code=0):
    cmd = [sys.executable, '-B', str(HOST), str(world_path), who, stage, *map(str, args)]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if code is not None and done.returncode != code:
        raise AssertionError(f'exit {done.returncode} != {code}\ncmd={cmd}\nstdout={done.stdout[-1500:]}\nstderr={done.stderr[-3000:]}')
    parsed = None
    if done.stdout.strip():
        parsed = json.loads(done.stdout if who == 'original' and stage in ('status', 'quality')
                            else done.stdout.splitlines()[-1])
    return parsed, done.stderr


def _get_shared_fixture(key, sheet_options):
    """Build and cache one frozen `mode='full'` formal study fixture per sheet configuration."""
    if key in _SHARED_FIXTURES:
        return _SHARED_FIXTURES[key]
    temp = TemporaryDirectory()
    unittest.addModuleCleanup(temp.cleanup)
    base = Path(temp.name).resolve()
    engine = str(engines.package().parent)
    profile = base/'profile'
    profile.mkdir()
    siege_profile(profile)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')} | dict(CACHE, PYTHONPATH=engine)

    s = small(sheet_options.get('cells', 1))
    s['matrix']['cells'][0]['probes'] = [30]
    if 'known' in sheet_options:
        s['common']['known'] = list(sheet_options['known'])
    if 'formal_families' in sheet_options:
        s['formal']['families'].update(sheet_options['formal_families'])
    if 'fork_proof_families' in sheet_options:
        s['formal']['fork_proof_families'] = dict(sheet_options['fork_proof_families'])
    sheets_dir = base/'sheets'
    sheets_dir.mkdir()
    sheet_path = sheets_dir/'open-study-unit.json'
    sheet_path.write_text(json.dumps(s), encoding='utf8')
    cell = s['matrix']['cells'][0]['name']

    template = base/'frozen-template'
    world_p = base/'world-init.json'
    world_p.write_text(json.dumps(dict(sheets=str(sheets_dir), producer=str(ROOT), real_short_end=REAL_SHORT_END)))
    common = ['--sheet', str(sheet_path), '--data-root', str(template),
              '--engine', engine, '--profile', str(profile)]
    _run_host(world_p, env, 'original', 'freeze', *common)
    _run_host(world_p, env, 'original', 'collect', '--part', cell, *common)
    _run_host(world_p, env, 'original', 'replay', '--part', cell, *common, '--branches')
    st, _ = _run_host(world_p, env, 'original', 'status', '--sheet', str(sheet_path), '--data-root', str(template))
    assert st['status'] == 'selected' and st['mode'] == 'full', f'expected formal mode=full, got {st}'
    _run_host(world_p, env, 'original', 'freeze', '--part', 'formal', *common)

    fixture = dict(engine=engine, profile=profile, env=env, sheet=s, sheet_path=sheet_path,
                   cell=cell, template=template)
    _SHARED_FIXTURES[key] = fixture
    return fixture


class ShardCase(unittest.TestCase):
    """Base harness with cached `mode='full'` formal fixture and isolated authoritative/remote roots."""
    FIXTURE_KEY = 'default'
    SHEET_OPTIONS = {}

    def setUp(self):
        if engines.kernel() in engines.UNDECLARED:
            self.skipTest('the sheet names AOE2_sim a4d23fc2')
        fx = _get_shared_fixture(self.FIXTURE_KEY, self.SHEET_OPTIONS)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.decreed = 0
        self.producer = None
        self.engine = fx['engine']
        self.profile = fx['profile']
        self.env = dict(fx['env'])
        self.sheet = deepcopy(fx['sheet'])
        self.path = fx['sheet_path']
        self.cell = fx['cell']
        self._template = fx['template']

    def world(self, **decrees):
        self.decreed += 1
        p = self.root/f'world-{self.decreed}.json'
        base = dict(sheets=str(self.path.parent), producer=self.producer or str(ROOT),
                    real_short_end=REAL_SHORT_END)
        base.update(decrees)
        p.write_text(json.dumps(base))
        return p

    def run_cli(self, who, stage, *args, world=None, code=0):
        parsed, stderr = _run_host(world or self.world(), self.env, who, stage, *args, code=code)
        self.said = stderr
        return parsed

    def auth_args(self, root_name, *, need_engine=True, need_few=True, part='formal'):
        args = ['--part', part, '--sheet', str(self.path), '--data-root', str(self.root/root_name)]
        if need_engine:
            args += ['--engine', self.engine, '--profile', str(self.profile)]
        if self.producer:
            args += ['--producer', self.producer]
        if need_few:
            args += FEW
        return args

    def clone_frozen(self, *roots):
        for r in roots:
            shutil.copytree(self._template, self.root/r)

    def formal_home(self, root_name):
        return next((self.root/root_name/'training/rl-loop').glob(self.sheet['formal']['name']+'-*'))

    def formal_desk(self, root_name):
        return self.root/root_name/'training/rl-loop-parallel'/self.formal_home(root_name).name

    def snapshot_files(self, folder):
        folder = Path(folder)
        if not folder.exists():
            return {}
        return {p.relative_to(folder).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino)
                for p in folder.rglob('*') if p.is_file()}

    def shard_export(self, root_name, out_name, *extra, world=None, code=0):
        return self.run_cli('parallel', 'shard-export', *self.auth_args(root_name),
                            '--output', str(self.root/out_name), *extra, world=world, code=code)

    def shard_run(self, task_name, seal, work_name, out_name, *extra, world=None, code=0):
        # Strictly NO --data-root passed! Remote operates in its own isolated root.
        args = ['--shard', str(self.root/task_name), '--seal', seal,
                '--engine', self.engine, '--profile', str(self.profile),
                '--work-dir', str(self.root/work_name), '--output', str(self.root/out_name),
                *FEW, *extra]
        return self.run_cli('parallel', 'shard-run', *args, world=world, code=code)

    def shard_import(self, root_name, res_name, seal, *extra, world=None, code=0):
        return self.run_cli('parallel', 'shard-import', *self.auth_args(root_name),
                            '--result', str(self.root/res_name), '--seal', seal,
                            *extra, world=world, code=code)

    def shard_release(self, root_name, *extra, world=None, code=0):
        return self.run_cli('parallel', 'shard-release', *self.auth_args(root_name), *extra, world=world, code=code)

    def shard_status(self, root_name, world=None, code=0):
        return self.run_cli('parallel', 'shard-status',
                            *self.auth_args(root_name, need_engine=False, need_few=False), world=world, code=code)


@SIM
class ShardContinuationAfter20Tests(ShardCase):
    """Continue an already-frozen `mode='full'` formal study after its first 20 games across all 3 splits."""
    # known=['pressure'] -> 2 games/family (2 mirrors):
    # train: 12 families = 24 games (pos 1..24), fork_proof_families['train']=11 (pos 1..22 require fork proof, 23..24 do not)
    # dev:    2 families =  4 games (pos 25..28), fork_proof_families['dev']=1   (pos 25..26 require fork proof, 27..28 do not)
    # calibration: 2 families = 4 games (pos 29..32)
    # Total = 32 formal games; first 20 games pre-collected before offline sharding begins!
    FIXTURE_KEY = 'after20'
    SHEET_OPTIONS = dict(
        formal_families=dict(train=12, dev=2, calibration=2),
        fork_proof_families=dict(train=11, dev=1),
    )

    def test_continue_formal_study_after_20_games_two_independent_roots_and_admission_parity(self):
        self.clone_frozen('auth')
        orig_common = ['--part', 'formal', '--sheet', str(self.path), '--engine', self.engine,
                       '--profile', str(self.profile)]

        # Step 1: Pre-collect the first 20 games locally (simulating an existing frozen study at 20 games).
        self.run_cli('original', 'collect', *orig_common, '--data-root', str(self.root/'auth'), '--upto', '20')
        shutil.copytree(self.root/'auth', self.root/'single')
        snap_20 = self.snapshot_files(self.formal_home('auth'))
        self.assertEqual(len([k for k in snap_20 if k.endswith('/summary.json.gz')]), 20)

        # Step 2: Authoritative coordinator exports non-overlapping shards across train/dev/calibration after game 20.
        exp_t1 = self.shard_export('auth', 'packs/t1', '--split', 'train', '--count', '2')
        self.assertEqual((exp_t1['positions'], exp_t1['require_fork_replay']), ([21, 22], [21, 22]))

        exp_t2 = self.shard_export('auth', 'packs/t2', '--split', 'train', '--count', '2')
        self.assertEqual((exp_t2['positions'], exp_t2['require_fork_replay']), ([23, 24], []))

        exp_d1 = self.shard_export('auth', 'packs/d1', '--split', 'dev', '--count', '2')
        self.assertEqual((exp_d1['positions'], exp_d1['require_fork_replay']), ([25, 26], [25, 26]))

        exp_d2 = self.shard_export('auth', 'packs/d2', '--split', 'dev', '--count', '2')
        self.assertEqual((exp_d2['positions'], exp_d2['require_fork_replay']), ([27, 28], []))

        exp_c1 = self.shard_export('auth', 'packs/c1', '--split', 'calibration')
        self.assertEqual((exp_c1['positions'], exp_c1['require_fork_replay']), ([29, 30, 31, 32], []))

        # Confirm minimal task pack layout: ZERO sealed-schedule, test, qualification, openings, or diagnostic cells.
        for name in ('t1', 't2', 'd1', 'd2', 'c1'):
            pack = self.root/'packs'/name
            self.assertEqual({p.name for p in pack.iterdir()}, {shard.TASK_INDEX, shard.TASK_TAR})
            with tarfile.open(pack/shard.TASK_TAR, 'r:') as tar:
                self.assertEqual(tar.getnames(), ['pilot/order.json.gz', 'protocol.json.gz'])
            body = ledger.load(pack/shard.TASK_INDEX)['body']
            self.assertEqual(body['registration']['mode'], 'full')
            self.assertEqual(len(body['registration']['sealed_digest']), 64)
            self.assertTrue(all(t['split'] in ('train', 'dev', 'calibration') for t in body['tasks']))

        # No unclaimed positions remain -> another export refuses cleanly.
        self.shard_export('auth', 'packs/none', code=1)
        self.assertIn('no unclaimed eligible formal positions', self.said)

        # Step 3: Run all 5 shards on an isolated remote root/process (no access to auth data-root).
        res_t1 = self.shard_run('packs/t1', exp_t1['task_seal'], 'remote/wt1', 'results/rt1', '--workers', '2')
        res_t2 = self.shard_run('packs/t2', exp_t2['task_seal'], 'remote/wt2', 'results/rt2', '--workers', '2')
        res_d1 = self.shard_run('packs/d1', exp_d1['task_seal'], 'remote/wd1', 'results/rd1', '--workers', '2')
        res_d2 = self.shard_run('packs/d2', exp_d2['task_seal'], 'remote/wd2', 'results/rd2', '--workers', '2')
        res_c1 = self.shard_run('packs/c1', exp_c1['task_seal'], 'remote/wc1', 'results/rc1', '--workers', '2')
        self.assertEqual((res_t1['forks_replayed'], res_t2['forks_replayed'],
                          res_d1['forks_replayed'], res_d2['forks_replayed'], res_c1['forks_replayed']),
                         ([21, 22], [], [25, 26], [], []))

        # Step 4: Out-of-order import in train (23..24 arrives before 21..22) -> staged only, study stays at 1..20!
        imp_t2 = self.shard_import('auth', 'results/rt2', res_t2['result_seal'])
        self.assertEqual((imp_t2['status'], imp_t2['published'], imp_t2['waiting'], imp_t2['closed_splits']),
                         ('imported', [], [23, 24], []))
        self.assertEqual(self.snapshot_files(self.formal_home('auth')), snap_20)

        # Now 21..22 arrives -> real authoritative full-fork replay + frozen-order publish 21..24 + train closure!
        imp_t1 = self.shard_import('auth', 'results/rt1', res_t1['result_seal'])
        self.assertEqual((imp_t1['published'], imp_t1['published_proofs'], imp_t1['waiting'], imp_t1['closed_splits']),
                         ([21, 22, 23, 24], [21, 22], [], ['train']))

        # Out-of-order import in dev (27..28 before 25..26) -> frozen-order publish 25..28 + dev closure!
        imp_d2 = self.shard_import('auth', 'results/rd2', res_d2['result_seal'])
        self.assertEqual((imp_d2['published'], imp_d2['waiting'], imp_d2['closed_splits']), ([], [27, 28], []))
        imp_d1 = self.shard_import('auth', 'results/rd1', res_d1['result_seal'])
        self.assertEqual((imp_d1['published'], imp_d1['published_proofs'], imp_d1['waiting'], imp_d1['closed_splits']),
                         ([25, 26, 27, 28], [25, 26], [], ['dev']))

        # Calibration import -> closes calibration!
        imp_c1 = self.shard_import('auth', 'results/rc1', res_c1['result_seal'])
        self.assertEqual((imp_c1['published'], imp_c1['published_proofs'], imp_c1['waiting'], imp_c1['closed_splits']),
                         ([29, 30, 31, 32], [], [], ['calibration']))

        # Verify ALL pre-existing files of games 1..20 stayed byte/mtime/inode identical (never touched!).
        after_auth = self.snapshot_files(self.formal_home('auth'))
        self.assertEqual({k: after_auth[k] for k in snap_20}, snap_20)

        # Prove pre-existing games 1..20 with branches on auth; verify 21..22 & 25..26 need ZERO rework!
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'auth'),
                     '--split', 'train', '--upto', '20', '--branches')
        rep_t_check = self.run_cli('parallel', 'replay', *self.auth_args('auth'),
                                   '--split', 'train', '--upto', '22', '--branches')
        rep_d_check = self.run_cli('parallel', 'replay', *self.auth_args('auth'),
                                   '--split', 'dev', '--upto', '2', '--branches')
        self.assertEqual((rep_t_check['started'], rep_d_check['started']), (0, 0))

        # Complete single-machine original command baseline on `single` from the exact same 20-game state.
        self.run_cli('original', 'collect', *orig_common, '--data-root', str(self.root/'single'))
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'),
                     '--split', 'train', '--upto', '22', '--branches')
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'),
                     '--split', 'dev', '--upto', '2', '--branches')

        # Byte-for-byte comparison of the ENTIRE formal study directory!
        cmp_res = code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))
        self.assertTrue(cmp_res['identical'], cmp_res)
        self.assertEqual((cmp_res['games'], cmp_res['proofs']), (32, 24))   # 22 train + 2 dev fork proofs
        self.assertGreater(cmp_res['forks'], 0)                             # real Q forks verified!

        # Prove all parents and compare formal quality / admission verdicts identically!
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'auth'))
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'))
        q_auth = self.run_cli('original', 'quality', '--sheet', str(self.path),
                              '--data-root', str(self.root/'auth'), code=3)
        q_single = self.run_cli('original', 'quality', '--sheet', str(self.path),
                                '--data-root', str(self.root/'single'), code=3)
        q_auth.pop('home')
        q_single.pop('home')
        self.assertEqual(q_auth, q_single)
        for head in ('clone', 'value', 'q'):
            for sp in ('train', 'dev', 'calibration'):
                self.assertNotIn(f'unproved-parents/{sp}', q_auth['admission']['heads'][head]['reasons'])
        self.assertNotIn('unproved-forks/train', q_auth['admission']['heads']['q']['reasons'])
        self.assertNotIn('unproved-forks/dev', q_auth['admission']['heads']['q']['reasons'])

        # Read-only shard-status & status check.
        sst = self.shard_status('auth')
        self.assertEqual((sst['counts'], sst['leased_positions']), (dict(imported=5), []))
        self.assertTrue(all(s['waiting'] == [] for s in sst['shards']))
        st = self.run_cli('parallel', 'status', *self.auth_args('auth', need_engine=False, need_few=False))
        self.assertEqual(st['shards']['counts'], dict(imported=5))


@SIM
class ShardEarlierProducerTests(ShardCase):
    def test_earlier_producer_52e5426e_diagnosis_continues_into_sharded_formal_study(self):
        """Diagnostic cell recorded by 52e5426e -> formal frozen by current producer -> sharded collection."""
        old = self.root/'old-52e5426e'
        env = dict(self.env, GIT_CONFIG_GLOBAL=os.devnull)
        made = subprocess.run(['git', 'clone', '-q', '-s', '-n', str(ROOT), str(old)], env=env, capture_output=True)
        if made.returncode or subprocess.run(['git', '-C', str(old), 'cat-file', '-e', EARLIER],
                                             env=env, capture_output=True).returncode:
            self.skipTest('earlier revision 52e5426e is not in this clone')
        for step in (['sparse-checkout', 'set', 'training', 'tools', 'experiments'],
                     ['checkout', '-q', '--detach', EARLIER]):
            subprocess.run(['git', '-C', str(old), *step], env=env, check=True, capture_output=True)

        # Record diagnostic cell using 52e5426e original command (no prior events.jsonl!), then freeze formal on current.
        old_world = self.world(producer=str(old))
        common_a = ['--sheet', str(self.path), '--data-root', str(self.root/'auth'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'freeze', *common_a, world=old_world)
        self.run_cli('original', 'collect', '--part', self.cell, *common_a, world=old_world)
        self.run_cli('original', 'replay', '--part', self.cell, *common_a, '--branches', world=old_world)
        self.run_cli('original', 'freeze', '--part', 'formal', *common_a)
        shutil.copytree(self.root/'auth', self.root/'single')

        exp = self.shard_export('auth', 'packs/s1', '--split', 'train')
        self.assertEqual(exp['registration']['mode'], 'full')
        self.assertEqual(exp['require_fork_replay'], [1, 2])
        self.assertEqual(exp['registration']['diagnosis_code']['loop'], code.source.EARLIER[EARLIER])
        res = self.shard_run('packs/s1', exp['task_seal'], 'remote/w1', 'results/r1', '--workers', '2')
        imp = self.shard_import('auth', 'results/r1', res['result_seal'])
        self.assertEqual((imp['published'], imp['published_proofs'], imp['closed_splits']),
                         ([1, 2, 3, 4], [1, 2], ['train']))

        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--upto', '2', '--branches')
        self.assertTrue(code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))['identical'])
        # Clean 52e5426e checkout stayed completely untouched.
        self.assertEqual(subprocess.run(['git', '-C', str(old), 'status', '--porcelain', '--ignored'],
                                        env=env, capture_output=True).stdout, b'')


@SIM
class ShardRecoveryFailureAndOverlapTests(ShardCase):
    def test_remote_disconnect_pause_worker_death_timeout_and_checkpoint_resume(self):
        """Remote pause (--max-games), worker SIGKILL, job timeout -> seamless checkpoint resume."""
        self.clone_frozen('auth', 'single')
        exp = self.shard_export('auth', 'packs/t1', '--split', 'train', '--fork-replay', 'all')
        self.assertEqual(len(exp['positions']), 4)
        frozen = archive.read(self.formal_home('auth')/'protocol.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        key3 = f'{jobs[2]["seed"]}-{int(jobs[2]["reverse"])}'

        # 1. Clean pause after 2 games (--max-games 2) -> incomplete, no result pack written yet.
        r_pause = self.shard_run('packs/t1', exp['task_seal'], 'remote/w1', 'results/r1',
                                 '--workers', '1', '--max-games', '2')
        self.assertEqual((r_pause['status'], r_pause['completed'], r_pause['remaining'], r_pause['output']),
                         ('incomplete', [1, 2], [3, 4], None))
        self.assertFalse((self.root/'results/r1').exists())

        # 2. Worker dies (SIGKILL) on game 3 -> exits 1, records lost, still no result pack.
        r_die = self.shard_run('packs/t1', exp['task_seal'], 'remote/w1', 'results/r1',
                               '--workers', '1', world=self.world(play_dies=[key3]), code=1)
        self.assertEqual((r_die['status'], r_die['completed'], r_die['remaining'], len(r_die['lost'])),
                         ('incomplete', [1, 2], [3, 4], 1))
        self.assertFalse((self.root/'results/r1').exists())

        # 3. Worker timeout on game 3 -> killed with timeout, exits 1, still no result pack.
        r_to = self.shard_run('packs/t1', exp['task_seal'], 'remote/w1', 'results/r1',
                              '--workers', '1', '--job-minutes', '0.005',
                              world=self.world(slow={key3: 1.5}), code=1)
        self.assertEqual((r_to['status'], r_to['lost'][0]['why']), ('incomplete', 'timeout'))
        self.assertFalse((self.root/'results/r1').exists())

        # 4. Resume cleanly -> recovers [1, 2] (starts only 2 workers for [3, 4]!) and writes complete result pack.
        r_done = self.shard_run('packs/t1', exp['task_seal'], 'remote/w1', 'results/r1', '--workers', '2')
        self.assertEqual((r_done['status'], r_done['started'], r_done['completed'], r_done['forks_replayed']),
                         ('completed', 2, [1, 2, 3, 4], [1, 2, 3, 4]))

        imp = self.shard_import('auth', 'results/r1', r_done['result_seal'])
        self.assertEqual((imp['published'], imp['published_proofs'], imp['closed_splits']),
                         ([1, 2, 3, 4], [1, 2, 3, 4], ['train']))

        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--branches')
        self.assertTrue(code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))['identical'])

    def test_authoritative_release_expired_and_zombie_refusal(self):
        """Expired or manually released shard frees positions and permanently rejects late zombie returns."""
        self.clone_frozen('auth')
        exp1 = self.shard_export('auth', 'packs/s1', '--split', 'train', '--count', '2', '--ttl-hours', '0.0001')
        res1 = self.shard_run('packs/s1', exp1['task_seal'], 'remote/w1', 'results/r1', '--workers', '2')
        time.sleep(0.5)

        rel = self.shard_release('auth', '--expired', '--reason', 'colab-disconnected')
        self.assertEqual((rel['released'], rel['freed_positions']), ([exp1['shard_id']], [1, 2]))

        # Late zombie return of released Shard 1 MUST be refused with zero pollution!
        before = self.snapshot_files(self.formal_home('auth'))
        self.shard_import('auth', 'results/r1', res1['result_seal'], code=1)
        self.assertIn('released/revoked', self.said)
        self.assertEqual(self.snapshot_files(self.formal_home('auth')), before)

        # Re-exporting [1, 2] allocates incremented attempt_number=2 and succeeds cleanly.
        exp2 = self.shard_export('auth', 'packs/s2', '--split', 'train', '--count', '2')
        self.assertEqual(exp2['positions'], [1, 2])
        self.assertEqual([t['attempt_number'] for t in exp2['tasks']], [2, 2])
        res2 = self.shard_run('packs/s2', exp2['task_seal'], 'remote/w2', 'results/r2', '--workers', '2')
        imp2 = self.shard_import('auth', 'results/r2', res2['result_seal'])
        self.assertEqual((imp2['published'], imp2['published_proofs']), ([1, 2], [1, 2]))

        # Releasing an already-imported shard is refused.
        self.shard_release('auth', '--shard', exp2['shard_id'], code=1)
        self.assertIn('already imported', self.said)

    def test_failed_game_attempt_rules_and_retry_failed_shard(self):
        """Simulator failure writes failed-*.json.gz (no proof), stays failed until --retry-failed."""
        self.clone_frozen('auth', 'single')
        frozen = archive.read(self.formal_home('auth')/'protocol.json.gz')
        jobs = sheets.jobs(frozen['plan'])
        key1 = f'{jobs[0]["seed"]}-{int(jobs[0]["reverse"])}'
        fail_world = self.world(play_fails=[key1])

        exp1 = self.shard_export('auth', 'packs/f1', '--split', 'train', '--count', '2')
        self.assertEqual(exp1['require_fork_replay'], [1, 2])
        res1 = self.shard_run('packs/f1', exp1['task_seal'], 'remote/w1', 'results/r1',
                              '--workers', '2', world=fail_world)
        self.assertEqual((res1['played'], res1['failed'], res1['forks_replayed']), ([2], [1], [2]))

        imp1 = self.shard_import('auth', 'results/r1', res1['result_seal'])
        self.assertEqual((imp1['published'], imp1['published_proofs'], imp1['closed_splits']), ([1, 2], [2], []))
        self.assertEqual(imp1['progress']['splits']['train']['failed'], 1)
        self.assertEqual(imp1['progress']['splits']['train']['played'], 1)

        # Exporting pos 1 without --retry-failed is refused.
        self.shard_export('auth', 'packs/f2_bad', '--positions', '1', code=1)
        self.assertIn('--retry-failed', self.said)

        # Export retry shard for pos 1 + remaining train [3, 4] and complete train!
        exp2 = self.shard_export('auth', 'packs/f2', '--split', 'train', '--retry-failed')
        self.assertEqual(exp2['positions'], [1, 3, 4])
        self.assertEqual(exp2['tasks'][0]['retry'], True)
        self.assertEqual(exp2['tasks'][0]['attempt_number'], 2)
        res2 = self.shard_run('packs/f2', exp2['task_seal'], 'remote/w2', 'results/r2', '--workers', '2')
        imp2 = self.shard_import('auth', 'results/r2', res2['result_seal'])
        self.assertEqual((imp2['published'], imp2['published_proofs'], imp2['closed_splits']),
                         ([1, 3, 4], [1], ['train']))

        # Compare against original single-machine failure + retry-failed!
        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train', '--upto', '2', world=fail_world)
        self.run_cli('original', 'collect', *common_s, '--split', 'train', '--retry-failed')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--upto', '2', '--branches')
        self.assertTrue(code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))['identical'])

    def test_sigkill_mid_import_recovers_cleanly_and_duplicate_import_is_idempotent(self):
        """Real SIGKILL mid-publication recovers cleanly; re-importing same valid pack is idempotent no-op."""
        self.clone_frozen('auth', 'single')
        exp = self.shard_export('auth', 'packs/s1', '--split', 'train', '--count', '2')
        self.assertEqual(exp['require_fork_replay'], [1, 2])
        res = self.shard_run('packs/s1', exp['task_seal'], 'remote/w1', 'results/r1', '--workers', '2')

        # Kill authoritative shard-import right after 2 hardlinks (mid-game-1!).
        self.shard_import('auth', 'results/r1', res['result_seal'],
                          world=self.world(dies_after_links=2), code=-9)
        self.assertEqual(self.shard_status('auth')['shards'][0]['state'], 'staging')

        # Retry exact same shard-import -> recovers cleanly and finishes both games + fork proofs!
        imp = self.shard_import('auth', 'results/r1', res['result_seal'])
        self.assertEqual((imp['status'], imp['changed'], imp['published'], imp['published_proofs']),
                         ('imported', True, [1, 2], [1, 2]))

        # Re-importing the exact same legitimate result pack -> idempotent no-op, zero file/event mutation!
        snap_before = self.snapshot_files(self.formal_home('auth'))
        ev_before = (self.formal_desk('auth')/'events.jsonl').read_bytes()
        dup = self.shard_import('auth', 'results/r1', res['result_seal'])
        self.assertEqual((dup['status'], dup['duplicate'], dup['changed'], dup['published']),
                         ('duplicate', True, False, []))
        self.assertEqual(self.snapshot_files(self.formal_home('auth')), snap_before)
        self.assertEqual((self.formal_desk('auth')/'events.jsonl').read_bytes(), ev_before)

        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train', '--upto', '2')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--upto', '2', '--branches')
        self.assertTrue(code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))['identical'])

    def test_overlap_refusals_across_shards_and_local_collect(self):
        """Active shard leases block overlapping shard-export and overlapping local collect, allow disjoint work."""
        self.clone_frozen('auth')
        exp1 = self.shard_export('auth', 'packs/s1', '--split', 'train', '--count', '2')
        self.assertEqual(exp1['positions'], [1, 2])

        # Overlapping explicit shard-export refused.
        self.shard_export('auth', 'packs/bad1', '--positions', '2', '3', code=1)
        self.assertIn('already leased', self.said)

        # Overlapping local collect refused!
        self.run_cli('parallel', 'collect', *self.auth_args('auth'), '--split', 'train', '--upto', '2', code=1)
        self.assertIn('leased by active offline shards', self.said)

        # Disjoint split local collect ALLOWED!
        dev_local = self.run_cli('parallel', 'collect', *self.auth_args('auth'), '--split', 'dev', '--upto', '2')
        self.assertEqual(len(dev_local['parallel']['published']), 2)

        # Non-overlapping shard-export in train picks [3, 4], import it out-of-order (staged/waiting).
        exp2 = self.shard_export('auth', 'packs/s2', '--split', 'train', '--count', '2')
        self.assertEqual(exp2['positions'], [3, 4])
        res2 = self.shard_run('packs/s2', exp2['task_seal'], 'remote/w2', 'results/r2', '--workers', '2')
        imp2 = self.shard_import('auth', 'results/r2', res2['result_seal'])
        self.assertEqual((imp2['published'], imp2['waiting']), ([], [3, 4]))

        # Release Shard 1 and finish train locally -> local collect plays ONLY [1, 2] and publishes [1, 2, 3, 4]!
        self.shard_release('auth', '--shard', exp1['shard_id'], '--reason', 'take-back-local')
        done = self.run_cli('parallel', 'collect', *self.auth_args('auth'), '--split', 'train')
        self.assertEqual((done['started'], done['parallel']['published']), (2, [1, 2, 3, 4]))
        self.assertTrue(done['splits']['train']['finished'])

        # Exporting already-played position refused.
        self.shard_export('auth', 'packs/bad2', '--positions', '1', code=1)
        self.assertIn('already played', self.said)


@SIM
class ShardSecurityAndForgeryTests(ShardCase):
    def test_forged_q_fork_with_recomputed_proof_caught_by_real_authoritative_replay(self):
        """Tampering a Q fork + recomputing internal digests & fork proof is STILL caught by authoritative replay."""
        self.clone_frozen('auth')
        exp = self.shard_export('auth', 'packs/s1', '--split', 'train', '--count', '2')
        self.assertEqual(exp['require_fork_replay'], [1, 2])
        res = self.shard_run('packs/s1', exp['task_seal'], 'remote/w1', 'results/r1', '--workers', '2')

        forged_dir = self.root/'results/forged_q'
        shutil.copytree(self.root/'results/r1', forged_dir)
        frozen = archive.read(self.formal_home('auth')/'protocol.json.gz')
        order = archive.read(self.formal_home('auth')/'pilot/order.json.gz')
        jobs = sheets.jobs(frozen['plan'])

        mutated = [False]

        def mutate_q_fork(extracted, body):
            for it in body['items']:
                pos, sp, art, job_key = it['ordinal'], it['split'], it['artifact'], it['job']
                prefix = extracted/f'items/{pos:04}-{job_key}'
                gdir = prefix/'reference'/sp/'games'/art
                summary = archive.read(gdir/'summary.json.gz')
                ev = archive.read(gdir/'evidence.json.gz', summary['evidence'])
                rec = archive.read(gdir/'recording.json.gz', summary['recording'])
                if not ev['branches']:
                    continue
                ev['branches'][0][0]['final'] = 'f' * 64 if ev['branches'][0][0]['final'] != 'f' * 64 else 'e' * 64
                rec['q'][0][0]['final'] = ev['branches'][0][0]['final']
                new_attempts = digest([attempt_record(r) for r in ev['branches'][0]])
                for p in ev['probes']:
                    if p['status'] == 'branched':
                        p['attempts'] = new_attempts
                        break
                summary['probes'] = deepcopy(ev['probes'])
                (gdir/'evidence.json.gz').unlink()
                (gdir/'recording.json.gz').unlink()
                (gdir/'summary.json.gz').unlink()
                summary['evidence'] = archive.write(gdir/'evidence.json.gz', ev)
                summary['recording'] = archive.write(gdir/'recording.json.gz', rec)
                archive.write(gdir/'summary.json.gz', summary)
                pf = prefix/'pilot/replayed-forks'/f'{job_key}.json.gz'
                pf.unlink()
                archive.write(pf, proofs.expected(frozen, order, jobs[pos - 1], summary, 'forks', ev))
                mutated[0] = True
                break

        forged_seal = _repack_result(forged_dir, mutate_q_fork)
        self.assertTrue(mutated[0], 'expected at least one branched Q probe in formal train game')

        before_home = self.snapshot_files(self.formal_home('auth'))
        before_attempts = self.snapshot_files(self.formal_desk('auth')/'attempts')
        self.shard_import('auth', 'results/forged_q', forged_seal, code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        self.assertEqual(self.snapshot_files(self.formal_home('auth')), before_home)
        self.assertEqual(self.snapshot_files(self.formal_desk('auth')/'attempts'), before_attempts)
        self.assertEqual(self.shard_status('auth')['shards'][0]['state'], 'open')

    def test_forged_swapped_missing_extra_symlink_proof_and_journal_attacks_refused_cleanly(self):
        """Every forgery, tamper, smuggling, overlap or journal attack is refused whole without polluting disk."""
        self.clone_frozen('auth')
        exp_fork = self.shard_export('auth', 'packs/sf', '--split', 'train', '--count', '2')
        self.assertEqual(exp_fork['require_fork_replay'], [1, 2])
        res_fork = self.shard_run('packs/sf', exp_fork['task_seal'], 'remote/wf', 'results/rf', '--workers', '2')

        exp_nofork = self.shard_export('auth', 'packs/sn', '--split', 'train', '--count', '2')
        self.assertEqual(exp_nofork['positions'], [3, 4])
        self.assertEqual(exp_nofork['require_fork_replay'], [])
        res_nofork = self.shard_run('packs/sn', exp_nofork['task_seal'], 'remote/wn', 'results/rn', '--workers', '2')

        before_home = self.snapshot_files(self.formal_home('auth'))
        before_attempts = self.snapshot_files(self.formal_desk('auth')/'attempts')

        def assert_clean():
            self.assertEqual(self.snapshot_files(self.formal_home('auth')), before_home)
            self.assertEqual(self.snapshot_files(self.formal_desk('auth')/'attempts'), before_attempts)

        # 1. Wrong seal on shard-run and shard-import.
        self.shard_run('packs/sf', '0' * 64, 'remote/wbad', 'results/rbad', code=1)
        self.shard_import('auth', 'results/rf', '0' * 64, code=1)
        assert_clean()

        # 2. Extra file beside result.json/result.tar.
        c = self.root/'results/atk_extra_dir'
        shutil.copytree(self.root/'results/rf', c)
        (c/'events.jsonl').write_text('{"event": "checked"}\n', encoding='utf8')
        self.shard_import('auth', 'results/atk_extra_dir', res_fork['result_seal'], code=1)
        assert_clean()

        # 3. Missing task item (incomplete pack).
        c = self.root/'results/atk_missing_item'
        shutil.copytree(self.root/'results/rf', c)
        def drop_item(extracted, body):
            it = body['items'].pop()
            shutil.rmtree(extracted/f'items/{it["ordinal"]:04}-{it["job"]}')
        seal = _repack_result(c, drop_item)
        self.shard_import('auth', 'results/atk_missing_item', seal, code=1)
        assert_clean()

        # 4. Missing evidence.json.gz in result tar.
        c = self.root/'results/atk_missing_ev'
        shutil.copytree(self.root/'results/rf', c)
        def drop_ev(extracted, body):
            it = body['items'][0]
            rel = f'reference/{it["split"]}/games/{it["artifact"]}/evidence.json.gz'
            (extracted/f'items/{it["ordinal"]:04}-{it["job"]}'/rel).unlink()
            it['files'].remove(rel)
        seal = _repack_result(c, drop_ev)
        self.shard_import('auth', 'results/atk_missing_ev', seal, code=1)
        assert_clean()

        # 5. Missing fork proof when require_fork_replay=True.
        c = self.root/'results/atk_no_proof'
        shutil.copytree(self.root/'results/rf', c)
        def drop_proof(extracted, body):
            it = body['items'][0]
            rel = f'pilot/replayed-forks/{it["job"]}.json.gz'
            (extracted/f'items/{it["ordinal"]:04}-{it["job"]}'/rel).unlink()
            it['files'].remove(rel)
        seal = _repack_result(c, drop_proof)
        self.shard_import('auth', 'results/atk_no_proof', seal, code=1)
        assert_clean()

        # 6. Parent proof (branches=False) masquerading as fork proof.
        c = self.root/'results/atk_parent_as_fork'
        shutil.copytree(self.root/'results/rf', c)
        def bad_proof(extracted, body):
            it = body['items'][0]
            pf = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/pilot/replayed-forks/{it["job"]}.json.gz'
            doc = archive.read(pf)
            pf.unlink()
            archive.write(pf, dict(doc, branches=False, role='parent', forks=0, groups=[]))
        seal = _repack_result(c, bad_proof)
        self.shard_import('auth', 'results/atk_parent_as_fork', seal, code=1)
        assert_clean()

        # 7. Unrequested fork proof smuggled into a require_fork_replay=False shard!
        c = self.root/'results/atk_smuggle_proof'
        shutil.copytree(self.root/'results/rn', c)
        def add_proof(extracted, body):
            it = body['items'][0]
            rel = f'pilot/replayed-forks/{it["job"]}.json.gz'
            p = extracted/f'items/{it["ordinal"]:04}-{it["job"]}'/rel
            archive.write(p, dict(fake=True))
            it['files'].append(rel)
            it['files'].sort()
        seal = _repack_result(c, add_proof)
        self.shard_import('auth', 'results/atk_smuggle_proof', seal, code=1)
        assert_clean()

        # 8. Smuggled events.jsonl inside result.tar.
        c = self.root/'results/atk_smuggle_journal'
        shutil.copytree(self.root/'results/rf', c)
        def add_journal(extracted, body):
            (extracted/'events.jsonl').write_text('{"event": "checked"}\n', encoding='utf8')
        seal = _repack_result(c, add_journal)
        self.shard_import('auth', 'results/atk_smuggle_journal', seal, code=1)
        assert_clean()

        # 9. Symlink inside result.tar.
        c = self.root/'results/atk_symlink'
        shutil.copytree(self.root/'results/rf', c)
        def make_symlink_tar(tar_path, extracted, body):
            it = body['items'][0]
            rel = f'items/{it["ordinal"]:04}-{it["job"]}/reference/{it["split"]}/games/{it["artifact"]}/evidence.json.gz'
            members = []
            with tar_path.open('xb') as out:
                with tarfile.open(fileobj=out, mode='w', format=tarfile.PAX_FORMAT) as tar:
                    for p in sorted(extracted.rglob('*')):
                        if not p.is_file():
                            continue
                        arc = p.relative_to(extracted).as_posix()
                        if arc == rel:
                            ti = tarfile.TarInfo(arc)
                            ti.type = tarfile.SYMTYPE
                            ti.linkname = '/etc/passwd'
                            ti.size = 0
                            tar.addfile(ti)
                            members.append(dict(path=arc, size=0, sha256=sha256(b'').hexdigest()))
                        else:
                            raw = p.read_bytes()
                            ti = tarfile.TarInfo(arc)
                            ti.size = len(raw)
                            with p.open('rb') as f:
                                tar.addfile(ti, f)
                            members.append(dict(path=arc, size=len(raw), sha256=sha256(raw).hexdigest()))
            raw_tar = tar_path.read_bytes()
            body['tar'] = dict(file=tar_path.name, size=len(raw_tar), sha256=sha256(raw_tar).hexdigest(), members=members)
        seal = _repack_result(c, lambda ext, body: make_symlink_tar)
        self.shard_import('auth', 'results/atk_symlink', seal, code=1)
        assert_clean()

        # 10. Swapped game: game 2 recording placed under game 1 with renamed outer summary!
        c = self.root/'results/atk_swap'
        shutil.copytree(self.root/'results/rf', c)
        def swap_games(extracted, body):
            it1, it2 = body['items'][0], body['items'][1]
            g1 = extracted/f'items/{it1["ordinal"]:04}-{it1["job"]}/reference/{it1["split"]}/games/{it1["artifact"]}'
            g2 = extracted/f'items/{it2["ordinal"]:04}-{it2["job"]}/reference/{it2["split"]}/games/{it2["artifact"]}'
            s1 = archive.read(g1/'summary.json.gz')
            s2 = archive.read(g2/'summary.json.gz')
            for fn in ('evidence.json.gz', 'recording.json.gz'):
                (g1/fn).unlink()
                shutil.copyfile(g2/fn, g1/fn)
            (g1/'summary.json.gz').unlink()
            archive.write(g1/'summary.json.gz', dict(s2, job=s1['job'], artifact=s1['artifact']))
        seal = _repack_result(c, swap_games)
        self.shard_import('auth', 'results/atk_swap', seal, code=1)
        assert_clean()

        # 11. Unknown fabricated shard_id never exported by authoritative coordinator.
        c = self.root/'results/atk_unknown_id'
        shutil.copytree(self.root/'results/rf', c)
        def fake_id(extracted, body):
            body['shard_id'] = 'shard-9999-0123456789ab'
        seal = _repack_result(c, fake_id)
        self.shard_import('auth', 'results/atk_unknown_id', seal, code=1)
        self.assertIn('not exported by this coordinator', self.said)
        assert_clean()

        # 12. Valid import succeeds, then conflicting modified pack with SAME shard_id is REFUSED (not duplicate!).
        imp = self.shard_import('auth', 'results/rf', res_fork['result_seal'])
        self.assertEqual((imp['published'], imp['published_proofs']), ([1, 2], [1, 2]))
        c = self.root/'results/atk_conflict_dup'
        shutil.copytree(self.root/'results/rf', c)
        def tweak_meta(extracted, body):
            body['items'][0]['state'] = 'failed'
        seal = _repack_result(c, tweak_meta)
        self.shard_import('auth', 'results/atk_conflict_dup', seal, code=1)
        self.assertIn('already imported with different content', self.said)

        # 13. Missing/deleted events.jsonl forces full re-inspection (still succeeds on intact files!).
        (self.formal_desk('auth')/'events.jsonl').unlink()
        imp_n = self.shard_import('auth', 'results/rn', res_nofork['result_seal'])
        self.assertEqual(imp_n['published'], [3, 4])

        # 14. Same-size preserved-mtime tamper of historical accepted game 1 -> blocks future shard-export!
        ev1 = next(self.formal_home('auth').glob('reference/train/games/*/evidence.json.gz'))
        orig_raw, st1 = ev1.read_bytes(), ev1.stat()
        tampered = bytearray(orig_raw)
        tampered[-1] ^= 0xFF
        ev1.write_bytes(bytes(tampered))
        os.utime(ev1, ns=(st1.st_atime_ns, st1.st_mtime_ns))
        self.shard_export('auth', 'packs/after_tamper', '--split', 'dev', '--count', '1', code=1)
        self.assertIn('is not the frozen one', self.said)
        ev1.write_bytes(orig_raw)
        os.utime(ev1, ns=(st1.st_atime_ns, st1.st_mtime_ns))

        # 15. Missing registration blocks shard-export!
        reg_p = self.formal_home('auth')/'open/registration.json.gz'
        reg_raw = reg_p.read_bytes()
        reg_p.unlink()
        self.shard_export('auth', 'packs/no_reg', '--split', 'dev', '--count', '1', code=1)
        reg_p.write_bytes(reg_raw)

        # 16. Remote shard-run refuses wrong profile!
        exp_dev = self.shard_export('auth', 'packs/dev1', '--split', 'dev', '--count', '1')
        bad_prof = self.root/'bad_profile'
        shutil.copytree(self.profile, bad_prof)
        rules_p = bad_prof/'match.rules.json'
        rules_obj = json.loads(rules_p.read_bytes())
        rules_obj['label'] = 'tampered'
        rules_p.write_text(json.dumps(rules_obj), encoding='utf8')
        self.run_cli('parallel', 'shard-run', '--shard', str(self.root/'packs/dev1'),
                     '--seal', exp_dev['task_seal'], '--engine', self.engine, '--profile', str(bad_prof),
                     '--work-dir', str(self.root/'remote/wbadprof'), '--output', str(self.root/'results/rbadprof'),
                     *FEW, code=1)
        self.assertIn('profile', self.said)

        # 17. shard-export refuses non-formal diagnostic cell!
        self.run_cli('parallel', 'shard-export', '--part', self.cell, '--sheet', str(self.path),
                     '--data-root', str(self.root/'auth'), '--engine', self.engine, '--profile', str(self.profile),
                     '--output', str(self.root/'packs/diag_bad'), *FEW, code=2)


if __name__ == '__main__':
    unittest.main()
