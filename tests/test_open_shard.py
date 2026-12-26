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
from open_parallel import guard, ledger, shard  # noqa: E402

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
    CACHE = dict(PYTHONPYCACHEPREFIX=temp.name, HOME=temp.name)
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
    if sheet_options.get('real_sim'):
        # The public 60s fixture needs Q enabled even when all its timeouts remain unresolved.
        # Fix the test-only diagnostic criteria before freezing either arm.
        s['matrix']['rules'] = dict(max_unresolved=1., min_outcome_families=0,
                                    max_undecided=1., min_contrast_families=0)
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
    world_p.write_text(json.dumps(dict(sheets=str(sheets_dir), producer=str(ROOT), real_short_end=REAL_SHORT_END,
                                       real_sim=sheet_options.get('real_sim', False))))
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
                    real_short_end=REAL_SHORT_END, real_sim=self.SHEET_OPTIONS.get('real_sim', False))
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
        imp_t1 = self.shard_import('auth', 'results/rt1', res_t1['result_seal'], '--workers', '2')
        self.assertEqual((imp_t1['published'], imp_t1['published_proofs'], imp_t1['waiting'], imp_t1['closed_splits']),
                         ([21, 22, 23, 24], [21, 22, 23, 24], [], ['train']))
        self.assertEqual(imp_t1['verified_replay']['with_forks'], [21, 22])

        # Out-of-order import in dev (27..28 before 25..26) -> frozen-order publish 25..28 + dev closure!
        imp_d2 = self.shard_import('auth', 'results/rd2', res_d2['result_seal'])
        self.assertEqual((imp_d2['published'], imp_d2['waiting'], imp_d2['closed_splits']), ([], [27, 28], []))
        imp_d1 = self.shard_import('auth', 'results/rd1', res_d1['result_seal'])
        self.assertEqual((imp_d1['published'], imp_d1['published_proofs'], imp_d1['waiting'], imp_d1['closed_splits']),
                         ([25, 26, 27, 28], [25, 26, 27, 28], [], ['dev']))

        # Calibration import -> authoritative parent replay + parent proofs + closes calibration!
        imp_c1 = self.shard_import('auth', 'results/rc1', res_c1['result_seal'], '--workers', '2')
        self.assertEqual((imp_c1['published'], imp_c1['published_proofs'], imp_c1['published_parent_proofs'],
                          imp_c1['waiting'], imp_c1['closed_splits']),
                         ([29, 30, 31, 32], [], [29, 30, 31, 32], [], ['calibration']))
        self.assertEqual(imp_c1['verified_replay']['parent_only'], [29, 30, 31, 32])

        # Verify ALL pre-existing files of games 1..20 stayed byte/mtime/inode identical (never touched!).
        after_auth = self.snapshot_files(self.formal_home('auth'))
        self.assertEqual({k: after_auth[k] for k in snap_20}, snap_20)

        # Prove pre-existing games 1..20 with branches on auth; verify 21..32 need ZERO replay rework!
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'auth'),
                     '--split', 'train', '--upto', '20', '--branches')
        rep_t_check = self.run_cli('parallel', 'replay', *self.auth_args('auth'), '--split', 'train', '--branches')
        rep_d_check = self.run_cli('parallel', 'replay', *self.auth_args('auth'), '--split', 'dev', '--branches')
        rep_c_check = self.run_cli('parallel', 'replay', *self.auth_args('auth'), '--split', 'calibration')
        self.assertEqual((rep_t_check['started'], rep_d_check['started'], rep_c_check['started']), (0, 0, 0))

        # Complete single-machine original command baseline on `single` from the exact same 20-game state.
        self.run_cli('original', 'collect', *orig_common, '--data-root', str(self.root/'single'))
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'),
                     '--split', 'train', '--branches')
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'),
                     '--split', 'dev', '--branches')
        self.run_cli('original', 'replay', *orig_common, '--data-root', str(self.root/'single'),
                     '--split', 'calibration')

        # Byte-for-byte comparison of the ENTIRE formal study directory!
        cmp_res = code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))
        self.assertTrue(cmp_res['identical'], cmp_res)
        self.assertEqual((cmp_res['games'], cmp_res['proofs']), (32, 32))   # 24 train + 4 dev fork proofs + 4 cal parent proofs
        self.assertGreater(cmp_res['forks'], 0)                             # real Q forks verified!

        # Formal quality / admission verdicts match identically WITHOUT any second replay pass on games 21..32!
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
                         ([1, 2, 3, 4], [1, 2, 3, 4], ['train']))

        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--branches')
        self.assertTrue(code.report.compare(archive, self.formal_home('auth'), self.formal_home('single'))['identical'])
        # Clean 52e5426e checkout stayed completely untouched.
        self.assertEqual(subprocess.run(['git', '-C', str(old), 'status', '--porcelain', '--ignored'],
                                        env=env, capture_output=True).stdout, b'')

    def test_earlier_producer_52e5426e_formal_study_sharded_continuation_and_impersonation_refusal(self):
        """Genuine 52e5426e frozen & registered formal study continues via sharding; rejects new producer impersonation."""
        old = self.root/'old-52e5426e-formal'
        env = dict(self.env, GIT_CONFIG_GLOBAL=os.devnull)
        made = subprocess.run(['git', 'clone', '-q', '-s', '-n', str(ROOT), str(old)], env=env, capture_output=True)
        if made.returncode or subprocess.run(['git', '-C', str(old), 'cat-file', '-e', EARLIER],
                                             env=env, capture_output=True).returncode:
            self.skipTest('earlier revision 52e5426e is not in this clone')
        for step in (['sparse-checkout', 'set', 'training', 'tools', 'experiments'],
                     ['checkout', '-q', '--detach', EARLIER]):
            subprocess.run(['git', '-C', str(old), *step], env=env, check=True, capture_output=True)

        # Freeze & register diagnostic cell AND formal study with 52e5426e itself, and pre-record games 1..2 + proofs.
        old_world = self.world(producer=str(old))
        common_a = ['--sheet', str(self.path), '--data-root', str(self.root/'auth'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'freeze', *common_a, world=old_world)
        self.run_cli('original', 'collect', '--part', self.cell, *common_a, world=old_world)
        self.run_cli('original', 'replay', '--part', self.cell, *common_a, '--branches', world=old_world)
        self.run_cli('original', 'freeze', '--part', 'formal', *common_a, world=old_world)
        self.run_cli('original', 'collect', '--part', 'formal', *common_a, '--upto', '2', world=old_world)
        self.run_cli('original', 'replay', '--part', 'formal', *common_a, '--upto', '2', '--branches', world=old_world)

        home = self.formal_home('auth')
        reg_doc = archive.read(home/'open/registration.json.gz')
        self.assertEqual(reg_doc['schema'], 'ab.loop.open-registration.v1')
        self.assertFalse((home/'open/selection.json.gz').exists())

        shutil.copytree(self.root/'auth', self.root/'single')
        snap_before = self.snapshot_files(home)
        diag_home = next((self.root/'auth'/'training/rl-loop').glob(self.cell+'-*'))
        diag_snap = self.snapshot_files(diag_home)

        # Negative 1: Current producer MUST NOT hijack or impersonate the 52e5426e formal study!
        self.shard_export('auth', 'packs/bad_new_on_old', '--split', 'train', code=1)

        # Negative 2: 52e5426e producer MUST NOT export a current-frozen formal study!
        self.clone_frozen('curr_auth')
        self.producer = str(old)
        self.shard_export('curr_auth', 'packs/bad_old_on_new', '--split', 'train', world=old_world, code=1)

        # Negative 3: Incomplete source (missing v1 registration or sealed schedule) refused cleanly (tested on clone so auth inodes stay untouched)!
        shutil.copytree(self.root/'auth', self.root/'auth_incomplete')
        inc_home = self.formal_home('auth_incomplete')
        reg_p, sealed_p = inc_home/'open/registration.json.gz', inc_home/'open/sealed-schedule.json'
        reg_raw, sealed_raw = reg_p.read_bytes(), sealed_p.read_bytes()
        reg_p.unlink()
        self.shard_export('auth_incomplete', 'packs/bad_no_reg', '--split', 'train', world=old_world, code=1)
        reg_p.write_bytes(reg_raw)
        sealed_p.unlink()
        self.shard_export('auth_incomplete', 'packs/bad_no_sealed', '--split', 'train', world=old_world, code=1)
        sealed_p.write_bytes(sealed_raw)
        inc_diag = next((self.root/'auth_incomplete'/'training/rl-loop').glob(self.cell+'-*'))
        shutil.rmtree(inc_diag)
        self.shard_export('auth_incomplete', 'packs/bad_no_diag', '--split', 'train', world=old_world, code=1)

        # Positive: Export remaining formal train/dev/calibration with genuine 52e5426e producer!
        exp_t = self.shard_export('auth', 'packs/old_t', '--split', 'train', '--positions', '4', '3', world=old_world)
        self.assertEqual((exp_t['positions'], exp_t['producer_role'], exp_t['proof_contract'], exp_t['registration_gate']),
                         ([3, 4], 'earlier', shard.LEGACY_PROOF_CONTRACT, 'none-legacy-v1'))
        self.assertEqual(exp_t['binding']['code']['loop'], code.source.EARLIER[EARLIER])
        exp_d = self.shard_export('auth', 'packs/old_d', '--split', 'dev', world=old_world)
        self.assertEqual(exp_d['require_fork_replay'], [5, 6])
        # Mandatory fork proof on 52e5426e cannot be relaxed via --fork-replay none!
        exp_c = self.shard_export('auth', 'packs/old_c', '--split', 'calibration', world=old_world)
        self.assertEqual(exp_c['require_fork_replay'], [])

        # Negative 4: Remote current producer MUST NOT masquerade as 52e5426e to run a 52e5426e task pack!
        self.run_cli('parallel', 'shard-run',
                     '--shard', str(self.root/'packs/old_t'), '--seal', exp_t['task_seal'],
                     '--engine', self.engine, '--profile', str(self.profile),
                     '--work-dir', str(self.root/'remote/w_impersonate'),
                     '--output', str(self.root/'results/r_impersonate'), *FEW,
                     world=self.world(), code=1)
        self.assertIn('earlier', self.said)

        # Positive: Run all 3 shards on isolated remote root using clean 52e5426e producer!
        res_t = self.shard_run('packs/old_t', exp_t['task_seal'], 'remote/wt', 'results/rt',
                               '--producer', str(old), '--workers', '2', world=old_world)
        res_d = self.shard_run('packs/old_d', exp_d['task_seal'], 'remote/wd', 'results/rd',
                               '--producer', str(old), '--workers', '2', world=old_world)
        res_c = self.shard_run('packs/old_c', exp_c['task_seal'], 'remote/wc', 'results/rc',
                               '--producer', str(old), '--workers', '2', world=old_world)

        # Negative 5: Forged parent-as-fork proof on 52e5426e MUST be rejected even though 52e5426e lacks proofs.py!
        forged_p = self.root/'results/old_forged_parent_as_fork'
        shutil.copytree(self.root/'results/rd', forged_p)
        def parent_as_fork(extracted, body):
            it = body['items'][0]
            pf = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/pilot/replayed-forks/{it["job"]}.json.gz'
            doc = archive.read(pf)
            pf.unlink()
            archive.write(pf, dict(doc, branches=False, forks=0))
        bad_pf_seal = _repack_result(forged_p, parent_as_fork)
        self.shard_import('auth', 'results/old_forged_parent_as_fork', bad_pf_seal, world=old_world, code=1)
        self.assertIn('branches', self.said)
        self.assertEqual(self.snapshot_files(home), snap_before)

        # Negative 6: Forged summary outcome on 52e5426e calibration pack MUST be rejected by default authoritative replay!
        forged_cal = self.root/'results/old_forged_cal'
        shutil.copytree(self.root/'results/rc', forged_cal)
        def forge_cal_win(extracted, body):
            it = body['items'][0]
            gdir = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/reference/{it["split"]}/games/{it["artifact"]}'
            s_doc = archive.read(gdir/'summary.json.gz')
            r_doc = archive.read(gdir/'recording.json.gz', s_doc['recording'])
            seat = s_doc['job']['seat']
            alt_seat = s_doc['job']['against']
            new_winner = alt_seat if s_doc['winners'] == [seat] else seat
            new_target = 'win' if new_winner == seat else 'loss'
            opp_target = 'loss' if new_target == 'win' else 'win'
            s_doc['winners'] = [new_winner]
            s_doc['subject']['target'] = new_target
            s_doc['opponent']['target'] = opp_target
            for task_name in ('value', 'clone'):
                if task_name in r_doc:
                    rows_t, audit_t = r_doc[task_name][0]
                    for r in rows_t:
                        r['target'] = new_target
                    audit_t['target'] = new_target
            (gdir/'recording.json.gz').unlink()
            (gdir/'summary.json.gz').unlink()
            s_doc['recording'] = archive.write(gdir/'recording.json.gz', r_doc)
            archive.write(gdir/'summary.json.gz', s_doc)
        bad_cal_seal = _repack_result(forged_cal, forge_cal_win)
        self.shard_import('auth', 'results/old_forged_cal', bad_cal_seal, world=old_world, code=1)
        self.assertIn('the replay ended differently', self.said)
        self.assertEqual(self.snapshot_files(home), snap_before)

        # Positive: Authoritative import with --workers 2 on 52e5426e closes all 3 splits with native 9-field proofs!
        imp_t = self.shard_import('auth', 'results/rt', res_t['result_seal'], '--workers', '2', world=old_world)
        self.assertEqual((imp_t['published'], imp_t['published_proofs'], imp_t['closed_splits']),
                         ([3, 4], [3, 4], ['train']))
        self.assertEqual(imp_t['verified_replay']['observed_workers'], 2)
        imp_d = self.shard_import('auth', 'results/rd', res_d['result_seal'], '--workers', '2', world=old_world)
        self.assertEqual((imp_d['published'], imp_d['published_proofs'], imp_d['closed_splits']),
                         ([5, 6, 7, 8], [5, 6, 7, 8], ['dev']))
        imp_c = self.shard_import('auth', 'results/rc', res_c['result_seal'], '--workers', '2', world=old_world)
        self.assertEqual((imp_c['published'], imp_c['published_proofs'], imp_c['published_parent_proofs'],
                          imp_c['closed_splits']),
                         ([9, 10, 11, 12], [], [9, 10, 11, 12], ['calibration']))

        # No fabricated selection.json.gz, no rewritten pre-existing games/proofs/registration/diagnostic cell!
        self.assertFalse((home/'open/selection.json.gz').exists())
        after_home = self.snapshot_files(home)
        for k, v in snap_before.items():
            self.assertEqual(after_home[k], v, f'pre-existing file changed: {k}')
        self.assertEqual(self.snapshot_files(diag_home), diag_snap)

        # Complete single-machine 52e5426e baseline from same 2-game snapshot & verify byte-for-byte + quality parity!
        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, world=old_world)
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--branches', world=old_world)
        self.run_cli('original', 'replay', *common_s, '--split', 'dev', '--branches', world=old_world)
        self.run_cli('original', 'replay', *common_s, '--split', 'calibration', world=old_world)
        cmp_res = code.report.compare(archive, home, self.formal_home('single'))
        self.assertTrue(cmp_res['identical'], cmp_res)

        q_auth = self.run_cli('original', 'quality', '--sheet', str(self.path),
                              '--data-root', str(self.root/'auth'), world=old_world, code=3)
        q_single = self.run_cli('original', 'quality', '--sheet', str(self.path),
                                '--data-root', str(self.root/'single'), world=old_world, code=3)
        q_auth.pop('home')
        q_single.pop('home')
        self.assertEqual(q_auth, q_single)
        for head in ('clone', 'value', 'q'):
            for sp in ('train', 'dev', 'calibration'):
                self.assertNotIn(f'unproved-parents/{sp}', q_auth['admission']['heads'][head]['reasons'])
        self.assertNotIn('unproved-forks/train', q_auth['admission']['heads']['q']['reasons'])
        self.assertNotIn('unproved-forks/dev', q_auth['admission']['heads']['q']['reasons'])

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
                         ([1, 3, 4], [1, 3, 4], ['train']))

        # Compare against original single-machine failure + retry-failed!
        common_s = ['--part', 'formal', '--sheet', str(self.path), '--data-root', str(self.root/'single'),
                    '--engine', self.engine, '--profile', str(self.profile)]
        self.run_cli('original', 'collect', *common_s, '--split', 'train', '--upto', '2', world=fail_world)
        self.run_cli('original', 'collect', *common_s, '--split', 'train', '--retry-failed')
        self.run_cli('original', 'replay', *common_s, '--split', 'train', '--branches')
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


@SIM
class ShardMandatoryReplayAndPositionsTests(ShardCase):
    """Real unmodified 60s a4d23fc2 timeout forgery, Q-fork/payment forgery without require_fork_replay, and --positions."""

    def test_real_unmodified_60s_timeout_summary_forgery_rejected_by_default_import(self):
        """Real unmodified a4d23fc2 60s timeout/unresolved parent forged as conquest/win is rejected by default."""
        base = self.root/'real60'
        base.mkdir()
        s = small(1)
        s['common']['learner']['min_families'] = 1
        s['matrix']['cells'][0].update(limit_s=60, probes=[30])
        # Diagnostic cell runs 100% unmodified 60s real_sim games -> naturally ends in timeout/unresolved -> mode='parents'.
        s['matrix']['rules'] = dict(max_unresolved=1.0, min_outcome_families=0,
                                    max_undecided=0.0, min_contrast_families=1)
        s['matrix']['families'].update(train=1, dev=1, calibration=1)
        s['matrix']['policy']['families_per_update'] = 1
        s['formal']['families'].update(train=1, dev=1, calibration=1)
        s['formal']['policy']['families_per_update'] = 1
        s['formal']['fork_proof_families'] = dict(train=1, dev=1)
        sheets_dir = base/'sheets'
        sheets_dir.mkdir()
        sheet_p = sheets_dir/'open-study-real60.json'
        sheet_p.write_text(json.dumps(s), encoding='utf8')
        cell = s['matrix']['cells'][0]['name']

        real_world = base/'world-real60.json'
        real_world.write_text(json.dumps(dict(sheets=str(sheets_dir), producer=str(ROOT), real_sim=True)))
        common = ['--sheet', str(sheet_p), '--engine', self.engine, '--profile', str(self.profile)]

        # Freeze, collect, replay diagnostic cell with 100% unmodified AOE2_sim a4d23fc2, then freeze formal.
        _run_host(real_world, self.env, 'original', 'freeze', *common, '--data-root', str(base/'auth'))
        _run_host(real_world, self.env, 'original', 'collect', '--part', cell, *common, '--data-root', str(base/'auth'))
        _run_host(real_world, self.env, 'original', 'replay', '--part', cell, *common,
                  '--data-root', str(base/'auth'), '--branches')
        st, _ = _run_host(real_world, self.env, 'original', 'status', '--sheet', str(sheet_p),
                          '--data-root', str(base/'auth'))
        self.assertEqual((st['status'], st['mode']), ('selected', 'parents'))
        _run_host(real_world, self.env, 'original', 'freeze', '--part', 'formal', *common,
                  '--data-root', str(base/'auth'))
        shutil.copytree(base/'auth', base/'single')

        auth_cli = ['--part', 'formal', '--sheet', str(sheet_p), '--data-root', str(base/'auth'),
                    '--engine', self.engine, '--profile', str(self.profile), *FEW]
        # Explicit --positions 1 export (also verifies Fix #3 with zero KeyError!).
        exp, _ = _run_host(real_world, self.env, 'parallel', 'shard-export', *auth_cli,
                           '--positions', '1', '--output', str(base/'packs/p1'))
        self.assertEqual((exp['positions'], exp['require_fork_replay']), ([1], []))

        # Remote isolated run in 100% unmodified AOE2_sim a4d23fc2 -> real 60s timeout/unresolved!
        res, _ = _run_host(real_world, self.env, 'parallel', 'shard-run',
                           '--shard', str(base/'packs/p1'), '--seal', exp['task_seal'],
                           '--engine', self.engine, '--profile', str(self.profile),
                           '--work-dir', str(base/'remote/w1'), '--output', str(base/'results/r1'), *FEW)
        self.assertEqual(res['played'], [1])

        # Copy legitimate pack and forge ONLY summary (timeout->conquest/win) + π/V targets, keeping evidence & checksum intact!
        forged = base/'results/r1_forged_win'
        shutil.copytree(base/'results/r1', forged)
        orig_ev_bytes = []

        def forge_timeout_to_win(extracted, body):
            it = body['items'][0]
            gdir = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/reference/{it["split"]}/games/{it["artifact"]}'
            orig_ev_bytes.append((gdir/'evidence.json.gz').read_bytes())
            s_doc = archive.read(gdir/'summary.json.gz')
            self.assertEqual((s_doc['status'], s_doc['ending'], s_doc['subject']['target']),
                             ('timeout', 'timeout', 'unresolved'))
            r_doc = archive.read(gdir/'recording.json.gz', s_doc['recording'])
            seat = s_doc['job']['seat']
            s_doc['status'] = 'win'
            s_doc['winners'] = [seat]
            s_doc['ending'] = 'conquest'
            s_doc['subject']['target'] = 'win'
            s_doc['opponent']['target'] = 'loss'
            for task_name in ('value', 'clone'):
                if task_name in r_doc:
                    rows_t, audit_t = r_doc[task_name][0]
                    for r in rows_t:
                        r['target'] = 'win'
                    audit_t['target'] = 'win'
                    audit_t['ending'] = 'conquest'
            (gdir/'recording.json.gz').unlink()
            (gdir/'summary.json.gz').unlink()
            s_doc['recording'] = archive.write(gdir/'recording.json.gz', r_doc)
            archive.write(gdir/'summary.json.gz', s_doc)
            self.assertEqual((gdir/'evidence.json.gz').read_bytes(), orig_ev_bytes[0])

        forged_seal = _repack_result(forged, forge_timeout_to_win)

        fhome = next((base/'auth'/'training/rl-loop').glob(s['formal']['name']+'-*'))
        fdesk = base/'auth'/'training/rl-loop-parallel'/fhome.name
        snap_home = self.snapshot_files(fhome)
        snap_attempts = self.snapshot_files(fdesk/'attempts')
        status_before, _ = _run_host(real_world, self.env, 'parallel', 'shard-status',
                                     '--part', 'formal', '--sheet', str(sheet_p), '--data-root', str(base/'auth'))

        # DEFAULT shard-import (NO --verify-replay flag!) MUST REJECT the forged conquest/win pack!
        _, err_out = _run_host(real_world, self.env, 'parallel', 'shard-import', *auth_cli,
                               '--result', str(forged), '--seal', forged_seal, code=1)
        self.assertIn('the replay ended differently', err_out)
        self.assertEqual(self.snapshot_files(fhome), snap_home)
        self.assertEqual(self.snapshot_files(fdesk/'attempts'), snap_attempts)
        status_after, _ = _run_host(real_world, self.env, 'parallel', 'shard-status',
                                    '--part', 'formal', '--sheet', str(sheet_p), '--data-root', str(base/'auth'))
        self.assertEqual(status_after, status_before)

        # Python API MUST also refuse disabling verify_replay=False!
        with self.assertRaises(ValueError):
            shard.import_shard(object(), {}, engine=self.engine, profile=self.profile,
                               result_dir=forged, seal=forged_seal, verify_replay=False)

        # Importing the UNMODIFIED legitimate pack succeeds with real timeout/unresolved preserved and parent proof written!
        imp, _ = _run_host(real_world, self.env, 'parallel', 'shard-import', *auth_cli,
                           '--result', str(base/'results/r1'), '--seal', res['result_seal'])
        self.assertEqual((imp['published'], imp['published_proofs'], imp['published_parent_proofs']),
                         ([1], [], [1]))
        self.assertEqual(imp['verified_replay']['parent_only'], [1])
        self.assertEqual(imp['progress']['splits']['train']['unresolved'], 1)
        self.assertEqual(imp['progress']['splits']['train']['replayed'], 1)

        # Compare byte-for-byte against single-machine unmodified a4d23fc2 original collect + replay!
        _run_host(real_world, self.env, 'original', 'collect', '--part', 'formal', *common,
                  '--data-root', str(base/'single'), '--upto', '1')
        _run_host(real_world, self.env, 'original', 'replay', '--part', 'formal', *common,
                  '--data-root', str(base/'single'), '--upto', '1')
        shome = next((base/'single'/'training/rl-loop').glob(s['formal']['name']+'-*'))
        self.assertTrue(code.report.compare(archive, fhome, shome)['identical'])

    def test_non_mandatory_q_fork_outcome_and_payment_forgeries_and_economy_forgery_rejected_by_default(self):
        """Even when require_fork_replay=False, Q-fork outcome/payment forgeries & economy forgery are rejected by default."""
        self.clone_frozen('auth')
        # Positions 1..2 are mandatory fork proof; 3..4 have require_fork_replay=False yet carry real Q forks & payments!
        self.shard_export('auth', 'packs/forbid_relax', '--positions', '1', '--fork-replay', 'none', code=1)
        self.assertIn('mandatory formal fork proof', self.said)

        exp = self.shard_export('auth', 'packs/s34', '--positions', '4', '3', '--fork-replay', 'none')
        self.assertEqual((exp['positions'], exp['require_fork_replay']), ([3, 4], []))
        res = self.shard_run('packs/s34', exp['task_seal'], 'remote/w34', 'results/r34', '--workers', '2')
        self.assertEqual(res['forks_replayed'], [])

        snap_home = self.snapshot_files(self.formal_home('auth'))
        snap_attempts = self.snapshot_files(self.formal_desk('auth')/'attempts')
        status_before = self.shard_status('auth')
        full_status_before = self.run_cli('parallel', 'status', *self.auth_args('auth', need_engine=False, need_few=False))

        def assert_untouched():
            self.assertEqual(self.snapshot_files(self.formal_home('auth')), snap_home)
            self.assertEqual(self.snapshot_files(self.formal_desk('auth')/'attempts'), snap_attempts)
            self.assertEqual(self.shard_status('auth'), status_before)
            self.assertEqual(
                self.run_cli('parallel', 'status', *self.auth_args('auth', need_engine=False, need_few=False)),
                full_status_before)

        # Attack A: Tamper Q-fork outcome (final/target) on require_fork_replay=False pack while parent evidence/checksum unchanged!
        c_out = self.root/'results/forged_q_outcome_nofork'
        shutil.copytree(self.root/'results/r34', c_out)
        mut_out = [False]

        def mutate_q_outcome(extracted, body):
            from training.loop import comparison
            from training.loop.branches import execution_group
            for it in body['items']:
                pos, sp, art, job_key = it['ordinal'], it['split'], it['artifact'], it['job']
                gdir = extracted/f'items/{pos:04}-{job_key}/reference/{sp}/games/{art}'
                s_doc = archive.read(gdir/'summary.json.gz')
                ev = archive.read(gdir/'evidence.json.gz', s_doc['evidence'])
                rec = archive.read(gdir/'recording.json.gz', s_doc['recording'])
                if not ev['branches']:
                    continue
                ev_snap_before = digest(ev['snapshot'])
                r0 = ev['branches'][0][0]
                r0['final'] = 'a' * 64 if r0['final'] != 'a' * 64 else 'b' * 64
                r0['target'] = 'loss' if r0['target'] == 'win' else 'win'
                r0['score'] = 1.0 if r0['target'] == 'win' else -1.0
                rec['q'] = deepcopy(ev['branches'])
                for p in ev['probes']:
                    if p['status'] == 'branched':
                        p['attempts'] = digest([attempt_record(r) for r in ev['branches'][0]])
                        p['comparison'] = comparison.compare(ev['branches'][0])
                        p['execution'] = execution_group(ev['branches'][0], p['tick'])
                        break
                self.assertEqual(digest(ev['snapshot']), ev_snap_before)
                s_doc['probes'] = deepcopy(ev['probes'])
                (gdir/'evidence.json.gz').unlink()
                (gdir/'recording.json.gz').unlink()
                (gdir/'summary.json.gz').unlink()
                s_doc['evidence'] = archive.write(gdir/'evidence.json.gz', ev)
                s_doc['recording'] = archive.write(gdir/'recording.json.gz', rec)
                archive.write(gdir/'summary.json.gz', s_doc)
                mut_out[0] = True
                break

        seal_out = _repack_result(c_out, mutate_q_outcome)
        self.assertTrue(mut_out[0])
        # Reject under BOTH serial (--workers 1) and parallel (--workers 2) default import!
        self.shard_import('auth', 'results/forged_q_outcome_nofork', seal_out, code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        assert_untouched()
        self.shard_import('auth', 'results/forged_q_outcome_nofork', seal_out, '--workers', 2, '--branch-parallel', code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        assert_untouched()
        self.shard_import('auth', 'results/forged_q_outcome_nofork', seal_out, '--workers', '2', code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        assert_untouched()

        # Attack B: Tamper Q-fork payment receipt (`execution`) on require_fork_replay=False pack while parent unchanged!
        c_pay = self.root/'results/forged_q_payment_nofork'
        shutil.copytree(self.root/'results/r34', c_pay)
        mut_pay = [False]

        def mutate_q_payment(extracted, body):
            from training.loop import comparison
            from training.loop.branches import execution_group
            for it in body['items']:
                pos, sp, art, job_key = it['ordinal'], it['split'], it['artifact'], it['job']
                gdir = extracted/f'items/{pos:04}-{job_key}/reference/{sp}/games/{art}'
                s_doc = archive.read(gdir/'summary.json.gz')
                ev = archive.read(gdir/'evidence.json.gz', s_doc['evidence'])
                rec = archive.read(gdir/'recording.json.gz', s_doc['recording'])
                if not ev['branches']:
                    continue
                ev_snap_before = digest(ev['snapshot'])
                r0 = ev['branches'][0][0]
                ex = r0['execution']
                # Valid payment modification keeping valid_execution schema & invariants intact!
                ex['submitted'] += 1
                ex['accepted'] += 1
                ex['paid'] += 1
                ex['line_paid'] += 1
                ex['charged'] += 1
                ex['accepted_digest'] = digest(['forged-accepted', pos])
                ex['paid_digest'] = digest(['forged-paid', pos])
                ex['line_paid_digest'] = digest(['forged-line-paid', pos])
                # Append a valid charged turn within (0, stop - tick)
                tick = next(p['tick'] for p in ev['probes'] if p['status'] == 'branched')
                span = ex['stop'] - tick
                t_rel = max(0, span - 1)
                ex['turns'] = list(ex['turns']) + [[t_rel, digest(['forged-turn', pos]), digest(['forged-pay', pos]), []]]
                rec['q'] = deepcopy(ev['branches'])
                for p in ev['probes']:
                    if p['status'] == 'branched':
                        p['attempts'] = digest([attempt_record(r) for r in ev['branches'][0]])
                        p['comparison'] = comparison.compare(ev['branches'][0])
                        p['execution'] = execution_group(ev['branches'][0], p['tick'])
                        break
                self.assertEqual(digest(ev['snapshot']), ev_snap_before)
                s_doc['probes'] = deepcopy(ev['probes'])
                (gdir/'evidence.json.gz').unlink()
                (gdir/'recording.json.gz').unlink()
                (gdir/'summary.json.gz').unlink()
                s_doc['evidence'] = archive.write(gdir/'evidence.json.gz', ev)
                s_doc['recording'] = archive.write(gdir/'recording.json.gz', rec)
                archive.write(gdir/'summary.json.gz', s_doc)
                mut_pay[0] = True
                break

        seal_pay = _repack_result(c_pay, mutate_q_payment)
        self.assertTrue(mut_pay[0])
        self.shard_import('auth', 'results/forged_q_payment_nofork', seal_pay, code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        assert_untouched()
        self.shard_import('auth', 'results/forged_q_payment_nofork', seal_pay, '--workers', 2, '--branch-parallel', code=1)
        self.assertIn('a replayed fork ended differently', self.said)
        assert_untouched()

        # Attack C: Tamper summary['economy'] and re-seal -> rejected by default import!
        c_eco = self.root/'results/forged_economy'
        shutil.copytree(self.root/'results/r34', c_eco)

        def mutate_economy(extracted, body):
            it = body['items'][0]
            gdir = extracted/f'items/{it["ordinal"]:04}-{it["job"]}/reference/{it["split"]}/games/{it["artifact"]}'
            s_doc = archive.read(gdir/'summary.json.gz')
            s_doc['economy'] = dict(second=10, workers=99, income=9999, military=50, losses=0,
                                    age=3, opportunities=1, completed=1)
            (gdir/'summary.json.gz').unlink()
            archive.write(gdir/'summary.json.gz', s_doc)

        seal_eco = _repack_result(c_eco, mutate_economy)
        self.shard_import('auth', 'results/forged_economy', seal_eco, code=1)
        self.assertIn('economy snapshot disagrees', self.said)
        assert_untouched()
        self.shard_import('auth', 'results/forged_economy', seal_eco, '--workers', 2, '--branch-parallel', code=1)
        self.assertIn('economy snapshot disagrees', self.said)
        assert_untouched()

        # Legitimate unmodified r34 imports cleanly with parallel --workers 2 and stays staged (waiting) until 1..2!
        imp34 = self.shard_import('auth', 'results/r34', res['result_seal'], '--workers', '2')
        self.assertEqual((imp34['published'], imp34['waiting'], imp34['verified_replay']['with_forks'],
                          imp34['verified_replay']['observed_workers']),
                         ([], [3, 4], [3, 4], 2))
        self.assertEqual(self.snapshot_files(self.formal_home('auth')), snap_home)

    def test_explicit_positions_single_multiple_unordered_leased_active_duplicate_and_default_count(self):
        """Explicit --positions (1, multiple, out-of-order) works; leased/active/duplicate/mixed-flags refused."""
        self.clone_frozen('auth')

        # 1. Single legal unleased --positions 1 (previously crashed with KeyError: 1!).
        exp1 = self.shard_export('auth', 'packs/p1', '--positions', '1')
        self.assertEqual((exp1['positions'], exp1['require_fork_replay']), ([1], [1]))

        # 2. Multiple out-of-order legal --positions 4 2 -> sorted ascending [2, 4]!
        exp24 = self.shard_export('auth', 'packs/p24', '--positions', '4', '2')
        self.assertEqual((exp24['positions'], exp24['require_fork_replay']), ([2, 4], [2]))

        # 3. Already-leased position refused with clean ValueError citing shard_id (never KeyError!).
        self.shard_export('auth', 'packs/bad_leased', '--positions', '1', code=1)
        self.assertIn('already leased by active shard', self.said)
        self.assertIn(exp1['shard_id'], self.said)
        self.assertNotIn('KeyError', self.said)

        # 4. Duplicate --positions refused cleanly.
        self.shard_export('auth', 'packs/bad_dup', '--positions', '3', '3', code=1)
        self.assertIn('duplicate positions', self.said)

        # 5. Combining --positions with --count or --skip refused cleanly.
        self.shard_export('auth', 'packs/bad_cnt', '--positions', '3', '--count', '1', code=1)
        self.assertIn('cannot be combined', self.said)
        self.shard_export('auth', 'packs/bad_skip', '--positions', '3', '--skip', '1', code=1)
        self.assertIn('cannot be combined', self.said)

        # 6. Out-of-scope --split train --positions 5 refused cleanly.
        self.shard_export('auth', 'packs/bad_scope', '--split', 'train', '--positions', '5', code=1)
        self.assertIn('outside requested formal', self.said)

        # 7. Import [2, 4] out-of-order while [1] is still open -> [2, 4] become active staged attempts (waiting)!
        res24 = self.shard_run('packs/p24', exp24['task_seal'], 'remote/w24', 'results/r24', '--workers', '2')
        imp24 = self.shard_import('auth', 'results/r24', res24['result_seal'])
        self.assertEqual((imp24['published'], imp24['waiting']), ([], [2, 4]))

        # 8. Requesting staged waiting position 2 hits active_attempts[2] refusal cleanly (never KeyError!).
        self.shard_export('auth', 'packs/bad_active', '--positions', '2', code=1)
        self.assertIn('already has an active/staged attempt', self.said)
        self.assertNotIn('KeyError', self.said)

        # 9. Default count (no --count, no --positions) on --split train picks remaining unclaimed [3]!
        exp3 = self.shard_export('auth', 'packs/p3', '--split', 'train')
        self.assertEqual(exp3['positions'], [3])

        # 10. End-to-end completion of --positions 1 and [3] publishes [1, 2, 3, 4] in frozen order and closes train!
        res1 = self.shard_run('packs/p1', exp1['task_seal'], 'remote/w1', 'results/r1', '--workers', '1')
        res3 = self.shard_run('packs/p3', exp3['task_seal'], 'remote/w3', 'results/r3', '--workers', '1')
        imp3 = self.shard_import('auth', 'results/r3', res3['result_seal'])
        self.assertEqual((imp3['published'], imp3['waiting']), ([], [2, 3, 4]))
        imp1 = self.shard_import('auth', 'results/r1', res1['result_seal'])
        self.assertEqual((imp1['published'], imp1['published_proofs'], imp1['waiting'], imp1['closed_splits']),
                         ([1, 2, 3, 4], [1, 2, 3, 4], [], ['train']))


@SIM
class ShardBranchParallelTests(ShardCase):
    """Unmodified real 60 s games, synthetic public sheet only, no clock or outcome substitutions."""
    FIXTURE_KEY = 'shard-real-60-q'
    SHEET_OPTIONS = dict(real_sim=True)

    def test_four_real_parents_pack_proof_and_process_parity(self):
        self.clone_frozen('lease')
        export = self.shard_export('lease', 'task', '--split', 'train')
        positions = [1, 2, 3, 4]
        self.assertEqual((export['positions'], export['require_fork_replay']), (positions, [1, 2]))
        arms = [('serial', 1, []), ('one', 1, ['--branch-parallel']), ('two', 2, ['--branch-parallel'])]
        for n in (4, 8):
            if (guard.cpu_slots() >= n+1 and guard.memory() >= (1+n*.25)*guard.GIB
                    and shutil.disk_usage(self.root).free > 2*guard.GIB):
                arms.append((str(n), n, ['--branch-parallel']))
            else:
                print(f'{n} workers not covered (quota or resources)', file=sys.stderr)
        for arm, n, flags in arms:
            # Every arm imports the same lease in an isolated copy of the disposable test root.
            shutil.copytree(self.root/'lease', self.root/arm)
            args = ['--workers', n, *flags]
            work, result = 'work-'+arm, 'result-'+arm
            started = time.monotonic()
            remote = self.shard_run('task', export['task_seal'], work, result, *args)
            returned = time.monotonic()
            self.assertEqual(remote['played'], positions)
            self.assertEqual(remote['forks_replayed'], [1, 2])
            for name in (shard.RESULT_INDEX, shard.RESULT_TAR):
                self.assertEqual(ledger.describe(self.root/result/name), ledger.describe(self.root/'result-serial'/name))
            imp = self.shard_import(arm, result, remote['result_seal'], *args)
            elapsed = time.monotonic()-returned
            self.assertEqual((imp['published'], imp['published_proofs'], imp['closed_splits']),
                             (positions, positions, ['train']))
            verified = imp['verified_replay']
            self.assertEqual(verified['with_forks'], positions)  # including the two without a remote proof
            home = self.formal_home(arm)
            if arm != 'serial':
                same = code.report.compare(archive, self.formal_home('serial'), home)
                self.assertTrue(same['identical'], same)
                self.assertEqual((same['games'], same['proofs'], same['forks']), (4, 4, 12))
            summaries = [archive.read(p) for p in (home/'reference/train/games').glob('*/summary.json.gz')]
            self.assertEqual(len({digest(s['job']) for s in summaries}), 4)
            for s in summaries:
                self.assertEqual((s['ending'], s['subject']['target']), ('timeout', 'unresolved'))
                self.assertEqual(len(s['probes']), 1)
                probe = s['probes'][0]
                self.assertEqual((probe['status'], len(set(probe['choices']))), ('branched', 3))
                self.assertGreaterEqual(probe['execution']['paid_variants'], 2)
                folder = home/'reference/train/games'/s['artifact']
                ev = archive.read(folder/'evidence.json.gz', s['evidence'])
                self.assertEqual(archive.read(folder/'recording.json.gz', s['recording'])['q'], ev['branches'])
                self.assertTrue(all(r['target'] == 'unresolved' for r in ev['branches'][0]))
                self.assertIsNone(proofs.problem(home, archive.read(home/'protocol.json.gz'),
                                                 archive.read(home/'pilot/order.json.gz'), s['job'], s,
                                                 proofs.FORKS, lambda: ev))
            for report, root, event, expected in (
                    (remote, self.root/work, 'piece_done' if n > 1 else 'completed', 24 if n > 1 else 4),
                    (verified, self.formal_desk(arm), 'verify_piece_done' if n > 1 else 'verify_done', 16 if n > 1 else 4)):
                rows = [r for r in ledger.events(root)[0] if r['event'] == event]
                act = report['activity']
                self.assertEqual(report['branch_parallel'], n > 1)
                self.assertEqual((len(rows), len({(r['position'], r['unit']) for r in rows}),
                                  act['tasks'], act['measured']), (expected,)*4)
                self.assertTrue(all(r['pid'] > 0 and r['end_ns'] > r['begin_ns'] and r['cpu_ns'] > 0
                                    and r['processor_seconds'] > 0 for r in rows))
                self.assertLessEqual(act['peak'], n)
                print(json.dumps(dict(arm=arm, workers=n, event=event, summary={k: report[k] for k in
                                      ('seconds', 'processor_seconds', 'peak', 'activity')}, workers_seen=rows,
                                      run_wall=returned-started, import_wall=elapsed,
                                      result_seal=remote['result_seal'])), file=sys.stderr)
                if n > 1 and guard.cpu_slots() >= 2:
                    self.assertGreaterEqual(len(act['cpu_forks']), 2)
                    self.assertGreater(act['branch_overlap_seconds'], 0)
                    self.assertGreaterEqual(len(act['cpu_mixed']), 2)
                    self.assertGreater(act['parent_branch_seconds'], 0)
            dup = self.shard_import(arm, result, remote['result_seal'], *args)
            self.assertEqual((dup['status'], dup['changed']), ('duplicate', False))

    def test_shard_branch_recovery_degradation_and_gap(self):
        self.clone_frozen('auth')
        early = self.shard_export('auth', 'early', '--positions', 1, 2)
        late = self.shard_export('auth', 'late', '--positions', 3, 4)
        args = ['--workers', 2, '--branch-parallel']
        jobs = sheets.jobs(archive.read(self.formal_home('auth')/'protocol.json.gz')['plan'])
        key = f'{jobs[2]["seed"]}-{int(jobs[2]["reverse"])}'
        run = ('late', late['task_seal'], 'w', 'r', *args)
        died = self.shard_run(*run, '--max-games', 1, world=self.world(branch_dies=[key+'-p0-c2']), code=1)
        self.assertEqual((died['status'], died['started']), ('incomplete', 1))
        self.assertFalse((self.root/'r').exists())
        resumed = self.shard_run(*run, world=self.world(cpu_slots=1))
        self.assertGreaterEqual(resumed['reused_units'], 2)
        self.assertEqual(resumed['peak']['workers'], 1)
        before = self.snapshot_files(self.formal_home('auth'))
        bring = ('auth', 'r', resumed['result_seal'], *args)
        paused = self.shard_import(*bring, '--job-minutes', .001, code=75)
        self.assertEqual((paused['stopped'], paused['paused']['replayed']), ('timeout', []))
        wait = self.shard_import(*bring, world=self.world(cpu_slots=1))
        self.assertEqual((wait['published'], wait['waiting'], wait['verified_replay']['observed_workers']),
                         ([], [3, 4], 1))
        self.assertEqual(before, self.snapshot_files(self.formal_home('auth')))
        first = self.shard_run('early', early['task_seal'], 'w1', 'r1', *args)
        closed = self.shard_import('auth', 'r1', first['result_seal'], *args)
        self.assertEqual((closed['published'], closed['published_proofs']), ([1, 2, 3, 4], [1, 2, 3, 4]))


if __name__ == '__main__':
    unittest.main()
