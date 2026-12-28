"""Linux research-only PPO. The plan command is read-only and needs no simulator or Torch."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import stat
import sys
import zlib

from pi_match.runtime import _safe_path
from pi_parallel.runner import Budget, Limits
from pi_parallel.store import TEMP, _locked
from training.loop import archive
from training.loop.protocol import digest, encode, require, sealed
from training.open_parallel import guard

from . import plan
from .cycle import Cycle


def runtime(device):
    os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    if device == 'cuda':
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    try:
        import torch
    except ImportError as exc:
        raise guard.Paused('missing-torch', f'{device} requested but Torch unavailable') from exc
    torch.set_num_threads(1)
    if device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise guard.Paused('no-cuda', 'CUDA requested but unavailable')
        # Keep the native propensity check on the same FP32 tolerances as CPU.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    return str(torch.__version__)


def _prepare(root, config, create, *, reuse=False, verify=False):
    marker = root/'pi-ppo.json.gz'
    if not marker.exists():
        require(create and all(p.name.startswith('.partial-') for p in root.iterdir()),
                'need empty or bound research output')
    linked = {}
    for p in root.rglob('*'):
        info = p.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        require(stat.S_ISREG(info.st_mode) and info.st_nlink <= 2, 'unsafe research archive path')
        if info.st_nlink == 2:
            linked.setdefault((p.parent, info.st_dev, info.st_ino), []).append(p.name)
    # SIGKILL between archive.write's link and unlink can leave its temporary
    # name beside the final file. Accept exactly that pair without deleting it.
    for names in linked.values():
        require(len(names) == 2 and any(TEMP.fullmatch(n) for n in names)
                and any(n.endswith('.json.gz') for n in names), 'foreign archive link')
    if reuse:
        # Old evidence must still match every original setting. Publish the
        # new audit separately, never replace the producer's sealed plan.
        original = dict(config, adapter=plan.ADAPTER_214)
        del original['verification']
        archive.read(marker, digest(original))
        config = dict(config, reuse_214=digest(original))
        marker = root/'pi-ppo-217.json.gz'
        if verify and not marker.exists():
            return config  # read-only verification of an unmodified archive
    if create:
        archive.write(marker, config)
    archive.read(marker, digest(config))
    return config


def execute(args):
    config = plan.protocol(args.device, args.batch, args.workers)
    if args.action == 'plan':
        return dict(config=config, attempts=list(plan.schedules(config, args.rounds)))
    require(sys.platform == 'linux' and args.rounds > 0, 'expected Linux and positive round count')
    config['torch'] = runtime(args.device)
    root = _safe_path(args.out)
    protected = [Path(__file__).resolve().parents[1], args.engine, args.profile, args.result]
    require(not {p.casefold() for p in root.parts}.intersection(('.git', 'rl-loop', 'rl-loop-parallel'))
            and all(not root.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(root)
                    for p in protected), 'choose a separate research output outside inputs and study')
    create = args.action in ('sample', 'run')
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(workers=args.workers))
        budget.room(start=True)
        study, warm = plan.load(args.engine, args.profile, args.result)
        config = _prepare(root, config, create, reuse=args.reuse_214, verify=args.action == 'verify')
        return Cycle(root, study, warm, config, budget).execute(args.action, args.rounds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'sample', 'fit', 'audit', 'run', 'verify'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
        cmd.add_argument('--batch', type=int, default=128)
        cmd.add_argument('--workers', type=int, default=2, help='maximum CPU simulator processes (1..4)')
        cmd.add_argument('--rounds', type=int, default=1, help='cumulative attempt ceiling or single stage round')
        if name != 'plan':
            cmd.add_argument('--reuse-214', action='store_true',
                             help='recheck a copy of the pinned PR 214 archive with separate receipts')
            for field in ('engine', 'profile', 'result', 'out'):
                cmd.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except (guard.Paused, KeyboardInterrupt) as exc:
        result = dict(**plan.FLAGS, status='blocked', reason=str(exc) or 'interrupted')
    except (ValueError, LookupError, OSError, ImportError, RuntimeError, EOFError, zlib.error, TypeError) as exc:
        result = dict(**plan.FLAGS, status='blocked', reason=str(exc)[:512])
    print(encode(sealed(result)).decode())
    return {'blocked': 3, 'held': 4}.get(result.get('status'), 0)


if __name__ == '__main__':
    sys.exit(main())
