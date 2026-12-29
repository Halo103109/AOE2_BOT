"""Dark-age land PPO against public simulator opponents. Research only."""
import argparse
from pathlib import Path
import sys
import zlib

from four_net.plan import bot
from pi_match.runtime import _safe_path
from pi_parallel.runner import Budget, Limits, ParentFailed
from pi_parallel.store import _locked
from pi_ppo import __main__ as producer
from training.loop.protocol import digest, encode, require, sealed

from . import domain, plan, store
from .cycle import Cycle


def execute(args):
    p = plan.protocol(args.opponents, device=args.device, batch=args.batch, workers=args.workers)
    if args.action == 'plan':
        return dict(**plan.FLAGS, status='planned', registration=p, budget=plan.budget(args.rounds),
                    attempts=plan.schedules(p, args.rounds))
    require(sys.platform == 'linux', 'Linux required')
    p['torch'] = producer.runtime(args.device)
    if args.device == 'cuda':
        import torch
        p['gpu'] = dict(name=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                        cuda=torch.version.cuda)
    p['bot'] = bot()
    require(not p['bot']['dirty'], 'use a clean BOT checkout')
    inputs = _safe_path(args.engine), _safe_path(args.result)
    study, warm, p = domain.bind(p, *inputs)
    if args.action == 'bind':
        return dict(**plan.FLAGS, status='bound', registration=p, protocol=digest(p))
    require(digest(p) == args.protocol, 'different bound protocol')
    require(1 <= args.rounds <= plan.MAX_ROUNDS, 'invalid cumulative budget')
    root = store.output(args.out, *inputs, create=args.action == 'run')
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(**p['resources']))
        budget.room(start=True)
        report = Cycle(root, study, warm, p, budget).execute(args.action, args.rounds)
        return dict(report, resources=budget.describe())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'bind', 'run', 'verify'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--opponents', nargs=2, choices=plan.OPPONENTS, default=plan.DEFAULT,
                         help='two distinct built-in controllers, six families each')
        cmd.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
        cmd.add_argument('--batch', type=int, default=128, help='optimizer minibatch size (1..256)')
        cmd.add_argument('--workers', type=int, default=4, help='maximum simulator workers (1..4)')
        if name != 'bind':
            cmd.add_argument('--rounds', type=int, default=1, help='cumulative attempt ceiling (1..1024)')
        if name != 'plan':
            cmd.add_argument('--engine', type=Path, required=True, help='clean SIM 4628b3e checkout')
            cmd.add_argument('--result', type=Path, required=True, help='accepted 88+32 adaptation JSON')
        if name in ('run', 'verify'):
            cmd.add_argument('--protocol', required=True, help='body.protocol from bind')
            cmd.add_argument('--out', type=Path, required=True, help='exclusive land PPO archive')
    args = parser.parse_args(argv)
    try:
        report = execute(args)
    except (ValueError, LookupError, OSError, ImportError, RuntimeError, EOFError, zlib.error,
            TypeError, AttributeError, KeyboardInterrupt, ParentFailed) as exc:
        report = dict(**plan.FLAGS, status='blocked', reason=str(exc)[:512] or 'interrupted')
    print(encode(sealed(report)).decode())
    return {'blocked': 3, 'held': 4, 'stopped': 5}.get(report['status'], 0)


if __name__ == '__main__':
    sys.exit(main())
