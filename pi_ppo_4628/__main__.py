"""Research-only PPO for SIM 4628b3e. Plan and public checks need no Torch or private input."""
import argparse
from pathlib import Path
import sys
import zlib

from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from training.loop.protocol import digest, encode, require, sealed

from . import bridge, probe, registration as reg


def execute(args):
    seeds = reg.openings(args.rounds)
    if args.action == 'check':
        _, report = probe.check(args.engine, args.profile)
        return dict(**reg.FLAGS, status='checked', registration=reg.registration(), control=report)
    require(1 <= args.batch <= 256 and 1 <= args.workers <= 4, 'expected batch 1..256 and workers 1..4')
    try:
        from pi_ppo import plan, __main__ as producer
    except ModuleNotFoundError as exc:
        if exc.name != 'pi_ppo':
            raise
        reason = 'missing #218 pi_ppo package on this BOT build'
        if args.action == 'plan':
            return dict(status='planned', registration=reg.registration(), openings=seeds,
                        requested=dict(device=args.device, batch=args.batch, workers=args.workers),
                        runtime=dict(status='BLOCKED', reason=reason))
        raise ValueError(reason) from exc
    config = bridge.protocol(plan, args.device, args.batch, args.workers)
    attempts = bridge.schedules(plan, config, args.rounds, seeds)
    if args.action == 'plan':
        return dict(status='planned', registration=config, openings=seeds, attempts=attempts)
    require(sys.platform == 'linux', 'Linux required for PPO')
    study, _ = probe.check(args.engine, args.profile)
    config['torch'] = producer.runtime(args.device)
    warm, config = bridge.bind(study, args.result, config)
    if args.action == 'bind':
        return dict(status='bound', protocol=digest(config), config=config)
    root = bridge.output(args.out, args.engine, args.profile, args.result)
    create = args.action in ('sample', 'run')
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(workers=args.workers))
        budget.room(start=True)
        # Use #218's own path, link and immutable protocol checks. No archive migration mode.
        producer._prepare(root, config, create)
        return producer.Cycle(root, study, warm, config, budget).execute(args.action, args.rounds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'check', 'bind', 'sample', 'fit', 'audit', 'run', 'verify'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--rounds', type=int, default=1)
        if name != 'check':
            cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
            cmd.add_argument('--batch', type=int, default=128)
            cmd.add_argument('--workers', type=int, default=2)
        if name != 'plan':
            cmd.add_argument('--engine', type=Path, required=True)
            cmd.add_argument('--profile', type=Path, required=True)
        if name not in ('plan', 'check'):
            cmd.add_argument('--result', type=Path, required=True, help='original accepted adaptation JSON')
            if name != 'bind':
                cmd.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except (ValueError, LookupError, OSError, ImportError, RuntimeError, EOFError, zlib.error,
            TypeError, AttributeError, KeyboardInterrupt) as exc:
        result = dict(**reg.FLAGS, status='BLOCKED', reason=str(exc)[:512] or 'interrupted')
    print(encode(sealed(result)).decode())
    return {'BLOCKED': 3, 'held': 4}.get(result.get('status'), 0)


if __name__ == '__main__':
    sys.exit(main())
