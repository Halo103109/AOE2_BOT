"""Paired research pilot for SIM 4628b3e. Run one stage at a time.

The run alias only samples. Request fit and audit separately after reviewing each gate.
Only plan needs neither Torch nor the engine.
"""
import argparse
from pathlib import Path
import sys
import zlib

from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from pi_ppo import __main__ as producer
from pi_ppo_4628 import bridge, probe, registration as reg
from training.loop.protocol import encode, require, sealed

from . import plan, trial


def execute(args):
    config = plan.protocol(args.device, args.batch, args.workers)
    if args.action == 'plan':
        return dict(status='planned', registration=config)
    require(sys.platform == 'linux', 'Linux required for exploration')
    config['torch'] = producer.runtime(args.device)
    study, _ = probe.check(args.engine, args.profile)
    warm, config = bridge.bind(study, args.result, config)
    create = args.action in ('run', 'sample')
    root = bridge.output(args.out, args.engine, args.profile, args.result, create=create)
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(workers=args.workers))
        budget.room(start=True)
        producer._prepare(root, config, create)
        report = trial.execute(root, study, warm, config, budget, args.action)
        return dict(report, resources=budget.describe())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'sample', 'fit', 'audit', 'run', 'verify'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
        cmd.add_argument('--batch', type=int, default=128)
        cmd.add_argument('--workers', type=int, default=2)
        if name != 'plan':
            for field in ('engine', 'profile', 'result', 'out'):
                cmd.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except (ValueError, LookupError, OSError, ImportError, RuntimeError, EOFError, zlib.error, TypeError,
            AttributeError, ArithmeticError, KeyboardInterrupt) as exc:
        result = dict(**reg.FLAGS, status='BLOCKED', reason=str(exc)[:512] or 'interrupted')
    print(encode(sealed(result)).decode())
    return {'BLOCKED': 3, 'held': 4}.get(result.get('status'), 0)


if __name__ == '__main__':
    sys.exit(main())
