"""Verify a pinned 907202e CUDA prefix or continue from its independently verified receipt."""
import argparse
from pathlib import Path
import sys
import zlib

from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from pi_ppo import __main__ as producer, plan
from pi_ppo_4628 import bridge, probe, registration as reg
from training.loop.protocol import encode, require, sealed

from .cycle import Resume


def execute(args):
    require(sys.platform == 'linux' and 0 < args.history <= args.rounds, 'expected Linux and complete history')
    config = bridge.protocol(plan, args.device, args.batch, args.workers)
    bridge.schedules(plan, config, args.rounds, reg.openings(args.rounds))
    study, _ = probe.check(args.engine, args.profile)
    config['torch'] = producer.runtime(args.device)
    warm, config = bridge.bind(study, args.result, config)
    root = bridge.output(args.out, args.engine, args.profile, args.result, create=False)
    with _locked(root, 'output-busy'):
        budget = Budget(root, Limits(workers=args.workers))
        budget.room(start=True)
        cycle = Resume(root, study, warm, config, budget, history=args.history,
                       review=args.review, receipt=args.receipt)
        return cycle.execute(args.action, args.rounds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('action', choices=('verify', 'run'))
    for name in ('engine', 'profile', 'result', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', choices=('cuda',), default='cuda')
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--history', type=int, required=True, help='number of original audited rounds')
    parser.add_argument('--review', required=True, help='trusted final review digest from the original run')
    parser.add_argument('--rounds', type=int, required=True, help='cumulative round ceiling')
    parser.add_argument('--receipt', help='compatibility.sha256 from verify, required to continue')
    try:
        result = execute(parser.parse_args(argv))
    except (ValueError, LookupError, OSError, ImportError, RuntimeError, EOFError, zlib.error,
            TypeError, AttributeError, OverflowError, KeyboardInterrupt) as exc:
        result = dict(**reg.FLAGS, status='BLOCKED', reason=str(exc)[:512] or 'interrupted')
    print(encode(sealed(result)).decode())
    return {'BLOCKED': 3, 'held': 4}.get(result.get('status'), 0)


if __name__ == '__main__':
    sys.exit(main())
