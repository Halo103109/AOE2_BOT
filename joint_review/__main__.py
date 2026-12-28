"""Register independent artifacts or check their frozen dev evidence without playing games."""
from __future__ import annotations

import argparse
import json
from math import isclose
import os
from pathlib import Path
import sys
import zlib

from training.loop.protocol import digest, encode, require, sealed

from .plan import FLAGS, SOURCES, registration


def check(args, plan):
    require(digest(plan) == args.plan, 'registration digest mismatch')
    pins = plan['pins']
    for key, paths in [('v', [args.v_archive]), ('q', [args.q_store, args.q_report]),
                       ('g', [args.g_run, args.g_cache])]:
        require(all((p is not None) == (key in pins) for p in paths), 'missing or unregistered file for '+key)
    from . import sources, visible

    dev = sources.reviewed(plan, args.study)
    evaluate = visible.preflight(dev)
    import torch
    torch.set_num_threads(1)
    actor = sources.policy(args.pi, pins['pi'])
    value, expected = sources.value(args.v_archive, plan, dev) if 'v' in pins else (None, None)
    q, result = sources.action_value(args.q_store, args.q_report, plan, dev) if 'q' in pins else (None, None)
    seat, rows = evaluate(actor, value, q, result)
    if value is not None:
        found = seat['total']['value']
        require(all(found[k] == expected[k] for k in ('n', 'families'))
                and all(isclose(found[k], expected[k], rel_tol=1.e-4, abs_tol=1.e-5)
                        for k in ('brier', 'log_loss')), 'V forward errors differ from report')
    post = dict(status='BLOCKED', reason='missing-head')
    if 'g' in pins:
        from . import referee
        forecasts, stats = referee.forecasts(args.study, args.g_run, args.g_cache, plan)
        post = dict(status='POST_HOC_ONLY', predictions=digest(forecasts), **stats,
                    comparison=referee.compare(rows, forecasts))
    dev.inputs.check()
    return dict(schema='ab.joint-review.result.v1', status='DIAGNOSTIC_ONLY', **FLAGS,
                plan=args.plan, pins=pins, arms=plan['arms'], dev=seat['prefix'],
                runtime=dict(device='cpu', torch=str(torch.__version__), threads=1),
                visible=seat, referee=post)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m joint_review', description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'check'):
        cmd = commands.add_parser(name, allow_abbrev=False)
        for role, (_, fields) in SOURCES.items():
            cmd.add_argument('--'+role, nargs=len(fields), metavar=tuple(k.upper() for k in fields))
        cmd.add_argument('--calibration', help='independently accepted calibration prefix for V/G')
        if name == 'check':
            cmd.add_argument('--plan', required=True, help='independently retained plan digest')
            for option in ('study', 'pi', 'v-archive', 'q-store', 'q-report', 'g-run', 'g-cache'):
                cmd.add_argument('--'+option, type=Path, required=option in ('study', 'pi'))
    args = parser.parse_args(argv)
    try:
        plan = registration(v=args.v, q=args.q, g=args.g, calibration=args.calibration)
        body = plan if args.command == 'plan' else check(args, plan)
        sys.stdout.buffer.write(encode(sealed(body))+b'\n')
        return 0
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ImportError, OSError, RuntimeError,
            OverflowError, EOFError, zlib.error) as exc:
        reason = str(exc) if isinstance(exc, (ValueError, ImportError)) else type(exc).__name__
        print(json.dumps(dict(status='BLOCKED', reason=reason, **FLAGS)), file=sys.stderr)
        return 3


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    sys.exit(main())
