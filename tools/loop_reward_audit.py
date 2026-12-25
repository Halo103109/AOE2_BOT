"""Audit the asset ledger and bounded reward potentials offline. Stage 0a only.

    python -m tools.loop_reward_audit replay STUDY --engine SIM_DIR --output NEW_DIR [--producer BOT_DIR]
                                             [--first N] [--upto N]
    python -m tools.loop_reward_audit report REPLAY [REPLAY ...] [--gamma G] [--lam L] [--output NEW_FILE]

STUDY    the folder of a recorded diagnosis, with its protocol.json.gz. Only read, also while it still grows
SIM_DIR  a clean plain clone of AOE2_sim a4d23fc2
BOT_DIR  a checkout of the code that recorded the study, by default this one. PR83 needs 52e5426e

replay steps real recorded games again, so run it on Dot. It takes positions N to N of the frozen order.
Every game must replay exactly and every change of assets must be explained, or nothing is published.
report needs no simulator. It shows the terminal reward beside c = 0.25, 0.5 and 1 and selects nothing.

There is no fit, no choice of a coefficient and no training here, and no result may be used for one.
See docs/reward-audit.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.loop.protocol import save  # noqa: E402
from training.loop.sim_evidence import Refused  # noqa: E402
from training.reward import replay, report  # noqa: E402

CODES = dict(MISMATCH=1, INVALID=2, BLOCKED=3)


def brief(found):
    """The report without its games, for the terminal."""
    out = {k: v for k, v in found.items() if k not in ('games', 'specifications', 'simulator', 'limits')}
    out['games'] = [dict(position=g['position'], ending=g['ending']['reason'],
                         seats=[dict(seat=s['seat'], z=s['A']['z'], decisions=s['decisions'], margin=s['margin'])
                                for s in g['seats']]) for g in found['games']]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_reward_audit', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('replay')
    run.add_argument('study', type=Path)
    run.add_argument('--engine', type=Path, required=True)
    run.add_argument('--producer', type=Path, default=replay.PROJECT)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--first', type=int, default=1)
    run.add_argument('--upto', type=int, default=1)
    run.add_argument('--timeout', type=int, default=7200)
    show = commands.add_parser('report')
    show.add_argument('replays', type=Path, nargs='+')
    show.add_argument('--gamma', type=float, default=1.)
    show.add_argument('--lam', type=float, default=1.)
    show.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'replay':
            done = replay.verify(args.study, args.engine, args.output, producer=args.producer, first=args.first,
                                 upto=args.upto, timeout=args.timeout)
            print(json.dumps({k: done[k] for k in ('schema', 'use', 'study', 'producer', 'first', 'upto', 'planned', 'games')},
                             sort_keys=True))
            return 0
        found = report.describe(args.replays, gamma=args.gamma, lam=args.lam)
        if args.output is not None:
            found['file'] = save(args.output, found)
        print(json.dumps(brief(found), sort_keys=True))
        return 0
    except Refused as exc:
        print(json.dumps(dict(status=exc.status, reason=exc.reason)))
        return CODES[exc.status]
    except (ValueError, OSError, EOFError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status='INVALID', reason=f'{type(exc).__name__}: {exc}'[:300])))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
