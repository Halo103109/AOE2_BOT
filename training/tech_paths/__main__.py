"""Offline CLI for static tech-path training, checkpoint resumption, and verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .runner import DEFAULT_OUTPUT_ROOT, train, verify
from .solver import Unsupported


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m training.tech_paths",
        description=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train",
        help="Run offline static first-action ranking training and freeze artifacts.",
    )
    p_train.add_argument(
        "--smoke",
        action="store_true",
        help="Run the minimal smoke slice (first civ and first line per split).",
    )
    p_train.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output run directory (defaults under build/study-inputs/; refuses overwrite).",
    )
    p_train.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional local sim.rules.v1 rules JSON loaded alongside sim/standard.json.",
    )
    p_train.add_argument(
        "--stop-epoch",
        type=int,
        default=None,
        help="Optional intermediate epoch to pause training and save checkpoints.",
    )
    p_train.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing partial run in --output after validating its archive.",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Independently regenerate and verify a frozen run directory.",
    )
    p_verify.add_argument(
        "--smoke",
        action="store_true",
        help="Assert that the verified archive is a smoke run.",
    )
    p_verify.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Run directory to verify (defaults under build/study-inputs/).",
    )
    p_verify.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Optional local sim.rules.v1 rules JSON (required iff the run included local).",
    )
    return parser


def default_output(smoke: bool) -> Path:
    return DEFAULT_OUTPUT_ROOT / ("tech-paths-smoke" if smoke else "tech-paths-study")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output = args.output if args.output is not None else default_output(args.smoke)
    try:
        if args.command == "train":
            result = train(
                output,
                smoke=args.smoke,
                catalog=args.catalog,
                stop_epoch=args.stop_epoch,
                resume=args.resume,
            )
        else:
            result = verify(
                output,
                smoke=True if args.smoke else None,
                catalog=args.catalog,
            )
    except (ValueError, FileExistsError, OSError, KeyError, Unsupported) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
