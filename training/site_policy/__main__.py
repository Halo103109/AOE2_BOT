"""Run inside a frozen stage, with disjoint generation, selection and assessment."""
import argparse
from training import paired_runs as io
from . import PACKAGE, PIN, PLAN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("phase", choices=["pilot", "study"])
    p.add_argument("label")
    for action in ("run", "verify"):
        p = sub.add_parser(action)
        p.add_argument("--workers", type=int, default=1)
        if action == "run":
            p.add_argument("--stop", choices=["fit", "select", "all"], default="all")
    a = parser.parse_args()
    if a.action == "prepare":
        print(io.prepare(PACKAGE, a.label, a.phase, PLAN, PIN))
    else:
        if a.workers < 1:
            parser.error("positive number of workers required")
        from .study import run

        run(verify=a.action == "verify", workers=a.workers, stop=getattr(a, "stop", "all"))


if __name__ == "__main__":
    main()
