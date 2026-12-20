"""Offline preparation, fitting and exact independent recomputation."""
import argparse
from .archive import prepare


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    start = modes.add_parser("prepare")
    start.add_argument("phase", choices=["pilot", "pilot2", "study"])
    start.add_argument("name")
    fit = modes.add_parser("run")
    fit.add_argument("--stop", choices=["collect", "fit", "all"], default="all")
    modes.add_parser("verify")
    args = cli.parse_args()
    if args.command == "prepare":
        print(prepare(args.name, args.phase) / "source")
    else:
        from .study import run
        run(verify=args.command == "verify", stop=getattr(args, "stop", "all"))


if __name__ == "__main__":
    main()
