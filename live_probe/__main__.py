"""Prepare a standalone solo probe, listen, collect, or recheck recorded evidence."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import zipfile
from importlib.resources import files

from .files import collect, diagnose, prepare, verify
from .responder import listen


def pack(destination):
    """Reproducible offline zipapp. Never include user logs, models or credentials."""
    allowed = ("__init__.py", "__main__.py", "protocol.py", "files.py", "responder.py",
               "probe.per.in", "probe.xs.in")
    # ZipInfo defaults to a different originating system on Windows and Unix.
    def member(name):
        info = zipfile.ZipInfo(name)
        info.create_system = 3
        return info

    with zipfile.ZipFile(destination, "x") as archive:
        archive.writestr(member("__main__.py"),
                         b"from live_probe.__main__ import main\nraise SystemExit(main())\n")
        for name in allowed:
            data = files("live_probe").joinpath(name).read_bytes().replace(b"\r\n", b"\n")
            archive.writestr(member("live_probe/" + name), data)
    return dict(status="PACKED", files=1 + len(allowed))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pack").add_argument("destination", type=Path)
    for op in ("prepare", "listen", "collect", "verify", "diagnose"):
        cmd = commands.add_parser(op)
        cmd.add_argument("directory", type=Path)
        if op == "prepare":
            cmd.add_argument("--seat", type=int, choices=range(1, 9), required=True)
        if op in ("listen", "collect", "diagnose"):
            cmd.add_argument("--profile", type=Path, required=True)
        if op == "listen":
            cmd.add_argument("--timeout", type=float, default=600)
            cmd.add_argument("--disconnect", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "pack":
            result = pack(args.destination)
        elif args.command == "prepare":
            session = prepare(args.directory, args.seat)
            result = dict(status="PREPARED", ai=session.ai, seat=session.seat, run=session.run)
        elif args.command == "listen":
            result = listen(args.directory, args.profile, timeout=args.timeout, disconnect=args.disconnect)
        elif args.command == "diagnose":
            result = diagnose(args.directory, args.profile)
        elif args.command == "collect":
            result = collect(args.directory, args.profile)
        else:
            result = verify(args.directory)
    except (ValueError, OSError, RecursionError) as exc:
        print(json.dumps(dict(status="INCOMPLETE", reason=str(exc))), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
