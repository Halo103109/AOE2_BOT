"""Run a pinned offline simulator and file results in the BOT project."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tools import project_data as data, sim_source

BASIC = ("arena", "match", "scenario")
MODULES = {**dict.fromkeys(BASIC, "sim"), "viewer": "sim.viewer",
           "batch": "sim.batch", "acceptance": "sim.acceptance"}


def run(kind, options, *, root=None, output=None, directory=None):
    """Input files are relative to the selected repository. Output always belongs to the caller."""
    if kind not in MODULES:
        raise ValueError("unsupported simulator command")
    for arg in options:
        option = arg.partition("=")[0]
        if option == "--" or (option.startswith("--") and "--output".startswith(option)):
            raise ValueError("output paths are allocated automatically")
    if output is not None and directory is not None:
        raise ValueError("choose --output or --data-dir")
    if root is None:
        root = data.PROJECT / (data.setting("AOE2_SIM_ROOT") or ".")
    source = Path(root).resolve()
    pin = sim_source.check(source)
    prefix = [sys.executable, "-B", "-E", "-S", "-X", "utf8", "-m", MODULES[kind]]
    if kind in BASIC:
        prefix.append(kind)
    if "-h" in options or "--help" in options:
        return None, subprocess.run([*prefix, *options], cwd=source).returncode

    # Redact explicit path arguments. Do not record the environment or local checkout path.
    args = ["<path>" if "/" in a or "\\" in a else a for a in options]
    metadata = {"simulator": pin["content"]["sha256"], "version": pin["version"],
                "commit": pin["commit"], "arguments": args}

    def generate(path):
        proc = subprocess.run([*prefix, *options, "--output", str(path)], cwd=source,
                              stdout=subprocess.PIPE)
        if proc.stdout:
            print(proc.stdout.decode("utf-8").rstrip(), file=sys.stderr)
        # Failed acceptance checks can still produce valuable, complete negative evidence.
        if proc.returncode not in (0, 1) or not path.is_file():
            raise ValueError(f"{kind} did not produce a result (exit {proc.returncode})")
        metadata["exit_code"] = proc.returncode

    filename = "replay.html" if kind == "viewer" else "result.json"
    if output is not None:
        out = Path(output).absolute()
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        generate(out)
    else:
        out = data.publish("simulations", kind, generate, filename=filename, metadata=metadata,
                           directory=directory)
    return out, metadata["exit_code"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--sim-root", type=Path, help="trusted repository containing the pinned sim/ directory")
    target = cli.add_mutually_exclusive_group()
    target.add_argument("--data-dir", type=Path, help="override the project data directory")
    target.add_argument("--output", type=Path, help="write only to this new file")
    cli.add_argument("command", choices=[*MODULES, "verify"])
    args, rest = cli.parse_known_args(argv)
    try:
        if args.command == "verify":
            if len(rest) != 1 or args.output is not None or args.data_dir is not None:
                cli.error("verify takes the directory containing manifest.json")
            print(json.dumps(data.verify(rest[0]), ensure_ascii=False, indent=2))
            return 0
        path, code = run(args.command, rest, root=args.sim_root, output=args.output,
                         directory=args.data_dir)
        if path:
            print(path)
        return code
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
