"""Read-only inventory of AoE2 DE AI sources. No game assets are exported.

Usage: python tools/audit_ai.py "D:/Steam/steamapps/common/AoE2DE"
Counts literal references across all conditional branches, once per file.
This is not a preprocessor, a syntax validator, or a runtime profiler.
"""

import argparse
from collections import Counter
from pathlib import Path
import re


TOKENS = re.compile(r';[^\n]*|"(?:[^"\\]|\\.)*"|[()]|[^\s();"]+')
WATCH = (
    "defrule set-goal up-modify-goal up-jump-rule set-strategic-number "
    "build train research up-set-placement-data up-point-explored "
    "up-find-local up-find-remote up-create-group up-target-point "
    "up-target-objects up-allied-goal taunt-detected up-store-player-chat "
    "up-compare-text xs-script-call"
).split()


def forms(source):
    tokens = [t for t in TOKENS.findall(source) if not t.startswith(";")]
    for i, token in enumerate(tokens[:-1]):
        if token == "(":
            arg = tokens[i + 2] if i + 2 < len(tokens) else ""
            yield tokens[i + 1].lower(), arg


def audit(game):
    common = game / "resources" / "_common"
    entry = common / "drs" / "gamedata_x2" / "PromiDE.per2"
    pending = [entry]
    seen, includes = set(), set()
    counts, callbacks = Counter(), Counter()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        path.relative_to(common.resolve())
        seen.add(path)
        source = path.read_text(encoding="utf-8-sig", errors="replace")
        for command, arg in forms(source):
            counts[command] += 1
            if command in ("load", "include", "xs-script-call"):
                if not arg.startswith('"'):
                    raise ValueError(f"Nonliteral {command} in {path.name}")
                name = arg[1:-1].replace("\\", "/")
                if command == "load":
                    pending.append((common / "ai" / name).with_suffix(".per"))
                elif command == "include":
                    xs_file = (common / "xs" / name).resolve()
                    xs_file.relative_to(common.resolve())
                    if not xs_file.is_file():
                        raise FileNotFoundError(xs_file)
                    includes.add(name)
                else:
                    callbacks[name] += 1
    print("Distinct PER dependencies (excluding entry):", len(seen) - 1)
    print("Direct XS includes:", ", ".join(sorted(includes)))
    print("Static occurrences (conditional branches combined):")
    for command in WATCH:
        print(f"{command:<26}{counts[command]:>6}")
    for name, total in sorted(callbacks.items()):
        print(f"  {name:<26}{total:>4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path, help="AoE2DE installation directory")
    audit(parser.parse_args().game)
