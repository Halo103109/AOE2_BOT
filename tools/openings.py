"""Run unmodified Build Order Workbench in a separate process; no game needed."""
import argparse
from pathlib import Path
import re
import subprocess

from league import ROOT, save


def parse(text):
    fields = dict(re.findall(r"^(\w+): (.+)$", text, flags=re.M))
    goals = re.findall(r"^  ((?:clicked|completed) [^:]+): (.+)$", text, flags=re.M)
    warnings = re.findall(r"^  - .+?\[([A-Z_]+)\]", text, flags=re.M)
    if len(warnings) != int(fields["warnings"]):
        raise ValueError("Unrecognised warning format")
    return {"tc_idle": fields["tcIdleTime"], "max_debt": float(fields["maxDebt"]),
            "goals": {k: v if re.fullmatch(r"\d+:\d\d", v) else None for k, v in goals},
            "warnings": warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbench", type=Path)
    parser.add_argument("--bun", default="bun")
    parser.add_argument("--out", type=Path, default=ROOT / "build/openings.json")
    args = parser.parse_args()
    results = {}
    for path in sorted((args.workbench / "data").glob("*.dsl")):
        text = subprocess.check_output(
            [args.bun, "run", "--no-install", "src/index.ts", "--game",
             "data/aoe2-game.json", "--build", "data/" + path.name, "--strict"],
            cwd=args.workbench, encoding="utf8", timeout=60)
        results[path.stem] = parse(text)
    if not results:
        parser.error("No workbench presets")
    save(args.out, results)
    print(len(results), "presets,", sum(len(r["warnings"]) for r in results.values()), "warnings")


if __name__ == "__main__":
    main()
