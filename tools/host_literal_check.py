"""Check a native jump and numeric operands without redistributing teacher scripts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools import host_field_check as fields
from tools import host_opening_check as startup


SCHEMA = "ab.host.literal.v1"
RECEIPT = startup.RECEIPT.with_name("host-literals.json")
MIRROR_SEAT_TWO = "ff412faaab922dd348c5cc547275a002388992fb896b33e4495e7f9db136b42f"


def inventory(program):
    uses = Counter(row[0] for rule in program.rules for row in (*rule.facts, *rule.actions)
                   for arg in row[1:] if isinstance(arg, str) and program.resolve(arg) == "904")
    return dict(script=program.digest, operands=dict(uses))


def jump(program, *, historical=False):
    from sim import Grid, Slot, World
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services

    grid = Grid.plain(36, 36)
    starts = {1: (7, 7), 2: (29, 29)}
    w = World(grid, [Slot(1), Slot(2)], hz=2)
    for k, pos in starts.items():
        w.spawn(k, "town_center", pos)
    ai = HostController(program, Seat(2, grid.rows, starts), rules=w.rules, budget=1)
    frame = ai.machine.scan(0, Services(Scan(ai, w.observe(2)), ai),
                            pc=929, until=83 if historical else 904)
    return dict(script=program.digest, steps=frame.steps, fired=list(frame.fired),
                destination=frame.next, villager=frame.num("villager"),
                villager_class=frame.num("villager-class"),
                approximations=sorted(ai.state.approximations))


def check(sample, *, historical=False):
    if (sample["schema"] != SCHEMA or sample["training_eligible"] is not False
            or sample["isolated"] is not True or set(sample["inventory"]) != set(startup.OPENINGS)):
        raise ValueError("invalid scope or package list")
    ref = json.loads(fields.RECEIPT.read_bytes())["evidence"]["source"]
    for name, row in sample["inventory"].items():
        if (row["script"] != ref[name]["script"]
                or row["operands"].get("up-jump-direct", 0) != int(name == "mirror010f")
                or not row["operands"].get("up-find-local", 0)):
            raise ValueError("unexpected comparison package or operands")
    value = 83 if historical else 904
    expected = dict(script=MIRROR_SEAT_TWO, steps=1, fired=[929], destination=value,
                    villager=83, villager_class=value, approximations=[])
    if sample["jump"] != expected:
        raise ValueError("wrong jump or unit class resolution")


def run(releases, game, *, historical=False):
    from sim.match import Match

    cfg = Match(teams=(None, None), civs=("britons", "britons"), cap=100, hz=2, limit_s=2401)
    program = startup.expand("mirror010f", cfg, owner=2, civ="britons", releases=releases, game=game)
    if program.digest != MIRROR_SEAT_TWO:
        raise ValueError("different program for the rule probe")
    sample = dict(schema=SCHEMA, isolated=True, training_eligible=False,
                  inventory={k: inventory(p) for k, p in fields.programs(releases, game)},
                  jump=jump(program, historical=historical))
    check(sample, historical=historical)
    return sample


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--releases", required=True, type=Path)
    parser.add_argument("--game", required=True, type=Path)
    parser.add_argument("--historical", action="store_true", help="Require the old alias collision")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    startup.use_sim(args.sim)
    sample = run(args.releases, args.game, historical=args.historical)
    if args.check:
        ref = json.loads(RECEIPT.read_bytes())
        if sample["inventory"] != ref["inventory"] or not args.historical and sample != ref:
            raise ValueError("changed operands or jump result")
        print("Verified", "historical alias" if args.historical else "numeric jump", startup.digest(sample))
    else:
        print(json.dumps(sample, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
