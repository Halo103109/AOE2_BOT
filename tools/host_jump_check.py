"""Replay two original PER control-flow boundaries. No script redistribution or scoring."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools import host_field_check as fields
from tools import host_opening_check as startup


SCHEMA = "ab.host.jump.v1"
RECEIPT = startup.RECEIPT.with_name("host-jumps.json")


def inventory(program):
    tails = Counter()
    places = Counter()
    for rule in program.rules:
        for n, action in enumerate(rule.actions[:-1]):
            if action[0] in ("up-jump-rule", "up-jump-direct"):
                places[action[0]] += 1
                tails.update(a[0] for a in rule.actions[n+1:])
    return dict(script=program.digest, positions=dict(places), trailing=dict(tails))


def official(program):
    from sim import Grid, Slot, World
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services
    from sim.per.language import ScriptError

    grid = Grid.plain(36, 36)
    starts = {1: (7, 7), 2: (29, 29)}
    w = World(grid, [Slot(1), Slot(2)], hz=2, limit_s=2500)
    for k, pos in starts.items():
        w.spawn(k, "town_center", pos)
    w.tick = 4264
    ai = HostController(program, Seat(1, grid.rows, starts), rules=w.rules,
                        allow_approximate=True, budget=64)
    # Supply a nonempty lookup count and an already explored search space.
    # No orders or exploration are injected after entering the original rules.
    ai.goals.update({101: 1, 194: 36, 482: 7, 483: 7})
    ai.state.memory["seen"] = {(x, y) for x in range(36) for y in range(36)}
    scans = []
    error = None
    for i in range(2):
        try:
            frame = ai.machine.scan(2132000+i*500, Services(Scan(ai, w.observe(1)), ai),
                                    pc=207, until=212)
        except ScriptError as exc:
            error = str(exc)
            break
        scans.append(dict(steps=frame.steps, fired=list(frame.fired)))
    return dict(scans=scans, failure=error, disabled=sorted(ai.state.disabled),
                passes=ai.state.passes, approximations=sorted(ai.state.approximations))


def indirect(program):
    from sim.per.host_vm import Machine

    # A supplied computed destination permits testing the register increment
    # in isolation, including the branch in which the rule must not fire.
    out = []
    for initial in (0, 3, 4):
        machine = Machine(program, budget=8)
        machine.state.goals.update({10028: 555, 10029: initial, 10012: 951})
        frame = machine.scan(0, pc=559, until=555 if initial < 4 else 560)
        out.append(dict(before=initial, after=frame.goals[10029], fired=list(frame.fired)))
    return out


def check(sample, *, historical=False):
    if (sample["schema"] != SCHEMA or sample["training_eligible"] is not False
            or sample["isolated"] is not True or set(sample["inventory"]) != set(startup.OPENINGS)):
        raise ValueError("unexpected jump check or package list")
    row = sample["official"]
    if historical:
        if (row["scans"] or row["disabled"] or row["passes"] or not isinstance(row["failure"], str)
                or not row["failure"].endswith("#207: PER scan budget exceeded")):
            raise ValueError("expected historical loop failure with rollback")
    else:
        expected = [208, 209, 210, 211]
        if (row["scans"] != [dict(steps=19, fired=expected), dict(steps=5, fired=[])]
                or row["disabled"] != expected or row["passes"] != 2 or row["failure"] is not None
                or row["approximations"] != ["point:map-estimate"]):
            raise ValueError("official fallback loop is not bounded as expected")
    want = [dict(before=i, after=i if historical or i == 4 else i+1, fired=[559] if i < 4 else [])
            for i in (0, 3, 4)]
    if sample["indirect"] != want:
        raise ValueError("wrong indirect-jump tail or guard")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--releases", required=True, type=Path)
    p.add_argument("--game", required=True, type=Path)
    p.add_argument("--historical", action="store_true", help="Require the exact old failure pattern")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    programs = dict(fields.programs(args.releases, args.game))
    sample = dict(schema=SCHEMA, isolated=True, training_eligible=False,
                  inventory={name: inventory(program) for name, program in programs.items()},
                  official=official(programs["official"]), indirect=indirect(programs["rehoboam180k"]))
    check(sample, historical=args.historical)
    if args.check:
        reference = json.loads(RECEIPT.read_bytes())
        if sample["inventory"] != reference["inventory"] or not args.historical and sample != reference:
            raise ValueError("changed scripts or jump observations")
        print("Verified", "historical stop" if args.historical else "jump effects", startup.digest(sample))
    else:
        print(json.dumps(sample, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
