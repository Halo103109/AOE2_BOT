"""Run the original official wall commands on controlled public views, never train."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_opening_check as startup
from tools import host_world_check as world


SCHEMA = "ab.host.walls.v1"
RECEIPT = startup.RECEIPT.with_name("host-walls.json")
CASES = ("stone", "wood", "enemy", "silent", "disabled", "gate-short", "wall-escrow")


def actions(program):
    matches = {k: [] for k in ("enable-wall-placement", "build-wall", "build-gate")}
    for i, r in enumerate(program.rules):
        for a in r.actions:
            if a[0] in matches:
                matches[a[0]].append((i, a))
    if any(len(v) != 1 for v in matches.values()):
        raise ValueError("unexpected number of perimeter branches")
    result = {k: v[0] for k, v in matches.items()}
    if result["build-wall"][0] != 1+result["build-gate"][0]:
        raise ValueError("gate and wall rules must be adjacent")
    return result


def fixture(name, catalog, book, program, entry):
    from sim import Grid, Slot, World
    from sim.economy import audit
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services
    from sim.per.host_vm import Frame

    g = Grid.plain(66, 66)
    starts = {1: (32, 32), 2: (58, 58), 3: (8, 8)}
    teams = {1: 9, 2: 1, 3: 9}
    seat = Seat(1, g.rows, starts, teams=teams, humans=(2, 3), cap=100, civ="britons")
    systems = {k: book["systems"][k] for k in ("relations", "construction", "fortifications")}
    stone = 20 if name == "gate-short" else 500
    initial = (400, 400, 400, stone)
    w = World(g, [Slot(i, team=team, age=2, stock=initial, cap=100) for i, team in teams.items()],
              rules=catalog.rules, hz=2, limit_s=300, systems=systems)
    for k, point in starts.items():
        w.spawn(k, "town_center", point)
    worker = w.spawn(1, "villager", (31.5, 12.5))
    taunts = [(1, 2, 55), (3, 3, 55)]
    if name in ("silent", "enemy"):
        taunts = taunts[:int(name == "enemy")]
    ai = HostController(program, seat, catalog=catalog, book=book, allow_approximate=True, taunts=taunts)
    ai.goals.update({35: 0, 131: 0})
    ai.strategic[304] = int(name == "wood")
    if name == "wall-escrow":
        ai.state.memory["escrow"] = [0, 0, 0, stone]

    def boundary():
        return Services(Scan(ai, w.observe(1)), ai)

    if name != "disabled":
        sr = boundary()
        f = Frame(ai.machine, 0, sr)
        sr.begin(f)
        f.dispatch(entry["enable-wall-placement"][1], False)
        ai.machine.state = f.state
    issued = []
    finished = None
    for tick in range(240):
        sr = boundary()
        result = ai.machine.scan(tick*500, sr, pc=entry["build-gate"][0], until=entry["build-wall"][0]+1)
        orders = [o for o in sr.bank.sent.values() if o]
        if sr.bank.failures or sr.assisted or sr.hold_updates or sr.transfers or len(orders) > 1:
            raise ValueError("unexpected assistance, rejected request or concurrent order")
        if orders:
            o, = orders
            if o.actor != worker or o.verb != "build" or w.issue({1: orders}) != ((1, worker, ""),):
                raise ValueError("worker or world refused order")
            issued.append(dict(item=o.item, tick=tick, fired=list(result.fired)))
        w.step()
        if any(u.kind in ("gate", "palisade_gate") and not u.builders_needed for u in w.units.values()):
            finished = w.tick
            break
    audit(w)
    view = w.observe(1)
    return dict(issued=issued, tick=w.tick, gate_completed=finished,
                constructed=w.counts["constructed"], replaced=w.counts["replaced_wall"],
                survivors=sum(u.kind == "wall" and u.finished for u in view.own),
                spent=[a-b for a, b in zip(initial, view.stock, strict=True)],
                approximations=sorted(ai.state.approximations))


def check(data):
    if (data.get("schema") != SCHEMA or data.get("training_eligible") is not False
            or data.get("isolated") is not True or set(data["samples"]) != set(CASES)):
        raise ValueError("expected all isolated wall outcomes, never training")
    ids = data["rules"]
    for name, row in data["samples"].items():
        gate = name in ("stone", "wood")
        wall = gate or name == "gate-short"
        kind = "palisade_gate" if name == "wood" else "gate"
        items = (["wall"]*4 if wall else []) + ([kind] if gate else [])
        ticks = [o["tick"] for o in row["issued"]]
        if (ticks != sorted(set(ticks)) or ticks and (ticks[0] < 3 or ticks[-1] >= row["tick"])
                or [o["item"] for o in row["issued"]] != items or row["constructed"] != len(items)
                or row["replaced"] != 4*gate or row["survivors"] != 4*(wall and not gate)
                or any(o["fired"] != [ids["build-wall" if o["item"] == "wall" else "build-gate"]]
                       for o in row["issued"])):
            raise ValueError(f"unexpected placement or rejected command in {name}")
        cost = [0, 30*int(name == "wood"), 0, 20*wall + 30*int(name == "stone")]
        if (row["spent"] != cost or row["approximations"] != ["walls:octagon"]
                or row["gate_completed"] != (row["tick"] if gate else None)
                or not gate and row["tick"] != 240):
            raise ValueError(f"unexpected cost, time or manager behavior in {name}")


def run(home, game):
    from sim.match import Match
    from sim.per.host_scenario import load_for_match

    catalog, book = world.profile(home, classes=True, frames=True, gates=True)
    cfg = Match(teams=(9, 1, 9), civs=("britons",)*3, cap=100, hz=2, limit_s=300)
    source, entry, per, xs = startup.package("official", game=game)
    program = load_for_match(source, entry, cfg, 1, per_root=per, xs_root=xs,
                             defines=startup.DEFINES, humans=(2, 3))
    mapping = actions(program)
    samples = {k: fixture(k, catalog, book, program, mapping) for k in CASES}
    return dict(schema=SCHEMA, script=program.digest, catalog=catalog.digest, isolated=True,
                rules={k: v[0] for k, v in mapping.items()}, engine=catalog.rules.fingerprint,
                training_eligible=False, hz=2, samples=samples)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--game", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    data = run(args.profiles, args.game)
    check(data)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("wall receipts differ from the archived checks")
        print("Verified original building requests", startup.digest(data))
    else:
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
