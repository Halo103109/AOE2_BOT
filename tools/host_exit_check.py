"""Use unmodified K rules to separate passenger filtering, release and actual harvest."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_resource_check as sites


SCHEMA = "ab.host.exits.v1"
RECEIPT = sites.dev.RECEIPT.with_name("host-exits.json")
CASES = ("all", "workers", "wood", "outside", "gone")
MODES = ("previous", "filter", "separate", "resume")


def probe(program, catalog, book, condition, *, independent):
    from sim import Grid, Slot, Order, World
    from sim.economy import audit
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services

    grid = Grid.plain(36, 27)
    starts = {1: (6, 8), 2: (30, 21)}
    systems = {"construction": ({"independent_rally": True} if independent else {}), "shelter": {},
               "harvest": book["systems"]["harvest"]}
    world = World(grid, [Slot(1), Slot(2)], hz=2, rules=catalog.rules, seed=11,
                  systems=systems)
    tc = world.spawn(1, "town_center", starts[1])
    world.spawn(2, "town_center", starts[2])
    outside, first, second = [world.spawn(1, "villager", pt)
                              for pt in ((12.5, 6.5), (9.5, 7.5), (9.5, 9.5))]
    world.resource("wood", (11.5, 9.5), 280, source="forest")
    world.step({1: [Order(i, "board", tc) for i in (first, second)]})
    world.advance(until=16)
    if world.units[tc].capacity_used != 2:
        raise ValueError("boarding failed")
    ai = HostController(program, Seat(1, grid.rows, starts, civ="britons"), catalog=catalog,
                        book=dict(book, systems=systems), allow_approximate=True)
    view = world.observe(1)

    class Cut(Services):
        def begin(self, f):
            super().begin(f)
            if condition in ("wood", "outside", "gone"):
                f.goals[15851] = self.handle(self.own[tc])
                f.goals[15871] = (-1 if condition == "gone" else self.handle(
                    self.own[outside if condition == "outside" else first]))
                self.entries[2] = [self.handle(self.nodes[0])]

    service = Cut(Scan(ai, view), ai)
    start = {"all": 4679, "workers": 5446}.get(condition, 538)
    f = ai.machine.scan(8000, service, pc=start, until=533 if start == 538 else start+1)
    orders = [o for o in service.bank.sent.values() if o]
    orders.extend(getattr(service, "rally_updates", {}).values())
    answers = world.issue({1: orders})
    remaining = world.units[tc].capacity_used
    world.advance(until=180)
    audit(world)
    return dict(fired=list(f.fired), found=f.goals.get(14), orders=[o.verb for o in orders],
                reasons=[r for _, _, r in answers], blocked=[list(x) for x in service.bank.failures],
                outside_verb=world.units[outside].order.verb, left=remaining,
                released=not world.units[first].inside, stays=world.units[second].inside == tc,
                wood=world.players[1].totals.get("delivered", (0, 0, 0, 0))[1], tags=sorted(f.state.approximations))


def check(row):
    mode = row["mode"]
    if (mode not in MODES or row["schema"] != SCHEMA or row["script"] != sites.programs()["1"]
            or row["training_eligible"] is not False or row["isolated"] is not True
            or set(row["cases"]) != set(CASES)):
        raise ValueError("wrong test, program or scope")
    for name, value in row["cases"].items():
        rule = {"all": 4679, "workers": 5446}.get(name, 538)
        found = ({"all": 4, "workers": 3}.get(name) if mode == "previous"
                 else {"all": 2, "workers": 2}.get(name))
        released = name == "wood" and mode in ("separate", "resume")
        orders = ["rally"] if rule == 538 else []
        if released:
            orders = ["unload", "rally"] if mode == "separate" else ["unload", "gather", "rally"]
        if (value["fired"] != [rule] or value["found"] != found or value["orders"] != orders
                or value["reasons"] != [""]*len(orders) or value["left"] != 2-int(released)
                or value["outside_verb"] != "idle" or value["stays"] is not True
                or value["released"] is not released or type(value["wood"]) is not int
                or value["wood"] != (40 if "gather" in orders else 0)):
            raise ValueError(f"changed passenger selection or delivery for {name}")
        if name in ("outside", "gone") and not any(
                failure[-1] == "no_selected_passengers" for failure in value["blocked"]):
            raise ValueError("missing negative control")
        if name == "wood" and mode in ("previous", "filter") and not any(
                failure[-1] == "carrier_already_reserved" for failure in value["blocked"]):
            raise ValueError("missing prior conflict")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--releases", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--mode", choices=MODES, default="resume")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    startup = sites.dev.multi.startup
    startup.use_sim(args.sim)
    from sim.match import Match

    cat, book = sites.dev.progress.profile(args.profiles)
    cfg = Match(teams=sites.CASE.teams, cap=100, limit_s=1201, civs=("britons", "britons"))
    p = startup.expand("net075", cfg, releases=args.releases, civ="britons")
    if p.digest != sites.programs()["1"]:
        raise ValueError("changed K program")
    independent = args.mode in ("separate", "resume")
    rows = {k: probe(p, cat, book, k, independent=independent) for k in CASES}
    data = dict(schema=SCHEMA, mode=args.mode, isolated=True, training_eligible=False,
                script=p.digest, cases=rows)
    check(data)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes())[args.mode]:
            raise ValueError("changed exit evidence")
        print("Verified", args.mode, sites.digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
