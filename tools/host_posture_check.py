"""Exercise original stance and patrol decisions in isolated, public-view worlds."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_resource_check as sites


SCHEMA = "ab.host.posture.v1"
RECEIPT = sites.dev.RECEIPT.with_name("host-posture.json")
CASES = ("patrol", "move", "defend", "hold", "silent", "attack")
startup = sites.dev.multi.startup


def probe(program, catalog, book, condition, *, system):
    from sim import Grid, Slot, World, Order
    from sim.economy import audit
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services

    actor = 2 if condition == "reset" else 1
    grid = Grid.plain(48, 32)
    starts = {1: (6, 8), 2: (41, 25)}
    systems = {"posture": {"defensive_radius": 4}} if system else {}
    world = World(grid, [Slot(1), Slot(2)], hz=2, rules=catalog.rules, seed=11,
                  systems=systems)
    world.spawn(1, "town_center", starts[1])
    world.spawn(2, "town_center", starts[2])
    a = world.spawn(actor, "archer", (18.5, 12.5))
    b = world.spawn(3-actor, "villager", (18.5, 15.5))
    ai = HostController(program, Seat(actor, grid.rows, starts, civ="britons"), catalog=catalog,
                        book=dict(book, systems=systems), allow_approximate=True)
    if condition == "reset" and system:
        world.issue({actor: [Order(a, "stance", 3)]})
    view = world.observe(actor)
    end = (2800, 1200)  # Both original branches set SN 292 to mode 6.
    cuts = {"patrol": (2991, 2993), "move": (2991, 2993), "defend": (1871, 1872),
            "hold": (3023, 3025), "silent": (3118, 3119), "attack": (3118, 3119),
            "reset": (2442, 2443)}

    class Cut(Services):
        def begin(self, f):
            super().begin(f)
            if condition == "reset":
                f.state.timers[22] = 1000
                f.goals[52] = 1
                return
            self.entries[1] = [self.handle(self.own[a])]
            f.goals.update({399: end[0], 400: end[1], 411: 3 if condition == "move" else 4,
                            416: 0, 434: 109 if condition == "hold" else 200, 15859: 0,
                            375: 1, 19: 61, 376: 100, 345: 7})
            f.sn[122] = 65
            if condition == "hold":
                f.goals[300] = 8

    service = Cut(Scan(ai, view), ai)
    start, stop = cuts[condition]
    f = ai.machine.scan(8000, service, pc=start, until=stop)
    orders = [o for o in service.bank.sent.values() if o]
    orders.extend(getattr(service, "stance_updates", {}).values())
    if condition == "attack":
        orders.append(Order(a, "attack", view.visible[0].id))
    answers = world.issue({actor: orders})
    unit = world.units[a]
    observed = next(u for u in world.observe(actor).own if u.id == a)
    xs = []
    for _ in range(64):
        world.step()
        xs.append(unit.x)
    audit(world)
    return dict(explicit_test_order=condition == "attack", fired=list(f.fired), orders=[o.verb for o in orders], stance=getattr(observed, "stance", None),
                reasons=[r for _, _, r in answers], blocked=[list(x) for x in service.bank.failures],
                travelled=max(xs) > 26, returned=max(xs) > 26 and min(xs[xs.index(max(xs)):]) < 20,
                fired_weapon=unit.ready > 0, target_lost_hp=b not in world.units or world.units[b].hp < view.visible[0].hp,
                tags=sorted(f.state.approximations))


SCRIPTS = {"core060": "fbb74b24adb9916b0dca303b849da7ed1a39051ea7826de34910b4562bccbaf1",
           "net075": "ba6131cd21fad9ceae1876c48e55e7eec634322ef254321ef952a7a4d275ddd6",
           "official": "6f6ff5e0cf5ca279d065aa17c517e938d03c46a359e38adefaa82152471c587d"}


def collect(home, releases, game):
    from sim.match import Match

    cat, book = sites.dev.progress.profile(home)
    cfg = Match(teams=sites.CASE.teams, cap=100, limit_s=1201, civs=("britons", "britons"))
    answers, scripts = {}, {}
    for name in ("core060", "net075", "official"):
        p = startup.expand(name, cfg, releases=releases, game=game, civ="britons",
                           owner=2 if name == "official" else 1)
        scripts[name] = p.digest
        tests = ("reset",) if name == "official" else CASES
        answers[name] = {opt: {c: probe(p, cat, book, c, system=enabled) for c in tests}
                         for opt, enabled in (("legacy", False), ("posture", True))}
    return dict(schema=SCHEMA, engine="81078a43a7256872ecc2c2df863abb83dbd906a1", scripts=scripts,
                isolated=True, training_eligible=False, cases=answers)


def check(data):
    if (data["schema"] != SCHEMA or data["scripts"] != SCRIPTS or data["isolated"] is not True
            or data["training_eligible"] is not False or set(data["cases"]) != set(SCRIPTS)):
        raise ValueError("wrong inputs or scope")
    expected = {"patrol": (2991, 3), "move": (2992, 3), "defend": (1871, 1), "hold": (3023, 2),
                "silent": (3118, 3), "attack": (3118, 3), "reset": (2442, 0)}
    for name, modes in data["cases"].items():
        if set(modes) != {"posture", "legacy"}:
            raise ValueError("unpaired posture checks")
        for label, tests in modes.items():
            enabled = label == "posture"
            if set(tests) != ({"reset"} if name == "official" else set(CASES)):
                raise ValueError("missing original cases")
            for case, row in tests.items():
                rule, stance = expected[case]
                shot = case in (("defend", "hold", "attack", "reset") if enabled else ("patrol", "attack"))
                verbs = {"patrol": ["patrol" if enabled else "assault"], "move": ["move"]}.get(case, [])
                if enabled:
                    verbs.append("stance")
                if case == "attack":
                    verbs.append("attack")
                if (row["fired"] != [rule] or row["orders"] != verbs
                        or row["stance"] != (stance if enabled else None)
                        or row["reasons"] != [""] * len(verbs) or enabled and row["blocked"]
                        or row["explicit_test_order"] is not (case == "attack")
                        or row["travelled"] is not (case in ("patrol", "move"))
                        or row["returned"] is not (case == "patrol" and enabled)
                        or row["fired_weapon"] is not shot or row["target_lost_hp"] is not shot):
                    raise ValueError(f"wrong posture, movement or firing for {name}/{label}/{case}")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path, required=True)
    p.add_argument("--game", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    result = collect(args.profiles, args.releases, args.game)
    check(result)
    if args.check:
        if result != json.loads(RECEIPT.read_bytes()):
            raise ValueError("changed posture outputs")
        print("Verified", startup.digest(result))
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
