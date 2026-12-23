"""Exercise one native combat scan and its effects in paired K0/K1 worlds."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from math import dist
from pathlib import Path

from tools import host_battle_profile, host_opening_check as startup
from tools import net_contact_link as link, net_contact_per as contact, net_contact_wire as wire
from tools import net_fire_per, net_per

TAGS = (link.CONTROL[0], link.NAME)
REASONS = {"bow_tower": 1, "no_ram": 2, "passing_ram": 2, "engaged_ram": None,
           "guarded_ram": 3, "worker": 6, "under_fire": 5}
RECEIPT = link.RECEIPT.with_name("host-contact.json")
STARTS = {1: (6, 8), 2: (41, 25)}
ORIGIN = (18.5, 12.5)
TOWER = (21.5, 12.5)
RANGED = ("bow_tower", "worker", "under_fire")
RAM = ("passing_ram", "engaged_ram", "guarded_ram")


def package(name, config, folder):
    from sim.per.sources import Archive
    from sim.per.host_scenario import load_for_match

    receipt = json.loads(link.RECEIPT.read_bytes())[name]
    src = Archive(folder / (receipt["mod"] + ".zip"), sha256=receipt["zip_sha256"])
    root = "resources/_common/"
    script = load_for_match(src, root + "ai/" + name + ".per", config, 1, per_root=root + "ai",
                            xs_root=root + "xs", civ="britons", defines=startup.DEFINES)
    if (script.files[script.entry] != receipt["per_sha256"]
            or receipt["xs_sha256"] not in script.files.values()
            or len(script.rules) != receipt["inventory"]["rules"]):
        raise ValueError("different script, XS or rule count")
    return script


def issue(world, orders):
    replies = world.issue(orders)
    if len(replies) != sum(map(len, orders.values())) or any(r for _, _, r in replies):
        raise ValueError(f"order rejected {replies}")


def visible(view, kind):
    target, = [v for v in view.visible if v.kind == kind]
    return target


def scene(case, catalog, systems):
    from sim import Grid, Order, Slot, World

    slots = [Slot(1, age=3, civ="britons", techs=("crossbows",)), Slot(2, age=3, civ="britons")]
    w = World(Grid.plain(48, 32), slots, hz=2, seed=11, rules=catalog.rules, systems=systems)
    for player, start in STARTS.items():
        w.spawn(player, "town_center", start)
    for _ in range(16):
        w.step()
    actor = w.spawn(1, "crossbowman" if case in RANGED else "knight", ORIGIN)
    kind = {"worker": "villager", "under_fire": "archer"}.get(case, "tower")
    target = w.spawn(2, kind, TOWER if kind == "tower" else (18.5, 15.5))
    if case in RAM:
        ram = w.spawn(1, "ram", (20.35, 12.5))
        order = (Order(ram, "move", point=(20, 7)) if case == "passing_ram"
                 else Order(ram, "attack", visible(w.observe(1), "tower").id))
        issue(w, {1: [order]})
        if case == "guarded_ram":
            w.spawn(2, "spearman", (19.5, 14.5))
    if case == "under_fire":
        hp, enemy_hp = w.units[actor].hp, w.units[target].hp
        issue(w, {1: [Order(actor, "stance", 3)],
                  2: [Order(target, "attack", visible(w.observe(2), "crossbowman").id)]})
        for _ in range(10):
            w.step()
            if w.observe(1).threats:
                break
        if not w.observe(1).threats or w.units[actor].hp >= hp or w.units[target].hp != enemy_hp:
            raise ValueError("missing observed damage")
    return w, actor, target


def probe(w, actor, target, script, catalog, book, case):
    from sim.economy import audit
    from sim.per import Seat
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services

    # Seed only the group and common scan state. Leave target searches, attack
    # detection, cover, targeting, direct orders and the XS log to the package.
    ranged = case in RANGED
    view = w.observe(1)
    clock = view.tick * 1000 // view.hz
    ai = HostController(script, Seat(1, w.grid.rows, STARTS, civ="britons"),
                        catalog=catalog, book=book, allow_approximate=True)

    class Group(Services):
        def begin(self, frame):
            super().begin(frame)
            self.entries[1] = [self.handle(self.own[actor])]
            for name, value in (("var103", 6), ("var104", 1), ("var121", int(ranged)),
                                ("var93", 7), ("timemilli", clock)):
                frame.goals[int(script.resolve(name))] = value
            home = int(script.resolve("vec22"))
            frame.goals.update({home: STARTS[1][0], home + 1: STARTS[1][1],
                                net_per.SELF: 1, net_per.NOW: frame.seconds, net_fire_per.SERIAL: 0})

    service = Group(Scan(ai, view), ai)
    first, last = (2862, 3029) if ranged else (1558, 1873)
    frame = ai.machine.scan(clock, service, pc=first, until=last)
    if not {first, 1885, 1904, 2094, 2407, 2480} <= set(frame.fired):
        raise ValueError("missing native contact path")
    orders = [o for o in service.bank.sent.values() if o] + list(service.stance_updates.values())
    if (service.bank.failures or len(orders) != 2 or orders[1].verb != "stance"
            or any(o.actor != actor for o in orders)):
        raise ValueError("mismatched actor or command")
    enemy = visible(view, w.units[target].kind)
    if orders[0].verb == "attack" and orders[0].target != enemy.id:
        raise ValueError("wrong attack target")
    issue(w, {1: orders})
    _, events = wire.split(frame.state.xs.log)
    reports = [e for e in events if e["kind"] == "contact"]
    if len(reports) > 1:
        raise ValueError("more than one contact command per group scan")
    report = reports[0] if reports else None
    if report:
        key = "target_id" if orders[0].verb == "attack" else "tower_id"
        if report[key] != service.handle(enemy):
            raise ValueError("XS logged the wrong object")
    before, ours = w.units[target].hp, w.units[actor].hp
    left = None
    for t in range(1, 16):
        w.step()
        if left is None and dist(w.units[actor].pos, TOWER) > 8:
            left = t
    audit(w)
    return dict(verb=orders[0].verb, stance=orders[1].target, accepted=len(orders),
                target_hp_lost=before - w.units[target].hp, actor_hp_lost=ours - w.units[actor].hp,
                exit_tick=left if case not in ("worker", "under_fire") else None,
                report=report, tags=sorted(frame.state.approximations),
                ram_detected=frame.goals.get(contact.RAM))


def compare(sim, profiles, releases):
    match = startup.use_sim(sim)
    cat, book = host_battle_profile.profile(profiles, reference=True)
    book["systems"].update(posture={"defensive_radius": 4}, incoming={"threats": "damage"})
    config = match.Match(teams=(None, None), cap=100, limit_s=1201, civs=("britons", "britons"))
    scripts = {name: package(name, config, releases) for name in TAGS}
    pairs, states = {}, {}
    for case in REASONS:
        parent, actor, target = scene(case, cat, book["systems"])
        states[case] = parent.checksum()
        pairs[case] = {name: probe(parent.fork(), actor, target, script, cat, book, case)
                       for name, script in scripts.items()}
        if parent.checksum() != states[case]:
            raise ValueError("paired scene mutated")
    return dict(schema="ab.host.contact.v1", isolated=True, training_eligible=False, calibrated=False,
                hz=2, ticks=15, seed=11, rules=cat.rules.fingerprint, index=cat.digest,
                settings=startup.digest(book["systems"]), states=states,
                scripts={name: p.digest for name, p in scripts.items()}, cases=pairs)


def check(data):
    if (data["schema"] != "ab.host.contact.v1" or data["training_eligible"] is not False
            or data["isolated"] is not True or data["calibrated"] is not False
            or (data["hz"], data["ticks"], data["seed"]) != (2, 15, 11)
            or set(data["states"]) != set(REASONS) or len(set(data["states"].values())) != len(REASONS)
            or set(data["scripts"]) != set(TAGS) or len(set(data["scripts"].values())) != 2
            or set(data["cases"]) != set(REASONS)):
        raise ValueError("wrong contact scope")
    for case, pair in data["cases"].items():
        if set(pair) != set(TAGS):
            raise ValueError("missing paired release")
        for name, row in pair.items():
            active = name == link.NAME
            reason = REASONS[case] if active else None
            report = row["report"]
            firing = reason in (5, 6)
            tower = case not in ("worker", "under_fire")
            cover = int(case in ("engaged_ram", "guarded_ram"))
            if ((row["verb"], row["stance"]) != (("attack", 2) if firing else ("move", 3))
                    or row["accepted"] != 2 or (report is None) != (reason is None)
                    or row["ram_detected"] != (cover if active else None)
                    or min(row["actor_hp_lost"], row["target_hp_lost"]) < 0
                    or (row["target_hp_lost"] > 0) != bool(firing or cover)
                    or (not tower and row["exit_tick"] is not None)
                    or (tower and row["exit_tick"] not in range(1, data["ticks"] + 1))):
                raise ValueError(f"wrong effect for {name}/{case}")
            if report is not None and (report["reason"] != reason or report["kind"] != "contact"
                           or (report["seat"], report["serial"], report["group"], report["n"]) != (1, 1, 6, 1)
                           or (report["unit"], report["upgrade"]) != ((4, 24) if case in RANGED else (38, 38))
                           or report["ram"] != cover or (report["under"] > 0) != (case == "under_fire")
                           or (report["spears"] > 0) != (case == "guarded_ram")
                           or (report["target_id"] > 0) != firing or (report["tower_id"] > 0) != tower
                           or (tower and (report["tower_range"], report["tower_distance"]) != (800, 300))):
                raise ValueError(f"wrong XS contact for {name}/{case}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--releases", type=Path, default=link.RELEASES)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compare(args.sim, args.profiles, args.releases)
    check(data)
    if args.check:
        if data != json.loads(RECEIPT.read_bytes()):
            raise ValueError("changed contact results")
        print("Verified", startup.digest(data))
    else:
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
