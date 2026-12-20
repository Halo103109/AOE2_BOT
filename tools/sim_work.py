"""Generate a standalone, local opening book with task-specific DAT harvest parameters."""
from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

from sim import Grid, Order, Rules, Slot, World, accounting, match
from sim.economy import audit
from sim.harvest import Harvest, default_config
from sim.rules import RESOURCES, digest
from tools import sim_catalog, sim_catalog_effects as fx, sim_data, sim_numeric_audit
from tools import sim_work_effects as effects

INPUT_DIGEST = "48d2242f23b793653d0aa2af152df1ed1ad5f81f13c893848ef77f60c9d25905"
OUT = sim_data.WORK / "work-v1"
PUBLIC = sim_catalog.PUBLIC.with_name("work-v1.json")
OPENING = sim_data.ROOT / "sim" / "combined.json"

# (worker forms, target class, target id, task input). Foraging and farms
# both use input 16. Gold (3) and stone (2) follow DAT, not stock order.
SOURCES = {
    "berry": {"villager": ((120, 354), 7, -1, 16)},
    "herd": {"villager": ((592, 590), 58, -1, 0)},
    "hunt": {"villager": ((122, 216), -1, 48, 15)},
    "farm": {"villager": ((259, 214), -1, 50, 16)},
    "forest": {"villager": ((123, 218), 15, -1, 1)},
    "gold_vein": {"villager": ((579, 581), -1, 66, 3)},
    "stone_vein": {"villager": ((124, 220), -1, 102, 2)},
    "fish_trap": {"fishing_ship": ((13,), -1, 199, 17)},
    "deep_fish": {"fishing_ship": ((13,), 5, -1, 17)},
    "shore_fish": {"villager": ((56, 57), 33, -1, 17),
                   "fishing_ship": ((13,), 33, -1, 17)},
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def task(workers, uid, cls, target, resource):
    worker = workers[str(uid)]
    require(worker["id"] == uid, "worker form mismatch")
    found = [t for t in worker["tasks"]
             if t["action"] in (5, 110) and t["target_id"] == target
             and t["target_class"] == cls and t["input"] == resource]
    require(len(found) == 1, "expected one DAT work task per worker form")
    row = found[0]
    require(type(row["multiplier"]) is int and row["multiplier"] >= 0
            and type(row["work"]) in (int, float)
            and math.isfinite(row["work"]) and row["work"] > 0 and row["secondary_work"] == 0,
            "unresolved worker task")
    rate = worker["work_rate"]
    capacity = worker["capacity"]
    require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0 and type(capacity) is int and capacity > 0,
            "invalid work rate or capacity")
    return rate, capacity, row["work"], row["multiplier"]


def field_data(raw):
    """Resolve the same field attribute for every civilization before effects."""
    def source(uid, resource):
        values = set()
        for civ in raw.civs[1:]:
            unit = civ.units[uid]
            require(unit.id == uid and unit.class_ == 49, "invalid renewable field")
            stores = [r for r in unit.resource_storages if r.type == resource]
            require(len(stores) == 1 and stores[0].amount == unit.resource_capacity > 0,
                    "unresolved initial field store")
            values.add((round(unit.bird.work_rate, 6), unit.resource_capacity))
        require(len(values) == 1, "base production differs across field templates")
        speed, limit = values.pop()
        require(speed > 0, "missing field production speed")
        return dict(rate=speed, capacity=limit)

    land = source(50, 0)
    require(source(1187, 0) == land, "farm templates do not agree")
    amount = {c.resources[88] for c in raw.civs[1:]}
    require(len(amount) == 1 and min(amount).is_integer() and min(amount) > 0, "ambiguous fish supply")
    return dict(farm=land, fish_trap=source(199, 17), water_reserve=int(amount.pop()))


def extract(game, cache):
    """Read additional source values missing from the original normalized cache."""
    pin = sim_data.load(sim_data.PIN)
    sim_data.check_sources(sim_data.inventory(game), pin["inventory"])
    raw = sim_data.read_dat(game / sim_data.RULES, sim_data.WORK / "wheels" / sim_data.WHEEL)
    sim_data.check_sources(sim_data.inventory(game), pin["inventory"])
    require(sim_data.encode(sim_data.extract(game, raw, pin)) == sim_data.encode(cache),
            "cached rules differ from fresh extraction")
    workers = cache["economy"]["workers"]
    multipliers = {}
    for roles in SOURCES.values():
        for ids, *target in roles.values():
            for uid in ids:
                rate, capacity, _, key = task(workers, uid, *target)
                require(all(c.units[uid] and c.units[uid].resource_capacity == capacity
                            and c.units[uid].bird.work_rate == rate for c in raw.civs),
                        "base work differs across civilization templates")
                values = {c.resources[key] for c in raw.civs}
                require(len(values) == 1 and min(values) > 0, "ambiguous base work modifier")
                multipliers[str(key)] = values.pop()
    farm = {c.resources[36] for c in raw.civs[1:]}  # exclude Gaia
    require(len(farm) == 1 and min(farm) > 0 and min(farm).is_integer(), "ambiguous farm supply")
    sheep = raw.civs[0].units[594]
    require(sheep.id == 594 and sheep.class_ == 58 and sheep.resource_decay > 0, "unknown herd source")
    return dict(schema="sim.work.input.v1", build=cache["build"], multipliers=multipliers,
                farm=int(farm.pop()), fields=field_data(raw), sheep_decay=round(sheep.resource_decay, 6))


def work(workers, selection, multipliers):
    ids, *target = selection
    rows = {task(workers, uid, *target) for uid in ids}
    require(len(rows) == 1, "worker forms differ for one source")
    base, capacity, amount, key = rows.pop()
    factor = multipliers[str(key)]
    require(type(factor) in (int, float) and math.isfinite(factor) and factor > 0, "invalid work multiplier")
    return round(base * amount * factor, 6), capacity


def boat_upgrades(doc, cache, index):
    """Recover both class effects. Reject ambiguous, extra or already applied commands."""
    boat = "fishing_ship"
    uid = index["types"][boat]["id"]
    group = cache["units"][str(uid)]["class_id"]
    members = {int(k) for k, v in cache["units"].items() if v["class_id"] == group}
    require(uid == 13 and members == {uid}, "expected one fishing vessel in this class")
    require(cache["units"][str(uid)]["capacity"] == doc["types"][boat]["capacity"]
            == cache["economy"]["workers"][str(uid)]["capacity"], "base fishing capacity differs")
    result = deepcopy(doc)
    changes = {}
    for name, tid in (("fishing_lines", 906), ("gillnets", 65)):
        require(index["techs"][name]["id"] == tid, "wrong research binding")
        commands = fx.commands(cache, tid)
        speed = [fx.value(v) for op, a, b, c, v in commands if (op, a, b, c) == (5, -1, group, 13)]
        loads = [fx.value(v) for op, a, b, c, v in commands if (op, a, b, c) == (4, -1, group, 14)]
        require(len(commands) == 2 and len(speed) == len(loads) == 1 and speed[0] > 1
                and type(loads[0]) is int and loads[0] > 0, "unsupported fishing technology")
        tech = result["techs"][name]
        require(tech.get("effects") == [dict(targets=[boat], add={"capacity": loads[0]})]
                and not tech.get("rates"), "unexpected fishing effect in base profile")
        tech["effects"][0]["multiply"] = {"work_multiplier": speed[0]}
        changes[name] = loads[0], speed[0]
    return result, changes


def verify_upgrades(rules, changes):
    """Check both individual seat profiles and their stacked research order."""
    checks = 0
    for civ in ("", *rules.civilizations):
        base, _, rates, *_ = rules.profile(civ)
        cargo = base["fishing_ship"].capacity
        factor = base["fishing_ship"].work_multiplier
        research = []
        for name, (extra, speed) in changes.items():
            cargo += extra
            factor *= speed
            research.append(name)
            specs, _, after, *_ = rules.profile(civ, research)
            ship = specs["fishing_ship"]
            require(ship.capacity == cargo and math.isclose(ship.work_multiplier, factor)
                    and specs["villager"] == base["villager"] and rates == after,
                    "fishing research did not apply exclusively to boats")
            checks += 1
    return checks


def catalog_book(book, rules, index):
    """Prune only two known dormant demonstration hooks. Never change a plan or active dependency."""
    result = deepcopy(book)
    battle = result["systems"]["battlefield"]
    for section, name, uid in (("weapons", "mangonel", 280), ("healers", "monk", 125)):
        hooks = battle.get(section, {})
        require(name not in rules.types and str(uid) in index["excluded_units"] and name in hooks,
                f"recheck catalog support for {name}")
        del hooks[name]
        if not hooks:
            del battle[section]
    for section in ("weapons", "healers"):
        require(set(battle.get(section, {})) <= rules.types.keys(), "unresolved battlefield hook")
    return result


def build(book, rules, cache, index, sidecar):
    """Keep the map, budgets and policies fixed. Only the harvest settings change."""
    require(sidecar["schema"] == "sim.work.input.v1" and cache["build"] == sidecar["build"],
            "work input version differs")
    require(rules.supplies["farm"] == ("food", sidecar["farm"]), "base farm supply differs")
    economic = cache["economy"]
    result = deepcopy(book)
    cfg = default_config()
    cfg["label"] = "dat-work-"+str(cache["build"])
    cfg["farm_sources"] = dict(result["systems"]["harvest"]["farm_sources"])
    cfg["farm_sources"]["fish_trap"] = "fish_trap"
    cfg["sources"]["fish_trap"] = dict(kinds=["food"], medium="water", gatherers=["fishing_ship"])
    for source, settings in effects.growth(cache, index, sidecar["fields"]).items():
        cfg["sources"][source]["growth"] = settings
    result["systems"]["harvest"] = cfg
    require(set(cfg["sources"]) == set(SOURCES), "missing work bindings")
    cfg["sources"]["herd"]["decay_rate"] = sidecar["sheep_decay"]
    cfg["sources"]["hunt"]["decay_rate"] = round(economic["nodes"]["48"]["decay"], 6)
    readings = {}
    for source, roles in SOURCES.items():
        row = cfg["sources"][source]
        require(set(row["gatherers"]) == set(roles), "unmapped role")
        resource, = row["kinds"]
        baseline = rules.rates[resource]
        row["rate_multiplier"] = 1.0
        row["gatherer_multipliers"] = {}
        for kind, selection in roles.items():
            rate, capacity = work(economic["workers"], selection, sidecar["multipliers"])
            require(rate > 0 and baseline > 0, "invalid effective rate")
            row["gatherer_multipliers"][kind] = rate / baseline
            # Preserve ordinary capacity improvements unless the worker role
            # actually differs from the base unit (e.g. a hunter).
            if rules.types[kind].capacity != capacity:
                row.setdefault("gatherer_capacities", {})[kind] = capacity
            readings[source, kind] = rate, capacity
    cfg["scale_existing_supplies"] = True
    bonuses = effects.workers(cfg["sources"], SOURCES, cache, index)
    loaded = Harvest.from_settings(cfg)
    for (source, kind), (rate, _) in readings.items():
        spec = loaded.sources[source]
        base = round(rules.rates[spec.kinds[0]] * 1_000_000)
        require(round(base * spec.multiplier_for(kind)) == round(rate * 1_000_000),
                "fixed-point rate changed on load")
    summary = dict(schema="sim.work.v1", build=cache["build"], rules=rules.fingerprint,
                   inputs=digest(sidecar), openings=digest(result), harvest=loaded.fingerprint,
                   sources=len(SOURCES), roles=len(readings),
                   worker_form_checks=sum(len(item[0]) for row in SOURCES.values() for item in row.values()),
                   mapped_modifiers=len(sidecar["multipliers"]), bonuses=bonuses,
                   included_types=len(rules.types), techs=len(rules.techs), civs=len(rules.civilizations),
                   calibrated=False, training_updates=0)
    return result, summary


def trip(rules, book, source, kind, *, techs=(), civ="", age=3, hz=4):
    """Run a real World delivery, not a calculation from the nominal worker rate."""
    on_water = rules.types[kind].medium == "water"
    grid = Grid.plain(30, 16, water_y=8)
    world = World(grid, [Slot(1, age=age, civ=civ, techs=techs)], rules=rules, hz=hz,
                  trace=True, limit_s=360, systems={"harvest": book["systems"]["harvest"]})
    host = (world.spawn(1, "dock", (5.5, 9.5)) if on_water
            else world.spawn(1, "town_center", (5, 6)))
    worker_pos = (8.5, 5.5) if source == "farm" else (8.0, 8.5 if on_water else 7.5)
    who = world.spawn(1, kind, worker_pos)
    entry = world.harvest.sources[source]
    resource, = entry.kinds
    if source in ("farm", "fish_trap") and entry.growth:
        pos = (10.5, 5.5) if source == "farm" else (9.5, 8.5)
        field = world.spawn(1, source, pos)
        node = world.units[field].resource_id
        require(world.harvest.source(node) == source, "missing field binding")
    else:
        pos = (8.5, 8.5 if entry.medium == "water" else 7.5)
        node = world.resource(resource, pos, 250, medium=entry.medium, source=source)
    order = Order(who, "gather", world.resource_handle(1, node))
    receipt, = world.issue({1: [order]})
    require(not receipt[-1], "test command rejected")
    actor = world.units[who]
    peak = work = loaded = 0
    while not world.outcome and not world.counts["delivery"]:
        previous = actor.work + actor.cargo * hz * 1_000_000
        world.step()
        progress = actor.work + actor.cargo * hz * 1_000_000 - previous
        work = max(work, progress)
        if actor.cargo > peak:
            peak = actor.cargo
            loaded = world.tick
    require(world.counts["delivery"] == 1, "test worker did not deliver")
    shipment, = (e for e in world.events if e["event"] == "delivery")
    require(shipment["actor"] == who and shipment["target"] == host
            and shipment["resource"] == resource and shipment["amount"] == peak
            and world.players[1].stock[RESOURCES.index(resource)] == peak
            and not actor.cargo, "deposit inconsistency")
    audit(world)
    require(accounting.summarize(world)["reconciliation"]["ok"], "trip does not balance")
    return dict(work=work, quantity=peak, loaded=loaded, delivered=shipment["tick"])


def trials(rules, book, workers, sidecar, upgrades):
    """Compare measured work and deposited quantity with the selected task records."""
    rows = []
    for source, roles in SOURCES.items():
        for kind, selection in roles.items():
            rate, capacity = work(workers, selection, sidecar["multipliers"])
            stages = [(), tuple(upgrades)[:1], tuple(upgrades)] if source.endswith("_fish") or kind == "fishing_ship" else [()]
            for research in stages:
                expected, quantity = rate, capacity
                if kind == "fishing_ship":
                    for name in research:
                        extra, multiplier = upgrades[name]
                        expected *= multiplier
                        quantity += extra
                if source == "farm":
                    expected = min(expected, sidecar["fields"]["farm"]["rate"])
                values = trip(rules, book, source, kind, techs=research)
                require(values["work"] == round(expected*1_000_000)
                        and values["quantity"] == quantity, f"trial failed for {source}, {kind}, {research}")
                rows.append([source, kind, research, values])
    return {"count": len(rows), "sha256": digest(rows)}


def special_trips(rules, book, cache, index, sidecar, upgrades):
    """Check work actually accumulated, first shipment and isolation on another role."""
    rows = []
    workers = cache["economy"]["workers"]

    def prove(source, civ="", *, kind="villager", age=3, techs=(), factor=1, capacity=None):
        raw, base = work(workers, SOURCES[source][kind], sidecar["multipliers"])
        expected = raw * factor
        if source == "farm":
            # Check worker speed separately so the production cap cannot hide
            # an incorrect multiplier on a faster/slower farmer.
            farmer = rules.profile(civ, techs)[0][kind]
            modifier = Harvest.from_settings(book["systems"]["harvest"]).sources[source]
            unit_rate = rules.rates["food"] * farmer.work_multiplier
            effective = unit_rate * modifier.multiplier_for(kind, civ=civ, techs=techs)
            require(math.isclose(effective, expected, abs_tol=1e-6), "wrong raw farmer speed")
            growth = sidecar["fields"]["farm"]["rate"] * {"slavs": 1.15, "romans": 1.05}.get(civ, 1)
            expected = min(expected, growth)
        actual = trip(rules, book, source, kind, techs=techs, civ=civ, age=age)
        # Allow one micro-unit for rounding the unit multiplier before the source.
        require(abs(actual["work"] - round(expected * 1_000_000)) <= 1
                and actual["quantity"] == (base if capacity is None else capacity),
                f"unexpected trip: {source}, {kind}, {age}, {civ}, {techs}")
        rows.append((source, kind, civ, age, techs, actual))

    for source, civ, speed in (("berry", "franks", 1.15), ("herd", "britons", 1.25),
                               ("hunt", "mongols", 1.40), ("farm", "slavs", 1.23),
                               ("stone_vein", "koreans", 1.20), ("gold_vein", "turks", 1.25),
                               ("forest", "celts", 1.15), ("berry", "romans", 1.05),
                               ("farm", "romans", 1.05 * 1.038095)):
        prove(source, civ, factor=speed)
        prove("berry" if source != "berry" else "forest", civ,
              factor=1.05 if civ == "romans" else 1)

    # Ordinary and explicit role capacities must apply the same class effect once.
    for civ, source, load in (("", "farm", 10), ("aztecs", "forest", 13),
                              ("aztecs", "hunt", 38), ("aztecs", "farm", 13),
                              ("goths", "hunt", 50), ("dravidians", "shore_fish", 25)):
        prove(source, civ, capacity=load)
        items = []
        for tid in (213, 249):
            items.append(effects.technology(index, tid))
            load = math.floor(load * effects.command(cache, tid, 5, -1, 4, 14) + .5)
            prove(source, civ, techs=tuple(items), capacity=load)

    collar, plow = (effects.technology(index, n) for n in (14, 13))
    prove("farm", techs=(collar, plow), capacity=11)
    prove("forest", techs=(collar, plow))
    for civ, base in (("dravidians", 30), ("japanese", 15)):
        factor = 1
        for age, tid in enumerate((306, 422, 423, 424), 1):
            if civ == "japanese":
                factor *= effects.command(cache, tid, 5, -1, 21, 13)
            prove("deep_fish", civ, kind="fishing_ship", age=age, factor=factor, capacity=base)
        quantity = base
        for extra, multiplier in upgrades.values():
            factor *= multiplier
            quantity += extra
        prove("shore_fish", civ, age=4, kind="fishing_ship", techs=tuple(upgrades),
              capacity=quantity, factor=factor)
    prove("fish_trap", "malay", age=2, kind="fishing_ship")
    ship = rules.profile("japanese")[0]["fishing_ship"]
    require(ship.hp == 2 * rules.types["fishing_ship"].hp, "unexpected Japanese vessel health")
    return {"count": len(rows), "sha256": digest(rows)}


def paid_research(rules, book, upgrades):
    """Require real dock orders, payment, clock and prerequisites before testing faster work."""
    names = tuple(upgrades)
    initial = tuple(sum(rules.techs[k].cost[i] for k in names) for i in range(len(RESOURCES)))
    age = max(rules.techs[key].age for key in names)
    world = World(Grid.plain(30, 16, water_y=8), [Slot(1, age=age, stock=initial)],
                  rules=rules, hz=4, trace=True, systems={"harvest": book["systems"]["harvest"]})
    host = world.spawn(1, "dock", (5.5, 9.5))
    player = world.players[1]

    def order(tech):
        reply, = world.issue({1: [Order(host, "research", item=tech)]})
        return reply[-1]

    require(order(names[-1]) == "locked" and tuple(player.stock) == initial,
            "last fishing technology should be locked")
    for name in names:
        start = world.tick
        before = tuple(player.stock)
        item = rules.techs[name]
        duration = world.ticks(item.seconds)
        require(not order(name), "legal dock research rejected")
        require(tuple(a-b for a, b in zip(before, player.stock, strict=True)) == item.cost,
                "wrong technology payment")
        for _ in range(duration):
            require(name not in player.techs and not world.outcome, "instant or early technology")
            world.step()
        require(name in player.techs and world.tick == start+duration
                and player.types["fishing_ship"] == rules.profile("", player.techs)[0]["fishing_ship"],
                "dock upgrade missed or applied at the wrong tick")
    audit(world)
    require(not any(player.stock) and accounting.summarize(world)["reconciliation"]["ok"],
            "dock research accounting does not balance")
    return len(names)


def site_orders(rules, book, sidecar, cache):
    """Pay for new land and sea sites, count the build clock and reconcile their first trips."""
    tests = []
    systems = {k: book["systems"][k] for k in ("construction", "harvest")}
    for name, civ in (("farm", ""), ("fish_trap", ""), ("fish_trap", "malay")):
        water = name == "fish_trap"
        carrier = "fishing_ship" if water else "villager"
        price = rules.profile(civ)[0][name].cost
        world = World(Grid.plain(30, 16, water_y=8), [Slot(1, stock=price, age=3, civ=civ)],
                      rules=rules, hz=4, trace=True, systems=systems, limit_s=300)
        player = world.players[1]
        if water:
            world.spawn(1, "dock", (5.5, 9.5))
            pos = (10.5, 12.5)
            builder = world.spawn(1, carrier, (9.5, 12.5))
        else:
            world.spawn(1, "town_center", (5, 6))
            world.spawn(1, "mill", (14, 5))
            pos = (10.5, 5.5)
            builder = world.spawn(1, carrier, (8.5, 5.5))
        order = Order(builder, "build", item=name, point=pos)
        receipt, = world.issue({1: [order]})
        require(not receipt[-1] and not any(player.stock), f"build failed: {name}, {receipt[-1]}")
        host, = (unit for unit in world.units.values() if unit.kind == name)
        for _ in range(world.ticks(player.types[name].seconds)):
            require(host.builders_needed and not host.resource_id, "supplies available too early")
            world.step()
        require(host.resource_id and not host.builders_needed, "incorrect construction time")
        node = world.nodes[host.resource_id]
        start = node.amount
        if water:
            supply = (sidecar["fields"]["water_reserve"] if not civ
                      else effects.command(cache, 637, 1, 88, 0, -1))
            expected = supply + sidecar["fields"]["fish_trap"]["capacity"]
        else:
            expected = sidecar["farm"]
        require(start == expected and world.harvest.source(node.id) == name, "incorrect initial supply")
        while not world.counts["delivery"] and not world.outcome:
            world.step()
        load = player.types[carrier].capacity
        require(world.counts["delivery"] == 1 and tuple(player.stock) == (load, 0, 0, 0)
                and start - node.amount == load, "failed harvest or mismatched shipment")
        audit(world)
        require(accounting.summarize(world)["reconciliation"]["ok"], "field trial does not balance")
        tests.append((name, civ, price, start, world.tick, load))
    return {"count": len(tests), "sha256": digest(tests)}


def harbor_trial(rules, book, upgrades, hz):
    """Repair a working dock with a partially loaded worker, then fish through both upgrades."""
    base = rules.profile("", ())[0]
    dock, boat = base["dock"], base["fishing_ship"]
    damage = 90
    # The half-cost repair rule is a simulator setting, separate from the unit cost.
    repair = tuple(math.ceil(c * damage / (2 * dock.hp)) for c in dock.cost)
    stock = tuple(sum(x) for x in zip(boat.cost, repair, *(rules.techs[t].cost for t in upgrades), strict=True))
    systems = {k: book["systems"][k] for k in ("construction", "harvest")}
    world = World(Grid.plain(32, 18, water_y=8), [Slot(1, stock=stock, age=3)],
                  rules=rules, hz=hz, systems=systems, limit_s=200, trace=True)
    player = world.players[1]
    dock = player.types["dock"]
    require(tuple(math.ceil(c * damage / (2 * dock.hp)) for c in dock.cost) == repair, "dock cost changed")
    port = world.spawn(1, "dock", (8.5, 9.5), hp=dock.hp-damage)
    world.spawn(1, "town_center", (5, 4))
    wood = world.spawn(1, "villager", (9.5, 7.5))
    trees = world.resource("wood", (10.5, 7.5), 10, source="forest")

    def issue(*orders):
        for reply in world.issue({1: list(orders)}):
            require(not reply[-1], f"harbor order rejected: {reply[-1]}")

    def until(ready):
        while not ready() and not world.outcome:
            world.step()
        require(ready(), "harbor timeout")

    gather = Order(wood, "gather", world.resource_handle(1, trees))
    issue(Order(port, "train", item="fishing_ship"), gather)
    require(player.reserved == boat.pop, "fishing population not reserved")
    until(lambda: world.units[wood].cargo >= 3)
    load = world.units[wood].cargo
    issue(Order(wood, "repair", port))
    until(lambda: world.units[port].hp == dock.hp)
    require(world.units[wood].cargo == load and load < 10 and not world.counts["delivery"]
            and tuple(a-b for a, b in zip(stock, player.stock, strict=True))
            == tuple(a+b for a, b in zip(boat.cost, repair, strict=True)),
            "carried wood was spent or repair payment differs")
    issue(gather)
    until(lambda: world.counts["trained"])
    ship, = (u for u in world.units.values() if u.kind == "fishing_ship")
    require(world.tick == world.ticks(boat.seconds) and not player.reserved, "wrong ship production clock")
    start = world.tick
    fish = world.resource("food", ship.pos, 100, medium="water", source="deep_fish")
    issue(Order(ship.id, "gather", world.resource_handle(1, fish)))
    moments = []
    for tech in upgrades:
        before = world.tick
        issue(Order(port, "research", item=tech))
        until(lambda: tech in player.techs)
        require(world.tick == before+world.ticks(rules.techs[tech].seconds), "research clock drifted")
        moments.append((world.tick, ship.cargo, player.types[ship.kind].capacity))
    until(lambda: world.counts["delivery"] >= 3)
    deliveries = [e for e in world.events if e["event"] == "delivery"]
    loads = [e["amount"] for e in deliveries if e["actor"] == ship.id and e["target"] == port]
    require(loads == [m[2] for m in moments] and 0 < moments[0][1] < boat.capacity
            and tuple(player.stock) == (sum(loads), 10, 0, 0), "cargo mismatch at the dock")
    audit(world)
    require(accounting.summarize(world)["reconciliation"]["ok"], "harbor accounts disagree")
    return dict(hz=hz, trained=start, repaired=repair, upgrades=moments, loads=loads, end=world.tick)


def reconcile(cache, index, rules):
    """Recheck every runtime field, including the additional water structure."""
    require("fish_trap" not in index["types"] and "id199" not in index["unit_keys"]
            and rules.types["fish_trap"].medium == "water", "conflicting water structure")
    lookup = deepcopy(index)
    lookup["types"]["fish_trap"] = dict(id=199, form_id=199, production_id=199, notes=[])
    lookup["unit_keys"]["id199"] = "fish_trap"
    return sim_numeric_audit.reconcile(cache, lookup, rules)


def generate(cache, index, original, book, sidecar):
    doc, upgrades = boat_upgrades(original, cache, index)
    doc["label"] = f"Build {cache['build']} / work-v1 / partial, uncalibrated"
    effects.resources(doc, cache, index, sidecar["fields"])
    effects.unit_effects(doc, cache, index)
    rules = Rules.from_dict(doc)
    openings, report = build(book, rules, cache, index, sidecar)
    report["numeric_fields"] = reconcile(cache, index, rules)
    report["seat_upgrade_checks"] = verify_upgrades(rules, upgrades)
    report["trials"] = trials(rules, openings, cache["economy"]["workers"], sidecar, upgrades)
    report["special_trips"] = special_trips(rules, openings, cache, index, sidecar, upgrades)
    report["paid_research"] = paid_research(rules, openings, upgrades)
    report["field_orders"] = site_orders(rules, openings, sidecar, cache)
    report["worker_commands"] = effects.coverage(cache, index, SOURCES, sidecar)
    ports = [harbor_trial(rules, openings, upgrades, hz) for hz in (1, 2, 4, 8)]
    report["harbors"] = dict(count=len(ports), sha256=digest(ports))
    report["base_rules"] = Rules.from_dict(original).fingerprint
    report["base_openings"] = digest(book)
    return doc, openings, report


def publish(folder, *, game=None, check=False, summary=False):
    folder = sim_catalog.destination(folder)
    if summary:
        require(folder == OUT and PUBLIC.resolve() == PUBLIC, "summary only for the default work profile")
    base, audit = sim_numeric_audit.verified()
    cache = sim_data.load(sim_data.LOCAL_RULES)
    index = sim_data.load(sim_catalog.DEFAULT / "lookup.json")
    original = sim_data.load(sim_catalog.DEFAULT / "match.rules.json")
    template = match.openings(OPENING)
    book = catalog_book(template, base, index)
    source = folder / "inputs.json"
    require(source.resolve() == source, "invalid local inputs path")
    if game is None:
        require(source.is_file(), "first conversion requires --game PATH")
    sidecar = extract(game, cache) if game is not None else sim_data.load(source)
    # The additional input multipliers and supply parameters come from
    # the same pinned build. Do not silently accept an edited local cache.
    require(digest(sidecar) == INPUT_DIGEST, "worker sidecar differs from pinned build")
    doc, openings, report = generate(cache, index, original, book, sidecar)
    report["original_openings"] = digest(template)
    report["excluded_hooks"] = ["healers.monk", "weapons.mangonel"]
    require(report["base_rules"] == base.fingerprint and report["build"] == audit["build"],
            "catalog changed during generation")
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    files = {source: sim_data.encode(sidecar), folder / "match.rules.json": sim_data.encode(doc),
             folder / "catalog.json": sim_data.encode(book), folder / "combined.json": sim_data.encode(openings)}
    # Detect conflicts before creating additional files in a partial output.
    for path, raw in files.items():
        require(path.resolve() == path and (not path.exists() or path.read_bytes() == raw),
                f"{path.name} differs from expected data, choose a new output folder")
    for path, raw in files.items():
        sim_catalog.check_or_create(path, raw, check)
    loaded = Rules.load(folder / "match.rules.json")
    saved = match.openings(folder / "combined.json")
    require(loaded.fingerprint == report["rules"] and digest(saved) == report["openings"],
            "saved profile differs")
    if summary:
        if PUBLIC.exists():
            require(sim_data.load(PUBLIC) == report, "summary differs from fresh conversion")
        else:
            raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
            sim_catalog.check_or_create(PUBLIC, raw.encode(), check)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, help="read and validate the installed DAT on first generation")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true", help="require identical existing files")
    parser.add_argument("--summary", action="store_true", help="also compare or publish aggregate fields only")
    args = parser.parse_args(argv)
    try:
        report = publish(args.output, game=args.game, check=args.check, summary=args.summary)
        print(sim_data.encode(report).decode().strip())
    except (KeyError, ValueError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
