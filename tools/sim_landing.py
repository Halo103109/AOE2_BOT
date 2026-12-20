"""SEA-04/05. Counterfactuals in a shared headless simulator, without game access."""
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
import json
from pathlib import Path

from sim import Order, Slot, World
from sim.combat import can_fire
from sim.economy import audit
from sim.map import Grid
from tools.sim_landing_control import Coast, Convoy, FactoryDefense, LandingDefense, bombard

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "experiments/landing/protocol-v1.json"
PLAN = json.loads(PROTOCOL.read_text(encoding="utf8"))
HZ = PLAN["hz"]


@dataclass(frozen=True)
class Layout:
    stage: str
    seed: int
    direction: str
    posture: str = ""
    castle: bool = False
    scout: bool = False
    escort: bool = False
    wave: str = ""
    support: bool = False

    @property
    def coast(self):
        return Coast(self.direction == "east")

    @property
    def slots(self):
        return (3, 8) if self.coast.east else (8, 3)

    @property
    def route_y(self):
        return 29.5 if self.posture == "close" else 34.5


def layouts(stage, split):
    cfg = PLAN[stage]
    for seed, direction in product(PLAN[split], PLAN["directions"]):
        if stage == "shore":
            for axes in product(cfg["posture"], cfg["castle"], cfg["scout"], cfg["escort"]):
                yield Layout(stage, seed, direction, *axes)
        else:
            for wave, support in product(cfg["departure_s"], cfg["support"]):
                yield Layout(stage, seed, direction, wave=wave, support=support)


def issue(w, intents):
    """Unexpected order failures invalidate the fixture. No invisible retry or teleport."""
    for slot, actor, error in w.issue(intents):
        if error:
            raise ValueError(f"tick {w.tick}, slot {slot}, actor {actor}, reason {error}")


def fleet_setup(case, rules):
    attacker, defender = case.slots
    site = case.coast.point
    stock = (1800, 2000, 1700, 0)
    if case.stage == "shore":
        grid = Grid.plain(52, 42, water_y=24)
    else:
        grid = Grid(["~"*52 if 22 <= y < 36 else "."*52 for y in range(48)])
    w = World(grid, [Slot(attacker, age=4, stock=stock), Slot(defender, age=4, stock=stock)],
              seed=case.seed, rules=rules, hz=HZ, limit_s=500)
    rng = w.rng("invasion-positions")

    def mobile(slot, kind, x, y):
        return w.spawn(slot, kind, site(x+rng.uniform(-.15, .15), y+rng.uniform(-.15, .15)))

    if case.stage == "shore":
        w.spawn(defender, "town_center", site(43, 6))
        for x in (39, 42):
            w.spawn(defender, "house", site(x, 11))
        w.spawn(defender, "barracks", site(23.5, 8.5 if case.posture == "inland" else 20.5))
        w.spawn(defender, "stable", site(30.5, 21.5))
        if case.castle:
            w.spawn(defender, "castle", site(19, 22))
        builder = w.spawn(defender, "villager", site(32.5, 6.5))
        if case.posture == "reserve":
            issue(w, {defender: [Order(builder, "build", point=site(35.5, 6.5), item="barracks")]})
            w.advance(until=54)
            if w.counts["constructed"] != 1:
                raise ValueError("inland reserve not yet built")
        for x in (26, 27.5):
            mobile(defender, "fire_ship", x, 26.5)
        mobile(defender, "fishing_ship", 10 if case.scout else 44, 32)
        mobile(attacker, "cannon_galleon", 7, case.route_y)
        if case.escort:
            for x in (8, 9.5):
                mobile(attacker, "fire_ship", x, case.route_y-2)
    else:
        _load_transports(w, case)
        w.spawn(defender, "barracks", site(23.5, 6.5))
        mobile(defender, "villager", 24.5, 20.5)
        for x in range(21, 27):
            mobile(defender, "pikeman", x, 12.5)
        for x in (3.5, 5.):
            mobile(defender, "fire_ship", x, 31)
        if case.support:
            mobile(attacker, "cannon_galleon", 22, 30.5)
            for x in (20, 26):
                mobile(attacker, "galley", x, 25.5)
    audit(w)
    return w


def _load_transports(w, case):
    """Generate the same paid convoy in all branches before revealing the landing plan."""
    attacker, _ = case.slots
    site = case.coast.point
    w.spawn(attacker, "town_center", site(40, 41))
    w.spawn(attacker, "barracks", site(34.5, 42.5))
    w.spawn(attacker, "house", site(37, 46))
    stable = w.spawn(attacker, "stable", site(24.5, 42.5))
    dock = w.spawn(attacker, "dock", site(15.5, 34.5))
    for i in range(5):
        commands = [Order(stable, "train", item="scout" if i == 0 else "knight")]
        if i < 2:
            commands.append(Order(dock, "train", item="transport"))
        issue(w, {attacker: commands})
        w.step()
    w.advance(until=170)
    own = w.observe(attacker).own
    carriers = [u.id for u in own if u.kind == "transport"]
    crew = [u for u in own if u.kind in ("scout", "knight")]
    if len(carriers) != 2 or len(crew) != 5:
        raise ValueError("incomplete transport or passenger production")
    issue(w, {attacker: [Order(u, "move", point=site(x, 35.45))
                         for u, x in zip(carriers, (22.5, 27.5), strict=True)]})
    w.advance(until=200)
    # Approach one open shoreline tile at a time. A ship can be close in Euclidean
    # distance while the passenger is still one land tile short of the beach.
    def board(u, seconds):
        second = int(u.kind == "knight")
        beach = site(27.5 if second else 22.5, 36.5)
        issue(w, {attacker: [Order(u.id, "move", point=beach)]})
        w.advance(until=w.time+seconds)
        issue(w, {attacker: [Order(u.id, "board", carriers[second])]})
        w.advance(until=w.time+2)

    for u in crew:
        board(u, 10)
    # Retry a missed approach after the rest have cleared the staging area.
    for u in w.observe(attacker).own:
        if u.kind in ("scout", "knight") and not u.inside:
            board(u, 4)
    w.advance(until=290)
    if [w.units[k].capacity_used for k in carriers] != [1, 4] or w.counts["boarded"] != 5:
        raise ValueError("boarding incomplete")


def _orders(policy, view):
    own = {u.id: u for u in view.own if not u.inside}
    visible = {c.id for c in view.visible if c.owner not in view.allies}
    batch = {}
    for order in policy(view):
        if order.actor not in own or order.actor in batch:
            raise ValueError("invalid or duplicate actor")
        if order.verb == "attack" and order.target not in visible:
            raise ValueError("attack outside the current public view")
        if order != own[order.actor].order:
            batch[order.actor] = order
    return tuple(batch.values())


def controllers(snapshot, case, arm):
    if arm not in PLAN[case.stage]["arms"]:
        raise ValueError("unknown treatment")
    if case.stage == "shore":
        return (partial(bombard, coast=case.coast, route_y=case.route_y),
                FactoryDefense(case.coast, arm, snapshot.rules.types["barracks"].hp))
    wave = PLAN["landing"]["departure_s"][case.wave]
    view = snapshot.observe(case.slots[0])
    hulls = tuple(u.id for u in view.own if u.kind == "transport")
    pause = PLAN["landing"]["rally_s"] if case.wave == "rally" else 0
    return (Convoy(case.coast, snapshot.tick, hulls, wave, snapshot.rules.types, pause),
            LandingDefense(case.coast, arm))


def _seconds(at, start):
    return None if at is None else round((at-start)/HZ, 3)


def _first(events, start):
    return _seconds(next((e["tick"] for e in events), None), start)


def branch(snapshot, case, arm, *, trace=None):
    w = snapshot.fork()
    attack, defend = controllers(w, case, arm)
    start, first = w.tick, len(w.events)
    attacker, defender = case.slots
    downtime = firing = exposed = 0
    entered, leaked = set(), set()
    for index in range(PLAN[case.stage]["seconds"] * HZ):
        if index % PLAN["review_ticks"] == 0:
            first_side = _orders(attack, w.observe(attacker))
            second_side = _orders(defend, w.observe(defender))
            issue(w, {attacker: first_side, defender: second_side})
        w.step()
        # Everything below is referee-only. Never send the measured facts to a policy.
        if case.stage == "shore":
            w.observe(attacker)  # refresh the post-movement visible set before scoring
            factories = [u for u in w.units.values() if u.owner == defender and u.kind == "barracks"]
            guns = [u for u in w.units.values() if u.kind == "cannon_galleon"]
            downtime += not any(u.queue for u in factories)
            firing += any(b.id in w.players[attacker].visible and can_fire(g, b, w.spec(g), w.spec(b))
                          for g in guns for b in factories)
        else:
            guns = [u for u in w.units.values() if u.owner == attacker and u.kind in ("cannon_galleon", "galley")]
            for u in w.units.values():
                if u.kind == "knight" and not u.inside and u.y <= 10.5:
                    leaked.add(u.id)
                if u.kind == "pikeman" and any(can_fire(g, u, w.spec(g), w.spec(u)) for g in guns):
                    entered.add(u.id)
                    exposed += 1
    audit(w)
    events = w.events[first:]
    row = dict(arm=arm, orders=sum(e["event"] == "accepted" for e in events))
    if case.stage == "shore":
        row.update(_shore_score(w, case, snapshot, events, defend, downtime, firing))
    else:
        row.update(_landing_score(w, case, snapshot, events, defend, entered, leaked, exposed))
    if trace is not None:
        trace(dict(layout=asdict(case), start=start, final=w.checksum(), row=row, events=w.events))
    return row


def _shore_score(w, case, snapshot, events, defense, downtime, firing):
    attacker, defender = case.slots
    start = snapshot.tick
    main = next(u for u in snapshot.units.values() if u.kind == "barracks" and case.coast.x(u.pos[0]) < 30)
    gun = next(u for u in snapshot.units.values() if u.kind == "cannon_galleon")
    shots = [e for e in events if e["event"] == "fire" and e["actor"] == gun.id]
    hits = [e for e in events if e["event"] == "damage" and e["actor"] == gun.id
            and e["target"] == main.id and e["damage"] > 0]
    moved = [e for e in events if e["event"] == "trained" and e["actor"] != main.id]
    rebuilt = [e for e in events if e["event"] == "constructed"]
    spent = w.players[defender].totals
    paid = snapshot.players[defender].totals.get("spent", (0, 0))[1]
    return dict(
        alert_s=_seconds(defense.warned, start), sight_s=_seconds(defense.sighted, start),
        first_shot_s=_first(shots, start), first_hit_s=_first(hits, start),
        gun_shots=len(shots), main_hits=len(hits), in_range_s=firing/HZ,
        main_hp_lost=sum(e["damage"] for e in hits), main_down=int(main.id not in w.units),
        stable_down=w.losses[defender, "stable"], castle_down=w.losses[defender, "castle"],
        gun_down=int(gun.id not in w.units), escort_losses=w.losses[attacker, "fire_ship"],
        defender_ships_lost=w.losses[defender, "fire_ship"],
        defense_hits=sum(e["event"] == "damage" and e["weapon"] == "castle" and e["damage"] > 0 for e in events),
        rebuild_s=_first(rebuilt, start), backup_ready=int(bool(rebuilt) or case.posture == "reserve"),
        reserve_wood=paid, new_wood=spent.get("spent", (0, 0))[1]-paid,
        militia_trained=w.produced[defender, "militia"], first_inland_s=_first(moved, start),
        interruption_cost=sum(spent.get("interrupted", ())), no_queue_s=downtime/HZ)


def _landing_score(w, case, snapshot, events, defense, entered, leaked, exposed):
    attacker, defender = case.slots
    start = snapshot.tick
    transports = [u.id for u in snapshot.units.values() if u.kind == "transport"]
    base = next(u.id for u in snapshot.units.values() if u.owner == defender and u.kind == "barracks")
    unloaded = [e for e in events if e["event"] == "unloaded"]
    second = [e for e in unloaded if e["carrier"] == transports[1]]
    hull_hits = [e for e in events if e["event"] == "damage" and e["target"] in transports and e["damage"]]
    ship_shots = [e for e in events if e["event"] == "fire" and e["target"] in transports]
    losses = [e for e in events if e["event"] == "death" and e["reason"] == "carrier_lost"]
    defenders = {u.id for u in snapshot.units.values() if u.kind == "pikeman"}
    support_hits = [e for e in events if e["event"] == "damage" and e["target"] in defenders
                    and e["weapon"] in ("cannon_galleon", "galley") and e["damage"] > 0]
    base_hits = [e for e in events if e["event"] == "damage" and e["target"] == base and e["damage"] > 0]
    return dict(
        prep_cost=sum(snapshot.players[attacker].totals["spent"]), boarded=snapshot.counts["boarded"],
        alert_s=_seconds(defense.alarm, start), landed_s=_first(unloaded, start),
        second_landing_s=_first(second, start), second_landed=len(second), unloaded=len(unloaded),
        carrier_lost=len(losses), ship_shots=len(ship_shots), ship_hits=len(hull_hits),
        first_ship_hit_s=_first(hull_hits, start), transport_losses=w.losses[attacker, "transport"],
        defenders_exposed=len(entered), exposure_unit_s=exposed/HZ, fire_support_hits=len(support_hits),
        naval_damage_to_pikes=sum(e["damage"] for e in support_hits),
        pikes_lost=w.losses[defender, "pikeman"], reserve_losses=w.losses[defender, "fire_ship"],
        raiders_lost=w.losses[attacker, "knight"], leaked=len(leaked),
        first_base_hit_s=_first(base_hits, start), base_hp_lost=sum(e["damage"] for e in base_hits),
        base_down=int(base not in w.units))


def run(stage, split, rules, *, trace=None):
    for case in layouts(stage, split):
        snapshot = fleet_setup(case, rules)
        checksum = snapshot.checksum()
        for arm in PLAN[stage]["arms"]:
            yield dict(**asdict(case), snapshot=checksum, **branch(snapshot, case, arm, trace=trace))
        if checksum != snapshot.checksum():
            raise ValueError("mutated counterfactual starting point")
