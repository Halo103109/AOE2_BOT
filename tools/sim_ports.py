"""Paired experiments on naval production, fishery disruption and port blockades."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import dist
from pathlib import Path
from random import Random
from statistics import mean

from sim import Order, Rules, Slot, World
from sim.map import Grid
from sim.rules import RESOURCES, digest, integer
from sim.run import run

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "experiments/ports/protocol-v1.json").read_text(encoding="utf8"))
WIDTH, HEIGHT, COAST = 72, 42, 14


@dataclass(frozen=True)
class Trial:
    phase: str
    case: str
    seed: int = 17
    reverse: bool = False
    home: int = 2
    opponent: int = 7
    ally: int = 11

    def __post_init__(self):
        if self.case not in PROTOCOL["phases"].get(self.phase, {}).get("cases", ()):
            raise ValueError("unknown experiment or counterexample")
        if type(self.reverse) is not bool:
            raise ValueError("reverse must be boolean")
        integer(self.seed)
        ids = [integer(i, 1) for i in (self.home, self.opponent, self.ally)]
        if len(set(ids)) != len(ids):
            raise ValueError("use distinct seat IDs")

    @property
    def actions(self):
        return PROTOCOL["phases"][self.phase]["actions"]


@dataclass(frozen=True)
class Coast:
    """Public terrain, fishing grounds and rally points. No enemy positions or case labels."""
    rows: tuple[str, ...]
    direction: int

    def point(self, x, y):
        return (x if self.direction == 1 else WIDTH-x, y)

    @property
    def port(self):
        return self.point(20.5, COAST+1.5)

    @property
    def bank(self):
        return self.point(26.5, 25.5)

    @property
    def gate(self):
        return self.point(20.5, 20.5)

    @property
    def channel(self):
        return self.point(36, 22.5)

    @property
    def other(self):
        return Coast(self.rows, -self.direction)

    def alternate(self):
        # Only the designated secondary inlet is available for this experiment.
        # Discover feasibility from the public terrain, not hidden occupancy.
        for x in (6.5, 7.5, 8.5):
            site = self.point(x, COAST+1.5)
            cells = Grid.footprint(site, 3)
            if all(self.rows[y][x] == "~" for x, y in cells) and any(
                    self.rows[y-1][x] == "." for x, y in cells):
                return site
        return None


def _layout(trial):
    grid = Grid.plain(WIDTH, HEIGHT, water_y=COAST)
    rows = list(grid.rows)
    if trial.case == "no_beach":
        rows[COAST-1] = "#"*14 + "."*(WIDTH-14)
    if trial.reverse:
        rows = [row[::-1] for row in rows]
    return Coast(tuple(rows), -1 if trial.reverse else 1)


def _base(w, seat, coast):
    w.spawn(seat, "town_center", coast.point(20, 7))
    w.spawn(seat, "dock", coast.port)
    for x in (14, 17, 23):
        w.spawn(seat, "house", coast.point(x, 3))
    for x in (17.5, 18.5, 22.5):
        w.spawn(seat, "villager", coast.point(x, 10.5))
    for x, kind in ((17.5, "wood"), (22.5, "gold")):
        w.resource(kind, coast.point(x, 9.5), 1400)
    for x in (25.5, 26.5, 27.5):
        w.spawn(seat, "fishing_ship", coast.point(x, 25.5))
    w.resource("food", coast.bank, 1800, medium="water")


def setup(trial, *, rules=None):
    """Run a shared economic prefix, then freeze the branch point before mobilization."""
    rules = rules or Rules.load()
    if (rules.types["town_center"].footprint, rules.types["dock"].footprint,
            rules.types["house"].footprint) != (4, 3, 2):
        raise ValueError("layout requires standard TC, dock and house footprints")
    for k in ("galley", "fishing_ship"):
        if rules.types[k].medium != "water" or rules.types[k].producer != "dock":
            raise ValueError(f"expected a trainable ship: {k}")
    coast = _layout(trial)
    wood = 0 if trial.case == "low_wood" else 200
    seats = [Slot(trial.home, 1, age=3, stock=(0, wood, 40, 0)),
             Slot(trial.opponent, 2, age=3, stock=(0, 200, 40, 0))]
    if trial.phase == "blockade":
        seats.append(Slot(trial.ally, 1, age=3))
    w = World(Grid(coast.rows), seats, seed=trial.seed, rules=rules, hz=PROTOCOL["hz"],
              limit_s=PROTOCOL["warmup_s"]+PROTOCOL["window_s"])
    _base(w, trial.home, coast)
    _base(w, trial.opponent, coast.other)
    rng = Random(f"ports/{trial.seed}")
    if trial.phase == "blockade":
        w.spawn(trial.ally, "house", coast.point(5, 6))
        for x in (6.5, 7.5, 8.5):
            w.spawn(trial.ally, "galley", coast.point(x, 33.5))
        sentries = [(18.5, 19.5), (21.5, 20.5), (23.5, 18.5)]
    else:
        sentries = [(35.5, 21.5), (36.5, 23.5)]
    if trial.case != "clear":
        for x, y in sentries:
            w.spawn(trial.opponent, "galley", coast.point(x+rng.uniform(-.4, .4),
                                                         y+rng.uniform(-.4, .4)))
    run(w, {i: _harvest for i in (trial.home, trial.opponent)}, until=PROTOCOL["warmup_s"])
    return w, coast


def _order(u, verb, target=0, **kw):
    action = Order(u.id, verb, target, **kw)
    if action != u.order:
        yield action


def _harvest(view, skip=None):
    """Fish is the only source of food. Two of the three initial workers chop wood."""
    workers = [u for u in view.own if u.kind == "villager"]
    boats = [u for u in view.own if u.kind == "fishing_ship"]
    for i, u in enumerate(workers + boats):
        if u.id == skip or u.inside or u.order.verb != "idle":
            continue
        resource = "food" if u.kind == "fishing_ship" else "gold" if i % 3 == 2 else "wood"
        options = [(dist(u.pos, pos), nid) for nid, kind, pos, amount, _, _ in view.resources
                   if kind == resource and amount > 0]
        if options:
            yield Order(u.id, "gather", min(options)[1])


def _enemies(view):
    return [u for u in view.visible if u.owner not in view.allies]


def _recent_threat(view, port):
    return any(u.owner not in view.allies and u.kind == "galley" and dist(u.pos, port) <= 9
               and view.tick-u.tick <= PROTOCOL["memory_s"]*view.hz
               for u in (*view.visible, *view.memory))


def _can_pay(stock, spec):
    return all(have >= need for have, need in zip(stock, spec.cost))


def _economy(view, action, coast, rules):
    stock = list(view.stock)
    objects = rules.types
    used = view.pop + sum(objects[k].pop for u in view.own for k in u.queue)
    target = coast.alternate() if action == "rebuild" else coast.port
    dock = next((u for u in view.own if u.kind == "dock" and u.pos == target), None)
    worker = None
    if target and (not dock or not dock.finished):
        workers = [u for u in view.own if u.kind == "villager" and not u.inside]
        if workers and (dock or _can_pay(stock, objects["dock"])):
            lead = min(workers, key=lambda u: u.id)
            worker = lead.id
            stand = target[0], COAST-.5
            if dock:
                yield from _order(lead, "finish", dock.id)
            elif dist(lead.pos, stand) > .45:
                yield from _order(lead, "move", point=stand)
            else:
                yield Order(lead.id, "build", point=target, item="dock")
                stock = [v-q for v, q in zip(stock, objects["dock"].cost)]
    yield from _harvest(view, worker)
    pause = action == "pause" and _recent_threat(view, coast.port)
    remaining = PROTOCOL["window_s"]+PROTOCOL["warmup_s"]-view.tick/view.hz
    # Book the galley first, then consume food for the land economy.
    tc = next((u for u in view.own if u.kind == "town_center"), None)
    for building, name in ((None if pause else dock, "galley"), (tc, "villager")):
        spec = objects[name]
        if (building and building.finished and not building.queue and remaining >= spec.seconds
                and used+spec.pop <= view.limit and _can_pay(stock, spec)):
            yield Order(building.id, "train", item=name)
            stock = [v-q for v, q in zip(stock, spec.cost)]
            used += spec.pop


def _fight(u, enemies, point, *, priority="galley", transit=None):
    if transit is not None:
        yield from _order(u, "move", point=transit)
        return
    choices = [e for e in enemies if e.kind in ("galley", "fishing_ship") and dist(u.pos, e.pos) <= 11]
    if choices:
        enemy = min(choices, key=lambda e: (e.kind != priority, dist(u.pos, e.pos), e.hp, e.id))
        yield from _order(u, "attack", enemy.id)
    elif dist(u.pos, point) > 2:
        yield from _order(u, "move", point=point)
    else:
        yield from _order(u, "guard")


def _fleet(view, action, coast):
    enemies = _enemies(view)
    ships = [u for u in view.own if u.kind == "galley"]
    staged = [u.id for u in ships if dist(u.pos, coast.port) <= 4.5 and u.order.verb in ("idle", "guard")]
    for u in ships:
        if action == "muster" and u.id in staged and len(staged) < PROTOCOL["muster_count"]:
            yield from _order(u, "guard")
            continue
        x = u.pos[0] if coast.direction == 1 else WIDTH-u.pos[0]
        if action == "raid":
            waypoint = coast.point(43, 35) if x < 40 else None
            if x < 30 and u.pos[1] < 32:
                waypoint = coast.point(29, 34)
            yield from _fight(u, enemies, coast.other.bank, priority="fishing_ship", transit=waypoint)
        elif action == "rebuild":
            waypoint = coast.point(28, 32) if x < 25 else None
            if x < 15 and u.pos[1] < 29:
                waypoint = coast.point(9, 31)
            yield from _fight(u, enemies, coast.channel, transit=waypoint)
        else:
            yield from _fight(u, enemies, coast.channel)


def controllers(trial, action, coast, rules):
    """Construct independent policies. Each policy receives its own seat's View only."""
    if action not in trial.actions:
        raise ValueError(f"unknown {trial.phase} intervention")
    effective = "pause" if action == "rebuild" and not coast.alternate() else action
    reserve_start = rules.types["galley"].seconds-PROTOCOL["reserve_lead_s"]
    pattern = "block" if trial.case in ("no_beach", "low_wood") else trial.case

    def home(view):
        yield from _economy(view, effective, coast, rules)
        yield from _fleet(view, effective, coast)

    def opponent(view):
        yield from _harvest(view)
        enemies = _enemies(view)
        elapsed = view.tick/view.hz-PROTOCOL["warmup_s"]
        for u in view.own:
            if u.kind != "galley":
                continue
            if pattern == "feint" and elapsed >= PROTOCOL["feint_s"]:
                yield from _order(u, "move", point=coast.point(61, 32))
            elif pattern == "interdict" and elapsed >= PROTOCOL["interdict_s"]:
                yield from _fight(u, enemies, coast.bank, priority="fishing_ship")
            elif pattern in ("block", "feint"):
                # Disengage from the dock as soon as a visible warship emerges.
                sailing = [e for e in enemies if e.kind == "galley" and dist(e.pos, coast.gate) <= 8]
                if sailing:
                    target = min(sailing, key=lambda e: (e.hp, dist(u.pos, e.pos), e.id))
                    yield from _order(u, "attack", target.id)
                elif dist(u.pos, coast.gate) > 4:
                    yield from _order(u, "move", point=coast.gate)
                else:
                    yield from _order(u, "guard")
            else:
                yield from _order(u, "guard")

    def reserve(view):
        enemies = _enemies(view)
        for u in view.own:
            if u.kind == "galley":
                if action == "breakout" and view.tick/view.hz-PROTOCOL["warmup_s"] >= reserve_start:
                    yield from _fight(u, enemies, coast.gate)
                else:
                    yield from _order(u, "guard")

    bots = {trial.home: home, trial.opponent: opponent}
    if trial.phase == "blockade":
        bots[trial.ally] = reserve
    return bots


class Referee:
    """Measure objective coverage and transit. No policy receives this object."""

    def __init__(self, trial, coast, w):
        self.trial, self.coast = trial, coast
        self.start = w.time
        self.ports = {u.id: u.pos for u in w.units.values() if u.kind == "dock" and u.owner == trial.home}
        self.primary = next(iter(self.ports))
        self.offset = len(w.events)
        self.birth = {}
        self.exits = {}
        self.arrivals = {}
        self.durations = Counter(reserve_away_s=0)
        self.streak = 0
        self.recovery = None
        self.first_seen = None

    def __call__(self, w):
        t, trial, coast = w.time-self.start, self.trial, self.coast
        for e in w.events[self.offset:]:
            if e.get("owner") != trial.home:
                continue
            if e["event"] == "spawn" and e["kind_name"] == "dock":
                self.ports[e["actor"]] = e["pos"]
            if e["event"] == "trained" and e["kind_name"] == "galley":
                self.birth[e["target"]] = (e["tick"]/w.hz-self.start, self.ports[e["actor"]])
        self.offset = len(w.events)
        fleet = [u for u in w.units.values() if u.kind == "galley" and not u.inside]
        for ship in fleet:
            if dist(ship.pos, coast.channel) <= PROTOCOL["arrival_radius"]:
                self.arrivals.setdefault(ship.owner, t)
            if ship.id in self.birth and dist(ship.pos, self.birth[ship.id][1]) >= PROTOCOL["exit_radius"]:
                self.exits.setdefault(ship.id, t)
        view = w.observe(trial.home)
        if self.first_seen is None and any(u.kind == "galley" for u in _enemies(view)):
            self.first_seen = t
        if w.tick >= w.limit:
            return
        radius = w.rules.types["galley"].radius

        def covered(point, owner):
            for ship in fleet:
                if ship.owner == owner:
                    spec = w.spec(ship)
                    gap = max(0, dist(ship.pos, point)-spec.radius-radius)
                    if spec.minimum <= gap <= spec.reach:
                        return True
            return False

        clear = not covered(coast.channel, trial.opponent)
        self.durations["channel_clear_s"] += int(clear)
        self.durations["channel_held_s"] += int(clear and covered(coast.channel, trial.home))
        gates = {uid: (pos[0], coast.gate[1]) for uid, pos in self.ports.items()
                 if uid in w.units and not w.units[uid].builders_needed}
        free = [uid for uid, pt in gates.items() if not covered(pt, trial.opponent)]
        self.durations["main_open_s"] += int(self.primary in free)
        self.durations["any_open_s"] += int(bool(free))
        self.streak = self.streak+1 if free else 0
        if self.streak == PROTOCOL["clear_s"] and self.recovery is None:
            self.recovery = t+1-self.streak
        if any(u.owner == trial.ally and dist(u.pos, coast.point(7.5, 33.5)) > 5 for u in fleet):
            self.durations["reserve_away_s"] += 1

    def measures(self, w, prefix, report):
        """Separately record expenditure, realized losses, and censored launches."""
        trial = self.trial
        events = w.events[len(prefix.events):]
        end, duration = w.time, w.time-self.start
        death = {e["actor"]: e["tick"]/w.hz for e in events if e["event"] == "death"}
        busy, began = 0, None
        for e in events:
            if e["actor"] != self.primary:
                continue
            if e["event"] == "queued":
                began = e["tick"]/w.hz
            if e["event"] in ("trained", "death") and began is not None:
                busy += e["tick"]/w.hz-began
                began = None
        if began is not None:
            busy += end-began
        idle = death.get(self.primary, end)-self.start-busy
        span = PROTOCOL["survival_s"]
        eligible = {uid: t for uid, (t, _) in self.birth.items() if t+span <= duration}
        survived = [uid for uid, t in eligible.items() if death.get(uid, end+1) > self.start+t+span]
        escaped = [uid for uid in survived if uid in self.exits and self.exits[uid] <= eligible[uid]+span]
        players = report["players"]
        home = players[str(trial.home)]
        opponent = players[str(trial.opponent)]
        ally = players.get(str(trial.ally), {})

        def delta(owner, key):
            p, q = (world.players[owner].totals for world in (w, prefix))
            return [a-b for a, b in zip(p.get(key, (0,)*4), q.get(key, (0,)*4))]

        delivered, spent = delta(trial.home, "delivered"), delta(trial.home, "spent")
        fish = delta(trial.opponent, "delivered")[0]
        if any(initial+gain-cost != final for initial, gain, cost, final in zip(
                prefix.players[trial.home].stock, delivered, spent, home["stock"])):
            raise AssertionError("branch stock does not balance")
        if len(self.birth) != home["produced"].get("galley", 0):
            raise AssertionError("untracked launches")
        losses = home["lost"].get("galley", 0)
        if len(self.birth) != losses+home["alive"].get("galley", 0):
            raise AssertionError("unaccounted warships")
        a, b = (self.arrivals.get(owner) for owner in (trial.home, trial.opponent))
        return dict(
            **self.durations, recovered_s=self.recovery, first_seen_s=self.first_seen,
            arrival_s=a, enemy_arrival_s=b, arrival_gap_s=None if a is None or b is None else a-b,
            idle_s=idle, launched=len(self.birth), exited=len(self.exits),
            first_launch_s=min((t for t, _ in self.birth.values()), default=None),
            first_exit_s=min(self.exits.values(), default=None), observed_30=len(eligible),
            censored=len(self.birth)-len(eligible), alive_30=len(survived), escaped_30=len(escaped),
            own_losses=losses, enemy_losses=opponent["lost"].get("galley", 0),
            auxiliary_losses=ally.get("lost", {}).get("galley", 0),
            fish_losses=home["lost"].get("fishing_ship", 0),
            enemy_fish_losses=opponent["lost"].get("fishing_ship", 0),
            lost_warship_value=losses*sum(w.rules.types["galley"].cost),
            delivered_fish=delivered[0], enemy_fish=fish,
            delivered_wood=delivered[1], delivered_gold=delivered[2],
            extra_workers=home["produced"].get("villager", 0), extra_ports=home["built"].get("dock", 0),
            spent=spent, stock=home["stock"], rejected=report["events"].get("rejected", 0))


def branches(trial, *, rules=None, actions=None):
    """Share an actual warm-up. Each intervention starts from an independent deep copy."""
    prefix, coast = setup(trial, rules=rules)
    before = prefix.checksum()
    rows = []
    for action in trial.actions if actions is None else actions:
        w = prefix.fork()
        if w.checksum() != before:
            raise AssertionError("branch differs at reset")
        observe = Referee(trial, coast, w)
        bots = controllers(trial, action, coast, w.rules)
        report = run(w, bots, sample=observe, interval=PROTOCOL["interval_s"])
        rows.append(dict(phase=trial.phase, case=trial.case, action=action, seed=trial.seed,
                         reverse=trial.reverse, initial=before, trace=digest(w.events),
                         final=w.checksum(), fallback=action == "rebuild" and not coast.alternate(),
                         metrics=observe.measures(w, prefix, report)))
    if prefix.checksum() != before:
        raise AssertionError("intervention changed the common prefix")
    return rows


def _average(values):
    return round(mean(values), 3) if values else None


def aggregate(rows):
    """Report conditional times with denominators. Mirrors are paired, not new seeds."""
    panels = {}
    for row in rows:
        key = "/".join(row[k] for k in ("phase", "case", "action"))
        pair = panels.setdefault(key, {}).setdefault(row["seed"], {})
        if row["reverse"] in pair:
            raise ValueError("duplicate run")
        pair[row["reverse"]] = row
    summary = {}
    for key, pairs in panels.items():
        if any(set(pair) != {True, False} for pair in pairs.values()):
            raise ValueError("incomplete mirror pair")
        group = [r for pair in pairs.values() for r in pair.values()]
        ms = [r["metrics"] for r in group]
        common = ("launched", "own_losses", "enemy_losses", "delivered_fish", "enemy_fish",
                  "fish_losses", "enemy_fish_losses", "extra_workers", "delivered_wood", "delivered_gold")
        if group[0]["phase"] == "assembly":
            fields = common + ("channel_clear_s", "channel_held_s")
            times = ("arrival_s", "enemy_arrival_s", "arrival_gap_s")
        else:
            fields = common + ("exited", "main_open_s", "any_open_s", "idle_s", "extra_ports",
                               "lost_warship_value", "auxiliary_losses", "reserve_away_s")
            times = ("first_launch_s", "first_exit_s", "recovered_s")
        stats = {k: _average([m[k] for m in ms]) for k in fields}
        stats["spent"] = [_average(list(col)) for col in zip(*(m["spent"] for m in ms))]
        for name in times:
            observed = [m[name] for m in ms if m[name] is not None]
            stats[name] = [_average(observed), len(observed)]
        if group[0]["phase"] == "blockade":
            stats["fallbacks"] = sum(r["fallback"] for r in group)
            for name in ("alive_30", "escaped_30", "observed_30", "censored"):
                stats[name] = sum(m[name] for m in ms)
        stats["mirror_losses_differ"] = sum(
            pair[True]["metrics"]["own_losses"] != pair[False]["metrics"]["own_losses"]
            for pair in pairs.values())
        stats["mirror_launches_differ"] = sum(
            pair[True]["metrics"]["launched"] != pair[False]["metrics"]["launched"]
            for pair in pairs.values())
        summary[key] = stats
    return summary


def study(rules, *, pilot=False):
    seeds = [PROTOCOL["pilot_seed"]] if pilot else PROTOCOL["seeds"]
    sources = [ROOT/"sim"/(mod+".py") for mod in ("world", "model", "combat", "economy",
                                                  "map", "rules", "run")]
    code = digest({f.name: f.read_text(encoding="utf8") for f in sources + [Path(__file__)]})
    rows = []
    for phase, design in PROTOCOL["phases"].items():
        for case in design["cases"]:
            for seed in seeds:
                for reverse in PROTOCOL["mirror"]:
                    rows.extend(branches(Trial(phase, case, seed, reverse), rules=rules))
    result = dict(schema="ports.summary.v1", protocol=digest(PROTOCOL), implementation=code,
                  rules=rules.fingerprint, pilot=pilot, seeds=seeds, resources=RESOURCES,
                  games=len(rows), rejected=sum(r["metrics"]["rejected"] for r in rows),
                  runs_sha256=digest(rows), cases=aggregate(rows))
    return result, rows


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", type=Path, help="optional sim.rules.v1 file")
    cli.add_argument("--pilot", action="store_true", help="run only the development seed")
    cli.add_argument("--output", type=Path, required=True, help="new local result directory")
    args = cli.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        summary, rows = study(Rules.load(args.rules), pilot=args.pilot)
        args.output.mkdir(parents=True)
        for name, payload in (("runs", rows), ("summary", summary)):
            with (args.output / f"{name}.json").open("x", encoding="utf8", newline="\n") as f:
                json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)
                f.write("\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
        if summary["rejected"]:
            raise SystemExit(1)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
