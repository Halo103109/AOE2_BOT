"""Paired spatial tactics for training and diagnostics, outside the simulation core."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from math import ceil, dist
from pathlib import Path
from random import Random

from sim import Order, Rules, Slot, World
from sim.map import Grid
from sim.rules import digest, integer
from sim.run import run

KINDS = ("turtle", "tower", "forward_tc", "all_in", "two_front")
VARIANTS = ("early", "late")
WIDTH, HEIGHT = 64, 48


@dataclass(frozen=True)
class Tactic:
    kind: str
    variant: str = "early"
    active: bool = True
    attackers: tuple[int, ...] = (2,)
    defenders: tuple[int, ...] = (1,)
    delay_s: int | None = None
    limit_s: int = 180
    hz: int = 2

    def __post_init__(self):
        if self.kind not in KINDS or self.variant not in VARIANTS or type(self.active) is not bool:
            raise ValueError("unsupported tactic or variant")
        for name in ("attackers", "defenders"):
            seats = tuple(integer(n, 1) for n in getattr(self, name))
            if not seats:
                raise ValueError("at least one seat per side required")
            object.__setattr__(self, name, seats)
        seats = self.attackers + self.defenders
        if len(set(seats)) != len(seats):
            raise ValueError("player IDs must be unique")
        integer(self.hz, 1)
        integer(self.limit_s, 1)
        if self.delay_s is not None:
            integer(self.delay_s)

    @property
    def start(self):
        return self.delay_s if self.delay_s is not None else (0 if self.variant == "early" else 14)


@dataclass(frozen=True)
class Lane:
    """Public start locations. Opponent units and orders are never supplied here."""
    home: int
    target: int
    y: int
    direction: int

    def point(self, x, y, *, far=False):
        return ((self.target if far else self.home) + self.direction*x, self.y+y)


def _ring(lane, radius):
    """Eight independent workers start on different stretches of one closed square."""
    lo, hi = -radius, radius-1
    chains = []
    for edge in (lo, hi):
        for horizontal in (True, False):
            span = range(lo, hi+1) if horizontal else range(lo+1, hi)
            line = [(n, edge) if horizontal else (edge, n) for n in span]
            for segment in (line[:len(line)//2], line[len(line)//2:][::-1]):
                chain = []
                for x, y in segment:
                    site = lane.point(x+.5, y+.5)
                    worker = lane.point(min(hi-1, max(lo+1, x))+.5, min(hi-1, max(lo+1, y))+.5)
                    chain.append((site, worker))
                chains.append(tuple(chain))
    return tuple(chains)


def _plans(cfg, lane, rules):
    """One entry per crew, with sequential jobs and a safe point outside each foundation."""
    early = cfg.variant == "early"
    if cfg.kind == "turtle":
        return "wall", _ring(lane, 7 if early else 8)
    if cfg.kind == "tower":
        width = rules.types["tower"].footprint
        offset = (width % 2)/2
        # The control builds the same towers behind its original base.
        x = (-9 if early else -8) + offset
        ys = (-6, 5) if early else (-4, 7)
        sites = [lane.point(x, y+offset, far=cfg.active) for y in ys]
    elif cfg.kind == "forward_tc":
        width = rules.types["town_center"].footprint
        sites = [lane.point(-8, 0 if early else -2, far=True) if cfg.active else lane.point(0, 0)]
    else:
        return None, ()
    step = lane.direction*(width/2+.5)*(1 if cfg.active else -1)
    return ("tower" if cfg.kind == "tower" else "town_center",
            tuple(((site, (site[0]-step, site[1])),) for site in sites))


def _wave(cfg):
    if cfg.kind not in ("all_in", "two_front"):
        return ()
    if cfg.variant == "early":
        return ("militia", "militia", "archer") if cfg.kind == "all_in" else (
            "spearman", "spearman", "archer")
    return ("spearman", "spearman", "knight") if cfg.kind == "all_in" else (
        "militia", "militia", "scout")


def _budget(cfg, lane, rules):
    kind, lines = _plans(cfg, lane, rules)
    purchases = [kind for chain in lines for _ in chain] if kind else list(_wave(cfg))*3
    return tuple(sum(rules.types[name].cost[i] for name in purchases) for i in range(4))


def _changed(unit, verb, target=0, **kwargs):
    action = Order(unit.id, verb, target, **kwargs)
    if action != unit.order:
        yield action


def _construction(own, workers, kind, lines, width):
    # Decide exclusively from current friendly objects. This survives World.fork()
    # without also needing a mutable script counter.
    sites = {u.pos: u for u in own.values() if u.kind == kind}
    for n, chain in enumerate(lines):
        crew = [own[i] for i in workers[n::len(lines)] if i in own and not own[i].inside]
        if not crew:
            continue
        for point, approach in chain:
            building = sites.get(point)
            if building and building.finished and kind == "wall":
                continue
            for index, worker in enumerate(crew):
                if building:
                    yield from _changed(worker, "board" if building.finished else "finish", building.id)
                elif index == 0 and dist(worker.pos, approach) < .45:
                    if not any(not u.inside and all(-width/2 <= x-y < width/2
                                                    for x, y in zip(u.pos, point)) for u in own.values()):
                        yield from _changed(worker, "build", point=point, item=kind)
                else:
                    # Keep followers clear of both the site and the lead builder.
                    direction = 1 if point[0] > approach[0] else -1
                    x = approach[0]-direction*((index+1)//2)*.65
                    y = approach[1]+(0 if not index else .6 if index % 2 else -.6)
                    yield from _changed(worker, "move", point=(x, y))
            break


def _income(view, ids):
    """Work food and wood using the same hidden-information boundary as the learner."""
    for worker in view.own:
        if worker.id not in ids or worker.inside or worker.order.verb != "idle":
            continue
        sites = [(dist(worker.pos, pos), uid) for uid, kind, pos, stock, terrain, _ in view.resources
                 if stock and kind in ("food", "wood") and terrain == "land"]
        if sites:
            yield Order(worker.id, "gather", min(sites)[1])


def _opponent(cfg, lane, rules, workers, producers):
    plan, lines = _plans(cfg, lane, rules)
    wave = _wave(cfg)
    launch = cfg.start + ceil(max((rules.types[k].seconds*3 for k in wave), default=0)) + 1

    def control(view):
        own = {u.id: u for u in view.own}
        if cfg.kind != "forward_tc":
            yield from _income(view, workers if wave else workers[8:])
        elapsed = view.tick//view.hz - cfg.start
        if elapsed < 0:
            return
        if plan:
            if cfg.active or cfg.kind != "turtle":
                yield from _construction(own, workers[:8], plan, lines, rules.types[plan].footprint)
            return
        # Three actual queue entries per building. The simulation charges resources
        # and population and resolves interruptions, production and pathing.
        if elapsed < 3 and not view.tick % view.hz:
            for unit, kind in zip(producers, wave):
                if unit in own:
                    yield Order(unit, "train", item=kind)
        if not cfg.active or view.tick < launch*view.hz:
            return
        for u in view.own:
            if u.kind not in wave:
                continue
            flank = -1 if cfg.kind == "two_front" and u.kind == wave[0] else 1
            if cfg.variant == "late":
                flank *= -1
            point = lane.point(-5.5, flank*6.5, far=True)
            # Traverse the approach road before acquiring nearby targets. This
            # exposes both fronts without reading the opposing economic state.
            if dist(u.pos, point) > 4.5:
                yield from _changed(u, "move", point=point)
            else:
                yield from _changed(u, "assault", point=point)
    return control


def _observer(workers, scouts):
    def control(view):
        yield from _income(view, workers)
        for u in view.own:
            if u.id in scouts and view.tick >= 20*view.hz and dist(u.pos, scouts[u.id]) > .5:
                yield from _changed(u, "move", point=scouts[u.id])
    return control


def _attack_base(w, owner, lane, cfg):
    def place(kind, x, y):
        return w.spawn(owner, kind, lane.point(x, y))

    if cfg.kind != "forward_tc":
        place("town_center", 0, 0)
    for x, y in ((-4, -1), (-4, 1), (-1, -4), (1, 4)):
        place("house", x, y)
    workers = [place("villager", x, y) for y in (-1.5, -.5, .5, 1.5)
               for x in (2.5, 3.5)]
    for y, resource in ((-1.5, "food"), (1.5, "wood")):
        workers.append(place("villager", 4.5, y))
        w.resource(resource, lane.point(4.5, y), 800)
    producers = []
    for name, pos in zip(_wave(cfg), ((-3.5, -3.5), (-3.5, 3.5), (3.5, -3.5))):
        producers.append(place(w.rules.types[name].producer, *pos))
    return _opponent(cfg, lane, w.rules, workers, producers)


def _lanes(cfg, seed, reverse):
    rng = Random(f"tactics/{seed}")
    direction = -1 if reverse else 1
    home = WIDTH-14 if reverse else 14
    return [Lane(home, WIDTH-home, HEIGHT*i+HEIGHT//2+rng.randint(-2, 2), direction)
            for i in range(max(len(cfg.attackers), len(cfg.defenders)))]


def setup(cfg, *, seed=0, reverse=False, rules=None, trace=True):
    """Fresh shared world and stateless View controllers. Replace any desired seats."""
    if type(reverse) is not bool:
        raise ValueError("reverse must be boolean")
    integer(seed)
    rules = rules or Rules.load()
    lanes = _lanes(cfg, seed, reverse)
    if (rules.types["town_center"].footprint != 4 or rules.types["house"].footprint != 2
            or rules.types["wall"].footprint != 1 or rules.types["tower"].footprint not in (1, 2)):
        raise ValueError("tactical layout requires standard building footprints")
    slots = [Slot(owner, 1, age=3, stock=_budget(cfg, lane, rules))
             for owner, lane in zip(cfg.attackers, lanes)]
    slots += [Slot(owner, 2, age=3, stock=(300, 300, 150, 200)) for owner in cfg.defenders]
    w = World(Grid.plain(WIDTH, HEIGHT*len(lanes)), slots, seed=seed, rules=rules,
              hz=cfg.hz, limit_s=cfg.limit_s, trace=trace)
    bots = {owner: _attack_base(w, owner, lane, cfg) for owner, lane in zip(cfg.attackers, lanes)}
    crews = {owner: ([], {}) for owner in cfg.defenders}
    for i, lane in enumerate(lanes):
        owner = cfg.defenders[(i+seed) % len(cfg.defenders)]
        workers, scouts = crews[owner]
        w.spawn(owner, "town_center", lane.point(0, 0, far=True))
        w.spawn(owner, "house", lane.point(4, 0, far=True))
        for y, resource in ((-6.5, "food"), (6.5, "wood")):
            point = lane.point(-5.5, y, far=True)
            w.resource(resource, point, 800)
            for offset in (0, 1):
                workers.append(w.spawn(owner, "villager", lane.point(-5.5+offset, y, far=True)))
        scout = w.spawn(owner, "scout", lane.point(-3.5, .5, far=True))
        scouts[scout] = lane.point(10.5, .5)
    bots.update({owner: _observer(*crews[owner]) for owner in crews})
    return w, bots


def _road(w, lane):
    """Can an unopposed walker still reach an open interior tile without a breach?"""
    return bool(w.grid.route(lane.point(11.5, .5), lane.point(3.5, .5), "land", 0))


def play(cfg, *, seed=0, reverse=False, rules=None, policy_factory=None):
    """Keep privileged metrics at the referee, outside the defender's policy."""
    w, bots = setup(cfg, seed=seed, reverse=reverse, rules=rules)
    if policy_factory is not None:
        bots.update({k: policy_factory(k) for k in cfg.defenders})
    initial = w.checksum()
    lanes = _lanes(cfg, seed, reverse)
    wave = _wave(cfg)
    seen = {str(owner): {} for owner in cfg.defenders}
    fronts = {owner: 0 for owner in cfg.attackers}
    open_start = {k: _road(w, lane) for k, lane in zip(cfg.attackers, lanes)}

    def sample(world):
        for owner in cfg.defenders:
            for obj in world.observe(owner).visible:
                if obj.owner in cfg.attackers:
                    seen[str(owner)].setdefault(obj.kind, world.time)
        if wave:
            for owner, lane in zip(cfg.attackers, lanes):
                army = [u for u in world.units.values() if u.owner == owner and u.kind in wave]
                active = sum(any(dist(u.pos, lane.point(-5.5, y, far=True)) <= 4.5 for u in army)
                             for y in (-6.5, 6.5))
                fronts[owner] = max(fronts[owner], active)

    result = run(w, bots, sample=sample)
    owners = {e["actor"]: e["owner"] for e in w.events if e["event"] == "spawn"}
    evidence = {}
    for owner, lane in zip(cfg.attackers, lanes):
        player = w.players[owner]
        own = [e for e in w.events if owners.get(e["actor"]) == owner]
        hits = [e for e in own if e["event"] == "damage" and owners[e["target"]] in cfg.defenders]
        buildings = Counter(e["kind_name"] for e in own if e["event"] == "constructed")
        recruited = Counter(e["kind_name"] for e in own if e["event"] == "trained")
        closed = open_start[owner] and not _road(w, lane) if cfg.kind == "turtle" else None
        evidence[str(owner)] = dict(
            initial=player.slot.stock, spent=tuple(player.totals.get("spent", (0, 0, 0, 0))),
            built=dict(buildings), trained=dict(recruited), sealed=closed, peak_fronts=fronts[owner],
            boarded=sum(e["event"] == "boarded" for e in own),
            first_hit_s=hits[0]["tick"]/w.hz if hits else None,
            damage=sum(e["damage"] for e in hits),
            rejected=dict(Counter(e["reason"] for e in own if e["event"] == "rejected")))
    return dict(config=asdict(cfg), seed=seed, reverse=reverse, initial=initial,
                trace_sha256=digest(w.events), final=w.checksum(), first_seen_s=seen,
                attackers=evidence, result=result)


def paired(cfg, **kwargs):
    """Same opening, positions and resources. Create fresh controllers for each arm."""
    active = play(replace(cfg, active=True), **kwargs)
    control = play(replace(cfg, active=False), **kwargs)
    if active["initial"] != control["initial"]:
        raise AssertionError("threat and control have different starting states")
    return dict(active=active, control=control)


def demonstrated(pair):
    """Check intervention delivery against the passive observer, never counterplay quality."""
    cfg = pair["active"]["config"]
    kind = cfg["kind"]
    for key, active in pair["active"]["attackers"].items():
        control = pair["control"]["attackers"][key]
        if (active["rejected"] or control["rejected"] or active["initial"] != active["spent"]
                or control["damage"] or control["peak_fronts"]):
            return False
        if kind == "turtle":
            expected = 52 if cfg["variant"] == "early" else 60
            if (not active["sealed"] or control["sealed"] or active["built"] != {"wall": expected}
                    or control["built"]):
                return False
        elif active["spent"] != control["spent"] or not active["damage"]:
            return False
        elif kind in ("tower", "forward_tc"):
            sites = {"tower": 2} if kind == "tower" else {"town_center": 1}
            if any(row["built"] != sites or row["boarded"] != 8 for row in (active, control)):
                return False
        elif (active["trained"] != control["trained"] or sum(active["trained"].values()) != 9
              or active["peak_fronts"] != (2 if kind == "two_front" else 1)):
            return False
    return True


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kind", choices=KINDS, nargs="+", default=KINDS)
    cli.add_argument("--variant", choices=VARIANTS, nargs="+", default=VARIANTS)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--mirror", action="store_true")
    cli.add_argument("--rules", type=Path)
    cli.add_argument("--output", type=Path, help="new JSON file for the intervention and control rows")
    args = cli.parse_args(argv)
    try:
        if args.output and args.output.exists():
            raise FileExistsError(args.output)
        rules = Rules.load(args.rules)
        rows = []
        for kind in args.kind:
            for variant in args.variant:
                for reverse in ((False, True) if args.mirror else (False,)):
                    pair = paired(Tactic(kind, variant), rules=rules, seed=args.seed, reverse=reverse)
                    rows.append(dict(demonstrated=demonstrated(pair), **pair))
        passed = sum(r["demonstrated"] for r in rows)
        report = dict(schema="sim.tactics.v1", rules=rules.fingerprint, passed=passed,
                      pairs=len(rows), games=2*len(rows))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8", newline="\n") as f:
                json.dump(dict(report, rows=rows), f, ensure_ascii=False, allow_nan=False)
                f.write("\n")
        report["failures"] = [[r["active"]["config"]["kind"], r["active"]["config"]["variant"],
                               r["active"]["reverse"]] for r in rows if not r["demonstrated"]]
        print(json.dumps(report, indent=2))
        if passed < len(rows):
            raise SystemExit(1)
    except (TypeError, KeyError, ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
