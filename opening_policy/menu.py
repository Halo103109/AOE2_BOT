"""Prefix-conditioned, seat-local choices for a single WHOLE-01 planning beat.

The host remains authoritative. This module sees no World, opponent start,
full map, raw feedback, rule proposal, or out-of-sight last-command target.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, dist, floor

from sim import Grid
from sim.rules import prerequisites, producers

ZERO = (0, 0, 0, 0)
MAX_PLANS = 3
MAX_ACTORS = 8  # bounded policy-side fan-out, independent of host limits


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Intent:
    domain: str
    actor: int
    verb: str
    item: str = ""
    target: int = 0
    point: tuple[float, float] | None = None
    cost: tuple[int, int, int, int] = ZERO
    pop: int = 0
    tiles: tuple[tuple[int, int], ...] = ()
    resource: str = ""

    # Additional participants only. Single commands retain their old keys.
    members: tuple[int, ...] = ()

    def __post_init__(self):
        check(type(self.members) is tuple, "mutable membership")
        if self.members:
            valid = (("scouting", "move"), ("tactics", "guard"), ("tactics", "assault"))
            follow = ("interrupt_pause", "resume", "continue_current", "yield_to_base", "renew")
            check(((self.domain, self.verb) in valid or
                   (self.domain == "lifecycle" and self.verb in follow))
                  and self.cost == ZERO and not self.pop and not self.tiles and not self.item
                  and not self.target and all(type(i) is int and i > 0 for i in self.actors)
                  and len(self.actors) == len(set(self.actors)) <= MAX_ACTORS, "invalid squad")

    @property
    def diversion(self):
        # A bare resume restores the original. An explicit destination is a
        # temporary same-domain assignment, compiled from the live menu only.
        return self.domain == "lifecycle" and self.verb == "resume" and (
            self.point is not None or self.target != 0)

    @property
    def ordering(self):
        return (self.domain, self.actor, self.verb, self.item, self.diversion,
                self.target, self.point or (), self.members)

    @property
    def actors(self):
        return (self.actor, *self.members)

    def singles(self):
        if not self.members:
            return (self,)
        return tuple(replace(self, actor=i, members=()) for i in self.actors)

    @property
    def key(self):
        key = self.domain, self.actor, self.verb, self.item, self.target, self.point
        return (*key, self.members) if self.members else key


def assignments(actions):
    """Retain the chosen intent index for each independently authorised member."""
    return tuple((i, a) for i, pick in enumerate(actions) for a in pick.singles())


STOP = Intent("decision", 0, "stop")


@dataclass(frozen=True)
class State:
    tick: int
    hz: int
    age: int
    civ: str
    population: int
    limit: int
    stock: tuple[int, int, int, int]
    free_pop: int
    technologies: tuple[str, ...]
    # Only currently visible or previously observed economic data.
    own: tuple
    resources: tuple
    readiness: tuple = ()
    contacts: tuple = ()
    tasks: tuple = ()
    history: tuple = ()
    exclusive: tuple[str, ...] = ()  # fixed execution contract, never a model action


@dataclass(frozen=True)
class Saving:
    target: Intent
    expires: int

    def spendable(self, stock):
        return tuple(max(0, v - n) for v, n in zip(stock, self.target.cost, strict=True))


@dataclass(frozen=True)
class Step:
    state: State
    prefix: tuple[Intent, ...]
    available: tuple[int, int, int, int]
    remaining_pop: int
    legal: tuple[Intent, ...]
    blocked: tuple[tuple[Intent, str], ...]
    saving: Saving | None = None


def _footprint(point, spec):
    # Older BOT submodule uses a square width. SIM 4628b3e supports rectangles.
    return Grid.footprint(point, getattr(spec, "dimensions", spec.footprint))


def _known_space(view, types, buildable):
    """Only tiles offered by a trusted seat-local terrain adapter can be used."""
    cells = set(buildable)
    check(all(type(p) is tuple and len(p) == 2 and
              all(type(n) is int and n >= 0 for n in p) for p in cells), "invalid known buildable tile")
    _subtract_obstacles(view, types, cells)
    return cells


def _subtract_obstacles(view, types, cells):
    """Remove occupants from caller-owned tile sets, using only this seat's view."""
    for u in (*view.own, *view.visible):
        if getattr(u, "inside", False):
            continue
        spec = types.get(u.kind)
        if spec and spec.footprint:
            cells.difference_update(_footprint(u.pos, spec))
        else:
            cells.discard((floor(u.pos[0]), floor(u.pos[1])))
    for _, _, (x, y), amount, *_ in view.resources:
        if amount > 0:
            cells.discard((floor(x), floor(y)))


def _sites(worker, spec, cells, sight, limit):
    width, height = getattr(spec, "dimensions", (spec.footprint, spec.footprint))
    sites = []
    # Inspect a bounded neighborhood even if the caller already knows most of the map.
    left, top = worker.pos[0] - width / 2, worker.pos[1] - height / 2
    for x in range(ceil(left - sight), floor(left + sight) + 1):
        for y in range(ceil(top - sight), floor(top + sight) + 1):
            point = x + width / 2, y + height / 2
            distance = dist(worker.pos, point)
            if (x, y) in cells and distance <= sight:
                footprint = _footprint(point, spec)
                if cells.issuperset(footprint):
                    sites.append((distance, point, footprint))
    return sorted(sites)[:limit]


def field_workers(view, supplies):
    """A paid supply site can retask its last builder automatically.

    Use only the seat's own building IDs and public resource handles. Do not
    infer a release from zero stock while the worker is delivering cargo.
    """
    sites = {u.id: u.resource_id for u in view.own if u.kind in supplies}
    nodes = {i for i in sites.values() if i}
    return frozenset(u.id for u in view.own
                     if (u.order.verb == "finish" and u.order.target in sites)
                     or (u.order.verb == "gather" and u.order.target in nodes))


def _catalog(view, rules, modes, held, buildable, site_limit):
    types, techs, _, supplies, aliases, disabled = rules.profile(view.civ, view.techs)
    disabled = set(disabled) | set(view.disabled) | set(aliases)
    complete = set(view.techs) | {u.kind for u in view.own if u.finished}
    queued = [q for u in view.own for q in u.queue]
    population = view.limit - view.pop - sum(types[q].pop for q in queued if q in types)
    active = {k for k, mode in modes.items() if mode == "policy"}
    farmers = field_workers(view, supplies)
    available = [u for u in view.own if u.id not in held and u.id not in farmers
                 and u.finished and not u.inside]
    choices = [STOP]

    def unlocked(item):
        return (item.name not in disabled and item.age <= view.age
                and prerequisites(item, complete, aliases))

    sites = _known_space(view, types, buildable) if buildable and "construction" in active else set()
    fields = {u.resource_id for u in view.own if u.resource_id}
    for u in sorted(available, key=lambda unit: unit.id):
        kind = types[u.kind]
        if kind.footprint:
            if u.queue:
                continue
            if "production" in active:
                trains = [item for item in types.values() if not item.footprint and
                          item.medium == "land" and u.kind in producers(item, aliases)]
                if trains:
                    # Reserving one queue does not reserve resources on other producers.
                    choices.append(Intent("production", u.id, "wait"))
                for item in trains:
                    if unlocked(item):
                        choices.append(Intent("production", u.id, "train", item.name,
                                              cost=item.cost, pop=item.pop))
            if "upgrade" in active:
                for tech in techs.values():
                    if (u.kind in producers(tech, aliases) and unlocked(tech)
                            and tech.name not in view.techs and tech.name not in queued
                            and (not tech.new_age or tech.age == view.age)):
                        choices.append(Intent("upgrade", u.id, "research", tech.name, cost=tech.cost))
            continue
        if not kind.gathers or kind.medium != "land":
            continue
        if "economy" in active:
            # A nearest known node per resource and worker bounds the branching factor.
            nearest = {}
            for uid, resource, point, amount, medium, _ in view.resources:
                if amount <= 0 or medium != "land" or resource not in kind.gathers or uid in fields:
                    continue
                rank = (dist(u.pos, point), uid)
                if resource not in nearest or rank < nearest[resource]:
                    nearest[resource] = rank
            for resource, (_, uid) in nearest.items():
                if u.order.verb == "gather" and u.order.target == uid:
                    continue
                choices.append(Intent("economy", u.id, "gather", target=uid, resource=resource))
        if "construction" in active:
            for foundation in view.own:
                spec = types[foundation.kind]
                if (not foundation.finished and spec.footprint and spec.medium == "land"
                        and foundation.kind not in supplies
                        and not (u.order.verb == "finish" and u.order.target == foundation.id)):
                    choices.append(Intent("construction", u.id, "finish", target=foundation.id))
            for spec in types.values():
                if (not sites or not spec.footprint or spec.name in supplies
                        or spec.medium != "land" or not unlocked(spec)):
                    continue
                for _, point, footprint in _sites(u, spec, sites, kind.sight, site_limit):
                    choices.append(Intent("construction", u.id, "build", spec.name,
                                          point=point, cost=spec.cost, tiles=footprint))
    ordered = tuple(sorted(choices, key=lambda a: a.key))
    check(len({a.key for a in ordered}) == len(ordered), "duplicate candidate identity")
    targets = {"gather": {row[0] for row in view.resources}, "finish": {u.id for u in view.own}}

    def work(u):
        if u.order.target in targets.get(u.order.verb, ()):
            return u.order.verb, u.order.target
        return "", 0

    state = State(view.tick, view.hz, view.age, view.civ, view.pop, view.limit,
                  tuple(view.stock), population, tuple(sorted(view.techs)),
                  tuple(sorted((u.id, u.kind, u.pos, u.finished, u.inside, tuple(u.queue),
                                u.cargo, u.cargo_kind, work(u)) for u in view.own)),
                  tuple(sorted(view.resources)),
                  tuple(sorted((u.id, u.hp, u.ready, u.capacity_used) for u in view.own)))
    return state, ordered


@dataclass(frozen=True)
class Opening:
    match: str
    generation: int
    tick: int
    seat: int
    state: State
    catalog: tuple[Intent, ...]
    saving: Saving | None = None
    save_ticks: int = 0

    @classmethod
    def from_frame(cls, frame, rules, *, buildable=(), site_limit=2):
        check(type(site_limit) is int and 1 <= site_limit <= 8, "invalid site limit")
        beat, view = frame.beat, frame.view
        check(beat.tick == view.tick, "frame time mismatch")
        state, catalog = _catalog(view, rules, frame.modes, frame.grants, buildable, site_limit)
        return cls(beat.match_id, beat.generation, beat.tick, view.owner, state, catalog)

    def step(self, prefix=()):
        """Rebuild every mask from canonical actions. STOP ends selection, never spends."""
        prefix = tuple(prefix)
        check(len(prefix) <= MAX_PLANS, "too many actions")
        stock, room = self.state.stock, self.state.free_pop
        actors, tiles, research = set(), set(), set()
        chosen = []
        saving = self.saving

        def spendable():
            return stock if saving is None else saving.spendable(stock)

        def blocked_by(a):
            if a == STOP:
                return ""
            if len(chosen) == MAX_PLANS:
                return "limit"
            if actors.intersection(a.actors):
                return "actor"
            if a.verb != "release" and len(actors) + len(a.actors) > MAX_ACTORS:
                return "actor-limit"
            if a.verb == "release":
                return "" if saving and (a.actor, a.item) == (saving.target.actor, saving.target.item) else "inactive"
            if a.verb == "reserve":
                if saving or self.save_ticks <= 0 or a.item in research:
                    return "inactive"
                return "" if any(n > v for n, v in zip(a.cost, stock, strict=True)) else "funded"
            if saving and a != saving.target:
                if a.actor == saving.target.actor or (a.verb == "research" and a.item == saving.target.item):
                    return "reserved"
            if a.verb == "research" and a.item in research:
                return "research"
            if tiles.intersection(a.tiles):
                return "site"
            if a.pop and a.pop > room:
                return "population"
            balance = stock if saving and a == saving.target else spendable()
            if any(need > held for need, held in zip(a.cost, balance, strict=True)):
                return "stock"
            return ""

        by_key = {a.key: a for a in self.catalog}
        for raw in prefix:
            check(type(raw) is Intent and raw != STOP, "invalid prefix")
            a = by_key.get(raw.key)
            check(a is not None and raw == a, "unknown or changed action")
            reason = blocked_by(a)
            check(not reason, f"illegal prefix: {reason}")
            chosen.append(a)
            if a.verb == "release":
                saving = None
                continue
            if a.members:
                check(all(by_key.get(x.key) == x for x in a.singles()), "missing squad member")
            actors.update(a.actors)
            if a.verb == "reserve":
                target = by_key[("upgrade", a.actor, "research", a.item, 0, None)]
                saving = Saving(target, self.tick + self.save_ticks)
                continue
            if saving and a == saving.target:
                saving = None
            tiles.update(a.tiles)
            if a.verb == "research":
                research.add(a.item)
            room -= a.pop
            stock = tuple(x - y for x, y in zip(stock, a.cost, strict=True))
        groups = [(a, blocked_by(a)) for a in self.catalog]
        return Step(self.state, tuple(chosen), spendable(), room,
                    tuple(a for a, reason in groups if not reason),
                    tuple((a, reason) for a, reason in groups if reason), saving)

    def requests(self, frame, rules, actions, *, ttl, buildable=(), site_limit=2):
        """Only trusted caller sees the host frame. Never re-score or replace the pick."""
        from tools.task_model import UnitOrderSpec
        check(type(ttl) is int and ttl > 0, "invalid TTL")
        fresh = Opening.from_frame(frame, rules, buildable=buildable, site_limit=site_limit)
        check(self == fresh, "stale opening")
        selected = fresh.step(actions).prefix
        requests = []
        for idx, a in enumerate(selected):
            goal = f"opening/{self.tick}/{idx}/{a.verb}"
            if a.verb == "wait":
                req = frame.wait(a.domain, a.actor, goal, ttl)
            else:
                spec = UnitOrderSpec(a.actor, a.verb, a.target, a.point, a.item)
                req = frame.claim(a.domain, goal, ttl, spec)
            requests.append(req)
        return tuple(requests)
