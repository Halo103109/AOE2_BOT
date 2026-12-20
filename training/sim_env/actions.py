"""Seat-local action checks. Never query the referee to probe fog or enemy orders."""
from __future__ import annotations

from math import dist, floor

from sim import Grid, Order
from sim.combat import can_target
from sim.map import CARDINAL

_TARGET = frozenset(("attack", "board", "finish", "gather", "renew"))
_POINT = frozenset(("move", "assault", "build"))
_ITEM = frozenset(("train", "research", "build"))
_VERBS = _TARGET | _POINT | _ITEM | {"idle", "guard", "cancel", "unload"}


def require(test, reason):
    if not test:
        raise ValueError(reason)


class IntentSpace:
    """Validate intent and public prerequisites. Execution still belongs to the kernel."""

    def __init__(self, view, terrain, rules):
        self.view = view
        self.grid = Grid(terrain)
        self.types = rules.types
        self.techs = rules.techs
        self.outdated = set()
        for name in view.techs:
            tech = self.techs[name]
            self.types = rules.apply(self.types, tech)
            if tech.convert:
                self.outdated.add(tech.convert[0])
        self.own = {u.id: u for u in view.own}
        self.enemies = {v.id: v for v in view.visible if v.owner not in view.allies}
        self.nodes = {n[0]: n for n in view.resources}
        self.fields = {u.resource_id for u in view.own if u.resource_id}
        self.done = {u.kind for u in view.own if u.finished} | set(view.techs)

    def attacks(self, actor):
        """All target handles, including targets needing an approach first."""
        unit = self.own.get(actor)
        if type(actor) is not int or not unit or unit.inside or not unit.finished:
            return ()
        spec = self.types[unit.kind]
        return tuple(
            Order(actor, "attack", key)
            for key, enemy in self.enemies.items()
            if spec.attack and can_target(spec, self.types[enemy.kind])
        )

    def _occupied(self):
        cells = set()
        for u in (*self.view.own, *self.view.visible):
            if getattr(u, "inside", 0):
                continue
            size = self.types[u.kind].footprint
            if size:
                cells.update(self.grid.footprint(u.pos, size))
            else:
                cells.add((floor(u.pos[0]), floor(u.pos[1])))
        for _, _, (x, y), amount, _, seen in self.view.resources:
            if amount and seen == self.view.tick:
                cells.add((floor(x), floor(y)))
        return cells

    def check(self, orders):
        """Freeze iterables. Reject duplicate actors and nonpublic references before stepping."""
        result = []
        seen = set()
        occupied = None
        taken = {
            u.order.target: u.id
            for u in self.view.own
            if u.order.verb == "gather" and u.order.target in self.fields
        }
        queued = [name for u in self.view.own for name in u.queue]
        pop = self.view.pop + sum(self.types[name].pop for name in queued if name in self.types)
        budget = list(self.view.stock)
        for order in orders:
            require(type(order) is Order, "expected sim.Order")
            actor, verb, key, point, name = (
                order.actor,
                order.verb,
                order.target,
                order.point,
                order.item,
            )
            require(
                type(actor) is int and actor in self.own and actor not in seen,
                "invalid or repeated actor",
            )
            seen.add(actor)
            unit = self.own[actor]
            spec = self.types[unit.kind]
            require(unit.finished and not unit.inside, "actor unavailable")
            require(type(verb) is str and verb in _VERBS, "unknown verb")
            require(type(key) is int and bool(key) == (verb in _TARGET), "invalid target field")
            require(type(name) is str and bool(name) == (verb in _ITEM), "invalid item field")
            if point is not None:
                require(
                    (verb in _POINT or verb == "unload") and self.grid.contains(point), "invalid point"
                )
                point = tuple(point)
            else:
                require(verb not in _POINT, "missing point")
            action = Order(actor, verb, key, point, name)
            purchase = None
            if verb == "attack":
                require(action in self.attacks(actor), "attack needs a compatible visible enemy handle")
            elif verb in ("move", "assault"):
                require(spec.speed, "immobile actor")
            elif verb == "gather":
                node = self.nodes.get(key)
                require(
                    node and node[3] and node[4] == spec.medium and node[1] in spec.gathers,
                    "unknown or unavailable resource",
                )
                if key in self.fields:
                    require(taken.get(key, actor) == actor, "occupied field")
                    taken[key] = actor
            elif verb in ("renew", "finish", "board"):
                other = self.own.get(key)
                require(other and actor != key, "expected another friendly actor")
                host = self.types[other.kind]
                if verb == "board":
                    require(
                        other.finished
                        and not spec.footprint
                        and other.capacity_used < (host.transport or host.garrison)
                        and (spec.medium == "land" if host.transport else spec.medium == host.medium),
                        "incompatible carrier",
                    )
                elif verb == "finish":
                    require(
                        not other.finished and spec.gathers and spec.medium == "land",
                        "cannot finish this structure",
                    )
                else:
                    node = self.nodes.get(other.resource_id)
                    require(
                        other.finished
                        and node
                        and not node[3]
                        and node[1] in spec.gathers
                        and node[4] == spec.medium
                        and taken.get(node[0], actor) == actor,
                        "cannot renew this field",
                    )
                    taken[node[0]] = actor
                    purchase = host
            elif verb == "unload":
                require(
                    (spec.garrison or spec.transport)
                    and unit.capacity_used
                    and (point is None or dist(point, unit.pos) <= 2),
                    "invalid unload",
                )
            elif verb == "build":
                purchase = self.types.get(name)
                require(
                    purchase
                    and purchase.footprint
                    and spec.medium == "land"
                    and spec.gathers
                    and dist(point, unit.pos) <= spec.sight,
                    "invalid construction intent",
                )
                cells = self.grid.footprint(point, purchase.footprint)
                require(all(self.grid.open(x, y, purchase.medium) for x, y in cells), "invalid terrain")
                if occupied is None:
                    occupied = self._occupied()
                require(occupied.isdisjoint(cells), "site occupied in current view")
                occupied.update(cells)
                if purchase.medium == "water":
                    require(
                        any(
                            self.grid.open(x + dx, y + dy, "land")
                            for x, y in cells
                            for dx, dy in CARDINAL
                        ),
                        "no shore",
                    )
            elif verb in ("train", "research"):
                purchase = (self.types if verb == "train" else self.techs).get(name)
                require(
                    purchase and purchase.producer == unit.kind and len(unit.queue) < 5,
                    "invalid production intent",
                )
                if verb == "train":
                    require(not purchase.footprint and name not in self.outdated, "unavailable unit")
                    pop += purchase.pop
                    require(not purchase.pop or pop <= self.view.limit, "insufficient population")
                else:
                    require(
                        name not in queued
                        and name not in self.done
                        and (not purchase.new_age or purchase.age == self.view.age),
                        "unavailable tech",
                    )
                    queued.append(name)
            elif verb == "cancel":
                require(unit.queue, "empty queue")
                removed = unit.queue[0]
                queued.remove(removed)
                item = self.types.get(removed) or self.techs[removed]
                pop -= item.pop if removed in self.types else 0
                budget = [v + n for v, n in zip(budget, item.cost)]
            if purchase:
                require(
                    purchase.age <= self.view.age and set(purchase.requires) <= self.done, "locked item"
                )
                budget = [v - n for v, n in zip(budget, purchase.cost)]
                require(min(budget) >= 0, "insufficient delivered resources")
            result.append(action)
        return tuple(result)
