"""Only public geometry, own orders, and currently visible contacts reach these policies."""
from dataclasses import dataclass
from math import dist

from sim import Order


@dataclass(frozen=True)
class Coast:
    east: bool

    def x(self, x):
        return x if self.east else 52-x

    def point(self, x, y):
        return self.x(x), y


def enemies(view):
    return [c for c in view.visible if c.owner not in view.allies]


def nearest(unit, contacts):
    return min(contacts, key=lambda c: (dist(c.pos, unit.pos), c.id), default=None)


def sail(unit, dest):
    if dist(unit.pos, dest) < .25:
        return Order(unit.id, "idle")
    return Order(unit.id, "move", point=dest)


def bombard(view, coast, route_y):
    """Commit to the assigned line before firing. Escorts engage local interception craft."""
    gun = next((u for u in view.own if u.kind == "cannon_galleon"), None)
    threats = [c for c in enemies(view) if c.kind == "fire_ship"]
    for u in view.own:
        if u is gun:
            targets = [c for c in enemies(view) if c.kind in ("barracks", "stable", "castle")]
            if coast.x(u.pos[0]) < 19 or not targets:
                yield sail(u, coast.point(44, route_y))
            else:
                target = min(targets, key=lambda c: (("barracks", "stable", "castle").index(c.kind),
                                                    dist(c.pos, u.pos), c.id))
                yield Order(u.id, "attack", target.id)
        elif u.kind == "fire_ship":
            target = nearest(u, threats)
            if target:
                yield Order(u.id, "attack", target.id)
            elif gun:
                yield sail(u, coast.point(coast.x(gun.pos[0])+2, route_y-2))
            else:
                yield Order(u.id, "idle")


@dataclass
class FactoryDefense:
    coast: Coast
    arm: str
    barracks_hp: float
    warned: int | None = None
    sighted: int | None = None
    last: tuple | None = None

    def __call__(self, view):
        ships = [c for c in enemies(view) if c.kind in ("cannon_galleon", "fire_ship")]
        gun = next((c for c in ships if c.kind == "cannon_galleon"), None)
        main = next((u for u in view.own if u.kind == "barracks" and self.coast.x(u.pos[0]) < 30), None)
        backup = next((u for u in view.own if u.kind == "barracks" and self.coast.x(u.pos[0]) > 30), None)
        if gun:
            self.last = gun.pos
            if self.sighted is None:
                self.sighted = view.tick
        if self.warned is None and (gun or not main or main.hp < self.barracks_hp):
            self.warned = view.tick
        transfer = self.arm in ("transfer", "both") and self.warned is not None
        flank = self.arm in ("flank", "both") and self.warned is not None
        if transfer and not backup:
            worker = next((u for u in view.own if u.kind == "villager"), None)
            if worker and worker.order.verb != "finish":
                yield Order(worker.id, "build", point=self.coast.point(35.5, 6.5), item="barracks")
        # A single production stream. Never abandon a paid job or open two streams.
        active = backup if (not main or transfer) and backup and backup.finished else main
        if active and not any(u.queue for u in (main, backup) if u):
            yield Order(active.id, "train", item="militia")
        for index, u in enumerate(v for v in view.own if v.kind == "fire_ship"):
            if flank:
                if gun:
                    yield Order(u.id, "attack", gun.id)
                else:
                    yield sail(u, self.last or self.coast.point(19, 34.5))
            else:
                local = [c for c in ships if dist(c.pos, self.coast.point(23.5, 24)) < 8.5]
                target = nearest(u, local)
                if target:
                    yield Order(u.id, "attack", target.id)
                else:
                    yield sail(u, self.coast.point(26 + index*1.5, 26.5))


@dataclass
class Convoy:
    coast: Coast
    start: int
    hulls: tuple[int, int]
    followup: int | None
    types: dict
    rally_seconds: int = 0
    rally_tick: int | None = None
    bait_tick: int | None = None

    def __call__(self, view):
        contacts = enemies(view)
        for u in view.own:
            if u.inside:
                continue
            if u.kind == "transport" and u.capacity_used:
                second = u.id == self.hulls[1]
                if second and (self.followup is None or view.tick-self.start < self.followup * view.hz):
                    continue
                x = 27.5 if second else 22.5
                if second and self.rally_seconds:
                    rally = self.coast.point(x, 30.5)
                    if self.rally_tick is None:
                        if dist(u.pos, rally) > .3:
                            yield Order(u.id, "move", point=rally)
                            continue
                        self.rally_tick = view.tick
                    if view.tick-self.rally_tick < self.rally_seconds * view.hz:
                        yield Order(u.id, "idle")
                        continue
                if dist(u.pos, self.coast.point(x, 22.5)) <= .2:
                    yield Order(u.id, "unload", point=self.coast.point(x, 21.5))
                else:
                    yield Order(u.id, "move", point=self.coast.point(x, 22.5))
            elif u.kind == "scout":
                if self.bait_tick is None:
                    self.bait_tick = view.tick
                advancing = view.tick - self.bait_tick < 4 * view.hz
                yield sail(u, self.coast.point(22.5, 17.5 if advancing else 21.5))
            elif u.kind == "knight":
                target = nearest(u, [c for c in contacts if c.kind == "pikeman" and dist(c.pos, u.pos) <= 2])
                target = target or nearest(u, [c for c in contacts if c.kind == "barracks"])
                if target:
                    yield Order(u.id, "attack", target.id)
                else:
                    yield sail(u, self.coast.point(23.5, 9.5))
            elif u.kind in ("cannon_galleon", "galley"):
                # Fixed offshore batteries. No pursuit across the landing area.
                weapon = self.types[u.kind]
                valid = []
                for c in contacts:
                    if c.kind not in ("pikeman", "fire_ship"):
                        continue
                    gap = max(0., dist(u.pos, c.pos)-weapon.radius-self.types[c.kind].radius)
                    if weapon.minimum <= gap <= weapon.reach:
                        valid.append(c)
                target = nearest(u, valid)
                yield Order(u.id, "attack", target.id) if target else Order(u.id, "idle")


@dataclass
class LandingDefense:
    coast: Coast
    arm: str
    alarm: int | None = None

    def __call__(self, view):
        contacts = enemies(view)
        if self.alarm is None and any(c.kind in ("transport", "scout", "knight") for c in contacts):
            self.alarm = view.tick
        for u in view.own:
            if u.kind == "fire_ship" and self.arm == "block" and self.alarm is not None:
                # Screen the public sea lane, without seeing cargo or the sailing plan.
                vessels = [c for c in contacts if c.kind == "transport" and 23.5 < c.pos[1] < 33.5]
                target = nearest(u, vessels)
                if target:
                    yield Order(u.id, "attack", target.id)
                else:
                    yield sail(u, self.coast.point(26.5+(u.id % 2)*2, 30.5))
            elif u.kind == "pikeman" and self.alarm is not None and self.arm != "ignore":
                pursue = self.arm == "chase"
                intruders = [c for c in contacts if c.kind in ("scout", "knight")
                             and (pursue or c.pos[1] <= 14)]
                target = nearest(u, intruders)
                if target:
                    yield Order(u.id, "attack", target.id)
                elif pursue:
                    yield sail(u, self.coast.point(22.5, 20.5))
                else:
                    yield sail(u, self.coast.point(21 + (u.id % 6), 12.5))
