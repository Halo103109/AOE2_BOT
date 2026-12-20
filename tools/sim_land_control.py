"""View-only policies for the land combat experiments. No World or judge inputs."""
from dataclasses import dataclass, field
from math import dist, hypot

from sim import Order


@dataclass(frozen=True)
class Lane:
    """Only public map geometry and our prearranged waypoint coordinates."""
    heading: str
    gap: int = 0

    def x(self, x):
        return x if self.heading == "east" else 40 - x

    def point(self, x, y):
        return self.x(x), y


def enemy_contacts(view):
    return [c for c in view.visible if c.owner not in view.allies]


def toward(unit, point, verb="move"):
    if dist(unit.pos, point) <= .25:
        return Order(unit.id, "guard")
    return Order(unit.id, verb, point=point)


def escape(unit, lane, screen):
    """Score short paths by clearance halfway and at the end, not only at the end."""
    x, y = lane.x(unit.pos[0]), unit.pos[1]
    choices = []
    for a, b in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        step = 4 / hypot(a, b)
        dest = x + a*step, y + b*step
        if not (1 <= dest[0] <= 39 and 1 <= dest[1] <= 24):
            continue
        if (min(x, dest[0]) < 21 and max(x, dest[0]) > 17 and
                max(abs(y-12.5), abs(dest[1]-12.5)) >= lane.gap/2):
            continue
        halfway = lane.point((x+dest[0])/2, (y+dest[1])/2)
        point = lane.point(*dest)
        score = min(min(dist(p.pos, halfway)-1.5, dist(p.pos, point)-3) for p in screen)
        choices.append((score, -a, point))
    point = max(choices)[2] if choices else lane.point(8., 12.5)
    return Order(unit.id, "move", point=point)


def micro(view, lane, arm, recall_tick):
    """Nested ablations. Every decision uses the same delayed observation."""
    foes = enemy_contacts(view)
    screen = [c for c in foes if c.kind in ("pikeman", "spearman")]
    farmers = [c for c in foes if c.kind == "villager"]
    # A common focus target selected from the last observation, never hidden HP.
    focus = min(screen or farmers, key=lambda c: (c.hp, lane.x(c.pos[0]), c.id), default=None)
    for u in view.own:
        x, y = lane.x(u.pos[0]), u.pos[1]
        side = 1 if y >= 12.5 else -1
        risk = min((dist(c.pos, u.pos) for c in screen), default=100.)
        if arm != "assault" and u.kind == "knight" and risk < 3.5:
            yield escape(u, lane, screen)
            continue
        if arm == "withdraw" and view.tick >= recall_tick:
            yield toward(u, lane.point(4.5, y))
            continue
        if arm in ("focus", "withdraw") and u.kind == "crossbowman" and focus:
            yield Order(u.id, "attack", focus.id)
            continue
        if arm != "assault" and u.kind == "knight":
            forward = [c for c in screen if lane.x(c.pos[0]) >= x - 1.2]
            if forward:
                if lane.gap < 7:
                    # Leave room to keep moving after crossing the bow line.
                    # Continue along the side of the passage when already flanking.
                    offset = min(lane.gap/2-.7, max(1., abs(y-12.5)))
                    yield toward(u, lane.point(4.5, 12.5 + side * offset))
                else:
                    # Make space first. Do not cut diagonally back through the screen.
                    flank = 12.5 + side * (lane.gap / 2 - .8)
                    advance = abs(y-flank) < .5
                    yield toward(u, lane.point(max(x, 28.) if advance else max(5., x-1), flank))
                continue
            if farmers:
                target = min(farmers, key=lambda c: (dist(u.pos, c.pos), c.id))
                yield Order(u.id, "attack", target.id)
                continue
        yield toward(u, lane.point(27., 12.5), "assault")


def category(contact):
    if not contact.finished:
        return "site"
    return contact.kind


@dataclass
class Siege:
    """Sticky target preferences and an optional movement-based stuck detector."""
    lane: Lane
    arm: str
    types: dict
    stuck_seconds: int
    locked: int = 0
    avoid: set = field(default_factory=set)
    checkpoint: tuple | None = None
    since: int = 0

    def _stalled(self, view, ram, contact):
        attack = ram.order.verb == "attack" and ram.order.target == contact.id
        a, b = self.types[ram.kind], self.types[contact.kind]
        dx, dy = (max(0., abs(p-q)-b.footprint/2) for p, q in zip(ram.pos, contact.pos))
        gap = hypot(dx, dy) - a.radius - (0 if b.footprint else b.radius)
        if (not attack or gap <= a.reach + .02 or self.checkpoint is None or
                dist(ram.pos, self.checkpoint) > .1):
            self.checkpoint = ram.pos
            self.since = view.tick
        return view.tick - self.since >= self.stuck_seconds * view.hz

    def _target(self, view, ram, foes):
        contact = next((c for c in foes if c.id == self.locked), None)
        if contact and self.arm in ("reroute", "coordinated") and self._stalled(view, ram, contact):
            self.avoid.add(contact.id)
            contact = None
        if contact:
            return contact
        self.checkpoint = None
        first = self.arm if self.arm in ("site", "market", "villager") else "barracks"
        priority = (first, "barracks", "site", "market", "villager")
        eligible = (c for c in foes if c.id not in self.avoid and category(c) in priority)
        target = min(eligible, default=None, key=lambda c: (
            priority.index(category(c)), dist(ram.pos, c.pos), c.id))
        self.locked = target.id if target else 0
        return target

    def __call__(self, view):
        foes = enemy_contacts(view)
        ram = next((u for u in view.own if u.kind == "ram"), None)
        for u in view.own:
            if u is ram:
                target = self._target(view, u, foes)
                yield Order(u.id, "attack", target.id) if target else Order(u.id, "guard")
            elif self.arm == "alone":
                yield Order(u.id, "idle")
            elif ram:
                threats = [c for c in foes if c.kind in ("knight", "pikeman", "spearman")
                           and dist(c.pos, ram.pos) < 5]
                if threats:
                    target = min(threats, key=lambda c: (dist(c.pos, ram.pos), c.id))
                    yield Order(u.id, "attack", target.id)
                elif self.arm in ("raid", "coordinated") and (workers := [
                        c for c in foes if c.kind == "villager" and dist(c.pos, ram.pos) <= 5]):
                    target = min(workers, key=lambda c: (dist(u.pos, c.pos), c.id))
                    yield Order(u.id, "attack", target.id)
                elif dist(u.pos, ram.pos) > 3:
                    yield toward(u, self.lane.point(self.lane.x(ram.pos[0])-2, ram.pos[1]))
                else:
                    yield Order(u.id, "idle")
            else:
                yield Order(u.id, "idle")
