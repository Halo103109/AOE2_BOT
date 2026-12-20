"""An experimental expedition controller. Only public rules and one owner's view enter here."""
from math import dist

from sim import Order


class Expedition:
    """Keep the original officer and selectively override its own orders."""

    def __init__(self, captain, arm, budget):
        if arm not in ("keep", "sweep", "reinforce", "transfer"):
            raise ValueError("unknown treatment")
        self.captain, self.arm = captain, arm
        self.chart = captain.chart
        self.span, self.lane = self.chart.channel, captain.lane
        self.support, self.count = budget["support"], budget["count"]
        if type(self.count) is not int or not 1 <= self.count <= self.specs["transport"].transport:
            raise ValueError("support must fit the ferry")
        if self.specs[self.support].producer != "range":
            raise ValueError("support must be produced at the range")
        self.builder = self.previous = None
        self.capital = self.cleared = None
        self.sent = False
        self.priority = None
        self.recruited = set()
        self.sectors = {}
        self.log = []
        self.marks = {}

    @property
    def specs(self):
        return self.captain.rules.types

    def note(self, name):
        if name not in self.marks:
            self.marks[name] = self.view.tick
            self.log.append((self.view.tick, name))

    def __call__(self, view):
        baseline = self.captain(view)
        if self.arm == "keep":
            return baseline
        self.view, self.enemies = view, self.captain.enemies
        self.plan = {o.actor: o for o in baseline}
        self.ours = {u.id: u for u in view.own}
        town = next((t for t in self.enemies if t.kind == "town_center"), None)
        if town:
            self.capital = town
        if (
            self.capital
            and self.cleared is None
            and not any(v.id == self.capital.id for v in (*view.visible, *view.memory))
            and any(
                not u.inside and dist(u.pos, self.capital.pos) <= self.specs[u.kind].sight
                for u in self.ours.values()
            )
        ):
            self.cleared = self.capital.pos
            self.note("saw_empty_tile")
        if self.arm in ("reinforce", "transfer"):
            self.procure()
            self.cross()
        if self.cleared is not None:
            self.search()
        return tuple(self.plan.values())

    def members(self, kind):
        return [u for u in self.ours.values() if u.kind == kind and not u.inside]

    def replace(self, u, verb, target=0, point=None, item=""):
        previous = self.plan.pop(u.id, None)
        order = Order(u.id, verb, target, point, item)
        if order != u.order:
            self.plan[u.id] = order
        return previous

    def move(self, u, point, r=0.5):
        if dist(u.pos, point) <= r:
            self.replace(u, "guard")
            return True
        self.replace(u, "move", point=point)
        return False

    def procure(self):
        # Do not replenish dead support units for free or after a hidden casualty.
        self.recruited.update(u.id for u in self.ours.values() if u.kind == self.support)
        paid = len(self.recruited) + sum(u.queue.count(self.support) for u in self.members("range"))
        if paid >= self.count:
            self.note("support_paid")
            return
        if self.arm == "transfer":
            for dock in self.members("dock"):
                if (
                    (order := self.plan.get(dock.id))
                    and order.verb == "train"
                    and order.item in ("galley", "cannon_galleon")
                ):
                    self.note("deferred_ship")
                    self.plan.pop(dock.id)

        remaining = list(self.view.stock)
        for order in self.plan.values():
            if order.verb in ("train", "build"):
                remaining = [q - c for q, c in zip(remaining, self.specs[order.item].cost)]

        def affordable(item):
            return all(a >= b for a, b in zip(remaining, self.specs[item].cost))

        for kind, side in (("barracks", 2.5), ("range", -2.5)):
            buildings = self.members(kind)
            if buildings:
                if not buildings[0].finished:
                    return
                continue
            if not affordable(kind):
                return
            site = self.chart.point(-7.5, side)
            builder = self.ours.get(self.builder)
            if builder is None:
                workers = self.members("villager")
                if not workers:
                    return
                builder = min(workers, key=lambda v: (bool(v.cargo), dist(site, v.pos)))
                self.builder, self.previous = builder.id, builder.order
            if dist(builder.pos, site) > self.specs[builder.kind].sight:
                self.move(builder, self.chart.point(-10.5, side), 0.2)
            else:
                self.replace(builder, "build", point=site, item=kind)
            return

        worker = self.ours.get(self.builder)
        if worker is not None and self.previous.verb == "gather":
            self.replace(worker, "gather", self.previous.target)
        self.builder = None
        producer = self.members("range")[0]
        queued = sum(self.specs[n].pop for u in self.ours.values() for n in u.queue)
        if (
            not producer.queue
            and self.view.pop + queued + self.specs[self.support].pop <= self.view.limit
            and affordable(self.support)
        ):
            self.replace(producer, "train", item=self.support)

    def cross(self):
        if "main_landed" not in self.captain.marks:
            return
        shore = [u for u in self.members(self.support) if self.chart.local(u.pos)[0] >= self.span]
        if shore:
            self.sent = True
            self.note("support_landed")
        ferry = self.members("transport")
        if not self.sent and ferry:
            boat = ferry[0]
            at = self.chart.point
            if boat.capacity_used < self.count:
                if not self.move(boat, at(0.5, self.lane), 0.05):
                    return
                for u in self.members(self.support):
                    if self.chart.local(u.pos)[0] >= 0:
                        continue
                    if self.chart.local(u.pos)[0] < -1 or dist(u.pos, at(-0.5, self.lane)) > 1.18:
                        self.move(u, at(-0.5, self.lane), 0.2)
                    else:
                        self.replace(u, "board", boat.id)
                return
            self.note("second_crossing")
            if self.move(boat, at(self.span - 0.5, self.lane), 0.62):
                self.replace(boat, "unload", point=at(self.span + 0.5, self.lane))
        if not shore:
            return
        foes = [e for e in self.enemies if e.kind == "pikeman"]
        targets = foes or [e for e in self.enemies if e.kind == "villager"]
        focus = min(
            targets,
            key=lambda v: (v.id != self.priority, v.hp, sum(dist(t.pos, v.pos) for t in shore)),
            default=None,
        )
        self.priority = focus.id if focus else None
        for i, u in enumerate(shore):
            threat = min(foes, key=lambda v: dist(v.pos, u.pos), default=None)
            if threat:
                pike = self.specs[threat.kind]
                safe = pike.reach + pike.radius + self.specs[u.kind].radius + pike.speed * 0.7
                if dist(threat.pos, u.pos) < safe:
                    self.move(u, self.chart.point(self.span + 3.5, self.lane - i))
                    continue
            if focus:
                self.replace(u, "attack", focus.id)
            else:
                self.move(u, self.chart.point(self.span + 12.5, self.lane - 2 + i))

    def search(self):
        """Prioritize observed workers. Otherwise complete local sweeps before switching sides."""
        live = [v for v in self.enemies if v.kind == "villager"]
        seen = [v for v in self.view.memory if v.kind == "villager"]
        force = [
            u
            for u in self.ours.values()
            if u.kind in ("scout", "knight", "ram", self.support)
            and not u.inside
            and self.chart.local(u.pos)[0] >= self.span
        ]
        for index, unit in enumerate(force):
            if live:
                self.replace(unit, "attack", min(live, key=lambda v: dist(unit.pos, v.pos)).id)
                self.note("worker_visible")
                continue
            if seen:
                target = min(seen, key=lambda v: dist(unit.pos, v.pos))
                self.move(unit, target.pos, 0.1)
                self.note("search_memory")
                continue
            # Follow the sight radius of the actual unit instead of a global timer.
            radius, route = self.search_route(unit)
            if not route:
                continue
            step, began = self.sectors.setdefault(unit.id, (index * 2 % len(route), self.view.tick))
            timeout = 4 + 3 * radius / self.specs[unit.kind].speed
            if dist(route[step], unit.pos) < 0.9 or (self.view.tick - began) / self.view.hz >= timeout:
                step = (step + 1) % len(route)
                self.sectors[unit.id] = step, self.view.tick
            self.replace(unit, "move", point=route[step])
            self.note("search_sector")

    def search_route(self, unit):
        """Both outermost tile centers are valid, including on reflected charts."""
        x, y = self.cleared
        radius = max(2.0, self.specs[unit.kind].sight * 1.25)
        route = [
            (x + i * radius * self.chart.axis, y + j * radius)
            for i, j in ((0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1))
        ]
        route = [
            (a, b)
            for a, b in route
            if 0.5 <= a <= self.chart.width - 0.5
            and 0.5 <= b <= self.chart.height - 0.5
            and self.chart.local((a, b))[0] > self.span
        ]
        return radius, route
