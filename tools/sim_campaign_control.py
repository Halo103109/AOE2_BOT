"""Two replaceable policies for an offline scenario. No World or referee access."""
from math import dist

from sim import Order


class Policy:
    def __init__(self, chart, rules, cfg):
        self.chart, self.rules = chart, rules
        self.cfg = cfg
        self.span, self.lane = chart.channel, cfg["boarding_lane"]
        self.log, self.jobs, self.marks = [], {}, {}

    @property
    def types(self):
        # Rules is immutable and safe to share across independent snapshots.
        return self.rules.types

    def mark(self, name, **detail):
        if name not in self.marks:
            self.marks[name] = self.now
            self.log.append(dict(tick=self.view.tick, decision=name, **detail))

    def __call__(self, view):
        self.view, self.now = view, view.tick / view.hz
        self.enemies = [x for x in view.visible if x.owner not in view.allies]
        self.hostile = [
            x
            for x in self.enemies
            if self.types[x.kind].medium == "water" and not self.types[x.kind].footprint
        ]
        self.orders = {}
        self.gather()
        self.control()
        return tuple(self.orders.values())

    def units(self, *kinds):
        return [u for u in self.view.own if u.kind in kinds and not u.inside]

    def send(self, u, verb, target=0, point=None, item=""):
        proposed = Order(u.id, verb, target, point, item)
        if u.order != proposed:
            if u.id in self.orders:
                raise ValueError("two commands from one officer")
            self.orders[u.id] = proposed

    def xy(self, u):
        return self.chart.local(u.pos)

    def go(self, u, forward, side, radius=0.55):
        goal = self.chart.point(forward, side)
        if dist(goal, u.pos) > radius:
            self.send(u, "move", point=goal)
            return False
        self.send(u, "guard")
        return True

    def engage(self, u, target):
        self.send(u, "attack", target.id)

    def gather(self):
        resources = [r for r in self.view.resources if r[3]]
        for u in self.units("villager", "fishing_ship"):
            if u.order.verb != "idle" or u.cargo:
                continue
            if u.id not in self.jobs:
                self.jobs[u.id] = (
                    "food" if u.kind == "fishing_ship" else "gold" if self.xy(u)[1] > 0 else "wood"
                )
            sites = [
                r for r in resources if r[1] == self.jobs[u.id] and r[4] == self.types[u.kind].medium
            ]
            if sites:
                self.send(u, "gather", min(sites, key=lambda r: dist(r[2], u.pos))[0])

    def build_ship(self, item):
        dock = next((u for u in self.units("dock") if not u.queue and u.finished), None)
        spec = self.types[item]
        if (
            dock
            and self.view.pop + spec.pop <= self.view.limit
            and all(price <= n for price, n in zip(spec.cost, self.view.stock))
        ):
            self.send(dock, "train", item=item)


class Warden(Policy):
    """Compare pursuing the first target with trading space to regroup."""

    def control(self):
        squad = self.units("galley", "fire_ship")
        if any(r.kind == "castle" for r in self.enemies):
            self.mark("coast_warning")
        screen = self.cfg["screen"]
        if len(squad) < self.cfg["reserve_fleet"] + 2:
            self.build_ship("galley")
        if screen and len(squad) >= self.cfg["reserve_fleet"]:
            self.mark("ready")
        for i, ship in enumerate(squad):
            options = self.hostile
            if screen:
                # Remember an observed castle even after breaking contact.
                limit = 0.52 * self.span if "coast_warning" in self.marks else 0.41 * self.span
                options = [v for v in options if self.xy(v)[0] >= limit]
                if "ready" not in self.marks:
                    options = [v for v in options if self.xy(v)[0] >= self.span - 6]
            if options:
                target = min(
                    options,
                    key=lambda v: (
                        v.kind != "transport",
                        v.kind != "cannon_galleon",
                        v.hp,
                        dist(ship.pos, v.pos),
                        v.id,
                    ),
                )
                self.engage(ship, target)
            elif screen:
                self.go(ship, self.span - (6 if "ready" in self.marks else 3.5), i - 2)
            else:
                self.go(ship, self.span / 2, 0.5 + (i % 3) - 1)
        intruders = [
            v for v in self.enemies if self.types[v.kind].medium == "land" and self.xy(v)[0] >= self.span
        ]
        if intruders:
            self.mark("land_alarm")
        for i, unit in enumerate(self.units("pikeman")):
            targets = intruders
            if self.cfg["inland"]:
                targets = [v for v in intruders if self.xy(v)[0] >= self.span + 7]
            if targets:
                self.engage(unit, min(targets, key=lambda v: (v.kind == "scout", dist(v.pos, unit.pos))))
            elif self.cfg["inland"]:
                self.go(unit, self.span + 14.5 + i // 3, self.lane - 1 + i % 3)
            elif "land_alarm" not in self.marks:
                self.send(unit, "guard")
            else:
                self.go(unit, self.span + 6.5 + i // 4, self.lane - 1 + i % 4)


class Admiral(Policy):
    """Commit the expedition based on friendly strength and observed resistance."""

    def control(self):
        fleet = self.units("galley", "fire_ship")
        guns, ferry = self.units("cannon_galleon"), self.units("transport")
        if self.view.tick == 0:
            self.lure = max(fleet, key=lambda u: self.xy(u)[0]).id
            self.landed = set()
            self.escape = {}
        if any(self.xy(v)[0] < 10 for v in self.hostile):
            self.mark("lure_engaged")
        if len(fleet) >= self.cfg["fleet"]:
            self.mark("advance", ships=len(fleet))
        if "advance" in self.marks and sum(self.xy(u)[0] >= self.span - 7 for u in fleet) >= 2:
            self.mark("on_station", ships=len(fleet))
        if self.units("transport") and "on_station" in self.marks:
            if self.now - self.marks["on_station"] >= self.cfg["blockade_s"] and len(fleet) >= 2:
                self.mark("crossing_permitted")
        if "advance" not in self.marks or len(fleet) < 2:
            self.build_ship("galley")
        elif not guns:
            self.build_ship("cannon_galleon")
        elif not ferry and "main_landed" not in self.marks:
            self.build_ship("transport")
        elif len(fleet) < self.cfg["reserve_fleet"]:
            self.build_ship("galley")
        elif len(guns) < 2:
            self.build_ship("cannon_galleon")

        land = [
            e
            for e in self.enemies
            if self.types[e.kind].medium == "land" and not self.types[e.kind].footprint
        ]
        for i, ship in enumerate(fleet):
            if "advance" not in self.marks:
                if ship.id == self.lure:
                    self.go(ship, 0.7, 1.5)
                elif self.hostile and any(dist(ship.pos, t.pos) <= 6 for t in self.hostile):
                    self.send(ship, "guard")
                else:
                    self.go(ship, 3.5, -1.5 - i)
            elif self.hostile:
                self.engage(
                    ship,
                    min(
                        self.hostile,
                        key=lambda t: (t.kind == "fishing_ship", t.hp, dist(t.pos, ship.pos), t.id),
                    ),
                )
            elif (
                land
                and "crossing_permitted" in self.marks
                and any(self.xy(v)[0] < self.span + 4 for v in land)
            ):
                close = [v for v in land if self.xy(v)[0] < self.span + 4]
                self.engage(ship, min(close, key=lambda t: (t.hp, dist(t.pos, ship.pos))))
            elif "crossing_permitted" in self.marks:
                self.go(
                    ship,
                    self.span - 0.65 - i // 4,
                    self.lane + (1 if i % 2 else -1) * (1.75 + (i % 4) // 2),
                )
            else:
                self.go(ship, self.span - 4.5 - i // 4, -1 + i % 4)
        for i, gun in enumerate(guns):
            structures = [u for u in self.enemies if u.kind in ("barracks", "dock")]
            screen = [
                v
                for v in land
                if self.xy(v)[0] <= self.span + self.types[gun.kind].reach - 1 and v.kind == "pikeman"
            ]
            if screen and "vanguard_departed" in self.marks:
                self.engage(gun, min(screen, key=lambda v: (v.hp, v.id)))
            elif structures:
                self.engage(gun, min(structures, key=lambda u: (u.kind == "dock", u.hp)))
            elif self.hostile:
                self.engage(gun, min(self.hostile, key=lambda t: t.hp))
            else:
                self.go(gun, self.span - 7.5, 1.5 + i)
        self.expedition(ferry, land)

    def expedition(self, ferry, defenders):
        troops = self.units("scout", *self.cfg["troops"])
        for u in troops:
            if self.xy(u)[0] < self.span:
                continue
            self.landed.add(u.id)
            pikes = [t for t in defenders if t.kind == "pikeman"]
            if u.kind == "scout":
                self.mark("vanguard_landed")
                if any(dist(u.pos, v.pos) < 4.3 for v in defenders):
                    self.mark("decoy_return")
                x = 1.5 if "decoy_return" in self.marks else 8.5
                self.go(u, self.span + x, self.lane)
            else:
                self.mark("main_landed")
                bases = [t for t in self.enemies if t.kind == "town_center"]
                if self.cfg["kite"] and pikes and u.kind == "knight":
                    # Don't trade into a counter if our ships can cover a retreat.
                    # Hold one heading until reaching the turn or the threat passes.
                    nearest = min(pikes, key=lambda t: dist(t.pos, u.pos))
                    x, y = self.xy(u)
                    if x <= self.span + 7 or dist(u.pos, nearest.pos) < 5:
                        self.mark("withdraw_from_pikes")
                        if dist(u.pos, nearest.pos) > 4.5 and x < self.span + 3.5:
                            # A target on the edge of sight may not see the
                            # landing. Approach until pursuit actually starts.
                            self.go(u, self.span + 3.65, self.xy(nearest)[1])
                            continue
                        old = self.escape.get(u.id)
                        if old is None or abs(y - old) <= 0.8:
                            side = (
                                -1
                                if (old is not None and old > self.lane)
                                or (old is None and self.xy(nearest)[1] >= y)
                                else 1
                            )
                            self.escape[u.id] = self.lane + side * (3.25 + ((u.id & 0xFFFFFFFF) % 3))
                        self.go(u, self.span + 0.8, self.escape[u.id], radius=0.3)
                        continue
                if self.cfg["escort"] and u.kind == "ram" and pikes:
                    self.mark("hold_siege")
                    self.go(u, self.span + 0.85, self.lane - 3.5)
                elif u.kind == "ram" and bases:
                    self.engage(u, bases[0])
                elif defenders and u.kind != "ram":
                    self.engage(
                        u, min(defenders, key=lambda t: (t.kind != "pikeman", t.hp, dist(t.pos, u.pos)))
                    )
                elif bases:
                    self.engage(u, bases[0])
                else:
                    # Sweep both approaches if the expected town has fallen.
                    if "capital_seen" in self.marks and not bases:
                        period = int((self.now - self.marks["capital_seen"]) // 14)
                        flank = 1 if (((u.id & 0xFFFFFFFF) + period) % 2) else -1
                        self.send(u, "assault", point=self.chart.point(self.span + 15.5, flank * 6.5))
                    else:
                        self.send(u, "assault", point=self.chart.point(self.span + 16.5, 0.5))
                if bases:
                    self.mark("capital_seen")

        if not ferry or "main_landed" in self.marks:
            return
        boat = ferry[0]
        second = not self.cfg["vanguard"] or "vanguard_landed" in self.marks
        required = len(self.cfg["troops"]) if second else 1
        if boat.capacity_used < required:
            dock = self.chart.point(0.5, self.lane)
            if dist(dock, boat.pos) > 0.06:
                self.go(boat, 0.5, self.lane, 0.06)
                return
            for u in troops:
                if u.id in self.landed or (u.kind != "scout") != second:
                    continue
                pier = self.chart.point(-0.5, self.lane)
                if self.xy(u)[0] < -1 or dist(u.pos, pier) > 1.18:
                    self.go(u, -0.5, self.lane, 0.2)
                else:
                    self.send(u, "board", boat.id)
            return
        if "crossing_permitted" not in self.marks:
            return
        if (
            "vanguard_landed" in self.marks
            and self.now - self.marks["vanguard_landed"] < self.cfg["transport_wait_s"]
        ):
            return
        self.mark("main_departed" if second else "vanguard_departed", passengers=boat.capacity_used)
        if dist(boat.pos, self.chart.point(self.span - 0.5, self.lane)) <= 0.62:
            self.send(boat, "unload", point=self.chart.point(self.span + 0.5, self.lane))
        else:
            self.go(boat, self.span - 0.5, self.lane, 0.62)
