"""Build controlled cases by paying, walking, constructing and harvesting on the same clock."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from sim import Grid, Slot, World, Order
from sim.economy import audit
from tools import site_agents as agents


def cases(plan):
    p = plan["assist"]
    for kind, early, wood, pressure in product(
        plan["sizes"], p["early_site"], p["wood_line"], p["pressure"]
    ):
        yield dict(
            case=f"assist-{kind}-{early}-{wood}-{pressure}",
            study="assist",
            kind=kind,
            early=early,
            wood=wood,
            pressure=pressure,
        )
    p = plan["raid"]
    for kind, remaining, decoy, pikes in product(
        plan["sizes"], p["remaining_s_at_two_workers"], p["decoy"], p["pikes"]
    ):
        yield dict(
            case=f"raid-{kind}-{remaining}-{decoy}-{pikes}",
            study="raid",
            kind=kind,
            remaining=remaining,
            decoy=decoy,
            pikes=pikes,
        )


@dataclass
class Setup:
    case: dict
    mirror: bool
    w: World
    home: int
    away: int
    end: int = 0
    sites: dict = field(default_factory=dict)
    leads: dict = field(default_factory=dict)
    decoy: int = 0
    destination: tuple = ()
    reserves: dict = field(default_factory=dict)

    def point(self, x, y):
        return (self.w.grid.width - x if self.mirror else x, y)

    def spawn(self, kind, x, y, away=False):
        return self.w.spawn(self.away if away else self.home, kind, self.point(x, y))

    def send(self, *orders):
        results = self.w.issue({self.home: orders})
        if len(results) != len(orders) or any(e for _, _, e in results):
            raise ValueError(("invalid setup orders", results))

    def wait(self, seconds):
        self.w.advance(until=self.w.time + seconds)

    def start(self, name, spot, worker):
        self.send(Order(worker, "build", item=self.case["kind"], point=spot))
        project = self.w.units[worker].order.target
        self.sites[name] = project
        self.leads[worker] = project
        return project


def assist(s, p, seconds):
    y = {"north": 10, "south": 28}
    a, b = p["completed_fractions"]
    early = s.case["early"]
    late = "south" if early == "north" else "north"
    for label, axis in (("early", early), ("late", late)):
        worker = s.spawn("villager", 17.5, y[axis])
        s.start(label, s.point(20, y[axis]), worker)
        if label == "early":
            s.wait(seconds * (a - b))
    s.wait(seconds * b - 2)
    wood = 15 if s.case["wood"] == "north" else 23
    s.spawn("lumber_camp", 12, wood)
    log = s.w.resource("wood", s.point(15.5, wood + 0.5), 2000)
    cutters = [s.spawn("villager", 15.25, wood + 0.5 + 0.6 * (i - 1)) for i in range(p["reserves"])]
    supply = next(row[0] for row in s.w.observe(s.home).resources if row[2] == s.w.nodes[log].pos)
    s.send(*(Order(i, "gather", supply) for i in cutters))
    if s.case["pressure"] != "none":
        site = s.w.units[s.sites[s.case["pressure"]]]
        s.destination = site.pos
        for j in range(p["raiders"]):
            s.spawn("knight", 18.5 + j, site.y + 4, away=True)
    s.wait(2)
    s.reserves = agents.woodcutters(s.w.observe(s.home))
    if len(s.reserves) != len(cutters):
        raise ValueError("dispatch pool missing")
    for i, f in zip(s.sites.values(), (a, b), strict=True):
        if s.w.units[i].builders_needed != s.w.ticks(round(seconds * (1 - f), 5)):
            raise ValueError("incorrect initial work")
    s.end = s.w.tick + s.w.ticks(seconds * p["deadline_fraction"])


def field(s):
    """Work through a real finite supply. Leave the field idle until the raid."""
    s.spawn("mill", 18, 11)
    farm = s.spawn("farm", 18, 13)
    s.decoy = s.spawn("villager", 18.5, 14.5)
    resource = next(u.resource_id for u in s.w.observe(s.home).own if u.id == farm)
    s.send(Order(s.decoy, "gather", resource))
    s.wait(750)
    u = s.w.units[s.decoy]
    if u.order.verb != "idle" or u.cargo or s.w.nodes[s.w.units[farm].resource_id].amount:
        raise ValueError("not spent")
    s.send(Order(s.decoy, "move", point=s.point(18.5, 14.5)))
    s.wait(10)
    return farm


def raid(s, p, seconds):
    mode = s.case["decoy"]
    if mode == "reseeding":
        farm = field(s)
    workers = [s.spawn("villager", 21.5, 15.25 + 1.5 * j) for j in range(p["builders"])]
    project = s.start("target", s.point(24, 16), workers[0])
    for uid in workers[1:]:
        s.send(Order(uid, "finish", project))
        s.leads[uid] = project
    s.wait(seconds / len(workers) - s.case["remaining"] - 1)
    if mode == "adjacent":
        s.decoy = s.spawn("villager", 21, 16)
    if mode == "reseeding":
        s.send(Order(s.decoy, "renew", farm))
    for j in range(s.case["pikes"]):
        s.spawn("pikeman", 20.5, 13.75 + 4.5 * j)
    for j in range(p["riders"]):
        s.spawn("knight", 18, 15.5 + j, away=True)
    s.wait(1)
    if s.w.units[project].builders_needed != s.w.ticks(s.case["remaining"] * len(workers)):
        raise ValueError("invalid forecast")
    visible = s.w.observe(s.away)
    if len(visible.building_workers) != len(workers) + int(mode == "reseeding"):
        raise ValueError("ambiguous initial sight")
    s.end = s.w.tick + s.w.ticks(p["deadline_s"])


def prepare(case, plan, mirror, rules):
    home, away, direction = (7, 3, -1) if mirror else (3, 7, 1)
    w = World(
        Grid.plain(40, 40),
        [
            Slot(home, age=3, stock=(0, 1500, 0, 1500), facing=direction),
            Slot(away, age=3, facing=-direction),
        ],
        hz=plan["hz"],
        limit_s=1400,
        rules=rules,
        seed=plan["seed"],
        trace=True,
    )
    setup = Setup(case, mirror, w, home, away)
    kind = case["kind"]
    if case["study"] == "assist":
        assist(setup, plan["assist"], rules.types[kind].seconds)
    elif case["study"] == "raid":
        raid(setup, plan["raid"], rules.types[kind].seconds)
    else:
        raise ValueError("fixture type")
    audit(w)
    paid = [e for e in w.events if e["event"] == "foundation"]
    if len(paid) != len(setup.sites) or not all(e["cost"] == rules.types[kind].cost for e in paid):
        raise ValueError("unpaid project")
    if case.get("decoy") == "reseeding" and w.counts["reseeding"] != 1:
        raise ValueError("missing payment for the field")
    if w.counts["rejected"] or setup.end > w.limit:
        raise ValueError("setup failed")
    return setup
