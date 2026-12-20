"""Continuous development scenario. No saved states, synthetic kills or outcome triggers."""
from dataclasses import dataclass
import json
from pathlib import Path

from sim import Grid, Rules, Slot, World
from sim.run import run
from sim.rules import integer, number

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/campaign/protocol-v1.json"


def protocol(path=PLAN):
    return json.loads(Path(path).read_text(encoding="utf8"))


@dataclass(frozen=True)
class Strait:
    """Role-relative coordinates. Zero and channel mark the two shores."""

    inland: int
    channel: int
    height: int
    mirror: bool

    def __post_init__(self):
        for length, floor in ((self.inland, 22), (self.channel, 18), (self.height, 44)):
            integer(length, floor)
        if self.height % 2 or not isinstance(self.mirror, bool):
            raise ValueError("use an even height and a boolean mirror flag")

    @property
    def width(self):
        return 2 * self.inland + self.channel

    @property
    def axis(self):
        return -1 if self.mirror else 1

    def point(self, forward, side):
        x = self.inland + forward
        return (self.width - x if self.mirror else x, self.height / 2 + side)

    def local(self, point):
        x, y = point
        return (self.width - x if self.mirror else x) - self.inland, y - self.height / 2

    def grid(self):
        return Grid(["." * self.inland + "~" * self.channel + "." * self.inland] * self.height)


def settings(plan, case, overrides):
    if plan["schema"] != "sim.campaign.v1" or case not in plan["cases"]:
        raise ValueError("unknown scenario or case")
    base = plan["defaults"]
    changes = dict(plan["cases"][case], **overrides)
    if changes.keys() - base.keys():
        raise ValueError("unknown campaign option")
    cfg = dict(base, **changes)
    for key in ("castle", "inland", "screen", "kite", "escort", "vanguard"):
        if type(cfg[key]) is not bool:
            raise ValueError("invalid defense switch")
    for key in (
        "timber",
        "defend_timber",
        "ore",
        "shoal",
        "patrol",
        "guard",
        "fleet",
        "reserve_fleet",
        "hz",
        "limit_s",
    ):
        integer(cfg[key], 1)
    for key in ("interval", "blockade_s", "transport_wait_s"):
        number(cfg[key], 0.01)
    for key in ("attack_workers", "defend_workers"):
        if len(cfg[key]) != 2 or sum(integer(v, 1) for v in cfg[key]) > 12:
            raise ValueError("worker coverage")
    if not cfg["troops"]:
        raise ValueError("empty main wave")
    return cfg


def setup(case="pursue", *, seed=600111, mirror=False, swap=False, rules=None, plan=None, **overrides):
    """The attack starts in the west by default. Swap changes seats independently."""
    from tools.sim_campaign_control import Admiral, Warden

    rules = rules or Rules.load()
    plan = protocol() if plan is None else plan
    cfg = settings(plan, case, overrides)
    chart = Strait(**plan["terrain"], mirror=mirror)
    if len(cfg["troops"]) > rules.types["transport"].transport:
        raise ValueError("main wave exceeds hold")
    if any(rules.types[name].medium != "land" or rules.types[name].footprint for name in cfg["troops"]):
        raise ValueError("passengers must be mobile land units")
    a, b = (2, 1) if swap else (1, 2)
    slots = [
        Slot(a, stock=cfg["attack_stock"], age=4, facing=chart.axis),
        Slot(b, stock=cfg["defend_stock"], age=4, facing=-chart.axis),
    ]
    w = World(
        chart.grid(),
        slots,
        rules=rules,
        seed=seed,
        hz=cfg["hz"],
        victory="conquest",
        limit_s=cfg["limit_s"],
        trace=True,
    )
    span, lane = chart.channel, cfg["boarding_lane"]
    jitter = w.rng("initial-flank").choice((-1, 0, 1))
    pt = chart.point

    def place(owner, kind, x, y):
        return w.spawn(owner, kind, pt(x, y))

    def start(owner, side, stock, workforce):
        origin = 0 if side < 0 else span

        def home(x, y):
            return pt(origin + side * x, y)

        w.spawn(owner, "town_center", home(16, 0))
        for i in range(6):
            w.spawn(owner, "house", home(12 + 3 * (i % 3), 12 + 3 * (i // 3)))
        w.spawn(owner, "dock", home(-1.5, -8.5 if owner == a else 0.5))
        for sign, workers, kind, amount in zip(
            (-1, 1), workforce, ("wood", "gold"), (stock, cfg["ore"])
        ):
            w.resource(kind, home(15.5, sign * 5.5), amount)
            for i in range(workers):
                w.spawn(owner, "villager", home(14.5 + i % 4, sign * (3.5 + i // 4)))
        fishing = -12.5 if owner == a else -4.5
        w.spawn(owner, "fishing_ship", home(-3.5, fishing))
        w.resource("food", home(-5.5, fishing), cfg["shoal"], medium="water")

    start(a, -1, cfg["timber"], cfg["attack_workers"])
    start(b, 1, cfg["defend_timber"], cfg["defend_workers"])
    if cfg["castle"]:
        place(a, "castle", -2, 0)
    place(a, "galley", span / 2 - 1, 0.5 + jitter)
    place(a, "galley", 2.5, -5.5)
    place(a, "scout", -1.5, lane)
    for i, kind in enumerate(cfg["troops"]):
        place(a, kind, -4.5 - i // 4, lane - 1 + i % 4)
    place(b, "barracks", span + 4.5, -4.5)
    for i in range(cfg["patrol"]):
        place(b, "galley", span / 2 + 2.5 + i, 0.5 + jitter + i % 2)
    for i in range(cfg["guard"]):
        place(b, "pikeman", span + 6.5 + i // 4, lane - 1 + i % 4)

    # Only public setup information enters the controllers. All remaining
    # contacts, allocations and decisions must come from their own Views.
    def options(*keys):
        return {
            k: tuple(cfg[k]) if isinstance(cfg[k], list) else cfg[k]
            for k in ("boarding_lane", "reserve_fleet", *keys)
        }

    bots = {
        a: Admiral(
            chart,
            rules,
            options("kite", "escort", "troops", "fleet", "blockade_s", "transport_wait_s", "vanguard"),
        ),
        b: Warden(chart, rules, options("screen", "inland")),
    }
    return w, bots, a, b, chart, cfg


def play(case="pursue", *, sample=None, **params):
    w, bots, a, b, chart, cfg = setup(case, **params)
    result = run(w, bots, interval=cfg["interval"], sample=sample)
    return result, w, bots, a, b, chart, cfg
