"""Continuous amphibious-lure into offshore naval fire attribution runner.

Runs an actual boarding -> sailing -> unloading -> land-pursuit command chain
on a bounded small coastal map using only public sim/ interfaces, real per-seat
Views, real order receipts, and paired counterfactual branches (with vs without
naval cover, across multiple stop-chase / recall policies, plus negative and
landing-failure controls).

All unit stats and controller rules are uncalibrated offline research proxies.
Do not interpret outputs as live-game win rates or strategy training results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from math import dist, floor
from pathlib import Path
from random import Random
from statistics import mean

from sim import Grid, Order, Rules, Slot, View, World
from sim.combat import can_fire
from sim.economy import audit
from sim.rules import digest, integer, number

SCHEMA = "landing_fire.attribution.v1"

MIN_WIDTH, MAX_WIDTH = 36, 48
MIN_HEIGHT, MAX_HEIGHT = 28, 36
MAX_CELLS = 1600
DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_WATER_Y = 44, 30, 14

CASES = (
    "lure_cover",
    "lure_nocover",
    "distant_fleet_ambush",
    "landing_sunk",
    "landing_blocked",
)
ARMS = (
    "hold",
    "stop_mid",
    "stop_near",
    "recall_threat",
    "chase_shore",
)
STOP_LINES = {
    "hold": 6.2,
    "stop_mid": 9.2,
    "stop_near": 13.0,
    "recall_threat": 13.5,
    "chase_shore": 13.5,
}
PANEL_SEEDS = (17, 29, 43, 61, 79, 97)
WARSHIP_KINDS = frozenset(("cannon_galleon", "galley", "fire_ship"))
NAVAL_CANNON_KINDS = frozenset(("cannon_galleon",))
NAVAL_ESCORT_KINDS = frozenset(("galley", "fire_ship"))
DEFAULT_ARMY = ("militia", "militia", "pikeman", "pikeman", "militia", "militia")
DEFAULT_NAVAL = ("cannon_galleon", "cannon_galleon", "galley", "galley")
NEAR_DECOY_RADIUS = 3.0


def _validate_seats(seats, name):
    if not isinstance(seats, (list, tuple)) or not seats:
        raise ValueError(f"{name} must be a non-empty sequence of positive seat IDs")
    out = tuple(integer(s, 1) for s in seats)
    if len(set(out)) != len(out):
        raise ValueError(f"{name} contains duplicate seat IDs")
    return out


def _validate_kinds(kinds, name):
    if not isinstance(kinds, (list, tuple)) or not all(isinstance(k, str) and k for k in kinds):
        raise ValueError(f"{name} must be a sequence of unit kind names")
    return tuple(kinds)


@dataclass(frozen=True)
class TrialConfig:
    """Declarative small-map scenario configuration."""

    case: str = "lure_cover"
    seed: int = 17
    reverse: bool = False
    offense_seats: tuple[int, ...] = (2,)
    defense_seats: tuple[int, ...] = (7,)
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    water_y: int = DEFAULT_WATER_Y
    hz: int = 4
    interval_s: float = 0.5
    prefix_limit_s: float = 28.0
    window_s: float = 48.0
    decoy_kinds: tuple[str, ...] = ()
    army_kinds: tuple[str, ...] = DEFAULT_ARMY
    naval_kinds: tuple[str, ...] = DEFAULT_NAVAL

    def __post_init__(self):
        if self.case not in CASES:
            raise ValueError(f"case must be one of {CASES}, got {self.case!r}")
        integer(self.seed)
        if type(self.reverse) is not bool:
            raise ValueError("reverse must be boolean")
        off = _validate_seats(self.offense_seats, "offense_seats")
        dfn = _validate_seats(self.defense_seats, "defense_seats")
        if set(off) & set(dfn):
            raise ValueError("offense_seats and defense_seats must be disjoint")
        object.__setattr__(self, "offense_seats", off)
        object.__setattr__(self, "defense_seats", dfn)
        w = integer(self.width, 1)
        h = integer(self.height, 1)
        wy = integer(self.water_y, 1)
        if not (MIN_WIDTH <= w <= MAX_WIDTH) or not (MIN_HEIGHT <= h <= MAX_HEIGHT):
            raise ValueError(
                f"map {w}x{h} outside small-map bounds "
                f"({MIN_WIDTH}..{MAX_WIDTH} x {MIN_HEIGHT}..{MAX_HEIGHT})"
            )
        if w * h > MAX_CELLS:
            raise ValueError(f"map has {w * h} cells, exceeding small-map limit {MAX_CELLS}")
        if not (12 <= wy <= h - 14):
            raise ValueError(f"water_y={wy} must leave >=12 land rows and >=14 sea/island rows")
        hz = integer(self.hz, 1)
        interval = number(self.interval_s, 0.05)
        if abs(round(interval * hz) / hz - interval) > 1e-8:
            raise ValueError("interval_s must align with world tick rate hz")
        number(self.prefix_limit_s, 5.0)
        number(self.window_s, 10.0)
        decoy = _validate_kinds(self.decoy_kinds, "decoy_kinds")
        if not decoy:
            decoy = ("knight", "knight") if self.case == "distant_fleet_ambush" else ("scout", "knight")
        if not (1 <= len(decoy) <= 4):
            raise ValueError("decoy_kinds must contain 1..4 small-bait land units (transport capacity <=5)")
        army = _validate_kinds(self.army_kinds, "army_kinds")
        if not army:
            raise ValueError("army_kinds must be non-empty")
        naval = _validate_kinds(self.naval_kinds, "naval_kinds")
        if not naval:
            raise ValueError("naval_kinds must be non-empty")
        object.__setattr__(self, "decoy_kinds", decoy)
        object.__setattr__(self, "army_kinds", army)
        object.__setattr__(self, "naval_kinds", naval)

    @property
    def has_naval_cover(self) -> bool:
        return self.case in ("lure_cover", "distant_fleet_ambush")

    @property
    def is_distant_fleet(self) -> bool:
        return self.case == "distant_fleet_ambush"


@dataclass(frozen=True)
class CoastLayout:
    """Public coastal geometry supporting exact horizontal mirroring."""

    width: int
    height: int
    water_y: int
    reverse: bool
    rows: tuple[str, ...]

    @property
    def facing(self) -> int:
        return -1 if self.reverse else 1

    def x(self, raw_x: float) -> float:
        return self.width - raw_x if self.reverse else float(raw_x)

    def point(self, raw_x: float, y: float) -> tuple[float, float]:
        return (self.x(raw_x), float(y))

    @property
    def center_x(self) -> float:
        return self.width / 2.0 + 2.5

    @property
    def staging_wet(self) -> tuple[float, float]:
        return self.point(8.5, self.water_y + 10.5)

    @property
    def staging_land(self) -> tuple[float, float]:
        return self.point(8.5, self.water_y + 12.5)

    @property
    def landing_wet(self) -> tuple[float, float]:
        return self.point(self.center_x, self.water_y + 0.5)

    @property
    def landing_beach(self) -> tuple[float, float]:
        return self.point(self.center_x, self.water_y - 0.5)

    @property
    def camp_pos(self) -> tuple[float, float]:
        return self.point(round(self.center_x - 0.5), float(self.water_y - 6))

    @property
    def villager_pos(self) -> tuple[float, float]:
        return self.point(self.center_x + 1.0, self.water_y - 6.5)

    @property
    def wood_pos(self) -> tuple[float, float]:
        return self.point(self.center_x + 2.0, self.water_y - 6.5)

    @property
    def harass_point(self) -> tuple[float, float]:
        return self.point(self.center_x, self.water_y - 5.0)

    @property
    def inland_guard_y(self) -> float:
        return float(self.water_y - 6.8)  # 7.2 for default water_y=14

    @property
    def rally_y(self) -> float:
        return float(self.water_y - 9.0)  # 5.0 for default water_y=14

    @property
    def coastal_zone_y(self) -> float:
        return float(self.water_y - 4.0)  # 10.0 for default water_y=14

    def stop_y(self, arm: str) -> float:
        if arm not in STOP_LINES:
            raise ValueError(f"unknown arm: {arm!r}")
        offset = DEFAULT_WATER_Y - STOP_LINES[arm]
        return float(self.water_y - offset)

    @classmethod
    def build(cls, cfg: TrialConfig) -> CoastLayout:
        w, h, wy = cfg.width, cfg.height, cfg.water_y
        island_top = wy + 11
        island_bot = wy + 14
        rows = []
        for y in range(h):
            if y < wy:
                row = "." * w
            elif island_top <= y <= island_bot:
                row = "~" * 4 + "." * 10 + "~" * (w - 14)
            else:
                row = "~" * w
            if cfg.reverse:
                row = row[::-1]
            rows.append(row)
        return cls(w, h, wy, cfg.reverse, tuple(rows))


def _jitter(rng: Random, scale: float = 0.14) -> tuple[float, float]:
    return (rng.uniform(-scale, scale), rng.uniform(-scale, scale))


def _check_rules(rules: Rules, cfg: TrialConfig):
    required = [*cfg.decoy_kinds, *cfg.army_kinds, *cfg.naval_kinds, "transport", "lumber_camp", "villager"]
    if cfg.case == "landing_sunk":
        required.append("fire_ship")
    elif cfg.case == "landing_blocked":
        required.append("wall")
    for kind in required:
        if kind not in rules.types:
            raise ValueError(f"missing unit/structure kind in rules: {kind}")
    if rules.types["transport"].transport < len(cfg.decoy_kinds):
        raise ValueError("transport capacity too small for decoy_kinds")
    for kind in cfg.decoy_kinds:
        if rules.types[kind].medium != "land" or rules.types[kind].footprint:
            raise ValueError(f"decoy unit must be mobile land unit: {kind}")
    for kind in cfg.army_kinds:
        if rules.types[kind].medium != "land" or rules.types[kind].footprint:
            raise ValueError(f"army unit must be mobile land unit: {kind}")
    for kind in cfg.naval_kinds:
        if rules.types[kind].medium != "water" or rules.types[kind].footprint:
            raise ValueError(f"naval unit must be mobile water unit: {kind}")


def build_world(cfg: TrialConfig, *, rules: Rules | None = None) -> tuple[World, CoastLayout, dict]:
    """Instantiate the initial World and public briefs with zero hidden-state leakage."""
    rules = rules or Rules.load()
    _check_rules(rules, cfg)
    layout = CoastLayout.build(cfg)
    grid = Grid(layout.rows)
    off_facing = -1 if cfg.reverse else 1
    def_facing = -off_facing
    def_techs = ("pikes",) if "pikeman" in cfg.army_kinds and "pikes" in rules.techs else ()
    slots = [
        Slot(seat, team=1, age=4, facing=off_facing) for seat in cfg.offense_seats
    ] + [
        Slot(seat, team=2, age=3, techs=def_techs, facing=def_facing) for seat in cfg.defense_seats
    ]
    total_limit_s = cfg.prefix_limit_s + cfg.window_s + 5.0
    w = World(grid, slots, seed=cfg.seed, rules=rules, hz=cfg.hz, limit_s=total_limit_s)
    # Isolate RNG streams by force group so adding/removing offshore ships never shifts army/decoy jitter.
    decoy_rng = Random(f"landing-fire/{cfg.seed}/decoy")
    naval_rng = Random(f"landing-fire/{cfg.seed}/naval")
    army_rng = Random(f"landing-fire/{cfg.seed}/army")
    extra_rng = Random(f"landing-fire/{cfg.seed}/extra")

    landing_seat = cfg.offense_seats[0]
    naval_seats = cfg.offense_seats[1:] if len(cfg.offense_seats) > 1 else (cfg.offense_seats[0],)
    econ_seat = cfg.defense_seats[-1]
    wall_seat = cfg.defense_seats[0]

    # Transport & small decoy party on south staging island
    transport_id = w.spawn(landing_seat, "transport", layout.staging_wet)
    decoy_ids = []
    n_decoy = len(cfg.decoy_kinds)
    for idx, kind in enumerate(cfg.decoy_kinds):
        dx, dy = _jitter(decoy_rng, 0.12)
        raw_x = 8.5 - (n_decoy - 1) * 1.0 + idx * 2.0 + dx
        raw_y = layout.water_y + 12.5 + dy
        decoy_ids.append(w.spawn(landing_seat, kind, layout.point(raw_x, raw_y)))

    # Offshore fire-support ships (present in lure_cover and distant_fleet_ambush)
    naval_ids = []
    cannon_slots = [(layout.center_x - 1.0, layout.water_y + 9.5), (layout.center_x + 1.0, layout.water_y + 9.5)]
    escort_slots = [(layout.center_x - 2.0, layout.water_y + 3.0), (layout.center_x + 2.0, layout.water_y + 3.0)]
    if cfg.is_distant_fleet:
        # Stationed clearly outside cannon_galleon (reach 13) and galley (reach 5) fire range
        # of the landing beach, proving proximity deaths near bait are never falsely blamed on ships.
        flank_x = cfg.width - 3.0
        cannon_slots = [(flank_x, layout.water_y + 10.0), (flank_x - 1.5, layout.water_y + 11.0)]
        escort_slots = [(flank_x, layout.water_y + 7.5), (flank_x - 1.5, layout.water_y + 8.5)]
    if cfg.has_naval_cover:
        ci = ei = 0
        for idx, kind in enumerate(cfg.naval_kinds):
            dx, dy = _jitter(naval_rng, 0.15)
            if kind in NAVAL_CANNON_KINDS:
                bx, by = cannon_slots[ci % len(cannon_slots)]
                ci += 1
            else:
                bx, by = escort_slots[ei % len(escort_slots)]
                ei += 1
            seat = naval_seats[idx % len(naval_seats)]
            naval_ids.append(w.spawn(seat, kind, layout.point(bx + dx, by + dy)))

    # Defender coastal camp, villager, wood supply (all outside offshore warship sight & range)
    camp_id = w.spawn(econ_seat, "lumber_camp", layout.camp_pos)
    villager_id = w.spawn(econ_seat, "villager", layout.villager_pos)
    w.resource("wood", layout.wood_pos, 1000)

    # Defender inland army distributed across defense_seats
    army_ids = []
    rally_by_unit = {}
    n_army = len(cfg.army_kinds)
    for idx, kind in enumerate(cfg.army_kinds):
        dx, dy = _jitter(army_rng, 0.12)
        base_x = layout.center_x - (n_army - 1) * 0.6 + idx * 1.2
        seat = cfg.defense_seats[idx % len(cfg.defense_seats)]
        rally_pt = layout.point(base_x, layout.rally_y)
        uid = w.spawn(seat, kind, layout.point(base_x + dx, layout.rally_y + dy))
        army_ids.append(uid)
        rally_by_unit[uid] = rally_pt

    # Landing-failure setups
    interceptor_ids = []
    wall_ids = []
    if cfg.case == "landing_sunk":
        # Patrol fire ships screening the strait crossing lane to sink the transport in transit.
        patrol_positions = (
            (12.5, layout.water_y + 7.5),
            (14.5, layout.water_y + 6.5),
            (16.5, layout.water_y + 5.5),
            (18.5, layout.water_y + 4.5),
        )
        for rx, ry in patrol_positions:
            dx, dy = _jitter(extra_rng, 0.12)
            interceptor_ids.append(w.spawn(econ_seat, "fire_ship", layout.point(rx + dx, ry + dy)))
    elif cfg.case == "landing_blocked":
        # Shoreline wall blocking all reachable landing beach cells near landing_beach.
        cx = int(floor(layout.center_x))
        for wx in range(cx - 3, cx + 4):
            wall_ids.append(w.spawn(wall_seat, "wall", layout.point(wx + 0.5, layout.water_y - 0.5)))

    meta = {
        "transport_id": transport_id,
        "decoy_ids": tuple(decoy_ids),
        "naval_ids": tuple(naval_ids),
        "camp_id": camp_id,
        "villager_id": villager_id,
        "army_ids": tuple(army_ids),
        "rally_by_unit": rally_by_unit,
        "interceptor_ids": tuple(interceptor_ids),
        "wall_ids": tuple(wall_ids),
        "initial_army_hp": {uid: w.units[uid].hp for uid in army_ids},
        "attacker_committed_value": sum(
            sum(rules.types[w.units[uid].kind].cost)
            for uid in (transport_id, *decoy_ids, *naval_ids)
        ),
        "naval_fleet_value": sum(sum(rules.types[w.units[uid].kind].cost) for uid in naval_ids),
    }
    return w, layout, meta


# ---- Strictly View-Isolated Policies ----


def _visible_hostiles(view: View):
    allies = set(view.allies)
    return [c for c in view.visible if c.owner not in allies]


def _filter_orders(policy, view: View) -> tuple[Order, ...]:
    """Validate and deduplicate orders strictly against the seat's public View."""
    own = {u.id: u for u in view.own if not u.inside}
    visible = {c.id for c in view.visible if c.owner not in view.allies}
    seen: set[int] = set()
    batch: dict[int, Order] = {}
    for order in policy(view):
        if order.actor not in own:
            raise ValueError(f"order actor {order.actor} not an available own unit")
        if order.actor in seen:
            raise ValueError(f"duplicate order for actor {order.actor}")
        seen.add(order.actor)
        if order.verb == "attack" and order.target not in visible:
            raise ValueError(f"attack target {order.target} is outside visible contacts")
        if order.verb == "unload" or order != own[order.actor].order:
            batch[order.actor] = order
    return tuple(batch.values())


class OffensePolicy:
    """View-only amphibious and offshore-battery controller for one offense seat."""

    def __init__(self, rules: Rules, layout: CoastLayout, *, expected_party: int):
        self.rules = rules
        self.layout = layout
        self.expected_party = expected_party
        self.phase = "board"
        self.lure_state = "advance"
        self.unload_attempts = 0

    def __call__(self, view: View) -> tuple[Order, ...]:
        orders = []
        types = self.rules.types
        hostiles = _visible_hostiles(view)
        land_foes = [c for c in hostiles if types[c.kind].medium == "land" and not types[c.kind].footprint and c.kind != "villager"]
        transports = [u for u in view.own if types[u.kind].transport]
        decoys = [u for u in view.own if types[u.kind].medium == "land" and not types[u.kind].footprint]
        warships = [u for u in view.own if u.kind in WARSHIP_KINDS]

        tr = transports[0] if transports else None
        if tr is not None:
            on_staging = [u for u in decoys if not u.inside and u.pos[1] >= self.layout.water_y + 8]
            aboard = [u for u in decoys if u.inside == tr.id]
            on_north = [u for u in decoys if not u.inside and u.pos[1] < self.layout.water_y]
            if on_north:
                self.phase = "landed"
            elif self.phase == "board":
                if aboard and not on_staging and len(aboard) == min(self.expected_party, len(decoys)):
                    self.phase = "sail"
                else:
                    for u in on_staging:
                        orders.append(Order(u.id, "board", tr.id))
            if self.phase == "sail":
                if dist(tr.pos, self.layout.landing_wet) <= 0.35:
                    if tr.capacity_used and self.unload_attempts < 3:
                        orders.append(Order(tr.id, "unload", point=self.layout.landing_beach))
                        self.unload_attempts += 1
                    else:
                        orders.append(Order(tr.id, "idle"))
                else:
                    orders.append(Order(tr.id, "move", point=self.layout.landing_wet))
            elif self.phase == "landed":
                if tr.capacity_used and self.unload_attempts < 3 and dist(tr.pos, self.layout.landing_wet) <= 0.6:
                    orders.append(Order(tr.id, "unload", point=self.layout.landing_beach))
                    self.unload_attempts += 1
                elif tr.order.verb != "idle":
                    orders.append(Order(tr.id, "idle"))

        # Landed decoy behavior: harass coastal camp/villager until defender advances,
        # then pull back along the coast into offshore ship range.
        landed_decoys = [u for u in decoys if not u.inside and u.pos[1] < self.layout.water_y]
        if landed_decoys:
            pull_y = self.layout.inland_guard_y - 0.7
            if self.lure_state == "advance" and any(c.pos[1] >= pull_y for c in land_foes):
                self.lure_state = "pullback"
            kite_left = self.layout.point(self.layout.center_x - 2.5, self.layout.water_y - 0.7)
            kite_right = self.layout.point(self.layout.center_x + 2.5, self.layout.water_y - 0.7)
            beach_hold = self.layout.point(self.layout.center_x, self.layout.water_y - 1.2)
            for u in landed_decoys:
                if self.lure_state == "advance":
                    vil = next((c for c in hostiles if c.kind == "villager"), None)
                    camp = next((c for c in hostiles if c.kind == "lumber_camp"), None)
                    target = vil or camp
                    if target is not None:
                        orders.append(Order(u.id, "attack", target.id))
                    else:
                        orders.append(Order(u.id, "move", point=self.layout.harass_point))
                else:
                    if u.kind == "scout":
                        pt = kite_left if (view.tick // 14) % 2 == 0 else kite_right
                        orders.append(Order(u.id, "move", point=pt))
                    else:
                        near = [c for c in land_foes if dist(u.pos, c.pos) <= 2.2]
                        if u.pos[1] < self.layout.water_y - 1.6:
                            orders.append(Order(u.id, "move", point=beach_hold))
                        elif near:
                            target = min(
                                near,
                                key=lambda c: (c.kind != "militia", c.hp, round(dist(u.pos, c.pos), 6), c.id),
                            )
                            orders.append(Order(u.id, "attack", target.id))
                        elif dist(u.pos, beach_hold) > 0.35:
                            orders.append(Order(u.id, "move", point=beach_hold))
                        else:
                            orders.append(Order(u.id, "guard"))

        # Offshore fire-support ships hold station and only engage visible land troops in weapon range.
        for ship in warships:
            sp = types[ship.kind]
            in_range = []
            for foe in land_foes:
                fsp = types[foe.kind]
                gap = max(0.0, dist(ship.pos, foe.pos) - sp.radius - fsp.radius)
                if sp.minimum - 1e-8 <= gap <= sp.reach + 1e-8:
                    in_range.append((round(gap, 6), foe.hp, foe.id, foe))
            if in_range:
                _, _, _, target = min(in_range)
                orders.append(Order(ship.id, "attack", target.id))
            else:
                orders.append(Order(ship.id, "idle"))

        return tuple(orders)


class DefensePolicy:
    """View-only defender controller driven strictly by public terrain and own View."""

    def __init__(self, rules: Rules, layout: CoastLayout, arm: str):
        if arm not in ARMS:
            raise ValueError(f"unknown defense arm: {arm!r}")
        self.rules = rules
        self.layout = layout
        self.arm = arm
        self.stop_y = layout.stop_y(arm)
        self.recall_triggered = False
        self.recall_trigger_reason: str | None = None
        self.recall_tick: int | None = None
        self.initial_hp: dict[int, float] = {}
        self.rally_pos: dict[int, tuple[float, float]] = {}

    def __call__(self, view: View) -> tuple[Order, ...]:
        orders = []
        types = self.rules.types
        hostiles = _visible_hostiles(view)
        army = [
            u for u in view.own
            if not u.inside and types[u.kind].medium == "land" and not types[u.kind].footprint and u.kind != "villager"
        ]
        for u in army:
            self.initial_hp.setdefault(u.id, u.hp)
            self.rally_pos.setdefault(u.id, (u.pos[0], self.layout.rally_y))

        # Coastal worker gathers visible wood autonomously.
        for u in view.own:
            if u.inside or u.kind != "villager":
                continue
            if u.order.verb == "idle" and view.resources:
                wood_nodes = [
                    (round(dist(u.pos, pos), 6), nid)
                    for nid, kind, pos, amount, _, _ in view.resources
                    if kind == "wood" and amount > 0
                ]
                if wood_nodes:
                    orders.append(Order(u.id, "gather", min(wood_nodes)[1]))

        # Naval interceptors (present only in landing_sunk) screen visible sea lanes.
        patrol_pt = self.layout.point(16.5, self.layout.water_y + 5.2)
        sea_foes = [c for c in hostiles if types[c.kind].medium == "water" and not types[c.kind].footprint]
        for u in view.own:
            if u.inside or u.kind not in WARSHIP_KINDS:
                continue
            transports = [c for c in sea_foes if types[c.kind].transport]
            pool = transports or sea_foes
            if pool:
                target = min(pool, key=lambda c: (round(dist(u.pos, c.pos), 6), c.hp, c.id))
                orders.append(Order(u.id, "attack", target.id))
            elif dist(u.pos, patrol_pt) > 1.2:
                orders.append(Order(u.id, "move", point=patrol_pt))
            else:
                orders.append(Order(u.id, "guard"))

        # Reactive threat recall: strictly from own View (visible warship OR own HP loss).
        if self.arm == "recall_threat" and not self.recall_triggered:
            if any(c.kind in WARSHIP_KINDS for c in hostiles):
                self.recall_triggered = True
                self.recall_trigger_reason = "warship_sighted"
                self.recall_tick = view.tick
            elif any(u.hp < self.initial_hp[u.id] for u in army):
                self.recall_triggered = True
                self.recall_trigger_reason = "damage_taken"
                self.recall_tick = view.tick

        land_intruders = [
            c for c in hostiles
            if types[c.kind].medium == "land" and not types[c.kind].footprint and c.pos[1] < self.layout.water_y
        ]
        for u in army:
            rally = self.rally_pos[u.id]
            if self.recall_triggered:
                if dist(u.pos, rally) > 0.35:
                    orders.append(Order(u.id, "move", point=rally))
                else:
                    orders.append(Order(u.id, "guard"))
                continue
            eligible = [c for c in land_intruders if c.pos[1] <= self.stop_y]
            if eligible and u.pos[1] <= self.stop_y + 0.2:
                target = min(eligible, key=lambda c: (round(dist(u.pos, c.pos), 6), c.hp, c.id))
                orders.append(Order(u.id, "attack", target.id))
            elif dist(u.pos, rally) > 0.35:
                orders.append(Order(u.id, "move", point=rally))
            else:
                orders.append(Order(u.id, "guard"))

        return tuple(orders)


# ---- Referee Telemetry & Event-Source Attribution ----


class Referee:
    """Independent ground-truth observer. Never exposed to any policy."""

    def __init__(self, cfg: TrialConfig, layout: CoastLayout, meta: dict, start_tick: int):
        self.cfg = cfg
        self.layout = layout
        self.meta = meta
        self.start_tick = start_tick
        self.army_ids = set(meta["army_ids"])
        self.decoy_ids = set(meta["decoy_ids"])
        self.naval_ids = set(meta["naval_ids"])
        self.pursued: set[int] = set()
        self.entered_actual_naval_range: set[int] = set()
        self.entered_coastal_zone: set[int] = set()
        self.recalled_ordered: set[int] = set()
        self.away_ticks: Counter = Counter()
        self.in_naval_range_ticks: Counter = Counter()
        self.max_y: dict[int, float] = {}
        self.inland_vacated_ticks = 0
        self.decoy_uncontested_ticks = 0
        self.naval_fleet_unit_ticks = 0
        self.decoy_positions_by_tick: dict[int, list[tuple[float, float]]] = {}
        self.receipts_accepted = 0
        self.receipts_rejected = 0
        self.receipt_reasons: Counter = Counter()

    def record_receipts(self, receipts, intents):
        intent_map = {}
        for owner, orders in intents.items():
            for order in orders:
                intent_map[(owner, order.actor)] = order
        for owner, actor, reason in receipts:
            if reason:
                self.receipts_rejected += 1
                self.receipt_reasons[reason] += 1
            else:
                self.receipts_accepted += 1
                order = intent_map.get((owner, actor))
                if (
                    order is not None
                    and actor in self.army_ids
                    and actor in self.pursued
                    and order.verb == "move"
                    and order.point is not None
                    and order.point[1] <= self.layout.inland_guard_y
                ):
                    self.recalled_ordered.add(actor)

    def sample(self, w: World):
        warships = [w.units[uid] for uid in self.naval_ids if uid in w.units]
        self.naval_fleet_unit_ticks += len(warships)
        live_decoys = [
            w.units[uid]
            for uid in self.decoy_ids
            if uid in w.units and not w.units[uid].inside and w.units[uid].y < self.layout.water_y
        ]
        self.decoy_positions_by_tick[w.tick] = [u.pos for u in live_decoys]

        inland_count = 0
        live_army = []
        for uid in self.army_ids:
            u = w.units.get(uid)
            if u is None:
                continue
            live_army.append(u)
            self.max_y[uid] = max(self.max_y.get(uid, u.y), u.y)
            if u.y > self.layout.inland_guard_y:
                self.pursued.add(uid)
                self.away_ticks[uid] += 1
            else:
                inland_count += 1
            if u.y >= self.layout.coastal_zone_y:
                self.entered_coastal_zone.add(uid)
            if any(can_fire(ship, u, w.spec(ship), w.spec(u)) for ship in warships):
                self.entered_actual_naval_range.add(uid)
                self.in_naval_range_ticks[uid] += 1

        if inland_count * 2 < len(self.army_ids):
            self.inland_vacated_ticks += 1

        if live_decoys:
            contested = any(
                dist(a.pos, d.pos) <= 2.5 or a.order.verb == "attack"
                for a in live_army
                for d in live_decoys
            )
            if not contested:
                self.decoy_uncontested_ticks += 1


def _attribute(
    w: World,
    prefix: World,
    cfg: TrialConfig,
    layout: CoastLayout,
    meta: dict,
    ref: Referee,
    prefix_receipts: dict,
    def_policies: dict[int, DefensePolicy],
) -> dict:
    """Reconcile every shot, damage point, death, passenger, recall and opportunity cost."""
    events = w.events
    branch_events = events[len(prefix.events):]
    hz = w.hz
    rules = w.rules
    spawned = {e["actor"]: e for e in events if e["event"] == "spawn"}

    army_ids = set(meta["army_ids"])
    decoy_ids = set(meta["decoy_ids"])
    naval_ids = set(meta["naval_ids"])
    transport_id = meta["transport_id"]
    camp_id = meta["camp_id"]
    villager_id = meta["villager_id"]

    # 1. Amphibious chain & landing failure
    board_events = [e for e in events if e["event"] == "boarded" and e["actor"] in decoy_ids]
    unload_events = [e for e in events if e["event"] == "unloaded" and e["actor"] in decoy_ids]
    drowned_events = [
        e for e in events
        if e["event"] == "death" and e["actor"] in decoy_ids and e["reason"] == "carrier_lost"
    ]
    unload_rejected = [
        e for e in events
        if e["event"] == "rejected" and e["actor"] == transport_id and e["verb"] == "unload"
    ]
    still_aboard = sum(1 for uid in decoy_ids if uid in w.units and w.units[uid].inside == transport_id)
    transport_sunk = int(transport_id not in w.units)
    boarded_count = len(board_events)
    unloaded_count = len(unload_events)
    drowned_count = len(drowned_events)

    if boarded_count != unloaded_count + drowned_count + still_aboard:
        raise AssertionError(
            f"passenger ledger mismatch: boarded={boarded_count}, "
            f"unloaded={unloaded_count}, drowned={drowned_count}, still_aboard={still_aboard}"
        )

    first_board_s = round(board_events[0]["tick"] / hz, 3) if board_events else None
    first_unload_s = round(unload_events[0]["tick"] / hz, 3) if unload_events else None
    transit_s = (
        round(first_unload_s - first_board_s, 3)
        if first_board_s is not None and first_unload_s is not None
        else None
    )
    landing_succeeded = unloaded_count > 0
    landing_failed = not landing_succeeded
    if landing_succeeded:
        failure_reason = "none"
    elif boarded_count == 0:
        failure_reason = "not_boarded"
    elif transport_sunk and drowned_count > 0:
        failure_reason = "carrier_sunk"
    elif unload_rejected:
        failure_reason = "unload_blocked"
    else:
        failure_reason = "timeout_in_transit"

    # 2. Fire sources & shot conservation on defender_army
    dmg_cannon_by_unit: Counter = Counter()
    dmg_escort_by_unit: Counter = Counter()
    dmg_land_by_unit: Counter = Counter()
    naval_shots_released = cannon_shots = escort_shots = 0
    naval_hits_pos = cannon_hits = escort_hits = 0
    naval_zero_overkill = 0
    naval_misses = cannon_misses = escort_misses = 0
    army_damage_to_decoy = 0
    coastal_structure_land_dmg = coastal_structure_naval_dmg = 0
    worker_land_dmg = worker_naval_dmg = 0

    for e in events:
        ev = e["event"]
        actor = e["actor"]
        if ev == "fire" and e["target"] in army_ids and actor in naval_ids:
            shots_n = e["shots"]
            naval_shots_released += shots_n
            if spawned[actor]["kind_name"] in NAVAL_CANNON_KINDS:
                cannon_shots += shots_n
            else:
                escort_shots += shots_n
        elif ev == "miss" and e["target"] in army_ids and actor in naval_ids:
            naval_misses += 1
            if spawned[actor]["kind_name"] in NAVAL_CANNON_KINDS:
                cannon_misses += 1
            else:
                escort_misses += 1
        elif ev == "damage":
            target = e["target"]
            amount = e["damage"]
            wep = e["weapon"]
            is_naval_src = actor in naval_ids or wep in WARSHIP_KINDS
            if target in army_ids:
                if is_naval_src:
                    if amount > 0:
                        naval_hits_pos += 1
                        if wep in NAVAL_CANNON_KINDS:
                            cannon_hits += 1
                            dmg_cannon_by_unit[target] += amount
                        else:
                            escort_hits += 1
                            dmg_escort_by_unit[target] += amount
                    else:
                        naval_zero_overkill += 1
                elif amount > 0:
                    dmg_land_by_unit[target] += amount
            elif target in decoy_ids and actor in army_ids and amount > 0:
                army_damage_to_decoy += amount
            elif target == camp_id and amount > 0:
                if is_naval_src:
                    coastal_structure_naval_dmg += amount
                else:
                    coastal_structure_land_dmg += amount
            elif target == villager_id and amount > 0:
                if is_naval_src:
                    worker_naval_dmg += amount
                else:
                    worker_land_dmg += amount

    naval_shots_in_flight = sum(1 for s in w.shots if s.source in naval_ids and s.target in army_ids)
    if naval_shots_released != naval_hits_pos + naval_zero_overkill + naval_misses + naval_shots_in_flight:
        raise AssertionError("naval shot conservation mismatch")

    naval_cannon_damage = sum(dmg_cannon_by_unit.values())
    naval_escort_damage = sum(dmg_escort_by_unit.values())
    naval_damage_total = naval_cannon_damage + naval_escort_damage
    land_damage_to_army = sum(dmg_land_by_unit.values())
    total_army_damage = naval_damage_total + land_damage_to_army

    actual_hp_lost = sum(
        meta["initial_army_hp"][uid] - (w.units[uid].hp if uid in w.units else 0)
        for uid in army_ids
    )
    if abs(total_army_damage - actual_hp_lost) > 1e-6:
        raise AssertionError(
            f"army HP conservation mismatch: events={total_army_damage} vs hp_lost={actual_hp_lost}"
        )

    # 3. Death attribution & anti-misattribution near decoy
    army_deaths = [e for e in events if e["event"] == "death" and e["actor"] in army_ids]
    killed_pure_naval = killed_pure_cannon = killed_pure_escort = killed_naval_mixed_ships = 0
    killed_mixed_naval_lethal = killed_mixed_land_lethal = killed_pure_land = 0
    pursuit_losses = pursuit_pure_naval = pursuit_mixed_naval = pursuit_mixed_land = pursuit_pure_land = 0
    non_pursuit_losses = 0
    failed_recall_deaths = 0
    deaths_near_decoy = 0
    deaths_near_decoy_cannon_lethal = 0
    deaths_near_decoy_other_naval_lethal = 0
    deaths_near_decoy_land_lethal = 0
    deaths_near_decoy_zero_naval_dmg = 0
    naval_hp_share_loss_value = 0.0
    land_hp_share_loss_value = 0.0

    for d in army_deaths:
        uid = d["actor"]
        src = d["source"]
        src_kind = spawned[src]["kind_name"] if src in spawned else "unknown"
        is_naval_killer = src in naval_ids or src_kind in WARSHIP_KINDS
        is_cannon_killer = src_kind in NAVAL_CANNON_KINDS
        c_dmg = dmg_cannon_by_unit[uid]
        e_dmg = dmg_escort_by_unit[uid]
        n_dmg = c_dmg + e_dmg
        l_dmg = dmg_land_by_unit[uid]
        unit_cost = sum(rules.types[spawned[uid]["kind_name"]].cost)
        unit_max_hp = meta["initial_army_hp"][uid]
        naval_hp_share_loss_value += unit_cost * (n_dmg / unit_max_hp)
        land_hp_share_loss_value += unit_cost * (l_dmg / unit_max_hp)

        if n_dmg > 0 and l_dmg == 0:
            category = "pure_naval"
            killed_pure_naval += 1
            if c_dmg > 0 and e_dmg == 0:
                killed_pure_cannon += 1
            elif e_dmg > 0 and c_dmg == 0:
                killed_pure_escort += 1
            else:
                killed_naval_mixed_ships += 1
        elif n_dmg > 0 and l_dmg > 0:
            if is_naval_killer:
                category = "mixed_naval_lethal"
                killed_mixed_naval_lethal += 1
            else:
                category = "mixed_land_lethal"
                killed_mixed_land_lethal += 1
        else:
            category = "pure_land"
            killed_pure_land += 1

        if uid in ref.pursued:
            pursuit_losses += 1
            if category == "pure_naval":
                pursuit_pure_naval += 1
            elif category == "mixed_naval_lethal":
                pursuit_mixed_naval += 1
            elif category == "mixed_land_lethal":
                pursuit_mixed_land += 1
            else:
                pursuit_pure_land += 1
        else:
            non_pursuit_losses += 1

        if uid in ref.recalled_ordered:
            failed_recall_deaths += 1

        # Anti-misattribution check: was death near a decoy / landing chase target?
        death_pos = d["pos"]
        decoy_pts = ref.decoy_positions_by_tick.get(d["tick"], ()) or ref.decoy_positions_by_tick.get(d["tick"] - 1, ())
        near_target = any(dist(death_pos, pt) <= NEAR_DECOY_RADIUS for pt in decoy_pts) or (
            dist(death_pos, layout.landing_beach) <= NEAR_DECOY_RADIUS
        )
        if near_target:
            deaths_near_decoy += 1
            if is_cannon_killer:
                deaths_near_decoy_cannon_lethal += 1
            elif is_naval_killer:
                deaths_near_decoy_other_naval_lethal += 1
            else:
                deaths_near_decoy_land_lethal += 1
            if n_dmg == 0:
                deaths_near_decoy_zero_naval_dmg += 1

    total_army_deaths = len(army_deaths)
    if total_army_deaths != killed_pure_naval + killed_mixed_naval_lethal + killed_mixed_land_lethal + killed_pure_land:
        raise AssertionError("death attribution partition mismatch")
    if killed_pure_naval != killed_pure_cannon + killed_pure_escort + killed_naval_mixed_ships:
        raise AssertionError("pure naval sub-partition mismatch")
    if total_army_deaths != pursuit_losses + non_pursuit_losses:
        raise AssertionError("pursuit/non-pursuit death partition mismatch")

    # 4. Recall, survival, and no-damage partition
    warships_end = [w.units[uid] for uid in naval_ids if uid in w.units]
    recalled_safely = recalled_unscathed = recalled_wounded_naval = recalled_wounded_mixed = recalled_wounded_land = 0
    still_forward_alive = never_pursued_alive = 0
    surviving_zero_naval = never_entered_nav_alive = entered_range_zero_nav_alive = 0

    for uid in army_ids:
        u = w.units.get(uid)
        if u is None:
            continue
        n_dmg = dmg_cannon_by_unit[uid] + dmg_escort_by_unit[uid]
        l_dmg = dmg_land_by_unit[uid]
        if n_dmg == 0:
            surviving_zero_naval += 1
            if uid in ref.entered_actual_naval_range:
                entered_range_zero_nav_alive += 1
            else:
                never_entered_nav_alive += 1

        if uid not in ref.pursued:
            never_pursued_alive += 1
            continue
        outside_naval = not any(can_fire(ship, u, w.spec(ship), w.spec(u)) for ship in warships_end)
        if u.y <= layout.inland_guard_y and outside_naval:
            recalled_safely += 1
            if n_dmg == 0 and l_dmg == 0:
                recalled_unscathed += 1
            elif n_dmg > 0 and l_dmg > 0:
                recalled_wounded_mixed += 1
            elif n_dmg > 0:
                recalled_wounded_naval += 1
            else:
                recalled_wounded_land += 1
        else:
            still_forward_alive += 1

    if len(army_ids) != never_pursued_alive + non_pursuit_losses + recalled_safely + still_forward_alive + pursuit_losses:
        raise AssertionError("army fate partition mismatch")
    if len(ref.pursued) != recalled_safely + still_forward_alive + pursuit_losses:
        raise AssertionError("pursued unit fate partition mismatch")
    if recalled_safely != recalled_unscathed + recalled_wounded_naval + recalled_wounded_mixed + recalled_wounded_land:
        raise AssertionError("recalled safety sub-partition mismatch")

    # 5. Opportunity cost & resource trade
    decoy_survived = sum(1 for uid in decoy_ids if uid in w.units and not w.units[uid].inside)
    decoy_killed_on_land = sum(
        1 for e in events
        if e["event"] == "death" and e["actor"] in decoy_ids and e["reason"] != "carrier_lost"
    )
    if unloaded_count != decoy_survived + decoy_killed_on_land:
        raise AssertionError("unloaded decoy conservation mismatch")

    wood_delivered = sum(
        w.players[seat].totals.get("delivered", [0, 0, 0, 0])[1]
        - prefix.players[seat].totals.get("delivered", [0, 0, 0, 0])[1]
        for seat in cfg.defense_seats
    )
    attacker_lost_value = sum(
        sum(rules.types[kind].cost) * count
        for (owner, kind), count in w.losses.items()
        if owner in cfg.offense_seats
    )
    defender_lost_value = sum(
        sum(rules.types[kind].cost) * count
        for (owner, kind), count in w.losses.items()
        if owner in cfg.defense_seats
    )

    # 6. Receipt verification against world event log
    ev_accepted = sum(1 for e in branch_events if e["event"] == "accepted")
    ev_rejected = sum(1 for e in branch_events if e["event"] == "rejected")
    if ev_accepted != ref.receipts_accepted or ev_rejected != ref.receipts_rejected:
        raise AssertionError(
            f"receipt/event mismatch: receipts=({ref.receipts_accepted},{ref.receipts_rejected}) "
            f"vs events=({ev_accepted},{ev_rejected})"
        )

    recall_triggers = sorted(
        {p.recall_trigger_reason for p in def_policies.values() if p.recall_trigger_reason}
    )

    return {
        "amphibious": {
            "boarded": boarded_count,
            "unloaded": unloaded_count,
            "drowned": drowned_count,
            "still_aboard": still_aboard,
            "transport_sunk": transport_sunk,
            "unload_rejected": len(unload_rejected),
            "first_board_s": first_board_s,
            "first_unload_s": first_unload_s,
            "transit_s": transit_s,
            "landing_succeeded": landing_succeeded,
            "landing_failed": landing_failed,
            "failure_reason": failure_reason,
        },
        "fire_sources": {
            "naval_cannon_damage": naval_cannon_damage,
            "naval_escort_damage": naval_escort_damage,
            "naval_damage_total": naval_damage_total,
            "land_damage_to_army": land_damage_to_army,
            "total_army_damage": total_army_damage,
            "army_damage_to_decoy": army_damage_to_decoy,
            "naval_shots_released": naval_shots_released,
            "naval_hits_positive": naval_hits_pos,
            "naval_zero_overkill_hits": naval_zero_overkill,
            "naval_misses": naval_misses,
            "naval_shots_in_flight": naval_shots_in_flight,
            "cannon_shots": cannon_shots,
            "cannon_hits": cannon_hits,
            "cannon_misses": cannon_misses,
            "escort_shots": escort_shots,
            "escort_hits": escort_hits,
            "escort_misses": escort_misses,
        },
        "death_attribution": {
            "total_army_deaths": total_army_deaths,
            "killed_pure_naval": killed_pure_naval,
            "killed_pure_cannon": killed_pure_cannon,
            "killed_pure_escort": killed_pure_escort,
            "killed_naval_mixed_ships": killed_naval_mixed_ships,
            "killed_mixed_naval_lethal": killed_mixed_naval_lethal,
            "killed_mixed_land_lethal": killed_mixed_land_lethal,
            "killed_pure_land": killed_pure_land,
            "naval_hp_share_loss_value": round(naval_hp_share_loss_value, 2),
            "land_hp_share_loss_value": round(land_hp_share_loss_value, 2),
            "deaths_near_decoy": deaths_near_decoy,
            "deaths_near_decoy_cannon_lethal": deaths_near_decoy_cannon_lethal,
            "deaths_near_decoy_other_naval_lethal": deaths_near_decoy_other_naval_lethal,
            "deaths_near_decoy_land_lethal": deaths_near_decoy_land_lethal,
            "deaths_near_decoy_zero_naval_dmg": deaths_near_decoy_zero_naval_dmg,
            "naive_cannon_overcount": deaths_near_decoy - deaths_near_decoy_cannon_lethal,
        },
        "pursuit_and_recall": {
            "army_total": len(army_ids),
            "pursued_count": len(ref.pursued),
            "entered_actual_naval_range": len(ref.entered_actual_naval_range),
            "entered_coastal_zone": len(ref.entered_coastal_zone),
            "pursuit_losses": pursuit_losses,
            "pursuit_losses_pure_naval": pursuit_pure_naval,
            "pursuit_losses_mixed_naval_lethal": pursuit_mixed_naval,
            "pursuit_losses_mixed_land_lethal": pursuit_mixed_land,
            "pursuit_losses_pure_land": pursuit_pure_land,
            "non_pursuit_losses": non_pursuit_losses,
            "recalled_ordered_count": len(ref.recalled_ordered),
            "recalled_safely": recalled_safely,
            "recalled_unscathed": recalled_unscathed,
            "recalled_wounded_by_naval": recalled_wounded_naval,
            "recalled_wounded_by_mixed": recalled_wounded_mixed,
            "recalled_wounded_by_land": recalled_wounded_land,
            "failed_recall_deaths": failed_recall_deaths,
            "still_forward_alive": still_forward_alive,
            "never_pursued_alive": never_pursued_alive,
            "exposure_unit_s": round(sum(ref.in_naval_range_ticks.values()) / hz, 3),
            "recall_triggers": recall_triggers,
        },
        "no_damage": {
            "no_damage_occurred": total_army_damage == 0,
            "no_defender_damage_occurred": (
                total_army_damage
                + coastal_structure_land_dmg
                + coastal_structure_naval_dmg
                + worker_land_dmg
                + worker_naval_dmg
                == 0
            ),
            "no_naval_damage": naval_damage_total == 0,
            "surviving_zero_naval_damage": surviving_zero_naval,
            "never_entered_naval_range_alive": never_entered_nav_alive,
            "entered_range_zero_naval_damage_alive": entered_range_zero_nav_alive,
            "naval_misses": naval_misses,
            "dodged_cannon_shots": cannon_misses,
        },
        "opportunity_cost": {
            "away_from_post_unit_s": round(sum(ref.away_ticks.values()) / hz, 3),
            "inland_post_vacated_s": round(ref.inland_vacated_ticks / hz, 3),
            "coastal_structure_damage": coastal_structure_land_dmg + coastal_structure_naval_dmg,
            "coastal_structure_land_damage": coastal_structure_land_dmg,
            "coastal_structure_naval_damage": coastal_structure_naval_dmg,
            "coastal_structure_lost": int(camp_id not in w.units),
            "defender_worker_lost": int(villager_id not in w.units),
            "worker_land_damage": worker_land_dmg,
            "worker_naval_damage": worker_naval_dmg,
            "wood_delivered": wood_delivered,
            "decoy_survived": decoy_survived,
            "decoy_killed_on_land": decoy_killed_on_land,
            "decoy_uncontested_s": round(ref.decoy_uncontested_ticks / hz, 3),
            "attacker_committed_value": meta["attacker_committed_value"],
            "naval_fleet_value": meta["naval_fleet_value"],
            "naval_fleet_committed_unit_s": round(ref.naval_fleet_unit_ticks / hz, 3),
            "attacker_lost_value": attacker_lost_value,
            "defender_lost_value": defender_lost_value,
            "net_resource_trade": defender_lost_value - attacker_lost_value,
        },
        "receipts": {
            "accepted": ref.receipts_accepted,
            "rejected": ref.receipts_rejected,
            "rejected_reasons": dict(sorted(ref.receipt_reasons.items())),
            "prefix_accepted": prefix_receipts["accepted"],
            "prefix_rejected": prefix_receipts["rejected"],
            "prefix_rejected_reasons": dict(sorted(prefix_receipts["rejected_reasons"].items())),
        },
    }


# ---- Shared Prefix & Paired Branch Execution ----


def prepare_prefix(cfg: TrialConfig, *, rules: Rules | None = None):
    """Run the shared actual boarding -> sailing -> unloading prefix and freeze it."""
    w, layout, meta = build_world(cfg, rules=rules)
    every = w.ticks(cfg.interval_s)
    prefix_ticks = w.ticks(cfg.prefix_limit_s)
    off_policies = {
        seat: OffensePolicy(w.rules, layout, expected_party=len(cfg.decoy_kinds))
        for seat in cfg.offense_seats
    }
    def_policies = {
        seat: DefensePolicy(w.rules, layout, "hold")
        for seat in cfg.defense_seats
    }
    prefix_accepted = 0
    prefix_rejected = 0
    prefix_reasons: Counter = Counter()

    transport_id = meta["transport_id"]
    decoy_ids = set(meta["decoy_ids"])

    for step_idx in range(prefix_ticks):
        if w.outcome is not None:
            break
        if step_idx % every == 0:
            intents = {}
            for seat in sorted(w.players):
                if w.players[seat].defeated:
                    continue
                view = w.observe(seat)
                policy = off_policies[seat] if seat in off_policies else def_policies[seat]
                orders = _filter_orders(policy, view)
                if orders:
                    intents[seat] = orders
            if intents:
                receipts = w.issue(intents)
                for _, _, reason in receipts:
                    if reason:
                        prefix_rejected += 1
                        prefix_reasons[reason] += 1
                    else:
                        prefix_accepted += 1
        w.step()

        unloaded_now = sum(1 for e in w.events if e["event"] == "unloaded" and e["actor"] in decoy_ids)
        unload_rej_now = sum(
            1 for e in w.events
            if e["event"] == "rejected" and e["actor"] == transport_id and e["verb"] == "unload"
        )
        if unloaded_now == len(decoy_ids):
            break
        if transport_id not in w.units:
            break
        if unload_rej_now >= 2:
            break

    audit(w)
    prefix_receipts = {
        "accepted": prefix_accepted,
        "rejected": prefix_rejected,
        "rejected_reasons": dict(prefix_reasons),
    }
    return w.snapshot(), layout, meta, prefix_receipts


def run_branch(
    prefix: World,
    cfg: TrialConfig,
    layout: CoastLayout,
    meta: dict,
    prefix_receipts: dict,
    arm: str,
) -> dict:
    """Fork an independent branch from the frozen post-prefix snapshot for one defense arm."""
    if arm not in ARMS:
        raise ValueError(f"unknown defense arm: {arm!r}")
    before = prefix.checksum()
    w = prefix.fork()
    if w.checksum() != before:
        raise AssertionError("forked branch diverged from frozen prefix")

    every = w.ticks(cfg.interval_s)
    window_ticks = w.ticks(cfg.window_s)
    off_policies = {
        seat: OffensePolicy(w.rules, layout, expected_party=len(cfg.decoy_kinds))
        for seat in cfg.offense_seats
    }
    # Synchronize offense phase purely from each seat's own public View at branch start.
    for seat, pol in off_policies.items():
        v = w.observe(seat)
        if any(
            not u.inside and w.rules.types[u.kind].medium == "land"
            and not w.rules.types[u.kind].footprint and u.pos[1] < layout.water_y
            for u in v.own
        ):
            pol.phase = "landed"
        elif any(w.rules.types[u.kind].transport and u.capacity_used > 0 for u in v.own):
            pol.phase = "sail"

    def_policies = {
        seat: DefensePolicy(w.rules, layout, arm)
        for seat in cfg.defense_seats
    }
    ref = Referee(cfg, layout, meta, start_tick=prefix.tick)
    ref.sample(w)

    for step_idx in range(window_ticks):
        if w.outcome is not None:
            break
        if step_idx % every == 0:
            intents = {}
            for seat in sorted(w.players):
                if w.players[seat].defeated:
                    continue
                view = w.observe(seat)
                policy = off_policies[seat] if seat in off_policies else def_policies[seat]
                orders = _filter_orders(policy, view)
                if orders:
                    intents[seat] = orders
            if intents:
                receipts = w.issue(intents)
                ref.record_receipts(receipts, intents)
        w.step()
        ref.sample(w)

    audit(w)
    if prefix.checksum() != before:
        raise AssertionError("branch mutated frozen prefix snapshot")

    metrics = _attribute(w, prefix, cfg, layout, meta, ref, prefix_receipts, def_policies)
    return {
        "schema": SCHEMA,
        "case": cfg.case,
        "arm": arm,
        "seed": cfg.seed,
        "reverse": cfg.reverse,
        "offense_seats": list(cfg.offense_seats),
        "defense_seats": list(cfg.defense_seats),
        "map": [cfg.width, cfg.height, cfg.water_y],
        "prefix_tick": prefix.tick,
        "prefix_s": round(prefix.time, 3),
        "end_s": round(w.time, 3),
        "initial_checksum": before,
        "final_checksum": w.checksum(),
        "trace_sha256": digest(w.events),
        "metrics": metrics,
    }


def run_branches(cfg: TrialConfig, *, rules: Rules | None = None, arms: tuple[str, ...] = ARMS) -> list[dict]:
    """Run all requested stop-chase/recall arms from the exact same frozen prefix."""
    prefix, layout, meta, prefix_receipts = prepare_prefix(cfg, rules=rules)
    before = prefix.checksum()
    rows = [run_branch(prefix, cfg, layout, meta, prefix_receipts, arm) for arm in arms]
    if prefix.checksum() != before:
        raise AssertionError("prefix mutated across branches")
    return rows


def paired_cover_comparison(
    seed: int = 17,
    *,
    reverse: bool = False,
    offense_seats: tuple[int, ...] = (2,),
    defense_seats: tuple[int, ...] = (7,),
    arms: tuple[str, ...] = ARMS,
    rules: Rules | None = None,
) -> dict:
    """Run strictly paired lure_cover vs lure_nocover and verify identical defender View at landing."""
    cfg_cov = TrialConfig(
        case="lure_cover",
        seed=seed,
        reverse=reverse,
        offense_seats=offense_seats,
        defense_seats=defense_seats,
    )
    cfg_no = replace(cfg_cov, case="lure_nocover")
    pre_cov, lay_cov, meta_cov, rec_cov = prepare_prefix(cfg_cov, rules=rules)
    pre_no, lay_no, meta_no, rec_no = prepare_prefix(cfg_no, rules=rules)

    if pre_cov.tick != pre_no.tick:
        raise AssertionError(f"landing prefix tick diverged: cover={pre_cov.tick} vs nocover={pre_no.tick}")
    views_identical = all(
        pre_cov.observe(seat) == pre_no.observe(seat) for seat in defense_seats
    )
    if not views_identical:
        raise AssertionError("defender public View at landing leaked offshore fleet presence")

    cov_rows = {arm: run_branch(pre_cov, cfg_cov, lay_cov, meta_cov, rec_cov, arm) for arm in arms}
    no_rows = {arm: run_branch(pre_no, cfg_no, lay_no, meta_no, rec_no, arm) for arm in arms}
    deltas = {}
    for arm in arms:
        mc, mn = cov_rows[arm]["metrics"], no_rows[arm]["metrics"]
        deltas[arm] = {
            "delta_naval_damage": mc["fire_sources"]["naval_damage_total"] - mn["fire_sources"]["naval_damage_total"],
            "delta_land_damage": mc["fire_sources"]["land_damage_to_army"] - mn["fire_sources"]["land_damage_to_army"],
            "delta_army_deaths": mc["death_attribution"]["total_army_deaths"] - mn["death_attribution"]["total_army_deaths"],
            "delta_pure_naval_kills": mc["death_attribution"]["killed_pure_naval"] - mn["death_attribution"]["killed_pure_naval"],
            "delta_mixed_kills": (
                mc["death_attribution"]["killed_mixed_naval_lethal"]
                + mc["death_attribution"]["killed_mixed_land_lethal"]
                - mn["death_attribution"]["killed_mixed_naval_lethal"]
                - mn["death_attribution"]["killed_mixed_land_lethal"]
            ),
            "delta_recalled_safely": mc["pursuit_and_recall"]["recalled_safely"] - mn["pursuit_and_recall"]["recalled_safely"],
            "delta_net_resource_trade": mc["opportunity_cost"]["net_resource_trade"] - mn["opportunity_cost"]["net_resource_trade"],
        }
    return {
        "seed": seed,
        "reverse": reverse,
        "offense_seats": list(offense_seats),
        "defense_seats": list(defense_seats),
        "prefix_s": round(pre_cov.time, 3),
        "defender_view_identical_at_landing": views_identical,
        "cover": cov_rows,
        "nocover": no_rows,
        "deltas": deltas,
    }


# ---- Multi-Condition Multi-Seed Panel & Formatting ----


def _avg(values):
    return round(mean(values), 2) if values else None


def aggregate_rows(rows: list[dict]) -> dict:
    """Aggregate attribution metrics by (case, arm) and verify mirror pairs."""
    grouped: dict[tuple[str, str], dict[int, dict[bool, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["case"], row["arm"])
        seed = row["seed"]
        rev = row["reverse"]
        if rev in grouped[key][seed]:
            raise ValueError(f"duplicate row for {key} seed={seed} reverse={rev}")
        grouped[key][seed][rev] = row

    summary = {}
    for (case, arm), by_seed in sorted(grouped.items()):
        flat = [r for pair in by_seed.values() for r in pair.values()]
        ms = [r["metrics"] for r in flat]
        complete_pairs = [pair for pair in by_seed.values() if set(pair) == {False, True}]
        mirror_deaths_differ = sum(
            pair[False]["metrics"]["death_attribution"]["total_army_deaths"]
            != pair[True]["metrics"]["death_attribution"]["total_army_deaths"]
            for pair in complete_pairs
        )
        mirror_naval_dmg_differ = sum(
            pair[False]["metrics"]["fire_sources"]["naval_damage_total"]
            != pair[True]["metrics"]["fire_sources"]["naval_damage_total"]
            for pair in complete_pairs
        )
        transits = [m["amphibious"]["transit_s"] for m in ms if m["amphibious"]["transit_s"] is not None]
        summary[f"{case}/{arm}"] = {
            "runs": len(flat),
            "seeds": len(by_seed),
            "mirror_pairs": len(complete_pairs),
            "mirror_deaths_differ": mirror_deaths_differ,
            "mirror_naval_dmg_differ": mirror_naval_dmg_differ,
            "landing_succeeded": sum(int(m["amphibious"]["landing_succeeded"]) for m in ms),
            "landing_failed": sum(int(m["amphibious"]["landing_failed"]) for m in ms),
            "failure_reasons": dict(sorted(Counter(m["amphibious"]["failure_reason"] for m in ms).items())),
            "mean_transit_s": [_avg(transits), len(transits)],
            "mean_cannon_dmg": _avg([m["fire_sources"]["naval_cannon_damage"] for m in ms]),
            "mean_escort_dmg": _avg([m["fire_sources"]["naval_escort_damage"] for m in ms]),
            "mean_naval_dmg": _avg([m["fire_sources"]["naval_damage_total"] for m in ms]),
            "mean_land_dmg": _avg([m["fire_sources"]["land_damage_to_army"] for m in ms]),
            "mean_naval_shots": _avg([m["fire_sources"]["naval_shots_released"] for m in ms]),
            "mean_naval_misses": _avg([m["fire_sources"]["naval_misses"] for m in ms]),
            "mean_deaths": _avg([m["death_attribution"]["total_army_deaths"] for m in ms]),
            "mean_pure_naval_kills": _avg([m["death_attribution"]["killed_pure_naval"] for m in ms]),
            "mean_mixed_naval_kills": _avg([m["death_attribution"]["killed_mixed_naval_lethal"] for m in ms]),
            "mean_mixed_land_kills": _avg([m["death_attribution"]["killed_mixed_land_lethal"] for m in ms]),
            "mean_pure_land_kills": _avg([m["death_attribution"]["killed_pure_land"] for m in ms]),
            "mean_naive_overcount": _avg([m["death_attribution"]["naive_cannon_overcount"] for m in ms]),
            "mean_pursued": _avg([m["pursuit_and_recall"]["pursued_count"] for m in ms]),
            "mean_entered_naval": _avg([m["pursuit_and_recall"]["entered_actual_naval_range"] for m in ms]),
            "mean_recalled_safely": _avg([m["pursuit_and_recall"]["recalled_safely"] for m in ms]),
            "mean_entered_zero_nav_dmg": _avg([m["no_damage"]["entered_range_zero_naval_damage_alive"] for m in ms]),
            "no_naval_damage_runs": sum(int(m["no_damage"]["no_naval_damage"]) for m in ms),
            "mean_away_unit_s": _avg([m["opportunity_cost"]["away_from_post_unit_s"] for m in ms]),
            "mean_camp_dmg": _avg([m["opportunity_cost"]["coastal_structure_damage"] for m in ms]),
            "mean_wood_delivered": _avg([m["opportunity_cost"]["wood_delivered"] for m in ms]),
            "mean_decoy_survived": _avg([m["opportunity_cost"]["decoy_survived"] for m in ms]),
            "mean_net_trade": _avg([m["opportunity_cost"]["net_resource_trade"] for m in ms]),
            "total_rejected_orders": sum(
                m["receipts"]["rejected"] + m["receipts"]["prefix_rejected"] for m in ms
            ),
        }
    return summary


def run_panel(
    *,
    seeds: tuple[int, ...] = PANEL_SEEDS,
    mirrors: tuple[bool, ...] = (False, True),
    cases: tuple[str, ...] = CASES,
    arms: tuple[str, ...] = ARMS,
    include_teams: bool = True,
    rules: Rules | None = None,
) -> dict:
    """Run a bounded multi-condition, multi-seed, mirrored verification panel (single-process)."""
    rules = rules or Rules.load()
    rows = []
    cached_prefixes = {}
    for case in cases:
        case_arms = ("hold", "chase_shore") if case in ("landing_sunk", "landing_blocked") else arms
        for seed in seeds:
            for rev in mirrors:
                cfg = TrialConfig(case=case, seed=seed, reverse=rev)
                prefix, layout, meta, prefix_receipts = prepare_prefix(cfg, rules=rules)
                if case in ("lure_cover", "lure_nocover"):
                    cached_prefixes[(case, seed, rev)] = (prefix, cfg.defense_seats)
                before = prefix.checksum()
                for arm in case_arms:
                    rows.append(run_branch(prefix, cfg, layout, meta, prefix_receipts, arm))
                if prefix.checksum() != before:
                    raise AssertionError("prefix mutated across branches")

    # Paired view-isolation check across seeds for lure_cover vs lure_nocover (reuses frozen prefixes)
    view_checks = []
    if "lure_cover" in cases and "lure_nocover" in cases:
        for seed in seeds:
            for rev in mirrors:
                pc, seats = cached_prefixes[("lure_cover", seed, rev)]
                pn, _ = cached_prefixes[("lure_nocover", seed, rev)]
                view_checks.append(
                    pc.tick == pn.tick and all(pc.observe(s) == pn.observe(s) for s in seats)
                )

    # Team symmetry & asymmetric team verification slice (1v1, 2v1, 1v2) on first two seeds
    team_rows = []
    if include_teams:
        team_configs = (
            ("1v1", (2,), (7,)),
            ("2v1", (2, 5), (7,)),
            ("1v2", (2,), (7, 11)),
        )
        for label, off, dfn in team_configs:
            for seed in seeds[:2]:
                for rev in mirrors:
                    for case in ("lure_cover", "lure_nocover"):
                        cfg = TrialConfig(case=case, seed=seed, reverse=rev, offense_seats=off, defense_seats=dfn)
                        for row in run_branches(cfg, rules=rules, arms=("stop_mid", "recall_threat", "chase_shore")):
                            team_rows.append(dict(row, team_layout=label))

    return {
        "schema": SCHEMA,
        "rules_fingerprint": rules.fingerprint,
        "map": [DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_WATER_Y],
        "seeds": list(seeds),
        "mirrors": list(mirrors),
        "total_runs": len(rows),
        "paired_defender_view_checks_passed": all(view_checks),
        "paired_defender_view_checks_count": len(view_checks),
        "runs_sha256": digest(rows),
        "table": aggregate_rows(rows),
        "team_slice_runs": len(team_rows),
        "team_slice": _summarize_team_slice(team_rows),
    }


def _summarize_team_slice(team_rows: list[dict]) -> dict:
    buckets = defaultdict(list)
    for row in team_rows:
        buckets[f"{row['team_layout']}/{row['case']}/{row['arm']}"].append(row["metrics"])
    out = {}
    for key, ms in sorted(buckets.items()):
        out[key] = {
            "runs": len(ms),
            "mean_naval_dmg": _avg([m["fire_sources"]["naval_damage_total"] for m in ms]),
            "mean_land_dmg": _avg([m["fire_sources"]["land_damage_to_army"] for m in ms]),
            "mean_deaths": _avg([m["death_attribution"]["total_army_deaths"] for m in ms]),
            "mean_pure_naval_kills": _avg([m["death_attribution"]["killed_pure_naval"] for m in ms]),
            "mean_pure_land_kills": _avg([m["death_attribution"]["killed_pure_land"] for m in ms]),
            "mean_recalled_safely": _avg([m["pursuit_and_recall"]["recalled_safely"] for m in ms]),
            "total_rejected": sum(m["receipts"]["rejected"] + m["receipts"]["prefix_rejected"] for m in ms),
        }
    return out


def format_markdown_table(panel: dict) -> str:
    """Render the aggregated multi-condition multi-seed verification table in Markdown."""
    header = (
        "| 条件 / 策略 | 局数 | 登陆成功/失败 | 舰炮伤 | 护航舰伤 | 陆上伤 | 海军未命中 | "
        "阵亡(纯海/混海终/混陆终/纯陆) | 朴素炮舰误归因 | 追击/进舰界/安全撤回 | "
        "离岗(人·秒) | 伐木场伤 | 交付木材 | 净资源差 | 镜像差异(亡/海伤) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for key, row in panel["table"].items():
        deaths_str = (
            f"{row['mean_deaths']:.2f} "
            f"({row['mean_pure_naval_kills']:.2f}/{row['mean_mixed_naval_kills']:.2f}/"
            f"{row['mean_mixed_land_kills']:.2f}/{row['mean_pure_land_kills']:.2f})"
        )
        pursuit_str = (
            f"{row['mean_pursued']:.2f}/{row['mean_entered_naval']:.2f}/{row['mean_recalled_safely']:.2f}"
        )
        lines.append(
            f"| `{key}` | {row['runs']} | {row['landing_succeeded']}/{row['landing_failed']} | "
            f"{row['mean_cannon_dmg']:.2f} | {row['mean_escort_dmg']:.2f} | {row['mean_land_dmg']:.2f} | "
            f"{row['mean_naval_misses']:.2f} | {deaths_str} | {row['mean_naive_overcount']:.2f} | "
            f"{pursuit_str} | {row['mean_away_unit_s']:.2f} | {row['mean_camp_dmg']:.2f} | "
            f"{row['mean_wood_delivered']:.2f} | {row['mean_net_trade']:.2f} | "
            f"{row['mirror_deaths_differ']}/{row['mirror_naval_dmg_differ']} |"
        )
    return "\n".join(lines)


def _parse_seats(text: str) -> tuple[int, ...]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("seat list cannot be empty")
    return tuple(int(p) for p in parts)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("single", "pair", "quick", "panel"), default="quick")
    cli.add_argument("--case", choices=CASES, default="lure_cover")
    cli.add_argument("--arm", choices=ARMS, help="run only one arm in --mode single")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--seeds", type=str, help="comma-separated seeds for --mode panel")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--offense", type=str, default="2", help="comma-separated offense seat IDs")
    cli.add_argument("--defense", type=str, default="7", help="comma-separated defense seat IDs")
    cli.add_argument("--rules", type=Path, help="optional sim.rules.v1 JSON path")
    cli.add_argument("--format", choices=("json", "markdown"), default="json")
    cli.add_argument("--output", type=Path, help="optional new JSON output path (must not exist)")
    args = cli.parse_args(argv)

    try:
        rules = Rules.load(args.rules)
        offense = _parse_seats(args.offense)
        defense = _parse_seats(args.defense)
        if args.mode == "single":
            cfg = TrialConfig(
                case=args.case,
                seed=args.seed,
                reverse=args.reverse,
                offense_seats=offense,
                defense_seats=defense,
            )
            arms = (args.arm,) if args.arm else ARMS
            payload = {"config": asdict(cfg), "branches": run_branches(cfg, rules=rules, arms=arms)}
        elif args.mode == "pair":
            payload = paired_cover_comparison(
                seed=args.seed,
                reverse=args.reverse,
                offense_seats=offense,
                defense_seats=defense,
                rules=rules,
            )
        elif args.mode == "quick":
            payload = run_panel(seeds=(17, 29), mirrors=(False, True), include_teams=False, rules=rules)
        else:
            seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip()) if args.seeds else PANEL_SEEDS
            payload = run_panel(seeds=seeds, mirrors=(False, True), rules=rules)

        if args.output is not None:
            if args.output.exists():
                raise FileExistsError(args.output)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8", newline="\n") as fh:
                json.dump(payload, fh, ensure_ascii=False, allow_nan=False, indent=2)
                fh.write("\n")

        if args.format == "markdown" and args.mode in ("quick", "panel"):
            print(format_markdown_table(payload))
        else:
            print(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
