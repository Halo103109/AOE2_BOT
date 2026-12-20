"""Continuous 5-stage coastal naval chain benchmark on a single World.

Stages (continuous without resetting fleets or injecting mid-run units/resources):
  1. shore_lure: Defender lures Attacker vanguard into coastal castle fire range.
  2. channel_contest: Defender builds fleet from real economy and seizes the sea channel.
  3. port_blockade: Defender physically seals Attacker's 2-berth cove dock, stalling
     completed ships (job.ticks == 0) in the dock queue.
  4. release_or_switch: Attacker either breaks the blockade with eastern relief ships
     (unblock) or constructs a secondary dock at an alternate cove (port_switch).
  5. shore_bombard: Defender trains a cannon_galleon and bombards Attacker shore targets.

Uses only public sim/ interfaces and Python 3.11+ standard library. All parameters are
uncalibrated offline research proxies; outcomes are not live-game strength claims.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import dist, floor, hypot
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import NamedTemporaryFile

from sim import Order, Rules, Slot, View, World
from sim.accounting import summarize as audit_accounting
from sim.combat import separation
from sim.dropoff import adjacent_berths
from sim.economy import audit as audit_economy, upgraded
from sim.map import Grid
from sim.rules import RESOURCES, digest, integer, number
from sim.run import report

SCHEMA = "coast_chain.v1"
WIDTH = 72
HEIGHT = 36
COAST_Y = 14
DEFAULT_HZ = 4
DEFAULT_LIMIT_S = 250.0
DEFAULT_INTERVAL_S = 1.0
DEFAULT_EXIT_RADIUS = 5.5
DEFAULT_SURVIVAL_S = 20.0
DEFAULT_SEEDS = (29, 41, 53, 67, 79)

VARIANTS = (
    "baseline",
    "port_switch",
    "no_fort",
    "no_blockade",
    "no_bombard",
    "no_alt_cove",
)
SHARED_SNAPSHOT_VARIANTS = ("baseline", "port_switch", "no_blockade", "no_bombard")
CORE_VARIANTS = ("baseline", "port_switch", "no_fort", "no_blockade", "no_bombard")
STAGE_NAMES = (
    "shore_lure",
    "channel_contest",
    "port_blockade",
    "release_or_switch",
    "shore_bombard",
)


@dataclass(frozen=True)
class ChainConfig:
    """Declarative configuration for a continuous coastal chain run."""

    variant: str = "baseline"
    seed: int = 41
    reverse: bool = False
    hz: int = DEFAULT_HZ
    limit_s: float = DEFAULT_LIMIT_S
    interval_s: float = DEFAULT_INTERVAL_S
    defender: int = 7
    attacker: int = 2
    exit_radius: float = DEFAULT_EXIT_RADIUS
    survival_s: float = DEFAULT_SURVIVAL_S

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}; expected one of {VARIANTS}")
        if type(self.reverse) is not bool:
            raise ValueError("reverse must be a boolean")
        integer(self.seed)
        integer(self.hz, 1)
        number(self.limit_s, 1.0)
        number(self.interval_s, 0.25)
        if abs(round(self.interval_s * self.hz) / self.hz - self.interval_s) > 1e-8:
            raise ValueError("interval_s must align with hz ticks")
        d_id = integer(self.defender, 1)
        a_id = integer(self.attacker, 1)
        if d_id == a_id:
            raise ValueError("defender and attacker seat IDs must be distinct")
        number(self.exit_radius, 1.0)
        number(self.survival_s, 1.0)

    @property
    def has_fort(self) -> bool:
        return self.variant != "no_fort"

    @property
    def alt_cove_open(self) -> bool:
        return self.variant != "no_alt_cove"

    @property
    def defender_doctrine(self) -> str:
        if self.variant == "no_blockade":
            return "hold_channel"
        if self.variant == "no_bombard":
            return "no_bombard"
        return "full_chain"

    @property
    def attacker_doctrine(self) -> str:
        if self.variant in ("port_switch", "no_alt_cove"):
            return "port_switch"
        return "unblock"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CoastMap:
    """Public terrain and agreed operational waypoints. Contains no hidden enemy data."""

    rows: tuple[str, ...]
    reverse: bool

    def pt(self, x: float, y: float) -> tuple[float, float]:
        return (round(WIDTH - x, 6) if self.reverse else round(x, 6), round(y, 6))

    @property
    def width(self) -> int:
        return WIDTH

    @property
    def height(self) -> int:
        return HEIGHT

    @property
    def fort_pos(self) -> tuple[float, float]:
        return self.pt(22.0, 12.0)

    @property
    def lure_rally(self) -> tuple[float, float]:
        return self.pt(22.5, 17.5)

    @property
    def defender_dock(self) -> tuple[float, float]:
        return self.pt(10.5, 15.5)

    @property
    def defender_muster(self) -> tuple[float, float]:
        return self.pt(20.5, 19.5)

    @property
    def channel_center(self) -> tuple[float, float]:
        return self.pt(36.5, 22.5)

    @property
    def attacker_dock(self) -> tuple[float, float]:
        return self.pt(50.5, 15.5)

    @property
    def attacker_harbor_berths(self) -> tuple[tuple[float, float], tuple[float, float]]:
        # Exact centers of the two cardinal water berths outside the cove dock.
        return (self.pt(50.5, 17.5), self.pt(51.5, 17.5))

    @property
    def blockade_screen(self) -> tuple[float, float]:
        return self.pt(50.5, 19.5)

    @property
    def attacker_harbor_mouth(self) -> tuple[float, float]:
        return self.pt(50.5, 18.0)

    @property
    def bombard_station(self) -> tuple[float, float]:
        return self.pt(41.5, 22.5)

    @property
    def bombard_screen(self) -> tuple[float, float]:
        return self.pt(43.5, 21.5)

    @property
    def attacker_relief_anchor(self) -> tuple[float, float]:
        return self.pt(66.5, 31.5)

    @property
    def attacker_alt_exit(self) -> tuple[float, float]:
        return self.pt(64.5, 24.5)

    def alt_dock_site(self) -> tuple[float, float] | None:
        """Discover alternate dock feasibility strictly from public terrain."""
        for raw_x in (64.5, 65.5, 63.5):
            site = self.pt(raw_x, COAST_Y + 1.5)
            cells = Grid.footprint(site, 3)
            if (
                all(0 <= cx < WIDTH and 0 <= cy < HEIGHT and self.rows[cy][cx] == "~" for cx, cy in cells)
                and any(cy > 0 and self.rows[cy - 1][cx] == "." for cx, cy in cells)
            ):
                return site
        return None


def _build_map(reverse: bool, *, alt_cove_open: bool = True) -> CoastMap:
    canvas = [["."] * WIDTH if y < COAST_Y else ["~"] * WIDTH for y in range(HEIGHT)]
    # Natural narrow harbor cove around Attacker's primary dock (50.5, 15.5):
    # Dock occupies x=49..51, y=14..16. Headlands at x=48 and x=52 (y=14..16)
    # plus a western reef at (49, 17) leave exactly two cardinal water berths:
    # (50, 17) and (51, 17).
    for y in (14, 15, 16):
        canvas[y][48] = "."
        canvas[y][52] = "."
    canvas[17][49] = "#"
    if not alt_cove_open:
        # Cliff line blocking shoreline access in the eastern alternate cove.
        for x in range(60, WIDTH):
            canvas[COAST_Y - 1][x] = "#"
    rows = ["".join(row) for row in canvas]
    if reverse:
        rows = [row[::-1] for row in rows]
    return CoastMap(tuple(rows), reverse)


def _check_rules(rules: Rules) -> None:
    required = (
        "villager",
        "galley",
        "fire_ship",
        "cannon_galleon",
        "dock",
        "town_center",
        "house",
        "castle",
        "tower",
    )
    for kind in required:
        if kind not in rules.types:
            raise ValueError(f"rules missing required type: {kind}")
    if rules.types["dock"].footprint != 3 or rules.types["castle"].footprint != 4:
        raise ValueError("layout requires 3x3 dock and 4x4 castle footprints")
    for ship in ("galley", "fire_ship", "cannon_galleon"):
        spec = rules.types[ship]
        if spec.medium != "water" or (spec.producer != "dock" and "dock" not in spec.producers):
            raise ValueError(f"{ship} must be a dock-trainable water unit")


def setup_world(cfg: ChainConfig, *, rules: Rules | None = None) -> tuple[World, CoastMap]:
    """Create the initial World and public CoastMap for a continuous coastal chain run."""
    rules = Rules.load() if rules is None else rules
    _check_rules(rules)
    coast = _build_map(cfg.reverse, alt_cove_open=cfg.alt_cove_open)
    def_facing = -1 if cfg.reverse else 1
    att_facing = -def_facing

    slots = sorted(
        (
            Slot(cfg.defender, team=2, age=4, facing=def_facing, stock=(0, 360, 170, 0)),
            Slot(cfg.attacker, team=1, age=4, facing=att_facing, stock=(0, 380, 140, 0)),
        ),
        key=lambda s: s.id,
    )
    w = World(
        Grid(coast.rows),
        slots,
        seed=cfg.seed,
        rules=rules,
        hz=cfg.hz,
        limit_s=cfg.limit_s,
        victory="sandbox",
    )

    rng = Random(f"coast_chain/v1/{cfg.seed}")

    def jitter(x: float, y: float, dx: float = 0.35, dy: float = 0.35) -> tuple[float, float]:
        return coast.pt(x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy))

    # --- Defender west coast (structures, real economy, initial fleet) ---
    if cfg.has_fort:
        w.spawn(cfg.defender, "castle", coast.fort_pos)
    w.spawn(cfg.defender, "dock", coast.defender_dock)
    w.spawn(cfg.defender, "town_center", coast.pt(10.0, 7.0))
    for hx, hy in ((5.0, 5.0), (5.0, 8.0), (15.0, 5.0)):
        w.spawn(cfg.defender, "house", coast.pt(hx, hy))
    w.resource("wood", coast.pt(7.5, 10.5), 2200)
    w.resource("gold", coast.pt(12.5, 10.5), 2200)
    for vx, vy in ((8.5, 9.5), (9.5, 9.5), (11.5, 9.5), (12.5, 9.5)):
        w.spawn(cfg.defender, "villager", coast.pt(vx, vy))

    # Defender starting ships: 1 forward bait galley + 2 western escorts.
    w.spawn(cfg.defender, "galley", jitter(31.5, 18.5, 0.25, 0.25))
    w.spawn(cfg.defender, "galley", jitter(14.5, 18.5, 0.25, 0.25))
    w.spawn(cfg.defender, "galley", jitter(14.5, 20.5, 0.25, 0.25))

    # --- Attacker east coast (cove harbor, coastal targets, economy, initial fleet) ---
    w.spawn(cfg.attacker, "dock", coast.attacker_dock)
    w.spawn(cfg.attacker, "town_center", coast.pt(58.0, 8.0))
    # Coastal shore targets exposed to cannon_galleon standoff bombardment (reach 13),
    # while tower (42, 12) stays outside reach 8 of the harbor mouth (50.5, 17.5).
    w.spawn(cfg.attacker, "tower", coast.pt(42.0, 12.0))
    for hx, hy in ((45.0, 12.0), (39.0, 12.0), (56.0, 5.0)):
        w.spawn(cfg.attacker, "house", coast.pt(hx, hy))
    w.resource("wood", coast.pt(55.5, 10.5), 2200)
    w.resource("gold", coast.pt(60.5, 10.5), 2200)
    for vx, vy in ((55.5, 9.5), (56.5, 10.5), (57.5, 10.5), (59.5, 10.5)):
        w.spawn(cfg.attacker, "villager", coast.pt(vx, vy))

    # Attacker vanguard (3 galleys) within sight of Defender bait galley at t=0.
    for rx, ry in ((37.5, 18.5), (38.5, 19.5), (37.5, 20.5)):
        w.spawn(cfg.attacker, "galley", jitter(rx, ry, 0.30, 0.30))
    # Eastern close-quarters relief squadron (2 fire_ships) stationed far southeast.
    w.spawn(cfg.attacker, "fire_ship", jitter(66.5, 31.5, 0.25, 0.25))
    w.spawn(cfg.attacker, "fire_ship", jitter(67.5, 31.5, 0.25, 0.25))

    return w, coast


def _can_pay(stock, cost) -> bool:
    return all(have >= need for have, need in zip(stock, cost))


def _pay_local(stock: list[int], cost) -> None:
    for i in range(4):
        stock[i] -= cost[i]


def _hostiles(view: View):
    allies = set(view.allies)
    return [c for c in view.visible if c.owner not in allies]


def _emit(orders: dict[int, Order], u, verb: str, target: int = 0, point=None, item: str = "") -> None:
    order = Order(u.id, verb, target, point, item)
    if verb in ("train", "build", "cancel") or order != u.order:
        orders[u.id] = order


def _gather_workers(view: View, orders: dict[int, Order], *, skip_id: int | None = None, gold_mod: int = 2) -> None:
    workers = sorted((u for u in view.own if u.kind == "villager" and not u.inside), key=lambda u: u.id)
    for idx, wkr in enumerate(workers):
        if wkr.id == skip_id or wkr.order.verb != "idle":
            continue
        wanted = "gold" if idx % gold_mod == gold_mod - 1 else "wood"
        nodes = [
            (dist(wkr.pos, pos), nid)
            for nid, kind, pos, amount, medium, _ in view.resources
            if kind == wanted and medium == "land" and amount > 0
        ]
        if not nodes:
            nodes = [
                (dist(wkr.pos, pos), nid)
                for nid, kind, pos, amount, medium, _ in view.resources
                if kind in ("wood", "gold") and medium == "land" and amount > 0
            ]
        if nodes:
            _emit(orders, wkr, "gather", target=min(nodes)[1])


class DefenderPolicy:
    """View-isolated Defender controller: shore lure -> fleet build -> channel -> seal -> bombard."""

    def __init__(self, coast: CoastMap, rules: Rules, doctrine: str):
        self.coast = coast
        self.rules = rules
        self.doctrine = doctrine
        self.galleys_queued = 0
        self.cannons_queued = 0
        self.lure_ship_id: int | None = None
        self.channel_pushed = False
        self.channel_cleared_ticks = 0
        self.blockade_pushed = False
        self.berth_holders: dict[int, int] = {}

    def __call__(self, view: View) -> tuple[Order, ...]:
        orders: dict[int, Order] = {}
        types = self.rules.types
        hostiles = _hostiles(view)
        t = view.tick / view.hz

        _gather_workers(view, orders, gold_mod=2)

        # Keep coastal castle on guard when present (discovered only via view.own).
        forts = [u for u in view.own if u.kind == "castle" and u.finished]
        for fort in forts:
            _emit(orders, fort, "guard")

        # --- Dock production: 2 galleys, then 1 cannon_galleon (unless no_bombard) ---
        stock = list(view.stock)
        reserved = sum(types[item].pop for u in view.own for item in u.queue if item in types)
        used_pop = view.pop + reserved
        docks = sorted((u for u in view.own if u.kind == "dock" and u.finished), key=lambda u: u.id)
        for dock in docks:
            if dock.queue:
                continue
            item = None
            if self.galleys_queued < 2:
                item = "galley"
            elif self.doctrine != "no_bombard" and self.cannons_queued < 1:
                item = "cannon_galleon"
            elif self.doctrine == "no_bombard" and self.galleys_queued < 3:
                item = "galley"
            if item is None:
                continue
            spec = types[item]
            if used_pop + spec.pop <= view.limit and _can_pay(stock, spec.cost):
                _emit(orders, dock, "train", item=item)
                _pay_local(stock, spec.cost)
                used_pop += spec.pop
                if item == "galley":
                    self.galleys_queued += 1
                else:
                    self.cannons_queued += 1

        galleys = sorted((u for u in view.own if u.kind == "galley" and not u.inside), key=lambda u: u.id)
        cannons = sorted((u for u in view.own if u.kind == "cannon_galleon" and not u.inside), key=lambda u: u.id)

        if self.lure_ship_id is None and galleys:
            # The forwardmost galley near the channel acts as the initial shore lure.
            self.lure_ship_id = min(galleys, key=lambda u: dist(u.pos, self.coast.channel_center)).id

        enemy_ships = [
            e for e in hostiles if types[e.kind].medium == "water" and not types[e.kind].footprint
        ]
        enemy_structures = [
            e for e in hostiles if types[e.kind].footprint and types[e.kind].medium == "land"
        ]

        # Decide fleet campaign progression strictly from own fleet strength and visible hostiles.
        if not self.channel_pushed:
            if len(galleys) >= 3 and (t >= 34.0 or (len(galleys) >= 4 and t >= 20.0)):
                self.channel_pushed = True

        if self.channel_pushed and not self.blockade_pushed:
            in_channel = [u for u in galleys if dist(u.pos, self.coast.channel_center) <= 7.0]
            channel_foes = [e for e in enemy_ships if dist(e.pos, self.coast.channel_center) <= 10.0]
            if len(in_channel) >= 2 and not channel_foes:
                self.channel_cleared_ticks += 1
            else:
                self.channel_cleared_ticks = 0
            if self.doctrine != "hold_channel" and self.channel_cleared_ticks >= 2:
                self.blockade_pushed = True

        # --- Stage 1: Lure under fort before channel push ---
        if not self.channel_pushed:
            for ship in galleys:
                if ship.id == self.lure_ship_id:
                    if dist(ship.pos, self.coast.lure_rally) > 1.0:
                        _emit(orders, ship, "move", point=self.coast.lure_rally)
                    else:
                        near = [e for e in enemy_ships if dist(ship.pos, e.pos) <= 6.5]
                        if near:
                            target = min(near, key=lambda e: (dist(ship.pos, e.pos), e.hp, e.id))
                            _emit(orders, ship, "attack", target=target.id)
                        else:
                            _emit(orders, ship, "guard")
                else:
                    near = [e for e in enemy_ships if dist(ship.pos, e.pos) <= 7.5]
                    if near:
                        target = min(near, key=lambda e: (dist(ship.pos, e.pos), e.hp, e.id))
                        _emit(orders, ship, "attack", target=target.id)
                    elif dist(ship.pos, self.coast.defender_muster) > 2.2:
                        _emit(orders, ship, "move", point=self.coast.defender_muster)
                    else:
                        _emit(orders, ship, "guard")

        # --- Stage 2: Channel push & contest ---
        elif not self.blockade_pushed:
            for ship in galleys:
                near = [e for e in enemy_ships if dist(ship.pos, e.pos) <= 9.0]
                if near:
                    target = min(near, key=lambda e: (dist(ship.pos, e.pos), e.hp, e.id))
                    _emit(orders, ship, "attack", target=target.id)
                elif dist(ship.pos, self.coast.channel_center) > 2.5:
                    _emit(orders, ship, "assault", point=self.coast.channel_center)
                else:
                    _emit(orders, ship, "guard")

        # --- Stage 3: Physical harbor exit seal (occupy both cardinal water berths) ---
        else:
            berths = self.coast.attacker_harbor_berths
            live_ids = {u.id for u in galleys}
            # Drop dead berth holders and assign nearest available galleys to the two exact berths.
            self.berth_holders = {b: uid for b, uid in self.berth_holders.items() if uid in live_ids}
            assigned_ids = set(self.berth_holders.values())
            for b_idx in (0, 1):
                if b_idx in self.berth_holders:
                    continue
                candidates = [u for u in galleys if u.id not in assigned_ids]
                if candidates:
                    chosen = min(candidates, key=lambda u: (dist(u.pos, berths[b_idx]), u.id))
                    self.berth_holders[b_idx] = chosen.id
                    assigned_ids.add(chosen.id)

            holder_to_berth = {uid: berths[b_idx] for b_idx, uid in self.berth_holders.items()}
            for ship in galleys:
                if ship.id in holder_to_berth:
                    target_berth = holder_to_berth[ship.id]
                    if dist(ship.pos, target_berth) > 0.12:
                        _emit(orders, ship, "move", point=target_berth)
                    else:
                        # Hold exact berth tile on guard so ships stay physically blocking the mouth
                        # while firing back at any enemy entering weapon range.
                        _emit(orders, ship, "guard")
                else:
                    # Extra galleys screen the cannon_galleon or back up the harbor mouth.
                    screen_pt = self.coast.bombard_screen if cannons else self.coast.blockade_screen
                    near = [e for e in enemy_ships if dist(ship.pos, e.pos) <= 8.0]
                    if near:
                        target = min(near, key=lambda e: (dist(ship.pos, e.pos), e.hp, e.id))
                        _emit(orders, ship, "attack", target=target.id)
                    elif dist(ship.pos, screen_pt) > 2.0:
                        _emit(orders, ship, "assault", point=screen_pt)
                    else:
                        _emit(orders, ship, "guard")

        # --- Stage 5: Cannon galleon coastal bombardment ---
        for cg in cannons:
            if dist(cg.pos, self.coast.bombard_station) > 1.2:
                _emit(orders, cg, "move", point=self.coast.bombard_station)
            else:
                in_range_structs = [
                    e
                    for e in enemy_structures
                    if dist(cg.pos, e.pos) <= types["cannon_galleon"].reach + 2.0
                ]
                if in_range_structs:
                    target = min(
                        in_range_structs,
                        key=lambda e: (e.kind != "tower", dist(cg.pos, e.pos), e.hp, e.id),
                    )
                    _emit(orders, cg, "attack", target=target.id)
                else:
                    _emit(orders, cg, "guard")

        return tuple(orders.values())


class AttackerPolicy:
    """View-isolated Attacker controller: early raid -> harbor production -> unblock or port_switch."""

    def __init__(self, coast: CoastMap, rules: Rules, doctrine: str):
        self.coast = coast
        self.rules = rules
        self.doctrine = doctrine
        self.alt_site = coast.alt_dock_site()
        self.vanguard_ids: set[int] = set()
        self.relief_ids: set[int] = set()
        self.initialized = False
        self.blockade_seen_s: float | None = None
        self.relief_committed = False
        self.switch_active = False

    def __call__(self, view: View) -> tuple[Order, ...]:
        orders: dict[int, Order] = {}
        types = self.rules.types
        hostiles = _hostiles(view)
        t = view.tick / view.hz

        if not self.initialized:
            self.vanguard_ids = {u.id for u in view.own if u.kind == "galley" and not u.inside}
            self.relief_ids = {u.id for u in view.own if u.kind == "fire_ship" and not u.inside}
            self.initialized = True

        enemy_ships = [
            e for e in hostiles if types[e.kind].medium == "water" and not types[e.kind].footprint
        ]

        primary_dock = next(
            (u for u in view.own if u.kind == "dock" and dist(u.pos, self.coast.attacker_dock) <= 1.0),
            None,
        )
        alt_dock = None
        if self.alt_site is not None:
            alt_dock = next(
                (u for u in view.own if u.kind == "dock" and dist(u.pos, self.alt_site) <= 1.0),
                None,
            )

        # Detect harbor blockade strictly from own View: visible enemy warships near primary dock.
        harbor_blockers = [
            e for e in enemy_ships if dist(e.pos, self.coast.attacker_harbor_mouth) <= 4.5
        ]
        if harbor_blockers and primary_dock is not None and primary_dock.queue:
            if self.blockade_seen_s is None:
                self.blockade_seen_s = t
        elif not harbor_blockers and not self.relief_committed:
            self.blockade_seen_s = None

        # Trigger Stage 4 doctrine response after observing sustained blockade with queued ships.
        if self.blockade_seen_s is not None:
            if self.doctrine == "unblock" and t - self.blockade_seen_s >= 28.0:
                self.relief_committed = True
            elif self.doctrine == "port_switch" and self.alt_site is not None and t - self.blockade_seen_s >= 6.0:
                self.switch_active = True

        # --- Economy & optional alternate dock construction (port_switch) ---
        stock = list(view.stock)
        builder_id: int | None = None
        if self.switch_active and self.alt_site is not None and (alt_dock is None or not alt_dock.finished):
            workers = sorted((u for u in view.own if u.kind == "villager" and not u.inside), key=lambda u: u.id)
            if workers and (alt_dock is not None or _can_pay(stock, types["dock"].cost)):
                builder = min(workers, key=lambda u: (dist(u.pos, self.alt_site), u.id))
                builder_id = builder.id
                if alt_dock is not None:
                    _emit(orders, builder, "finish", target=alt_dock.id)
                else:
                    stand = (self.alt_site[0], COAST_Y - 0.5)
                    if dist(builder.pos, stand) > 0.6:
                        _emit(orders, builder, "move", point=stand)
                    else:
                        _emit(orders, builder, "build", point=self.alt_site, item="dock")
                        _pay_local(stock, types["dock"].cost)

        _gather_workers(view, orders, skip_id=builder_id, gold_mod=3)

        # --- Harbor shipbuilding ---
        reserved = sum(types[item].pop for u in view.own for item in u.queue if item in types)
        used_pop = view.pop + reserved
        galley_spec = types["galley"]
        # Reserve wood for alternate dock once port_switch is active and dock not yet placed.
        need_alt_wood = (
            types["dock"].cost[1]
            if (self.switch_active and self.alt_site is not None and alt_dock is None)
            else 0
        )

        # Primary dock keeps up to 2 ships queued so a physical blockade produces visible queue depth.
        # In port_switch mode, once the switch is active and an alternate cove exists, stop dumping
        # new resources into the sealed primary dock (leaving already-queued ships stalled inside)
        # so real wood/gold flows to the alternate dock and its launches.
        if primary_dock is not None and primary_dock.finished and not self.switch_active:
            desired_depth = 2 if t >= 45.0 else 1
            if (
                len(primary_dock.queue) < desired_depth
                and used_pop + galley_spec.pop <= view.limit
                and stock[1] - need_alt_wood >= galley_spec.cost[1]
                and _can_pay(stock, galley_spec.cost)
            ):
                _emit(orders, primary_dock, "train", item="galley")
                _pay_local(stock, galley_spec.cost)
                used_pop += galley_spec.pop

        # Alternate dock trains galleys once finished in port_switch.
        if alt_dock is not None and alt_dock.finished and len(alt_dock.queue) < 2:
            if used_pop + galley_spec.pop <= view.limit and _can_pay(stock, galley_spec.cost):
                _emit(orders, alt_dock, "train", item="galley")
                _pay_local(stock, galley_spec.cost)
                used_pop += galley_spec.pop

        # --- Fleet micro ---
        for u in view.own:
            if u.inside:
                continue
            if u.kind == "tower" and u.finished:
                _emit(orders, u, "guard")
                continue
            spec = types[u.kind]
            if spec.footprint or spec.medium != "water" or not spec.speed:
                continue

            if u.id in self.vanguard_ids:
                # Stage 1 vanguard pursues visible enemy ships west toward Defender's shore.
                if enemy_ships:
                    target = min(enemy_ships, key=lambda e: (dist(u.pos, e.pos), e.hp, e.id))
                    _emit(orders, u, "attack", target=target.id)
                elif dist(u.pos, self.coast.lure_rally) > 2.0:
                    _emit(orders, u, "assault", point=self.coast.lure_rally)
                else:
                    _emit(orders, u, "guard")
            elif u.id in self.relief_ids:
                # Stage 4 relief fire_ships break the blockade in unblock mode,
                # or guard the alternate exit lane in port_switch mode.
                if self.relief_committed:
                    near = [e for e in enemy_ships if dist(e.pos, self.coast.attacker_harbor_mouth) <= 10.0]
                    if near:
                        target = min(near, key=lambda e: (dist(u.pos, e.pos), e.hp, e.id))
                        _emit(orders, u, "attack", target=target.id)
                    elif dist(u.pos, self.coast.attacker_harbor_mouth) > 1.8:
                        _emit(orders, u, "assault", point=self.coast.attacker_harbor_mouth)
                    else:
                        _emit(orders, u, "guard")
                else:
                    guard_pt = self.coast.attacker_alt_exit if self.switch_active else self.coast.attacker_relief_anchor
                    near = [e for e in enemy_ships if dist(u.pos, e.pos) <= 7.0]
                    if near:
                        target = min(near, key=lambda e: (dist(u.pos, e.pos), e.hp, e.id))
                        _emit(orders, u, "attack", target=target.id)
                    elif dist(u.pos, guard_pt) > 2.0:
                        _emit(orders, u, "move", point=guard_pt)
                    else:
                        _emit(orders, u, "guard")
            else:
                # Newly trained galleys: sail out cleanly from whichever dock launched them.
                from_alt = self.alt_site is not None and dist(u.pos, self.alt_site) <= 7.0
                if from_alt:
                    rally = self.coast.attacker_alt_exit
                elif self.relief_committed or t >= 95.0:
                    rally = self.coast.pt(50.5, 25.5)
                else:
                    rally = self.coast.channel_center
                near = [e for e in enemy_ships if dist(u.pos, e.pos) <= 8.5]
                if near:
                    target = min(near, key=lambda e: (dist(u.pos, e.pos), e.hp, e.id))
                    _emit(orders, u, "attack", target=target.id)
                elif dist(u.pos, rally) > 2.0:
                    _emit(orders, u, "assault", point=rally)
                else:
                    _emit(orders, u, "guard")

        return tuple(orders.values())


def build_policies(cfg: ChainConfig, coast: CoastMap, rules: Rules) -> dict[int, object]:
    """Build strictly view-isolated per-seat policies."""
    return {
        cfg.defender: DefenderPolicy(coast, rules, cfg.defender_doctrine),
        cfg.attacker: AttackerPolicy(coast, rules, cfg.attacker_doctrine),
    }


class ChainReferee:
    """Read-only referee sampling true per-tick blockade stalls, channel control, commands, and events.

    Never passed to any policy.
    """

    def __init__(self, cfg: ChainConfig, coast: CoastMap, world: World):
        self.cfg = cfg
        self.coast = coast
        self.hz = world.hz
        self.rules = world.rules
        self.fort_id = next(
            (u.id for u in world.units.values() if u.owner == cfg.defender and u.kind == "castle"),
            None,
        )
        self.fort_pos = world.units[self.fort_id].pos if self.fort_id is not None else None
        self.primary_dock_id = next(
            u.id
            for u in world.units.values()
            if u.owner == cfg.attacker and u.kind == "dock" and dist(u.pos, coast.attacker_dock) <= 1.0
        )
        self.primary_dock_pos = world.units[self.primary_dock_id].pos
        dock_obj = world.units[self.primary_dock_id]
        self.berths = adjacent_berths(world.grid, dock_obj, world.spec(dock_obj), "water")

        self.event_offset = 0
        self.actors: dict[int, dict] = {}
        self.alt_dock_ids: set[int] = set()
        self.alt_dock_built_s: float | None = None

        # Issued command counters (from real Order batches passed to World.issue)
        self.commands_by_seat: Counter[int] = Counter()
        self.commands_by_verb: Counter[str] = Counter()

        # Per-tick blockade & stall trackers
        self.sealed_ticks = 0
        self.first_seal_tick: int | None = None
        self.last_seal_tick: int | None = None
        self.first_stall_tick: int | None = None
        self.first_unblock_tick: int | None = None
        self.first_stalled_release_tick: int | None = None
        self.first_alt_launch_tick: int | None = None

        self.stalled_completed_ticks = 0
        # Attribution split: a completed job counts as blockade-stalled only on ticks where the
        # defender itself occupies every berth and the population cap is not the binding reason.
        self.sealed_stalled_ticks = 0
        self.other_stalled_ticks = 0
        self.berths_congested_ticks = 0
        self._sealed_stalled_jobs: dict[int, object] = {}
        self.sealed_stalled_released = 0
        self.first_sealed_release_tick: int | None = None
        self.peak_stalled_queue_depth = 0
        self.peak_completed_waiting = 0
        # Hold Job object references so Python GC can never reuse id(job) within a run.
        self._stalled_jobs: dict[int, object] = {}
        self._active_stalled_jobs: dict[int, int] = {}  # id(Job) -> stall_start_tick
        self.stalled_ships_released = 0
        self.stalled_ship_ids: set[int] = set()
        self.released_primary_ship_ids: set[int] = set()
        self.alt_dock_ship_ids: set[int] = set()
        self.ship_birth: dict[int, tuple[int, tuple[float, float], int]] = {}  # uid -> (tick, dock_pos, dock_id)
        self.ship_exit_tick: dict[int, int] = {}

        # Per-tick channel & position trackers
        self.defender_channel_arrival_s: float | None = None
        self.attacker_channel_arrival_s: float | None = None
        self.channel_defender_held_ticks = 0
        self.channel_contested_ticks = 0

        self._consume_events(world)

    def record_commands(self, batch: dict[int, tuple[Order, ...]]) -> None:
        """Record real issued Order batches before World.issue."""
        for seat, orders in batch.items():
            self.commands_by_seat[seat] += len(orders)
            for order in orders:
                self.commands_by_verb[order.verb] += 1

    def _consume_events(self, world: World) -> None:
        for ev in world.events[self.event_offset:]:
            kind = ev["event"]
            tick = ev["tick"]
            if kind == "spawn":
                self.actors[ev["actor"]] = {
                    "owner": ev["owner"],
                    "kind": ev["kind_name"],
                    "pos": tuple(ev["pos"]),
                    "spawn_tick": tick,
                }
            elif kind == "constructed":
                if ev["owner"] == self.cfg.attacker and ev["kind_name"] == "dock" and ev["actor"] != self.primary_dock_id:
                    self.alt_dock_ids.add(ev["actor"])
                    if self.alt_dock_built_s is None:
                        self.alt_dock_built_s = round(tick / self.hz, 4)
            elif kind == "trained":
                dock_id = ev["actor"]
                ship_id = ev["target"]
                owner = ev["owner"]
                if owner == self.cfg.attacker and dock_id in (self.primary_dock_id, *self.alt_dock_ids):
                    dock_pos = self.actors.get(dock_id, {}).get("pos", self.primary_dock_pos)
                    self.ship_birth[ship_id] = (tick, dock_pos, dock_id)
                    if dock_id == self.primary_dock_id and self.first_stall_tick is not None:
                        self.released_primary_ship_ids.add(ship_id)
                    elif dock_id in self.alt_dock_ids:
                        self.alt_dock_ship_ids.add(ship_id)
                        if self.first_alt_launch_tick is None:
                            self.first_alt_launch_tick = tick
        self.event_offset = len(world.events)

    def sample_tick(self, world: World) -> None:
        """Observe state after a single physics tick (read-only)."""
        prev_trained_ids = set(self.ship_birth)
        self._consume_events(world)
        new_trained_ids = set(self.ship_birth) - prev_trained_ids
        tick = world.tick
        t = tick / self.hz

        # --- Dock berth seal & stalled-completed queue check ---
        dock = world.units.get(self.primary_dock_id)
        if dock is not None and not dock.builders_needed:
            enemy_berth_cells = set()
            occupied_berth_cells = set()  # any surface unit, as sim.economy.produce sees spawn cells
            for v in world.units.values():
                cell = (floor(v.x), floor(v.y))
                if v.inside or cell not in self.berths:
                    continue
                if not world.spec(v).footprint:
                    occupied_berth_cells.add(cell)
                if v.owner == self.cfg.defender:
                    enemy_berth_cells.add(cell)
            sealed = bool(self.berths) and enemy_berth_cells == self.berths
            if bool(self.berths) and occupied_berth_cells == self.berths:
                self.berths_congested_ticks += 1
            if sealed:
                self.sealed_ticks += 1
                if self.first_seal_tick is None:
                    self.first_seal_tick = tick
                self.last_seal_tick = tick
            elif self.first_stall_tick is not None and not sealed and self.first_unblock_tick is None:
                self.first_unblock_tick = tick

            # Track jobs that completed (ticks == 0) while unable to launch.
            live_job_ids = {id(job) for job in dock.queue}
            # Any previously stalled job that disappeared from queue when a new ship trained on this dock
            # is a genuinely released stalled ship.
            departed = set(self._active_stalled_jobs) - live_job_ids
            if departed:
                for job_id in departed:
                    self._active_stalled_jobs.pop(job_id, None)
                primary_new = [sid for sid in new_trained_ids if self.ship_birth[sid][2] == self.primary_dock_id]
                for sid in primary_new:
                    self.stalled_ships_released += 1
                    self.stalled_ship_ids.add(sid)
                    if self.first_stalled_release_tick is None:
                        self.first_stalled_release_tick = tick
                # Only the queue head launches, so a launch on the tick a sealed-stalled job left the
                # queue is that job actually reaching the water.
                if primary_new and any(jid in self._sealed_stalled_jobs for jid in departed):
                    self.sealed_stalled_released += 1
                    if self.first_sealed_release_tick is None:
                        self.first_sealed_release_tick = tick

            completed_waiting = sum(1 for job in dock.queue if job.ticks == 0)
            if completed_waiting > 0:
                head = dock.queue[0]
                player = world.players[dock.owner]
                pop_bound = head.item not in self.rules.techs and (
                    player.pop + player.types[upgraded(world, player, head.item)].pop > player.limit
                )
                blockade_stall = sealed and not pop_bound
                if blockade_stall:
                    self.sealed_stalled_ticks += 1
                    if self.first_stall_tick is None:
                        self.first_stall_tick = tick
                else:
                    self.other_stalled_ticks += 1
                self.stalled_completed_ticks += 1
                self.peak_completed_waiting = max(self.peak_completed_waiting, completed_waiting)
                self.peak_stalled_queue_depth = max(self.peak_stalled_queue_depth, len(dock.queue))
                for job in dock.queue:
                    if job.ticks == 0:
                        jid = id(job)
                        self._stalled_jobs.setdefault(jid, job)
                        self._active_stalled_jobs.setdefault(jid, tick)
                        if blockade_stall:
                            self._sealed_stalled_jobs.setdefault(jid, job)

        # --- Track post-launch harbor exit for attacker ships ---
        for sid, (_, dock_pos, _) in self.ship_birth.items():
            if sid in self.ship_exit_tick:
                continue
            unit = world.units.get(sid)
            if unit is not None and not unit.inside:
                if hypot(unit.x - dock_pos[0], unit.y - dock_pos[1]) >= self.cfg.exit_radius:
                    self.ship_exit_tick[sid] = tick

        # --- Track channel arrival & control ---
        channel = self.coast.channel_center
        galley_r = self.rules.types["galley"].radius
        def_near_ch = 0
        def_in_ch = False
        att_in_ch = False
        for u in world.units.values():
            if u.inside:
                continue
            spec = world.spec(u)
            if spec.footprint or spec.medium != "water" or not spec.attack:
                continue
            d = dist(u.pos, channel)
            if d <= 6.5:
                if u.owner == self.cfg.defender:
                    def_near_ch += 1
                elif u.owner == self.cfg.attacker and self.attacker_channel_arrival_s is None:
                    self.attacker_channel_arrival_s = round(t, 4)
            gap = max(0.0, d - spec.radius - galley_r)
            if spec.minimum <= gap <= spec.reach + 2.0:
                if u.owner == self.cfg.defender:
                    def_in_ch = True
                elif u.owner == self.cfg.attacker:
                    att_in_ch = True
        if def_near_ch >= 2 and self.defender_channel_arrival_s is None:
            self.defender_channel_arrival_s = round(t, 4)
        if def_in_ch and att_in_ch:
            self.channel_contested_ticks += 1
        elif def_in_ch and not att_in_ch:
            self.channel_defender_held_ticks += 1

    def summarize(self, world: World, *, initial_checksum: str) -> dict:
        """Build full verifiable stage and diagnostic summary from commands, events, and accounting."""
        self._consume_events(world)
        audit_economy(world)
        acc = audit_accounting(world)
        rep = report(world)
        types = self.rules.types
        fort_spec = types["castle"] if self.fort_id is not None else None

        fort_shots = 0
        fort_damage = 0.0
        fort_kills = 0
        first_fort_fire_s: float | None = None
        damaged_in_fort_range: set[int] = set()
        losses_in_fort_range = 0
        losses_in_fort_range_by_fort = 0
        losses_in_fort_range_by_fleet = 0

        defender_galleys_trained = 0
        defender_cannons_trained = 0
        attacker_warship_losses = 0
        defender_warship_losses = 0

        bombard_shots = 0
        bombard_hits = 0
        bombard_first_hit_s: float | None = None
        bombard_damage_total = 0.0
        bombard_damage_structures = 0.0
        bombard_damage_units = 0.0
        bombard_structs_damaged: set[int] = set()
        bombard_structs_destroyed: set[int] = set()
        all_ship_to_land_damage = 0.0

        death_tick: dict[int, int] = {}

        class _PointProxy:
            def __init__(self, pos):
                self.x, self.y = pos

        fort_proxy = _PointProxy(self.fort_pos) if self.fort_pos is not None else None

        for ev in world.events:
            kind = ev["event"]
            tick = ev["tick"]
            actor = ev["actor"]
            if kind == "trained":
                if ev["owner"] == self.cfg.defender:
                    if ev["kind_name"] == "galley":
                        defender_galleys_trained += 1
                    elif ev["kind_name"] == "cannon_galleon":
                        defender_cannons_trained += 1
            elif kind == "fire":
                if self.fort_id is not None and actor == self.fort_id:
                    fort_shots += ev["shots"]
                    if first_fort_fire_s is None:
                        first_fort_fire_s = round(tick / self.hz, 4)
                src = self.actors.get(actor)
                tgt = self.actors.get(ev["target"])
                if src and src["kind"] == "cannon_galleon" and tgt and types[tgt["kind"]].medium == "land":
                    bombard_shots += ev["shots"]
            elif kind == "damage":
                amt = float(ev["damage"])
                src = self.actors.get(actor)
                tgt = self.actors.get(ev["target"])
                if self.fort_id is not None and actor == self.fort_id:
                    fort_damage += amt
                    damaged_in_fort_range.add(ev["target"])
                if src and types[src["kind"]].medium == "water" and not types[src["kind"]].footprint and tgt:
                    t_spec = types[tgt["kind"]]
                    if t_spec.medium == "land":
                        all_ship_to_land_damage += amt
                        if src["kind"] == "cannon_galleon":
                            bombard_hits += 1
                            bombard_damage_total += amt
                            if bombard_first_hit_s is None:
                                bombard_first_hit_s = round(tick / self.hz, 4)
                            if t_spec.footprint:
                                bombard_damage_structures += amt
                                bombard_structs_damaged.add(ev["target"])
                            else:
                                bombard_damage_units += amt
            elif kind == "death":
                death_tick[actor] = tick
                v_spec = types.get(ev["kind_name"])
                if v_spec and v_spec.medium == "water" and not v_spec.footprint:
                    if ev["owner"] == self.cfg.attacker:
                        attacker_warship_losses += 1
                    elif ev["owner"] == self.cfg.defender:
                        defender_warship_losses += 1
                killer_id = ev.get("source", 0)
                if self.fort_id is not None and ev["owner"] == self.cfg.attacker:
                    if killer_id == self.fort_id:
                        fort_kills += 1
                    if "pos" in ev and fort_proxy is not None and fort_spec is not None and v_spec is not None:
                        gap = separation(fort_proxy, _PointProxy(ev["pos"]), fort_spec, v_spec)
                        # Position at death decides; a fort hit that kills only after the
                        # target leaves range is a fort kill but not an in-range loss.
                        if gap <= fort_spec.reach + 1e-6:
                            losses_in_fort_range += 1
                            if killer_id == self.fort_id:
                                losses_in_fort_range_by_fort += 1
                            else:
                                losses_in_fort_range_by_fleet += 1
                killer = self.actors.get(killer_id)
                if killer and killer["kind"] == "cannon_galleon" and v_spec and v_spec.medium == "land" and v_spec.footprint:
                    bombard_structs_destroyed.add(actor)

        # Explicit 5-stage trigger evaluation (never fabricate stages that did not occur).
        # The blockade needs a defender seal and a completed stalled job on the same tick; a
        # release needs that very job to launch later; a switch only counts after such a blockade.
        lure_triggered = self.fort_id is not None and fort_shots > 0 and fort_damage > 0
        channel_triggered = (
            self.defender_channel_arrival_s is not None and self.channel_defender_held_ticks > 0
        )
        blockade_triggered = self.sealed_stalled_ticks > 0
        unblock_triggered = (
            blockade_triggered
            and self.first_unblock_tick is not None
            and self.sealed_stalled_released > 0
        )
        port_switch_triggered = blockade_triggered and bool(self.alt_dock_ids) and bool(self.alt_dock_ship_ids)

        # Post-release / post-switch launch, exit & survival stats, only for a confirmed release path.
        post_release_ids = sorted(
            (self.released_primary_ship_ids if unblock_triggered else set())
            | (self.alt_dock_ship_ids if port_switch_triggered else set())
        )
        surv_ticks = round(self.cfg.survival_s * self.hz)
        end_tick = world.tick
        observed = [sid for sid in post_release_ids if self.ship_birth[sid][0] + surv_ticks <= end_tick]
        survived = [
            sid for sid in observed if death_tick.get(sid, end_tick + 1) > self.ship_birth[sid][0] + surv_ticks
        ]
        exited = [sid for sid in post_release_ids if sid in self.ship_exit_tick]
        alive_end = [sid for sid in post_release_ids if sid in world.units]

        primary_dock = world.units.get(self.primary_dock_id)
        dock_queue_end = len(primary_dock.queue) if primary_dock is not None else 0

        if unblock_triggered and port_switch_triggered:
            release_mode = "both"
        elif unblock_triggered:
            release_mode = "unblock"
        elif port_switch_triggered:
            release_mode = "port_switch"
        else:
            release_mode = "none"
        release_triggered = release_mode != "none"
        bombard_triggered = bombard_hits > 0 and bombard_damage_structures > 0

        def _s(tick_val: int | None) -> float | None:
            return None if tick_val is None else round(tick_val / self.hz, 4)

        unblock_event_s = _s(self.first_sealed_release_tick)
        release_start_s = min(
            (
                v
                for v in (
                    unblock_event_s if unblock_triggered else None,
                    self.alt_dock_built_s if port_switch_triggered else None,
                )
                if v is not None
            ),
            default=None,
        )

        stages = {
            "shore_lure": {
                "triggered": lure_triggered,
                "start_s": first_fort_fire_s if lure_triggered else None,
            },
            "channel_contest": {
                "triggered": channel_triggered,
                "start_s": self.defender_channel_arrival_s if channel_triggered else None,
            },
            "port_blockade": {
                "triggered": blockade_triggered,
                "start_s": _s(self.first_seal_tick) if blockade_triggered else None,
                "end_s": _s(self.last_seal_tick) if blockade_triggered else None,
            },
            "release_or_switch": {
                "triggered": release_triggered,
                "mode": release_mode,
                "start_s": release_start_s,
            },
            "shore_bombard": {
                "triggered": bombard_triggered,
                "start_s": bombard_first_hit_s if bombard_triggered else None,
            },
        }

        def _player_ledger(seat: int) -> dict:
            p = world.players[seat]
            return {
                "spent": list(p.totals.get("spent", (0, 0, 0, 0))),
                "delivered": list(p.totals.get("delivered", (0, 0, 0, 0))),
                "stock": list(p.stock),
            }

        rejected_orders = rep["events"].get("rejected", 0)
        status = rep["status"]
        winners = list(rep["winners"]) if status == "win" else []
        return {
            "schema": SCHEMA,
            "config": self.cfg.to_dict(),
            "rules": world.rules.fingerprint,
            "initial_checksum": initial_checksum,
            "final_checksum": world.checksum(),
            "trace_sha256": digest(world.events),
            "stages": stages,
            "triggered_count": sum(1 for row in stages.values() if row["triggered"]),
            "commands": {
                "issued_total": sum(self.commands_by_seat.values()),
                "by_seat": {str(k): v for k, v in sorted(self.commands_by_seat.items())},
                "train_orders": self.commands_by_verb.get("train", 0),
                "build_orders": self.commands_by_verb.get("build", 0),
                "rejected": rejected_orders,
            },
            "lure": {
                "fort_present": self.fort_id is not None,
                "fort_shots": fort_shots,
                "fort_damage": round(fort_damage, 4),
                "fort_kills": fort_kills,
                "losses_in_fort_range": losses_in_fort_range,
                "losses_in_fort_range_by_fort": losses_in_fort_range_by_fort,
                "losses_in_fort_range_by_fleet": losses_in_fort_range_by_fleet,
                "damaged_in_fort_range": len(damaged_in_fort_range),
                "first_fort_fire_s": first_fort_fire_s,
            },
            "channel": {
                "defender_galleys_trained": defender_galleys_trained,
                "defender_cannon_galleons_trained": defender_cannons_trained,
                "defender_ships_trained": defender_galleys_trained + defender_cannons_trained,
                "defender_arrival_s": self.defender_channel_arrival_s,
                "attacker_arrival_s": self.attacker_channel_arrival_s,
                "channel_defender_held_s": round(self.channel_defender_held_ticks / self.hz, 4),
                "channel_contested_s": round(self.channel_contested_ticks / self.hz, 4),
                "attacker_warship_losses_total": attacker_warship_losses,
                "defender_warship_losses_total": defender_warship_losses,
            },
            "blockade": {
                "berth_count": len(self.berths),
                "blockade_sealed_s": round(self.sealed_ticks / self.hz, 4),
                "first_seal_s": _s(self.first_seal_tick),
                "first_stall_s": _s(self.first_stall_tick),
                "last_seal_s": _s(self.last_seal_tick),
                "completed_unlaunched_ships": len(self._stalled_jobs),
                "stalled_completed_s": round(self.stalled_completed_ticks / self.hz, 4),
                "sealed_stalled_s": round(self.sealed_stalled_ticks / self.hz, 4),
                "other_stalled_s": round(self.other_stalled_ticks / self.hz, 4),
                "berths_congested_s": round(self.berths_congested_ticks / self.hz, 4),
                "sealed_unlaunched_ships": len(self._sealed_stalled_jobs),
                "peak_stalled_queue_depth": self.peak_stalled_queue_depth,
                "peak_completed_waiting": self.peak_completed_waiting,
                "dock_queue_end": dock_queue_end,
            },
            "release": {
                "mode": release_mode,
                "unblock_triggered": unblock_triggered,
                "first_unblock_s": _s(self.first_unblock_tick),
                "first_stalled_release_s": _s(self.first_stalled_release_tick),
                "port_switch_triggered": port_switch_triggered,
                "alt_cove_available": self.coast.alt_dock_site() is not None,
                "alt_dock_built_s": self.alt_dock_built_s,
                "first_alt_launch_s": _s(self.first_alt_launch_tick),
                "stalled_ships_released": self.stalled_ships_released,
                "sealed_stalled_released": self.sealed_stalled_released,
                "first_sealed_release_s": _s(self.first_sealed_release_tick),
                "released_primary_ships": len(self.released_primary_ship_ids),
                "launched_alt_ships": len(self.alt_dock_ship_ids),
                "post_release_launched": len(post_release_ids),
                "post_release_exited": len(exited),
                "post_release_observed": len(observed),
                "post_release_survived": len(survived),
                "post_release_censored": len(post_release_ids) - len(observed),
                "post_release_alive_end": len(alive_end),
            },
            "bombard": {
                "cannon_galleons_trained": defender_cannons_trained,
                "first_hit_s": bombard_first_hit_s,
                "shots": bombard_shots,
                "hits": bombard_hits,
                "damage_total": round(bombard_damage_total, 4),
                "damage_structures": round(bombard_damage_structures, 4),
                "damage_units": round(bombard_damage_units, 4),
                "structures_damaged": len(bombard_structs_damaged),
                "structures_destroyed": len(bombard_structs_destroyed),
                "all_ship_to_land_damage": round(all_ship_to_land_damage, 4),
            },
            "economy": {
                "resources": list(RESOURCES),
                "defender": _player_ledger(self.cfg.defender),
                "attacker": _player_ledger(self.cfg.attacker),
                "accounting_ok": bool(acc["reconciliation"]["ok"]),
                "accounting_errors": len(acc["reconciliation"]["errors"]),
                "rejected_orders": rejected_orders,
            },
            "outcome": {
                "status": status,
                "winners": winners,
                "unfinished": status in ("running", "timeout"),
                "timed_out": status == "timeout",
                "time_s": rep["time"],
                "tick": rep["tick"],
                "hz": self.hz,
            },
        }


def run_chain(
    cfg: ChainConfig,
    *,
    rules: Rules | None = None,
    world: World | None = None,
    coast: CoastMap | None = None,
) -> dict:
    """Execute one continuous coastal chain run (optionally starting from a forked World)."""
    if (world is None) != (coast is None):
        raise ValueError("pass both world and coast together, or neither")
    if world is None:
        world, coast = setup_world(cfg, rules=rules)
    else:
        world = world.fork()
    initial_checksum = world.checksum()
    policies = build_policies(cfg, coast, world.rules)
    referee = ChainReferee(cfg, coast, world)
    step_interval = max(1, round(cfg.interval_s * world.hz))

    while world.outcome is None and world.tick < world.limit:
        if world.tick % step_interval == 0:
            batch = {}
            for seat in sorted(policies):
                if world.players[seat].defeated:
                    continue
                orders = tuple(policies[seat](world.observe(seat)))
                if orders:
                    batch[seat] = orders
            if batch:
                referee.record_commands(batch)
                world.issue(batch)
        world.step()
        referee.sample_tick(world)

    return referee.summarize(world, initial_checksum=initial_checksum)


def _mean_or_none(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def aggregate_runs(runs: list[dict]) -> dict[str, dict]:
    """Aggregate multi-seed and mirror-paired runs per variant without inventing missing times."""
    by_variant: dict[str, list[dict]] = {}
    for row in runs:
        by_variant.setdefault(row["config"]["variant"], []).append(row)

    summary: dict[str, dict] = {}
    for variant, group in by_variant.items():
        n = len(group)
        stage_rates = {
            name: sum(1 for r in group if r["stages"][name]["triggered"]) for name in STAGE_NAMES
        }
        stage_starts = {
            name: [
                _mean_or_none([r["stages"][name]["start_s"] for r in group if r["stages"][name]["start_s"] is not None]),
                sum(1 for r in group if r["stages"][name]["start_s"] is not None),
            ]
            for name in STAGE_NAMES
        }
        modes = Counter(r["release"]["mode"] for r in group)

        # Mirror pair comparison where both reverse=False and reverse=True exist for the same seed.
        by_seed: dict[int, dict[bool, dict]] = {}
        for r in group:
            by_seed.setdefault(r["config"]["seed"], {})[r["config"]["reverse"]] = r
        paired = [pair for pair in by_seed.values() if set(pair) == {False, True}]
        mirror_stage_diffs = sum(
            {k: pair[False]["stages"][k]["triggered"] for k in STAGE_NAMES}
            != {k: pair[True]["stages"][k]["triggered"] for k in STAGE_NAMES}
            for pair in paired
        )
        mirror_fort_loss_diffs = sum(
            pair[False]["lure"]["losses_in_fort_range"] != pair[True]["lure"]["losses_in_fort_range"]
            for pair in paired
        )
        mirror_stalled_diffs = sum(
            pair[False]["blockade"]["completed_unlaunched_ships"]
            != pair[True]["blockade"]["completed_unlaunched_ships"]
            for pair in paired
        )
        mirror_bombard_destroyed_diffs = sum(
            pair[False]["bombard"]["structures_destroyed"] != pair[True]["bombard"]["structures_destroyed"]
            for pair in paired
        )

        summary[variant] = {
            "runs": n,
            "mirror_pairs": len(paired),
            "accounting_ok_runs": sum(1 for r in group if r["economy"]["accounting_ok"]),
            "rejected_orders_total": sum(r["economy"]["rejected_orders"] for r in group),
            "stage_triggered": stage_rates,
            "stage_start_s": stage_starts,
            "release_modes": dict(sorted(modes.items())),
            "mean_fort_damage": _mean_or_none([r["lure"]["fort_damage"] for r in group]),
            "mean_losses_in_fort_range": _mean_or_none([r["lure"]["losses_in_fort_range"] for r in group]),
            "mean_channel_defender_held_s": _mean_or_none([r["channel"]["channel_defender_held_s"] for r in group]),
            "mean_blockade_sealed_s": _mean_or_none([r["blockade"]["blockade_sealed_s"] for r in group]),
            "mean_completed_unlaunched": _mean_or_none([r["blockade"]["completed_unlaunched_ships"] for r in group]),
            "mean_stalled_completed_s": _mean_or_none([r["blockade"]["stalled_completed_s"] for r in group]),
            "mean_sealed_stalled_s": _mean_or_none([r["blockade"]["sealed_stalled_s"] for r in group]),
            "mean_other_stalled_s": _mean_or_none([r["blockade"]["other_stalled_s"] for r in group]),
            "mean_berths_congested_s": _mean_or_none([r["blockade"]["berths_congested_s"] for r in group]),
            "mean_peak_stalled_queue_depth": _mean_or_none([r["blockade"]["peak_stalled_queue_depth"] for r in group]),
            "mean_post_release_launched": _mean_or_none([r["release"]["post_release_launched"] for r in group]),
            "mean_post_release_exited": _mean_or_none([r["release"]["post_release_exited"] for r in group]),
            "mean_post_release_survived": _mean_or_none([r["release"]["post_release_survived"] for r in group]),
            "mean_post_release_alive_end": _mean_or_none([r["release"]["post_release_alive_end"] for r in group]),
            "mean_bombard_damage_structures": _mean_or_none([r["bombard"]["damage_structures"] for r in group]),
            "mean_bombard_structures_destroyed": _mean_or_none([r["bombard"]["structures_destroyed"] for r in group]),
            "mirror_diffs": {
                "stages": mirror_stage_diffs,
                "fort_range_losses": mirror_fort_loss_diffs,
                "completed_unlaunched": mirror_stalled_diffs,
                "bombard_destroyed": mirror_bombard_destroyed_diffs,
            },
        }
    return summary


def run_suite(
    *,
    variants: tuple[str, ...] = CORE_VARIANTS,
    seeds: tuple[int, ...] = (41,),
    mirrors: tuple[bool, ...] = (False, True),
    hz: int = DEFAULT_HZ,
    limit_s: float = DEFAULT_LIMIT_S,
    rules: Rules | None = None,
) -> dict:
    """Run variants across seeds and mirrors, sharing identical initial snapshots where applicable."""
    rules = Rules.load() if rules is None else rules
    for v in variants:
        if v not in VARIANTS:
            raise ValueError(f"unknown variant: {v}")
    runs: list[dict] = []
    for seed in seeds:
        for reverse in mirrors:
            shared_world: World | None = None
            shared_coast: CoastMap | None = None
            shared_checksum: str | None = None
            for variant in variants:
                cfg = ChainConfig(variant=variant, seed=seed, reverse=reverse, hz=hz, limit_s=limit_s)
                if variant in SHARED_SNAPSHOT_VARIANTS:
                    if shared_world is None:
                        shared_world, shared_coast = setup_world(cfg, rules=rules)
                        shared_checksum = shared_world.checksum()
                    row = run_chain(cfg, rules=rules, world=shared_world, coast=shared_coast)
                    if shared_world.checksum() != shared_checksum:
                        raise AssertionError("shared initial snapshot mutated during fork run")
                else:
                    row = run_chain(cfg, rules=rules)
                runs.append(row)

    summary = aggregate_runs(runs)
    return {
        "schema": SCHEMA,
        "rules": rules.fingerprint,
        "hz": hz,
        "limit_s": limit_s,
        "seeds": list(seeds),
        "mirrors": list(mirrors),
        "variants": list(variants),
        "total_runs": len(runs),
        "all_accounting_ok": all(r["economy"]["accounting_ok"] for r in runs),
        "rejected_orders_total": sum(r["economy"]["rejected_orders"] for r in runs),
        "runs_sha256": digest(runs),
        "summary": summary,
        "runs": runs,
    }


def _parse_variants(raw: str) -> tuple[str, ...]:
    if raw == "all":
        return VARIANTS
    if raw == "core":
        return CORE_VARIANTS
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError("variants cannot be empty")
    for item in items:
        if item not in VARIANTS:
            raise ValueError(f"unknown variant {item!r}; choices: {', '.join(VARIANTS)}")
    return items


def _parse_seeds(raw: str) -> tuple[int, ...]:
    items = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not items:
        raise ValueError("seeds cannot be empty")
    return items


def write_new_file(path: Path, text: str) -> None:
    """Create ``path`` exclusively; an existing file, directory or symlink (even dangling) is left as is."""
    if os.path.lexists(path):
        raise FileExistsError(path)
    # Windows O_EXCL can follow a dangling symlink. Publish a complete sibling
    # without ever opening the requested name for writing, even after a long run.
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", newline="\n", delete=False)
    staged = Path(tmp.name)
    try:
        with tmp as fh:
            fh.write(text)
        if os.name == "nt":
            staged.rename(path)  # Windows rename refuses an existing destination.
            staged = None
        else:
            os.link(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        default="core",
        help="comma-separated variants, 'core' (5 variants), or 'all' (6 variants)",
    )
    parser.add_argument(
        "--seeds",
        default="41",
        help="comma-separated integer seeds (e.g. 29,41,53,67,79)",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run both reverse=False and reverse=True mirror pairs (default: True)",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="when --no-mirror is set, run only the mirrored (reverse=True) orientation",
    )
    parser.add_argument("--hz", type=int, default=DEFAULT_HZ, help="simulation ticks per second")
    parser.add_argument("--limit-s", type=float, default=DEFAULT_LIMIT_S, help="simulation time limit in seconds")
    parser.add_argument("--rules", type=Path, default=None, help="optional sim.rules.v1 JSON path")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional new JSON file; an existing file or symlink is never overwritten",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="print summary JSON without per-run records to stdout",
    )
    args = parser.parse_args(argv)
    if args.output is not None and os.path.lexists(args.output):
        parser.error(f"refusing to overwrite existing output path: {args.output}")

    try:
        variants = _parse_variants(args.variants)
        seeds = _parse_seeds(args.seeds)
        mirrors = (False, True) if args.mirror else (bool(args.reverse),)
        rules = Rules.load(args.rules) if args.rules is not None else Rules.load()
        payload = run_suite(
            variants=variants,
            seeds=seeds,
            mirrors=mirrors,
            hz=args.hz,
            limit_s=args.limit_s,
            rules=rules,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_new_file(args.output, json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        except OSError as exc:
            parser.error(f"cannot create output {args.output}: {exc}")

    display = {k: v for k, v in payload.items() if k != "runs"} if args.compact else payload
    print(json.dumps(display, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if payload["all_accounting_ok"] and payload["rejected_orders_total"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
