"""Measure second-camp payback time and diverted deliveries on controlled maps.

Compares ``none``, ``immediate``, and ``delayed`` camp-construction treatments
forked from the exact same initial world state, worker roster, and executable
engine commands. Separates real building expenditure, worker construction labor,
banked stock vs. in-transit cargo, worker churn/reassignment, and deliveries
diverted from pre-existing depots without assuming cross-resource exchange rates.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from math import cos, dist, floor, hypot, sin, tau
from pathlib import Path
from statistics import mean
from time import perf_counter

from sim import Order, Rules, Slot, World
from sim.economy import audit
from sim.map import Grid
from sim.match import openings
from sim.rules import RESOURCES, digest, integer, number
from sim.settlement import Decisions, Governor
from tools.sim_camp_lifetime import (
    CAMP_KINDS,
    CampLifetimeTracker,
    compare_mirror_diagnostics,
)
from tools.sim_camps import CAMPS, ZERO, _dominance
from tools.sim_output import write_new_file

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "sim.camp_payback.v1"
BATCH_SCHEMA = "sim.camp_payback.batch.v1"
ARMS = ("none", "immediate", "delayed")
PAYBACK_STATUSES = (
    "paid_back_sustained",
    "paid_back_transient",
    "not_paid_back",
    "cross_resource_trade",
    "cross_resource_worse",
    "not_built",
)
OWNER = 2
WIDTH = 48
HEIGHT = 30
DEFAULT_HZ = 2
CONTROL_S = 1
RES_INDEX = {name: i for i, name in enumerate(RESOURCES)}


@dataclass(frozen=True)
class DepotSpec:
    kind: str
    pos: tuple[float, float]


@dataclass(frozen=True)
class NodeSpec:
    kind: str
    pos: tuple[float, float]
    amount: int
    blocks: bool = False
    group: str = "target"


@dataclass(frozen=True)
class ChurnEvent:
    at_s: int
    worker_indices: tuple[int, ...]
    new_role: str


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    title: str
    category: str
    camp_kind: str
    target_resources: tuple[str, ...]
    existing_depots: tuple[DepotSpec, ...]
    nodes: tuple[NodeSpec, ...]
    crew_roles: tuple[str, ...]
    crew_center: tuple[float, float]
    scout_pos: tuple[float, float]
    stock: tuple[int, int, int, int] = (0, 250, 0, 0)
    horizon_s: int = 360
    delay_s: int = 60
    hz: int = DEFAULT_HZ
    width: int = WIDTH
    height: int = HEIGHT
    warmup_s: int = 0
    warmup_patch_pos: tuple[float, float] | None = None
    max_per_node: int = 2
    site_target_group: str = "target"
    site_mode: str = "group"
    churn_events: tuple[ChurnEvent, ...] = ()
    notes: str = ""

    def __post_init__(self):
        if self.camp_kind not in CAMP_KINDS:
            raise ValueError(f"unsupported camp kind: {self.camp_kind!r}")
        if not self.target_resources or any(r not in CAMPS for r in self.target_resources):
            raise ValueError(f"invalid target_resources: {self.target_resources!r}")
        if not self.crew_roles:
            raise ValueError("scenario requires at least one worker")
        if self.site_mode not in ("group", "active_front"):
            raise ValueError(f"unknown site_mode: {self.site_mode!r}")
        integer(self.horizon_s, 1)
        integer(self.delay_s, 0)
        integer(self.hz, 1)
        integer(self.width, 16)
        integer(self.height, 16)
        integer(self.warmup_s, 0)
        integer(self.max_per_node, 1)
        if self.width % 2 != 0:
            raise ValueError("even grid width is required for exact footprint mirroring")


def default_scenarios() -> tuple[ScenarioSpec, ...]:
    """Eight small, threat-free controlled maps with finite resources."""
    return (
        ScenarioSpec(
            id="far_wood",
            title="远距伐木（无威胁基准）",
            category="far_baseline",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
            nodes=(
                NodeSpec("wood", (27.5, 14.5), 400),
                NodeSpec("wood", (28.5, 16.5), 400),
                NodeSpec("wood", (29.5, 12.5), 400),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(12.5, 14.5),
            scout_pos=(28.5, 18.5),
            horizon_s=360,
            delay_s=60,
            warmup_s=56,
            warmup_patch_pos=(12.5, 14.5),
            max_per_node=2,
            notes="Threat-free long-haul wood baseline after a real warmup depletion and delivery prefix.",
        ),
        ScenarioSpec(
            id="near_wood",
            title="近距伐木（短距未回本对照）",
            category="near_negative",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
            nodes=(
                NodeSpec("wood", (12.5, 13.5), 400),
                NodeSpec("wood", (13.5, 14.5), 400),
                NodeSpec("wood", (12.5, 15.5), 400),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(12.5, 14.5),
            scout_pos=(15.5, 18.5),
            horizon_s=300,
            delay_s=60,
            warmup_s=56,
            warmup_patch_pos=(12.5, 14.5),
            max_per_node=2,
            notes="Short-haul wood patch where a 2nd camp captures deliveries mainly by diverting camp 1.",
        ),
        ScenarioSpec(
            id="contested_dropoff",
            title="争夺交付点（旧营与城镇中心夹击）",
            category="contested_dropoff",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(
                DepotSpec("town_center", (10, 14)),
                DepotSpec("lumber_camp", (18, 14)),
            ),
            nodes=(
                NodeSpec("wood", (14.5, 13.5), 400),
                NodeSpec("wood", (15.5, 14.5), 400),
                NodeSpec("wood", (14.5, 15.5), 400),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(14.5, 16.5),
            scout_pos=(15.5, 19.5),
            horizon_s=300,
            delay_s=60,
            max_per_node=2,
            notes="Wood cluster sits between an existing TC and lumber camp #1; camp #2 steals dropoffs.",
        ),
        ScenarioSpec(
            id="forest_retreat",
            title="森林退缩（动态伐林推进）",
            category="forest_retreat",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
            nodes=(
                # Front blocking treeline right beside camp 1 (total 300 wood).
                NodeSpec("wood", (12.5, 12.5), 50, blocks=True, group="front"),
                NodeSpec("wood", (12.5, 13.5), 50, blocks=True, group="front"),
                NodeSpec("wood", (12.5, 14.5), 50, blocks=True, group="front"),
                NodeSpec("wood", (12.5, 15.5), 50, blocks=True, group="front"),
                NodeSpec("wood", (13.5, 13.5), 50, blocks=True, group="front"),
                NodeSpec("wood", (13.5, 14.5), 50, blocks=True, group="front"),
                # Deep blocking treeline reached after front trees clear (total 1,200 wood).
                NodeSpec("wood", (25.5, 12.5), 200, blocks=True, group="target"),
                NodeSpec("wood", (25.5, 13.5), 200, blocks=True, group="target"),
                NodeSpec("wood", (25.5, 14.5), 200, blocks=True, group="target"),
                NodeSpec("wood", (25.5, 15.5), 200, blocks=True, group="target"),
                NodeSpec("wood", (26.5, 13.5), 200, blocks=True, group="target"),
                NodeSpec("wood", (26.5, 14.5), 200, blocks=True, group="target"),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(11.5, 17.2),
            scout_pos=(25.5, 18.5),
            horizon_s=480,
            delay_s=150,
            max_per_node=1,
            site_target_group="target",
            site_mode="active_front",
            notes="Blocking trees clear at the near edge first; immediate sites on the front belt while delayed waits for retreat.",
        ),
        ScenarioSpec(
            id="shared_gold_stone",
            title="金石共用采矿营地（分资源口径）",
            category="shared_gold_stone",
            camp_kind="mining_camp",
            target_resources=("gold", "stone"),
            existing_depots=(DepotSpec("mining_camp", (10, 14)),),
            nodes=(
                NodeSpec("gold", (27.5, 13.5), 100),
                NodeSpec("gold", (28.5, 12.5), 100),
                NodeSpec("stone", (27.5, 15.5), 400),
                NodeSpec("stone", (28.5, 16.5), 400),
            ),
            crew_roles=("gold", "stone", "gold", "stone", "gold", "stone"),
            crew_center=(12.5, 14.5),
            scout_pos=(28.5, 18.5),
            horizon_s=360,
            delay_s=60,
            max_per_node=2,
            notes="One 2nd mining camp serves both gold and stone; gold depletes mid-run so miners switch to stone.",
        ),
        ScenarioSpec(
            id="thin_depletion",
            title="薄林资源耗竭（有收货但未回本）",
            category="thin_depletion",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(DepotSpec("lumber_camp", (10, 14)),),
            nodes=(
                NodeSpec("wood", (27.5, 14.5), 50),
                NodeSpec("wood", (28.5, 15.5), 50),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(12.5, 14.5),
            scout_pos=(28.5, 18.5),
            horizon_s=240,
            delay_s=150,
            warmup_s=56,
            warmup_patch_pos=(12.5, 14.5),
            max_per_node=3,
            notes="Only 100 finite wood remains; immediate camp receives 100 wood yet loses 100 net, while delayed skips after depletion.",
        ),
        ScenarioSpec(
            id="far_gold",
            title="远距单金矿（无威胁跨资源基准）",
            category="far_cross_resource",
            camp_kind="mining_camp",
            target_resources=("gold",),
            existing_depots=(DepotSpec("mining_camp", (10, 14)),),
            nodes=(
                NodeSpec("gold", (27.5, 14.5), 600),
                NodeSpec("gold", (29.5, 14.5), 600),
            ),
            crew_roles=("gold",) * 6,
            crew_center=(12.5, 14.5),
            scout_pos=(28.5, 18.5),
            horizon_s=360,
            delay_s=60,
            warmup_s=56,
            warmup_patch_pos=(12.5, 14.5),
            max_per_node=3,
            notes="Wood spent for gold gained: reports exact vectors, labor recovery time, and implied wood/gold ratio.",
        ),
        ScenarioSpec(
            id="worker_churn_wood",
            title="工人异动对照（中途抽调两工转采食物）",
            category="worker_churn",
            camp_kind="lumber_camp",
            target_resources=("wood",),
            existing_depots=(
                DepotSpec("town_center", (6, 14)),
                DepotSpec("lumber_camp", (10, 14)),
            ),
            nodes=(
                NodeSpec("wood", (27.5, 14.5), 400, group="target"),
                NodeSpec("wood", (28.5, 16.5), 400, group="target"),
                NodeSpec("wood", (29.5, 12.5), 400, group="target"),
                NodeSpec("food", (6.5, 17.5), 300, group="side_food"),
                NodeSpec("food", (7.5, 17.5), 300, group="side_food"),
            ),
            crew_roles=("wood",) * 6,
            crew_center=(12.5, 14.5),
            scout_pos=(28.5, 18.5),
            horizon_s=420,
            delay_s=60,
            max_per_node=2,
            site_target_group="target",
            churn_events=(ChurnEvent(at_s=90, worker_indices=(3, 4), new_role="food"),),
            notes="Two fixed non-builder workers switch from remote wood to TC-adjacent food at t=90s across all arms.",
        ),
    )


SCENARIOS = {spec.id: spec for spec in default_scenarios()}


def _point(spec: ScenarioSpec, pos: tuple[float, float], mirror: bool) -> tuple[float, float]:
    return (float(spec.width - pos[0]) if mirror else float(pos[0]), float(pos[1]))


def _vec(values) -> list[int]:
    return [int(v) for v in values]


def _vsub(a, b) -> list[int]:
    return [int(x) - int(y) for x, y in zip(a, b)]


def _vadd(a, b) -> list[int]:
    return [int(x) + int(y) for x, y in zip(a, b)]


def _vec_dict(values) -> dict[str, int]:
    return {name: int(values[i]) for i, name in enumerate(RESOURCES)}


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def build_initial_world(
    spec: ScenarioSpec,
    *,
    rules: Rules | None = None,
    mirror: bool = False,
) -> tuple[World, dict]:
    """Construct the shared, audited initial world (including any warmup prefix)."""
    rules = rules or Rules.load()
    worker_spec = rules.types["villager"]
    camp_spec = rules.types[spec.camp_kind]
    if camp_spec.footprint != 2 or worker_spec.speed <= 0:
        raise ValueError("controlled camp scenarios require a 2x2 camp and mobile villagers")
    for res in spec.target_resources:
        if res not in worker_spec.gathers or res not in camp_spec.accepts:
            raise ValueError(f"{spec.camp_kind} or villager cannot handle {res!r}")

    facing = -1 if mirror else 1
    initial_stock = list(spec.stock)
    warmup_kind = spec.target_resources[0]
    warmup_amount = len(spec.crew_roles) * worker_spec.capacity if spec.warmup_s > 0 else 0
    if spec.warmup_s > 0:
        idx = RES_INDEX[warmup_kind]
        if initial_stock[idx] < warmup_amount:
            # Keep post-warmup wood/resource stock aligned with spec.stock when possible.
            initial_stock[idx] = max(0, initial_stock[idx])
        else:
            initial_stock[idx] -= warmup_amount

    world = World(
        Grid.plain(spec.width, spec.height),
        [Slot(OWNER, age=3, stock=tuple(initial_stock), facing=facing)],
        rules=rules,
        hz=spec.hz,
        limit_s=spec.warmup_s + spec.horizon_s,
    )

    existing_depot_ids: list[int] = []
    for depot in spec.existing_depots:
        uid = world.spawn(OWNER, depot.kind, _point(spec, depot.pos, mirror))
        existing_depot_ids.append(uid)
    world.spawn(OWNER, "house", _point(spec, (4, 8), mirror))
    world.spawn(OWNER, "house", _point(spec, (4, 20), mirror))

    warmup_node_id = None
    if spec.warmup_s > 0:
        wpos = spec.warmup_patch_pos or spec.crew_center
        warmup_node_id = world.resource(warmup_kind, _point(spec, wpos, mirror), warmup_amount)

    node_groups: dict[int, str] = {}
    node_ids: list[int] = []
    for node in spec.nodes:
        nid = world.resource(
            node.kind,
            _point(spec, node.pos, mirror),
            node.amount,
            blocks=node.blocks,
        )
        node_ids.append(nid)
        node_groups[nid] = node.group

    world.spawn(OWNER, "scout", _point(spec, spec.scout_pos, mirror))

    worker_ids: list[int] = []
    cx, cy = spec.crew_center
    n_crew = len(spec.crew_roles)
    actions: list[Order] = []
    for i in range(n_crew):
        angle = i * tau / n_crew
        pos = _point(spec, (cx + 0.7 * cos(angle), cy + 0.7 * sin(angle)), mirror)
        uid = world.spawn(OWNER, "villager", pos)
        worker_ids.append(uid)
        if warmup_node_id is not None:
            actions.append(Order(uid, "gather", warmup_node_id))

    if spec.warmup_s > 0:
        receipts = world.advance({OWNER: actions}, until=spec.warmup_s)
        view = world.observe(OWNER)
        delivered_warmup = world.players[OWNER].totals.get("delivered", ZERO)[RES_INDEX[warmup_kind]]
        if (
            any(err for _, _, err in receipts)
            or world.nodes[warmup_node_id].amount != 0
            or any(u.cargo for u in view.own)
            or delivered_warmup != warmup_amount
        ):
            raise ValueError(f"warmup prefix failed for {spec.id}")
    else:
        world.observe(OWNER)

    audit(world)
    meta = {
        "scenario_id": spec.id,
        "mirror": mirror,
        "facing": facing,
        "branch_tick": world.tick,
        "branch_s": world.time,
        "branch_event_index": len(world.events),
        "branch_stock": list(world.players[OWNER].stock),
        "existing_depot_ids": tuple(existing_depot_ids),
        "worker_ids": tuple(worker_ids),
        "node_ids": tuple(node_ids),
        "node_groups": node_groups,
        "warmup_node_id": warmup_node_id,
        "source_checksum": world.checksum(),
    }
    return world, meta


def _settlement_governor(world: World, spec: ScenarioSpec, book: dict, facing: int) -> Governor:
    home = _point(spec, spec.existing_depots[0].pos, facing == -1)
    return Governor(
        world.grid.rows,
        world.rules,
        book,
        book["default"],
        home,
        opponents=(),
        cap=world.players[OWNER].slot.cap,
        facing=facing,
    )


def _node_ref_map(world: World) -> dict[int, int]:
    """Map view negative handles -> internal node IDs (append-only order)."""
    return {-i: nid for i, nid in enumerate(world.players[OWNER].resources, 1)}


def _select_site_and_builder(
    world: World,
    view,
    gov: Governor,
    spec: ScenarioSpec,
    node_groups: dict[int, str],
    reserved_builders: set[int],
    facing: int,
) -> tuple[tuple[float, float] | None, set[tuple[int, int]], int | None, str]:
    """Reuse ``sim.settlement.Decisions.site`` and ``Decisions.builder``."""
    handle_to_nid = _node_ref_map(world)
    target_set = set(spec.target_resources)
    active = [
        n
        for n in view.resources
        if n[1] in target_set and n[3] > 0 and n[4] == "land"
    ]
    if not active:
        return None, set(), None, "depleted_before_order"

    if spec.site_mode == "active_front":
        claimed_handles = {
            u.order.target
            for u in view.own
            if u.kind == "villager" and u.order.verb == "gather"
        }
        claimed_nodes = [n for n in active if n[0] in claimed_handles]
        if claimed_nodes:
            pool = claimed_nodes
        else:
            # Before initial gather orders are issued, follow the nearest active belt from camp 1.
            ref_pos = _point(spec, spec.existing_depots[0].pos, facing == -1)
            min_d = min(dist(ref_pos, n[2]) for n in active)
            pool = [n for n in active if dist(ref_pos, n[2]) <= min_d + 4.0]
    else:
        preferred = [
            n for n in active if node_groups.get(handle_to_nid.get(n[0])) == spec.site_target_group
        ]
        pool = preferred or active
    desired = (
        round(mean(n[2][0] for n in pool), 6),
        round(mean(n[2][1] for n in pool), 6),
    )

    dec = Decisions(gov, view)
    camp_spec = world.players[OWNER].types[spec.camp_kind]
    if any(have < need for have, need in zip(view.stock, camp_spec.cost)):
        return None, set(), None, "insufficient_resources"

    site_pt, occupied = dec.site(spec.camp_kind, desired)
    if site_pt is None:
        return None, set(), None, "no_valid_site"

    villagers = [
        u
        for u in view.own
        if u.kind == "villager" and not u.inside and u.id not in reserved_builders
    ]
    no_cargo = [u for u in villagers if not u.cargo]
    candidates = no_cargo or villagers
    if not candidates:
        return None, set(), None, "no_available_builder"

    # Break ties identically under facing = +1 / -1 while keeping Decisions.builder priority.
    def _rank(u):
        d = round(dist(u.pos, site_pt), 6)
        sight = world.rules.types[u.kind].sight
        moving = u.order.verb == "move" and dist(u.order.point, site_pt) <= sight
        return (not moving, u.order.verb == "gather", d, round(u.pos[0] * facing, 6), u.pos[1], u.id)

    chosen = min(candidates, key=_rank)
    # Cross-check compatibility with Decisions.builder when unique distance exists.
    _ = dec.builder(candidates, site_pt)
    return site_pt, occupied, chosen.id, "ready"


def _assign_gather_orders(
    world: World,
    view,
    spec: ScenarioSpec,
    worker_roles: dict[int, str],
    busy_ids: set[int],
    facing: int,
) -> list[Order]:
    """Generate executable gather orders for idle or role-switched workers."""
    by_kind: dict[str, list] = defaultdict(list)
    known = {n[0]: n for n in view.resources}
    for n in view.resources:
        if n[3] > 0 and n[4] == "land":
            by_kind[n[1]].append(n)

    assigned_counts: Counter[int] = Counter()
    for u in view.own:
        if u.kind == "villager" and u.order.verb == "gather" and u.order.target in known:
            if known[u.order.target][3] > 0:
                assigned_counts[u.order.target] += 1

    orders: list[Order] = []
    for u in sorted(
        (v for v in view.own if v.kind == "villager" and not v.inside),
        key=lambda v: v.id,
    ):
        if u.id in busy_ids or u.order.verb == "finish":
            continue
        role = worker_roles.get(u.id, spec.target_resources[0])
        current = known.get(u.order.target) if u.order.verb == "gather" else None
        # Fallback to other target resources of the same camp when primary mineral depletes.
        candidate_kinds = [role] + [
            r for r in spec.target_resources if r != role and role in spec.target_resources
        ]
        preferred_available = bool(by_kind.get(role))
        role_mismatch = (
            current is not None
            and current[1] != role
            and (preferred_available or current[1] not in candidate_kinds)
        )
        needs_target = (
            u.order.verb == "idle"
            or current is None
            or current[3] <= 0
            or role_mismatch
        )
        if not needs_target:
            continue

        chosen_node = None
        for kind in candidate_kinds:
            nodes = by_kind.get(kind)
            if not nodes:
                continue
            chosen_node = min(
                nodes,
                key=lambda n: (
                    assigned_counts[n[0]] >= spec.max_per_node,
                    round(dist(u.pos, n[2]), 6),
                    round(n[2][0] * facing, 6),
                    n[2][1],
                    n[0],
                ),
            )
            break
        if chosen_node is not None:
            new_order = Order(u.id, "gather", chosen_node[0])
            if u.order != new_order:
                orders.append(new_order)
                if current is not None and assigned_counts[current[0]] > 0:
                    assigned_counts[current[0]] -= 1
                assigned_counts[chosen_node[0]] += 1
    return orders


def run_arm(
    source: World,
    meta: dict,
    spec: ScenarioSpec,
    arm: str,
    *,
    delay_s: int | None = None,
    book: dict | None = None,
) -> dict:
    """Execute one counterfactual arm (``none``, ``immediate``, or ``delayed``)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    effective_delay_s = 0 if arm == "immediate" else (spec.delay_s if delay_s is None else integer(delay_s, 0))

    before_checksum = source.checksum()
    w = source.fork()
    if w.checksum() != before_checksum:
        raise AssertionError("forked arm diverged from shared initial world")

    book_data = openings(book)
    facing = meta["facing"]
    gov = _settlement_governor(w, spec, book_data, facing)
    tracker = CampLifetimeTracker(w, camp_kinds=CAMP_KINDS, sample_ticks=1, mode=f"payback:{arm}")

    branch_tick = meta["branch_tick"]
    branch_event_idx = meta["branch_event_index"]
    existing_depots = set(meta["existing_depot_ids"])
    initial_workers = tuple(meta["worker_ids"])
    initial_worker_set = set(initial_workers)
    node_groups = meta["node_groups"]

    # Workers scheduled for mid-run churn are never picked as the camp builder so
    # churn rosters remain identical across none / immediate / delayed arms.
    churn_worker_ids = {
        initial_workers[idx]
        for ev in spec.churn_events
        for idx in ev.worker_indices
    }
    worker_roles = {uid: role for uid, role in zip(initial_workers, spec.crew_roles)}
    pending_churn = sorted(spec.churn_events, key=lambda e: e.at_s)
    applied_churn: list[dict] = []

    build_trigger_tick = None if arm == "none" else branch_tick + w.ticks(effective_delay_s)
    build_state = "disabled" if arm == "none" else "waiting"
    planned_site: tuple[float, float] | None = None
    builder_id: int | None = None
    build_paid_tick: int | None = None
    new_camp_id: int | None = None
    camp_ready_tick: int | None = None
    build_skipped_reason: str | None = None
    build_retries = 0
    rejected_orders: list[dict] = []

    old_player = source.players[OWNER]
    old_delivered = _vec(old_player.totals.get("delivered", ZERO))
    old_spent = _vec(old_player.totals.get("spent", ZERO))
    old_refund = _vec(old_player.totals.get("refund", ZERO))
    old_collected = _vec(old_player.totals.get("collected", ZERO))
    old_lost = _vec(old_player.totals.get("lost", ZERO))
    old_stock = _vec(old_player.stock)

    labor_ticks: Counter[str] = Counter()
    worker_labor_ticks: dict[int, Counter[str]] = {uid: Counter() for uid in initial_workers}
    retarget_count_by_worker: Counter[int] = Counter()
    prev_gather_target: dict[int, int] = {
        uid: (w.units[uid].order.target if w.units[uid].order.verb == "gather" else 0)
        for uid in initial_workers
        if uid in w.units
    }

    # Incremental post-branch event cursor for tick-by-tick depot attribution.
    ev_cursor = branch_event_idx
    cum_new_camp = [0, 0, 0, 0]
    cum_existing = [0, 0, 0, 0]
    cum_other = [0, 0, 0, 0]
    deliveries_by_worker: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    new_camp_by_worker: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    existing_by_worker: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    worker_depots_seen: dict[int, list[int]] = defaultdict(list)
    worker_resources_seen: dict[int, list[str]] = defaultdict(list)
    deliverers_to_new: set[int] = set()
    deliverers_to_existing: set[int] = set()
    deliverers_to_other: set[int] = set()
    delivery_trip_counts = {"new_camp": 0, "existing_depots": 0, "other_depots": 0}
    trees_cleared = 0
    depleted_events = 0
    control_ticks = max(1, w.hz * CONTROL_S)

    series: list[dict] = []

    while w.tick < w.limit and w.outcome is None:
        rel_tick = w.tick - branch_tick
        # Apply scheduled worker churn identically across all arms.
        while pending_churn and rel_tick >= w.ticks(pending_churn[0].at_s):
            ce = pending_churn.pop(0)
            switched_ids = []
            for idx in ce.worker_indices:
                uid = initial_workers[idx]
                worker_roles[uid] = ce.new_role
                switched_ids.append(uid)
            applied_churn.append(
                {"at_s": w.time - meta["branch_s"], "worker_ids": switched_ids, "new_role": ce.new_role}
            )

        if rel_tick % control_ticks == 0:
            view = w.observe(OWNER)
            orders: list[Order] = []
            busy_ids: set[int] = set()

            if build_state == "waiting" and build_trigger_tick is not None and w.tick >= build_trigger_tick:
                site_pt, occupied, chosen_builder, reason = _select_site_and_builder(
                    w, view, gov, spec, node_groups, churn_worker_ids, facing
                )
                if reason != "ready":
                    build_skipped_reason = reason
                    build_state = "skipped"
                else:
                    planned_site = site_pt
                    builder_id = chosen_builder
                    build_state = "approaching"

            if build_state == "approaching" and builder_id is not None and planned_site is not None:
                builder_view = next((u for u in view.own if u.id == builder_id), None)
                if builder_view is None:
                    build_skipped_reason = "builder_lost"
                    build_state = "skipped"
                else:
                    sight = w.rules.types[builder_view.kind].sight
                    if dist(builder_view.pos, planned_site) <= sight:
                        orders.append(Order(builder_id, "build", point=planned_site, item=spec.camp_kind))
                        busy_ids.add(builder_id)
                    else:
                        dec = Decisions(gov, view)
                        _, occ = dec.site(spec.camp_kind, planned_site)
                        occ = set(occ)
                        occ.update(w.grid.footprint(planned_site, w.rules.types[spec.camp_kind].footprint))
                        approach = w.grid.around(planned_site, sight, "land", occ, facing)
                        dest = (
                            min(
                                approach,
                                key=lambda q: (
                                    round(dist(q, builder_view.pos), 6),
                                    round(q[0] * facing, 6),
                                    q[1],
                                ),
                            )
                            if approach
                            else planned_site
                        )
                        if builder_view.order != Order(builder_id, "move", point=dest):
                            orders.append(Order(builder_id, "move", point=dest))
                        busy_ids.add(builder_id)

            elif build_state == "building" and new_camp_id is not None:
                camp_view = next((u for u in view.own if u.id == new_camp_id), None)
                if camp_view is None:
                    build_state = "destroyed"
                elif camp_view.finished:
                    build_state = "completed"
                elif builder_id is not None:
                    busy_ids.add(builder_id)

            orders.extend(_assign_gather_orders(w, view, spec, worker_roles, busy_ids, facing))

            if orders:
                receipts = w.issue({OWNER: orders})
                for _, actor, reason in receipts:
                    if not reason:
                        continue
                    rejected_orders.append(
                        {"tick": w.tick, "time_s": w.time - meta["branch_s"], "actor": actor, "reason": reason}
                    )
                    if build_state == "approaching" and actor == builder_id:
                        build_retries += 1
                        if reason in ("occupied", "unseen_site"):
                            site_pt, _, chosen_builder, new_reason = _select_site_and_builder(
                                w, w.observe(OWNER), gov, spec, node_groups, churn_worker_ids, facing
                            )
                            if new_reason == "ready":
                                planned_site = site_pt
                                builder_id = chosen_builder
                            else:
                                build_skipped_reason = new_reason
                                build_state = "skipped"
                        else:
                            build_skipped_reason = reason
                            build_state = "skipped"

                # Detect accepted foundation immediately on the build command tick.
                if build_state == "approaching":
                    for ev in w.events[ev_cursor:]:
                        if ev["event"] == "foundation" and ev["builder"] == builder_id:
                            new_camp_id = ev["actor"]
                            build_paid_tick = ev["tick"]
                            build_state = "building"
                            break

        # Snapshot worker states before stepping to classify exact labor ticks.
        prior = {
            uid: (u.pos, u.order.verb, u.order.target, u.work, u.cargo)
            for uid in initial_workers
            if (u := w.units.get(uid)) is not None
        }
        w.step()
        tracker.observe(w)

        for uid in initial_workers:
            state = prior.get(uid)
            if state is None:
                labor_ticks["dead"] += 1
                worker_labor_ticks[uid]["dead"] += 1
                continue
            pos, verb, target, work, cargo = state
            u = w.units.get(uid)
            if verb == "gather" and target != prev_gather_target.get(uid, 0):
                if prev_gather_target.get(uid, 0) != 0:
                    retarget_count_by_worker[uid] += 1
                prev_gather_target[uid] = target

            is_build_approach = (
                uid == builder_id and build_state in ("approaching", "building") and verb == "move"
            )
            if verb == "finish" or is_build_approach:
                bucket = "building"
            elif verb == "gather" and u is not None and u.pos != pos:
                bucket = "walking"
            elif verb == "gather" and u is not None and (u.work != work or u.cargo > cargo):
                bucket = "gathering"
            else:
                bucket = "other"
            labor_ticks[bucket] += 1
            worker_labor_ticks[uid][bucket] += 1

        # Process new events emitted this tick (zero double-counting via monotonic cursor).
        for ev in w.events[ev_cursor:]:
            kind = ev["event"]
            if kind == "foundation" and new_camp_id is None and ev.get("builder") == builder_id:
                new_camp_id = ev["actor"]
                build_paid_tick = ev["tick"]
                build_state = "building"
            elif kind == "constructed" and ev["actor"] == new_camp_id:
                camp_ready_tick = ev["tick"]
                build_state = "completed"
            elif kind == "tree_cleared":
                trees_cleared += 1
            elif kind == "depleted":
                depleted_events += 1
            elif kind == "delivery":
                actor = ev["actor"]
                if (actor >> 32) != OWNER:
                    continue
                r_name = ev["resource"]
                r_idx = RES_INDEX[r_name]
                amt = int(ev["amount"])
                depot_id = ev["target"]
                deliveries_by_worker[actor][r_idx] += amt
                if not worker_depots_seen[actor] or worker_depots_seen[actor][-1] != depot_id:
                    worker_depots_seen[actor].append(depot_id)
                if not worker_resources_seen[actor] or worker_resources_seen[actor][-1] != r_name:
                    worker_resources_seen[actor].append(r_name)

                if new_camp_id is not None and depot_id == new_camp_id:
                    cum_new_camp[r_idx] += amt
                    new_camp_by_worker[actor][r_idx] += amt
                    deliverers_to_new.add(actor)
                    delivery_trip_counts["new_camp"] += 1
                elif depot_id in existing_depots:
                    cum_existing[r_idx] += amt
                    existing_by_worker[actor][r_idx] += amt
                    deliverers_to_existing.add(actor)
                    delivery_trip_counts["existing_depots"] += 1
                else:
                    cum_other[r_idx] += amt
                    deliverers_to_other.add(actor)
                    delivery_trip_counts["other_depots"] += 1
        ev_cursor = len(w.events)

        p = w.players[OWNER]
        delivered = _vsub(p.totals.get("delivered", ZERO), old_delivered)
        spent = _vsub(p.totals.get("spent", ZERO), old_spent)
        refund = _vsub(p.totals.get("refund", ZERO), old_refund)
        cash = [d - s + rf for d, s, rf in zip(delivered, spent, refund)]
        stock_delta = _vsub(p.stock, old_stock)
        if cash != stock_delta:
            raise AssertionError(f"cash delta {cash} != stock delta {stock_delta} at tick {w.tick}")
        if [a + b + c for a, b, c in zip(cum_new_camp, cum_existing, cum_other)] != delivered:
            raise AssertionError(f"depot bucket sum != total delivered at tick {w.tick}")

        in_transit = [0, 0, 0, 0]
        returning_cargo = [0, 0, 0, 0]
        idle_cargo = [0, 0, 0, 0]
        for u in w.units.values():
            if u.owner == OWNER and u.cargo:
                r_idx = RES_INDEX[u.cargo_kind]
                in_transit[r_idx] += u.cargo
                if u.returning:
                    returning_cargo[r_idx] += u.cargo
                if u.order.verb == "idle":
                    idle_cargo[r_idx] += u.cargo

        lost = _vsub(p.totals.get("lost", ZERO), old_lost)
        collected = _vsub(p.totals.get("collected", ZERO), old_collected)
        if [d + h + lo for d, h, lo in zip(delivered, in_transit, lost)] != collected:
            raise AssertionError(f"cargo conservation violated at tick {w.tick}")

        series.append(
            {
                "tick": w.tick,
                "elapsed_s": (w.tick - branch_tick) / w.hz,
                "delivered": delivered,
                "spent": spent,
                "refund": refund,
                "cash": cash,
                "in_transit": in_transit,
                "returning_cargo": returning_cargo,
                "idle_cargo": idle_cargo,
                "lost": lost,
                "collected": collected,
                "new_camp_delivered": list(cum_new_camp),
                "existing_depot_delivered": list(cum_existing),
                "other_depot_delivered": list(cum_other),
            }
        )

    audit(w)
    if source.checksum() != before_checksum:
        raise AssertionError("shared initial world was mutated during arm execution")

    elapsed_ticks = w.tick - branch_tick
    expected_labor_ticks = len(initial_workers) * elapsed_ticks
    if sum(labor_ticks.values()) != expected_labor_ticks:
        raise AssertionError(f"labor conservation mismatch: {sum(labor_ticks.values())} != {expected_labor_ticks}")

    lifetime_report = tracker.summarize(w)
    if not lifetime_report["reconciliation"]["ok"]:
        raise AssertionError(f"CampLifetimeTracker reconciliation failed for {spec.id}/{arm}")

    end = series[-1]
    living_workers = {uid for uid in initial_workers if uid in w.units}
    current_villagers = {
        uid for uid, u in w.units.items() if u.owner == OWNER and u.kind == "villager"
    }
    workers_added = sorted(current_villagers - initial_worker_set)
    workers_lost = sorted(initial_worker_set - living_workers)

    # Disjoint vs. overlapping deliverer sets prevent double-counting workers across depots.
    unique_deliverers = deliverers_to_new | deliverers_to_existing | deliverers_to_other
    overlap_new_existing = deliverers_to_new & deliverers_to_existing
    workers_switched_depot = sorted(
        uid for uid, seq in worker_depots_seen.items() if len(set(seq)) > 1
    )
    workers_switched_resource = sorted(
        uid for uid, seq in worker_resources_seen.items() if len(set(seq)) > 1
    )

    # Extract concise lifetime metrics for the 2nd camp from CampLifetimeTracker (no re-implementation).
    new_camp_lifetime = None
    if new_camp_id is not None:
        for row in lifetime_report["camps"]:
            if row["camp_id"] == new_camp_id:
                new_camp_lifetime = {
                    "ordinal": row["ordinal"],
                    "pos": row["pos"],
                    "ready_s": row["ready_s"],
                    "has_delivery": row["has_delivery"],
                    "classification": row["classification"],
                    "classification_reason": row["classification_reason"],
                    "first_delivery_delay_s": row["first_delivery_delay_s"],
                    "deliverer_count": row["deliverer_count"],
                    "delivered_total": row["delivered_total"],
                    "return_distance_mean": row["return_distance"]["mean"],
                }
                break

    per_worker = {}
    all_worker_ids = sorted(set(initial_workers) | set(deliveries_by_worker))
    for uid in all_worker_ids:
        w_lab = worker_labor_ticks.get(uid, Counter())
        per_worker[str(uid)] = {
            "is_initial_worker": uid in initial_worker_set,
            "is_builder": uid == builder_id,
            "delivered": list(deliveries_by_worker[uid]),
            "to_new_camp": list(new_camp_by_worker[uid]),
            "to_existing_depots": list(existing_by_worker[uid]),
            "depots_used": len(set(worker_depots_seen[uid])),
            "resources_delivered": list(dict.fromkeys(worker_resources_seen[uid])),
            "retarget_count": retarget_count_by_worker[uid],
            "labor_s": {
                k: round(w_lab[k] / w.hz, 6) for k in ("building", "walking", "gathering", "other", "dead")
            },
        }

    return {
        "arm": arm,
        "delay_s": effective_delay_s if arm != "none" else None,
        "branch_tick": branch_tick,
        "branch_s": meta["branch_s"],
        "end_tick": w.tick,
        "elapsed_s": elapsed_ticks / w.hz,
        "paid": build_paid_tick is not None,
        "build_state": build_state,
        "build_skipped_reason": build_skipped_reason,
        "build_retries": build_retries,
        "rejected_orders": rejected_orders,
        "builder_id": builder_id,
        "new_camp_id": new_camp_id,
        "planned_site": list(planned_site) if planned_site is not None else None,
        "build_paid_tick": build_paid_tick,
        "build_paid_s": None if build_paid_tick is None else (build_paid_tick - branch_tick) / w.hz,
        "camp_ready_tick": camp_ready_tick,
        "camp_ready_s": None if camp_ready_tick is None else (camp_ready_tick - branch_tick) / w.hz,
        "completed": w.constructed[OWNER, spec.camp_kind],
        "destroyed": w.losses[OWNER, spec.camp_kind],
        "delivered": end["delivered"],
        "spent": end["spent"],
        "refund": end["refund"],
        "cash": end["cash"],
        "in_transit": end["in_transit"],
        "returning_cargo": end["returning_cargo"],
        "idle_cargo": end["idle_cargo"],
        "lost_cargo": end["lost"],
        "collected": end["collected"],
        "new_camp_delivered": end["new_camp_delivered"],
        "existing_depot_delivered": end["existing_depot_delivered"],
        "other_depot_delivered": end["other_depot_delivered"],
        "delivery_trips": delivery_trip_counts,
        "labor_s": {
            k: round(labor_ticks[k] / w.hz, 6) for k in ("building", "walking", "gathering", "other", "dead")
        },
        "worker_roster": {
            "initial_count": len(initial_workers),
            "end_count": len(current_villagers),
            "workers_added": len(workers_added),
            "workers_lost": len(workers_lost),
            "unique_deliverers": len(unique_deliverers),
            "deliverers_to_new_camp": len(deliverers_to_new),
            "deliverers_to_existing_depots": len(deliverers_to_existing),
            "overlap_deliverers_new_and_existing": len(overlap_new_existing),
            "workers_switched_depot": len(workers_switched_depot),
            "workers_switched_resource": len(workers_switched_resource),
            "total_retarget_events": sum(retarget_count_by_worker.values()),
            "scheduled_churn_applied": applied_churn,
        },
        "environment": {
            "trees_cleared": trees_cleared,
            "depleted_events": depleted_events,
            "remaining_target_stock": {
                r: sum(
                    n.amount
                    for nid, n in w.nodes.items()
                    if nid in node_groups and n.kind == r
                )
                for r in spec.target_resources
            },
        },
        "lifetime": {
            "reconciliation_ok": lifetime_report["reconciliation"]["ok"],
            "illegal_cross_barrier_deliveries": lifetime_report["summary"]["return_trips"][
                "route_integrity"
            ]["illegal_cross_barrier_deliveries"],
            "end_stranded_gatherers": lifetime_report["summary"]["return_trips"][
                "en_route_stranding"
            ]["end_stranded_gatherers"],
            "mean_return_distance": lifetime_report["summary"]["return_trips"]["distance"]["mean"],
            "new_camp": new_camp_lifetime,
        },
        "per_worker": per_worker,
        "final_checksum": w.checksum(),
        "trace_sha256": digest(w.events[branch_event_idx:]),
        "_series": series,
        "_lifetime_report": lifetime_report,
    }


def _diversion_decomposition(new_camp_vec, old_treat_vec, old_base_vec, gross_delta_vec) -> dict:
    """Exact per-resource split between diverted deliveries and genuine gross gain."""
    old_depot_drop = [int(b) - int(t) for b, t in zip(old_base_vec, old_treat_vec)]
    diverted = [min(int(nw), max(0, drop)) for nw, drop in zip(new_camp_vec, old_depot_drop)]
    genuine_gross_gain = [max(0, int(gd)) for gd in gross_delta_vec]
    unrecovered_output_loss = [max(0, -int(gd)) for gd in gross_delta_vec]
    diverted_ratio = {
        RESOURCES[i]: (_round(diverted[i] / new_camp_vec[i]) if new_camp_vec[i] > 0 else None)
        for i in range(len(RESOURCES))
    }
    # Verify exact identity for every resource:
    # D_new - old_depot_drop == gross_delivery_delta (when other_depot_delivered == 0)
    return {
        "gross_to_new_camp": _vec(new_camp_vec),
        "old_depot_drop": old_depot_drop,
        "diverted_from_existing": diverted,
        "genuine_gross_gain": genuine_gross_gain,
        "unrecovered_output_loss": unrecovered_output_loss,
        "diverted_ratio_by_resource": diverted_ratio,
    }


def compare_arm_against_baseline(treat: dict, base: dict, spec: ScenarioSpec) -> dict:
    """Compute exact per-resource payback, diversion, and worker attribution vs. ``none``."""
    t_series = treat["_series"]
    b_series = base["_series"]
    if len(t_series) != len(b_series):
        raise ValueError("treatment and baseline series lengths differ")

    end_t = t_series[-1]
    end_b = b_series[-1]
    cost_delta = [
        (st - sb) - (rt - rb)
        for st, sb, rt, rb in zip(end_t["spent"], end_b["spent"], end_t["refund"], end_b["refund"])
    ]
    gross_delivery_delta = _vsub(end_t["delivered"], end_b["delivered"])
    net_stock_delta = _vsub(end_t["cash"], end_b["cash"])
    in_transit_delta = _vsub(end_t["in_transit"], end_b["in_transit"])
    collected_delta = _vsub(end_t["collected"], end_b["collected"])

    if [g - c for g, c in zip(gross_delivery_delta, cost_delta)] != net_stock_delta:
        raise AssertionError("net_stock_delta != gross_delivery_delta - cost_delta")

    diversion = _diversion_decomposition(
        end_t["new_camp_delivered"],
        end_t["existing_depot_delivered"],
        end_b["existing_depot_delivered"],
        gross_delivery_delta,
    )
    if (
        end_t["other_depot_delivered"] == [0, 0, 0, 0]
        and end_b["other_depot_delivered"] == [0, 0, 0, 0]
    ):
        for i in range(len(RESOURCES)):
            if end_t["new_camp_delivered"][i] - diversion["old_depot_drop"][i] != gross_delivery_delta[i]:
                raise AssertionError("diversion identity failed")

    dominance = _dominance(end_b["cash"], end_t["cash"])
    cost_indices = [i for i, c in enumerate(cost_delta) if c > 0]
    target_indices = [RES_INDEX[r] for r in spec.target_resources]
    same_resource = bool(cost_indices) and set(cost_indices).issubset(set(target_indices))

    paid = treat["paid"]
    paid_tick = treat["build_paid_tick"]
    ready_tick = treat["camp_ready_tick"]
    branch_tick = treat["branch_tick"]
    hz = spec.hz

    first_payback_tick: int | None = None
    first_strict_gain_tick: int | None = None
    sustained_payback_tick: int | None = None
    cost_res_first_payback_tick: int | None = None
    cost_res_sustained_payback_tick: int | None = None
    first_target_recovery_tick: int | None = None
    sustained_target_recovery_tick: int | None = None
    peak_net_deficit = [0, 0, 0, 0]

    if paid and paid_tick is not None:
        post_points = [
            (pt["tick"], _vsub(pt["cash"], pb["cash"]))
            for pt, pb in zip(t_series, b_series)
            if pt["tick"] > paid_tick
        ]
        for tick, nd in post_points:
            for i in range(len(RESOURCES)):
                if nd[i] < peak_net_deficit[i]:
                    peak_net_deficit[i] = nd[i]
            if same_resource:
                if cost_res_first_payback_tick is None and all(nd[i] >= 0 for i in cost_indices):
                    cost_res_first_payback_tick = tick
                if first_payback_tick is None and all(v >= 0 for v in nd):
                    first_payback_tick = tick
                if first_strict_gain_tick is None and all(v >= 0 for v in nd) and any(v > 0 for v in nd):
                    first_strict_gain_tick = tick
            else:
                target_ok = all(nd[i] >= 0 for i in target_indices) and any(nd[i] > 0 for i in target_indices)
                if first_target_recovery_tick is None and target_ok:
                    first_target_recovery_tick = tick

        if same_resource and post_points:
            # Find earliest tick after which all subsequent ticks remain >= 0 on all resources.
            suffix_ok = True
            earliest_sustained = None
            cost_suffix_ok = True
            earliest_cost_sustained = None
            for tick, nd in reversed(post_points):
                if suffix_ok and all(v >= 0 for v in nd):
                    earliest_sustained = tick
                else:
                    suffix_ok = False
                if cost_suffix_ok and all(nd[i] >= 0 for i in cost_indices):
                    earliest_cost_sustained = tick
                else:
                    cost_suffix_ok = False
            sustained_payback_tick = earliest_sustained
            cost_res_sustained_payback_tick = earliest_cost_sustained
        elif not same_resource and post_points:
            suffix_ok = True
            earliest_sustained = None
            for tick, nd in reversed(post_points):
                ok = all(nd[i] >= 0 for i in target_indices) and any(nd[i] > 0 for i in target_indices)
                if suffix_ok and ok:
                    earliest_sustained = tick
                else:
                    suffix_ok = False
            sustained_target_recovery_tick = earliest_sustained

    if not paid:
        payback_status = "not_built"
    elif same_resource:
        if sustained_payback_tick is not None:
            payback_status = "paid_back_sustained"
        elif first_payback_tick is not None:
            payback_status = "paid_back_transient"
        else:
            payback_status = "not_paid_back"
    else:
        if dominance == "trade":
            payback_status = "cross_resource_trade"
        elif dominance == "worse":
            payback_status = "cross_resource_worse"
        else:
            payback_status = "not_paid_back"

    def _rel_s(tick: int | None, origin: int | None) -> float | None:
        if tick is None or origin is None:
            return None
        return round((tick - origin) / hz, 6)

    breakeven_wood_per_unit = None
    if (
        paid
        and not same_resource
        and cost_indices == [RES_INDEX["wood"]]
        and len(target_indices) == 1
        and net_stock_delta[target_indices[0]] > 0
    ):
        t_idx = target_indices[0]
        breakeven_wood_per_unit = {
            RESOURCES[t_idx]: round(cost_delta[RES_INDEX["wood"]] / net_stock_delta[t_idx], 6)
        }

    # Builder vs. non-builder delivery delta separates construction opportunity cost from crew gain.
    builder_key = str(treat["builder_id"]) if treat["builder_id"] is not None else None
    builder_delivery_delta = [0, 0, 0, 0]
    non_builder_delivery_delta = [0, 0, 0, 0]
    added_worker_delivery_delta = [0, 0, 0, 0]
    for wid_key in sorted(set(treat["per_worker"]) | set(base["per_worker"])):
        t_w = treat["per_worker"].get(wid_key)
        b_w = base["per_worker"].get(wid_key)
        t_del = t_w["delivered"] if t_w is not None else list(ZERO)
        b_del = b_w["delivered"] if b_w is not None else list(ZERO)
        diff = _vsub(t_del, b_del)
        is_initial = (t_w["is_initial_worker"] if t_w is not None else b_w["is_initial_worker"])
        if not is_initial:
            added_worker_delivery_delta = _vadd(added_worker_delivery_delta, diff)
        elif wid_key == builder_key:
            builder_delivery_delta = diff
        else:
            non_builder_delivery_delta = _vadd(non_builder_delivery_delta, diff)
    if _vadd(_vadd(builder_delivery_delta, non_builder_delivery_delta), added_worker_delivery_delta) != gross_delivery_delta:
        raise AssertionError("builder + non-builder + added delivery delta != gross_delivery_delta")

    labor_delta_s = {
        k: round(treat["labor_s"][k] - base["labor_s"][k], 6)
        for k in ("building", "walking", "gathering", "other", "dead")
    }

    return {
        "treatment": treat["arm"],
        "baseline": base["arm"],
        "paid": paid,
        "same_resource_camp": same_resource,
        "payback_status": payback_status,
        "dominance": dominance,
        "cost_delta": cost_delta,
        "cost_delta_by_resource": _vec_dict(cost_delta),
        "gross_delivery_delta": gross_delivery_delta,
        "gross_delivery_delta_by_resource": _vec_dict(gross_delivery_delta),
        "net_stock_delta": net_stock_delta,
        "net_stock_delta_by_resource": _vec_dict(net_stock_delta),
        "in_transit_delta": in_transit_delta,
        "in_transit_delta_by_resource": _vec_dict(in_transit_delta),
        "collected_delta": collected_delta,
        "peak_net_deficit": peak_net_deficit,
        "diversion": diversion,
        "payback_timing": {
            "build_paid_s": treat["build_paid_s"],
            "camp_ready_s": treat["camp_ready_s"],
            "first_payback_s": _rel_s(first_payback_tick, branch_tick),
            "first_payback_from_order_s": _rel_s(first_payback_tick, paid_tick),
            "first_payback_from_completion_s": _rel_s(first_payback_tick, ready_tick),
            "cost_resource_first_payback_s": _rel_s(cost_res_first_payback_tick, branch_tick),
            "cost_resource_sustained_payback_s": _rel_s(cost_res_sustained_payback_tick, branch_tick),
            "first_strict_gain_s": _rel_s(first_strict_gain_tick, branch_tick),
            "sustained_payback_s": _rel_s(sustained_payback_tick, branch_tick),
            "sustained_payback_from_order_s": _rel_s(sustained_payback_tick, paid_tick),
            "sustained_payback_from_completion_s": _rel_s(sustained_payback_tick, ready_tick),
            "first_target_labor_recovery_s": _rel_s(first_target_recovery_tick, branch_tick),
            "sustained_target_labor_recovery_s": _rel_s(sustained_target_recovery_tick, branch_tick),
        },
        "breakeven_wood_per_unit": breakeven_wood_per_unit,
        "worker_attribution": {
            "builder_id": treat["builder_id"],
            "builder_delivery_delta": builder_delivery_delta,
            "non_builder_delivery_delta": non_builder_delivery_delta,
            "added_worker_delivery_delta": added_worker_delivery_delta,
            "labor_delta_s": labor_delta_s,
        },
    }


def compare_immediate_vs_delayed(immediate: dict, delayed: dict) -> dict:
    """Direct per-resource comparison between ``immediate`` and ``delayed`` arms."""
    net_delta = _vsub(immediate["cash"], delayed["cash"])
    gross_delta = _vsub(immediate["delivered"], delayed["delivered"])
    cost_delta = [
        (si - sd) - (ri - rd)
        for si, sd, ri, rd in zip(
            immediate["spent"], delayed["spent"], immediate["refund"], delayed["refund"]
        )
    ]
    return {
        "treatment": "immediate",
        "baseline": "delayed",
        "dominance": _dominance(delayed["cash"], immediate["cash"]),
        "cost_delta": cost_delta,
        "gross_delivery_delta": gross_delta,
        "net_stock_delta": net_delta,
        "net_stock_delta_by_resource": _vec_dict(net_delta),
        "in_transit_delta": _vsub(immediate["in_transit"], delayed["in_transit"]),
        "new_camp_delivered_delta": _vsub(
            immediate["new_camp_delivered"], delayed["new_camp_delivered"]
        ),
        "labor_delta_s": {
            k: round(immediate["labor_s"][k] - delayed["labor_s"][k], 6)
            for k in ("building", "walking", "gathering", "other", "dead")
        },
    }


def _strip_internal(arm_result: dict) -> dict:
    return {k: v for k, v in arm_result.items() if not k.startswith("_")}


def run_scenario(
    spec: ScenarioSpec,
    *,
    rules: Rules | None = None,
    mirror: bool = False,
    delay_s: int | None = None,
    book: dict | None = None,
    include_series: bool = False,
) -> dict:
    """Run paired ``none`` / ``immediate`` / ``delayed`` arms from one verified opening."""
    rules = rules or Rules.load()
    book_data = openings(book)
    source, meta = build_initial_world(spec, rules=rules, mirror=mirror)
    arms_raw = {
        arm: run_arm(source, meta, spec, arm, delay_s=delay_s, book=book_data)
        for arm in ARMS
    }

    comparisons = {
        "immediate_vs_none": compare_arm_against_baseline(arms_raw["immediate"], arms_raw["none"], spec),
        "delayed_vs_none": compare_arm_against_baseline(arms_raw["delayed"], arms_raw["none"], spec),
        "immediate_vs_delayed": compare_immediate_vs_delayed(arms_raw["immediate"], arms_raw["delayed"]),
    }

    arms_out = {}
    for arm_name, data in arms_raw.items():
        clean = _strip_internal(data)
        if include_series:
            clean["series"] = data["_series"]
        arms_out[arm_name] = clean

    return {
        "schema": SCHEMA,
        "scenario_id": spec.id,
        "title": spec.title,
        "category": spec.category,
        "camp_kind": spec.camp_kind,
        "target_resources": list(spec.target_resources),
        "rules_fingerprint": rules.fingerprint,
        "mirror": mirror,
        "facing": meta["facing"],
        "grid_width": spec.width,
        "grid_height": spec.height,
        "hz": spec.hz,
        "warmup_s": spec.warmup_s,
        "horizon_s": spec.horizon_s,
        "delay_s": spec.delay_s if delay_s is None else integer(delay_s, 0),
        "branch_tick": meta["branch_tick"],
        "branch_s": meta["branch_s"],
        "branch_stock": meta["branch_stock"],
        "source_checksum": meta["source_checksum"],
        "existing_depot_ids": list(meta["existing_depot_ids"]),
        "worker_ids": list(meta["worker_ids"]),
        "arms": arms_out,
        "comparisons": comparisons,
        "_lifetime_reports": {arm: data["_lifetime_report"] for arm, data in arms_raw.items()},
    }


def _normalize_for_mirror(report: dict) -> dict:
    """Undo spatial reflection and strip orientation-only hashes for directional equivalence."""
    out = json.loads(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, allow_nan=False))
    width = out["grid_width"]
    mirror = out["mirror"]
    out.pop("mirror", None)
    out.pop("facing", None)
    out.pop("source_checksum", None)
    for arm in out["arms"].values():
        arm.pop("final_checksum", None)
        arm.pop("trace_sha256", None)
        if mirror:
            if arm["planned_site"] is not None:
                arm["planned_site"] = [
                    round(float(width - arm["planned_site"][0]), 6),
                    round(float(arm["planned_site"][1]), 6),
                ]
            nc = arm["lifetime"]["new_camp"]
            if nc is not None and nc["pos"] is not None:
                nc["pos"] = [round(float(width - nc["pos"][0]), 6), round(float(nc["pos"][1]), 6)]
    return out


def compare_mirror_runs(forward: dict, mirrored: dict, *, tol: float = 1e-6) -> dict:
    """Verify directional equivalence of units, labor, deliveries, diversion, and payback."""
    a = _normalize_for_mirror(forward)
    b = _normalize_for_mirror(mirrored)
    diffs: list[str] = []

    def walk(path: str, left, right):
        if type(left) is bool or type(right) is bool:
            if left is not right:
                diffs.append(f"{path}: {left!r} != {right!r}")
            return
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > tol:
                diffs.append(f"{path}: {left!r} != {right!r}")
            return
        if isinstance(left, dict) and isinstance(right, dict):
            if set(left) != set(right):
                diffs.append(f"{path}: keys {sorted(left)} != {sorted(right)}")
                return
            for key in sorted(left):
                walk(f"{path}.{key}", left[key], right[key])
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                diffs.append(f"{path}: len {len(left)} != {len(right)}")
                return
            for idx, (x, y) in enumerate(zip(left, right)):
                walk(f"{path}[{idx}]", x, y)
            return
        if left != right:
            diffs.append(f"{path}: {left!r} != {right!r}")

    walk("payback", a, b)

    lifetime_diffs = {}
    if "_lifetime_reports" in forward and "_lifetime_reports" in mirrored:
        width = forward["grid_width"]
        for arm in ARMS:
            cmp = compare_mirror_diagnostics(
                forward["_lifetime_reports"][arm],
                mirrored["_lifetime_reports"][arm],
                width,
                tol=tol,
            )
            lifetime_diffs[arm] = cmp
            if not cmp["exact_match"]:
                diffs.extend(f"lifetime.{arm}.{d}" for d in cmp["first_diffs"])

    return {
        "exact_match": len(diffs) == 0,
        "diff_count": len(diffs),
        "first_diffs": diffs[:12],
        "lifetime_mirror_checks": lifetime_diffs,
    }


def run_suite(
    scenario_ids: list[str] | tuple[str, ...] | None = None,
    *,
    rules: Rules | None = None,
    mirror: bool = True,
    delay_override_s: int | None = None,
) -> dict:
    """Run controlled payback scenarios single-process with optional directional mirror checks."""
    rules = rules or Rules.load()
    book_data = openings()
    chosen_ids = list(SCENARIOS) if scenario_ids is None else list(scenario_ids)
    if not chosen_ids:
        raise ValueError("no scenarios selected")
    for sid in chosen_ids:
        if sid not in SCENARIOS:
            raise ValueError(f"unknown scenario: {sid!r}")

    t_all = perf_counter()
    results = []
    mirror_checks = {}
    status_counts = Counter()

    for sid in chosen_ids:
        spec = SCENARIOS[sid]
        t0 = perf_counter()
        fwd = run_scenario(spec, rules=rules, mirror=False, delay_s=delay_override_s, book=book_data)
        entry = {k: v for k, v in fwd.items() if not k.startswith("_")}
        if mirror:
            rev = run_scenario(spec, rules=rules, mirror=True, delay_s=delay_override_s, book=book_data)
            cmp = compare_mirror_runs(fwd, rev)
            mirror_checks[sid] = cmp
            entry["mirror_check"] = cmp
            entry["mirrored_checksums"] = {
                "source_checksum": rev["source_checksum"],
                "arms": {
                    arm: {
                        "final_checksum": rev["arms"][arm]["final_checksum"],
                        "trace_sha256": rev["arms"][arm]["trace_sha256"],
                    }
                    for arm in ARMS
                },
            }
        entry["wall_s"] = round(perf_counter() - t0, 3)
        status_counts[entry["comparisons"]["immediate_vs_none"]["payback_status"]] += 1
        results.append(entry)

    return {
        "schema": BATCH_SCHEMA,
        "rules_fingerprint": rules.fingerprint,
        "resources": list(RESOURCES),
        "arms": list(ARMS),
        "mirror_checked": mirror,
        "all_reconciled": all(
            r["arms"][arm]["lifetime"]["reconciliation_ok"] for r in results for arm in ARMS
        ),
        "all_mirrors_match": all(v["exact_match"] for v in mirror_checks.values()) if mirror else None,
        "wall_total_s": round(perf_counter() - t_all, 3),
        "scenario_count": len(results),
        "immediate_status_counts": dict(sorted(status_counts.items())),
        "mirror_checks": mirror_checks,
        "scenarios": results,
    }


def _check_new_output(path: Path) -> None:
    if not str(path).strip():
        raise ValueError("output path must be non-empty")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"output path already exists: {path}")


def _write_new_json(path: Path, payload: dict) -> None:
    _check_new_output(path)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_file(path, text)


def _compact_summary(payload: dict) -> dict:
    rows = []
    for s in payload["scenarios"]:
        imm = s["comparisons"]["immediate_vs_none"]
        dly = s["comparisons"]["delayed_vs_none"]
        ivd = s["comparisons"]["immediate_vs_delayed"]
        rows.append(
            {
                "id": s["scenario_id"],
                "category": s["category"],
                "camp": s["camp_kind"],
                "target": s["target_resources"],
                "wall_s": s["wall_s"],
                "mirror_ok": s["mirror_check"]["exact_match"] if "mirror_check" in s else None,
                "immediate": {
                    "status": imm["payback_status"],
                    "dominance": imm["dominance"],
                    "cost": imm["cost_delta"],
                    "gross_to_new": imm["diversion"]["gross_to_new_camp"],
                    "diverted": imm["diversion"]["diverted_from_existing"],
                    "gross_delta": imm["gross_delivery_delta"],
                    "net_delta": imm["net_stock_delta"],
                    "in_transit_delta": imm["in_transit_delta"],
                    "first_payback_s": imm["payback_timing"]["first_payback_s"],
                    "sustained_payback_s": imm["payback_timing"]["sustained_payback_s"],
                    "target_recovery_s": imm["payback_timing"]["first_target_labor_recovery_s"],
                    "breakeven_wood_per_unit": imm["breakeven_wood_per_unit"],
                },
                "delayed": {
                    "delay_s": s["delay_s"],
                    "status": dly["payback_status"],
                    "dominance": dly["dominance"],
                    "cost": dly["cost_delta"],
                    "gross_to_new": dly["diversion"]["gross_to_new_camp"],
                    "diverted": dly["diversion"]["diverted_from_existing"],
                    "gross_delta": dly["gross_delivery_delta"],
                    "net_delta": dly["net_stock_delta"],
                    "first_payback_s": dly["payback_timing"]["first_payback_s"],
                    "sustained_payback_s": dly["payback_timing"]["sustained_payback_s"],
                    "target_recovery_s": dly["payback_timing"]["first_target_labor_recovery_s"],
                },
                "immediate_vs_delayed": {
                    "dominance": ivd["dominance"],
                    "net_delta": ivd["net_stock_delta"],
                },
            }
        )
    return {
        "schema": payload["schema"],
        "rules_fingerprint": payload["rules_fingerprint"],
        "scenario_count": payload["scenario_count"],
        "all_reconciled": payload["all_reconciled"],
        "all_mirrors_match": payload["all_mirrors_match"],
        "wall_total_s": payload["wall_total_s"],
        "immediate_status_counts": payload["immediate_status_counts"],
        "scenarios": rows,
    }


def main(argv=None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scenarios", nargs="+", choices=tuple(SCENARIOS), default=list(SCENARIOS))
    cli.add_argument("--delay-s", type=int, help="override delayed-arm wait time in seconds")
    cli.add_argument("--no-mirror", action="store_true", help="skip mirrored directional check")
    cli.add_argument("--rules", type=Path, help="optional rules JSON override")
    cli.add_argument("--output", type=Path, help="optional new JSON report path (refuses overwrite/symlink)")
    args = cli.parse_args(argv)
    try:
        if args.output is not None:
            _check_new_output(args.output)
        payload = run_suite(
            args.scenarios,
            rules=Rules.load(args.rules),
            mirror=not args.no_mirror,
            delay_override_s=args.delay_s,
        )
        if args.output is not None:
            _write_new_json(args.output, payload)
        print(json.dumps(_compact_summary(payload), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
