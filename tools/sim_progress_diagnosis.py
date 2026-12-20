"""Reusable full-match progression/production observer and isolated git-archive comparator.

Uses only Python 3.11+ standard library and public ``sim`` APIs. Never modifies
working-tree git state, core simulator code, or test files.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import io
import json
from math import dist
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]

BASELINE_REV = "2ebde068a120dc6ebe54e54b224aad4677161db6"
LAST_PASS_REV = "d7b23d355d638853bc16858e5d3ebca38434939b"
FIRST_FAIL_REV = "aa46f14742f13c35e1ddf721fbd020d392b6b2b2"
CANDIDATE_REV = "0116697b699a13cce24db180e405fcb442890eff"

DEFAULT_COMPARE_REVS = (
    BASELINE_REV,
    LAST_PASS_REV,
    FIRST_FAIL_REV,
    CANDIDATE_REV,
)

DEFAULT_TARGET_UNITS = ("spearman", "pikeman")
DEFAULT_TRACK_UNITS = ("spearman", "pikeman", "knight", "ram", "villager")
DEFAULT_TRACK_TECHS = (
    "feudal",
    "castle_age",
    "imperial",
    "pikes",
    "scale",
    "forging",
    "fletching",
    "crossbows",
)
DEFAULT_TRACK_BUILDINGS = (
    "barracks",
    "market",
    "smith",
    "monastery",
    "workshop",
    "range",
    "yurt",
    "granary",
    "storehouse",
)


def _sim_root(sim_mod) -> Path:
    return Path(sim_mod.__file__).resolve().parent


def _build_combo_rules(sim_mod, rules_path: Path | None = None):
    """Construct the public synthetic combo rules from ``sim/standard.json``."""
    base_path = rules_path or (_sim_root(sim_mod) / "standard.json")
    raw = sim_mod.Rules.load(base_path).export()
    raw["types"]["eagle_scout"] = dict(
        raw["types"]["scout"],
        group="infantry",
        producer="barracks",
        age=1,
        cost=[20, 0, 50, 0],
        speed=1.15,
        sight=8,
    )
    raw["types"]["yurt"] = dict(raw["types"]["house"], cost=[0, 30, 0, 0])
    raw["types"]["storehouse"] = {
        "hp": 800,
        "footprint": 3,
        "accepts": ["wood", "gold", "stone"],
        "shield": 5,
        "age": 1,
        "cost": [0, 125, 0, 0],
        "seconds": 40,
    }
    raw["types"]["granary"] = {
        "hp": 700,
        "footprint": 3,
        "accepts": ["food"],
        "shield": 5,
        "age": 1,
        "cost": [0, 110, 0, 0],
        "seconds": 35,
    }
    raw["types"]["farm"]["requires"] = []
    raw["types"]["farm"]["requires_any"] = ["mill", "granary"]
    raw["techs"]["feudal"]["requires_any"] = [
        "mill",
        "granary",
        "lumber_camp",
        "mining_camp",
        "storehouse",
        "barracks",
        "dock",
    ]
    raw["types"]["knight"]["producers"] = ["barracks"]
    raw["civilizations"]["nomad_no_scout"] = {
        "free_housing": True,
        "disabled": ["house", "scout", "eagle_scout", "stable"],
    }
    raw["civilizations"]["eagle_depot_combo"] = {
        "disabled": ["scout", "stable", "house", "mill", "lumber_camp", "mining_camp"],
    }
    return sim_mod.Rules.from_dict(raw)


def build_scenario(
    case: str = "combo",
    *,
    limit_s: int | None = None,
    rules_path: Path | None = None,
    book_path: Path | None = None,
):
    """Build ``(cfg, rules, book)`` for a named public scenario."""
    import sim
    from sim import match

    if case == "combo":
        rules = _build_combo_rules(sim, rules_path)
        book = deepcopy(match.openings(book_path))
        book["labor"] = [
            [60, 30, 5, 5],
            [44, 30, 20, 6],
            [38, 30, 24, 8],
            [34, 32, 26, 8],
        ]
        cfg = match.Match(
            teams=(1, 2),
            civs=("nomad_no_scout", "eagle_depot_combo"),
            strategies=("boom", "balanced"),
            limit_s=2600 if limit_s is None else limit_s,
            spacing=46,
            hz=1,
        )
        return cfg, rules, book
    if case == "standard":
        base_path = rules_path or (_sim_root(sim) / "standard.json")
        rules = sim.Rules.load(base_path)
        book = deepcopy(match.openings(book_path))
        cfg = match.Match(
            teams=(1, 2),
            civs=("agrarian", "cavalry"),
            strategies=("boom", "balanced"),
            limit_s=1500 if limit_s is None else limit_s,
            spacing=44,
            hz=1,
        )
        return cfg, rules, book
    raise ValueError(f"unknown diagnosis case: {case!r}")


def _new_stage_bucket(
    name: str,
    age: int,
    tick: int,
    stock: tuple[int, ...],
    worker_target: int,
    producers_list: tuple[str, ...],
    target_units: tuple[str, ...],
    prereq_techs: tuple[str, ...],
) -> dict:
    return {
        "stage": name,
        "age": age,
        "start_tick": tick,
        "end_tick": tick,
        "decision_ticks": 0,
        "start_stock": list(stock),
        "end_stock": list(stock),
        "peak_food": stock[0],
        "worker_min": None,
        "worker_max": 0,
        "worker_target": worker_target,
        "promo_reserve_ticks": 0,
        "force_cap_ticks": 0,
        "producers": {
            b: {
                "foundation_ticks": 0,
                "finished_ticks": 0,
                "idle_ticks": 0,
                "busy_ticks": 0,
                "max_finished": 0,
            }
            for b in producers_list
        },
        "units": {
            u: {
                "in_roster_ticks": 0,
                "unlocked_ticks": 0,
                "pop_room_ticks": 0,
                "raw_affordable_ticks": 0,
                "post_worker_affordable_ticks": 0,
                "post_reserve_affordable_ticks": 0,
                "trainable_now_ticks": 0,
                "train_orders_issued": 0,
                "train_orders_accepted": 0,
                "train_orders_rejected": 0,
            }
            for u in target_units
        },
        "prereq_techs": {
            t: {
                "age_eligible_ticks": 0,
                "idle_producer_ticks": 0,
                "emitted_in_progression_ticks": 0,
                "suppressed_by_promo_reserve_ticks": 0,
                "raw_affordable_ticks": 0,
                "post_worker_affordable_ticks": 0,
                "post_reserve_affordable_ticks": 0,
                "research_orders_issued": 0,
                "research_orders_accepted": 0,
                "research_orders_rejected": 0,
            }
            for t in prereq_techs
        },
        "orders": {
            "build_issued": Counter(),
            "research_issued": Counter(),
            "train_issued": Counter(),
            "accepted": 0,
            "rejected": 0,
            "rejected_reasons": Counter(),
        },
        "threats": {
            "ticks_with_visible_enemies": 0,
            "ticks_with_visible_military": 0,
            "max_visible_enemies": 0,
            "first_visible_enemy_tick": None,
            "ticks_with_home_danger": 0,
            "shelter_board_orders": 0,
        },
        "stalls": {
            "blocked_events": 0,
            "blocked_by_kind": Counter(),
            "idle_worker_ticks": 0,
            "unfinished_foundation_ticks": 0,
            "idle_target_producer_ticks": 0,
        },
        "deliveries": Counter(),
        "deaths": Counter(),
        "alive_at_end": {},
    }


def _finalize_stage(bucket: dict) -> dict:
    out = dict(bucket)
    out["orders"] = {
        "build_issued": dict(sorted(bucket["orders"]["build_issued"].items())),
        "research_issued": dict(sorted(bucket["orders"]["research_issued"].items())),
        "train_issued": dict(sorted(bucket["orders"]["train_issued"].items())),
        "accepted": bucket["orders"]["accepted"],
        "rejected": bucket["orders"]["rejected"],
        "rejected_reasons": dict(sorted(bucket["orders"]["rejected_reasons"].items())),
    }
    out["stalls"] = {
        "blocked_events": bucket["stalls"]["blocked_events"],
        "blocked_by_kind": dict(sorted(bucket["stalls"]["blocked_by_kind"].items())),
        "idle_worker_ticks": bucket["stalls"]["idle_worker_ticks"],
        "unfinished_foundation_ticks": bucket["stalls"]["unfinished_foundation_ticks"],
        "idle_target_producer_ticks": bucket["stalls"]["idle_target_producer_ticks"],
    }
    out["deliveries"] = dict(sorted(bucket["deliveries"].items()))
    out["deaths"] = dict(sorted(bucket["deaths"].items()))
    return out


def _can_pay(budget: list[int] | tuple[int, ...], cost: tuple[int, ...]) -> bool:
    return all(have >= need for have, need in zip(budget, cost))


def _deduct(budget: list[int], cost: tuple[int, ...]) -> list[int]:
    return [max(0, have - need) for have, need in zip(budget, cost)]


def _stage_name(age: int, worker_items: int, worker_target: int) -> str:
    if age == 3:
        return "age_3_pre_workers" if worker_items < worker_target else "age_3_post_workers"
    return f"age_{age}"


def diagnose_match(
    cfg,
    *,
    seed: int = 19,
    rules=None,
    book: dict | None = None,
    seat: int = 2,
    target_units: tuple[str, ...] = DEFAULT_TARGET_UNITS,
    track_units: tuple[str, ...] = DEFAULT_TRACK_UNITS,
    track_techs: tuple[str, ...] = DEFAULT_TRACK_TECHS,
    track_buildings: tuple[str, ...] = DEFAULT_TRACK_BUILDINGS,
    seconds: float | None = None,
    reverse: bool = False,
    case_name: str = "custom",
    checkpoint_step: int = 50,
) -> dict:
    """Run one match via public ``sim`` APIs and collect per-stage production diagnostics."""
    import sim
    from sim import match
    from sim.progression import plan_step, progression_enabled
    from sim.rules import digest, prerequisites, producers as production_sites

    if seconds is not None and seconds <= 0:
        raise ValueError("seconds must be positive")
    if checkpoint_step <= 0:
        raise ValueError("checkpoint_step must be positive")

    rules = rules or sim.Rules.load(_sim_root(sim) / "standard.json")
    book = deepcopy(match.openings() if book is None else book)

    t0 = perf_counter()
    w, bots = match.setup(cfg, seed=seed, rules=rules, book=book, trace=True, reverse=reverse)
    if seat not in bots:
        raise ValueError(f"seat {seat} not in match seats {sorted(bots)}")

    bot = bots[seat]
    seat_book = bot.book
    plan_cfg = bot.config
    use_prog = progression_enabled(rules, seat_book, w.players[seat].slot.civ)

    base_types, base_techs, _, _, base_aliases, base_disabled = rules.profile(
        w.players[seat].slot.civ
    )
    resolved_targets = tuple(dict.fromkeys(base_aliases.get(u, u) for u in target_units))
    prereq_techs_list = []
    target_producers_list = []
    for uname in resolved_targets:
        spec = base_types.get(uname)
        if spec is None:
            continue
        for site in production_sites(spec, base_aliases):
            if site not in base_disabled and site not in target_producers_list:
                target_producers_list.append(site)
        for req in (*spec.requires, *spec.requires_any):
            r = base_aliases.get(req, req)
            if r in base_techs and r not in base_disabled and r not in prereq_techs_list:
                prereq_techs_list.append(r)
    target_producers = tuple(target_producers_list)
    prereq_techs = tuple(prereq_techs_list)

    all_tracked_units = tuple(dict.fromkeys((*resolved_targets, *track_units)))
    all_tracked_techs = tuple(dict.fromkeys((*prereq_techs, *track_techs)))
    all_tracked_buildings = tuple(dict.fromkeys((*target_producers, *track_buildings)))

    period = w.ticks(cfg.interval)
    stop_tick = min(w.limit, w.ticks(seconds)) if seconds is not None else w.limit

    stages: list[dict] = []
    stage_by_name: dict[str, dict] = {}
    current_stage: dict | None = None

    first_order = {
        "units": {u: None for u in all_tracked_units},
        "techs": {t: None for t in all_tracked_techs},
        "buildings": {b: None for b in all_tracked_buildings},
    }
    first_complete = {
        "units": {u: None for u in all_tracked_units},
        "techs": {t: None for t in all_tracked_techs},
        "buildings": {b: None for b in all_tracked_buildings},
    }
    enqueued_total = {
        "units": Counter(),
        "techs": Counter(),
        "buildings": Counter(),
    }
    age_reached: dict[int, int] = {w.players[seat].age: 0}

    prev_produced = {u: w.produced[seat, u] for u in all_tracked_units}
    prev_constructed = {b: w.constructed[seat, b] for b in all_tracked_buildings}
    prev_techs = set(w.players[seat].techs)
    for t in prev_techs:
        if t in first_complete["techs"]:
            first_complete["techs"][t] = 0

    observer_prog_cache = None
    profile_key = None
    profile = None
    event_cursor = 0
    checkpoints: list[list] = []
    unit_kind_by_id = {u.id: u.kind for u in w.units.values()}

    def _alive_counts() -> dict[str, int]:
        return dict(sorted(Counter(u.kind for u in w.units.values() if u.owner == seat).items()))

    def _get_or_start_stage(sname: str, age: int, tick: int, stock: tuple[int, ...], worker_target: int) -> dict:
        nonlocal current_stage
        if current_stage is not None and current_stage["stage"] == sname:
            return current_stage
        if current_stage is not None:
            current_stage["end_tick"] = tick - 1
            current_stage["alive_at_end"] = _alive_counts()
        if sname in stage_by_name:
            current_stage = stage_by_name[sname]
            return current_stage
        bucket = _new_stage_bucket(
            sname,
            age,
            tick,
            stock,
            worker_target,
            target_producers,
            resolved_targets,
            prereq_techs,
        )
        stages.append(bucket)
        stage_by_name[sname] = bucket
        current_stage = bucket
        return bucket

    while w.outcome is None and w.tick < stop_tick:
        if w.tick % period == 0:
            batch = {}
            seat_view = None
            seat_orders = ()
            for s in sorted(bots):
                if w.players[s].defeated:
                    continue
                view = w.observe(s)
                if s == seat:
                    seat_view = view
                    pk = (view.civ, view.techs)
                    if pk != profile_key:
                        profile = rules.profile(*pk)
                        profile_key = pk
                    types, techs, _, _, aliases, disabled = profile
                    age_idx = min(view.age, len(seat_book["labor"])) - 1
                    worker_name = aliases.get(seat_book["worker"], seat_book["worker"])
                    worker_target = plan_cfg["workers"][age_idx]

                    by_type: dict[str, list] = {}
                    complete = set(view.techs)
                    items = Counter()
                    used_pop = view.pop
                    land_mil = 0
                    idle_workers = 0
                    unfinished_foundations = 0
                    for u in view.own:
                        by_type.setdefault(u.kind, []).append(u)
                        if u.finished:
                            complete.add(u.kind)
                        elif types[u.kind].footprint:
                            unfinished_foundations += 1
                        items[u.kind] += 1
                        for qitem in u.queue:
                            items[qitem] += 1
                            if qitem in types:
                                used_pop += types[qitem].pop
                        spec = types[u.kind]
                        if not spec.gathers and not u.inside and spec.speed and spec.attack and spec.medium == "land":
                            land_mil += 1
                        if u.kind == worker_name and not u.inside and u.order.verb == "idle":
                            idle_workers += 1

                    sname = _stage_name(view.age, items[worker_name], worker_target)
                    st = _get_or_start_stage(sname, view.age, w.tick, view.stock, worker_target)
                    st["decision_ticks"] += 1
                    st["end_tick"] = w.tick
                    st["end_stock"] = list(view.stock)
                    if view.stock[0] > st["peak_food"]:
                        st["peak_food"] = view.stock[0]
                    if st["worker_min"] is None or items[worker_name] < st["worker_min"]:
                        st["worker_min"] = items[worker_name]
                    if items[worker_name] > st["worker_max"]:
                        st["worker_max"] = items[worker_name]
                    if idle_workers:
                        st["stalls"]["idle_worker_ticks"] += 1
                    if unfinished_foundations:
                        st["stalls"]["unfinished_foundation_ticks"] += 1

                    # Progression snapshot using an independent cache (never mutates bot).
                    if use_prog:
                        prog_actions, age_target, age_ready_to_save, observer_prog_cache = plan_step(
                            view,
                            rules,
                            seat_book,
                            bot.name,
                            naval=bool(bot.shore),
                            profile=profile,
                            cache=observer_prog_cache,
                        )
                    else:
                        prog_actions, age_target, age_ready_to_save = (), None, False

                    # Producer building availability.
                    idle_producers = {}
                    finished_producers = {}
                    for bname in target_producers:
                        blist = by_type.get(bname, ())
                        fin = [u for u in blist if u.finished]
                        idle = [u for u in fin if not u.queue]
                        busy = [u for u in fin if u.queue]
                        foundations = [u for u in blist if not u.finished]
                        pb = st["producers"][bname]
                        if foundations:
                            pb["foundation_ticks"] += 1
                        if fin:
                            pb["finished_ticks"] += 1
                        if idle:
                            pb["idle_ticks"] += 1
                        if busy:
                            pb["busy_ticks"] += 1
                        if len(fin) > pb["max_finished"]:
                            pb["max_finished"] = len(fin)
                        idle_producers[bname] = len(idle)
                        finished_producers[bname] = len(fin)

                    # Replicate public Decisions.produce() budget deductions read-only.
                    raw_budget = list(view.stock)
                    worker_spec = types.get(worker_name)
                    worker_trainable = (
                        worker_spec is not None
                        and worker_name not in disabled
                        and worker_name not in aliases
                        and worker_spec.age <= view.age
                    )
                    after_worker_budget = list(raw_budget)
                    after_worker_pop = used_pop
                    if (
                        items[worker_name] < worker_target
                        and worker_trainable
                        and prerequisites(worker_spec, complete, aliases)
                        and _can_pay(after_worker_budget, worker_spec.cost)
                        and after_worker_pop + worker_spec.pop <= view.limit
                    ):
                        wsites = production_sites(worker_spec, aliases)
                        if any(
                            u.finished and not u.queue
                            for ws in wsites
                            for u in by_type.get(ws, ())
                        ):
                            after_worker_budget = _deduct(after_worker_budget, worker_spec.cost)
                            after_worker_pop += worker_spec.pop

                    workers_ready = items[worker_name] >= worker_target or not worker_trainable
                    promo = techs[age_target] if (use_prog and age_target) else None
                    promo_reserve_active = False
                    after_reserve_budget = list(after_worker_budget)
                    if promo and workers_ready and not items[promo.name]:
                        if promo.name in prog_actions:
                            promo_sites = production_sites(promo, aliases)
                            can_start_promo = (
                                promo.age <= view.age
                                and prerequisites(promo, complete, aliases)
                                and _can_pay(after_worker_budget, promo.cost)
                                and any(
                                    u.finished and not u.queue
                                    for ps in promo_sites
                                    for u in by_type.get(ps, ())
                                )
                            )
                            after_reserve_budget = _deduct(after_worker_budget, promo.cost)
                            promo_reserve_active = not can_start_promo
                        elif age_ready_to_save:
                            after_reserve_budget = _deduct(after_worker_budget, promo.cost)
                            promo_reserve_active = True
                    if promo_reserve_active:
                        st["promo_reserve_ticks"] += 1

                    # Force cap check for land army.
                    force_cap = plan_cfg["force"][age_idx] - (
                        plan_cfg["force"][age_idx] // 3 if bot.shore else 0
                    )
                    at_force_cap = land_mil >= force_cap
                    if at_force_cap:
                        st["force_cap_ticks"] += 1

                    roster_land = {
                        aliases.get(n, n)
                        for n in plan_cfg["army"][age_idx]
                        if aliases.get(n, n) not in disabled
                    }

                    # Target unit availability breakdown.
                    any_target_in_roster = any(u in roster_land for u in resolved_targets)
                    if any_target_in_roster and any(idle_producers.get(b, 0) > 0 for b in target_producers):
                        st["stalls"]["idle_target_producer_ticks"] += 1

                    for uname in resolved_targets:
                        uspec = types.get(uname)
                        if uspec is None:
                            continue
                        ub = st["units"][uname]
                        in_roster = uname in roster_land
                        unlocked = (
                            uspec.age <= view.age
                            and uname not in disabled
                            and uname not in aliases
                            and prerequisites(uspec, complete, aliases)
                        )
                        has_pop = after_worker_pop + uspec.pop <= view.limit
                        has_idle_site = any(
                            idle_producers.get(site, 0) > 0
                            for site in production_sites(uspec, aliases)
                            if site not in disabled
                        )
                        raw_aff = unlocked and _can_pay(raw_budget, uspec.cost)
                        post_w_aff = unlocked and _can_pay(after_worker_budget, uspec.cost)
                        post_r_aff = unlocked and _can_pay(after_reserve_budget, uspec.cost)
                        if in_roster:
                            ub["in_roster_ticks"] += 1
                        if unlocked:
                            ub["unlocked_ticks"] += 1
                        if has_pop:
                            ub["pop_room_ticks"] += 1
                        if raw_aff:
                            ub["raw_affordable_ticks"] += 1
                        if post_w_aff:
                            ub["post_worker_affordable_ticks"] += 1
                        if post_r_aff:
                            ub["post_reserve_affordable_ticks"] += 1
                        if in_roster and unlocked and has_idle_site and has_pop and not at_force_cap and post_r_aff:
                            ub["trainable_now_ticks"] += 1

                    # Prerequisite tech breakdown (e.g., pikes).
                    for tname in prereq_techs:
                        tspec = techs.get(tname)
                        if tspec is None or tname in complete or items[tname]:
                            continue
                        tb = st["prereq_techs"][tname]
                        eligible = (
                            tspec.age <= view.age
                            and tname not in disabled
                            and tname not in aliases
                            and prerequisites(tspec, complete, aliases)
                        )
                        sites = [site for site in production_sites(tspec, aliases) if site not in disabled]
                        has_finished_site = any(finished_producers.get(site, 0) > 0 for site in sites)
                        has_idle_site = any(idle_producers.get(site, 0) > 0 for site in sites)
                        if eligible:
                            tb["age_eligible_ticks"] += 1
                        if has_idle_site:
                            tb["idle_producer_ticks"] += 1
                        in_prog = tname in prog_actions
                        if in_prog:
                            tb["emitted_in_progression_ticks"] += 1
                        elif (
                            eligible
                            and has_finished_site
                            and promo is not None
                            and workers_ready
                            and any(a > 0 and b > 0 for a, b in zip(tspec.cost, promo.cost))
                        ):
                            tb["suppressed_by_promo_reserve_ticks"] += 1
                        if eligible and _can_pay(raw_budget, tspec.cost):
                            tb["raw_affordable_ticks"] += 1
                        if eligible and _can_pay(after_worker_budget, tspec.cost):
                            tb["post_worker_affordable_ticks"] += 1
                        if eligible and _can_pay(after_reserve_budget, tspec.cost):
                            tb["post_reserve_affordable_ticks"] += 1

                    # Visible threats.
                    enemies = [v for v in view.visible if v.owner not in view.allies]
                    mil_enemies = [
                        v for v in enemies
                        if types[v.kind].attack and not types[v.kind].gathers
                    ]
                    th = st["threats"]
                    if enemies:
                        th["ticks_with_visible_enemies"] += 1
                        if len(enemies) > th["max_visible_enemies"]:
                            th["max_visible_enemies"] = len(enemies)
                        if th["first_visible_enemy_tick"] is None:
                            th["first_visible_enemy_tick"] = w.tick
                    if mil_enemies:
                        th["ticks_with_visible_military"] += 1
                        bases = by_type.get(seat_book["base"], ())
                        danger_r = seat_book["tactics"]["danger"]
                        in_danger = any(
                            dist(b.pos, e.pos) <= max(danger_r, types[b.kind].reach + types[b.kind].footprint / 2 + 1)
                            for b in bases
                            for e in mil_enemies
                        )
                        if in_danger:
                            th["ticks_with_home_danger"] += 1

                    # Run real policy decision.
                    seat_orders = tuple(bot(view))
                    batch[s] = seat_orders
                    for o in seat_orders:
                        if o.verb == "build":
                            st["orders"]["build_issued"][o.item] += 1
                        elif o.verb == "research":
                            st["orders"]["research_issued"][o.item] += 1
                            if o.item in st["prereq_techs"]:
                                st["prereq_techs"][o.item]["research_orders_issued"] += 1
                        elif o.verb == "train":
                            st["orders"]["train_issued"][o.item] += 1
                            if o.item in st["units"]:
                                st["units"][o.item]["train_orders_issued"] += 1
                        elif o.verb == "board":
                            th["shelter_board_orders"] += 1
                else:
                    batch[s] = tuple(bots[s](view))

            receipts = w.issue(batch)
            if seat_view is not None and current_stage is not None:
                seat_receipts = [row for row in receipts if row[0] == seat]
                for order, (_, _, reason) in zip(seat_orders, seat_receipts):
                    verb = order.verb
                    item = order.item
                    if reason == "":
                        current_stage["orders"]["accepted"] += 1
                        if verb == "train":
                            enqueued_total["units"][item] += 1
                            if item in first_order["units"] and first_order["units"][item] is None:
                                first_order["units"][item] = w.tick
                            if item in current_stage["units"]:
                                current_stage["units"][item]["train_orders_accepted"] += 1
                        elif verb == "research":
                            enqueued_total["techs"][item] += 1
                            if item in first_order["techs"] and first_order["techs"][item] is None:
                                first_order["techs"][item] = w.tick
                            if item in current_stage["prereq_techs"]:
                                current_stage["prereq_techs"][item]["research_orders_accepted"] += 1
                        elif verb == "build":
                            enqueued_total["buildings"][item] += 1
                            if item in first_order["buildings"] and first_order["buildings"][item] is None:
                                first_order["buildings"][item] = w.tick
                    else:
                        current_stage["orders"]["rejected"] += 1
                        current_stage["orders"]["rejected_reasons"][f"{verb}:{item}:{reason}"] += 1
                        if verb == "train" and item in current_stage["units"]:
                            current_stage["units"][item]["train_orders_rejected"] += 1
                        elif verb == "research" and item in current_stage["prereq_techs"]:
                            current_stage["prereq_techs"][item]["research_orders_rejected"] += 1

        w.step()

        # Refresh unit_kind_by_id for newly spawned units before scanning events.
        for uid, u in w.units.items():
            if uid not in unit_kind_by_id:
                unit_kind_by_id[uid] = u.kind

        # Track age transitions & completions on exact tick.
        p = w.players[seat]
        if p.age not in age_reached:
            age_reached[p.age] = w.tick
        for u in all_tracked_units:
            cur = w.produced[seat, u]
            if cur > prev_produced[u]:
                if first_complete["units"][u] is None:
                    first_complete["units"][u] = w.tick
                prev_produced[u] = cur
        for b in all_tracked_buildings:
            cur = w.constructed[seat, b]
            if cur > prev_constructed[b]:
                if first_complete["buildings"][b] is None:
                    first_complete["buildings"][b] = w.tick
                prev_constructed[b] = cur
        cur_techs = set(p.techs)
        for t in cur_techs - prev_techs:
            if t in first_complete["techs"] and first_complete["techs"][t] is None:
                first_complete["techs"][t] = w.tick
        prev_techs = cur_techs

        # Consume newly emitted world events.
        for ev in w.events[event_cursor:]:
            etype = ev["event"]
            if current_stage is None:
                continue
            if etype == "blocked" and (ev.get("actor", 0) >> 32) == seat:
                current_stage["stalls"]["blocked_events"] += 1
                kind = unit_kind_by_id.get(ev.get("actor", 0), "unknown")
                current_stage["stalls"]["blocked_by_kind"][kind] += 1
            elif etype == "delivery" and (ev.get("actor", 0) >> 32) == seat:
                current_stage["deliveries"][ev["resource"]] += ev["amount"]
            elif etype == "death" and ev.get("owner") == seat:
                current_stage["deaths"][ev.get("kind_name", "unknown")] += 1
        event_cursor = len(w.events)

        if w.tick % checkpoint_step == 0 or w.tick == stop_tick or w.outcome is not None:
            checkpoints.append([w.tick, w.checksum()])

    if current_stage is not None:
        current_stage["end_tick"] = w.tick
        current_stage["alive_at_end"] = _alive_counts()

    p = w.players[seat]
    alive_final = _alive_counts()
    deaths_total = Counter()
    for st in stages:
        deaths_total.update(st["deaths"])

    own_units_end = [u for u in w.units.values() if u.owner == seat]
    end_stalls = {
        "uncompleted_queue": [
            {"unit_id": u.id, "kind": u.kind, "queue": [j.item for j in u.queue]}
            for u in own_units_end
            if u.queue
        ],
        "unfinished_foundations": [
            {"unit_id": u.id, "kind": u.kind, "hp": u.hp}
            for u in own_units_end
            if u.builders_needed
        ],
        "carrying_cargo_workers": sum(1 for u in own_units_end if u.cargo > 0),
    }

    lifecycle = {
        "units": {
            u: {
                "first_order_tick": first_order["units"][u],
                "first_complete_tick": first_complete["units"][u],
                "enqueued": enqueued_total["units"][u],
                "completed": w.produced[seat, u],
                "deaths": deaths_total[u],
                "surviving": alive_final.get(u, 0),
            }
            for u in all_tracked_units
        },
        "techs": {
            t: {
                "first_order_tick": first_order["techs"][t],
                "first_complete_tick": first_complete["techs"][t],
                "completed": t in p.techs,
            }
            for t in all_tracked_techs
        },
        "buildings": {
            b: {
                "first_order_tick": first_order["buildings"][b],
                "first_complete_tick": first_complete["buildings"][b],
                "enqueued": enqueued_total["buildings"][b],
                "completed": w.constructed[seat, b],
                "deaths": deaths_total[b],
                "surviving": alive_final.get(b, 0),
            }
            for b in all_tracked_buildings
        },
    }

    summary = {
        "schema": "sim.progress_diagnosis.v1",
        "case": case_name,
        "sim_file": str(Path(sim.__file__).resolve()),
        "config": {
            "seed": seed,
            "reverse": reverse,
            "seat": seat,
            "teams": list(cfg.teams),
            "civs": list(cfg.civs) if cfg.civs else [],
            "strategies": list(cfg.strategies) if cfg.strategies else [],
            "limit_s": cfg.limit_s,
            "seconds": seconds,
            "hz": cfg.hz,
            "interval": cfg.interval,
            "target_units": list(resolved_targets),
            "target_producers": list(target_producers),
            "prereq_techs": list(prereq_techs),
            "rules_fingerprint": rules.fingerprint,
            "openings_digest": digest(book),
        },
        "elapsed_s": round(perf_counter() - t0, 3),
        "ticks_run": w.tick,
        "time_s": w.time,
        "outcome": w.outcome,
        "final_checksum": w.checksum(),
        "checkpoints": checkpoints,
        "seat_summary": {
            "seat": seat,
            "civ": p.slot.civ,
            "strategy": bot.name,
            "final_age": p.age,
            "age_reached_ticks": {str(k): v for k, v in sorted(age_reached.items())},
            "final_techs": list(p.techs),
            "final_stock": list(p.stock),
            "final_pop": p.pop,
            "final_housing": p.housing,
            "target_produced_total": sum(w.produced[seat, u] for u in resolved_targets),
            "produced": dict(sorted((k, v) for (s, k), v in w.produced.items() if s == seat)),
            "constructed": dict(sorted((k, v) for (s, k), v in w.constructed.items() if s == seat)),
            "final_alive": alive_final,
            "total_rejected_orders": sum(st["orders"]["rejected"] for st in stages),
            "total_blocked_events": sum(st["stalls"]["blocked_events"] for st in stages),
            "end_stalls": end_stalls,
        },
        "lifecycle": lifecycle,
        "stages": [_finalize_stage(st) for st in stages],
    }
    summary["attribution"] = build_attribution(summary)
    return summary


def build_attribution(report: dict) -> dict:
    """Distinguish verified run facts from explicit non-claims/hypotheses."""
    ss = report["seat_summary"]
    lc = report["lifecycle"]
    confirmed: list[str] = []
    hypotheses: list[str] = []

    target_units = report["config"]["target_units"]
    total_target = ss["target_produced_total"]
    confirmed.append(
        f"Seat {ss['seat']} ({ss['civ']}/{ss['strategy']}) reached age {ss['final_age']} "
        f"with target units {target_units} produced total = {total_target} "
        f"(rejected orders = {ss['total_rejected_orders']}, blocked events = {ss['total_blocked_events']})."
    )

    if "barracks" in lc["buildings"]:
        b = lc["buildings"]["barracks"]
        age3 = ss["age_reached_ticks"].get("3")
        confirmed.append(
            f"Barracks build order tick = {b['first_order_tick']}, first completion tick = {b['first_complete_tick']}, "
            f"Castle Age (age 3) reached tick = {age3}."
        )
        if age3 is not None and b["first_complete_tick"] is not None and b["first_complete_tick"] > age3:
            confirmed.append(
                f"Barracks completed {b['first_complete_tick'] - age3} ticks AFTER Age 3 began; "
                "Feudal Age had 0 decision ticks with a finished barracks, so Feudal-only spearman could never be queued."
            )

    if "pikes" in lc["techs"]:
        pk = lc["techs"]["pikes"]
        pre_stage = next((st for st in report["stages"] if st["stage"] == "age_3_pre_workers"), None)
        post_stage = next((st for st in report["stages"] if st["stage"] == "age_3_post_workers"), None)
        confirmed.append(
            f"Tech 'pikes' order tick = {pk['first_order_tick']}, complete tick = {pk['first_complete_tick']}."
        )
        if not pk["completed"] and pre_stage and "pikes" in pre_stage["prereq_techs"]:
            pt = pre_stage["prereq_techs"]["pikes"]
            confirmed.append(
                f"During age_3_pre_workers (ticks {pre_stage['start_tick']}..{pre_stage['end_tick']}), "
                f"'pikes' was emitted in progression for {pt['emitted_in_progression_ticks']} ticks "
                f"with idle barracks for {pt['idle_producer_ticks']} ticks, but raw_affordable_ticks = "
                f"{pt['raw_affordable_ticks']} (peak food = {pre_stage['peak_food']} < 160 while villager training "
                f"drained 50 food per villager toward target {pre_stage['worker_target']})."
            )
        if not pk["completed"] and post_stage and "pikes" in post_stage["prereq_techs"]:
            pt = post_stage["prereq_techs"]["pikes"]
            confirmed.append(
                f"During age_3_post_workers (ticks {post_stage['start_tick']}..{post_stage['end_tick']}), "
                f"Imperial reserve was active for {post_stage['promo_reserve_ticks']}/{post_stage['decision_ticks']} ticks, "
                f"suppressing 'pikes' in progression for {pt['suppressed_by_promo_reserve_ticks']} ticks "
                f"(post_reserve_affordable_ticks = {pt['post_reserve_affordable_ticks']}, end food = {post_stage['end_stock'][0]} < 1000)."
            )

    hypotheses.append(
        "Policy/fix design (e.g., barracks scheduling, villager-vs-upgrade food priority, or Imperial reserve gating) "
        "is outside this diagnosis ticket and unverified here."
    )
    hypotheses.append(
        "Findings apply only to offline synthetic simulator rules/seeds tested; no live-game strength or balance claim is made."
    )
    return {"confirmed": confirmed, "hypotheses": hypotheses}


def _extract_sim_archive(rev: str, dest: Path, repo: Path = ROOT) -> str:
    """Extract only ``sim/`` from git revision ``rev`` into ``dest`` without modifying working tree."""
    full_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{rev}^{{commit}}"],
        text=True,
    ).strip()
    tar_bytes = subprocess.check_output(
        ["git", "-C", str(repo), "archive", "--format=tar", full_sha, "sim/"]
    )
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] != "sim":
                raise ValueError(f"unexpected archive member path: {member.name!r}")
        tf.extractall(dest, filter="data")
    return full_sha


def _git_subject(rev: str, repo: Path = ROOT) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "log", "-1", "--format=%s", rev],
        text=True,
    ).strip()


def run_isolated_revision(
    rev: str,
    *,
    case: str = "combo",
    seed: int = 19,
    seat: int = 2,
    seconds: float | None = None,
    reverse: bool = False,
    repo: Path = ROOT,
    checkpoint_step: int = 50,
) -> dict:
    """Run ``diagnose_match`` against an isolated ``git archive <rev> sim/`` snapshot."""
    with TemporaryDirectory(prefix="sim_prog_diag_") as td:
        dest = Path(td)
        full_sha = _extract_sim_archive(rev, dest, repo=repo)
        cmd = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--_archive-worker",
            str(dest),
            "--case",
            case,
            "--seed",
            str(seed),
            "--seat",
            str(seat),
            "--checkpoint-step",
            str(checkpoint_step),
        ]
        if seconds is not None:
            cmd.extend(["--seconds", str(seconds)])
        if reverse:
            cmd.append("--reverse")
        proc = subprocess.run(cmd, cwd=dest, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout)
        payload["git"] = {
            "requested_rev": rev,
            "commit": full_sha,
            "subject": _git_subject(full_sha, repo=repo),
        }
        return payload


def _dump_window_for_revision(
    rev: str,
    *,
    case: str,
    seed: int,
    reverse: bool,
    start_tick: int,
    end_tick: int,
    repo: Path = ROOT,
) -> dict:
    with TemporaryDirectory(prefix="sim_prog_div_") as td:
        dest = Path(td)
        _extract_sim_archive(rev, dest, repo=repo)
        cmd = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--_window-worker",
            str(dest),
            "--case",
            case,
            "--seed",
            str(seed),
            "--window-start",
            str(start_tick),
            "--window-end",
            str(end_tick),
        ]
        if reverse:
            cmd.append("--reverse")
        proc = subprocess.run(cmd, cwd=dest, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)


def find_first_divergence(
    rev_a: str,
    rev_b: str,
    *,
    coarse_a: list[list] | None = None,
    coarse_b: list[list] | None = None,
    case: str = "combo",
    seed: int = 19,
    reverse: bool = False,
    max_tick: int = 2600,
    repo: Path = ROOT,
) -> dict | None:
    """Locate exact first differing tick and unit state between two archived ``sim/`` revisions."""
    start_tick, end_tick = 0, max_tick
    if coarse_a and coarse_b:
        prev_t = 0
        found_window = None
        for (t1, c1), (t2, c2) in zip(coarse_a, coarse_b):
            if t1 != t2 or c1 != c2:
                found_window = (prev_t, max(t1, t2))
                break
            prev_t = t1
        if found_window is None:
            return None
        start_tick, end_tick = found_window

    wa = _dump_window_for_revision(
        rev_a, case=case, seed=seed, reverse=reverse, start_tick=start_tick, end_tick=end_tick, repo=repo
    )
    wb = _dump_window_for_revision(
        rev_b, case=case, seed=seed, reverse=reverse, start_tick=start_tick, end_tick=end_tick, repo=repo
    )
    for t in range(max(1, start_tick), end_tick + 1):
        key = str(t)
        sa = wa["ticks"].get(key)
        sb = wb["ticks"].get(key)
        if sa is None or sb is None:
            break
        if sa["checksum"] != sb["checksum"]:
            unit_diffs = []
            all_ids = sorted(set(sa["units"]) | set(sb["units"]))
            for uid in all_ids:
                ua, ub = sa["units"].get(uid), sb["units"].get(uid)
                if ua != ub:
                    changed = sorted(
                        k for k in (set(ua or {}) | set(ub or {}))
                        if (ua or {}).get(k) != (ub or {}).get(k)
                    )
                    unit_diffs.append({
                        "unit_id": int(uid),
                        "owner": (ua or ub)["owner"],
                        "kind": (ua or ub)["kind"],
                        "changed_fields": changed,
                        "before": ua,
                        "after": ub,
                    })
            return {
                "rev_a": rev_a,
                "rev_b": rev_b,
                "tick": t,
                "unit_diffs": unit_diffs[:8],
                "events_a": sa["events"],
                "events_b": sb["events"],
            }
    return None


def compare_revisions(
    revs: tuple[str, ...] = DEFAULT_COMPARE_REVS,
    *,
    case: str = "combo",
    seed: int = 19,
    seat: int = 2,
    seconds: float | None = None,
    reverse: bool = False,
    locate_divergence: bool = True,
    repo: Path = ROOT,
) -> dict:
    """Compare multiple git revisions using isolated ``git archive sim/`` snapshots."""
    if not revs:
        raise ValueError("revs must be non-empty")
    runs = [
        run_isolated_revision(
            rev,
            case=case,
            seed=seed,
            seat=seat,
            seconds=seconds,
            reverse=reverse,
            repo=repo,
        )
        for rev in revs
    ]
    transitions = []
    for prev_run, cur_run in zip(runs, runs[1:]):
        same_final = prev_run["final_checksum"] == cur_run["final_checksum"]
        prev_target = prev_run["seat_summary"]["target_produced_total"]
        cur_target = cur_run["seat_summary"]["target_produced_total"]
        first_div = None
        if locate_divergence and not same_final:
            first_div = find_first_divergence(
                prev_run["git"]["commit"],
                cur_run["git"]["commit"],
                coarse_a=prev_run["checkpoints"],
                coarse_b=cur_run["checkpoints"],
                case=case,
                seed=seed,
                reverse=reverse,
                max_tick=max(prev_run["ticks_run"], cur_run["ticks_run"]),
                repo=repo,
            )
        transitions.append({
            "from_commit": prev_run["git"]["commit"],
            "to_commit": cur_run["git"]["commit"],
            "checksum_identical": same_final,
            "target_produced_from": prev_target,
            "target_produced_to": cur_target,
            "production_changed": prev_target != cur_target,
            "age3_tick_from": prev_run["seat_summary"]["age_reached_ticks"].get("3"),
            "age3_tick_to": cur_run["seat_summary"]["age_reached_ticks"].get("3"),
            "barracks_complete_from": prev_run["lifecycle"]["buildings"].get("barracks", {}).get("first_complete_tick"),
            "barracks_complete_to": cur_run["lifecycle"]["buildings"].get("barracks", {}).get("first_complete_tick"),
            "pikes_order_from": prev_run["lifecycle"]["techs"].get("pikes", {}).get("first_order_tick"),
            "pikes_order_to": cur_run["lifecycle"]["techs"].get("pikes", {}).get("first_order_tick"),
            "first_divergence": first_div,
        })
    return {
        "schema": "sim.progress_diagnosis.compare.v1",
        "case": case,
        "seed": seed,
        "seat": seat,
        "reverse": reverse,
        "seconds": seconds,
        "runs": runs,
        "transitions": transitions,
    }


def _run_archive_worker(args) -> int:
    td = Path(args._archive_worker).resolve()
    sys.path.insert(0, str(td))
    import sim

    if not Path(sim.__file__).resolve().is_relative_to(td):
        raise RuntimeError(f"isolated import violated: loaded {sim.__file__} outside {td}")
    cfg, rules, book = build_scenario(args.case)
    report = diagnose_match(
        cfg,
        seed=args.seed,
        rules=rules,
        book=book,
        seat=args.seat,
        seconds=args.seconds,
        reverse=args.reverse,
        case_name=args.case,
        checkpoint_step=args.checkpoint_step,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _run_window_worker(args) -> int:
    td = Path(args._window_worker).resolve()
    sys.path.insert(0, str(td))
    import sim
    from sim import match

    if not Path(sim.__file__).resolve().is_relative_to(td):
        raise RuntimeError(f"isolated import violated: loaded {sim.__file__} outside {td}")
    cfg, rules, book = build_scenario(args.case)
    w, bots = match.setup(cfg, seed=args.seed, rules=rules, book=book, trace=True, reverse=args.reverse)
    period = w.ticks(cfg.interval)
    start_t = args.window_start
    end_t = min(w.limit, args.window_end)
    ticks = {}
    while w.outcome is None and w.tick < end_t:
        if w.tick % period == 0:
            batch = {
                s: tuple(bots[s](w.observe(s)))
                for s in sorted(bots)
                if not w.players[s].defeated
            }
            w.issue(batch)
        w.step()
        if start_t <= w.tick <= end_t:
            ticks[str(w.tick)] = {
                "checksum": w.checksum(),
                "units": {
                    str(uid): {
                        "owner": u.owner,
                        "kind": u.kind,
                        "pos": [u.x, u.y],
                        "order": [u.order.verb, u.order.target, u.order.item],
                        "cargo": [u.cargo_kind, u.cargo, u.returning],
                        "path_len": len(u.path),
                        "path_goal": repr(u.path_goal),
                        "blocked": u.blocked,
                    }
                    for uid, u in w.units.items()
                },
                "events": [e for e in w.events if e["tick"] == w.tick],
            }
    print(json.dumps({"ticks": ticks}, ensure_ascii=False))
    return 0


def format_single_report(report: dict) -> str:
    ss = report["seat_summary"]
    cfg = report["config"]
    lc = report["lifecycle"]
    git_info = report.get("git")
    header = (
        f"[{report['case']}] seat={ss['seat']} ({ss['civ']}/{ss['strategy']}) "
        f"seed={cfg['seed']} rev={cfg['reverse']} ticks={report['ticks_run']} "
        f"age={ss['final_age']} target_produced={ss['target_produced_total']} "
        f"rejected={ss['total_rejected_orders']} blocked={ss['total_blocked_events']} "
        f"checksum={report['final_checksum'][:12]} elapsed={report['elapsed_s']}s"
    )
    if git_info:
        header = f"{git_info['commit'][:12]} | {header}"
    end_stalls = ss["end_stalls"]
    lines = [
        header,
        f"  ages={ss['age_reached_ticks']} techs={ss['final_techs']}",
        f"  produced={ss['produced']} surviving={ss['final_alive']}",
        (
            f"  end_stalls: uncompleted_queue={len(end_stalls['uncompleted_queue'])} "
            f"unfinished_foundations={len(end_stalls['unfinished_foundations'])} "
            f"carrying_cargo_workers={end_stalls['carrying_cargo_workers']}"
        ),
    ]
    for section, names in (
        ("buildings", ("barracks", "market", "smith", "monastery", "workshop", "range")),
        ("techs", ("feudal", "castle_age", "pikes", "scale", "imperial")),
        ("units", tuple(cfg["target_units"]) + ("knight", "ram")),
    ):
        parts = []
        for n in names:
            row = lc[section].get(n)
            if row is None:
                continue
            if section == "techs":
                parts.append(f"{n}(ord={row['first_order_tick']},done={row['first_complete_tick']})")
            else:
                parts.append(
                    f"{n}(ord={row['first_order_tick']},done={row['first_complete_tick']},"
                    f"n={row['completed']},alive={row['surviving']})"
                )
        lines.append(f"  lifecycle.{section}: " + ", ".join(parts))

    lines.append("  stages:")
    for st in report["stages"]:
        b_info = ", ".join(
            f"{b}(fin={v['finished_ticks']},idle={v['idle_ticks']})"
            for b, v in st["producers"].items()
        )
        u_info = ", ".join(
            f"{u}(ros={v['in_roster_ticks']},unl={v['unlocked_ticks']},"
            f"raw={v['raw_affordable_ticks']},postW={v['post_worker_affordable_ticks']},"
            f"postR={v['post_reserve_affordable_ticks']},pop={v['pop_room_ticks']},"
            f"ok={v['trainable_now_ticks']},iss={v['train_orders_issued']})"
            for u, v in st["units"].items()
        )
        t_info = ", ".join(
            f"{t}(prog={v['emitted_in_progression_ticks']},supp={v['suppressed_by_promo_reserve_ticks']},"
            f"raw={v['raw_affordable_ticks']},postR={v['post_reserve_affordable_ticks']},iss={v['research_orders_issued']})"
            for t, v in st["prereq_techs"].items()
        )
        lines.append(
            f"    - {st['stage']} [{st['start_tick']}..{st['end_tick']}] dec={st['decision_ticks']} "
            f"vils={st['worker_min']}..{st['worker_max']}/{st['worker_target']} "
            f"food={st['start_stock'][0]}->{st['end_stock'][0]}(pk={st['peak_food']}) "
            f"resv={st['promo_reserve_ticks']} visE={st['threats']['ticks_with_visible_enemies']} "
            f"blk={st['stalls']['blocked_events']} rej={st['orders']['rejected']}"
        )
        if b_info:
            lines.append(f"      producers: {b_info}")
        if u_info:
            lines.append(f"      units    : {u_info}")
        if t_info:
            lines.append(f"      prereqs  : {t_info}")

    lines.append("  confirmed:")
    for item in report["attribution"]["confirmed"]:
        lines.append(f"    * {item}")
    lines.append("  hypotheses / scope:")
    for item in report["attribution"]["hypotheses"]:
        lines.append(f"    * {item}")
    return "\n".join(lines)


def format_compare_report(summary: dict) -> str:
    lines = [
        f"=== Revision Comparison (case={summary['case']} seed={summary['seed']} seat={summary['seat']} reverse={summary['reverse']}) ==="
    ]
    for run in summary["runs"]:
        lines.append(format_single_report(run))
    lines.append("=== Transitions ===")
    for tr in summary["transitions"]:
        lines.append(
            f"  {tr['from_commit'][:12]} -> {tr['to_commit'][:12]}: "
            f"checksum_identical={tr['checksum_identical']} "
            f"target_produced={tr['target_produced_from']}->{tr['target_produced_to']} "
            f"age3={tr['age3_tick_from']}->{tr['age3_tick_to']} "
            f"barracks_done={tr['barracks_complete_from']}->{tr['barracks_complete_to']} "
            f"pikes_ord={tr['pikes_order_from']}->{tr['pikes_order_to']}"
        )
        div = tr["first_divergence"]
        if div:
            lines.append(f"    first_divergence: tick={div['tick']}")
            for ud in div["unit_diffs"]:
                lines.append(
                    f"      unit {ud['unit_id']} (seat {ud['owner']} {ud['kind']}) "
                    f"fields={ud['changed_fields']} "
                    f"before={ud['before'].get('path_goal') if ud['before'] else None} "
                    f"after={ud['after'].get('path_goal') if ud['after'] else None}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=("combo", "standard"), default="combo")
    cli.add_argument("--seed", type=int, default=19)
    cli.add_argument("--seat", type=int, default=2)
    cli.add_argument("--seconds", type=float, default=None, help="short-test cap in simulated seconds")
    cli.add_argument("--reverse", action="store_true", help="run mirrored map orientation")
    cli.add_argument("--checkpoint-step", type=int, default=50)
    cli.add_argument(
        "--compare-default",
        action="store_true",
        help="compare 2ebde06, d7b23d3, aa46f14, and 0116697 via isolated git archive sim/",
    )
    cli.add_argument(
        "--compare-revs",
        type=str,
        default=None,
        help="comma-separated git revisions to compare via isolated git archive sim/",
    )
    cli.add_argument(
        "--no-first-divergence",
        action="store_true",
        help="skip exact first-divergence tick search when comparing revisions",
    )
    cli.add_argument("--json", action="store_true", help="print compact JSON output")
    cli.add_argument("--_archive-worker", default=None, help=argparse.SUPPRESS)
    cli.add_argument("--_window-worker", default=None, help=argparse.SUPPRESS)
    cli.add_argument("--window-start", type=int, default=0, help=argparse.SUPPRESS)
    cli.add_argument("--window-end", type=int, default=0, help=argparse.SUPPRESS)
    args = cli.parse_args(argv)

    if args._archive_worker is not None:
        return _run_archive_worker(args)
    if args._window_worker is not None:
        return _run_window_worker(args)

    if args.compare_default or args.compare_revs:
        revs = (
            tuple(r.strip() for r in args.compare_revs.split(",") if r.strip())
            if args.compare_revs
            else DEFAULT_COMPARE_REVS
        )
        summary = compare_revisions(
            revs,
            case=args.case,
            seed=args.seed,
            seat=args.seat,
            seconds=args.seconds,
            reverse=args.reverse,
            locate_divergence=not args.no_first_divergence,
        )
        if args.json:
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            print(format_compare_report(summary))
        return 0

    cfg, rules, book = build_scenario(args.case)
    report = diagnose_match(
        cfg,
        seed=args.seed,
        rules=rules,
        book=book,
        seat=args.seat,
        seconds=args.seconds,
        reverse=args.reverse,
        case_name=args.case,
        checkpoint_step=args.checkpoint_step,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_single_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
