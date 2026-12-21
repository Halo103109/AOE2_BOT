"""Model-independent paired offline evaluation for full-match policy regression.

Evaluates a candidate policy factory against a baseline factory on the same
canonical seat across forward (``reverse=False``) and mirrored (``reverse=True``)
orientations using ``sim.match.Match`` and ``sim.match.setup``. Separates action
scoring from actual outcomes and keeps target-seat metrics distinct from global
match metrics without writing raw trace files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from sim import Order, Rules, accounting, match, raid_report, timeout_report
from sim.model import Slot
from sim.rules import RESOURCES, digest
from sim.run import run

SCHEMA = "sim.policy_pair.v1"
ZERO_DMG = {"hits": 0, "actual": 0, "overkill": 0, "raw": 0}


def _num(value: int | float) -> int | float:
    if type(value) is int:
        return value
    val = float(value)
    if not isfinite(val):
        raise ValueError(f"non-finite numeric value: {value!r}")
    rounded = round(val, 6)
    return 0 if rounded == 0 else (int(rounded) if rounded.is_integer() else rounded)


def _res_sum(items) -> dict[str, int]:
    rows = tuple(items)
    keys = (*RESOURCES, "total")
    return {k: sum(int(item[k]) for item in rows) for k in keys}


def _side_label(slot: Slot) -> str:
    return f"team:{slot.team}" if slot.team is not None else f"solo:{slot.id}"


def _diff_map(cand: dict, base: dict) -> dict:
    return {k: _num(cand[k] - base[k]) for k in cand}


def _mean_map(a: dict, b: dict) -> dict:
    return {k: _num((a[k] + b[k]) / 2.0) for k in a}


def _safe_point(point):
    if point is None:
        return None
    return [_num(c) if type(c) in (int, float) and isfinite(c) else str(c) for c in point]


def _order_payload(o: Order) -> dict:
    return {"actor": o.actor, "verb": o.verb, "target": o.target, "point": _safe_point(o.point), "item": o.item}


def _stream_hash(hasher, item) -> None:
    hasher.update(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8"))
    hasher.update(b"\n")


class _SeatObserver:
    """Read-only wrapper recording decision counts and streaming hashes without altering orders."""

    def __init__(self, controller, *, track_views: bool):
        self.controller = controller
        self.track_views = track_views
        self.decisions = self.empty_decisions = self.submitted = 0
        self._orders_hash = sha256()
        self._views_hash = sha256() if track_views else None
        self.trace: list[tuple[int, str, str]] = []

    def __call__(self, view):
        view_digest = digest(asdict(view)) if self.track_views else ""
        orders = tuple(self.controller(view))
        for order in orders:
            if not isinstance(order, Order):
                raise TypeError(f"policy must return Order instances, got {type(order).__name__}")
        self.decisions += 1
        self.empty_decisions += int(not orders)
        self.submitted += len(orders)
        encoded = [_order_payload(o) for o in orders]
        _stream_hash(self._orders_hash, [view.tick, encoded])
        if self.track_views:
            _stream_hash(self._views_hash, [view.tick, view_digest])
            self.trace.append((view.tick, view_digest, digest(encoded)))
        return orders

    @property
    def orders_digest(self) -> str:
        return self._orders_hash.hexdigest()

    @property
    def views_digest(self) -> str | None:
        return self._views_hash.hexdigest() if self._views_hash is not None else None


def identity(base_controller, rules, terrain):
    """Reference factory forwarding every View unchanged to ``base_controller``."""
    def decide(view):
        return tuple(base_controller(view))
    return decide


def _verify_setup_mapping(world, bots, cfg: match.Match, book: dict) -> dict[str, dict]:
    expected_seats = list(range(1, len(cfg.teams) + 1))
    if sorted(world.players) != expected_seats or sorted(bots) != expected_seats:
        raise ValueError("setup player mapping does not match canonical seats 1..N")
    plans = cfg.strategies or (book["default"],) * len(cfg.teams)
    expected_stock = tuple(book["stock"]) if cfg.stock is None else tuple(cfg.stock)
    mapping = {}
    for k in expected_seats:
        slot, bot = world.players[k].slot, bots[k]
        team = cfg.teams[k - 1]
        civ = cfg.civs[k - 1] if cfg.civs else ""
        age = cfg.ages[k - 1] if cfg.ages else 1
        if (slot.id != k or slot.team != team or slot.side != Slot(k, team).side or slot.civ != civ
                or slot.age != age or slot.cap != cfg.cap or tuple(world.players[k].stock) != expected_stock):
            raise ValueError(f"setup slot mismatch for canonical seat {k}")
        if bot.name != plans[k - 1]:
            raise ValueError(f"setup strategy mismatch for canonical seat {k}")
        mapping[str(k)] = dict(
            seat=k, team=slot.team, side=slot.side, side_label=_side_label(slot), civ=slot.civ,
            age=slot.age, strategy=bot.name, home=[bot.home[0], bot.home[1]], facing=bot.facing,
            controller_class=type(bot).__name__, opponents=[[p[0], p[1]] for p in bot.opponents], cap=bot.cap,
        )
    return mapping


def _verify_mirror_mapping(fwd: dict, rev: dict, fwd_terrain: tuple[str, ...], rev_terrain: tuple[str, ...]) -> dict:
    if set(fwd) != set(rev) or rev_terrain != tuple(row[::-1] for row in fwd_terrain):
        raise ValueError("reverse setup is not the horizontal mirror of forward setup")
    width, by_seat = len(fwd_terrain[0]), {}
    for key in sorted(fwd, key=int):
        a, b = fwd[key], rev[key]
        for field in ("seat", "team", "side", "side_label", "civ", "age", "strategy", "controller_class", "cap"):
            if a[field] != b[field]:
                raise ValueError(f"seat {key} {field} changed under reversal")
        if b["home"] != [width - a["home"][0], a["home"][1]] or b["facing"] != -a["facing"]:
            raise ValueError(f"seat {key} spatial mirror mismatch under reversal")
        by_seat[key] = dict(
            seat=a["seat"], team=a["team"], side=a["side_label"], civ=a["civ"], age=a["age"],
            strategy=a["strategy"], controller_class=a["controller_class"],
            forward_home=a["home"], reverse_home=b["home"], forward_facing=a["facing"], reverse_facing=b["facing"],
        )
    return dict(canonical_seats=[int(k) for k in sorted(by_seat, key=int)],
                verified=True, mirror_verified=True, by_seat=by_seat)


def _collect_order_events(events, seats: list[int]) -> dict[int, dict]:
    acc, rej = Counter(), Counter()
    acc_v, rej_v, rej_r = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    invalid = defaultdict(dict)
    for ev in events:
        tag = ev["event"]
        if tag == "accepted":
            acc[ev["owner"]] += 1
            acc_v[ev["owner"]][ev["verb"]] += 1
        elif tag == "rejected":
            owner, verb, reason = ev["owner"], ev["verb"], ev["reason"]
            rej[owner] += 1
            rej_v[owner][verb] += 1
            rej_r[owner][reason] += 1
            entry = invalid[owner].get((verb, reason))
            if entry is None:
                invalid[owner][verb, reason] = dict(
                    verb=verb, reason=reason, count=1, first_tick=ev["tick"], last_tick=ev["tick"],
                    first_sample=dict(tick=ev["tick"], actor=ev["actor"], verb=verb, target=ev["target"],
                                      point=_safe_point(ev["point"]), item=ev["item"], reason=reason),
                )
            else:
                entry["count"] += 1
                entry["last_tick"] = ev["tick"]
    out = {}
    for k in seats:
        total = acc[k] + rej[k]
        out[k] = dict(
            accepted=acc[k], rejected=rej[k], acceptance_rate=_num(acc[k] / total) if total else None,
            accepted_by_verb=dict(sorted(acc_v[k].items())), rejected_by_verb=dict(sorted(rej_v[k].items())),
            rejected_by_reason=dict(sorted(rej_r[k].items())),
            invalid_orders=[invalid[k][vr] for vr in sorted(invalid[k])],
        )
    return out


def _dmg(raw: dict | None) -> dict:
    src = raw or ZERO_DMG
    return dict(hits=int(src["hits"]), actual=_num(src["actual"]),
                overkill=_num(src["overkill"]), raw=_num(src["raw"]))


def _extract_seat_outcome(seat: int, base_kind: str, acc: dict, raid: dict, to: dict) -> dict:
    sk = str(seat)
    ap, rp, tp = acc["players"][sk], raid["players"][sk], to["players"][sk]
    status, winners = to["outcome"]["status"], list(to["outcome"]["winners"])
    seat_result = "timeout" if status == "timeout" else "draw" if status == "draw" else ("win" if seat in winners else "loss")

    by_kind = ap["entities"]["by_kind"]
    trained_by_kind = {k: r["trained"] for k, r in sorted(by_kind.items()) if r["trained"] > 0}
    constructed_by_kind = {k: r["constructed"] for k, r in sorted(by_kind.items()) if r["constructed"] > 0}
    cls = raid["classification"]
    cat = lambda kind: cls["seat_overrides"].get(sk, {}).get(kind, cls["by_kind"].get(kind, "other_unit"))
    trained_workers = sum(n for k, n in trained_by_kind.items() if cat(k) in ("villager", "water_worker"))
    trained_military = sum(n for k, n in trained_by_kind.items() if cat(k) == "military_unit")
    trained_total = int(ap["entities"]["summary"]["trained"])

    rd, rt = rp["raid_damage_dealt"]["enemy"], rp["raid_damage_taken"]["from_enemy"]
    bft, bfd, exp, rams = rp["building_fire_taken"], rp["building_fire_dealt"], rp["exposure_and_pursuit"], rp["rams"]
    return dict(
        seat=seat, side=ap["side"], result=seat_result, won=bool(status == "win" and seat in winners),
        defeated=bool(ap["defeated"]), unresolved_timeout=bool(status == "timeout"),
        age=int(ap["age"]), techs_count=len(ap["techs"]),
        casualties=dict(
            deaths=int(ap["combat"]["deaths"]["total"]),
            deaths_by_kind=dict(ap["combat"]["deaths"]["by_kind"]),
            loss_value=_num(ap["combat"]["deaths"]["loss_value"]),
            loss_cost=dict(ap["combat"]["deaths"]["loss_cost"]),
            kills_enemy=int(ap["combat"]["kills"]["enemy"]),
            kills_friendly=int(ap["combat"]["kills"]["friendly"]),
            kills_by_victim_kind=dict(ap["combat"]["kills"]["by_victim_kind"]),
            damage_dealt_enemy=_num(ap["combat"]["damage_dealt"]["enemy"]["actual"]),
            damage_dealt_friendly=_num(ap["combat"]["damage_dealt"]["friendly_fire"]["actual"]),
            damage_taken=_num(ap["combat"]["damage_taken"]["total"]["actual"]),
            remaining_hp_value=_num(ap["hp"]["hp_value"]),
        ),
        deliveries=dict(
            delivered=dict(ap["economy"]["delivered"]), collected=dict(ap["economy"]["collected"]),
            carrying=dict(ap["economy"]["carrying"]), cargo_lost=dict(ap["economy"]["cargo_lost"]),
            net_spent=dict(ap["economy"]["net_spent"]), stock=dict(ap["economy"]["stock"]),
            balanced=bool(ap["economy"]["balanced"]),
        ),
        production=dict(
            trained_total=trained_total, trained_workers=int(trained_workers),
            trained_military=int(trained_military), trained_other=int(trained_total - trained_workers - trained_military),
            trained_by_kind=trained_by_kind, constructed_total=int(ap["entities"]["summary"]["constructed"]),
            constructed_by_kind=constructed_by_kind, peak_pop=int(ap["population"]["peak"]),
            end_pop=int(ap["population"]["current"]), can_continue_producing=bool(tp["production"]["can_continue_producing"]),
        ),
        raiding=dict(
            enemy_worker_hits=int(rd["workers_all"]["hits"]),
            enemy_worker_damage=_num(rd["workers_all"]["actual"]),
            enemy_worker_kills=int(rd["kills_by_category"]["villager"] + rd["kills_by_category"]["water_worker"]),
            enemy_villager_damage=_num(rd["by_category"]["villager"]["actual"]),
            enemy_villager_kills=int(rd["kills_by_category"]["villager"]),
            enemy_military_damage=_num(rd["by_category"]["military_unit"]["actual"]),
            enemy_military_kills=int(rd["kills_by_category"]["military_unit"]),
            enemy_building_damage=_num(rd["buildings_all"]["actual"]),
            enemy_military_production_damage=_num(rd["by_category"]["military_production_building"]["actual"]),
            enemy_non_military_building_damage=_num(rd["non_military_buildings"]["actual"]),
            damage_shares=dict(rp["raid_damage_dealt"]["shares"]),
            own_worker_damage_taken=_num(rt["workers_all"]["actual"]),
            own_worker_kills_taken=int(rt["deaths_by_category"]["villager"] + rt["deaths_by_category"]["water_worker"]),
        ),
        tc_fire=dict(
            taken_from_enemy_tc=dict(
                **_dmg(bft["damage"]["from_enemy_by_building_kind"].get(base_kind)),
                direct_deaths=int(bft["deaths"]["direct_by_building_kind"].get(base_kind, 0)),
                exposure_samples=int(
                    exp.get("by_threatening_building_kind", {}).get(base_kind, {}).get("unit_samples", 0)
                ),
            ),
            taken_from_enemy_buildings=dict(
                **_dmg(bft["damage"]["from_enemy"]),
                direct_deaths=int(bft["deaths"]["direct_by_enemy_building"]),
                assisted_deaths=int(bft["deaths"]["assisted_by_enemy_building"]),
                deaths_with_active_attack_worker_order=int(bft["deaths"]["direct_enemy_with_active_attack_worker_order"]),
                exposure_samples=int(exp.get("unit_samples_in_enemy_building_range") or 0),
            ),
            dealt_by_own_tc=dict(
                **_dmg(bfd["damage"]["enemy_by_building_kind"].get(base_kind)),
                direct_kills=int(bfd["kills"]["direct_by_building_kind"].get(base_kind, 0)),
            ),
        ),
        rams=dict(
            total=int(rams["total"]),
            with_enemy_building_damage=int(rams["with_enemy_building_damage"]),
            without_enemy_building_damage=int(rams["without_enemy_building_damage"]),
            ordered_without_building_damage=int(rams["ordered_without_building_damage"]),
            never_ordered_without_building_damage=int(rams["never_ordered_without_building_damage"]),
            rejected_only_without_building_damage=int(rams["rejected_only_without_building_damage"]),
            damaged_other_only=int(rams["damaged_other_only"]),
            by_activity_status=dict(rams["by_activity_status"]),
            enemy_building_damage=_dmg(rams["enemy_building_damage"]),
            enemy_buildings_killed_direct=int(rams["enemy_buildings_killed_direct"]),
            end_alive=int(rams["end_snapshot"]["alive"]),
            end_idle=int(rams["end_snapshot"]["end_idle"]),
            end_blocked=int(rams["end_snapshot"]["end_blocked"]),
            idle_duration_status=rams["idle_duration"]["status"],
            idle_unit_samples=rams["idle_duration"].get("idle_unit_samples"),
            active_unit_samples=rams["idle_duration"].get("active_unit_samples"),
        ),
        timeout=dict(
            unresolved_timeout=bool(status == "timeout"),
            survival_status=tp["survival"]["status"],
            alive_entity_count=int(tp["survival"]["alive_entity_count"]),
            alive_by_reason=dict(tp["survival"]["alive_by_reason"]),
            only_producer_buildings=bool(tp["flags"]["only_producer_buildings"]),
            kept_alive_by_producer_rule=bool(tp["flags"]["kept_alive_by_producer_rule"]),
            unable_to_produce_or_gather=bool(tp["flags"]["unable_to_produce_or_gather"]),
        ),
    )


def _aggregate_global_outcome(per_seat: dict[str, dict], acc: dict, to: dict) -> dict:
    rows = list(per_seat.values())
    by_side = {
        sk: dict(
            winner=bool(r["winner"]), defeated=bool(r["defeated"]),
            deaths=int(r["combat"]["deaths"]["total"]), loss_value=_num(r["combat"]["deaths"]["loss_value"]),
            kills_enemy=int(r["combat"]["kills"]["enemy"]), remaining_hp_value=_num(r["hp"]["hp_value"]),
        )
        for sk, r in sorted(acc["teams"].items())
    }
    return dict(
        status=to["outcome"]["status"], winners=list(to["outcome"]["winners"]),
        ended_reason=to["ended_reason"], tick=int(to["world"]["tick"]), seconds=_num(to["world"]["time_s"]),
        timed_out=bool(to["attribution"]["timed_out"]),
        unresolved_timeout=bool(to["outcome"]["status"] == "timeout"),
        timeout_attribution=dict(
            primary_category=to["attribution"]["primary_category"],
            factors=list(to["attribution"]["factors"]),
            active_sides=list(to["attribution"]["active_sides"]),
            defeated_sides=list(to["attribution"]["defeated_sides"]),
            combat_status=to["combat"]["status"], unknowns=list(to["unknowns"]),
        ),
        casualties=dict(
            deaths=sum(p["casualties"]["deaths"] for p in rows),
            loss_value=_num(sum(p["casualties"]["loss_value"] for p in rows)),
            kills_enemy=sum(p["casualties"]["kills_enemy"] for p in rows),
            kills_friendly=sum(p["casualties"]["kills_friendly"] for p in rows),
            damage_dealt_enemy=_num(sum(p["casualties"]["damage_dealt_enemy"] for p in rows)),
            damage_dealt_friendly=_num(sum(p["casualties"]["damage_dealt_friendly"] for p in rows)),
            damage_taken=_num(sum(p["casualties"]["damage_taken"] for p in rows)),
            remaining_hp_value=_num(sum(p["casualties"]["remaining_hp_value"] for p in rows)),
            by_side=by_side,
        ),
        deliveries=dict(
            delivered=_res_sum(p["deliveries"]["delivered"] for p in rows),
            collected=_res_sum(p["deliveries"]["collected"] for p in rows),
            carrying=_res_sum(p["deliveries"]["carrying"] for p in rows),
            cargo_lost=_res_sum(p["deliveries"]["cargo_lost"] for p in rows),
            net_spent=_res_sum(p["deliveries"]["net_spent"] for p in rows),
            reconciliation_ok=bool(acc["reconciliation"]["ok"]),
        ),
        production=dict(
            trained_total=sum(p["production"]["trained_total"] for p in rows),
            trained_workers=sum(p["production"]["trained_workers"] for p in rows),
            trained_military=sum(p["production"]["trained_military"] for p in rows),
            constructed_total=sum(p["production"]["constructed_total"] for p in rows),
        ),
        raiding=dict(
            enemy_worker_hits=sum(p["raiding"]["enemy_worker_hits"] for p in rows),
            enemy_worker_damage=_num(sum(p["raiding"]["enemy_worker_damage"] for p in rows)),
            enemy_worker_kills=sum(p["raiding"]["enemy_worker_kills"] for p in rows),
            enemy_military_damage=_num(sum(p["raiding"]["enemy_military_damage"] for p in rows)),
            enemy_military_kills=sum(p["raiding"]["enemy_military_kills"] for p in rows),
            enemy_building_damage=_num(sum(p["raiding"]["enemy_building_damage"] for p in rows)),
            enemy_non_military_building_damage=_num(sum(p["raiding"]["enemy_non_military_building_damage"] for p in rows)),
        ),
        tc_fire=dict(
            taken_from_enemy_tc_hits=sum(p["tc_fire"]["taken_from_enemy_tc"]["hits"] for p in rows),
            taken_from_enemy_tc_actual=_num(sum(p["tc_fire"]["taken_from_enemy_tc"]["actual"] for p in rows)),
            taken_from_enemy_tc_direct_deaths=sum(p["tc_fire"]["taken_from_enemy_tc"]["direct_deaths"] for p in rows),
            taken_from_enemy_buildings_actual=_num(sum(p["tc_fire"]["taken_from_enemy_buildings"]["actual"] for p in rows)),
            taken_from_enemy_buildings_direct_deaths=sum(p["tc_fire"]["taken_from_enemy_buildings"]["direct_deaths"] for p in rows),
            deaths_with_active_attack_worker_order=sum(
                p["tc_fire"]["taken_from_enemy_buildings"]["deaths_with_active_attack_worker_order"] for p in rows
            ),
            dealt_by_tc_actual=_num(sum(p["tc_fire"]["dealt_by_own_tc"]["actual"] for p in rows)),
            dealt_by_tc_direct_kills=sum(p["tc_fire"]["dealt_by_own_tc"]["direct_kills"] for p in rows),
        ),
        rams=dict(
            total=sum(p["rams"]["total"] for p in rows),
            with_enemy_building_damage=sum(p["rams"]["with_enemy_building_damage"] for p in rows),
            without_enemy_building_damage=sum(p["rams"]["without_enemy_building_damage"] for p in rows),
            ordered_without_building_damage=sum(p["rams"]["ordered_without_building_damage"] for p in rows),
            never_ordered_without_building_damage=sum(p["rams"]["never_ordered_without_building_damage"] for p in rows),
            rejected_only_without_building_damage=sum(p["rams"]["rejected_only_without_building_damage"] for p in rows),
            enemy_building_damage_hits=sum(p["rams"]["enemy_building_damage"]["hits"] for p in rows),
            enemy_building_damage_actual=_num(sum(p["rams"]["enemy_building_damage"]["actual"] for p in rows)),
            enemy_buildings_killed_direct=sum(p["rams"]["enemy_buildings_killed_direct"] for p in rows),
        ),
        by_seat={
            sk: dict(
                side=p["side"], result=p["result"], defeated=p["defeated"],
                deaths=p["casualties"]["deaths"], kills_enemy=p["casualties"]["kills_enemy"],
                delivered_total=p["deliveries"]["delivered"]["total"],
                trained_total=p["production"]["trained_total"],
                enemy_worker_damage=p["raiding"]["enemy_worker_damage"],
                tc_fire_taken_actual=p["tc_fire"]["taken_from_enemy_tc"]["actual"],
                rams_total=p["rams"]["total"],
                rams_with_enemy_building_damage=p["rams"]["with_enemy_building_damage"],
            )
            for sk, p in sorted(per_seat.items(), key=lambda kv: int(kv[0]))
        },
    )


def _seat_action_scalars(s: dict) -> dict[str, int | float]:
    return {k: s[k] for k in ("decisions", "empty_decisions", "submitted", "accepted", "rejected")}


def _global_action_scalars(s: dict) -> dict[str, int | float]:
    return {k: s[k] for k in ("decisions", "submitted", "accepted", "rejected")}


def _seat_outcome_scalars(s: dict) -> dict[str, int | float]:
    c, d, p, r, tc, rm = s["casualties"], s["deliveries"], s["production"], s["raiding"], s["tc_fire"], s["rams"]
    return dict(
        deaths=c["deaths"], loss_value=c["loss_value"], kills_enemy=c["kills_enemy"],
        damage_dealt_enemy=c["damage_dealt_enemy"], damage_taken=c["damage_taken"],
        remaining_hp_value=c["remaining_hp_value"], delivered_total=d["delivered"]["total"],
        collected_total=d["collected"]["total"], cargo_lost_total=d["cargo_lost"]["total"],
        net_spent_total=d["net_spent"]["total"], trained_total=p["trained_total"],
        trained_workers=p["trained_workers"], trained_military=p["trained_military"],
        constructed_total=p["constructed_total"], peak_pop=p["peak_pop"], end_pop=p["end_pop"],
        enemy_worker_hits=r["enemy_worker_hits"], enemy_worker_damage=r["enemy_worker_damage"],
        enemy_worker_kills=r["enemy_worker_kills"], enemy_military_damage=r["enemy_military_damage"],
        enemy_military_kills=r["enemy_military_kills"], enemy_building_damage=r["enemy_building_damage"],
        enemy_non_military_building_damage=r["enemy_non_military_building_damage"],
        own_worker_damage_taken=r["own_worker_damage_taken"], own_worker_kills_taken=r["own_worker_kills_taken"],
        tc_fire_taken_hits=tc["taken_from_enemy_tc"]["hits"],
        tc_fire_taken_actual=tc["taken_from_enemy_tc"]["actual"],
        tc_fire_taken_direct_deaths=tc["taken_from_enemy_tc"]["direct_deaths"],
        tc_fire_taken_exposure_samples=tc["taken_from_enemy_tc"]["exposure_samples"],
        building_fire_taken_actual=tc["taken_from_enemy_buildings"]["actual"],
        building_fire_taken_direct_deaths=tc["taken_from_enemy_buildings"]["direct_deaths"],
        building_fire_deaths_attacking_worker=tc["taken_from_enemy_buildings"]["deaths_with_active_attack_worker_order"],
        tc_fire_dealt_actual=tc["dealt_by_own_tc"]["actual"],
        tc_fire_dealt_direct_kills=tc["dealt_by_own_tc"]["direct_kills"],
        rams_total=rm["total"], rams_with_enemy_building_damage=rm["with_enemy_building_damage"],
        rams_without_enemy_building_damage=rm["without_enemy_building_damage"],
        rams_never_ordered=rm["never_ordered_without_building_damage"],
        rams_enemy_building_damage_actual=rm["enemy_building_damage"]["actual"],
        rams_enemy_buildings_killed_direct=rm["enemy_buildings_killed_direct"],
    )


def _global_outcome_scalars(s: dict) -> dict[str, int | float]:
    c, d, p, r, tc, rm = s["casualties"], s["deliveries"], s["production"], s["raiding"], s["tc_fire"], s["rams"]
    return dict(
        tick=s["tick"], seconds=s["seconds"], deaths=c["deaths"], loss_value=c["loss_value"],
        kills_enemy=c["kills_enemy"], damage_dealt_enemy=c["damage_dealt_enemy"],
        remaining_hp_value=c["remaining_hp_value"], delivered_total=d["delivered"]["total"],
        collected_total=d["collected"]["total"], cargo_lost_total=d["cargo_lost"]["total"],
        trained_total=p["trained_total"], trained_workers=p["trained_workers"],
        trained_military=p["trained_military"], constructed_total=p["constructed_total"],
        enemy_worker_damage=r["enemy_worker_damage"], enemy_worker_kills=r["enemy_worker_kills"],
        enemy_building_damage=r["enemy_building_damage"],
        enemy_non_military_building_damage=r["enemy_non_military_building_damage"],
        tc_fire_taken_hits=tc["taken_from_enemy_tc_hits"], tc_fire_taken_actual=tc["taken_from_enemy_tc_actual"],
        tc_fire_taken_direct_deaths=tc["taken_from_enemy_tc_direct_deaths"],
        building_fire_taken_actual=tc["taken_from_enemy_buildings_actual"],
        building_fire_taken_direct_deaths=tc["taken_from_enemy_buildings_direct_deaths"],
        building_fire_deaths_attacking_worker=tc["deaths_with_active_attack_worker_order"],
        rams_total=rm["total"], rams_with_enemy_building_damage=rm["with_enemy_building_damage"],
        rams_without_enemy_building_damage=rm["without_enemy_building_damage"],
        rams_never_ordered=rm["never_ordered_without_building_damage"],
        rams_enemy_building_damage_actual=rm["enemy_building_damage_actual"],
        rams_enemy_buildings_killed_direct=rm["enemy_buildings_killed_direct"],
    )


def _run_arm(cfg: match.Match, seed: int, seat: int, arm: str, factory, *,
             reverse: bool, rules: Rules, book: dict) -> tuple[dict, dict, dict, tuple[str, ...]]:
    world, bots = match.setup(cfg, seed=seed, rules=rules, book=book, trace=True, reverse=reverse)
    mapping = _verify_setup_mapping(world, bots, cfg, book)
    initial_checksum, first_view_digest, terrain = world.checksum(), digest(asdict(world.observe(seat))), world.grid.rows

    policy = factory(bots[seat], rules, terrain)
    if not callable(policy):
        raise TypeError(f"{arm} factory must return a callable accepting one View")

    observers = {
        k: _SeatObserver(policy if k == seat else bots[k], track_views=(k != seat))
        for k in sorted(bots)
    }
    sampler = raid_report.RaidSampler()
    run(world, observers, interval=cfg.interval, sample=sampler)
    if world.outcome is None:
        raise AssertionError("match finished without an explicit outcome")

    final_checksum, events_digest = world.checksum(), digest(world.events)
    acc = accounting.summarize(world)
    raid = raid_report.summarize(world, samples=sampler)
    to = timeout_report.summarize(world)
    audits_read_only = (world.checksum() == final_checksum and digest(world.events) == events_digest)
    if not audits_read_only:
        raise AssertionError("post-match audit mutated world state or events")
    if not acc["reconciliation"]["ok"]:
        raise AssertionError(f"accounting reconciliation failed: {acc['reconciliation']['errors']}")
    if raid["errors"]:
        raise AssertionError(f"raid_report errors: {raid['errors']}")
    if to["outcome"]["status"] == "timeout" and to["outcome"]["winners"]:
        raise AssertionError("timeout outcome must not assign winners")

    seats = sorted(world.players)
    order_stats = _collect_order_events(world.events, seats)
    global_acc_v, global_rej_r = Counter(), Counter()
    actions_by_seat, other_seats_actions = {}, {}
    for k in seats:
        sk, obs, st = str(k), observers[k], order_stats[k]
        if obs.submitted != st["accepted"] + st["rejected"]:
            raise AssertionError(f"seat {k} submitted orders disagree with accepted+rejected events")
        idle = acc["players"][sk]["idle_and_stuck"]
        if st["rejected"] != idle["rejected_orders"] or st["rejected_by_reason"] != idle["rejected_by_reason"]:
            raise AssertionError(f"seat {k} rejected order audit disagrees with sim.accounting")
        global_acc_v.update(st["accepted_by_verb"])
        global_rej_r.update(st["rejected_by_reason"])
        actions_by_seat[sk] = dict(decisions=obs.decisions, submitted=obs.submitted,
                                   accepted=st["accepted"], rejected=st["rejected"])
        if k != seat:
            bot, meta = bots[k], mapping[sk]
            if (type(bot).__name__ != meta["controller_class"] or bot.name != meta["strategy"]
                    or [bot.home[0], bot.home[1]] != meta["home"] or bot.facing != meta["facing"]
                    or bot.cap != meta["cap"] or [[p[0], p[1]] for p in bot.opponents] != meta["opponents"]):
                raise AssertionError(f"frozen controller metadata changed for seat {k}")
            other_seats_actions[sk] = dict(
                controller_class=meta["controller_class"], strategy=meta["strategy"],
                decisions=obs.decisions, submitted=obs.submitted, accepted=st["accepted"],
                rejected=st["rejected"], rejected_by_reason=st["rejected_by_reason"],
                views_digest=obs.views_digest, orders_digest=obs.orders_digest,
            )

    total_acc = sum(order_stats[k]["accepted"] for k in seats)
    total_rej = sum(order_stats[k]["rejected"] for k in seats)
    actions = dict(
        seat=dict(seat=seat, decisions=observers[seat].decisions, empty_decisions=observers[seat].empty_decisions,
                  submitted=observers[seat].submitted, **order_stats[seat], orders_digest=observers[seat].orders_digest),
        other_seats=other_seats_actions,
        **{"global": dict(
            decisions=sum(observers[k].decisions for k in seats),
            submitted=sum(observers[k].submitted for k in seats),
            accepted=total_acc, rejected=total_rej,
            acceptance_rate=_num(total_acc / (total_acc + total_rej)) if (total_acc + total_rej) else None,
            accepted_by_verb=dict(sorted(global_acc_v.items())),
            rejected_by_reason=dict(sorted(global_rej_r.items())),
            by_seat=actions_by_seat,
        )},
    )

    per_seat = {str(k): _extract_seat_outcome(k, book["base"], acc, raid, to) for k in seats}
    record = dict(
        arm=arm, reverse=reverse, seat=seat, side=mapping[str(seat)]["side_label"],
        initial_checksum=initial_checksum, first_view_digest=first_view_digest,
        final_checksum=final_checksum, events_digest=events_digest,
        audits=dict(accounting_reconciled=bool(acc["reconciliation"]["ok"]), raid_errors=list(raid["errors"]),
                    raid_sampling_coverage=raid["sampling"]["coverage"], audits_read_only=audits_read_only),
        actions=actions,
        outcomes={"seat": per_seat[str(seat)], "global": _aggregate_global_outcome(per_seat, acc, to)},
    )
    return record, mapping, {k: observers[k].trace for k in seats if k != seat}, terrain


def _verify_frozen_other_seats(cand_map: dict, base_map: dict, cand_tr: dict, base_tr: dict, seat: int) -> dict:
    per_seat, all_unchanged, all_matched = {}, True, True
    for k in sorted(cand_tr):
        if k == seat:
            continue
        sk = str(k)
        c_meta, b_meta, c_seq, b_seq = cand_map[sk], base_map[sk], cand_tr[k], base_tr[k]
        same_ctrl = all(c_meta[f] == b_meta[f] for f in ("controller_class", "strategy", "home", "facing", "cap", "opponents"))
        matched_v = matched_o = mismatched_o = 0
        first_div = None
        for (ct, cv, co), (bt, bv, bo) in zip(c_seq, b_seq):
            if ct == bt and cv == bv:
                matched_v += 1
                matched_o += int(co == bo)
                mismatched_o += int(co != bo)
            else:
                first_div = min(ct, bt)
                break
        if first_div is None and len(c_seq) != len(b_seq):
            first_div = (c_seq if len(c_seq) > len(b_seq) else b_seq)[min(len(c_seq), len(b_seq))][0]
        same_views = len(c_seq) == len(b_seq) and first_div is None
        all_unchanged = all_unchanged and same_ctrl
        all_matched = all_matched and mismatched_o == 0
        per_seat[sk] = dict(
            controller_class=c_meta["controller_class"], strategy=c_meta["strategy"],
            controller_unchanged=same_ctrl, same_views=same_views, same_orders=same_views and mismatched_o == 0,
            matching_view_ticks=matched_v, matching_order_ticks_on_same_view=matched_o,
            mismatched_order_ticks_on_same_view=mismatched_o, first_view_divergence_tick=first_div,
        )
    if not all_unchanged or not all_matched:
        raise AssertionError("frozen other-seat controller diverged on identical View prefix")
    return dict(all_controllers_unchanged=all_unchanged, identical_view_orders_matched=all_matched, per_seat=per_seat)


def _mirror_invariant_snapshot(rec: dict) -> dict:
    return dict(
        status=rec["outcomes"]["global"]["status"], winners=rec["outcomes"]["global"]["winners"],
        tick=rec["outcomes"]["global"]["tick"], seat_result=rec["outcomes"]["seat"]["result"],
        seat_actions=_seat_action_scalars(rec["actions"]["seat"]),
        seat_accepted_by_verb=rec["actions"]["seat"]["accepted_by_verb"],
        seat_rejected_by_reason=rec["actions"]["seat"]["rejected_by_reason"],
        seat_outcomes=_seat_outcome_scalars(rec["outcomes"]["seat"]),
        global_outcomes=_global_outcome_scalars(rec["outcomes"]["global"]),
    )


def pair(cfg: match.Match, seed: int, seat: int, candidate, baseline, *, rules=None, book=None) -> dict:
    """Run paired forward and mirrored matches for ``candidate`` vs ``baseline`` on canonical ``seat``."""
    if not isinstance(cfg, match.Match):
        raise TypeError("cfg must be a sim.match.Match instance")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(seat) is not int or not (1 <= seat <= len(cfg.teams)):
        raise ValueError(f"seat must be an integer in 1..{len(cfg.teams)}")
    if not callable(candidate) or not callable(baseline):
        raise TypeError("candidate and baseline must be callable factories")
    resolved_rules = Rules.load() if rules is None else rules
    if not isinstance(resolved_rules, Rules):
        raise TypeError("rules must be a sim.Rules instance or None")
    resolved_book = deepcopy(match.openings(book))

    directions, mappings, terrains = {}, {}, {}
    for label, reverse in (("forward", False), ("reverse", True)):
        base_rec, base_map, base_tr, base_terrain = _run_arm(
            cfg, seed, seat, "baseline", baseline, reverse=reverse,
            rules=resolved_rules, book=deepcopy(resolved_book),
        )
        cand_rec, cand_map, cand_tr, cand_terrain = _run_arm(
            cfg, seed, seat, "candidate", candidate, reverse=reverse,
            rules=resolved_rules, book=deepcopy(resolved_book),
        )
        if cand_map != base_map or cand_terrain != base_terrain:
            raise AssertionError(f"setup mapping or terrain diverged between arms in {label}")
        if (cand_rec["initial_checksum"] != base_rec["initial_checksum"]
                or cand_rec["first_view_digest"] != base_rec["first_view_digest"]):
            raise AssertionError(f"initial state diverged between candidate and baseline in {label}")
        frozen = _verify_frozen_other_seats(cand_map, base_map, cand_tr, base_tr, seat)
        directions[label] = dict(
            reverse=reverse, initial_checksum=base_rec["initial_checksum"],
            first_view_digest=base_rec["first_view_digest"], initial_matched=True,
            frozen_other_seats=frozen, candidate=cand_rec, baseline=base_rec,
            deltas=dict(
                actions={
                    "seat": _diff_map(_seat_action_scalars(cand_rec["actions"]["seat"]),
                                      _seat_action_scalars(base_rec["actions"]["seat"])),
                    "global": _diff_map(_global_action_scalars(cand_rec["actions"]["global"]),
                                        _global_action_scalars(base_rec["actions"]["global"])),
                },
                outcomes={
                    "seat": _diff_map(_seat_outcome_scalars(cand_rec["outcomes"]["seat"]),
                                      _seat_outcome_scalars(base_rec["outcomes"]["seat"])),
                    "global": _diff_map(_global_outcome_scalars(cand_rec["outcomes"]["global"]),
                                        _global_outcome_scalars(base_rec["outcomes"]["global"])),
                },
            ),
        )
        mappings[label], terrains[label] = base_map, base_terrain

    seat_mapping = _verify_mirror_mapping(mappings["forward"], mappings["reverse"], terrains["forward"], terrains["reverse"])
    fwd, rev = directions["forward"], directions["reverse"]
    mean_pair = lambda fn, branch, scope: (
        _mean_map(fn(fwd["candidate"][branch][scope]), fn(rev["candidate"][branch][scope])),
        _mean_map(fn(fwd["baseline"][branch][scope]), fn(rev["baseline"][branch][scope])),
    )
    csa, bsa = mean_pair(_seat_action_scalars, "actions", "seat")
    cga, bga = mean_pair(_global_action_scalars, "actions", "global")
    cso, bso = mean_pair(_seat_outcome_scalars, "outcomes", "seat")
    cgo, bgo = mean_pair(_global_outcome_scalars, "outcomes", "global")

    cand_res = {d: directions[d]["candidate"]["outcomes"]["seat"]["result"] for d in ("forward", "reverse")}
    base_res = {d: directions[d]["baseline"]["outcomes"]["seat"]["result"] for d in ("forward", "reverse")}
    cand_st = {d: directions[d]["candidate"]["outcomes"]["global"]["status"] for d in ("forward", "reverse")}
    base_st = {d: directions[d]["baseline"]["outcomes"]["global"]["status"] for d in ("forward", "reverse")}
    all_recs = (fwd["candidate"], fwd["baseline"], rev["candidate"], rev["baseline"])

    return dict(
        schema=SCHEMA, config=asdict(cfg), seed=seed, seat=seat,
        side=seat_mapping["by_seat"][str(seat)]["side"],
        rules_fingerprint=resolved_rules.fingerprint, openings_digest=digest(resolved_book),
        base_kind=resolved_book["base"], seat_mapping=seat_mapping, directions=directions,
        summary=dict(
            directions_count=2, certified_real_game=False,
            actions={
                "seat": dict(
                    candidate=csa, baseline=bsa, delta=_diff_map(csa, bsa),
                    same_orders_both_directions=(
                        fwd["candidate"]["actions"]["seat"]["orders_digest"] == fwd["baseline"]["actions"]["seat"]["orders_digest"]
                        and rev["candidate"]["actions"]["seat"]["orders_digest"] == rev["baseline"]["actions"]["seat"]["orders_digest"]
                    ),
                    candidate_mirror_exact=_mirror_invariant_snapshot(fwd["candidate"]) == _mirror_invariant_snapshot(rev["candidate"]),
                    baseline_mirror_exact=_mirror_invariant_snapshot(fwd["baseline"]) == _mirror_invariant_snapshot(rev["baseline"]),
                ),
                "global": dict(candidate=cga, baseline=bga, delta=_diff_map(cga, bga)),
            },
            outcomes={
                "seat": dict(
                    candidate=cso, baseline=bso, delta=_diff_map(cso, bso),
                    results_by_direction=dict(candidate=cand_res, baseline=base_res),
                    wins=dict(candidate=sum(v == "win" for v in cand_res.values()),
                              baseline=sum(v == "win" for v in base_res.values())),
                    losses=dict(candidate=sum(v == "loss" for v in cand_res.values()),
                                baseline=sum(v == "loss" for v in base_res.values())),
                    draws=dict(candidate=sum(v == "draw" for v in cand_res.values()),
                               baseline=sum(v == "draw" for v in base_res.values())),
                    unresolved_timeouts=dict(candidate=sum(v == "timeout" for v in cand_res.values()),
                                             baseline=sum(v == "timeout" for v in base_res.values())),
                ),
                "global": dict(
                    candidate=cgo, baseline=bgo, delta=_diff_map(cgo, bgo),
                    statuses_by_direction=dict(candidate=cand_st, baseline=base_st),
                    unresolved_timeouts=dict(candidate=sum(v == "timeout" for v in cand_st.values()),
                                             baseline=sum(v == "timeout" for v in base_st.values())),
                ),
            },
            checks=dict(
                initial_states_matched=fwd["initial_matched"] and rev["initial_matched"],
                seat_mapping_verified=seat_mapping["verified"],
                mirror_geometry_verified=seat_mapping["mirror_verified"],
                other_seats_frozen=(
                    fwd["frozen_other_seats"]["all_controllers_unchanged"]
                    and fwd["frozen_other_seats"]["identical_view_orders_matched"]
                    and rev["frozen_other_seats"]["all_controllers_unchanged"]
                    and rev["frozen_other_seats"]["identical_view_orders_matched"]
                ),
                accounting_reconciled=all(r["audits"]["accounting_reconciled"] for r in all_recs),
                raid_reports_clean=all(not r["audits"]["raid_errors"] for r in all_recs),
                audits_read_only=all(r["audits"]["audits_read_only"] for r in all_recs),
            ),
        ),
    )


def _parse_teams(text: str) -> tuple[int | None, ...]:
    return tuple(None if t.strip() in ("", "-", "none", "None") else int(t.strip()) for t in text.split(","))


def _demo_factory(name: str):
    if name == "identity":
        return identity
    if name == "skip_train":
        def factory(base_controller, rules, terrain):
            return lambda view: tuple(o for o in base_controller(view) if o.verb != "train")
        return factory
    if name == "append_invalid":
        def factory(base_controller, rules, terrain):
            def decide(view):
                orders = list(base_controller(view))
                if view.tick == 0:
                    orders.append(Order(999999, "attack", 999999))
                return tuple(orders)
            return decide
        return factory
    raise ValueError(f"unknown demo factory: {name!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run paired offline policy evaluation and emit JSON.")
    ap.add_argument("--teams", default="None,None")
    ap.add_argument("--strategies", default="")
    ap.add_argument("--terrain", choices=match.TERRAINS, default="open")
    ap.add_argument("--seat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--hz", type=int, default=2)
    ap.add_argument("--interval", type=float, default=3.0)
    ap.add_argument("--candidate", choices=("identity", "skip_train", "append_invalid"), default="identity")
    ap.add_argument("--baseline", choices=("identity", "skip_train", "append_invalid"), default="identity")
    ap.add_argument("--rules", type=Path, default=None)
    ap.add_argument("--openings", type=Path, default=None)
    args = ap.parse_args(argv)
    strategies = tuple(s.strip() for s in args.strategies.split(",") if s.strip()) if args.strategies else ()
    cfg = match.Match(teams=_parse_teams(args.teams), strategies=strategies, terrain=args.terrain,
                      limit_s=args.seconds, hz=args.hz, interval=args.interval)
    rules = Rules.load(args.rules) if args.rules else None
    book = match.openings(args.openings) if args.openings else None
    report = pair(cfg, args.seed, args.seat, _demo_factory(args.candidate), _demo_factory(args.baseline),
                  rules=rules, book=book)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
