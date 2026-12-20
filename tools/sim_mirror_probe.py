"""Locate the first physics-affecting divergence between forward and mirrored matches."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from math import floor, isclose, isfinite
from pathlib import Path
from time import perf_counter

from sim import Rules, battlefield
from sim.match import Match, openings, setup
from sim.rules import digest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = ROOT / "sim" / "standard.json"
DEFAULT_BOOK = ROOT / "sim" / "combined.json"
POINT_FIELDS = ("pos", "point", "destination", "aim")


def build_case(name: str, *, limit_s: int = 4200) -> Match:
    if name == "primary":
        return Match(teams=(None, None), terrain="open", limit_s=limit_s)
    if name == "ffa":
        return Match(
            teams=(None, None, None),
            strategies=("balanced", "rush", "boom"),
            terrain="open",
            limit_s=limit_s,
        )
    raise ValueError(f"unknown probe case: {name!r}")


def unmirror_point(point, width: int, reverse: bool):
    if point is None:
        return None
    x, y = point
    return (float(width - x if reverse else x), float(y))


def unmirror_cell(cell, width: int, reverse: bool):
    if cell is None:
        return None
    cx, cy = cell
    return (int(width - 1 - cx if reverse else cx), int(cy))


def point_error(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is b else float("inf")
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def _value_diff(a, b, *, num_tol: float) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is not b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return not isclose(float(a), float(b), rel_tol=0.0, abs_tol=num_tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) != len(b) or any(
            _value_diff(x, y, num_tol=num_tol) for x, y in zip(a, b)
        )
    return a != b


def _format_event(event: dict, width: int, reverse: bool) -> dict:
    out = dict(event)
    for field in POINT_FIELDS:
        if out.get(field) is not None:
            out[field] = list(unmirror_point(out[field], width, reverse))
    if out.get("cell") is not None:
        out["cell"] = list(unmirror_cell(out["cell"], width, reverse))
    return out


def _compare_events(fwd_events, rev_events, start: int, width: int, pos_tol: float, num_tol: float):
    count = max(len(fwd_events), len(rev_events))
    for idx in range(start, count):
        if idx >= len(fwd_events) or idx >= len(rev_events):
            return {
                "stage": "events",
                "event_index": idx,
                "reason": "event_count_mismatch",
                "forward_count": len(fwd_events) - start,
                "mirrored_count": len(rev_events) - start,
                "forward": _format_event(fwd_events[idx], width, False) if idx < len(fwd_events) else None,
                "mirrored": _format_event(rev_events[idx], width, True) if idx < len(rev_events) else None,
            }
        e0, e1 = fwd_events[idx], rev_events[idx]
        keys = sorted(set(e0) | set(e1))
        bad = []
        for key in keys:
            v0, v1 = e0.get(key), e1.get(key)
            if key in POINT_FIELDS:
                p0 = unmirror_point(v0, width, False)
                p1 = unmirror_point(v1, width, True)
                if point_error(p0, p1) > pos_tol:
                    bad.append(key)
            elif key == "cell":
                if unmirror_cell(v0, width, False) != unmirror_cell(v1, width, True):
                    bad.append(key)
            elif _value_diff(v0, v1, num_tol=num_tol):
                bad.append(key)
        if bad:
            return {
                "stage": "events",
                "event_index": idx,
                "fields": bad,
                "forward": _format_event(e0, width, False),
                "mirrored": _format_event(e1, width, True),
            }
    return None


def _compare_orders(fwd_batch, rev_batch, width: int, pos_tol: float):
    if set(fwd_batch) != set(rev_batch):
        return {
            "stage": "commands",
            "reason": "seat_set_mismatch",
            "forward_seats": sorted(fwd_batch),
            "mirrored_seats": sorted(rev_batch),
        }
    for seat in sorted(fwd_batch):
        o0, o1 = fwd_batch[seat], rev_batch[seat]
        for idx in range(max(len(o0), len(o1))):
            if idx >= len(o0) or idx >= len(o1):
                return {
                    "stage": "commands",
                    "seat": seat,
                    "order_index": idx,
                    "reason": "order_count_mismatch",
                    "forward_count": len(o0),
                    "mirrored_count": len(o1),
                    "forward": asdict(o0[idx]) if idx < len(o0) else None,
                    "mirrored": asdict(o1[idx]) if idx < len(o1) else None,
                }
            a, b = o0[idx], o1[idx]
            p0 = unmirror_point(a.point, width, False)
            p1 = unmirror_point(b.point, width, True)
            if (a.actor, a.verb, a.target, a.item) != (b.actor, b.verb, b.target, b.item) or point_error(p0, p1) > pos_tol:
                return {
                    "stage": "commands",
                    "seat": seat,
                    "order_index": idx,
                    "forward": {**asdict(a), "point": list(p0) if p0 is not None else None},
                    "mirrored": {**asdict(b), "point": list(p1) if p1 is not None else None},
                }
    return None


def _compare_shots(w_fwd, w_rev, width: int, pos_tol: float, num_tol: float):
    if len(w_fwd.shots) != len(w_rev.shots):
        return {
            "stage": "shots",
            "reason": "shot_count_mismatch",
            "forward_count": len(w_fwd.shots),
            "mirrored_count": len(w_rev.shots),
        }
    for idx, (s0, s1) in enumerate(zip(w_fwd.shots, w_rev.shots)):
        a0 = unmirror_point(s0.aim, width, False)
        a1 = unmirror_point(s1.aim, width, True)
        if (
            (s0.due, s0.source, s0.owner, s0.kind, s0.target)
            != (s1.due, s1.source, s1.owner, s1.kind, s1.target)
            or _value_diff(s0.damage, s1.damage, num_tol=num_tol)
            or _value_diff(s0.radius, s1.radius, num_tol=num_tol)
            or point_error(a0, a1) > pos_tol
        ):
            return {
                "stage": "shots",
                "shot_index": idx,
                "forward": {
                    "due": s0.due, "source": s0.source, "owner": s0.owner, "kind": s0.kind,
                    "target": s0.target, "damage": s0.damage, "aim": list(a0), "radius": s0.radius,
                },
                "mirrored": {
                    "due": s1.due, "source": s1.source, "owner": s1.owner, "kind": s1.kind,
                    "target": s1.target, "damage": s1.damage, "aim": list(a1), "radius": s1.radius,
                },
            }
    return None


def _unit_state(u, width: int, reverse: bool) -> dict:
    return {
        "owner": u.owner,
        "kind": u.kind,
        "hp": u.hp,
        "order": {
            "verb": u.order.verb,
            "target": u.order.target,
            "point": list(unmirror_point(u.order.point, width, reverse)) if u.order.point is not None else None,
            "item": u.order.item,
        },
        "ready": u.ready,
        "windup": u.windup,
        "aiming": u.aiming,
        "focus": u.focus,
        "blocked": u.blocked,
        "started": u.started,
        "builders_needed": u.builders_needed,
        "renewing": u.renewing,
        "resource_id": u.resource_id,
        "capacity_used": u.capacity_used,
        "inside": u.inside,
        "cargo_kind": u.cargo_kind,
        "cargo": u.cargo,
        "work": u.work,
        "returning": u.returning,
        "mine": u.mine,
        "shot_no": u.shot_no,
        "queue": [(j.item, j.ticks, list(j.spent), j.pop) for j in u.queue],
    }


def _compare_units(w_fwd, w_rev, width: int, pos_tol: float, num_tol: float):
    max_err = 0.0
    max_info = None
    u_fwd, u_rev = w_fwd.units, w_rev.units
    if len(u_fwd) != len(u_rev) or u_fwd.keys() != u_rev.keys():
        return (
            {
                "stage": "units",
                "reason": "unit_id_set_mismatch",
                "only_forward": sorted(u_fwd.keys() - u_rev.keys())[:10],
                "only_mirrored": sorted(u_rev.keys() - u_fwd.keys())[:10],
            },
            max_err,
            max_info,
        )
    for uid, u0 in u_fwd.items():
        u1 = u_rev[uid]
        dx = abs(u0.x - (width - u1.x))
        dy = abs(u0.y - u1.y)
        err = dx if dx >= dy else dy
        if err > max_err:
            max_err = err
            max_info = {
                "tick": w_fwd.tick,
                "unit_id": uid,
                "kind": u0.kind,
                "forward_pos": [u0.x, u0.y],
                "mirrored_unmirrored_pos": [width - u1.x, u1.y],
                "error": err,
            }
        o0, o1 = u0.order, u1.order
        same_scalars = (
            u0.owner == u1.owner
            and u0.kind == u1.kind
            and abs(u0.hp - u1.hp) <= num_tol
            and o0.verb == o1.verb
            and o0.target == o1.target
            and o0.item == o1.item
            and u0.ready == u1.ready
            and u0.windup == u1.windup
            and u0.aiming == u1.aiming
            and u0.focus == u1.focus
            and u0.blocked == u1.blocked
            and u0.started == u1.started
            and u0.builders_needed == u1.builders_needed
            and u0.renewing == u1.renewing
            and u0.resource_id == u1.resource_id
            and u0.capacity_used == u1.capacity_used
            and u0.inside == u1.inside
            and u0.cargo_kind == u1.cargo_kind
            and u0.cargo == u1.cargo
            and u0.work == u1.work
            and u0.returning == u1.returning
            and u0.mine == u1.mine
            and u0.shot_no == u1.shot_no
            and len(u0.queue) == len(u1.queue)
        )
        same_order_pt = (o0.point is None and o1.point is None) or (
            o0.point is not None
            and o1.point is not None
            and abs(o0.point[0] - (width - o1.point[0])) <= pos_tol
            and abs(o0.point[1] - o1.point[1]) <= pos_tol
        )
        same_queue = same_scalars and all(
            j0.item == j1.item and j0.ticks == j1.ticks and j0.spent == j1.spent and j0.pop == j1.pop
            for j0, j1 in zip(u0.queue, u1.queue)
        )
        if same_scalars and same_order_pt and same_queue and err <= pos_tol:
            continue
        p0 = unmirror_point(u0.pos, width, False)
        p1 = unmirror_point(u1.pos, width, True)
        s0 = _unit_state(u0, width, False)
        s1 = _unit_state(u1, width, True)
        bad = []
        for key in s0:
            if key == "order":
                op0, op1 = s0["order"]["point"], s1["order"]["point"]
                if (
                    s0["order"]["verb"] != s1["order"]["verb"]
                    or s0["order"]["target"] != s1["order"]["target"]
                    or s0["order"]["item"] != s1["order"]["item"]
                    or point_error(op0, op1) > pos_tol
                ):
                    bad.append("order")
            elif _value_diff(s0[key], s1[key], num_tol=num_tol):
                bad.append(key)
        if err > pos_tol:
            bad.append("pos")
        return (
            {
                "stage": "units",
                "unit_id": uid,
                "fields": bad,
                "forward": {**s0, "pos": list(p0)},
                "mirrored": {**s1, "pos": list(p1)},
            },
            max_err,
            max_info,
        )
    return None, max_err, max_info


def _compare_nodes(w_fwd, w_rev, width: int, pos_tol: float):
    if set(w_fwd.nodes) != set(w_rev.nodes):
        return {
            "stage": "nodes",
            "reason": "node_id_set_mismatch",
            "only_forward": sorted(set(w_fwd.nodes) - set(w_rev.nodes))[:10],
            "only_mirrored": sorted(set(w_rev.nodes) - set(w_fwd.nodes))[:10],
        }
    h0 = getattr(w_fwd, "harvest", None)
    h1 = getattr(w_rev, "harvest", None)
    h0_nodes = getattr(h0, "_nodes", {}) if h0 is not None else {}
    h1_nodes = getattr(h1, "_nodes", {}) if h1 is not None else {}
    for nid in sorted(w_fwd.nodes):
        n0, n1 = w_fwd.nodes[nid], w_rev.nodes[nid]
        p0 = unmirror_point(n0.pos, width, False)
        p1 = unmirror_point(n1.pos, width, True)
        if (n0.kind, n0.amount, n0.medium, n0.farm) != (n1.kind, n1.amount, n1.medium, n1.farm) or point_error(p0, p1) > pos_tol:
            return {
                "stage": "nodes",
                "node_id": nid,
                "forward": {"kind": n0.kind, "pos": list(p0), "amount": n0.amount, "medium": n0.medium, "farm": n0.farm},
                "mirrored": {"kind": n1.kind, "pos": list(p1), "amount": n1.amount, "medium": n1.medium, "farm": n1.farm},
            }
        e0, e1 = h0_nodes.get(nid), h1_nodes.get(nid)
        if (e0 is None) != (e1 is None):
            return {"stage": "harvest", "node_id": nid, "reason": "harvest_registration_mismatch"}
        if e0 is not None:
            k0 = (e0.source, e0.collected, e0.decayed, e0.destroyed, e0.prep_left, e0.decay_active, e0.decay_acc, e0.depleted)
            k1 = (e1.source, e1.collected, e1.decayed, e1.destroyed, e1.prep_left, e1.decay_active, e1.decay_acc, e1.depleted)
            if k0 != k1:
                return {
                    "stage": "harvest",
                    "node_id": nid,
                    "forward": e0.export(),
                    "mirrored": e1.export(),
                }
    return None


def _compare_players(w_fwd, w_rev):
    if w_fwd.outcome != w_rev.outcome:
        return {"stage": "outcome", "forward": w_fwd.outcome, "mirrored": w_rev.outcome}
    for seat in sorted(w_fwd.players):
        p0, p1 = w_fwd.players[seat], w_rev.players[seat]
        r0 = [(nid, row[1], row[3], row[4]) for nid, row in p0.resources.items()]
        r1 = [(nid, row[1], row[3], row[4]) for nid, row in p1.resources.items()]
        s0 = (
            tuple(p0.stock), p0.age, tuple(p0.techs), p0.next_id, p0.pop,
            p0.housing, p0.reserved, p0.defeated,
            {k: tuple(v) for k, v in p0.totals.items()},
            sorted(p0.visible), dict(p0.handles), r0,
        )
        s1 = (
            tuple(p1.stock), p1.age, tuple(p1.techs), p1.next_id, p1.pop,
            p1.housing, p1.reserved, p1.defeated,
            {k: tuple(v) for k, v in p1.totals.items()},
            sorted(p1.visible), dict(p1.handles), r1,
        )
        if s0 != s1:
            return {
                "stage": "players",
                "seat": seat,
                "forward": {
                    "stock": list(p0.stock), "age": p0.age, "techs": list(p0.techs),
                    "pop": p0.pop, "housing": p0.housing, "reserved": p0.reserved,
                    "defeated": p0.defeated, "visible_count": len(p0.visible),
                    "totals": {k: list(v) for k, v in p0.totals.items()},
                },
                "mirrored": {
                    "stock": list(p1.stock), "age": p1.age, "techs": list(p1.techs),
                    "pop": p1.pop, "housing": p1.housing, "reserved": p1.reserved,
                    "defeated": p1.defeated, "visible_count": len(p1.visible),
                    "totals": {k: list(v) for k, v in p1.totals.items()},
                },
            }
    return None


def _entity_snippet(w, uid: int, width: int, reverse: bool):
    u = w.units.get(uid)
    if u is None:
        return None
    spec = w.spec(u)
    cx, cy = floor(u.x), floor(u.y)
    info = {
        "id": u.id,
        "owner": u.owner,
        "kind": u.kind,
        "raw_pos": [u.x, u.y],
        "unmirrored_pos": list(unmirror_point(u.pos, width, reverse)),
        "cell": [cx, cy],
        "unmirrored_cell": list(unmirror_cell((cx, cy), width, reverse)),
        "elevation": battlefield._elevation_at(w.grid, u.pos),
        "cell_elevation": w.grid.elevation(u.pos),
        "facing": w.players[u.owner].slot.facing,
        "hp": u.hp,
        "footprint": spec.footprint,
        "order": {
            "verb": u.order.verb,
            "target": u.order.target,
            "item": u.order.item,
        },
    }
    if spec.footprint:
        cells = w.grid.footprint(u.pos, spec.footprint)
        info["footprint_heights"] = [
            [x, y, w.grid.heights[y][x]] for x, y in cells
        ]
    return info


def _collect_context(w_fwd, w_rev, diff: dict, width: int) -> tuple[dict, str | None]:
    ids = []
    for side in ("forward", "mirrored"):
        row = diff.get(side)
        if isinstance(row, dict):
            for key in ("actor", "source", "target", "carrier", "builder"):
                val = row.get(key)
                if isinstance(val, int) and val > 0 and val not in ids:
                    ids.append(val)
    if isinstance(diff.get("unit_id"), int) and diff["unit_id"] not in ids:
        ids.append(diff["unit_id"])

    entities = {}
    for uid in ids[:4]:
        f_ctx = _entity_snippet(w_fwd, uid, width, False)
        r_ctx = _entity_snippet(w_rev, uid, width, True)
        if f_ctx or r_ctx:
            entities[str(uid)] = {"forward": f_ctx, "mirrored": r_ctx}

    diagnosis = None
    fwd_row = diff.get("forward")
    rev_row = diff.get("mirrored")
    if isinstance(fwd_row, dict) and isinstance(rev_row, dict):
        src_id = fwd_row.get("actor") or fwd_row.get("source")
        tgt_id = fwd_row.get("target")
        if src_id and tgt_id and str(src_id) in entities and str(tgt_id) in entities:
            sf, sr = entities[str(src_id)]["forward"], entities[str(src_id)]["mirrored"]
            tf, tr = entities[str(tgt_id)]["forward"], entities[str(tgt_id)]["mirrored"]
            if sf and sr and tf and tr:
                df = sf["elevation"] - tf["elevation"]
                dr = sr["elevation"] - tr["elevation"]
                if df != dr:
                    details = []
                    for role, ef, er in (("source", sf, sr), ("target", tf, tr)):
                        if ef["elevation"] != er["elevation"]:
                            int_x = float(ef["raw_pos"][0]).is_integer()
                            details.append(
                                f"{role}({ef['kind']}, footprint={ef['footprint']}, int_x={int_x}): "
                                f"fwd cell={ef['cell']} elev={ef['elevation']} vs "
                                f"rev cell={er['cell']} elev={er['elevation']}"
                            )
                    diagnosis = (
                        "Elevation modifier mismatch at launch/hit: "
                        f"fwd delta={df} vs rev delta={dr}; " + "; ".join(details)
                    )
    return {"entities": entities}, diagnosis


def probe_match(
    cfg: Match,
    *,
    seed: int = 17,
    rules: Rules | None = None,
    book: dict | None = None,
    seconds: float | None = None,
    pos_tol: float = 1e-5,
    num_tol: float = 1e-9,
    max_wall_s: float = 180.0,
    case_name: str = "custom",
) -> dict:
    if seconds is not None and (not isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive")
    if not isfinite(pos_tol) or pos_tol < 0:
        raise ValueError("pos_tol must be non-negative")
    if not isfinite(num_tol) or num_tol < 0:
        raise ValueError("num_tol must be non-negative")
    if not isfinite(max_wall_s) or max_wall_s <= 0:
        raise ValueError("max_wall_s must be positive")

    rules = rules or Rules.load(DEFAULT_RULES)
    book = openings(DEFAULT_BOOK if book is None else book)
    t0 = perf_counter()
    w_fwd, bots_fwd = setup(cfg, seed=seed, rules=rules, book=book, trace=True, reverse=False)
    w_rev, bots_rev = setup(cfg, seed=seed, rules=rules, book=book, trace=True, reverse=True)
    worlds = (w_fwd, w_rev)
    starts = [w.checksum() for w in worlds]
    width = w_fwd.grid.width
    period = w_fwd.ticks(cfg.interval)
    stop_tick = min(w_fwd.limit, w_fwd.ticks(seconds)) if seconds is not None else w_fwd.limit

    max_pos_err = 0.0
    max_pos_info = None
    event_cursor = 0
    divergence = None
    status = "matched"

    def check_state():
        nonlocal max_pos_err, max_pos_info, event_cursor
        diff = _compare_events(w_fwd.events, w_rev.events, event_cursor, width, pos_tol, num_tol)
        if diff is not None:
            return diff
        event_cursor = len(w_fwd.events)
        diff = _compare_shots(w_fwd, w_rev, width, pos_tol, num_tol)
        if diff is not None:
            return diff
        diff, tick_err, tick_info = _compare_units(w_fwd, w_rev, width, pos_tol, num_tol)
        if tick_err > max_pos_err:
            max_pos_err = tick_err
            max_pos_info = tick_info
        if diff is not None:
            return diff
        diff = _compare_nodes(w_fwd, w_rev, width, pos_tol)
        if diff is not None:
            return diff
        return _compare_players(w_fwd, w_rev)

    while True:
        diff = check_state()
        if diff is not None:
            context, diagnosis = _collect_context(w_fwd, w_rev, diff, width)
            divergence = {
                "tick": w_fwd.tick,
                "time_s": w_fwd.time,
                "detail": diff,
                "context": context,
                "diagnosis": diagnosis,
            }
            status = "diverged"
            break
        if w_fwd.tick >= stop_tick or w_fwd.outcome is not None or w_rev.outcome is not None:
            break
        if perf_counter() - t0 >= max_wall_s:
            status = "wall_limit"
            break
        if w_fwd.tick % period == 0:
            batch_fwd = {
                seat: tuple(bots_fwd[seat](w_fwd.observe(seat)))
                for seat in sorted(bots_fwd)
                if not w_fwd.players[seat].defeated
            }
            batch_rev = {
                seat: tuple(bots_rev[seat](w_rev.observe(seat)))
                for seat in sorted(bots_rev)
                if not w_rev.players[seat].defeated
            }
            cmd_diff = _compare_orders(batch_fwd, batch_rev, width, pos_tol)
            if cmd_diff is not None:
                context, diagnosis = _collect_context(w_fwd, w_rev, cmd_diff, width)
                divergence = {
                    "tick": w_fwd.tick,
                    "time_s": w_fwd.time,
                    "detail": cmd_diff,
                    "context": context,
                    "diagnosis": diagnosis,
                }
                status = "diverged"
                break
            r_fwd = w_fwd.issue(batch_fwd)
            r_rev = w_rev.issue(batch_rev)
            if r_fwd != r_rev:
                rec_diff = {
                    "stage": "receipts",
                    "forward": [list(row) for row in r_fwd],
                    "mirrored": [list(row) for row in r_rev],
                }
                divergence = {
                    "tick": w_fwd.tick,
                    "time_s": w_fwd.time,
                    "detail": rec_diff,
                    "context": {"entities": {}},
                    "diagnosis": None,
                }
                status = "diverged"
                break
        w_fwd.step()
        w_rev.step()

    return {
        "schema": "sim.mirror_probe.v1",
        "case": case_name,
        "status": status,
        "config": {
            "seed": seed,
            "terrain": cfg.terrain,
            "teams": list(cfg.teams),
            "strategies": list(cfg.strategies or (book["default"],) * len(cfg.teams)),
            "limit_s": cfg.limit_s,
            "seconds": seconds,
            "hz": cfg.hz,
            "interval": cfg.interval,
            "grid": [w_fwd.grid.width, w_fwd.grid.height],
            "rules_fingerprint": rules.fingerprint,
            "openings_digest": digest(book),
            "pos_tol": pos_tol,
            "num_tol": num_tol,
        },
        "runs": [
            dict(reverse=bool(i), initial=starts[i], final=w.checksum(), events=digest(w.events))
            for i, w in enumerate(worlds)
        ],
        "ticks_checked": w_fwd.tick,
        "time_s": w_fwd.time,
        "elapsed_s": round(perf_counter() - t0, 3),
        "max_pos_error": max_pos_err,
        "max_pos_error_at": max_pos_info,
        "divergence": divergence,
    }


def run_probe(
    case: str = "auto",
    *,
    seed: int = 17,
    seconds: float | None = None,
    pos_tol: float = 1e-5,
    num_tol: float = 1e-9,
    max_wall_s: float = 180.0,
    rules_path: Path | None = None,
    book_path: Path | None = None,
) -> dict:
    rules = Rules.load(rules_path or DEFAULT_RULES)
    book = openings(book_path or DEFAULT_BOOK)
    t0 = perf_counter()
    if case in ("primary", "ffa"):
        run = probe_match(
            build_case(case),
            seed=seed,
            rules=rules,
            book=book,
            seconds=seconds,
            pos_tol=pos_tol,
            num_tol=num_tol,
            max_wall_s=max_wall_s,
            case_name=case,
        )
        return {"mode": case, "runs": [run]}
    if case != "auto":
        raise ValueError(f"unknown case mode: {case!r}")

    primary = probe_match(
        build_case("primary"),
        seed=seed,
        rules=rules,
        book=book,
        seconds=seconds,
        pos_tol=pos_tol,
        num_tol=num_tol,
        max_wall_s=max_wall_s,
        case_name="primary",
    )
    runs = [primary]
    if primary["status"] == "matched":
        remaining = max_wall_s - (perf_counter() - t0)
        if remaining > 0.5:
            runs.append(
                probe_match(
                    build_case("ffa"),
                    seed=seed,
                    rules=rules,
                    book=book,
                    seconds=seconds,
                    pos_tol=pos_tol,
                    num_tol=num_tol,
                    max_wall_s=remaining,
                    case_name="ffa",
                )
            )
    return {"mode": case, "runs": runs}


def format_report(summary: dict) -> str:
    lines = []
    for run in summary["runs"]:
        cfg = run["config"]
        lines.append(
            f"[{run['case']}] status={run['status']} seed={cfg['seed']} terrain={cfg['terrain']} "
            f"teams={tuple(cfg['teams'])} strategies={tuple(cfg['strategies'])} "
            f"ticks={run['ticks_checked']} time={run['time_s']}s elapsed={run['elapsed_s']}s "
            f"max_pos_err={run['max_pos_error']:.3e}"
        )
        div = run["divergence"]
        if div is None:
            lines.append("  no substantive divergence found within checked window")
            continue
        detail = div["detail"]
        lines.append(
            f"  first divergence: tick={div['tick']} (t={div['time_s']}s) stage={detail['stage']}"
        )
        if "fields" in detail:
            lines.append(f"  differing fields: {', '.join(detail['fields'])}")
        if "forward" in detail:
            lines.append(f"  forward : {json.dumps(detail['forward'], ensure_ascii=False)}")
        if "mirrored" in detail:
            lines.append(f"  mirrored: {json.dumps(detail['mirrored'], ensure_ascii=False)}")
        for uid, pair in div["context"].get("entities", {}).items():
            for label in ("forward", "mirrored"):
                ent = pair.get(label)
                if not ent:
                    continue
                extra = f" footprint_heights={ent['footprint_heights']}" if "footprint_heights" in ent else ""
                raw_elev = f" cell_elev={ent['cell_elevation']}" if "cell_elevation" in ent else ""
                lines.append(
                    f"  entity {uid} ({label}): {ent['kind']} seat={ent['owner']} "
                    f"raw_pos={ent['raw_pos']} cell={ent['cell']} elev={ent['elevation']}{raw_elev}{extra}"
                )
        if div.get("diagnosis"):
            lines.append(f"  diagnosis: {div['diagnosis']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", choices=("auto", "primary", "ffa"), default="auto")
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--seconds", type=float, default=None, help="short-test cap in simulated seconds")
    cli.add_argument("--pos-tol", type=float, default=1e-5, help="ignore continuous position diffs <= tol")
    cli.add_argument("--max-wall-s", type=float, default=180.0, help="wall-clock safety budget in seconds")
    cli.add_argument("--rules", type=Path, default=None, help="override rules JSON (default sim/standard.json)")
    cli.add_argument("--book", type=Path, default=None, help="override openings JSON (default sim/combined.json)")
    cli.add_argument("--json", action="store_true", help="print compact JSON output")
    args = cli.parse_args(argv)
    summary = run_probe(
        args.case,
        seed=args.seed,
        seconds=args.seconds,
        pos_tol=args.pos_tol,
        max_wall_s=args.max_wall_s,
        rules_path=args.rules,
        book_path=args.book,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
