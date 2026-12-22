"""Coverage counts for timeouts, Castle Age, workshops, rams, and town centers.

Pure in-memory diagnostic for verified simulation results. Reports observed
coverage only; counts cannot be treated directly as failure causes.
"""
from __future__ import annotations
from collections.abc import Mapping, Sequence
import math

SCHEMA = "aoe2.net_siege_coverage.v1"
STATUSES, RAMS = ("win", "draw", "timeout"), ("ram", "capped_ram", "siege_ram")
TEAMS, MODES = {2: (1, 2), 4: (1, 1, 2, 2)}, {2: "1v1", 4: "2v2"}
NOTE = ("Coverage diagnostic only: reports observed timeout, Castle Age, workshop, "
        "ram, and town-center counts without attributing failure causes.")


def _req(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _int(val: object, name: str, lo: int = 0, hi: int | None = None) -> int:
    _req(type(val) is int and val >= lo and (hi is None or val <= hi), f"invalid {name}")
    return val


def _text(val: object, name: str) -> str:
    _req(type(val) is str and bool(val), f"invalid {name}")
    return val


def _parse_row(row: object):
    _req(isinstance(row, Mapping) and type(row.get("source")) is str and row["source"] == "simulation", "bad source")
    game, report = row.get("game"), row.get("report")
    _req(isinstance(game, Mapping) and isinstance(report, Mapping), "game and report must be mappings")
    block, map_ = _text(game.get("block"), "game.block"), _text(game.get("map"), "game.map")
    _req(_text(game.get("arm"), "game.arm") in ("reference", "candidate"), "invalid game.arm")
    seed, gp, gt = _int(game.get("seed"), "game.seed"), game.get("players"), game.get("teams")
    _req(isinstance(gp, (list, tuple)) and len(gp) in TEAMS, "invalid game.players")
    names = tuple(_text(p, "game.players") for p in gp)
    _req(isinstance(gt, (list, tuple)) and all(type(t) is int for t in gt) and tuple(gt) == TEAMS[len(names)], "bad teams")
    slot = _int(game.get("slot"), "game.slot", 1, len(names))
    _req("slot" not in row or _int(row["slot"], "slot", 1) == slot, "slot mismatch")
    status, elapsed = report.get("status"), report.get("time")
    _req(type(status) is str and status in STATUSES, "invalid report.status")
    _req(type(elapsed) in (int, float) and elapsed >= 0 and (type(elapsed) is int or math.isfinite(elapsed)), "bad time")
    _req("seed" not in report or _int(report["seed"], "report.seed") == seed, "report.seed mismatch")
    rp, want = report.get("players"), {str(i) for i in range(1, len(names) + 1)}
    _req(isinstance(rp, Mapping) and all(type(k) is str for k in rp) and set(rp) == want, "seat mismatch")
    seats = [rp[str(i)] for i in range(1, len(names) + 1)]
    for p, team in zip(seats, gt):
        _req(isinstance(p, Mapping) and ("team" not in p or _int(p["team"], "team", 1) == team), "invalid seat")
        _int(p.get("age"), "player.age", 1, 4)
        for field in ("built", "produced", "alive"):
            d = p.get(field)
            _req(isinstance(d, Mapping) and all(type(k) is str and type(v) is int and v >= 0 for k, v in d.items()),
                 f"invalid player.{field}")
    arm = names[slot - 1]
    return MODES[len(names)], arm, status, slot, seats, ("p", map_, seed, slot, names, tuple(gt)), ("b", block, arm)


def _seats(players: list[Mapping[str, object]]) -> dict[str, int]:
    rams = [sum(p["produced"].get(k, 0) for k in RAMS) for p in players]
    return dict(seats=len(players), castle_age=sum(p["age"] >= 3 for p in players),
                built_workshop=sum(p["built"].get("workshop", 0) > 0 for p in players),
                produced_ram=sum(n > 0 for n in rams), rams_produced=sum(rams),
                no_town_center_alive=sum(p["alive"].get("town_center", 0) == 0 for p in players))


def _bucket(rows: list[tuple[str, int, list[Mapping[str, object]]]]) -> dict[str, object]:
    return dict(matches=len(rows), timeouts=sum(s == "timeout" for s, _, _ in rows),
                all_seats=_seats([p for _, _, ps in rows for p in ps]),
                tested_seats=_seats([ps[slot - 1] for _, slot, ps in rows]))


def summarize(results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Summarize age, workshop, ram, and town-center coverage by mode and arm."""
    _req(isinstance(results, Sequence) and not isinstance(results, (str, bytes, bytearray)) and bool(results), "empty")
    seen, all_rows, grouped = set(), [], {}
    for raw in results:
        mode, arm, status, slot, seats, pos_key, blk_key = _parse_row(raw)
        _req(pos_key not in seen and blk_key not in seen, "duplicate match")
        seen.update((pos_key, blk_key))
        item = (status, slot, seats)
        all_rows.append(item)
        grouped.setdefault(mode, {}).setdefault(arm, []).append(item)
    return dict(schema=SCHEMA, diagnostic_only=True, note=NOTE, **_bucket(all_rows),
                modes={m: dict(**_bucket([x for xs in by_arm.values() for x in xs]),
                               arms={a: _bucket(xs) for a, xs in sorted(by_arm.items())})
                       for m, by_arm in sorted(grouped.items())})
