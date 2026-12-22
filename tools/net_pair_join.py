"""Join a validated paired match schedule with simulation results."""

from __future__ import annotations

import json
import math

from tools.net_pair_schedule import validate

_STATUSES = ("win", "draw", "timeout")
_MODES = {2: "1v1", 4: "2v2"}


def _non_neg_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _finite_real(value: object, name: str) -> int | float:
    if type(value) is int:
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} exceeds finite float range") from exc
        if not math.isfinite(as_float):
            raise ValueError(f"{name} must be finite")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return 0.0 if value == 0.0 else value
    raise ValueError(f"{name} must be a finite real number")


def _same_game(got: object, want: dict[str, object]) -> bool:
    return (
        isinstance(got, dict)
        and got == want
        and type(got["seed"]) is int
        and type(got["slot"]) is int
        and isinstance(got["teams"], list)
        and all(type(t) is int for t in got["teams"])
    )


def _outcome(rec: dict[str, object], game: dict[str, object], where: str) -> float:
    status = rec.get("status")
    if not isinstance(status, str) or status not in _STATUSES:
        raise ValueError(f"{where} status must be one of {_STATUSES}")
    winners = rec.get("winners")
    if status != "win":
        if winners is not None and not (isinstance(winners, list) and not winners):
            raise ValueError(f"{where} {status} must not carry winners")
        return 0.5
    if not isinstance(winners, list) or not all(type(w) is int for w in winners):
        raise ValueError(f"{where} winners must be a list of seat ints")
    winner_set = set(winners)
    if len(winner_set) != len(winners):
        raise ValueError(f"{where} winners contains duplicate seats")
    team_seats: dict[int, set[int]] = {}
    for seat, team in enumerate(game["teams"], start=1):  # type: ignore[arg-type]
        team_seats.setdefault(team, set()).add(seat)
    if winner_set not in team_seats.values():
        raise ValueError(f"{where} winners must be one complete team")
    return 1.0 if game["slot"] in winner_set else 0.0


def join(
    schedule: list[dict[str, object]],
    results: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Join a validated schedule with simulation results for net_pair_delta.summarize."""
    validate(schedule)
    if not isinstance(results, list):
        raise TypeError("results must be a list")

    expected = {(g["block"], g["arm"]): g for g in schedule}
    joined: dict[tuple[object, object], dict[str, object]] = {}

    for index, rec in enumerate(results):
        where = f"result {index}"
        if not isinstance(rec, dict):
            raise TypeError(f"{where} must be a dict")
        source = rec.get("source")
        if not isinstance(source, str) or source != "simulation":
            raise ValueError(f"{where} source must be 'simulation'")
        game = rec.get("game")
        if not isinstance(game, dict):
            raise ValueError(f"{where} game must be a dict")
        block, arm = game.get("block"), game.get("arm")
        if not isinstance(block, str) or not isinstance(arm, str):
            raise ValueError(f"{where} game block and arm must be strings")
        key = (block, arm)
        want = expected.get(key)
        if want is None or not _same_game(game, want):
            raise ValueError(f"{where} game does not match schedule")
        if key in joined:
            raise ValueError(f"{where} duplicates {(block, arm)!r}")

        outcome = _outcome(rec, want, where)
        utility = _finite_real(rec.get("utility"), f"{where} utility")
        opportunities = _non_neg_int(rec.get("opportunities"), f"{where} opportunities")
        changes = _non_neg_int(rec.get("changes"), f"{where} changes")
        if changes > opportunities:
            raise ValueError(f"{where} changes cannot exceed opportunities")
        if arm == "reference" and changes != 0:
            raise ValueError(f"{where} reference arm must have changes == 0")

        joined[key] = {
            "block": want["block"],
            "arm": want["arm"],
            "cluster": json.dumps(
                [want["map"], want["seed"]], ensure_ascii=True, separators=(",", ":")
            ),
            "mode": _MODES[len(want["players"])],  # type: ignore[arg-type]
            "outcome": outcome,
            "utility": utility,
            "opportunities": opportunities,
            "changes": changes,
        }

    if len(joined) != len(expected):
        raise ValueError(
            f"results incomplete: got {len(joined)} of {len(expected)} scheduled games"
        )
    return [joined[(g["block"], g["arm"])] for g in schedule]
