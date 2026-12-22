"""Post-match team payoff for one seat of a finished simulator report.

score(report, slot) reads the JSON written by sim.run.report and returns the
tested seat's team view: the match outcome kept apart from the resource
exchange (utility) and the remaining value (balance).  Diagnostic only: it
uses the standard library and never loads a candidate controller.

Usage: python -m tools.net_team_payoff REPORT.json SLOT
"""

from __future__ import annotations

import json
import math
import sys

STATUSES = ("win", "draw", "timeout")


def _int(value, name, low=0):
    if type(value) is not int or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


def _seat(key):
    if type(key) is not str or not key.isdigit() or key != str(int(key)) or int(key) < 1:
        raise ValueError(f"illegal seat key {key!r}")
    return int(key)


def _counts(value, name):
    if type(value) is not dict:
        raise ValueError(f"{name} must be a mapping")
    for key, count in value.items():
        if type(key) is not str:
            raise ValueError(f"{name} keys must be strings")
        _int(count, f"{name}[{key!r}]")
    return value


def _player(seat, row):
    name = f"players[{seat}]"
    if type(row) is not dict:
        raise ValueError(f"{name} must be a mapping")
    stock = row.get("stock")
    if type(stock) not in (list, tuple) or len(stock) != 4:
        raise ValueError(f"{name}.stock must hold four amounts")
    for item in ("produced", "lost"):
        _counts(row.get(item), f"{name}.{item}")
    _int(row.get("pop"), f"{name}.pop")
    return {
        "team": _int(row.get("team"), f"{name}.team", 1),
        "hp": _number(row.get("hp_value"), f"{name}.hp_value"),
        "loss": _number(row.get("loss_value"), f"{name}.loss_value"),
        "stock": sum(_number(v, f"{name}.stock") for v in stock),
    }


def _winners(report, teams, players):
    status = report.get("status")
    if type(status) is not str or status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    winners = report.get("winners")
    if type(winners) not in (list, tuple):
        raise ValueError("winners must be a list of seats")
    seats = [_int(seat, "winner seat", 1) for seat in winners]
    if len(set(seats)) != len(seats):
        raise ValueError("duplicate winner seat")
    if any(seat not in players for seat in seats):
        raise ValueError("winner seat is not a player")
    if status != "win":
        if seats:
            raise ValueError(f"{status} report must have no winners")
        return status, None
    if not seats:
        raise ValueError("win report needs the winning team")
    team = players[seats[0]]["team"]
    if set(seats) != set(teams[team]):
        raise ValueError("winners must be exactly one complete team")
    return status, team


def score(report, slot):
    """Return the tested seat's team payoff for a finished report."""
    if type(report) is not dict:
        raise ValueError("report must be a mapping")
    seat = _int(slot, "slot", 1)
    rows = report.get("players")
    if type(rows) is not dict or not rows:
        raise ValueError("players must be a non-empty mapping")
    # Canonical keys only, so "1" and "01" can never alias the same seat.
    players = {_seat(key): _player(key, row) for key, row in rows.items()}
    teams = {}
    for number in sorted(players):
        teams.setdefault(players[number]["team"], []).append(number)
    if len(teams) != 2:
        raise ValueError(f"expected exactly two teams, got {len(teams)}")
    if seat not in players:
        raise ValueError(f"slot {seat} is not a player")
    status, winner = _winners(report, teams, players)
    team = players[seat]["team"]
    enemy = next(t for t in teams if t != team)
    def total(side, field):
        return sum(players[s][field] for s in teams[side])

    size, own_loss, enemy_loss = len(teams[team]), total(team, "loss"), total(enemy, "loss")
    own_left = total(team, "hp") + total(team, "stock")
    enemy_left = total(enemy, "hp") + total(enemy, "stock")
    if not all(map(math.isfinite, (own_loss, enemy_loss, own_left, enemy_left))):
        raise ValueError("team totals overflow")
    won = winner == team  # an actual win; a timeout is never one
    return {
        "slot": seat,
        "team": team,
        "seats": list(teams[team]),
        "enemy_seats": list(teams[enemy]),
        "status": status,
        "won": won,
        "timeout": status == "timeout",
        "outcome": 1.0 if won else (0.0 if status == "win" else 0.5),
        "utility": (enemy_loss - own_loss) / size,
        "balance": (own_left - enemy_left) / size,
        "own_loss": own_loss,
        "enemy_loss": enemy_loss,
        "own_left": own_left,
        "enemy_left": enemy_left,
    }


def _unique(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def load(path):
    """Read a report, refusing duplicate keys that json would silently merge."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=_unique)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    print(json.dumps(score(load(args[0]), int(args[1])), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
