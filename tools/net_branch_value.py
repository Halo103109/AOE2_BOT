"""Short-horizon value of switching one first order from archer to skirmisher.

evaluate(bow, skirm, slot=N) takes two simulator reports forked from the same
decision point and returns skirmisher minus archer for the tested seat.  Pairs from the
same opening must stay together in evaluation.  Diagnostic only: no reward weights, no I/O.
"""

from __future__ import annotations

import math

from tools import net_team_payoff

WORKER = "villager"


def _side(report, slot, label):
    try:
        payoff = net_team_payoff.score(report, slot)
        for seat, row in report["players"].items():
            net_team_payoff._counts(row.get("alive"), f"players[{seat}].alive")
        net_team_payoff._int(report.get("seed"), "seed")
        net_team_payoff._number(report.get("time"), "time")
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return payoff


def _delta(after, before):
    value = after - before
    if not math.isfinite(value):
        raise ValueError("branch difference overflows")
    return value


def _same_moment(bow, skirm):
    """True at one shared time; False if a decided branch simply stopped first."""
    if bow["time"] == skirm["time"]:
        return True
    first = min(bow, skirm, key=lambda report: report["time"])
    if first["status"] == "timeout":
        raise ValueError("evaluation times differ without an early win or draw")
    return False


def evaluate(bow, skirm, *, slot):
    """Return skirmisher-minus-archer differences for one paired opening.

    When a win or draw ended one branch earlier, the states are from different
    moments: comparable is False and every state difference is None.  win_delta
    is separate and needs only that neither branch timed out.
    """
    old, new = _side(bow, slot, "bow"), _side(skirm, slot, "skirm")
    if bow["seed"] != skirm["seed"]:
        raise ValueError("branches must share one seed")
    teams = [{seat: row["team"] for seat, row in report["players"].items()}
             for report in (bow, skirm)]
    if teams[0] != teams[1]:
        raise ValueError("branches must share the same seats and teams")
    result = dict(comparable=_same_moment(bow, skirm), exchange=None, balance=None,
                  villagers=None, produced_villagers=None, win_delta=None)
    if result["comparable"]:
        a, b = bow["players"][str(slot)], skirm["players"][str(slot)]
        result.update(
            exchange=_delta(new["utility"], old["utility"]),
            balance=_delta(new["balance"], old["balance"]),
            villagers=b["alive"].get(WORKER, 0) - a["alive"].get(WORKER, 0),
            produced_villagers=b["produced"].get(WORKER, 0) - a["produced"].get(WORKER, 0))
    if not (old["timeout"] or new["timeout"]):
        result["win_delta"] = new["outcome"] - old["outcome"]
    return result
