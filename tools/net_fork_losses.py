"""Split branch exchange gain into extra enemy loss and saved own loss."""
from __future__ import annotations

from fractions import Fraction
import math

from tools.net_branch_value import evaluate
from tools.net_team_payoff import score

METRICS = ("enemy_extra", "own_saved", "exchange")
FIELDS = ("group", "take", "base", *METRICS)


def _num(val: object, label: str) -> int | float:
    try:
        if type(val) in (int, float) and math.isfinite(val):
            return val
    except OverflowError:
        pass
    raise ValueError(f"{label} must be a finite number")


def _check(enemy_extra: float, own_saved: float, exchange: float, scale: float = 0.0) -> None:
    tol = max(1e-9 * max(abs(enemy_extra), abs(own_saved), abs(exchange)), 1e-12 * scale)
    if not math.isclose(enemy_extra + own_saved, exchange, rel_tol=1e-9, abs_tol=tol):
        raise ValueError("enemy_extra + own_saved must match exchange")


def parts(bow: dict, skirm: dict, *, slot: int) -> dict[str, float]:
    """Return per-own-seat exchange parts for one comparable bow/skirm fork."""
    branch = evaluate(bow, skirm, slot=slot)
    if not branch["comparable"]:
        raise ValueError("branches ended at different times and are not comparable")
    old, new = score(bow, slot), score(skirm, slot)
    size = len(old["seats"])
    enemy_extra = (new["enemy_loss"] - old["enemy_loss"]) / size + 0.0
    own_saved = (old["own_loss"] - new["own_loss"]) / size + 0.0
    exchange = branch["exchange"] + 0.0
    _check(enemy_extra, own_saved, exchange,
           max(old["enemy_loss"], new["enemy_loss"], old["own_loss"], new["own_loss"]) / size)
    return {"enemy_extra": enemy_extra, "own_saved": own_saved, "exchange": exchange}


def summarize(rows: list[dict]) -> dict[str, float | int]:
    """Return equal-group-weighted mean policy-minus-base exchange parts."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    groups: dict[str, list[tuple[int, dict[str, Fraction]]]] = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or any(k not in row for k in FIELDS):
            raise ValueError(f"rows[{i}] must be a dict with all required fields")
        grp, take, base = row["group"], row["take"], row["base"]
        if type(grp) is not str or not grp.strip() or type(take) is not bool or type(base) is not bool:
            raise ValueError(f"rows[{i}] has invalid group, take, or base")
        vals = {k: _num(row[k], f"rows[{i}].{k}") for k in METRICS}
        _check(*(float(vals[k]) for k in METRICS))
        groups.setdefault(grp, []).append((take - base, {k: Fraction(vals[k]) for k in METRICS}))
    def mean(key):
        group_means = [sum(sign * v[key] for sign, v in g) / len(g) for g in groups.values()]
        return float(sum(group_means) / len(groups)) + 0.0

    avg = {k: mean(k) for k in METRICS}
    return {**avg, "orders": len(rows), "groups": len(groups)}
