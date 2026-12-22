"""Offline cross-horizon ranking diagnostic for 25-minute economy PPO rollouts.

Pure Python 3.11+ stdlib helper, in-memory only. Ranks each matched 4-sample
``(seed, slot)`` group strictly at 1200.0 s under four fixed schemes and emits
equal-weight tie-averaged rows for ``tools.net_eco_pairs.summarize``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math

from tools import net_eco_preference
from tools.net_eco_reward import components, score

SCHEMES = ("old", "no_loss", "income", "joint")
_TOL = 1e-12
_OUT25 = ("delivered", "villagers", "military", "lost_villagers", "castle", "idle_need_s")
_OUT20 = (("military", "military20"), ("no_army", "no_army20"),
          ("delivered", "delivered20"), ("feudal_capped_s", "feudal_capped_s"))
_KEYS = (*_OUT25, *(dst for _, dst in _OUT20), "future")


def _num(value: object, label: str, *, non_negative: bool = True) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite int or float")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(num) or (non_negative and num < 0.0):
        raise ValueError(f"{label} must be finite" + (" and non-negative" if non_negative else ""))
    return 0.0 if num == 0.0 else num


def _mean(values: list[float], label: str) -> float:
    try:
        return _num(math.fsum(values) / len(values), label, non_negative=False)
    except OverflowError as exc:
        raise ValueError(f"{label} exceeds finite float range") from exc


def select(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Rank 4-sample rollout groups at 1200.0 s and return paired-summary rows."""
    if isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("rows must be a non-empty sequence of row mappings")
    try:
        items = list(rows)
    except TypeError as exc:
        raise ValueError("rows must be a non-empty sequence of row mappings") from exc
    net_eco_preference.summarize(items)
    if len({row["arm"] for row in items}) != 1:
        raise ValueError("rows must contain exactly one arm")

    grouped: dict[tuple[int, int], list[tuple[int, dict[str, float], dict[str, float]]]] = {}
    for idx, row in enumerate(items):
        m20, m25 = row["checkpoints"]["1200.0"], row["checkpoints"]["1500.0"]
        old, loss = score(m20), components(m20)["lost_villagers"]
        income = _num(old + 0.97 * float(m20["delivered"]), f"rows[{idx}].income", non_negative=False)
        scores = {"old": old, "no_loss": _num(old - loss, f"rows[{idx}].no_loss", non_negative=False),
                  "income": income, "joint": _num(income - loss, f"rows[{idx}].joint", non_negative=False)}
        vals = {k: _num(m25.get(k), f"rows[{idx}].1500.0.{k}") for k in _OUT25}
        vals.update({dst: _num(m20.get(src), f"rows[{idx}].1200.0.{src}") for src, dst in _OUT20})
        vals["future"] = _num(vals["delivered"] - vals["delivered20"], f"rows[{idx}].future", non_negative=False)
        grouped.setdefault((row["seed"], row["slot"]), []).append((row["sample"], scores, vals))

    out: list[dict[str, object]] = []
    for seed, slot in sorted(grouped):
        group = sorted(grouped[(seed, slot)], key=lambda entry: entry[0])
        old_winners: frozenset[int] | None = None
        for scheme in SCHEMES:
            top = max(entry[1][scheme] for entry in group)
            winners = [e for e in group if math.isclose(e[1][scheme], top, rel_tol=_TOL, abs_tol=_TOL)]
            winner_ids = frozenset(e[0] for e in winners)
            old_winners = winner_ids if old_winners is None else old_winners
            metrics: dict[str, object] = {k: _mean([e[2][k] for e in winners], k) for k in _KEYS}
            metrics["ties"], metrics["changed"] = len(winners), int(winner_ids != old_winners)
            out.append({"seed": seed, "slot": slot, "arm": scheme, "metrics": metrics})
    return out
