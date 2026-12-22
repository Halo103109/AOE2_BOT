"""Split a candidate's gain over the fixed rule into veto and wider-scope parts.

Read-only, in-memory evaluation. Each row has ``group``, ``gain`` (switch minus
keep), ``rule`` (the fixed rule switches, i.e. the old permission) and ``take``
(the candidate switches). Per order, with untouched orders counted as zero:

* restricted = ((take and rule) - rule) * gain: only cancels old-rule switches;
* expansion  = (take and not rule) * gain: only adds switches the rule refused;
* total      = (take - rule) * gain = restricted + expansion.

Means add up exactly (to float rounding); confidence bounds do not.
"""

from __future__ import annotations

from tools.net_branch_gain import summarize as _branch_gain


def _part(rows: list[dict], signs: list[int], seed: int, draws: int) -> dict[str, object]:
    # vs_never averages gain over *all* orders of a group, zero where take is False.
    out = _branch_gain(
        [{"group": r["group"], "gain": -float(r["gain"]) if s < 0 else r["gain"], "take": s != 0}
         for r, s in zip(rows, signs)],
        seed=seed, draws=draws,
    )
    return {
        "orders_changed": out["changes"],
        "groups_changed": len({r["group"] for r, s in zip(rows, signs) if s}),
        **out["vs_never"],
    }


def summarize(rows: list[dict], *, seed: int = 75, draws: int = 2000) -> dict[str, dict[str, object]]:
    """Return restricted, expansion and total gain over the fixed rule."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of dicts")
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"rows[{idx}] must be a dict")
        for key in ("rule", "take"):
            if type(row.get(key)) is not bool:
                raise ValueError(f"rows[{idx}].{key} must be a bool")
    _branch_gain(rows, seed=seed, draws=1)  # validates group and gain before any sign flip

    added = [int(r["take"] and not r["rule"]) for r in rows]
    vetoed = [-int(r["rule"] and not r["take"]) for r in rows]
    return {
        "restricted": _part(rows, vetoed, seed, draws),
        "expansion": _part(rows, added, seed, draws),
        "total": _part(rows, [a + v for a, v in zip(added, vetoed)], seed, draws),
    }
