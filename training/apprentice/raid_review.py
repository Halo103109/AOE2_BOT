"""Offline cavalry raid diagnosis from visible menus, decisions, and outcomes.

Distinguishes no worker option from filtered-only options, skipped
filter-passing windows, pursued without worker damage, and worker damage dealt.
`safe_steps` only reflects `doctrine.advise`'s two target path/spear filters
(not a safety guarantee), and outcomes are never inverted to infer intent.
"""
from __future__ import annotations

from math import isfinite

__all__ = ("BUCKETS", "PATH_MARGIN_MIN", "SPEAR_GAP_MIN", "WORKER_ACTIONS", "diagnose")

PATH_MARGIN_MIN, SPEAR_GAP_MIN = 75, 230
_WORKER_SPECS = (
    ("attack_economy", "worker_path_margin", "worker_spear_gap"),
    ("attack_second_worker", "second_path_margin", "second_spear_gap"),
)
WORKER_ACTIONS = frozenset(name for name, _, _ in _WORKER_SPECS)
BUCKETS = ("hit", "ordered_no_hit", "missed_filtered_window", "filtered_only", "no_worker_option")


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _parse_step(i: int, step: object, item: object, prev_tick: int) -> tuple[int, str, bool, bool]:
    _need(type(step) is dict, f"step {i}: expected dict")
    _need(type(step.get("topic")) is str and step["topic"] == "cavalry", f"step {i}: topic must be 'cavalry'")
    _need("group" not in step or type(step["group"]) is str, f"step {i}: group must be str")
    legal, x = step.get("legal"), step.get("x")
    _need(type(legal) in (list, tuple) and len(legal) > 0, f"step {i}: legal must be non-empty list/tuple")
    _need(all(type(a) is str and bool(a) for a in legal), f"step {i}: legal items must be non-empty str")
    legal_set = set(legal)
    _need(len(legal_set) == len(legal), f"step {i}: duplicate legal action")
    _need(type(x) is dict, f"step {i}: x must be dict")
    _need(type(item) in (tuple, list) and len(item) == 3, f"step {i}: decision must be 3-item tuple/list")
    tick, choice, issued = item
    _need(type(tick) is int and tick >= 0 and tick > prev_tick, f"step {i}: tick must strictly increase >= 0")
    _need(type(choice) is str and choice in legal_set, f"step {i}: illegal decision {choice!r}")
    _need(type(issued) is bool and not (choice == "keep" and issued), f"step {i}: invalid issued flag")
    exposed = safe = False
    for action, m_key, g_key in _WORKER_SPECS:
        in_menu = action in legal_set
        for key in (m_key, g_key):
            if in_menu or key in x:
                _need(key in x and type(x[key]) is int, f"step {i}: {key} must be int")
        if in_menu:
            exposed = True
            safe = safe or (x[m_key] > PATH_MARGIN_MIN and x[g_key] > SPEAR_GAP_MIN)
    return tick, choice, exposed, safe


def diagnose(trace, report) -> dict[str, int | str]:
    """Diagnose one cavalry episode from `battle.play` trace and report offline."""
    _need(type(trace) in (list, tuple) and len(trace) > 0, "trace must be a non-empty list or tuple")
    _need(type(report) is dict, "report must be a dict")
    decisions, outcome = report.get("decisions"), report.get("outcome")
    _need(type(decisions) in (list, tuple) and len(decisions) == len(trace), "decisions length must match trace")
    _need(type(outcome) is dict and "worker" in outcome, "report.outcome must contain worker")
    worker = outcome["worker"]
    _need(type(worker) in (int, float) and isfinite(worker) and worker >= 0, "worker damage must be finite >= 0")
    prev_tick = -1
    exposed = pursue = safe = skipped = withdraw = guard = 0
    for i, (step, item) in enumerate(zip(trace, decisions)):
        prev_tick, choice, is_exp, is_safe = _parse_step(i, step, item, prev_tick)
        pursued = choice in WORKER_ACTIONS
        exposed, pursue, safe = exposed + is_exp, pursue + pursued, safe + is_safe
        skipped, withdraw, guard = skipped + (is_safe and not pursued), withdraw + (choice == "withdraw"), guard + (choice == "guard")
    bucket = ("hit" if worker > 0 else "ordered_no_hit" if pursue else
              "missed_filtered_window" if safe else "filtered_only" if exposed else "no_worker_option")
    return dict(steps=len(trace), exposed_steps=exposed, pursue_steps=pursue, safe_steps=safe,
                skipped_safe_steps=skipped, withdraw_steps=withdraw, guard_steps=guard, bucket=bucket)
