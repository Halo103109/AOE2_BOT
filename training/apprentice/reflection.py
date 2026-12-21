"""Locate the first forward-vs-mirror divergence in a paired ``battle.play`` run.

Pure standard-library comparison: no I/O, no teacher labels, no referee logs,
no win/loss inference, and no comparison of opaque/random identifiers.
"""
from __future__ import annotations

from math import isfinite

TRACE_KEYS = frozenset(("topic", "group", "x", "legal"))
REPORT_KEYS = frozenset(("outcome", "decisions", "tick"))
KINDS = ("tick", "observation", "legal", "decision", "issued", "length", "duration", "outcome")


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _text(value: object, name: str) -> str:
    _need(type(value) is str and bool(value) and value == value.strip() and value.isprintable(),
          f"{name} must be a non-empty printable trimmed string")
    return value  # type: ignore[return-value]


def _check_side(trace: object, report: object, side: str) -> tuple[str, frozenset[str], frozenset[str]]:
    _need(type(trace) is list and bool(trace), f"{side}_trace must be a non-empty list")
    _need(type(report) is dict and REPORT_KEYS <= report.keys(), f"{side}_report missing required keys")
    end_tick, decisions, outcome = report["tick"], report["decisions"], report["outcome"]
    _need(type(end_tick) is int and end_tick >= 0, f"{side}_report['tick'] must be a non-negative plain int")
    _need(type(decisions) is list and len(decisions) == len(trace), f"{side} decisions/trace length mismatch")
    _need(type(outcome) is dict and bool(outcome), f"{side}_report['outcome'] must be a non-empty dict")
    for k, v in outcome.items():
        _text(k, f"{side} outcome key")
        _need(type(v) in (int, float) and isfinite(v), f"{side} outcome[{k!r}] must be finite int/float")

    topic = group = feats = None
    prev_tick, issued_count = -1, 0
    for i, (row, step) in enumerate(zip(trace, decisions)):
        w = f"{side}[{i}]"
        _need(type(row) is dict and set(row) == TRACE_KEYS, f"{w} trace row keys must be {sorted(TRACE_KEYS)}")
        t, g = _text(row["topic"], f"{w} topic"), _text(row["group"], f"{w} group")
        x, legal = row["x"], row["legal"]
        _need(type(x) is dict and bool(x) and all(type(v) is int for v in x.values()),
              f"{w} x must be a non-empty dict of plain ints")
        for k in x:
            _text(k, f"{w} feature name")
        _need(type(legal) is list and bool(legal), f"{w} legal must be a non-empty list")
        _need(len({_text(a, f"{w} legal action") for a in legal}) == len(legal), f"{w} duplicate legal action")
        keys = frozenset(x)
        if topic is None:
            topic, group, feats = t, g, keys
        else:
            _need((t, g, keys) == (topic, group, feats), f"{w} topic/group/feature schema changed")
        _need(type(step) in (tuple, list) and len(step) == 3, f"{w} decision must be (tick, action, issued)")
        tick, action, issued_now = step
        _need(type(tick) is int and prev_tick < tick <= end_tick, f"{w} decision tick out of order")
        _need(type(action) is str and action in legal and type(issued_now) is bool, f"{w} invalid decision")
        prev_tick, issued_count = tick, issued_count + issued_now

    if "issued" in report:
        _need(type(report["issued"]) is int and report["issued"] == issued_count, f"{side} issued mismatch")
    assert topic is not None and feats is not None
    return topic, feats, frozenset(outcome)


def compare(left_trace: list[dict], right_trace: list[dict],
            left_report: dict, right_report: dict) -> dict:
    """Compare forward and mirrored ``battle.play`` traces and reports."""
    l_meta, r_meta = _check_side(left_trace, left_report, "left"), _check_side(right_trace, right_report, "right")
    _need(l_meta == r_meta, "left and right inputs differ in topic, feature schema, or outcome schema")
    _, feats, out_keys = l_meta
    l_dec, r_dec = left_report["decisions"], right_report["decisions"]
    outcomes = sorted(k for k in out_keys if left_report["outcome"][k] != right_report["outcome"][k])
    first_tick, kind, features = None, None, []
    shared = min(len(left_trace), len(right_trace))
    for i in range(shared):
        (lt, la, li), (rt, ra, ri) = l_dec[i], r_dec[i]
        if lt != rt:
            first_tick, kind = min(lt, rt), "tick"
        elif (diff_x := sorted(k for k in feats if left_trace[i]["x"][k] != right_trace[i]["x"][k])):
            first_tick, kind, features = lt, "observation", diff_x
        elif left_trace[i]["legal"] != right_trace[i]["legal"]:
            first_tick, kind = lt, "legal"
        elif la != ra:
            first_tick, kind = lt, "decision"
        elif li != ri:
            first_tick, kind = lt, "issued"
        if kind is not None:
            break
    else:
        if len(left_trace) != len(right_trace):
            first_tick, kind = (l_dec if len(l_dec) > len(r_dec) else r_dec)[shared][0], "length"
        elif left_report["tick"] != right_report["tick"]:
            first_tick, kind = min(left_report["tick"], right_report["tick"]), "duration"
        elif outcomes:
            first_tick, kind = left_report["tick"], "outcome"
    return dict(equal=kind is None, first_tick=first_tick, kind=kind, features=features,
                outcomes=outcomes, steps=[len(left_trace), len(right_trace)],
                ticks=[left_report["tick"], right_report["tick"]])
