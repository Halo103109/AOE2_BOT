"""Detect feature or action drift between tactical-lesson rows and their mirrors.

A teaching row is a dict with exactly five keys:
  topic  non-empty str without surrounding blanks; topics are modelled separately.
  group  non-empty str, the whole-game unit. Callers split data by whole groups.
  x      non-empty dict feature name -> plain int (no bool or int subclass); one
         fixed feature set per topic, with no group, map, seed, seat, object id
         or action-label fields.
  legal  non-empty ordered list of distinct non-empty action strings.
  label  one of ``legal``.

``compare(pairs)`` takes an iterable of ``(original, mirror)`` rows. A mirror of a
mirror-invariant lesson should repeat the original exactly, so any difference is
drift. Malformed input raises ``ValueError`` naming the pair index: a pair whose
topic, group or feature set disagree, a topic whose feature set changes, the same
row object used as both sides, an empty input. Nothing is skipped silently.

An exact repeat of an earlier pair (same rows, same group) is counted in
``duplicate_pairs`` and left out of every drift count, so copies never pose as
independent evidence; groups, not pairs, are the independent unit. The summary
holds counts and first input indexes only, never the rows themselves.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

KEYS = frozenset(("topic", "group", "x", "legal", "label"))
KINDS = ("feature_mismatch", "legal_set_mismatch", "legal_order_only",
         "label_mismatch", "same_observation_label_mismatch")
FORBIDDEN = frozenset(("group", "groupid", "map", "mapid", "seed", "rng", "seat", "seatid",
                       "slot", "id", "ids", "uid", "oid", "objid", "objectid", "label",
                       "labels", "action", "actions", "legal", "topic"))
_TOKEN = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def _text(value, name: str) -> None:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty string without surrounding blanks")


def _row(row, where: str) -> None:
    if type(row) is not dict or set(row) != KEYS:
        raise ValueError(f"{where} must be a dict with exactly the keys {sorted(KEYS)}")
    _text(row["topic"], f"{where} topic")
    _text(row["group"], f"{where} group")
    x, legal, label = row["x"], row["legal"], row["label"]
    if type(x) is not dict or not x:
        raise ValueError(f"{where} x must be a non-empty dict")
    for name, value in x.items():
        _text(name, f"{where} feature name")
        words = {w.lower() for w in _TOKEN.findall(name)} | {re.sub(r"[^a-z0-9]", "", name.lower())}
        if words & FORBIDDEN:
            raise ValueError(f"{where} feature {name!r} looks like an id, seed, map, seat or label")
        if type(value) is not int:
            raise ValueError(f"{where} feature {name!r} must be a plain int")
    if type(legal) is not list or not legal:
        raise ValueError(f"{where} legal must be a non-empty list")
    for action in legal:
        _text(action, f"{where} legal action")
    if len(set(legal)) != len(legal):
        raise ValueError(f"{where} legal has repeated actions")
    if type(label) is not str or label not in legal:
        raise ValueError(f"{where} label must be one of legal")


def _topic(features) -> dict[str, Any]:
    stats = dict(features=sorted(features), pairs=0, distinct_pairs=0, duplicate_pairs=0,
                 features_equal=0, feature_diff={}, groups=set(), anomalous_groups=set())
    stats.update(dict.fromkeys(KINDS, 0))
    return stats


def compare(pairs: Iterable) -> dict[str, Any]:
    """Summarise drift over ``(original, mirror)`` pairs; see the module docstring."""
    if isinstance(pairs, (str, bytes, dict)) or not hasattr(pairs, "__iter__"):
        raise ValueError("pairs must be an iterable of (original, mirror) rows")
    topics: dict[str, dict[str, Any]] = {}
    first: dict[str, int] = {}
    seen: set[str] = set()
    groups: set[str] = set()
    bad_groups: set[str] = set()
    for i, pair in enumerate(pairs):
        where = f"pair {i}"
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError(f"{where} must be a 2-item (original, mirror) tuple or list")
        a, b = pair
        if a is b:
            raise ValueError(f"{where} uses the same row object as original and mirror")
        _row(a, f"{where} original")
        _row(b, f"{where} mirror")
        for key in ("topic", "group"):
            if a[key] != b[key]:
                raise ValueError(f"{where} {key} differs between original and mirror")
        topic, group, keys = a["topic"], a["group"], set(a["x"])
        if keys != set(b["x"]):
            raise ValueError(f"{where} feature sets differ between original and mirror")
        t = topics.setdefault(topic, _topic(keys))
        if set(t["features"]) != keys:
            raise ValueError(f"{where} feature set differs from earlier rows of topic {topic!r}")
        t["pairs"] += 1
        signature = json.dumps([a, b], sort_keys=True)
        if signature in seen:
            t["duplicate_pairs"] += 1
            first.setdefault("duplicate_pairs", i)
            continue
        seen.add(signature)
        t["distinct_pairs"] += 1
        groups.add(group)
        t["groups"].add(group)
        found = []
        diffs = {n: abs(a["x"][n] - b["x"][n]) for n in keys if a["x"][n] != b["x"][n]}
        for name, gap in diffs.items():
            entry = t["feature_diff"].setdefault(name, dict(pairs=0, max_abs=0))
            entry["pairs"] += 1
            entry["max_abs"] = max(entry["max_abs"], gap)
        if diffs:
            found.append("feature_mismatch")
        else:
            t["features_equal"] += 1
        same_set = set(a["legal"]) == set(b["legal"])
        if not same_set:
            found.append("legal_set_mismatch")
        elif a["legal"] != b["legal"]:
            found.append("legal_order_only")
        if a["label"] != b["label"]:
            found.append("label_mismatch")
            if not diffs and same_set:
                found.append("same_observation_label_mismatch")
        for kind in found:
            t[kind] += 1
            first.setdefault(kind, i)
        if found:
            bad_groups.add(group)
            t["anomalous_groups"].add(group)
    if not topics:
        raise ValueError("pairs is empty; there is nothing to compare")
    for t in topics.values():
        t["feature_diff"] = {n: t["feature_diff"][n] for n in sorted(t["feature_diff"])}
        t["groups"], t["anomalous_groups"] = len(t["groups"]), len(t["anomalous_groups"])
    counts = {k: sum(t[k] for t in topics.values()) for k in KINDS}
    total = {k: sum(t[k] for t in topics.values())
             for k in ("pairs", "distinct_pairs", "duplicate_pairs", "features_equal")}
    return dict(ok=not any(counts.values()), **total, counts=counts,
                groups=len(groups), anomalous_groups=len(bad_groups),
                first_index={k: first[k] for k in (*KINDS, "duplicate_pairs") if k in first},
                topics={name: topics[name] for name in sorted(topics)})
