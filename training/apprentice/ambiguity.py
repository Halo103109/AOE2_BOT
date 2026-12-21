"""Read-only learnability audit for label ambiguity on identical observable states.

Checks whether a single dataset of synthetic teaching demonstrations assigns
contradictory teacher labels to the exact same observable decision state
``(x, ordered legal)`` within each ``topic``, without reading disk or training
any model.  (Dataset splitting and cross-split leakage checks belong to
:mod:`training.apprentice.split_check`; this module audits one panel of rows.)

Input contract
--------------
``audit(rows, *, max_examples=5)`` accepts a non-empty plain ``list`` of rows.
Every row must be a plain ``dict`` with **strictly five keys**:

- ``topic``: non-empty trimmed ``str`` without ASCII control characters.
  Each topic is audited completely independently.
- ``group``: non-empty trimmed ``str`` without ASCII control characters.
  Identifies an indivisible match/scenario group.  ``group`` is **never** part
  of the observable state or model input; it is used solely for the
  group-equal-weighted accuracy ceiling.
- ``x``: non-empty plain ``dict`` mapping non-empty trimmed feature names to
  plain ``int`` values (``type(v) is int``; ``bool``, ``float``, and ``int``
  subclasses are rejected).  Every row in the same ``topic`` must share the
  exact same feature key set, though dictionary insertion order is ignored.
- ``legal``: non-empty plain ``list`` of unique, ordered, non-empty trimmed
  action strings.  Order is preserved as part of the observable state.
- ``label``: action string present in ``legal``.

Any violation raises ``ValueError``.  Input objects are never mutated.

Observable state & canonical digest
-----------------------------------
Within each ``topic``, rows are grouped by observable state
``(x, tuple(legal))`` where ``x`` is normalized by sorted feature key and
``legal`` preserves action order.  ``group`` is excluded.

``state_sha256(x, legal)`` computes the lowercase 64-character SHA-256 hex
digest of the UTF-8 canonical JSON payload::

    {"legal": list(legal), "x": {k: x[k] for k in sorted(x)}}

encoded with ``sort_keys=True``, ``ensure_ascii=False``, ``allow_nan=False``,
and ``separators=(",", ":")``.  Row order and ``x`` key order never change the
digest; changing any feature name/value or the order/contents of ``legal``
does.

Output schema
-------------
``audit(rows, *, max_examples=5)`` returns a deterministic, JSON-serializable
``dict`` with top-level keys:

- ``schema``: ``"apprentice.ambiguity.v1"``.
- ``max_examples``: maximum number of conflict examples kept per topic.
- ``topics``: ``dict`` sorted by topic name.  Each topic entry contains:
  - ``features`` (``list[str]``): sorted feature names of the topic.
  - ``decisions`` (``int``): total number of decision rows in the topic.
  - ``groups`` (``int``): number of distinct ``group`` values in the topic.
  - ``states`` (``int``): number of distinct observable states
    ``(x, ordered legal)``.
  - ``repeated_states`` (``int``): observable states seen at least twice
    (including natural duplicates whose labels agree).
  - ``conflicting_states`` (``int``): observable states assigned at least two
    distinct labels.
  - ``conflicting_decisions`` (``int``): total decision rows belonging to any
    conflicting state.
  - ``max_decision_accuracy`` (``float``): exact upper bound on accuracy for
    any deterministic classifier ``f(x, ordered legal) -> action`` on this
    sample when every decision row has equal weight ``1 / decisions``:
    ``sum_s max_a count(s, a) / decisions``.
  - ``max_group_accuracy`` (``float``): exact upper bound on accuracy for any
    deterministic classifier ``f(x, ordered legal) -> action`` on this sample
    when every group in the topic has equal total weight ``1 / groups`` (each
    decision in group ``g`` weighs ``1 / (groups * decisions_in_group[g])``):
    ``(1 / groups) * sum_s max_a sum_{g} count(s, g, a) / decisions_in_group[g]``.
    Because the classifier may optimize separately for each weighting scheme,
    the achieving action on a conflicting state can differ between the two
    ceilings.  Both ceilings are computed in exact rational arithmetic before
    a single final conversion to ``float``.
  - ``conflict_examples`` (``list[dict]``): up to ``max_examples`` most severe
    conflicting states, ranked deterministically by unavoidable decision misses
    descending, then conflicting decision coverage descending, then distinct
    label count descending, then ``state_sha256`` ascending.  Each entry has
    **only** two keys:
    - ``state_sha256`` (``str``): canonical SHA-256 hex digest of the state.
    - ``label_counts`` (``dict[str, int]``): observed label counts in that
      state, sorted by label name.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from typing import Any

__all__ = (
    "SCHEMA",
    "ROW_KEYS",
    "DEFAULT_MAX_EXAMPLES",
    "state_sha256",
    "audit",
)

SCHEMA = "apprentice.ambiguity.v1"
ROW_KEYS = frozenset(("topic", "group", "x", "legal", "label"))
DEFAULT_MAX_EXAMPLES = 5


def _valid_text(value: Any) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _validate_x(x: Any, *, context: str) -> tuple[tuple[str, ...], tuple[tuple[str, int], ...]]:
    if type(x) is not dict or not x:
        raise ValueError(f"{context}: x must be a non-empty dict of feature names to plain ints")
    for feat, val in x.items():
        if not _valid_text(feat):
            raise ValueError(
                f"{context}: feature name must be a non-empty trimmed string without control characters"
            )
        if type(val) is not int:
            raise ValueError(
                f"{context}: feature {feat!r} must be a plain int, got {type(val).__name__}"
            )
    keys = tuple(sorted(x))
    return keys, tuple((k, x[k]) for k in keys)


def _validate_legal(legal: Any, *, context: str) -> tuple[str, ...]:
    if type(legal) is not list or not legal:
        raise ValueError(f"{context}: legal must be a non-empty list of action strings")
    seen: set[str] = set()
    for action in legal:
        if not _valid_text(action):
            raise ValueError(
                f"{context}: every legal action must be a non-empty trimmed string without control characters"
            )
        if action in seen:
            raise ValueError(f"{context}: legal actions must not contain duplicates ({action!r})")
        seen.add(action)
    return tuple(legal)


def _digest_state(
    x_items: tuple[tuple[str, int], ...],
    legal: tuple[str, ...],
) -> str:
    payload = {
        "legal": list(legal),
        "x": dict(x_items),
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def _sum_fractions(values: list[Fraction]) -> Fraction:
    """Exact pairwise sum of Fractions to keep intermediate denominators small."""
    if not values:
        return Fraction(0)
    cur = values
    while len(cur) > 1:
        nxt = [cur[i] + cur[i + 1] for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def state_sha256(x: dict[str, int], legal: list[str]) -> str:
    """Return the canonical SHA-256 hex digest for an observable state ``(x, ordered legal)``."""
    _, x_items = _validate_x(x, context="state_sha256")
    legal_tuple = _validate_legal(legal, context="state_sha256")
    return _digest_state(x_items, legal_tuple)


def audit(rows: list[dict[str, Any]], *, max_examples: int = DEFAULT_MAX_EXAMPLES) -> dict[str, Any]:
    """Audit teaching rows per topic for label conflicts on identical observable states."""
    if type(max_examples) is not int or max_examples < 0:
        raise ValueError("max_examples must be a non-negative plain int")
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list")

    topic_features: dict[str, tuple[str, ...]] = {}
    topic_group_sizes: dict[str, Counter[str]] = defaultdict(Counter)
    # topic -> state_key -> label -> Counter(group -> count)
    topic_states: dict[
        str,
        dict[tuple[tuple[tuple[str, int], ...], tuple[str, ...]], dict[str, Counter[str]]],
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))

    for idx, row in enumerate(rows):
        ctx = f"row {idx}"
        if type(row) is not dict:
            raise ValueError(f"{ctx}: row must be a dict, got {type(row).__name__}")
        if set(row) != ROW_KEYS:
            missing = sorted(ROW_KEYS - set(row))
            extra = sorted(str(k) for k in set(row) - ROW_KEYS)
            raise ValueError(
                f"{ctx}: row must have exact keys {sorted(ROW_KEYS)} "
                f"(missing={missing}, extra={extra})"
            )

        topic = row["topic"]
        if not _valid_text(topic):
            raise ValueError(
                f"{ctx}: topic must be a non-empty trimmed string without control characters"
            )
        group = row["group"]
        if not _valid_text(group):
            raise ValueError(
                f"{ctx}: group must be a non-empty trimmed string without control characters"
            )

        feat_keys, x_items = _validate_x(row["x"], context=ctx)
        expected_keys = topic_features.get(topic)
        if expected_keys is None:
            topic_features[topic] = feat_keys
        elif feat_keys != expected_keys:
            raise ValueError(
                f"{ctx}: inconsistent feature keys in topic {topic!r} "
                f"(expected {list(expected_keys)}, got {list(feat_keys)})"
            )

        legal_tuple = _validate_legal(row["legal"], context=ctx)
        label = row["label"]
        if not _valid_text(label):
            raise ValueError(
                f"{ctx}: label must be a non-empty trimmed string without control characters"
            )
        if label not in legal_tuple:
            raise ValueError(f"{ctx}: label {label!r} must be one of legal")

        topic_group_sizes[topic][group] += 1
        topic_states[topic][(x_items, legal_tuple)][label][group] += 1

    topics_report: dict[str, dict[str, Any]] = {}
    for topic in sorted(topic_features):
        group_sizes = topic_group_sizes[topic]
        states_map = topic_states[topic]
        decisions = sum(group_sizes.values())
        groups = len(group_sizes)
        states = len(states_map)
        repeated_states = 0
        conflicting_states = 0
        conflicting_decisions = 0
        decision_misses = 0
        group_miss_terms: list[Fraction] = []
        ranked_conflicts: list[tuple[int, int, int, str, dict[str, int]]] = []

        for (x_items, legal_tuple), label_group_counts in states_map.items():
            label_counts = {
                lbl: sum(gcounts.values())
                for lbl, gcounts in sorted(label_group_counts.items())
            }
            state_decisions = sum(label_counts.values())
            if state_decisions >= 2:
                repeated_states += 1
            if len(label_counts) < 2:
                continue

            conflicting_states += 1
            conflicting_decisions += state_decisions
            best_decisions = max(label_counts.values())
            misses_here = state_decisions - best_decisions
            decision_misses += misses_here

            label_weights: list[Fraction] = []
            for lbl in label_counts:
                by_denom: dict[int, int] = defaultdict(int)
                for grp, cnt in label_group_counts[lbl].items():
                    by_denom[group_sizes[grp]] += cnt
                label_weights.append(
                    _sum_fractions(
                        [Fraction(num, denom) for denom, num in sorted(by_denom.items())]
                    )
                )
            total_w = _sum_fractions(label_weights)
            best_w = max(label_weights)
            group_miss_terms.append(total_w - best_w)

            digest = _digest_state(x_items, legal_tuple)
            ranked_conflicts.append(
                (misses_here, state_decisions, len(label_counts), digest, label_counts)
            )

        ranked_conflicts.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        examples = [
            {"state_sha256": digest, "label_counts": counts}
            for _, _, _, digest, counts in ranked_conflicts[:max_examples]
        ]

        group_misses = _sum_fractions(group_miss_terms)
        max_decision_accuracy = float(Fraction(decisions - decision_misses, decisions))
        max_group_accuracy = float((Fraction(groups) - group_misses) / groups)

        topics_report[topic] = {
            "features": list(topic_features[topic]),
            "decisions": decisions,
            "groups": groups,
            "states": states,
            "repeated_states": repeated_states,
            "conflicting_states": conflicting_states,
            "conflicting_decisions": conflicting_decisions,
            "max_decision_accuracy": max_decision_accuracy,
            "max_group_accuracy": max_group_accuracy,
            "conflict_examples": examples,
        }

    return {
        "schema": SCHEMA,
        "max_examples": max_examples,
        "topics": topics_report,
    }
