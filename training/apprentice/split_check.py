"""Audit multi-source imitation panels for identity leakage and duplicate trajectories.

Input contract
--------------
``panels`` is a dict with exact keys ``"train"``, ``"validation"``, and ``"final"``.
Each value is a list of teaching rows, where every row is a 5-key dict:

- ``topic``: non-empty trimmed string (topics are modeled separately).
- ``group``: non-empty trimmed string identifying a match/game group (multiple
  topics may share the same group within a split).
- ``x``: non-empty dict mapping clean feature names to plain ``int`` values
  (no ``bool``/``float``/subclasses, and no group/map/seed/position/seat/object
  IDs or label proxies). Feature keys must stay fixed within each topic.
- ``legal``: non-empty ordered list of unique non-empty trimmed action strings.
- ``label``: action string present in ``legal``.

Blocking policy
---------------
``audit(panels)`` returns a deterministic, JSON-serializable summary dict.
Severe issues append to ``errors`` and set ``ok`` to ``False``:

- ``panel_structure``: malformed ``panels`` dict, missing/extra splits, or non-list split.
- ``row_schema``: wrong row keys, invalid strings, empty/duplicate ``legal``,
  ``label`` outside ``legal``, or empty/non-dict ``x``.
- ``feature_value``: any feature value whose exact type is not ``int``.
- ``forbidden_feature``: feature name encoding identity, map, seed, seat,
  position/coordinate, object ID, or label/action proxy.
- ``feature_schema``: inconsistent feature column set within a topic.
- ``group_leak``: the same ``group`` appearing in more than one split (same or
  different topics).

Callers must block training/evaluation whenever ``not report["ok"]`` (or pass
``strict=True`` to raise ``ValueError`` listing the blocking error codes).

Non-blocking diagnostics (``ok`` remains ``True``)
--------------------------------------------------
Identical short observations are common across independent matches and are not
blanket-marked invalid:

- Cross-split identical observations and conflicting labels are counted in
  ``observation_overlap``.
- Complete per-topic group trajectory copies (order-independent multiset match)
  and within-group resampled matches (same distinct row set of >= 2 distinct
  observations with different multiplicities) are reported in
  ``duplicate_trajectories``, ``resampled_trajectories``, ``duplicate_groups``
  (reverse lookup by group), and ``warnings``.
- Empty splits are listed in ``empty_splits`` and ``warnings``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
from typing import Any

SPLITS = ("train", "validation", "final")
SPLIT_PAIRS = (("train", "validation"), ("train", "final"), ("validation", "final"))
ROW_KEYS = frozenset(("topic", "group", "x", "legal", "label"))

_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|[0-9]+")

_SEED_TOKENS = frozenset(("seed", "seeds", "rng", "prng", "rand", "random", "nonce", "salt"))
_MAP_TOKENS = frozenset(("map", "maps", "layout", "layouts", "scenario", "scenarios"))
_SEAT_TOKENS = frozenset((
    "seat", "seats", "seatid", "slot", "slots", "slotid",
    "spawn", "spawns", "corner", "color", "colour",
))
_POSITION_TOKENS = frozenset((
    "pos", "position", "positions", "coord", "coords",
    "coordinate", "coordinates", "loc", "location", "locations",
))
_OBJECT_ID_TOKENS = frozenset((
    "id", "ids", "uid", "uids", "oid", "oids", "eid", "eids", "pid", "pids",
    "gid", "gids", "objid", "objectid", "unitid", "entityid", "actorid",
    "workerid", "buildingid", "targetid", "handle", "handles", "ptr",
    "pointer", "addr", "address", "serial",
))
_IDENTITY_TOKENS = frozenset((
    "group", "groups", "groupid", "match", "matches", "matchid", "gameid",
    "episode", "episodes", "episodeid", "replay", "replays", "replayid",
    "record", "records", "recordid", "runid", "split", "splits", "panel",
    "panels", "fold", "folds", "holdout", "topic", "topics", "topicid",
    "trace", "traces", "traceid", "source", "sources", "sourceid", "session",
    "sessionid", "uuid", "guid", "hash", "digest", "fingerprint", "checksum",
    "sha", "md5",
))
_IDENTITY_NOUNS = frozenset(("game", "row", "sample", "example", "case"))
_SPLIT_FLAGS = frozenset((
    ("is", "train"), ("in", "train"), ("is", "val"), ("in", "val"),
    ("is", "validation"), ("in", "validation"), ("is", "final"), ("in", "final"),
))
_LABEL_TOKENS = frozenset((
    "label", "labels", "action", "actions", "legal", "decision", "decisions",
    "demonstration", "demonstrations", "demo", "demos", "teacher", "oracle",
    "expert", "groundtruth", "answer", "answers", "choice", "choices", "chosen",
    "picked", "pred", "preds", "prediction", "predictions", "verdict", "policy",
    "policies", "intent", "intents", "command", "commands", "cmd", "cmds",
    "order", "orders",
))
_LABEL_EXACT = frozenset((
    ("y",), ("y", "true"), ("y", "hat"), ("y", "pred"), ("gt",),
    ("ground", "truth"), ("target",), ("class",), ("cls",), ("output",), ("out",),
))
_LABEL_PREFIXES = frozenset(("true", "gold", "target", "next", "expected", "best", "opt", "optimal"))
_ENTITY_NOUNS = frozenset((
    "obj", "object", "objects", "entity", "entities", "unit", "units",
    "actor", "actors", "worker", "workers", "villager", "villagers",
    "knight", "knights", "building", "buildings", "target", "targets",
))
_ID_SUFFIXES = frozenset(("no", "num", "number", "idx", "index", "key", "code", "ref", "tag", "name"))
_REL_PREFIXES = frozenset(("delta", "rel", "diff", "d"))
_EXACT_FORBIDDEN = {
    "mapseed": "seed", "rngseed": "seed", "worldseed": "seed",
    "seatno": "seat", "slotno": "seat", "playerno": "seat", "playerid": "seat",
    "teamno": "seat", "teamid": "seat",
    "objno": "object_id", "objectno": "object_id", "unitno": "object_id",
    "entityno": "object_id", "workerno": "object_id",
    "posx": "position", "posy": "position", "coordx": "position", "coordy": "position",
    "tilex": "position", "tiley": "position", "rawx": "position", "rawy": "position",
    "absx": "position", "absy": "position", "worldx": "position", "worldy": "position",
    "groupno": "identity", "matchno": "identity", "gameno": "identity",
    "labelid": "label_proxy", "labelidx": "label_proxy",
    "actionid": "label_proxy", "actionidx": "label_proxy",
}
_CN_FORBIDDEN = (
    (("组号", "分组", "对局号", "局号", "集合", "划分"), "identity"),
    (("地图",), "map"),
    (("种子", "随机"), "seed"),
    (("席位", "玩家编号"), "seat"),
    (("位置", "坐标"), "position"),
    (("对象编号", "实体编号", "单位编号", "建筑编号"), "object_id"),
    (("标签", "动作", "决策", "合法动作", "指令"), "label_proxy"),
)


def _valid_text(value: Any) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _forbidden_reason(name: str) -> str | None:
    for needles, category in _CN_FORBIDDEN:
        if any(needle in name for needle in needles):
            return category
    lowered = name.lower()
    if lowered in _EXACT_FORBIDDEN:
        return _EXACT_FORBIDDEN[lowered]
    tokens = tuple(t.lower() for t in _TOKEN_RE.findall(name))
    words = tuple(t for t in tokens if t.isalpha())
    if not words:
        return None
    for token_set, category in (
        (_SEED_TOKENS, "seed"), (_MAP_TOKENS, "map"), (_SEAT_TOKENS, "seat"),
        (_POSITION_TOKENS, "position"), (_IDENTITY_TOKENS, "identity"),
    ):
        if any(w in token_set for w in words):
            return category
    if words in _SPLIT_FLAGS:
        return "identity"
    if any(w in _LABEL_TOKENS for w in words) or words in _LABEL_EXACT:
        return "label_proxy"
    if (len(words) == 2 and words[1] == "y" and words[0] in _LABEL_PREFIXES) or (
        ("class" in words or "cls" in words or "target" in words)
        and any(w in _ID_SUFFIXES for w in words)
    ):
        return "label_proxy"
    id_like = _ID_SUFFIXES | _OBJECT_ID_TOKENS
    if words == ("player",) or ("player" in words and any(w in id_like for w in words)):
        return "seat"
    if "team" in words and any(w in id_like for w in words):
        return "seat"
    if words == ("game",) or (any(w in _IDENTITY_NOUNS for w in words) and any(w in id_like for w in words)):
        return "identity"
    if any(w in _OBJECT_ID_TOKENS for w in words) or words in (("object",), ("obj",), ("entity",)):
        return "object_id"
    if any(w in _ENTITY_NOUNS for w in words) and any(w in _ID_SUFFIXES for w in words):
        return "object_id"
    if tokens in (("x",), ("z",)):
        return "position"
    if len(words) >= 2 and (
        (words[-1] in ("x", "y", "z") and words[0] not in _REL_PREFIXES)
        or (words[0] in ("x", "y", "z") and words[1] not in _REL_PREFIXES)
    ):
        return "position"
    return None


def _digest(payload: Any) -> str:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(raw.encode("ascii")).hexdigest()


def _empty_pair_stats() -> dict[str, int]:
    return dict(
        shared_observations=0, left_rows=0, right_rows=0,
        conflicting_observations=0, left_conflicting_rows=0, right_conflicting_rows=0,
    )


def _row_payload(x_sorted: tuple[tuple[str, int], ...], legal: tuple[str, ...], label: str) -> list[Any]:
    return [[list(pair) for pair in x_sorted], list(legal), label]


def _audit_overlap(all_topics: list[str], obs_labels: dict[str, Any]) -> tuple[dict[str, Any], Counter[str]]:
    overall_by_pair = {f"{a}_vs_{b}": _empty_pair_stats() for a, b in SPLIT_PAIRS}
    by_topic: dict[str, dict[str, Any]] = {}
    within_split_conflicts: Counter[str] = Counter()
    totals = [0, 0, 0, 0]  # cross_obs, cross_rows, conflict_obs, conflict_rows

    for topic in all_topics:
        t_pairs = {f"{a}_vs_{b}": _empty_pair_stats() for a, b in SPLIT_PAIRS}
        t_counts = [0, 0, 0, 0]
        for by_split in obs_labels.get(topic, {}).values():
            for counts in by_split.values():
                if len(counts) > 1:
                    within_split_conflicts[topic] += 1
            if len(by_split) < 2:
                continue
            rows_here = sum(sum(c.values()) for c in by_split.values())
            conflict_all = len({lbl for c in by_split.values() for lbl in c}) > 1
            t_counts[0] += 1
            t_counts[1] += rows_here
            if conflict_all:
                t_counts[2] += 1
                t_counts[3] += rows_here
            for left, right in SPLIT_PAIRS:
                if left in by_split and right in by_split:
                    pkey = f"{left}_vs_{right}"
                    l_rows, r_rows = sum(by_split[left].values()), sum(by_split[right].values())
                    conflict = len(set(by_split[left]) | set(by_split[right])) > 1
                    for target in (t_pairs[pkey], overall_by_pair[pkey]):
                        target["shared_observations"] += 1
                        target["left_rows"] += l_rows
                        target["right_rows"] += r_rows
                        if conflict:
                            target["conflicting_observations"] += 1
                            target["left_conflicting_rows"] += l_rows
                            target["right_conflicting_rows"] += r_rows
        by_topic[topic] = dict(
            cross_split_observations=t_counts[0], cross_split_rows=t_counts[1],
            conflicting_observations=t_counts[2], conflicting_rows=t_counts[3], by_pair=t_pairs,
        )
        for i in range(4):
            totals[i] += t_counts[i]

    return dict(
        cross_split_observations=totals[0], cross_split_rows=totals[1],
        conflicting_observations=totals[2], conflicting_rows=totals[3],
        by_pair=overall_by_pair, by_topic=by_topic,
    ), within_split_conflicts


def _audit_trajectories(
    trajectories: dict[tuple[str, str, str], list[Any]],
    warnings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]], Counter[str]]:
    multiset_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rowset_buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    within_group_dups: Counter[str] = Counter()

    for (topic, split, group), items in sorted(trajectories.items()):
        counts = Counter(items)
        if len(items) > len(counts):
            within_group_dups[topic] += len(items) - len(counts)
        distinct_obs = len({(x_s, tuple(sorted(leg))) for x_s, leg, _ in counts})
        ordered_digest = _digest([_row_payload(x_s, leg, lbl) for x_s, leg, lbl in items])
        m_digest = _digest([[_row_payload(x_s, leg, lbl), cnt] for (x_s, leg, lbl), cnt in sorted(counts.items())])
        meta = dict(
            split=split, group=group, row_count=len(items), distinct_rows=len(counts),
            distinct_observations=distinct_obs, ordered_digest=ordered_digest, multiset_digest=m_digest,
        )
        multiset_buckets[(topic, m_digest)].append(meta)
        if distinct_obs >= 2:
            s_digest = _digest([_row_payload(x_s, leg, lbl) for x_s, leg, lbl in sorted(counts)])
            rowset_buckets[(topic, s_digest)].append(meta)

    duplicate_trajectories: list[dict[str, Any]] = []
    resampled_trajectories: list[dict[str, Any]] = []
    duplicate_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for (topic, m_digest), entries in sorted(multiset_buckets.items()):
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda e: (SPLITS.index(e["split"]), e["group"]))
        present_splits = [s for s in SPLITS if any(e["split"] == s for e in ordered)]
        cross_split = len(present_splits) > 1
        singleton = ordered[0]["distinct_observations"] <= 1
        order_identical = len({e["ordered_digest"] for e in ordered}) == 1
        refs = [dict(split=e["split"], group=e["group"]) for e in ordered]
        duplicate_trajectories.append(dict(
            topic=topic, digest=m_digest, row_count=ordered[0]["row_count"],
            distinct_rows=ordered[0]["distinct_rows"],
            distinct_observations=ordered[0]["distinct_observations"],
            singleton=singleton, cross_split=cross_split, order_identical=order_identical,
            splits=present_splits, groups=refs,
        ))
        for i, ref in enumerate(refs):
            duplicate_groups[ref["group"]].append(dict(
                kind="exact", topic=topic, split=ref["split"], digest=m_digest,
                cross_split=cross_split, singleton=singleton, order_identical=order_identical,
                peers=[other for j, other in enumerate(refs) if j != i],
            ))
        code = (
            "singleton_duplicate_trajectory" if singleton
            else "cross_split_duplicate_trajectory" if cross_split
            else "within_split_duplicate_trajectory"
        )
        warnings.append(dict(
            code=code, topic=topic, digest=m_digest, cross_split=cross_split,
            singleton=singleton, order_identical=order_identical, groups=refs,
            message=f"identical full-group trajectory in topic {topic!r} across {len(refs)} groups",
        ))

    for (topic, s_digest), entries in sorted(rowset_buckets.items()):
        if len(entries) < 2 or len({e["multiset_digest"] for e in entries}) < 2:
            continue
        ordered = sorted(entries, key=lambda e: (SPLITS.index(e["split"]), e["group"]))
        present_splits = [s for s in SPLITS if any(e["split"] == s for e in ordered)]
        cross_split = len(present_splits) > 1
        refs = [dict(split=e["split"], group=e["group"], row_count=e["row_count"]) for e in ordered]
        resampled_trajectories.append(dict(
            topic=topic, set_digest=s_digest, distinct_rows=ordered[0]["distinct_rows"],
            distinct_observations=ordered[0]["distinct_observations"],
            cross_split=cross_split, splits=present_splits, groups=refs,
        ))
        for i, ref in enumerate(refs):
            duplicate_groups[ref["group"]].append(dict(
                kind="resampled", topic=topic, split=ref["split"], set_digest=s_digest,
                cross_split=cross_split,
                peers=[dict(split=o["split"], group=o["group"]) for j, o in enumerate(refs) if j != i],
            ))
        warnings.append(dict(
            code="resampled_duplicate_trajectory", topic=topic, set_digest=s_digest,
            cross_split=cross_split, groups=refs,
            message=f"resampled copy of distinct trajectory rows in topic {topic!r}",
        ))

    return duplicate_trajectories, resampled_trajectories, {g: duplicate_groups[g] for g in sorted(duplicate_groups)}, within_group_dups


def audit(panels: Any, *, strict: bool = False) -> dict[str, Any]:
    """Audit ``train``/``validation``/``final`` panels and return a JSON-serializable summary.

    Blocking errors populate ``errors`` and set ``ok`` to ``False``. Pass
    ``strict=True`` to raise ``ValueError`` when any blocking error is found.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    split_rows: dict[str, list[Any]] = {s: [] for s in SPLITS}
    split_stats = {s: dict(rows=0, valid_rows=0, groups=0, topics=0) for s in SPLITS}

    def err(code: str, message: str, **extra: Any) -> None:
        errors.append(dict(code=code, message=message, **extra))

    if type(panels) is not dict:
        err("panel_structure", f"panels must be a dict, got {type(panels).__name__}")
    else:
        missing = [s for s in SPLITS if s not in panels]
        extra = sorted(str(k) for k in panels if k not in SPLITS)
        if missing or extra:
            err("panel_structure", "panels must have exact keys train, validation, final",
                missing=missing, extra=extra)
        for split in SPLITS:
            if split not in panels:
                continue
            rows = panels[split]
            if type(rows) is not list:
                err("panel_structure", f"split {split!r} must be a list, got {type(rows).__name__}",
                    split=split)
            else:
                split_rows[split] = rows
                split_stats[split]["rows"] = len(rows)

    group_splits: dict[str, set[str]] = defaultdict(set)
    group_topics: dict[str, set[str]] = defaultdict(set)
    group_split_topics: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    group_split_rows: dict[str, Counter[str]] = defaultdict(Counter)
    forbidden_seen: dict[tuple[str, str, str], dict[str, Any]] = {}
    topic_expected_keys: dict[str, tuple[str, ...]] = {}
    schema_mismatch_seen: dict[tuple[str, str, tuple[str, ...], tuple[str, ...]], dict[str, Any]] = {}
    topic_split_rows: dict[str, Counter[str]] = defaultdict(Counter)
    topic_split_groups: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    split_groups_seen: dict[str, set[str]] = {s: set() for s in SPLITS}
    split_topics_seen: dict[str, set[str]] = {s: set() for s in SPLITS}
    obs_labels: dict[str, dict[tuple[Any, ...], dict[str, Counter[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(Counter))
    )
    trajectories: dict[tuple[str, str, str], list[Any]] = defaultdict(list)

    for split in SPLITS:
        for index, row in enumerate(split_rows[split]):
            if type(row) is not dict:
                err("row_schema", f"row must be a dict, got {type(row).__name__}", split=split, index=index)
                continue
            topic, group = row.get("topic"), row.get("group")
            topic_ok, group_ok = _valid_text(topic), _valid_text(group)
            if group_ok:
                group_splits[group].add(split)
                group_split_rows[group][split] += 1
                split_groups_seen[split].add(group)
                if topic_ok:
                    group_topics[group].add(topic)
                    group_split_topics[group][split].add(topic)
            if topic_ok:
                split_topics_seen[split].add(topic)

            row_bad = False
            if set(row) != ROW_KEYS:
                err("row_schema", "row must have exact keys topic, group, x, legal, label",
                    split=split, index=index, missing=sorted(ROW_KEYS - set(row)),
                    extra=sorted(str(k) for k in set(row) - ROW_KEYS))
                row_bad = True
            if not topic_ok:
                err("row_schema", "topic must be a non-empty trimmed string without control characters",
                    split=split, index=index, field="topic")
                row_bad = True
            if not group_ok:
                err("row_schema", "group must be a non-empty trimmed string without control characters",
                    split=split, index=index, field="group")
                row_bad = True

            legal = row.get("legal")
            legal_ok = False
            if type(legal) is not list or not legal:
                err("row_schema", "legal must be a non-empty list of action strings",
                    split=split, index=index, field="legal")
                row_bad = True
            elif any(not _valid_text(a) for a in legal):
                err("row_schema", "every legal action must be a non-empty trimmed string",
                    split=split, index=index, field="legal")
                row_bad = True
            elif len(set(legal)) != len(legal):
                err("row_schema", "legal actions must not contain duplicates",
                    split=split, index=index, field="legal")
                row_bad = True
            else:
                legal_ok = True

            label = row.get("label")
            if not _valid_text(label):
                err("row_schema", "label must be a non-empty trimmed string",
                    split=split, index=index, field="label")
                row_bad = True
            elif legal_ok and label not in legal:
                err("row_schema", "label must be one of the legal actions",
                    split=split, index=index, field="label")
                row_bad = True

            x = row.get("x")
            x_ok = False
            if type(x) is not dict or not x:
                err("row_schema", "x must be a non-empty dict of feature names to plain ints",
                    split=split, index=index, field="x")
                row_bad = True
            else:
                x_valid, has_forbidden = True, False
                for feat, val in x.items():
                    if not _valid_text(feat):
                        err("row_schema", "every feature name must be a non-empty trimmed string",
                            split=split, index=index, field="x")
                        x_valid = False
                        continue
                    reason = _forbidden_reason(feat)
                    if reason is not None:
                        has_forbidden = True
                        tag = (topic if topic_ok else "<invalid>", feat, reason)
                        entry = forbidden_seen.get(tag)
                        if entry is None:
                            forbidden_seen[tag] = dict(
                                code="forbidden_feature", topic=tag[0], feature=feat,
                                category=reason, count=1, first_split=split,
                                first_group=group if group_ok else None,
                                message=f"forbidden feature {feat!r} ({reason}) in topic {tag[0]!r}",
                            )
                        else:
                            entry["count"] += 1
                    if type(val) is not int:
                        err("feature_value", f"feature {feat!r} must be a plain int, got {type(val).__name__}",
                            split=split, index=index, feature=feat, got_type=type(val).__name__)
                        x_valid = False
                x_ok = x_valid
                if not x_valid or has_forbidden:
                    row_bad = True

            if x_ok and topic_ok:
                sorted_keys = tuple(sorted(x))
                expected = topic_expected_keys.get(topic)
                if expected is None:
                    topic_expected_keys[topic] = sorted_keys
                elif sorted_keys != expected:
                    missing_cols = tuple(k for k in expected if k not in x)
                    extra_cols = tuple(k for k in sorted_keys if k not in expected)
                    mkey = (topic, split, missing_cols, extra_cols)
                    mentry = schema_mismatch_seen.get(mkey)
                    if mentry is None:
                        schema_mismatch_seen[mkey] = dict(
                            code="feature_schema", topic=topic, split=split,
                            missing=list(missing_cols), extra=list(extra_cols),
                            count=1, first_group=group if group_ok else None,
                            message=f"inconsistent feature columns in topic {topic!r}",
                        )
                    else:
                        mentry["count"] += 1
                    row_bad = True

            if row_bad:
                continue

            split_stats[split]["valid_rows"] += 1
            topic_split_rows[topic][split] += 1
            topic_split_groups[topic][split].add(group)
            x_sorted = tuple((k, x[k]) for k in topic_expected_keys[topic])
            obs_labels[topic][(x_sorted, tuple(sorted(legal)))][split][label] += 1
            trajectories[(topic, split, group)].append((x_sorted, tuple(legal), label))

    errors.extend(forbidden_seen[k] for k in sorted(forbidden_seen))
    errors.extend(schema_mismatch_seen[k] for k in sorted(schema_mismatch_seen))

    for split in SPLITS:
        split_stats[split]["groups"] = len(split_groups_seen[split])
        split_stats[split]["topics"] = len(split_topics_seen[split])

    empty_splits = [s for s in SPLITS if split_stats[s]["rows"] == 0]
    for split in empty_splits:
        warnings.append(dict(code="empty_split", split=split, message=f"split {split!r} is empty"))

    group_leaks: list[dict[str, Any]] = []
    for group in sorted(group_splits):
        present = [s for s in SPLITS if s in group_splits[group]]
        if len(present) > 1:
            leak = dict(
                group=group, splits=present,
                topics_by_split={s: sorted(group_split_topics[group][s]) for s in present},
                rows_by_split={s: group_split_rows[group][s] for s in present},
            )
            group_leaks.append(leak)
            err("group_leak", f"group {group!r} appears across splits {', '.join(present)}",
                group=group, splits=present, topics_by_split=leak["topics_by_split"])

    all_topics = sorted(set(topic_expected_keys) | {t for s in SPLITS for t in split_topics_seen[s]})
    overlap, within_split_conflicts = _audit_overlap(all_topics, obs_labels)
    dup_trajs, resampled_trajs, dup_groups, within_group_dups = _audit_trajectories(trajectories, warnings)
    schema_bad_topics = {m[0] for m in schema_mismatch_seen}

    report = dict(
        ok=not errors,
        splits=split_stats,
        empty_splits=empty_splits,
        totals=dict(
            rows=sum(split_stats[s]["rows"] for s in SPLITS),
            valid_rows=sum(split_stats[s]["valid_rows"] for s in SPLITS),
            groups=len(group_splits),
            topics=len(all_topics),
            shared_groups_across_topics=sum(len(ts) > 1 for ts in group_topics.values()),
            within_group_duplicate_rows=sum(within_group_dups.values()),
            errors=len(errors),
            warnings=len(warnings),
        ),
        errors=errors,
        warnings=warnings,
        group_leaks=group_leaks,
        observation_overlap=overlap,
        duplicate_trajectories=dup_trajs,
        resampled_trajectories=resampled_trajs,
        duplicate_groups=dup_groups,
        topics={
            topic: dict(
                features=list(topic_expected_keys.get(topic, ())),
                schema_consistent=topic not in schema_bad_topics,
                rows_by_split={s: topic_split_rows[topic][s] for s in SPLITS},
                groups_by_split={s: len(topic_split_groups[topic][s]) for s in SPLITS},
                within_group_duplicate_rows=within_group_dups[topic],
                within_split_conflicting_observations=within_split_conflicts[topic],
            )
            for topic in all_topics
        },
    )
    if strict and not report["ok"]:
        codes = ", ".join(sorted({e["code"] for e in errors}))
        raise ValueError(f"apprentice split audit blocked ({len(errors)} error(s)): {codes}")
    return report
