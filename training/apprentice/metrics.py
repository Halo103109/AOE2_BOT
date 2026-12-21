"""Imitation-quality summary for one topic of teaching rows, independent of any trainer.

A teaching row is a dict with exactly five keys:
  topic  non-empty str; one call covers one topic (topics are modelled separately).
  group  non-empty str; the whole-game unit. Callers split data by whole groups.
  x      dict feature name -> plain int, same feature set on every row of the topic;
         it must not carry group, map, seed, seat, object id or action-label fields.
  legal  non-empty ordered list of distinct action strings.
  label  the teacher's action, one of ``legal``.

``compare`` scores two prediction lists (a candidate and a baseline) against the
teacher labels. Every number measures agreement with the teacher ("imitation
hit"), never match strength: a policy can copy the teacher well and still lose, and
illegal predictions are counted as wrong and reported instead of being dropped.
"""
from __future__ import annotations

from collections import Counter
from math import fsum
from random import Random
import re

ILLEGAL = "<illegal>"
KEYS = frozenset(("topic", "group", "x", "legal", "label"))
FORBIDDEN = frozenset(("group", "map", "seed", "seat", "slot", "object", "obj", "id",
                       "uid", "label", "action", "legal", "topic"))
SCOPE = ("imitation agreement with teacher labels only; not evidence of in-game "
         "strength or win rate")


def _r(value: float) -> float:
    return round(float(value), 6) + 0.0


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check(rows, predictions, baseline, seed, draws):
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    for name, seq in (("predictions", predictions), ("baseline", baseline)):
        if not isinstance(seq, list) or len(seq) != len(rows):
            raise ValueError(f"{name} must be a list with one entry per row")
        if any(not isinstance(p, str) for p in seq):
            raise ValueError(f"{name} entries must be strings")
    if type(seed) is not int or type(draws) is not int or draws < 1:
        raise ValueError("seed must be an int and draws a positive int")
    topic = features = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != KEYS:
            raise ValueError(f"row {i} must have exactly the keys {sorted(KEYS)}")
        t, _ = _text(row["topic"], "topic"), _text(row["group"], "group")
        legal, x = row["legal"], row["x"]
        if (not isinstance(legal, list) or not legal or len(set(legal)) != len(legal)
                or any(not isinstance(a, str) or not a or a == ILLEGAL for a in legal)):
            raise ValueError(f"row {i}: legal must be a non-empty list of distinct action strings")
        if row["label"] not in legal:
            raise ValueError(f"row {i}: label must be one of legal")
        if not isinstance(x, dict) or any(not isinstance(k, str) or not k or type(v) is not int
                                          for k, v in x.items()):
            raise ValueError(f"row {i}: x must map feature names to plain ints")
        for k in x:
            if k in legal or FORBIDDEN.intersection(re.split(r"[^a-z0-9]+", k.lower())):
                raise ValueError(f"row {i}: forbidden feature {k!r}")
        if topic is None:
            topic, features = t, set(x)
        elif t != topic:
            raise ValueError("all rows of one call must share a topic")
        elif set(x) != features:
            raise ValueError(f"row {i}: feature set differs within topic")
    return topic, sorted(features)


def _percentile(ordered: list[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _macro(counts: dict[str, list[int]]) -> float | None:
    """counts: label -> [support, hits]; mean recall over labels with support."""
    recalls = [h / s for s, h in counts.values() if s]
    return fsum(recalls) / len(recalls) if recalls else None


def _side(idx, rows, preds, classes):
    hits = [preds[i] == rows[i]["label"] for i in idx]
    illegal = Counter(preds[i] for i in idx if preds[i] not in rows[i]["legal"])
    confusion = {a: {b: 0 for b in classes + [ILLEGAL]} for a in classes}
    recall = {a: [0, 0] for a in classes}
    for i, hit in zip(idx, hits):
        label, p = rows[i]["label"], preds[i]
        confusion[label][p if p in rows[i]["legal"] else ILLEGAL] += 1
        recall[label][0] += 1
        recall[label][1] += hit
    n, k = len(idx), sum(illegal.values())
    macro = _macro(recall)
    return dict(
        hits=sum(hits), accuracy=_r(sum(hits) / n) if n else None,
        macro_recall=None if macro is None else _r(macro),
        recall={a: _r(h / s) if s else None for a, (s, h) in recall.items()},
        illegal=k, illegal_rate=_r(k / n) if n else None,
        illegal_values=dict(sorted(illegal.items())), confusion=confusion,
    )


def _subset(idx, rows, predictions, baseline, classes, seed, draws):
    groups: dict[str, list[int]] = {}
    for i in idx:
        groups.setdefault(rows[i]["group"], []).append(i)
    names = sorted(groups)
    sizes = [len(groups[g]) for g in names]
    support = Counter(rows[i]["label"] for i in idx)
    # per group: label -> [support, candidate hits, baseline hits]
    tally = []
    for g in names:
        t = {}
        for i in groups[g]:
            c = t.setdefault(rows[i]["label"], [0, 0, 0])
            c[0] += 1
            c[1] += predictions[i] == rows[i]["label"]
            c[2] += baseline[i] == rows[i]["label"]
        tally.append(t)

    def stat(chosen):
        acc = [[fsum(c[j] for c in tally[g].values()) / sizes[g] for g in chosen] for j in (1, 2)]
        pooled = {}
        for g in chosen:
            for a, c in tally[g].items():
                p = pooled.setdefault(a, [0, 0, 0])
                for j in range(3):
                    p[j] += c[j]
        mc = _macro({a: [p[0], p[1]] for a, p in pooled.items()})
        mb = _macro({a: [p[0], p[2]] for a, p in pooled.items()})
        return fsum(acc[0]) / len(chosen), fsum(acc[1]) / len(chosen), mc - mb

    out = dict(
        samples=len(idx), groups=len(names),
        group_size_min=min(sizes) if sizes else None, group_size_max=max(sizes) if sizes else None,
        support={a: support.get(a, 0) for a in classes},
        unsupported=[a for a in classes if not support.get(a)],
        candidate=_side(idx, rows, predictions, classes),
        baseline=_side(idx, rows, baseline, classes),
        paired=None,
    )
    if not names:
        return out
    gc, gb, dm = stat(range(len(names)))
    diffs = [fsum(tally[g][a][1] - tally[g][a][2] for a in tally[g]) / sizes[g]
             for g in range(len(names))]
    paired = dict(
        candidate_group_accuracy=_r(gc), baseline_group_accuracy=_r(gb),
        group_accuracy_delta=_r(gc - gb), macro_recall_delta=_r(dm),
        groups_better=sum(d > 0 for d in diffs), groups_tied=sum(d == 0 for d in diffs),
        groups_worse=sum(d < 0 for d in diffs),
        draws=draws if len(names) >= 2 else 0,
        group_accuracy_delta_ci95=None, macro_recall_delta_ci95=None,
    )
    if len(names) >= 2:
        rng = Random(seed)
        boot = [stat(rng.choices(range(len(names)), k=len(names))) for _ in range(draws)]
        for key, vals in (("group_accuracy_delta_ci95", [b[0] - b[1] for b in boot]),
                          ("macro_recall_delta_ci95", [b[2] for b in boot])):
            vals.sort()
            paired[key] = [_r(_percentile(vals, 0.025)), _r(_percentile(vals, 0.975))]
    out["paired"] = paired
    return out


def compare(rows, predictions, baseline, *, seed: int = 17, draws: int = 1000) -> dict:
    """Score candidate ``predictions`` and ``baseline`` actions against teacher labels.

    ``rows``, ``predictions`` and ``baseline`` are aligned lists for one topic. A
    prediction outside its row's ``legal`` list is an illegal prediction: it counts
    as a miss, lands in the ``<illegal>`` confusion column and is listed in
    ``illegal_values``. Raises ``ValueError`` on empty or malformed input.

    Returns a JSON-safe dict (str keys; int, float, None, list, dict values):
      scope              reminder that every figure is teacher agreement, not strength.
      topic              the single topic of the rows.
      features           sorted feature names shared by every row.
      classes            sorted union of all legal actions seen in the topic.
      single_legal       rows whose legal list has exactly one action.
      single_legal_share single_legal / samples.
      all, multi_legal   the same block over all rows and over rows with at least two
                         legal actions (single-choice rows are trivial hits when legal).
    Each block holds:
      samples, groups    row count and distinct group count in the block.
      group_size_min/max smallest and largest group (None when the block is empty).
      support            label -> teacher-label count, 0 for unsupported classes.
      unsupported        classes with zero label support (left out of macro recall).
      candidate, baseline per side: hits; accuracy (hits / samples); macro_recall (mean
                         per-label recall over supported labels); recall (label ->
                         recall, None if unsupported); illegal and illegal_rate;
                         illegal_values (illegal action -> count); confusion (label ->
                         predicted action or <illegal> -> count). Rate fields are None
                         when the block is empty.
      paired             None when the block is empty, else: candidate/baseline
                         group_accuracy (mean of per-group accuracy, every group weighs
                         the same); group_accuracy_delta; macro_recall_delta (pooled);
                         groups_better/tied/worse by per-group accuracy delta; draws used;
                         group_accuracy_delta_ci95 and macro_recall_delta_ci95, 95%
                         percentile intervals from resampling whole groups with
                         replacement (None with fewer than two groups).
    """
    topic, features = _check(rows, predictions, baseline, seed, draws)
    classes = sorted({a for row in rows for a in row["legal"]})
    every = list(range(len(rows)))
    multi = [i for i in every if len(rows[i]["legal"]) > 1]
    single = len(rows) - len(multi)
    return dict(
        scope=SCOPE, topic=topic, features=features, classes=classes,
        single_legal=single, single_legal_share=_r(single / len(rows)),
        all=_subset(every, rows, predictions, baseline, classes, seed, draws),
        multi_legal=_subset(multi, rows, predictions, baseline, classes, seed, draws),
    )
