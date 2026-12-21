"""Split action-imitation scores into novel vs. train-seen observations.

An observation is ``(x, legal)`` with ``x`` in canonical feature order and
``legal`` keeping list order; ``group`` and ``label`` are excluded. All numbers
measure teacher-label agreement only (never match strength) and reuse
``training.apprentice.metrics`` conventions without bootstrap resampling or IO.
"""
from __future__ import annotations

from math import fsum

from . import metrics

SCOPE = metrics.SCOPE


def _obs(row: dict, features: list[str]) -> tuple:
    return tuple(row["x"][name] for name in features), tuple(row["legal"])


def _side(idx: list[int], rows: list[dict], preds: list[str]):
    if not idx:
        return dict(group_accuracy=None, macro_recall=None, illegal=0), None, None
    groups: dict[str, list[int]] = {}
    recall: dict[str, list[int]] = {}
    illegal = 0
    for i in idx:
        row, pred = rows[i], preds[i]
        label = row["label"]
        hit = int(pred == label)
        illegal += pred not in row["legal"]
        g = groups.setdefault(row["group"], [0, 0])
        g[0] += 1
        g[1] += hit
        c = recall.setdefault(label, [0, 0])
        c[0] += 1
        c[1] += hit
    gacc = fsum(h / n for n, h in groups.values()) / len(groups)
    macro = metrics._macro(recall)
    return (dict(group_accuracy=metrics._r(gacc),
                 macro_recall=None if macro is None else metrics._r(macro), illegal=illegal),
            gacc, macro)


def _block(idx: list[int], rows: list[dict], predictions: list[str], baseline: list[str]) -> dict:
    groups = len({rows[i]["group"] for i in idx})
    cand, cg, cm = _side(idx, rows, predictions)
    base, bg, bm = _side(idx, rows, baseline)
    delta = dict(group_accuracy=None if cg is None else metrics._r(cg - bg),
                 macro_recall=None if cm is None else metrics._r(cm - bm))
    return dict(samples=len(idx), groups=groups, candidate=cand, baseline=base, delta=delta)


def compare(train, rows, predictions, baseline) -> dict:
    """Score candidate and baseline predictions separately on novel and seen states.

    ``train`` holds raw training rows for the same topic with groups disjoint from
    ``rows``. A row is ``seen`` iff its exact ``(x, ordered legal)`` appears in
    ``train`` regardless of ``train`` labels or groups; else ``novel``. Illegal
    predictions count as wrong; empty subsets report zero counts and ``None`` metrics.
    """
    if not isinstance(train, list) or not train:
        raise ValueError("train must be a non-empty list")
    topic, features = metrics._check(rows, predictions, baseline, 0, 1)
    dummy = [""] * len(train)
    train_topic, train_features = metrics._check(train, dummy, dummy, 0, 1)
    if not features:
        raise ValueError("x must be non-empty")
    if train_topic != topic or train_features != features:
        raise ValueError("train and rows must share a topic and feature set")
    leaked = sorted({r["group"] for r in train} & {r["group"] for r in rows})
    if leaked:
        raise ValueError(f"group leakage between train and rows: {leaked}")

    seen_obs = {_obs(row, features) for row in train}
    novel_idx, seen_idx = [], []
    for i, row in enumerate(rows):
        (seen_idx if _obs(row, features) in seen_obs else novel_idx).append(i)
    return dict(
        scope=SCOPE, topic=topic, features=features, train_samples=len(train),
        train_groups=len({r["group"] for r in train}), train_observations=len(seen_obs),
        samples=len(rows), groups=len({r["group"] for r in rows}),
        novel_share=metrics._r(len(novel_idx) / len(rows)),
        seen_share=metrics._r(len(seen_idx) / len(rows)),
        novel=_block(novel_idx, rows, predictions, baseline),
        seen=_block(seen_idx, rows, predictions, baseline),
    )
