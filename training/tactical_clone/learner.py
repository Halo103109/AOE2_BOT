"""Small deterministic CART classifier. Does not import game or simulator code."""
from __future__ import annotations

from collections import Counter
from math import isfinite


def _gini(hist, n):
    return 1 - sum(count * count for count in hist.values()) / (n * n)


def _feature_values(row, names):
    if set(row) != set(names) or any(
        type(v) not in (float, int) or not isfinite(v) for v in row.values()
    ):
        raise ValueError("expected only numeric public features")


def fit(rows, names, actions, settings):
    """Use feature order, then ascending cut for deterministic ties."""
    if not rows:
        raise ValueError("no informative labels")
    if not names or len(set(names)) != len(names) or len(set(actions)) != len(actions):
        raise ValueError("duplicate or missing field")
    for row in rows:
        if set(row) != {"x", "label"} or row["label"] not in actions:
            raise ValueError("classifier accepts only feature vector and demonstrated action")
        _feature_values(row["x"], names)
    depth, minimum = settings["max_depth"], settings["min_leaf"]
    if any(type(v) is not int or v < 1 for v in (depth, minimum)) or settings["min_gain"] <= 0:
        raise ValueError("invalid tree settings")

    def grow(items, level):
        counts = Counter(x["label"] for x in items)
        n = len(items)
        node = dict(predict=max(actions, key=lambda key: counts[key]), samples=n, counts=dict(counts))
        if level >= depth or n < 2 * minimum or len(counts) < 2:
            return node
        impurity = _gini(counts, n)
        best = None
        for key in names:
            ordered = sorted(items, key=lambda x: x["x"][key])
            left, right = Counter(), counts.copy()
            for i in range(1, n - minimum + 1):
                item = ordered[i - 1]
                left[item["label"]] += 1
                right[item["label"]] -= 1
                lo, hi = item["x"][key], ordered[i]["x"][key]
                if i < minimum or lo == hi:
                    continue
                gain = impurity - (i * _gini(left, i) + (n-i) * _gini(right, n-i)) / n
                if gain < settings["min_gain"] or best and gain <= best[0] + 1e-12:
                    continue
                best = gain, key, (lo + hi) / 2
        if best is not None:
            gain, key, cut = best
            node.update(split=key, threshold=cut, gain=round(gain, 10),
                        left=grow([r for r in items if r["x"][key] <= cut], level+1),
                        right=grow([r for r in items if r["x"][key] > cut], level+1))
        return node

    return dict(features=list(names), actions=list(actions), root=grow(rows, 0))


def predict(model, features):
    _feature_values(features, model["features"])
    node = model["root"]
    while "split" in node:
        node = node["left" if features[node["split"]] <= node["threshold"] else "right"]
    return node["predict"]


def score(model, rows, constant):
    """Each input row represents one labeled observation history, not an entire game."""
    matrix = {k: Counter() for k in model["actions"]}
    for row in rows:
        matrix[row["label"]][predict(model, row["x"])] += 1
    hits = sum(matrix[k][k] for k in matrix)
    return dict(rows=len(rows), correct=hits, majority_action=constant,
                majority_correct=sum(r["label"] == constant for r in rows),
                by_label={name: dict(counts) for name, counts in matrix.items()})
