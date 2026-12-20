"""Small weighted behavior model for resource head counts. No access to a simulator or file system."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import floor, fsum, isfinite

GOODS = ("food", "wood", "gold", "stone")


@dataclass(frozen=True, slots=True)
class State:
    age: int
    villagers: int
    plan: str

    def __post_init__(self):
        if (
            type(self.age) is not int
            or self.age < 1
            or type(self.villagers) is not int
            or self.villagers < 1
            or not isinstance(self.plan, str)
            or not self.plan
        ):
            raise ValueError("expected an age, a positive head count and a declared plan")

    @property
    def context(self):
        return self.age, self.villagers


@dataclass(frozen=True, slots=True)
class Label:
    state: State
    counts: tuple[int, ...]

    def __post_init__(self):
        if (
            not isinstance(self.counts, tuple)
            or len(self.counts) != len(GOODS)
            or any(type(n) is not int or n < 0 for n in self.counts)
            or sum(self.counts) != self.state.villagers
        ):
            raise ValueError("quota does not match the number of workers")

    @property
    def shares(self):
        return tuple(n / self.state.villagers for n in self.counts)


def row_weights(rows):
    """Equal mass for each context and each distinct quota within that context."""
    copies = Counter((r.state.context, r.counts) for r in rows)
    alternatives = Counter(c for c, _ in copies)
    return tuple(1 / (alternatives[r.state.context] * copies[r.state.context, r.counts]) for r in rows)


def apportion(raw, total):
    """Euclidean projection onto the simplex, then Hamilton apportionment."""
    values = tuple(raw)
    if (
        len(values) != len(GOODS)
        or type(total) is not int
        or total < 1
        or not all(isfinite(v) for v in values)
    ):
        raise ValueError("invalid head counts")
    ordered = sorted(values, reverse=True)
    shift = max((fsum(ordered[:n]) - 1) / n for n in range(1, len(ordered) + 1))
    places = [max(0, v - shift) * total for v in values]
    # Snap only numerical noise at a whole number to avoid accidental negative remainders.
    places = [round(x) if abs(x - round(x)) < 1e-10 else x for x in places]
    result = list(map(floor, places))
    left = total - sum(result)
    if not 0 <= left <= len(result):
        raise ValueError("numerical projection failed")
    order = sorted(range(len(places)), key=lambda i: (-round(places[i] - result[i], 12), i))
    for i in order[:left]:
        result[i] += 1
    return tuple(result)


def features(state, plans, ages):
    n = state.villagers
    size = (n - 24) / 16
    row = [1.0, size, max(n - 16, 0) / 16, max(n - 32, 0) / 16]
    for age in ages:
        active = float(state.age == age)
        row.extend((active, active * size))
    return (*row, *(float(p == state.plan) for p in plans))


def solve(matrix, right):
    """Multiple right hand sides, deterministic pivoting, tiny positive ridge on all non-bias terms."""
    m = len(matrix)
    rows = [list(a) + list(b) for a, b in zip(matrix, right, strict=True)]
    for k in range(m):
        best = max(range(k, m), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        d = rows[k][k]
        if abs(d) < 1e-12:
            raise ValueError("singular normal equations")
        rows[k] = [v / d for v in rows[k]]
        for i in range(m):
            if i != k:
                f = rows[i][k]
                rows[i] = [n - f * v for n, v in zip(rows[i], rows[k], strict=True)]
    return tuple(tuple(r[m:]) for r in rows)


@dataclass(frozen=True, slots=True)
class Model:
    plans: tuple[str, ...]
    ages: tuple[int, ...]
    coefficients: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if len(self.coefficients) != 4 + len(self.ages) * 2 + len(self.plans) or any(
            len(c) != len(GOODS) or any(not isfinite(v) for v in c) for c in self.coefficients
        ):
            raise ValueError("invalid regression dimensions or values")

    @classmethod
    def restore(cls, value):
        if set(value) != {"plans", "ages", "coefficients"}:
            raise ValueError("unexpected model fields")
        return cls(
            tuple(value["plans"]), tuple(value["ages"]), tuple(tuple(c) for c in value["coefficients"])
        )

    def predict(self, state):
        x = features(state, self.plans, self.ages)
        raw = (
            fsum(v * w[i] for v, w in zip(x, self.coefficients, strict=True)) for i in range(len(GOODS))
        )
        return apportion(raw, state.villagers)


def fit(samples, penalty, *, use_plan=True, rotate=False):
    rows = sorted(samples, key=lambda r: (r.state.age, r.state.villagers, r.state.plan))
    if not rows or len({r.state for r in rows}) != len(rows):
        raise ValueError("empty input or duplicate plan-state")
    if not (isfinite(penalty) and penalty > 0):
        raise ValueError("positive regularization required")
    ages = tuple(sorted({r.state.age for r in rows}))
    plans = tuple(sorted({r.state.plan for r in rows})) if use_plan else ()
    x = [features(r.state, plans, ages) for r in rows]
    y = [r.shares for r in rows]
    weights = row_weights(rows)
    if rotate:
        groups = defaultdict(list)
        original = y.copy()
        for i, r in enumerate(rows):
            groups[r.state.age].append(i)
        for idx in groups.values():
            for i, j in zip(idx, idx[1:] + idx[:1], strict=True):
                y[i] = original[j]
    width = len(x[0])
    a = [
        [
            fsum(row[i] * row[j] * w for row, w in zip(x, weights)) + (penalty if i == j and i else 0.0)
            for j in range(width)
        ]
        for i in range(width)
    ]
    b = [
        [
            fsum(row[i] * target[j] * w for row, target, w in zip(x, y, weights))
            for j in range(len(GOODS))
        ]
        for i in range(width)
    ]
    return Model(plans, ages, solve(a, b))


def nearest(samples, state):
    def rank(row):
        other = row.state
        return (
            other.age != state.age,
            other.age == state.age and other.plan != state.plan,
            abs(other.villagers - state.villagers),
            other.villagers,
            other.plan,
            other.age,
        )

    selected = min(samples, key=rank)
    return apportion(selected.shares, state.villagers)


def folds(rows, split):
    if split not in ("context", "book"):
        raise ValueError("unknown evaluation scheme")
    key = (lambda r: r.state.context) if split == "context" else (lambda r: r.state.plan)
    for group in sorted({key(r) for r in rows}):
        valid = tuple(r for r in rows if key(r) == group)
        excluded = {r.state.context for r in valid}
        train = tuple(r for r in rows if r.state.context not in excluded)
        if not train:
            raise ValueError("no independent training contexts")
        yield group, train, valid
