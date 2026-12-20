"""Grouped holdout, direct head counts and isolated delivery checks using public inputs."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum

from tools import teacher_schedule as source
from .model import GOODS, Label, State, fit, folds, nearest, row_weights

METHODS = ("default", "nearest", "blind", "conditioned", "permuted")


def dataset(books):
    for name, book in sorted(books.items()):
        for point in book["points"]:
            if point.state == "fixed":
                yield Label(
                    State(1 + point.age_status // 100, point.villagers, name),
                    tuple(point.fixed()[key] for key in GOODS),
                )


def estimate(rows, penalty, split):
    """No held-out share is used to choose an estimate or tune a model."""
    for group, train, test in folds(rows, split):
        learners = dict(
            blind=fit(train, penalty, use_plan=False),
            conditioned=fit(train, penalty),
            permuted=fit(train, penalty, rotate=True),
        )
        if split == "book" and any(m.plans and group in m.plans for m in learners.values()):
            raise ValueError("unseen plan reached a fit")
        yield dict(
            group=group,
            train=[asdict(r.state) for r in train],
            test=[asdict(r.state) for r in test],
            models={n: asdict(m) for n, m in learners.items()},
        ), [
            (
                r,
                dict(
                    nearest=nearest(train, r.state),
                    **{n: m.predict(r.state) for n, m in learners.items()},
                ),
            )
            for r in test
        ]


def jobs(left, right):
    if any(n < 0 or type(n) is not int for n in (*left, *right)) or sum(left) != sum(right):
        raise ValueError("different available head counts")
    return sum(abs(a - b) for a, b in zip(left, right, strict=True)) // 2


def mix(a, b):
    m, n = sum(a), sum(b)
    if m <= 0 or n <= 0:
        raise ValueError("no delivery")
    return fsum(abs(x / m - y / n) for x, y in zip(a, b, strict=True)) / 2


def desired(state, counts):
    return source.Point(
        villagers=state.villagers,
        age_status=(state.age - 1) * 100,
        unallocated=0,
        **dict(zip(GOODS, counts, strict=True)),
    )


def expand(counter):
    return tuple(counter.get(k, 0) for k in GOODS)


class Fixtures:
    """Reuse only identical physical fixtures and identical allocations. No training here."""

    def __init__(self, rules, book):
        self.rules = rules
        self.book = book
        self.worlds = {}
        self.trace = {}
        self.defaults = {}
        self.assignments = Counter()

    def opening(self, state):
        ctx = state.context
        if ctx not in self.worlds:
            # Only the public head count is needed to initialize. No target allocation input.
            shape = desired(state, (state.villagers, 0, 0, 0))
            side_by_side = []
            for mirror in (False, True):
                w, seat, gov = source._scene(shape, mirror, self.rules, self.book)
                view = w.observe(seat)
                if view.age != state.age:
                    raise ValueError("wrong fixture era")
                orders, quota = source._gather(view, gov, None)
                if self.defaults.setdefault(ctx, expand(quota)) != expand(quota):
                    raise ValueError("opening policies differ on reflection")
                side_by_side.append((w, seat, gov, w.checksum()))
            self.worlds[ctx] = side_by_side
        return self.worlds[ctx]

    def evaluate(self, state, counts):
        key = "-".join(map(str, (*state.context, *counts)))
        if key in self.trace:
            return key, tuple(self.trace[key]["delivered"])
        results = []
        for w, seat, gov, before in self.opening(state):
            p = desired(state, counts)
            # The same order issuer and physical clocks for all policies.
            orders, actual = source._gather(w.observe(seat), gov, p)
            if counts == self.defaults[state.context]:
                expected, _ = source._gather(w.observe(seat), gov, None)
                if expected != orders:
                    raise ValueError("default reconstruction changed a site assignment")
            recorded = source._arm(w, seat, gov, p)
            if (
                expand(actual) != counts
                or expand(recorded["quota"]) != counts
                or recorded["accepted"] != state.villagers
                or w.checksum() != before
            ):
                raise ValueError("failed assignment or ledger")
            self.assignments["accepted"] += recorded["accepted"]
            self.assignments["branches"] += 1
            self.assignments["resource_categories_without_delivery"] += recorded["missing_deliveries"]
            results.append(
                dict(seat=seat, initial=before, orders=[asdict(o) for o in orders], **recorded)
            )
        if any(
            results[0][k] != results[1][k]
            for k in ("quota", "delivered", "carried", "first_delivery_tick")
        ):
            raise ValueError("mirror discrepancy")
        shipped = expand(results[0]["delivered"])
        self.trace[key] = dict(
            context=state.context, counts=counts, delivered=shipped, orientations=results
        )
        return key, shipped

    def score(self, row, predictions):
        state = row.state
        self.opening(state)
        choices = dict(teacher=row.counts, default=self.defaults[state.context], **predictions)
        if set(choices) != {"teacher", *METHODS}:
            raise ValueError("missing control")
        links, deliveries = {}, {}
        for k, counts in choices.items():
            links[k], deliveries[k] = self.evaluate(state, counts)
        outcome = {}
        for k in METHODS:
            n = jobs(choices[k], row.counts)
            outcome[k] = dict(
                changes=n,
                fraction=n / state.villagers,
                delivery=mix(deliveries[k], deliveries["teacher"]),
                exact=int(n == 0),
            )
        return dict(label=asdict(row), choices=choices, trace=links, scores=outcome)


def aggregate(rows, scored):
    """Macro-average over contexts; repeats of an identical allocation share its mass."""
    if (
        not rows
        or len(rows) != len(scored)
        or any(asdict(r) != d["label"] for r, d in zip(rows, scored))
    ):
        raise ValueError("label alignment")
    weights = row_weights(rows)

    def avg(k, field):
        return round(fsum(w * v["scores"][k][field] for w, v in zip(weights, scored)) / fsum(weights), 9)

    comparison = {}
    for k in ("default", "nearest", "blind", "permuted"):
        groups = defaultdict(list)
        for r, w, d in zip(rows, weights, scored):
            groups[r.state.context].append(
                w * (d["scores"]["conditioned"]["fraction"] - d["scores"][k]["fraction"])
            )
        values = [round(fsum(v), 12) for v in groups.values()]
        comparison[k] = dict(
            better=sum(v < 0 for v in values), tied=values.count(0.0), worse=sum(v > 0 for v in values)
        )
    return dict(
        rows=len(rows),
        contexts=len(set(r.state.context for r in rows)),
        methods={
            k: {key: avg(k, key) for key in ("fraction", "changes", "exact", "delivery")}
            for k in METHODS
        },
        conditioned_vs=comparison,
    )


def evaluate(rows, penalty, fixtures, split):
    models, ratings = [], {}
    for saved, decisions in estimate(rows, penalty, split):
        models.append(saved)
        for row, predictions in decisions:
            if row.state in ratings:
                raise ValueError("repeated test row")
            ratings[row.state] = fixtures.score(row, predictions)
    if len(ratings) != len(rows):
        raise ValueError("missing test row")

    def group(subset):
        return aggregate(subset, [ratings[r.state] for r in subset])

    books = sorted(set(r.state.plan for r in rows))
    ages = sorted(set(r.state.age for r in rows))
    by_book = {k: group([r for r in rows if r.state.plan == k]) for k in books}
    by_age = {str(a): group([r for r in rows if r.state.age == a]) for a in ages}
    macro_book = {
        k: round(fsum(g["methods"][k]["fraction"] for g in by_book.values()) / len(by_book), 9)
        for k in METHODS
    }
    return (
        dict(
            folds=len(models),
            pooled=group(rows),
            macro_book_fraction=macro_book,
            by_age=by_age,
            by_book=by_book,
        ),
        dict(folds=models, predictions=[ratings[r.state] for r in rows]),
    )
