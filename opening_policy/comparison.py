"""Paired B/C outcomes on a frozen ordinary-SIM manifest.

Pure arithmetic. It never invokes a game, optimizer, or model.
An upstream verifier is responsible for the provenance of identities and
results. A positive screen is never a promotion or proof of replication.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil, log, sqrt
from random import Random
from statistics import fmean

VERSION = "campaign-paired-1"
DRAWS = 4096
TARGETS = ("win", "draw", "loss", "unresolved", "failure")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def label(x):
    return type(x) is str and bool(x.strip())


@dataclass(frozen=True)
class Conditions:
    engine: str
    rules: str
    book: str
    executor: str
    permissions: str
    view: str
    inference: str
    horizon: int
    seat: int

    def __post_init__(self):
        require(all(label(getattr(self, k)) for k in
                    ("engine", "rules", "book", "executor", "permissions", "view", "inference"))
                and type(self.horizon) is int and self.horizon > 0
                and type(self.seat) is int and self.seat in (1, 2), "invalid conditions")


@dataclass(frozen=True, order=True)
class Fixture:
    family: str
    opening: str  # same parent across directions and across policies
    opponent: str  # frozen controller identity
    reverse: bool
    stream: int

    def __post_init__(self):
        require(all(map(label, (self.family, self.opening, self.opponent)))
                and type(self.reverse) is bool and type(self.stream) is int
                and self.stream >= 0, "invalid fixture")


@dataclass(frozen=True)
class Manifest:
    conditions: Conditions
    before: str
    after: str
    split: str
    fixtures: tuple[Fixture, ...]
    exposed: tuple[tuple[str, str], ...]  # previous (family, opening) identities
    resample_seed: int

    def __post_init__(self):
        require(type(self.conditions) is Conditions and self.split in ("dev", "test")
                and label(self.before) and label(self.after) and self.before != self.after
                and type(self.resample_seed) is int and self.resample_seed >= 0, "bad comparison")
        require(type(self.exposed) is tuple and all(type(pair) is tuple and len(pair) == 2
                and all(map(label, pair)) for pair in self.exposed), "bad exposure list")
        require(type(self.fixtures) is tuple and self.fixtures and
                all(type(f) is Fixture for f in self.fixtures), "empty or mutable schedule")
        families = {pair[0] for pair in self.exposed}
        openings = {pair[1] for pair in self.exposed}
        directions, parent, owner = defaultdict(set), {}, {}
        for f in self.fixtures:
            require(f.family not in families and f.opening not in openings, "partition overlap")
            require(parent.setdefault(f.family, f.opening) == f.opening and
                    owner.setdefault(f.opening, f.family) == f.family, "aliased opening")
            seen = directions[f.family, f.opponent]
            require(f.reverse not in seen, "duplicate direction")
            seen.add(f.reverse)
        require(all(s == {True, False} for s in directions.values()), "missing mirror")

    @property
    def digest(self):
        data = dict(schema=VERSION, bootstrap=DRAWS, plan=asdict(self))
        raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")
        return sha256(raw).hexdigest()


@dataclass(frozen=True)
class Played:
    plan: str
    match: str
    fixture: Fixture
    conditions: Conditions
    policy: str
    outcome: str


@dataclass(frozen=True)
class Totals:
    wins: int
    draws: int
    losses: int
    unresolved: int
    failures: int


@dataclass(frozen=True)
class Panel:
    pairs: int
    changes: tuple[tuple[str, float], ...]
    discordant: int
    before: float
    after: float
    before_natural: float | None
    after_natural: float | None
    delta: float
    worst: float
    best: float
    interval95: tuple[float, float]
    method: str


@dataclass(frozen=True)
class Comparison:
    digest: str
    before: Totals
    after: Totals
    missing: tuple[tuple[Fixture, str], ...]
    failed: tuple[tuple[Fixture, str], ...]
    overall: Panel | None
    by_opponent: tuple[tuple[str, Panel], ...]
    status: str


def _interval(diffs, seed):
    """Paired percentile bootstrap on whole families. Never a zero-width claim."""
    n = len(diffs)
    if min(diffs) != max(diffs):
        rng = Random(seed)
        draws = sorted(fmean(rng.choices(diffs, k=n)) for _ in range(DRAWS))
        lo, hi = draws[ceil(.025*DRAWS)-1], draws[ceil(.975*DRAWS)-1]
        if lo < hi:
            return (lo, hi), "paired-family-percentile"
    # If Xi is an independent family difference in [-1, 1], Hoeffding gives
    # P(|mean-E[mean]| >= r) <= 2 exp(-n r²/2). No independence within a family.
    mean = fmean(diffs)
    radius = sqrt(2 * log(40) / n)
    return (max(-1., mean-radius), min(1., mean+radius)), "bounded-family-hoeffding"


def _panel(pairs, seed):
    by_family = defaultdict(list)
    discordant = 0
    for fixture, b, c in pairs:
        by_family[fixture.family].append((b, c))
        discordant += int((b == "win") != (c == "win"))
    values = []
    for family, items in sorted(by_family.items()):
        def rates(side):
            outcomes = [p[side] for p in items]
            wins, unresolved = outcomes.count("win"), outcomes.count("unresolved")
            n = len(outcomes)
            return wins/n, unresolved/n, (wins/(n-unresolved) if n > unresolved else None)
        b, bu, bn = rates(0)
        c, cu, cn = rates(1)
        values.append((family, b, c, bn, cn, c-b, c-b-bu, c-b+cu))

    def average(i):
        column = [row[i] for row in values]
        return None if None in column else fmean(column)

    changes = tuple((row[0], row[5]) for row in values)
    interval, method = _interval([v for _, v in changes], seed)
    return Panel(len(pairs), changes, discordant, *(average(i) for i in range(1, 8)), interval, method)


def compare(plan, results, *, expected):
    """Join each actual row to exactly one predeclared slot before computing any rate."""
    require(type(plan) is Manifest and expected == plan.digest, "unregistered plan")
    policies = (plan.before, plan.after)
    schedule = tuple((f, p) for f in plan.fixtures for p in policies)
    slots, matches, seen = set(schedule), set(), {}
    for r in results:
        require(type(r) is Played and type(r.fixture) is Fixture and type(r.conditions) is Conditions
                and r.plan == expected and r.conditions == plan.conditions, "changed conditions")
        require(label(r.match) and r.match not in matches, "reused match")
        require(r.outcome in TARGETS and label(r.policy), "unknown result")
        slot = (r.fixture, r.policy)
        require(slot in slots and slot not in seen, "unexpected or repeated slot")
        matches.add(r.match)
        seen[slot] = r.outcome

    def totals(policy):
        counts = Counter(v for (_, p), v in seen.items() if p == policy)
        return Totals(*(counts[k] for k in TARGETS))

    missing = tuple(s for s in schedule if s not in seen)
    failed = tuple(s for s in schedule if seen.get(s) == "failure")
    b, c = map(totals, policies)
    if missing or b.failures or c.failures:
        return Comparison(expected, b, c, missing, failed, None, (), "incomplete-or-failed")

    pairs = [(f, seen[f, plan.before], seen[f, plan.after]) for f in plan.fixtures]
    overall = _panel(pairs, plan.resample_seed)
    strata = defaultdict(list)
    for row in pairs:
        strata[row[0].opponent].append(row)
    details = tuple((k, _panel(strata[k], plan.resample_seed)) for k in sorted(strata))
    if 10 * max(b.unresolved, c.unresolved) > len(pairs):
        status = "review-timeouts"
    elif plan.split == "dev":
        status = "development-only"
    elif len(overall.changes) < 32:
        status = "too-few-independent-families"
    elif overall.interval95[0] > 0 and overall.worst > 0:
        status = "needs-independent-replication"
    else:
        status = "insufficient-evidence"
    return Comparison(expected, b, c, (), (), overall, details, status)

def _read(raw):
    def unique(items):
        require(len(dict(items)) == len(items), "duplicate JSON field")
        return dict(items)

    data = json.loads(raw, object_pairs_hook=unique)
    require(type(data) is dict, "JSON object required")
    return data


def read_plan(raw):
    data = _read(raw)
    require(type(data["fixtures"]) is list and type(data["exposed"]) is list and
            all(type(row) is list for row in data["exposed"]), "invalid schedule")
    data["fixtures"] = tuple(Fixture(**f) for f in data["fixtures"])
    data["exposed"] = tuple(tuple(row) for row in data["exposed"])
    data["conditions"] = Conditions(**data["conditions"])
    return Manifest(**data)


def read_result(raw):
    row = _read(raw)
    row["fixture"] = Fixture(**row["fixture"])
    row["conditions"] = Conditions(**row["conditions"])
    return Played(**row)


def main(argv=None):
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description="Read-only paired comparison. No model or game calls.")
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--expected", help="independently frozen plan SHA-256")
    opts = parser.parse_args(argv)
    if (opts.results is None) != (opts.expected is None):
        parser.error("supply results and --expected together")
    try:
        plan = read_plan(opts.plan.read_text(encoding="utf8"))
        if opts.results is None:
            print(plan.digest)
            return 0
        with opts.results.open(encoding="utf8") as file:
            report = compare(plan, (read_result(row) for row in file), expected=opts.expected)
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), sort_keys=True, indent=2, allow_nan=False))
    return 0 if report.overall is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
