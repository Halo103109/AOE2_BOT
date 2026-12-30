"""One independently authorized ordinary 12+8 campaign. No auto-promotion or resampling."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from land_ppo.store import campaign_output
from pi_parallel.runner import Budget, Limits
from pi_parallel.store import PROJECT, _archive, _authorized, _directory, _owner, _sync
from training.loop import archive
from training.loop.protocol import digest, require
from training.loop.rewards import REWARD, terminal

from . import optimizer, snapshots
from .collection import Group, _eligible
from .comparison import compare
from .integration import _request, authorize
from .native import Audit, Native, played, sources
from .small_batch import FirstBatch, first_batch
from .treasury import FARM_MIXED


def _preflight(batch, before, expected, lookup):
    """Only the original schedule, settings and exposure registry. No simulation."""
    optimizer.model_ok(before)
    require(type(batch) is FirstBatch and expected == batch.digest and len(batch.train) == 12
            and len(batch.dev) == 4, "unregistered or incomplete first batch")
    review = authorize(lookup, expected=batch.build)
    first = batch.train[0]
    expected_batch = first_batch(build=review.build, before=before.version, seed=first.seed,
                                 stream=first.slot.fixture.stream, resample_seed=batch.resample_seed,
                                 exposed=batch.exposed, exclusive=FARM_MIXED, **asdict(batch.controls))
    require(batch == expected_batch and batch.digest == expected_batch.digest, "changed first batch")
    for row in batch.train:
        _request(batch, row, before, expected, None, None)
    return review


def _commit(root, name, value):
    """Retain seals separately from the corresponding artifacts."""
    key = digest(value)
    if not (root / name).exists():
        archive.write(root / name, value)
        _sync(root)
    _archive(root, name, key)
    return key


def _training(root, native, before, limits):
    groups = []
    auditor = Audit(native, before)
    for phase, indices in (("first", range(2)), ("remaining", range(2, 12))):
        jobs = tuple(native.job(i, before.version) for i in indices)
        groups.append(Group(root / phase, jobs, limits, plan=native.batch.digest, phase=phase,
                            play=native, audit=auditor))
    return tuple(groups)


def _inventory(groups, directory):
    """A lost registration, interrupted worker or orphaned archive cannot free a slot."""
    first, rest = tuple(g.verified() if g.root.exists() else () for g in groups)
    root = directory.parent
    gate, collected = (root / "first-two.json.gz").exists(), (root / "collected.json.gz").exists()
    require((not gate or len(first) == 2) and (not groups[1].root.exists() or gate)
            and (not collected or len(rest) == 10)
            and (not (root / "contract.json.gz").exists() or collected),
            "HOLD: prior stage or signed positions missing")
    rows = first + rest
    keys = {r.receipt["seal"]["key"] for r in rows}
    require(len(rows) == len(keys) == len({r.receipt["match"] for r in rows})
            and {p.name for p in directory.iterdir()} == {key + ".jsonl.gz" for key in keys},
            "HOLD: missing, duplicated or unqualified record")
    _eligible(rows, 0)
    return first, rest


def _report(batch, groups, rows):
    results = []
    for group, part in zip(groups, rows, strict=True):
        for row in part:
            job = group.jobs[row.position-1]
            slot = batch.train[job["index"]]
            score = terminal(row.target)
            r = row.resource
            results.append(dict(slot=job["index"]+1, opponent=slot.opponent, spacing=slot.spacing,
                                match=row.receipt["match"], record=row.receipt["record"],
                                reverse=slot.slot.fixture.reverse, outcome=row.target,
                                reward=None if score is None else 2 * score - 1,
                                proof=row.qualification, pid=r["pid"], rss=max(r["rss"], r["sampled_peak"]),
                                elapsed_ns=r["observed_ns"]-r["launch_ns"], end=row.receipt["end"],
                                actions=row.receipt["summary"]))
    return dict(plan=batch.digest, before=batch.before, reward=REWARD, games=results)


def _learn(root, contract, before, records, verify, budget):
    """Never silently reconstruct a missing stamp from the file it was meant to pin."""
    root.mkdir(mode=0o700, exist_ok=True)
    _directory(root)
    last = None
    names = set()
    for epoch in range(contract.settings.epochs+1):
        name = f"{epoch}.stamp.json.gz"
        path = snapshots.path(root, contract, epoch)
        if not (root / name).exists():
            break
        prior = snapshots.Stamp(**_archive(root, name))
        require(prior.epoch == epoch and prior.contract == contract.identity
                and prior.behavior == contract.behavior
                and prior.parent == (last.digest if last else ""), "broken checkpoint chain")
        snapshots._read_file(path, prior.digest)
        names.update((name, path.name))
        last = prior
    require(names == {p.name for p in root.iterdir()}, "HOLD: unpinned or foreign checkpoint")
    budget.room(start=True)
    if last is None:
        state = optimizer.start(contract, before, verifier=verify)
        last = snapshots.publish(root, state, verifier=verify)
        _commit(root, "0.stamp.json.gz", asdict(last))
    else:
        state = snapshots.resume(root, contract, expected=last, records=records, verifier=verify)
    while not state.complete:
        budget.room(start=True)
        state = optimizer.advance(records, state, verifier=verify)
        last = snapshots.publish(root, state, prior=last, verifier=verify)
        _commit(root, f"{last.epoch}.stamp.json.gz", asdict(last))
    return last, tuple(map(asdict, state.history))


def _development(root, native, before, after, limits):
    dev, batch = native.manifest, native.batch
    _commit(root, "development.json.gz", asdict(dev))
    jobs = tuple(native.job(i, version) for i in range(len(batch.dev))
                 for version in (before.version, after.version))
    for job in jobs:
        actor = before if job["actor"] == before.version else after
        _request(batch, batch.dev[job["index"]], actor, batch.digest, dev, dev.digest)
    group = Group(root / "paired", jobs, limits, plan=dev.digest, phase="development",
                  play=native, audit=Audit(native, before))
    if (root / "result.json.gz").exists():
        require(group.root.exists() and len(group.verified()) == len(jobs),
                "HOLD: missing paired game after review")
    results = group.run()
    matches = [played(batch, jobs[r.position-1], r.receipt, dev, r.target) for r in results]
    comparison = compare(dev, matches, expected=dev.digest)
    require(len(results) == 8 and not comparison.missing and not comparison.failed,
            "incomplete or failed development")
    return dict(comparison=asdict(comparison), resources=[r.qualification for r in results])


def run(output, batch, before, *, expected, lookup, workers=2, through="development", progress=None):
    """Resume the same primary output. The external lookup must verify the installed release.

    An optional stop at 'first' spends positions 1 and 2, never a separate pair.
    'collect' spends at most 12. The default proceeds through the independent 8 games
    only if all prior checks and the two existing Adam updates succeed.
    """
    require(through in ("first", "collect", "development") and Path(output).is_absolute()
            and (progress is None or callable(progress)), "invalid campaign invocation")
    root = campaign_output(output)
    require(not root.is_relative_to(PROJECT) and not PROJECT.is_relative_to(root)
            and not {p.casefold() for p in root.parts}.intersection((".git", "rl-loop", "rl-loop-parallel")),
            "use a private campaign output outside the checkout and historical archives")
    review = _preflight(batch, before, expected, lookup)
    limits = Limits(workers=workers)
    settings = optimizer.Settings()
    registration = dict(schema="ordinary-run-1", plan=expected, schedule=asdict(batch),
                        release=asdict(review), limits=asdict(limits), update=asdict(settings),
                        numeric=optimizer.NUMERIC, optimizer=optimizer.VERSION, reward=REWARD)
    with _authorized(root, expected, bind=True):
        require(campaign_output(root) == root, "changed campaign path")
        if not (root / "batch.json.gz").exists():
            require({p.name for p in root.iterdir()} == {_owner(root, expected)},
                    "HOLD: missing original batch registration")
        _commit(root, "batch.json.gz", registration)
        records = root / "records"
        records.mkdir(mode=0o700, exist_ok=True)
        _directory(records)
        native = Native.bind(batch, review, records, before)
        groups = _training(root, native, before, limits)
        first, rest = _inventory(groups, records)
        if len(first) < 2:
            first = groups[0].run(prior_unresolved=0)
        gate = _report(batch, groups, (first, ()))
        _commit(root, "first-two.json.gz", gate)
        if progress:
            progress(gate)
        if through == "first":
            return gate
        if len(rest) < 10:
            groups[1].run(prior_unresolved=sum(r.target == "unresolved" for r in first))
        report = _report(batch, groups, _inventory(groups, records))
        _commit(root, "collected.json.gz", report)
        if progress:
            progress(report)
        if through == "collect":
            return report
        pairs, verify = sources(groups)
        contract = optimizer.Contract.ordinary(batch, pairs, expected=expected,
                                               verifier=verify, settings=settings)
        _commit(root, "contract.json.gz", asdict(contract))
        checkpoints = root / "checkpoints"
        if (root / "development.json.gz").exists():
            require((checkpoints / f"{settings.epochs}.stamp.json.gz").exists(),
                    "HOLD: missing candidate after development registration")
        last, history = _learn(checkpoints, contract, before, records, verify, Budget(root, limits))
        after, dev = snapshots.development(checkpoints, contract, expected=last,
                                          records=records, verifier=verify, plan=batch)
        evaluation = Native.bind(batch, review, records, before, manifest=dev, after=after)
        result = _development(root, evaluation, before, after, limits)
        conclusion = dict(report, updates=history, checkpoint=asdict(last), **result)
        _commit(root, "result.json.gz", conclusion)
        return conclusion
