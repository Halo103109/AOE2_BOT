"""The ordinary-game callback and its parent-side auditor. Never signs a resource receipt."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from re import fullmatch

from pi_parallel.store import _archive, _sync
from training.loop import archive
from training.loop.protocol import digest, label, require

from . import archive as records, diagnostic
from .collection import checksum
from .comparison import Manifest, Played
from .endgame import Tail
from .integration import Review, open_driver
from .memory import Recurrent
from .network import ActorCritic
from .optimizer import model_ok
from .ordinary import Trial
from .small_batch import FirstBatch


def describe(episode):
    """Execution and payment are separate. No reward enters through these counters."""
    rows = episode.decisions
    issued = [x for row in rows for x in row.executions if x.source == "policy"]
    spent = [x for row in rows for x in row.outcomes if x.payment == "paid"]
    return dict(decisions=len(rows), choices=sum(d.trace.trainable for d in rows),
                issued=len(issued), accepted=sum(x.accepted for x in issued),
                paid=len(spent), completed=sum(x.completed is not None for x in spent),
                cost=[sum(x.cost[k] for x in spent) for k in range(4)])


def _join(batch, job, match, manifest):
    """Reconstruct the exact header from parent inputs, not from an arbitrary archive."""
    require(type(match) is str and fullmatch("[a-f0-9]{32}", match), "wrong match ID")
    row = (batch.train if manifest is None else batch.dev)[job["index"]]
    s = row.slot
    if manifest is None:
        cls = records.DiagnosticRegistration if type(batch) is diagnostic.Diagnostic else records.Registration
        return cls(batch.digest, match, s.fixture, s.conditions, batch.before, 1, s.exclusive)
    return manifest


def _binding(job, match, ticket):
    result = dict(job=digest(job), match=match, key=ticket.digest if type(ticket) is Manifest else ticket.key)
    if type(ticket) is records.DiagnosticRegistration:
        result["training_eligible"] = False
    return result


@dataclass(frozen=True)
class Native:
    """Spawn only immutable serialized model inputs and the externally resolved review."""
    batch: FirstBatch | diagnostic.Diagnostic
    review: Review | None
    directory: Path
    models: dict
    manifest: Manifest | None

    @classmethod
    def bind(cls, batch, review, directory, before, *, manifest=None, after=None):
        model_ok(before)
        require(type(batch) is FirstBatch and type(review) is Review and batch.build == review.build
                and batch.before == before.version, "wrong source or behavior")
        models = {before.version: (type(before), before.export())}
        if manifest is not None:
            model_ok(after)
            require(manifest == batch.evaluation(after.version, expected=batch.digest),
                    "changed paired development plan")
            models[after.version] = type(after), after.export()
        else:
            require(after is None, "candidate cannot collect training games")
        return cls(batch, review, directory, models, manifest)

    @classmethod
    def short_pair(cls, directory):
        batch, actor = diagnostic.fixed()
        return cls(batch, None, directory, {actor.version: (type(actor), actor.export())}, None), actor

    def lookup(self, installed):
        return self.review if self.review and installed == self.review.installed else None

    def job(self, index, version):
        b, dev = self.batch, self.manifest
        rows = b.dev if dev else b.train
        require(type(index) is int and 0 <= index < len(rows) and version in self.models,
                "invalid slot or actor")
        job = dict(plan=b.digest, index=index, slot=digest(asdict(rows[index])),
                   actor=version, evaluation=dev.digest if dev else None)
        if type(b) is diagnostic.Diagnostic:
            require(self.review is dev is None, "diagnostic cannot be approved")
            job["training_eligible"] = False
        return job

    def __call__(self, folder, i, job):
        b, dev = self.batch, self.manifest
        index, version = job["index"], job["actor"]
        require(digest(job) == digest(self.job(index, version)), "changed slot")
        architecture, raw = self.models[version]
        require(architecture in (ActorCritic, Recurrent), "unknown architecture")
        model = architecture.restore(raw, expected=version)
        row = (b.dev if dev else b.train)[index]
        lookup = None if type(b) is diagnostic.Diagnostic else self.lookup
        driver = open_driver(b, row, model, expected=job["plan"], lookup=lookup,
                             manifest=dev, manifest_digest=job["evaluation"])
        ticket = dev or b.bind_training(index, driver, expected=job["plan"])
        match = driver.game.beat.match_id
        binding = _binding(job, match, ticket)
        archive.write(folder / "registration.json.gz", binding)
        _sync(folder)
        saved = _archive(folder, "registration.json.gz", digest(binding))
        trial = Trial(driver, ticket, build=b.build, expected=saved["key"], lookup=lookup)
        while not trial.step():
            pass
        closed = trial.close()
        end = dict(status=closed.status, winners=closed.winners, cause=closed.cause,
                   tick=closed.tick, commits=driver.game._session.turn.index)
        if closed.tail is not None:
            end["tail"] = asdict(closed.tail)
        result = dict(match=match, registration=checksum(folder / "registration.json.gz"), end=end)
        if dev:
            require(type(closed.result) is Played, "development cannot contain train records")
            return dict(result, played=asdict(closed.result))
        if type(ticket) is records.DiagnosticRegistration:
            require(closed.diagnostic is not None, "missing post-game diagnostic")
            result["diagnostic"] = closed.diagnostic
            self.directory.mkdir(mode=0o700, exist_ok=True)
        seal = records.publish(self.directory, ticket, model, closed.result)
        _sync(self.directory)
        return dict(result, seal=asdict(seal), summary=describe(closed.result),
                    record=checksum(records.location(self.directory, ticket)))


def verified_progress(end, row, *, decisions=None):
    """Parent / launch gate: validate the clock, outcome and exact number of real wakes."""
    c, cfg = row.slot.conditions, row.config
    wins, tick, commits = end["winners"], end["tick"], end["commits"]
    interval = cfg["interval"] * cfg["hz"]
    keys = {"status", "winners", "tick", "cause", "commits"}
    require(type(wins) is list and len(wins) <= 1
            and all(type(k) is int and k in (1, 2) for k in wins)
            and type(tick) is type(commits) is int and 0 < commits <= tick <= c.horizon
            and tick <= commits * interval and set(end) in (keys, keys | {"tail"}),
            "bad terminal counters")
    # Pinned sim.match runs conquest without alternate victory systems.
    target = label(end["status"], tuple(wins), c.seat, end["cause"])
    require((end["status"] == "timeout" and end["cause"] == "timeout" and tick == c.horizon)
            or end["cause"] == "conquest", "unproven game clock or cause")
    wakes = commits
    if "tail" in end:
        raw = end["tail"]
        require(type(raw) is dict and set(raw) == {"interval", "defeats", "steps"}
                and raw["interval"] == interval and type(raw["defeats"]) is type(raw["steps"]) is list
                and all(type(d) is list for d in raw["defeats"])
                and all(type(s) is list and len(s) == 3 and type(s[2]) is list for s in raw["steps"]),
                "bad closing evidence")
        tail = Tail(raw["interval"], tuple(map(tuple, raw["defeats"])),
                    tuple((a, b, tuple(active)) for a, b, active in raw["steps"]))
        wakes = tail.verify(c.seat, tick, target, commits=commits)
    else:
        require(target == "unresolved", "missing defeat evidence")
    require(decisions is None or (type(decisions) is int and decisions == wakes),
            "wrong count of policy decisions")
    return target, wakes


class Audit:
    """No session, no callback to the child. Replay once per exact record and model."""
    def __init__(self, native, before):
        self.native, self.before = native, before
        self.checked = {}

    def __call__(self, folder, i, job, body):
        target, ticket, episode = self._materials(folder, job, body)
        if type(ticket) is records.DiagnosticRegistration:
            diagnostic.audit(body["diagnostic"], ticket, body["end"], episode)
        return target

    def _materials(self, folder, job, body):
        """Common parent checks. These alone never qualify a diagnostic or a worker."""
        b, dev = self.native.batch, self.native.manifest
        episode = None
        require(digest(job) == digest(self.native.job(job["index"], job["actor"])), "foreign job")
        match = body["match"]
        ticket = _join(b, job, match, dev)
        _archive(folder, "registration.json.gz", digest(_binding(job, match, ticket)))
        require(checksum(folder / "registration.json.gz") == body["registration"],
                "changed registration")
        end = body["end"]
        row = (b.dev if dev else b.train)[job["index"]]
        target, wakes = verified_progress(end, row)
        base = {"match", "end", "registration"}
        if dev:
            result = played(b, job, body, dev, target)
            require(set(body) == base | {"played"} and digest(asdict(result)) == digest(body["played"]),
                    "foreign or mixed development record")
        else:
            short = type(ticket) is records.DiagnosticRegistration
            if short:
                base.add("diagnostic")
            require(set(body) == base | {"seal", "record", "summary"}, "unexpected materials")
            seal = records.Seal(**body["seal"])
            path = records.location(self.native.directory, ticket)
            require(seal.key == ticket.key and seal.target == target and seal.end_tick == end["tick"]
                    and type(seal.wakes) is int and seal.wakes == wakes and checksum(path) == body["record"],
                    "changed record or ending")
            key = digest((ticket.key, asdict(seal), body["record"]))
            if short or key not in self.checked:
                episode = records.restore(self.native.directory, ticket, self.before, expected=seal)
                proof = asdict(episode.tail) if episode.tail is not None else None
                self.checked[key] = digest((describe(episode), proof))
            require(digest((body["summary"], end.get("tail"))) == self.checked[key],
                    "changed action statistics or closing evidence")
        return target, ticket, episode


def played(batch, job, body, manifest, target):
    slot = batch.dev[job["index"]].slot
    return Played(manifest.digest, body["match"], slot.fixture, slot.conditions, job["actor"], target)


def sources(groups):
    """Bind the optimizer to the current independent parent qualifications."""
    table = {}
    for group in groups:
        for row in group.verified():
            job = group.jobs[row.position-1]
            native = group.audit.native
            require(type(native.batch) is FirstBatch and native.manifest is None,
                    "diagnostics and development are never training sources")
            reg = _join(native.batch, job, row.receipt["match"], None)
            seal = records.Seal(**row.receipt["seal"])
            require(reg.key not in table, "duplicate training slot")
            table[reg.key] = reg, seal, group, row.position, row.qualification

    def verify(reg, seal):
        previous, original, group, i, qualification = table[reg.key]
        require(previous == reg and seal == original, "different registration or seal")
        current = {row.position: row.qualification for row in group.verified()}
        require(current.get(i) == qualification, "changed resource qualification")
        return qualification

    return tuple((r, s) for r, s, *_ in table.values()), verify
