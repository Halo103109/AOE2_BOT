"""Immutable, replayable *training records* for the experimental campaign actor.

No engine snapshot, optimizer, simulation, or source authentication. Inputs
must come from a trusted local run. A separate registry retains the seals.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .audit import Outcome
from .batch import Episode, _check_episode
from .campaign import Decision, Execution
from .choice import Pick, Trace
from .comparison import Conditions, Fixture, label
from .credit import FULL, Wake
from .endgame import Tail
from .features import VERSION as VIEW
from .menu import Intent, Opening, Saving, State, check
from .seat import stream_seed
from .treasury import authority

VERSION = "campaign-record-2"
MAX_LINE = 16 << 20
MAX_TOTAL = 512 << 20
MODELS = {t.__name__: t for t in (State, Intent, Opening, Saving, Pick, Trace, Outcome,
                                  Execution, Decision, Wake, Fixture, Conditions, Tail)}


@dataclass(frozen=True)
class Registration:
    plan: str
    match: str
    fixture: Fixture
    conditions: Conditions
    model: str
    generation: int
    exclusive: tuple[str, ...]

    def __post_init__(self):
        check(type(self.fixture) is Fixture and type(self.conditions) is Conditions
              and self.conditions.view == VIEW and all(map(label, (self.plan, self.match, self.model)))
              and type(self.generation) is int and self.generation >= 0
              and self.exclusive == authority(self.exclusive), "invalid training registration")

    @property
    def split(self):
        return "diagnostic" if type(self) is DiagnosticRegistration else "train"

    def header(self):
        return _line((VERSION, self.split, self.plan, self.match, self.fixture, self.conditions,
                      self.model, self.generation, self.exclusive))

    @property
    def key(self):
        return sha256(self.header()).hexdigest()


@dataclass(frozen=True)
class DiagnosticRegistration(Registration):
    """Distinct type, header and path. Optimizer and development require exact formal types."""


@dataclass(frozen=True)
class Seal:
    key: str
    digest: str
    wakes: int
    end_tick: int
    target: str


def _pack(x):
    if type(x) is tuple:
        return [_pack(v) for v in x]
    if x is None or type(x) in (int, float, str, bool):
        return x
    tag = type(x).__name__
    check(MODELS.get(tag) is type(x), "unsupported record")
    return {tag: [_pack(getattr(x, f.name)) for f in fields(x)]}


def _unpack(x):
    if type(x) is list:
        return tuple(_unpack(item) for item in x)
    if type(x) is not dict:
        return x
    check(len(x) == 1, "bad record tag")
    tag, args = next(iter(x.items()))
    cls = MODELS.get(tag)
    check(cls is not None and type(args) is list and len(args) == len(fields(cls)),
          "unknown record schema")
    return cls(*(_unpack(item) for item in args))


def _line(x):
    raw = json.dumps(_pack(x), separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"
    check(len(raw) <= MAX_LINE, "record too large")
    return raw


def _check_execution(d, exclusive):
    """Cross-check the condensed audit. Raw host receipts still belong upstream."""
    accepted = {}
    yielded = set()
    for row in d.outcomes:
        a = row.action
        if row.status in ("accepted", "rejected"):
            accepted[a.actor] = ((a.verb,), a.domain, row.status == "accepted")
        elif row.status == "diverted":
            check(a.diversion and row.payment == "free" and bool(a.target) != (a.point is not None),
                  "invalid diversion receipt")
            if a.point is not None:
                check(a.resource in ("defend", "withdraw"), "wrong diversion purpose")
                accepted[a.actor] = ((("assault",), "tactics", True) if a.resource == "defend"
                                     else (("move",), "scouting", True))
            else:
                check(a.resource in ("wood", "food", "gold", "stone"), "wrong gathering type")
                accepted[a.actor] = (("gather",), "economy", True)
        elif row.status == "resumed":
            accepted[a.actor] = (("move", "assault", "gather", "finish"), None, True)
        elif row.status == "paused" and row.payment == "free":
            accepted[a.actor] = (("idle", "guard"), None, True)
        elif a.verb == "yield_to_base":
            yielded.add(a.actor)
    seen = set()
    for cmd in d.executions:
        check(type(cmd) is Execution and cmd.actor not in seen and type(cmd.accepted) is bool
              and type(cmd.delegated) is bool, "bad execution")
        seen.add(cmd.actor)
        if cmd.source == "policy":
            check(cmd.actor in accepted and not cmd.delegated, "extra policy execution")
            verbs, domain, status = accepted.pop(cmd.actor)
            check(cmd.verb in verbs and (not domain or domain == cmd.domain)
                  and status == cmd.accepted, "execution mismatch")
        elif cmd.source == "rule":
            check((cmd.domain not in exclusive or cmd.delegated)
                  and (not cmd.delegated or cmd.actor in yielded), "unauthorized rule")
        else:
            check(cmd.source == "fallback" and not cmd.delegated, "unknown source")
    check(not accepted, "missing policy execution")


def _audit(reg, actor, ep):
    check(reg.model == actor.version and type(ep) is Episode and ep.family == reg.fixture.family
          and type(reg) in (Registration, DiagnosticRegistration)
          and ep.split == reg.split and 0 < ep.stop_tick <= reg.conditions.horizon
          and (ep.tail is None or ep.target != "unresolved" or ep.stop_tick == reg.conditions.horizon),
          "wrong model, split, opening or horizon")
    summary = _check_episode(ep, actor, FULL, reg.exclusive)
    check(summary.stream[:4] == (reg.match, reg.generation, reg.conditions.seat, reg.model),
          "wrong stream")
    for d in ep.decisions:
        check(type(d) is Decision and d.trace.seed == stream_seed(reg.fixture.stream, d.trace.opening),
              "wrong sampling seed")
        _check_execution(d, reg.exclusive)


def location(root, reg):
    suffix = ".diagnostic.jsonl.gz" if type(reg) is DiagnosticRegistration else ".jsonl.gz"
    return Path(root) / (reg.key + suffix)

def restore(root, reg, actor, *, expected):
    """Compare the caller's independently retained seal and re-audit the decisions."""
    path = location(root, reg)
    check(type(expected) is Seal and expected.key == reg.key and type(expected.wakes) is int
          and 0 < expected.wakes <= reg.conditions.horizon and not path.is_symlink()
          and path.is_file(), "missing or foreign record")
    digest, total = sha256(), 0
    decisions = []
    with gzip.open(path, "rb") as src:
        def line():
            nonlocal total
            raw = src.readline(MAX_LINE+1)
            total += len(raw)
            check(raw.endswith(b"\n") and len(raw) <= MAX_LINE and total <= MAX_TOTAL,
                  "broken or oversized record")
            digest.update(raw)
            return raw

        check(line() == reg.header(), "wrong header")
        for _ in range(expected.wakes):
            raw = line()
            d = _unpack(json.loads(raw))
            check(type(d) is Decision and _line(d) == raw, "non-canonical decision")
            decisions.append(d)
        raw = line()
        footer = _unpack(json.loads(raw))
        check(type(footer) is tuple and len(footer) == 5 and type(footer[-1]) in (Tail, type(None))
              and raw == _line(("end", expected.target, expected.end_tick, expected.wakes, footer[-1]))
              and src.read(1) == b"" and digest.hexdigest() == expected.digest, "bad seal")
    episode = Episode(reg.fixture.family, reg.split, expected.target, expected.end_tick,
                      tuple(decisions), footer[-1])
    _audit(reg, actor, episode)
    return episode


def publish(root, reg, actor, episode):
    """No-clobber publication to an existing, trusted directory on a single filesystem."""
    _audit(reg, actor, episode)
    path = location(root, reg)
    digest, total = sha256(), 0
    n = len(episode.decisions)
    end = ("end", episode.target, episode.stop_tick, n, episode.tail)
    pending = NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False)
    try:
        with pending:
            with gzip.GzipFile(filename="", fileobj=pending, mode="wb", mtime=0) as out:
                def write(raw):
                    nonlocal total
                    total += len(raw)
                    check(total <= MAX_TOTAL, "episode too large")
                    digest.update(raw)
                    out.write(raw)

                write(reg.header())
                for decision in episode.decisions:
                    write(_line(decision))
                write(_line(end))
            pending.flush()
            os.fsync(pending.fileno())
        seal = Seal(reg.key, digest.hexdigest(), n, episode.stop_tick, episode.target)
        try:
            os.link(pending.name, path)
        except FileExistsError:
            # A racing writer or a restart may have published this registration.
            # A different result, even just a different terminal label, is an error.
            restore(root, reg, actor, expected=seal)
        return seal
    finally:
        Path(pending.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class Inventory:
    reusable: tuple[str, ...]
    absent: tuple[str, ...]
    review: tuple[str, ...]


def inventory(root, registrations, actor, *, seals, attempted=()):
    """No launch permission is implied. A missing seal is not a new-match ticket."""
    import zlib
    items = tuple(registrations)
    ids = {r.match for r in items}
    attempted = set(attempted)
    check(len(ids) == len(items) and (set(seals) | attempted) <= ids
          and all(r.model == actor.version for r in items), "unexpected registration")
    reusable, absent, review = [], [], []
    for reg in items:
        path = location(root, reg)
        if reg.match not in seals:
            (review if reg.match in attempted or os.path.lexists(path) else absent).append(reg.match)
            continue
        try:
            restore(root, reg, actor, expected=seals[reg.match])
        except (OSError, EOFError, zlib.error, ValueError, TypeError, LookupError,
                AttributeError, ArithmeticError, RecursionError):
            review.append(reg.match)
        else:
            reusable.append(reg.match)
    return Inventory(tuple(reusable), tuple(absent), tuple(review))
