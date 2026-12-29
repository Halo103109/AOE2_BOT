"""Exact CPU training cursor. No pickle, mutable 'latest' file or optimizer imports from old runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.loop.protocol import encode, fingerprint

from .menu import check
from .optimizer import (CHANGE_FLOOR, NUMERIC, VERSION, ActorCritic, Contract, Recurrent,
                        Report, State, _read, frozen)

SCHEMA = "campaign-step-2"
LIMIT = 64 << 20


@dataclass(frozen=True)
class Stamp:
    contract: str
    epoch: int
    behavior: str
    candidate: str
    parent: str
    digest: str

    def __post_init__(self):
        check(type(self.epoch) is int and self.epoch >= 0 and
              all(fingerprint(v) for v in (self.contract, self.behavior, self.candidate, self.digest))
              and (fingerprint(self.parent) if self.epoch else self.parent == ""),
              "invalid checkpoint stamp")


def _serialize(state):
    state.validate()
    body = dict(schema=SCHEMA, optimizer=VERSION, numeric=NUMERIC, change_floor=CHANGE_FLOOR,
                contract=asdict(state.contract), binding=state.contract.identity,
                architecture="gru" if type(state.behavior) is Recurrent else "feedforward",
                behavior=json.loads(state.behavior.export()), candidate=json.loads(state.candidate.export()),
                parent=state.parent, epoch=state.epoch, history=[asdict(h) for h in state.history],
                first={k: x.tolist() for k, x in state.first.items()},
                second={k: x.tolist() for k, x in state.second.items()})
    raw = encode(body)
    check(len(raw) <= LIMIT, "oversized checkpoint")
    ticket = Stamp(state.contract.identity, state.epoch, state.behavior.version,
                   state.candidate.version, state.parent, sha256(raw).hexdigest())
    return raw, ticket


def stamp(state):
    return _serialize(state)[1]


def path(root, contract, epoch):
    check(type(contract) is Contract and type(epoch) is int and 0 <= epoch <= contract.settings.epochs,
          "invalid checkpoint slot")
    return Path(root) / f"{contract.identity}.{epoch:05d}.json"


def _read_file(file, expected):
    check(not file.is_symlink() and file.is_file() and 0 < file.stat().st_size <= LIMIT,
          "missing or oversized checkpoint")
    with file.open("rb") as source:
        raw = source.read(LIMIT+1)
    check(len(raw) <= LIMIT and sha256(raw).hexdigest() == expected, "checkpoint digest mismatch")
    return raw


def publish(root, state, *, prior=None, verifier=None):
    """Save an approved numerical step without overwriting another step or source."""
    state.contract.verify(verifier)
    raw, ticket = _serialize(state)
    if ticket.epoch:
        check(type(prior) is Stamp and prior.contract == ticket.contract
              and prior.epoch + 1 == ticket.epoch and prior.digest == ticket.parent
              and prior.behavior == ticket.behavior and prior.candidate == state.history[-1].before,
              "wrong parent checkpoint")
        _read_file(path(root, state.contract, prior.epoch), prior.digest)
    else:
        check(prior is None, "unexpected parent checkpoint")
    file = path(root, state.contract, ticket.epoch)
    pending = NamedTemporaryFile(dir=file.parent, prefix=".adam-", delete=False)
    try:
        with pending:
            pending.write(raw)
            pending.flush()
            os.fsync(pending.fileno())
        try:
            os.link(pending.name, file)
        except FileExistsError:
            check(_read_file(file, ticket.digest) == raw, "different saved step")
        _read_file(file, ticket.digest)
        if hasattr(os, "O_DIRECTORY"):
            handle = os.open(file.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
    finally:
        Path(pending.name).unlink(missing_ok=True)
    return ticket


def resume(root, contract, *, expected, records, verifier=None):
    """An independent stamp and the exact training records are both required."""
    check(type(contract) is Contract and type(expected) is Stamp and
          expected.contract == contract.identity and expected.behavior == contract.behavior
          and expected.epoch <= contract.settings.epochs, "wrong checkpoint contract")
    contract.verify(verifier)
    raw = _read_file(path(root, contract, expected.epoch), expected.digest)
    check(not any(os.path.lexists(path(root, contract, k)) for k in
                  range(expected.epoch+1, contract.settings.epochs+1)), "later checkpoint exists")
    if expected.epoch:
        _read_file(path(root, contract, expected.epoch-1), expected.parent)
    try:
        body = json.loads(raw)
        check(body["schema"] == SCHEMA and body["optimizer"] == VERSION
              and body["change_floor"] == CHANGE_FLOOR and encode(body["numeric"]) == encode(NUMERIC)
              and body["binding"] == contract.identity and body["epoch"] == expected.epoch
              and encode(body["contract"]) == encode(asdict(contract))
              and body["architecture"] in ("feedforward", "gru"), "checkpoint version or data mismatch")
        cls = Recurrent if body["architecture"] == "gru" else ActorCritic
        old = cls.restore(encode(body["behavior"]), expected=expected.behavior)
        current = cls.restore(encode(body["candidate"]), expected=expected.candidate)
        m = frozen(body["first"], current)
        v = frozen(body["second"], current, nonnegative=True)
        state = State(contract, old, current, m, v,
                      tuple(Report(**x) for x in body["history"]), body["parent"])
        check(_serialize(state) == (raw, expected), "noncanonical checkpoint")
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("bad checkpoint encoding") from exc
    for e in contract.entries:
        _read(records, e, old)
    return state


def development(root, contract, *, expected, records, verifier, plan):
    """Hand only a finished, verified ordinary candidate to the existing dev manifest."""
    check(type(contract) is Contract and contract.mode == "ordinary" and type(expected) is Stamp
          and expected.epoch == contract.settings.epochs, "no completed ordinary update")
    approved = Contract.ordinary(plan, ((e.registration, e.seal) for e in contract.entries),
                                 expected=contract.entries[0].registration.plan,
                                 verifier=verifier, settings=contract.settings)
    check(approved == contract, "changed development handoff")
    current = resume(root, approved, expected=expected, records=records, verifier=verifier)
    actor = current.candidate
    return actor, plan.evaluation(actor.version, expected=contract.entries[0].registration.plan)
