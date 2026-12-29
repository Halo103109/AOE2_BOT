"""Small fixed-size files. No discovery of profiles or automatic installation."""
from __future__ import annotations

from hashlib import sha256
from importlib.resources import files
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

from .protocol import Exchange, FRAME, SCHEMA, SIZE, Session, require, row_of


def regular(path, limit):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"expected a regular file at {path.name}")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, f"oversize file {path.name}")
    return raw


def create(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def scripts(session):
    ai = session.ai
    names = {"@AI": ai, "@RX": session.reply, "@RUN": str(session.run), "@P": str(session.seat)}
    common = f"{ai}/resources/_common"
    result = {f"{common}/ai/{ai}.ai": b""}
    for directory, ext in (("ai", "per"), ("xs", "xs")):
        source = files("live_probe").joinpath(f"probe.{ext}.in").read_text(encoding="ascii")
        for key, value in names.items():
            source = source.replace(key, value)
        require("@" not in source, "unexpanded script marker")
        result[f"{common}/{directory}/{ai}.{ext}"] = source.replace("\n", "\r\n").encode("ascii")
    return result


def manifest(session):
    hashes = {p: sha256(b).hexdigest() for p, b in scripts(session).items()}
    data = dict(schema=SCHEMA, run=session.run, seat=session.seat, files=hashes)
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode("ascii")


def prepare(directory, seat):
    session = Session(1_000_000 + secrets.randbelow(9_000_000), seat)
    directory.mkdir()
    for relative, payload in scripts(session).items():
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        create(path, payload)
    create(directory / "session.json", manifest(session))
    return session


def inspect_bundle(directory):
    require(directory.is_dir() and not directory.is_symlink(), "invalid probe directory")
    raw = regular(directory / "session.json", 4096)
    data = json.loads(raw)
    require(isinstance(data, dict), "bad session manifest")
    session = Session(data.get("run"), data.get("seat"))
    require(raw == manifest(session), "manifest mismatch")
    root = directory / session.ai
    expected = scripts(session)
    for relative, payload in expected.items():
        path = directory / relative
        require(path.resolve().is_relative_to(directory.resolve())
                and not any((directory / p).is_symlink() for p in Path(relative).parents),
                "unexpected link in mod")
        require(regular(path, len(payload)) == payload, "script mismatch")
    require(all(not p.is_symlink() and (p.is_dir() or p.relative_to(directory).as_posix() in expected)
                for p in root.rglob("*")), "unexpected mod file")
    return session


def channels(session, profile):
    require(profile.is_dir() and not profile.is_symlink(), "expected an existing profile directory")
    return profile / (session.ai + ".xsdat"), profile / (session.reply + ".xsdat")


def replace_reply(tx, rx, prefix, before, payload):
    """Only replace the one mailbox we created while the request is still current."""
    with tempfile.NamedTemporaryFile(dir=rx.parent, prefix=rx.stem + "-", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        for attempt in range(8):
            try:
                require(regular(rx, FRAME.size) == before, "unexpected reply writer")
                require(regular(tx, SIZE) == prefix, "request advanced before reply")
                os.replace(temp, rx)
                temp = None
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(.03)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def log(stream, label, values):
    entry = [time.monotonic_ns(), label, values]
    stream.write((json.dumps(entry, separators=(",", ":")) + "\n").encode("ascii"))
    stream.flush()
    os.fsync(stream.fileno())


def replay(session, trace):
    """Replay exactly what Python saw. Stopping the responder is an explicit event."""
    exchange = Exchange(session)
    last = -1
    require(trace.endswith(b"\n"), "torn event journal")
    for i, line in enumerate(trace.splitlines()):
        entry = json.loads(line)
        require(type(entry) is list and len(entry) == 3, "malformed journal entry")
        stamp, tag, row = entry
        require(type(stamp) is int and stamp >= 0 and stamp >= last, "journal clock reversal")
        last = stamp
        require(not exchange.disconnected, "reply process continued after disconnect")
        if i == 0:
            require(tag == "static" and row_of(row) == session.static, "missing static seed")
        elif tag == "game":
            exchange.game(row)
        elif tag == "publish":
            exchange.published(row)
        elif tag == "disconnect" and row == []:
            exchange.disconnect()
        else:
            raise ValueError("unknown journal event")
    return exchange


def verify(directory, profile=None):
    """Check archived bytes, or compare a finished run against its original files."""
    session = inspect_bundle(directory)
    exchange = replay(session, regular(directory / "events.jsonl", 16_384))
    if profile is None:
        tx, rx = directory / "game.bin", directory / "reply.bin"
    else:
        tx, rx = channels(session, profile)
    raw, reply = regular(tx, SIZE), regular(rx, FRAME.size)
    require(len(raw) == SIZE, "incomplete game output")
    require(reply == FRAME.pack(*exchange.last_packet), "reply evidence mismatch")
    records = list(FRAME.iter_unpack(raw))
    require(records[:len(exchange.rows)] == exchange.rows, "game evidence mismatch")
    if exchange.disconnected:
        for row in records[len(exchange.rows):]:
            exchange.game(row)
    return exchange.summary()


def collect(directory, profile):
    """Read the two private files once after play and save a replayable evidence copy."""
    session = inspect_bundle(directory)
    tx, rx = channels(session, profile)
    verify(directory, profile)
    for source, filename, size in ((tx, "game.bin", SIZE), (rx, "reply.bin", FRAME.size)):
        destination = directory / filename
        raw = regular(source, size)
        if destination.exists():
            require(regular(destination, size) == raw, "archive already contains different evidence")
        else:
            create(destination, raw)
    return verify(directory)
