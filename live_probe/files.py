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

from .protocol import (ACK, DEADLINE, FRAME, HEAD, PUBLISH, ROWS, SCHEMA, SIZE, TAIL,
                       TIMEOUT, Exchange, Session, require, row_of)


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


def diagnose(directory, profile):
    """Locate the first observable fault in a stopped session. Never resume or write."""
    session = inspect_bundle(directory)
    tx, rx = channels(session, profile)

    def optional(file, limit):
        try:
            return regular(file, limit)
        except FileNotFoundError:
            return None

    raw = optional(tx, SIZE)
    reply = optional(rx, FRAME.size)
    journal = optional(directory / "events.jsonl", 16_384)
    count, tail = divmod(len(raw or b""), FRAME.size)
    rows = list(FRAME.iter_unpack((raw or b"")[:count * FRAME.size]))
    info = dict(status="DIAGNOSTIC_ONLY", seat=session.seat, frames=count, tail_bytes=tail,
                reply_bytes=len(reply) if reply is not None else None,
                verified_prefix=0, native_verified=False, model_called=False, commands=0)

    def result(reason, **fields):
        return dict(info, reason=reason, **fields)

    def failed_frame(state):
        index = len(state.rows)
        if index >= count:
            return result("JOURNAL_MISMATCH")
        head, run, seat, q, born, now, kind, value, end = rows[index]
        if (head, run, seat, q, end) != (HEAD, session.run, session.seat, index // 2, TAIL):
            return result("FRAME_IDENTITY")
        if index % 2 and kind == TIMEOUT and born == state.rows[-1][4] and now - born >= DEADLINE:
            return result("STATIC_TIMEOUT" if q == 0 else "DYNAMIC_TIMEOUT",
                          sequence=q, goal109=value if value in (*range(8), 9) else None)
        if index % 2 and kind == ACK:
            return result("UNEXPECTED_ACK", sequence=q)
        return result("FRAME_ORDER_OR_CLOCK", sequence=q)

    if not journal:
        return result("NO_JOURNAL")
    lines = journal.splitlines(keepends=True)
    if len(lines) > 1 + ROWS + len(PUBLISH):
        return result("JOURNAL_LIMIT")
    prefix = b""
    state = None
    for line in lines:
        if not line.endswith(b"\n"):
            return result("PARTIAL_JOURNAL")
        prefix += line
        try:
            current = replay(session, prefix)
        except (ValueError, RecursionError):
            if state is not None and state.pending is None and len(state.rows) < count:
                index = len(state.rows)
                try:
                    entry = json.loads(line)
                except (ValueError, RecursionError):
                    entry = None
                if (type(entry) is list and len(entry) == 3 and entry[1] == "game"
                        and type(entry[2]) is list and all(type(i) is int for i in entry[2])
                        and entry[2] == list(rows[index])):
                    # A bad journal timestamp alone must not implicate the game.
                    try:
                        state.game(rows[index])
                    except ValueError:
                        return failed_frame(state)
            return result("JOURNAL_MISMATCH")
        if current.rows != rows[:len(current.rows)]:
            return result("GAME_TRACE_MISMATCH")
        state = current
        info["verified_prefix"] = len(state.rows)
    if reply != FRAME.pack(*state.last_packet):
        return result("REPLY_MISMATCH")
    if not raw:
        return result("NO_GAME_REQUEST")
    if tail:
        return result("PARTIAL_GAME_FRAME")
    if state.disconnected:
        for row in rows[len(state.rows):]:
            try:
                state.game(row)
            except ValueError:
                return failed_frame(state)
            info["verified_prefix"] = len(state.rows)
        if not state.complete:
            return result("DISCONNECT_INCOMPLETE")
    if state.pending is not None:
        return result("PUBLISH_INCOMPLETE", sequence=state.pending)
    if len(state.rows) != count:
        return result("UNJOURNALED_FRAME")
    if not state.complete:
        return result("AWAITING_ACK" if count % 2 else "AWAITING_REQUEST", sequence=count // 2)
    return result("FILE_PAIR_CONSISTENT")
