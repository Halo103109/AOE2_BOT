"""Bounded, single-use file responder. No threads or external services."""
from __future__ import annotations

import math
import time

from .files import channels, collect, create, inspect_bundle, log, regular, replace_reply
from .protocol import Exchange, FRAME, SIZE, appended, require


class Responder:
    def __init__(self, directory, profile, *, disconnect=False):
        session = inspect_bundle(directory)
        self.tx, self.rx = channels(session, profile)
        require(not any(p.is_symlink() or p.exists() for p in (self.tx, self.rx)),
                "session mailbox already exists")
        self.exchange = Exchange(session)
        self.prefix = b""
        self.disconnect = disconnect
        self.trace = directory / "events.jsonl"

    def pump(self, stream):
        state = self.exchange
        try:
            raw = regular(self.tx, SIZE)
        except PermissionError:
            return
        except FileNotFoundError:
            require(not self.prefix, "game output disappeared")
            return
        for row in appended(self.prefix, raw):
            self.prefix += FRAME.pack(*row)
            log(stream, "game", row)
            state.game(row)
            if self.disconnect and len(state.rows) == 4:
                state.disconnect()
                log(stream, "disconnect", [])
                return
            if state.pending is not None:
                reply = state.make_response()
                replace_reply(self.tx, self.rx, self.prefix,
                              FRAME.pack(*state.last_packet), FRAME.pack(*reply))
                log(stream, "publish", reply)
                state.published(reply)

    def start(self):
        stream = self.trace.open("xb")
        try:
            seed = self.exchange.session.static
            create(self.rx, FRAME.pack(*seed))
            log(stream, "static", seed)
        except BaseException:
            stream.close()
            raise
        return stream


def listen(directory, profile, *, timeout=600, disconnect=False):
    require(math.isfinite(timeout) and 0 < timeout <= 3600, "timeout must be in (0, 3600]")
    responder = Responder(directory, profile, disconnect=disconnect)
    state = responder.exchange
    with responder.start() as stream:
        end = time.monotonic() + timeout
        print("READY", state.session.ai, "seat", state.session.seat, flush=True)
        while not state.complete:
            if time.monotonic() >= end:
                raise TimeoutError(f"wall-clock deadline at {len(state.rows)} frames")
            responder.pump(stream)
            if state.disconnected:
                return dict(status="STOPPED_AFTER_ACK_1", run=state.session.run,
                            seat=state.session.seat, native_verified=False)
            if not state.complete:
                time.sleep(.04)
    return collect(directory, profile)
