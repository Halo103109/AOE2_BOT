"""One outstanding request, one local reply file, no orders or network."""
from __future__ import annotations

from dataclasses import dataclass
import secrets
import struct


FRAME = struct.Struct("<9i")
HEAD, TAIL = 21601, 21602
REQUEST, REPLY, ACK, TIMEOUT = 1, 2, 3, 4
DEADLINE = 6
REJECT = {4: 5, 5: 4, 6: 4, 7: 6, 9: 6}
PUBLISH = (1, 2, 3, 4, 5, 7, 8, 10)
ROWS = 22
SIZE = ROWS * FRAME.size
SCHEMA = "ab.live-file.v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def row_of(items):
    require(isinstance(items, (tuple, list)) and len(items) == 9
            and all(type(i) is int and -(2**31) <= i < 2**31 for i in items), "bad frame")
    return tuple(items)


def appended(before, raw):
    """Only complete new frames. A partial tail remains unconsumed on this poll."""
    require(len(before) % FRAME.size == 0 and len(raw) <= SIZE and raw.startswith(before),
            "game output changed or truncated")
    end = len(raw) - len(raw) % FRAME.size
    return FRAME.iter_unpack(raw[len(before):end])


@dataclass(frozen=True)
class Session:
    run: int
    seat: int

    def __post_init__(self):
        require(type(self.run) is int and 1_000_000 <= self.run < 10_000_000, "bad session")
        require(type(self.seat) is int and 1 <= self.seat <= 8, "bad seat")

    @property
    def ai(self):
        return f"ABP{self.run}"

    @property
    def reply(self):
        return f"ABR{self.run}"

    def packet(self, q, born, value):
        return (HEAD, self.run + (q == 5), self.seat % 8 + 1 if q == 4 else self.seat,
                q, born, value, REPLY, value, TAIL)

    @property
    def static(self):
        return self.packet(0, 0, 43)


class Exchange:
    """Validate event ordering both during a run and during read-only replay."""
    def __init__(self, session):
        self.session = session
        self.rows = []
        self.sent = {}
        self.disconnected = False
        self.pending = None
        self.last_packet = session.static

    @property
    def complete(self):
        return len(self.rows) == ROWS

    def game(self, items):
        row = row_of(items)
        require(not self.complete and self.pending is None, "unexpected game frame")
        head, run, seat, q, born, now, kind, value, tail = row
        index = len(self.rows)
        require((head, run, seat, q, tail) ==
                (HEAD, self.session.run, self.session.seat, index // 2, TAIL), "wrong frame identity")
        require(now > (self.rows[-1][5] if self.rows else 0) and now >= born >= 3,
                "non-monotonic game clock")
        if index % 2 == 0:
            require((kind, value, born) == (REQUEST, 0, now), "expected request")
            if q in PUBLISH and not self.disconnected:
                self.pending = q
        else:
            require(born == self.rows[-1][4], "request time changed")
            reason = 6 if self.disconnected else REJECT.get(q)
            if reason is not None:
                require(kind == TIMEOUT and value == reason and now - born >= DEADLINE,
                        f"expected timeout or wrong reason at {q}, got kind {kind}, value {value}")
            else:
                expected = 43 if q == 0 else self.sent[q]
                require(kind == ACK and value == expected and 0 < now - born < DEADLINE,
                        f"missing, stale or late PER acknowledgement at {q}, got kind {kind}, value {value}")
        self.rows.append(row)

    def response(self, token):
        q = self.pending
        require(q is not None, "unsolicited reply")
        require(type(token) is int and 1000 <= token <= 31999 and token not in self.sent.values(),
                "invalid or repeated token")
        # For request 7 deliberately send the now expired answer to 6.
        target = 6 if q == 7 else q
        return self.session.packet(target, self.rows[2 * target][4], token)

    def make_response(self):
        for _ in range(32):
            token = 1000 + secrets.randbelow(31000)
            if token not in self.sent.values():
                return self.response(token)
        raise ValueError("could not draw a fresh token")

    def published(self, items):
        packet = row_of(items)
        require(packet == self.response(packet[7]), "published reply does not bind the request")
        self.sent[self.pending] = packet[7]
        self.pending = None
        self.last_packet = packet

    def disconnect(self):
        require(len(self.rows) == 4 and not self.disconnected and self.pending is None,
                "disconnect only after first dynamic acknowledgement")
        self.disconnected = True

    def summary(self):
        require(self.complete and self.pending is None, "incomplete session")
        return dict(schema=SCHEMA, run=self.session.run, seat=self.session.seat,
                    status="DISCONNECT_LOG_ONLY" if self.disconnected else "FILE_LOG_ONLY",
                    frames=len(self.rows), static=1, dynamic=sum(r[6] == ACK for r in self.rows) - 1,
                    timeouts=sum(r[6] == TIMEOUT for r in self.rows), last_game_s=self.rows[-1][5],
                    native_verified=False, model_called=False, commands=0)
