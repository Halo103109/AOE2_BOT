"""Postmortem reads must never repair evidence or accept an unverified game."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from live_probe.__main__ import main
from live_probe.files import channels, diagnose, prepare, verify
from live_probe.protocol import ACK, FRAME, REQUEST, TIMEOUT
from live_probe.responder import Responder
from tests.test_live_probe import event, fake_peer


class Diagnostics(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.profile = self.root / "profile"
        self.profile.mkdir()
        self.bundle = self.root / "session"
        self.s = prepare(self.bundle, 2)
        self.tx, self.rx = channels(self.s, self.profile)
        self.journal = self.bundle / "events.jsonl"
        self.responder = Responder(self.bundle, self.profile)

    def check(self, reason, prefix, **expected):
        def snapshot():
            return {p: p.read_bytes() if p.is_file() else None for p in self.root.rglob("*")}
        old = snapshot()
        report = diagnose(self.bundle, self.profile)
        self.assertEqual(snapshot(), old)
        self.assertEqual((report["status"], report["reason"], report["verified_prefix"]),
                         ("DIAGNOSTIC_ONLY", reason, prefix))
        self.assertFalse(report["native_verified"] or report["model_called"] or report["commands"])
        for key, value in expected.items():
            self.assertEqual(report[key], value)

    def send(self, f, q, when, kind=REQUEST, value=0, delay=0):
        with self.tx.open("ab") as stream:
            stream.write(FRAME.pack(*event(self.s, q, when, kind, value, elapsed=delay)))
        self.responder.pump(f)

    def test_no_request_and_partial_bytes(self):
        self.check("NO_JOURNAL", 0)
        with self.responder.start():
            self.check("NO_GAME_REQUEST", 0)
            self.tx.write_bytes(b"x" * 13)
            self.check("PARTIAL_GAME_FRAME", 0, tail_bytes=13)
            self.rx.write_bytes(b"short")
            self.check("REPLY_MISMATCH", 0, reply_bytes=5)
        with self.assertRaises(ValueError):
            verify(self.bundle, self.profile)

    def test_cannot_open_static_file(self):
        with self.responder.start() as f:
            self.send(f, 0, 3)
            self.check("AWAITING_ACK", 1, sequence=0)
            with self.assertRaises(ValueError):
                self.send(f, 0, 3, TIMEOUT, 1, 6)
        self.check("STATIC_TIMEOUT", 1, goal109=1, sequence=0)
        with self.assertRaises(ValueError):
            verify(self.bundle, self.profile)

    def test_stale_dynamic_file_and_cli(self):
        with self.responder.start() as f:
            self.send(f, 0, 3)
            self.send(f, 0, 3, ACK, 43, 1)
            self.check("AWAITING_REQUEST", 2, sequence=1)
            self.send(f, 1, 5)
            with self.assertRaises(ValueError):
                self.send(f, 1, 5, TIMEOUT, 6, 6)
        self.check("DYNAMIC_TIMEOUT", 3, goal109=6, sequence=1)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["diagnose", str(self.bundle), "--profile", str(self.profile)]), 0)
        self.assertEqual(json.loads(out.getvalue()), diagnose(self.bundle, self.profile))
        self.assertFalse((self.bundle / "game.bin").exists())

    def test_unauthorized_ack_and_torn_trace(self):
        with self.responder.start() as f:
            self.send(f, 0, 3)
            with self.assertRaises(ValueError):
                self.send(f, 0, 3, ACK, 44, 1)
        self.check("UNEXPECTED_ACK", 1, sequence=0)
        raw = self.journal.read_bytes()
        self.journal.write_bytes(raw[:-1])
        self.check("PARTIAL_JOURNAL", 1)
        self.journal.write_bytes(raw.splitlines(keepends=True)[0] + b"broken\n")
        self.check("JOURNAL_MISMATCH", 0)
        self.journal.write_bytes(raw.splitlines(keepends=True)[0] * 32)
        self.check("JOURNAL_LIMIT", 0)

    def test_interrupted_publisher_and_mismatched_game(self):
        with self.responder.start() as f:
            self.send(f, 0, 3)
            self.send(f, 0, 3, ACK, 43, 1)
            self.send(f, 1, 5)
        lines = self.journal.read_bytes().splitlines(keepends=True)
        self.journal.write_bytes(b"".join(lines[:-1]))
        self.rx.write_bytes(FRAME.pack(*self.s.static))
        self.check("PUBLISH_INCOMPLETE", 3, sequence=1)
        self.journal.write_bytes(b"".join(lines[:-2]))
        self.check("UNJOURNALED_FRAME", 2)
        self.tx.write_bytes(self.tx.read_bytes()[FRAME.size:])
        self.check("GAME_TRACE_MISMATCH", 0)

    def test_disconnected_requires_followup_and_consistent_game(self):
        r = Responder(self.bundle, self.profile, disconnect=True)
        with r.start() as stream:
            fake_peer(r, stream)
        self.check("FILE_PAIR_CONSISTENT", 22)
        raw = self.tx.read_bytes()
        self.tx.write_bytes(raw[:4 * FRAME.size])
        self.check("DISCONNECT_INCOMPLETE", 4)
        last = list(FRAME.unpack(raw[-FRAME.size:]))
        last[2] = 4
        self.tx.write_bytes(raw[:-FRAME.size] + FRAME.pack(*last))
        self.check("FRAME_IDENTITY", 21)

    def test_complete_journal_does_not_prove_native(self):
        with self.responder.start() as f:
            fake_peer(self.responder, f)
        self.check("FILE_PAIR_CONSISTENT", 22)
        lines = self.journal.read_bytes().splitlines(keepends=True)
        bad = json.loads(lines[2])
        bad[0] = 0
        lines[2] = json.dumps(bad).encode("ascii") + b"\n"
        self.journal.write_bytes(b"".join(lines))
        self.check("JOURNAL_MISMATCH", 1)
