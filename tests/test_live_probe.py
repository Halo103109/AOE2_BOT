"""No game, credentials or internet. Exercise private temporary directories only."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from live_probe.__main__ import main, pack
from live_probe.files import (channels, collect, inspect_bundle, prepare, regular, replay,
                              replace_reply, scripts, verify)
from live_probe.protocol import (ACK, DEADLINE, FRAME, HEAD, REJECT, REQUEST, SIZE, TAIL,
                                 TIMEOUT, Exchange, Session, appended)
from live_probe.responder import Responder, listen


def event(s, q, born, kind=REQUEST, value=0, *, elapsed=0):
    return (HEAD, s.run, s.seat, q, born, born + elapsed, kind, value, TAIL)


def fake_peer(responder, stream, *, split=False):
    """Game side of just the file protocol. Actual interpreted scripts have a separate suite."""
    s = responder.exchange.session
    clock = 3

    def emit(row):
        raw = FRAME.pack(*row)
        cut = 13 if split else len(raw)
        with responder.tx.open("ab") as out:
            out.write(raw[:cut])
        stopped = responder.exchange.disconnected
        if not stopped:
            responder.pump(stream)
        if cut < len(raw):
            with responder.tx.open("ab") as out:
                out.write(raw[cut:])
            if not stopped:
                responder.pump(stream)

    for q in range(11):
        emit(event(s, q, clock))
        packet = FRAME.unpack(responder.rx.read_bytes())
        reason = 6 if responder.exchange.disconnected else REJECT.get(q)
        elapsed = DEADLINE if reason else 1
        emit(event(s, q, clock, TIMEOUT if reason else ACK,
                   reason if reason else packet[7], elapsed=elapsed))
        clock += elapsed + 1


class Files(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.bundle = Path(root.name) / "probe"
        self.profile = Path(root.name) / "profile"
        self.profile.mkdir()
        self.session = prepare(self.bundle, 2)
        self.tx, self.rx = channels(self.session, self.profile)

    def run_peer(self, *, disconnect=False, split=False):
        responder = Responder(self.bundle, self.profile, disconnect=disconnect)
        with responder.start() as stream:
            fake_peer(responder, stream, split=split)
        return collect(self.bundle, self.profile)

    def test_portable_app_only_contains_protocol_and_can_prepare_offline(self):
        app = self.bundle.parent / "probe.pyz"
        twin = self.bundle.parent / "twin.pyz"
        pack(app)
        original = zipfile.ZipInfo

        class WindowsMember(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.create_system = 0

        with patch("zipfile.ZipInfo", WindowsMember):
            pack(twin)
        self.assertEqual(app.read_bytes(), twin.read_bytes())
        with self.assertRaises(FileExistsError):
            pack(app)
        with zipfile.ZipFile(app) as archive:
            self.assertEqual(len(archive.namelist()), 8)
            self.assertEqual({item.create_system for item in archive.infolist()}, {3})
            self.assertTrue(all(p.endswith((".py", ".in")) for p in archive.namelist()))
            self.assertNotIn("live_probe/shadow.py", archive.namelist())
            self.assertNotIn("live_probe/advisor.py", archive.namelist())
        test = self.bundle.parent / "portable"
        command = [sys.executable, "-I", "-B", str(app)]
        result = subprocess.run(command + ["prepare", str(test), "--seat", "8"],
                                capture_output=True, text=True, check=True, timeout=10)
        self.assertEqual(json.loads(result.stdout)["seat"], 8)
        self.assertEqual(inspect_bundle(test).seat, 8)
        self.run_peer()
        result = subprocess.run(command + ["verify", str(self.bundle)],
                                capture_output=True, text=True, check=True, timeout=10)
        self.assertEqual(json.loads(result.stdout), verify(self.bundle))

    def test_complete_and_read_only_replay(self):
        report = self.run_peer(split=True)
        self.assertEqual((report["dynamic"], report["timeouts"], report["last_game_s"]), (5, 5, 49))
        self.assertEqual(report["status"], "FILE_LOG_ONLY")
        self.assertFalse(report["native_verified"] or report["model_called"])
        self.assertEqual(self.tx.stat().st_size, 792)
        self.assertEqual(self.rx.stat().st_size, 36)
        self.assertEqual(verify(self.bundle), report)
        self.assertEqual(collect(self.bundle, self.profile), report)

    def test_every_byte_split_preserves_exactly_once_decoding(self):
        self.run_peer()
        data = self.tx.read_bytes()
        expected = list(FRAME.iter_unpack(data))
        for cut in range(SIZE + 1):
            rows = list(appended(b"", data[:cut]))
            self.assertEqual(len(rows), cut // FRAME.size)
            prefix = b"".join(FRAME.pack(*r) for r in rows)
            self.assertEqual(rows + list(appended(prefix, data)), expected)

    def test_disconnect_requires_real_progress_after_exit(self):
        report = self.run_peer(disconnect=True)
        self.assertEqual((report["dynamic"], report["timeouts"]), (1, 9))
        self.assertEqual(report["status"], "DISCONNECT_LOG_ONLY")
        file = self.bundle / "game.bin"
        file.write_bytes(file.read_bytes()[:4 * FRAME.size])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.bundle)

    def test_rejects_mismatched_archives(self):
        self.run_peer()
        for name in ("game.bin", "reply.bin", "session.json", "events.jsonl"):
            path = self.bundle / name
            raw = path.read_bytes()
            for bad in (raw[:-1], raw + b"0", bytes([raw[0] ^ 1]) + raw[1:]):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    path.write_bytes(bad)
                    verify(self.bundle)
            path.write_bytes(raw)

    def test_tampered_journal_and_stale_publication(self):
        self.run_peer()
        raw = (self.bundle / "events.jsonl").read_bytes()
        entries = [json.loads(row) for row in raw.splitlines()]
        self.assertEqual(len(entries), 31)
        for op in ("missing", "extra", "swap", "reversal", "wrong_seat", "late", "echo", "boolean"):
            rows = json.loads(json.dumps(entries))
            if op == "missing":
                del rows[4]
            elif op == "extra":
                rows.insert(5, rows[4])
            elif op == "swap":
                rows[4], rows[3] = rows[3], rows[4]
            elif op == "reversal":
                rows[4][0] = rows[3][0] - 1
            elif op == "wrong_seat":
                rows[4][2][2] = 7
            elif op == "late":
                rows[5][2][5] = rows[5][2][4] + DEADLINE
            elif op == "echo":
                rows[4][2][5] += 1
            elif op == "boolean":
                rows[4][2][3] = True
            with self.subTest(op=op), self.assertRaises(ValueError):
                replay(self.session, b"".join((json.dumps(r) + "\n").encode() for r in rows))

    def test_bundle_modified_and_extraneous_files(self):
        mod = self.bundle / self.session.ai
        extra = mod / "extra.per"
        extra.write_text("")
        with self.assertRaisesRegex(ValueError, "unexpected mod"):
            inspect_bundle(self.bundle)
        extra.unlink()
        next(mod.rglob("*.xs")).write_text("")
        with self.assertRaisesRegex(ValueError, "script mismatch"):
            inspect_bundle(self.bundle)

    def test_single_use_and_no_overwrite(self):
        old = b"pre-existing log"
        for path in (self.tx, self.rx):
            path.write_bytes(old)
            with self.assertRaisesRegex(ValueError, "already exists"):
                Responder(self.bundle, self.profile)
            self.assertEqual(path.read_bytes(), old)
            path.unlink()
        with self.assertRaises(FileExistsError):
            prepare(self.bundle, 2)
        self.run_peer()
        with self.assertRaises(ValueError):
            Responder(self.bundle, self.profile)

    def test_linked_output_and_wrong_size(self):
        dst = self.bundle / "foreign"
        dst.write_bytes(b"unrelated data")
        try:
            self.tx.symlink_to(dst)
        except OSError:
            self.skipTest("cannot create a symbolic link here")
        with self.assertRaises(ValueError):
            Responder(self.bundle, self.profile)
        with self.assertRaises(ValueError):
            regular(self.tx, SIZE)
        self.assertEqual(dst.read_bytes(), b"unrelated data")

    def test_pump_rejects_prefix_change_missing_oversize(self):
        responder = Responder(self.bundle, self.profile)
        with responder.start() as stream:
            first = FRAME.pack(*event(self.session, 0, 3))
            self.tx.write_bytes(first)
            responder.pump(stream)
            for data in (b"", first[:-1], first + bytes(SIZE), first[::-1]):
                self.tx.write_bytes(data)
                with self.assertRaises(ValueError):
                    responder.pump(stream)
            self.tx.unlink()
            with self.assertRaisesRegex(ValueError, "disappeared"):
                responder.pump(stream)

    def test_mailbox_changed_or_request_advanced(self):
        self.rx.write_bytes(b"old")
        self.tx.write_bytes(b"one")
        with self.assertRaisesRegex(ValueError, "writer"):
            replace_reply(self.tx, self.rx, b"one", b"different", b"new")
        with self.assertRaisesRegex(ValueError, "advanced"):
            replace_reply(self.tx, self.rx, b"old request", b"old", b"new")
        self.assertEqual(self.rx.read_bytes(), b"old")
        self.assertEqual(len(list(self.profile.iterdir())), 2)

    def test_sharing_failure_is_bounded(self):
        self.rx.write_bytes(b"old")
        self.tx.write_bytes(b"one")
        with patch("live_probe.files.os.replace", side_effect=PermissionError) as replace, \
                patch("live_probe.files.time.sleep"), self.assertRaises(PermissionError):
            replace_reply(self.tx, self.rx, b"one", b"old", b"new")
        self.assertEqual(replace.call_count, 8)
        self.assertEqual(self.rx.read_bytes(), b"old")
        self.assertEqual(len(list(self.profile.iterdir())), 2)

    def test_cli_and_deadline(self):
        for duration in (float("nan"), float("inf"), 0, -2, 3601):
            with self.assertRaises(ValueError):
                listen(self.bundle, self.profile, timeout=duration)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            code = main(["listen", str(self.bundle), "--profile", str(self.profile), "--timeout", ".01"])
        self.assertEqual(code, 2)
        self.assertIn("deadline", err.getvalue())
        with self.assertRaises(FileNotFoundError):
            verify(self.bundle)


class Protocol(unittest.TestCase):
    def test_scripts_no_control_or_unresolved_markers(self):
        for p in range(1, 9):
            s = Session(9_999_999, p)
            payloads = scripts(s)
            self.assertEqual(len(payloads), 3)
            per = next(raw for path, raw in payloads.items() if path.endswith(".per"))
            self.assertEqual(per.count(b"(defrule"), 4)
            self.assertNotIn(b"@", per)
            self.assertNotIn(b"\n", per.replace(b"\r\n", b""))
            self.assertIn(f"100 c:== {p})".encode(), per)

    def test_invalid_session_and_same_second(self):
        for run, seat in ((True, 1), (999999, 1), (10000000, 1), (1000000, True),
                          (1000000, 0), (1000000, 9)):
            with self.assertRaises(ValueError):
                Session(run, seat)
        s = Session(1000000, 1)
        e = Exchange(s)
        e.game(event(s, 0, 3))
        for row in (event(s, 0, 3, ACK, 43), event(s, 0, 3, ACK, 43, elapsed=6),
                    event(s, 0, 4, ACK, 43, elapsed=1), event(s, 1, 3, ACK, 43, elapsed=1)):
            with self.assertRaises(ValueError):
                e.game(row)

    def test_response_strictly_after_request_and_unique(self):
        s = Session(1000000, 1)
        e = Exchange(s)
        with self.assertRaises(ValueError):
            e.make_response()
        e.game(event(s, 0, 3))
        e.game(event(s, 0, 3, ACK, 43, elapsed=1))
        e.game(event(s, 1, 5))
        for t in (True, 999, 32000):
            with self.assertRaises(ValueError):
                e.response(t)
        with self.assertRaises(ValueError):
            e.game(event(s, 1, 5, ACK, 1000, elapsed=1))
        e.published(e.response(1000))
        e.game(event(s, 1, 5, ACK, 1000, elapsed=1))
        e.game(event(s, 2, 7))
        with patch("live_probe.protocol.secrets.randbelow", return_value=0), self.assertRaises(ValueError):
            e.make_response()
        with self.assertRaises(ValueError):
            e.response(1000)
