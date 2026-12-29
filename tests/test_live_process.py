"""Exercise the zipapp over real files, with a synthetic peer, never the game."""
from __future__ import annotations

import json
import os
from pathlib import Path
from struct import Struct
import subprocess
import sys
import tempfile
import time
import unittest

from live_probe.__main__ import pack
from live_probe.files import replace_reply


FRAME = Struct("<9i")


class ProcessTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="abp-peer-")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def exchange(self, seat, disconnect):
        app = self.root / "probe.pyz"
        pack(app)
        bundle = self.root / "probe"
        folder = self.root / "profile"
        folder.mkdir()
        command = [sys.executable, "-I", "-S", "-B", str(app)]
        opts = dict(text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

        def check(*args):
            p = subprocess.run(command + list(args), timeout=10, capture_output=True, **opts)
            self.assertEqual(p.returncode, 0, p.stderr)
            return json.loads(p.stdout)

        data = check("prepare", str(bundle), "--seat", str(seat))
        run = data["run"]
        tx = folder / f"ABP{run}.xsdat"
        rx = folder / f"ABR{run}.xsdat"
        mode = ["--disconnect"] if disconnect else []
        args = ["listen", str(bundle), "--profile", str(folder), "--timeout", "20"] + mode
        proc = subprocess.Popen(command + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **opts)
        previous = b""
        seen = set()

        def read_change():
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                self.assertIsNone(proc.poll(), "unexpected responder exit")
                try:
                    raw = rx.read_bytes()
                except (FileNotFoundError, PermissionError):
                    raw = b""
                if raw and raw != previous:
                    self.assertEqual(len(raw), FRAME.size)
                    return raw
                time.sleep(.008)
            self.fail("no new response")

        def emit(kind, value, elapsed):
            raw = FRAME.pack(21601, run, seat, q, born, born + elapsed, kind, value, 21602)
            with tx.open("ab" if tx.exists() else "xb") as stream:
                # The first dynamic answer must not appear before a whole request.
                if q == 1 and kind == 1:
                    stream.write(raw[:13])
                    stream.flush()
                    os.fsync(stream.fileno())
                    time.sleep(.10)
                    self.assertEqual(rx.read_bytes(), previous)
                    raw = raw[13:]
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())

        def finish():
            out, err = proc.communicate(timeout=6)
            self.assertEqual(proc.returncode, 0, err)
            lines = out.splitlines()
            self.assertEqual(lines[0], f"READY ABP{run} seat {seat}")
            self.assertEqual(len(lines), 2)
            return json.loads(lines[1])

        try:
            previous = read_change()
            self.assertEqual(FRAME.unpack(previous), (21601, run, seat, 0, 0, 43, 2, 43, 21602))
            born = 3
            starts = {}
            for q in range(11):
                starts[q] = born
                emit(1, 0, 0)
                stopped = disconnect and q >= 2
                if not stopped and q in (1, 2, 3, 4, 5, 7, 8, 10):
                    previous = read_change()
                    token = FRAME.unpack(previous)[7]
                    index = 6 if q == 7 else q
                    target = seat % 8 + 1 if q == 4 else seat
                    self.assertTrue(1000 <= token <= 31999 and token not in seen)
                    seen.add(token)
                    self.assertEqual(FRAME.unpack(previous),
                                     (21601, run + (q == 5), target, index, starts[index],
                                      token, 2, token, 21602))
                else:
                    self.assertEqual(rx.read_bytes(), previous)
                _, game, player, seq, stamp, _, _, token, _ = FRAME.unpack(previous)
                reason = (4 if game != run else 5 if player != seat else 6 if seq != q
                          else 7 if stamp != (born if q else 0) else 0)
                self.assertEqual(reason, 6 if stopped else {4: 5, 5: 4, 6: 4, 7: 6, 9: 6}.get(q, 0))
                delay = 6 if reason else 1
                emit(4 if reason else 3, reason or token, delay)
                if q == 1 and disconnect:
                    self.assertEqual(finish()["status"], "STOPPED_AFTER_ACK_1")
                    self.assertEqual(proc.poll(), 0)
                born += delay + 1
            if not disconnect:
                live = finish()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=6)
            proc.stdout.close()
            proc.stderr.close()

        report = check("collect", str(bundle), "--profile", str(folder))
        if not disconnect:
            self.assertEqual(report, live)
        self.assertEqual(report, check("verify", str(bundle)))
        self.assertEqual(report["seat"], seat)
        self.assertEqual(report["status"], "DISCONNECT_LOG_ONLY" if disconnect else "FILE_LOG_ONLY")
        self.assertEqual((report["dynamic"], report["timeouts"]), (1, 9) if disconnect else (5, 5))
        self.assertEqual((report["static"], report["frames"], tx.stat().st_size), (1, 22, 792))
        self.assertFalse(report["native_verified"] or report["model_called"] or report["commands"])
        return report

    def test_first_seat(self):
        self.exchange(1, False)

    def test_eighth_seat(self):
        self.exchange(8, False)

    def test_disconnect(self):
        self.exchange(2, True)

    def test_held_reader_then_closed_reader(self):
        tx, rx = self.root / "request", self.root / "reply"
        tx.write_bytes(b"one")
        rx.write_bytes(b"old")

        def replace():
            replace_reply(tx, rx, b"one", b"old", b"new")

        with rx.open("rb") as held:
            if os.name == "nt":
                with self.assertRaises(PermissionError):
                    replace()
                self.assertEqual(rx.read_bytes(), b"old")
            else:
                replace()
                self.assertEqual(rx.read_bytes(), b"new")
            self.assertEqual(held.read(), b"old")
            self.assertCountEqual(self.root.iterdir(), [tx, rx])
        if os.name == "nt":
            replace()
        self.assertEqual(rx.read_bytes(), b"new")
        self.assertCountEqual(self.root.iterdir(), [tx, rx])
