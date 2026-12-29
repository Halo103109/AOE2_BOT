"""Optional integration against SIM 4628b3e's PER/XS interpreter, never a match.

The file-reading functions only exist on the fixture. No claim of DE equivalence.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from sim.per import xs_host
from sim.per.host import inspect, read_package
from sim.per.host_vm import Machine

from live_probe.files import channels, collect, prepare, verify
from live_probe.protocol import ACK, FRAME, PUBLISH, REQUEST, SIZE, TIMEOUT
from live_probe.responder import Responder


class Peer:
    def __init__(self, bundle, profile, session, *, seat=None):
        self.session = session
        self.tx, self.rx = channels(session, profile)
        root = bundle / session.ai / "resources" / "_common"
        program = read_package(root, "ai/" + session.ai + ".per", per_root="ai", xs_root="xs")
        self.coverage = inspect(program)
        self.vm = Machine(program, seat=seat or session.seat)
        self.exported = 0

    def scan(self, second):
        # The real SIM interpreter drives PER, goal copying, clocks, XS control flow,
        # variables, integer writes, context changes and the output log. Supply only
        # the absent input mailbox functions and DE's documented success booleans.
        native = xs_host._Call.builtin
        peer = self

        def mailbox(call, name, args):
            if name in ("xsOpenFile", "xsGetFileSize", "xsReadInt"):
                if call.context != peer.session.seat:
                    raise AssertionError("wrong file owner")
                if name == "xsOpenFile":
                    if call.open or tuple(args) != (peer.session.reply,):
                        raise AssertionError("incorrect mailbox")
                    if not peer.rx.exists():
                        return False
                    call.payload = peer.rx.read_bytes()
                    call.pointer = 0
                    call.open = True
                    return True
                if args or not call.open or not hasattr(call, "payload"):
                    raise AssertionError("invalid read")
                if name == "xsGetFileSize":
                    return len(call.payload)
                call.pointer += 4
                return struct.unpack_from("<i", call.payload, call.pointer - 4)[0]
            if name == "xsCloseFile" and call.context != -1:
                raise AssertionError("context not reset")
            result = native(call, name, args)
            if name in ("xsWriteInt", "xsCloseFile") and result is None:
                return True
            return result

        with patch.object(xs_host._Call, "builtin", mailbox):
            self.vm.scan(second * 1000)
        buf = self.vm.state.xs.log
        delta = bytes(buf[self.exported:])
        if delta:
            with self.tx.open("ab") as f:
                f.write(delta)
            self.exported = len(buf)
        return list(FRAME.iter_unpack(delta))


class Interpreted(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.profile = self.root / "profile"
        self.profile.mkdir()

    def new(self, name, seat=2, override=None):
        bundle = self.root / name
        s = prepare(bundle, seat)
        return bundle, Peer(bundle, self.profile, s, seat=override)

    def test_all_seats_clocks_and_no_duplicate_scans(self):
        for seat in range(1, 9):
            for initial in (0, -1):
                for step in (1, 2):
                    with self.subTest(seat=seat, initial=initial, step=step):
                        bundle, peer = self.new(f"s{seat}-{initial}-{step}", seat)
                        self.assertEqual(peer.coverage["rules"], 4)
                        self.assertEqual({g["reason"] for g in peer.coverage["gaps"]},
                                         {"unsupported XS call"})
                        peer.vm.state.goals.update({n: initial for n in range(100, 113)})
                        responder = Responder(bundle, self.profile)
                        with responder.start() as stream:
                            for second in range(0, 150, step):
                                peer.scan(second)
                                self.assertEqual(peer.scan(second), [])
                                responder.pump(stream)
                        self.assertEqual(peer.vm.state.goals[111], 0)
                        self.assertEqual(peer.exported, SIZE)
                        report = collect(bundle, self.profile)
                        self.assertEqual((report["dynamic"], report["timeouts"]), (5, 5))
                        self.assertFalse(report["native_verified"])

    def test_late_and_damaged_mailboxes_do_not_ack(self):
        for fault in ("absent", "stale", "short", "long", "mismatch", "deadline"):
            with self.subTest(fault=fault):
                bundle, peer = self.new(fault)
                responder = Responder(bundle, self.profile)
                with responder.start() as stream:
                    for t in range(6):
                        peer.scan(t)
                        responder.pump(stream)
                    original = peer.rx.read_bytes()
                    forged = list(FRAME.unpack(original))
                    forged[5] = -1
                    bad = {"short": original[:-1], "long": original + b"x",
                           "mismatch": FRAME.pack(*forged)}
                    if fault in bad:
                        peer.rx.write_bytes(bad[fault])
                    elif fault == "absent":
                        peer.rx.unlink()
                    else:
                        peer.rx.write_bytes(FRAME.pack(*peer.session.static))
                    for t in range(6, 12):
                        if fault == "deadline" and t == 11:
                            peer.rx.write_bytes(original)
                        peer.scan(t)
                    row = FRAME.unpack(peer.tx.read_bytes()[-FRAME.size:])
                    self.assertEqual((row[3], row[5], row[6]), (1, 11, TIMEOUT))
                    with self.assertRaisesRegex(ValueError, "missing, stale or late"):
                        responder.pump(stream)

    def test_wrong_seat_silent(self):
        _, peer = self.new("mismatch", seat=2, override=1)
        for t in range(20):
            self.assertEqual(peer.scan(t), [])
        self.assertFalse(peer.tx.exists())

    def test_missing_per_ack_never_confirms(self):
        _, peer = self.new("noack")
        peer.rx.write_bytes(FRAME.pack(*peer.session.static))
        peer.vm.state.disabled.add(3)
        rows = [r for t in range(15) for r in peer.scan(t)]
        self.assertNotIn(ACK, [r[6] for r in rows])
        self.assertEqual(rows[1][6], TIMEOUT)

    def test_real_responder_process_normal_and_stopped(self):
        for stop in (False, True):
            bundle, peer = self.new("stop" if stop else "complete")
            cmd = [sys.executable, "-B", "-m", "live_probe", "listen", str(bundle),
                   "--profile", str(self.profile), "--timeout", "15"]
            if stop:
                cmd.append("--disconnect")
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
                try:
                    self.assertTrue(proc.stdout.readline().startswith("READY "))
                    for second in range(120):
                        rows = peer.scan(second)
                        if not rows:
                            continue
                        row = rows[0]
                        if row[6] == REQUEST and row[3] in PUBLISH and proc.poll() is None:
                            deadline = time.monotonic() + 4
                            wanted = 6 if row[3] == 7 else row[3]
                            while FRAME.unpack(peer.rx.read_bytes())[3] != wanted:
                                if proc.poll() is not None or time.monotonic() >= deadline:
                                    self.fail("responder did not publish in time")
                                time.sleep(.005)
                        if stop and row[3] == 1 and row[6] == ACK:
                            self.assertEqual(proc.wait(timeout=4), 0)
                    stdout, stderr = proc.communicate(timeout=4)
                    self.assertEqual(proc.returncode, 0, stderr)
                    self.assertIn("STOPPED_AFTER_ACK_1" if stop else "FILE_LOG_ONLY", stdout)
                    result = collect(bundle, self.profile) if stop else verify(bundle)
                    self.assertEqual(result["dynamic"], 1 if stop else 5)
                    self.assertEqual(result["timeouts"], 9 if stop else 5)
                    self.assertEqual(peer.vm.state.goals[111], 0)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        with contextlib.suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=2)
