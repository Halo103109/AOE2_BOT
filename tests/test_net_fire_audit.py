"""Synthetic unit tests for tools.net_fire_audit."""

from __future__ import annotations

import copy
import struct
import unittest

from tools import net_decode, net_dual_wire, net_fire_vector, net_fire_wire, net_wire
from tools.net_fire_audit import summarize

# y2 = x[7] + 10, y3 = 2 * relu(5 - x[9]) + x[7] + 10 (band <= 4 => y3 > y2).
MODEL = {
    "w1": [[0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]],
    "b1": [5, 0], "w2": [[1, 1], [-1, 2], [0, 1], [2, 1]], "b2": [1, -2, 10, 10],
}
PROBE = [8, 0, 0, 0, 8, 0, 0, 4, 8, 5, 1, 2]
PROBE_SCORES = net_decode.score(MODEL, PROBE)
KEYS = ("seat", "calls", "failed", "drift", "advised", "groups", "checked",
        "timers", "both", "only_model", "only_native", "diagnostics")


def _f(kind: int, **kw: object) -> dict[str, object]:
    r: dict[str, object] = {
        "seat": 1, "seconds": 0, "kind": kind, "serial": -1 if kind == 0 else 1,
        "group": -1 if kind == 0 else 0, "n": 4, "majority": 4, "unit": 448, "upgrade": 448,
        "fort": 109, "reach": 600, "distance": 600, "crew": 1, "total": 3, "army": 1, "mode": 0,
        "ack": 2 if kind in (0, 1) else -1, "scans": 0, "matched": 0, "scored": 0, "applied": 0, "retreated": 0,
    }
    r.update(kw)
    if "x" not in r:
        r["x"] = list(PROBE) if kind == 0 else (
            list(net_fire_vector.derive(r) or PROBE) if kind == 1 and r["ack"] == 2 else [-1] * 12
        )
    if "scores" not in r:
        r["scores"] = net_decode.score(MODEL, r["x"]) if kind in (0, 1) and r["ack"] == 2 else [-1] * 4
    return r


def _pack(frames: list[dict[str, object]]) -> bytes:
    dual = struct.pack(
        "<33i", net_wire.HEAD, 1, 2, 3, -1, 2, *([-1] * 22), 0, 0, 0, 0, net_wire.TAIL,
    ) + struct.pack("<34i", net_dual_wire.HEAD, *range(12), -5, 0, 5, 9, 2, *range(15), net_dual_wire.TAIL)
    return dual + b"".join(struct.pack(
        "<40i", net_fire_wire.HEAD, r["seat"], r["seconds"], r["kind"], r["serial"], r["group"],
        r["n"], r["majority"], r["unit"], r["upgrade"], r["fort"], r["reach"], r["distance"],
        r["crew"], r["total"], r["army"], r["mode"], r["ack"], *r["x"], *r["scores"],
        r["scans"], r["matched"], r["scored"], r["applied"], r["retreated"], net_fire_wire.TAIL,
    ) for r in frames)


class TestNetFireAudit(unittest.TestCase):
    def test_wire_integration_and_validation(self) -> None:
        self.assertEqual(summarize([], MODEL, tuple(PROBE)), [])
        for bad in ("bad", b"", {}, None, 1):
            with self.assertRaises(TypeError):
                summarize(bad, MODEL, PROBE)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            summarize(["x"], MODEL, PROBE)  # type: ignore[list-item]
        for bad_probe in (PROBE[:-1], [-1, *PROBE[1:]], [True, *PROBE[1:]], None):
            with self.assertRaises(ValueError):
                summarize([], MODEL, bad_probe)  # type: ignore[arg-type]
        frames = [
            _f(0, seat=2, seconds=3),
            _f(1, seat=2, seconds=40, serial=1, group=0, distance=450, scans=1, matched=1, scored=1),
            _f(2, seat=2, seconds=40, serial=1, group=0, scans=1, matched=1, scored=1, applied=1),
            _f(3, seat=2, seconds=41, serial=1, group=0, scans=1, matched=1, scored=1, applied=1, retreated=1),
            _f(4, seat=2, seconds=60, serial=1, group=-1, scans=1, matched=1, scored=1, applied=1, retreated=1),
        ]
        _, unpacked = net_fire_wire.split(_pack(frames))
        snap = copy.deepcopy(unpacked)
        got = summarize(unpacked, MODEL, PROBE)
        self.assertEqual(unpacked, snap)
        self.assertEqual(tuple(got[0].keys()), KEYS)
        self.assertEqual(got, [{"seat": 2, "calls": 1, "failed": 0, "drift": 0, "advised": 1, "groups": 1,
                                "checked": 1, "timers": 1, "both": 1, "only_model": 0, "only_native": 0, "diagnostics": 1}])

    def test_interleaved_seats_multiple_probes_and_outcomes(self) -> None:
        c = lambda s, m, sc, a, rt: {"scans": s, "matched": m, "scored": sc, "applied": a, "retreated": rt}
        records = [
            _f(0, seat=1, seconds=3, serial=0), _f(0, seat=4, seconds=2, serial=-1),
            _f(1, seat=1, seconds=30, serial=1, group=0, fort=109, reach=600, distance=650, **c(1, 1, 1, 0, 0)),
            _f(1, seat=1, seconds=30, serial=1, group=0, fort=79, reach=800, distance=650, **c(1, 2, 2, 0, 0)),
            _f(1, seat=4, seconds=25, serial=1, group=0, ack=0, **c(1, 0, 0, 0, 0)),
            _f(1, seat=4, seconds=26, serial=1, group=0, x=[8, 0, 0, 0, 0, 8, 0, 4, 8, 2, 1, 2], **c(1, 1, 1, 0, 0)),
            _f(2, seat=1, seconds=31, serial=1, group=0, **c(1, 2, 2, 1, 0)),
            _f(3, seat=1, seconds=31, serial=1, group=0, **c(1, 2, 2, 1, 1)),
            _f(2, seat=4, seconds=27, serial=1, group=0, **c(1, 1, 1, 1, 0)),
            _f(2, seat=4, seconds=27, serial=1, group=0, **c(1, 1, 1, 1, 0)),
            _f(3, seat=4, seconds=28, serial=1, group=0, **c(1, 1, 1, 1, 1)),
            _f(1, seat=1, seconds=50, serial=2, group=0, fort=109, reach=600, distance=450, **c(2, 3, 3, 1, 1)),
            _f(1, seat=1, seconds=50, serial=2, group=0, fort=82, reach=800, distance=650, **c(2, 4, 4, 1, 1)),
            _f(2, seat=1, seconds=51, serial=2, group=0, **c(2, 4, 4, 2, 1)),
            _f(1, seat=1, seconds=70, serial=3, group=1, fort=109, reach=600, crew=0, distance=450, **c(3, 5, 5, 2, 1)),
            _f(2, seat=1, seconds=70, serial=3, group=1, **c(3, 5, 5, 3, 1)),
            _f(3, seat=1, seconds=71, serial=3, group=1, **c(3, 5, 5, 3, 2)),
            _f(1, seat=1, seconds=80, serial=4, group=0, fort=79, reach=800, distance=650, **c(4, 6, 6, 3, 2)),
            _f(1, seat=1, seconds=90, serial=5, group=0, fort=79, reach=800, distance=900, **c(5, 7, 7, 3, 2)),
            _f(2, seat=1, seconds=91, serial=5, group=0, **c(5, 7, 7, 4, 2)),
            _f(4, seat=1, seconds=95, serial=5, group=-1, **c(5, 7, 7, 4, 2)),
            _f(1, seat=4, seconds=60, serial=2, group=0, mode=2, x=[0] * 12, **c(2, 2, 2, 1, 1)),
            _f(1, seat=4, seconds=60, serial=2, group=0, fort=79, reach=800, crew=0, distance=650, **c(2, 3, 3, 1, 1)),
            _f(3, seat=4, seconds=61, serial=2, group=0, **c(2, 3, 3, 1, 2)),
            _f(0, seat=1, seconds=0, serial=-1), _f(4, seat=1, seconds=10, serial=0, group=-1),
        ]
        self.assertEqual(summarize(records, MODEL, PROBE), [
            {"seat": 1, "calls": 7, "failed": 0, "drift": 0, "advised": 4, "groups": 5,
             "checked": 4, "timers": 2, "both": 1, "only_model": 1, "only_native": 1, "diagnostics": 1},
            {"seat": 4, "calls": 4, "failed": 1, "drift": 2, "advised": 1, "groups": 1,
             "checked": 1, "timers": 2, "both": 1, "only_model": 0, "only_native": 1, "diagnostics": 0},
            {"seat": 1, "calls": 0, "failed": 0, "drift": 0, "advised": 0, "groups": 0,
             "checked": 0, "timers": 0, "both": 0, "only_model": 0, "only_native": 0, "diagnostics": 1},
        ])

    def test_rejections(self) -> None:
        p = _f(0, seconds=10, serial=1, scans=1, matched=1, scored=1, applied=1, retreated=1)
        hi = {"seconds": 20, "serial": 2, "scans": 2, "matched": 2, "scored": 2, "applied": 2, "retreated": 2}
        c = _f(1, group=0, **hi)
        bad = [
            [_f(0, ack=1)], [_f(0, x=[0] * 12)], [_f(0, scores=[PROBE_SCORES[0] + 1, *PROBE_SCORES[1:]])],
            [_f(1)], [_f(2)], [_f(3)], [_f(4)], *([p, c, _f(4, **{**hi, k: hi[k] - 1})] for k in hi),
            [p, _f(1, **hi, scores=[c["scores"][0] + 1, *c["scores"][1:]])],
            [p, _f(1, **hi, x=[-1] * 12, scores=[0, 0, 0, 0])],
            [p, _f(2, seconds=20, serial=1, group=0, scans=1, matched=1, scored=1, applied=1, retreated=1)],
            [p, _f(3, seconds=20, serial=1, group=0, scans=1, matched=1, scored=1, applied=1, retreated=1)],
            [p, c, _f(2, **hi, group=1)], [p, c, _f(3, **{**hi, "serial": 3}, group=0)],
            [p, c, _f(0, seconds=0, serial=0), _f(2, seconds=5, serial=2, group=0)],
            [p, c, _f(0, seat=2, seconds=0, serial=0), _f(3, seat=2, seconds=20, serial=2, group=0)],
            [_f(0, seat=9)], [_f(0, seconds=-1)], [_f(5)], [_f(0, ack=True)],
            [{k: v for k, v in p.items() if k != "scans"}],
        ]
        for idx, seq in enumerate(bad):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                summarize(seq, MODEL, PROBE)


if __name__ == "__main__":
    unittest.main()
