"""Synthetic unit tests for tools.net_dual_wire."""

from __future__ import annotations

import struct
import unittest
from unittest import mock

from tools import net_decode, net_dual_wire, net_wire
from tools.net_dual_wire import EXTRA_SIZE, FRAME_SIZE, HEAD, TAIL, audit, split

MODEL = {
    "w1": [
        [2, -1, 3, 0, -2, 1, 4, -3, 1, 2, -1, 5],
        [-3, 2, 1, 4, 0, -2, 1, 2, -4, 1, 3, -2],
    ],
    "b1": [7, -5],
    "w2": [[3, -2], [-1, 4], [2, 1], [-3, 5]],
    "b2": [11, -7, 0, 19],
}
AUX_X1 = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 13, 15]
AUX_X2 = [15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5]
RAW_EXTREME = [-2147483648, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -99999, 2147483647]


def _pack_legacy(kind: int = 2, **kw: object) -> bytes:
    d: dict[str, object] = (
        {"head": net_wire.HEAD, "tail": net_wire.TAIL, "kind": 1, "seat": 1, "seconds": 3,
         "target": -1, "ack": 2, "x": [-1] * 12, "scores": [-1] * 4, "first": -1, "win": -1,
         "old": -1, "want": -1, "changed": -1, "count": -1, "calls": 0, "changes": 0,
         "issued": 0, "issued_all": 0}
        if kind == 1 else
        {"head": net_wire.HEAD, "tail": net_wire.TAIL, "kind": kind, "seat": 1, "seconds": 120,
         "target": 2, "ack": 2, "x": [0, 1, 2, 3, 4, 5, 14, 15, 0, 8, 0, 8],
         "scores": [-100, 0, 50, 999], "first": 2, "win": 3, "old": 1, "want": 3,
         "changed": 1, "count": -1 if kind == 2 else 1, "calls": 10, "changes": 4,
         "issued": 2, "issued_all": 6}
    )
    d.update(kw)
    return struct.pack(
        "<33i", d["head"], d["kind"], d["seat"], d["seconds"], d["target"], d["ack"],
        *d["x"], *d["scores"], d["first"], d["win"], d["old"], d["want"],
        d["changed"], d["count"], d["calls"], d["changes"], d["issued"], d["issued_all"], d["tail"],
    )


def _pack_extra(
    *,
    head: int = HEAD,
    tail: int = TAIL,
    x: list[int] | None = None,
    scores: list[int] | None = None,
    ack: int = 2,
    raw: list[int] | None = None,
) -> bytes:
    x_vals = list(AUX_X1 if x is None else x)
    if scores is None:
        score_vals = net_decode.score(MODEL, x_vals) if ack == 2 else [-1, -1, -1, -1]
    else:
        score_vals = list(scores)
    raw_vals = list(range(15) if raw is None else raw)
    return struct.pack("<34i", head, *x_vals, *score_vals, ack, *raw_vals, tail)


def _pack_dual(kind: int = 2, *, legacy_kw: dict[str, object] | None = None,
               extra_kw: dict[str, object] | None = None) -> bytes:
    return _pack_legacy(kind, **(legacy_kw or {})) + _pack_extra(**(extra_kw or {}))


class TestNetDualWire(unittest.TestCase):
    def test_empty_buffer_types_and_delegation(self) -> None:
        self.assertEqual(EXTRA_SIZE, 136)
        self.assertEqual(FRAME_SIZE, 268)
        self.assertEqual(split(b""), (b"", []))
        self.assertEqual(split(b"", allow_tail=True), (b"", []))
        self.assertEqual(audit(b"", MODEL), [])
        self.assertEqual(audit(b"", MODEL, allow_tail=True), [])

        frame = _pack_dual(1)
        self.assertEqual(split(bytearray(frame)), split(memoryview(frame)))
        self.assertEqual(audit(bytearray(frame), MODEL), audit(memoryview(frame), MODEL))

        for bad in ("bad", None, 123):
            with self.assertRaises(TypeError):
                split(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                audit(bad, MODEL)  # type: ignore[arg-type]

        bad_model = {"w1": [[1]], "b1": [0], "w2": [[1]] * 4, "b2": [0] * 4}
        with self.assertRaises(ValueError):
            audit(b"", bad_model)
        with self.assertRaises(ValueError):
            audit(_pack_dual(2, extra_kw={"ack": 0}), bad_model)

        with mock.patch.object(net_dual_wire.net_wire, "decode", wraps=net_wire.decode) as spy_dec:
            split(frame)
            self.assertGreaterEqual(spy_dec.call_count, 1)
        with mock.patch.object(net_dual_wire, "split", wraps=split) as spy_split:
            audit(frame, MODEL)
            spy_split.assert_called_once_with(frame, allow_tail=False)

    def test_two_seats_order_probes_idle_acks_and_raw_passthrough(self) -> None:
        raw_idle_x = [-1, 16, 999, -2147483648, 2147483647, 0, 1, 2, 3, 4, 5, 6]
        raw_idle_s = [999999, -999999, -1, 42]
        frames_bin = [
            _pack_dual(1, legacy_kw={"seat": 1, "seconds": 3},
                       extra_kw={"x": AUX_X1, "ack": 2, "raw": RAW_EXTREME}),
            _pack_dual(1, legacy_kw={"seat": 2, "seconds": 3},
                       extra_kw={"x": raw_idle_x, "scores": raw_idle_s, "ack": -1, "raw": [-1] * 15}),
            _pack_dual(2, legacy_kw={"seat": 1, "seconds": 60, "target": 2},
                       extra_kw={"x": raw_idle_x, "scores": raw_idle_s, "ack": 0, "raw": [0] * 15}),
            _pack_dual(2, legacy_kw={"seat": 2, "seconds": 61, "target": 1},
                       extra_kw={"x": AUX_X2, "ack": 2, "raw": list(reversed(RAW_EXTREME))}),
            _pack_dual(3, legacy_kw={"seat": 2, "seconds": 61, "target": 1, "count": 1},
                       extra_kw={"x": raw_idle_x, "scores": raw_idle_s, "ack": 1, "raw": [7] * 15}),
            _pack_dual(3, legacy_kw={"seat": 1, "seconds": 65, "target": 2, "count": 0},
                       extra_kw={"x": AUX_X1, "ack": 2, "raw": [12137 + i for i in range(15)]}),
        ]
        blob = b"".join(frames_bin)
        legacy, extras = split(blob)
        self.assertIs(type(legacy), bytes)
        self.assertEqual(len(legacy), 6 * net_wire.FRAME_SIZE)
        self.assertEqual(len(extras), 6)
        for ex in extras:
            self.assertIs(type(ex), list)
            self.assertEqual(len(ex), 32)
            self.assertTrue(all(type(v) is int for v in ex))

        rows = audit(blob, MODEL)
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["frame"] for r in rows], net_wire.decode(legacy))
        self.assertEqual([r["frame"]["seat"] for r in rows], [1, 2, 1, 2, 2, 1])
        self.assertEqual([r["ack"] for r in rows], [2, -1, 0, 2, 1, 2])
        for row in rows:
            self.assertEqual(tuple(row.keys()), ("frame", "x", "scores", "ack", "raw"))
            self.assertIs(type(row["x"]), list)
            self.assertIs(type(row["scores"]), list)
            self.assertIs(type(row["raw"]), list)
            self.assertIs(type(row["ack"]), int)
            self.assertEqual((len(row["x"]), len(row["scores"]), len(row["raw"])), (12, 4, 15))

        self.assertEqual(rows[0]["scores"], net_decode.score(MODEL, AUX_X1))
        self.assertEqual(rows[0]["raw"], RAW_EXTREME)
        self.assertEqual(rows[1]["x"], raw_idle_x)
        self.assertEqual(rows[1]["scores"], raw_idle_s)
        self.assertEqual(rows[3]["scores"], net_decode.score(MODEL, AUX_X2))
        self.assertEqual(rows[3]["raw"], list(reversed(RAW_EXTREME)))
        self.assertEqual(rows[4]["x"], raw_idle_x)
        self.assertEqual(rows[5]["raw"], [12137 + i for i in range(15)])

    def test_truncation_and_allow_tail(self) -> None:
        f1 = _pack_dual(1, legacy_kw={"seat": 1})
        f2 = _pack_dual(2, legacy_kw={"seat": 2, "target": 1}, extra_kw={"x": AUX_X2})

        for cut in (1, 3, 4, 25, 131, 132, 133, 135, 136, 200, 264, 267):
            with self.subTest(strict_cut=cut):
                with self.assertRaises(ValueError):
                    split(f1 + f2[:cut])
                with self.assertRaises(ValueError):
                    audit(f1 + f2[:cut], MODEL)

        want_split = split(f1)
        want_audit = audit(f1, MODEL)
        for cut in (4, 25, 131, 132, 133, 135, 136, 200, 264, 267):
            with self.subTest(allow_cut=cut):
                self.assertEqual(split(f1 + f2[:cut], allow_tail=True), want_split)
                self.assertEqual(audit(f1 + f2[:cut], MODEL, allow_tail=True), want_audit)
                self.assertEqual(split(f2[:cut], allow_tail=True), (b"", []))
                self.assertEqual(audit(f2[:cut], MODEL, allow_tail=True), [])

        bad_tails = [
            f2[:1],
            f2[:3],
            b"\x00\x00\x00\x00",
            struct.pack("<2i", net_wire.HEAD - 1, 1),
            _pack_legacy(2, tail=net_wire.TAIL + 1),
            _pack_legacy(9) + _pack_extra()[:20],
            _pack_legacy(2) + b"\x00",
            _pack_legacy(2) + struct.pack("<i", HEAD + 1),
            _pack_legacy(2) + _pack_legacy(2),
        ]
        for idx, tail in enumerate(bad_tails):
            with self.subTest(bad_tail=idx):
                with self.assertRaises(ValueError):
                    split(f1 + tail, allow_tail=True)
                with self.assertRaises(ValueError):
                    audit(f1 + tail, MODEL, allow_tail=True)

    def test_misalignment_and_head_tail_magic(self) -> None:
        leg = _pack_legacy(2)
        ext = _pack_extra()
        f1 = leg + ext
        f2 = _pack_dual(3)

        bad_blobs = [
            b"\x00" + f1,
            f1 + b"\x00" + f2,
            leg + b"\x00\x00\x00\x00" + ext,
            ext + leg,
            leg + leg,
            leg + leg + leg,
            ext + ext,
            _pack_legacy(2, head=net_wire.HEAD + 1) + ext,
            _pack_legacy(2, tail=net_wire.TAIL + 1) + ext,
            leg + _pack_extra(head=HEAD + 1),
            leg + _pack_extra(head=net_wire.HEAD),
            leg + _pack_extra(tail=TAIL + 1),
            leg + _pack_extra(tail=net_wire.TAIL),
        ]
        for idx, blob in enumerate(bad_blobs):
            with self.subTest(case=idx):
                for allow_tail in (False, True):
                    with self.assertRaises(ValueError):
                        split(blob, allow_tail=allow_tail)
                    with self.assertRaises(ValueError):
                        audit(blob, MODEL, allow_tail=allow_tail)

    def test_tampering_and_invalid_aux_ack(self) -> None:
        good_scores = net_decode.score(MODEL, AUX_X1)
        bad_scores = [good_scores[0] + 1, *good_scores[1:]]

        tampered = [
            _pack_dual(1, extra_kw={"x": AUX_X1, "scores": bad_scores, "ack": 2}),
            _pack_dual(2, extra_kw={"x": AUX_X1, "scores": bad_scores, "ack": 2}),
            _pack_dual(3, extra_kw={"x": AUX_X1, "scores": bad_scores, "ack": 2}),
            _pack_dual(2, extra_kw={"x": AUX_X2, "scores": good_scores, "ack": 2}),
            _pack_dual(2, extra_kw={"x": [-1, *AUX_X1[1:]], "scores": good_scores, "ack": 2}),
            _pack_dual(2, extra_kw={"x": [*AUX_X1[:-1], 16], "scores": good_scores, "ack": 2}),
            _pack_dual(2, extra_kw={"ack": -2}),
            _pack_dual(2, extra_kw={"ack": 3}),
            _pack_dual(1, extra_kw={"ack": 4}),
            _pack_dual(3, extra_kw={"ack": 2147483647}),
            _pack_dual(2, extra_kw={"ack": -2147483648}),
        ]
        for idx, blob in enumerate(tampered):
            with self.subTest(tampered=idx):
                # Encoding itself is structurally valid for split, rejected by audit.
                legacy, extras = split(blob)
                self.assertEqual((len(legacy), len(extras)), (net_wire.FRAME_SIZE, 1))
                with self.assertRaises(ValueError):
                    audit(blob, MODEL)

    def test_legacy_frame_validation(self) -> None:
        ext = _pack_extra()
        bad_legacy = [
            _pack_legacy(0),
            _pack_legacy(4),
            _pack_legacy(1, seat=0),
            _pack_legacy(1, seat=9),
            _pack_legacy(1, seconds=-1),
            _pack_legacy(1, ack=1),
            _pack_legacy(2, ack=0),
            _pack_legacy(2, seat=3, target=3),
            _pack_legacy(2, x=[-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            _pack_legacy(2, x=[0, 0, 0, 0, 0, 0, 0, 16, 0, 0, 0, 0]),
            _pack_legacy(2, x=[0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0]),
            _pack_legacy(2, changed=2),
            _pack_legacy(2, calls=3, changes=4, issued=2, issued_all=3),
            _pack_legacy(2, calls=5, changes=2, issued=2, issued_all=6),
            _pack_legacy(3, count=-1),
            _pack_legacy(3, count=2),
        ]
        for idx, leg in enumerate(bad_legacy):
            with self.subTest(legacy_case=idx):
                with self.assertRaises(ValueError):
                    split(leg + ext)
                with self.assertRaises(ValueError):
                    audit(leg + ext, MODEL)


if __name__ == "__main__":
    unittest.main()
