"""Synthetic unit tests for tools.net_reconcile."""

from __future__ import annotations

import copy
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import zlib

from tests.test_save_snapshot import synthetic
from tools import net_capture, net_decode, net_link, net_per as p, net_proof, net_wire
from tools.net_reconcile import reconcile

MODEL = {
    "w1": [[1, -2, 3, 0, 2, -1, 1, 2, 0, 1, -1, 2], [-1, 2, 1, 3, -2, 2, 0, -1, 1, 0, 2, -1]],
    "b1": [5, -3],
    "w2": [[2, -1], [-2, 3], [1, 2], [3, 1]],
    "b2": [10, -5, 7, 0],
}
PROBE = list(p.PROBES[-1])
X1 = [3, 1, 0, 2, 4, 0, 1, 0, 0, 8, 0, 8]
X2 = [0, 5, 2, 1, 0, 6, 3, 2, 8, 0, 8, 8]
X3 = [2, 2, 4, 0, 1, 2, 5, 1, 0, 0, 0, 0]
X4 = [1, 0, 3, 1, 2, 1, 0, 4, 0, 0, 8, 8]


def _pack(kind: int, seat: int = 2, sec: int = 3, **kw: object) -> bytes:
    x = list(kw.pop("x", PROBE if kind == 1 else X1))
    scores = list(kw.pop("scores", net_decode.score(MODEL, x)))
    base = (
        {"target": 0, "ack": 2, "first": -1, "win": -1, "old": -1, "want": -1,
         "changed": -1, "count": -1, "calls": 0, "changes": 0, "issued": 0, "issued_all": 0}
        if kind == 1 else
        {"target": 1 if seat != 1 else 3, "ack": 2, "first": 15, "win": 12, "old": 38, "want": 93,
         "changed": 1, "count": 0 if kind == 2 else 1,
         "calls": 1, "changes": 1, "issued": int(kind == 3), "issued_all": int(kind == 3)}
    )
    base.update(kw)
    return struct.pack(
        "<33i", net_wire.HEAD, kind, seat, sec, base["target"], base["ack"],
        *x, *scores, base["first"], base["win"], base["old"], base["want"],
        base["changed"], base["count"], base["calls"], base["changes"],
        base["issued"], base["issued_all"], net_wire.TAIL,
    )


def _cp(
    world_ms: int,
    frame: dict[str, object],
    *,
    include_net_sec: bool = True,
    net_sec: int | None = None,
    **overrides: object,
) -> dict[str, object]:
    net: dict[str, object] = {
        "slot": frame["seat"],
        "status": "probe_only" if frame["kind"] == 1 else "live",
        "calls": frame["calls"],
        "changes": frame["changes"],
        "issued": frame["issued"],
        "issued_all": frame["issued_all"],
        "last": {
            "kind": frame["kind"],
            "seconds": frame["seconds"],
            "target": frame["target"],
            "x": list(frame["x"]),
            "scores": list(frame["scores"]),
        },
    }
    if include_net_sec:
        net["seconds"] = world_ms // 1000 if net_sec is None else net_sec
    net.update(overrides)
    return {"world_ms": world_ms, "network": net}


def _sample_trace(seat: int = 2) -> tuple[bytes, list[dict[str, object]]]:
    raw = b"".join([
        # idx 0: probe
        _pack(1, seat=seat, sec=3),
        # idx 1: call 1 kind=2, eligible changed
        _pack(2, seat=seat, sec=200, target=1, x=X1, calls=1, changes=1, issued=0, issued_all=0),
        # idx 2: call 1 kind=3, same second, issued=1, issued_all=1
        _pack(3, seat=seat, sec=200, target=1, x=X1, count=1, calls=1, changes=1, issued=1, issued_all=1),
        # idx 3: call 2 kind=2, SAME second 200, unchanged (changed=0)
        _pack(2, seat=seat, sec=200, target=3, x=X2, first=14, win=14, old=4, want=4,
              changed=0, calls=2, changes=1, issued=1, issued_all=1),
        # idx 4: call 2 kind=3, SAME second 200, count=1 -> issued_all=2
        _pack(3, seat=seat, sec=200, target=3, x=X2, first=14, win=14, old=4, want=4,
              changed=0, count=1, calls=2, changes=1, issued=1, issued_all=2),
        # idx 5: call 3 kind=2, ineligible (no kind=3) at 210s
        _pack(2, seat=seat, sec=210, target=1, x=X3, first=-1, win=-1, old=0, want=0,
              changed=0, calls=3, changes=1, issued=1, issued_all=2),
        # idx 6: call 4 kind=2, eligible changed at 220s, receipt cancelled (count=0)
        _pack(2, seat=seat, sec=220, target=4, x=X4, calls=4, changes=2, issued=1, issued_all=2),
        # idx 7: call 4 kind=3, count=0 at 221s
        _pack(3, seat=seat, sec=221, target=4, x=X4, count=0, calls=4, changes=2, issued=1, issued_all=2),
    ])
    return raw, net_wire.decode(raw)


def _save_goal_block(
    *,
    world_ms: int,
    slot: int,
    frame: dict[str, object],
    eligible: int = 0,
) -> list[int]:
    g = [-1] * 12071
    now = world_ms - 200
    g[8:14] = [1, 790, 565, now, 0, now]
    g[p.NOW] = now // 1000
    g[p.HEALTH], g[p.SELF], g[p.STAMP] = 1, slot, p.INITIALIZED
    calls = int(frame["calls"])
    g[p.VISITS], g[p.IN_AGE], g[p.HAS_TARGET] = calls + 5, calls + 3, calls + 1
    g[p.CALLS], g[p.MISSED] = calls, 0
    g[p.ELIGIBLE] = max(eligible, int(frame["issued_all"]), int(frame["changes"]))
    g[p.MULTIPLE] = int(frame["changes"])
    g[p.CHANGES] = int(frame["changes"])
    g[p.ISSUED] = int(frame["issued"])
    g[p.ISSUED_ALL] = int(frame["issued_all"])
    g[p.LAST:] = [
        int(frame["kind"]), slot, int(frame["seconds"]), int(frame["target"]), 2,
        *list(frame["x"]), *list(frame["scores"]),
    ]
    return g


class TestNetReconcile(unittest.TestCase):
    def test_audit_then_decode_and_single_session_gate(self) -> None:
        raw, frames = _sample_trace(seat=2)
        cps = [_cp(100_000, frames[0])]

        order: list[str] = []
        real_audit = net_proof.audit
        real_decode = net_wire.decode

        def spy_audit(buf: bytes, mdl: object) -> list[dict[str, object]]:
            order.append("audit")
            return real_audit(buf, mdl)

        def spy_decode(buf: bytes, **kw: object) -> list[dict[str, object]]:
            order.append("decode")
            return real_decode(buf, **kw)

        with (
            mock.patch.object(net_proof, "audit", side_effect=spy_audit),
            mock.patch.object(net_wire, "decode", side_effect=spy_decode),
        ):
            self.assertEqual(reconcile(raw, MODEL, cps), [0])
        # net_proof.audit calls net_wire.decode internally, then reconcile calls decode again
        self.assertEqual(order, ["audit", "decode", "decode"])

        with mock.patch.object(net_proof, "audit", side_effect=ValueError("audit gate")) as m:
            with self.assertRaisesRegex(ValueError, "audit gate"):
                reconcile(raw, MODEL, cps)
            m.assert_called_once_with(raw, MODEL)

        with self.assertRaises(TypeError):
            reconcile("bad", MODEL, cps)  # type: ignore[arg-type]

        # Empty, multi-seat, and multi-match traces must be rejected
        for name, bad_raw in {
            "empty": b"",
            "multi_seat": _pack(1, seat=2, sec=3) + _pack(1, seat=4, sec=3),
            "multi_match": _pack(1, seat=2, sec=3) + _pack(1, seat=2, sec=3),
            "truncated": raw[:-4],
            "bad_scores": _pack(1, seat=2, sec=3, scores=[0, 0, 0, 0]),
        }.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reconcile(bad_raw, MODEL, cps)

    def test_reconcile_same_second_anchoring_and_repeats(self) -> None:
        raw, frames = _sample_trace(seat=2)
        cps = (
            _cp(60_000, frames[0]),                          # probe_only -> 0
            _cp(150_000, frames[0]),                         # repeated probe_only -> 0
            _cp(200_100, frames[1]),                         # same second 200, call 1 kind=2 -> 1
            _cp(200_300, frames[2]),                         # same second 200, call 1 kind=3 -> 2
            _cp(200_500, frames[3], include_net_sec=False),  # same second 200, call 2 kind=2 -> 3
            _cp(200_900, frames[4]),                         # same second 200, call 2 kind=3 -> 4
            _cp(215_000, frames[5]),                         # call 3 kind=2 (no kind=3) -> 5
            _cp(220_500, frames[6]),                         # call 4 kind=2 -> 6
            _cp(225_039, frames[7], net_sec=224),            # call 4 kind=3 with 1s DE clock lag -> 7
            _cp(300_000, frames[7]),                         # repeated terminal frame -> 7
        )
        snapshot = copy.deepcopy(cps)
        self.assertEqual(reconcile(memoryview(bytearray(raw)), MODEL, cps), [0, 0, 1, 2, 3, 4, 5, 6, 7, 7])
        self.assertEqual(cps, snapshot)

    def test_probe_only_trace(self) -> None:
        raw = _pack(1, seat=5, sec=3)
        frames = net_wire.decode(raw)
        cps = [_cp(30_000, frames[0]), _cp(90_000, frames[0])]
        self.assertEqual(reconcile(raw, MODEL, cps), [0, 0])

    def test_end_to_end_with_synthetic_net_capture(self) -> None:
        raw, frames = _sample_trace(seat=2)
        label = f"{net_link.NAME} {net_link.VERSION}"
        specs = [
            (120_500, frames[0], 0),
            (200_800, frames[4], 2),
            (250_400, frames[7], 3),
        ]
        captured: list[dict[str, object]] = []
        with TemporaryDirectory() as tmp:
            for i, (world_ms, frame, eligible) in enumerate(specs):
                buf = synthetic(seats=4, time_ms=world_ms, names={2: label.encode()})
                block = _save_goal_block(world_ms=world_ms, slot=2, frame=frame, eligible=eligible)
                data = zlib.decompress(buf, -15) + struct.pack("<12071i", *block)
                path = Path(tmp) / f"cp_{i}.aoe2spgame"
                path.write_bytes(zlib.compress(data, wbits=-15))
                captured.append(net_capture.capture(path, slot=2, model=MODEL))

        self.assertEqual(reconcile(raw, MODEL, captured), [0, 4, 7])

    def test_rejects_bad_checkpoints_structure_and_clocks(self) -> None:
        raw, frames = _sample_trace(seat=2)
        valid0 = _cp(100_000, frames[0])
        valid1 = _cp(200_200, frames[1])

        bad_inputs: dict[str, object] = {
            "empty_list": [],
            "empty_tuple": (),
            "none": None,
            "dict_not_list": valid0,
            "non_mapping_item": ["bad"],
            "missing_world_ms": [{"network": valid0["network"]}],
            "bool_world_ms": [{"world_ms": True, "network": valid0["network"]}],
            "float_world_ms": [{"world_ms": 100000.0, "network": valid0["network"]}],
            "negative_world_ms": [_cp(-1, frames[0], include_net_sec=False)],
            "duplicate_world_ms": [valid0, _cp(100_000, frames[0])],
            "decreasing_world_ms": [_cp(120_000, frames[0]), _cp(119_999, frames[0])],
            "missing_network": [{"world_ms": 100_000}],
            "non_mapping_network": [{"world_ms": 100_000, "network": []}],
            "status_uninitialized": [_cp(100_000, frames[0], status="uninitialized")],
            "status_probe_failed": [_cp(100_000, frames[0], status="probe_failed")],
            "status_unknown": [_cp(100_000, frames[0], status="idle")],
            "slot_mismatch": [_cp(100_000, frames[0], slot=1)],
            "bool_slot": [_cp(100_000, frames[0], slot=True)],
            "probe_status_with_live_frame": [_cp(200_200, frames[1], status="probe_only")],
            "live_status_with_probe_frame": [_cp(100_000, frames[0], status="live")],
            "missing_last": [{
                "world_ms": 100_000,
                "network": {"slot": 2, "status": "probe_only", "calls": 0, "changes": 0, "issued": 0, "issued_all": 0},
            }],
            "bool_counter": [_cp(200_200, frames[1], calls=True)],
            "bad_net_sec_type": [_cp(100_000, frames[0], seconds="100")],
            "net_sec_below_last": [_cp(200_200, frames[1], net_sec=199)],
            "net_sec_above_world": [_cp(200_200, frames[1], net_sec=201)],
            "net_sec_regressed": [_cp(100_500, frames[0], net_sec=100), _cp(100_900, frames[0], net_sec=99)],
            "last_sec_exceeds_world": [_cp(199_999, frames[1], include_net_sec=False)],
            "bool_in_x": [_cp(200_200, frames[1], last={**valid1["network"]["last"], "x": [True] + X1[1:]})],
            "short_scores": [_cp(200_200, frames[1], last={**valid1["network"]["last"], "scores": [1, 2, 3]})],
        }
        for name, bad_cps in bad_inputs.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reconcile(raw, MODEL, bad_cps)

    def test_rejects_unmatched_tampered_regressed_and_misaligned(self) -> None:
        raw, frames = _sample_trace(seat=2)
        f1 = frames[1]
        f2 = frames[2]
        f4 = frames[4]
        f5 = frames[5]

        # Missing anchors: calls past trace end, or kind=3 for a call without receipt (call 3)
        with self.assertRaises(ValueError):
            reconcile(raw, MODEL, [_cp(250_000, {**f4, "calls": 5})])
        with self.assertRaises(ValueError):
            reconcile(raw, MODEL, [_cp(215_000, {**f5, "kind": 3})])

        # Every single matched field tampered on live and probe frames
        tampered: dict[str, dict[str, object]] = {
            "probe_target": _cp(100_000, {**frames[0], "target": -1}),
            "probe_changes": _cp(100_000, frames[0], changes=1),
            "last_seconds": _cp(200_200, {**f1, "seconds": 199}),
            "last_target": _cp(200_200, {**f1, "target": 3}),
            "last_x": _cp(200_200, {**f1, "x": X2}),
            "last_scores": _cp(200_200, {**f1, "scores": [v + 1 for v in f1["scores"]]}),
            "changes": _cp(200_200, f1, changes=0),
            "issued": _cp(200_300, f2, issued=0),
            "issued_all": _cp(200_300, f2, issued_all=0),
            "counter_from_kind3_on_kind2": _cp(200_200, f1, issued=1, issued_all=1),
        }
        for name, bad_cp in tampered.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reconcile(raw, MODEL, [bad_cp])

        # Order regressions across checkpoints with strictly increasing world_ms
        regressions = {
            "calls_backwards": [_cp(200_500, frames[3]), _cp(200_600, frames[2])],
            "kind3_then_kind2_same_call": [_cp(200_200, frames[2]), _cp(200_300, frames[1])],
            "live_then_probe": [_cp(200_200, frames[1]), _cp(200_300, frames[0])],
        }
        for name, bad_cps in regressions.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reconcile(raw, MODEL, bad_cps)

        # Prefix / clock misalignment: next trace frame happened strictly before checkpoint clock
        misaligned = {
            "probe_after_call1": [_cp(201_000, frames[0])],
            "kind2_after_kind3": [_cp(201_000, frames[1])],
            "call2_after_call3": [_cp(211_000, frames[4])],
            "call2_after_call3_no_net_sec": [_cp(211_000, frames[4], include_net_sec=False)],
        }
        for name, bad_cps in misaligned.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reconcile(raw, MODEL, bad_cps)


if __name__ == "__main__":
    unittest.main()
