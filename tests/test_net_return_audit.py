"""Offline unit tests for tools.net_return_audit."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import unittest

from tests.test_net_arc_per import M, run_case
from tools import net_arc as arc, net_arc_wire, net_escape_window, net_raid_wire
from tools import net_return_audit as audit


def _enc(
    *,
    seat: int = 1,
    seconds: int = 1000,
    kind: int = 1,
    serial: int = 10,
    group: int = 12,
    events: int = 1,
    gx: int = 3000,
    gy: int = 3000,
    fx: int = 3620,
    fy: int = 3000,
    distance: int = 620,
) -> dict[str, object]:
    return {
        'seat': seat,
        'seconds': seconds,
        'kind': kind,
        'serial': serial,
        'group': group,
        'events': events,
        'gx': gx,
        'gy': gy,
        'fx': fx,
        'fy': fy,
        'distance': distance,
    }


def _arc(
    kind: int,
    *,
    seat: int = 1,
    seconds: int = 1000,
    serial: int = 10,
    group: int = 12,
    events: int = 1,
    phase: int | None = None,
    order_mode: int = 6,
    group_mode: int = 4,
    ack: int = 2,
    flag_a: int = 0,
    flag_b: int = 128,
    flag_c: int = 0,
    px: int = 1000,
    py: int = 3000,
    entered: int = 0,
    checked: int = 0,
    timers: int = 0,
    scored: int = 0,
) -> dict[str, object]:
    return {
        'seat': seat,
        'seconds': seconds,
        'kind': kind,
        'serial': serial,
        'group': group,
        'events': events,
        'phase': kind if phase is None else phase,
        'order_mode': order_mode,
        'group_mode': group_mode,
        'ack': ack,
        'flag_a': flag_a,
        'flag_b': flag_b,
        'flag_c': flag_c,
        'px': px,
        'py': py,
        'entered': entered,
        'checked': checked,
        'timers': timers,
        'scored': scored,
    }


def _site() -> dict[str, object]:
    return next(
        c for batch in arc.design().values() for c in batch
        if c['crew'] == 1 and c['fort'] == 109 and c['d'] <= 800
    )


class TestNetReturnAudit(unittest.TestCase):
    def test_wire_integration_no_model_and_immutability(self) -> None:
        model = dict(M, w2=[[0]] * 4, b2=[-1, -1, 0, 0])
        _, stream = run_case(_site(), model=model, sequence=True)
        older, rows = net_arc_wire.split(stream)
        _, encounters, _ = net_raid_wire.split(older)
        verified = net_arc_wire.summarize(rows, encounters, model)
        self.assertEqual(verified['groups'], 1)

        # Full k=0..4 stream (native timer started at k=4)
        rows_snap = deepcopy(rows)
        enc_snap = deepcopy(encounters)
        full = audit.summarize(rows, encounters)
        self.assertEqual(rows, rows_snap)
        self.assertEqual(encounters, enc_snap)
        self.assertEqual(full['schema'], audit.SCHEMA)
        self.assertFalse(full['acted'])
        self.assertFalse(full['assumes_movement'])
        self.assertEqual(full['seats'], [verified['seat']])
        self.assertEqual(full['groups'], 1)
        self.assertEqual(full['exclusive']['already_native'], 1)
        self.assertEqual(sum(full['exclusive'].values()), 1)
        rec = full['records'][0]
        self.assertEqual(rec['status'], 'already_native')
        self.assertEqual(rec['stages_seen'], [1, 2, 3, 4])
        self.assertIsNotNone(rec['k3'])
        self.assertIsNotNone(rec['k4'])
        self.assertFalse(rec['k3']['changed'])
        self.assertFalse(rec['k4']['changed'])
        self.assertFalse(rec['k4']['changed_from_k3'])
        self.assertEqual(rec['k3']['distance'], 2000)
        self.assertAlmostEqual(rec['k3']['cosine'], 1.0, places=9)
        self.assertEqual(rec['k3']['direction'], 'away')
        self.assertEqual(rec['k3']['position'], 'away')
        self.assertEqual(rec['k3']['crosscheck'], 'match')
        self.assertEqual(rec['k4']['direction'], 'away')
        self.assertEqual(rec['k4']['crosscheck'], 'match')
        json.dumps(full, allow_nan=False)

        # Truncate before k=4 and move candidate point on k=3 -> remaining safe candidate
        safe_rows = deepcopy(rows[:4])
        safe_rows[3]['px'] = 800
        safe = audit.summarize(safe_rows, encounters)
        self.assertEqual(safe['exclusive']['safe'], 1)
        self.assertTrue(safe['records'][0]['k3']['changed'])
        self.assertEqual(safe['records'][0]['k3']['distance'], 2200)
        self.assertIsNone(safe['records'][0]['k4'])
        self.assertEqual(safe['stages']['k3']['changed'], 1)
        self.assertEqual(safe['stages']['k4']['count'], 0)

    def test_empty_and_probe_only(self) -> None:
        empty = audit.summarize([], [])
        self.assertEqual(empty['seats'], [])
        self.assertEqual(empty['groups'], 0)
        self.assertEqual(sum(empty['exclusive'].values()), 0)
        self.assertEqual(empty['records'], [])

        probe_only = audit.summarize(
            [_arc(0, seat=3, seconds=2, serial=0, group=0, events=0)],
            [_enc(seat=3, seconds=2, kind=0, serial=0, group=0, events=0)],
        )
        self.assertEqual(probe_only['seats'], [3])
        self.assertEqual(probe_only['groups'], 0)
        self.assertEqual(probe_only['by_seat'][3]['groups'], 0)

    def test_all_exclusive_buckets_and_point_changes(self) -> None:
        # 10 distinct groups on seat 1 covering every mutually exclusive bucket.
        encounters = [
            _enc(seconds=100, serial=1, group=1, events=1, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=110, serial=2, group=1, events=2, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=120, serial=3, group=1, events=3, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=130, serial=4, group=1, events=4, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=140, serial=5, group=1, events=5, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=150, serial=6, group=1, events=6, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=160, serial=7, group=1, events=7, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=170, serial=8, group=1, events=8, gx=3000, gy=3000, fx=3620, fy=3000, distance=600),
            _enc(seconds=180, serial=9, group=1, events=9, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=190, serial=10, group=1, events=10, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=190, serial=10, group=1, events=11, gx=3000, gy=3000, fx=3000, fy=3620, distance=620),
            _enc(seconds=200, serial=11, group=1, events=12, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=210, serial=12, group=1, events=13, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
            _enc(seconds=220, serial=13, group=1, events=14, gx=3000, gy=3000, fx=3620, fy=3000, distance=620),
        ]
        arcs = [
            _arc(0, seconds=0, serial=0, group=0, events=0),
            # serial=1: safe (point changed from k1 -> k3, away >= 1800)
            _arc(1, seconds=100, serial=1, group=1, events=1, px=3000, py=3000),
            _arc(2, seconds=100, serial=1, group=1, events=1, px=3000, py=3000),
            _arc(3, seconds=100, serial=1, group=1, events=1, px=1100, py=3000),
            # serial=2: short (leg 1799 < 1800)
            _arc(1, seconds=110, serial=2, group=1, events=2, px=1201, py=3000),
            _arc(2, seconds=110, serial=2, group=1, events=2, px=1201, py=3000),
            _arc(3, seconds=110, serial=2, group=1, events=2, px=1201, py=3000),
            # serial=3: invalid (px = -1)
            _arc(1, seconds=120, serial=3, group=1, events=3, px=1000, py=3000),
            _arc(2, seconds=120, serial=3, group=1, events=3, px=1000, py=3000),
            _arc(3, seconds=120, serial=3, group=1, events=3, px=-1, py=3000),
            # serial=4: direction (toward fort, cos = -1.0)
            _arc(1, seconds=130, serial=4, group=1, events=4, px=1000, py=3000),
            _arc(2, seconds=130, serial=4, group=1, events=4, px=1000, py=3000),
            _arc(3, seconds=130, serial=4, group=1, events=4, px=5000, py=3000),
            # serial=5: already_native (k=4 changed point from k3)
            _arc(1, seconds=140, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(2, seconds=140, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(3, seconds=140, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(4, seconds=140, serial=5, group=1, events=5, px=900, py=3000),
            # serial=6: stale (seconds advanced at k=3)
            _arc(1, seconds=150, serial=6, group=1, events=6, px=1000, py=3000),
            _arc(2, seconds=150, serial=6, group=1, events=6, px=1000, py=3000),
            _arc(3, seconds=151, serial=6, group=1, events=6, px=1000, py=3000),
            # serial=7: retreat_mode (order_mode == 5 at k=3)
            _arc(1, seconds=160, serial=7, group=1, events=7, px=1000, py=3000),
            _arc(2, seconds=160, serial=7, group=1, events=7, px=1000, py=3000),
            _arc(3, seconds=160, serial=7, group=1, events=7, px=1000, py=3000, order_mode=5),
            # serial=8: inconsistent (distance=600 vs actual 620)
            _arc(1, seconds=170, serial=8, group=1, events=8, px=1000, py=3000),
            _arc(2, seconds=170, serial=8, group=1, events=8, px=1000, py=3000),
            _arc(3, seconds=170, serial=8, group=1, events=8, px=1000, py=3000),
            # serial=9: unstarted (no_entry: k=1 only)
            _arc(1, seconds=180, serial=9, group=1, events=9, px=1000, py=3000),
            # serial=10: multiple (two k=1 events same second + k=3/k=4 -> evaluates against last k=1, stays multiple)
            _arc(1, seconds=190, serial=10, group=1, events=10, px=1000, py=3000),
            _arc(1, seconds=190, serial=10, group=1, events=11, px=3000, py=1000),
            _arc(2, seconds=190, serial=10, group=1, events=11, px=3000, py=1000),
            _arc(3, seconds=190, serial=10, group=1, events=11, px=3000, py=1000),
            _arc(4, seconds=190, serial=10, group=1, events=11, px=3000, py=800),
            # serial=11: unstarted (blocked at k=2 by flags)
            _arc(1, seconds=200, serial=11, group=1, events=12, px=1000, py=3000),
            _arc(2, seconds=200, serial=11, group=1, events=12, px=1000, py=3000, flag_b=0),
            # serial=12: unstarted (blocked at k=2 by mode)
            _arc(1, seconds=210, serial=12, group=1, events=13, px=1000, py=3000),
            _arc(2, seconds=210, serial=12, group=1, events=13, px=1000, py=3000, group_mode=1, order_mode=1),
            # serial=13: unstarted (k=2 open yet no k=3)
            _arc(1, seconds=220, serial=13, group=1, events=14, px=1000, py=3000),
            _arc(2, seconds=220, serial=13, group=1, events=14, px=1000, py=3000),
        ]
        res = audit.summarize(arcs, encounters)
        self.assertEqual(res['groups'], 13)
        self.assertEqual(sum(res['exclusive'].values()), 13)
        self.assertEqual(res['exclusive'], {
            'invalid': 1,
            'inconsistent': 1,
            'short': 1,
            'direction': 1,
            'multiple': 1,
            'already_native': 1,
            'unstarted': 4,
            'stale': 1,
            'retreat_mode': 1,
            'safe': 1,
        })
        self.assertEqual(res['unstarted_breakdown'], {'no_entry': 1, 'flags': 1, 'mode': 1, 'open': 1})
        self.assertEqual(res['stages']['k3']['crosscheck']['mismatch'], 0)
        self.assertEqual(res['stages']['k4']['crosscheck']['mismatch'], 0)
        self.assertEqual(res['stages']['k4']['count'], 2)
        self.assertEqual(res['stages']['k4']['changed'], 2)
        self.assertEqual(res['stages']['k4']['changed_from_k3'], 2)

        by_serial = {r['serial']: r for r in res['records']}
        # serial=10 used last k=1 (events=11, fort=(3000, 3620), k1_point=(3000, 1000))
        mrec = by_serial[10]
        self.assertEqual(mrec['status'], 'multiple')
        self.assertEqual(mrec['events'], 11)
        self.assertEqual(mrec['k1_count'], 2)
        self.assertEqual(mrec['encounter_count'], 2)
        self.assertEqual(mrec['k1_point'], [3000, 1000])
        self.assertFalse(mrec['k3']['changed'])
        self.assertEqual(mrec['k3']['distance'], 2000)
        self.assertAlmostEqual(mrec['k3']['cosine'], 1.0, places=9)
        self.assertEqual(mrec['k3']['direction'], 'away')
        self.assertTrue(mrec['k4']['changed'])
        self.assertTrue(mrec['k4']['changed_from_k3'])
        self.assertEqual(mrec['k4']['distance'], 2200)
        self.assertAlmostEqual(mrec['k4']['cosine'], 1.0, places=9)
        self.assertEqual(mrec['k4']['direction'], 'away')

    def test_same_second_multi_target_cases(self) -> None:
        # Case A: same (seat, serial, group), 1 k=1 arc + 1 extra kind=2 encounter -> multiple
        # Case B: two distinct groups in same second & serial -> independent, both safe
        encounters = [
            _enc(seconds=500, serial=20, group=1, events=1, gx=3000, gy=3000, fx=3600, fy=3000, distance=600),
            _enc(seconds=500, serial=20, group=1, events=2, kind=2, gx=3000, gy=3000, fx=3000, fy=3600, distance=600),
            _enc(seconds=500, serial=20, group=2, events=3, gx=4000, gy=4000, fx=4600, fy=4000, distance=600),
            _enc(seconds=500, serial=20, group=3, events=4, gx=5000, gy=5000, fx=5000, fy=5600, distance=600),
        ]
        arcs = [
            _arc(1, seconds=500, serial=20, group=1, events=1, px=1000, py=3000),
            _arc(2, seconds=500, serial=20, group=1, events=1, px=1000, py=3000),
            _arc(3, seconds=500, serial=20, group=1, events=1, px=1000, py=3000),
            _arc(1, seconds=500, serial=20, group=2, events=3, px=4000, py=4000),
            _arc(2, seconds=500, serial=20, group=2, events=3, px=4000, py=4000),
            _arc(3, seconds=500, serial=20, group=2, events=3, px=2000, py=4000),
            _arc(1, seconds=500, serial=20, group=3, events=4, px=5000, py=5000),
            _arc(2, seconds=500, serial=20, group=3, events=4, px=5000, py=5000),
            _arc(3, seconds=500, serial=20, group=3, events=4, px=5000, py=3000),
        ]
        res = audit.summarize(arcs, encounters)
        self.assertEqual(res['groups'], 3)
        self.assertEqual(res['exclusive']['multiple'], 1)
        self.assertEqual(res['exclusive']['safe'], 2)
        by_group = {r['group']: r for r in res['records']}
        self.assertEqual(by_group[1]['status'], 'multiple')
        self.assertEqual(by_group[1]['k1_count'], 1)
        self.assertEqual(by_group[1]['encounter_count'], 2)
        self.assertEqual(by_group[2]['status'], 'safe')
        self.assertEqual(by_group[3]['status'], 'safe')

    def test_zero_coordinates_and_degenerate_vectors(self) -> None:
        encounters = [
            # 1: px=0, py=0 is 20 tiles directly away -> valid & safe
            _enc(seconds=10, serial=1, group=1, events=1, gx=2000, gy=0, fx=2500, fy=0, distance=500),
            # 2: gx=0, gy=0 toward fort at (0, 600)
            _enc(seconds=20, serial=2, group=1, events=2, gx=0, gy=0, fx=0, fy=600, distance=600),
            # 3: gx=0, gy=0 perpendicular side (cos = 0.0)
            _enc(seconds=30, serial=3, group=1, events=3, gx=0, gy=0, fx=500, fy=0, distance=500),
            # 4: px==gx, py==gy (zero leg -> short, unknown direction, cosine None)
            _enc(seconds=40, serial=4, group=1, events=4, gx=3000, gy=3000, fx=3600, fy=3000, distance=600),
            # 5: gx==fx, gy==fy with distance=600 (zero away vector -> inconsistent, unknown direction)
            _enc(seconds=50, serial=5, group=1, events=5, gx=3000, gy=3000, fx=3000, fy=3000, distance=600),
            # 6: all zeros including distance=0 -> invalid, unknown direction
            _enc(seconds=60, serial=6, group=1, events=6, gx=0, gy=0, fx=0, fy=0, distance=0),
        ]
        arcs = [
            _arc(1, seconds=10, serial=1, group=1, events=1, px=2000, py=0),
            _arc(2, seconds=10, serial=1, group=1, events=1, px=2000, py=0),
            _arc(3, seconds=10, serial=1, group=1, events=1, px=0, py=0),
            _arc(1, seconds=20, serial=2, group=1, events=2, px=0, py=0),
            _arc(2, seconds=20, serial=2, group=1, events=2, px=0, py=0),
            _arc(3, seconds=20, serial=2, group=1, events=2, px=0, py=2000),
            _arc(1, seconds=30, serial=3, group=1, events=3, px=0, py=0),
            _arc(2, seconds=30, serial=3, group=1, events=3, px=0, py=0),
            _arc(3, seconds=30, serial=3, group=1, events=3, px=0, py=1800),
            _arc(1, seconds=40, serial=4, group=1, events=4, px=3000, py=3000),
            _arc(2, seconds=40, serial=4, group=1, events=4, px=3000, py=3000),
            _arc(3, seconds=40, serial=4, group=1, events=4, px=3000, py=3000),
            _arc(1, seconds=50, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(2, seconds=50, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(3, seconds=50, serial=5, group=1, events=5, px=1000, py=3000),
            _arc(1, seconds=60, serial=6, group=1, events=6, px=0, py=0),
            _arc(2, seconds=60, serial=6, group=1, events=6, px=0, py=0),
            _arc(3, seconds=60, serial=6, group=1, events=6, px=0, py=0),
        ]
        res = audit.summarize(arcs, encounters)
        by_s = {r['serial']: r for r in res['records']}

        self.assertEqual(by_s[1]['status'], 'safe')
        self.assertEqual(by_s[1]['k3']['point'], [0, 0])
        self.assertTrue(by_s[1]['k3']['changed'])
        self.assertEqual(by_s[1]['k3']['distance'], 2000)
        self.assertAlmostEqual(by_s[1]['k3']['cosine'], 1.0)
        self.assertEqual(by_s[1]['k3']['direction'], 'away')

        self.assertEqual(by_s[2]['status'], 'direction')
        self.assertEqual(by_s[2]['k3']['direction'], 'toward')
        self.assertAlmostEqual(by_s[2]['k3']['cosine'], -1.0)

        self.assertEqual(by_s[3]['status'], 'direction')
        self.assertEqual(by_s[3]['k3']['direction'], 'side')
        self.assertAlmostEqual(by_s[3]['k3']['cosine'], 0.0)

        self.assertEqual(by_s[4]['status'], 'short')
        self.assertEqual(by_s[4]['k3']['distance'], 0)
        self.assertIsNone(by_s[4]['k3']['cosine'])
        self.assertEqual(by_s[4]['k3']['direction'], 'unknown')

        self.assertEqual(by_s[5]['status'], 'inconsistent')
        self.assertEqual(by_s[5]['k3']['distance'], 2000)
        self.assertIsNone(by_s[5]['k3']['cosine'])
        self.assertEqual(by_s[5]['k3']['direction'], 'unknown')

        self.assertEqual(by_s[6]['status'], 'invalid')
        self.assertEqual(by_s[6]['k3']['distance'], 0)
        self.assertIsNone(by_s[6]['k3']['cosine'])
        self.assertEqual(by_s[6]['k3']['direction'], 'unknown')

        self.assertEqual(res['stages']['k3']['crosscheck']['mismatch'], 0)

    def test_conservative_boundary_and_position_crosscheck_sweep(self) -> None:
        # Exact 60-degree boundary from test_net_escape_window:
        # continuous cosine > 0.5 ('away'), integer position returns 'direction' -> conservative_boundary
        boundary = audit.evaluate_point(3000, 3000, 3620, 3000, 620, 2000, 4732)
        self.assertEqual(boundary['distance'], 2000)
        self.assertGreaterEqual(boundary['cosine'], 0.5)
        self.assertEqual(boundary['direction'], 'away')
        self.assertEqual(boundary['position'], 'direction')
        self.assertEqual(boundary['crosscheck'], 'conservative_boundary')

        # Confirm via summarize() that boundary is NOT counted as safe candidate
        res = audit.summarize(
            [
                _arc(1, px=3000, py=3000),
                _arc(2, px=3000, py=3000),
                _arc(3, px=2000, py=4732),
            ],
            [_enc(gx=3000, gy=3000, fx=3620, fy=3000, distance=620)],
        )
        self.assertEqual(res['exclusive']['direction'], 1)
        self.assertEqual(res['exclusive']['safe'], 0)
        self.assertEqual(res['stages']['k3']['crosscheck'], {'match': 0, 'conservative_boundary': 1, 'mismatch': 0})

        # Out-of-envelope fort distance (1200 > 1050) still computes geometry, position='invalid', crosscheck='match'
        far = audit.evaluate_point(3000, 3000, 4200, 3000, 1200, 1000, 3000)
        self.assertEqual(far['distance'], 2000)
        self.assertAlmostEqual(far['cosine'], 1.0)
        self.assertEqual(far['direction'], 'away')
        self.assertEqual(far['position'], 'invalid')
        self.assertEqual(far['crosscheck'], 'match')

        # Coordinate above LIMIT (60001) -> invalid geometry & invalid position
        oob = audit.evaluate_point(3000, 3000, 3620, 3000, 620, audit.LIMIT + 1, 3000)
        self.assertIsNone(oob['distance'])
        self.assertIsNone(oob['cosine'])
        self.assertEqual(oob['direction'], 'invalid')
        self.assertEqual(oob['position'], 'invalid')
        self.assertEqual(oob['crosscheck'], 'match')

        # Angular sweep around 360 degrees: never a mismatch with tools.net_escape_window.position
        boundary_hits = 0
        for deg_tenth in range(0, 3600, 5):
            rad = math.radians(deg_tenth / 10.0)
            px = 3000 + round(2000 * math.cos(rad))
            py = 3000 + round(2000 * math.sin(rad))
            out = audit.evaluate_point(3000, 3000, 3620, 3000, 620, px, py)
            self.assertEqual(
                out['position'],
                net_escape_window.position(3000, 3000, 3620, 3000, 620, px, py),
            )
            self.assertNotEqual(out['crosscheck'], 'mismatch')
            if out['crosscheck'] == 'conservative_boundary':
                boundary_hits += 1
        self.assertGreater(boundary_hits, 0)

    def test_multi_seat_interleaved_isolation(self) -> None:
        # Seat 1 and Seat 4 share identical seconds, serial, group, and events without colliding.
        encounters = [
            _enc(seat=1, seconds=300, serial=5, group=7, events=1, gx=3000, gy=3000, fx=3600, fy=3000, distance=600),
            _enc(seat=4, seconds=300, serial=5, group=7, events=1, gx=3000, gy=3000, fx=3600, fy=3000, distance=600),
            _enc(seat=4, seconds=320, serial=6, group=7, events=2, gx=3000, gy=3000, fx=3600, fy=3000, distance=600),
        ]
        arcs = [
            _arc(0, seat=4, seconds=1, serial=0, group=0, events=0),
            _arc(0, seat=1, seconds=2, serial=0, group=0, events=0),
            _arc(1, seat=1, seconds=300, serial=5, group=7, events=1, px=3000, py=3000),
            _arc(1, seat=4, seconds=300, serial=5, group=7, events=1, px=1000, py=3000),
            _arc(2, seat=1, seconds=300, serial=5, group=7, events=1, px=3000, py=3000),
            _arc(2, seat=4, seconds=300, serial=5, group=7, events=1, px=1000, py=3000),
            _arc(3, seat=1, seconds=300, serial=5, group=7, events=1, px=1000, py=3000),  # seat 1: safe
            _arc(3, seat=4, seconds=300, serial=5, group=7, events=1, px=1000, py=3000),
            _arc(4, seat=4, seconds=300, serial=5, group=7, events=1, px=1000, py=3000),  # seat 4 s5: already_native
            _arc(1, seat=4, seconds=320, serial=6, group=7, events=2, px=2000, py=3000),
            _arc(2, seat=4, seconds=320, serial=6, group=7, events=2, px=2000, py=3000),
            _arc(3, seat=4, seconds=320, serial=6, group=7, events=2, px=2000, py=3000),  # seat 4 s6: short (1000)
        ]
        res = audit.summarize(arcs, encounters)
        self.assertEqual(res['seats'], [1, 4])
        self.assertEqual(res['groups'], 3)
        self.assertEqual(res['exclusive']['safe'], 1)
        self.assertEqual(res['exclusive']['already_native'], 1)
        self.assertEqual(res['exclusive']['short'], 1)
        self.assertEqual(res['by_seat'][1]['groups'], 1)
        self.assertEqual(res['by_seat'][1]['exclusive']['safe'], 1)
        self.assertEqual(res['by_seat'][4]['groups'], 2)
        self.assertEqual(res['by_seat'][4]['exclusive']['already_native'], 1)
        self.assertEqual(res['by_seat'][4]['exclusive']['short'], 1)
        for key in audit.EXCLUSIVE_KEYS:
            self.assertEqual(
                res['exclusive'][key],
                res['by_seat'][1]['exclusive'][key] + res['by_seat'][4]['exclusive'][key],
            )

    def test_missing_preceding_stages_rejected(self) -> None:
        e = [_enc()]
        cases = [
            [_arc(2)],
            [_arc(3)],
            [_arc(4)],
            [_arc(1), _arc(3)],
            [_arc(1), _arc(2), _arc(4)],
            [_arc(1), _arc(2), _arc(1, events=2)],
            # missing encounter for k=1
            [_arc(1, events=99)],
        ]
        for idx, bad_arcs in enumerate(cases):
            enc_list = e if idx != 5 else [_enc(events=1), _enc(events=2)]
            with self.subTest(case=idx), self.assertRaises(ValueError):
                audit.summarize(bad_arcs, enc_list)

        # k=1 linked to a kind=2 (diagnostic) encounter must be rejected
        with self.assertRaises(ValueError):
            audit.summarize([_arc(1)], [_enc(kind=2)])

    def test_duplicate_events_and_stages_rejected(self) -> None:
        e = [_enc(events=1)]
        # Duplicate encounter event on same seat (kind 1+1, 1+2, 2+2)
        for pair in (
            [_enc(events=1, kind=1), _enc(events=1, kind=1)],
            [_enc(events=1, kind=1), _enc(events=1, kind=2)],
            [_enc(events=1, kind=2), _enc(events=1, kind=2)],
        ):
            with self.assertRaises(ValueError):
                audit.summarize([], pair)

        # Duplicate k=1 arc event, repeated k=2/3/4 stages, duplicate probes
        bad_arc_cases = [
            [_arc(1, events=1), _arc(1, events=1)],
            [_arc(1), _arc(2), _arc(2)],
            [_arc(1), _arc(2), _arc(3), _arc(3)],
            [_arc(1), _arc(2), _arc(3), _arc(4), _arc(4)],
            [_arc(0, seconds=0, serial=0, group=0, events=0), _arc(0, seconds=1, serial=0, group=0, events=0)],
            [_arc(1), _arc(0, seconds=1001, serial=11, group=0, events=2)],
        ]
        for idx, bad_arcs in enumerate(bad_arc_cases):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                audit.summarize(bad_arcs, e)

        # Duplicate probe in encounters
        with self.assertRaises(ValueError):
            audit.summarize([], [_enc(kind=0, events=0), _enc(kind=0, events=0)])

    def test_bad_inputs_rejected(self) -> None:
        # Type errors on top-level containers and elements
        for bad in ('abc', b'bytes', {}, None, 42):
            with self.assertRaises(TypeError):
                audit.summarize(bad, [])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                audit.summarize([], bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit.summarize(['not-a-mapping'], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            audit.summarize([], ['not-a-mapping'])  # type: ignore[list-item]

        # Strict int and field validation
        e = [_enc()]
        bad_arcs = [
            [{k: v for k, v in _arc(1).items() if k != 'px'}],
            [_arc(1, seat=0)],
            [_arc(1, seat=9)],
            [_arc(1, seconds=-1)],
            [_arc(5)],
            [_arc(1, phase=2)],
            [_arc(1, ack=1)],
            [_arc(1, events=-1)],
            [_arc(1, px=True)],  # type: ignore[arg-type]
            [_arc(1, py=1000.0)],  # type: ignore[arg-type]
            [_arc(1, scored=-1)],
            [_arc(1, seconds=1001)],  # seconds mismatch vs encounter
            [_arc(1, serial=11)],     # serial mismatch vs encounter
            [_arc(1, group=99)],      # group mismatch vs encounter
            [_arc(1, scored=2), _arc(2, scored=1)],  # decreasing counter
            [_arc(1, seconds=1000), _arc(2, seconds=999)],  # non-monotonic seconds
        ]
        for idx, bad_seq in enumerate(bad_arcs):
            with self.subTest(arc_case=idx), self.assertRaises(ValueError):
                audit.summarize(bad_seq, e)

        bad_encs = [
            [{k: v for k, v in _enc().items() if k != 'gx'}],
            [_enc(seat=0)],
            [_enc(seat=9)],
            [_enc(seconds=-1)],
            [_enc(kind=3)],
            [_enc(events=-1)],
            [_enc(distance=True)],  # type: ignore[arg-type]
            [_enc(seconds=200, events=1), _enc(seconds=199, events=2)],
            [_enc(serial=5, events=1), _enc(serial=4, events=2)],
            [_enc(events=2), _enc(events=1)],
        ]
        for idx, bad_seq in enumerate(bad_encs):
            with self.subTest(enc_case=idx), self.assertRaises(ValueError):
                audit.summarize([], bad_seq)

        # evaluate_point strict int check
        with self.assertRaises(ValueError):
            audit.evaluate_point(3000, 3000, 3620, 3000, 620, True, 3000)  # type: ignore[arg-type]


if __name__ == '__main__':
    unittest.main()
