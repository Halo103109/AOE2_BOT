"""Synthetic tests for tools.net_tower_window using wire-decoded records."""
from __future__ import annotations
import json, unittest
from tools import net_arc_per, net_arc_wire, net_raid_wire, net_tower_window as window


def _raid(**kw) -> bytes:
    row = {**dict.fromkeys((*net_raid_wire.CONTEXT, *net_raid_wire.COUNTERS, *net_raid_wire.BUILDING), 0),
           'seat': 1, 'seconds': 100, 'kind': 1, 'serial': 1, 'group': 3, 'n': 10, 'majority': 10, 'unit': 4,
           'upgrade': 24, 'fort': 79, 'reach': 800, 'distance': 780, 'fx': 3200, 'fy': 4100, 'visible': 1, 'ack': 2,
           **kw}
    words = ([row[k] for k in net_raid_wire.CONTEXT] + [0] * 16
             + [row[k] for k in net_raid_wire.COUNTERS] + [row[k] for k in net_raid_wire.BUILDING])
    head = net_raid_wire.ALIGNED_RAID
    return net_raid_wire.FORMAT[head].pack(head, *words, head + 1)


def _arc(**kw) -> bytes:
    row = {**dict.fromkeys((*net_arc_wire.FIELDS, *net_arc_wire.NATIVE), 0),
           'seat': 1, 'seconds': 100, 'phase': 2, 'serial': 1, 'group': 3, 'flag_b': 128, 'group_mode': 3, 'ack': 2,
           **kw}
    row['kind'] = row['phase']
    words = [row[k] for k in net_arc_wire.FIELDS] + [0] * 16 + [row[k] for k in net_arc_wire.NATIVE]
    return net_arc_wire.FRAME.pack(net_arc_per.HEAD, *words, net_arc_per.HEAD + 1)


def _decode(stream: bytes):
    carry, phases = net_arc_wire.split(stream)
    _, samples, _ = net_raid_wire.split(carry)
    return samples, phases


class TowerWindowTests(unittest.TestCase):
    def test_multi_tower_split_filtering_and_phase_dedup(self):
        blob = b''.join([
            _raid(seconds=99, serial=1, events=1),
            _raid(seconds=100, serial=2, events=2, n=12, distance=820),
            _raid(seconds=100, serial=2, events=3, n=12, distance=800),
            _raid(seconds=105, serial=3, events=4, n=11, distance=740),
            _raid(seconds=105, serial=3, events=5, n=11, distance=910, fx=5100),
            _raid(seconds=110, serial=4, events=6, n=9, distance=790, reach=900, fx=5100),
            _raid(seconds=111, serial=5, events=7, fx=5100),
            _raid(seconds=102, serial=6, events=8, kind=2), _raid(seconds=102, serial=7, events=9, visible=0),
            _raid(seconds=102, serial=8, events=10, group=9), _raid(seconds=102, serial=9, events=11, fort=109),
            _raid(seconds=102, serial=10, events=12, upgrade=4), _raid(seconds=102, serial=11, events=13, reach=0),
            _raid(seconds=102, serial=12, events=14, distance=-1),
            _arc(seconds=100, serial=2, phase=2, flag_a=128),
            _arc(seconds=100, serial=2, phase=2, flag_a=128),
            _arc(seconds=105, serial=3, phase=2, group_mode=1, order_mode=1),
            _arc(seconds=110, serial=4, phase=2, group_mode=4, order_mode=1),
            _arc(seconds=110, serial=4, phase=3), _arc(seconds=110, serial=4, phase=3),
            _arc(seconds=110, serial=4, phase=4),
            _arc(seconds=99, serial=1, phase=2), _arc(seconds=102, serial=7, phase=3),
        ])
        samples, phases = _decode(blob)
        out = window.summarize(reversed(samples), phases, start=100, stop=110, group=3, fort=79, upgrade=24)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual((out['seat'], out['samples'], out['center_in_range'], out['casualty_attribution'], out['acted']),
                         (1, 5, 3, False, False))
        self.assertEqual(out['phases'], {'keys': 3, 'phase2': 3, 'barriers': {'flags': 1, 'mode': 1, 'open': 1},
                                         'phase3': 1, 'phase4': 1})
        t1, t2 = out['sites']
        self.assertEqual((t1['fx'], t1['fy'], t1['samples'], t1['center_in_range']), (3200, 4100, 3, 2))
        self.assertEqual((t1['first_seconds'], t1['first_n'], t1['last_seconds'], t1['last_n']), (100, 12, 105, 11))
        self.assertEqual((t1['min_distance'], t1['min_distance_seconds']), (740, 105))
        self.assertEqual(t1['phases'], {'keys': 2, 'phase2': 2, 'barriers': {'flags': 1, 'mode': 1, 'open': 0},
                                        'phase3': 0, 'phase4': 0})
        self.assertEqual((t2['fx'], t2['fy'], t2['samples'], t2['center_in_range']), (5100, 4100, 2, 1))
        self.assertEqual((t2['first_seconds'], t2['first_n'], t2['last_seconds'], t2['last_n']), (105, 11, 110, 9))
        self.assertEqual((t2['min_distance'], t2['min_distance_seconds']), (790, 110))
        self.assertEqual(t2['phases'], {'keys': 2, 'phase2': 2, 'barriers': {'flags': 0, 'mode': 1, 'open': 1},
                                        'phase3': 1, 'phase4': 1})

    def test_empty_window(self):
        zero = {'keys': 0, 'phase2': 0, 'barriers': {'flags': 0, 'mode': 0, 'open': 0}, 'phase3': 0, 'phase4': 0}
        empty = window.summarize([], [], start=10, stop=20, group=3, fort=79, upgrade=24)
        self.assertEqual(json.loads(json.dumps(empty, allow_nan=False)), empty)
        self.assertEqual((empty['seat'], empty['samples'], empty['center_in_range'], empty['sites']), (None, 0, 0, []))
        self.assertEqual(empty['phases'], zero)
        samples, phases = _decode(_raid(seat=2, seconds=50, serial=1) + _arc(seat=2, seconds=50, serial=1))
        missed = window.summarize(samples, phases, start=60, stop=70, group=3, fort=79, upgrade=24)
        self.assertEqual((missed['seat'], missed['samples'], missed['sites'], missed['phases']), (2, 0, [], zero))
        no_vis = [{k: v for k, v in samples[0].items() if k != 'visible'}]
        self.assertEqual(window.summarize(no_vis, phases, start=50, stop=50, group=3, fort=79, upgrade=24)['sites'], [])

    def test_reject_mixed_seats_and_invalid_inputs(self):
        s1, p1 = _decode(_raid(seat=1, seconds=100, serial=1) + _arc(seat=1, seconds=100, serial=1))
        s2, p2 = _decode(_raid(seat=2, seconds=10, kind=0, serial=2) + _arc(seat=2, seconds=100, serial=2))
        for samples, phases in ((s1 + s2, p1), (s1, p1 + p2), (s1, p2)):
            with self.assertRaisesRegex(ValueError, 'mixed seats'):
                window.summarize(samples, phases, start=90, stop=110, group=3, fort=79, upgrade=24)
        conflict = _decode(_arc(seat=1, serial=1, phase=2, flag_b=0))[1]
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            window.summarize(s1, p1 + conflict, start=90, stop=110, group=3, fort=79, upgrade=24)
        for kw in (dict(start=120, stop=100), dict(start=True, stop=100), dict(start=-1, stop=100)):
            with self.assertRaises(ValueError):
                window.summarize(s1, p1, group=3, fort=79, upgrade=24, **kw)
        with self.assertRaises(TypeError):
            window.summarize('bad', p1, start=90, stop=110, group=3, fort=79, upgrade=24)
