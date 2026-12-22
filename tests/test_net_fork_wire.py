"""Offline unit tests for tools.net_fork_wire, using only synthetic frames."""
import unittest
from unittest import mock

from tools import net_early_per, net_early_wire, net_fork, net_house_wire, net_raid_wire
from tools import net_fork_wire as wire

RAW = [3, 1, 4, 2, 0, 1, 120, 40, 75, -2, 1, 700]


def early(seat=1, seconds=700, serial=5, target=2, kind=1, hostile=1, civ=7, raw=RAW):
    return net_early_wire.SIZE.pack(
        net_early_per.HEAD, seat, seconds, kind, serial, target, hostile, civ, 0, 0, 0, 0,
        *raw[:9], 5, 6, 7, 2, *[0]*16, net_early_per.HEAD + 1)


def order(seat=1, seconds=700, serial=5):
    head = net_raid_wire.ALIGNED_ORDER
    words = [0]*30
    words[0], words[1], words[2], words[22], words[29] = head, seat, seconds, serial, head + 1
    return net_raid_wire.FORMAT[head].pack(*words)


def fork(head=wire.HEAD, tail=wire.TAIL, **over):
    r = dict(seat=1, seconds=700, serial=5, target=2, ack=2, valid=1, advice=1,
             raw=RAW, scores=[0, 0, -3, 4])
    r.update(over)
    x = r['x'] if 'x' in r else net_fork.encode(r['raw'])
    return wire.FRAME.pack(head, *(r[k] for k in wire.FIELDS), *r['raw'], *x, *r['scores'], tail)


def house(seconds=1):
    return net_house_wire.FRAME.pack(net_house_wire.HEAD, 1, seconds, 0, 5, 50, 1, 2, 2, 100, 1,
                                     0, 0, 0, 0, net_house_wire.TAIL)


class ForkWireTests(unittest.TestCase):
    def rejects(self, *frames, message=None):
        with self.assertRaisesRegex(ValueError, message or ''):
            wire.split(b''.join(frames))

    def test_layout_empty_and_types(self):
        self.assertEqual((wire.HEAD, wire.TAIL, wire.FRAME.size), (75021601, 75021602, 148))
        self.assertNotIn(wire.HEAD, net_house_wire.LENGTH)
        for empty in (b'', bytearray(), memoryview(b'')):
            self.assertEqual(wire.split(empty), (b'', []))
        for bad in (None, 'abc', [1], 7):
            with self.assertRaises(TypeError):
                wire.split(bad)

    def test_real_legacy_chain_is_preserved(self):
        raw = [*RAW[:-1], 760]
        late = dict(seconds=760, serial=7)
        start = house() + early()
        middle = order() + early(serial=6) + order(serial=6) + early(**late)
        end = order(**late) + house(2)
        idle = fork(**late, raw=raw, ack=1, valid=0, advice=0, scores=[0]*4)
        legacy, rows = wire.split(memoryview(bytearray(start + fork() + middle + idle + end)))
        self.assertEqual(legacy, start + middle + end)
        self.assertEqual(rows[0], dict(
            seat=1, seconds=700, serial=5, target=2, ack=2, valid=1, advice=1, raw=RAW,
            x=net_fork.encode(RAW), scores=[0, 0, -3, 4]))
        self.assertEqual([(r['serial'], r['ack'], r['advice']) for r in rows], [(5, 2, 1), (7, 1, 0)])
        self.assertEqual(wire.split(legacy), (legacy, []))

    def test_every_truncation_and_misalignment(self):
        blob = early() + fork() + order()
        for n in range(1, len(blob)):
            with self.subTest(n=n), self.assertRaises(ValueError):
                wire.split(blob[:n])
        self.rejects(b'\x00', blob)
        self.rejects(early(), fork(), b'\x00'*4, order(), message='unknown frame header')
        self.rejects(early(), fork(tail=wire.TAIL + 1), order(), message='tail')
        self.rejects(early(), fork(head=wire.HEAD - 1), order(), message='unknown frame header')

    def test_markers_inside_payload_are_data(self):
        scores = [wire.HEAD, wire.TAIL, 0, net_early_per.HEAD]
        _, rows = wire.split(early() + fork(scores=scores) + order())
        self.assertEqual(rows[0]['scores'], scores)

    def test_requires_directly_preceding_eligible_request(self):
        for frames in ([fork(), order()], [early(), order(), fork()], [early(), house(), fork(), order()],
                       [early(), fork(), fork(), order()], [early(kind=0), fork(), order()],
                       [early(hostile=0), fork(), order()], [early(civ=8), fork(), order()]):
            self.rejects(*frames, message='without an eligible')

    def test_rejects_mismatched_link_and_invalid_identity(self):
        for over in (dict(seat=3), dict(seconds=701, raw=[*RAW[:-1], 701]), dict(serial=6),
                     dict(target=3), dict(raw=[*RAW[:-1], 701]),
                     *[dict(raw=[*RAW[:i], RAW[i] + 1, *RAW[i+1:]]) for i in range(9)]):
            with self.subTest(over=over):
                self.rejects(early(), fork(**over), order(), message='does not match')
        for same in (dict(seat=0), dict(seat=9), dict(seconds=-1), dict(serial=0),
                     dict(target=0), dict(target=9), dict(target=1)):
            with self.subTest(same=same):
                self.rejects(early(**same), fork(**same), order(), message='identity')

    def test_rejects_input_and_gate_drift(self):
        x = net_fork.encode(RAW)
        for i in range(12):
            self.rejects(early(), fork(x=[*x[:i], x[i] + 1, *x[i+1:]]), order(), message='drift')
        bad = [*RAW[:10], -1, 700]
        self.rejects(early(), fork(raw=bad, x=x), order(), message='integral')
        idle = dict(ack=1, valid=0, advice=0, scores=[0]*4)
        for over in (dict(ack=0), dict(ack=3), dict(valid=0), dict(valid=2), dict(advice=0),
                     dict(advice=2), dict(scores=[0, 0, 4, 4]), {**idle, 'ack': 0},
                     {**idle, 'valid': 1}, {**idle, 'advice': 1}, {**idle, 'scores': [1, 0, 0, 0]}):
            with self.subTest(over=over):
                self.rejects(early(), fork(**over), order(), message='acknowledgement')
        self.assertEqual(wire.split(early() + fork(scores=[0, 0, 4, 4], advice=0) + order())[1][0]['advice'], 0)

    def test_serials_and_time_advance_per_seat(self):
        def pair(raw=RAW, **over):
            return early(raw=raw, **over) + fork(raw=raw, **over) + order(
                **{k: v for k, v in over.items() if k != 'target'})
        past = [*RAW[:-1], 699]
        self.rejects(pair(), pair(), message='repeated')
        self.rejects(pair(), pair(serial=4), message='repeated')
        self.rejects(pair(), pair(raw=past, seconds=699, serial=6), message='repeated')
        self.assertEqual(len(wire.split(pair() + pair(seat=3, serial=1) + pair(serial=6))[1]), 3)

    def test_legacy_parser_has_the_final_say(self):
        self.rejects(early(), fork(), message='native order')
        self.rejects(early(), fork(), order(serial=6), message='unpaired')
        with mock.patch.object(net_house_wire, 'split', side_effect=ValueError('legacy')) as old:
            self.rejects(early(), fork(), order(), message='legacy')
        old.assert_called_once_with(early() + order())


if __name__ == '__main__':
    unittest.main()
