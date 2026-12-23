"""Quiet messages and contact records may interleave, never replace legacy records."""
import struct
import unittest

from tests.test_net_fork_session import start
from tools import net_contact_session as session, net_contact_wire as wire

K0, K1 = session.TAGS
POS = session.READY_AT


def notice(code=8753, value=2, seat=2, t=3):
    return wire.NOTICE.pack(wire.NOTICE_HEAD, seat, t, code, value, wire.NOTICE_HEAD+1)


def contact(**fields):
    event = dict.fromkeys(wire.CONTACT_FIELDS, 0)
    event.update(seat=2, seconds=10, serial=11, group=4, unit=4, upgrade=24, n=3, reason=1,
                 gx=wire.NOTICE_HEAD)
    event.update(fields)
    return wire.CONTACT.pack(wire.CONTACT_HEAD, *event.values(), wire.CONTACT_HEAD+1)


def ready(seat=2, t=3):
    raw = start(seat, t)
    return raw[:POS]+notice(value=seat, seat=seat, t=t)+raw[POS:]


class ContactWireTests(unittest.TestCase):
    def test_legacy_and_diagnostic_order(self):
        data = ready() + contact() + notice(1002, -5, t=20) + notice(1005, -3, t=21)
        restored, events = wire.split(memoryview(data))
        self.assertEqual(restored, start(2))
        self.assertEqual([e['offset'] for e in events], [POS]+[len(restored)]*3)
        self.assertEqual(events[1]['gx'], wire.NOTICE_HEAD)
        sections = session.segments(data + ready(1), K1)
        self.assertEqual([s[0] for s in sections], [start(2), start(1)])
        self.assertEqual([e['label'] for e in sections[0][1]],
                         ['XS ready', 'ranged_tower', 'gold', 'stone'])
        self.assertEqual(sections[0][1][2]['value'], -5)
        with self.assertRaises(ValueError):
            session.segments(data, K0)

    def test_adjacent_early_notices_and_repeated_matching_starts(self):
        early = notice(947, -3, seat=3, t=1)
        groups = session.segments(ready(2) + early + ready(3) + ready(3), K0)
        self.assertEqual([len(v) for _, v in groups], [1, 2, 1])
        self.assertEqual(groups[1][1][0]['label'], 'wood')

    def test_late_contact_before_slow_restart_and_distinct_seats(self):
        gold = notice(1002, -5, t=9)
        wood = notice(947, -3, t=1)
        groups = session.segments(ready()+gold+contact()+wood+ready(t=11), K1)
        self.assertEqual([[r['label'] for r in rows] for _, rows in groups],
                         [['XS ready', 'gold', 'ranged_tower'], ['wood', 'XS ready']])
        groups = session.segments(ready()+gold+ready(seat=3, t=11), K0)
        self.assertEqual([len(rows) for _, rows in groups], [2, 1])

    def test_never_guess_which_same_seat_start_wrote_a_notice(self):
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            session.segments(ready()+notice(1002, -5, t=9)+ready(t=11), K0)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            session.segments(ready()+contact(seat=3)+ready(seat=3, t=11), K1)

    def test_reject_damage_even_at_the_end(self):
        for frame in (contact(), notice()):
            for n in range(1, len(frame)):
                with self.assertRaises(ValueError):
                    wire.split(ready()+frame[:n])
            with self.assertRaises(ValueError):
                wire.split(frame[:-1]+b'\xff')
        for item in (b'X'*64, notice(seat=0), notice(seat=9), notice(t=-1), notice(code=0),
                     contact(ram=2), contact(n=0), contact(reason=0), contact(spears=-1)):
            with self.assertRaises(ValueError):
                wire.split(item)
        with self.assertRaises(TypeError):
            wire.split('abc')

    def test_reject_wrong_variant_timing_or_identity(self):
        for data in (start(2), start(2)+notice(), ready()+notice(), ready()+notice(code=800),
                     ready()+contact(seat=1), ready()+contact(group=7), ready()+contact(serial=0),
                     ready()+contact()+contact(seconds=9), contact()+ready(), b'', struct.pack('<i', 123)):
            with self.assertRaises(ValueError):
                session.segments(data, K1)
        self.assertEqual(session.segments(ready()+contact(group=8, serial=0, reason=8), K1)
                         [0][1][-1]['label'], 'scout_under_fire')
