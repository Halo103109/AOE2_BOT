"""Execute the generated scout rules. Roster changes are staged by hand, not by the game."""
from hashlib import sha256
import json
import re
import unittest
from unittest import mock

from tests import contact_stub
from tests.contact_stub import Field, obj
from tests.test_net_contact_wire import contact, notice, ready
from tools import (native_inventory, net_contact_link as link, net_contact_per as c,
                   net_contact_wire as wire, net_per as p, net_scout_identity as s, teacher_flow)

NEW = s.program()
ROWS = teacher_flow.parse(NEW.render())[0]
T0 = 10000


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


class Scouts(Field):
    """One AI's goals across several scout turns, on the candidate or on K1."""

    def __init__(self, *, k1=False, cold=-1):
        super().__init__()
        self.k1, self.frames = k1, []
        self.g.update({g: cold for g in s.GOALS})
        self.g.update({p.SELF: 1, p.NOW: 10, 16: 6})

    def run(self, label):
        if getattr(self, 'k1', True):
            return super().run(label)
        with mock.patch.multiple(contact_stub, ROWS=ROWS, ADDRESSES=NEW.labels):
            return super().run(label)

    def act(self, expr):
        op, *a = expr
        if op == 'up-set-indirect-goal' and not self.k1:
            dst = self.rhs(*a[:2])
            if dst in s.GOALS:
                assert s.OWNERS <= dst < s.UNTILS + s.CAPACITY
                self.g[dst] = self.rhs(*a[2:])
                return None
        if op == 'up-add-object-by-id' and self.rhs(*a[1:]) not in self.targets:
            return None  # the engine adds nothing for an object that is gone
        if op == 'xs-script-call' and a[0].strip('"') == s.RECORDER.lower():
            self.frames.append(s.FRAME.pack(s.HEAD, *(self.g[g] for g in s.TRACE), s.HEAD+1))
        return super().act(expr)

    def turn(self, uid, slot, t, *, hit=1, action=0, cls=947, hp=50, at=(3000, 3000),
             chosen=None, listed=True):
        """The script picked `chosen` (var72). `uid` is the object actually selected."""
        chosen = uid if chosen is None else chosen
        self.selected = obj(uid, cls, at, player=1, **{
            'under-attack': hit, 'attacker-count': 0, 'action': action, 'target-class-id': 904})
        self.selected['hitpoints'] = hp
        self.targets = {uid: self.selected} if listed else {}
        self.g.update(var72=chosen, vartmp2888=1, vartmp2882=cls, var5152=slot, timemilli=t)
        self.pos(84, at)
        self.actions(c.scout_inputs() if self.k1 else s.scout_inputs())
        before = len(self.orders)
        return self.run('scout'), len(self.orders) - before

    def live(self):
        return {self.g[s.OWNERS+i]: self.g[s.UNTILS+i] for i in range(s.CAPACITY)
                if self.g[s.OWNERS+i] > 0}


SENT, HELD, NATIVE = (7630, 1), (7630, 0), (7394, 0)


class IdentityTests(unittest.TestCase):
    def test_k1_defects_reproduce_and_candidate_fixes_both(self):
        for k1, replaced, moved in ((True, HELD, SENT), (False, SENT, HELD)):
            f = Scouts(k1=k1)
            self.assertEqual(f.turn(501, 3, T0), SENT)
            self.assertEqual(f.turn(502, 3, T0+100), replaced)
            f = Scouts(k1=k1)
            self.assertEqual(f.turn(501, 3, T0), SENT)
            self.assertEqual(f.turn(501, 4, T0+100), moved)

    def test_same_scout_boundary(self):
        for k1 in (True, False):
            f = Scouts(k1=k1)
            self.assertEqual([f.turn(501, 3, T0+dt) for dt in (0, 1, 1999, 2000, 2001, 3999, 4000)],
                             [SENT, HELD, HELD, SENT, HELD, HELD, SENT])

    def test_replacement_keeps_both_deadlines(self):
        f = Scouts()
        f.turn(501, 3, T0)
        self.assertEqual(f.turn(502, 3, T0+100), SENT)
        self.assertEqual(f.live(), {501: T0+2000, 502: T0+2100})
        self.assertEqual(f.turn(502, 3, T0+2099), HELD)
        self.assertEqual(f.turn(502, 3, T0+2100), SENT)

    def test_same_id_returns_after_retirement(self):
        f = Scouts()
        f.turn(501, 3, T0)
        f.turn(502, 3, T0+100)
        self.assertEqual(f.turn(501, 7, T0+1999), HELD)
        self.assertEqual(f.turn(501, 7, T0+2000), SENT)
        self.assertEqual(f.live(), {501: T0+4000, 502: T0+2100})

    def test_reordered_roster_never_repeats_an_order(self):
        f = Scouts()
        ids = (501, 502, 503)
        self.assertEqual([f.turn(u, i, T0) for i, u in enumerate(ids)], [SENT]*3)
        for shift in (1, 2, 5):
            self.assertEqual([f.turn(u, (i+shift) % 12, T0+100*shift) for i, u in enumerate(ids)],
                             [HELD]*3)
        self.assertEqual(len(f.live()), 3)

    def test_two_scouts_in_separate_slots_stay_independent(self):
        for k1 in (True, False):
            f = Scouts(k1=k1)
            self.assertEqual([f.turn(501, 3, T0), f.turn(502, 4, T0+500), f.turn(501, 3, T0+1999),
                              f.turn(501, 3, T0+2000), f.turn(502, 4, T0+2499), f.turn(502, 4, T0+2500)],
                             [SENT, SENT, HELD, SENT, HELD, SENT])

    def test_unconfirmed_identity_writes_nothing(self):
        for bad in (dict(chosen=502), dict(chosen=0), dict(uid=-1), dict(hp=0), dict(slot=-1),
                    dict(slot=12), dict(cls=904)):
            f = Scouts()
            self.assertEqual(f.turn(**{'uid': 501, 'slot': 3, 't': T0, **bad}), NATIVE, bad)
            self.assertEqual((f.live(), f.calls), ({}, []))
        f = Scouts()
        self.assertEqual(f.turn(501, 3, T0, listed=False), HELD)  # vanished before the order
        self.assertEqual((f.live(), f.calls), ({}, []))
        self.assertEqual(f.turn(501, 3, T0+1), SENT)

    def test_full_table_falls_back_without_eviction(self):
        f = Scouts()
        for i in range(s.CAPACITY):
            self.assertEqual(f.turn(600+i, 3, T0+i), SENT)
        full = f.live()
        self.assertEqual(len(full), s.CAPACITY)
        self.assertEqual(f.turn(700, 3, T0+100), NATIVE)
        self.assertEqual(f.live(), full)
        self.assertTrue(all(f.turn(u, 5, T0+200) == HELD for u in full))
        # The first expiry frees exactly one record.
        self.assertEqual(f.turn(700, 3, T0+2000), SENT)
        self.assertEqual(set(f.live()), set(full) - {600} | {700})

    def test_new_match_starts_without_cooldowns(self):
        for cold in (-1, 0):
            f = Scouts(cold=cold)
            self.assertEqual(f.turn(501, 3, 0), SENT)
            self.assertEqual(f.live(), {501: 2000})
        # Even if goals survived, a deadline beyond the window is not a cooldown.
        f = Scouts()
        f.turn(501, 3, 900000)
        self.assertEqual(f.turn(501, 3, 50), SENT)
        self.assertEqual(f.live(), {501: 2050})

    def test_exploration_worker_attack_and_distance_match_k1(self):
        cases = (dict(hit=0), dict(hit=0, action=600), dict(hit=1, action=600), dict(cls=912),
                 dict(cls=900), dict(cls=904), dict(at=(1050, 3000)), dict(at=(1300, 3000)),
                 dict(at=(-1, 3000)), dict(at=(9000, 9000)))
        for case in cases:
            old, new = Scouts(k1=True), Scouts()
            self.assertEqual(old.turn(501, 3, T0, **case), new.turn(501, 3, T0, **case), case)
            self.assertEqual((old.orders, old.sn), (new.orders, new.sn))
            self.assertEqual(old.calls, new.calls[:1])
        f = Scouts()
        self.assertEqual(f.turn(501, 3, T0, hit=0), NATIVE)
        self.assertEqual(f.turn(501, 3, T0, hit=0, action=600), HELD)
        f.turn(501, 3, T0)
        self.assertEqual(f.orders, [('action-move', (2350, 3000), 1)])


class NeighbourTests(unittest.TestCase):
    def test_group_rules_are_k1s_and_ignore_the_table(self):
        old = c.program()
        shared = old.labels['scout'] - c.START
        self.assertEqual(NEW.rows[:shared], old.rows[:shared])
        self.assertEqual({k: v for k, v in NEW.labels.items() if v < old.labels['scout']},
                         {k: v for k, v in old.labels.items() if v < old.labels['scout']})
        f = Scouts()
        f.turn(501, 3, T0)
        table = f.live()
        f.local.clear()  # K empties the list at #2094 before the group section
        f.actions(c.reset())
        f.tower()
        f.cover()
        self.assertEqual(f.run('guard'), 3029)
        self.assertEqual((f.orders[-1][0], f.g[c.REASON]), ('action-move', 1))
        self.assertEqual(f.live(), table)

    def test_only_scout_scratch_and_the_private_block_are_written(self):
        def written(rows):
            text = ''.join(rows)
            return set(map(int, re.findall(r'\(up-modify-goal (\d+) ', text)
                           + re.findall(r'\(up-get-indirect-goal g: \d+ (\d+)\)', text)))
        old = c.program()
        shared = old.labels['scout'] - c.START
        extra = written(NEW.rows[shared:]) - written(old.rows[shared:])
        self.assertTrue(extra and extra <= set(s.GOALS))
        self.assertFalse(set(s.GOALS) & set(range(13000, 13081)))
        self.assertEqual(s.FREE, s.GOALS[-1])
        self.assertEqual(s.occupied(old.render()), [])
        self.assertEqual(s.occupied('(up-modify-goal 13100 c:= 1)(goal 213101 1)(goal 13140 1)'), [13100])
        info = native_inventory.checked(NEW.render().encode())
        self.assertLessEqual(info['max_elements'], 32)
        self.assertEqual(info['footprints']['direct_orders'], 4)
        self.assertLess(c.START + len(NEW.rows), 10000)


class FrozenTests(unittest.TestCase):
    def test_k0_and_k1_generation_unchanged(self):
        # Computed on main a0a56f91 before this module existed.
        old = c.program()
        self.assertEqual(
            [digest(x) for x in (old.render(), json.dumps(old.labels, sort_keys=True), link.loggers(),
                                 link.loggers(control=True), '\n'.join(c.scout_inputs()))],
            ['04cf1a02fdbccf9b2ba986f564891dff7efcf5d804448fa4a9fc2066efeb0f31',
             '02deae3288f6f2571dca72a2d73f2e3dc0f9bbaf5fabb3a52befb58bce4601d2',
             '3345d296888db23d2cb90611ec52a9de32515dda8c8abb1af4535a455976765c',
             '89924d7185c3269be2e9d3ab64cd1aeaee03b0c5dc7e4bfa913bb6689dcdc960',
             '7359dbf94fb9be4f71a2d7b330014858f8de0176bd9d75b2f5e016932356e26b'])
        self.assertFalse(s.evidence()['packaged'] or s.evidence()['tested_in_game'])


class TraceTests(unittest.TestCase):
    def test_same_place_and_time_now_distinguishable(self):
        f = Scouts()
        f.turn(501, 3, T0)
        f.turn(502, 4, T0)
        self.assertEqual(f.calls, ['"abscoutrecord"', f'"{s.RECORDER.lower()}"']*2)
        rest, events = s.split(b''.join(f.frames))
        self.assertEqual(rest, b'')
        self.assertEqual([(e['unit'], e['roster'], e['until']) for e in events],
                         [(501, 3, T0+2000), (502, 4, T0+2000)])
        self.assertEqual([(e['gx'], e['gy'], e['goalx'], e['goaly']) for e in events],
                         [(3000, 3000, 2350, 3000)]*2)

    def test_frozen_reader_receives_the_original_stream(self):
        frame = s.FRAME.pack(s.HEAD, 1, 10, 501, 3, 12000, 3000, 3000, 2350, 3000, s.HEAD+1)
        # A magic number inside another record's payload is data, not a header.
        parts = [ready(), contact(gx=s.HEAD), notice(1002, -5, t=20)]
        rest, events = s.split(parts[0] + frame + parts[1] + frame + parts[2])
        self.assertEqual(rest, b''.join(parts))
        self.assertEqual([e['offset'] for e in events], [len(parts[0]), len(parts[0]+parts[1])])
        self.assertEqual(len(wire.split(rest)[1]), 3)
        with self.assertRaises(ValueError):
            wire.split(frame)
        for bad in (frame[:-4], frame[:2], frame[:-4]+b'\0\0\0\0', b'\1\0\0\0'+frame,
                    s.FRAME.pack(s.HEAD, 1, 10, 0, 3, 12000, 1, 1, 1, 1, s.HEAD+1)):
            with self.assertRaises(ValueError):
                s.split(bad)

    def test_logger_writes_every_field_once(self):
        text = s.logger()
        self.assertEqual(len(s.TRACE), len(s.FIELDS))
        self.assertEqual(text.count('xsWriteInt('), len(s.FIELDS)+2)
        self.assertNotIn('xsSetGoal', text)
        self.assertNotIn(s.RECORDER, link.loggers().decode())


if __name__ == '__main__':
    unittest.main()
