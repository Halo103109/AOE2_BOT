"""Execute the generated scout rules. Roster changes are staged by hand, not by the game."""
from hashlib import sha256
from copy import deepcopy
import json
import re
import unittest
from unittest import mock

from tests.contact_stub import Field, obj
from tests.test_net_contact_wire import contact, notice, ready
from tests.test_net_infantry_commit import HostSteps, host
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
        # The shared command double now binds a program per instance. Keep
        # this candidate independent of both frozen K1 and route recheck.
        if not k1:
            self.labels, self.rows = NEW.labels, ROWS
        self.g.update({g: cold for g in s.GOALS})
        self.g.update({p.SELF: 1, p.NOW: 10, 16: 6})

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
             chosen=None, listed=True, player=1, roster_owner=1, seat=1, resolved=None):
        """The script picked `chosen` (var72). `uid` is the object actually selected."""
        chosen = uid if chosen is None else chosen
        self.selected = obj(uid, cls, at, player=player, **{
            'under-attack': hit, 'attacker-count': 0, 'action': action, 'target-class-id': 904})
        self.selected['hitpoints'] = hp
        self.targets = {uid: self.selected} if listed else {}
        if resolved is not None:
            # Simulate a stale/replaced ID lookup between the inputs and the
            # actual local command list, even if that list has length one.
            self.targets[uid] = dict(self.selected, **resolved)
        self.g.update(var72=chosen, vartmp2888=roster_owner, vartmp2882=cls, var5152=slot, timemilli=t)
        self.g[p.SELF] = seat
        self.pos(84, at)
        before = len(self.orders)
        return self.enter(), len(self.orders) - before

    def enter(self):
        self.actions(c.scout_inputs() if self.k1 else s.scout_inputs())
        return self.run('scout')

    def live(self):
        if self.g[s.LAST_TIME] == s.REWOUND:
            return {}
        return {self.g[s.OWNERS+i]: self.g[s.UNTILS+i] for i in range(s.CAPACITY)
                if self.g[s.OWNERS+i] > 0 and 0 < self.g[s.UNTILS+i]-self.g['timemilli'] <= s.COOLDOWN}

    def table(self):
        return tuple(self.g[k] for k in range(s.OWNERS, s.UNTILS+s.CAPACITY))


SENT, HELD, NATIVE = (7630, 1), (7630, 0), (7394, 0)


class LinkedScouts(HostSteps, Scouts):
    """Enter through #7393 of the public synthetic host, with the reads that were linked there."""

    def __init__(self, script, **kw):
        super().__init__(**kw)
        self.script = script

    def enter(self):
        return self.run('scout')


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

    def test_stale_roster_owner_and_foreign_selected_object_fail_closed(self):
        for change in (dict(player=2), dict(player=0), dict(player=-1), dict(player=9),
                       dict(roster_owner=2), dict(seat=2), dict(seat=0),
                       dict(player=2, roster_owner=2, seat=2), dict(chosen=502), dict(uid=0),
                       dict(hp=-1), dict(t=-1)):
            for cold in (-1, 0):
                f = Scouts(cold=cold)
                f.turn(501, 3, T0)
                before = f.table(), list(f.orders), list(f.calls), list(f.frames), f.g[s.LAST_TIME]
                # Check raw rows, not just the live view: an invalid scout may
                # not clear an expired row or create a new cooldown/log.
                self.assertEqual(f.turn(**{'uid': 501, 'slot': 3, 't': T0+2001, **change}), NATIVE, change)
                self.assertEqual((f.table(), f.orders, f.calls, f.frames, f.g[s.LAST_TIME]), before, change)

    def test_command_list_reselect_rejects_foreign_replaced_dead_or_unknown_object(self):
        for resolved in ({'player': 2}, {'player': -1}, {'player': 0}, {'unique-id': 999},
                         {'unique-id': 0}, {'hitpoints': 0}, {'hitpoints': -1}):
            f = Scouts()
            f.turn(501, 3, T0)
            before = f.table(), list(f.orders), list(f.calls), list(f.frames)
            self.assertEqual(f.turn(501, 3, T0+2001, resolved=resolved), HELD, resolved)
            self.assertEqual((f.table(), f.orders, f.calls, f.frames), before, resolved)
            self.assertEqual(f.turn(501, 3, T0+2002), SENT)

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

    def test_short_clock_rewind_invalidates_even_apparently_live_deadlines(self):
        f = Scouts()
        self.assertEqual(f.turn(501, 3, 0), SENT)
        self.assertEqual(f.turn(502, 4, 100), SENT)
        self.assertEqual(f.turn(501, 3, 1000), HELD)
        # The old 2000 deadline is still within (50, 2050]. Time alone would
        # not reject it without the observed backward clock.
        self.assertEqual(f.turn(501, 7, 50), SENT)
        self.assertEqual(f.live(), {501: 2050})
        self.assertEqual(f.turn(502, 4, 60), SENT)
        self.assertEqual(f.turn(501, 1, 2049), HELD)
        self.assertEqual(f.turn(501, 1, 2050), SENT)

    def test_rewind_order_clears_the_other_scouts_old_rows(self):
        def replay(rows=None):
            f = Scouts()
            f.rows = rows or f.rows
            return [f.turn(501, 3, 0), f.turn(502, 4, 10), f.turn(501, 3, 1000), f.turn(501, 3, 50),
                    f.turn(502, 4, 60)], f.live()
        self.assertEqual(replay(), ([SENT, SENT, HELD, SENT, SENT], {501: 2050, 502: 2060}))
        # Without the clearing, 502's old deadline 2010 lies within 60+2000 and still holds.
        clears = tuple(('up-modify-goal', str(g), 'c:=', '0') for g in range(s.OWNERS, s.UNTILS+s.CAPACITY))
        broken = [(facts, tuple(a for a in acts if a not in clears) if set(clears) <= set(acts) else acts)
                  for facts, acts in ROWS]
        self.assertEqual(sum(a != b for a, b in zip(broken, ROWS)), 1)
        self.assertEqual(replay(broken)[0], [SENT, SENT, HELD, SENT, HELD])

    def test_overlong_deadline_is_not_a_cooldown(self):
        """Staged corruption: no regular order can write a deadline beyond the window."""
        for extra, want in ((0, HELD), (1, SENT), (10**6, SENT)):
            f = Scouts()
            f.turn(501, 3, T0)
            f.g[s.UNTILS + [f.g[g] for g in range(s.OWNERS, s.UNTILS)].index(501)] = T0+100+s.COOLDOWN+extra
            self.assertEqual(f.turn(501, 3, T0+100), want)

    def test_unobserved_rewind_holds_at_most_one_window(self):
        """Known limit: nobody verified a scout between the order and the rewind."""
        f = Scouts()
        self.assertEqual([f.turn(501, 3, t) for t in (0, 50, 1999, 2000)], [SENT, HELD, HELD, SENT])
        f = Scouts()
        f.turn(501, 3, 0)
        f.turn(501, 3, 3000, hit=0)  # Observed high clock.
        self.assertEqual(f.turn(501, 3, 50), SENT)

    def test_clock_rewind_without_send_or_with_invalid_late_target(self):
        for case, expected in ((dict(hit=0), NATIVE), (dict(resolved={'player': 2}), HELD)):
            f = Scouts()
            f.turn(501, 3, 0)
            f.turn(501, 3, 1000)
            before = f.table(), list(f.orders), list(f.calls), list(f.frames)
            self.assertEqual(f.turn(501, 3, 50, **case), expected)
            self.assertEqual(f.g[s.LAST_TIME], s.REWOUND)
            self.assertEqual((f.table(), f.orders, f.calls, f.frames), before)
            # Passing the old high-water clock cannot resurrect the old row.
            self.assertEqual(f.turn(501, 3, 1100), SENT)
            self.assertEqual(f.live(), {501: 3100})

    def test_consistent_restore_keeps_the_saved_clock_and_cooldown(self):
        f = Scouts()
        f.turn(501, 3, T0)
        self.assertEqual(f.turn(501, 3, T0+100), HELD)
        saved = deepcopy(f)
        self.assertEqual(f.turn(501, 3, T0+2000), SENT)
        # A consistent restored snapshot includes its old LAST_TIME as well
        # as the per-ID deadlines, unlike a bare clock rewind with new goals.
        self.assertEqual(saved.turn(501, 7, T0+200), HELD)
        self.assertEqual(saved.live(), {501: T0+2000})
        self.assertEqual(saved.turn(501, 8, T0+2000), SENT)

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
    def test_frozen_route_and_scout_programs_coexist_as_separate_instances(self):
        frozen, route, scout = Scouts(k1=True), Field(recheck=True), Scouts()
        base, reroute = c.program(), c.program(recheck=True)
        self.assertEqual((frozen.labels, frozen.rows), (base.labels, teacher_flow.parse(base.render())[0]))
        self.assertEqual((route.labels, route.rows), (reroute.labels, teacher_flow.parse(reroute.render())[0]))
        self.assertEqual((scout.labels, scout.rows), (NEW.labels, ROWS))
        self.assertEqual(frozen.turn(501, 3, T0), SENT)
        self.assertEqual(scout.turn(501, 3, T0), SENT)
        route.tower()
        route.cover()
        self.assertEqual(route.run('guard'), 3029)
        self.assertEqual(route.orders[-1][0], 'action-move')
        # Same runtime: the frozen slot-based behaviour is still distinct
        # from the scout identity candidate's behaviour after a roster swap.
        self.assertEqual(frozen.turn(502, 3, T0+100), HELD)
        self.assertEqual(scout.turn(502, 3, T0+100), SENT)
        self.assertEqual(scout.live(), {501: T0+2000, 502: T0+2100})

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
        self.assertFalse(set(s.GOALS) & set(c.ROUTE_GOALS))
        self.assertEqual(s.FREE, s.GOALS[-1])
        self.assertEqual(s.occupied(old.render()), [])
        self.assertEqual(s.occupied('(up-modify-goal 13100 c:= 1)(goal 213101 1)(goal 13140 1)'), [13100])
        # Multi-goal commands that start below the block. Unknown commands count as four goals.
        for text, goals in (('(up-get-search-state 13098)', [13100, 13101]), ('(up-get-point position-self 13099)', [13100]),
                            ('(up-copy-point 13099 82)', [13100]), ('(UP-GET-SEARCH-STATE 13097)', [13100]),
                            ('(defconst gl-spot 13099)', [13100, 13101, 13102]), ('(up-get-guard-state 13099)', [13100, 13101, 13102]),
                            ('(defrule (true) => (up-copy-point 82 13099))', [13100]),
                            ('(up-copy-point 13098 82)', []), ('(up-get-search-state 13096)', []),
                            ('(up-modify-goal 13099 c:= 1)', []), ('(up-get-point-distance 82 84 13099)', [])):
            self.assertEqual(s.occupied(text), goals, text)
        # Indirect addressing is out of reach, and says so.
        self.assertEqual(s.occupied('(up-modify-goal 100 c:= 13090)(up-modify-goal 100 c:+ 10)'), [])
        self.assertTrue(any('indirect' in line for line in s.evidence()['blocked']))
        self.assertEqual(len(s.scout_inputs()) - len(c.scout_inputs()), 2)
        info = native_inventory.checked(NEW.render().encode())
        self.assertLessEqual(info['max_elements'], 32)
        self.assertEqual(info['footprints']['direct_orders'], 4)
        self.assertLess(c.START + len(NEW.rows), 10000)


class LinkTests(unittest.TestCase):
    def linked(self, size=14):
        return teacher_flow.parse(link.dry_link(host(size), s.program(), s.GOALS, synthetic=True)[0].decode())[0]

    def test_linked_hook_matches_the_fragment(self):
        turns = [(501, 3, 0, {}), (502, 3, 100, {}), (501, 4, 200, {}), (501, 4, 1999, {}), (501, 4, 2000, {}),
                 (503, 5, 2100, dict(hit=0)), (503, 5, 2100, dict(hit=0, action=600)), (504, 6, 2200, dict(hp=0)),
                 (504, 6, 2200, dict(player=2)), (504, 6, 2200, dict(roster_owner=2)), (504, 6, 2200, dict(cls=904)),
                 (504, 12, 2200, {}), (504, 6, 2200, dict(listed=False)), (504, 6, 50, {}), (501, 4, 60, {})]
        for size in (12, 14):
            a, b = Scouts(), LinkedScouts(self.linked(size))
            ends = []
            for uid, slot, ms, kw in turns:
                ends.append(a.turn(uid, slot, T0+ms, **kw))
                self.assertEqual(b.turn(uid, slot, T0+ms, **kw), ends[-1], (size, uid, ms, kw))
                self.assertEqual((a.table(), a.orders, a.calls, a.sn), (b.table(), b.orders, b.calls, b.sn))
            self.assertEqual({SENT, HELD, NATIVE}, set(ends))
            self.assertEqual(b.g[20000], len(turns))  # The native condition ran once per entry.
            self.assertEqual(b.frames, a.frames)

    def test_k1_reads_at_the_hook_would_disable_the_candidate(self):
        """The shared link used to add only K1's reads. The owner was never read, so nothing was ever ordered."""
        with mock.patch.object(s.Program, 'scout_inputs', c.Program.scout_inputs):
            old = self.linked()
        self.assertEqual(LinkedScouts(old).turn(501, 3, T0), NATIVE)
        self.assertEqual(LinkedScouts(self.linked()).turn(501, 3, T0), SENT)
        k1 = teacher_flow.parse(link.patch(host()).decode())[0]
        self.assertEqual(old[7393][1][:-1], k1[7393][1][:-1])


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
