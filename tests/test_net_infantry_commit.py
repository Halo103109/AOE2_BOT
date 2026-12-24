"""Execute the generated infantry rules. Positions and time are staged by hand, not by the game."""
import csv
from functools import lru_cache
from hashlib import sha256
import json
import random
import re
import unittest
from unittest import mock

from tests.contact_stub import Field, obj
from tools import (native_inventory, net_contact_link as link, net_contact_per as c,
                   net_infantry_commit as n, teacher_flow)

OLD, NEW = c.program(), n.program()
OLD_ROWS, ROWS = (teacher_flow.parse(q.render())[0] for q in (OLD, NEW))
INFANTRY, ARCHER = 906, 900


class Group(Field):
    """One melee group over several scans, on the candidate or on K1."""

    def __init__(self, *, k1=False, size=12, cls=INFANTRY, ranged=False, group=6, cold=-1):
        self.k1 = k1
        super().__init__(ranged, size, group)
        self.labels, self.rows = (OLD.labels, OLD_ROWS) if k1 else (NEW.labels, ROWS)
        self.g.update({g: cold for g in n.GOALS})
        self.g['var108'] = cls
        for s in self.soldiers:
            s['class-id'] = cls
            s['attacker-count'] = 0
        self.g['var132'] = 1

    def run(self, label):
        # Bind the exact generated program to this instance on both the
        # original and the integrated command double. Never patch global rows.
        pc = self.labels[label]
        for _ in range(1500):
            if pc < c.START:
                return pc
            facts, actions = self.rows[pc-c.START]
            pc += 1
            if all(self.fact(f) for f in facts):
                for cmd in actions:
                    dest = self.act(cmd)
                    if dest is not None:
                        pc = dest
                        break
        raise AssertionError('nonterminating branch')

    def fact(self, expr):
        if expr[0] == 'up-point-explored':
            return self.visible and not self.selected.get('fog')
        return super().fact(expr)

    def act(self, expr):
        if expr[0] == 'up-set-indirect-goal' and not self.k1:
            dst = self.rhs(*expr[1:3])
            if dst in n.GOALS:
                assert dst in n.UIDS + n.XS + n.YS  # Only bounded scratch receipts.
                self.g[dst] = self.rhs(*expr[3:])
                return None
        if expr[:2] == ('up-get-object-data', 'object_data-attacker-count') and 'attacker-count' not in self.selected:
            return None  # failed read leaves the goal unwritten
        if expr[0] == 'up-set-target-object':
            i = self.rhs(*expr[2:])
            if not 0 <= i < len(self.local) or self.local[i].get('stale'):
                return None  # failed selection leaves the previous object selected
        return super().act(expr)

    def reset(self):
        if self.k1:
            self.actions(c.reset())
        else:
            assert self.run('reset') == 1886

    def damage(self, hit=1, count=0):
        """#1904 for one soldier that the native loop has selected."""
        self.selected = {'under-attack': hit, 'attacker-count': count}
        self.actions(c.damage())

    def tower(self, x=3900, y=3000, uid=77, reach=10, cls=952, hp=50):
        self.selected = self.targets[uid] = obj(uid, cls, (x, y), base=79, hitpoints=hp)
        self.g.update(vartmp3264=uid, vartmp3265=reach)
        assert self.run('tower') == 2078

    def scan(self, *foes, hit=1, count=0, buildings=(), raw=()):
        """One group scan in K's order: reset, damage, buildings, cover, units, guard."""
        self.local.clear()
        self.targets.clear()
        self.reset()
        self.damage(hit, count)
        for b in buildings:
            self.tower(**b)
        self.cover()
        for e in raw:
            self.target(e, filtered=False)
        for e in foes:
            self.target(e)
        before = len(self.orders)
        end = self.run('guard')
        new = self.orders[before:]
        return end, new[0][0] if new else None, self.g[c.REASON]


def archer(dx=200, uid=60, **kw):
    return obj(uid, kw.pop('cls', ARCHER), (3000+dx, 3000), **kw)


KEEP, HOME = (c.MELEE, None, 0), (1873, 'action-move', 7)
FIGHT, HOLD, WAIT = (1873, 'attack', 5), (1873, 'action-stop', 9), (1873, None, 0)


class CommitTests(unittest.TestCase):
    def both(self, scene, old, new):
        """`scene` receives a fresh group and returns the scan result."""
        self.assertEqual(scene(Group(k1=True)), old)
        f = Group()
        self.assertEqual(scene(f), new)
        self.assertEqual(f.sn, {'sn-target-point-adjustment': 5, 'sn-focus-player': 7})
        return f

    def test_reported_boundary(self):
        for dx, old, new in ((170, FIGHT, FIGHT), (175, FIGHT, FIGHT), (176, HOME, KEEP),
                             (200, HOME, KEEP), (300, HOME, KEEP), (301, HOME, HOME),
                             (650, HOME, HOME)):
            with self.subTest(dx=dx):
                f = self.both(lambda g: g.scan(archer(dx)), old, new)
                if new == KEEP:
                    self.assertEqual((f.orders, f.calls), ([], []))

    def test_reported_rescans(self):
        """K1 walks home, then stops again and again. The candidate never leaves the foe."""
        def chain(f, times=8):
            seen = []
            for _ in range(times):
                x = f.pos(363)[0]
                result = f.scan(obj(60, ARCHER, (x+200, 3000)))
                seen.append(result)
                if result[1] == 'action-move':
                    f.pos(363, f.orders[-1][1])
                    for s in f.soldiers:
                        s['precise-x'], s['precise-y'] = f.pos(363)
                f.g['timemilli'] += 1500
            return seen, f.pos(363)[0]
        f = Group(k1=True)
        f.pos(82, (10, 30))
        old, x = chain(f)
        self.assertEqual(old, [HOME]*4 + [HOLD]*4)
        self.assertEqual(x, 1000)
        f = Group()
        self.assertEqual(chain(f), ([KEEP]*8, 3000))
        self.assertEqual((f.orders, f.calls), ([], []))

    def test_each_rescan_needs_fresh_evidence(self):
        f = Group()
        steps = ((dict(), KEEP), (dict(buildings=[dict(x=4400)]), HOME), (dict(), KEEP),
                 (dict(raw=[archer(700, 61)]), HOME), (dict(), KEEP))
        for kw, want in steps:
            self.assertEqual(f.scan(archer(), **kw), want)
            f.g['timemilli'] += 1500
        # Nothing scanned this time. Earlier sightings must not carry over.
        self.assertEqual(f.scan(), HOME)

    def test_numbers(self):
        for size, native, new in ((3, 1, HOME), (4, 1, KEEP), (7, 2, HOME), (8, 2, KEEP),
                                  (12, 0, HOME), (12, 4, HOME), (12, 3, KEEP)):
            with self.subTest(size=size, native=native):
                def scene(k1):
                    f = Group(k1=k1, size=size)
                    f.g['var132'] = native
                    return f.scan(archer())
                self.assertEqual((scene(True), scene(False)), (HOME, new))

    def test_stragglers_and_unfit_soldiers_are_not_support(self):
        changes = dict(far={'precise-x': 2600}, dead={'hitpoints': 0}, ram={'class-id': 913},
                       lost={'precise-x': -1}, stale={'stale': True})
        for name, change in changes.items():
            for fit, want in ((3, HOME), (4, HOME if name in ('lost', 'stale') else KEEP)):
                with self.subTest(name=name, fit=fit):
                    f = Group()
                    for s in f.soldiers[fit:]:
                        s.update(change)
                    self.assertEqual(f.scan(archer()), want)
        f = Group()  # A failed selection between two good ones must not count twice.
        for i, s in enumerate(f.soldiers):
            s['stale'] = i not in (0, 5, 9)
        self.assertEqual(f.scan(archer()), HOME)

    def test_support_must_be_actual_own_alive_unique_units(self):
        for change in ({'unique-id': 0}, {'unique-id': -1}, {'player': 2}, {'player': 4},
                       {'player': -1}, {'player': 0}, {'hitpoints': -1}):
            with self.subTest(change=change):
                f = Group(size=4)
                f.soldiers[0].update(change)
                self.assertEqual(f.scan(archer()), HOME)
                self.assertLess(f.g[n.NEAR], n.EDGE)
        # A nonadjacent duplicate must never become the fourth supporter.
        for ids in ((111, 112, 111, 112), (111, 112, 113, 111)):
            f = Group(size=4)
            for soldier, uid in zip(f.soldiers, ids):
                soldier['unique-id'] = uid
            self.assertEqual(f.scan(archer()), HOME)
            self.assertLess(f.g[n.NEAR], n.EDGE)
        # Check remaining roster entries even if enough were counted first.
        f = Group(size=8)
        f.soldiers[0].update({'unique-id': f.soldiers[-1]['unique-id'], 'player': 2})
        self.assertEqual(f.scan(archer()), HOME)

    def test_bounded_roster_complete_or_retreat(self):
        f = Group(size=n.CAPACITY)
        f.g['var132'] = n.CAPACITY//n.EDGE
        self.assertEqual(f.scan(archer()), KEEP)
        self.assertEqual(f.g[n.NEAR], n.CAPACITY)
        self.assertEqual(set(f.g[g] for g in n.UIDS), {s['unique-id'] for s in f.soldiers})
        for size, claimed, enemies in ((n.CAPACITY+1, n.CAPACITY+1, 1), (12, 13, 1), (12, 12, n.CAPACITY//n.EDGE+1)):
            f = Group(size=size)
            f.g.update(var104=claimed, var132=enemies)
            self.assertEqual(f.scan(archer()), HOME)

    def test_unknown_soldier_position_near_the_map_corner(self):
        for lost, want in ((0, KEEP), (9, HOME)):
            f = Group()
            f.pos(363, (150, 150))
            f.pos(82, (30, 30))
            for i, s in enumerate(f.soldiers):
                s['precise-x'], s['precise-y'] = (-1, -1) if i < lost else (150, 150)
            self.assertEqual(f.scan(obj(60, ARCHER, (350, 150))), want)

    def test_path(self):
        for paths, want in (([5]*4, KEEP), ([6]*12, HOME), ([65535]*12, HOME), ([-1]*12, HOME), ([0]*12, HOME),
                            ([65535]*8 + [5]*4, KEEP), ([65535]*9 + [5]*3, HOME)):
            f = Group()
            f.paths = list(paths)
            self.assertEqual(f.scan(archer()), want, paths)
        f = Group()
        f.paths = [2]*12
        self.assertEqual(f.scan(archer()), KEEP)
        self.assertEqual(len(f.paths), 0)  # A complete bounded roster is checked.
        # A short scalar path does not justify a straggler whose entire local
        # approach envelope extends out of the assumed watch area.
        f = Group(size=4)
        for soldier in f.soldiers:
            soldier['precise-x'] = 3600
        f.paths = [4]*4
        self.assertEqual(f.scan(archer()), HOME)
        f = Group(size=4)
        for soldier in f.soldiers:
            soldier['precise-x'] = 2700
        f.paths = [1]*4  # Implausible for a five-tile geometric separation.
        self.assertEqual(f.scan(archer()), HOME)

    def test_foe_identity(self):
        cases = dict(
            unfiltered=lambda f: f.scan(raw=[archer()]),
            fogged=lambda f: f.scan(archer(fog=True)),
            nameless=lambda f: f.scan(archer(uid=-1)),
            nowhere=lambda f: f.scan(obj(60, ARCHER, (-1, -1))),
            cavalry=lambda f: f.scan(archer(cls=912)),
            horse_archer=lambda f: f.scan(archer(cls=936)),
            infantry=lambda f: f.scan(archer(cls=INFANTRY)),
            siege=lambda f: f.scan(archer(cls=913)),
            unknown_class=lambda f: f.scan(archer(cls=999)),
            ally=lambda f: f.scan(archer(player=4)),
            gaia=lambda f: f.scan(archer(player=0)))
        for name, scene in cases.items():
            with self.subTest(name):
                self.both(scene, HOME, HOME)

        def changed(edit):
            """The foe changes between the unit scan and the guard."""
            def scene(f):
                run = f.run
                def late(label):
                    if label == 'guard':
                        edit(f)
                    return run(label)
                f.run = late
                return f.scan(archer())
            return scene
        self.both(changed(lambda f: None), HOME, KEEP)
        for name, edit in dict(gone=lambda f: (f.targets.clear(), setattr(f, 'selected', archer(uid=99))),
                               died=lambda f: f.targets[60].update(hitpoints=0),
                               hidden=lambda f: f.targets[60].update(fog=True),
                               converted=lambda f: f.targets[60].update(player=1),
                               moved_far=lambda f: f.targets[60].update({'precise-x': 4500}),
                               moved_near=lambda f: f.targets[60].update({'precise-x': 3201}),
                               owner_changed=lambda f: (f.focus_enemy.add(3), f.targets[60].update(player=3))).items():
            with self.subTest(name):
                self.both(changed(edit), HOME, HOME)

    def test_foe_revalidated_after_support_path_queries(self):
        f = Group()
        original = f.act
        def late(expr):
            result = original(expr)
            if expr[0] == 'up-get-path-distance' and expr[-1] == str(n.WHO):
                f.targets[60]['precise-x'] = 4500
            return result
        f.act = late
        self.assertEqual(f.scan(archer()), HOME)

    def test_support_distance_receipt_cannot_authorize_changed_soldier(self):
        for changed in ({'player': 2}, {'unique-id': 999}, {'precise-x': 3700}, {'hitpoints': 0}):
            f = Group(size=4)
            original = f.act
            def late(expr):
                result = original(expr)
                if expr[0] == 'up-get-path-distance' and expr[-1] == str(n.WHO):
                    f.selected.update(changed)
                return result
            f.act = late
            self.assertEqual(f.scan(archer()), HOME, changed)

    def test_filtered_foe_must_be_the_one_counted(self):
        f = Group()
        f.scan(archer())
        f.g['timemilli'] += 1500
        f.g[n.SEEN] = 61
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual(f.g[c.REASON], 7)

    def test_filtered_scan_must_also_be_complete_and_consistent(self):
        for extra in (archer(500, 61), archer(), archer(201), archer(200, 60, player=3),
                      archer(500, 61, hitpoints=-1)):
            f = Group()
            f.reset()
            f.damage()
            f.cover()
            f.target(archer())
            f.selected = f.targets[extra['unique-id']] = extra
            f.g.update(vartmp3356=extra['class-id'], ___ra3___=2306)
            self.assertEqual(f.run('unit'), 9205)
            self.assertEqual(f.run('guard'), 1873)
            self.assertEqual(f.g[c.REASON], 7)

    def test_other_threats(self):
        for name, extra, want in (
                ('second archer', archer(900, 61), HOME), ('monk', archer(-500, 61, cls=918), HOME),
                ('unknown class', archer(500, 61, cls=999), HOME),
                ('fogged', archer(900, 61, fog=True), HOME),
                ('no position', obj(61, ARCHER, (-1, -1)), HOME),
                ('worker', archer(500, 61, cls=904), HOME),
                ('corpse', archer(500, 61, hitpoints=0), KEEP),
                ('hp unknown', archer(500, 61, hitpoints=-1), HOME),
                ('owner unknown', archer(500, 61, player=-1), HOME),
                ('beyond the watch', archer(1001, 61), HOME)):
            for filtered in (True, False):
                with self.subTest(name, filtered=filtered):
                    def scene(f):
                        return f.scan(archer(), extra) if filtered else f.scan(archer(), raw=[extra])
                    self.both(scene, HOME, want)

    def test_buildings(self):
        # Even if center and foe appear to clear a building, the scalar path
        # query does NOT prove every supporting soldier's actual route is safe.
        for x in (3900, 4500, 4501, 1499, 1500, 7000):
            for cls in (952, 982, 909):  # tower, and two firing buildings K1 does not track
                with self.subTest(x=x, cls=cls):
                    # K1 stops instead of walking home when a tower covers the way back.
                    old = HOLD if x < 3000 and cls == 952 else HOME
                    self.both(lambda f: f.scan(archer(), buildings=[dict(x=x, cls=cls)]), old, old)
        for others in ([4600, 4700, 4400], [4400, 4600, 4700], [4600, 4700, 4800]):
            self.both(lambda f: f.scan(archer(), buildings=[dict(x=x, uid=i+1) for i, x in
                                                            enumerate(others)]), HOME, HOME)
        self.both(lambda f: f.scan(archer(), buildings=[dict(x=-1, cls=982)]), HOME, HOME)
        for reach in (0, -1):
            self.both(lambda f: f.scan(archer(), buildings=[dict(x=3300, reach=reach)]), HOME, HOME)
        self.both(lambda f: f.scan(archer(), buildings=[dict(x=4501, hp=-1)]), HOME, HOME)
        self.both(lambda f: f.scan(archer(), buildings=[dict(x=3300, hp=0)]), HOME, KEEP)

        # The original group-center clearance counterexample. Four soldiers
        # are already 0.99 tiles INSIDE the tower's known nominal range.
        f = Group()
        for i, soldier in enumerate(f.soldiers):
            soldier['precise-x'] = 3600 if i >= 8 else 2700
        self.assertEqual(f.scan(archer(), buildings=[dict(x=4501, reach=10)]), HOME)

        def native(f):
            f.g['var154'] = 300
            return f.scan(archer())
        self.both(native, HOME, HOME)

    def test_cooldown_and_native_retreat_keep_priority(self):
        f = Group()
        self.assertEqual(f.scan(archer(400)), HOME)
        start = f.g['timemilli']
        for dt, want in ((100, WAIT), (1399, WAIT), (1400, KEEP), (1500, KEEP)):
            f.g['timemilli'] = start + dt
            self.assertEqual(f.scan(archer()), want)
        self.assertEqual(len(f.orders), 1)
        # Another group's cooldown is not ours.
        f.g['timemilli'] = start + 100
        f.g['var103'] = 3
        self.assertEqual(f.scan(archer()), KEEP)
        for name, value in (('var93', 5), ('var122', 4), ('var122', 5)):
            def scene(g):
                g.g[name] = value
                return g.scan(archer())
            self.both(scene, KEEP, KEEP)  # K1 already leaves these phases to the native script.
        self.both(lambda g: g.scan(archer(), hit=0), KEEP, KEEP)

    def test_missing_hooks_fall_back(self):
        """Without the new reset, or without a raw pass, the evidence cannot be complete."""
        for cold in (-1, 0):
            f = Group(cold=cold)
            with mock.patch.object(f, 'reset', lambda: f.actions(c.reset())):
                self.assertEqual(f.scan(), HOME)
        f = Group()
        f.reset()
        f.cover()
        f.g[c.HIT], f.g[c.FOE], f.g[c.FDIST] = 1, 60, 200
        f.pos(c.FOE_POS, (3200, 3000))
        f.targets[60] = archer()
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual(f.g[c.REASON], 7)

    def test_scan_permit_cannot_be_reused_across_guard_group_or_clock(self):
        f = Group()
        self.assertEqual(f.scan(archer()), KEEP)
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual(f.g[c.REASON], 7)
        for field, val in (('timemilli', 10001), ('var103', 5)):
            f = Group()
            run = f.run
            def late(label):
                if label == 'guard':
                    f.g[field] = val
                return run(label)
            f.run = late
            self.assertEqual(f.scan(archer()), HOME)

    def test_remote_mode_scan_cannot_authorize_melee_same_group_and_tick(self):
        f = Group(ranged=True)
        f.reset()
        f.damage()
        f.tower(x=4501, reach=10)
        # Same numeric group and timestamp, different native mode and return.
        # No reset for this melee scan: the tower observation belongs to ranged.
        f.g[c.MODE], f.g['___ra2___'] = 0, c.MELEE
        f.g['var110'] = 0
        f.cover()
        f.target(archer())
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual((f.g[c.REASON], f.g[n.FRESH], f.g[n.NEAR]), (7, 0, 0))
        f.g['timemilli'] += 1500
        self.assertEqual(f.scan(archer(), buildings=[dict(x=4501)]), HOME)
        f.g['timemilli'] += 1500
        self.assertEqual(f.scan(archer()), KEEP)

    def test_scan_stage_or_identity_changes_invalidate_permit(self):
        cases = ('changed-tower-group', 'changed-unit-mode', 'changed-unit-class',
                 'tower-after-cover', 'cover-twice', 'unexpected-unit-phase',
                 'wrong-return')
        for case in cases:
            with self.subTest(case=case):
                f = Group()
                f.reset()
                f.damage()
                if case == 'changed-tower-group':
                    f.g[c.GROUP] = 5
                    f.tower(x=4501)
                    f.g[c.GROUP] = 6
                f.cover()
                if case == 'tower-after-cover':
                    f.tower(x=4501)
                if case == 'cover-twice':
                    f.local.clear()
                    f.cover()
                if case.startswith('changed-unit'):
                    field = c.MODE if case.endswith('mode') else c.CLASS
                    old = f.g[field]
                    f.g[field] = 1 if field == c.MODE else ARCHER
                    f.target(archer())
                    f.g[field] = old
                if case == 'unexpected-unit-phase':
                    f.selected = archer()
                    f.g['___ra3___'] = 2307
                    self.assertEqual(f.run('unit'), 9205)
                f.target(archer())
                if case == 'wrong-return':
                    f.g['___ra2___'] = c.RANGED
                self.assertEqual(f.run('guard'), 1873)
                self.assertEqual(f.g[c.REASON], 7)

    def test_complete_roster_reread_after_last_path_query(self):
        # The first path-checked entry was slot 3. Previously stale STATE/SIZE
        # and four cached support receipts let a changed roster keep fighting.
        edits = dict(
            removed=lambda f: f.local.pop(),
            replaced=lambda f: f.local.__setitem__(3, obj(999, INFANTRY, (3000, 3000), player=1)),
            reordered=lambda f: f.local.reverse(),
            duplicate=lambda f: f.local.__setitem__(3, f.local[2]),
            died=lambda f: f.local[3].update(hitpoints=0),
            unknown_hp=lambda f: f.local[3].update(hitpoints=-1),
            converted=lambda f: f.local[3].update(player=2),
            moved=lambda f: f.local[3].update({'precise-x': 3300}),
            changed_class=lambda f: f.local[3].update({'class-id': 913}),
            unknown_id=lambda f: f.local[3].update({'unique-id': 0}),
            stale_slot=lambda f: f.local[3].update(stale=True))
        for name, edit in edits.items():
            with self.subTest(name=name):
                f = Group(size=4)
                original = f.act
                seen = []
                def late(expr):
                    out = original(expr)
                    if expr[0] == 'up-get-path-distance' and expr[-1] == str(n.WHO):
                        seen.append(f.selected['unique-id'])
                        if len(seen) == 4:
                            edit(f)
                    return out
                f.act = late
                self.assertEqual(f.scan(archer()), HOME)
                self.assertEqual(seen, [114, 113, 112, 111])

    def test_roster_size_checked_before_selection_and_after_final_foe(self):
        for phase in ('before-support', 'final-foe', 'final-resized', 'final-tick',
                      'final-group', 'final-mode', 'final-center', 'unknown-state'):
            with self.subTest(phase=phase):
                f = Group(size=4)
                original = f.act
                count = 0
                def late(expr):
                    nonlocal count
                    if phase == 'unknown-state' and expr[0] == 'up-get-search-state' and expr[-1] == str(n.OBS_STATE):
                        return None  # native query fails to write a fresh local count
                    out = original(expr)
                    if expr[0] == 'up-set-target-by-id' and expr[-1] == str(c.FOE):
                        count += 1
                        if ((phase == 'before-support' and count == 1) or
                                (phase == 'final-foe' and count == 2)):
                            f.local.pop()
                        if count == 2:
                            if phase == 'final-resized':
                                f.local.pop()
                                f.g[c.STATE] = f.g[c.SIZE] = len(f.local)
                            elif phase == 'final-tick':
                                f.g['timemilli'] += 1
                            elif phase == 'final-group':
                                f.g[c.GROUP] = 5
                            elif phase == 'final-mode':
                                f.g[c.MODE] = 1
                            elif phase == 'final-center':
                                f.pos(c.CENTER, (3001, 3000))
                    return out
                f.act = late
                self.assertEqual(f.scan(archer()), (3029, 'action-move', 7) if phase == 'final-mode' else HOME)

    def test_several_attackers_veto(self):
        """attacker-count is documented as objects attacking this object, under-attack as 0 or 1."""
        for count, want, verdict in ((0, KEEP, n.KEPT), (1, KEEP, n.KEPT), (2, HOME, n.SEVERAL),
                                     (3, HOME, n.SEVERAL), (10, HOME, n.SEVERAL)):
            with self.subTest(count=count):
                f = self.both(lambda g: g.scan(archer(), count=count), HOME, want)
                self.assertEqual(f.g[n.VERDICT], verdict)

        def roster(counts, **change):
            f = Group()
            for s, count in zip(f.soldiers, counts):
                s.update({'attacker-count': count}, **change)
            return f.scan(archer()), f.g[n.VERDICT], f.g[c.HIT]
        kept = (KEEP, n.KEPT, 1)
        self.assertEqual(roster([1]), kept)
        self.assertEqual(roster([0]*11 + [1]), kept)
        # One attacker each on two soldiers: K1's HIT is still only 1.
        self.assertEqual(roster([1, 0, 0, 1]), (HOME, n.SEVERAL, 1))
        self.assertEqual(roster([0]*11 + [2]), (HOME, n.SEVERAL, 1))
        # An unknown count was hidden behind under-attack = 1.
        for at in (0, 5, 11):
            self.assertEqual(roster([0]*at + [-1]), (HOME, n.UNCOUNTED, 1))
        self.assertEqual(roster([1, -1]), (HOME, n.UNCOUNTED, 1))
        self.assertEqual(roster([-1, 3], hitpoints=0), kept)  # Corpses are not under fire.
        f = Group()
        self.assertEqual(f.scan(archer(), count=-1), KEEP)  # Every soldier's count was read again.
        for s in f.soldiers:
            s['attacker-count'] = -1
        self.assertEqual(f.scan(archer(), count=-1), HOME)

    def test_attackers_are_counted_again_after_the_path_queries(self):
        for count, verdict in ((2, n.SEVERAL), (-1, n.UNCOUNTED)):
            f = Group(size=4)
            original = f.act
            def late(expr):
                out = original(expr)
                if expr[0] == 'up-get-path-distance' and expr[-1] == str(n.WHO):
                    f.local[-1]['attacker-count'] = count
                return out
            f.act = late
            self.assertEqual(f.scan(archer()), HOME)
            self.assertEqual(f.g[n.VERDICT], verdict)

    def test_unseen_shooter_is_only_a_veto_when_it_is_counted(self):
        """A known limit: before its arrow flies, a foe in the fog leaves no public evidence."""
        f = Group()
        self.assertEqual(f.scan(archer()), KEEP)
        f.soldiers[0]['attacker-count'] = f.soldiers[7]['attacker-count'] = 1
        f.g['timemilli'] += 1500
        self.assertEqual(f.scan(archer()), HOME)

    def test_crossing_the_close_limit_still_alternates(self):
        """Known limit, unchanged on purpose. The verdict names the cause for a later calibration."""
        def chain(f, dists):
            seen, verdicts = [], []
            for dx in dists:
                x = f.pos(363)[0]
                seen.append(f.scan(archer(x-3000+dx)))
                verdicts.append(f.g[n.VERDICT])
                if seen[-1][1] == 'action-move':
                    f.pos(363, f.orders[-1][1])
                    for s in f.soldiers:
                        s['precise-x'], s['precise-y'] = f.pos(363)
                f.g['timemilli'] += 1500
            return seen, verdicts, 3000 - f.pos(363)[0]
        for dists in ((290, 310)*4, (300, 301)*4):
            with self.subTest(dists=dists[:2]):
                old, new = Group(k1=True), Group()
                for f in (old, new):
                    f.pos(82, (10, 30))
                self.assertEqual(chain(old, dists)[::2], ([HOME]*4 + [HOLD]*4, 2000))
                self.assertEqual(chain(new, dists), ([KEEP, HOME]*4, [n.KEPT, n.BEYOND]*4, 2000))
        # Below the limit, and across K1's own melee reach, nothing alternates into a retreat.
        for dists, want in (((290, 300)*4, [KEEP]*8), ((170, 180)*4, [FIGHT, KEEP]*4)):
            f = Group()
            f.pos(82, (10, 30))
            self.assertEqual((chain(f, dists)[0], f.pos(363)[0]), (want, 3000))

    def test_verdict_is_fresh_for_every_guard(self):
        f = Group()
        steps = ((dict(), n.KEPT), (dict(hit=0), 0), (dict(count=2), n.SEVERAL),
                 (dict(buildings=[dict(x=4400)]), 0))
        for kw, verdict in steps:
            f.scan(archer(), **kw)
            self.assertEqual(f.g[n.VERDICT], verdict)
            f.g['timemilli'] += 1500
        f.g['var132'] = 4
        f.scan(archer(301))
        self.assertEqual(f.g[n.VERDICT], n.BEYOND)
        # BEYOND is the first veto reached, not a promise about the later ones.
        for size, kw in ((3, {}), (12, dict(count=2))):
            f = Group(size=size)
            self.assertEqual((f.scan(archer(301), **kw), f.g[n.VERDICT]), (HOME, n.BEYOND))
        f = Group(size=3)
        f.scan(archer())
        self.assertEqual(f.g[n.VERDICT], n.FAILED)
        self.assertEqual(set(n.VERDICTS), {0, n.KEPT, n.BEYOND, n.SEVERAL, n.UNCOUNTED, n.FAILED})


SEED, MIX, NEXT, SERIAL = 20000, 20001, 20002, 12218
MARKERS = {1904: '(up-get-object-data object_data-next-attack varTmp3193)',
           2077: '(up-modify-goal varTmp3266 g:- varTmp3265)',
           2094: '(up-modify-goal varTmp3280 g:/ var104)',
           2410: '(up-jump-direct c: 9205)', 2480: c.NATIVE, 8715: f'(up-jump-direct c: {c.START})'}


def native(size, *last):
    """One condition with a side effect, then order-sensitive actions up to `size` elements."""
    steps = [f'(up-modify-goal {MIX} c:{"*" if i % 2 else "+"} {i+2})' for i in range(size-1-len(last))]
    return c.p.rule([f'(up-modify-goal {SEED} c:+ 1)'], *steps, *last)


def host(size=14, reset=None):
    """A public stand-in for K: its rule count, anchors, notices and AB-Core's published rule sizes.

    12 elements is the published #1885. 14 adds the two actions of the earlier observer.
    """
    path = link.native_core.ROOT/'experiments/teachers/ab-core-signatures.csv'
    with path.open(newline='') as stream:
        public = {int(row['id']): int(row['size']) for row in csv.DictReader(stream)}
    assert public[1885] == 12
    rows = [c.p.rule([c.p.TRUE], '(do-nothing)') for _ in range(c.START+1)]
    rows[0] = c.p.rule([c.p.TRUE], f'(up-change-name "{link.k.NAME} {link.k.VERSION}")')
    for i in link.NOTICE_CODES | link.KEEP:
        rows[i] = c.p.rule([c.p.TRUE], '(chat-to-all "note")')
    rows[5659] = c.p.rule([c.p.TRUE], *(x.decode() for x in link.native_core.CREDITS), *['(chat-to-all "by")']*2)
    for i, marker in MARKERS.items():
        rows[i] = native(public.get(i, 2), marker)
    rows[7393] = native(public[7393], '(up-set-target-by-id g: var72)', '(up-get-search-state ducState)')
    observer = (f'(up-modify-goal {SERIAL} c:+ 1)',) if size == 14 else ()
    rows[1885] = reset or native(size, *observer, link.ANCHOR)
    rows[1886] = c.p.rule([c.p.TRUE], f'(up-modify-goal {NEXT} c:+ 1)')
    return (f'(include "{link.k.NAME}.xs")\n' + ''.join(rows)).replace('\n', '\r\n').encode()


@lru_cache
def linked(size, k1=False):
    raw = host(size)
    return link.patch(raw) if k1 else n.wire(raw, synthetic=True)[0]


@lru_cache
def parsed(size, k1=False):
    return teacher_flow.parse(linked(size, k1).decode())[0]


class HostSteps:
    """Execute whole host rules of `script`, entering at the native hook sites."""
    AT = dict(reset=1885, tower=2077, cover=2094, unit=2410, guard=2480)

    def fact(self, expr):
        if expr[0] == 'up-modify-goal':  # PER allows this action as a condition.
            assert self.act(expr) is None
            return True
        return super().fact(expr)

    def step(self, pc):
        for _ in range(1600):
            facts, actions = self.script[pc]
            pc += 1
            if all([self.fact(f) for f in facts]):
                for cmd in actions:
                    dest = self.act(cmd)
                    if dest is not None:
                        pc = dest
                        break
            if pc < c.START:
                return pc
        raise AssertionError('nonterminating branch')

    def run(self, label):
        return self.step(self.AT[label])


class Linked(HostSteps, Group):
    """Enter through the edited host rules, so hooks, reset and returns are the linked ones."""

    def __init__(self, *, elements=14, script=None, **kw):
        super().__init__(**kw)
        self.script = script or parsed(elements, self.k1)

    def reset(self):
        assert self.run('reset') == 1886

    def damage(self, hit=1, count=0):
        self.selected = {'under-attack': hit, 'attacker-count': count, 'next-attack': 0}
        assert self.step(1904) == 1905


class WiringTests(unittest.TestCase):
    def test_every_linked_rule_fits(self):
        for size, k1, in_place in ((12, 29, 42), (14, 31, 44)):
            with self.subTest(size=size):
                raw = host(size)
                self.assertEqual(native_inventory.measure(link.blocks(raw.decode())[1][1885])['max_elements'], size)
                dst, receipt = n.wire(raw, synthetic=True)
                self.assertEqual(receipt, dict(
                    host='synthetic', packaged=False, tested_in_game=False, rules=c.START+len(NEW.rows)+1,
                    max_elements=receipt['max_elements'], anchor_elements=size+1))
                sizes = [native_inventory.measure(row)['max_elements'] for row in link.blocks(dst.decode())[1]]
                self.assertEqual((len(sizes), max(sizes)), (receipt['rules'], receipt['max_elements']))
                self.assertLessEqual(max(sizes), 32)
                self.assertEqual(sizes[1885], size+1)
                self.assertEqual(n.evidence()['anchor_elements'][size], dict(k1=k1, in_place=in_place, linked=size+1))
                old = link.blocks(linked(size, True).decode())[1]
                self.assertEqual(native_inventory.measure(old[1885])['max_elements'], k1)
                # The reported defect: every reset in the anchor rule itself.
                both = (*c.reset(), *n.receipts())
                with mock.patch.object(c, 'reset', lambda: both), self.assertRaises(ValueError):
                    native_inventory.checked(link.patch(raw))

    def test_only_reviewed_host_rules_change(self):
        for size in (12, 14):
            before, k1, new = (link.blocks(x.decode())[1] for x in (host(size), linked(size, True), linked(size)))
            changed = {i for i in range(c.START) if before[i] != new[i]}
            self.assertEqual(changed, link.HOOKS | link.NOTICE_CODES | {0})  # 0 is the script name.
            for i in changed - {1885}:  # Same edits as K1, only the appended addresses differ.
                self.assertEqual(*(re.sub(r'(up-jump-direct c:) \d+', r'\1', rows[i]) for rows in (k1, new)))
            facts, actions = teacher_flow.parse(before[1885])[0][0]
            jump = ('up-jump-direct', 'c:', str(NEW.labels['reset']))
            self.assertEqual(teacher_flow.parse(new[1885])[0], [(facts, (*actions, jump))])
            self.assertEqual(new[1886], before[1886])

    def test_reset_runs_once_and_returns_to_the_next_native_rule(self):
        for size in (12, 14):
            for mode, group in ((0, 6), (1, 6), (0, 1), (2, 3)):
                with self.subTest(size=size, mode=mode, group=group):
                    runs = []
                    for k1 in (True, False):
                        f = Linked(elements=size, k1=k1, group=group, cold=777)
                        f.g.update({g: 555 for g in range(c.HIT, c.SPEAR_GUARD+1)})
                        f.g.update({c.MODE: mode, SERIAL: 41, SEED: 0, MIX: 3, NEXT: 0, 12224: 9})
                        f.reset()
                        self.assertEqual((f.g[SEED], f.g[SERIAL], f.g[NEXT], f.g[12224]),
                                         (1, 42 if size == 14 else 41, 0, 0))
                        runs.append({k: v for k, v in f.g.items() if k not in n.GOALS})
                    self.assertEqual(*runs)  # Native goals, order of actions and K1's reset agree.
                    self.assertEqual([f.g[g] for g in (n.ARMED, n.FRESH, n.COVER_DONE, n.FOES, n.SEEN, n.ROOM)],
                                     [1, 0, 0, 0, -1, c.FAR])
                    self.assertEqual([f.g[g] for g in (n.SCAN_MODE, n.SCAN_GROUP, n.SCAN_CLOCK)],
                                     [mode, group, f.g['timemilli']])

    def test_linked_scans(self):
        scenes = [(dict(), (archer(dx),), kw) for dx in (170, 176, 200, 300, 301) for kw in (dict(), dict(hit=0))]
        scenes += [
            (dict(), (archer(),), dict(count=2)), (dict(size=3), (archer(),), {}),
            (dict(), (archer(), archer(500, 61)), {}), (dict(), (archer(fog=True),), {}),
            (dict(), (archer(uid=-1),), {}), (dict(), (archer(),), dict(buildings=[dict(x=4501)])),
            (dict(), (archer(),), dict(buildings=[dict(x=4501, hp=-1)])), (dict(), (), {}),
            (dict(cls=912), (archer(),), {}), (dict(cls=ARCHER, ranged=True), (archer(),), {})]
        for size in (12, 14):
            for k1 in (True, False):
                for i, (kw, foes, scan) in enumerate(scenes):
                    with self.subTest(size=size, k1=k1, scene=i):
                        a, b = Group(k1=k1, **kw), Linked(elements=size, k1=k1, **kw)
                        self.assertEqual(a.scan(*foes, **scan), b.scan(*foes, **scan))
                        self.assertEqual((a.orders, a.calls, a.sn), (b.orders, b.calls, b.sn))
        for size in (12, 14):
            f = Linked(elements=size)
            self.assertEqual([f.scan(archer()), f.scan(archer(), count=2), f.scan(archer(301))], [KEEP, HOME, WAIT])
            self.assertEqual(f.g[SERIAL], 3 if size == 14 else 0)

    def test_linked_groups_do_not_share_permits(self):
        for size in (12, 14):
            f = Linked(elements=size)
            f.reset()
            f.damage()
            f.g[c.GROUP] = 5  # The other group never passed #1885 in this pass.
            f.cover()
            f.target(archer())
            self.assertEqual(f.run('guard'), 1873)
            self.assertEqual((f.g[c.REASON], f.g[n.ARMED], f.g[n.FRESH]), (7, 0, 0))
            f.local.clear()
            self.assertEqual(f.scan(archer(), buildings=[dict(x=4400)]), WAIT)  # Its cooldown.
            f.g[c.GROUP] = 4  # A veto for group 5 must not reach group 4, nor group 4's permit group 5.
            self.assertEqual(f.scan(archer()), KEEP)
            f.g[c.GROUP] = 3
            self.assertEqual(f.run('guard'), 1873)
            self.assertEqual(f.g[c.REASON], 7)

    def test_unproven_hosts_are_refused(self):
        raw = host()
        with self.assertRaisesRegex(ValueError, 'not the frozen K'):
            n.wire(raw)
        with self.assertRaises(ValueError):  # The packager still accepts only the frozen archive, and only K1.
            link.build(raw)
        anchor, more = link.ANCHOR, '(up-modify-goal 20005 c:+ 1)'
        bad = dict(
            absent=native(14), doubled=native(14, anchor, anchor), early=native(14, anchor, more),
            conditions=c.p.rule([c.p.TRUE, c.p.TRUE], more, anchor),
            jumps=native(14, '(up-jump-rule 1)', anchor), returns=native(14, c.NATIVE, anchor),
            full=native(32, anchor))
        for name, row in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                n.wire(host(reset=row), synthetic=True)
        self.assertEqual(n.wire(host(reset=native(31, anchor)), synthetic=True)[1]['anchor_elements'], 32)
        text = raw.decode()
        for name, changed in dict(
                goals=text.replace(str(NEXT), '13306'), contact=text.replace(str(NEXT), '12950'),
                shorter=text.replace(c.p.rule([c.p.TRUE], '(do-nothing)').replace('\n', '\r\n'), '', 1),
                unhooked=text.replace(MARKERS[2077], more)).items():
            with self.subTest(name), self.assertRaises(ValueError):
                n.wire(changed.encode(), synthetic=True)

    def test_jump_before_the_reset_is_refused_in_any_case(self):
        """The interpreter, like the parser, ignores case. So must the wiring check."""
        def unchecked(original, jump):
            return link.once(original, link.ANCHOR, link.ANCHOR + '\r\n\t\t' + jump)
        for size in (12, 14):
            for text in ('(up-jump-direct c: 1886)', '(UP-JUMP-DIRECT c: 1886)', '(Up-Jump-Direct c: 1886)',
                         '(UP-JUMP-RULE 1)', '(Up-Jump-Dynamic g: 1)', '( UP-JUMP-DIRECT c: 1886)'):
                raw = host(size, reset=native(size, text, link.ANCHOR))
                with self.subTest(size=size, text=text):
                    with self.assertRaisesRegex(ValueError, 'already jumps'):
                        n.wire(raw, synthetic=True)
                if 'direct' not in text.lower():
                    continue
                # Why it matters: linked anyway, the real interpreter skips the whole reset.
                with mock.patch.object(link, 'detour', unchecked):
                    script = teacher_flow.parse(link.patch(raw, program=n.program()).decode())[0]
                f = Linked(script=script)
                f.g.update({12224: 9, n.ARMED: -9})
                f.reset()
                self.assertEqual((f.g[12224], f.g[n.ARMED]), (9, -9))
        # Comments are not commands, and the untouched rule resets once and reaches #1886 once.
        reset = native(14, link.ANCHOR).replace('=>', '=> ; (up-jump-direct c: 1886)\n')
        f = Linked(script=teacher_flow.parse(n.wire(host(reset=reset), synthetic=True)[0].decode())[0])
        f.g.update({12224: 9, n.ARMED: -9, NEXT: 0})
        f.reset()
        self.assertEqual((f.g[12224], f.g[n.ARMED], f.g[NEXT]), (0, 1, 0))
        self.assertEqual((f.step(1886), f.g[NEXT]), (1887, 1))

    def test_tampered_link_is_detected(self):
        old, new = host().decode(), linked(14).decode()
        link.verify_patch(old, new, NEW)
        start = NEW.labels['reset']
        for a, b in ((f'c: {start})', f'c: {start+1})'), ('(up-jump-direct c: 1886)', '(up-jump-direct c: 1887)'),
                     (f'(up-modify-goal {SERIAL} c:+ 1)', '(do-nothing)')):
            self.assertEqual(new.count(a), 1)
            with self.assertRaises(ValueError):
                link.verify_patch(old, new.replace(a, b), NEW)

    @unittest.skipUnless((link.RELEASES/(link.k.MOD+'.zip')).is_file(), 'requires frozen local K')
    def test_wiring_on_frozen_k(self):
        files = link.xs_archive.read_zip((link.RELEASES/(link.k.MOD+'.zip')).read_bytes(), link.k.NAME)
        _, receipt = n.wire(files[link.k.NAME+'.per'])
        self.assertEqual((receipt['host'], receipt['packaged']), ('frozen K', False))
        self.assertLessEqual(receipt['max_elements'], 32)


class ScopeTests(unittest.TestCase):
    def test_other_units_match_k1_on_random_scenes(self):
        rng = random.Random(6)
        kinds = [(912, False), (947, False), (ARCHER, True), (936, True)] + [(INFANTRY, False)]*4
        kept = 0
        for i in range(800):
            cls, ranged = kinds[i % len(kinds)]
            size, hit = rng.randint(1, 20), rng.choice((0, 1, 1))
            state = dict(var132=rng.choice((0, 1, 1, 1, 2, 4)), var154=rng.choice((300, 9999, 9999, 9999)),
                         var93=rng.choice((5, 7, 7, 7, 7, 7)), var122=rng.choice((2, 2, 2, 2, 2, 4)))
            span = rng.choice((250, 700))
            foes = [obj(60+j, rng.choice((ARCHER, ARCHER, INFANTRY, 912, 904)),
                        (3000+rng.randint(-span, span), 3000+rng.randint(-span, span)),
                        base=rng.choice((4, 7, 93)), fog=rng.random() < .1)
                    for j in range(rng.choice((0, 1, 1, 2, 3)))]
            if cls == INFANTRY and rng.random() < .5:  # the reported situation, varied
                foes = [archer(rng.randint(150, 330), 60, fog=rng.random() < .1)] + [
                    e for e in foes[1:] if e['class-id'] == 904 or rng.random() < .3]
            near = [dict(x=3000+rng.randint(-2500, 2500), y=3000+rng.randint(-900, 900), uid=80+j,
                         cls=rng.choice((952, 982))) for j in range(rng.choice((0, 0, 1, 2)))]
            runs = []
            for k1 in (True, False):
                f = Group(k1=k1, size=size, cls=cls, ranged=ranged)
                f.g.update(state)
                result = f.scan(*foes, hit=hit, buildings=near)
                public = {k: v for k, v in f.g.items() if k not in n.GOALS and v}
                runs.append((result, f.orders, f.calls, f.sn, public))
            if runs[0] == runs[1]:
                continue
            # The only allowed difference: infantry keeps fighting instead of going home.
            self.assertEqual(cls, INFANTRY)
            self.assertIn(runs[0][0], (HOME, HOLD))
            self.assertEqual(runs[1][:3], (KEEP, [], []))
            self.assertEqual(len([e for e in foes if e['class-id'] != 904]), 1)
            kept += 1
        self.assertGreaterEqual(kept, 10)

    def test_random_open_field_approaches_keep_the_narrow_positive_case(self):
        rng = random.Random(94)
        for _ in range(64):
            size, dx = rng.randint(4, n.CAPACITY), rng.randint(176, 300)
            f = Group(size=size)
            f.paths = [3]*size
            rng.shuffle(f.soldiers)
            self.assertEqual(f.scan(archer(dx)), KEEP)
            self.assertEqual(f.g[n.NEAR], size)

    def test_scout_section_unchanged(self):
        for cls, hit, action, end in ((947, 1, 0, 7630), (906, 1, 0, 7630), (947, 0, 0, 7394)):
            runs = []
            for k1 in (True, False):
                f = Group(k1=k1)
                f.selected = f.targets[501] = obj(501, cls, (3000, 3000), player=1, **{
                    'under-attack': hit, 'attacker-count': 0, 'action': action, 'target-class-id': 904})
                f.g.update(var72=501, vartmp2888=1, vartmp2882=cls, var5152=3)
                f.pos(84, (3000, 3000))
                f.actions(c.scout_inputs())
                self.assertEqual(f.run('scout'), end)
                runs.append((f.orders, f.calls))
            self.assertEqual(*runs)

    def test_only_additions_and_only_private_writes(self):
        rest, added = iter(OLD.rows), []
        want = next(rest)
        for row in NEW.rows:
            if row == want:
                want = next(rest, None)
            else:
                added.append(row)
        self.assertIsNone(want)  # every K1 rule, in order, before addresses are resolved
        self.assertEqual(len(added), len(NEW.rows) - len(OLD.rows))
        # The appended reset repeats K1's own reset once, then sets private receipts.
        self.assertEqual(added[-2:], [c.p.rule([c.p.TRUE], *c.reset()),
                                      c.p.rule([c.p.TRUE], *n.receipts(), c.jump(1886))])
        text = ''.join(added[:-2]) + ''.join(n.receipts())
        writes = set(map(int, re.findall(
            r'\((?:up-modify-goal|up-get-point position-curr-object|up-get-object-data \S+|'
            r'up-get-point-distance \S+ \S+|up-get-path-distance \S+ _true) (\d+)', text)))
        self.assertTrue(writes <= set(n.GOALS), writes - set(n.GOALS))
        self.assertNotRegex(text, r'up-target-(objects|point)|xs-script-call')
        self.assertEqual(re.findall(r'\(up-set-indirect-goal[^)]*\)', text),
                         [f'(up-set-indirect-goal g: {n.PTR} g: {g})'
                          for g in (n.SELF, n.READY, n.SPOT, n.SPOT+1)])
        self.assertNotIn(str(c.RIDER) + ' c:= 1', text)
        self.assertEqual(set(re.findall(r'up-modify-sn (\S+)', text)), {'sn-focus-player'})

    def test_goal_block_and_limits(self):
        self.assertEqual(n.LAST, n.GOALS[-1])
        for taken in (range(12300, 13056), c.ROUTE_GOALS, range(13100, 13131)):
            self.assertFalse(set(n.GOALS) & set(taken))
        self.assertEqual(n.occupied(OLD.render()), [])
        self.assertEqual(n.occupied(f'(goal 13200 1)(goal 113201 1)(goal 13218 1)(goal {n.LAST+1} 1)'), [13200, 13218])
        self.assertEqual(n.occupied('(up-get-search-state 13199)'), [13200, 13201, 13202])
        info = native_inventory.checked(NEW.render().encode())
        self.assertLessEqual(info['max_elements'], 32)
        self.assertEqual(info['footprints']['direct_orders'], 4)
        self.assertLess(c.START + len(NEW.rows), 10000)
        self.assertLess(max(map(len, NEW.render().splitlines())), 255)


class FrozenTests(unittest.TestCase):
    def test_k0_and_k1_generation_unchanged(self):
        # Computed on main a0a56f91 before this module existed.
        def digest(value):
            return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()
        old = c.program()
        self.assertEqual(
            [digest(x) for x in (old.render(), json.dumps(old.labels, sort_keys=True), link.loggers(),
                                 link.loggers(control=True), '\n'.join(c.reset()))],
            ['04cf1a02fdbccf9b2ba986f564891dff7efcf5d804448fa4a9fc2066efeb0f31',
             '02deae3288f6f2571dca72a2d73f2e3dc0f9bbaf5fabb3a52befb58bce4601d2',
             '3345d296888db23d2cb90611ec52a9de32515dda8c8abb1af4535a455976765c',
             '89924d7185c3269be2e9d3ab64cd1aeaee03b0c5dc7e4bfa913bb6689dcdc960',
             '1125657703072a11d50ca80cb63c64c76c69bb868a565086399cc73ffbfbd8d5'])
        self.assertFalse(n.evidence()['packaged'] or n.evidence()['tested_in_game'])


if __name__ == '__main__':
    unittest.main()
