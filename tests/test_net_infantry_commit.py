"""Execute the generated infantry rules. Positions and time are staged by hand, not by the game."""
from hashlib import sha256
import json
import random
import re
import unittest
from unittest import mock

from tests import contact_stub
from tests.contact_stub import Field, obj
from tools import (native_inventory, net_contact_link as link, net_contact_per as c,
                   net_infantry_commit as n, teacher_flow)

OLD, NEW = c.program(), n.program()
ROWS = teacher_flow.parse(NEW.render())[0]
INFANTRY, ARCHER = 906, 900


class Group(Field):
    """One melee group over several scans, on the candidate or on K1."""

    def __init__(self, *, k1=False, size=12, cls=INFANTRY, ranged=False, group=6, cold=-1):
        self.k1 = k1
        super().__init__(ranged, size, group)
        self.g.update({g: cold for g in n.GOALS})
        self.g['var108'] = cls
        for s in self.soldiers:
            s['class-id'] = cls
        self.g['var132'] = 1

    def run(self, label):
        if self.k1:
            return super().run(label)
        with mock.patch.multiple(contact_stub, ROWS=ROWS, ADDRESSES=NEW.labels):
            return super().run(label)

    def fact(self, expr):
        if expr[0] == 'up-point-explored':
            return self.visible and not self.selected.get('fog')
        return super().fact(expr)

    def act(self, expr):
        if expr[0] == 'up-set-target-object' and self.local[self.rhs(*expr[2:])].get('stale'):
            return None  # the selection fails and the previous object stays selected
        return super().act(expr)

    def scan(self, *foes, hit=1, buildings=(), raw=()):
        """One group scan in K's order: reset, damage, buildings, cover, units, guard."""
        self.local.clear()
        self.targets.clear()
        self.actions(c.reset() if self.k1 else n.reset())
        self.selected = {'under-attack': hit, 'attacker-count': 0}
        self.actions(c.damage())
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
            for fit, want in ((3, HOME), (4, KEEP)):
                with self.subTest(name=name, fit=fit):
                    f = Group()
                    for s in f.soldiers[fit:]:
                        s.update(change)
                    self.assertEqual(f.scan(archer()), want)
        f = Group()  # A failed selection between two good ones must not count twice.
        for i, s in enumerate(f.soldiers):
            s['stale'] = i not in (0, 5, 9)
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
        for paths, want in (([5]*4, KEEP), ([6]*12, HOME), ([65535]*12, HOME), ([-1]*12, HOME),
                            ([65535]*8 + [5]*4, KEEP), ([65535]*9 + [5]*3, HOME)):
            f = Group()
            f.paths = list(paths)
            self.assertEqual(f.scan(archer()), want, paths)
        f = Group()
        f.paths = [2]*12
        f.scan(archer())
        self.assertEqual(len(f.paths), 8)  # Four confirmed soldiers are enough. Stop asking.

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
                               converted=lambda f: f.targets[60].update(player=1)).items():
            with self.subTest(name):
                self.both(changed(edit), HOME, HOME)

    def test_filtered_foe_must_be_the_one_counted(self):
        f = Group()
        f.scan(archer())
        f.g['timemilli'] += 1500
        f.g[n.SEEN] = 61
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual(f.g[c.REASON], 7)

    def test_other_threats(self):
        for name, extra, want in (
                ('second archer', archer(900, 61), HOME), ('monk', archer(-500, 61, cls=918), HOME),
                ('unknown class', archer(500, 61, cls=999), HOME),
                ('fogged', archer(900, 61, fog=True), HOME),
                ('no position', obj(61, ARCHER, (-1, -1)), HOME),
                ('worker', archer(500, 61, cls=904), KEEP),
                ('corpse', archer(500, 61, hitpoints=0), KEEP),
                ('beyond the watch', archer(1001, 61), KEEP)):
            for filtered in (True, False):
                with self.subTest(name, filtered=filtered):
                    def scene(f):
                        return f.scan(archer(), extra) if filtered else f.scan(archer(), raw=[extra])
                    self.both(scene, HOME, want)

    def test_buildings(self):
        # Range 10. The foe stands 2 tiles away and needs more than 3 tiles of room itself.
        for x, keep in ((3900, False), (4500, False), (4501, True), (1499, True), (1500, False)):
            for cls in (952, 982, 909):  # tower, and two firing buildings K1 does not track
                with self.subTest(x=x, cls=cls):
                    # K1 stops instead of walking home when a tower covers the way back.
                    old = HOLD if x < 3000 and cls == 952 else HOME
                    self.both(lambda f: f.scan(archer(), buildings=[dict(x=x, cls=cls)]),
                              old, KEEP if keep else old)
        for others, want in (([4600, 4700, 4400], HOME), ([4400, 4600, 4700], HOME),
                             ([4600, 4700, 4800], KEEP)):
            self.both(lambda f: f.scan(archer(), buildings=[dict(x=x, uid=i+1) for i, x in
                                                            enumerate(others)]), HOME, want)
        self.both(lambda f: f.scan(archer(), buildings=[dict(x=-1, cls=982)]), HOME, HOME)
        self.both(lambda f: f.scan(archer(), buildings=[dict(x=3300, reach=0)]), HOME, KEEP)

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
            with mock.patch.object(n, 'reset', c.reset):
                self.assertEqual(f.scan(), HOME)
        f = Group()
        f.actions(n.reset())
        f.cover()
        f.g[c.HIT], f.g[c.FOE], f.g[c.FDIST] = 1, 60, 200
        f.pos(c.FOE_POS, (3200, 3000))
        f.targets[60] = archer()
        self.assertEqual(f.run('guard'), 1873)
        self.assertEqual(f.g[c.REASON], 7)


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
        self.assertGreater(kept, 10)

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
        text = ''.join(added)
        writes = set(map(int, re.findall(
            r'\((?:up-modify-goal|up-get-point position-curr-object|up-get-object-data \S+|'
            r'up-get-point-distance \S+ \S+|up-get-path-distance \S+ _true) (\d+)', text)))
        self.assertTrue(writes <= set(n.GOALS), writes - set(n.GOALS))
        self.assertNotRegex(text, r'up-target-(objects|point)|xs-script-call|up-set-indirect-goal')
        self.assertNotIn(str(c.RIDER) + ' c:= 1', text)
        self.assertEqual(set(re.findall(r'up-modify-sn (\S+)', text)), {'sn-focus-player'})

    def test_goal_block_and_limits(self):
        self.assertEqual(n.LAST, n.GOALS[-1])
        for taken in (range(12300, 13056), range(13000, 13081), range(13100, 13131)):
            self.assertFalse(set(n.GOALS) & set(taken))
        self.assertEqual(n.occupied(OLD.render()), [])
        self.assertEqual(n.occupied('(goal 13200 1)(goal 113201 1)(goal 13218 1)'), [13200])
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
