"""Opt-in recheck candidate against frozen K1, on issued commands only. No movement or damage."""
from hashlib import sha256
import math
import random
import unittest

from tests.contact_stub import Field
from tests.test_contact_wire_identity import emitted
from tools import native_inventory, net_contact_link as link, net_contact_per as c, net_contact_wire as wire

START = 10000
WEST = (2400, 3000)  # First retreat: six tiles from (3000, 3000) toward the base.
BLOCK = dict(x=1900, y=3000, uid=88)  # Ten tiles of reach, covers WEST but not the group.


def retreat(recheck=True, group=6, ranged=True, towers=()):
    """A group under fire with no target in reach. It is ordered home at t=0."""
    f = Field(ranged, group=group, recheck=recheck)
    scan(f, 0, *towers)
    return f


def scan(f, ms, *towers, at=(3000, 3000), hit=1):
    """One full group scan. Return only the orders it issued."""
    f.g['timemilli'] = START + ms
    f.pos(363, at)
    f.actions(c.reset())
    for t in towers:
        f.tower(**t)
    f.local.clear()  # The native scan has saved the roster by now.
    f.cover()
    f.g[c.HIT] = hit
    before = len(f.orders)
    f.run('guard')
    return f.orders[before:]


def clearance(point, tower):
    return math.dist(point, (tower['x'], tower['y'])) - 100*tower.get('reach', 10)


class RouteRecheckTests(unittest.TestCase):
    def test_default_program_and_loggers_are_frozen(self):
        for program in (c.program(), c.program(recheck=False)):
            self.assertEqual(len(program.rows), 129)
            self.assertEqual(sha256(program.render().encode()).hexdigest(),
                             '04cf1a02fdbccf9b2ba986f564891dff7efcf5d804448fa4a9fc2066efeb0f31')
            self.assertEqual(sha256(repr(sorted(program.labels.items())).encode()).hexdigest(),
                             '064f6554b07a8df81dc8b67d7bf4801116e6a56bfba2d903a30e1e8b0890bf07')
        self.assertEqual([sha256(link.loggers(control=x)).hexdigest() for x in (False, True)],
                         ['3345d296888db23d2cb90611ec52a9de32515dda8c8abb1af4535a455976765c',
                          '89924d7185c3269be2e9d3ab64cd1aeaee03b0c5dc7e4bfa913bb6689dcdc960'])

    def test_candidate_budget_and_private_goals(self):
        program = c.program(recheck=True)
        info = native_inventory.checked(program.render().encode())
        self.assertLess(c.START+len(program.rows), 10000)
        self.assertLessEqual(info['max_elements'], 32)
        self.assertEqual(info['footprints']['direct_orders'], 4)  # no new order site
        self.assertEqual(c.ROUTE + 6*12, c.OLD)
        self.assertNotIn(' 130', c.program().render())

    def test_new_blocking_tower_changes_order_at_once(self):
        old, new = retreat(False), retreat()
        self.assertEqual(old.orders, [('action-move', WEST, 12)])
        self.assertEqual(new.orders, old.orders)
        self.assertLess(clearance(WEST, BLOCK), 0)
        for ms in (100, 1399):
            self.assertEqual(scan(old, ms, BLOCK), [])
        (kind, dest, n), = scan(new, 100, BLOCK)
        self.assertEqual((kind, n, new.g[c.REASON]), ('action-move', 12, c.REROUTE))
        self.assertGreater(clearance(dest, BLOCK), 200)
        self.assertEqual(new.sn, {'sn-target-point-adjustment': 5, 'sn-focus-player': 7})
        # The replacement starts a normal cooldown, and the same tower is no longer new.
        for ms in (101, 200, 800, 1400, 1499):
            self.assertEqual(scan(new, ms, BLOCK), [])
        self.assertEqual(len(scan(old, 1400, BLOCK)), 1)
        self.assertEqual(len(new.calls), 2)

    def test_melee_group_uses_the_same_rule(self):
        f = retreat(ranged=False)
        (_, dest, _), = scan(f, 100, BLOCK)
        self.assertGreater(clearance(dest, BLOCK), 200)

    def test_safe_route_keeps_its_order(self):
        behind = dict(x=3900, y=3000, uid=88)   # group is in range, but already leaving
        aside = dict(x=2400, y=4300, uid=88)    # clears both the route and its end
        for tower in (behind, aside):
            old, new = retreat(False), retreat()
            for ms in (100, 700, 1399):
                self.assertEqual(scan(old, ms, tower), [])
                self.assertEqual(scan(new, ms, tower), [])
            self.assertEqual(scan(new, 1400, tower), scan(old, 1400, tower))

    def test_no_new_tower_waits_for_the_deadline(self):
        f = retreat()
        for ms in (1, 100, 700, 1399):
            self.assertEqual(scan(f, ms), [])
        self.assertEqual(len(scan(f, 1400)), 1)

    def test_known_tower_is_never_new_again(self):
        near = dict(x=3900, y=3000, uid=77)
        f = retreat(towers=[near])
        dest = f.orders[0][1]
        # Rescan along the route, and even from a place where the order looks bad.
        for ms, x in ((100, 2950), (500, 2800), (900, 2600), (1399, 1500)):
            self.assertEqual(scan(f, ms, near, at=(x, 3000)), [])
        self.assertEqual(f.orders, [('action-move', dest, 12)])

    def test_new_tower_may_be_second_nearest(self):
        near = dict(x=3900, y=3000, uid=77)
        f = retreat(towers=[near])
        dest = f.orders[0][1]
        block = dict(x=dest[0]-600, y=3000, uid=88)
        self.assertLess(clearance(dest, block), 0)
        for order in ((near, block), (block, near)):
            g = retreat(towers=[near])
            (_, new, _), = scan(g, 100, *order)
            self.assertEqual((g.g[c.TOWER], g.g[c.OTHER_ID]), (77, 88))
            self.assertGreater(min(clearance(new, near), clearance(new, block)), c.SAFE)

    def test_unseen_tower_is_ignored_until_visible(self):
        f = retreat()
        f.visible = False
        self.assertEqual(scan(f, 100, BLOCK), [])
        f.visible = True
        self.assertEqual(len(scan(f, 200, BLOCK)), 1)

    def test_neighbouring_groups_keep_their_cooldowns(self):
        f = retreat()
        for group, ranged in ((5, 1), (6, 0)):
            f.g.update({'var103': group, 'var121': ranged,
                        '___ra2___': c.RANGED if ranged else c.MELEE})
            self.assertEqual(len(scan(f, 50)), 1)
        f.g.update({'var103': 6, 'var121': 1, '___ra2___': c.RANGED})
        slots = [i for i in range(c.SLOT, c.SLOT+12) if i != c.SLOT+11]
        fields = [c.ROUTE+12*n+i-c.SLOT for n in range(6) for i in slots]
        before = [f.g[i] for i in slots+fields]
        self.assertEqual(len(scan(f, 100, BLOCK)), 1)
        self.assertEqual([f.g[i] for i in slots+fields], before)
        self.assertEqual(f.g[c.SLOT+11], START+1500)
        f.g['var103'] = 5
        self.assertEqual(scan(f, 110), [])

    def test_hold_keeps_its_own_cooldown(self):
        for flag in (False, True):
            f = Field(recheck=flag)
            f.paths = [65535]*4
            self.assertEqual(scan(f, 0)[0][0], 'action-stop')
            self.assertEqual(scan(f, 649, BLOCK), [])
            f.paths = []
            self.assertEqual(len(scan(f, 650, BLOCK)), 1)

    def test_no_safer_route_leaves_the_old_order_alone(self):
        f = retreat()
        f.paths = [65535]*9  # more than the angles it can try
        self.assertEqual(scan(f, 100, BLOCK), [])
        self.assertEqual((f.g[c.SLOT+11], len(f.calls)), (START+1400, 1))
        f.paths = []
        self.assertEqual(len(scan(f, 200, BLOCK)), 1)  # a way out may open later

    def test_successive_threats_do_not_bounce(self):
        f = retreat()
        (_, dest, _), = scan(f, 100, BLOCK)
        second = dict(x=dest[0]+300, y=dest[1], uid=89)
        self.assertLess(clearance(dest, second), 0)
        self.assertEqual(len(scan(f, 200, second)), 1)
        for ms, tower in ((300, BLOCK), (400, second), (500, BLOCK), (600, second)):
            self.assertEqual(scan(f, ms, tower), [])

    def test_random_scans_match_k1_outside_cooldown_and_only_fix_unsafe_routes(self):
        rng = random.Random(2)
        changed = kept = stuck = 0
        for _ in range(600):
            ranged, group = rng.random() < .5, rng.randint(1, 6)
            def tower(uid):
                return dict(x=rng.randint(1200, 4800), y=rng.randint(1200, 4800), uid=uid,
                            reach=rng.randint(4, 11))
            first = [tower(70+i) for i in range(rng.choice((0, 0, 1, 2)))]
            hit = rng.choice((0, 1))
            old, new = (Field(ranged, group=group, recheck=x) for x in (False, True))
            self.assertEqual(scan(new, 0, *first, hit=hit), scan(old, 0, *first, hit=hit))
            self.assertEqual((new.g[c.REASON], new.calls), (old.g[c.REASON], old.calls))
            if not old.orders or old.orders[0][0] != 'action-move':
                continue
            late, dest = tower(88), old.orders[0][1]
            self.assertEqual(scan(old, 100, *first, late, hit=hit), [])
            orders = scan(new, 100, *first, late, hit=hit)
            middle = [(a+3000)/2 for a in dest]
            limit = min(c.SAFE, clearance((3000, 3000), late))
            unsafe = clearance(dest, late) <= c.SAFE+2 or clearance(middle, late) < limit+2
            if orders:
                changed += 1
                self.assertTrue(unsafe)
                self.assertGreater(clearance(orders[0][1], late), c.SAFE-2)
            else:
                kept += 1
                stuck += clearance(dest, late) < c.SAFE-2
        self.assertGreater(changed, 20)
        self.assertGreater(kept, 20)
        self.assertLess(stuck, changed)

    def test_frozen_reader_refuses_candidate_records(self):
        f = retreat()
        scan(f, 100, BLOCK)
        self.assertNotIn(c.REROUTE, c.REASONS)
        with self.assertRaises(ValueError):
            wire.split(emitted(f, c.TRACE))


if __name__ == '__main__':
    unittest.main()
