"""Opt-in recheck candidate against frozen K1, on issued commands only. No movement or damage."""
from hashlib import sha256
from itertools import permutations
import math
import random
import re
import unittest

from tests.contact_stub import Field, key, obj
from tests.test_contact_wire_identity import SYMBOLS, emitted
from tests.test_net_contact_wire import contact, notice, ready
from tests.test_net_infantry_commit import HostSteps, host
from tools import (native_inventory, net_contact_link as link, net_contact_per as c, net_contact_wire as wire,
                   net_infantry_commit, net_scout_identity, teacher_flow)

START = 10000
WEST = (2400, 3000)  # First retreat: six tiles from (3000, 3000) toward the base.
BLOCK = dict(x=1900, y=3000, uid=88)  # Ten tiles of reach, covers WEST but not the group.


def retreat(recheck=True, group=6, ranged=True, towers=()):
    """A group under fire with no target in reach. It is ordered home at t=0."""
    f = Field(ranged, group=group, recheck=recheck)
    scan(f, 0, *towers)
    return f


def scan(f, ms, *towers, at=(3000, 3000), hit=1, foes=()):
    """One full group scan. Return only the orders it issued."""
    f.g['timemilli'] = START + ms
    f.pos(363, at)
    f.actions(c.reset())
    f.visible_tiles.clear()
    for t in towers:
        f.tower(**t)
    f.local.clear()  # The native scan has saved the roster by now.
    f.cover()
    f.g[c.HIT] = hit  # #1904 comes before the unit scan.
    for e in foes:
        f.target(e)
    before = len(f.orders)
    f.run('guard')
    return f.orders[before:]


def fog(tower):
    return dict(tower, visible=False)


def clearance(point, tower):
    return math.dist(point, (tower['x'], tower['y'])) - 100*tower.get('reach', 10)


def ahead(f, uid):
    """A short-range tower just behind the current destination."""
    x, y = f.orders[-1][1]
    k = 100/math.dist((x, y), (3000, 3000))
    return dict(x=round(x+(x-3000)*k), y=round(y+(y-3000)*k), uid=uid, reach=2)


def minimum_clearance(start, dest, tower):
    """Independent closest point on the entire straight segment, no PER rounding."""
    delta = tuple(b-a for a, b in zip(start, dest))
    offset = (tower['x']-start[0], tower['y']-start[1])
    t = max(0, min(1, sum(a*b for a, b in zip(delta, offset))/sum(a*a for a in delta)))
    return clearance(tuple(a+t*b for a, b in zip(start, delta)), tower)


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
        # No candidate block overlaps another, nor any goal another candidate names.
        blocks = {'route': (program, c.ROUTE_GOALS)}
        for module in (net_infantry_commit, net_scout_identity):
            blocks[module.NAME] = module.program(), module.GOALS
        for name, (_, goals) in blocks.items():
            self.assertEqual(c.occupied(c.program().render(), goals), [])
            for other, (q, _) in blocks.items():
                if other != name:
                    self.assertEqual(c.occupied(q.render(), goals), [], (name, other))
        used = {int(n) for n in re.findall(r'(?<![\w.-])13\d{3}(?!\w)', program.render())}
        self.assertLessEqual(used, set(c.ROUTE_GOALS))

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
        near = dict(x=4000, y=3000, uid=77)
        dest = retreat(towers=[near]).orders[0][1]
        block = dict(x=1900, y=3000, uid=88)
        self.assertLess(clearance(dest, block), 0)
        for order in ((near, block), (block, near)):
            g = retreat(towers=[near])
            (_, new, _), = scan(g, 100, *order)
            self.assertEqual((g.g[c.TOWER], g.g[c.OTHER_ID]), (77, 88))
            self.assertGreater(min(clearance(new, near), clearance(new, block)), c.SAFE)

    def test_known_third_tower_and_static_scan_permutations_never_overwrite(self):
        east, north, west = (dict(x=4100, y=3000, uid=71), dict(x=3000, y=4100, uid=72),
                            dict(x=1900, y=3000, uid=73))
        for initial in permutations((east, north, west)):
            f = retreat(towers=initial)
            old_orders, old_deadline = list(f.orders), f.g[c.SLOT+11]
            for ms, order in enumerate(permutations(initial), 100):
                self.assertEqual(scan(f, ms, *order), [])
                self.assertEqual(f.g[c.OTHER_ID], c.INCOMPLETE)
                self.assertEqual(f.g[c.SLOT+11], old_deadline)
            # Even with a reduced scan we cannot infer novelty from an
            # incomplete snapshot of the tower set when the route was issued.
            self.assertEqual(scan(f, 200, east, west), [])
            self.assertEqual(f.orders, old_orders)

    def test_visible_new_tower_not_displaced_by_closer_fog_memories(self):
        ghosts = (dict(x=2900, y=3000, uid=81, visible=False),
                  dict(x=3000, y=2900, uid=82, visible=False))
        seen = set()
        for towers in permutations((*ghosts, BLOCK)):
            f = retreat()
            (order,) = scan(f, 100, *towers)
            seen.add(order)
            self.assertGreater(clearance(order[1], BLOCK), c.SAFE)
            for g in ghosts:  # Already inside both memories: never deeper than the old order.
                self.assertGreaterEqual(clearance(order[1], g), clearance(WEST, g))
            self.assertEqual((f.g[c.TOWER], f.g[c.OTHER_ID]), (BLOCK['uid'], -1))
        self.assertEqual(len(seen), 1)
        # The same coordinates really visible are not harmless: coverage
        # is incomplete and neither ranking nor the path oracle proves safety.
        f = retreat()
        original = list(f.orders)
        self.assertEqual(scan(f, 100, *[dict(t, visible=True) for t in ghosts], BLOCK), [])
        self.assertEqual((f.orders, f.g[c.SLOT+11]), (original, START+1400))

    def test_duplicate_scan_is_not_a_third_tower_and_conflicts_fail_closed(self):
        expected = scan(retreat(), 100, BLOCK)
        f = retreat()
        self.assertEqual(scan(f, 100, BLOCK, BLOCK, BLOCK), expected)
        self.assertEqual(scan(f, 200, BLOCK, BLOCK), [])
        f = retreat()
        self.assertEqual(scan(f, 100, BLOCK, dict(BLOCK, reach=11)), [])
        self.assertEqual(f.g[c.OTHER_ID], c.INCOMPLETE)
        self.assertEqual(f.g[c.SLOT+11], START+1400)

    def test_dropped_or_unverifiable_tower_does_not_authorize_recheck(self):
        near = dict(x=4000, y=3000, uid=77)
        for change in ('visibility', 'gone', 'moved', 'destroyed', 'invalid_range'):
            with self.subTest(change=change):
                f = retreat(towers=[near])
                f.g['timemilli'] = START+100
                f.actions(c.reset())
                f.tower(**dict(near, reach=0 if change == 'invalid_range' else 10))
                f.tower(**BLOCK)
                f.local.clear()
                f.cover()
                if change == 'visibility':
                    f.visible_tiles[40, 30] = False
                elif change == 'gone':
                    del f.targets[77]
                elif change == 'moved':
                    f.targets[77]['precise-x'] += 100
                elif change == 'destroyed':
                    f.targets[77]['hitpoints'] = 0
                f.g[c.HIT] = 1
                f.run('guard')
                self.assertEqual((len(f.orders), f.g[c.SLOT+11]), (1, START+1400))

    def test_do_not_trade_safe_midpoint_for_another_tower_exposure(self):
        f = retreat(towers=[dict(x=3900, y=3000, uid=77)])
        (kind, old, _), = f.orders
        near = dict(x=3900, y=3000, uid=77)
        block = dict(x=old[0]-600, y=3000, uid=88)
        self.assertLess(clearance(old, block), 0)
        self.assertGreater(clearance(((3000+old[0])/2, 3000), near), c.SAFE)
        self.assertEqual(scan(f, 100, near, block), [])
        self.assertEqual(f.g[c.SLOT+11], START+1400)

    def test_history_capacity_never_forgets_a_previously_seen_tower(self):
        f, seen = retreat(), []
        for ms, uid in enumerate(range(81, 85), 100):
            seen.append(ahead(f, uid))
            self.assertEqual(len(scan(f, ms, *map(fog, seen[:-2]), *seen[-2:])), 1)
        deadline, calls = f.g[c.SLOT+11], len(f.calls)
        for ms, uid in ((200, 85), (300, 81)):  # A fifth tower, or a reused ID, changes nothing.
            self.assertEqual(scan(f, ms, *map(fog, seen[-2:]), ahead(f, uid)), [])
        self.assertEqual((f.g[c.SLOT+11], len(f.calls)), (deadline, calls))

    def test_native_return_and_normal_home_retreat_outside_cooldown(self):
        for flag in (False, True):
            f = Field(recheck=flag)
            f.g['var93'] = 5  # Leave the native active retreat phase intact.
            self.assertEqual(scan(f, 0), [])
            f.g['var93'] = 7
            self.assertEqual(scan(f, 1), [('action-move', WEST, 12)])
            self.assertEqual(scan(f, 1400), [])
            self.assertEqual(scan(f, 1401), [('action-move', WEST, 12)])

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
        # BLOCK shaped this chain. Fogged, it still rules out the way back. Absent, it stops the chain.
        self.assertEqual(scan(f, 200, second), [])
        self.assertEqual(scan(f, 200, fog(BLOCK), second), [])
        side = dict(second, reach=4)
        (_, new, _), = scan(f, 250, fog(BLOCK), side)
        self.assertGreater(min(clearance(new, BLOCK), clearance(new, side)), c.SAFE)
        for ms, towers in ((300, (BLOCK, fog(side))), (400, (side, fog(BLOCK))), (500, (BLOCK, side))):
            self.assertEqual(scan(f, ms, *towers), [])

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
            self.assertEqual((new.g[c.REASON], len(new.calls)), (old.g[c.REASON], len(old.calls)))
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
                self.assertLessEqual(len(first+[late]), 2)
                for t in first+[late]:
                    # Compare whole straight segments independently of both
                    # the emitted proofs and the interpreter's rounded distance.
                    self.assertGreater(clearance(orders[0][1], t), c.SAFE-2)
                    self.assertGreaterEqual(min(c.SAFE, minimum_clearance((3000, 3000), orders[0][1], t)),
                                            min(c.SAFE, minimum_clearance((3000, 3000), dest, t))-2)
            else:
                kept += 1
                stuck += clearance(dest, late) < c.SAFE-2
        self.assertGreater(changed, 20)
        self.assertGreater(kept, 20)
        self.assertLess(stuck, changed)



class MemoryTests(unittest.TestCase):
    """A fogged tower rules out destinations. It is never a trigger of its own."""

    def test_reported_early_order_into_a_fogged_known_tower(self):
        for known in (BLOCK, fog(BLOCK), None):
            f = retreat()
            (_, dest, _), = scan(f, 100, BLOCK)
            old = f.g[c.SLOT+11]
            second = dict(x=dest[0]+300, y=dest[1], uid=89)
            self.assertEqual(scan(f, 200, *filter(None, (known, second))), [])
            self.assertEqual((f.g[c.SLOT+11], len(f.orders)), (old, 2))

    def test_reported_ordinary_retreat_matches_k1(self):
        ghost = dict(x=1900, y=3000, uid=81)
        for x in range(1500, 2101, 50):
            orders = [scan(Field(recheck=flag), 0, fog(dict(ghost, x=x))) for flag in (False, True)]
            self.assertEqual(*orders)
        # K1 cavalry sidesteps there to wait for siege. Without a live tower there is nothing
        # to wait for, so the candidate takes the shortest way out. Both end up clear of it.
        for flag in (False, True):
            (kind, dest, _), = scan(Field(False, recheck=flag), 0, fog(ghost))
            self.assertEqual((kind, clearance(dest, ghost) > 200), ('action-move', True))
        (_, dest, _), = scan(Field(recheck=True), 0, fog(ghost))
        self.assertEqual(clearance(dest, ghost), 350)

    def test_retreat_does_not_halt_inside_a_remembered_range(self):
        """Spears and the way home are both blocked. K1 leaves the tower, and so must the candidate."""
        spears = [obj(90+i, 906, (3300, 3000), base=93) for i in range(4)]
        for x in (1950, 2050, 2200):
            ghost = dict(x=x, y=3000, uid=81)
            for flag in (False, True):
                f = Field(False, recheck=flag)
                (kind, dest, _), = scan(f, 0, fog(ghost), foes=spears)
                self.assertEqual(kind, 'action-move')
                self.assertGreater(clearance(dest, ghost), min(200, clearance((3000, 3000), ghost)))
        f = Field(recheck=True)  # One extra attempt, then the ordinary halt.
        f.paths = [c.FAR]*20
        self.assertEqual(scan(f, 0, fog(BLOCK))[0][0], 'action-stop')

    def test_memory_alone_is_not_live_activity(self):
        near = dict(x=3900, y=3000, uid=81)  # The group stands one tile inside its range.
        self.assertEqual(len(scan(Field(), 0, fog(near), hit=0)), 1)
        f = Field(recheck=True)
        self.assertEqual(scan(f, 0, fog(near), hit=0), [])
        self.assertEqual((f.g[c.TOWER], f.g[c.CLOSE], f.g[c.MEM_ID[0]]), (0, 0, 81))
        f = retreat()  # Nor does it replace an order that runs into its range.
        self.assertEqual(scan(f, 100, fog(BLOCK)), [])
        (_, dest, _), = scan(f, 200, BLOCK)  # Really seen now: a new visible danger.
        self.assertGreater(clearance(dest, BLOCK), c.SAFE)

    def test_attack_is_not_ordered_into_a_remembered_range(self):
        for enemy, hit in ((obj(91, 900, (3400, 3000), base=7), 1), (obj(92, 904, (3400, 3000)), 0)):
            for ghost, attacks in (((), True), ((fog(dict(x=4500, y=3000, uid=81)),), False)):
                orders = [scan(Field(recheck=flag), 0, *ghost, hit=hit, foes=[enemy]) for flag in (False, True)]
                self.assertEqual(*orders)
                self.assertEqual(any(o[0] == 'attack' for o in orders[1]), attacks)

    def test_unknown_or_too_many_memories_stop_early_orders_only(self):
        far = [dict(x=x, y=y, uid=70+i, reach=4) for i, (x, y) in enumerate(((4500, 4500), (4500, 1500), (1500, 4500)))]
        self.assertEqual(len(scan(retreat(), 100, BLOCK, *map(fog, far[:2]))), 1)
        for order in permutations((*map(fog, far), BLOCK)):
            f = retreat()
            self.assertEqual(scan(f, 100, *order), [])
            self.assertEqual((f.g[c.MEM_SCAN], f.g[c.SLOT+11]), (c.INCOMPLETE, START+1400))
        for bad in (dict(far[0], reach=0), dict(far[0], uid=0), dict(far[0], hp=-1), dict(far[0], reach=-1)):
            f = retreat()
            self.assertEqual(scan(f, 100, fog(bad), BLOCK), [])
            self.assertEqual(scan(f, 1400, fog(bad), BLOCK), scan(retreat(False), 1400, BLOCK))
        # Issued with an unrepresentable scan: a smaller later scan proves nothing.
        f = retreat(towers=[*map(fog, far)])
        self.assertEqual(scan(f, 100, BLOCK), [])
        # A dead tower is no memory. A conflicting second sighting is no evidence.
        self.assertEqual(len(scan(retreat(), 100, fog(dict(far[0], hp=0)), BLOCK)), 1)
        self.assertEqual(scan(retreat(), 100, fog(far[0]), fog(dict(far[0], reach=5)), BLOCK), [])
        self.assertEqual(len(scan(retreat(), 100, fog(far[0]), fog(far[0]), BLOCK)), 1)

    def test_memory_seen_at_issue_must_still_be_in_the_scan(self):
        ghost = dict(x=4500, y=4500, uid=81, reach=4)
        self.assertEqual(len(scan(retreat(towers=[fog(ghost)]), 100, fog(ghost), BLOCK)), 1)
        self.assertEqual(len(scan(retreat(towers=[fog(ghost)]), 100, ghost, BLOCK)), 1)
        self.assertEqual(scan(retreat(towers=[fog(ghost)]), 100, BLOCK), [])

    def test_groups_keep_their_own_memories(self):
        ghost = dict(x=4500, y=4500, uid=81, reach=4)
        f = retreat(towers=[fog(ghost)])
        f.g['var103'] = 5
        self.assertEqual(len(scan(f, 10)), 1)  # Group 5 never met the ghost.
        rows = [[f.g[c.ROUTE_MORE+12*n+slot] for n in range(3)] for slot in (11, 10)]
        self.assertEqual(rows, [[81, -1, START], [-1, -1, START+10]])
        self.assertEqual(len(scan(f, 100, BLOCK)), 1)
        self.assertEqual([f.g[c.ROUTE_MORE+12*n+11] for n in range(3)], rows[0])
        f.g['var103'] = 6
        self.assertEqual(scan(f, 110, BLOCK), [])

    def test_random_memories_are_never_entered_deeper(self):
        rng = random.Random(17)
        early = ordinary = same = 0
        for _ in range(900):
            def tower(uid):
                return dict(x=rng.randint(1200, 4800), y=rng.randint(1200, 4800), uid=uid,
                            reach=rng.randint(4, 11), visible=rng.random() < .4)
            first, ranged = [tower(70+i) for i in range(rng.choice((0, 1, 2)))], rng.random() < .5
            old, new = (Field(ranged, recheck=flag) for flag in (False, True))
            a, b = scan(old, 0, *first), scan(new, 0, *first)
            for kind, dest, _ in b:
                if kind == 'action-move':
                    ordinary += 1
                    for t in first:  # K1's own rule: two tiles clear, or at least better than now.
                        self.assertGreater(clearance(dest, t), min(200, clearance((3000, 3000), t))-2)
            if new.g[c.REASON] == old.g[c.REASON] == 7:
                self.assertEqual(a, b)
                same += 1
            if not b or b[0][0] != 'action-move':
                continue
            dest = b[0][1]
            now = [dict(t, visible=rng.random() < .4) for t in first] + [dict(tower(88), visible=True)]
            rng.shuffle(now)
            for _, moved, _ in scan(new, 100, *now):
                early += 1
                for t in now:
                    before = min(c.SAFE, clearance(dest, t))
                    self.assertGreaterEqual(clearance(moved, t), c.SAFE-2 if t['visible'] else before-2)
                    self.assertGreaterEqual(min(c.SAFE, minimum_clearance((3000, 3000), moved, t)),
                                            min(c.SAFE, minimum_clearance((3000, 3000), dest, t))-2)
        self.assertGreater(min(early, ordinary, same), 40)


class ChainTests(unittest.TestCase):
    def test_reported_delay_of_normal_decisions_is_bounded(self):
        """Twelve skirmishers press all the time. A new tower appears just before every deadline."""
        press = [obj(300+i, 900, (3500, 3000), base=7) for i in range(12)]
        for flag, wait in ((False, 1400), (True, c.CHAIN)):
            f, seen = retreat(flag), []
            for uid in range(81, 91):
                ms = f.g[c.SLOT+11]-START-1
                tower = ahead(f, uid)
                if not scan(f, ms, *map(fog, seen[:-1]), *seen[-1:], tower, foes=press):
                    break
                self.assertEqual(f.g[c.REASON], c.REROUTE)
                self.assertLessEqual(f.g[c.SLOT+11], START+c.CHAIN)
                seen.append(tower)
            self.assertEqual((f.g[c.SLOT+11]-START, len(seen) > 1), (wait, flag))
            self.assertEqual(len(scan(f, wait, foes=press)), 1)
            self.assertEqual(f.g[c.REASON], 4)  # The native skirmisher rule, unchanged.
            self.assertEqual(f.g[c.SLOT+11], START+wait+1400)
        # That normal order starts a new chain with its own bound.
        self.assertEqual(f.g[c.ROUTE_MORE+24+11], START+c.CHAIN)

    def test_single_reroute_keeps_a_whole_cooldown_and_a_rewound_clock_stops_it(self):
        f = retreat()
        self.assertEqual(len(scan(f, 1399, BLOCK)), 1)
        self.assertEqual(f.g[c.SLOT+11], START+2799)
        f = retreat()
        self.assertEqual(scan(f, -1, BLOCK), [])


def framed(f):
    """What the candidate's XS logger would copy from the goals after the last order."""
    scout = f.calls[-1] == f'"{c.ROUTE_RECORDERS[1].lower()}"'
    f.g.update({c.p.SELF: 2, c.NOW: 10, 16: 6, 12218: 5, 'var106': 4, 'var107': 24})
    trace = c.ROUTE_SCOUT_TRACE if scout else c.ROUTE_TRACE
    values = [int(g) if isinstance(g, str) else f.g[key(SYMBOLS.get(g, g))] for g in trace]
    return link.ROUTE.pack(link.ROUTE_HEAD, *values, link.ROUTE_HEAD+1)


class RecordTests(unittest.TestCase):
    def test_k1_reader_refuses_every_candidate_record(self):
        rng, seen = random.Random(5), set()
        for _ in range(500):
            f = Field(rng.random() < .5, recheck=True)
            towers = [dict(x=rng.randint(1500, 4500), y=rng.randint(2000, 4000), uid=70+i, reach=rng.randint(4, 11),
                           visible=rng.random() < .6) for i in range(rng.randint(0, 3))]
            foes = [obj(90+i, cls, (rng.randint(3010, 3900), 3000), base=base) for i, (cls, base) in
                    enumerate(rng.choices(((904, 83), (900, 7), (900, 7), (900, 4), (906, 93), (950, 358)), k=rng.randint(0, 7)))]
            f.paths = [rng.choice((4, 4, c.FAR)) for _ in range(4)]
            hit = rng.choice((0, 1, 1))
            for ms, extra in ((0, ()), (100, (BLOCK,))):
                if scan(f, ms, *towers, *extra, hit=hit, foes=foes):
                    frame = framed(f)
                    rest, (event,) = link.route_split(ready()+frame)
                    self.assertEqual((rest, event['reason']), (ready(), f.g[c.REASON]))
                    seen.add(event['reason'])
                    for data in (frame, ready()+frame):
                        with self.assertRaises(ValueError):
                            wire.split(data)
            self.assertFalse({f'"{name.lower()}"' for name in c.RECORDERS} & set(f.calls))
        self.assertEqual(seen, {*c.REASONS, c.REROUTE}-{8})
        self.assertNotIn(c.REROUTE, c.REASONS)

    def test_scout_record_of_this_candidate_is_marked_too(self):
        f = Field(recheck=True)
        f.selected = f.targets[501] = obj(501, 947, (3000, 3000), player=1, **{
            'under-attack': 1, 'attacker-count': 0, 'action': 0, 'target-class-id': 904})
        f.g.update(var72=501, vartmp2888=1, vartmp2882=947, var5152=3)
        f.pos(84, (3000, 3000))
        f.actions(c.scout_inputs())
        f.run('scout')
        self.assertEqual(link.route_split(framed(f))[1][0]['reason'], 8)

    def test_chain_is_recorded_and_contradictions_are_refused(self):
        f = retreat()
        scan(f, 1399, BLOCK)
        good = framed(f)
        event, = link.route_split(notice(1002, -5, t=20)+good)[1]
        self.assertEqual([event[k] for k in ('reason', 'tower_id', 'other_id', 'memory', 'since', 'clock', 'until')],
                         [c.REROUTE, 88, -1, 0, START, START+1399, START+2799])
        nums = link.ROUTE.unpack(good)
        for change in (dict(since=START-2), dict(until=START+2800), dict(clock=START+1400), dict(tower_id=0),
                       dict(other_id=c.INCOMPLETE), dict(memory=c.INCOMPLETE), dict(reason=7), dict(reason=8),
                       dict(reason=11), dict(group=7), dict(seat=0), dict(n=0)):
            row = {**dict(zip(link.ROUTE_FIELDS, nums[1:-1])), **change}
            with self.subTest(change), self.assertRaises(ValueError):
                link.route_split(link.ROUTE.pack(nums[0], *row.values(), nums[-1]))
        for bad in (good[:-4], good[:2], good[:-4]+bytes(4), contact(), emitted(f, c.TRACE)):
            with self.assertRaises(ValueError):  # K1 contact records are foreign to this stream.
                link.route_split(bad)

    def test_logger_writes_only_the_candidate_header(self):
        text = link.route_loggers().decode()
        self.assertEqual(text.count(f'xsWriteInt({link.ROUTE_HEAD});'), 2)
        self.assertNotIn(str(wire.CONTACT_HEAD), text)
        self.assertEqual(text.count('xsWriteInt('), 2*(len(link.ROUTE_FIELDS)+2)+len(wire.NOTICE_FIELDS)+2)
        for name in c.RECORDERS:
            self.assertNotIn(name, text)
            self.assertNotIn(name, c.program(recheck=True).render())
        for name in c.ROUTE_RECORDERS:
            self.assertEqual(text.count(f'void {name}()'), 1)
            self.assertNotIn(name, link.loggers().decode() + c.program().render())
        self.assertNotRegex(text, r'xsGetGoal\((-1|0)\)|xsSetGoal')


class LinkedField(HostSteps, Field):
    """Enter through the edited rules of the public synthetic host."""


class LinkTests(unittest.TestCase):
    def test_linked_scans_match_the_fragment(self):
        scenes = [((), (BLOCK,)), ((fog(BLOCK),), (BLOCK,)), ((BLOCK,), ()),
                  ((dict(x=4000, y=3000, uid=77),), (BLOCK, dict(x=4000, y=3000, uid=77, visible=False)))]
        for size in (12, 14):
            raw = host(size)
            dst, receipt = link.dry_link(raw, c.program(recheck=True), c.ROUTE_GOALS, synthetic=True)
            self.assertLessEqual(receipt['max_elements'], 32)
            self.assertEqual((receipt['host'], receipt['packaged'], receipt['rules']),
                             ('synthetic', False, c.START+len(c.program(recheck=True).rows)+1))
            script = teacher_flow.parse(dst.decode())[0]
            for first, later in scenes:
                a, b = Field(recheck=True), LinkedField(recheck=True)
                b.script = script
                for ms, towers in ((0, first), (100, later), (1400, later), (2800, first)):
                    self.assertEqual(scan(a, ms, *towers), scan(b, ms, *towers))
                self.assertEqual((a.orders, a.calls, a.sn), (b.orders, b.calls, b.sn))
                self.assertGreater(len(a.orders), 1)
        with self.assertRaisesRegex(ValueError, 'not the frozen K'):
            link.dry_link(raw, c.program(recheck=True), c.ROUTE_GOALS)
        for goal in ('13000', '13096', '13140', '13175'):
            with self.assertRaisesRegex(ValueError, 'goals in use'):
                link.dry_link(raw.replace(b'20002', goal.encode()), c.program(recheck=True), c.ROUTE_GOALS, synthetic=True)

    def test_jump_outside_the_script_is_refused(self):
        raw = host().replace(b'(up-modify-goal 20002 c:+ 1)', b'(UP-JUMP-DIRECT c: 9999)')
        with self.assertRaisesRegex(ValueError, 'jump outside'):
            link.dry_link(raw, c.program(recheck=True), c.ROUTE_GOALS, synthetic=True)


if __name__ == '__main__':
    unittest.main()
