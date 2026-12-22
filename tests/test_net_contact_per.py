"""Execute the new PER branches with synthetic DUC lists and typed operands."""
import math
import unittest

from tests.contact_stub import Field, obj
from tools import net_contact_per as c, native_inventory


def ram(uid=77, action=600, xy=(3750, 3000), kind='battering-ram'):
    return obj(144, 913, xy, player=1,
               **{'type': kind, 'action': action, 'target-unique-id': uid})


class GuardTests(unittest.TestCase):
    def check_move(self, f, reason):
        self.assertEqual(f.run('guard'), 3029 if f.g['var121'] == 1 else 1873)
        self.assertEqual(len(f.orders), 1)
        self.assertEqual(f.orders[0][0], 'action-move')
        self.assertEqual(f.g[c.REASON], reason)
        self.assertEqual(f.calls, ['"abcontactrecord"'])
        self.assertEqual(f.sn, {'sn-target-point-adjustment': 5, 'sn-focus-player': 7})
        return f.orders[0][1]

    def passthrough(self, f):
        self.assertEqual(f.run('guard'), f.g['___ra2___'])
        self.assertEqual((f.orders, f.calls), ([], []))

    def test_rule_budget_and_native_return(self):
        program = c.program()
        info = native_inventory.checked(program.render().encode())
        self.assertEqual(info['rules'], len(program.rows))
        self.assertLess(c.START+len(program.rows), 10000)
        self.assertEqual(info['footprints']['direct_orders'], 4)
        for n in (3038, 3300, 3422):
            f = Field()
            f.tower()
            f.cover()
            f.g['___ra2___'] = n
            self.passthrough(f)

    def test_no_lure_flags_required_and_group_deadline(self):
        f = Field()
        f.tower(x=4100)  # ten tiles of reach plus one tile of clearance
        f.cover()
        dest = self.check_move(f, 1)
        self.assertGreater(math.dist(dest, (4100, 3000)), 1300)
        self.assertEqual(f.run('guard'), 3029)
        self.assertEqual(len(f.orders), 1)  # no move/patrol overwrite during break
        f.g['var103'] = 3
        self.assertEqual(f.run('guard'), 3029)
        self.assertEqual(len(f.orders), 2)
        f.g['timemilli'] += 1500
        f.g[c.GAP] = 500
        self.assertEqual(f.run('guard'), 2902)

    def test_no_friendly_or_unrelated_group_interventions(self):
        for typ in (0, 7):
            f = Field(group=typ)
            f.tower()
            f.cover()
            self.passthrough(f)
        for cls, reach in ((952, 0), (900, 10)):
            f = Field()
            f.tower(cls=cls, reach=reach)
            f.cover()
            self.passthrough(f)
        f = Field(ranged=False)
        f.g['var108'] = 906
        f.tower()
        f.cover()
        self.passthrough(f)

    def test_cover_requires_target_action_and_proximity(self):
        for decoys in ((), (ram(uid=303),), (ram(action=3),), (ram(xy=(2100, 3000)),)):
            f = Field(False)
            f.tower()
            f.cover(*decoys)
            self.assertEqual(f.g[c.RAM], 0)
            self.check_move(f, 2)
        for kind in ('battering-ram', 'capped-ram', 'siege-ram', 'armored-elephant', 'siege-elephant'):
            f = Field(False)
            f.tower()
            f.cover(ram(kind=kind))
            self.assertEqual(f.g[c.RAM], 1)
            self.passthrough(f)

    def test_spear_under_tower_overrides_ram_even_if_filtered(self):
        for unit in (93, 358, 359, 1786, 1787, 1788):
            f = Field(False)
            f.tower()
            f.cover(ram())
            f.target(obj(55, 906, (4000, 3000), base=unit), filtered=False)
            self.assertEqual((f.g[c.SPEAR_GUARD], f.g[c.SPEARS]), (1, 0))
            self.check_move(f, 3)
        f = Field(False, size=3)
        f.cover()
        f.target(obj(55, 906, (3200, 3000), base=93))
        self.check_move(f, 3)

    def test_ready_attack_or_kite_before_patrol(self):
        f = Field()
        f.selected = {'under-attack': 0, 'attacker-count': 2}
        f.actions(c.damage())
        f.cover()
        f.target(obj(91, 900, (3450, 3000)))
        self.assertEqual(f.run('guard'), 3029)
        self.assertEqual(f.orders, [('attack', 91, 12)])
        self.assertEqual(f.g[c.REASON], 5)
        self.assertEqual(f.sn['sn-focus-player'], 7)
        f = Field(size=7)
        f.selected = {'under-attack': 1, 'attacker-count': 0}
        f.actions(c.damage())
        f.cover()
        for i, kind in enumerate((7, 6, 1155)):
            f.target(obj(80+i, 900, (3540+i, 3000), base=kind))
        self.check_move(f, 4)
        f = Field()
        f.cover()
        f.g[c.HIT] = 1
        self.check_move(f, 7)

    def test_first_arrow_does_not_abort_favorable_open_charge(self):
        for case in ('clear', 'equal', 'defended', 'spear', 'distant', 'lost'):
            f = Field(False, size=5)
            f.cover()
            f.g[c.HIT] = 1
            f.g['var132'] = 5 if case == 'equal' else 2
            if case == 'defended':
                f.g['var154'] = 270
            if case == 'spear':
                f.target(obj(51, 950, (3460, 3000), base=1787), filtered=False)
            f.visible = case != 'lost'
            f.target(obj(60, 900, (3900 if case == 'distant' else 3450, 3000)))
            if case == 'clear':
                self.passthrough(f)
            else:
                self.check_move(f, 7)

    def test_safe_worker_only_and_no_restart(self):
        for ranged, dx in ((True, 500), (False, 130)):
            f = Field(ranged)
            f.cover()
            f.target(obj(42, 904, (3000+dx, 3000)))
            f.soldiers[0]['target-unique-id'] = 42
            self.assertEqual(f.run('guard'), 3029 if ranged else 1873)
            self.assertEqual(f.orders, [('attack', 42, 11)])
            self.assertEqual(f.g[c.REASON], 6)
        for risk in ('hidden', 'filtered', 'escort', 'far', 'tower', 'retreat', 'ally', 'gone', 'tc'):
            f = Field()
            if risk == 'tower':
                f.tower(x=4500)
            f.cover()
            f.visible = risk != 'hidden'
            f.target(obj(42, 904, (3800 if risk == 'far' else 3650, 3000),
                         player=4 if risk == 'ally' else 2), filtered=risk != 'filtered')
            if risk == 'gone':
                f.targets.clear()
                f.selected = obj(654, 904, (3450, 3000))
            if risk == 'escort':
                f.g['var132'] = 2
            if risk == 'retreat':
                f.g['var93'] = 5
            if risk == 'tc':
                f.g['var154'] = 0
            self.passthrough(f)
            self.assertEqual(f.sn['sn-focus-player'], 7)

    def test_nearest_tower_order_clipping_and_blocked_route(self):
        for a, b in ((3900, 4700), (4700, 3900)):
            f = Field()
            f.tower(x=a, uid=1)
            f.tower(x=b, uid=2)
            f.cover()
            self.assertEqual((f.g[c.DIST], f.g[c.SECOND]), (900, 700))
            self.check_move(f, 1)
        f = Field()
        f.pos(363, (100, 3500))
        f.tower(x=1050, y=3500)
        f.cover()
        x, y = self.check_move(f, 1)
        self.assertEqual(x, 100)
        self.assertNotEqual(y, 3500)
        f = Field()
        f.tower()
        f.cover()
        f.paths = [65535, 89, 4]
        self.assertNotEqual(self.check_move(f, 1)[1], 3000)
        f = Field()
        f.tower()
        f.cover()
        f.paths = [65535]*4
        self.assertEqual(f.run('guard'), 3029)
        self.assertEqual((f.orders[0][0], f.g[c.REASON]), ('action-stop', 9))

    def test_multiple_towers_and_reset(self):
        f = Field(False)
        f.tower()
        f.tower(x=4050, y=3400, uid=2)
        f.cover(ram())
        self.check_move(f, 2)
        f.actions(c.reset())
        self.assertEqual((f.g[c.HIT], f.g[c.RAM], f.g[c.TOWER], f.g[c.GAP]),
                         (0, 0, -1, c.FAR))
        self.assertEqual(f.g[c.SECOND], c.FAR)

    def test_scout_retreat_and_preserve_worker_attack(self):
        for cls, hit, action, expected in ((947, 1, 0, 7630), (912, 0, 600, 7630),
                                          (947, 0, 0, 7394), (904, 1, 0, 7394)):
            f = Field()
            f.selected = f.targets[501] = obj(501, cls, (3000, 3000), player=1,
                **{'under-attack': hit, 'attacker-count': 0, 'action': action, 'target-class-id': 904})
            f.g.update(var72=501, vartmp2888=1, vartmp2882=cls, var5152=3)
            f.pos(84, (3000, 3000))
            f.actions(c.scout_inputs())
            self.assertEqual(f.run('scout'), expected)
            self.assertEqual(len(f.orders), int(bool(hit) and cls != 904))
            if f.orders:
                self.assertEqual(f.orders[0], ('action-move', (2350, 3000), 1))
                self.assertEqual(f.g[c.REASON], 8)
                self.assertEqual(f.run('scout'), 7630)
                self.assertEqual(len(f.orders), 1)
