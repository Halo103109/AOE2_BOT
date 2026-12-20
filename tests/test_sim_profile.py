from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules, Slot, World
from sim.combat import damage
from sim.map import Grid
from tools import sim_data as data
from tools import sim_profile as p


def unit(uid, **kwargs):
    """Synthetic input. Use non-game values to catch fallback to reference stats."""
    row = dict(id=uid, kind='unit', name='Same Name', name_zh='同名', hp=41, speed=1.0,
               age=1, los=7, attack_delay_s=.2500000001, accuracy=100, reload_s=1.25,
               attacks={'4': 7}, armors={'3': 3, '4': 1}, base_armor=10000,
               displayed_attack=7, range=0, min_range=0, blast_radius=0,
               collision=[.25, .25], projectiles=1., max_projectiles=1, projectile_id=-1,
               projectile_speed=None, secondary_projectile_speed=None, population=1,
               population_space=0, capacity=5, garrison=0, head_id=-1, stack_id=-1,
               producer_id=101, time_s=22, cost=dict(food=0, wood=1, gold=3, stone=2),
               cost_entries=[[1, 1, 1], [2, 2, 1], [3, 3, 1]])
    row.update(kwargs)
    return row


def structure(uid, **kwargs):
    row = unit(uid, kind='building', population=0, hp=301, speed=0, collision=[1.5, 1.5],
               displayed_attack=0, attacks={}, accuracy=0, reload_s=0, projectiles=0,
               attack_delay_s=None)
    row.update(kwargs)
    return row


def cache(*rows):
    return dict(build=1, units={str(u['id']): u for u in rows}, techs={})


def reference(**rows):
    return dict(schema='sim.rules.v1', rates={'food': .387}, types=rows, techs={})


class ProfileTests(unittest.TestCase):
    def test_exact_ids_signed_classes_and_combat(self):
        original = cache(unit(38, armors={'4': -3, '8': 2, '3': 0}),
                         unit(93, attacks={'4': 7, '8': 13, '25': 100}),
                         unit(1786, producer_id=1665, hp=60))
        result, audit = p.arena(original, [1786, 93, 38])
        self.assertEqual(result, p.arena(original, [38, 93, 1786])[0])
        self.assertEqual(set(result['types']), {'id38', 'id93', 'id1786'})
        self.assertEqual(audit['types']['id1786']['form_id'], 1786)
        rules = Rules.from_dict(result)
        a, b = rules.types['id93'], rules.types['id38']
        self.assertEqual(b.cost, (0, 1, 3, 2))
        self.assertEqual((b.armor, b.windup, b.reach, b.radius), (-3, .25, 0, .25))
        self.assertEqual(damage(a, b), 21)  # (7 + 3) + (13 - 2), class 25 absent.
        w = World(Grid.plain(16, 16), [Slot(2), Slot(7)], rules=rules)
        x = w.spawn(2, 'id93', (4, 8))
        y = w.spawn(7, 'id38', (5, 8))
        w.advance({2: [Order(x, 'attack', y)]}, until=1.25)
        self.assertEqual(w.units[y].hp, b.hp - 21)

    def test_building_form_head_and_crew_speed(self):
        source = cache(structure(109, age_variants={'3': 141}, head_id=621),
                       structure(141, age=3, head_id=621, attacks={'3': 8}, displayed_attack=8,
                                 secondary_projectile_speed=6.5, garrison=11, hp=600,
                                 population_space=9., range=4, reload_s=2, accuracy=100, projectiles=1),
                       structure(621, age_variants={'3': 484}, stack_id=109),
                       structure(484, stack_id=109, time_s=81, cost={'wood': 130}))
        ref = reference(town_center=dict(hp=1, age=3, accepts=['food'], attack=9, bonus={'ship': 4}))
        result, audit = p.overlay(source, ref)
        tc = Rules.from_dict(result).types['town_center']
        self.assertEqual((tc.hp, tc.age, tc.seconds, tc.footprint), (600, 3, 81, 3))
        self.assertEqual((tc.cost, tc.housing, tc.garrison), ((0, 130, 0, 0), 9, 11))
        self.assertTrue(tc.needs_crew and tc.pierce)
        self.assertEqual((tc.shots, tc.projectile, tc.windup, tc.bonus), (1, 6.5, 0, ()))
        self.assertIn('secondary_projectile_speed', audit['types']['town_center']['notes'])
        self.assertEqual(audit['types']['town_center']['production_id'], 484)
        self.assertEqual(p.overlay(source, ref, age=1)[0]['types']['town_center']['hp'], 301)
        exact, _ = p.arena(source, [109, 141])
        self.assertEqual(exact['types']['id109']['hp'], 301)
        self.assertEqual(exact['types']['id141']['hp'], 600)

    def test_reference_production_and_tech_changes(self):
        source = cache(unit(38), structure(101), structure(103))
        source['techs']['67'] = unit(67, producer_id=103, time_s=40, cost={'gold': 85})
        ref = reference(knight=dict(group='cavalry', producer='stable', requires=['smith']),
                        stable={}, smith={})
        ref['techs']['forging'] = dict(producer='smith', age=2, groups=['cavalry'],
                                      changes={'reach': 1, 'attack': 2})
        before = deepcopy(ref)
        profile, _ = p.overlay(source, ref)
        self.assertEqual(before, ref)
        rules = Rules.from_dict(profile)
        self.assertEqual(rules.rates['food'], .387)
        knight = rules.types['knight']
        self.assertEqual((knight.producer, knight.requires), ('stable', ('smith',)))
        tech = rules.techs['forging']
        self.assertEqual((tech.seconds, tech.cost), (40, (0, 0, 85, 0)))
        changed = rules.apply(dict(rules.types), tech)['knight']
        self.assertEqual((changed.attack, dict(changed.attacks)[4]), (9, 9))
        source['techs']['67']['producer_id'] = 101
        self.assertRaisesRegex(ValueError, 'producer', p.overlay, source, ref)
        self.assertRaisesRegex(ValueError, 'unmapped', p.overlay, source, reference(unknown={}))

    def test_exclusions_are_reported_not_substituted(self):
        source = cache(unit(38), unit(125), unit(420, blast_radius=.1), unit(529),
                       unit(1260, cost_entries=[[99, 1, 1]]), unit(280, projectiles=6),
                       unit(1234), structure(1665, min_range=1), unit(99999))
        result, audit = p.arena(source)
        self.assertEqual(list(result['types']), ['id38'])
        rows = list(p.catalog(source))
        self.assertEqual(rows[0]['name_zh'], '同名')
        self.assertEqual(len(audit['excluded']), len(rows) - 1)
        for item in rows[1:]:
            uid = item['id']
            self.assertEqual(item['excluded'], audit['excluded'][f'id{uid}'])
            self.assertRaises(ValueError, p.arena, source, [38, uid])
        for bad in [[], [38, 38], [123456]]:
            self.assertRaises(ValueError, p.arena, source, bad)

    def test_explicit_proxy_for_fire_and_cannon_ship(self):
        source = cache(unit(529, kind='ship', accuracy=0, projectile_id=9, projectile_speed=4),
                       unit(420, kind='ship', projectiles=0, blast_radius=.1,
                            projectile_id=10, projectile_speed=5),
                       unit(545, kind='ship', attacks={}, displayed_attack=0, garrison=7))
        result, audit = p.overlay(source, reference(fire_ship={}, cannon_galleon={}, transport={}))
        rules = Rules.from_dict(result)
        self.assertEqual(rules.types['fire_ship'].accuracy, 1)
        self.assertEqual(rules.types['cannon_galleon'].shots, 1)
        self.assertEqual((rules.types['transport'].transport, rules.types['transport'].medium),
                         (7, 'water'))
        self.assertIn('splash_omitted', audit['types']['cannon_galleon']['notes'])
        self.assertIn('fire_stream_as_one_aimed_projectile', audit['types']['fire_ship']['notes'])
        for overrides in [dict(accuracy=0), dict(projectile_id=99), dict(displayed_attack=1),
                          dict(base_armor=0), dict(cost_entries=[[6, 2, 1]])]:
            self.assertRaises(ValueError, p.overlay, cache(unit(38, **overrides)), reference(knight={}))

    def test_artifacts_have_stable_fingerprints_and_detect_tampering(self):
        source = cache(unit(38))
        result, audit = p.arena(source)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.rules.json'
            report = p.publish(source, result, audit, path)
            self.assertEqual(report['rules_sha256'], data.digest(path))
            self.assertEqual(report['fingerprint'], Rules.load(path).fingerprint)
            self.assertFalse(report['civilization_effects'] or report['calibrated'])
            verify = dict(check=True)
            self.assertEqual(p.publish(source, result, audit, path, **verify), report)
            for target in [path, path.with_suffix('.audit.json')]:
                old = target.read_bytes()
                target.write_bytes(b'{}')
                self.assertRaisesRegex(ValueError, 'differs', p.publish, source, result, audit,
                                       path, **verify)
                self.assertEqual(target.read_bytes(), b'{}')
                target.write_bytes(old)

    def test_paths_and_reference_coverage(self):
        ref = data.load(p.REFERENCE)
        self.assertEqual(set(p.ALIASES), set(ref['types']))
        self.assertEqual(set(p.TECHS), set(ref['techs']))
        self.assertEqual(len(p.GROUP), sum(len(ids) for ids in p.ARENA_GROUPS.values()))
        args = Namespace(mode='overlay', age=3, output=None, reference=p.REFERENCE, source=data.LOCAL_RULES)
        self.assertEqual(p.output_path(args), data.WORK / 'castle.rules.json')
        for path in (data.ROOT / 'export.rules.json', data.LOCAL_RULES, p.REFERENCE):
            args.output = path
            self.assertRaises(ValueError, p.output_path, args)
        args.source = args.output = data.WORK / 'sample.rules.json'
        self.assertRaisesRegex(ValueError, 'different files', p.output_path, args)


if __name__ == '__main__':
    unittest.main()
