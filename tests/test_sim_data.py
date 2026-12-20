"""Synthetic records exercise the local extractor without a game install or wheel."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest

from tools import sim_data as s


def sample():
    source = dict(build=1, dat_version='demo', inventory={'tree_count': 1})
    unit = dict(id=9, name='Test', kind='unit', age=2, hp=50, time_s=15, speed=1.0,
                producer_id=9, train_locations=[[9, 15]], cost=dict(food=4, wood=0, gold=3, stone=7),
                cost_entries=[[0, 4, 1], [2, 7, 0], [3, 3, 1], [4, 1, 0]],
                collision=[.2, .2], clearance=[.2, .2], range=0., min_range=0., reload_s=2.,
                accuracy=100, garrison=0, los=5, population=1,
                attacks={'8': 10}, attack_entries=[[8, 10], [8, 0]],
                armors={'4': -3}, armor_entries=[[4, -3]])
    civ = dict(id=1, tree='DEMO', entries=[dict(id=9, kind='unit', age=2, building_id=9, trigger_tech_id=None)])
    rules = dict(schema=1, build=1, dat_version='demo', input_sha256=sha256(s.encode(source)).hexdigest(),
                 units={'9': unit}, techs={}, civs={'1': civ}, lines={}, effects={}, triggers={},
                 economy=dict(workers={}, nodes={}, drops={}))
    return rules, source


class SimDataTests(unittest.TestCase):
    def test_signed_cost_armor_and_negative_classes(self):
        costs = s.costs([Obj(type=3, amount=3, flag=1), Obj(type=4, amount=1, flag=0),
                         Obj(type=2, amount=7, flag=0)])
        self.assertEqual(costs, dict(food=0, wood=0, stone=7, gold=3))
        values = s.class_values([Obj(class_=8, amount=10), Obj(class_=8, amount=0), Obj(class_=4, amount=-3)])
        self.assertEqual(values, {'8': 10, '4': -3})
        rules, pin = sample()
        self.assertEqual(s.audit(rules, pin)['exceptions']['duplicate_attack_classes'], 1)
        rules['units']['9']['cost'].update(stone=3, gold=7)
        self.assertRaisesRegex(ValueError, 'cost mismatch', s.audit, rules, pin)

    def test_hidden_upgrade_is_not_a_direct_effect(self):
        civs = {'1': {'entries': [
            dict(kind='unit', id=50, trigger_tech_id=1, from_id=40),
            dict(kind='unit', id=46, trigger_tech_id=3),
            dict(kind='unit', id=47, trigger_tech_id=4)]}}
        effects = {'7': [[3, 40, 50, -1, 0]], '8': [[2, 46, 1, -1, 0]]}
        techs = {str(i): dict(id=i, required=[], effect_id=-1) for i in range(1, 5)}
        techs['2'].update(required=[1], required_count=1, producer_id=-1, effect_id=7)
        techs['3'].update(effect_id=8)
        links = s.trigger_links(civs, techs, effects)
        self.assertEqual(links['50']['via'], [1, 2])
        self.assertEqual(links['46']['relation'], 'enable')
        self.assertEqual(links['47']['relation'], 'unresolved')
        techs['2']['required'].append(3)
        self.assertEqual(s.trigger_links(civs, techs, effects)['50']['via'], [])

    def test_node_namespaces_duplicates_and_disabled_units(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'CivTechTrees').mkdir()
            metadata = dict(civilization_list=[dict(internal_name='Gaia'),
                            dict(tech_tree_name='ONE', internal_name='One', era='base')])
            (folder / 'civilizations.json').write_bytes(s.encode(metadata))
            item = {'Node ID': 1, 'Use Type': 'Unit', 'Age ID': 2, 'Building ID': 8,
                    'Node Status': 'ResearchRequired'}
            items = [item, {**item, 'Building ID': 9}, {**item, 'Use Type': 'Tech'},
                     {**item, 'Node ID': 2, 'Node Status': 'NotAvailable'}]
            tree = dict(civ_id='ONE', civ_techs_buildings=[], civ_techs_units=items)
            (folder / 'CivTechTrees/ONE.json').write_bytes(s.encode(tree))
            data = Obj(civs=[None, Obj(name='One', tech_tree_id=-1, team_bonus_id=-1)])
            civs, units, techs = s.civ_nodes(folder, data)
            self.assertEqual(len(civs['1']['entries']), 3)
            self.assertEqual([n['building_id'] for n in units[1]], [8, 9])
            self.assertEqual(list(techs), [1])
            self.assertNotIn(2, units)

    def test_change_detection_and_preserved_cache(self):
        rules, pin = sample()
        baseline = s.audit(rules, pin)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rules.json'
            s.publish(rules, path, pin, baseline)
            self.assertEqual(s.digest(path), baseline['rules_sha256'])
            rules['units']['9']['hp'] += 1
            self.assertRaisesRegex(ValueError, 'differs', s.publish, rules, path, pin, baseline)
            self.assertEqual(s.digest(path), baseline['rules_sha256'])
            self.assertRaises(ValueError, s.checked, s.load(path), dict(pin, build=2), baseline)
            self.assertRaisesRegex(ValueError, 'wheel', s.read_dat, path, path)
        self.assertRaises(ValueError, s.check_sources, {'steam_build': 2}, {'steam_build': 1})

    def test_invalid_ids_costs_timers_and_classes(self):
        for changed in [dict(id=10), dict(age=0), dict(reload_s=-1), dict(time_s=20),
                        dict(accuracy=102), dict(armors={'4': 0}), dict(attacks={'8': 0})]:
            with self.subTest(changed=changed):
                rules, source = sample()
                rules['units']['9'].update(changed)
                self.assertRaises(ValueError, s.audit, rules, source)

    def test_legacy_uses_ids_and_distinguishes_resource_order(self):
        unit = dict(name='Pikeman', producer_id=12, hp=55, cost=dict(food=35, wood=25, gold=0, stone=0),
                    time_s=22)
        rules = dict(build=1, units={'358': unit, '1787': dict(unit, producer_id=1665)},
                     techs={'197': dict(cost=dict(food=160, wood=0, gold=90, stone=0), time_s=35)},
                     triggers={'358': dict(trigger=197)})
        roster = {'patch': 1, 'roster': [dict(name='pikeman', hp=55, building=12, cost=[35, 25, 0],
                                             time=22, upgrade=[160, 0, 90], research=35)]}
        self.assertEqual(s.compare_roster(rules, roster), 1)
        self.assertRaises(ValueError, s.compare_roster, rules, dict(roster, patch=2))
        unit['time_s'] = 23
        self.assertRaises(ValueError, s.compare_roster, rules, roster)

    def test_published_inventory_and_audit_are_linked(self):
        source, report = s.load(s.PIN), s.load(s.BASELINE)
        self.assertEqual(source['parser'], dict(wheel=s.WHEEL, sha256=s.WHEEL_HASH))
        self.assertEqual(report['input_sha256'], sha256(s.encode(source)).hexdigest())
        self.assertEqual(report['build'], source['build'])
        self.assertEqual(source['inventory']['tree_count'], report['civs'])
        self.assertTrue((s.ROOT / source['build_source']).is_file())
        for h in [*source['inventory']['files'].values(), s.WHEEL_HASH, report['rules_sha256']]:
            self.assertRegex(h, r'^[a-f0-9]{64}$')
