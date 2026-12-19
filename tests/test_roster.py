import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import replace

import numpy as np

from tools.generals import SALADIN
from tools.marshal import GUARD, MUSTER_END, MUSTER_FOE, NAME as MARSHAL, assemble as marshal_pack
from tools.package_roster import FOLDER, PACKING, SHELF, assemble, bundles
from tools.per_vm import Machine, Reader
from tools.relations import book
from tools.relay import render
from tools.roster import PACHACUTI, PLAY, RICHARD, SUN, SUNDIATA, route
from training.dossiers import EVENTS, observe, situations
from training.per_eval import setup
from training.roster_eval import fit, score
from training.roster_check import REPORT, ROOMS, room


def contact(t, *, visible=True, point=(80, 20), mid=(32, 20), enemy=5, army=12, count=6,
            guards=0, danger=False, ally=(), request=False, call=False):
    b = setup(1, 1, (enemy,), ally)
    b['game-time',] = t
    b['military-population',] = army
    b['unit-type-count', '38'] = min(army, count)
    b['home-xy',] = np.array([[20, 20]])
    b['worker-xy',] = np.full((1, 9, 2), -1)
    b['worker-xy',][0, enemy] = point
    b['worker-visible',] = np.zeros((1, 9), bool)
    b['worker-visible',][0, enemy] = visible
    b['town-under-attack',] = danger
    b['players-unit-type-count', '93'] = np.zeros((1, 9), int)
    b['players-unit-type-count', '93'][0, enemy] = guards
    if mid is not None:
        b['visible-xy',] = np.array([[mid]])
    for i in ally:
        b['taunt-detected', str(i), '231'] = request
        b['taunt-detected', str(i), '232'] = call
        if call:
            b['unit-type-count', '274'] = 1
            b['flare-xy',] = np.full((1, 9, 2), -1)
            b['flare-xy',][0, i] = (20, 80)
    return b


class SixCommanders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readers = {c: Reader(render(c)) for c in (*PLAY, GUARD)}

    def vm(self, c):
        return Machine(self.readers[c], 1)

    def test_richard_waits_then_marches_into_cover(self):
        vm = self.vm(RICHARD).scan(contact(900, army=9, guards=3))
        self.assertEqual(vm.orders['attack-now',][0], 0)
        self.assertEqual(vm.signals.troops[0], 0)
        vm.scan(contact(915, army=10, guards=3))
        self.assertEqual(vm.orders['attack-now',][0], 1)
        self.assertEqual(vm.signals.troops[0], 0)

    def test_guard_waits_at_most_45_seconds(self):
        for sight, escort in ((False, 0), (True, 3)):
            vm = self.vm(GUARD)
            for t in range(900, 946, 15):
                vm.scan(contact(t, visible=sight, army=9, guards=escort))
                self.assertEqual(vm.orders['attack-now',][0], int(t == 945 and not sight))
                self.assertEqual(vm.signals.troops[0], 6 if t == 945 and sight else 0)
                self.assertEqual(vm.goals[MUSTER_END][0], 945 if t < 945 else 0)

    def test_more_troops_or_an_ally_end_waiting(self):
        for kw in ({'army': 12}, {'army': 10, 'ally': (3,)},
                   {'army': 9, 'ally': (3,), 'request': True, 'call': True}):
            vm = self.vm(GUARD).scan(contact(900, army=10, guards=3))
            vm.scan(contact(915, guards=3, **kw))
            np.testing.assert_equal(vm.signals.point[0], [20, 80] if kw.get('call') else [80, 20])
            self.assertFalse(vm.goals[MUSTER_FOE][0])
        vm = self.vm(GUARD).scan(contact(900, army=10, visible=False))
        vm.scan(contact(915, army=10))
        self.assertEqual(vm.signals.troops[0], 6)

    def test_switch_alarm_and_missing_soldiers_do_not_rearm_for_same_foe(self):
        vm = self.vm(GUARD).scan(contact(900, enemy=5, army=9, guards=3))
        for t in (915, 930, 945, 960, 975):
            vm.scan(contact(t, enemy=6, army=10, guards=4, danger=t in (930, 945),
                            count=2 if t == 960 else 5))
            if t < 975:
                self.assertEqual(vm.goals[MUSTER_END][0], 960)
                self.assertEqual(vm.signals.troops[0], 0)
            else:
                self.assertEqual(vm.signals.troops[0], 5)
                self.assertEqual(vm.goals[MUSTER_END][0], 0)

    def test_sun_rechecks_after_cover_expires(self):
        vm = self.vm(SUN).scan(contact(900, guards=3))
        vm.scan(contact(960))
        self.assertEqual(vm.signals.troops[0], 0)
        self.assertEqual(vm.orders['attack-now',][0], 0)
        vm.scan(contact(975))
        np.testing.assert_equal(vm.signals.point[0], [80, 20])
        blind = self.vm(SUN).scan(contact(900, visible=False, army=17))
        self.assertEqual(blind.orders['attack-now',][0], 0)
        blind.scan(contact(915, visible=False, army=18))
        self.assertEqual(blind.orders['attack-now',][0], 1)

    def test_sundiata_rebuilds_but_still_helps(self):
        vm = self.vm(SUNDIATA).scan(contact(900, danger=True))
        for t in (915, 930, 945):
            vm.scan(contact(t))
            self.assertEqual(vm.signals.troops[0], 0)
            self.assertEqual(vm.orders['attack-now',][0], 0)
        vm.scan(contact(960))
        self.assertEqual(vm.signals.troops[0], 6)
        ally = self.vm(SUNDIATA).scan(contact(900, danger=True, ally=(7,), request=True))
        ally.scan(contact(904, ally=(7,), call=True))
        np.testing.assert_equal(ally.signals.point[0], [20, 80])
        self.assertEqual(ally.goals[book(7).honored][0], 1)

    def test_waypoint_requires_both_visibility_and_successful_dispatch(self):
        vm = self.vm(PACHACUTI)
        end, prev = route(5)
        vm.scan(contact(900, count=2))
        self.assertEqual(vm.goals[end][0], 0)
        self.assertFalse(vm.signals.troops[0])
        vm.scan(contact(915))
        np.testing.assert_equal(vm.signals.point[0], [32, 20])
        np.testing.assert_equal(vm.signals.point_at(prev)[0], [32, 20])
        self.assertEqual(vm.goals[end][0], 1095)
        vm.scan(contact(990))
        self.assertFalse(vm.signals.troops[0])
        vm.scan(contact(1005))
        np.testing.assert_equal(vm.signals.point[0], [80, 20])
        self.assertEqual(vm.goals[end][0], 0)
        hidden = self.vm(PACHACUTI).scan(contact(900, visible=False))
        self.assertFalse(hidden.signals.troops[0])
        direct = self.vm(PACHACUTI).scan(contact(900, mid=None))
        np.testing.assert_equal(direct.signals.point[0], [80, 20])
        self.assertEqual(direct.goals[end][0], 0)

    def test_expiry_turning_and_defeat_reset_approach(self):
        end, _ = route(5)
        for changes in ('timeout', 'exit', 'direction', 'other'):
            vm = self.vm(PACHACUTI).scan(contact(900))
            if changes == 'timeout':
                vm.scan(contact(1080))
            elif changes == 'direction':
                vm.scan(contact(990, point=(20, 77), mid=(20, 32)))
                np.testing.assert_equal(vm.signals.point[0], [20, 32])
                continue
            elif changes == 'other':
                vm.scan(contact(990, enemy=6))
                self.assertEqual(vm.goals[route(6)[0]][0], 1170)
                self.assertEqual(vm.goals[end][0], 0)
            else:
                vm.scan(contact(905, enemy=6))
                self.assertFalse(vm.goals[end][0])
                vm.scan(contact(990))
            np.testing.assert_equal(vm.signals.point[0], [32, 20])

    def test_named_and_renamed_actions_identical(self):
        w = situations(5, 707)
        for c in PLAY:
            anonymous = Reader(render(replace(c, name='AB-Anonymous')))
            np.testing.assert_equal(observe(anonymous, w), observe(self.readers[c], w))

    def test_repeated_copy_receives_own_call(self):
        first, second = self.vm(SALADIN), self.vm(SALADIN)
        first.scan(contact(900, ally=(3,), request=True, army=0))
        second.scan(contact(900, ally=(3,), army=0))
        for vm in (first, second):
            vm.scan(contact(904, ally=(3,), call=True))
        self.assertEqual(first.goals[book(3).honored][0], 1)
        self.assertFalse(second.goals[book(3).honored][0])
        self.assertFalse(second.signals.troops[0])

    def test_training_data_never_contains_logs_or_internal_fields(self):
        data = np.tile(np.arange(6)[None, :, None], (3, 1, 12))
        table = fit(data)
        self.assertEqual(table.shape, (6, 12, len(EVENTS)))
        np.testing.assert_allclose(table.sum(axis=2), 1)
        self.assertEqual(score(table, data, 811)['12']['accuracy'], 1.)
        with self.assertRaises(ValueError):
            fit(data+10)

    def test_waypoint_validator_rejects_unregistered_forms(self):
        for action in ('up-lerp-tiles 195 195 c: 12', 'up-lerp-tiles 195 166 g: 12',
                       'up-lerp-tiles 195 166 c: -7', 'up-bound-point 16000 195'):
            with self.assertRaises(ValueError):
                Reader('(defrule (true) => ('+action+'))')

    def test_team_and_ffa_send_separate_signals(self):
        readers = [self.readers[c] for c in PLAY]
        self.assertEqual(room(readers, ROOMS['seven_free'], 4, 798)['orders'], 0)
        teams = room(readers, ROOMS['eight_teams'], 4, 799)
        self.assertEqual(teams['alarms'], 16)
        self.assertEqual(teams['orders'], 16)

    def test_release_matches_tested_archives(self):
        with TemporaryDirectory() as tmp:
            packing = assemble(Path(tmp))
            self.assertEqual(json.loads(PACKING.read_text()), packing)
            for path, candidate in zip(bundles(tmp), bundles(SHELF)):
                self.assertEqual(path.read_bytes(), candidate.read_bytes())
        hashes = [sha256(p.read_bytes()).hexdigest() for p in bundles(SHELF)]
        self.assertEqual(hashes, json.loads(REPORT.read_text())['archives'])
        parser = json.loads((FOLDER/'parser-053.json').read_text())
        self.assertEqual(hashes, [v['sha256'] for v in parser])
        self.assertTrue(all(not a['suppressed'] and not a['totals']['finding_count'] for a in parser))
        for item in ('identification', 'sacrifice'):
            report = json.loads((FOLDER/(item+'.json')).read_text())
            self.assertEqual(hashes[0], report['archive_sha256'])
            if item == 'identification':
                self.assertTrue(report['passed'] and all(report['gate'].values()))

    def test_marshal_is_the_single_tested_change(self):
        with TemporaryDirectory() as tmp:
            built = marshal_pack(Path(tmp))
            hashes = [built[k]['archive_sha256'] for k in ('play', 'probes')]
            for path, candidate in zip(bundles(tmp, MARSHAL), bundles(SHELF, MARSHAL)):
                self.assertEqual(path.read_bytes(), candidate.read_bytes())
        result = json.loads((FOLDER/'verification-054.json').read_text())
        self.assertEqual(result['archives'], hashes)
        self.assertTrue(result['passed'] and all(result['gates'].values()))
        self.assertEqual(json.loads((FOLDER/'marshal.json').read_text())['archives'][1], hashes[0])
