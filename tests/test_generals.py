import hashlib
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

from tools.export_per import AI
from tools.generals import CAPTAINS, CONTROL, KHAN, LOG, PROBES, SALADIN, render
from tools.per_vm import Machine, Reader
from tools.read_probe import read_records
from tools.relations import book
from training.general_check import check, random_fixture
from training.per_eval import setup


def board(owner=4, enemy=(2,), allies=(7,), unit=38):
    values = setup(1, np.array([owner]), enemy, allies)
    values.update({('game-time',): 600, ('unit-type-count', str(unit)): 6, ('military-population',): 9,
                   ('worker-xy',): np.full((1, 9, 2), 60), ('worker-visible',): np.ones((1, 9), bool),
                   ('home-xy',): np.array([[30, 30]]), ('flare-xy',): np.full((1, 9, 2), -1),
                   ('unit-type-count', '274'): 0})
    return values


def signal(x, slot=7, code=232, point=(75, 30)):
    if code:
        x['taunt-detected', str(slot), str(code)] = True
    if point:
        x['flare-xy',][0, slot] = point
        x['unit-type-count', '274'] = 1


def data(vm):
    return {k: int(vm.goals[g][0]) for k, g in LOG}


class GeneralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scripts = {c: Reader(render(c)) for c in CAPTAINS}

    def agent(self, kind=SALADIN):
        return Machine(self.scripts[kind], 1)

    def test_candidate_archives_match_source_and_checked_report(self):
        root = Path(__file__).resolve().parents[1]
        summary = json.loads((root/'experiments/commanders-v1/validation.json').read_text())
        for category, suffix, items in (('play', '', CAPTAINS), ('probes', '-Probe', PROBES)):
            archive = root/f'candidates/AOE2_BOT-Commanders{suffix}.zip'
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), summary[category]['archive_sha256'])
            with ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(len(z.namelist()), len(items)*2)
                for item in items:
                    self.assertEqual(z.read((AI/(item.name+'.ai')).as_posix()), b'')
                    expected = render(item).replace('\n', '\r\n').encode('ascii')
                    body = z.read((AI/(item.name+'.per')).as_posix())
                    self.assertEqual(body, expected)
                    self.assertNotIn(b'(load ', body)
                    self.assertNotIn(b'(set-stance ', body)
                    self.assertEqual(b'(up-log-data ' in body, item.probe)

    def test_comparison_on_real_text(self):
        fixture = random_fixture(137, 9010)
        for kind in CAPTAINS:
            check(kind, self.scripts[kind], *fixture)

    def test_pledged_sacrifice_cross_civ_and_private_memory(self):
        for unit in (38, 24, 358, 4, 7, 6, 93):
            first, other, rival = self.agent(), self.agent(), self.agent(KHAN)
            invitation = board(unit=unit)
            invitation['current-age',] = 1
            signal(invitation, code=231, point=None)
            for invited in (first, rival):
                invited.scan(invitation)
            now = board(unit=unit)
            now['game-time',] = 615
            signal(now)
            for vm, order, point in ((first, 2, [75, 30]), (other, 1, [60, 60]), (rival, 1, [60, 60])):
                vm.scan(now)
                self.assertEqual(data(vm)['mission'], order)
                np.testing.assert_array_equal(vm.signals.point[0], point)
                self.assertEqual(vm.signals.sent[0], unit)
            self.assertEqual(first.goals[book(7).honored][0], 1)
            self.assertEqual(rival.goals[book(7).broken][0], 1)
            self.assertEqual(other.goals[book(7).broken][0], 0)

    def test_both_orders_of_request_and_flare(self):
        for point_first in (False, True):
            x = board()
            x['current-age',] = 1
            signal(x, code=231, point=None)
            if point_first:
                signal(x, code=None)
            else:
                signal(x, point=None)
            agent = self.agent().scan(x)
            y = board()
            y['game-time',] = 607
            if point_first:
                signal(y, point=None)
            else:
                signal(y, code=None)
            agent.scan(y)
            self.assertEqual(data(agent)['mission'], 0)
            y = board()
            y['game-time',] = 615
            agent.scan(y)
            self.assertEqual(data(agent)['mission'], 2)
            y['game-time',] = 630
            agent.scan(y)
            self.assertEqual(data(agent)['mission'], 0)
            self.assertEqual(agent.goals[book(7).honored][0], 1)

    def test_only_recent_point_from_its_sender(self):
        x = board(allies=(1, 7))
        signal(x, 7, code=231, point=None)
        signal(x, 7, point=None)
        signal(x, 1, code=None)
        vm = self.agent().scan(x)
        self.assertEqual(data(vm)['mission'], 0)
        x = board(allies=(1, 7))
        x['game-time',] = 645
        signal(x, 7, code=None)
        vm.scan(x)
        self.assertEqual(data(vm)['expired'], 7)
        self.assertEqual(vm.goals[book(7).expired][0], 1)
        self.assertNotEqual(data(vm)['mission'], 2)

    def test_alliance_loss_no_chasing_old_orders(self):
        for leave in ('inactive', 'hostile', 'neutral'):
            x = board()
            x['current-age',] = 1
            signal(x, code=231)
            signal(x)
            vm = self.agent().scan(x)
            y = board()
            y['game-time',] = 615
            if leave == 'inactive':
                y['player-in-game',][0, 7] = False
            else:
                y['players-stance',][0, 7] = 1 if leave == 'hostile' else 3
            vm.scan(y)
            for field in ('oath', 'heard', 'point_end', 'ally'):
                self.assertEqual(vm.goals[getattr(book(7), field)][0], 0)
            self.assertEqual(vm.goals[book(7).feud][0] > 615, leave == 'hostile')
            self.assertNotEqual(data(vm)['to'], 7)
            if leave == 'hostile':
                y['stance-toward',][0, 7] = 1
                y['game-time',] = 630
                vm.scan(y)
                self.assertEqual(data(vm)['target'], 7)

    def test_gifts_break_a_tie_and_clear(self):
        x = board(allies=(1, 7))
        signal(x, 1, point=(98, 33))
        signal(x, 7, point=(74, 39))
        x['worker-visible',][:] = False
        self.assertEqual(data(self.agent().scan(x))['ally'], 7)
        x['food-given',] = np.zeros((1, 9), dtype=int)
        x['food-given',][0, 1] = 100
        vm = self.agent().scan(x)
        self.assertEqual(data(vm)['ally'], 1)
        np.testing.assert_array_equal(vm.signals.point[0], [98, 33])
        self.assertEqual(vm.signals.food[0, 1], 0)
        z = board(allies=(1, 7))
        for t, trust in ((615, 1), (960, 0)):
            z['game-time',] = t
            vm.scan(z)
            self.assertEqual(vm.goals[book(1).trust][0], trust)

    def test_invalid_cases_never_send_the_promised_guard(self):
        for case in ('sparse', 'far', 'attacked', 'cancel', 'ineligible', 'unknown', 'foe'):
            x = board()
            source = 2 if case == 'foe' else 7
            signal(x, source, code=231, point=None)
            signal(x, source, point=(125, 120) if case == 'far' else (70, 80))
            if case == 'sparse':
                x['military-population',] = 5
            elif case == 'attacked':
                x['town-under-attack',] = True
            elif case == 'cancel':
                signal(x, code=233, point=None)
            elif case == 'ineligible':
                x['eligible', '38'] = 2
            elif case == 'unknown':
                x['home-xy',][:] = -1
            vm = self.agent().scan(x)
            self.assertNotEqual(data(vm)['mission'], 2)
            self.assertEqual(vm.goals[book(7).honored][0], 0)
            if case == 'attacked':
                self.assertEqual(vm.orders['taunt', '232'][0], 1)
                self.assertEqual(vm.orders['up-send-flare', '162'][0], 1)

    def test_two_humans_threats_and_recent_intel(self):
        x = board(enemy=(3, 6), allies=())
        x['players-unit-type-count', '358'] = np.zeros((1, 9), int)
        x['players-unit-type-count', '358'][0, 6] = 3
        x['threat',] = np.array([[8000, 6, 900, 904]])
        k = self.agent(KHAN).scan(x)
        s = self.agent().scan(x)
        self.assertEqual(data(k)['target'], 3)
        self.assertEqual(data(s)['target'], 6)
        self.assertEqual(k.goals[book(6).danger][0], 690)
        self.assertEqual(k.goals[book(6).guards][0], 675)
        self.assertEqual(k.goals[book(3).danger][0], 0)
        x['worker-visible',][:] = False
        x['game-time',] = 705
        x['players-unit-type-count', '358'][:] = 0
        x['threat',][0, 0] = 15001
        k.scan(x)
        self.assertEqual(data(k)['mission'], 3)
        self.assertEqual(data(k)['covered'], 0)
        self.assertEqual(data(k)['target'], 6)

    def test_probe_inconsistencies_and_dangerous_syntax_rejected(self):
        item = data(self.agent(CONTROL).scan(board()))
        for key, bad in (('x', -1), ('to', 0), ('size', 10), ('declined', 7), ('prefer', 2)):
            row = {**item, key: bad}
            with self.assertRaises(ValueError):
                list(read_records(f'ABP5 {k}={v}' for k, v in row.items()))
        for action in ('(up-target-point 170 8 -1 0)', '(up-get-search-state 15999)',
                       '(up-find-local c: 38 c: 9)', '(up-find-player-flare 9 180)'):
            with self.assertRaises(ValueError):
                Reader(f'(defrule (true) => {action})')


if __name__ == '__main__':
    unittest.main()
