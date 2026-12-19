import json
import unittest

import numpy as np

from training.field_economy import Depot, Gathering
from training.lines import HP
from training.raid_pack import read
from training.raid_eval import predict
from training.raid_world import World, draw
from training.raid_trials import CELLS, FOLDER, TRIALS, counterfactuals, trace


class EconomyTests(unittest.TestCase):
    def test_in_transit_food_cannot_be_spent(self):
        g = Gathering(np.array([[10, 0, 0]]), np.array([10]), np.array([0]))
        d = Depot(np.array([[30, 0, 100]]), np.array([8]))
        for t in range(10):
            g.work(t, np.array([False]))
            self.assertFalse(d.legal()[0, 0])
        self.assertEqual(g.haul[0, 0], 3200)
        g.deliver(10, d.stock)
        self.assertTrue(d.legal()[0, 0])
        d.produce(np.array([0]))
        self.assertEqual(d.stock[0, 0], 2)
        for t in range(11, 41):
            d.tick()
            d.arrive(t)
        self.assertEqual(d.trained[0, 0], 1)
        self.assertEqual(d.hp.sum(), 0)
        self.assertEqual(d.enroute[0, 0], 48)
        d.arrive(48)
        self.assertEqual(d.hp[0, 0], HP[0])
        d.audit(g)
        g.audit()

    def test_worker_walk_and_town_queue(self):
        g = Gathering(np.array([[13, 9, 7]]), np.array([9]), np.array([2]))
        stock = np.array([[200, 200, 1]])
        g.allocate(0, stock)
        self.assertEqual(stock[0, 0], 150)
        self.assertEqual(g.active.sum(), 27)
        g.allocate(1, stock)
        self.assertEqual(stock[0, 0], 150)
        self.assertEqual(g.active.sum(), 27)
        g.arrive(4)
        self.assertEqual(g.active[0, 2], 9)
        g.arrive(25)
        self.assertEqual(g.active.sum(), 30)
        g.audit()

    def test_multiple_wounded_groups_are_not_fused(self):
        game = World(draw(1, 92), 2)
        game.knights[1] = 35
        game.depot.hp[0, 0] = 49
        game.movement(int(game.reach[0]))
        self.assertEqual((game.returned[0], game.depot.hp[0, 0]), (35, 49))
        self.assertEqual(game.knights[1], 0)

    def test_per_second_upgrade_with_wounds(self):
        d = Depot(np.array([[300, 400, 190]]), np.array([6]))
        d.hp[0, 4] = 80
        d.produce(np.array([1]))
        for t in range(1, 36):
            self.assertFalse(d.legal()[0, 4])
            d.tick()
            d.arrive(t)
        self.assertEqual(d.hp[0, 1], 100)
        self.assertEqual(d.hp[0, 4], 0)
        self.assertTrue(d.tech[0, 1])


class MarchTests(unittest.TestCase):
    def test_frozen_failure_and_replay(self):
        report = json.loads((FOLDER/'report.json').read_text())
        self.assertEqual(report['total_pairs'], len(CELLS)*TRIALS)
        self.assertFalse(report['passed'])
        self.assertLess(report['primary']['contrasts']['rule']['ci95'][1], 0)
        worst = report['cells'][3]['worst']
        for key in ('rule', 'average'):
            wait = worst['choices'][key]
            row = trace(3, worst['index'], wait)
            self.assertAlmostEqual(worst['payoffs'][wait//2], row['result']['utility'], places=3)

    def test_counterfactual_has_common_prefix(self):
        scene = draw(3, 3641, 'choke', True)
        table, states = counterfactuals(scene, observe=True)
        self.assertEqual(states.shape, (3, 10, 19))
        for k in (0, 3, 7, 9):
            game = World(scene, 2*k)
            result = game.simulate(record=True)
            np.testing.assert_array_equal(result['utility'], table['utility'][:, k])
            np.testing.assert_array_equal(np.stack(game.records, axis=1)[:, :k+1], states[:, :k+1])

    def test_road_and_jam(self):
        s = draw(1, 9512)
        s.forces[0, 0] = 3
        s.guards[:] = 0
        s.observed[0, 1] = 22
        s.invasion[:] = 35
        s.feint[:] = False
        s.release[:] = 4
        s.blocked[:] = 2
        traces = []
        for wait in (0, 10):
            trace = []
            w = World(s, wait, train=False)
            result = w.simulate(45, verify=True, trace=trace)
            self.assertEqual(result['arrived'][0], 28+wait)
            self.assertEqual(sum(x['phase'] == 'junction' for x in trace), 2)
            self.assertTrue(all(not x['relief_hp'] or x['hp'] == 0 for x in trace))
            traces.append(trace)
        self.assertEqual(traces[0][28]['phase'], 'mine')
        self.assertEqual(traces[1][35]['phase'], 'return')

    def test_no_reinforcement_after_wipe(self):
        s = draw(2, 42)
        s.forces[:, 0] = 1
        s.guards[:, 1] = 6
        s.guard_eta[:, 1] = 0
        s.feint[:] = True
        w = World(s, 18, train=False, invest=False, shift=False)
        outcome = w.simulate(verify=True)
        self.assertTrue(outcome['lost_enroute'].all())
        self.assertTrue((outcome['arrived'] == -1).all())
        self.assertFalse(w.returned.any())
        self.assertFalse(w.depot.hp[:2].any())
        self.assertFalse(outcome['mine_idle'].any())

    def test_no_future_route_or_private_state_in_inputs(self):
        scene = draw(12, 114, 'poor')
        other = scene.take(np.arange(12))
        other.invasion += 10
        other.blocked += 5
        other.feint = ~scene.feint
        other.stock[:, 1] = 1000
        a, b = World(scene, 18), World(other, 18)
        a.simulate(18, record=True)
        b.simulate(18, record=True)
        np.testing.assert_array_equal(a.records[0], b.records[0])
        np.testing.assert_array_equal(a.records[:7], b.records[:7])
        for w in read():
            np.testing.assert_array_equal(predict(w, scene.observed), predict(w, other.observed))

    def test_stopping_prefix_and_ledger(self):
        scene = draw(48, 1231, 'choke', True, 'far')
        left = World(scene, 8)
        right = World(scene, 18)
        left.simulate(verify=True, record=True)
        right.simulate(verify=True, record=True)
        np.testing.assert_array_equal(left.records[:5], right.records[:5])
        self.assertTrue(left.checked and right.checked)
        self.assertTrue((left.dead >= 0).all())
        self.assertTrue((left.depot.trained.sum(axis=1) > 0).any())
        self.assertTrue((left.gather.idle > 0).any())

    def test_paired_arms_in_batch_are_independent(self):
        s = draw(4, 88, 'choke', False, 'far')
        waits = np.array([0, 2, 6, 8])
        a = World(s, waits).simulate()
        group = np.array([1, 3, 0, 2, 0, 3])
        b = World(s.take(group), waits[group]).simulate(verify=True)
        for key in a:
            np.testing.assert_array_equal(b[key], a[key][group])
        with self.assertRaises(ValueError):
            World(s, 19)
