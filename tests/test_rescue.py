import unittest

import numpy as np

from tools.generals import CAPTAINS, render
from tools.per_vm import Reader
from training.rescue import Mission, T, dispatch, run, sample


class RescueTests(unittest.TestCase):
    def test_derived_from_text_and_same_after_slicing(self):
        world = sample(0, 20)
        rank = np.arange(0, 20, 2)
        for captain in CAPTAINS:
            leader = Reader(render(captain))
            mission = dispatch(leader, world, 0, True)
            observed = run(world, mission)
            alt = world.take(rank)
            reduced = run(alt, dispatch(leader, alt, 0, True))
            for k in observed:
                np.testing.assert_allclose(reduced[k], observed[k][rank], atol=1e-8)
            np.testing.assert_allclose(observed['personal']+observed['ally'], observed['team'], atol=1e-8)
            self.assertTrue((observed['caught'] <= observed['arrived']).all())
            self.assertTrue((observed['arrived'] <= observed['aid']).all())

    def test_opposite_corners_road_and_ended_fight(self):
        battle = sample(2, 3)
        battle.allied[:, 0] = [134, 110, 80]
        battle.delay[:, 0] = [18, 0, 0]
        battle.duration[:] = [72, 24, 72]
        battle.defence[:] = 0
        order = Mission(358, np.ones(3, bool), np.full(3, 3), battle.allied.copy(),
                        np.ones(3, bool), np.zeros(3, bool))
        events = []
        table = run(battle, order, events)
        self.assertEqual(len(events), T)
        self.assertEqual({e['location'] for e in events}, {'road'})
        np.testing.assert_array_equal(table['arrived'], [0, 1, 1])
        np.testing.assert_array_equal(table['caught'], [0, 0, 1])
        np.testing.assert_array_equal(table['wood_idle'], 0)
        np.testing.assert_array_equal(table['personal'][:2], 0)
        self.assertGreater(table['dealt'][2], 0)
        self.assertGreater(table['damage'][2], 0)

    def test_no_phantom_presence_or_negative_costs(self):
        world = sample(1, 4)
        world.guards[:] = 0
        mission = Mission(24, np.zeros(4, bool), np.full(4, 4), world.wood.copy(),
                          np.zeros(4, bool), np.zeros(4, bool))
        table = run(world, mission)
        self.assertTrue((table['wood_loss'] > 0).all())
        np.testing.assert_array_equal(table['wood_loss'], table['personal'])
        np.testing.assert_array_equal(table['damage'], 0)
        np.testing.assert_array_equal(table['caught'], 0)
        mission.destination = world.allied
        with self.assertRaises(AssertionError):
            run(world, mission)


if __name__ == '__main__':
    unittest.main()
