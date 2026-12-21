import unittest
from tools.net_arena import paired, exchange


class ArenaScore(unittest.TestCase):
    def test_unit_prices_and_damage(self):
        stats = {'1': {'hp_value': 30, 'lost': {}},
                 '2': {'hp_value': 50, 'lost': {'villager': 1}}}
        result = dict(players=stats, status='limit', winners=[], time=40)
        prices = {'skirmisher': {'cost': [19, 26, 0, 0]}, 'villager': {'cost': [50, 0, 0, 0]}}
        row = exchange(result, prices, {'skirmisher': 1}, {'villager': 2})
        self.assertEqual((row['margin'], row['received'], row['dealt']), (35, 15, 50))
        self.assertEqual((row['kills'], row['losses']), (1, 0))
        stats['2']['hp_value'] = 110
        with self.assertRaises(ValueError):
            exchange(result, prices, {'skirmisher': 1}, {'villager': 2})

    def test_direction_pairs(self):
        arm = lambda a, b: [{'margin': a}, {'margin': b}]
        self.assertEqual(paired({'4': arm(77, 30), '7': arm(1, 6)}), -50)
        self.assertEqual(paired({'4': arm(1, 6), '7': arm(77, 30)}), 50)
        with self.assertRaises(ValueError):
            paired({'4': [], '7': arm(77, 30)})
