import json
from pathlib import Path
import unittest
from sim.match import Match, openings, setup
from tools import net_colony as pilot, net_pace


class Budgets(unittest.TestCase):
    def test_early_sim_and_passive_observation(self):
        cfg = Match(teams=(1, 1, 2), strategies=('boom', 'balanced', 'rush'), interval=3, hz=2)
        w, _ = setup(cfg, seed=6)
        t = [1000, 60000, 91300]
        a = net_pace.sample(cfg, w.rules, openings(), t, seed=6)
        b = net_pace.sample(cfg, w.rules, openings(), t, seed=6, buildings=True,
                            adapter=lambda g: pilot.expanded(g, target=3, hands=4))
        for p in b:
            for row in p['players']:
                self.assertEqual(row.pop('buildings'), dict(town_center=1, finished=1))
        self.assertEqual(a, b)

    def test_invalid_production_options(self):
        for k, n in ((0, 2), (2, 0), (7, 1), (True, 3), (3, 9)):
            with self.assertRaises(ValueError):
                pilot.expanded(None, target=k, hands=n)

    def test_slot_and_time_matched_record(self):
        root = Path(__file__).resolve().parents[1]/'experiments/teachers'
        real = json.loads((root/'ab-net-069b-arabia-01.json').read_bytes())['checkpoints']
        refs = json.loads((root/'ab-net-069b-tempo.json').read_bytes())['arms']
        summary = pilot.result(real, 2, refs)
        self.assertEqual(summary['active_actual'][-1]['civilians'], 91)
        self.assertEqual(summary['limits'][-1]['players'][1]['required'], 3)
        self.assertEqual(summary['arms']['adjusted']['active'][-1]['civilians'], 44)
        refs['adjusted']['checkpoints'][-1]['world_ms'] += 1
        with self.assertRaises(ValueError):
            pilot.result(real, 2, refs)
