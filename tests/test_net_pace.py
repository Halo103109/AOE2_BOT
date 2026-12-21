import unittest
from sim.match import Match, setup, openings
from sim.run import run
from tools.net_pace import _strategies, sample


class TempoSample(unittest.TestCase):
    def test_sampling_does_not_change_policy_turns(self):
        cfg = Match(teams=(7, 2, 2), strategies=('boom', 'balanced', 'rush'),
                    interval=3, hz=2, cap=200)
        book = openings()
        w, bots = setup(cfg, seed=45, book=book)
        report = run(w, bots, interval=cfg.interval, until=90)
        rows = sample(cfg, w.rules, book, [0, 1, 249, 500, 3200, 27022, 79567, 90000], seed=45)
        self.assertEqual([r['tick'] for r in rows], [0, 0, 0, 1, 6, 54, 159, 180])
        self.assertEqual(rows[0]['players'], rows[2]['players'])
        for r in rows[-1]['players']:
            p = report['players'][str(r['slot'])]
            self.assertEqual(p['age'] - 1, r['age'])
            self.assertEqual(p['pop'], r['civilian_population'] + r['military_population'])
            self.assertEqual(p['produced'].get('villager', 0) + 3, r['villagers_created'])
            self.assertEqual(p['totals']['delivered'][0], r['food_total'])
            self.assertNotIn('kills_vs_players', r)

    def test_controller_stays_with_slot(self):
        players = [{'slot': k} for k in (3, 1, 2)]
        self.assertEqual(_strategies(players, 1), ('boom', 'rush', 'rush'))
        self.assertEqual(_strategies(players, 2), ('rush', 'boom', 'rush'))
        for k in (0, 4, True, 2.0):
            with self.assertRaises(ValueError):
                _strategies(players, k)
        with self.assertRaises(ValueError):
            _strategies(players[:2], 1)

    def test_invalid_or_late_clocks(self):
        cfg = Match(limit_s=30)
        w, _ = setup(cfg)
        for bad in ([], [1, 1], [3, 2], [1.2], [True], [-1]):
            with self.assertRaises(ValueError):
                sample(cfg, w.rules, openings(), bad)
        self.assertEqual(len(sample(cfg, w.rules, openings(), [0, 1000, 32000])), 2)
