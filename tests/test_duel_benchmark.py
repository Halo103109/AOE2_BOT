from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.duel_benchmark import CAP, ENTER, analyse, check_package, create, plan, read
from tools.package_roster import SHELF, bundles
from tools.package_sentry import NAME


def synthetic(planned, outcome='win'):
    return [dict(row, game_build='1', map_seed=row['pair'], result=outcome,
                 elapsed_s=str(CAP if outcome == 'timeout' else 1300)) for row in planned]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.digest = '1'*64
        self.pilot = plan(self.digest)
        self.formal = plan(self.digest, stage='confirm')

    def test_unplayed_pilot_has_no_score_and_no_overwrite(self):
        files = bundles(SHELF, NAME)
        self.assertEqual(len(check_package(files[0], 'AB-Control')), 64)
        with self.assertRaises((KeyError, ValueError)):
            check_package(files[1], 'AB-Control')
        with TemporaryDirectory() as name:
            out = Path(name)/'pilot.csv'
            create(out, self.pilot)
            self.assertRaises(FileExistsError, create, out, self.pilot)
            empty = read(out)
            self.assertEqual(analyse(empty, self.pilot)['complete_games'], 0)
            self.assertNotIn('score', analyse(empty, self.pilot))
        filled = synthetic(self.pilot)
        self.assertEqual(analyse(filled, self.pilot)['verdict'], 'pilot_only')
        for f in ENTER:
            filled[0][f] = ''
        self.assertEqual(analyse(filled, self.pilot)['complete_pairs'], 7)
        self.assertNotIn('score', analyse(filled, self.pilot))

    def test_balanced_mirrored_design(self):
        self.assertEqual(len(self.pilot), 16)
        self.assertEqual(len(self.formal), 128)
        for n in range(0, len(self.formal), 2):
            first, last = self.formal[n:n+2]
            for k in ('pair', 'map', 'same_civ'):
                self.assertEqual(first[k], last[k])
            self.assertEqual(first['actor_slot'], last['opponent_slot'])
            self.assertEqual(first['opponent_slot'], last['actor_slot'])
            self.assertEqual(first['difficulty'], 'Extreme')
        old = plan(self.digest, difficulty='Hardest')
        self.assertEqual(analyse(synthetic(old), old)['difficulty'], 'Hardest')
        self.assertRaises(ValueError, analyse, synthetic(old), self.pilot)
        self.assertRaises(ValueError, analyse, synthetic(plan('0'*64)), self.pilot)
        self.assertRaises(ValueError, analyse, synthetic(plan(self.digest, actor='AB-Khan')), self.pilot)

    def test_paired_bounds_and_timeout_sensitivity(self):
        sweep = analyse(synthetic(self.formal), self.formal)
        self.assertEqual(sweep['score'], 1)
        self.assertLess(sweep['worst_lower95'], .84)
        self.assertGreater(sweep['worst_lower95'], .82)
        self.assertEqual(sweep['verdict'], 'above')
        self.assertEqual({row['pairs'] for row in sweep['groups'].values()}, {16})
        timed = analyse(synthetic(self.formal, 'timeout'), self.formal)
        self.assertEqual(timed['score'], .5)
        self.assertEqual(timed['timeout_as_loss'], 0)
        self.assertEqual(timed['verdict'], 'insufficient_evidence')
        rows = synthetic(self.formal)
        rows[0].update(result='script_error', elapsed_s='0')
        self.assertEqual(analyse(rows, self.formal)['verdict'], 'implementation_error')

    def test_reject_mixed_or_changed_runs(self):
        for change in (dict(game_build='12'), dict(map_seed='2'), dict(actor_slot='7'),
                       dict(result='timeout'), dict(elapsed_s='3700'), dict(elapsed_s=''),
                       dict(difficulty='Hardest'), dict(map='Ocean')):
            rows = synthetic(self.pilot)
            rows[0].update(change)
            self.assertRaises(ValueError, analyse, rows, self.pilot)
        rows = synthetic(self.pilot)
        rows[0]['map_seed'] = rows[1]['map_seed'] = '02'
        self.assertRaises(ValueError, analyse, rows, self.pilot)
        self.assertRaises(ValueError, analyse, rows[:-1], self.pilot)
