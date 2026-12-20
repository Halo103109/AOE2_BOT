"""Offline: no game, network or installed AI. Filled values below are synthetic test inputs."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import teacher_trials as tt

BUILD, TREE, BLOBS = tt.manifest()


def fake(text):
    return sha256(('synthetic-test-'+text).encode()).hexdigest()


def fill(rows, pair_prefix, seed, **over):
    """Fill every run of one pair with plausible synthetic values; over[key] patches all its seats."""
    for r in rows:
        if not r['run_id'].startswith(pair_prefix+'/'):
            continue
        official = r['controller'] == tt.REFERENCE
        r.update(source='real', game_build=str(BUILD), map_seed=str(seed), record_sha256=fake(r['run_id']),
                 elapsed_s=str(1700+int(r['run'])), timebase='game_s', outcome='finished',
                 package_version='Build 188329' if official else 'operator-entered',
                 package_sha256=TREE if official else fake(r['controller']),
                 package_source='game install' if official else 'operator archive',
                 map_supported='yes', civ_supported='yes', difficulty_observed='Extreme',
                 loaded='yes', gathered='yes', trained='yes', engaged='unknown',
                 orders_observed='12', orders_succeeded='9', observed_window_s='600',
                 use='opponent', demo_permission='unknown')
        r.update(over)
    return rows


def codes(report):
    return {e['code'] for e in report['errors']}


class PlanTests(unittest.TestCase):
    def test_full_plan_counts_and_classes(self):
        rows = tt.plan()
        runs = {r['run_id'] for r in rows}
        # 9 candidate/environment cells x (1v1 2 runs + 2v1 2 runs + ffa4 4 runs)
        self.assertEqual((len(rows), len(runs)), (9*(4+6+16), 9*8))
        self.assertEqual(rows, tt.plan())
        self.assertEqual({r['difficulty'] for r in rows}, {'Extreme'})
        ref = {r['class'] for r in rows if r['controller'] == tt.REFERENCE}
        self.assertEqual(ref, {'verifiable_opponent'})
        lead = {r['class'] for r in rows if r['controller'] in ('immortal', 'jester', 'builder-generated')}
        self.assertEqual(lead, {'static_lead'})
        self.assertNotIn('demonstration', {r['class'] for r in rows})
        envs = {(r['candidate'], r['env']) for r in rows}
        self.assertIn(('barbarian', 'naval'), envs)
        self.assertNotIn(('barbarian', 'land'), envs)
        self.assertTrue(all(not r[k] for r in rows for k in tt.GAME+tt.SEAT))

    def test_side_swap_2v1_and_ffa_rotation(self):
        rows = tt.plan('candidates=immortal;envs=land')
        by = {}
        for r in rows:
            by.setdefault(r['run_id'], []).append((int(r['slot']), int(r['team']), r['controller']))
        self.assertEqual(by['immortal/land/1v1/p1/r1'], [(1, 1, 'immortal'), (2, 2, tt.REFERENCE)])
        self.assertEqual(by['immortal/land/1v1/p1/r2'], [(1, 1, tt.REFERENCE), (2, 2, 'immortal')])
        self.assertEqual(by['immortal/land/2v1/p1/r1'][2], (3, 2, 'immortal'))
        self.assertEqual([c for *_, c in by['immortal/land/2v1/p1/r2']][:2], ['immortal']*2)
        slots = [next(s for s, _, c in by[f'immortal/land/ffa4/p1/r{k}'] if c == 'immortal') for k in range(1, 5)]
        self.assertEqual(slots, [1, 2, 3, 4])
        self.assertEqual(len({t for s, t, c in by['immortal/land/ffa4/p1/r1']}), 4)

    def test_scope_rejects_unknown_names(self):
        for bad in ('candidates=Immortal', 'envs=air', 'pairs=0', 'pairs=5', 'nope=1', 'formats=1v1,1v1',
                    'candidates=rehoboam;envs=naval'):
            self.assertRaises(ValueError, tt.plan, bad)
        self.assertEqual(len(tt.plan('candidates=rehoboam;formats=1v1;pairs=3')), 12)


class CheckTests(unittest.TestCase):
    scope = 'candidates=immortal,official-extreme;envs=land;formats=1v1,2v1'

    def rows(self):
        return tt.plan(self.scope)

    def test_blank_and_valid_fill(self):
        rows = self.rows()
        blank = tt.check(rows)
        self.assertEqual((blank['errors'], blank['filled_runs']), ([], 0))
        fill(rows, 'immortal/land/1v1/p1', 7001)
        report = tt.check(rows)
        self.assertEqual(report['errors'], [])
        self.assertEqual(report['filled_runs'], 2)
        self.assertEqual(report['groups']['immortal/land/1v1']['loaded:yes'], 2)
        self.assertEqual([r['observed_orders_per_game_min'] for r in report['observed_rates']], [1.2, 1.2])
        keys = json.dumps({k: sorted(v) for k, v in report['groups'].items()} | dict(top=sorted(report)))
        for word in ('rank', 'win', 'score', 'pass', 'strength'):
            self.assertNotIn(word, keys)

    def test_half_pair_is_progress_not_error(self):
        rows = fill(self.rows(), 'immortal/land/1v1/p1', 7001)
        for r in rows:
            if r['run_id'].endswith('/r2'):
                r.update(dict.fromkeys(tt.GAME+tt.SEAT, ''))
        report = tt.check(rows)
        self.assertEqual(report['errors'], [])
        self.assertTrue(any('side swap incomplete' in w for w in report['warnings']))

    def test_rate_unknown_without_game_timebase(self):
        rows = fill(self.rows(), 'immortal/land/1v1/p1', 7001, timebase='unknown')
        report = tt.check(rows)
        self.assertEqual((report['errors'], report['observed_rates']), ([], []))
        self.assertEqual(report['groups']['immortal/land/1v1']['rate:unknown'], 2)
        rows = fill(self.rows(), 'immortal/land/1v1/p1', 7001, observed_window_s='unknown')
        self.assertEqual(tt.check(rows)['observed_rates'], [])

    def test_counterexamples(self):
        p, q = 'immortal/land/1v1/p1', 'official-extreme/land/1v1/p1'
        cases = {
            'hardest': dict(difficulty_observed='Hardest'),
            'difficulty': dict(difficulty_observed='Hard'),
            'offline-as-live': dict(source='simulator'),
            'choice': dict(loaded='maybe'),
            'vague': dict(engaged='n/a'),
            'timebase': dict(timebase='wall_s'),
            'zero-or-unknown': dict(game_build='0'),
            'limit': dict(elapsed_s='3700'),
            'mirror-as-package': dict(package_sha256=sorted(BLOBS)[0]),
            'fingerprint': dict(package_sha256='abc'),
            'contradiction': dict(loaded='no', orders_observed='unknown', orders_succeeded='unknown'),
            'count': dict(orders_succeeded='13'),
            'demonstration': dict(use='demonstration'),
        }
        for code, over in cases.items():
            with self.subTest(code):
                self.assertIn(code, codes(tt.check(fill(self.rows(), p, 7001, **over))))
        more = [
            ('zero-or-unknown', fill(self.rows(), p, 7001, loaded='unknown', gathered='unknown',
                                     trained='unknown', orders_observed='0', orders_succeeded='0')),
            ('zero-or-unknown', fill(self.rows(), p, 7001, elapsed_s='0')),
            ('zero-or-unknown', fill(self.rows(), p, 7001, map_seed='unknown')),
            ('limit', fill(self.rows(), p, 7001, outcome='timeout')),
            ('mirror-as-package', fill(self.rows(), p, 7001, package_source='third-party mirror')),
            ('official-drift', fill(self.rows(), q, 7002, package_sha256=fake('patched'))),
            ('static-as-live', fill(self.rows(), p, 7001, package_sha256='unknown')),
            ('reused-game', fill(fill(self.rows(), p, 7001), q, 7001)),
            ('reused-game', fill(fill(self.rows(), p, 7001), q, 7002, record_sha256=fake(p+'/r1'))),
        ]
        for code, rows in more:
            with self.subTest(code):
                self.assertIn(code, codes(tt.check(rows)))

    def test_hardest_ids_and_demonstration_with_permission(self):
        p = 'immortal/land/1v1/p1'
        self.assertIn('hardest', codes(tt.check(fill(self.rows(), p, 7001, difficulty_observed='10786'))))
        self.assertEqual(tt.check(fill(self.rows(), p, 7001, difficulty_observed='11365'))['errors'], [])
        ok = fill(self.rows(), p, 7001, use='demonstration', demo_permission='yes')
        self.assertEqual(tt.check(ok)['errors'], [])
        same = fill(self.rows(), p, 7001, elapsed_s='1800')
        report = tt.check(same)
        self.assertEqual(report['errors'], [])
        self.assertTrue(any('same game?' in w for w in report['warnings']))

    def test_pair_and_partial_and_seat_mismatch(self):
        rows = fill(self.rows(), 'immortal/land/2v1/p1', 7003)
        next(r for r in rows if r['run_id'].endswith('2v1/p1/r2'))['map_seed'] = '7004'
        self.assertTrue({'pair', 'game-mismatch'} <= codes(tt.check(rows)))
        rows = fill(self.rows(), 'immortal/land/2v1/p1', 7003)
        next(r for r in rows if r['run_id'].endswith('2v1/p1/r1'))['orders_succeeded'] = ''
        self.assertIn('omission', codes(tt.check(rows)))

    def test_structure_omission_and_edits(self):
        rows = fill(self.rows(), 'immortal/land/1v1/p1', 7001)
        self.assertTrue({'omission', 'structure'} & codes(tt.check(rows[:1]+rows[2:])))
        edited = self.rows()
        edited[0]['difficulty'] = 'Hardest'
        self.assertIn('structure', codes(tt.check(edited)))
        swapped = self.rows()
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertIn('structure', codes(tt.check(swapped)))
        relabeled = self.rows()
        for r in relabeled:
            r['class'] = 'verifiable_opponent'
        self.assertIn('structure', codes(tt.check(relabeled)))
        mixed = self.rows()
        mixed[0]['scope'] = 'all'
        self.assertIn('structure', codes(tt.check(mixed)))


class CliTests(unittest.TestCase):
    def run_cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = tt.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_plan_check_roundtrip_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            sheet = Path(tmp, 'trials.csv')
            code, out, _ = self.run_cli('plan', str(sheet), '--scope', 'candidates=jester')
            self.assertEqual((code, json.loads(out)['runs']), (0, 8))
            before = sheet.read_bytes()
            self.assertEqual(self.run_cli('plan', str(sheet))[0], 2)
            self.assertEqual(sheet.read_bytes(), before)
            code, out, _ = self.run_cli('check', str(sheet))
            self.assertEqual((code, json.loads(out)['filled_runs']), (0, 0))
            with sheet.open(newline='', encoding='utf8') as f:
                rows = list(csv.DictReader(f))
            fill(rows, 'jester/naval/1v1/p1', 9001, source='offline-sim')
            bad = Path(tmp, 'bad.csv')
            tt.write(bad, rows)
            code, out, _ = self.run_cli('check', str(bad))
            self.assertEqual(code, 1)
            self.assertIn('offline-as-live', {e['code'] for e in json.loads(out)['errors']})
            ragged = Path(tmp, 'ragged.csv')
            ragged.write_text(before.decode().replace('\n', ',x\n', 2), encoding='utf8')
            self.assertEqual(self.run_cli('check', str(ragged))[0], 2)
            self.assertEqual(self.run_cli('plan', str(Path(tmp, 'x.csv')), '--scope', 'envs=air')[0], 2)


if __name__ == '__main__':
    unittest.main()
