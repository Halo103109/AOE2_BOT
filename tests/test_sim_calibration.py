"""Synthetic tables only. No AoE2, simulation, recordings or real telemetry."""
from collections import defaultdict
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.sim_calibration import (ACTIONS, DETAIL, DIRECTIONS, SPLITS, TRACE, check, compare,
                                   create, layout, main, plan, read, result)


def digest(s):
    return sha256(s.encode('ascii')).hexdigest()


def synthetic(split='pilot', source='sim'):
    """Construct artificial observations independently of the live simulator."""
    rows = plan(split, source)
    for r in rows:
        chase = r['action'] == 'chase'
        exposed = chase and r['fire'] == 'on'
        r.update(status='ok', runner=digest(source), ack_ms='?', start_ms='100',
                 hit_ms='1000' if chase else '-', entry_ms='1500' if exposed else '-',
                 exit_ms='6500' if exposed else '-', exposure_ms='5000' if exposed else '0',
                 own_loss_bp='9000' if exposed else '0',
                 bait_loss_bp='5000' if chase else '0', killed_by='none')
        r[TRACE[source]] = digest(source+split+r['run'])
    return rows


class CalibrationTests(unittest.TestCase):
    def test_splits_disjoint_by_geometry_seed_and_family(self):
        unique_seeds, geometry, families = set(), set(), set()
        for split, groups in zip(SPLITS, (2, 4, 8), strict=True):
            sim = plan(split)
            native = plan(split, 'native')
            self.assertEqual(len(sim), groups*8)
            self.assertEqual([dict(r, source='native') for r in sim], native)
            group = defaultdict(list)
            for row in sim:
                self.assertEqual(row['limit_ms'], '60000')
                self.assertEqual(row['build'], '188329')
                group[row['family']].append(row)
            self.assertEqual(len(group), groups)
            for family, rows in group.items():
                seed = rows[0]['seed']
                self.assertNotIn(seed, unique_seeds)
                self.assertNotIn(family, families)
                self.assertTrue(all(row['seed'] == seed for row in rows))
                unique_seeds.add(seed)
                families.add(family)
                self.assertEqual(len(rows), 8)
                seen = {(row['fire'], row['direction'], row['action']) for row in rows}
                self.assertEqual(seen, {(f, d, a) for f in ('on', 'off') for d in DIRECTIONS for a in ACTIONS})
                for fire in ('on', 'off'):
                    east, west = [[layout(r) for r in rows if r['direction'] == d and r['fire'] == fire]
                                  for d in DIRECTIONS]
                    self.assertEqual(east[0], east[1])
                    self.assertEqual(west[0], west[1])
                    e, w = east[0], west[0]
                    for key in ('pursuer', 'bait', 'fallback', 'guard', 'goal'):
                        if key == 'guard' and fire == 'off':
                            self.assertIsNone(e[key])
                            self.assertIsNone(w[key])
                        else:
                            self.assertEqual((48-e[key][0], e[key][1]), w[key])
                    for key in ('size', 'water_y', 'delay_ms', 'garrison'):
                        self.assertEqual(e[key], w[key])
                    # A mere seed, mirror or absolute-x shift cannot yield a separate test layout.
                    signature = (rows[0]['domain'], fire, e['goal'][0]-e['pursuer'][0],
                                 e['goal'][0]-e['bait'][0], e['goal'][1], e['guard'] and e['guard'][1])
                    self.assertNotIn(signature, geometry)
                    geometry.add(signature)
        self.assertEqual(layout(plan()[0])['pursuer'], (17, 16.5))
        self.assertEqual(layout(plan()[8])['water_y'], 16)
        self.assertEqual(layout(plan()[8])['delay_ms'], 1500)
        self.assertEqual(layout(plan()[0])['garrison'], 8)

    def test_pilot_and_dev_never_admit(self):
        for split in ('pilot', 'dev'):
            report = compare(synthetic(split), synthetic(split, 'native'), split)
            self.assertEqual(report['verdict'], split+'_only')
            self.assertEqual(set(report['cells']), {'land/on', 'land/off', 'sea/on', 'sea/off'})
            self.assertEqual(report['cells']['land/on']['families'], 1 if split == 'pilot' else 2)
            self.assertEqual(report['cells']['land/on']['mean_regret_bp'], 0)

    def test_sim_writer_and_source_validation(self):
        r = plan()[0]
        metrics = dict(runner=digest('runner'), trace=digest('sample'), start_ms=200,
                       hit_ms=None, entry_ms=None, exit_ms=None, exposure_ms=0,
                       own_loss_bp=0, bait_loss_bp=0)
        filled = result(r, **metrics)
        self.assertEqual((filled['hit_ms'], filled['ack_ms'], r['status']), ('-', '?', ''))
        self.assertRaises(ValueError, result, filled, **metrics)
        self.assertRaises(ValueError, result, plan(source='native')[0], **metrics)
        sim, native = synthetic(), synthetic(source='native')
        self.assertRaises(ValueError, compare, sim, sim)
        self.assertRaises(ValueError, compare, sim, [dict(row, source='native') for row in sim])
        native[1]['native_capture'] = sim[-1]['sim_trace']
        self.assertRaises(ValueError, compare, sim, native)
        self.assertRaises(ValueError, check, sim, 'dev')
        self.assertRaises(ValueError, plan, 'bogus')
        self.assertRaises(ValueError, plan, 'pilot', 'replay')

    def test_partial_and_failed_rows_do_not_produce_rankings(self):
        sim = synthetic()
        native = synthetic(source='native')
        native[0] = plan(source='native')[0]
        native[1]['ack_ms'] = '90'
        summary = compare(sim, native)
        self.assertNotIn('cells', summary)
        self.assertEqual(summary['native']['pending'], 1)
        self.assertEqual(summary['native']['measured_starts'], 15)
        self.assertEqual(summary['native']['observed_acknowledgements'], 1)
        native[0]['status'] = 'unsupported'
        self.assertRaises(ValueError, compare, sim, native)
        native[0].update(runner=digest('native'), native_capture=digest('unsupported trace'))
        summary = compare(sim, native)
        self.assertEqual(summary['verdict'], 'trial_failure')
        self.assertNotIn('cells', summary)
        for field in DETAIL:
            with self.subTest(field=field):
                self.assertRaises(ValueError, check, [dict(sim[0], **{field: ''})]+sim[1:])
        native[0]['own_loss_bp'] = '0'
        self.assertRaises(ValueError, compare, sim, native)

    def test_inconsistent_observations_and_design_are_rejected(self):
        rows = synthetic()
        for change in (dict(seed='3'), dict(direction='west'), dict(fire='off'),
                       dict(bait='knight'), dict(build='158041'), dict(limit_ms='60001'),
                       dict(source='native'), dict(runner='a'*64), dict(protocol='b'*64),
                       dict(age='Imperial'), dict(garrison='9'), dict(sim_trace=rows[-1]['sim_trace']),
                       dict(status='unknown'), dict(start_ms='NaN'), dict(entry_ms='80'),
                       dict(ack_ms='101'), dict(hit_ms='99'), dict(start_ms='60001'),
                       dict(exposure_ms='1000'), dict(entry_ms='-'), dict(exit_ms='1000'),
                       dict(own_loss_bp='10001'), dict(own_loss_bp='-1'), dict(bait_loss_bp='0'),
                       dict(own_loss_bp='10000'), dict(killed_by='defense'), dict(foo='2')):
            with self.subTest(change=change):
                self.assertRaises(ValueError, check, [dict(rows[0], **change)]+rows[1:])
        for invalid in (rows[::-1], rows[:-1], rows+[rows[0]]):
            self.assertRaises(ValueError, check, invalid)
        rows[4].update(entry_ms='6000', exposure_ms='600')
        self.assertRaises(ValueError, check, rows)

    def test_only_complete_holdout_is_eligible_for_review(self):
        sim = synthetic('holdout')
        native = synthetic('holdout', 'native')
        report = compare(sim, native, 'holdout')
        self.assertEqual(report['verdict'], 'holdout_for_review')
        for cell in report['cells'].values():
            self.assertEqual(cell['rankings'], {'agree': 4})
            self.assertEqual(cell['flags'], [])
        # One sign flip each in different mirrored arms. The averages would mask this.
        sim[0].update(own_loss_bp='800')
        report = compare(sim, native, 'holdout')
        cell = report['cells']['land/on']
        self.assertEqual(report['verdict'], 'holdout_rejected')
        self.assertEqual(cell['rankings'], {'sim_abstain': 1, 'agree': 3})
        self.assertEqual(cell['costly'][0]['regret_bp'], 7000)
        self.assertEqual(cell['costly'][0]['direction'], 'east')
        self.assertIn('costly_reversal', cell['flags'])

    def test_tie_band_and_no_credit_for_missing_decisions(self):
        sim = synthetic('holdout')
        native = synthetic('holdout', 'native')
        for row in native:
            if row['domain'] == 'land' and row['action'] == 'chase' and row['fire'] == 'off':
                row['bait_loss_bp'] = '1250'  # Exactly +500 bp after the pre-set weight.
        cell = compare(sim, native, 'holdout')['cells']['land/off']
        self.assertEqual(cell['rankings'], {'native_tie': 4})
        self.assertIsNone(cell['agreement_bp'])
        self.assertIn('insufficient_decisive_families', cell['flags'])
        for row in native:
            if (row['domain'], row['action'], row['fire'], row['direction']) == ('land', 'chase', 'off', 'east'):
                row['bait_loss_bp'] = '1251'
        cell = compare(sim, native, 'holdout')['cells']['land/off']
        self.assertEqual(cell['rankings'], {'native_unstable': 4})

    def test_correct_sign_alone_is_insufficient(self):
        sim = synthetic('holdout')
        native = synthetic('holdout', 'native')
        for r in native:
            if r['fire'] == 'on' and r['action'] == 'chase':
                r.update(own_loss_bp='10000', killed_by='unknown', exit_ms='-', exposure_ms='12000')
        result = compare(sim, native, 'holdout')
        self.assertEqual(result['verdict'], 'holdout_rejected')
        sea = result['cells']['sea/on']
        self.assertEqual(sea['agreement_bp'], 10000)
        self.assertIn('unknown_death_source', sea['flags'])
        self.assertIn('chase_exposure_error', sea['flags'])

    def test_csv_roundtrip_and_cli(self):
        with TemporaryDirectory() as tmp:
            paths = [str(Path(tmp)/(name+'.csv')) for name in ('sim', 'native')]
            for p, source in zip(paths, ('sim', 'native'), strict=True):
                with redirect_stdout(StringIO()) as out:
                    main(['plan', p, '--source', source])
                self.assertEqual(json.loads(out.getvalue())['expected'], 16)
                self.assertEqual(read(p), plan(source=source))
                self.assertRaises(FileExistsError, create, p, synthetic())
                with redirect_stdout(StringIO()) as out:
                    main(['check', p, '--source', source])
                self.assertEqual(json.loads(out.getvalue())['pending'], 16)
            with redirect_stdout(StringIO()) as out:
                main(['compare', *paths])
            self.assertEqual(json.loads(out.getvalue())['verdict'], 'incomplete')
            Path(paths[0]).write_text('incorrect,header\n', encoding='utf8')
            self.assertRaises(ValueError, read, paths[0])
