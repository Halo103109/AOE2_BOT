"""Short public controls only. No simulator, private records, optimizer or sealed result."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from referee_trends import __main__ as cli, measured, paired
from training.loop import observation, representation as rep
from training.loop.protocol import digest
from training.referee_data import replay, sampling, schema


def invoke(*args):
    with redirect_stdout(StringIO()) as out:
        result = cli.main(list(args))
    return result, json.loads(out.getvalue())


def seat(at, side, pop, counter):
    current = dict.fromkeys(observation.FIELDS, 0.)
    current.update(minutes=at/7200, pop=pop/200, age=.75, observed=1., army=side/60, food=.3)
    ctx = dict(seconds=at/2, hz=2, population=pop, age=3)
    tables = {}
    for key, values in [('history', current), ('context', ctx)]:
        t = rep.TABLES[key]
        tables[key] = [rep.row(key, [values.get(n, 0) for n in t.columns], ['']*len(t.tags))]
    return dict(seat=side, tick=at, hz=2, counter=counter, x=observation.history([list(current.values())]),
                state=dict(tables=tables, map=[[0.]*(rep.GRID**2) for _ in rep.CHANNELS]))


def observations(times=range(0, 601, 60)):
    rows, steps = [], []
    for i, t in enumerate(times):
        for side in (2, 1):
            pop = (60 if side == 1 else 160) if t < 300 else 100
            rows.append(seat(2*t, side, pop, i))
        steps.append(dict(ticks=2*(times[i+1]-t) if i+1 < len(times) else 2))
    job = dict(family='opening-1', seat=1, against=2, actors=['rule', 'pressure'],
               case=dict(game=dict(limit_s=1800, cap=200, ages=[3, 3], stock=[0]*4)))
    summary = dict(seconds=times[-1]+1, status='win', winners=[1], ending='conquest')
    return job, summary, dict(decisions=rows, snapshot=dict(body=dict(tape=steps)))


def cache_result(game, record, frozen):
    """Construct public measured frames from the same synthetic clocks as the seat observations."""
    m = dict(match_id=record['match'], family=record['family'], split=record['split'], seed=record['seed'],
             recording=record['snapshot'], session=record['hash'], engine=frozen.engine, intervened=False,
             source='sim', end_tick=game.end, opening=digest('opening'), world=digest('world'),
             missed_minutes=measured.schedule(game)[1])
    labels = [dict(match_id=m['match_id'], perspective=i, end_tick=game.end, reason='conquest',
                   outcome='win' if i == 1 else 'loss', evidence=dict(session=m['session'], world=m['world'],
                   status='win', winners=[1], engine_reason='conquest')) for i in (1, 2)]
    settings = game.job['case']['game']
    players = []
    for i, name in enumerate(game.job['actors'], 1):
        actor = frozen.entries[name]
        ident = replay.controller_version(actor['controller'], actor['strategy'])
        players.append(dict(side=i, age=settings['ages'][i-1], stock=settings['stock'], techs=[], civ='generic',
                            population_cap=settings['cap'],
                            controller=dict(type=actor['controller']['kind'], version=ident)))
    context = dict(players=players, map=dict(width=48, height=48), rules=dict(hz=2, fingerprint=frozen.rules,
                   limit_s=game.job['case']['game']['limit_s'], victory='conquest', at_time_limit='timeout'))
    grid = [[[0]*12 for _ in range(12)] for _ in schema.GRID_CHANNELS]
    grid[schema.GRID_CHANNELS.index('terrain.land_fraction')] = [[1]*12 for _ in range(12)]
    mask = [[[1]*12 for _ in range(12)] for _ in schema.GRID_CHANNELS]
    frames, history = [], []
    fixed, _ = measured.schedule(game)
    for tick, pair in game.observations.items():
        data = {}
        for side, src in pair.items():
            values = {'population.used': src['pop'], 'age.current': src['age'], 'stock.food': src['food'],
                      'clock.elapsed': tick/2, 'clock.remaining': context['rules']['limit_s']-tick/2,
                      'population.cap': settings['cap'], 'asset.price': 1000+side*tick,
                      'unit.military.count': side, 'unit.military.surviving_value': 3000-side*tick}
            data[side] = [values.get(k, 0) for k in schema.NAMES]
        if tick in fixed:
            rows = []
            for i in pair:
                vals, known = sampling.features(data[i], data[3-i], history, i, 3-i, tick, 2)
                planes = list(grid)
                for name in ('military.count', 'military.surviving_value'):
                    plane = [[0]*12 for _ in range(12)]
                    plane[i][i] = vals[measured.COLUMNS['unit.'+name]]
                    planes[schema.GRID_CHANNELS.index(name)] = plane
                rows.append(dict(side=i, values=vals, mask=known, grid=planes, grid_mask=mask))
            rows.sort(key=lambda r: r['side'])
            frames.append(dict(match_id=m['match_id'], split=m['split'], family=m['family'], hz=2, tick=tick,
                               sample_reason=fixed[tick], players=rows, context=context))
        history.append((tick, data))
    return dict(match=m, labels=labels, frames=frames, events=[])


class Projection(unittest.TestCase):
    def test_population_and_actual_elapsed_time(self):
        game = paired.parent(*observations(), hz=2, period=15)
        report = paired.coverage([game])
        self.assertEqual(report['paired_decisions'], 11)
        self.assertFalse(report['global_frames'])
        self.assertEqual(report['last_decision_seconds'], [600, 600])
        self.assertEqual(report['terminal_seconds'], [601, 601])
        minutes = report['windows_s']
        self.assertEqual([r['before_window'] for r in minutes.values()], [1, 5, 10])
        population = minutes[300]['per_minute']['pop']
        self.assertEqual((population['maximum'], population['minimum'], population['pairs']), (8, -12, 6))
        self.assertEqual((population['rising'], population['falling'], population['unchanged']), (5, 5, 2))
        uneven = paired.parent(*observations([0, 305, 405]), hz=2, period=15)
        windows = paired.coverage([uneven])['windows_s']
        self.assertEqual(windows[300]['missing_history'], 1)
        self.assertEqual(windows[300]['per_minute']['pop']['maximum'], round(40*60/305, 6))
        self.assertEqual(windows[600]['per_minute']['pop']['minimum'], None)

    def test_clipped_resources_are_not_filled_with_zeros(self):
        job, summary, evidence = observations([0, 60])
        row = evidence['decisions'][1]
        row['x'][-len(observation.FIELDS)+observation.FIELDS.index('food')] = 4
        row['state']['tables']['history'][0][0][rep.TABLES['history'].columns.index('food')] = 4
        game = paired.parent(job, summary, evidence, hz=2, period=15)
        r = paired.coverage([game])
        self.assertEqual(r['observed_rows']['food'], 3)
        self.assertEqual(r['windows_s'][60]['per_minute']['food']['missing_pairs'], 1)
        self.assertIsNone(r['windows_s'][60]['per_minute']['food']['minimum'])

    def test_early_timeout_is_not_a_natural_result(self):
        job, summary, evidence = observations([0, 60])
        summary.update(ending='timeout', winners=[], status='timeout')
        with self.assertRaisesRegex(ValueError, 'time limit'):
            paired.parent(job, summary, evidence, hz=2, period=15)

    def test_bad_seat_clock_and_past(self):
        for change in (lambda d: d.pop(), lambda d: d[0].update(seat=1), lambda d: d[1].update(hz=3),
                       lambda d: d[-1].update(tick=1202), lambda d: d[0].update(counter=1),
                       lambda d: d[0]['x'].__setitem__(-1, 0),
                       lambda d: d[0]['state']['tables']['history'][0][0].__setitem__(0, .2),
                       lambda d: d[0]['state']['map'][0].__setitem__(0, 1)):
            job, summary, evidence = observations()
            change(evidence['decisions'])
            with self.assertRaises(ValueError):
                paired.parent(job, summary, evidence, hz=2, period=15)


class Measured(unittest.TestCase):
    def setUp(self):
        self.frozen = SimpleNamespace(engine=schema.V4.build, rules=schema.V4.rule['fingerprint'],
                                      entries={k: dict(controller=dict(kind='base'), strategy=k)
                                               for k in ('rule', 'pressure')})
        self.record = dict(match=digest('match'), snapshot=digest('snapshot'), hash=digest('hash'),
                           family='opening-1', split='train', seed=1)
        self.game = paired.parent(*observations(), hz=2, period=15)
        self.result = cache_result(self.game, self.record, self.frozen)

    def read(self, data):
        c = measured.Coverage()
        c.add(self.game, self.record, data, self.frozen)
        return c.report()

    def test_cached_masks_and_exact_history(self):
        r = self.read(self.result)
        self.assertEqual((r['seen_columns'], r['scheduled_frames']), (985, 11))
        self.assertEqual(r['observed_grid_rows']['terrain.elevation'], 22)
        self.assertEqual(r['windows_s'][300]['recomputed'], 6)
        self.assertEqual(r['windows_s'][600]['observed_rows']['population.used'], 2)

    def test_reject_changed_binding_clock_seats_rates_and_masks(self):
        def column(f, name, key, value):
            f['players'][0][key][measured.COLUMNS[name]] = value
        for edit in (lambda d: d['match'].update(recording=digest('other')),
                     lambda d: d['labels'][1].update(outcome='win'), lambda d: d['frames'].pop(3),
                     lambda d: d['frames'][2].update(tick=239), lambda d: d['frames'][-1].update(tick=1202),
                     lambda d: d['frames'][1]['players'][0].update(side=2),
                     lambda d: d['frames'][0]['context']['players'][0].update(population_cap=10),
                     lambda d: column(d['frames'][0], 'population.cap', 'values', 10),
                     lambda d: column(d['frames'][5], 'population.used', 'values', 99),
                     lambda d: column(d['frames'][0], 'per_s_300.population.used', 'mask', 1),
                     lambda d: column(d['frames'][5], 'per_s_300.relative.population.used', 'values', -.333333),
                     lambda d: column(d['frames'][5], 'per_s_60.asset.price', 'values', 123.),
                     lambda d: column(d['frames'][6], 'per_s_300.population.used', 'mask', 0)):
            data = deepcopy(self.result)
            edit(data)
            with self.assertRaises(ValueError):
                self.read(data)

    def test_present_masks_do_not_make_an_empty_global_grid_valid(self):
        row = self.result['frames'][0]['players'][0]
        row['grid'][schema.GRID_CHANNELS.index('military.surviving_value')][1][1] = 0
        with self.assertRaisesRegex(ValueError, 'grid and scalar'):
            self.read(self.result)
        row['grid'][schema.GRID_CHANNELS.index('terrain.land_fraction')] = [[0]*12 for _ in range(12)]
        with self.assertRaisesRegex(ValueError, 'open terrain'):
            self.read(self.result)

    def test_inconsistent_grid_and_controller_are_refused(self):
        frame = self.result['frames'][-1]
        frame['players'][0]['grid'] = deepcopy(frame['players'][0]['grid'])
        frame['players'][0]['grid'][-1][2][3] = 9
        with self.assertRaisesRegex(ValueError, 'terrain'):
            self.read(self.result)
        frame['players'][0]['grid'][-1][2][3] = 0
        frame['context']['players'][0]['controller']['version'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'controller'):
            self.read(self.result)

    def test_event_only_sample_must_have_a_window_and_is_not_scored(self):
        self.game = paired.parent(*observations([0, 15, 60, 75]), hz=2, period=15)
        data = cache_result(self.game, self.record, self.frozen)
        first = data['frames'][0]
        event_frame = deepcopy(first)
        event_frame.update(tick=30, sample_reason='event_after:age_up')
        first['sample_reason'] = 'event_before:age_up+opening'
        for row in event_frame['players']:
            row['values'][measured.COLUMNS['clock.elapsed']] = 15
            row['values'][measured.COLUMNS['clock.remaining']] = 1785
        data['frames'].insert(1, event_frame)
        data['events'].append(dict(event='age_up', match_id=self.record['match'], window=[0, 30],
                                   first_tick=28, last_tick=28, before_tick=0, after_tick=30))
        report = self.read(data)
        self.assertEqual((report['scheduled_frames'], report['event_only_frames']), (2, 1))
        self.assertEqual(report['scheduled_seat_rows'], 4)
        data['events'].clear()
        with self.assertRaisesRegex(ValueError, 'sample reasons'):
            self.read(data)

    def test_nonstored_anchor_is_not_replaced_with_a_nearby_frame(self):
        self.game = paired.parent(*observations([0, 15, 60, 75, 135]), hz=2, period=15)
        data = cache_result(self.game, self.record, self.frozen)
        r = self.read(data)['windows_s'][60]
        self.assertEqual((r['recomputed'], r['anchor_not_saved']), (1, 1))
        self.assertEqual(r['population_checked_from_seats'], 1)
        amended = deepcopy(data)
        for row in amended['frames'][-1]['players']:
            row['values'][measured.COLUMNS['per_s_60.population.used']] += 1
        with self.assertRaisesRegex(ValueError, 'past seat'):
            self.read(amended)
        data['frames'][-1]['players'][0]['values'][measured.COLUMNS['per_s_60.relative.asset.price']] = 10
        with self.assertRaisesRegex(ValueError, 'direction'):
            self.read(data)


class Entry(unittest.TestCase):
    def test_plan_is_not_evidence_and_digest_validation_precedes_reads(self):
        code, p = invoke('plan')
        self.assertEqual(code, 0)
        self.assertFalse(p['formal_admission'] or p['evidence_checked'] or p['reservation_checked'])
        self.assertEqual((p['population_cap'], p['parents_per_split']), (60, 32))
        self.assertEqual(len(set().union(*p['planned_openings'].values())), 24)
        self.assertEqual(p['gaps']['minimum'], dict(train=100, dev=40, calibration=40, test=40))
        self.assertEqual(p['gaps']['missing_at_least'], dict(train=92, dev=32, calibration=40))
        code, p = invoke('audit', 'never-read', '--train', '0'*64, '--dev', '0'*64)
        self.assertEqual((code, p['status']), (3, 'BLOCKED'))
        self.assertIn('distinct', p['reason'])

    @unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'existing CPU torch and numpy required')
    def test_public_probability_checks(self):
        code, r = invoke('synthetic')
        self.assertEqual((code, r['status'], r['optimizer_steps']), (0, 'SOFTWARE_ONLY', 0))
        self.assertFalse(r['formal_admission'] or r['training_eligible'] or r['real_fit'])
        self.assertEqual((r['population_now'], r['population_per_minute']), ([100, 100], [8, -12]))
        self.assertEqual(r['per_split']['scorable_families'], 7)
        self.assertEqual(r['per_split']['unresolved'], 2)
        self.assertEqual(set(r['metrics']), {'history', 'snapshot', 'economy_army', 'population'})
        for view, scores in r['metrics'].items():
            self.assertEqual(scores['mean_abs_win_shift_on_growth_swap'] > 0, view in ('population', 'history'))
            self.assertLessEqual(scores['calibration']['after'], scores['calibration']['before'])
            self.assertEqual(scores['brier']['families'], 7)
            self.assertLess(scores['max_swap_error'], 1.e-9)
            self.assertLess(scores['max_sum_error'], 1.e-9)
            self.assertGreaterEqual(scores['log_loss']['mean'], 0)
            self.assertEqual(set(scores['ece']), {'win', 'draw', 'loss'})
        self.assertNotEqual(r['paired']['history-minus-economy_army']['log_loss']['mean'], 0)

    @unittest.skipUnless(find_spec('torch') and find_spec('numpy'), 'existing CPU torch and numpy required')
    def test_dev_outcomes_cannot_change_temperature_or_training_scales(self):
        from referee_trends import synthetic
        data = synthetic.examples()
        baseline = synthetic.compare()
        for i, row in enumerate(data.meta):
            if row['split'] == 'dev' and data.target[i] >= 0:
                data.target[i] = 2-data.target[i]
        with patch.object(synthetic, 'examples', return_value=data):
            altered = synthetic.compare()
        for name, metrics in baseline['metrics'].items():
            other = altered['metrics'][name]
            self.assertEqual(metrics['calibration'], other['calibration'])
            self.assertEqual(metrics['mean_abs_win_shift_on_growth_swap'], other['mean_abs_win_shift_on_growth_swap'])
        self.assertNotEqual(altered['metrics']['history']['log_loss'], baseline['metrics']['history']['log_loss'])
