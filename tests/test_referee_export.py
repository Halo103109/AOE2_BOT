"""Pure checks of the referee export on a hand-written World. The simulator is never imported or run.

Real recordings are covered by test_referee_export_engine, which needs the pinned engine.
"""
import ast
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from training.loop.protocol import digest, encode, sealed
from training.loop.splits import partition
from training.referee_data import acceptance, outcome, package, registry, replay, schema, sealed_host, tasks
from training.referee_data.measure import classes
from training.referee_data.sampling import Tap

ROOT = Path(__file__).resolve().parents[1]
SALT, HZ = 'referee-unit', 2


def family(split, n=0):
    return [f'opening-{i}' for i in range(900) if partition(f'opening-{i}', SALT) == split][n]


def spec(name, cost, hp, **options):
    base = dict(name=name, cost=cost, hp=hp, footprint=0, group='infantry', gathers=(), medium='land', attack=0,
                accepts=(), producer='', producers=())
    return NS(**{**base, **options})


TYPES = [spec('villager', (50, 0, 0, 0), 25, gathers=('food', 'wood'), group='worker', attack=3, producer='tc'),
         spec('knight', (60, 0, 75, 0), 100, group='cavalry', attack=10, producer='stable'),
         spec('ram', (0, 160, 75, 0), 175, group='siege', attack=2, producer='workshop'),
         spec('tc', (0, 275, 0, 100), 2400, footprint=4, attack=5, accepts=('food', 'wood')),
         spec('stable', (0, 175, 0, 0), 1500, footprint=3), spec('workshop', (0, 200, 0, 0), 1800, footprint=3),
         spec('mill', (0, 100, 0, 0), 600, footprint=2, accepts=('food',)),
         spec('farm', (0, 60, 0, 0), 400, footprint=2), spec('tower', (0, 50, 0, 125), 850, footprint=2, attack=5),
         spec('house', (0, 25, 0, 0), 550, footprint=2)]
RULES = NS(types={s.name: s for s in TYPES}, supplies={'farm': ('food', 175)}, fingerprint=digest('rules'),
           techs={'castle_age': NS(new_age=3, cost=(800, 0, 200, 0)), 'forging': NS(new_age=0, cost=(150, 0, 0, 0))})
STOCK = (1000, 1000, 1000, 1000)


class World:
    """Only the state and event shapes the exporter reads, changed by explicit calls."""
    def __init__(self, width=48, height=24, order=(1, 2), limit=4000):
        self.rules, self.hz, self.tick, self.limit = RULES, HZ, 0, limit
        self.grid = NS(rows=['.'*width]*height, heights=[(0,)*width]*height, width=width, height=height)
        self.units, self.nodes, self.events, self.next = {}, {}, [], {}
        self.systems, self.outcome, self.victory, self.trace = None, None, 'conquest', True
        self.players = {k: NS(slot=NS(id=k, stock=STOCK, cap=200, civ='', age=2, techs=(), side=-k),
                              stock=list(STOCK), types=RULES.types, age=2, techs=[], totals={}, pop=0,
                              reserved=0, limit=25) for k in order}

    def event(self, kind, actor, **values):
        self.events.append(dict(tick=self.tick, event=kind, actor=actor, **values))

    def log(self, k, reason, cost, sign):
        p = self.players[k]
        old = p.totals.setdefault(reason, [0]*4)
        for i, v in enumerate(cost):
            old[i] += v
            p.stock[i] += sign*v

    def spawn(self, k, kind, x, y, *, site=False):
        self.next[k] = self.next.get(k, 0)+1
        uid = (k << 32)+self.next[k]
        self.units[uid] = NS(id=uid, owner=k, kind=kind, x=x, y=y, hp=RULES.types[kind].hp, inside=0, cargo=0,
                             cargo_kind='', queue=[], builders_needed=int(site), renewing=False,
                             order=NS(verb='idle', target=0))
        self.event('spawn', uid, owner=k, kind_name=kind, foundation=site)
        return uid

    def queue(self, uid, item, ticks=40):
        cost = (RULES.types.get(item) or RULES.techs[item]).cost
        self.log(uid >> 32, 'spent', cost, -1)
        self.units[uid].queue.append(NS(item=item, ticks=ticks, spent=cost))
        self.event('queued', uid, item=item, cost=cost)

    def cancel(self, uid):
        job = self.units[uid].queue.pop(0)
        self.log(uid >> 32, 'refund', job.spent, 1)
        self.event('cancelled', uid, item=job.item, refund=job.spent)

    def build(self, k, kind, x, y):
        self.log(k, 'spent', RULES.types[kind].cost, -1)
        uid = self.spawn(k, kind, x, y, site=True)
        self.event('foundation', uid, builder=0, cost=RULES.types[kind].cost)
        return uid

    def deliver(self, k, amount):
        self.log(k, 'delivered', (amount, 0, 0, 0), 1)

    def kill(self, uid, reason='combat'):
        u = self.units.pop(uid)
        self.event('death', uid, owner=u.owner, kind_name=u.kind, source=0, reason=reason)


class Run:
    """Advances the hand-written World one recorded step at a time."""
    def __init__(self, world):
        self.world, self.tap = world, Tap()
        self.session = NS(_world=world, done=False)
        self.tap.start(self)

    def to(self, seconds, act=None, *, done=False, forced=False):
        # The engine logs a step's facts at ticks after its first state and up to its last.
        self.world.tick = int(seconds*HZ)
        if act:
            act()
        self.session.done = done
        self.tap.step(self, forced)
        return self

    def frames(self):
        return {f['tick']/HZ: f for f in self.tap.finish()[0]}


def town(world, k=1, x=8):
    return world.spawn(k, 'tc', x, 12), world.spawn(k, 'stable', x+4.5, 12.5), world.spawn(k, 'villager', x, 16.5)


def value(frame, name, side=1):
    row = next(r for r in frame['players'] if r['side'] == side)
    i = schema.FEATURE_NAMES.index(name)
    return row['values'][i] if row['mask'][i] else None


CONTEXT = dict(map=dict(width=48, height=24),
               rules=dict(fingerprint=schema.V1.rule['fingerprint'], hz=HZ, limit_s=2000., victory='conquest',
                          at_time_limit='timeout'),
               players=[dict(side=k, civ='', age=2, stock=list(STOCK), population_cap=200, techs=[],
                             controller=dict(type='hold', version=digest('hold'))) for k in (1, 2)])


ENDINGS = dict(     # status, winners, engine reason, public outcome per seat, reason, rule at the limit
    win=('win', [1], 'conquest', ('win', 'loss'), 'conquest', 'timeout'),
    loss=('win', [2], 'conquest', ('loss', 'win'), 'conquest', 'timeout'),
    resign=('win', [1], 'resign', ('win', 'loss'), 'resign', 'timeout'),
    draw=('draw', [], 'conquest', ('draw', 'draw'), 'conquest', 'timeout'),
    timeout=('timeout', [], 'timeout', ('unresolved',)*2, 'time_limit', 'timeout'),
    score=('win', [2], 'score', ('unresolved',)*2, 'time_limit_score', 'score'),
    time=('draw', [], 'time', ('unresolved',)*2, 'time_limit_draw', 'draw'),
    running=('running', [], None, ('unresolved',)*2, 'recording_truncated', 'timeout'))
CLOCKED = ('timeout', 'score', 'time')


def game(name, fam, split, *, end='win', opening=None, seed=None, **match):
    """Package rows of one short hand-written game."""
    w = World()
    town(w), town(w, 2, 36)
    run = Run(w)
    for t in range(3, 121, 3):
        run.to(t)
    run.to(123, done=end != 'running')
    frames, events, missed = run.tap.finish()
    status, winners, engine_reason, results, reason, rule = ENDINGS[end]
    key = dict(match_id=digest(name), family=fam, split=split)
    row = dict(key, seed=int(fam.split('-')[1]) if seed is None else seed, source='sim', recording=digest([name, 'r']),
               session=digest([name, 's']), world=digest([name, 'w']), opening=opening or digest([fam, 'opening']),
               engine=digest('build'), intervened=False, missed_minutes=missed, end_tick=246)
    evidence = dict(status=status, winners=winners, engine_reason=engine_reason, session=row['session'], world=row['world'])
    rules = dict(CONTEXT['rules'], at_time_limit=rule, limit_s=123. if end in CLOCKED else 2000.)
    return dict(match=dict(row, **match), events=[dict(match_id=key['match_id'], **e) for e in events],
                labels=[dict(match_id=key['match_id'], perspective=k, outcome=o, reason=reason, end_tick=246,
                             evidence=evidence) for k, o in zip((1, 2), results)],
                frames=[dict(key, hz=HZ, context=dict(CONTEXT, rules=rules), **f) for f in frames])


META = dict(purpose='data', salt=SALT, engine=dict(schema.V1.engine, build=digest('build')), rule=schema.V1.rule,
            controller=dict(runner='hand-written', versions=[dict(version=digest('hold'), type='hold')]))


class Folder(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def pack(self, results, name='package', **meta):
        stage = package.staging(self.root/name)
        try:
            package.write(stage, results, **{**META, **meta})
        except ValueError:
            package.discard(stage)
            raise
        return package.publish(stage, self.root/name)


class SchemaTests(unittest.TestCase):
    def test_names_are_frozen_unique_and_free_of_identity(self):
        self.assertEqual(len(set(schema.FEATURE_NAMES)), len(schema.FEATURE_NAMES))
        self.assertEqual(len(set(schema.GRID_CHANNELS)), len(schema.GRID_CHANNELS))
        for word in ('match', 'family', 'split', 'seed', 'hash', 'winner', 'outcome', 'reason', 'score', 'side'):
            self.assertFalse([n for n in schema.FEATURE_NAMES+schema.GRID_CHANNELS if word in n], word)
        for name in ('stock.food', 'per_s_60.stock.food', 'per_s_300.ledger.delivered.gold',
                     'per_s_600.relative.unit.military.surviving_value', 'structure.town_center.hp',
                     'relative.population.used'):
            self.assertIn(name, schema.FEATURE_NAMES)
        self.assertFalse(schema.CONTEXT_PLAYER & {'seed', 'family', 'match_id', 'recording', 'split'})

    def test_roles_come_from_the_rules(self):
        self.assertEqual(classes(RULES), dict(
            villager='worker', knight='military', ram='siege', tc='town_center', stable='production',
            workshop='production', mill='building', farm='field', tower='defense', house='building'))


class MeasureTests(unittest.TestCase):
    def test_every_stock_change_keeps_its_own_reason(self):
        w = World()
        tc, stable, _ = town(w)
        town(w, 2, 36)
        run = Run(w)

        def act():
            w.queue(tc, 'castle_age')
            w.queue(stable, 'knight')
            w.cancel(stable)
            w.queue(stable, 'forging')
            w.deliver(1, 70)
            house = w.build(1, 'house', 20, 12)
            w.build(1, 'mill', 24, 12)
            w.kill(house)
        f = run.to(60, act).frames()[60]
        got = {n: value(f, n) for n in ('stock.food', 'ledger.delivered.food', 'ledger.paid.food', 'ledger.refunded.food',
                                        'paid_for.age_up', 'paid_for.research', 'paid_for.military', 'paid_for.building',
                                        'lost.site.price', 'lost.building.price', 'site.price', 'queue.price')}
        self.assertEqual(got, {
            'stock.food': 1000-800-60+60-150+70, 'ledger.delivered.food': 70, 'ledger.paid.food': 1010,
            'ledger.refunded.food': 60, 'paid_for.age_up': 1000, 'paid_for.research': 150, 'paid_for.military': 135,
            'paid_for.building': 125, 'lost.site.price': 25, 'lost.building.price': 0, 'site.price': 100,
            'queue.price': 1150})
        self.assertEqual((value(f, 'age.advancing'), value(f, 'age.remaining')), (1, 20))
        self.assertEqual((value(f, 'age.advancing', 2), value(f, 'age.remaining', 2)), (0, None))
        # A stock that rises for an unrecorded reason is refused, never booked as income.
        w.players[1].stock[2] += 1
        with self.assertRaisesRegex(ValueError, 'unexplained gold'):
            run.to(63)

    def test_a_payment_without_a_purpose_is_refused(self):
        w = World()
        run = Run(w)
        w.log(1, 'spent', (5, 0, 0, 0), -1)
        with self.assertRaisesRegex(ValueError, 'no recorded purpose'):
            run.to(3)

    def test_losses_separate_combat_retired_and_removed(self):
        w = World()
        a, b, c = (w.spawn(1, 'knight', 10+i, 5) for i in range(3))
        town(w, 2, 36)

        def act():
            w.kill(a)
            w.kill(b, 'retired')
            w.units.pop(c)
            w.event('removed', c, owner=1, kind_name='knight', reason='resigned')
        f = Run(w).to(60, act).frames()[60]
        self.assertEqual([value(f, 'lost.'+n) for n in ('military.count', 'military.price', 'retired.price',
                                                       'removed.price')], [2, 270, 135, 135])

    def test_strength_uses_real_health_and_positions(self):
        w = World()
        tc, stable, worker = town(w)
        town(w, 2, 36)
        knight, inside = w.spawn(1, 'knight', 44.5, 2.5), w.spawn(1, 'knight', 1., 1.)
        w.units[knight].hp, w.units[tc].hp, w.units[inside].inside = 50, 1200, tc
        w.units[worker].order = NS(verb='gather', target=-1)
        w.nodes[-1] = NS(kind='food', pos=(45.5, 3.5), amount=300, farm=0)
        w.nodes[-2] = NS(kind='food', pos=(8, 12), amount=175, farm=99)
        f = Run(w).frames()[0]
        self.assertEqual([value(f, n) for n in ('unit.military.surviving_value', 'structure.town_center.hp_fraction',
                                                'work.food.count', 'work.idle.count', 'control.exclusive_resources')],
                         [135*1.5, .5, 1, 0, 1.])
        self.assertIsNone(value(f, 'structure.defense.hp_fraction'))
        grid = dict(zip(schema.GRID_CHANNELS, f['players'][0]['grid']))
        self.assertEqual((grid['military.count'][1][11], grid['military.count'][6][2]), (1, 1))  # host's cell
        self.assertEqual((grid['resource.food'][1][11], sum(map(sum, grid['resource.food']))), (300, 300))
        self.assertEqual(f['players'][1]['grid'][schema.GRID_CHANNELS.index('resource.food')], grid['resource.food'])

    def test_cells_without_map_tiles_are_masked(self):
        w = World(width=6, height=24)
        w.spawn(1, 'villager', 1.5, 1.5), w.spawn(2, 'villager', 4.5, 1.5)
        mask = Run(w).frames()[0]['players'][0]['grid_mask'][0]
        self.assertEqual([sum(line) for line in mask], [6]*12)

    def test_exchanged_seats_exchange_the_rows(self):
        frames = []
        for one, two in ((1, 2), (2, 1)):
            w = World()
            town(w, one, 8), town(w, two, 36)
            w.spawn(one, 'knight', 20.5, 12.5)
            run = Run(w)
            frames.append(run.to(60, lambda: w.deliver(one, 30)).frames()[60])
        a, b = frames
        for i in (0, 1):
            self.assertEqual({k: v for k, v in a['players'][i].items() if k != 'side'},
                             {k: v for k, v in b['players'][1-i].items() if k != 'side'})
        self.assertEqual(value(a, 'per_s_60.relative.stock.food'), .5)
        for name in schema.FEATURE_NAMES:
            if 'relative.' in name and value(a, name) is not None:
                self.assertAlmostEqual(value(a, name, 1), -value(a, name, 2), places=5)
        whole = dict(match_id='m', family='f', split='train', hz=HZ, context=CONTEXT, **a)
        for f in (whole, schema.swapped(whole)):
            schema.check_frame(f)
        self.assertEqual(schema.swapped(schema.swapped(whole)), whole)


class SamplingTests(unittest.TestCase):
    def world(self):
        w = World()
        self.tc, self.stable, _ = town(w)
        self.other = town(w, 2, 36)
        return w

    def test_growth_uses_only_the_recorded_past(self):
        w = self.world()
        run = Run(w)
        for t in range(3, 661, 3):
            run.to(t, lambda: w.deliver(1, 3 if w.tick <= 300*HZ else 9))
        f = run.frames()
        self.assertEqual(list(f), [60*k for k in range(12)])
        name = 'per_s_{}.ledger.delivered.food'
        self.assertEqual([value(f[0], name.format(w)) for w in (60, 300, 600)], [None]*3)
        self.assertEqual([value(f[60], name.format(w)) for w in (60, 300, 600)], [1, None, None])
        self.assertEqual([value(f[600], name.format(w)) for w in (60, 300, 600)], [3, 3, 2])
        self.assertIsNone(value(f[540], name.format(600)))

    def test_a_coarse_recording_divides_by_the_real_time(self):
        w = self.world()
        run = Run(w)
        for t in (50, 70, 130, 260):
            run.to(t, lambda: w.deliver(1, 160))
        f = run.frames()
        self.assertEqual(list(f), [0, 70, 130, 260])
        name = 'per_s_60.ledger.delivered.food'
        self.assertEqual(value(f[70], name), round(320/70, 6))
        self.assertEqual(value(f[130], name), round(160/60, 6))
        self.assertIsNone(value(f[260], name))  # 130 s ago is no 60 s window
        # Minutes 1, 2 and 4 have a real state. Minute 3 was skipped by one long step.
        self.assertEqual(run.tap.finish()[2], [3])

    def test_events_keep_real_ticks_and_nearest_states(self):
        w = self.world()
        run = Run(w).to(3)
        knights = [w.spawn(1, 'knight', 20+i, 3) for i in range(5)]
        run.to(6)

        def age():
            w.players[1].age = 3
            w.event('researched', 0, owner=1, item='castle_age', age=3)
            w.events[-1]['tick'] = 14  # inside the step from 12 to 18
        run.to(9, age)
        run.to(12, lambda: [w.kill(k) for k in knights[:2]])
        run.to(24, lambda: [w.kill(k) for k in knights[2:4]])
        run.to(27)
        run.to(57)
        frames, events, _ = run.tap.finish()
        self.assertEqual([(e['event'], e['first_tick'], e['last_tick'], e['before_tick'], e['after_tick']) for e in events],
                         [('age_up', 14, 14, 12, 18), ('battle', 24, 48, 18, 48)])
        self.assertEqual({f['tick']: f['sample_reason'] for f in frames},
                         {0: 'opening', 12: 'event_before:age_up', 18: 'event_after:age_up+event_before:battle',
                          48: 'event_after:battle'})
        self.assertEqual(events[1]['lost_price'], {'1': 540})

    def test_a_skirmish_is_no_battle(self):
        w = self.world()
        a, b = w.spawn(1, 'knight', 20, 3), w.spawn(2, 'knight', 21, 3)
        run = Run(w).to(3, lambda: (w.kill(a), w.kill(b)))
        self.assertEqual(run.tap.finish()[1], [])

    def test_the_final_state_is_never_a_frame(self):
        w = self.world()
        run = Run(w).to(57).to(60, lambda: w.kill(self.other[0]), done=True)
        frames, events, missed = run.tap.finish()
        self.assertEqual([f['tick'] for f in frames], [0, 114])
        self.assertEqual([(e['event'], e['before_tick'], e['after_tick'], e['window']) for e in events],
                         [('town_center_lost', 114, None, [114, 120])])
        self.assertEqual(missed, [1])

    def test_a_forced_branch_keeps_only_its_continuation(self):
        w = self.world()
        run = Run(w).to(60).to(63, forced=True).to(120)
        frames = run.frames()
        self.assertEqual(list(frames), [120])
        self.assertEqual(value(frames[120], 'per_s_60.stock.food'), 0)  # its own past stays usable


class OutcomeTests(unittest.TestCase):
    def test_only_natural_endings_become_results(self):
        def judged(status, winners, reason):
            return outcome.outcomes(dict(status=status, winners=winners, reason=reason), [1, 2])
        self.assertEqual(judged('win', [2], 'conquest'), {1: ('loss', 'conquest'), 2: ('win', 'conquest')})
        self.assertEqual(judged('win', [1], 'resign')[2], ('loss', 'resign'))
        self.assertEqual(judged('draw', [], 'conquest')[1], ('draw', 'conquest'))
        for end, reason in ((('win', [1], 'score'), 'time_limit_score'), (('draw', [], 'score'), 'time_limit_score'),
                            (('draw', [], 'time'), 'time_limit_draw'), (('timeout', [], 'timeout'), 'time_limit'),
                            (('running', [], None), 'recording_truncated')):
            self.assertEqual(set(judged(*end).values()), {('unresolved', reason)})
        for end in (('win', [1], None), ('win', [1, 2], 'conquest'), ('win', [1], 'timeout'), ('draw', [1], 'conquest')):
            self.assertEqual(set(judged(*end).values()), {('invalid', 'terminal_unverified')})

    def test_the_engine_reason_wins_over_the_public_status(self):
        w = World()
        self.assertEqual(outcome.ending(w)['status'], 'running')
        w.outcome = dict(status='win', winners=[1])
        self.assertEqual(outcome.ending(w)['reason'], 'conquest')
        w.systems = NS(endgame=NS(reason='score'))
        self.assertEqual(outcome.ending(w)['reason'], 'score')


class PackageTests(Folder):
    def test_a_package_round_trips_and_repeats(self):
        a, b = game('a', family('train'), 'train'), game('b', family('dev'), 'dev')
        one, two = self.pack([a, b]), self.pack([b, a], 'again')
        for name in (package.MANIFEST, *package.FILES.values()):
            self.assertEqual((one/name).read_bytes(), (two/name).read_bytes())
        report = package.verify(one)
        self.assertEqual((report['matches'], report['families'], report['splits']), (2, 2, ['dev', 'train']))
        self.assertEqual(report['outcomes'], {'loss/conquest': 2, 'win/conquest': 2})
        frame = next(package.rows(one, 'frames', package.manifest(one)['files']['frames']))
        self.assertEqual(set(frame), schema.FRAME_KEYS)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            package.staging(one)
        with self.assertRaisesRegex(ValueError, 'same game twice'):
            package.compatible([one, two])

    def test_changed_bytes_and_resealed_rows_are_refused(self):
        folder = self.pack([game('a', family('train'), 'train')])
        path = folder/package.FILES['labels']
        path.chmod(0o644)
        path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()).replace(b'"loss"', b'"draw"')))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            package.verify(folder)
        manifest = folder/package.MANIFEST
        manifest.chmod(0o644)
        manifest.write_bytes(manifest.read_bytes().replace(b'"purpose":"data"', b'"purpose":"fixture"'))
        with self.assertRaisesRegex(ValueError, 'manifest digest'):
            package.manifest(folder)

    def test_bad_rows_never_reach_a_package(self):
        def broken(change, message):
            g = json.loads(encode(game('a', family('train'), 'train')))
            change(g)
            with self.assertRaisesRegex(ValueError, message):
                self.pack([g])
            self.assertEqual(list(self.root.iterdir()), [])
        row = lambda g: g['frames'][0]['players'][0]  # noqa: E731
        broken(lambda g: row(g)['values'].__setitem__(0, float('nan')), 'JSON|finite')
        broken(lambda g: row(g)['values'].pop(), 'shape')
        hidden = schema.FEATURE_NAMES.index('per_s_600.stock.food')
        broken(lambda g: row(g)['values'].__setitem__(hidden, 1.), 'behind its mask')
        broken(lambda g: g['frames'][0].update(outcome='win'), 'unknown frame field')
        broken(lambda g: g['frames'][0]['context'].update(seed=1), 'unknown context field')
        broken(lambda g: g['frames'][-1].update(tick=246), 'after the result')
        broken(lambda g: g['labels'][1].update(outcome='win'), 'contradictory')
        broken(lambda g: g['labels'].pop(), 'label for each player')
        trend = schema.FEATURE_NAMES.index('per_s_60.stock.food')
        broken(lambda g: row(g)['mask'].__setitem__(trend, 1), 'more past than')
        broken(lambda g: g['frames'][-1]['context']['players'][0].update(age=3), 'context changes')
        for frame in ('rules', 'policy'):
            def foreign(g):
                for f in g['frames']:
                    if frame == 'rules':
                        f['context']['rules']['fingerprint'] = '0'*64
                    else:
                        f['context']['players'][0]['controller']['version'] = '0'*64
            broken(foreign, dict(rules='other rules', policy='missing from the manifest')[frame])

    def test_one_opening_never_crosses_partitions(self):
        train, dev, test = (family(s) for s in ('train', 'dev', 'test'))
        first = game('a', train, 'train')
        # The mirror, the exchanged seats and a branch stay in the family. That is one opening.
        mirror = game('b', train, 'train', end='loss', intervened=True)
        self.assertEqual(package.verify(self.pack([first, mirror]))['families'], 1)
        other = first['match']['opening']
        cases = [(game('c', dev, 'dev', opening=other), 'one opening under two families'),
                 (game('c', train, 'dev'), 'partition mismatch'),
                 (game('c', dev, 'dev', seed=first['match']['seed']), 'leaks across families'),
                 (game('c', test, 'test'), 'mixed package'),
                 (game('c', dev, 'dev', source='diagnostic'), 'not simulator data'),
                 (game('c', dev, 'dev', source='synthetic'), 'fixture and real'),
                 (game('c', dev, 'dev', world=first['match']['world']), 'same played game twice'),
                 (game('c', dev, 'dev', recording=first['match']['recording']), 'same recording twice')]
        for i, (second, message) in enumerate(cases):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.pack([first, second], f'bad-{i}')
        one, two = self.pack([first], 'one'), self.pack([cases[0][0]], 'two')
        with self.assertRaisesRegex(ValueError, 'one opening under two families'):
            package.compatible([one, two])

    def test_extra_samples_do_not_add_weight(self):
        a, b, c = game('a', family('train'), 'train'), game('b', family('train'), 'train'), game('c', family('dev'), 'dev')
        a['frames'] = a['frames'][:1]
        m = package.manifest(self.pack([a, b, c]))
        mass = {}
        for r in m['matches']:
            mass.setdefault(r['family'], []).append(r['frame_weight']*r['frames'])
        self.assertEqual({k: sorted(v) for k, v in mass.items()},
                         {family('train'): [.5, .5], family('dev'): [1.]})


class TruthTests(Folder):
    """Labels are derived again from the ending the engine recorded."""
    def test_every_real_ending_is_kept(self):
        train = [family('train', i) for i in range(len(ENDINGS))]
        report = package.verify(self.pack([game(end, f, 'train', end=end) for end, f in zip(ENDINGS, train)]))
        self.assertEqual(report['outcomes'], {
            'win/conquest': 2, 'loss/conquest': 2, 'win/resign': 1, 'loss/resign': 1, 'draw/conquest': 2,
            'unresolved/time_limit': 2, 'unresolved/time_limit_score': 2, 'unresolved/time_limit_draw': 2,
            'unresolved/recording_truncated': 2})

    def refuse(self, end, change, message):
        g = json.loads(encode(game('a', family('train'), 'train', end=end)))
        change(g)
        with self.assertRaisesRegex(ValueError, message):
            self.pack([g])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_no_clock_ending_becomes_natural(self):
        def label(results, reason):
            def change(g):
                for row, result in zip(g['labels'], results):
                    row.update(outcome=result, reason=reason)
            return change
        for end in (*CLOCKED, 'running'):
            for results in (('win', 'loss'), ('loss', 'win'), ('draw', 'draw')):
                with self.subTest(end, results=results):
                    self.refuse(end, label(results, 'conquest'), 'contradictory label')
        for end, results in (('win', ('loss', 'win')), ('win', ('draw', 'draw')), ('draw', ('win', 'loss'))):
            self.refuse(end, label(results, 'conquest'), 'contradictory label')
        self.refuse('win', label(('unresolved',)*2, 'time_limit'), 'contradictory label')
        self.refuse('win', label(('win', 'loss'), 'resign'), 'contradictory label')
        self.refuse('win', label(('invalid',)*2, 'terminal_unverified'), 'contradictory label')

    def test_evidence_belongs_to_the_recorded_match(self):
        def evidence(**values):
            return lambda g: [row['evidence'].update(values) for row in g['labels']]
        for key in ('session', 'world'):
            self.refuse('timeout', evidence(**{key: '0'*64}), 'another recording')
            self.refuse('timeout', lambda g: g['match'].update({key: '0'*64}), 'another recording')
        self.refuse('win', lambda g: g['labels'][0]['evidence'].update(winners=[2]), 'contradictory label evidence')
        self.refuse('win', evidence(winners=[3]), 'invalid engine ending')
        self.refuse('win', evidence(note='x'), 'contradictory label evidence')
        self.refuse('win', lambda g: [row.update(end_tick=250) for row in g['labels']], 'another tick')
        self.refuse('win', lambda g: g['match'].update(end_tick=250), 'another tick')
        self.refuse('win', lambda g: g['match'].update(engine='0'*64), 'another engine build')

    def test_the_clock_agrees_with_the_rules(self):
        def rules(**values):
            return lambda g: [f['context']['rules'].update(values) for f in g['frames']]
        self.refuse('timeout', rules(limit_s=2000.), 'contradicts the match rules')
        self.refuse('timeout', rules(at_time_limit='score'), 'contradicts the match rules')
        self.refuse('win', rules(limit_s=100.), 'outlives')
        self.refuse('win', rules(victory='last_standing'), 'contradicts the match rules')
        self.refuse('running', rules(limit_s=123.), 'has an ending')


class ManifestTests(Folder):
    def test_only_the_registered_contract_is_accepted(self):
        folder = self.pack([game('a', family('train'), 'train')])
        original = json.loads((folder/package.MANIFEST).read_bytes())

        def refuse(message, change):
            m = json.loads(encode(original))
            change(m)
            body = {k: v for k, v in m.items() if k != 'package'}
            (folder/package.MANIFEST).chmod(0o644)
            (folder/package.MANIFEST).write_bytes(encode(dict(body, package=digest(body))))
            with self.assertRaisesRegex(ValueError, message):
                package.manifest(folder)
        refuse('registered schema', lambda m: m['feature_names'].__setitem__(5, 'collector.status_code'))
        refuse('registered schema', lambda m: m['feature_names'].append('collector.status_code'))
        refuse('registered schema', lambda m: m['feature_names'].reverse())
        refuse('registered schema', lambda m: m['grid_channels'].reverse())
        refuse('registered schema', lambda m: m['feature_units'].update({'stock.food': 'hp'}))
        refuse('unregistered feature schema', lambda m: m.update(feature_schema='aoe2.referee.features.v1/'+'0'*64))
        refuse('unknown package schema', lambda m: m.update(schema='aoe2.referee.unknown'))
        refuse('another engine', lambda m: m.update(schema='aoe2.referee.v4'))
        refuse('another engine', lambda m: m.update(schema='aoe2.referee.v2'))      # v2 is another engine
        refuse('input schema', lambda m: m.update(input_schema='other'))
        refuse('input schema', lambda m: m.update(grid_layout=['channel', 'column_x', 'row_y']))
        refuse('unknown manifest field', lambda m: m.update(collector=1))
        for key in ('revision', 'tree', 'kernel'):
            refuse('another engine', lambda m: m['engine'].update({key: '0'*40}))
        refuse('another engine', lambda m: m['engine'].update(note='x'))
        refuse('another engine', lambda m: m['engine'].pop('build'))
        refuse('engine build', lambda m: m['engine'].update(build='0'*64))
        refuse('other rules', lambda m: m['rule'].update(fingerprint='0'*64))
        refuse('unknown producer', lambda m: m['producer'].update(module='collector'))
        refuse('invalid controller', lambda m: m['controller']['versions'][0].update(type='unknown'))
        refuse('invalid match record', lambda m: m['matches'][0].update(status_code=1))
        refuse('fixture and real', lambda m: m.update(purpose='fixture'))


def schedule_of(*games):
    """The frozen sealed schedule of these hand-written games, one task each."""
    rows = []
    for g in games:
        m = g['match']
        job = dict(seed=m['seed'], family=m['family'], salt=SALT, reverse=False)
        rows.append(dict(task=digest(job), job=job, expected=dict(job)))
    return dict(schema=tasks.SCHEDULE, salt=SALT, jobs=rows, games=len(rows))


class SealTests(Folder):
    """The registry's own rules. The permit is written as the host does, only the host's answer is a stand-in.

    test_referee_sealed_host covers the real permit, host root, recordings and selection together.
    """
    def setUp(self):
        super().setUp()
        self.finished = {}
        self.enterContext(patch.object(sealed_host, 'finished', lambda permit, body, plan: self.finished[permit]))

    def permit(self, study, fields):
        """The request with the permit of its selection, whose host has finished exactly these games."""
        body = {k: fields[k] for k in registry.SELECTED}
        each, owner = dict(map(tuple, fields['tasks'])), {r: f for f, r in fields['games']}
        body.update(schema=registry.PERMIT, registry=study.id, schedule=fields['proof']['schedule'],
                    tasks=sorted(each.values()), host=digest(['host', fields['proof']]), root='/absent',
                    **{k: 'unit' for k in ('version', 'engine', 'pool', 'settings', 'approval')})
        holder = digest(body)
        study._claim({('sealed-schedule', body['schedule']), ('sealed-host', body['host']),
                      *(('sealed-opening', f) for f in owner.values())}, holder)
        registry.publish(study.permit_path(holder), body)
        self.finished[holder] = {t: (owner[r], r) for r, t in each.items()}
        return dict(fields, permit=holder)

    def pack_sealed(self, study, name='sealed', games=None, **meta):
        games = games or [game('t', family('test'), 'test')]
        return self.pack(games, name, seal=study.id, **meta)

    def request(self, m, **changes):
        games = registry.games(m)
        return dict(dict(study=digest('study'), selection=digest('selection'), selected='linear-snapshot',
                         package=digest('open'), synthetic=False, salt=SALT, games=games,
                         tasks=sorted([r, digest(['task', r])] for _, r in games),
                         proof={k: digest(k) for k in ('study', 'collection', 'schedule')}), **changes)

    def test_a_real_receipt_names_the_frozen_proof_and_one_task_per_game(self):
        study = registry.create(self.root/'registry')
        m = dict(matches=[game('t', family('test'), 'test')['match'], game('u', family('test', 1), 'test')['match']])
        good = self.request(m)
        (a, x), (b, y) = good['tasks']
        with self.assertRaisesRegex(ValueError, 'without its recording permit'):
            study.authorize(**good)
        for change in (dict(proof=None), dict(tasks=None), dict(proof=dict(good['proof'], schedule=None)),
                       dict(proof={k: v for k, v in good['proof'].items() if k != 'collection'}),
                       dict(tasks=[[a, x]]), dict(tasks=[[a, x], [b, x]]), dict(tasks=[[a, x], ['0'*64, y]]),
                       dict(synthetic=True)):
            with self.assertRaisesRegex(ValueError, 'without its frozen schedule'):
                study.authorize(**dict(good, **change))
        with self.assertRaisesRegex(ValueError, 'no_recording_permit'):
            study.authorize(**dict(good, permit='0'*64))
        self.assertFalse((study.root/'claims').exists())
        good = self.permit(study, good)
        before = {p: p.read_bytes() for p in study.root.rglob('*') if p.is_file()}
        changes = [(dict(proof=dict(good['proof'], schedule=digest('another'))), 'no_recording_permit'),
                   (dict(permit='0'*64), 'permit_of_another_selection'),
                   (dict(tasks=[[a, y], [b, x]]), 'not_the_recordings_of_the_host'),
                   (dict(tasks=[[a, x], [b, digest('unplanned')]]), 'permit_of_other_games'),
                   (dict(games=[g for g in good['games'] if g[1] == a], tasks=[[a, x]]), 'permit_of_other_games'),
                   *((dict({k: digest('another')}), 'permit_of_another_selection')
                     for k in ('study', 'selection', 'selected', 'package', 'salt')),
                   (dict(proof=dict(good['proof'], collection=digest('another'))), 'permit_of_another_selection')]

        def refused():
            for change, reason in changes:
                with self.assertRaisesRegex(ValueError, reason):
                    study.authorize(**dict(good, **change))
        refused()
        # Invented games cannot take an opening that a permit reserves either.
        with self.assertRaisesRegex(ValueError, 'reserved_by_a_recording_permit'):
            study.authorize(**dict(good, synthetic=True, proof=None, tasks=None, permit=None))
        self.assertEqual({p: p.read_bytes() for p in study.root.rglob('*') if p.is_file()}, before)
        receipt = study.authorize(**good)
        refused()
        self.assertEqual(study.issued(good['games']), receipt)

    def test_an_older_receipt_opens_nothing_and_says_why(self):
        study = registry.create(self.root/'registry')
        one = game('t', family('test'), 'test')
        old = {k: v for k, v in self.request(dict(matches=[one['match']])).items() if k not in ('proof', 'tasks')}
        old.update(schema='aoe2.referee.holdout.v2', registry=study.id)
        registry.publish(study._receipt_path(old), old)
        study._claim({('recording', one['match']['recording'])}, digest(old))
        new = self.permit(study, self.request(dict(matches=[one['match']])))
        before = {p: p.read_bytes() for p in study.root.rglob('*') if p.is_file()}
        plan = schedule_of(one)
        raw = dict(schema=replay.REQUEST, salt=SALT, fixture=False, seal=study.id, schedule=plan, items=[dict(
            recording='absent.json', sha256=one['match']['recording'], family=one['match']['family'], task=plan['jobs'][0]['task'])])
        report = replay.export('engine', raw, self.root/'out', base=self.root, registry=study.root)
        self.assertEqual((report['status'], report['reason']), ('BLOCKED', 'older_receipt_without_frozen_schedule'))
        with self.assertRaisesRegex(ValueError, 'already spent'):
            study.authorize(**new)
        self.assertEqual({p: p.read_bytes() for p in study.root.rglob('*') if p.is_file()}, before)

    def test_open_and_sealed_games_never_share_a_package(self):
        study = registry.create(self.root/'registry')
        train, test = game('a', family('train'), 'train'), game('t', family('test'), 'test')
        for games, seal, message in (([train, test], study.id, 'mixed'), ([train, test], None, 'mixed'),
                                     ([test], None, 'without its registry'), ([train], study.id, 'invalid seal'),
                                     ([test], 'x', 'invalid seal')):
            with self.assertRaisesRegex(ValueError, message):
                self.pack(games, 'bad', seal=seal)
        sealed_folder, opened = self.pack_sealed(study), self.pack([train], 'open')
        with patch.object(gzip, 'open', side_effect=AssertionError('rows opened')):
            self.assertEqual(package.compatible([opened, sealed_folder])['matches'], 2)
            with self.assertRaisesRegex(ValueError, 'stay closed'):
                package.verify(sealed_folder)
            with self.assertRaisesRegex(ValueError, 'staging'):
                package.verify(sealed_folder, staged=True)

    def test_a_sealed_summary_names_no_result(self):
        study = registry.create(self.root/'registry')
        stage = package.staging(self.root/'x')
        summary = package.write(stage, [game('t', family('test'), 'test')], **META, seal=study.id)
        self.assertNotIn('outcomes', summary)
        self.assertEqual(summary['seal'], study.id)

    def test_one_selection_spends_the_games_for_good(self):
        study = registry.create(self.root/'registry')
        m = package.manifest(self.pack_sealed(study))
        with self.assertRaisesRegex(ValueError, 'no holdout authorization'):
            study.open(m, study.receipt(**self.request(m, permit='0'*64)))
        good = self.permit(study, self.request(m))
        receipt = study.authorize(**good)
        again = registry.Registry(self.root/'registry')
        self.assertEqual(again.authorize(**good), receipt)
        again.open(m, receipt), again.open(m, receipt)
        for change in (dict(selection=digest('other')), dict(study=digest('other')), dict(package=digest('other'))):
            with self.assertRaisesRegex(ValueError, 'permit_of_another_selection'):
                again.authorize(**dict(good, **change))
        self.assertIsNone(again.result(receipt))
        self.assertEqual(again.settle(receipt, dict(score=1)), dict(score=1))
        self.assertEqual(registry.Registry(self.root/'registry').result(receipt), dict(score=1))
        with self.assertRaisesRegex(ValueError, 'another result'):
            again.settle(receipt, dict(score=2))

    def test_repacked_or_renamed_games_stay_spent(self):
        study = registry.create(self.root/'registry')
        one, two = game('t', family('test'), 'test'), game('u', family('test', 1), 'test')
        m = package.manifest(self.pack_sealed(study, games=[one, two]))
        good = self.permit(study, self.request(m))
        receipt = study.authorize(**good)
        study.open(m, receipt)
        part = package.manifest(self.pack_sealed(study, 'part', games=[one]))
        with self.assertRaisesRegex(ValueError, 'permit_of_other_games'):
            study.authorize(**self.request(part, permit=good['permit']))
        with self.assertRaisesRegex(ValueError, 'already spent.*sealed-opening'):      # nor under another schedule
            self.permit(study, self.request(part, proof={k: digest(['part', k]) for k in good['proof']}))
        with self.assertRaisesRegex(ValueError, 'other sealed games'):
            study.open(part, receipt)
        # The same played world under a new recording digest and family.
        renamed = json.loads(encode(game('v', family('test', 2), 'test')))
        renamed['match']['world'] = one['match']['world']
        for row in renamed['labels']:
            row['evidence']['world'] = one['match']['world']
        other = package.manifest(self.pack_sealed(study, 'renamed', games=[renamed]))
        fresh = study.authorize(**self.permit(study, self.request(other, selection=digest('other'), proof={
            k: digest(['other', k]) for k in ('study', 'collection', 'schedule')})))
        with self.assertRaisesRegex(ValueError, 'already spent.*world'):
            study.open(other, fresh)
        # A second export with other frames is another package.
        two['frames'] = two['frames'][:1]
        changed = package.manifest(self.pack_sealed(study, 'changed', games=[one, two]))
        with self.assertRaisesRegex(ValueError, 'already spent'):
            study.open(changed, receipt)

    def test_a_new_moved_or_copied_registry_opens_nothing(self):
        study = registry.create(self.root/'registry')
        m = package.manifest(self.pack_sealed(study))
        study.authorize(**self.permit(study, self.request(m)))
        other = registry.create(self.root/'other')
        with self.assertRaisesRegex(ValueError, 'another study registry'):
            other.open(m, other.authorize(**self.permit(other, self.request(m))))
        shutil.copytree(study.root, self.root/'copy')
        with self.assertRaisesRegex(ValueError, 'copied or moved'):
            registry.Registry(self.root/'copy')
        with self.assertRaisesRegex(ValueError, 'create one first'):
            registry.Registry(self.root/'none')
        with self.assertRaises(FileExistsError):
            registry.create(study.root)

    def test_real_test_games_are_exported_only_for_a_receipt(self):
        study = registry.create(self.root/'registry')
        one, two = game('t', family('test'), 'test'), game('u', family('test', 1), 'test')

        def raw(*games, **changes):
            plan = schedule_of(*games)
            return dict(dict(schema=replay.REQUEST, salt=SALT, fixture=False, seal=study.id, schedule=plan, items=[
                dict(recording=g['match']['recording']+'.json', sha256=g['match']['recording'],
                     family=g['match']['family'], task=row['task']) for g, row in zip(games, plan['jobs'])]), **changes)

        def planned(*games):
            plan = schedule_of(*games)
            return dict(proof=dict(study=digest('s'), collection=digest('c'), schedule=digest(plan)), tasks=sorted(
                [g['match']['recording'], row['task']] for g, row in zip(games, plan['jobs'])))

        def worker(engine, job, *, timeout, version):
            return dict(summary=package.write(job['folder'], [one], **META, seal=job['request']['seal']))

        def attempt(request, root=study.root):
            with patch.object(replay, 'isolated', side_effect=worker) as started:
                report = replay.export('engine', request, self.root/'out', base=self.root, registry=root)
            return report['status'], report.get('reason'), started.called
        closed = ('BLOCKED', 'sealed_test_partition', False)
        self.assertEqual(attempt(raw(one)), closed)
        self.assertEqual(attempt(raw(one), None), closed)
        good = self.permit(study, self.request(dict(matches=[one['match']]), **planned(one)))
        self.assertEqual(attempt(raw(one)), closed)     # a permit alone opens nothing
        study.authorize(**good)
        # Without its schedule, or with another one for the same games, the request stays closed.
        bare = raw(one)
        bare.pop('schedule'), bare['items'][0].pop('task')
        self.assertEqual(attempt(bare), closed)
        self.assertEqual(attempt(raw(one, schedule=dict(schedule_of(one), seeds=[1]))), closed)
        self.assertEqual(attempt(raw(one, two)), closed)
        self.assertEqual(attempt(raw(two)), closed)
        self.assertEqual(attempt(raw(one, seal='0'*64)), closed)
        self.assertEqual(attempt(raw(one), self.root/'none')[:2], ('BLOCKED', 'invalid_study_registry'))
        self.assertEqual(attempt(raw(game('a', family('train'), 'train')))[1], 'open_family_in_sealed_request')
        self.assertEqual(attempt(raw(one)), ('EXPORTED', None, True))
        # A rehearsal receipt on invented data opens no real game.
        study.authorize(**self.request(dict(matches=[two['match']]), synthetic=True, proof=None, tasks=None))
        shutil.rmtree(self.root/'out')
        self.assertEqual(attempt(raw(two)), closed)


class RequestTests(Folder):
    def raw(self, fam, **item):
        return dict(schema=replay.REQUEST, salt=SALT, fixture=False,
                    items=[dict(dict(recording='game.json', sha256='0'*64, family=fam), **item)])

    def test_a_sealed_family_is_refused_before_any_file_access(self):
        with patch.object(Path, 'open', side_effect=AssertionError('opened')), \
                patch.object(Path, 'is_file', side_effect=AssertionError('looked')), \
                patch.object(replay, 'isolated', side_effect=AssertionError('started')):
            report = replay.export('engine', self.raw(family('test')), self.root/'out', base=self.root)
        self.assertEqual((report['status'], report['reason']), ('BLOCKED', 'sealed_test_partition'))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_a_refusal_leaves_nothing_behind(self):
        refusal = replay.Refused('item_0/replay_diverged', 'MISMATCH')
        for effect in (refusal, lambda *a, **k: dict(summary={}, events={})):
            with patch.object(replay, 'isolated', side_effect=effect):
                report = replay.export('engine', self.raw(family('train')), self.root/'out', base=self.root)
            self.assertNotEqual(report['status'], 'EXPORTED')
            self.assertEqual(list(self.root.iterdir()), [])

    def test_the_parent_publishes_only_what_it_verified(self):
        def worker(engine, job, *, timeout, version):
            return dict(summary=package.write(job['folder'], [game('a', family('train'), 'train')], **META), events={})
        with patch.object(replay, 'isolated', side_effect=worker):
            report = replay.export('engine', self.raw(family('train')), self.root/'out', base=self.root)
        self.assertEqual(report['status'], 'EXPORTED', report)
        self.assertEqual(package.verify(self.root/'out')['matches'], 1)
        self.assertEqual([p.name for p in self.root.iterdir()], ['out'])

    def test_recordings_are_matched_by_digest(self):
        snapshot = sealed(dict(x=1))
        (self.root/'a.json').write_bytes(encode(snapshot))
        (self.root/'b.json.gz').write_bytes(gzip.compress(encode(sealed(dict(snapshot=snapshot, jobs=[])))))
        for name in ('a.json', 'b.json.gz'):
            self.assertEqual(replay.load(self.root/name, snapshot['sha256']), snapshot)
            with self.assertRaisesRegex(replay.Refused, 'digest_mismatch'):
                replay.load(self.root/name, '0'*64)
        with self.assertRaisesRegex(replay.Refused, 'recording_missing'):
            replay.load(self.root/'c.json', '0'*64)

    def test_unsupported_or_foreign_recordings_are_named(self):
        fam = family('train')

        def body(mode='match', config=None, seed=5, **changes):
            spec = dict(mode=mode, config=config or dict(terrain='open'), seed=seed)
            return dict(dict(specification=json.dumps(spec), family=fam, salt=SALT, engine='e', source='sim',
                             players={'1': dict(kind='base'), '2': dict(kind='hold')}), **changes)

        def refuse(reason, raw, fixture=False):
            with self.assertRaises(replay.Refused) as caught:
                replay.supported(raw, family=fam, salt=SALT, engine='e', fixture=fixture)
            self.assertEqual(caught.exception.reason, reason)
        replay.supported(body(), family=fam, salt=SALT, engine='e', fixture=False)
        replay.supported(body('scenario', source='synthetic'), family=fam, salt=SALT, engine='e', fixture=True)
        refuse('family_or_salt_mismatch', body(family='opening-x'))
        refuse('reserved_opening', body(seed=807001))
        refuse('original_engine_required', body(engine='sim-main'))
        for source in ('synthetic', 'diagnostic'):
            refuse('wrong_source', body(source=source))
        refuse('diagnostic_controller', body(players={'1': dict(kind='base', diagnostic=True), '2': dict(kind='hold')}))
        refuse('two_players_required', body(players={str(k): dict(kind='hold') for k in range(1, 4)}))
        refuse('land_map_required', body(config=dict(terrain='coast')))
        refuse('public_match_required', body('scenario'))
        refuse('public_match_required', body('arena', source='synthetic'), fixture=True)
        refuse('controller_binding_required', body(players={'1': dict(kind='network', sha256='a'), '2': dict(kind='hold')}))

    def test_the_world_itself_must_be_supported(self):
        def ready(**changes):
            w = World()
            for k, v in changes.items():
                setattr(w, k, v)
            return w

        def systems(wonder=None, **modules):
            return NS(modules=modules, endgame=NS(config=dict(wonder=wonder)))
        with patch.object(replay.bridge, 'PUBLIC_RULES', RULES.fingerprint):
            replay.check_world(ready())
            replay.check_world(ready(systems=systems(endgame=1, construction=1)))
            for reason, w in (('land_map_required', ready(grid=NS(rows=['..~']))),
                              ('two_opposing_players_required', World(order=(1, 2, 3))),
                              ('competitive_match_required', ready(victory='sandbox')),
                              ('complete_event_log_required', ready(trace=False)),
                              ('unsupported_match_system', ready(systems=systems(relations=1))),
                              ('unsupported_match_system', ready(systems=systems(wonder=dict(kinds=['x']))))):
                with self.subTest(reason), self.assertRaisesRegex(replay.Refused, reason):
                    replay.check_world(w)
        with self.assertRaisesRegex(replay.Refused, 'public_reference_rules_required'):
            replay.check_world(ready())

    def test_mirrors_and_exchanged_seats_share_one_opening(self):
        def start(one, two, flip, extra=0):
            w = World()

            def at(x):
                return 48-x if flip else x
            for k, x in ((one, 8), (two, 40)):
                w.spawn(k, 'tc', at(x), 12)
            w.spawn(one, 'knight', at(15.5), 3.5+extra)
            w.nodes[-1] = NS(kind='food', pos=(at(3.5), 10.5), amount=500, farm=0)
            return replay.opening(w)
        same = {start(1, 2, False), start(2, 1, False), start(1, 2, True), start(2, 1, True)}
        self.assertEqual(len(same), 1)
        self.assertNotIn(start(1, 2, False, extra=1), same)

    def test_policy_versions_ignore_only_the_sampling_stream(self):
        a = dict(kind='network', sha256='a', sample=True, stream=1)
        self.assertEqual(replay.controller_version(a, 'rush'), replay.controller_version(dict(a, stream=2), 'rush'))
        self.assertNotEqual(replay.controller_version(a, 'rush'), replay.controller_version(a, 'boom'))
        self.assertNotEqual(replay.controller_version(a, 'rush'), replay.controller_version(dict(a, sha256='b'), 'rush'))


class AcceptanceWiringTests(Folder):
    """acceptance.run with invented games in place of the engine. The real one runs on Dot."""
    def worker(self, engine, job, *, timeout, version):
        folder = Path(job['folder'])
        if job['task'] == 'record':
            facts = []
            for name, fixture, seed, _, _, expected in acceptance.plan(long=job['long']):
                fam = f'opening-{seed}'
                snapshot = sealed(dict(name=name, family=fam, source='synthetic' if fixture else 'sim', tape=[dict(frame='')]))
                (folder/f'{name}.json').write_bytes(encode(snapshot))
                facts.append(dict(name=name, fixture=fixture, family=fam, sha256=snapshot['sha256'], expected=expected,
                                  match_id=digest(name), end_tick=246,
                                  live={k: digest(self.rows(snapshot)[k]) for k in package.FILES}))
            return json.loads(encode(facts))     # as the real worker's reply
        body, results = job['request'], []
        for item in body['items']:
            snapshot = replay.load(item['recording'], item['sha256'])
            found = snapshot['body']
            for ok, reason in ((found['family'] == item['family'], 'family_or_salt_mismatch'),
                               (found['source'] == ('synthetic' if body['fixture'] else 'sim'), 'wrong_source'),
                               (found['tape'][0]['frame'] == '', 'replay_diverged')):
                if not ok:
                    raise replay.Refused(reason, 'MISMATCH')
            results.append(self.rows(snapshot))
        meta = dict(META, purpose='fixture' if body['fixture'] else 'data', salt=body['salt'], seal=body['seal'])
        summary = package.write(folder, results, **meta)
        return dict(summary=summary) if body['seal'] else dict(summary=summary, events={})

    def rows(self, snapshot):
        body = snapshot['body']
        name, fam = body['name'], body['family']
        end = {'raid': 'win', 'raid-mirror': 'loss', 'score': 'score', 'clock-draw': 'time',
               'sealed-raid': 'win'}.get(name, 'timeout')
        scene = name.removesuffix('-mirror') if 'raid' in name or 'short' in name else fam
        return game(name, fam, partition(fam, acceptance.SALT), end=end, source=body['source'], opening=digest(scene),
                    recording=snapshot['sha256'])

    def test_every_check_is_reached_and_the_sealed_scene_stays_closed(self):
        with patch.object(replay, 'isolated', side_effect=self.worker), \
                patch.object(acceptance, 'check_scenes'):
            report = acceptance.run(self.root/'engine', self.root/'run', long=True)
        self.assertEqual([c for c in report['checks'] if not c['ok']], [])
        self.assertEqual(report['status'], 'PASSED')
        names = [c['check'] for c in report['checks']]
        for name in ('sealed scene exported alone', 'sealed export repeats exactly', 'sealed rows stay closed',
                     'real test games need a receipt', 'sealed partition stays closed'):
            self.assertIn(name, names)
        self.assertNotIn('sealed-raid', json.dumps(report['games']))
        self.assertEqual({p.name for p in (self.root/'run').iterdir()} & {'data', 'fixture', 'sealed', 'registry'},
                         {'data', 'fixture', 'sealed', 'registry'})


class SeparationTests(unittest.TestCase):
    def test_no_player_menu_or_trainer_can_reach_the_referee(self):
        """Only the offline referee imports it, so hidden facts have no path into a seat's input."""
        own = {ROOT/'tools/referee_export.py', ROOT/'tools/referee_value.py', ROOT/'tools/referee_sealed_host.py',
               *(ROOT/'training/referee_value').glob('*.py'),
               # Prints the referee's own readiness beside the seats' and plans its sealed openings.
               # test_open_study checks that a seat fit gets nothing but the names of its heads.
               ROOT/'tools/loop_open_study.py'}
        # Exact offline imports only. A new import in any of these files still fails.
        offline = {
            'tools/loop_open_transfer.py': {'from training.referee_data import collection, joint, package'},
            'training/open_parallel/source.py': {
                "self.seats = import_module('training.referee_data.seats')",
                "self.tasks = import_module('training.referee_data.tasks')"},
            'tools/loop_open_migrate.py': {'from training.referee_data import collection, schema'},
            **{name: {'from training.referee_data import schema'} for name in (
                'tools/loop_open_compare.py', 'training/open_data/migration.py', 'training/open_data/proofs.py')}}
        found = []
        for folder in ('training', 'tools', 'candidates', 'experiments'):
            for path in (ROOT/folder).rglob('*.py'):
                if path in own or ROOT/'training/referee_data' in path.parents:
                    continue
                source = path.read_text(encoding='utf8', errors='replace')
                imports = {line.strip() for line in source.splitlines()
                           if 'referee_data' in line or 'referee_export' in line}
                if imports - offline.get(path.relative_to(ROOT).as_posix(), set()):
                    found.append(str(path.relative_to(ROOT)))
        self.assertEqual(found, [])

    def test_the_export_has_no_learning_dependency(self):
        for path in (ROOT/'training/referee_data').glob('*.py'):
            names = set()
            for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
                if isinstance(node, ast.Import):
                    names |= {a.name for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    names |= {f'{node.module or ""}.{a.name}' for a in node.names}
            self.assertFalse([n for n in names if n.split('.')[0] in ('torch', 'numpy')
                              or 'learner' in n or 'rewards' in n], path.name)

    def test_the_acceptance_plan_covers_public_and_scene_games(self):
        rows = acceptance.plan(long=True)
        self.assertEqual({r[0] for r in rows if not r[1]}, {'short', 'short-mirror', 'long'})
        for name, fixture, seed, options, players, expected in rows:
            self.assertEqual(partition(f'opening-{seed}', acceptance.SALT) == schema.SEALED, name == 'sealed-raid')
            self.assertEqual((options['mode'] == 'scenario', len(players)), (fixture, 2))


if __name__ == '__main__':
    unittest.main()
