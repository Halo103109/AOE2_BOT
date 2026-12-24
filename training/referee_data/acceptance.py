"""Real recordings for the acceptance run. This steps the simulator, so run it on Dot only.

record() runs inside the isolated worker. run() is the whole check: record public games and
small scenes, export them, compare the live measurement with the replayed one, export again
byte for byte, and confirm that damaged, relabelled or sealed input is refused.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

from training.loop.protocol import digest, encode, require, sealed
from training.loop.splits import partition

from . import package, registry, replay, schema

SALT = 'referee-export-acceptance-v1'
WIDTH = 48
GROWTH_S = 690
BASE, RULE, HOLD = dict(kind='base', scope='period'), dict(kind='fixed', scope='period'), dict(kind='hold')


def raid(home, guards=4):
    """Knights raze one nearly ruined town. home=1 is the mirrored game with the seats exchanged."""
    away = 3-home

    def at(x, y):
        return [WIDTH-x if home == 1 else x, y]
    units = [dict(label=k, owner=home, kind=k, pos=at(*xy), hp=10)
             for k, xy in (('town_center', (8, 12)), ('stable', (11.5, 15.5)), ('range', (11.5, 8.5)))]
    units += [dict(label=f'guard{i}', owner=home, kind='knight', pos=at(15.5, 10.5+i), hp=1) for i in range(guards)]
    units += [dict(label=f'raid{i}', owner=away, kind='knight', pos=at(35.5, 10.5+i)) for i in range(4)]
    return dict(schema='sim.scenario.v1', hz=2, limit_s=120, victory='conquest', map=['.'*WIDTH for _ in range(24)],
                units=units, slots=[dict(id=k, age=3) for k in (1, 2)],
                orders=[dict(owner=away, actor=f'raid{i}', verb='assault', point=at(13.5, 12)) for i in range(4)])


def growth(limit_s=GROWTH_S, tiebreak=None):
    """Seat 1 gathers and advances an age while seat 2 stands still. Only the clock ends it."""
    units = [dict(label='tc', owner=1, kind='town_center', pos=[8, 12]),
             dict(label='smith', owner=1, kind='smith', pos=[11.5, 15.5]),
             dict(label='tc2', owner=2, kind='town_center', pos=[40, 12]),
             dict(label='idle', owner=2, kind='villager', pos=[36.5, 12.5])]
    units += [dict(label=f'v{i}', owner=1, kind='villager', pos=[5.5, 9.5+i]) for i in range(5)]
    orders = [dict(owner=1, actor=f'v{i}', verb='gather', target='food' if i < 3 else 'wood') for i in range(5)]
    orders.append(dict(owner=1, actor='tc', verb='research', item='castle_age'))
    config = dict(schema='sim.scenario.v1', hz=2, limit_s=limit_s, victory='conquest',
                  map=['.'*WIDTH for _ in range(24)], units=units, orders=orders,
                  nodes=[dict(label='food', kind='food', pos=[3.5, 10.5], amount=5000),
                         dict(label='wood', kind='wood', pos=[3.5, 14.5], amount=5000)],
                  slots=[dict(id=1, age=2, stock=[900, 300, 300, 0]), dict(id=2, age=2)])
    if tiebreak:
        config['systems'] = dict(endgame=dict(victory='conquest', time=dict(limit_s=limit_s, tiebreak=tiebreak)))
    return config


def plan(*, long):
    """(name, fixture, seed, options, players, expected label of seat 1 or None)."""
    from training.loop import games
    seeds = games.allocate(9100, dict(train=3, dev=1, test=1), SALT)
    first, raids, economy = seeds['train']

    def match(limit_s, strategies, reverse=False):
        return dict(mode='match', reverse=reverse, config=dict(
            teams=[None, None], strategies=strategies, terrain='open', hz=2, limit_s=limit_s))

    def scene(config):
        return dict(mode='scenario', config=config, interval=1)
    clock = ('unresolved', 'time_limit')
    out = [('short', False, first, match(240, ['rush', 'balanced']), (BASE, RULE), clock),
           ('short-mirror', False, first, match(240, ['rush', 'balanced'], True), (BASE, RULE), clock),
           ('raid', True, raids, scene(raid(2)), (HOLD, HOLD), ('win', 'conquest')),
           ('raid-mirror', True, raids, scene(raid(1)), (HOLD, HOLD), ('loss', 'conquest')),
           ('growth', True, economy, scene(growth()), (HOLD, HOLD), clock),
           ('score', True, economy, scene(growth(90, 'score')), (HOLD, HOLD), ('unresolved', 'time_limit_score')),
           ('clock-draw', True, economy, scene(growth(90, 'draw')), (HOLD, HOLD), ('unresolved', 'time_limit_draw')),
           # A public scene that stands in for sealed games. Its ending is never reported.
           ('sealed-raid', True, seeds['test'][0], scene(raid(2, guards=3)), (HOLD, HOLD), None)]
    if long:
        out.append(('long', False, seeds['dev'][0], match(1800, ['rush', 'boom']), (BASE, BASE), None))
    return out


def record(folder, build, *, long):
    """Play every game once, measured live. The short ones are also played without the measurement."""
    from training.loop import games
    from training.loop.runner import Runner
    from .sampling import Tap
    facts = []
    for name, fixture, seed, options, players, expected in plan(long=long):
        setup = dict(options, players={k: deepcopy(c) for k, c in enumerate(players, 1)}, seed=seed,
                     family=games.family(seed), salt=SALT, engine=build, source='synthetic' if fixture else 'sim')
        tap = Tap()
        run = replay.recorder(tap)(**deepcopy(setup))
        while not run.session.done:
            run.step()
        snapshot = run.snapshot()
        if name != 'long':
            plain = Runner(**deepcopy(setup))
            while not plain.session.done:
                plain.step()
            # Same decisions, menus, controller memories and session with and without the referee.
            require(plain.snapshot() == snapshot, 'the measurement changed a game')
        (folder/f'{name}.json').write_bytes(encode(snapshot))
        live = replay.collect(run, tap, snapshot)
        facts.append(dict(name=name, fixture=fixture, sha256=snapshot['sha256'], family=run.family,
                          expected=expected, match_id=run.branch, end_tick=run.session.tick,
                          live={k: digest(live[k]) for k in package.FILES}))
    return facts


def _request(games, *, fixture, seal=None, version='v1'):
    return dict(schema=replay.REQUEST, salt=SALT, fixture=fixture, items=[
        dict(recording=f'{g["name"]}.json', sha256=g['sha256'], family=g['family']) for g in games],
        **({} if seal is None else dict(seal=seal)), **({} if version == 'v1' else dict(version=version)))


def _read(folder):
    """{match_id: {file: rows}} of a verified package."""
    m = package.manifest(folder)
    out = defaultdict(lambda: {k: [] for k in package.FILES})
    for name in package.FILES:
        for row in package.rows(folder, name, m['files'][name]):
            out[row['match_id']][name].append(row)
    return out


def _feature(frame, side, name):
    row = next(r for r in frame['players'] if r['side'] == side)
    i = schema.FEATURE_NAMES.index(name)
    return row['values'][i] if row['mask'][i] else None


def check_scenes(found, by_name, check):
    """What the small scenes must show. Everything here comes from executed steps."""
    raid_rows, long_rows = found[by_name['raid']['match_id']], found[by_name['growth']['match_id']]
    kinds = Counter(e['event'] for e in raid_rows['events'])
    check('raid events', kinds['battle'] >= 1 and kinds['town_center_lost'] == 1 and kinds['production_lost'] == 2,
          dict(kinds))
    check('no frame at the result', all(f['tick'] < raid_rows['labels'][0]['end_tick'] for f in raid_rows['frames']))
    frames = {f['tick']: f for f in long_rows['frames']}
    minutes = sorted(t for t, f in frames.items() if 'minute' in f['sample_reason'].split('+'))
    check('one frame per game minute', minutes == [120*k for k in range(1, GROWTH_S//60+1)], minutes)
    first, last = frames[0], frames[minutes[-1]]
    trends = [f'per_s_{w}.ledger.delivered.food' for w in schema.WINDOWS_S]
    check('no history at the start', all(_feature(first, 1, n) is None for n in trends))
    check('window starts empty', _feature(frames[120*9], 1, trends[2]) is None)
    check('long growth is measured', all((_feature(last, 1, n) or 0) > 0 for n in trends),
          [_feature(last, 1, n) for n in trends])
    ages = [e for e in long_rows['events'] if e['event'] == 'age_up']
    check('age event', len(ages) == 1 and ages[0]['side'] == 1 and ages[0]['kind'] == 'castle_age'
          and ages[0]['before_tick'] < ages[0]['first_tick'] <= ages[0]['after_tick'], ages)
    paid = _feature(last, 1, 'paid_for.age_up')
    stock = [_feature(last, 1, n) for n in ('stock.food', 'ledger.delivered.food', 'ledger.paid.food')]
    check('stock is explained by its sources', paid == 1000 and stock[0] == 900+stock[1]-stock[2], [paid, *stock])


def run(engine, output, *, long=False, timeout=7200, version='v1'):
    """Everything in one call. Returns a report whose status is PASSED only if every check held."""
    output = Path(output).absolute()
    require(not output.exists(), 'the output already exists')
    require(not replay.bridge._under(output, Path(engine).absolute()), 'output inside the engine')
    recordings = output/'recordings'
    recordings.mkdir(parents=True)
    checks = []

    def check(name, ok, detail=None):
        checks.append(dict(check=name, ok=bool(ok), **({} if detail is None else dict(detail=detail))))

    def export(name, raw):
        return replay.export(engine, raw, output/name, base=recordings, timeout=timeout)

    def wanted(games, **options):
        return _request(games, version=version, **options)
    recorded = replay.isolated(engine, dict(task='record', folder=str(recordings), long=long), timeout=timeout,
                               version=version)
    hidden = [g for g in recorded if partition(g['family'], SALT) == schema.SEALED]
    games = [g for g in recorded if g not in hidden]
    by_name = {g['name']: g for g in games}
    reports, found = {}, {}
    for name, fixture in (('data', False), ('fixture', True)):
        chosen = [g for g in games if g['fixture'] == fixture]
        reports[name] = export(name, wanted(chosen, fixture=fixture))
        again = export(name+'-again', wanted(chosen, fixture=fixture))
        ok = reports[name]['status'] == again['status'] == 'EXPORTED'
        check(f'{name} exported', ok, None if ok else [reports[name], again])
        if not ok:
            return dict(status='FAILED', checks=checks, reports=reports)
        check(f'{name} export repeats exactly',
              all((output/name/n).read_bytes() == (output/(name+'-again')/n).read_bytes()
                  for n in (package.MANIFEST, *package.FILES.values())))
        found.update(_read(output/name))
    for g in games:
        rows = found[g['match_id']]
        check(f'{g["name"]}: replay equals the live measurement',
              {k: digest(rows[k]) for k in package.FILES} == g['live'])
        label = next(r for r in rows['labels'] if r['perspective'] == 1)
        check(f'{g["name"]}: real ending', g['expected'] in (None, [label['outcome'], label['reason']]),
              [label['outcome'], label['reason'], label['end_tick']])
    openings = {r['match_id']: r['opening'] for name in ('data', 'fixture')
                for r in package.manifest(output/name)['matches']}
    for a, b in (('short', 'short-mirror'), ('raid', 'raid-mirror')):
        check(f'{a}: mirror has the same opening', openings[by_name[a]['match_id']] == openings[by_name[b]['match_id']])
    check_scenes(found, by_name, check)
    study = registry.create(output/'registry')
    request = wanted(hidden, fixture=True, seal=study.id)
    reports['sealed'], again = export('sealed', request), export('sealed-again', request)
    ok = reports['sealed']['status'] == again['status'] == 'EXPORTED'
    check('sealed scene exported alone', ok and package.manifest(output/'sealed')['seal'] == study.id
          and 'outcomes' not in reports['sealed']['summary'] and 'events' not in reports['sealed'], reports['sealed'])
    if not ok:
        return dict(status='FAILED', checks=checks, reports=reports)
    check('sealed export repeats exactly', package.manifest(output/'sealed') == package.manifest(output/'sealed-again'))
    try:
        package.verify(output/'sealed')
        check('sealed rows stay closed', False)
    except ValueError as exc:
        check('sealed rows stay closed', 'stay closed' in str(exc), str(exc))

    def refused(name, raw, reason):
        report = replay.export(engine, raw, output/'refused', base=recordings, timeout=timeout, registry=study.root)
        check(name, report['status'] != 'EXPORTED' and reason in report['reason'], report)
    one = [by_name['raid']]
    sealed_family = next(f'opening-{n}' for n in range(9100, 9999) if partition(f'opening-{n}', SALT) == 'test')
    # The sealed request names a file that does not exist. The refusal must come before any access.
    refused('sealed partition stays closed', dict(wanted(one, fixture=True), items=[
        dict(recording='absent.json', sha256='0'*64, family=sealed_family)]), 'sealed_test_partition')
    refused('real test games need a receipt', dict(wanted(one, fixture=False, seal=study.id), items=[
        dict(recording='absent.json', sha256='0'*64, family=sealed_family)]), 'sealed_test_partition')
    refused('wrong digest', dict(wanted(one, fixture=True), items=[
        dict(wanted(one, fixture=True)['items'][0], sha256='0'*64)]), 'recording_digest_mismatch')
    refused('relabelled family', dict(wanted(one, fixture=True), items=[
        dict(wanted(one, fixture=True)['items'][0], family=by_name['growth']['family'])]), 'family_or_salt_mismatch')
    refused('fixture is not data', wanted(one, fixture=False), 'wrong_source')
    body = json.loads((recordings/'raid.json').read_bytes())['body']
    body['tape'][0]['frame'] = '0'*64
    altered = sealed(body)
    (recordings/'altered.json').write_bytes(encode(altered))
    refused('resealed change', dict(wanted(one, fixture=True), items=[
        dict(recording='altered.json', sha256=altered['sha256'], family=by_name['raid']['family'])]), 'replay_diverged')
    return dict(status='PASSED' if all(c['ok'] for c in checks) else 'FAILED', checks=checks, reports=reports,
                games=[{k: g[k] for k in ('name', 'match_id', 'end_tick')} for g in games])
