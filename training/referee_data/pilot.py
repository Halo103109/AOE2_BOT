"""Two small public studies, recorded for real and collected with interruptions. Run it on Dot only.

`single` names its one known opponent in advance, so that all its games differ. It shows the whole
path. `repeated` is the first pilot, unchanged: its two known opponents play the same game for four
minutes. It must stay visible as 24 planned games with 12 histories, and must never be published.

record() runs inside the isolated worker and steps the simulator through each study's own reference
stage: recorded games, value, imitation and Q data. run() then collects the same parent games for the
referee and damages copies of the result. Four-minute games end on the clock, so this proves the path
and supplies no supervision.

`joint` is the same single study for profile v2, on AOE2_sim a4d23fc2 and with written-out rules and
openings in their authored key order. Its first training game is also played again by the official
replay with every Q fork, before the referee reads the very same recording.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

from training.loop import archive
from training.loop.protocol import digest, encode, load, require, sealed

from . import batches, collection, package, replay, schema, tasks

FAMILIES = 2
BATCH = 5
# Frozen before any recording. Opponents are never chosen by looking at which games came out different.
PLANS = dict(single=dict(name='referee-pilot-single', salt='referee-pilot-single-v1', first_seed=9600, known=['pressure']),
             repeated=dict(name='referee-pilot', salt='referee-pilot-v1', first_seed=9400))
JOINT = dict(joint=dict(name='referee-pilot-joint', salt='referee-pilot-joint-v1', first_seed=9800,
                        known=['pressure']))
STUDIES = dict(v1=PLANS, v2=JOINT)
# Real, legal games of another configuration, filed under a planned calibration game.
OTHER_STOCK = [740, 320, 200, 100]


def plan(which='single'):
    from training.loop import study
    p = study.load_plan()
    p.update({**PLANS, **JOINT}[which])
    if which in JOINT:
        pin = schema.PIN_V2
        p.update(engine=dict(pin), profile=dict(rules=pin['rules'], book=pin['openings']))
    p['cases'] = [dict(name='open-duel', lineup=['@', '?'], game=dict(
        teams=[1, 2], terrain='open', interval=3, hz=2, limit_s=240))]
    p['settings'].update(economy_s=120, probes=[60], alternatives=3)
    p['gate'].update(min_families=FAMILIES, draws=100)
    p['families'] = dict.fromkeys(p['families'], FAMILIES)
    p['policy'].update(updates=1, families_per_update=FAMILIES, dev_per_update=1)
    p['learner'].update(min_families=FAMILIES, device='cpu', width=8)
    return p


# --- worker, inside the isolated process ---

def _variant(folder, home, pool, **changes):
    """Play a planned calibration game with changed settings and store it as if it were the planned one."""
    from training.loop import games
    frozen = collection.Frozen.open(home)
    identity, job = next((p, j) for p, j in frozen.planned() if p['split'] == 'calibration')
    case = dict(job['case'], game=dict(job['case']['game'], **changes))
    result = games.play(pool, dict(job, case=case), **frozen.settings('calibration'))
    summary = dict(result['summary'], job=job, artifact=identity['key'],
                   recording=archive.write(folder/'recording.json.gz', result['inputs']))
    archive.write(folder/'evidence.json.gz', result['evidence'])
    archive.write(folder/'summary.json.gz', summary)


def written_out():
    """The public rules and openings as the engine writes them, not in sorted order."""
    from sim.match import openings
    from sim.rules import Rules
    out = dict(rules=Rules.load().export(), book=json.loads(json.dumps(openings())))
    require(all(json.dumps(v) != json.dumps(v, sort_keys=True) for v in out.values()), 'the profile is sorted already')
    return out


def _proved(run, frozen):
    """The official replay of the first training game from disk, with every Q fork."""
    from training.loop import proof
    root = run.home/'reference'/'train'
    summary = archive.read(root/'results.json.gz')[0]
    return proof.prove(root, frozen.pool(), summary, branches=True, options=proof.planned_options(run, 'train'))


def record(folder, build, *, version='v1'):
    """Play the open reference partitions of the studies, each stopped once after its first training opening."""
    from training.loop.experiment import Experiment
    from training.loop.study import Study
    out = {}
    for which in STUDIES[version]:
        frozen = Study(plan(which), **(written_out() if which in JOINT else {}))
        require(frozen.engine == build, 'the study runs on another build')
        seen = []
        run = Experiment(frozen, folder/which, progress=seen.append)
        first = len(run.preview()['games'])
        run.reference()
        out[which] = dict(home=str(run.home), first=first, played=sum(not r['cached'] for r in seen),
                          resumed=sum(r['cached'] for r in seen))
        if which in JOINT:
            out[which]['proof'] = _proved(run, frozen)
        if which != 'repeated':
            _variant(folder/'other-stock', run.home, frozen.pool(), stock=OTHER_STOCK)
            _variant(folder/'same-stock', run.home, frozen.pool(), stock=collection.Frozen.open(run.home).stock)
    return out


# --- damage to copies ---

def _tree(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


def _replace(path, body):
    path.chmod(0o644)
    path.unlink()
    archive.write(path, body) if path.name.endswith('.gz') else path.write_bytes(encode(body)+b'\n')


def _exchange(home, variant):
    """File another real game under the planned one, consistently, down to the results of its partition."""
    summary = archive.read(variant/'summary.json.gz')
    root = home/'reference'/'calibration'
    for path in variant.iterdir():
        shutil.copyfile(path, root/'games'/summary['artifact']/path.name)
    results = archive.read(root/'results.json.gz')
    _replace(root/'results.json.gz', [summary if s['artifact'] == summary['artifact'] else s for s in results])
    return summary['artifact']


def exchange_seats(home):
    """Give two mirrored games each other's seat recording, with every digest made to fit."""
    root = home/'reference'/'train'
    results = archive.read(root/'results.json.gz')
    pair = [s for s in results if s['job']['family'] == results[0]['job']['family']][:2]
    folders = [root/'games'/s['artifact'] for s in pair]
    data = [(f/'recording.json.gz').read_bytes() for f in folders]
    changed = {}
    for i, (s, f) in enumerate(zip(pair, folders)):
        (f/'recording.json.gz').chmod(0o644)
        (f/'recording.json.gz').write_bytes(data[1-i])
        changed[s['artifact']] = dict(s, recording=pair[1-i]['recording'])
        _replace(f/'summary.json.gz', changed[s['artifact']])
    _replace(root/'results.json.gz', [changed.get(s['artifact'], s) for s in results])
    return list(changed)


def relabel(folder):
    """Turn one unresolved game into a decided one, with counts and verdict calculated again."""
    ledger = load(folder/'ledger.json')
    next(r for r in ledger['rows'] if r['state'] == 'verified')['ending'] = ['decided', 'conquest']
    _replace(folder/'ledger.json', sealed(collection._seal(ledger)))


def other_request(folder):
    raw = json.loads((folder/'request.json').read_bytes())
    raw['items'][0]['sha256'] = '0'*64
    _replace(folder/'request.json', raw)


def cut_frames(folder):
    path = folder/'package'/package.FILES['frames']
    data = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(data[:len(data)//2])


DAMAGE = (('an unresolved game relabelled as decided', relabel, 'another ending'),
          ('another recording digest in the request', other_request, 'request differs'),
          ('truncated frames', cut_frames, 'digest mismatch'))


# --- parent ---

class Report:
    def __init__(self):
        self.checks = []

    def check(self, name, ok, detail=None):
        self.checks.append(dict(check=name, ok=bool(ok), **({} if detail is None else dict(detail=detail))))

    def refused(self, name, reason, act):
        try:
            act()
        except (replay.Refused, ValueError, OSError, EOFError) as exc:
            self.check(name, reason in str(exc), str(exc)[:300])
        else:
            self.check(name, False, 'accepted')


def _state(home, key):
    return next(r for r in collection.audit(home)['rows'] if r['key'] == key)


def _check_configurations(output, home, report):
    """The same seed, controllers and clock with another stock is another task. The written-out default is not."""
    for name, state in (('other-stock', 'invalid'), ('same-stock', 'recorded')):
        copy = output/f'{name}-study'/home.name
        shutil.copytree(home, copy)
        row = _state(copy, _exchange(copy, output/name))
        report.check(f'{name}: a real game of this configuration is {state}', row['state'] == state
                     and (state == 'recorded' or 'config.stock' in row['reason']), [row['state'], row['reason']])


def _check_proof(output, home, report):
    """Damage to copies of the finished collection, and to a copy of its recordings."""
    for i, (name, change, reason) in enumerate(DAMAGE):
        copy = output/f'damaged-{i}'
        shutil.copytree(output/'collected', copy)
        change(copy)
        report.refused(f'{name} is found without the recordings', reason, lambda: collection.confirm(copy))
    whole = collection.confirm(output/'collected', home)
    report.check('the proof covers package and recordings', whole['holds'] == [], whole['checked'])
    unread = collection.confirm(output/'collected')
    report.check('without the recordings the collection stays held', unread['holds'] == [collection.UNREAD], unread['holds'])
    row = next(r for r in whole['rows'] if r['split'] == 'calibration')
    for i, name in enumerate(('recording', 'evidence', 'summary')):
        copy = output/f'lost-{i}'/home.name
        shutil.copytree(home, copy)
        (copy/'reference'/'calibration'/'games'/row['key']/f'{name}.json.gz').unlink()
        report.refused(f'a lost {name} is found', 'sources do not support the ledger',
                       lambda: collection.confirm(output/'collected', copy))
        report.refused(f'a lost {name} stops a new collection', 'invalid-games/calibration', lambda: collection.collect(
            copy, output/'refused', engine=output/'no-engine', cache=output/'cache'))


def _check_sealed(home, report):
    """Public metadata only. No sealed game is recorded, named or opened."""
    frozen, first = collection.Frozen.open(home), collection.plan_sealed(home, FAMILIES)
    second = collection.plan_sealed(home, FAMILIES, after=max(first['seeds']))
    report.check('two legal sealed schedules share no opening and no identity',
                 not set(first['families']) & set(second['families']) and digest(first) != digest(second))
    rows = first['jobs']
    given = {r['task']: dict(recording=f'/absent/{r["task"]}', sha256=digest(r['task']), identity=digest(r['expected']))
             for r in rows}
    a, b = rows[0]['task'], rows[1]['task']
    swapped = dict(given, **{a: given[b], b: given[a]})
    for name, reason, act in (
            ('a repeated sealed task', 'repeats a task', lambda: collection.check_sealed_schedule(
                dict(first, jobs=[rows[0], rows[0], *rows[2:]]), frozen)),
            ('a sealed task under another name', 'wrong task', lambda: collection.check_sealed_schedule(
                dict(first, jobs=[dict(rows[0], task=b), dict(rows[1], task=a), *rows[2:]]), frozen)),
            ('two exchanged sealed recordings', 'sealed_identity_mismatch',
             lambda: collection.sealed_request(home, first, swapped, '0'*64)),
            ('a missing sealed recording', 'sealed_schedule_incomplete', lambda: collection.sealed_request(
                home, first, {k: v for k, v in given.items() if k != a}, '0'*64))):
        report.refused(name, reason, act)
    raw = collection.sealed_request(home, first, given, '0'*64)
    report.check('a complete sealed declaration names every task once',
                 {i['task'] for i in raw['items']} == set(tasks.scheduled(first)) and len(raw['items']) == len(rows))


def _check_repeated(output, made, options, report):
    """The first pilot must keep its whole denominator and stop, whatever the caller allows."""
    home = Path(made['home'])
    ledger = collection.audit(home)
    collection.save(output/'repeated-diagnosis.json', ledger)
    rows = ledger['rows']
    seen = [sum(c[k] for c in ledger['counts'].values()) for k in ('planned', 'recorded', 'histories')]
    report.check('repeated study: 24 planned games are 24 recordings of 12 histories', seen == [24, 24, 12], seen)
    pairs = {frozenset((r['key'], *r['twins'])) for r in rows}
    known = {r['key']: r for r in rows}
    report.check('repeated study: every game names the one it repeats', {r['state'] for r in rows} == {'repeated'}
                 and len(pairs) == 12 and all(len(p) == 2 and len({known[k]['opponent'] for k in p}) == 2 and len(
                     {(known[k]['family'], known[k]['reverse']) for k in p}) == 1 for p in pairs))
    report.check('repeated study: it is held in every partition',
                 ledger['holds'] == sorted(f'repeated-games/{s}' for s in schema.SPLITS), ledger['holds'])
    options = {k: v for k, v in options.items() if k != 'sealed_schedule'}
    report.refused('repeated study: no package', 'repeated-games',
                   lambda: collection.collect(home, output/'repeated-collected', **options))
    report.refused('repeated study: no partial package from half of it', 'no_usable_game',
                   lambda: collection.collect(home, output/'repeated-collected', partial=True, **options))


def _check_joint(engine, output, home, made, ledger, report, timeout):
    """One recorded parent serves the seats, their real Q forks and the referee, and nothing else passes for it."""
    facts, rows = made['proof'], {r['match']: r for r in ledger['rows']}
    row = rows.get(facts['match'])
    report.check('the official replay proves the parent and every Q fork', facts['branches'] and facts['forks'] > 0
                 and facts['probes'] > 0, facts)
    same = row is not None and row['seats']['q']['forks'] == facts['forks'] and (
        row['recording'], row['summary'], row['state']) == (facts['snapshot'], facts['summary'], 'verified')
    report.check('the referee read that same recording', same, row)
    report.check('a clock ending stays unresolved for both sides', all(
        r['ending'][0] == 'unresolved' and not r['seats']['natural']
        for r in ledger['rows'] if r['state'] == 'verified'))
    copy = output/'exchanged-seats'/home.name
    shutil.copytree(home, copy)
    keys = exchange_seats(copy)
    found = [_state(copy, k) for k in keys]
    report.check('exchanged seat recordings of two mirrors are refused', all(
        r['state'] == 'invalid' and 'of another game' in r['reason'] for r in found), [r['reason'] for r in found])
    report.refused('exchanged seat recordings contradict the proof', 'sources do not support the ledger',
                   lambda: collection.confirm(output/'collected', copy))
    raw = {k: v for k, v in collection.request(home, ledger).items() if k != 'version'}
    old = replay.export(engine, raw, output/'as-v1', base=home, timeout=timeout)
    report.check('the older profile does not accept this engine', old['status'] == 'BLOCKED'
                 and old['reason'] == 'verifier_revision_mismatch', old)


def run(engine, output, *, timeout=7200, version='v1'):
    """Record, stop, continue, compare, damage. PASSED only if every check held."""
    engine, output = Path(engine).absolute(), Path(output).absolute()
    require(not output.exists() and not replay.bridge._under(output, engine), 'need a new folder outside the engine')
    output.mkdir(parents=True)
    report = Report()
    check, refused = report.check, report.refused
    both = replay.isolated(engine, dict(task='pilot', folder=str(output)), timeout=timeout, version=version)
    made = both['single' if version == 'v1' else 'joint']
    home, cache = Path(made['home']), output/'cache'
    check('recording continued after a stop', made['resumed'] == made['first'] > 0, made)
    before = _tree(home.parent)
    hidden = collection.plan_sealed(home, FAMILIES)
    check('sealed schedule has known controllers only', not set(hidden['controllers']) & set(
        hidden['diagnostic']['controllers']), hidden['controllers'])
    options = dict(engine=engine, cache=cache, batch=BATCH, timeout=timeout, sealed_schedule=hidden)
    # The first batch passes the tiny limit. The next one must not start.
    refused('collection stops at its limit', 'cache_limit_reached',
            lambda: collection.collect(home, output/'collected', max_cache_bytes=1, **options))
    check('a stop publishes nothing', not (output/'collected').exists())
    kept = collection.audit(home, cache=batches.Cache(cache, version))
    done = sum(c['states']['verified'] for c in kept['counts'].values())
    check('finished games survive the stop', done == BATCH, done)
    result = collection.collect(home, output/'collected', **options)
    planned = sum(c['inside'] for c in result['counts'].values())
    check('only the rest was replayed', (result['budget']['reused'], result['budget']['replayed'])
          == (BATCH, planned-BATCH), result['budget'])
    check('every planned game is there', result['complete'], result['holds'])
    check('every planned game has its own history', all(
        c['histories'] == c['inside'] for c in result['counts'].values()), result['counts'])
    ledger = collection.confirm(output/'collected', home)
    whole = replay.export(engine, collection.request(home, ledger), output/'whole', base=home, timeout=timeout)
    check('one-piece export works', whole['status'] == 'EXPORTED', whole)
    if whole['status'] == 'EXPORTED':
        check('batches and one piece have the same bytes', all(
            (output/'whole'/n).read_bytes() == (output/'collected'/'package'/n).read_bytes()
            for n in (package.MANIFEST, *package.FILES.values())))
    again = collection.collect(home, output/'again', **options)
    check('a repeat replays nothing', again['budget']['replayed'] == 0 and again['summary'] == result['summary'])
    check('a repeat is the same proof', again['proof'] == result['proof'], again['proof'])
    check('the recorded study is unchanged', _tree(home.parent) == before)
    # The same rows in the study's own data: the parent game serves both and neither changes it.
    check('policy, value and Q data exist for the same games', all(
        ledger['heads'][k]['counts']['train'] is not None for k in ('value', 'clone', 'q')),
        {k: v['holds'] for k, v in ledger['heads'].items()})
    copy = output/'damaged'/home.name
    shutil.copytree(home, copy)
    lost = next(r for r in ledger['rows'] if r['state'] == 'verified')
    shutil.rmtree(copy/'reference'/lost['split']/'games'/lost['key'])
    refused('a deleted game stops the collection', 'missing-games/'+lost['split'],
            lambda: collection.collect(copy, output/'incomplete', **options))
    _check_configurations(output, home, report)
    _check_proof(output, home, report)
    _check_sealed(home, report)
    if version == 'v1':
        _check_repeated(output, both['repeated'], options, report)
    else:
        _check_joint(engine, output, home, made, ledger, report, timeout)
    return dict(status='PASSED' if all(c['ok'] for c in report.checks) else 'FAILED', checks=report.checks, report=result)
