"""Two small public studies, recorded for real and collected with interruptions. Run it on Dot only.

`single` names its one known opponent in advance, so that all its games differ. It shows the whole
path. `repeated` is the first pilot, unchanged: its two known opponents play the same game for four
minutes. It must stay visible as 24 planned games with 12 histories, and must never be published.

record() runs inside the isolated worker and steps the simulator through each study's own reference
stage: recorded games, value, imitation and Q data. run() then collects the same parent games for the
referee and damages copies of the result. Four-minute games end on the clock, so this proves the path
and supplies no supervision.

`joint` is the same single study for profiles v2 and v3, on AOE2_sim a4d23fc2 and with written-out rules and
openings in their authored key order. Its first training game is also played again by the official
replay with every Q fork, before the referee reads the very same recording. After a minute no seat of
it has a second legal action, so it legally has no fork at all and must say so.

`forks` is the positive control for Q. Both sides start with an archery range and the money to use it, so
the ordinary menu of the measured seat has real alternatives at once, in either seat. Every parent and
every fork is replayed and its payments are compared one by one. The games last six seconds and end on
the clock: the forks are real, and they must still give no comparison and no label.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil

from training.loop import archive, comparison
from training.loop.protocol import digest, encode, load, require, sealed

from . import batches, collection, package, replay, schema, tasks

FAMILIES = 2
BATCH = 5
# Frozen before any recording. Opponents are never chosen by looking at which games came out different.
PLANS = dict(single=dict(name='referee-pilot-single', salt='referee-pilot-single-v1', first_seed=9600, known=['pressure']),
             repeated=dict(name='referee-pilot', salt='referee-pilot-v1', first_seed=9400))
JOINT = dict(joint=dict(name='referee-pilot-joint', salt='referee-pilot-joint-v1', first_seed=9800,
                        known=['pressure']))
# Frozen before any recording as well. Two cases, because the measured seat is part of a case.
PREPARED = [['range', 8.5, -0.5], ['house', -4, 5]]     # a producer and room for what it trains
FORKS = dict(forks=dict(name='referee-pilot-forks', salt='referee-pilot-forks-v1', first_seed=10200, known=['pressure']))
FORKS_BOOK = '88e481a2de75653e152ec599e8dcd48e41eb31e5337e91fda99f11b5dd081ed8'    # digest of the public opening book with PREPARED
JOINED = {**JOINT, **FORKS}
STUDIES = dict(v1=PLANS, v2=JOINED, v3=JOINED, v4=JOINED)
FORKS_BOOK_V4 = '0f24be6979639b61c75621dad84b27734874516d5609c26fa145d0c2102c9776'
# Real, legal games of another configuration, filed under a planned calibration game.
OTHER_STOCK = [740, 320, 200, 100]


def plan(which='single', *, version='v3'):
    from training.loop import study
    p = study.load_plan()
    p.update({**PLANS, **JOINED}[which])
    if which in JOINED:
        pin = schema.PIN_V4 if version == 'v4' else schema.PIN_V2
        forks = FORKS_BOOK_V4 if version == 'v4' else FORKS_BOOK
        p.update(engine=dict(pin), profile=dict(rules=pin['rules'],
                                                book=forks if which in FORKS else pin['openings']))
    p['cases'] = [dict(name='open-duel', lineup=['@', '?'], game=dict(
        teams=[1, 2], terrain='open', interval=3, hz=2, limit_s=240))]
    p['settings'].update(economy_s=120, probes=[60], alternatives=3)
    if which in FORKS:
        game = dict(p['cases'][0]['game'], ages=[2, 2], stock=[1000, 1000, 1000, 500], limit_s=6)
        p['cases'] = [dict(name=f'range-seat-{lineup.index("@")+1}', lineup=lineup, game=game)
                      for lineup in (['@', '?'], ['?', '@'])]
        p['settings'].update(economy_s=6, probes=[0])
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


def written_out(which='joint'):
    """The public rules and openings as the engine writes them, not in sorted order."""
    from sim.match import openings
    from sim.rules import Rules
    out = dict(rules=Rules.load().export(), book=json.loads(json.dumps(openings())))
    if which in FORKS:
        out['book']['start'].extend(list(row) for row in PREPARED)
    require(all(json.dumps(v) != json.dumps(v, sort_keys=True) for v in out.values()), 'the profile is sorted already')
    return out


def _proved(run, frozen, splits=('train',), first=None):
    """The official replay of recorded games from disk, with every Q fork."""
    from training.loop import proof
    pool, out = frozen.pool(), []
    for split in splits:
        root, options = run.home/'reference'/split, proof.planned_options(run, split)
        out += [proof.prove(root, pool, s, branches=True, options=options)
                for s in archive.read(root/'results.json.gz')[:first]]
    return out


def record(folder, build, *, version='v1'):
    """Play the open reference partitions of the studies, each stopped once after its first training opening."""
    from training.loop.experiment import Experiment
    from training.loop.study import Study
    out = {}
    for which in STUDIES[version]:
        frozen = Study(plan(which, version=version), **(written_out(which) if which in JOINED else {}))
        require(frozen.engine == build, 'the study runs on another build')
        seen = []
        run = Experiment(frozen, folder/which, progress=seen.append)
        first = len(run.preview()['games'])
        run.reference()
        out[which] = dict(home=str(run.home), first=first, played=sum(not r['cached'] for r in seen),
                          resumed=sum(r['cached'] for r in seen))
        if which in JOINT:
            out[which]['proof'], = _proved(run, frozen, first=1)
        if which in FORKS:
            out[which]['proofs'] = _proved(run, frozen, ('train', 'dev'))
        if which in ('single', 'joint'):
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


def other_payment(home, key):
    """Let one arm of one fork claim another payment, with every digest of the files made to fit."""
    folder = next((home/'reference').glob(f'*/games/{key}'))
    summary, evidence, stored = (archive.read(folder/f'{n}.json.gz') for n in ('summary', 'evidence', 'recording'))
    for group in (evidence['branches'][0], stored['q'][0]):
        group[0]['execution']['turns'][0][2] = digest('another payment')
    _replace(folder/'evidence.json.gz', evidence)
    _replace(folder/'recording.json.gz', stored)
    _replace(folder/'summary.json.gz', dict(summary, evidence=digest(evidence), recording=digest(stored)))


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
    # Often there is none: a seat with one legal action cannot be forked. See _check_forks for the other case.
    report.check('the official replay proves the parent and every Q fork it has', facts['branches'] and row is not None
                 and (facts['probes'], facts['forks']) == tuple(row['seats']['q'][k] for k in ('starts', 'forks')), facts)
    found = [r['seats']['q'] for r in ledger['rows'] if r['split'] != 'calibration']
    report.check('a probe without a fork says why', all(sum(q['states'].values()) == q['probes'] == 1 and (
        q['forks'] > 1 if q['starts'] else set(q['states']) == {'no-alternative'}) for q in found), found)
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


def _forked(home, rows):
    """[(row, probe, its arms)] of every fork on disk."""
    out = []
    for row in rows:
        evidence = archive.read(home/'reference'/row['split']/'games'/row['key']/'evidence.json.gz')
        branched = [p for p in evidence['probes'] if p['status'] == 'branched']
        out += [(row, p, group) for p, group in zip(branched, evidence['branches'], strict=True)]
    return out


def _paid_apart(group):
    """Did two arms pay for different things in their very first turn, with nothing refused or refunded?"""
    turns = [r['execution']['turns'][0] for r in group]
    return len({t[2] for t in turns if not t[3]}) > 1


def _check_forks(output, made, options, report):
    """Real forks with real payments, in either seat, that the clock still turns into no comparison and no label."""
    home, check = Path(made['home']), report.check
    options = {k: v for k, v in options.items() if k != 'sealed_schedule'}
    before = _tree(home)
    result = collection.collect(home, output/'forks-collected', **options)
    ledger = collection.confirm(output/'forks-collected', home)
    check('forks: every planned game is there with its own history', result['complete'] and all(
        c['histories'] == c['inside'] for c in result['counts'].values()), result['counts'])
    parents = [r for r in ledger['rows'] if r['split'] != 'calibration']
    forks, seen = _forked(home, parents), {p['match']: p for p in made['proofs']}
    check('forks: every planned probe is a real fork, in both measured seats',
          len(forks) == len(parents) > 0 and all(len(g) > 1 for *_, g in forks)
          and {r['seat'] for r, *_ in forks} == {1, 2}, sum(len(g) for *_, g in forks))
    check('forks: the official replay proves every parent and every fork', set(seen) == {r['match'] for r in parents}
          and len(made['proofs']) == len(parents) and all(p['branches'] for p in seen.values())
          and all(seen[r['match']]['forks'] == len(g) for r, _, g in forks), len(seen))
    arms = [dict(seat=r['seat'], seed=r['seed'], reverse=r['reverse'], action=a['action'],
                 **{k: a['execution'][k] for k in ('accepted', 'rejected', 'charged')}) for r, _, g in forks for a in g]
    check('forks: every arm has accepted orders and real payments', all(
        a['accepted'] > 0 and a['charged'] > 0 for a in arms), arms)
    apart = {seat: [_paid_apart(g) for r, _, g in forks if r['seat'] == seat] for seat in (1, 2)}
    check('forks: in either seat some arms paid for different things', all(map(any, apart.values())),
          {str(k): [sum(v), len(v)] for k, v in apart.items()})
    check('forks: the clock gives no comparison and no label', all(
        a['target'] == 'unresolved' and a['score'] is None and a['execution']['ending'] not in comparison.SETTLED
        for *_, g in forks for a in g) and all(p['comparison']['status'] == 'undecided' for _, p, _ in forks)
        and all(c is not None and not c['samples'] for c in ledger['heads']['q']['counts'].values()),
        ledger['heads']['q'])
    same = [r['state'] == 'verified' and r['ending'][0] == 'unresolved' and (
        r['recording'], r['summary'], r['seats']['q']['forks']) == tuple(
            seen.get(r['match'], {}).get(k) for k in ('snapshot', 'summary', 'forks')) for r in parents]
    names = {m['match_id'] for m in package.manifest(output/'forks-collected'/'package')['matches']}
    check('forks: the referee read exactly these parents', all(same) and names == {r['match'] for r in ledger['rows']},
          [sum(same), len(names)])
    again = collection.collect(home, output/'forks-again', **options)
    check('forks: a repeat replays nothing', again['budget']['replayed'] == 0 and again['proof'] == result['proof'])
    for name, change, reason in (
            ('exchanged mirrors', exchange_seats, 'of another'),
            ('a changed payment', lambda copy: [other_payment(copy, parents[0]['key']), parents[0]['key']][1:],
             'contradicts its probe')):
        copy = output/('forks-'+name.split()[-1])/home.name
        shutil.copytree(home, copy)
        found = [_state(copy, k) for k in change(copy)]
        check(f'forks: {name} is refused', all(r['state'] == 'invalid' and reason in r['reason'] for r in found),
              [r['reason'] for r in found])
    check('forks: the recorded study is unchanged', _tree(home) == before)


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
        _check_forks(output, both['forks'], options, report)
    return dict(status='PASSED' if all(c['ok'] for c in report.checks) else 'FAILED', checks=report.checks, report=result)
