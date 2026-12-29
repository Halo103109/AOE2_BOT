"""New, disjoint G-only measurements on the V4 castle reference. No policy learning."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from joint_review import visible
from pi_match import contract as match
from pi_match.runtime import _safe_path
from pi_parallel.runner import Budget, Limits
from pi_parallel.store import _locked
from pi_ppo import parents
from referee_trends import measured, trial
from training.loop import archive, games, pool
from training.loop.protocol import digest, fingerprint, require, sealed
from training.loop.splits import PARTITIONS
from training.referee_data import schema, seats, tasks
from training.referee_value import contract, store, study

from . import collect, evidence, g_archive, plan, referee, terminal
from .g_archive import INDEX, SCHEDULE

SCHEMA = 'ab.four-net.g-study.v1'
FLAGS = dict(**plan.FLAGS, promotion=False, reward=False, training_eligible=False, post_hoc_only=True)
OPEN = ('train', 'dev', 'calibration')


def register(config):
    """One exact ordered pairing per study. All budgets and identities are external decisions."""
    require(set(config)-{'reuse'} == {'candidate', 'opponent', 'binding', 'host', 'cohort', 'families', 'fit', 'transfer'},
            'unknown G registration')
    if 'reuse' in config:
        require(set(config['reuse']) == {'registration', 'evidence'}
                and all(map(fingerprint, config['reuse'].values())), 'missing G reuse pins')
    actor, foe, other = config['candidate'], config['opponent'], config['binding']
    sizes, cohort, fit = config['families'], config['cohort'], config['fit']
    require(foe in (*plan.SCRIPT, 'history') and fingerprint(actor) and fingerprint(other) and actor != other
            and (config['host'] is None if foe == 'history' else fingerprint(config['host'])),
            'unregistered G pair or host')
    require(type(cohort) is int and 0 <= cohort < 10 and set(sizes) == set(PARTITIONS)
            and all(type(n) is int and 2 <= n <= 256 for n in sizes.values()), 'invalid G family budget')
    learner = fit_settings(fit)
    if config['transfer'] is not None:
        from joint_review.plan import registration
        source = config['transfer']
        require(set(source) == {'g', 'calibration'} and source['g'] and source['calibration'],
                'missing transfer source')
        registration(**source)
    entries = dict(candidate=referee.policy(actor))
    entries[foe] = referee.policy(other) if foe == 'history' else pool.entry(foe, 'verified-script', sha256=other)
    ids = [referee.controller(entries[name]) for name in (foe, 'candidate')]
    first, salt = 3000000+cohort*10000, f'ab-g-241-{cohort}'
    seeds = games.allocate(first, sizes, salt)
    used = sum(seeds.values(), [])
    require(max(used) < first+10000 and len(set(used)) == len(used)
            and match.exclusions().isdisjoint(used), 'overlap with reserved G openings')
    target = match.target()
    case, = target['cases']
    # "independent" activates collect.play's passive Tap. The real split is
    # assigned by games.schedule and the Runner, never rewritten on import.
    jobs = {s: list(games.schedule([dict(case, lineup=['?', '@'])], seeds[s], ['candidate'], [foe],
                                  salt=salt, split=s, stage='independent')) for s in PARTITIONS}
    receipts = {} if foe == 'history' else {other: config['host']}
    pool_id = digest(dict(entries=entries, engine=schema.V4.build, receipts=receipts))
    script = None if foe == 'history' else dict(plan.catalog()[foe], difficulty='extreme')
    return dict(schema=SCHEMA, config=config, engine=schema.V4.build, simulator=schema.PIN_V4, script=script,
                domain=plan.CASTLE, reference=match.REFERENCE, profile=target['profile'],
                ordered=match.ORDERED_PROFILE, settings=target['settings'], entries=entries, controllers=ids,
                pool=pool_id, salt=salt, seeds=seeds, jobs=jobs, windows=list(schema.WINDOWS_S),
                features=schema.FEATURE_SCHEMA, gates=study.load_plan(),
                learner=learner,
                code=dict(reader=store.code_id(), adapter=pool._tree(Path(__file__).parent),
                          trends=pool._tree(plan.ROOT/'referee_trends')), **FLAGS)


def fit_settings(fit):
    require(set(fit) == {'epochs', 'batch', 'seed'} and all(type(n) is int for n in fit.values())
            and 0 < fit['epochs'] <= 100 and 0 < fit['batch'] <= 256 and 0 <= fit['seed'] < 2**63,
            'invalid G fit budget')
    return dict(trial.BUDGET, **fit, every=1, view='history')


def checked(config, expected):
    p = register(config)
    require(digest(p) == expected, 'G registration digest mismatch')
    return p


def _host(p, receipt):
    """Check the pinned receipt without reading or instantiating any guest program."""
    from .opponents import approved
    c = p['config']
    if c['host'] is None:
        require(receipt is None, 'unexpected historical host')
        return
    require(digest(receipt) == c['host'], 'wrong G host approval')
    info = receipt['identity']
    approved(info, None, sealed(receipt), c['host'])
    expected = dict(p['script'], name=c['opponent'], engine=p['engine'], profile=p['ordered'],
                    case=digest(match.target()['cases'][0]), mode='sim-per-xs', original_game=False,
                    auto_gather=False, allow_approximate=False)
    require(digest(info) == c['binding'] and digest({k: info[k] for k in expected}) == digest(expected)
            and set(info['seats']) == {'1', '2'} and all(fingerprint(r['program']) for r in info['seats'].values()),
            'foreign G host, profile or case')


def _frames(p, job, doc):
    """Recompute every scheduled history column from the actual past tape boundaries."""
    final, frames = doc['terminal'], doc['global_frames']
    starts, at = [], 0
    for row in doc['snapshot']['body']['tape']:
        require(type(row['ticks']) is int and row['ticks'] > 0, 'invalid G step')
        starts.append(at)
        at += row['ticks']
    game = SimpleNamespace(job=job, starts=starts, end=final['tick'], hz=job['case']['game']['hz'], observations={})
    require(starts[-1] < game.end <= at, 'incomplete G tape')
    fixed, _ = measured.schedule(game)
    require([f['tick'] for f in frames] == list(fixed), 'missing or duplicate G minute')
    history, windows = [], {w: Counter() for w in schema.WINDOWS_S}
    terrain = None
    by_tick = {f['tick']: f for f in frames}
    for t in starts:
        if t not in fixed:
            history.append((t, None))
            continue
        f = by_tick[t]
        schema.check_frame(f, schema.V4)
        require(f['match_id'] == final['match'] and f['family'] == job['family']
                and f['split'] == job['split'] and f['hz'] == game.hz and t < game.end
                and fixed[t] in f['sample_reason'].split('+') and f['context'] == final['context']
                and [r['side'] for r in f['players']] == [1, 2]
                and [r['controller'] for r in f['context']['players']] == p['controllers']
                and all(any(map(any, plane)) for r in f['players'] for plane in r['grid_mask']),
                'wrong G frame, split, seat or controller version')
        player = f['players'][0]
        start = len(schema.OWN_CHANNELS)
        layout = player['grid'][start:start+2], player['grid_mask'][0]
        require(terrain is None or layout == terrain, 'changed G terrain or grid footprint')
        terrain = layout
        history.append((t, measured._validate(f, game, history, windows)))
    require(not any(c['anchor_not_saved'] for c in windows.values()), 'unverifiable G history anchor')


def _game(p, job, summary, doc, receipt):
    """Check evidence independently of the stored outcome and of any prediction."""
    c = p['config']
    require(digest(summary['job']) == digest(job) and summary['pool'] == p['pool']
            and summary['engine'] == p['engine'] and summary['source'] == 'sim'
            and summary['evidence'] == digest(doc) and summary['recording'] == digest({})
            and summary['actor'] == c['candidate'] and summary['opponent_id'] == c['binding'],
            'G game differs from registration')
    visible._profile(doc, p['profile'])
    body = terminal.native(doc)['body']
    wanted = tasks.expected(job, entries=p['entries'], engine=p['engine'], salt=p['salt'],
                            period=p['settings']['period'], stock=job['case']['game']['stock'], **p['profile'])
    tasks.check(body, wanted)
    terminal.check(doc, summary)
    require(body['execution'] == digest([doc['execution'], doc['jobs']]), 'G execution mismatch')
    at, executed = 0, iter(doc['execution'])
    for step in body['tape']:
        for side in (1, 2):
            row = next(executed, None)
            require(row and row['tick'] == at and row['seat'] == side, 'missing G execution step')
        at += step['ticks']
    require(next(executed, None) is None, 'execution after G terminal')
    rows = seats.parent(doc, summary, job)
    require(all(d['probability'] == 1 and d['behavior'] == body['players'][str(d['seat'])]['sha256']
                for d in rows), 'G requires the registered greedy controllers')
    parents.execution(doc, summary)
    evidence.payments(doc, summary, 2, 'subject')
    require(evidence.payments(doc, summary, 1, 'opponent')['accepted'], 'idle G opponent')
    script = doc['script']
    if c['host'] is not None:
        require(digest(receipt) == c['host'] and receipt['binding'] == digest(receipt['identity']) == c['binding']
                and receipt['identity']['name'] == c['opponent'] and receipt['difficulty'] == 'extreme'
                and script['seat'] == 1 and script['program'] == receipt['identity']['seats']['1']['program']
                and script['scans'] == script['acknowledged'] == len(body['tape'])
                and script['steps'] > 0 and fingerprint(script['trace']) and not summary['opponent']['decisions'],
                'G script identity or execution mismatch')
    else:
        require(receipt is None and script is None and summary['opponent']['decisions'] > 0,
                'expected frozen historical network')
        parents.execution(doc, dict(summary, job=dict(job, seat=1, against=2),
                                    subject=summary['opponent'], opponent=summary['subject']))
    _frames(p, job, doc)
    final = doc['terminal']
    return record(job, final, body)


def record(job, final, body):
    return dict(match_id=final['match'], family=job['family'], seed=job['seed'], split=job['split'],
                recording=final['snapshot'], session=final['session'], world=final['world'],
                trajectory=tasks.trajectory(body), end_tick=final['tick'])


def _jobs(p, test):
    return [j for s in (('test',) if test else OPEN) for j in p['jobs'][s]]


def _options(p, rules, book):
    return dict(tasks=[], stream=0, source='sim', rules=rules, book=book,
                period=p['settings']['period'], economy_s=p['settings']['economy_s'])


def _read(root, p, job, key, receipt, pin=None):
    require(fingerprint(key), 'bad G location')
    folder = _safe_path(root/'games'/key)
    require(g_archive.files(folder) == {'summary.json.gz', 'recording.json.gz', 'evidence.json.gz'},
            'failed or incomplete G job, no replacement')
    summary = archive.read(folder/'summary.json.gz', pin)
    require(summary['artifact'] == key and archive.read(folder/'recording.json.gz',
            summary['recording']) == {}, 'wrong G archive or unexpected policy data')
    doc = archive.read(folder/'evidence.json.gz', summary['evidence'])
    record = _game(p, job, summary, doc, receipt)
    spec = json.loads(doc['snapshot']['body']['specification'])
    opts = _options(p, spec['rules'], spec['book'])
    require(digest(dict(pool=p['pool'], job=job, options=opts)) == key, 'foreign G archive position')
    return summary, doc, record


def _reuse(p, previous, source):
    """Import all previously approved open jobs or none. Test files are never eligible."""
    pin = p['config']['reuse']
    old = checked(previous, pin['registration'])
    jobs = _jobs(old, False)
    require(old['pool'] == p['pool'] and set(map(digest, jobs)) <= set(map(digest, _jobs(p, False))),
            'incompatible G opening, partition or controller')
    index = _index(old, source, pin['evidence'], None)
    return {digest(j): item for j, item in zip(jobs, index['games'], strict=True)}


def _capture(p, root, actors, study_inputs, *, workers, frozen=None, protected=(), reuse=None):
    """Authorized host only. No G, V or Q is sent to the native spawn workers."""
    from .opponents import Factory
    protected = g_archive.roots(protected)
    c = p['config']
    opts = _options(p, study_inputs.rules, study_inputs.book)
    require(match.ordered_profile(opts['rules'], opts['book']) == p['ordered']
            and study_inputs.id == match.STUDY and study_inputs.reference == p['reference']
            and isinstance(actors, pool.Pool) and actors.engine == p['engine'] and actors.identity == p['pool']
            and digest(actors.entries) == digest(p['entries'])
            and all(isinstance(actors.models[k], evidence.Policy) and actors.models[k].sha256 == k
                    and not actors.models[k].net.training for k in
                    ([c['candidate']] if c['host'] else [c['candidate'], c['binding']])),
            'foreign G collection pool or profile')
    receipt = None
    if c['host']:
        host = actors.hosts[c['binding']]
        host.verify(c['binding'], actors.engine, 'castle-push', {c['host']})
        receipt = host.receipt
        require(isinstance(host.factory, Factory) and host.factory.path is not None
                and digest(host.factory.identity) == digest(receipt['identity']) == c['binding']
                and receipt['identity']['name'] == c['opponent'], 'wrong G script factory')
        protected = (*protected, host.factory.path)
    _host(p, receipt)
    jobs = _jobs(p, frozen is not None)
    limits = Limits(workers=workers)
    prior = {}
    require((reuse is not None) == ('reuse' in c and frozen is None), 'unbound G reuse source')
    if reuse is not None:
        previous, source = reuse
        source = _safe_path(source)
        prior = _reuse(p, previous, source)
        protected = (*protected, source)

    def verify_position(job, key, pin=None, *, base):
        s, doc, _ = _read(base, p, job, key, receipt, pin)
        parents._decisions(doc, s, p['entries']['candidate']['controller'], actors)
        if not c['host']:
            swapped = dict(s, job=dict(job, seat=1, against=2), subject=s['opponent'], opponent=s['subject'])
            parents._decisions(doc, swapped, p['entries']['history']['controller'], actors)
        return digest(s)

    # Check every import before creating the destination or scheduling missing jobs.
    for job in jobs:
        if digest(job) in prior:
            key, pin = prior[digest(job)]
            require(key == parents._folder(source, actors, job, opts).name, 'changed G collection settings')
            verify_position(job, key, pin, base=source)
    root = g_archive.destination(root, SCHEDULE, *protected, create=True)
    with _locked(root, 'G collection busy'):
        schedule = dict(registration=digest(p), frozen=frozen, jobs=digest(jobs), pool=p['pool'], receipt=receipt)
        files = g_archive.files(root, directories={'games'})
        if files:
            require(SCHEDULE in files and files <= {SCHEDULE, INDEX}, 'use a separate G collection')
            archive.read(root/SCHEDULE, digest(schedule))
        else:
            require(not any(root.iterdir()), 'missing G schedule')
            archive.write(root/SCHEDULE, schedule)
        budget = Budget(root, limits)
        pending, keys, pins, imports = [], [], {}, []
        allowed = {parents._folder(root, actors, j, opts).name for j in jobs}
        require(not (root/'games').exists() or all(d.name in allowed and _safe_path(d).is_dir()
                                                   for d in (root/'games').iterdir()),
                'foreign game in G collection')
        for job in jobs:
            folder = _safe_path(parents._folder(root, actors, job, opts))
            keys.append(folder.name)
            present = g_archive.files(folder) if folder.exists() else set()
            if 'summary.json.gz' in present:
                pin = prior.get(digest(job), (None, None))[1]
                pins[folder.name] = verify_position(job, folder.name, pin, base=root)
            elif digest(job) in prior:
                require(present <= {'recording.json.gz', 'evidence.json.gz'}, 'failed G import')
                imports.append((job, folder, prior[digest(job)][1]))
            else:
                require(not present, 'failed or incomplete G job, no replacement')
                pending.append(job)
        if INDEX in files:
            require(not pending and not imports, 'incomplete G archive')
            pin = digest(dict(schedule=schedule, games=[[k, pins[k]] for k in keys]))
            archive.read(root/INDEX, pin)
            return pin
        for job, folder, pin in imports:
            s, doc, _ = _read(source, p, job, folder.name, receipt, pin)
            archive.write(folder/'evidence.json.gz', doc)
            archive.write(folder/'recording.json.gz', {})
            pins[folder.name] = archive.write(folder/'summary.json.gz', s)
        if pending:
            replies = collect.dispatch(root, actors, pending, opts, budget)
            require(len(replies) == len(pending) and all(r['status'] == 'published' for r in replies.values()),
                    'failed G batch, no replacement')
            for job in pending:
                key = parents._folder(root, actors, job, opts).name
                pins[key] = verify_position(job, key, replies[key]['summary'], base=root)
        return archive.write(root/INDEX, dict(schedule=schedule, games=[[k, pins[k]] for k in keys]))


def collect_open(config, registration, root, actors, study_inputs, *, workers=1, reuse=None, input_roots=()):
    return _capture(checked(config, registration), root, actors, study_inputs, workers=workers,
                    reuse=reuse, protected=input_roots)


def _index(p, root, expected, frozen):
    require(fingerprint(expected), 'missing G evidence digest')
    require(g_archive.files(root, directories={'games'}) == {SCHEDULE, INDEX}, 'incomplete G archive')
    index = archive.read(root/INDEX, expected)
    schedule = archive.read(root/SCHEDULE, digest(index['schedule']))
    jobs = _jobs(p, frozen is not None)
    require(schedule['frozen'] == frozen and schedule['registration'] == digest(p)
            and schedule['jobs'] == digest(jobs) and schedule['pool'] == p['pool']
            and len(index['games']) == len(jobs)
            and all(fingerprint(k) and fingerprint(v) for k, v in index['games'])
            and {d.name for d in (root/'games').iterdir()} == {k for k, _ in index['games']},
            'G batch or frozen selection mismatch')
    _host(p, schedule['receipt'])
    return index


def _load(p, root, expected, *, frozen=None, exclude=()):
    """Read the pinned, complete batch. Never ask a worker to replace a missing measurement."""
    root = _safe_path(root)
    index = _index(p, root, expected, frozen)
    jobs = _jobs(p, frozen is not None)
    rows = (_read(root, p, job, key, index['schedule']['receipt'], pin)
            for job, (key, pin) in zip(jobs, index['games'], strict=True))
    return examples(p, jobs, rows, expected, frozen, exclude)


def examples(p, jobs, rows, expected, frozen, exclude):
    """Convert checked measurements, always from physical seat 1's perspective."""
    import numpy as np
    data, seen = {}, set(exclude)
    fields = contract.Fields()
    for job, (s, doc, record) in zip(jobs, rows, strict=True):
        ids = {record[k] for k in (*contract.UNIQUE, 'trajectory')}
        require(len(ids) == 5 and seen.isdisjoint(ids), 'duplicate G recording or trajectory')
        seen.update(ids)
        split = job['split']
        if split not in data:
            manifest = contract.Manifest(digest([expected, split]), dict(schema=p['schema']), schema.V4.names,
                                         schema.V4.channels, p['salt'], frozen, {}, frozenset(), False)
            data[split] = (manifest, [], [], [])
        manifest, columns, meta, labels = data[split]
        manifest.matches[s['match']] = record
        target = s['subject' if job['seat'] == 1 else 'opponent']['target']
        for f in doc['global_frames']:
            x, row = contract.frame(manifest, f, fields)
            columns.append(x)
            meta.append(row)
            labels.append(-1 if target == 'unresolved' else contract.NATURAL.index(target))
    result = {}
    ids = frozenset(seen | {j['family'] for j in jobs})
    for split, (m, cols, meta, labels) in data.items():
        require(all(ids.isdisjoint(d.values()) for x in cols for d in (x['shared'], *x['own'])),
                'G context contains a game identity')
        arrays = {k: np.stack([x[k] for x in cols]) for k in ('values', 'mask', 'grid', 'grid_mask')}
        contract._check_relative(m.names, arrays['values'], arrays['mask'])
        result[split] = contract.Examples(m, fields, **arrays, shared=[x['shared'] for x in cols],
                                          own=[x['own'] for x in cols], meta=meta,
                                          target=np.asarray(labels, np.int64), coverage={})
    return result, sorted(seen)
