"""Bind one data package to every planned reference game of one frozen study.

The denominator comes from the frozen protocol alone: every opening, mirror, seat and opponent that
the study planned, whether or not it was played. Each planned game keeps one row with its state, so
a missing, failed, repeated or foreign game stays visible and nothing can take its place.

A ledger is a statement, not evidence. `confirm` reads the package again and, given the study folder,
every recorded file behind it. Without the study folder it says so and the collection stays held.

The study folder is only read. The test partition is never listed or opened. Its openings belong to
the final policy/value/Q assessment against unseen opponents, which the referee must refuse to judge.
The referee's own sealed games are planned here as new openings with known controllers. Planning
records nothing and opens nothing.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from training.loop import archive, comparison, games, league, study
from training.loop.protocol import digest, encode, fingerprint, label as seat_label, load, require, save
from training.loop.sim_evidence import PUBLIC_RULES, Refused, need

from . import batches, package, replay, schema, seats, tasks

LEDGER = 'aoe2.referee.collection.v3'
# Its seat recordings were only known by their digest, and its endings by the displayed result.
OLDER, UNBOUND = 'aoe2.referee.collection.v2', 'older-ledger-without-seat-check'
UNREAD = 'sources-not-read'
MEMBERS = frozenset(('protocol.json.gz', 'ledger.json', 'request.json', 'package'))
SEALED_PLAN = 'sealed-schedule.json'
# outside    planned, but the frozen case itself is not a public land duel
# missing    never recorded          failed    only failure records exist
# invalid    damaged or recorded for something else
# repeated   step by step the same game as another row, so neither is evidence
# conflict   another history that reached the same final world, or one opening under two families
# recorded   not replayed yet        refused   the strict replay refused it        verified  replayed and measured
STATES = ('outside', 'missing', 'failed', 'invalid', 'repeated', 'conflict', 'recorded', 'refused', 'verified')
PLANNED = ('key', 'split', 'family', 'seed', 'case', 'subject', 'opponent', 'seat', 'reverse')
# What the recorded files alone say about a game, and what only its replay adds.
SOURCED = ('failures', 'recording', 'match', 'session', 'summary', 'trajectory', 'result', 'seats')
REPLAYED = ('world', 'opening', 'end_tick', 'ending')
IDENTITIES = ('match', 'session', 'recording')


def outside(case):
    """Why no game of this case fits the format, judged from the frozen settings only."""
    if len(case['game']['teams']) != 2:
        return 'two_players_required'
    return None if case['game'].get('terrain', 'open') == 'open' else 'land_map_required'


class Frozen:
    """A study's frozen protocol, read without the simulator."""
    def __init__(self, body):
        self.body, self.id, self.plan = body, digest(body), body['plan']
        self.openings, self.salt = body['openings'], self.plan['salt']
        self.engine, self.pool, self.entries = body['engine'], body['pool'], body['entries']
        require(self.plan['schema'] == study.SCHEMA and self.openings == study.assignments(self.plan),
                'openings differ from the frozen plan')
        self.rules, self.book = (body['profile'][k] for k in ('rules', 'book'))
        need(self.rules == PUBLIC_RULES, 'public_reference_rules_required', 'BLOCKED')
        # The engine named by the plan and the code that recorded it decide the version. From v2 on that code is registered.
        self.version = schema.version_for(self.plan.get('engine'), self.engine)
        need(schema.PROFILES[self.version].build in (None, self.engine), 'study_of_an_unregistered_producer', 'BLOCKED')
        self.stock = tasks.book_stock(body['book'], self.book)
        self.name = self.plan['name']+'-'+self.id[:16]

    @classmethod
    def open(cls, home):
        frozen = cls(archive.read(Path(home)/'protocol.json.gz'))
        require(Path(home).resolve().name == frozen.name, 'folder of another study')
        return frozen

    def jobs(self, split):
        """The study's own schedule function on its frozen settings."""
        require(split in schema.SPLITS, 'only open partitions are collected')
        return study.Study.reference_jobs(SimpleNamespace(config=self.plan, seeds=self.openings), split)

    def settings(self, split, fixture=False):
        """Recording options of the reference stage. They are part of every game's folder name."""
        opts = self.plan['settings']
        out = dict(book=self.body['book'], rules=self.body['rules'],
                   economy_s=opts['economy_s'], period=opts['period'],
                   tasks=['value'] if split == 'calibration' else ['value', 'clone', 'q'], probes=opts['probes'],
                   alternatives=opts['alternatives'], screen_probe=opts.get('screen_probe', False))
        return dict(out, source='synthetic') if fixture else out

    def expected(self, job, fixture=False):
        """What the recording of this job must be, with every engine default filled in."""
        return tasks.expected(job, entries=self.entries, engine=self.engine, salt=self.salt, rules=self.rules,
                              book=self.book, stock=self.stock, period=self.plan['settings']['period'],
                              source='synthetic' if fixture else 'sim')

    def planned(self, fixture=False):
        """[(identity of the planned game, its job)] over all open partitions."""
        out = []
        for split in schema.SPLITS:
            settings = self.settings(split, fixture)
            for job in self.jobs(split):
                key = digest(dict(pool=self.pool, job=job, options=settings))
                out.append((dict(key=key, split=split, family=job['family'], seed=job['seed'], case=job['case']['name'],
                                 subject=job['subject'], opponent=job['opponent'], seat=job['seat'],
                                 reverse=job['reverse']), job))
        return out

    def clocks(self):
        return {c['name']: tasks.full(c['game'], self.stock)['hz'] for c in self.plan['cases']}

    def versions(self, names):
        """The controller identities that a referee sees for these participants."""
        return sorted({replay.controller_version(self.entries[n]['controller'], self.entries[n]['strategy'])
                       for n in names})


# --- what was recorded ---

def _recorded(folder, job, frozen, settings):
    """Compare one stored game and all its files with the planned job. Returns its recording identities."""
    summary = archive.read(folder/'summary.json.gz')
    require(summary['job'] == job and summary['pool'] == frozen.pool and summary['engine'] == frozen.engine
            and summary['artifact'] == folder.name, 'recorded for another plan or build')
    source = settings.get('source', 'sim')
    require(summary['source'] == source, 'wrong source')
    stored = archive.read(folder/'recording.json.gz', summary['recording'])
    evidence = archive.read(folder/'evidence.json.gz', summary['evidence'])
    snapshot = evidence['snapshot']
    body = snapshot['body']
    require(digest(body) == snapshot['sha256'], 'damaged snapshot')
    tasks.check(body, frozen.expected(job, source == 'synthetic'))
    require(body['branch'] == summary['match'], 'summary of another game')
    require(body['session'] == summary['hash']
            and body['execution'] == digest([evidence['execution'], evidence['jobs']]), 'session or orders differ')
    # The referee uses no row of the seats, but they must be the rows of this parent and of no other game.
    found = seats.check(stored, evidence, summary, job, settings)
    return dict(recording=snapshot['sha256'], match=summary['match'], session=body['session'], summary=digest(summary),
                trajectory=tasks.trajectory(body), seats=found,
                result=[summary['status'], summary['winners'], summary['seconds'], summary['ending']])


def _look(root, identity, job, frozen, settings):
    """State of one planned game from its own folder."""
    folder = root/'games'/identity['key']
    row = dict(identity, state='missing', reason=None, twins=[], **dict.fromkeys((*SOURCED, *REPLAYED)))
    gap = outside(job['case'])
    if gap:
        return dict(row, state='outside', reason=gap)
    failures = sorted(folder.glob('failed-*.json.gz'))
    row['failures'] = len(failures)
    try:
        if (folder/'summary.json.gz').exists():
            return dict(row, **_recorded(folder, job, frozen, settings), state='recorded')
        if failures:
            return dict(row, state='failed', reason=str(archive.read(failures[-1])['error']))
        return dict(row, state='invalid', reason='files without a summary') if folder.exists() else row
    except batches.DAMAGE as exc:
        # A path in the message would tie the ledger to one machine.
        reason = type(exc).__name__ if isinstance(exc, OSError) else f'{type(exc).__name__}: {exc}'
        return dict(row, state='invalid', reason=reason[:200])


def _partition_holds(root, split, rows, frozen, jobs, settings):
    """Problems of a whole partition: its schedule, its published results and folders nobody planned."""
    out = []
    try:
        path = root/'schedule.json.gz'
        if not path.is_file():
            out.append(f'no-recorded-schedule/{split}')
        elif digest(archive.read(path)) != digest(dict(jobs=jobs, pool=frozen.pool, entries=frozen.entries,
                                                       engine=frozen.engine, settings=settings)):
            out.append(f'other-schedule/{split}')
        path = root/'results.json.gz'
        if not path.is_file():
            out.append(f'unfinished-partition/{split}')
        else:
            results = archive.read(path)
            league.verify(SimpleNamespace(identity=frozen.pool, engine=frozen.engine), jobs, results)
            known = {digest(s) for s in results}
            require(all(r['summary'] in known for r in rows if r['summary']), 'other games')
    except batches.DAMAGE:
        out.append(f'other-results/{split}')
    folder = root/'games'
    extra = {p.name for p in folder.iterdir()}-{r['key'] for r in rows} if folder.is_dir() else ()
    if extra:
        out.append(f'unplanned-games/{split}')
    return out


def _heads(home, frozen):
    """Whether the recorded counts could support each policy/value/Q head, by that study's own limits.

    Counts only. The study's loader still decides. Nothing here says anything about the referee.
    """
    counts, out = {}, {}
    for split in schema.SPLITS:
        path = home/'reference'/split/'counts.json.gz'
        counts[split] = archive.read(path) if path.is_file() else {}
    learner = {k: v for k, v in frozen.plan['learner'].items() if k != 'tasks'}
    for task, splits in (('value', schema.SPLITS), ('clone', schema.SPLITS[:2]), ('q', schema.SPLITS[:2])):
        limits = {**learner, **frozen.plan['learner']['tasks'][task]}
        few, most = limits.get('min_families', 2), limits.get('max_censored', .1)
        holds = []
        for split in splits:
            c = counts[split].get(task)
            if c is None:
                holds.append(f'not-recorded/{split}')
            elif not c['samples']:
                holds.append(f'no-labeled-rows/{split}')
            elif task == 'q':
                holds += [f'{r}/{split}' for r in comparison.holds(c, split, min_families=few, max_censored=most)]
            else:
                if split == 'train' and c['families'] < few:
                    holds.append(f'too-few-openings/{split}')
                if task == 'value' and c['censored'] > most*c['episodes']:
                    holds.append(f'unresolved-over-limit/{split}')
        out[task] = dict(holds=holds, counts={s: counts[s].get(task) for s in splits})
    return out


def _twins(rows, value):
    """{key: keys of the other rows with the same value}. A row without a value has no twin."""
    groups = defaultdict(list)
    for r in rows:
        if value(r) is not None:
            groups[value(r)].append(r['key'])
    return {k: sorted(set(g)-{k}) for g in groups.values() if len(g) > 1 for k in g}


def _repeated(rows):
    """The same played game in two places is evidence for neither. No row is removed or preferred."""
    for key in (*IDENTITIES, 'trajectory'):
        found = _twins([r for r in rows if r['state'] == 'recorded'], lambda r: r[key])
        what = f'same {key} as another planned game' if key != 'trajectory' else (
            'the same orders, receipts and states at every step as another planned game')
        rows = [dict(r, state='repeated', reason=what, twins=found[r['key']]) if r['key'] in found else r for r in rows]
    return rows


def _conflicts(rows):
    """Replayed games that one package cannot hold together, although their histories differ."""
    rows = [dict(r, state='verified', reason=None, twins=[]) if r['state'] == 'conflict' else r for r in rows]
    played = [r for r in rows if r['state'] == 'verified']
    same = _twins(played, lambda r: r['world'])
    owners = defaultdict(set)
    for r in played:
        owners[r['opening']].add(r['family'])
    shared = _twins([r for r in played if len(owners[r['opening']]) > 1], lambda r: r['opening'])
    for found, what in ((shared, 'one opening under two families'),
                        (same, 'the same final world as another planned game, reached by another history')):
        rows = [dict(r, state='conflict', reason=what, twins=found[r['key']]) if r['key'] in found else r for r in rows]
    return rows


def _ending(row, match, pair, hz):
    """The class and reason of a result, once the replay and the recorded summary tell the same story."""
    status, winners, seconds, *cause = row['result']
    label = pair[min(pair)]
    real = label['evidence']
    require([real['status'], real['winners'], match['end_tick']] == [status, winners, round(seconds*hz)],
            'the recorded summary has another ending than the replay')
    if cause:       # absent only in an older ledger, which never qualifies
        require(cause == [real['engine_reason']], 'the recorded summary has another ending than the replay, by cause')
        require(all(p['outcome'] == seat_label(status, winners, side, cause[0]) for side, p in pair.items()),
                'a seat was labelled with another ending than the replay')
    return ['decided' if label['outcome'] in ('win', 'loss') else label['outcome'], label['reason']]


def item(home, row):
    path = Path(home).resolve()/'reference'/row['split']/'games'/row['key']/'evidence.json.gz'
    return dict(recording=str(path), sha256=row['recording'], family=row['family'])


def _mark(rows, home, frozen, cache, fixture):
    """Add what strict replays already found. The real ending is known only from there."""
    out, hz = [], frozen.clocks()
    for row in rows:
        if row['state'] == 'recorded':
            identity = cache.identity(item(home, row), salt=frozen.salt, fixture=fixture)
            head = cache.head(identity)
            if head is not None:
                m = head['match']
                require((m['match_id'], m['session'], m['seed'], m['engine'], m['intervened'])
                        == (row['match'], row['session'], row['seed'], frozen.engine, False), 'rows of another game')
                try:
                    pair = {r['perspective']: r for r in head['labels']}
                    row = dict(row, state='verified', ending=_ending(row, m, pair, hz[row['case']]),
                               **{k: m[k] for k in ('world', 'opening', 'end_tick')})
                except ValueError as exc:
                    row = dict(row, state='invalid', reason=str(exc))
            else:
                reason = cache.refusal(identity)
                row = dict(row, state='refused', reason=reason) if reason else row
        out.append(row)
    return _conflicts(out)


def counts(rows):
    """Per partition: planned games and openings by state, and endings as openings, never as rates of winning."""
    out = {}
    for split in schema.SPLITS:
        part = [r for r in rows if r['split'] == split]
        inside = [r for r in part if r['state'] != 'outside']
        ends = defaultdict(set)
        for r in inside:
            if r['ending']:
                ends[r['ending'][0]].add(r['family'])
        out[split] = dict(
            planned=len(part), inside=len(inside), families=len({r['family'] for r in inside}),
            recorded=sum(r['trajectory'] is not None for r in inside),
            histories=len({r['trajectory'] for r in inside}-{None}),    # really different games among the recorded
            states={s: sum(r['state'] == s for r in part) for s in STATES},
            endings={k: sum(r['ending'] is not None and r['ending'][0] == k for r in inside)
                     for k in ('decided', 'draw', 'unresolved', 'invalid')},
            families_by_ending={k: len(v) for k, v in sorted(ends.items())},
            failed_attempts=sum(r['failures'] for r in inside))
    return out


def judge(ledger):
    """Why this collection is not the complete planned one. Only an empty list qualifies."""
    out = list(ledger['partitions'])
    for split, c in counts(ledger['rows']).items():
        if not c['inside']:
            out.append(f'no-supported-case/{split}')
        out += [f'{s}-games/{split}' for s in STATES if s not in ('outside', 'verified') and c['states'][s]]
    return sorted(out+(['fixture'] if ledger['fixture'] else []))


def _seal(ledger):
    ledger = {k: v for k, v in ledger.items() if k not in ('counts', 'holds')}
    return dict(ledger, counts=counts(ledger['rows']), holds=judge(ledger))


def audit(home, *, cache=None, fixture=False):
    """One row per planned game. Reads recordings one at a time, starts no replay and writes nothing."""
    home = Path(home)
    frozen = Frozen.open(home)
    require(cache is None or cache.version == frozen.version, 'cache of another version')
    rows, partitions, everything = [], [], frozen.planned(fixture)
    for split in schema.SPLITS:
        root, settings = home/'reference'/split, frozen.settings(split, fixture)
        planned = [(p, j) for p, j in everything if p['split'] == split]
        found = [_look(root, p, j, frozen, settings) for p, j in planned]
        partitions += _partition_holds(root, split, found, frozen, [j for _, j in planned], settings)
        rows += found
    rows = _repeated(rows)
    if cache is not None:
        rows = _mark(rows, home, frozen, cache, fixture)
    return _seal(dict(schema=LEDGER, study=frozen.id, salt=frozen.salt, engine=frozen.engine, version=frozen.version,
                      fixture=fixture, rows=rows, partitions=partitions, heads=_heads(home, frozen), package=None))


# --- request, package and their proof ---

def _version(ledger):
    """The profile entry of a request. A v1 request keeps the form it always had."""
    return {} if ledger.get('version', 'v1') == 'v1' else dict(version=ledger['version'])


def request(home, ledger, states=('recorded', 'refused', 'verified')):
    """The ordinary export request for the listed states, in schedule order."""
    items = [item(home, r) for r in ledger['rows'] if r['state'] in states]
    need(items, 'no_usable_game', 'BLOCKED')
    return dict(schema=replay.REQUEST, salt=ledger['salt'], fixture=ledger['fixture'], items=items, **_version(ledger))


def _check_engine(engine, frozen, jobs, timeout, isolated=None):
    """Let the pinned engine fill in every planned configuration before any of them is trusted.

    A caller whose workers must stay tied to it brings its own `isolated`.
    """
    each = [dict(j['case']['game'], strategies=[frozen.entries[n]['strategy'] for n in j['actors']]) for j in jobs]
    distinct = list({digest(g): g for g in each}.values())
    reply = (isolated or replay.isolated)(engine, dict(task='configs', games=distinct, book=frozen.body['book']),
                                          timeout=timeout, version=frozen.version)
    tasks.confirm_engine(reply, distinct, book=frozen.book, stock=frozen.stock)


def collect(home, output, *, engine, cache, fixture=False, partial=False, sealed_schedule=None, timeout=7200, **options):
    """Replay what is new and publish package, request, ledger and protocol together, or nothing.

    Without `partial` every planned game must be there and pass. A partial collection is for diagnosis.
    It says so in its own ledger and can never qualify.
    """
    home, output, cache = Path(home).resolve(), Path(output).absolute(), Path(cache).absolute()
    engine = Path(engine).absolute()
    need(not any(replay.bridge._under(p, root) for p in (output, cache) for root in (home, engine)),
         'output_inside_input')
    frozen = Frozen.open(home)
    cache = batches.Cache(cache, frozen.version)
    if sealed_schedule is not None:
        check_sealed_schedule(sealed_schedule, frozen)
    ledger = audit(home, cache=cache, fixture=fixture)

    def stop(allowed=()):
        held = [h for h in ledger['holds'] if h != 'fixture' and h.split('/')[0] not in allowed]
        need(partial or not held, 'incomplete_schedule: '+', '.join(held), 'BLOCKED')
    stop(('recorded-games', 'refused-games'))
    raw = request(home, ledger)
    _check_engine(engine, frozen, [j for _, j in frozen.planned(fixture) if outside(j['case']) is None], timeout)
    refused, work = batches.measure(engine, replay.request(raw, home)['items'], cache, salt=frozen.salt,
                                    fixture=fixture, timeout=timeout, **options)
    if refused and not partial:
        index, reason, status = min(refused)
        raise Refused(f'item_{index}/{reason}', status)
    ledger = _seal(dict(ledger, rows=_mark([dict(r, state='recorded', reason=None) if r['state'] == 'refused' else r
                                            for r in ledger['rows']], home, frozen, cache, fixture)))
    stop()      # final worlds are known only now
    raw = request(home, ledger, ('verified',))
    stage = package.staging(output)
    try:
        inner = package.staging(stage/'package')
        result = batches.merge(raw['items'], cache, inner, salt=frozen.salt, fixture=fixture)
        package.publish(inner, stage/'package')
        ledger = _seal(dict(ledger, package=result['summary']['package']))
        archive.write(stage/'protocol.json.gz', frozen.body)
        save(stage/'ledger.json', ledger)
        (stage/'request.json').write_bytes(encode(raw)+b'\n')
        if sealed_schedule is not None:
            save(stage/SEALED_PLAN, sealed_schedule)
        proof = confirm(stage, home)['proof']
        work = batches.budget(work, cache, stage/'package')
        stage.chmod(0o755)
        stage.rename(output)
    except BaseException:
        package.discard(stage)
        raise
    return dict(status='EXPORTED', output=str(output), complete=not ledger['holds'], holds=ledger['holds'],
                counts=ledger['counts'], proof=proof, budget=work, **result)


def _portable(raw):
    """A request without the part of its paths that only names a machine."""
    return dict(raw, items=[dict(i, recording=str(PurePosixPath(*PurePosixPath(
        i['recording'].replace('\\', '/')).parts[-5:]))) for i in raw['items']])


def _check_request(raw, ledger):
    rows = [r for r in ledger['rows'] if r['state'] == 'verified']
    wanted = dict(schema=replay.REQUEST, salt=ledger['salt'], fixture=ledger['fixture'], items=[
        dict(recording=f'reference/{r["split"]}/games/{r["key"]}/evidence.json.gz', sha256=r['recording'],
             family=r['family']) for r in rows], **_version(ledger))
    require(digest(_portable(raw)) == digest(wanted), 'request differs from the verified rows')


def _check_package(folder, ledger, frozen):
    """Read every package file again. What the ledger says about a result must follow from its labels."""
    package.verify(folder)
    m = package.manifest(folder)
    require(m['package'] == ledger['package'] and m['split_salt'] == frozen.salt
            and m['schema'] == schema.PROFILES[frozen.version].package and m['engine']['build'] == frozen.engine
            and (m['purpose'] == 'fixture') == ledger['fixture'],
            'package of another collection')
    keys = ('family', 'split', 'seed', 'recording', 'session', 'world', 'opening', 'end_tick')
    rows = {r['match']: r for r in ledger['rows'] if r['state'] == 'verified'}
    require({x['match_id']: [x[k] for k in keys] for x in m['matches']}
            == {k: [r[f] for f in keys] for k, r in rows.items()}, 'package games differ from the verified rows')
    require(len({r['trajectory'] for r in rows.values()}) == len(rows), 'the same played game twice')
    labels, hz = package.labels(folder, m), frozen.clocks()
    for x in m['matches']:
        row = rows[x['match_id']]
        require(_ending(row, x, labels[x['match_id']], hz[row['case']]) == row['ending'],
                'the ledger names another ending than the package')


def _check_sources(home, ledger):
    """Read all recorded files behind the ledger again. Each row must still follow from them."""
    fresh = audit(home, fixture=ledger['fixture'])
    require(fresh['study'] == ledger['study'], 'sources of another study')
    for old, new in zip(ledger['rows'], fresh['rows'], strict=True):
        replayed = old['state'] in ('recorded', 'refused', 'conflict', 'verified') or (
            old['state'] == 'invalid' and old['recording'])     # only its replay found the damage
        state = 'recorded' if replayed else old['state']
        name = f'{old["split"]}/{old["key"][:16]}'
        require(new['state'] == state, f'sources do not support the ledger: {name} is {new["state"]}'
                + (f' ({new["reason"]})' if new['reason'] else ''))
        require(all(digest(old[k]) == digest(new[k]) for k in SOURCED), f'sources do not support the ledger: {name} differs')
    require(all(digest(ledger[k]) == digest(fresh[k]) for k in ('partitions', 'heads')),
            'sources do not support the ledger: partition records differ')


def confirm(folder, study=None):
    """A stored collection, judged again. Its own verdict, counts, endings and row list are never trusted.

    The planned games come from the protocol, the exported ones from the package files, which are all read.
    `study` is the recorded study folder, or a complete copy of its protocol and open reference partitions.
    Without it no statement about the recordings is checked, and the result is held for that reason.
    """
    folder = Path(folder)
    names = {p.name for p in folder.iterdir()}
    require(MEMBERS <= names <= MEMBERS | {SEALED_PLAN}, 'unexpected collection members')
    frozen, ledger = Frozen(archive.read(folder/'protocol.json.gz')), load(folder/'ledger.json')
    require(ledger['schema'] in (LEDGER, OLDER), 'older collection without per-game identities, collect it again')
    older = ledger['schema'] == OLDER
    require(not older or study is None, 'older collection whose seat recordings were never compared, collect it again')
    require(ledger.get('version', 'v1') == frozen.version and (older or 'version' in ledger),
            'ledger of another version')
    require(older or all(len(r['result']) == 4 and r['seats'] for r in ledger['rows'] if r['recording']),
            'a recorded game without its cause or its checked seats')
    require((ledger['study'], ledger['salt'], ledger['engine']) == (frozen.id, frozen.salt, frozen.engine),
            'ledger of another study')
    planned = [p for p, _ in frozen.planned(ledger['fixture'])]
    require([{k: r[k] for k in PLANNED} for r in ledger['rows']] == planned,
            'ledger differs from the frozen schedule')
    cases = {c['name']: outside(c) for c in frozen.plan['cases']}
    require(all(r['state'] in STATES and (r['state'] == 'outside') == (cases[r['case']] is not None)
                for r in ledger['rows']), 'ledger hides a planned game')
    require(ledger == _seal(ledger), 'ledger contradicts its own rows')
    _check_request(json.loads((folder/'request.json').read_bytes()), ledger)
    _check_package(folder/'package', ledger, frozen)
    if study is not None:
        _check_sources(study, ledger)
    plan = load(folder/SEALED_PLAN) if SEALED_PLAN in names else None
    if plan is not None:
        check_sealed_schedule(plan, frozen)
    return dict(ledger, holds=sorted(ledger['holds']+[UNREAD]*(study is None)+[UNBOUND]*older), sealed_schedule=plan,
                checked=dict(package=True, sources=study is not None),
                # Content only, so the same collection in another place is the same proof.
                proof=dict(study=frozen.id, collection=digest(ledger), schedule=None if plan is None else digest(plan)))


# --- the referee's own sealed games, planned only ---

def _sealed_jobs(frozen, seeds):
    """Known controllers on new openings, with the mirrors and seats of the open partitions."""
    cases = [c for c in frozen.plan['cases'] if outside(c) is None]
    require(cases, 'no case fits the referee')
    return list(games.schedule(cases, seeds, [frozen.plan['teach']], frozen.plan['known'], salt=frozen.salt,
                               split=schema.SEALED, stage='reference'))


def _describe_sealed(frozen, seeds):
    jobs = _sealed_jobs(frozen, seeds)
    known = frozen.versions({n for j in jobs for n in j['actors']})
    strange = frozen.versions(frozen.plan['unseen'])
    require(set(known).isdisjoint(strange), 'an unseen opponent is also a known one')
    return dict(schema=tasks.SCHEDULE, study=frozen.id, salt=frozen.salt, engine=frozen.engine, pool=frozen.pool,
                seeds=list(seeds), families=[games.family(s) for s in seeds], controllers=known, games=len(jobs),
                # Each game keeps its own mirror, seats, controllers and full configuration.
                jobs=[dict(task=digest(j), job=j, expected=frozen.expected(j)) for j in jobs],
                # Kept apart by name so that neither can be reported as the other.
                role='in-domain referee test: known controllers, new openings',
                diagnostic=dict(role='refusal check only: controllers the referee never saw', controllers=strange,
                                owner='policy/value/Q final test',
                                families=[games.family(s) for k in ('test', 'league') for s in frozen.openings[k]]))


def _reserved(home):
    """Openings any study under this data root has claimed. File names only."""
    return {int(p.name.split('.')[0]) for p in (Path(home).resolve().parent/'openings').glob('*.json.gz')}


def plan_sealed(home, families, *, after=-1):
    """Choose the sealed openings from the frozen protocol, before any referee is fitted. Records no game."""
    frozen = Frozen.open(home)
    require(type(families) is int and families >= 2, 'invalid number of sealed openings')
    taken = _reserved(home) | {s for group in frozen.openings.values() for s in group} | {after}
    seeds = games.allocate(max(taken)+1, {schema.SEALED: families}, frozen.salt)[schema.SEALED]
    return _describe_sealed(frozen, seeds)


def check_sealed_schedule(plan, frozen):
    """Everything follows from the seeds, and they are new to the study."""
    tasks.scheduled(plan)
    seeds = plan['seeds']
    require(seeds and len(set(seeds)) == len(seeds)
            and set(seeds).isdisjoint(s for group in frozen.openings.values() for s in group),
            'sealed schedule repeats a known opening')
    require(digest(plan) == digest(_describe_sealed(frozen, seeds)), 'sealed schedule of another study, or changed')
    return plan


def sealed_request(home, plan, recordings, seal):
    """The sealed export request from identities the recording host supplies. Touches no recording.

    recordings maps each task to {recording, sha256, identity}, see tasks.declaration. Exactly all of them
    are needed, and each declared identity must be the one planned for that very task.
    """
    frozen = Frozen.open(home)
    check_sealed_schedule(plan, frozen)
    need(_reserved(home).isdisjoint(plan['seeds']), 'sealed_opening_claimed_by_another_study', 'BLOCKED')
    rows = tasks.scheduled(plan)
    need(type(recordings) is dict and set(recordings) == set(rows), 'sealed_schedule_incomplete', 'BLOCKED')
    need(all(type(r) is dict and set(r) == {'recording', 'sha256', 'identity'} for r in recordings.values())
         and fingerprint(seal), 'invalid_host_item')
    for key, row in rows.items():
        need(recordings[key]['identity'] == digest(row['expected']), f'sealed_identity_mismatch/{key[:16]}', 'MISMATCH')
    raw = dict(_version(dict(version=frozen.version)), schema=replay.REQUEST, salt=frozen.salt, fixture=False, seal=seal,
               schedule=plan, items=[
        dict(recording=recordings[k]['recording'], sha256=recordings[k]['sha256'], family=row['job']['family'], task=k)
        for k, row in rows.items()])
    replay.request(raw, Path.cwd())     # checks partitions, tasks and repeats from the declaration alone
    return raw
