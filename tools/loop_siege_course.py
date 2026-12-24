"""Paired public siege course on the real training Runner. Diagnosis only, never a training set.

python -m tools.loop_siege_course plan                      schedule and digests, no engine needed
python -m tools.loop_siege_course check --engine DIR        build every opening at tick 0, no step
python -m tools.loop_siege_course profile --engine DIR --out DIR   rules and book for training.loop
python -m tools.loop_siege_course run --engine DIR --out DIR --workers N [--opponent NAME] [--pairs N] [--verify]
python -m tools.loop_siege_course report --out DIR
python -m tools.loop_siege_course same --out DIR --other DIR   same games, same physical end state?

--course selects another frozen course. Every arm of a course plays the same openings, both
mirrors and the same opponents on one bottom.
  base   the public Governor alone (reservation recorded)
  audit  the visible rule may spend the reservation, as before this course, now recorded
  hold   the same rule cannot spend it
  push   hold, plus paced rams, escorts and the ram orders of tools/sim_siege_orders.py
  threat push, but a further ram waits only while outnumbered and for a bounded time
push and threat lost their comparison and stay experimental. siege-course-v3.json compares base and
hold only, under one authority, before any training.
An unresolved game stays unresolved. A failed game stays in the denominator.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from math import dist
from pathlib import Path
from statistics import fmean
import sys

from training.loop import archive, games, siege
from training.loop.pool import Pool, builtin, entry
from training.loop.protocol import digest, require
from training.loop.splits import partition

COURSE = Path(__file__).resolve().parents[1]/'experiments/learning/siege-course-v1.json'
SCHEMA = 'ab.loop.siege-course.v1'
STAGE = 'siege-course'
ORIGIN = dict(base='sim-proxy', fixed='visible-rule')


def load(path=COURSE):
    c = json.loads(Path(path).read_bytes())
    require(c['schema'] == SCHEMA and set(c) == {
        'schema', 'name', 'salt', 'first_seed', 'openings', 'period', 'max_timeout', 'case', 'opponents',
        'arms', 'opening', 'rules', 'book'} and set(c['opening']) == {'economy', 'plan', 'start'},
        'unknown siege course')
    for arm in c['arms'].values():
        require(set(arm)-{'pace', 'scope'} == {'kind', 'escrow', 'escorts'} and arm['kind'] in ORIGIN
                and arm.get('scope', 'period') == 'period', 'unknown course arm')
        authority(arm)
    return c


def authority(arm):
    return siege.plan(arm['escrow'], arm['escorts'], arm.get('pace', 'count'))


def schedule(course):
    """Seeds, seats, mirrors and opponents. Pure, and grouped by matched opening."""
    seeds = games.allocate(course['first_seed'], dict(train=course['openings']), course['salt'])['train']
    jobs = games.schedule([course['case']], seeds, list(course['arms']), course['opponents'],
                          salt=course['salt'], split='train', stage=STAGE)
    return sorted(jobs, key=lambda j: (seeds.index(j['seed']), j['opponent'], j['reverse'], j['seat']))


def book(course):
    """The public opening book with this course's preset. Both seats get the same bottom."""
    from sim.match import openings
    out, change = deepcopy(openings()), course['opening']
    out['economy'].update(change['economy'])
    for name in ('balanced', 'rush'):
        out['plans'][name].update(deepcopy(change['plan']))
    out['start'].extend(deepcopy(change['start']))
    return out


def entries(course):
    out = builtin()
    for name, arm in course['arms'].items():
        options = dict(scope='period') if arm['kind'] == 'fixed' or 'scope' in arm else {}
        out['arm-'+name] = entry('siege-course-'+name, ORIGIN[arm['kind']], 'rush',
                                 siege=authority(arm), **options)
    return out


def prepare(course):
    """The pool and book, after matching the frozen public sources."""
    from sim.rules import Rules
    preset = book(course)
    require(course['rules'] == Rules.load().fingerprint and course['book'] == digest(preset),
            'the engine has other public rules or openings than this course')
    return Pool(entries(course)), preset


def start(pool, course, preset, job):
    """One Runner at tick 0 through the ordinary production path."""
    named = dict(job, subject='arm-'+job['subject'],
                 actors=['arm-'+job['subject'] if i == job['seat'] else n for i, n in enumerate(job['actors'], 1)])
    return games.setup(pool, named, period=course['period'], book=preset, source='synthetic')


def _paid(run, seat, wanted):
    jobs = [j for j in run.ledger.jobs if j['owner'] == seat and j['verb'] == 'train' and wanted(j['item'])]
    done = [j for j in jobs if j['paid'] is not None]
    return dict(requested=len(jobs), rejected=sum(not j['accepted'] for j in jobs), paid=len(done),
                spent=[sum(c) for c in zip(*(j['cost'] for j in done), strict=True)] or [0]*4,
                completed=sum(j['completed'] is not None for j in done),
                cancelled=sum(j['cancelled'] is not None for j in done),
                lost_in_queue=sum(j['lost'] is not None and j['completed'] is None for j in done),
                open=sum(j['completed'] is None and j['cancelled'] is None and j['lost'] is None for j in done))


def permits(rows, jobs, ram):
    """Which gate let every paid ram through, from the ledger. A stale permit was used up before."""
    paid, over, stale, last = Counter(), 0, 0, None
    for r in rows:
        gate = r['siege']['pace']
        n = sum(jobs[k]['verb'] == 'train' and ram(jobs[k]['item']) and jobs[k]['paid'] is not None for k in r['jobs'])
        if n:
            paid[gate['status']] += n
            over += gate['quota'] is not None and n > gate['quota']
            stale += gate['status'] == 'expired' and last is not None and gate['until'] <= last
            last = r['tick']
    return dict(paid=dict(paid), over_quota=over, stale=stale)


def waits(notes):
    """Why and for how long the bottom's further rams were left unordered. Counts are decision beats."""
    runs, last = [], False
    for n in notes:
        if n['deferred']:
            runs = [*runs[:-1], runs[-1]+1] if last else [*runs, 1]
        last = bool(n['deferred'])
    held = [n['pace'] for n in notes if n['deferred']]
    return dict(statuses=dict(Counter(n['pace']['status'] for n in notes)),
                beats=len(held), waits=len(runs), longest=max(runs, default=0),
                no_enemy_in_sight=sum(not p['threats'] for p in held),
                outnumbered=sum(p['threats'] > p['soldiers'] for p in held),
                no_known_site=sum(not p['goal'] for p in held),
                ram_in_queue=sum(p['queued'] > 0 for p in held),
                soldiers=dict(Counter(str(p['soldiers']) for p in held)),
                offered=sum(bool(n['pace']['breaches']) for n in notes))


def measure(run, seat, beats):
    """Referee facts of a stopped game. Read after play, so no controller can use them."""
    tools, types = siege.micro(), run.rules.types
    events, hz = run.session.referee_events(), run.session.hz
    born = {e['actor']: (e['owner'], e['kind_name'], e['hp']) for e in events if e['event'] == 'spawn'}
    friends = set(run.session.observe(seat).allies) | {seat}

    def ram(kind):
        return kind in types and tools._is_melee_ram(types[kind])

    def soldier(kind):
        return kind in types and tools._is_land_escort(types[kind])
    rams = {k for k, (owner, kind, _) in born.items() if owner == seat and ram(kind)}
    dead = {e['actor']: e for e in events if e['event'] == 'death'}
    makers = {p for s in types.values() for p in (s.producer, *s.producers) if p}
    targets = {}
    for e in events:
        if e['event'] != 'damage' or e['target'] not in born:
            continue
        owner, kind, _ = born[e['target']]
        if owner in friends or not types[kind].footprint or born.get(e['actor'], (None,))[0] != seat:
            continue
        row = targets.setdefault(e['target'], dict(id=e['target'], owner=owner, kind=kind, producer=kind in makers,
                                                   ram_damage=0, other_damage=0, first=e['tick']/hz))
        row['ram_damage' if e['actor'] in rams else 'other_damage'] += e['damage']
        row['hp'] = e['hp']
    for k, row in targets.items():
        row['destroyed'] = dead[k]['tick']/hz if k in dead else None
        row['by_ram'] = k in dead and dead[k]['source'] in rams
    refused = Counter()
    for r in run.ledger.rows:
        if r['seat'] == seat:
            for order, receipt in zip(r['issued'], r['receipts'], strict=True):
                if not receipt['accepted']:
                    who = 'ram' if order['actor'] in rams else 'other'
                    refused[f"{who}/{order['verb']}/{receipt['reason']}"] += 1
    rows = [r for r in run.ledger.rows if r['seat'] == seat]
    notes = [r['siege'] for r in rows]
    picks = [d for d in run.decisions if d['seat'] == seat]
    done, turn = run.session.done, run.session.turn
    out = dict(
        target=run.label(seat), status=turn.status, winners=list(turn.winners), seconds=run.session.time,
        natural=done and turn.status in ('win', 'draw'),
        rams=dict(_paid(run, seat, ram), fielded=len(rams), lost=len(rams & dead.keys()),
                  alive=len(rams-dead.keys()), **beats),
        escorts=_paid(run, seat, soldier),
        targets=sorted(targets.values(), key=lambda t: t['id']),
        ram_damage=sum(t['ram_damage'] for t in targets.values()),
        building_damage=sum(t['ram_damage']+t['other_damage'] for t in targets.values()),
        destroyed=sum(t['destroyed'] is not None for t in targets.values()),
        producers_destroyed=sum(t['destroyed'] is not None and t['producer'] for t in targets.values()),
        rejected=dict(sorted(refused.items())),
        escrow=dict(statuses=dict(Counter(n['status'] for n in notes)),
                    replanned=sum(n['replanned'] for n in notes),
                    offered=sum(bool(n['breaches']) for n in notes), deferred=sum(len(n['deferred']) for n in notes)),
        pace=dict(waits(notes), **permits(rows, run.ledger.jobs, ram)),
        actions=dict(sorted(Counter('/'.join(d['selected']) for d in picks).items())))
    require(out['rams']['paid'] == sum(out['rams'][k] for k in ('completed', 'cancelled', 'lost_in_queue', 'open')),
            'unbalanced ram production')
    return out


def play(pool, course, preset, job):
    """Play one frozen job to its own end and keep what is needed to replay it."""
    run, _ = start(pool, course, preset, job)
    seat, tools = job['seat'], siege.micro()
    beats = dict(beats=0, escorted=0, idle=0)
    while not run.session.done:
        run.step()
        own = [u for u in run.session.observe(seat).own if u.finished and not u.inside]
        types = run.rules.types
        rams = [u for u in own if tools._is_melee_ram(types[u.kind])]
        army = [u for u in own if tools._is_land_escort(types[u.kind])]
        beats['beats'] += len(rams)
        beats['escorted'] += sum(any(dist(u.pos, r.pos) <= siege.GUARD for u in army) for r in rams)
        beats['idle'] += sum(r.order.verb in ('guard', 'idle') for r in rams)
    return dict(job=job, pool=pool.identity, engine=pool.engine, match=run.match, hash=run.session.checksum,
                result=measure(run, seat, beats), snapshot=run.snapshot(),
                execution=run.ledger.rows, jobs=run.ledger.jobs)


def replay(pool, course, preset, row):
    """Rebuild a recorded game from its command tape, controllers and memory included."""
    from training.loop.runner import Runner
    _, bindings = start(pool, course, preset, row['job'])
    again = Runner.restore(row['snapshot'], bindings, expected=row['snapshot']['sha256'], engine=pool.engine)
    require(digest([again.ledger.rows, again.ledger.jobs]) == digest([row['execution'], row['jobs']])
            and again.session.checksum == row['hash'], 'replay changed the recorded game')
    return dict(game=row['hash'], job=row['job'])


def _task(args):
    """Resumable. A failure is recorded and counted, never read as a result."""
    engine, course, out, job, verify = args
    use_engine(engine)
    pool, preset = prepare(course)
    name = f"{digest(dict(pool=pool.identity, course=course, job=job))}.json.gz"
    path, receipt = Path(out)/'games'/name, Path(out)/'verified'/name
    try:
        if path.exists():
            row = archive.read(path)
            require(row['job'] == job and row['pool'] == pool.identity, 'cached game of another course')
        else:
            row = play(pool, course, preset, job)
            archive.write(path, row)
        if verify and not receipt.exists():
            archive.write(receipt, replay(pool, course, preset, archive.read(path)))
    except Exception as e:
        error = dict(job=job, pool=pool.identity, error=type(e).__name__, reason=str(e)[:512])
        archive.write(Path(out)/'failed'/f'{digest(error)}.json.gz', error)
        return None
    return name


def use_engine(engine):
    from tools.loop_reference import use_engine as pin
    checkout = str(Path(engine).resolve())
    if checkout not in sys.path:
        pin(engine)


def report(course, jobs, rows, failed, verified=0):
    """Per arm totals and matched differences. No pooled score and no strength claim."""
    require(len({digest(r['job']) for r in rows}) == len(rows)
            and {digest(r['job']) for r in rows} <= {digest(j) for j in jobs}, 'games of another schedule')
    cells = {}
    for r in rows:
        cells.setdefault(r['job']['pair'], {})[r['job']['subject']] = r['result']
    whole = {k: c for k, c in cells.items() if set(c) == set(course['arms'])}
    size = len(whole)
    foe = {j['pair']: j['opponent'] for j in jobs}

    def total(batch):
        pick = [b['rams'] for b in batch]
        return dict(
            games=len(batch), natural=sum(b['natural'] for b in batch),
            unresolved=sum(b['target'] == 'unresolved' for b in batch),
            outcomes=dict(Counter(b['target'] for b in batch)), endings=dict(Counter(b['status'] for b in batch)),
            rams={k: sum(p[k] for p in pick) for k in ('requested', 'rejected', 'paid', 'completed', 'cancelled',
                                                       'lost_in_queue', 'open', 'fielded', 'lost', 'alive',
                                                       'beats', 'escorted', 'idle')},
            escorts={k: sum(b['escorts'][k] for b in batch) for k in ('paid', 'completed')},
            **{k: sum(b[k] for b in batch) for k in ('ram_damage', 'building_damage', 'destroyed',
                                                    'producers_destroyed')},
            escrow={k: sum(b['escrow'][k] for b in batch) for k in ('replanned', 'offered', 'deferred')},
            statuses=dict(sum((Counter(b['escrow']['statuses']) for b in batch), Counter())),
            pace=dict({k: sum(b['pace'][k] for b in batch) for k in (
                'beats', 'waits', 'no_enemy_in_sight', 'outnumbered', 'no_known_site', 'ram_in_queue', 'offered',
                'over_quota', 'stale')},
                longest=max((b['pace']['longest'] for b in batch), default=0),
                **{k: dict(sum((Counter(b['pace'][k]) for b in batch), Counter()))
                   for k in ('statuses', 'soldiers', 'paid')}),
            rejected=dict(sum((Counter(b['rejected']) for b in batch), Counter())))

    def against(name, control, batch):
        def mean(f):
            return fmean(f(c[name])-f(c[control]) for c in batch)
        return dict(pairs=len(batch), **{k: mean(lambda r, k=k: r[k]) for k in (
            'ram_damage', 'building_damage', 'producers_destroyed', 'natural')},
            wins=mean(lambda r: r['target'] == 'win'), rams_paid=mean(lambda r: r['rams']['paid']), rams_lost=mean(lambda r: r['rams']['lost']))

    def matched(batch):
        return {f'{a}-{b}': against(a, b, batch) for a, b in (
            ('hold', 'audit'), ('push', 'audit'), ('push', 'hold'), ('audit', 'base'), ('hold', 'base'),
            ('threat', 'base'), ('threat', 'hold'), ('threat', 'push')) if batch and {a, b} <= set(course['arms'])}
    arms = {name: total([c[name] for c in cells.values() if name in c]) for name in course['arms']}
    gaps = {name: round(a['unresolved']/a['games'], 4) if a['games'] else None for name, a in arms.items()}
    coverage = len(rows) == len(jobs) and all(g is not None and g <= course['max_timeout'] for g in gaps.values())
    engines = sorted({r['engine'] for r in rows})
    kept = [a for n, a in arms.items() if course['arms'][n]['escrow'] == 'hold']
    # Fixed before any game. They only allow the original data stages to start, which judge on their own.
    checks = dict(all_played=len(rows) == len(jobs), one_version=len(engines) == 1, no_failure=not failed,
                  all_replayed=verified == len(jobs), natural_endings=coverage,
                  plan_kept=bool(rows) and not any(a['escrow']['replanned'] or a['pace']['over_quota']
                                                   or a['pace']['stale'] for a in kept))
    seed = {j['pair']: j['seed'] for j in jobs}
    return dict(
        schema='ab.loop.siege-report.v1', course=digest(course),
        scheduled=len(jobs), played=len(rows), failed=failed, missing=len(jobs)-len(rows), complete_pairs=size,
        verified=verified, arms=arms, unresolved=gaps,
        matched=matched(list(whole.values())),
        # A gain against one opponent family must not hide a loss against the other.
        by_opponent={o: dict(
            arms={n: total([c[n] for k, c in cells.items() if n in c and foe[k] == o]) for n in course['arms']},
            matched=matched([c for k, c in whole.items() if foe[k] == o])) for o in course['opponents']},
        # Mirrors and opponents of one opening are not independent. Count openings, not games.
        by_opening={str(n): matched([c for k, c in whole.items() if seed[k] == n]) for n in sorted(
            {seed[k] for k in whole})},
        authority={n: dict(authority(a), scope='period' if a['kind'] == 'fixed' or 'scope' in a else 'order')
                   for n, a in course['arms'].items()},
        experimental=sorted(n for n, a in course['arms'].items() if siege.experimental(authority(a))),
        terminal_coverage='sufficient' if coverage else 'insufficient',
        precheck=dict(checks, passed=all(checks.values())), engines=engines, training_eligible=False,
        interpretation='Matched public scenes with visible rules. Not a win rate, a policy gain or real-game evidence.')


def collect(course, jobs, out):
    root = Path(out)
    rows = [archive.read(p) for p in sorted((root/'games').glob('*.json.gz'))]
    done = {digest(r['job']) for r in rows}
    errors = [archive.read(p) for p in sorted((root/'failed').glob('*.json.gz'))]
    known = {(r['hash'], digest(r['job'])) for r in rows}
    receipts = [archive.read(p) for p in sorted((root/'verified').glob('*.json.gz'))]
    require(all((v['game'], digest(v['job'])) in known for v in receipts), 'replay receipt of another game')
    # Report every failure, also one that a later attempt got past.
    failed = [dict(job=digest(e['job']), played=digest(e['job']) in done, error=e['error'], reason=e['reason'])
              for e in errors]
    return report(course, jobs, rows, failed, len(receipts))


def same(out, other):
    """Compare the physical end state of games two versions of this code played from one schedule."""
    new, old = ({digest(r['job']): r for r in map(archive.read, sorted((Path(d)/'games').glob('*.json.gz')))}
                for d in (out, other))
    both = sorted(new.keys() & old.keys())
    return dict(compared=len(both), only_new=len(new.keys()-old.keys()), only_old=len(old.keys()-new.keys()),
                different=[new[k]['job'] for k in both if new[k]['hash'] != old[k]['hash']])


def _show(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_siege_course', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('plan', 'check', 'profile', 'run', 'report', 'same'))
    parser.add_argument('--course', type=Path, default=COURSE)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--other', type=Path, help='an earlier output folder of the same course, for same')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--opponent', help='only the matched openings against this opponent, the report stays partial')
    parser.add_argument('--pairs', type=int, help='only the first N matched openings, the report stays partial')
    parser.add_argument('--verify', action='store_true', help='replay every game from its snapshot as well')
    args = parser.parse_args(argv)
    course = load(args.course)
    jobs = schedule(course)
    require(args.opponent is None or args.opponent in course['opponents'], 'no such opponent in this course')
    pairs = list(dict.fromkeys(j['pair'] for j in jobs if args.opponent in (None, j['opponent'])))
    require(args.engine or args.stage in ('plan', 'report', 'same'), 'this stage needs --engine')
    require(args.out or args.stage in ('plan', 'check'), 'this stage needs --out')
    require(args.workers > 0 and (args.pairs is None or 0 < args.pairs <= len(pairs)), 'invalid budget')
    if args.stage == 'same':
        require(args.other, 'this stage needs --other')
        _show(same(args.out, args.other))
        return
    if args.stage == 'plan':
        _show(dict(course=digest(course), games=len(jobs), pairs=len(pairs), arms=course['arms'],
                   seeds=sorted({j['seed'] for j in jobs}), opponents=course['opponents'],
                   mirrors=[False, True], case=course['case'], schedule=digest(jobs)))
        return
    if args.stage == 'report':
        _show(collect(course, jobs, args.out))
        return
    use_engine(args.engine)
    pool, preset = prepare(course)
    if args.stage == 'profile':
        from sim.rules import Rules
        args.out.mkdir(parents=True, exist_ok=True)
        for name, value in (('match.rules.json', Rules.load().export()), ('combined.json', preset)):
            with (args.out/name).open('x', encoding='utf8') as f:
                json.dump(value, f, ensure_ascii=False)
        _show(dict(rules=course['rules'], book=course['book'], out=str(args.out)))
        return
    if args.stage == 'check':
        for job in jobs:
            require(partition(job['family'], job['salt']) == 'train', 'opening in wrong partition')
            run, _ = start(pool, course, preset, job)
            run.preview(job['seat'])
            require(run.session.tick == 0, 'a check must not play')
        _show(dict(openings=len(jobs), ticks=0, engine=pool.engine))
        return
    chosen = [j for j in jobs if j['pair'] in pairs[:args.pairs]]
    tasks = [(str(args.engine), course, str(args.out), j, args.verify) for j in chosen]
    archive.write(args.out/'schedule.json.gz', dict(course=course, jobs=jobs, pool=pool.identity, engine=pool.engine))

    def note(stream):
        for i, name in enumerate(stream, 1):
            print(json.dumps(dict(done=i, of=len(tasks), game=name)), file=sys.stderr, flush=True)
    if args.workers == 1:
        note(map(_task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            note(ex.map(_task, tasks))
    _show(collect(course, jobs, args.out))


if __name__ == '__main__':
    # Spawned workers must not re-import this file through AOE2_sim's own tools package.
    __spec__ = None
    main()
