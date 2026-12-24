"""Paired public siege course on the real training Runner. Diagnosis only, never a training set.

python -m tools.loop_siege_course plan                      schedule and digests, no engine needed
python -m tools.loop_siege_course check --engine DIR        build every opening at tick 0, no step
python -m tools.loop_siege_course profile --engine DIR --out DIR   rules and book for training.loop
python -m tools.loop_siege_course run --engine DIR --out DIR --workers N [--opponent NAME] [--pairs N] [--verify]
python -m tools.loop_siege_course verify --engine DIR --out DIR --workers N [--code DIR]   replay only, play nothing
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
hold only, under one authority, before any training. siege-course-v4.json does the same on the
simulator it names. Courses without an engine were played on AOE2_sim 85603a49 and need it still.
An unresolved game stays unresolved. A failed game stays in the denominator.
--verify also explains every unresolved game from its replay. The explanation is never a result:
no outcome, precheck or gate reads it.

An output folder belongs to one course, code and engine. After any change of training/loop an
older folder needs its original code: verify --code takes that checkout. It keeps every old byte.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec
import json
from math import dist
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import zlib

from training.loop import archive, games, siege
from training.loop.actions import ACTIONS
from training.loop.pool import Pool, build_id, builtin, entry
from training.loop.protocol import digest, outcome, require, unseal
from training.loop.runner import Runner
from training.loop.splits import partition

# Absent only when --code runs this file with the original training/loop of an older folder.
engines = import_module('training.loop.engines') if find_spec('training.loop.engines') else None

COURSE = Path(__file__).resolve().parents[1]/'experiments/learning/siege-course-v1.json'
SCHEMA = 'ab.loop.siege-course.v1'
# Also names its engine, both seats' controllers and the openings that were seen before.
PINNED = 'ab.loop.siege-course.v2'
STAGE = 'siege-course'
ORIGIN = dict(base='sim-proxy', fixed='visible-rule')
PROOF = 'ab.loop.siege-proof.v1'
DIAGNOSIS = 'ab.loop.siege-diagnosis.v1'
# A replay proof is stored beside its game's name. The second folder is for games whose first one
# already holds a receipt from before the full proof. Those receipts stay, but prove nothing.
PROOFS = ('verified', 'reverified')
CAUSES = ('storage-blocked', 'progressing', 'tactical-stall', 'insufficient-evidence')
# Fixed windows before the end, in game seconds. A gathering trip is far shorter than HELD, and
# PACE spans several waves. Fixed before any v3 game was explained.
HELD, PACE = 300, 600
FLOWS = ('delivered', 'refund', 'spent')
DAMAGED = (OSError, EOFError, zlib.error, ValueError)


def load(path=COURSE):
    c = json.loads(Path(path).read_bytes())
    more = {'engine', 'known', 'controllers'} if c['schema'] == PINNED else set()
    require(c['schema'] in (SCHEMA, PINNED) and set(c)-more == {
        'schema', 'name', 'salt', 'first_seed', 'openings', 'period', 'max_timeout', 'case', 'opponents',
        'arms', 'opening', 'rules', 'book'} and more <= set(c) and set(c['opening']) == {'economy', 'plan', 'start'},
        'unknown siege course')
    for arm in c['arms'].values():
        require(set(arm)-{'pace', 'scope'} == {'kind', 'escrow', 'escorts'} and arm['kind'] in ORIGIN
                and arm.get('scope', 'period') == 'period', 'unknown course arm')
        authority(arm)
    if more:
        require(engines is not None, 'this course needs code that can check its engine')
        pin, actors = engines.settings(c['engine']), entries(c)
        require(pin['rules'] == c['rules'], 'the course has other rules than its engine')
        require(c['controllers'] == {n: actors[n] for n in [*('arm-'+a for a in c['arms']), *c['opponents']]},
                'this code gives a seat another controller than the course')
    return c


def authority(arm):
    return siege.plan(arm['escrow'], arm['escorts'], arm.get('pace', 'count'))


def schedule(course):
    """Seeds, seats, mirrors and opponents. Pure, and grouped by matched opening."""
    known = course.get('known', [])
    seeds = [*known, *games.allocate(course['first_seed'], dict(train=course['openings']), course['salt'])['train']]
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
    """The pool and book, after matching the exact engine and the frozen public sources."""
    from sim.rules import Rules
    if engines is not None:
        engines.running(course.get('engine', engines.ORIGINAL))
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


def tally(run, seat, beats):
    """Count the rams in the field after one beat, and those with company."""
    tools, types = siege.micro(), run.rules.types
    own = [u for u in run.session.observe(seat).own if u.finished and not u.inside]
    rams = [u for u in own if tools._is_melee_ram(types[u.kind])]
    army = [u for u in own if tools._is_land_escort(types[u.kind])]
    beats['beats'] += len(rams)
    beats['escorted'] += sum(any(dist(u.pos, r.pos) <= siege.GUARD for u in army) for r in rams)
    beats['idle'] += sum(r.order.verb in ('guard', 'idle') for r in rams)


def play(pool, course, preset, job):
    """Play one frozen job to its own end and keep what is needed to replay it."""
    run, _ = start(pool, course, preset, job)
    seat, beats = job['seat'], dict(beats=0, escorted=0, idle=0)
    while not run.session.done:
        run.step()
        tally(run, seat, beats)
    # The build opens the engine digest, so a report can match it with the course's engine.
    build = dict(build=build_id()) if 'engine' in course else {}
    return dict(job=job, pool=pool.identity, engine=pool.engine, match=run.match, hash=run.session.checksum,
                result=measure(run, seat, beats), snapshot=run.snapshot(),
                execution=run.ledger.rows, jobs=run.ledger.jobs, **build)


class Watched(Runner):
    """A replay that also notes what the archive does not hold. Nothing that decides can read it."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beats = {k: dict(beats=0, escorted=0, idle=0) for k in self.session.seats}
        self.trail = [self._sample()]

    def step(self, forced=None, *, ticks=None):
        turn = super().step(forced, ticks=ticks)
        for seat, beats in self.beats.items():
            tally(self, seat, beats)
        self.trail.append(self._sample())
        return turn

    def _sample(self):
        world = self.session._world
        makers = Counter()
        for u in world.units.values():
            if u.kind in world._producers and not u.builders_needed:
                makers[u.owner] += u.hp
        return dict(tick=world.tick, mark=len(world.events), seats={
            k: dict(stock=list(p.stock), makers=makers[k], **{f: list(p.totals.get(f, (0,)*4)) for f in FLOWS})
            for k, p in world.players.items()})


def replay(pool, course, preset, row):
    """Rebuild a recorded game from its command tape, controllers and memory included."""
    _, bindings = start(pool, course, preset, row['job'])
    again = Watched.restore(row['snapshot'], bindings, expected=row['snapshot']['sha256'], engine=pool.engine)
    seat = row['job']['seat']
    require(digest([again.ledger.rows, again.ledger.jobs]) == digest([row['execution'], row['jobs']])
            and again.session.checksum == row['hash'], 'replay changed the recorded game')
    require(digest(measure(again, seat, again.beats[seat])) == digest(row['result']),
            'replay changed the recorded result')
    return again


def game_name(course, pool, job):
    """One file name per task and code version, for the game, its proof and its diagnosis."""
    return f"{digest(dict(pool=pool, course=course, job=job))}.json.gz"


def evidence(course, row):
    """Everything a replay proof is about. Equal end states of two tasks stay two proofs."""
    return dict(schema=PROOF, course=digest(course), job=row['job'], pool=row['pool'], engine=row['engine'],
                match=row['match'], game=row['hash'], snapshot=row['snapshot']['sha256'],
                execution=digest([row['execution'], row['jobs']]), result=digest(row['result']))


def recorded(course, row):
    """The sealed snapshot must describe this very job, end state and ledger. Needs no engine."""
    job, end, body = row['job'], row['result'], unseal(row['snapshot'])
    header = {k: v for k, v in body.items() if k not in ('tape', 'session', 'memory', 'execution', 'branch')}
    spec, pool = json.loads(body['specification']), entries(course)
    names = ['arm-'+a if i == job['seat'] else a for i, a in enumerate(job['actors'], 1)]
    game = dict(job['case']['game'], strategies=[pool[n]['strategy'] for n in names])
    require(digest(header) == row['match'] == body['branch'] and body['engine'] == row['engine']
            and body['session'] == row['hash'] and body['execution'] == digest([row['execution'], row['jobs']]),
            'the recorded game contradicts its own snapshot')
    require([spec['seed'], spec['reverse'], digest(spec['rules']), digest(spec['book']),
             {k: spec['config'].get(k) for k in game}]
            == [job['seed'], job['reverse'], course['rules'], course['book'], game]
            and [body['family'], body['salt'], body['period'], body['players']]
            == [job['family'], job['salt'], course['period'],
                {str(i): pool[n]['controller'] for i, n in enumerate(names, 1)}],
            'the recorded game is not the scheduled match')
    require(end['target'] == outcome(end['status'], end['winners'], job['seat'])
            and end['natural'] == (end['status'] in ('win', 'draw')), 'contradictory recorded ending')
    if 'engine' in course:
        build = row.get('build')
        require(isinstance(build, dict) and digest(build) == row['engine']
                and build.get('sim') == course['engine']['build'], "not played on the course's engine")


def _window(run, owners, span):
    """What each seat really did in the last span seconds, from engine totals, events and receipts."""
    world, hz = run.session._world, run.session.hz
    types, last = run.rules.types, run.trail[-1]
    first = next((s for s in reversed(run.trail) if s['tick'] <= last['tick']-span*hz), run.trail[0])
    out = {k: dict(done=Counter(), dealt=Counter(), taken=Counter(), lost=Counter(), razed=0) for k in world.players}

    def part(uid):
        return 'buildings' if types[owners[uid][1]].footprint else 'units'
    for e in world.events[first['mark']:]:
        op = e['event']
        if op in ('trained', 'constructed', 'researched'):
            out[e['owner']]['done'][op] += 1
        elif op in ('damage', 'death') and e['actor' if op == 'death' else 'target'] in owners:
            victim, source = (e['actor'], e['source']) if op == 'death' else (e['target'], e['actor'])
            owner, by = owners[victim][0], owners.get(source, (None,))[0]
            hostile = by is not None and not world.allied(by, owner)
            if op == 'death':
                out[owner]['lost'][part(victim)] += 1
                if hostile and part(victim) == 'buildings':
                    out[by]['razed'] += 1
            elif hostile:
                out[by]['dealt'][part(victim)] += e['damage']
                out[owner]['taken'][part(victim)] += e['damage']
    for k, row in out.items():
        a, b = first['seats'][k], last['seats'][k]
        flow = {f: [y-x for x, y in zip(a[f], b[f], strict=True)] for f in FLOWS}
        rows = [r for r in run.ledger.rows if r['seat'] == k and r['tick'] >= first['tick']]
        answers = [x['accepted'] for r in rows for x in r['receipts']]
        changes = zip(a['stock'], b['stock'], *flow.values(), strict=True)
        row.update({n: dict(v) for n, v in row.items() if isinstance(v, Counter)}, **flow,
                   stock=[a['stock'], b['stock']], producer_hp=[a['makers'], b['makers']],
                   # Trade or tribute would show here. The engine books everything else.
                   unexplained=[y-x-got-back+out for x, y, got, back, out in changes],
                   orders=dict(beats=len(rows), delegated=sum(r['permission'] == 'delegate' for r in rows),
                               issued=len(answers), accepted=sum(answers)))
    return dict(seconds=(last['tick']-first['tick'])/hz, seats=out)


def _standing(run, seat):
    """What one seat has left at the end, from the referee's world."""
    from sim.economy import unlocked
    from sim.rules import RESOURCES
    world, hz = run.session._world, run.session.hz
    p = world.players[seat]
    own = [(u, world.spec(u)) for u in world.units.values() if u.owner == seat]
    ready = [(u, s) for u, s in own if not u.builders_needed]
    crew = [(u, s) for u, s in ready if s.gathers and not s.footprint]
    loaded = [(u, s) for u, s in crew if u.cargo]

    def accepted(u, medium, places):
        return any(s.medium == medium and u.cargo_kind in s.accepts for _, s in places)

    def cargo(units):
        return [sum(u.cargo for u, _ in units if u.cargo_kind == r) for r in RESOURCES]
    stranded = [(u, s) for u, s in loaded if not accepted(u, s.medium, ready)]
    needed = {(s.medium, u.cargo_kind) for u, s in stranded}
    sites = [(u, s) for u, s in own if u.builders_needed and not u.renewing]
    open_jobs = [j for j in run.ledger.jobs if j['owner'] == seat and j['paid'] is not None
                 and j['completed'] is None and j['cancelled'] is None and j['lost'] is None]
    same = Counter(j['actor'] for j in open_jobs) == Counter({u.id: len(u.queue) for u, _ in own if u.queue})
    return dict(
        stock=list(p.stock), age=p.age, pop=p.pop, limit=p.limit,
        alive=dict(sorted(Counter(u.kind for u, _ in ready).items())),
        foundations=dict(sorted(Counter(u.kind for u, _ in sites).items())),
        producers=dict(sorted(Counter(u.kind for u, s in ready if u.kind in world._producers).items())),
        depots=dict(sorted(Counter(u.kind for u, s in ready if s.accepts).items())),
        workers=dict(alive=len(crew), loaded=len(loaded), full=sum(u.cargo >= s.capacity for u, s in loaded),
                     cargo=cargo(loaded), stranded=len(stranded), stranded_cargo=cargo(stranded),
                     orders=dict(sorted(Counter(u.order.verb for u, _ in crew).items()))),
        depot_in_progress=any(s.medium == m and r in s.accepts for _, s in sites for m, r in needed),
        # Legal by age, buildings and stock alone. Whether a free site is known is not checked.
        affordable_depots=sorted(n for n, s in p.types.items() if s.footprint and unlocked(world, p, s)
                                 and any(s.medium == m and r in s.accepts for m, r in needed)
                                 and all(a >= b for a, b in zip(p.stock, s.cost, strict=True))),
        paid_queue=[dict(item=j['item'], paid=j['paid']/hz, cost=j['cost']) for j in open_jobs] if same else 'unknown')


def _menu(run, seat, since):
    """What the seat's own menu allowed and refused, as recorded when it decided."""
    picks = [d for d in run.decisions if d['seat'] == seat and d['tick'] >= since]

    def label(i):
        return '/'.join(ACTIONS[i]) if i < len(ACTIONS) else f'extra-{i}'
    return dict(decisions=len(picks),
                allowed=dict(sorted(Counter(label(i) for d in picks for i, ok in enumerate(d['mask']) if ok).items())),
                chosen=dict(sorted(Counter(label(d['action']) for d in picks).items())),
                refused=dict(sorted(Counter(r for d in picks for r in d['blocked'].values()).items())))


def diagnose(run):
    """Why a replayed game was still open at its limit. Referee facts, read after play, never a result."""
    from sim.timeout_report import summarize
    world, hz = run.session._world, run.session.hz
    require(run.session.turn.status == 'timeout', 'only an unresolved game needs a diagnosis')
    engine = summarize(world, recent_s=HELD)
    owners = {e['actor']: (e['owner'], e['kind_name']) for e in world.events if e['event'] == 'spawn'}
    windows = {span: _window(run, owners, span) for span in (HELD, PACE)}
    last = {k: dict.fromkeys(('delivery', 'payment', 'building_damage')) for k in world.players}
    for e in world.events:
        what = ('delivery' if e['event'] == 'delivery' else 'payment' if 'cost' in e else
                'building_damage' if e['event'] == 'damage' and e['damage'] and e['target'] in owners
                and run.rules.types[owners[e['target']][1]].footprint else None)
        if what and e['actor'] in owners and not (
                what == 'building_damage' and world.allied(owners[e['actor']][0], owners[e['target']][0])):
            last[owners[e['actor']][0]][what] = e['tick']/hz
    missing = [] if engine['trace']['complete'] else [f"events-{engine['trace']['reason']}"]
    missing += [f'history-under-{n}s' for n, w in windows.items() if w['seconds'] < n]
    missing += [f'stock-unexplained:{k}' for k in world.players
                if any(any(w['seats'][k]['unexplained']) for w in windows.values())]
    seats = {str(k): dict(
        _standing(run, k), last=last[k],
        production={n: engine['players'][str(k)]['production'][n] for n in ('can_continue_producing', 'blockers')},
        menu=_menu(run, k, run.session.tick-HELD*hz),
        windows={str(span): w['seats'][k] for span, w in windows.items()}) for k in world.players}
    facts = dict(seconds=run.session.time, limit=world.limit/hz, engine=engine['attribution'], seats=seats)
    return dict(schema=DIAGNOSIS, **classify(facts, missing), **facts)


def classify(facts, missing=()):
    """The first cause whose evidence is complete. All signals stay listed. Never a winner."""
    signals = []
    for k, seat in facts['seats'].items():
        held, pace, crew = seat['windows'][str(HELD)], seat['windows'][str(PACE)], seat['workers']
        if not any(held['delivered']) and crew['loaded']:
            # Cargo without any place for it, or cargo that simply was not brought back.
            blocked = crew['stranded'] and not seat['depot_in_progress']
            signals.append(f"{'storage-blocked' if blocked else 'cargo-undelivered'}:{k}")
        before, after = pace['producer_hp']
        # At this pace the rest would fall within one more match limit, repairs and new buildings included.
        if before and pace['taken'].get('buildings') and before-after >= before*PACE/facts['limit']:
            signals.append(f'losing-producers:{k}')
        if any(held['delivered']) or any(held['spent']) or held['done']:
            signals.append(f'working:{k}')
        if any(pace['dealt'].values()):
            signals.append(f'attacking:{k}')
    seen = {s.partition(':')[0] for s in signals}
    cause = ('storage-blocked' if 'storage-blocked' in seen else 'progressing' if 'losing-producers' in seen else
             'tactical-stall' if seen & {'working', 'attacking'} else 'insufficient-evidence')
    missing = list(missing) or (['no-known-cause'] if cause == 'insufficient-evidence' else [])
    return dict(cause='insufficient-evidence' if missing else cause, signals=signals, missing=missing)


def unexplained(reason):
    return dict(schema=DIAGNOSIS, cause='insufficient-evidence', signals=[], missing=[reason])


def _verify(pool, course, preset, out, name):
    """Replay once for whatever is still missing: the proof, and why an unresolved game stayed open."""
    row = archive.read(out/'games'/name)
    recorded(course, row)
    proof, receipt, note = evidence(course, row), out/PROOFS[0]/name, out/'diagnosed'/name
    if receipt.exists() and 'schema' not in archive.read(receipt):
        receipt = out/PROOFS[1]/name
    explain = row['result']['target'] == 'unresolved' and not note.exists()
    if receipt.exists() and archive.read(receipt) == proof and not explain:
        return
    run = replay(pool, course, preset, row)
    archive.write(receipt, proof)  # refuses to replace other content
    if explain:
        try:
            found = diagnose(run)
        except Exception as e:
            # The game and its replay are sound. A diagnosis that failed is missing, not a failed game.
            print(json.dumps(dict(undiagnosed=name, error=type(e).__name__, reason=str(e)[:512])),
                  file=sys.stderr, flush=True)
        else:
            archive.write(note, dict(proof=proof, diagnosis=found))


def _task(args):
    """Resumable. A failure is recorded and counted, never read as a result."""
    engine, course, out, job, verify = args
    use_engine(engine)
    pool, preset = prepare(course)
    name = game_name(course, pool.identity, job)
    path = Path(out)/'games'/name
    try:
        if path.exists() or engines is None:  # the original code of an older folder never plays
            row = archive.read(path)
            require(row['job'] == job and row['pool'] == pool.identity, 'cached game of another course')
        else:
            row = play(pool, course, preset, job)
            archive.write(path, row)
        if verify:
            _verify(pool, course, preset, Path(out), name)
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


def report(course, jobs, rows, failed, proofs=None, notes=None, version=None):
    """Per arm totals and matched differences. No pooled score and no strength claim.

    proofs is what prove() found. notes explain unresolved games and change no other field.
    """
    proofs = proofs or dict(proven=[], legacy=0, rejected=[])
    require(len({digest(r['job']) for r in rows}) == len(rows)
            and {digest(r['job']) for r in rows} <= {digest(j) for j in jobs}, 'games of another schedule')
    cells, seed = {}, {j['pair']: j['seed'] for j in jobs}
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
    limit, known = course['max_timeout'], course.get('known', [])
    coverage = len(rows) == len(jobs) and all(g is not None and g <= limit for g in gaps.values())
    # An opening that was looked at before can neither fill nor hide a gap in the new ones.
    fresh = {name: total([c[name] for k, c in cells.items() if name in c and seed[k] not in known])
             for name in arms} if known else {}
    gaps_new = {n: round(a['unresolved']/a['games'], 4) if a['games'] else None for n, a in fresh.items()}
    coverage = coverage and all(g is not None and g <= limit for g in gaps_new.values())
    engines = sorted({r['engine'] for r in rows})
    versions = {(r['pool'], r['engine']) for r in rows} | ({version} if version else set())
    planned, proven = {digest(j) for j in jobs}, set(proofs['proven'])
    kept = [a for n, a in arms.items() if course['arms'][n]['escrow'] == 'hold']
    # Fixed before any game. They only allow the original data stages to start, which judge on their own.
    replayed = proven == planned and not proofs['rejected']
    # A recorded ending counts here only once its own replay repeated it.
    checks = dict(all_played=len(rows) == len(jobs), one_version=len(versions) == 1, no_failure=not failed,
                  all_replayed=replayed, natural_endings=coverage and replayed,
                  plan_kept=bool(rows) and not any(a['escrow']['replanned'] or a['pace']['over_quota']
                                                   or a['pace']['stale'] for a in kept))
    still = [dict({k: r['job'][k] for k in ('seed', 'opponent', 'reverse', 'seat', 'subject')},
                  **(notes or {}).get(digest(r['job']), unexplained('not-replayed')))
             for r in rows if r['result']['target'] == 'unresolved']
    return dict(
        schema='ab.loop.siege-report.v1', course=digest(course),
        scheduled=len(jobs), played=len(rows), failed=failed, missing=len(jobs)-len(rows), complete_pairs=size,
        verified=len(proven), proofs=dict(legacy=proofs['legacy'], rejected=proofs['rejected'],
                                          unproven=sum(digest(r['job']) not in proven for r in rows)),
        arms=arms, unresolved=gaps,
        **(dict(known_openings=known, unresolved_new=gaps_new) if known else {}),
        # Explanations only. They decide no game and appear in no check.
        undecided=dict(games=still, causes={
            n: dict(Counter(g['cause'] for g in still if g['subject'] == n)) for n in course['arms']}),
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


def _differences(found, wanted):
    return sorted(k for k in {*found, *wanted} if k not in found or k not in wanted or found[k] != wanted[k])


def prove(course, rows, root):
    """Bind each replay proof to one played task. rows maps the only valid file names to the games.

    A copied, foreign, stale, repeated or altered proof proves nothing, and its presence fails the
    check. A receipt from before the full proof does not cover the result. It is counted, no more.
    """
    proven, legacy, rejected = [], 0, []
    for folder in PROOFS:
        for p in sorted((Path(root)/folder).glob('*.json.gz')):
            row, reason, old = rows.get(p.name), None, False
            try:
                found = archive.read(p)
                require(isinstance(found, dict), 'not a proof')
            except DAMAGED:
                reason = 'unreadable'
            else:
                if row is None:
                    reason = 'no-such-game'
                else:
                    wanted, old = evidence(course, row), folder == PROOFS[0] and 'schema' not in found
                    if old:
                        wanted = {k: wanted[k] for k in ('game', 'job')}
                    wrong = _differences(found, wanted)
                    reason = ('different-'+'-'.join(wrong) if wrong else
                              'repeated' if digest(row['job']) in proven else None)
            if reason:
                rejected.append(dict(file=p.name if folder == PROOFS[0] else f'{folder}/{p.name}', reason=reason))
            elif old:
                legacy += 1
            else:
                proven.append(digest(row['job']))
    return dict(proven=proven, legacy=legacy, rejected=rejected)


def explain(course, rows, folder):
    """The stored diagnosis of every unresolved game, or why there is none."""
    out = {}
    for name, row in rows.items():
        if row['result']['target'] != 'unresolved':
            continue
        note = unexplained('not-replayed')
        if (Path(folder)/name).exists():
            try:
                found = archive.read(Path(folder)/name)
                wrong = _differences(found['proof'], evidence(course, row))
                note = found['diagnosis']
                if wrong:
                    note = unexplained('diagnosis-of-different-'+'-'.join(wrong))
                elif note['schema'] != DIAGNOSIS or note['cause'] not in CAUSES:
                    note = unexplained('other-diagnosis-version')
            except (*DAMAGED, KeyError, TypeError):
                note = unexplained('diagnosis-unreadable')
        out[digest(row['job'])] = note
    return out


def collect(course, jobs, out):
    root, rows, version = Path(out), {}, None
    for p in sorted((root/'games').glob('*.json.gz')):
        row = rows[p.name] = archive.read(p)
        require(p.name == game_name(course, row['pool'], row['job']), f'game file of another task: {p.name}')
        recorded(course, row)
    if (root/'schedule.json.gz').exists():
        frozen = archive.read(root/'schedule.json.gz')
        require(frozen['course'] == course and {digest(j) for j in jobs} <= {digest(j) for j in frozen['jobs']},
                'the output folder was frozen for another schedule')
        version = frozen['pool'], frozen['engine']
    done = {digest(r['job']) for r in rows.values()}
    errors = [archive.read(p) for p in sorted((root/'failed').glob('*.json.gz'))]
    # Report every failure, also one that a later attempt got past.
    failed = [dict(job=digest(e['job']), played=digest(e['job']) in done, error=e['error'], reason=e['reason'])
              for e in errors]
    return report(course, jobs, list(rows.values()), failed, prove(course, rows, root),
                  explain(course, rows, root/'diagnosed'), version)


def same(out, other):
    """Compare the physical end state of games two versions of this code played from one schedule."""
    new, old = ({digest(r['job']): r for r in map(archive.read, sorted((Path(d)/'games').glob('*.json.gz')))}
                for d in (out, other))
    both = sorted(new.keys() & old.keys())
    return dict(compared=len(both), only_new=len(new.keys()-old.keys()), only_old=len(old.keys()-new.keys()),
                different=[new[k]['job'] for k in both if new[k]['hash'] != old[k]['hash']])


def claim(course, jobs, pool, out, *, new):
    """One output folder holds one course, code and engine. Nothing old is ever reused under a new one."""
    path = Path(out)/'schedule.json.gz'
    wanted = dict(course=course, jobs=jobs, pool=pool.identity, engine=pool.engine)
    if path.exists():
        found = archive.read(path)
        wrong = _differences(*({k: digest(v) for k, v in d.items()} for d in (found, wanted)))
        require(not wrong, f"{out} was recorded with another {', '.join(wrong)}. Use a new folder for new games, "
                           'or verify the old ones with their original engine and code (--code)')
        return
    require(new and not (Path(out)/'games').exists(), f'no frozen schedule in {out}')
    archive.write(path, wanted)


def _original(args):
    """Run verify again in a process that imports training.loop from the archive's own checkout."""
    code = args.code.resolve()
    require((code/'training/loop/runner.py').is_file(), f'no training/loop in {code}')
    done = subprocess.run([sys.executable, '-P', '-B', str(Path(__file__).resolve()), 'verify', '--course',
                           str(args.course.resolve()), '--engine', str(args.engine.resolve()), '--out',
                           str(args.out.resolve()), '--workers', str(args.workers)],
                          env=dict(os.environ, PYTHONPATH=str(code)), check=False)
    if done.returncode:
        raise SystemExit(done.returncode)


def _show(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_siege_course', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('plan', 'check', 'profile', 'run', 'verify', 'report', 'same'))
    parser.add_argument('--course', type=Path, default=COURSE)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--other', type=Path, help='an earlier output folder of the same course, for same')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--opponent', help='only the matched openings against this opponent, the report stays partial')
    parser.add_argument('--pairs', type=int, help='only the first N matched openings, the report stays partial')
    parser.add_argument('--code', type=Path, help='verify only: the BOT checkout that recorded this folder')
    parser.add_argument('--verify', action='store_true',
                        help='replay every game from its snapshot, and explain the unresolved ones')
    args = parser.parse_args(argv)
    course = load(args.course)
    jobs = schedule(course)
    require(args.opponent is None or args.opponent in course['opponents'], 'no such opponent in this course')
    pairs = list(dict.fromkeys(j['pair'] for j in jobs if args.opponent in (None, j['opponent'])))
    require(args.engine or args.stage in ('plan', 'report', 'same'), 'this stage needs --engine')
    require(args.out or args.stage in ('plan', 'check'), 'this stage needs --out')
    require(args.code is None or args.stage == 'verify', '--code is for verify')
    require(args.workers > 0 and (args.pairs is None or 0 < args.pairs <= len(pairs)), 'invalid budget')
    if args.stage == 'same':
        require(args.other, 'this stage needs --other')
        _show(same(args.out, args.other))
        return
    if args.stage == 'plan':
        _show(dict(course=digest(course), games=len(jobs), pairs=len(pairs), arms=course['arms'],
                   seeds=sorted({j['seed'] for j in jobs}), opponents=course['opponents'],
                   mirrors=[False, True], case=course['case'], schedule=digest(jobs),
                   engine=course.get('engine', engines.ORIGINAL)['revision'], known=course.get('known', [])))
        return
    if args.stage == 'report':
        _show(collect(course, jobs, args.out))
        return
    if engines is not None:
        engines.checkout(args.engine, course.get('engine', engines.ORIGINAL))
    if args.code:
        _original(args)
        return
    require(engines is not None or args.stage == 'verify', 'this code can only verify the games it recorded')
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
    replaying = args.stage == 'verify'
    claim(course, jobs, pool, args.out, new=not replaying)
    chosen = [j for j in jobs if j['pair'] in pairs[:args.pairs]
              and (not replaying or (args.out/'games'/game_name(course, pool.identity, j)).exists())]
    tasks = [(str(args.engine), course, str(args.out), j, args.verify or replaying) for j in chosen]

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
