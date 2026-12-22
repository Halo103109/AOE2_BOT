"""Frozen full-match comparison of economy policies on matched starts, in three stages."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from time import monotonic

from tools import net_eco_mentor as mentor, net_eco_teacher, net_finish, net_opening, net_ramp
from . import arena, batch, holdout, labels, policy

FREEZE = '148f3393559885b535ef2cd9e61bad8ff99d38e563e8d82913deb973764fef6b'
PROFILE = {'combined.json': '3bed09bc2e2cc14acc89cd2eb3a9fc3f705d845c73dde3101e81a3cfe6def101',
           'match.rules.json': '916ba9b1e8d7dc36ca8a0e8709218f896faf1ce3a6d439c759acc37461347575'}
ARMS = ('A', 'B', 'C0', 'C', 'D', 'D2')
COMMON = ('R', 'Q')
TEACHERS = ('T', 'H')
STAGES = ('common', 'mutual', 'teachers')
SEEDS = range(807000, 807064)
PILOT = (806002,)
LIMIT = 180 * 60
CHECKPOINTS = (20, 25)
SETTINGS = dict(terrain='open', cap=200, limit_s=LIMIT, interval=arena.CONTROL_S,
                hz=2, stock=[200, 200, 100, 200], civs=['byzantines']*2, teams=[1, 2])


def pairs(stage, pilot=False):
    if stage == 'common':
        return [('B', 'R'), ('C0', 'Q')] if pilot else list(product(ARMS, COMMON))
    if stage == 'mutual':
        return [('C', 'D')] if pilot else list(combinations(ARMS, 2))
    if stage == 'teachers':
        return [('A', 'T'), ('D2', 'H')] if pilot else list(product(ARMS, TEACHERS))
    raise ValueError('unknown stage')


def schedule(stage, pilot=False):
    return [dict(seed=s, players=list(order)) for s in (PILOT if pilot else SEEDS)
            for matchup in pairs(stage, pilot) for order in (matchup, matchup[::-1])]


def environment(engine, profile):
    # On Windows a spawned child inherits sys.path. Keep this repo's tools
    # ahead of the simulator's unrelated top-level tools package.
    original = sys.path[:]
    try:
        rules, book = arena.load(engine, profile)
    finally:
        sys.path[:] = original
    # Keep the same late-game site search for every seat, including the opponents.
    fallback = book['economy']['site_fallback']
    fallback['types'] = sorted(set(fallback['types']).union(net_finish.FALLBACK['types']))
    return rules, book


def participants(out, archive):
    frozen = batch.read(out/'holdout.json')
    models = holdout.roster(out)
    if (batch.digest(frozen) != FREEZE or set(models) != set(ARMS) or
            frozen['models'] != {k: batch.digest(v) for k, v in models.items()}):
        raise ValueError('unexpected economy policies')
    return models, mentor.records(archive)


def code():
    modules = (arena, batch, labels, holdout, policy, mentor, net_eco_teacher, net_ramp,
               net_opening, net_finish, net_ramp.clock, net_opening.net_colony, net_opening.net_match)
    paths = {m.__name__: Path(m.__file__) for m in modules}
    paths['training.economy.league'] = Path(__file__)
    return {key: sha256(p.read_text('utf8').encode()).hexdigest() for key, p in paths.items()}


def protocol(engine, profile, models, book, pilot):
    context = arena.identify(engine, profile)
    if context['profile'] != PROFILE:
        raise ValueError('expected the Build 188329 working profile')
    return dict(schema='ab.eco.league.v1', engine=context['engine'], profile=PROFILE,
                code=code(), settings=SETTINGS, book=batch.digest(book), holdout=FREEZE,
                models={k: batch.digest(v) for k, v in models.items()}, archive=labels.HISTORY,
                arms=list(ARMS), opponents=dict(R='boom, Shift', Q='rush',
                T='mixed label argmax', H='ff-arabia-archer template proxy'),
                pilot=pilot, seeds=list(PILOT if pilot else SEEDS),
                stages=[dict(name=s, games=len(schedule(s, pilot)),
                             schedule=batch.digest(schedule(s, pilot))) for s in STAGES],
                outcome='simulator conquest, natural draw, or unresolved at the limit')


def controller(gov, arm, models, teachers):
    if arm == 'R':
        return net_ramp.Shift(net_opening.Opening(gov, 'pressure'))
    if arm == 'Q':
        return gov
    if arm in TEACHERS:
        return mentor.Mentor(gov, arm, *teachers)
    return policy.Labor(gov, arm, models[arm])


def play(job, rules, book, models, teachers):
    from sim.match import Match, setup
    from sim.run import report, run

    players = job['players']
    roles = tuple({'R': 'boom', 'Q': 'rush'}.get(name, 'balanced') for name in players)
    w, governors = setup(Match(strategies=roles, **SETTINGS), seed=job['seed'],
                         rules=rules, book=book)
    start = w.checksum()
    brains = {k: controller(g, players[k-1], models, teachers) for k, g in governors.items()}
    checkpoints, handoff = {}, {}

    def sample(world):
        if world.tick % (60*world.hz) == 0 and world.tick//(60*world.hz) in CHECKPOINTS:
            checkpoints[str(world.tick//(60*world.hz))] = report(world)['players']
        for slot, p in world.players.items():
            if p.age >= 3 and str(slot) not in handoff:
                handoff[str(slot)] = dict(seconds=world.time,
                    delivered=sum(p.totals.get('delivered', ())),
                    villagers=sum(u.owner == slot and u.kind == 'villager' for u in world.units.values()),
                    pop=p.pop, housing=p.limit)

    end = run(w, brains, interval=arena.CONTROL_S, sample=sample)
    logs = {str(k): v.log for k, v in brains.items() if isinstance(v, policy.Labor)}
    # Canonicalize integer era keys and tuples before hashing and disk round trips.
    row = dict(**job, start=start, checksum=w.checksum(), seconds=w.time,
               status=end['status'], winners=end['winners'], end=end,
               checkpoints=checkpoints, decisions=logs, handoff=handoff)
    return json.loads(json.dumps(row, allow_nan=False))


def _init(engine, profile, expected, models, teachers):
    global _env
    rules, book = environment(engine, profile)
    if batch.digest(book) != expected:
        raise ValueError('worker opening mismatch')
    _env = rules, book, models, teachers


def _roll(job):
    return play(job, *_env)


def check(row, job, starts):
    t, result = row['seconds'], row['end']
    if (any(row[k] != job[k] for k in job) or result['seed'] != job['seed']
            or result['time'] != t or not 0 < t <= LIMIT
            or result['tick'] != t*SETTINGS['hz']
            or result['status'] != row['status'] or result['winners'] != row['winners']
            or row['status'] not in ('win', 'draw', 'timeout')
            or (row['status'] == 'timeout' and t != LIMIT)
            or (row['winners'] not in ([1], [2]) if row['status'] == 'win' else row['winners'] != [])
            or set(row['checkpoints']) != {str(m) for m in CHECKPOINTS if t >= 60*m}):
        raise ValueError(f'invalid match result for {job}')
    slots = {str(i) for i, arm in enumerate(job['players'], 1) if arm not in COMMON}
    if set(row['decisions']) != slots or any(not v for v in row['decisions'].values()):
        raise ValueError('missing labor decisions')
    if starts.setdefault(job['seed'], row['start']) != row['start']:
        raise ValueError('different opening on the same seed')


def stored(folder, key, i, job, starts):
    entry = batch.read(folder/f'{i:05d}.json')
    row = entry['row']
    if (entry['id'] != i or entry['plan'] != key or entry['hash'] != batch.digest(row)):
        raise ValueError(f'corrupt match {i}')
    check(row, job, starts)
    return row


def receipt(key, hashes, starts):
    return dict(plan=key, n=len(hashes), hashes=batch.digest(hashes),
                starts={str(k): v for k, v in starts.items()})


def stage_plan(plan, stage):
    jobs = schedule(stage, plan['pilot'])
    entry = plan['stages'][STAGES.index(stage)]
    if entry != dict(name=stage, games=len(jobs), schedule=batch.digest(jobs)):
        raise ValueError('invalid stage schedule')
    return dict(protocol=batch.digest(plan), stage=stage, jobs=jobs)


def records(base, stage):
    plan = batch.read(base/'protocol.json')
    folder = base/stage
    expected = stage_plan(plan, stage)
    if batch.read(folder/'plan.json') != expected:
        raise ValueError('wrong match plan')
    key = batch.digest(expected)
    starts = {}
    rows = [stored(folder, key, i, job, starts) for i, job in enumerate(expected['jobs'])]
    if batch.read(folder/'summary.json') != receipt(key, list(map(batch.digest, rows)), starts):
        raise ValueError('stage summary mismatch')
    return rows


def play_stage(base, plan, stage, args, contestants):
    expected = stage_plan(plan, stage)
    starts = {}
    for prior in STAGES[:STAGES.index(stage)]:
        summary = batch.read(base/prior/'summary.json')
        if (summary['plan'] != batch.digest(stage_plan(plan, prior))
                or summary['n'] != len(schedule(prior, plan['pilot']))
                or set(map(int, summary['starts'])) != set(plan['seeds'])):
            raise ValueError('incomplete previous stage')
        for s, value in summary['starts'].items():
            if starts.setdefault(int(s), value) != value:
                raise ValueError('inconsistent previous stages')

    folder = base/stage
    batch.save(folder/'plan.json', expected)
    jobs, key = expected['jobs'], batch.digest(expected)
    hashes = [None]*len(jobs)
    pending = {}
    t0 = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.engine, args.profile, plan['book'], *contestants)) as pool:
        for i, job in enumerate(jobs):
            if (folder/f'{i:05d}.json').exists():
                hashes[i] = batch.digest(stored(folder, key, i, job, starts))
            else:
                pending[pool.submit(_roll, job)] = i
        offset = len(jobs)-len(pending)
        print(f'{stage} resume {offset}/{len(jobs)} with {args.workers} workers', flush=True)
        for n, future in enumerate(as_completed(pending), offset+1):
            i = pending[future]
            row = future.result()
            check(row, jobs[i], starts)
            hashes[i] = batch.digest(row)
            batch.save(folder/f'{i:05d}.json', dict(plan=key, id=i, row=row, hash=hashes[i]))
            if n % 64 == 0 or n == len(jobs):
                print(f'{stage} {n}/{len(jobs)} {monotonic()-t0:.1f}s', flush=True)
    batch.save(folder/'summary.json', receipt(key, hashes, starts))
    records(base, stage)


if __name__ == '__main__':
    parser = batch.parser()
    parser.add_argument('stage', choices=(*STAGES, 'all'))
    parser.add_argument('--teachers', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    contestants = participants(args.out, args.teachers)
    _, book = environment(args.engine, args.profile)
    plan = protocol(args.engine, args.profile, contestants[0], book, args.pilot)
    base = args.out/'league'/('pilot' if args.pilot else 'formal')
    batch.save(base/'protocol.json', plan)
    for stage in (STAGES if args.stage == 'all' else [args.stage]):
        play_stage(base, plan, stage, args, contestants)
