"""Replay archived simulations with extra public-seat production measurements.

Uses the same controllers as arena.play. Never accept a divergent replay. This
diagnostic observes the configured roster target, not an inferred military need.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean

from tools import net_opening, net_ramp
from tools.net_eco_demand import Demand
from . import arena, batch, labels, policy, reinforce, trials


def feudal_context(view, archer, types):
    """One observable condition at the start of an idle Feudal interval.

    The order is fixed. This is not a rejection reason or a causal attribution.
    """
    sites = [u for u in view.own if u.kind == archer.producer and u.finished]
    if not sites:
        return 'no_range'
    if all(u.queue for u in sites):
        return 'busy'
    used = view.pop + sum(types[k].pop for u in view.own for k in u.queue if k in types)
    if used + archer.pop > view.limit:
        return 'pop'
    if any(have < need for have, need in zip(view.stock, archer.cost, strict=True)):
        return 'stock'
    return 'other'


def replay(job, row, rules, book):
    from sim.match import Match, setup
    k, teams = job['slot'], job['teams']
    cfg = Match(teams=tuple(teams), strategies=tuple(job['strategies']), terrain='open',
                cap=200, limit_s=job['seconds'], interval=arena.CONTROL_S,
                stock=(200, 200, 100, 200), civs=(job['civ'],)*len(teams))
    w, governors = setup(cfg, seed=job['seed'], rules=rules, book=book)
    if w.checksum() != row['start']:
        raise ValueError('different starting world')
    brains = {}
    for seat, g in governors.items():
        if seat == k:
            brains[k] = policy.Labor(g, job['arm'], job['model'], job['sample'])
        elif job['enemy_model'] is not None and not w.allied(k, seat):
            brains[seat] = policy.Labor(g, 'opponent', job['enemy_model'])
        else:
            brains[seat] = g if g.name == 'rush' else net_ramp.Shift(net_opening.Opening(g, 'pressure'))
    goal = book['plans']['balanced']
    if governors[k].shore or goal['army'][1] != ['archer']:
        raise ValueError('expected open land with Feudal archer production')
    army = frozenset(n for n, t in rules.types.items()
                     if t.medium == 'land' and t.attack and t.speed and not t.gathers)
    demand, gaps, points = Demand(), Counter(), {}
    w.observe(k)
    while w.outcome is None:
        views = {s: w.observe(s) for s in sorted(brains) if not w.players[s].defeated}
        actions = {s: tuple(brains[s](v)) for s, v in views.items()}
        time = w.tick/w.hz
        receipts = w.advance(actions, until=time + arena.CONTROL_S)
        if k in views:
            v = views[k]
            duration = w.tick/w.hz - time
            before = demand.report()['unmet_idle_s']
            demand.sample(v, goal['force'][v.age-1], army, actions[k], receipts, duration)
            if v.age == 2 and demand.report()['unmet_idle_s'] > before:
                gaps[feudal_context(v, rules.types['archer'], rules.types)] += duration
        if w.tick == 1200*w.hz or w.outcome is not None:
            points[str(w.tick/w.hz)] = dict(demand.report(), feudal_idle_s=dict(gaps))
    if (w.checksum() != row['checksum'] or w.tick/w.hz != row['seconds']
            or batch.digest(brains[k].log) != batch.digest(row['decisions'])):
        raise ValueError('divergent replay')
    result = demand.report()
    if result['train_attempts'] != result['train_accepted'] + result['train_rejected']:
        raise ValueError('military receipt mismatch')
    return {**{key: row[key] for key in ('arm','seed','slot','sample','checksum')}, 'points': points}


def _init(engine, profile):
    global _env
    _env = arena.load(engine, profile)


def _replay(pair):
    return replay(*pair, *_env)


def collect(directory, name):
    if name == 'probe':
        jobs = list(reinforce.schedule('D', 1, reinforce.model_at(directory, 'D', 0)))
        rows = labels.records(directory/'D-01/rollouts', jobs)
        return [(j,r) for j,r in zip(jobs,rows,strict=True) if j['seed'] == 802001 and j['slot'] == 2]
    index = reinforce.ROUNDS if name in reinforce.BASE else 0
    model = reinforce.model_at(directory, name, index) if name not in ('A', 'B') else None
    jobs = trials.development(name, model)
    path = 'dev-' + name + (f'-{index:02d}' if index else '')
    return list(zip(jobs, labels.records(directory/path,jobs), strict=True))


if __name__ == '__main__':
    parser = batch.parser()
    parser.add_argument('names', nargs='+', choices=('probe','A','B','C','C0','D','D2'))
    args = parser.parse_args()
    arena.identify(args.engine, args.profile)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(args.engine,args.profile)) as pool:
        for name in args.names:
            observed = list(pool.map(_replay, collect(args.out, name)))
            batch.save(args.out/'production'/(name+'.json'), observed)
            ends = [r['points']['1500.0'] for r in observed if '1500.0' in r['points']]
            print(name, len(ends), 'of', len(observed),
                  {k:round(fmean(x[k] for x in ends), 2) for k in ends[0] if k != 'feudal_idle_s'}
                  if ends else {}, flush=True)
