"""Account for early production capacity on the same proxy maps as the pace audit."""
from statistics import fmean

from tools import (net_fork_pace as pace, net_league as lab, net_opening, net_pace,
                   net_range_capacity, net_study, net_tc_occupancy)

PROFILES = (*pace.batch.PROFILES, 'tempo')
BASE = '86d0612d22ba08be096a1f4248fcabed00a15eaf176e6649536471a28983890d'


def protocol():
    ref = pace.protocol()
    jobs = list(ref['jobs'])
    jobs += [dict(j, profile='tempo') for j in jobs if j['profile'] == 'pressure']
    return dict(schema='ab.fork.clocks.v1', jobs=jobs, seeds=ref['seeds'], prior=BASE,
                base='same four profiles; compare exact second checkpoint with the pace run',
                extra='pressure with 20 workers before age-up, camp distance 5, Feudal shares 26/49/25/0',
                scope='diagnostics and exploratory calibration only; no selection of weights')


def opening(book, name):
    config = net_opening.opening(book, 'pressure' if name == 'tempo' else name)
    if name == 'tempo':
        for role in ('balanced', 'boom'):
            config['plans'][role]['workers'][0] = 20
        config['tactics']['camp_distance'] = 5
        config['labor'][1] = [26, 49, 25, 0]
    return config


def play(job, rules, book, model):
    from sim.match import Match, setup
    from sim.run import run
    game, name = job['game'], job['profile']
    slot = game['slot']
    cfg = Match(teams=tuple(game['teams']), terrain=game['map'], cap=200,
                strategies=tuple('balanced' if n == lab.REFERENCE else 'boom' for n in game['players']),
                interval=3, stock=(200, 200, 100, 200), civs=('byzantines',)*2, limit_s=1980)
    config = opening(book, name)
    w, seats = setup(cfg, seed=game['seed'], rules=rules, book=config, trace=True)
    finish = job['ticks_ms'][-1]
    end = finish*w.hz//1000
    initial = {i: sum(u.owner == i and u.kind == 'villager' for u in w.units.values()) for i in seats}
    controllers = (dict(seats) if name == 'league' else
                   {i: net_opening.Opening(v, 'pressure' if name == 'tempo' else name)
                    for i, v in seats.items()})
    tested = controllers[slot]
    samples = []

    def observe(view):
        towns = [v for v in view.own if v.finished and v.kind == 'town_center']
        if len(towns) > 1:
            raise ValueError('not a single-center opening')
        samples.append(dict(seconds=min(cfg.interval, (end-view.tick)/view.hz),
                            queue=list(towns[0].queue) if towns else [], food=view.stock[0],
                            room=view.limit-view.pop, villagers=sum(u.kind=='villager' for u in view.own),
                            goal=seats[slot].config['workers'][view.age-1], present=bool(towns)))
        return tested(view)

    controllers[slot] = observe
    report = run(w, controllers, interval=cfg.interval, until=end/w.hz)
    if w.tick != end or w.players[slot].age > 2:
        raise ValueError('expected a complete Feudal observation')
    def dates(kind, what='constructed'):
        return [e['tick'] for e in w.events if e['event'] == what and e.get('owner') == slot
                and (e.get('kind_name') or e.get('item')) == kind]
    player = report['players'][str(slot)]
    opened = dates('range')
    seconds = w.players[slot].types['archer'].seconds
    capacity = net_range_capacity.estimate(
        end_tick=end, hz=w.hz, completed_ticks=opened, seconds=seconds,
        trained=player['produced'].get('archer', 0), alive=player['alive'].get('archer', 0))
    history = {k: dates(k) for k in ('barracks', 'range', 'lumber_camp', 'mining_camp')}
    history['feudal'] = dates('feudal', 'researched')
    point = net_pace._point(w, finish, initial)
    return dict(hz=w.hz, dates=history, point=point, capacity=capacity,
                tc=net_tc_occupancy.summarize(samples), seconds=seconds)


def summarize(folder, reference):
    plan, rows = net_study.read(folder, protocol())
    prev, baselines = net_study.read(reference, pace.protocol())
    if lab.digest(prev) != BASE:
        raise ValueError('wrong pace study')
    originals = {lab.digest(r['job']): r['result'][-1] for r in baselines}
    groups = {p: [] for p in PROFILES}
    for r in rows:
        j, v = r['job'], r['result']
        if j['profile'] != 'tempo' and v['point'] != originals[lab.digest(j)]:
            raise ValueError('observing the production timeline changed the match')
        groups[j['profile']].append((j['game']['slot'], v))
    result = {}
    for name, series in groups.items():
        episodes = [v for _, v in series]
        times = {}
        for k in ('feudal', 'barracks', 'range'):
            first = [v['dates'][k][0]/v['hz'] for v in episodes if v['dates'][k]]
            times[k] = dict(covered=len(first), mean_first_s=fmean(first) if first else None)
        def means(field):
            return {k: fmean(v[field][k] for v in episodes) for k in episodes[0][field]}
        metrics = {k: fmean(pace.values(v['point'], seat)[k] for seat, v in series) for k in pace.FIELDS}
        result[name] = dict(games=len(series), avg=metrics, first=times,
                            capacity=means('capacity'), tc=means('tc'),
                            two_ranges=sum(len(v['dates']['range']) >= 2 for v in episodes))
    return dict(schema='ab.fork.clocks.report.v1', study=lab.digest(plan), files=plan['files'],
                prior=BASE, exact_checkpoints=len(originals), profiles=result, scope=plan['scope'],
                index=lab.digest([lab.digest(r) for r in rows]))


if __name__ == '__main__':
    options = net_study.options(__doc__)
    args = options.parse_args()
    net_study.run(args, protocol(), ['net_fork_clock', 'net_fork_pace', 'net_fork_batch',
                                    'net_opening', 'net_range_capacity', 'net_tc_occupancy'], play)
