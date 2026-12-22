"""Opening pace experiment. Only the acting seat's own age and queue may change labor."""
from statistics import fmean

from tools import net_fork_clock as clock, net_fork_pace as pace, net_league, net_opening, net_pace
from tools import net_study

PROFILES = ('tempo', 'later', 'shift')
ADVANCING = (16, 59, 25, 0)
SEEDS = range(756000, 756016)


def protocol():
    refs = pace.references()
    jobs = [dict(profile=p, game=g, ticks_ms=[q['world_ms'] for q in refs[g['slot']]])
            for g in net_league.games(list(SEEDS))
            if len(g['players']) == 2 and net_league.identify(g) == net_league.REFERENCE
            for p in PROFILES]
    return dict(schema='ab.ramp.v1', jobs=jobs, seeds=list(SEEDS),
                reference=net_league.digest(refs), fields=list(pace.FIELDS),
                tempo='20 workers, camp distance 5, Feudal labor 26/49/25/0',
                later='tempo with 21 workers before Feudal',
                shift='later plus temporary labor while advancing', advancing=list(ADVANCING),
                scope='Exploratory proxy pace check, same two historical references. No weight fitting.')


def opening(book, name):
    if name not in PROFILES:
        raise ValueError('unknown pace profile')
    result = clock.opening(book, 'tempo')
    if name != 'tempo':
        for role in ('balanced', 'boom'):
            result['plans'][role]['workers'][0] = 21
    return result


class Shift:
    """Only affect this seat during its Feudal research. Never edit the shared book."""
    def __init__(self, driver):
        self.driver = driver

    def __call__(self, view):
        if view.age != 1 or not any(u.kind == 'town_center' and 'feudal' in u.queue
                                    for u in view.own):
            return self.driver(view)
        gov = self.driver.gov
        book = gov.book
        try:
            gov.book = dict(book, labor=[list(ADVANCING), *book['labor'][1:]])
            return self.driver(view)
        finally:
            gov.book = book


def play(job, rules, book, model):
    from sim.match import Match
    g, p = job['game'], job['profile']
    roles = tuple('balanced' if n == net_league.REFERENCE else 'boom' for n in g['players'])
    cfg = Match(teams=tuple(g['teams']), terrain=g['map'], cap=200, strategies=roles,
                interval=3, stock=(200, 200, 100, 200), civs=('byzantines',)*2, limit_s=1980)

    def adapter(gov):
        base = net_opening.Opening(gov, 'pressure')
        return Shift(base) if p == 'shift' else base

    return net_pace.sample(cfg, rules, opening(book, p), job['ticks_ms'],
                           seed=g['seed'], adapter=adapter)


def summarize(folder):
    plan, rows = net_study.read(folder, protocol())
    refs = pace.references()
    comparisons, counts = {}, {}
    for row in rows:
        j, points = row['job'], row['result']
        slot, name = j['game']['slot'], j['profile']
        if ([q['world_ms'] for q in points] != j['ticks_ms'] or
                any(q['source'] != 'sim' for q in points)):
            raise ValueError('missing observation or unexpected source')
        for i, sample in enumerate(points):
            k = (j['game']['seed'], slot, i)
            comparisons.setdefault(k, {})[name] = pace.values(sample, slot)
            if name == 'tempo':
                counts[k] = pace.values(refs[slot][i], slot)

    stats = []
    for i in (0, 1):
        keys = [k for k in comparisons if k[2] == i]
        if (len(keys) != len(SEEDS)*2 or any(set(comparisons[k]) != set(PROFILES) for k in keys)):
            raise ValueError('incomplete paired schedule')
        profiles = {}
        for name in PROFILES:
            metrics = {}
            for field in pace.FIELDS:
                vals = [comparisons[k][name][field] for k in keys]
                errors = [abs(comparisons[k][name][field]-counts[k][field]) for k in keys]
                changes = [comparisons[k][name][field]-comparisons[k]['tempo'][field] for k in keys]
                metrics[field] = dict(mean=fmean(vals), mae=fmean(errors),
                                      delta_vs_tempo=fmean(changes))
            profiles[name] = metrics
        stats.append(dict(ms={slot: seq[i]['world_ms'] for slot, seq in refs.items()},
                          profiles=profiles, paired_openings=len(keys)))
    return dict(schema='ab.ramp.report.v1', study=net_league.digest(plan),
                index=net_league.digest([net_league.digest(r) for r in rows]),
                jobs=len(rows), seeds=plan['seeds'], files=plan['files'], scope=plan['scope'],
                checkpoints=stats)


if __name__ == '__main__':
    p = net_study.options(__doc__)
    net_study.run(p.parse_args(), protocol(), ['net_ramp', 'net_fork_clock', 'net_fork_pace',
                  'net_opening', 'net_fork_batch'], play)
