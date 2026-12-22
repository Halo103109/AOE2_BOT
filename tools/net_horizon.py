"""Does a better 180-second exchange predict a better ending after one order?"""
from copy import deepcopy

from tools import (net_finish, net_fork, net_league as lab, net_opening, net_ramp,
                   net_study)

DELAYS = (60, 180, 360)
LIMIT, CUTOFF = 4500, 1800
PROFILES = ('bow', 'mixed')
MODULES = ['net_horizon', 'net_finish', 'net_fork', 'net_opening', 'net_ramp',
           'net_fork_clock', 'net_fork_pace', 'net_fork_batch', 'net_branch_value']


def protocol(*, smoke=False):
    seeds = [757000, 757001] if smoke else list(range(758000, 758016))
    jobs = []
    for g in lab.games(seeds):
        if lab.identify(g) != lab.REFERENCE or (smoke and g['slot'] != 1):
            continue
        jobs.append(dict(game=g, profile=PROFILES[g['seed'] % 2], verify=smoke))
    return dict(schema='ab.horizon.single.v1', seeds=seeds, jobs=jobs, smoke=smoke, limit=LIMIT,
                cutoff=CUTOFF, delays=list(DELAYS), min_pressure=3, opening='shift',
                profiles=list(PROFILES), pairing='one seed and tested seat, both branches',
                effect='only the first originally permitted archer order facing 3+ known skirmishers',
                primary='agreement of nonzero 180s exchange and changed, decided outcome',
                diagnostics='60s and 360s exchange, timeout bounds, coverage, economic deltas',
                scope='reward audit only; fixed non-learning continuations, no training or release')


def config(book, profile):
    if profile not in PROFILES:
        raise ValueError('unknown composition')
    result = net_ramp.opening(book, 'shift')
    # Same search support on both branches. This includes early production buildings.
    fallback = result['economy']['site_fallback']
    fallback['types'] = sorted(set(fallback['types']).union(net_finish.FALLBACK['types']))
    if profile == 'mixed':
        result['plans']['balanced']['army'][1] = ['archer'] * 4 + ['skirmisher']
        result['plans']['boom']['army'][1] = ['skirmisher'] * 3 + ['archer', 'spearman']
    return result


def eligible(row):
    return not row['blocked'] and row['inputs'][7] >= 3 and net_fork.eligible(row)


def _start(job, rules, book, model):
    from sim.match import Match, setup
    g = job['game']
    names = {lab.REFERENCE: 'balanced', 'sim-skirm': 'boom', 'sim-raid': 'rush'}
    cfg = Match(teams=tuple(g['teams']), terrain=g['map'], cap=200, limit_s=LIMIT,
                strategies=tuple(names[n] for n in g['players']), interval=net_fork.PERIOD,
                stock=(200, 200, 100, 200), civs=('byzantines',)*len(g['teams']))
    w, governors = setup(cfg, seed=g['seed'], rules=rules,
                         book=config(book, job['profile']), trace=True)
    log, brains = [], {}
    for k, gov in governors.items():
        if gov.name == 'rush':
            brains[k] = gov
        else:
            opts = dict(model=model, log=log) if k == g['slot'] else {}
            brains[k] = net_ramp.Shift(net_opening.Opening(gov, 'pressure', **opts))
    return w, brains, log


def _seek(w, brains, log, slot):
    from sim.economy import audit
    while (w.outcome is None and w.tick < CUTOFF*w.hz and not w.players[slot].defeated
           and w.players[slot].age <= 2):
        views = {k: w.observe(k) for k in sorted(brains) if not w.players[k].defeated}
        before = len(log)
        actions = {k: tuple(brains[k](v)) for k, v in views.items()}
        if len(log) > before+1:
            raise ValueError('multiple requests in one sampled decision')
        if len(log) > before and eligible(log[-1]):
            frame = net_fork.observe(views[slot], log[-1])
            frame['start'] = w.checksum()
            audit(w)
            return frame, actions
        w.advance(actions, until=(w.tick+net_fork.PERIOD*w.hz)/w.hz)
    audit(w)
    return None, None


def _continue(world, controllers, actions, slot, frame, item):
    from sim.run import run, report
    w, brains = deepcopy((world, controllers))
    if frame['start'] != w.checksum():
        raise ValueError('copy differs from intervention point')
    w.events = []
    orders = net_fork.redirected(actions, slot, frame['actor'], item)
    w.advance(orders, until=(w.tick+net_fork.PERIOD*w.hz)/w.hz)
    points, hashes = {}, {}

    def sample(current):
        dt = current.tick-frame['tick']
        if dt % current.hz or dt//current.hz not in DELAYS:
            return
        point = report(current)
        if point['status'] == 'running':
            point.update(status='timeout', reason='branch horizon')
        key = str(dt//current.hz)
        points[key] = point
        hashes[key] = current.checksum()

    end = run(w, brains, interval=net_fork.PERIOD, sample=sample)
    if end['status'] not in ('timeout', 'draw', 'win') or (end['status'] == 'timeout'
                                                            and w.tick != LIMIT*w.hz):
        raise ValueError('no valid endpoint')
    return dict(checksum=w.checksum(), end=end, points=points, hashes=hashes,
                trained=net_fork._evidence(w, frame, item))


def play(job, rules, book, model):
    g = job['game']
    if lab.identify(g) != lab.REFERENCE:
        raise ValueError('intervention requires passive reference')
    w, brains, log = _start(job, rules, book, model)
    frame, actions = _seek(w, brains, log, g['slot'])
    result = dict(hz=w.hz, end_search=w.tick, frame=frame, orders=log,
                  source='simulation', game=g, profile=job['profile'])
    if frame is not None:
        for item in net_fork.NAMES:
            result[item] = _continue(w, brains, actions, g['slot'], frame, item)
            if job['verify']:
                stop = w.tick + net_fork.HORIZON*w.hz
                check = net_fork.branch(w, brains, actions, g['slot'], frame, stop, item)
                record = result[item]
                key = str(net_fork.HORIZON)
                if (check['report'] != record['points'].get(key, record['end'])
                        or check['checksum'] != record['hashes'].get(key, record['checksum'])):
                    raise ValueError('180s endpoint differs from an independent short continuation')
        if w.checksum() != frame['start']:
            raise ValueError('shared starting state changed')
    return result


if __name__ == '__main__':
    p = net_study.options(__doc__)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    net_study.run(args, protocol(smoke=args.smoke), MODULES, play)
