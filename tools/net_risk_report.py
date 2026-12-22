"""Verify paired production receipts and report economic and survival risk by opponent."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from tools import net_reward_ci, net_reward_data as data, net_risk_frontier, net_risk_miners
from tools import net_risk_response as sim
from tools.net_reward_data import require

PLANS = {True: '287777a0b5d5f01d40d65b906f9f52549611df82962728119ee23957aff0b9ae',
         False: '5c2c8db360caf59982a31db13fa180d6294f779a0df3be0efb28750dd4f16b44'}
PRIMARY, CONTROL = 'split_seen', 'army'
# Pinned 188329 work profile, Byzantines. Reject drift rather than pricing actions in the policy.
COSTS = {'skirmisher': ([19,26,0,0], 26), 'villager': ([50,0,0,0], 25)}
CLOCKS = list(range(sim.arena.TICK_S, sim.arena.TURN+1, sim.arena.TICK_S))


def choices(name, entry):
    """Independent reconstruction from the first 36 seconds of own sightings."""
    history = entry['sightings']
    require(len(history) == len(CLOCKS) and all(type(v) is int and v >= 0 for v in history),
            'unexpected observation history')
    first = next((t for t,n in zip(CLOCKS, history) if n), None)
    seen = entry['seen']
    if seen is not None:
        require(type(seen) is int and seen in range(2,145,2), 'invalid sighting')
    require((seen if seen is not None and seen <= 36 else None) == first, 'first sighting')
    receipts = [('villager' if j == 'V' else 'skirmisher', 0) for j in sim.OPEN[name]]
    follow = None
    if name in sim.REACTIVE:
        follow = (first or 36) if name.endswith('_seen') else 36
        if history[CLOCKS.index(follow)]:
            receipts.extend([('skirmisher',follow)]*(2-len(receipts)))
        else:
            receipts.append(('villager',follow))
    require(follow == entry['follow'], 'early reaction or missed purchase')
    require(len(entry['receipts']) == len(receipts), 'purchase count')
    for p,(unit,t) in zip(entry['receipts'], receipts, strict=True):
        require((p['unit'], p['second']) == (unit,t)
                and (p['paid'], p['duration']) == COSTS[unit], 'price, time or order changed')
    return Counter(k for k,_ in receipts)


def inspect(name, entry, start):
    units = choices(name, entry)
    original = start['own']['miners']
    previous = original
    loss = entry['first_loss']
    require(loss is None or type(loss) is int and loss in range(2,145,2), 'invalid loss time')
    values = {}
    for t in sim.HORIZONS:
        v = data._point(entry['times'][str(t)], t)
        own = v['own']
        require(own['made'] == units['skirmisher'] and own['workers'] == units['villager'],
                'unfinished purchase')
        remaining = v['original']
        require(type(remaining) is int and 0 <= remaining <= previous
                and 0 <= own['miners']-remaining <= own['workers'], 'miner identity')
        require((remaining < original) == (loss is not None and loss <= t), 'loss history')
        previous = remaining
        values['capital'+str(t)] = round(data.margin(v, 'capital')-data.margin(start,'capital'),4)
    seen = entry['seen']
    ready = next((p['second']+p['duration'] for p in entry['receipts']
                  if p['second']>0 and p['unit']=='skirmisher'),None)
    return dict(reinforce=ready, workers=own['miners'], original=remaining, delivered=own['delivered'],
                seen=seen, loss=loss, follow=entry['follow'],
                warning=None if seen is None or loss is None else loss-seen, **values)


def opening(record):
    job, result = record['job'], record['result']
    x = data._x(result['x'],0)
    root = data._point(result['initial'],0)
    require(not (x[0] or x[1] or x[7]) and x[2] == root['own']['miners'] > 0
            and data._hash(result['checksum']) and set(result['results'])==set(sim.delay.FUTURES),
            'inconsistent opening')
    rows = {}
    for label, paths in result['results'].items():
        require(set(paths)==set(sim.OPEN), 'incomplete controls')
        rows[label] = {k:inspect(k,v,root) for k,v in paths.items()}
        for name in ('split_seen','wait_seen'):
            paired = 'one' if name.startswith('split') else 'hold'
            t = CLOCKS.index(paths[name]['follow'])+1
            require(paths[name]['sightings'][:t]==paths[paired]['sightings'][:t],
                    'pre-order observation changed')
    return dict(seed=str(job['seed']), stratum=f"{job['x']}/{job['attackers']}/{job['seat']}",
                cases=rows)


def describe(rows):
    def counts(key):
        return dict(sorted(Counter('none' if row[key] is None else str(row[key])
                                   for row in rows).items()))
    return dict(**{k:fmean(row[k] for row in rows)
                   for k in ('capital72','capital108','capital144','workers','original','delivered')},
                reinforcement_orders=sum(r['reinforce'] is not None for r in rows),
                lost_before_ready=sum(r['loss'] is not None and r['reinforce'] is not None
                                      and r['loss'] < r['reinforce'] for r in rows),
                wipes=sum(not r['workers'] for r in rows),
                original_wipes=sum(not r['original'] for r in rows),
                sighting=counts('seen'), first_loss=counts('loss'),
                warning=counts('warning'), follow=counts('follow'))


def summary(rows, future):
    cases = [r['cases'][future] for r in rows]
    paired = [dict(group=r['seed'],family=r['stratum'],reference=c[PRIMARY]['capital144'],
                   controls={k:v['capital144'] for k,v in c.items() if k!=PRIMARY})
              for r,c in zip(rows,cases,strict=True)]
    estimates = net_reward_ci.intervals(paired, draws=2000, seed=78)
    def compare(key, metric):
        return net_risk_miners.summarize([
            dict(group=r['seed'],before=c[CONTROL][metric],after=c[key][metric])
            for r,c in zip(rows,cases,strict=True)])
    return dict(metrics={k:describe([c[k] for c in cases]) for k in sim.OPEN},
                ci95=estimates, vs_army={k:{name:compare(k,name) for name in ('workers','original')}
                                         for k in sim.OPEN if k!=CONTROL})


def flags(cases):
    problems = []
    if cases['quiet']['ci95'][CONTROL]['mean'] <= 0:
        problems.append('no quiet gain')
    for name in ('raid','bypass'):
        case = cases[name]
        diff = case['vs_army'][PRIMARY]
        if diff['workers']['new_zero']:
            problems.append(name+':additional wipeout')
        if diff['original']['delta'] < 0:
            problems.append(name+':original miners')
        if case['ci95'][CONTROL]['ci95'][0] < 0:
            problems.append(name+':capital lower bound')
    return problems


def evaluate(directory, *, smoke=False):
    protocol, records = sim.study.read(directory, sim.protocol(smoke=smoke))
    digest = sim.study.lab.digest
    require(digest(protocol)==PLANS[smoke] and protocol['primary']==PRIMARY
            and protocol['reference']==CONTROL,'unregistered exercise')
    for module in ['net_study', *sim.MODULES]:
        src = Path(__file__).with_name(module+'.py').read_text('utf8')
        require(sha256(src.encode()).hexdigest()==protocol['files']['sources'][module],
                'simulation source changed')
    rows = [opening(record) for record in records]
    cases = {name:summary(rows,name) for name in sim.delay.FUTURES}
    def values(label):
        return {k:v['capital144'] for k,v in cases[label]['metrics'].items()}
    frontiers = {label:net_risk_frontier.segments(values('quiet'),values(label))
                 for label in ('raid','bypass')}
    problems = flags(cases)
    return dict(schema='ab.risk.results.v1', smoke=smoke, plan=PLANS[smoke],
                files=protocol['files'], n=len(rows), cases=cases, primary=PRIMARY, reference=CONTROL,
                index=digest([digest(r) for r in records]), problems=problems,
                draws=2000, bootstrap_seed=78, stratum='distance/attackers/seat',
                synthetic_probabilities=frontiers, authority='none',
                scope='hand-coded decisions on matched simulated openings, no DE or fitting')


def transfer(directory, development):
    """Check which fixed purchases stand in for the two networks. Ignore troop orders."""
    from tools import net_credit_report as net, net_reward_delay_report as decision

    protocol, records = sim.study.read(directory, sim.protocol())
    require(sim.study.lab.digest(protocol) == PLANS[False], 'unexpected openings')
    folder = development.parent.parent/'training'/net.job.STUDY
    require((folder/'frozen.json').is_file(), 'first-stage actors must be frozen')
    receipt, models, old = net.freeze(development)
    x = [r['result']['x'] for r in records]
    unique = set(map(tuple,x))
    training = net.job.previous.unpack_rows(
        (folder.parent/net.job.original.STUDY/'train.bin').read_bytes(), 'train')
    common = unique.intersection(map(tuple,training['x']))
    actors = {net.PREVIOUS:old[17],net.PRIMARY:models[(net.PRIMARY,17)]}
    return dict(plan=PLANS[False], job=receipt['input']['job'], original=net.job.SOURCE,
                frozen=sha256(net.serialize(receipt)).hexdigest(), seed=17,
                openings=len(x), unique=len(unique), also_in_train=len(common),
                orders={key:dict(Counter(decision.opening_choices(x,m['first'])))
                        for key,m in actors.items()},
                scope='only first purchase is read; fixed protection, no full-policy evaluation',
                authority='none')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--transfer', type=Path)
    args = parser.parse_args()
    result = (transfer(args.directory,args.transfer) if args.transfer else
              evaluate(args.directory, smoke=args.smoke))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
