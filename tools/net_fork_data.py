"""Turn immutable synthetic trajectories into matched examples, without crossing splits."""
from collections import Counter
from hashlib import sha256
import json
import re

from tools import (net_branch_value, net_decode, net_fork, net_fork_batch, net_fork_losses,
                   net_league as lab,
                   net_match_policy as policy, net_study as study)

PLAN = '2e693c84b91a49b751ebfcc267104bb26c0aacce8d362336bf64fd9c4cb5cb4d'
SMOKE = '86cc8a9e2a31c66174bdd8ca047e44d29663e0adecc307a21a0fcbe5af305067'
MODES = ('1v1', '2v2')


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _endpoint(v, game, tick, hz, kinds):
    r = v['report']
    _require(_hash(v['checksum']) and r['seed'] == game['seed'] and
             len(r['players']) == len(game['teams']) and
             all(r['players'][str(i)]['team'] == t for i, t in enumerate(game['teams'], 1)),
             'unexpected branch identity')
    stop = tick + net_fork.HORIZON*hz
    _require(tick < r['tick'] == r['time']*hz <= stop and
             (r['tick'] == stop or r['status'] in ('draw', 'win')), 'wrong horizon')
    done = v['trained']
    _require(done is None or (tick < done['tick'] <= r['tick'] and done['kind'] in kinds),
             'training completion outside window')
    return r


def examples(job, v, model):
    g = job['game']
    seat, hz = g['slot'], v['hz']
    _require(v['source'] == 'simulation' and v['schema'] == 'ab.forks.v1' and
             v['game'] == g and v['profile'] == job['profile'] and
             v['verified_reference'] is job['verify'] and v['order_cutoff'] == 1800 and
             v['opportunity_cap'] == net_fork.MAX_ORDERS and v['horizon'] == net_fork.HORIZON and
             type(hz) is int and hz > 0 and len(v['samples']) <= min(v['orders'], net_fork.MAX_ORDERS),
             'wrong source, clock, protocol or seat')
    resume = 0
    for s in v['samples']:
        f = s['frame']
        raw, old, tick, target = f['raw'], f['prior_x'], f['tick'], f['target']
        _require(_hash(f['start']) and type(tick) is int and resume <= tick < 1800*hz
                 and tick % (hz*net_fork.PERIOD) == 0 and raw[11] == tick//hz
                 and type(target) is int and 1 <= target <= len(g['teams'])
                 and g['teams'][target-1] != g['teams'][seat-1], 'invalid target or clock')
        resume = tick+net_fork.COOLDOWN*hz
        funds = f['budget']
        _require(f['x'] == net_fork.encode(raw) and raw[:5] == [old[j] for j in (2,3,6,7,5)]
                 and len(funds) == 4 and all(type(n) is int and n >= 0 for n in funds)
                 and all(a <= b for a, b in zip(funds[:3], raw[6:9])), 'invalid public state')
        scores = net_decode.score(model, old)
        _, blocked = policy.decide(lab.REFERENCE, old, scores, funds, True, False)
        _require(f['scores'] == scores and f['blockers'] == blocked and net_fork.eligible(
                 dict(inputs=old, budget=funds, blocked=blocked, item='archer')), 'illegal pair')
        a = _endpoint(s['bow'], g, tick, hz, ('archer', 'crossbowman'))
        b = _endpoint(s['skirm'], g, tick, hz, ('skirmisher', 'elite_skirmisher'))
        d = net_branch_value.evaluate(a, b, slot=seat)
        _require(d == s['delta'], 'payoff mismatch')
        yield dict(group=str(g['seed']), mode=job['mode'], split=job['split'], profile=v['profile'],
                   tick=tick, x=f['x'], raw=raw, budget=funds, gain=d['exchange'],
                   parts=net_fork_losses.parts(a, b, slot=seat) if d['comparable'] else None,
                   comparable=d['comparable'], balance=d['balance'], villagers=d['villagers'],
                   produced_villagers=d['produced_villagers'], win_delta=d['win_delta'],
                   rule=not blocked, net=not blocked and scores[3] > scores[2],
                   bow_finished=s['bow']['trained'] is not None,
                   skirm_finished=s['skirm']['trained'] is not None)


def read(folder, *, splits=('train', 'valid'), smoke=False):
    """No test labels or test examples returned to model selection."""
    expected = SMOKE if smoke else PLAN
    allowed = {'smoke'} if smoke else set(net_fork_batch.PARTS)
    _require(bool(splits) and set(splits) <= allowed, 'unknown split')
    lab.project_data.verify(folder)
    plan = json.loads((folder/'result.json').read_bytes())
    _require(lab.digest(plan) == expected, 'wrong fork study')
    root = folder.parent.parent
    weights = root/study.WEIGHTS
    _require(sha256(weights.read_bytes()).hexdigest() == plan['files']['weights'], 'wrong teacher')
    model = lab.net_capture.read_wide(weights)
    requested = {lab.digest(j): j for j in plan['jobs'] if j['split'] in splits}
    index, stats, rows = {}, {}, []
    for d in sorted((root/'simulations').glob('*-study-'+expected[:20]+'-*')):
        record = json.loads((d/'result.json').read_bytes())
        j = record['job']
        if j['split'] not in splits:
            continue
        lab.project_data.verify(d)
        key = lab.digest(j)
        _require(record['plan'] == expected and record['source'] == 'simulation' and
                 key in requested and key not in index, 'mixed, duplicate or unexpected job')
        index[key] = lab.digest(record)
        v = record['result']
        samples = list(examples(j, v, model))
        rows.extend(r for r in samples if r['comparable'])
        sub = stats.setdefault(j['split'], {}).setdefault(j['mode'], Counter())
        sub.update(games=1, requests=v['orders'], no_opportunity=int(not samples), pairs=len(samples),
                   unequal=sum(not r['comparable'] for r in samples),
                   unfinished_bow=sum(not r['bow_finished'] for r in samples),
                   unfinished_skirm=sum(not r['skirm_finished'] for r in samples))
    _require(set(requested) == set(index), f'incomplete {len(index)}/{len(requested)}')
    rows.sort(key=lambda r: (r['group'], r['tick']))
    return rows, dict(plan=expected, index=lab.digest(index), samples=lab.digest(rows), counts=stats)
