"""Paired exercise rewards. Decisions never receive the future, family or seed."""
from hashlib import sha256
import json
import math
import re
from pathlib import Path

from tools import (net_league as lab, net_reward_arena as arena, net_reward_batch as batch,
                   net_reward_return as returns, net_study as study)

PLANS = {True: '278a2eefbc4227238d16a322117f6554e44b3d50c40d16d9aff2ceb800a8fb3a',
         False: '6b3855e05acc9f2bc314e94ec529750b20701cb79043be5155c86e8c17493d7c'}
METHODS = ('loss72', 'capital72', 'capital108')
PATHS = tuple('_'.join((p, a, b)) for p, a in arena.STARTS for b in arena.POSTURES)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def margin(point, metric):
    def amount(s):
        if metric == 'capital':
            # Queued amounts have already been paid. A finished unit replaces its job.
            return math.fsum(s[k] for k in ('stock', 'paid', 'cargo', 'hp'))
        if metric == 'exchange':
            return -s['loss']
        raise ValueError('unknown measure')
    return round(amount(point['own']) - amount(point['other']), 4)


def reward(initial, middle, end, *, metric):
    """Relative to this trial's starting capital. No terminal victory in these drills."""
    start = margin(initial, metric)
    series = [0, margin(middle, metric)-start, margin(end, metric)-start]
    return returns.trajectory(series, outcome=None)


def _point(row, second):
    require(row['time'] == second, 'mismatched clock')
    for label in ('own', 'other'):
        side = row[label]
        for k in ('loss', 'stock', 'hp', 'paid', 'cargo', 'miners', 'delivered',
                  'military', 'made', 'workers'):
            require(_number(side[k]) and side[k] >= 0 and (k == 'hp' or type(side[k]) is int),
                    'invalid ledger')
        require(side['paid'] == 0, 'unexpected pending unit in exercise')
    return row


def _x(vector, step):
    require(len(vector) == len(arena.FEATURES) and all(_number(v) and v >= 0 for v in vector)
            and vector[-1] == step, 'invalid visible inputs')
    return vector


def _hash(key):
    return type(key) is str and re.fullmatch('[a-f0-9]{64}', key) is not None


def drill(record, *, assessment=False):
    """Twelve first orders and four followups. Drop aliases where there are no troops."""
    job, data = record['job'], record['result']
    split = job['split']
    require(split == 'smoke' or (split == 'test' if assessment else split in ('train', 'valid')),
            'wrong split for purpose')
    require(_hash(data['start']) and len(data['history']) == len(arena.STARTS), 'fixture changed')
    root = _point(data['initial'], 0)
    x = _x(data['x'], 0)
    result = dict(x=x, next_x=[], first_mask=[], second_mask=[],
                  r0=[], r1=[], validation=[])
    if assessment:
        result.update(reference=[], workers=[], delivered=[], troops=[])
    for state, (production, action) in zip(data['history'], arena.STARTS, strict=True):
        require((state['production'], state['action']) == (production, action)
                and _hash(state['checksum']), 'initial action order')
        mid = _point(state['middle'], arena.TURN)
        require(mid['own']['made'] == 2*int(production == 'army')
                and mid['own']['workers'] == int(production == 'worker'), 'training receipt mismatch')
        nx = _x(state['x'], 1)
        result['next_x'].append(nx)
        initial_force = x[0]+x[1] > 0
        mobile = nx[0]+nx[1] > 0
        require(initial_force == (root['own']['military'] > 0)
                and mobile == (mid['own']['military'] > 0), 'unrecognized mobilization')
        result['first_mask'].append(initial_force or production == 'army' or action == 'idle')
        result['second_mask'].append([mobile or b == 'idle' for b in arena.POSTURES])
        first = None
        second, later, checksums = [], [], set()
        for b, name in zip(state['branches'], arena.POSTURES, strict=True):
            require(b['action'] == name and _hash(b['checksum']), 'followup order')
            checksums.add(b['checksum'])
            end = _point(b['end'], arena.TRAIN_END)
            extra = _point(b['extra'], arena.EXTENDED)
            paths = [reward(root, mid, end, metric='exchange'),
                     reward(root, mid, end, metric='capital'),
                     reward(root, mid, extra, metric='capital')]
            head = [v['steps'][0] for v in paths]
            require(first is None or first == head, 'first reward depends on later decision')
            first = head
            second.append([v['steps'][1] for v in paths])
            later.append(round(margin(extra, 'capital')-margin(root, 'capital'), 4))
            if assessment:
                tail = _point(b['tail'], arena.FOLLOW)
                result['reference'].append(round(margin(tail, 'capital')-margin(root,'capital'), 4))
                result['workers'].append(tail['own']['miners'])
                result['delivered'].append(tail['own']['delivered'])
                result['troops'].append(tail['own']['military'])
        require(mobile or len(checksums) == 1, 'masked followup still affects outcome')
        result['r0'].append(first)
        result['r1'].append(second)
        result['validation'].append(later)
    for base in (0, 4):
        if not result['first_mask'][base]:
            require(len({s['checksum'] for s in data['history'][base:base+4]}) == 1,
                    'masked opening still affects outcome')
    return result


def read(folder, splits):
    """Refuse missing, changed, mixed, or duplicate records. No holdout in the training API."""
    smoke = splits == ('smoke',)
    require(splits in (('train', 'valid'), ('test',), ('smoke',)), 'invalid partition request')
    require(lab.project_data.verify(folder)['kind'] == 'study-plan', 'wrong folder')
    protocol = json.loads((folder/'result.json').read_bytes())
    digest = lab.digest(protocol)
    require(digest == PLANS[smoke] and {k:v for k,v in protocol.items() if k!='files'}
            == batch.protocol(smoke=smoke), 'unexpected protocol')
    for key in batch.MODULES:
        src = Path(__file__).with_name(key+'.py').read_text('utf8')
        require(sha256(src.encode()).hexdigest() == protocol['files']['sources'][key],
                'exercise implementation changed')
    requested = [j for j in protocol['jobs'] if j['split'] in splits]
    keys = {lab.digest(j) for j in requested}
    found, rows = {}, {}
    for path in (folder.parent).glob('*-study-'+digest[:20]+'-*'):
        record = json.loads((path/'result.json').read_bytes())
        job = record['job']
        if job['split'] not in splits:
            continue
        lab.project_data.verify(path)
        key = lab.digest(job)
        require(record['source'] == 'simulation' and record['plan'] == digest
                and key in keys and key not in found, 'unexpected exercise record')
        found[key] = lab.digest(record)
        rows[key] = drill(record, assessment=smoke or splits == ('test',))
    require(keys == set(found), f'incomplete episodes {len(found)}/{len(keys)}')
    return [(j, rows[lab.digest(j)]) for j in requested], dict(plan=digest, index=lab.digest(found))
