"""Recompute the winners on development data. Keep all holdout outcomes offline."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from tools import net_reward_arena as arena, net_reward_data as source, net_reward_job as job
from tools import net_reward_stump as stump
from tools.net_retreat_data import snapshot
from tools.net_reward_data import require
from training import net_reward_panel as panel

FILES = ('summary.json', 'candidates.json', 'smoke.json', 'checkpoint.pt', 'log.txt')
BASELINE = 'loss72'
PROPOSED = 'capital108'
IDLE = arena.POSTURES.index('idle')


def canonical(row, first, second):
    """Do not turn different names for having no troops into extra choices."""
    if not row['first_mask'][first]:
        first = first//4*4 + IDLE
    if not row['second_mask'][first][second]:
        second = IDLE
    require(row['first_mask'][first] and row['second_mask'][first][second],
            'action mask has no canonical equivalent')
    return first, second


def threshold(rows):
    """One split per stage. Choose the later action using observations only."""
    if not rows or any(job['split'] != 'train' for job, _ in rows):
        raise ValueError('only training states')
    k = panel.METHODS.index(PROPOSED)
    next_states = []
    for _, r in rows:
        for i, ok in enumerate(r['first_mask']):
            if ok and all(r['second_mask'][i]):
                next_states.append(dict(split='train', x=r['next_x'][i],
                                        values=[a[k] for a in r['r1'][i]]))
    second = stump.fit(next_states)
    initial = []
    for _, r in rows:
        values = []
        for i in range(len(arena.STARTS)):
            a, _ = canonical(r, i, IDLE)
            _, b = canonical(r, a, stump.choose(second, r['next_x'][a]))
            values.append(r['r0'][a][k] + r['r1'][a][b][k])
        initial.append(dict(split='train', x=r['x'], values=values))
    return dict(first=stump.fit(initial), second=second)


def simple(model, row):
    a, _ = canonical(row, stump.choose(model['first'], row['x']), IDLE)
    return canonical(row, a, stump.choose(model['second'], row['next_x'][a]))


def _neutral(train, candidates):
    masks = {'first': train['x'], 'second': train['next_x'][train['first_mask']]}
    unseen = {n: np.flatnonzero((x == 0).all(axis=0)).tolist() for n, x in masks.items()}
    for m in candidates:
        for part, ids in unseen.items():
            require(not np.any(np.asarray(m[part][0])[:, ids]),
                    'unsupported feature has non-neutral weights')
    return unseen


def verify(result, candidates, smoke, task, data):
    trials = [list(v) for v in panel.TRIALS]
    ident = ['ab.reward.q.v1', task, trials, panel.WIDTH, panel.BATCH, panel.STEPS, 100]
    n = len(trials)
    require(smoke['job'] == task and smoke['resume_exact'] is True and smoke['backup_exact'] is True
            and 0 <= smoke['backup_max_error'] <= 1e-5 and smoke['trials'] == n and result['environment']['gpu'] and result['environment']['cuda'],
            'missing GPU or resume evidence')
    require(result['id'] == ident and result['job'] == task and result['step'] == 2*panel.STEPS
            and len(candidates) == n and len(result['metrics']) == n, 'wrong training run')
    require([row['step'] for row in result['history']] == list(range(100, 2*panel.STEPS+1, 100)),
            'incomplete training trajectory')
    for row in result['history']:
        require(len(row['loss']) == n and all(type(y) in (int, float) and math.isfinite(y)
                                                and y >= 0 for y in row['loss']), 'loss history')
    metrics = []
    for m, v in zip(candidates, result['metrics'], strict=True):
        check = panel.assess_valid(m, data['valid'])
        require(set(m) == {'first','second'} and check.keys() == v.keys()
                and all(v[k] == check[k] for k in check if k != 'mean')
                and math.isclose(v['mean'], check['mean'], rel_tol=0., abs_tol=1e-9),
                'validation choices or score changed')
        metrics.append(check)
    require(panel.winners(metrics) == result['selected'], 'wrong validation winners')
    return _neutral(data['train'], candidates)


def training_options(rows):
    """Which purchases can tie for the highest training reward? No rollout beyond 108s."""
    result = {}
    for origin, r in rows:
        require(origin['split'] == 'train', 'training openings only')
        group = result.setdefault(origin['family'], {})
        for k, method in enumerate(panel.METHODS):
            values = {}
            for a, (production, _) in enumerate(arena.STARTS):
                if not r['first_mask'][a]:
                    continue
                for b, ok in enumerate(r['second_mask'][a]):
                    if ok:
                        score = round(r['r0'][a][k]+r['r1'][a][b][k], 12)
                        values[production] = max(values.get(production, score), score)
            require(set(values) == set(arena.PRODUCTION), 'missing production alternative')
            shared = '+'.join(name for name in arena.PRODUCTION if values[name] == max(values.values()))
            counts = group.setdefault(method, {})
            counts[shared] = counts.get(shared, 0)+1
    return result


def serialize(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def freeze(plan):
    folder = plan.parent.parent/'training'/job.STUDY
    rows, meta = source.read(plan, job.SPLITS)
    manifest, files = job.inputs(rows, meta)
    for name, raw in files.items():
        require((folder/name).read_bytes() == raw, 'training inputs changed')
    outputs = {name: (folder/name).read_bytes() for name in FILES}
    require(all(outputs.values()), 'missing outputs')
    result, candidates, smoke = [json.loads(outputs[name]) for name in FILES[:3]]
    task = manifest['job']
    require(task.encode() in outputs['log.txt'] and b'step 800 max loss' in outputs['log.txt'],
            'missing execution log')
    data = {s: panel.unpack_rows(files[s+'.bin'], s) for s in job.SPLITS}
    zeros = verify(result, candidates, smoke, task, data)
    train = [p for p in rows if p[0]['split'] == 'train']
    baseline = threshold(train)
    chosen = {name: candidates[j] for name, j in result['selected'].items()}
    receipt = dict(schema='ab.reward.selection.v1', manifest=manifest,
                   artifacts={k:sha256(b).hexdigest() for k,b in outputs.items()},
                   smoke=smoke, summary=result, threshold=baseline, neutral=zeros,
                   training_options=training_options(train),
                   primary=PROPOSED, previous=BASELINE, authority='none')
    snapshot(folder/'frozen.json', serialize(receipt))
    return receipt, chosen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    print(json.dumps(freeze(parser.parse_args().plan)[0], indent=2))
