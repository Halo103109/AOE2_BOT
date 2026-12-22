"""Reconstruct every update chain and compare behavior on non-test openings."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from hashlib import sha256
from statistics import fmean

from tools.net_eco_audit import audit
from tools.net_eco_contributions import decompose
from tools.net_eco_rivals import report as rivals
from tools.net_eco_changes import compare
from tools.net_eco_pairs import summarize
from tools.net_eco_preference import summarize as preferences
from . import batch, holdout, labels, policy, reinforce, trials

STOPS = (4, 8, 12, 16)
KEYS = ('delivered', 'villagers', 'lost_villagers', 'trained', 'military', 'no_army',
        'feudal_capped_s', 'castle', 'idle_need_s', 'blocked_s', 'reward')


def device_check(directory, label):
    """Compare one CUDA replay against the CPU update at the same starting weights."""
    comparison = directory/'cuda-replay'/label
    reference = directory/label
    check = batch.read(comparison/'receipt.json')
    for name in ('result.json', 'info.json', 'checkpoint.pt'):
        if sha256((comparison/name).read_bytes()).hexdigest() != check['files'][name]:
            raise ValueError('mismatched GPU comparison archive')
    result = batch.read(comparison/'result.json')
    info = batch.read(comparison/'info.json')
    data = batch.read(reference/'ppo.json')
    if (result['job'] != batch.digest(data) or result['job'] != info['job']
            or check['job'] != result['job'] or batch.digest(result) != check['model']
            or info['smoke']['digest'] != check['model'] or not info['smoke']['resume_exact']
            or result['step'] != 6 or info['engine']['device'] != 'cuda'
            or batch.read(reference/'info.json')['engine']['device'] != 'cpu'):
        raise ValueError('unmatched GPU comparison')
    arm, index = label.split('-')
    cpu = reinforce.model_at(directory, arm, int(index))
    cuda, = result['models']
    peak, changed = 0., 0
    for features, *_ in data['steps']:
        p, q = policy.forward(cpu, features), policy.forward(cuda, features)
        peak = max(peak, max(abs(x-y) for x,y in zip(p, q, strict=True)))
        changed += p.index(max(p)) != q.index(max(q))
    return dict(engine=info['engine'], receipt=check, n=len(data['steps']),
                changed=changed, max_error=peak, cpu=batch.digest(cpu), cuda=batch.digest(cuda))


def checkpoint(directory, arm, index, previous):
    """Only use output of the original jobs with an uninterrupted custody chain."""
    folder = directory/f'{arm}-{index:02d}'
    model = reinforce.model_at(directory, arm, index)
    jobs = list(reinforce.schedule(arm, index, previous))
    rows = labels.records(folder/'rollouts', jobs)
    data = reinforce.update(jobs, rows)
    receipt = batch.read(folder/'receipt.json')
    info = batch.read(folder/'info.json')
    result = batch.read(folder/'result.json')
    smoke = info['smoke']
    expected = batch.digest(data)
    if (info['job'] != expected or smoke['job'] != expected or result['job'] != expected
            or not smoke['resume_exact'] or smoke['digest'] != receipt['model']
            or info['checkpoint'] != receipt['files']['checkpoint.pt']
            or info['engine']['device'] not in ('cpu', 'cuda')
            or [h['step'] for h in result['history']] != list(range(1, 7))):
        raise ValueError('unexpected training or checkpoint record')
    last = result['history'][-1]
    summary = dict(index=index, receipt=receipt, engine=info['engine'], games=len(rows),
                   decisions=len(data['steps']), kl=last['approx_kl'], clipped=last['clip_fraction'],
                   model=batch.digest(model), previous=batch.digest(previous),
                   archive=batch.read(folder/'rollouts/summary.json'),
                   outcomes=dict(Counter(r['outcome']['status'] for r in rows)),
                   zero={m: sum(r['checkpoints'][t]['no_army'] for r in rows)
                         for m,t in holdout.HORIZONS.items()})
    return model, rows, summary


def paired(rows, pairs):
    """Never apply a release criterion to the development results."""
    result = {}
    for key in pairs:
        t, b = key.split('-')
        result[key] = dict(audit=audit(rows, treatment=t, baseline=b))
        if result[key]['audit']['skipped']:
            continue
        for minute, point in holdout.HORIZONS.items():
            frames = holdout.measurements([r for r in rows if r['arm'] in (t, b)], point)
            for r in frames:
                r['metrics'] = {k: r['metrics'][k] for k in KEYS}
            q = summarize(frames, treatment=t, baseline=b)
            result[key][minute] = q['metrics']
    return result


def training(directory, stop):
    if stop not in STOPS:
        raise ValueError('unknown development checkpoint')
    states = [v[0] for v in batch.read(directory/'paired.json')['valid']]
    original = reinforce.model_at(directory, 'C', 0)
    curves = {}
    for arm in reinforce.BASE:
        model = original
        history, rollouts = [], []
        for index in range(1, stop+1):
            model, rows, row = checkpoint(directory, arm, index, model)
            label = f'{arm}-{index:02d}'
            if (directory/'cuda-replay'/label/'receipt.json').exists():
                row['cuda_replay'] = device_check(directory, label)
            history.append(row)
            rollouts.extend(rows)
        curves[arm] = dict(history=history, preferences=preferences(rollouts),
                           decisions=compare(original, model, states), contributions=decompose(rollouts),
                           n=len(rollouts), seeds=len({r['seed'] for r in rollouts}),
                           steps=sum(r['decisions'] for r in history),
                           devices=dict(Counter(r['engine']['device'] for r in history)))
    return curves


def development(directory, stop):
    if stop not in STOPS:
        raise ValueError('unknown development checkpoint')
    jobs, rows = [], []
    for arm in holdout.ARMS:
        n = stop if arm in reinforce.BASE else 0
        model = None if arm in ('A','B') else reinforce.model_at(directory, arm, n)
        suffix = f'-{n:02d}' if n else ''
        schedule = trials.development(arm, model)
        jobs.extend(schedule)
        rows.extend(labels.records(directory/f'dev-{arm}{suffix}', schedule))
    holdout.paired(rows)
    means = {}
    for m, t in holdout.HORIZONS.items():
        means[m] = {}
        for arm in holdout.ARMS:
            sample = [r for r in rows if r['arm'] == arm and t in r['checkpoints']]
            frames = holdout.measurements(sample, t)
            means[m][arm] = dict(n=len(frames),
                metrics={k:fmean(r['metrics'][k] for r in frames) for k in KEYS} if frames else {})
    complete = all(all(t in r['checkpoints'] for t in holdout.HORIZONS.values()) for r in rows)
    subgroups = {a:rivals(jobs, rows, treatment=a) for a in reinforce.BASE} if complete else None
    return dict(n=len(rows), records=batch.digest(rows), means=means, opponents=subgroups,
                comparison=paired(rows, ('D-C','D2-C','D-B','D2-B','D-A')))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('round', type=int, choices=STOPS)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = dict(schema='ab.eco.progress.v1', round=args.round,
                training=training(args.directory, args.round),
                dev=development(args.directory, args.round))
    batch.save(args.output, data)
    for arm in reinforce.BASE:
        print(arm, 'games', data['training'][arm]['n'],
              'preferences', data['training'][arm]['preferences'],
              'choices', data['training'][arm]['decisions']['all'])
