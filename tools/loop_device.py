"""Check frozen seat encoders on training data before allowing a GPU fit.

This command never runs an optimizer, samples a game, or opens a holdout.
It compares one-seat CPU inference to a batched forward pass using the
same weights and checks the actual PPO behavior-reproduction tolerances.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.loop import archive, shards
from training.loop.protocol import digest, require


def verify(rows, spec, device):
    import torch
    from training.loop.learner import _ppo_check
    from training.loop.rich import StructuredScorer
    require(rows and any(sum(row['mask']) > 1 for row in rows), 'need at least one real choice')
    require(device == 'cpu' or (device == 'cuda' and torch.cuda.is_available()), 'CUDA unavailable')
    source = StructuredScorer(spec)
    target = StructuredScorer(spec, device=device)
    refs = [source.infer(r['x'], r['mask'], state=r['state']) for r in rows]
    got = target.many(rows)
    error, examples, changes = {}, [], 0
    for row, a, b in zip(rows, refs, got, strict=True):
        for k in ('pi', 'v', 'q', 'q_wdl'):
            pairs = list(zip(a[k], b[k], strict=True))
            require(all((i is None) == (j is None) for i, j in pairs), 'different output masks')
            active = [(i, j) for i, j in pairs if i is not None]
            if k == 'q_wdl':
                active = [(u, v) for left, right in active for u, v in zip(left, right, strict=True)]
            delta = max(abs(i-j) for i, j in active)
            error[k] = max(error.get(k, 0.), delta)
        error['critic'] = max(error.get('critic', 0.), abs(a['critic']-b['critic']))
        p = a['pi']
        require(all(ok or (p[i] == b['pi'][i] == 0.) for i, ok in enumerate(row['mask'])),
                'illegal action probability')
        action = max(range(len(p)), key=p.__getitem__)
        changes += action != max(range(len(p)), key=b['pi'].__getitem__)
        examples.append(dict(row, action=action, probability=p[action], distribution=p,
                             value=a['critic'], weight=row.get('weight', 1.)))
    kl = _ppo_check(target.net, examples, device, len(rows), origin=True)
    require(max(error.values()) < 1e-4, 'cross-device output drift')
    return dict(device=device, hardware=torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
                torch=str(torch.__version__), samples=len(rows), model=digest(spec),
                phases=spec['phases'], max_abs=error, decision_kl=kl, changed_argmax=changes,
                updates=0, fresh_games=0)


def check(study, device, size, trained=False):
    from training.loop.rich import Structured, vocabulary
    require(type(size) is int and 2 <= size <= 256, 'invalid preflight size')
    protocol = archive.read(study/'protocol.json.gz')
    key = digest(protocol)
    require(study.name == protocol['plan']['name']+'-'+key[:16], 'study folder mismatch')
    ds = shards.open_index(study/'reference'/'train'/'datasets'/'clone')
    require(ds['task'] == 'clone' and ds['split'] == 'train' and ds['engine'] == protocol['engine']
            and ds['reference'] == protocol['reference'], 'unexpected training source')
    rows = []
    for part in ds.index['chunks']:
        require(part['source'] == 'sim' and part['split'] == 'train', 'unexpected partition')
        sample = ds.shard(part)
        # Select both early and late decisions, including a real production choice.
        options = [r for r in sample['rows'] if sum(r['mask']) > 1]
        if options:
            rows.extend([options[0], options[len(options)//2], options[-1]])
        if len(rows) >= size:
            break
    rows = rows[:size]
    require(rows and all(r['split'] == 'train' and r['source'] == 'sim' for r in rows), 'no real choices')
    if trained:
        spec = archive.read(study/'heads'/'clone'/'model.json.gz')
        require(spec['reference'] == protocol['reference'] and spec['phases'] == ['clone'],
                'expected this study’s imitation model')
    else:
        cfg = protocol['plan']['learner']
        spec = Structured(cfg['width'], vocabulary(rows), seed=cfg['seed']).export(protocol['reference'])
    return dict(verify(rows, spec, device), study=key, data=shards.dataset_id(ds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', type=Path)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--size', type=int, default=12)
    p.add_argument('--trained', action='store_true')
    print(json.dumps(check(**vars(p.parse_args())), sort_keys=True))


if __name__ == '__main__':
    main()
