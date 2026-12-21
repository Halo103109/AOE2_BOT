"""Parallel dual-objective training. Only the validation panel selects a tradeoff."""
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'raid_rank' not in globals():
    from training.net_choice_fit import environment, setup, predict_torch, quantize
    from training.net_raid import (digest, raid_labels, raid_fold, raid_pick, raid_argmax,
                                   raid_rank, RAID_MULTIPLIERS)

RAID_CONFIGS = [(a, s) for a in ('square', 'robust', 'utility', 'joint') for s in (17, 41, 73)]
RAID_STEPS = 2000
RAID_BATCH = 512


def raid_losses(out, y):
    diff = out - y
    net, eco = diff[:, :, :2], diff[:, :, 2:]
    square = net.square() + eco.square()
    robust = torch.nn.functional.smooth_l1_loss(net, torch.zeros_like(net),
                                               reduction='none', beta=.25) + eco.square()
    # Coupling the heads at two operating points preserves the individual terms.
    utility = square + .25 * (net + 2*eco).square()
    joint = square + .5 * (net + eco).square() + .1 * (net + 3*eco).square()
    return torch.cat([square[:3], robust[3:6], utility[6:9], joint[9:]]).mean(dim=(1, 2))


def raid_id(job, data):
    if set(data) != {'train', 'valid'} or len(job) != 64:
        raise ValueError('unexpected raid panels')
    if set(map(tuple, data['train']['x'])) & set(map(tuple, data['valid']['x'])):
        raise ValueError('raid validation overlap')
    return 'ab.net.raid.v1', job, digest(data), RAID_CONFIGS, RAID_STEPS, RAID_BATCH


def raid_key(state, valid):
    best = None
    for price in RAID_MULTIPLIERS:
        model = quantize(raid_fold(state, price))
        candidate = raid_rank(raid_pick(model, valid), valid), price
        best = min(candidate, best) if best is not None else candidate
    return best


def raid_fit(data, folder, job, stop=RAID_STEPS, *, resume=False):
    ident = raid_id(job, data)
    if not 1 <= stop <= RAID_STEPS:
        raise ValueError('invalid steps')
    path = Path(folder) / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    p, _ = setup()
    assert p[0].shape == (12, 32, 12) and torch.equal(p[0][:3], p[0][-3:])
    opt = torch.optim.Adam(p, lr=.004)
    rand = torch.Generator(device='cuda').manual_seed(690311)
    train, valid = data['train'], data['valid']
    x = torch.tensor(train['x'], device='cuda', dtype=torch.float32) / 8
    y = torch.tensor(raid_labels(train), device='cuda', dtype=torch.float32)
    step, history, best = 0, [], [None] * len(RAID_CONFIGS)
    if resume:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['id'] != ident or not 0 < ck['step'] <= stop:
            raise ValueError('wrong checkpoint')
        step, history, best = ck['step'], ck['history'], ck['best']
        with torch.no_grad():
            for a, b in zip(p, ck['params'], strict=True):
                a.copy_(b)
        opt.load_state_dict(ck['optimizer'])
        rand.set_state(ck['rng'])
    elif path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    for i in range(step + 1, stop + 1):
        opt.param_groups[0]['lr'] = .004 if i <= 1000 else (.0015 if i <= 1700 else .0005)
        ix = torch.randint(len(x), (3, RAID_BATCH), device='cuda', generator=rand).repeat(4, 1)
        loss = raid_losses(predict_torch(p, x[ix]), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if i % 100 and i != stop:
            continue
        params = [a.detach().cpu() for a in p]
        if not torch.isfinite(loss).all() or any(not torch.isfinite(a).all() for a in params):
            raise ValueError('unstable update')
        keys = []
        for j in range(len(RAID_CONFIGS)):
            saved = [v[j].clone() for v in params]
            key, price = raid_key([v.numpy() for v in saved], valid)
            if best[j] is None or key < best[j]['key']:
                best[j] = dict(key=key, price=price, step=i, state=saved)
            keys.append(key)
        history.append(dict(step=i, loss=loss.detach().cpu().tolist(), validation=keys))
        temp = path.with_suffix('.tmp')
        torch.save(dict(id=ident, step=i, best=best, rng=rand.get_state(), params=params,
                        optimizer=opt.state_dict(), history=history), temp)
        temp.replace(path)
        print('step', i, 'valid', min(keys), 'elapsed', round(time.monotonic()-start, 2), flush=True)
    return torch.load(path, map_location='cpu', weights_only=True)


def raid_smoke(data, folder, job):
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        raid_fit(data, path / 'resume', job, 20)
        a = raid_fit(data, path / 'resume', job, 40, resume=True)
        b = raid_fit(data, path / 'direct', job, 40)
        if (not torch.equal(a['rng'], b['rng']) or a['history'][-1] != b['history'][-1]
                or any(not torch.equal(x, y) for x, y in zip(a['params'], b['params'], strict=True))):
            raise ValueError('failed exact resume')
        print('12 models: exact 20 + 20 vs 40')


def raid_finish(ck, data, folder, job, env):
    if ck['id'] != raid_id(job, data) or ck['step'] != RAID_STEPS:
        raise ValueError('wrong run or incomplete checkpoint')
    valid = data['valid']
    entries, models = [], []
    for (arm, seed), item in zip(RAID_CONFIGS, ck['best'], strict=True):
        state = [p.numpy() for p in item['state']]
        key, price = raid_key(state, valid)
        if key != item['key'] or price != item['price'] or not np.isfinite(key).all():
            raise ValueError('selection mismatch')
        w, b, v, c = raid_fold(state, price)
        model = quantize((w, b, v, c))
        fp = raid_argmax(np.maximum(0, valid['x']/8 @ w.T + b) @ v.T + c)
        flips = int(np.sum(fp != raid_pick(model, valid)))
        entries.append(dict(arm=arm, seed=seed, key=key, price=price, step=item['step'], flips=flips))
        models.append(model)
    j = min(range(len(entries)), key=lambda i: (entries[i]['key'], entries[i]['step'], i))
    report = dict(id=ck['id'], env=env, step=ck['step'], selected=entries[j],
                  candidates=entries, history=ck['history'])
    for name, obj in [('summary', report), ('model', models[j])]:
        raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n'
        (folder / (name + '.json')).write_text(raw, encoding='utf8')
    print('frozen', report['selected'])
    return report
