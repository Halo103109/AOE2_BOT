"""Parallel combat, range tempo, TC delay and villager completion predictors."""
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'early_rank' not in globals():
    from training.net_choice_fit import environment, setup, predict_torch, quantize
    from training.net_early import (digest, early_labels, early_fold, early_pick,
                                   early_rank, EARLY_PENALTIES)

EARLY_CONFIGS = [(a, s) for a in ('square', 'robust', 'utility', 'separate') for s in (17, 41, 73)]
EARLY_STEPS = 2000
EARLY_BATCH = 2048


def early_losses(out, y):
    diff = out - y
    square = diff.square().mean(2)
    combat = diff[:, :, 0]
    robust = (torch.nn.functional.smooth_l1_loss(combat, torch.zeros_like(combat),
                                                 reduction='none', beta=.30)
              + diff[:, :, 1:].square().sum(2)) / 4
    full = combat + .2*(diff[:, :, 1]-diff[:, :, 2])
    utility = square + .25*full.square()
    return torch.cat([square[:3], robust[3:6], utility[6:9], square[9:]]).mean(1)


def early_id(job, data):
    if set(data) != {'train', 'valid'} or len(job) != 64:
        raise ValueError('unexpected early panels')
    if set(map(tuple, data['train']['x'][::32, :6])) & set(map(tuple, data['valid']['x'][::32, :6])):
        raise ValueError('early validation overlap')
    return 'ab.net.early.v1', job, digest(data), EARLY_CONFIGS, EARLY_STEPS, EARLY_BATCH


def early_key(state, valid):
    best = None
    models = [quantize(early_fold(state, pen)) for pen in EARLY_PENALTIES]
    hidden = models[0]
    if any(m['w1'] != hidden['w1'] or m['b1'] != hidden['b1'] for m in models):
        raise ValueError('hidden layer changed during quantization')
    h = np.maximum(0, valid['x'] @ np.asarray(hidden['w1'], np.int64).T + hidden['b1'])
    w = np.asarray([m['w2'][3] for m in models], np.int64)
    b = np.asarray([m['b2'][3] for m in models], np.int64)
    picks = ((h @ w.T + b) > 0) & valid['gate'][:, None]
    for price, pick in zip(EARLY_PENALTIES, picks.T, strict=True):
        candidate = early_rank(pick, valid), price
        best = min(candidate, best) if best is not None else candidate
    return best


def early_fit(data, folder, job, stop=EARLY_STEPS, *, resume=False):
    ident = early_id(job, data)
    if not 1 <= stop <= EARLY_STEPS:
        raise ValueError('invalid steps')
    path = Path(folder) / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    p, masks = setup()
    # Separate arm allocates half the neurons to combat and half to economics.
    masks[2][-3:, 1:, :16] = 0
    with torch.no_grad():
        for a, mask in zip(p, masks, strict=True):
            a.mul_(mask)
    assert p[0].shape == (12, 32, 12) and torch.equal(p[0][:3], p[0][3:6])
    opt = torch.optim.Adam(p, lr=.004)
    rand = torch.Generator(device='cuda').manual_seed(700411)
    train, valid = data['train'], data['valid']
    x = torch.tensor(train['x'], device='cuda', dtype=torch.float32) / 8
    y = torch.tensor(early_labels(train), device='cuda', dtype=torch.float32)
    step, history, best = 0, [], [None] * len(EARLY_CONFIGS)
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
        ix = torch.randint(len(x), (3, EARLY_BATCH), device='cuda', generator=rand).repeat(4, 1)
        loss = early_losses(predict_torch(p, x[ix]), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        with torch.no_grad():
            for a, mask in zip(p, masks, strict=True):
                a.grad.mul_(mask)
        opt.step()
        if i % 200 and i != stop:
            continue
        params = [a.detach().cpu() for a in p]
        if not torch.isfinite(loss).all() or any(not torch.isfinite(a).all() for a in params):
            raise ValueError('unstable update')
        keys = []
        for j in range(len(EARLY_CONFIGS)):
            saved = [v[j].clone() for v in params]
            key, price = early_key([v.numpy() for v in saved], valid)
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


def early_smoke(data, folder, job):
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        early_fit(data, path / 'resume', job, 20)
        a = early_fit(data, path / 'resume', job, 40, resume=True)
        b = early_fit(data, path / 'direct', job, 40)
        if (not torch.equal(a['rng'], b['rng']) or a['history'][-1] != b['history'][-1]
                or any(not torch.equal(x, y) for x, y in zip(a['params'], b['params'], strict=True))):
            raise ValueError('failed exact resume')
        print('12 models: exact 20 + 20 vs 40')


def early_finish(ck, data, folder, job, env):
    if ck['id'] != early_id(job, data) or ck['step'] != EARLY_STEPS:
        raise ValueError('wrong run or incomplete checkpoint')
    valid = data['valid']
    entries, models = [], []
    for (arm, seed), item in zip(EARLY_CONFIGS, ck['best'], strict=True):
        state = [p.numpy() for p in item['state']]
        key, price = early_key(state, valid)
        if key != item['key'] or price != item['price'] or not np.isfinite(key).all():
            raise ValueError('selection mismatch')
        w, b, v, c = early_fold(state, price)
        model = quantize((w, b, v, c))
        fp = valid['gate'] & ((np.maximum(0, valid['x']/8 @ w.T + b) @ v.T + c)[:, 3] > 0)
        flips = int(np.sum(fp != early_pick(model, valid)))
        if early_rank(early_pick(model, valid), valid) != key:
            raise ValueError('full and accelerated validation disagree')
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
