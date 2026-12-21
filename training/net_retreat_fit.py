"""Batched counterfactual loss comparisons for the AB-Net fire observer."""
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'fire_key' not in globals():
    from training.net_choice_fit import environment, setup, predict_torch, quantize
    from training.net_retreat import decisions, digest, fire_key


EXPERIMENT = 'ab.net.fire.v1'
CONFIGS = [(arm, seed) for arm in ('delta', 'robust', 'auxiliary', 'precision')
           for seed in (17, 41, 73)]
FIRE_STEPS = 2000
FIRE_BATCH = 512


def fire_losses(out, y):
    error = out[:, :, 3] - out[:, :, 2] - y[:, :, 3]
    direct = error.square()
    robust = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error),
                                                reduction='none', beta=.1)
    extra = (out[:, :, :2] - y[:, :, :2]).square().mean(dim=2)
    paired = direct + extra
    return torch.cat([direct[:3], robust[3:6], paired[6:9],
                      paired[9:] / (1 + 10 * y[9:, :, 2].square())]).mean(dim=1)


def fire_id(job, data):
    if set(data) != {'train', 'valid'} or len(job) != 64:
        raise ValueError('unexpected fire panels')
    return EXPERIMENT, job, digest(data), CONFIGS, FIRE_STEPS, FIRE_BATCH


def fire_fit(data, folder, job, stop=FIRE_STEPS, *, resume=False):
    path = Path(folder) / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    ident = fire_id(job, data)
    if not 1 <= stop <= FIRE_STEPS:
        raise ValueError('invalid steps')
    p, _ = setup()  # same unmasked 12x32x4 initialization for every loss
    assert p[0].shape == (12, 32, 12) and torch.equal(p[0][:3], p[0][-3:])
    opt = torch.optim.Adam(p, lr=.004)
    rand = torch.Generator(device='cuda').manual_seed(680311)
    train, valid = data['train'], data['valid']
    x = torch.tensor(train['x'][train['gate']], device='cuda', dtype=torch.float32) / 8
    y = torch.tensor(train['targets'][train['gate']], device='cuda', dtype=torch.float32)
    step, history, best = 0, [], [None] * len(CONFIGS)
    if resume:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['id'] != ident or not 0 < ck['step'] <= stop:
            raise ValueError('checkpoint identity mismatch')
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
        ix = torch.randint(len(x), (3, FIRE_BATCH), device='cuda', generator=rand).repeat(4, 1)
        loss = fire_losses(predict_torch(p, x[ix]), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if i % 100 and i != stop:
            continue
        params = [a.detach().cpu() for a in p]
        if not torch.isfinite(loss).all() or any(not torch.isfinite(a).all() for a in params):
            raise ValueError('unstable update')
        keys = []
        for j in range(len(CONFIGS)):
            saved = [v[j].clone() for v in params]
            key = fire_key(quantize([v.numpy() for v in saved]), valid)
            if best[j] is None or key < best[j]['key']:
                best[j] = dict(key=key, step=i, state=saved)
            keys.append(key)
        history.append(dict(step=i, loss=loss.detach().cpu().tolist(), validation=keys))
        temp = path.with_suffix('.tmp')
        torch.save(dict(id=ident, step=i, best=best, rng=rand.get_state(), params=params,
                        optimizer=opt.state_dict(), history=history), temp)
        temp.replace(path)
        print('step', i, 'validation', min(keys), 'elapsed', round(time.monotonic()-start, 2),
              flush=True)
    return torch.load(path, map_location='cpu', weights_only=True)


def fire_smoke(data, folder, job):
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        fire_fit(data, path / 'resume', job, 20)
        a = fire_fit(data, path / 'resume', job, 40, resume=True)
        b = fire_fit(data, path / 'direct', job, 40)
        if (not torch.equal(a['rng'], b['rng']) or a['history'][-1] != b['history'][-1]
                or any(not torch.equal(x, y) for x, y in zip(a['params'], b['params'], strict=True))):
            raise ValueError('failed exact resume')
        print('12 models: exact 20 + 20 vs 40')


def fire_finish(ck, data, folder, job, env):
    if ck['id'] != fire_id(job, data) or ck['step'] != FIRE_STEPS:
        raise ValueError('wrong run or incomplete checkpoint')
    valid = data['valid']
    entries = []
    for (arm, seed), e in zip(CONFIGS, ck['best'], strict=True):
        w, b, v, c = [t.numpy().astype(np.float64) for t in e['state']]
        model = quantize((w, b, v, c))
        key = fire_key(model, valid)
        if key != e['key'] or not np.isfinite(key[0]):
            raise ValueError('inconsistent selected key')
        scores = np.maximum(0, valid['x'] / 8 @ w.T + b) @ v.T + c
        fp = valid['gate'] & (scores[:, 3] > scores[:, 2])
        flips = int(np.sum(fp != decisions(model, valid)))
        entries.append(dict(arm=arm, seed=seed, key=key, step=e['step'], flips=flips))
    j = min(range(len(entries)), key=lambda i: (entries[i]['key'], entries[i]['step'], i))
    model = quantize([p.numpy() for p in ck['best'][j]['state']])
    report = dict(id=ck['id'], env=env, step=ck['step'], selected=entries[j],
                  candidates=entries, history=ck['history'])
    for name, obj in [('summary', report), ('model', model)]:
        raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n'
        (folder / (name + '.json')).write_text(raw, encoding='utf8')
    print('frozen', report['selected'])
    return report
