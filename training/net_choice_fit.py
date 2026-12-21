"""Parallel GPU search for an optional second opinion, only on visible inputs."""
from pathlib import Path
import json
import math
import time

import numpy as np
import torch

if __name__ != '__main__' or 'validation_key' not in globals():
    from training.net_choice import digest, validation_key, decisions

ARMS = ('mse', 'robust', 'components', 'separate')
REPS = (17, 41, 73)
TRIALS = [(arm, seed) for arm in ARMS for seed in REPS]
STEPS, BATCH, WIDTH = 2800, 2048, 32
N = len(REPS)


def environment():
    if not torch.cuda.is_available():
        raise RuntimeError('one Colab GPU required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    return dict(torch=str(torch.__version__), cuda=str(torch.version.cuda), numpy=np.__version__,
                gpu=torch.cuda.get_device_name(0))


def setup():
    trials = []
    for _, seed in TRIALS:
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(12, WIDTH), torch.nn.ReLU(),
                                    torch.nn.Linear(WIDTH, 4))
        trials.append([v.detach() for v in model.parameters()])
    params = [torch.nn.Parameter(torch.stack(g).cuda()) for g in zip(*trials)]
    masks = [torch.ones_like(v) for v in params]
    # The last three estimates cannot use the economic inputs to predict battle outcomes.
    masks[0][-N:, :16, 6:] = 0
    masks[0][-N:, 16:, :6] = 0
    masks[2][-N:, 0, 16:] = 0
    masks[2][-N:, 1, :16] = 0
    return params, masks


def quantize(state):
    w, b, v, c = [np.asarray(p, dtype=np.float64) for p in state]
    s = min(126.5 / max(abs(w).max(), 1.e-7), 32766 / max(8 * abs(b).max(), 1.e-7))
    t = min(126.5 / max(abs(v).max(), 1.e-7), 32766 / max(8 * s * abs(c).max(), 1.e-7))
    values = (s * w, s * b * 8, t * v, t * c * 8 * s)
    return {k: np.rint(x).astype(int).tolist()
            for k, x in zip(('w1', 'b1', 'w2', 'b2'), values, strict=True)}


def predict_torch(p, x):
    w, b, v, c = p
    h = torch.relu(x.bmm(w.transpose(1, 2)) + b[:, None, :])
    return h.bmm(v.transpose(1, 2)) + c[:, None, :]


def losses(pred, y):
    econ = 2 * (y[:, :, 1] + y[:, :, 2])
    delta = y[:, :, 3]
    gap = pred[:, :, 3] - pred[:, :, 2]
    e = gap - delta
    direct = e.square()
    robust = torch.nn.functional.smooth_l1_loss(gap, delta, reduction='none', beta=.75)
    comp = ((pred[:, :, 0] - y[:, :, 0]).square() + (pred[:, :, 1] - econ).square())
    # Extra heads carry the two components. Only the score gap controls the order.
    return torch.cat((direct[:N], robust[N:2*N], (direct + .75 * comp)[2*N:])).mean(dim=1)


def select(weights, val, best, step):
    keys = []
    for j in range(len(TRIALS)):
        state = [p[j].detach().cpu() for p in weights]
        model = quantize([p.numpy() for p in state])
        key = validation_key(model, val)
        if best[j] is None or key < best[j]['key']:
            best[j] = dict(step=step, key=key, state=state)
        keys.append(key)
    return keys


def fit(data, root, job, stop=STEPS, *, resume=False):
    if set(data) != {'train', 'valid'} or not 0 < stop <= STEPS or len(job) != 64:
        raise ValueError('invalid splits or run')
    path = Path(root) / 'checkpoint.pt'
    path.parent.mkdir(exist_ok=True, parents=True)
    ident = ('net-choice-v1', job, digest(data), TRIALS, BATCH, STEPS)
    train = data['train']
    idx = train['gate']
    x = torch.tensor(train['x'][idx], dtype=torch.float32, device='cuda') / 8
    y = torch.tensor(train['targets'][idx], dtype=torch.float32, device='cuda') / 64
    params, masks = setup()
    rng = torch.Generator(device='cuda').manual_seed(673099)
    opt = torch.optim.Adam(params, lr=.006)
    first, best, history = 0, [None] * len(TRIALS), []
    if resume:
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck['id'] != ident or not 0 <= ck['step'] <= stop:
            raise ValueError('resume mismatch')
        first, best, history = ck['step'], ck['best'], ck['history']
        with torch.no_grad():
            for a, b in zip(params, ck['params'], strict=True):
                a.copy_(b)
        opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['rng'])
    elif path.exists():
        raise FileExistsError('choose resume or a fresh job')
    start = time.monotonic()
    for step in range(first + 1, stop + 1):
        opt.param_groups[0]['lr'] = .006 if step <= 1400 else (.002 if step <= 2300 else .0006)
        # Same sample, same initialization for the four variants of a given seed.
        sample = torch.randint(len(x), (N, BATCH), device='cuda', generator=rng).repeat(len(ARMS), 1)
        p = [a * m for a, m in zip(params, masks)]
        loss = losses(predict_torch(p, x[sample]), y[sample])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step % 200 == 0 or step == stop:
            if not torch.isfinite(loss).all() or any(not torch.isfinite(a).all() for a in params):
                raise ValueError('nonfinite step')
            # Recompute after the optimizer step. Never pair a score with stale weights.
            p = [(a * m).detach().cpu() for a, m in zip(params, masks)]
            keys = select(p, data['valid'], best, step)
            history.append(dict(step=step, validation=keys, loss=loss.detach().cpu().tolist()))
            tmp = path.with_suffix('.tmp')
            torch.save(dict(id=ident, step=step, best=best, params=[a.detach().cpu() for a in params],
                            optimizer=opt.state_dict(), rng=rng.get_state(), history=history), tmp)
            tmp.replace(path)
            print('step', step, 'best validation', min(e['key'] for e in best),
                  'elapsed', round(time.monotonic() - start, 2), flush=True)
    return torch.load(path, map_location='cpu', weights_only=True)


def smoke(data, root, job):
    import tempfile
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        path = Path(scratch)
        fit(data, path / 'split', job, 20)
        a = fit(data, path / 'split', job, 40, resume=True)
        b = fit(data, path / 'full', job, 40)
        if (not torch.equal(a['rng'], b['rng'])
                or not all(torch.equal(u, v) for u, v in zip(a['params'], b['params'], strict=True))
                or a['history'][-1] != b['history'][-1]):
            raise ValueError('resumed run differs from uninterrupted run')
        print('exact resume, 12 models, 20 + 20 vs 40', flush=True)


def finish(ck, data, root, job, env):
    if (ck['id'] != ('net-choice-v1', job, digest(data), TRIALS, BATCH, STEPS)
            or ck['step'] != STEPS):
        raise ValueError('incomplete or wrong job')
    entries = []
    for (arm, seed), e in zip(TRIALS, ck['best'], strict=True):
        w, b, v, c = [p.numpy().astype(np.float64) for p in e['state']]
        model = quantize((w, b, v, c))
        val = data['valid']
        key = validation_key(model, val)
        if key != e['key'] or not math.isfinite(key[0]):
            raise ValueError('invalid validation score')
        scores = np.maximum(0, val['x'].astype(np.float64) / 8 @ w.T + b) @ v.T + c
        fp = val['gate'] & (scores[:, 3] > scores[:, 2])
        flips = int(np.sum(fp != decisions(model, val)))
        entries.append(dict(arm=arm, seed=seed, step=e['step'], key=key, flips=flips))
    j = min(range(len(entries)), key=lambda i: entries[i]['key'])
    model = quantize([p.numpy() for p in ck['best'][j]['state']])
    report = dict(id=ck['id'], step=ck['step'], env=env, selected=entries[j],
                  candidates=entries, history=ck['history'])
    for name, obj in [('summary', report), ('model', model)]:
        (Path(root) / (name + '.json')).write_text(
            json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n',
            encoding='utf8')
    print('frozen', report['selected'], flush=True)
    return report
