"""Small batched MLPs for static XS. Run after training.net_data in Colab."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'generate' not in globals():
    from training.net_data import SIZES, digest, generate, report, baseline

DATA_ID = '9b52e17afbfeb70530ec9c954aeedfa4a449f176a0d4a34679eceb036a57db3f'
SEEDS = (17, 41, 73)
WIDTH, BATCH, STEPS = 24, 2048, 2400
VERSION = 'net-contact-v1'
DEVICE = 'cuda'


def contract(raw):
    if not torch.cuda.is_available():
        raise RuntimeError('Select one GPU in Colab before starting')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    x, y = generate(raw)
    if digest(x, y) != DATA_ID:
        raise ValueError('synthetic split has changed')
    device = torch.cuda.get_device_properties(0)
    env = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda), numpy=np.__version__,
               gpu=device.name, memory_mib=device.total_memory // (1024 ** 2))
    print(json.dumps(dict(env=env, sizes=SIZES, data=DATA_ID)), flush=True)
    return x, y, env


def params():
    trials = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(12, WIDTH), torch.nn.ReLU(), torch.nn.Linear(WIDTH, 4))
        trials.append([p.detach() for p in net.parameters()])
    return [torch.nn.Parameter(torch.stack(group).to(DEVICE)) for group in zip(*trials)]


def calc(weights, x):
    w, b, v, c = weights
    h = torch.relu(x.bmm(w.transpose(1, 2)) + b[:, None, :])
    return h.bmm(v.transpose(1, 2)) + c[:, None, :]


def integer(state):
    """Absorb x/8 into layer one, use one common scale per layer."""
    w, b, v, c = [p.astype(np.float64) for p in state]
    s = min(126.5 / max(abs(w).max(), 1.e-7), 32766 / max(8 * abs(b).max(), 1.e-7))
    t = min(126.5 / max(abs(v).max(), 1.e-7), 32766 / max(8 * s * abs(c).max(), 1.e-7))
    vals = (s * w, s * b * 8, t * v, t * c * 8 * s)
    model = {key: np.rint(value).astype(int).tolist()
             for key, value in zip(('w1', 'b1', 'w2', 'b2'), vals)}
    return model


def predict(model, x):
    w, b, v, c = (np.array(model[k], dtype=np.int64) for k in ('w1', 'b1', 'w2', 'b2'))
    return np.maximum(0, x.astype(np.int64) @ w.T + b) @ v.T + c


def unquantized(state, x):
    w, b, v, c = [p.astype(np.float64) for p in state]
    return np.maximum(0, x.astype(np.float64) / 8 @ w.T + b) @ v.T + c


def train(x, y, folder, run_id, stop, *, resume=False):
    if not 1 <= stop <= STEPS or digest(x, y) != DATA_ID or len(run_id) != 64:
        raise ValueError('run identity, data or stop')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'checkpoint.pt'
    identity = (VERSION, run_id, DATA_ID, SEEDS, WIDTH, BATCH, STEPS)
    train_n, val_n, _ = SIZES
    bx, by = x[train_n:train_n + val_n], y[train_n:train_n + val_n]
    tx = torch.tensor(x[:train_n], dtype=torch.float32, device=DEVICE) / 8
    ty = torch.tensor(y[:train_n], dtype=torch.float32, device=DEVICE)
    ty = (ty - ty.mean(dim=1, keepdim=True)) / 2000
    p = params()
    rng = torch.Generator(device=DEVICE).manual_seed(600064)
    optim = torch.optim.Adam(p, lr=.008)
    start, best, history = 0, [None for _ in SEEDS], []
    if resume:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        if ckpt['id'] != identity or not 0 <= ckpt['step'] <= stop:
            raise ValueError('incompatible checkpoint')
        start, best, history = ckpt['step'], ckpt['best'], ckpt['history']
        with torch.no_grad():
            for dest, src in zip(p, ckpt['params']):
                dest.copy_(src)
        optim.load_state_dict(ckpt['optimizer'])
        rng.set_state(ckpt['rng'])
    elif path.exists():
        raise FileExistsError('existing run requires resume or a fresh folder')
    watch = time.monotonic()
    for step in range(start + 1, stop + 1):
        lr = .008 if step <= 1500 else (.003 if step <= 2100 else .0008)
        optim.param_groups[0]['lr'] = lr
        idx = torch.randint(train_n, (len(SEEDS), BATCH), generator=rng, device=DEVICE)
        err = calc(p, tx[idx]) - ty[idx]
        mse = err.square().mean(dim=(1, 2))
        optim.zero_grad(set_to_none=True)
        mse.sum().backward()
        optim.step()
        if step % 200 != 0 and step != stop:
            continue
        loss = mse.detach().cpu().tolist()
        if not np.isfinite(loss).all():
            raise ArithmeticError('non-finite training loss')
        cpu = [v.detach().cpu() for v in p]
        rows = []
        for i, seed in enumerate(SEEDS):
            state = [v[i].numpy() for v in cpu]
            model = integer(state)
            valid = report(predict(model, bx), bx, by)
            key = (valid['regret_bp'], -valid['exact'], step, seed)
            if best[i] is None or key < best[i]['key']:
                best[i] = dict(key=key, seed=seed, step=step, valid=valid, model=model,
                               state=[v[i].clone() for v in cpu])
            rows.append(dict(seed=seed, loss=round(loss[i], 8), valid=valid))
        history.append(dict(step=step, rows=rows))
        print(step, 'loss', [round(v, 5) for v in loss], 'valid regret (bp)',
              [r['valid']['regret_bp'] for r in rows], 's', round(time.monotonic() - watch, 2), flush=True)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(id=identity, step=step, best=best, history=history, params=cpu,
                        optimizer=optim.state_dict(), rng=rng.get_state()), tmp)
        tmp.replace(path)
    return torch.load(path, map_location='cpu', weights_only=True)


def smoke(x, y, folder, run_id):
    base = Path(folder)
    direct = train(x, y, base / 'direct', run_id, 48)
    train(x, y, base / 'resumed', run_id, 24)
    restored = train(x, y, base / 'resumed', run_id, 48, resume=True)
    if not all(torch.equal(a, b) for a, b in zip(direct['params'], restored['params'])):
        raise ValueError('checkpoint replay diverged')
    if not all(a['loss'] > b['loss'] for a, b in zip(*[row['rows'] for row in restored['history']])):
        raise ValueError('no loss improvement')
    print('resume exact at 48, peak MiB', torch.cuda.max_memory_allocated() // 2**20)


def evaluate(ckpt, x, y, env):
    if ckpt['step'] != STEPS or ckpt['id'][2] != digest(x, y):
        raise ValueError('incomplete run')
    win = min(ckpt['best'], key=lambda item: item['key'])
    model = win['model']
    state = [p.numpy() for p in win['state']]
    if integer(state) != model:
        raise ValueError('best snapshot drift')
    sl = slice(-SIZES[-1], None)
    test = x[sl]
    original = unquantized(state, test)
    int_score = predict(model, test)
    rank = lambda a: np.where((test[:, 11:] > 0) | (np.arange(4) != 0), a, -np.inf).argmax(axis=1)
    result = dict(id=ckpt['id'], env=env, selected=win['seed'], step=win['step'],
                  best=[{k: v for k, v in entry.items() if k in ('seed', 'step', 'valid')}
                        for entry in ckpt['best']], history=ckpt['history'],
                  changes=int((rank(int_score) != rank(original)).sum()),
                  test=report(int_score, test, y[sl]), float_test=report(original, test, y[sl]),
                  linear_test=report(baseline(x, y)[sl], test, y[sl]))
    return model, result
