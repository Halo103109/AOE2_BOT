"""Run four matched three-seed arms as a single batch on one CUDA device."""
import io
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'allow_wide' not in globals():
    from training.net_data import SIZES
    from training.net_fit import SEEDS, integer, unquantized, predict, calc
    from training.net_rank import quality, fingerprint, EXTRA
    from training.net_wide import study, allow_wide, select_wide, SEED_W, BOUNDARY

W_PARENT = 'b00aff60aa63a0060de6c85cf1a5c575daede1c79db5d2ec31e54a98d75c41dc'
W_DATA = '8e14be248f347fd11696d9e0139204e349268591822645b495b483263f75e412'
W_ARMS = ('control24', 'wide32', 'edge32', 'gap32')
W_TRIALS = [(a, s) for a in W_ARMS for s in SEEDS]
W_TOTAL, W_PERIOD, W_BATCH = 3200, 200, 2048


def prepare_wide(raw, parent):
    if sha256(parent).hexdigest() != W_PARENT:
        raise ValueError('expected first-round checkpoint')
    if not torch.cuda.is_available():
        raise RuntimeError('select one GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    data = study(raw)
    if fingerprint(data) != W_DATA:
        raise ValueError('input drift')
    source = torch.load(io.BytesIO(parent), map_location='cpu', weights_only=True)
    old = source['best']
    if source['step'] != 2400 or [v['seed'] for v in old] != list(SEEDS):
        raise ValueError('parent is incomplete')
    if any(integer([e.numpy() for e in v['state']]) != v['model'] for v in old):
        raise ValueError('parent weights')
    hw = torch.cuda.get_device_properties(0)
    env = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda), numpy=np.__version__,
               gpu=hw.name, memory_mib=hw.total_memory // 2**20)
    print(json.dumps(dict(env=env, data=W_DATA, trials=W_TRIALS)), flush=True)
    return data, old, env


def expand_wide(entry, arm):
    """Zero outgoing weights preserve all four scores at initialization."""
    w, b, v, c = entry['state']
    if w.shape != (24, 12) or v.shape != (4, 24):
        raise ValueError('bad hidden size')
    rand = torch.Generator().manual_seed(SEED_W + entry['seed'])
    extra = torch.zeros(8, 12)
    if arm != 'control24':
        extra.uniform_(-.2, .2, generator=rand)
        extra.clamp_(-w.abs().max(), w.abs().max())
    # In the control, ReLU'(0) = 0 and v_extra = 0 keep all eight heads dead.
    return (torch.cat((w, extra)), torch.cat((b, torch.zeros(8))),
            torch.cat((v, torch.zeros(4, 8)), dim=1), c.clone())


def export_wide(p, j):
    state = [w[j].clone() for w in p]
    if W_TRIALS[j][0] == 'control24':
        w, b, v, c = state
        if any(q.count_nonzero() for q in (w[24:], b[24:], v[:, 24:])):
            raise ArithmeticError('control became active')
        state = [w[:24].clone(), b[:24].clone(), v[:, :24].clone(), c]
    return state, integer([w.numpy() for w in state])


def _draw_wide(rng):
    n, m = SIZES[0], SIZES[0] + EXTRA
    def sample(lo, hi, size):
        return torch.randint(lo, hi, (len(SEEDS), size), generator=rng, device='cuda')
    base = sample(0, n, W_BATCH * 3 // 4)
    old = sample(n, m, W_BATCH // 4)
    hard = sample(m, m + BOUNDARY, W_BATCH // 4)
    shared = torch.cat((base, old), dim=1)
    edge = torch.cat((base[:, W_BATCH // 4:], old, hard), dim=1)
    return torch.cat((shared, shared, edge, edge))


def _loss_wide(output, target):
    error = output - target
    mse = error.square().mean(dim=(1, 2))
    # Only the last arm sees the extra regression loss on the range margin.
    e = error[-len(SEEDS):]
    gap = (e[:, :, 2] - e[:, :, 3]).square().mean(dim=1)
    return torch.cat((mse[:-len(SEEDS)], mse[-len(SEEDS):] + .35 * gap))


def fit_wide(data, old, root, job, stop=W_TOTAL, *, resume=False):
    if not 0 < stop <= W_TOTAL or fingerprint(data) != W_DATA or len(job) != 64:
        raise ValueError('invalid run')
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    dest = root / 'checkpoint.pt'
    ident = ('net-wide-v1', job, W_DATA, W_PARENT, W_TRIALS, W_BATCH, W_TOTAL)
    tx, ty = data['train']
    vx, vy = data['valid']
    reference = min(old, key=lambda e: e['key'])
    valid0 = quality(predict(reference['model'], vx), vx, vy)
    x = torch.tensor(tx, dtype=torch.float32, device='cuda') / 8
    y = torch.tensor(ty, dtype=torch.float32, device='cuda')
    y = (y - y.mean(dim=1, keepdim=True)) / 2000.
    init = [expand_wide(e, arm) for arm in W_ARMS for e in old]
    p = [torch.nn.Parameter(torch.stack(a).cuda()) for a in zip(*init)]
    rng = torch.Generator(device='cuda').manual_seed(SEED_W)
    opt = torch.optim.Adam(p, lr=.003)
    first, best, history = 0, [None] * len(W_TRIALS), []
    if resume:
        ck = torch.load(dest, map_location='cpu', weights_only=True)
        if ck['id'] != ident or not 0 <= ck['step'] <= stop:
            raise ValueError('resume mismatch')
        first, best, history = ck['step'], ck['best'], ck['history']
        with torch.no_grad():
            for a, b in zip(p, ck['params'], strict=True):
                a.copy_(b)
        opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['rng'])
    elif dest.exists():
        raise FileExistsError('choose resume or a fresh folder')
    start = time.monotonic()
    for step in range(first + 1, stop + 1):
        opt.param_groups[0]['lr'] = .003 if step <= 1600 else (.001 if step <= 2600 else .0003)
        indices = _draw_wide(rng)
        loss = _loss_wide(calc(p, x[indices]), y[indices])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step % W_PERIOD and step != stop:
            continue
        values = loss.detach().cpu().tolist()
        if not np.isfinite(values).all():
            raise ArithmeticError('nonfinite training')
        cpu = [a.detach().cpu() for a in p]
        if step % W_PERIOD == 0:
            rows = []
            for j, (arm, seed) in enumerate(W_TRIALS):
                state, model = export_wide(cpu, j)
                val = quality(predict(model, vx), vx, vy)
                key = select_wide(val, valid0, step, j)
                row = dict(arm=arm, seed=seed, step=step, valid=val, loss=round(values[j], 9))
                if best[j] is None or key < best[j]['key']:
                    best[j] = dict(row, key=key, state=state, model=model)
                rows.append(row)
            history.append(dict(step=step, rows=rows))
            print(step, [round(v['valid']['objective'], 3) for v in rows],
                  's', round(time.monotonic() - start, 2), flush=True)
        tmp = dest.with_suffix('.tmp')
        torch.save(dict(id=ident, step=step, best=best, history=history, params=cpu,
                        optimizer=opt.state_dict(), rng=rng.get_state()), tmp)
        tmp.replace(dest)
    return torch.load(dest, map_location='cpu', weights_only=True)


def check_wide(data, old, root, job):
    for e in old:
        for arm in W_ARMS[1:]:
            model = integer([a.numpy() for a in expand_wide(e, arm)])
            x = data['valid'][0]
            if not np.array_equal(predict(model, x), predict(e['model'], x)):
                raise ArithmeticError('initial integer predictions changed')
    straight = fit_wide(data, old, root / 'once', job, 48)
    fit_wide(data, old, root / 'twice', job, 24)
    resumed = fit_wide(data, old, root / 'twice', job, 48, resume=True)
    if any(not torch.equal(a, b) for a, b in zip(straight['params'], resumed['params'], strict=True)):
        raise ArithmeticError('resume drift')
    if not torch.equal(straight['rng'], resumed['rng']):
        raise ArithmeticError('random state drift')
    print('exact initial scores and resume at 48, peak MiB', torch.cuda.max_memory_allocated() // 2**20)


def finish_wide(data, old, ckpt, env):
    if ckpt['step'] != W_TOTAL or fingerprint(data) != ckpt['id'][2]:
        raise ValueError('incomplete run')
    chosen = min(ckpt['best'], key=lambda e: e['key'])
    parent = min(old, key=lambda e: e['key'])
    state = [p.numpy() for p in chosen['state']]
    model = integer(state)
    if model != chosen['model'] or parent['seed'] != 73:
        raise ValueError('model mismatch')
    def score_all(f):
        return {k: quality(f(x), x, y) for k, (x, y) in data.items() if k != 'train'}
    before = score_all(lambda x: predict(parent['model'], x))
    after = score_all(lambda x: predict(model, x))
    floating = score_all(lambda x: unquantized(state, x))
    if after['valid'] != chosen['valid']:
        raise ValueError('validation drift')
    fields = ('arm', 'seed', 'step', 'valid')
    return model, dict(id=ckpt['id'], step=ckpt['step'], env=env, history=ckpt['history'],
                       best=[{k: e[k] for k in fields} for e in ckpt['best']],
                       selected={k: chosen[k] for k in fields},
                       before=before, after=after, floating=floating,
                       promote=not chosen['key'][0] and allow_wide(before, after))
