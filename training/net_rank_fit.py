"""Nine warm starts for the second static production model on one CUDA device."""
from hashlib import sha256
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

if __name__ != '__main__' or 'quality' not in globals():
    from training.net_fit import SEEDS, WIDTH, integer, unquantized, predict, calc
    from training.net_rank import fingerprint, sets, quality, promote

PARENT_SHA = 'b00aff60aa63a0060de6c85cf1a5c575daede1c79db5d2ec31e54a98d75c41dc'
RANK_DATA = '23c27ce6f7c89d8ca3316e1d6765b1501e12e1c2a0449183a4707f2bc22a0f2f'
ARMS = ('resume', 'mixed', 'ranking')
TRIALS = [(a, s) for a in ARMS for s in SEEDS]
TOTAL, PERIOD, BATCH_R = 1600, 200, 2048


def prepare_rank(raw, parent):
    if sha256(parent).hexdigest() != PARENT_SHA:
        raise ValueError('not the archived AB-Net v1 checkpoint')
    if not torch.cuda.is_available():
        raise RuntimeError('select a GPU')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    sets_r = sets(raw)
    if fingerprint(sets_r) != RANK_DATA:
        raise ValueError('new input drift')
    checkpoint = torch.load(io.BytesIO(parent), map_location='cpu', weights_only=True)
    old = checkpoint['best']
    if checkpoint['step'] != 2400 or [r['seed'] for r in old] != list(SEEDS):
        raise ValueError('unexpected parent')
    if any(integer([p.numpy() for p in row['state']]) != row['model'] for row in old):
        raise ValueError('parent integer weights differ')
    hw = torch.cuda.get_device_properties(0)
    env = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda), numpy=np.__version__,
               gpu=hw.name, memory_mib=hw.total_memory // 2**20)
    print(json.dumps(dict(env=env, data=RANK_DATA, trials=TRIALS)), flush=True)
    return sets_r, old, env


def _ste(p):
    """Straight-through rounding with the actual exporter scale bounds."""
    def rounded(u, s):
        return u + ((u * s).round() / s - u).detach()
    w, b, v, c = p
    with torch.no_grad():
        def peak(u):
            return u.flatten(1).abs().amax(1).clamp_min(1e-7)
        s = torch.minimum(126.5 / peak(w), 32766.0 / peak(8 * b))
        t = torch.minimum(126.5 / peak(v), 32766.0 / peak(8 * c * s[:, None]))
    return (rounded(w, s[:, None, None]), rounded(b, s[:, None] * 8),
            rounded(v, t[:, None, None]), rounded(c, (8 * t * s)[:, None]))


def _objectives(params, features, target, left, right):
    # Same batches for the two mixed arms, and identical seed pairings.
    m = len(SEEDS) * 2
    score = calc([q[:m] for q in params], features[:m])
    mse = (score - target[:m]).square().mean(dim=(1, 2))
    final = calc(_ste([q[m:] for q in params]), features[m:])
    errors = final - target[m:]
    valid = (features[m:, :, -1:] > 0) | (left > 0)
    gap = target[m:, :, left] - target[m:, :, right]
    pred = final[:, :, left] - final[:, :, right]
    # Preserve scale as well as relative rank. The archery range is one
    # shared production site, including when no stable has been built.
    cost = torch.nn.functional.softplus(-gap.sign() * pred / .16)
    cost = cost * gap.abs().clamp(max=1.) * (1. + 2. * (left == 2))
    rank = (cost * valid).sum(dim=2) / valid.sum(dim=2)
    return torch.cat((mse, errors.square().mean(dim=(1, 2)) + .35 * rank.mean(dim=1)))


def fit_rank(datasets, old, output, job, stop=TOTAL, *, resume=False):
    if not 0 < stop <= TOTAL or fingerprint(datasets) != RANK_DATA or len(job) != 64:
        raise ValueError('job, data or training length')
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / 'checkpoint.pt'
    identity = ('net-rank-v1', job, RANK_DATA, PARENT_SHA, TRIALS, BATCH_R, TOTAL)
    tx, ty = datasets['train']
    vx, vy = datasets['valid']
    x = torch.tensor(tx, dtype=torch.float32, device='cuda') / 8
    y = torch.tensor(ty, dtype=torch.float32, device='cuda')
    y = (y - y.mean(dim=1, keepdim=True)) / 2000.
    pairs = torch.triu_indices(4, 4, 1, device='cuda')
    init = [entry['state'] for entry in old] * len(ARMS)
    p = [torch.nn.Parameter(torch.stack(a).cuda()) for a in zip(*init)]
    rng = torch.Generator(device='cuda').manual_seed(650217)
    opt = torch.optim.Adam(p, lr=.002)
    first, picks, logs = 0, [None] * len(TRIALS), []
    if resume:
        ck = torch.load(dest, map_location='cpu', weights_only=True)
        if ck['id'] != identity or not 0 <= ck['step'] <= stop:
            raise ValueError('incompatible resume')
        first, picks, logs = ck['step'], ck['best'], ck['history']
        with torch.no_grad():
            for a, b in zip(p, ck['params'], strict=True):
                a.copy_(b)
        opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['rng'])
    elif dest.exists():
        raise FileExistsError('resume or use a new output folder')
    started = time.monotonic()
    for step in range(first + 1, stop + 1):
        opt.param_groups[0]['lr'] = .002 if step <= 900 else (.0008 if step <= 1300 else .00025)
        base = torch.randint(65536, (len(SEEDS), BATCH_R), generator=rng, device='cuda')
        extra = torch.randint(65536, len(x), (len(SEEDS), BATCH_R // 4), generator=rng, device='cuda')
        mixed = torch.cat((base[:, BATCH_R // 4:], extra), dim=1)
        idx = torch.cat((base, mixed, mixed), dim=0)
        loss = _objectives(p, x[idx], y[idx], *pairs)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step % PERIOD and step != stop:
            continue
        train_loss = loss.detach().cpu().tolist()
        if not np.isfinite(train_loss).all():
            raise ArithmeticError('nonfinite training')
        cpu = [a.detach().cpu() for a in p]
        rows = []
        for j, (arm, seed) in enumerate(TRIALS):
            state = [a[j].clone() for a in cpu]
            model = integer([a.numpy() for a in state])
            val = quality(predict(model, vx), vx, vy)
            key = (val['objective'], val['full'], -val['exact'], step, j)
            row = dict(arm=arm, seed=seed, step=step, valid=val, loss=round(train_loss[j], 9))
            if picks[j] is None or key < picks[j]['key']:
                picks[j] = dict(row, key=key, state=state, model=model)
            rows.append(row)
        logs.append(dict(step=step, rows=rows))
        print(step, [round(v['valid']['objective'], 3) for v in rows],
              's', round(time.monotonic() - started, 2), flush=True)
        tmp = dest.with_suffix('.tmp')
        torch.save(dict(id=identity, step=step, best=picks, history=logs, params=cpu,
                        optimizer=opt.state_dict(), rng=rng.get_state()), tmp)
        tmp.replace(dest)
    return torch.load(dest, map_location='cpu', weights_only=True)


def check_rank(datasets, old, root, job):
    straight = fit_rank(datasets, old, root / 'once', job, 48)
    fit_rank(datasets, old, root / 'twice', job, 24)
    resumed = fit_rank(datasets, old, root / 'twice', job, 48, resume=True)
    if any(not torch.equal(a, b) for a, b in zip(straight['params'], resumed['params'], strict=True)):
        raise ArithmeticError('resume diverged')
    print('exact resume at 48, peak MiB', torch.cuda.max_memory_allocated() // 2**20)


def finish_rank(datasets, old, ckpt, env):
    if ckpt['step'] != TOTAL or fingerprint(datasets) != ckpt['id'][2]:
        raise ValueError('incomplete run')
    chosen = min(ckpt['best'], key=lambda v: v['key'])
    orig = min(old, key=lambda v: v['key'])
    weights = [v.numpy() for v in chosen['state']]
    model = integer(weights)
    if model != chosen['model'] or orig['seed'] != 73:
        raise ValueError('model selection changed')
    def score_all(f):
        return {k: quality(f(x), x, y) for k, (x, y) in datasets.items() if k not in ('train', 'valid')}
    before = score_all(lambda x: predict(orig['model'], x))
    after = score_all(lambda x: predict(model, x))
    floating = score_all(lambda x: unquantized(weights, x))
    return model, dict(id=ckpt['id'], step=ckpt['step'], env=env, history=ckpt['history'],
                       best=[{k: e[k] for k in ('arm', 'seed', 'step', 'valid')} for e in ckpt['best']],
                       selected={k: chosen[k] for k in ('arm', 'seed', 'step', 'valid')},
                       before=before, after=after, floating=floating, promote=promote(before, after))
