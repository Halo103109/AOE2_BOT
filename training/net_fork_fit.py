"""Vectorized Colab training on paired returns. Never loads the holdout split."""
import tempfile
import time

import numpy as np
import torch

if __name__ != '__main__' or 'selection' not in globals():
    import json
    from pathlib import Path
    from training.net_fork_panel import orders, checksum, selection
    from training.net_choice_fit import environment, quantize, predict_torch


METHODS = ('mse', 'huber', 'weighted-sign', 'expected-return')
SEEDS = (17, 41, 73)
TRIALS = [(arm, seed) for arm in METHODS for seed in SEEDS]
WIDTH, BATCH, STEPS = 16, 128, 800
SCALE = 200.0


def init_trials():
    states = []
    for _, seed in TRIALS:
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(12, WIDTH), torch.nn.ReLU(),
                                    torch.nn.Linear(WIDTH, 4))
        states.append([p.detach() for p in model.parameters()])
    params = [torch.nn.Parameter(torch.stack(z).cuda()) for z in zip(*states)]
    with torch.no_grad():
        # Output slots 0/1 are reserved. The decision uses only 3 versus 2.
        params[2][:, :2].zero_()
        params[3][:, :2].zero_()
    return params


def objective(scores, gain, weight):
    gap = scores[:, :, 3] - scores[:, :, 2]
    n = len(SEEDS)
    robust = torch.nn.functional.smooth_l1_loss(gap, gain, reduction='none', beta=1.)
    sign = gain.abs() * torch.nn.functional.softplus(-torch.sign(gain)*gap)
    # Full feedback: both actions are simulated. No return or importance estimator.
    direct = -gain * torch.sigmoid(gap)
    loss = torch.cat(((gap-gain).square()[:n], robust[n:2*n], sign[2*n:3*n], direct[3*n:]))
    return (loss*weight).mean(dim=1)


def identity(job, data):
    return ('ab.fork.fit.v1', job, checksum(data), TRIALS, WIDTH, BATCH, STEPS, SCALE)


def fit(data, folder, job, *, stop=STEPS, resume=False, period=100):
    if type(stop) is not int or not 0 < stop <= STEPS or stop % period:
        raise ValueError('stop must end on an evaluation step')
    panel = data['train']
    x = torch.as_tensor(panel['x'], dtype=torch.float32, device='cuda') / 8.
    gain = torch.as_tensor(panel['gain2'], dtype=torch.float32, device='cuda') / (2*SCALE)
    weight = torch.as_tensor(panel['weight'], dtype=torch.float32, device='cuda')
    weight = weight / weight.mean()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'checkpoint.pt'
    params = init_trials()
    # A never-active feature gets no gradient. Keep it neutral at deployment too.
    zero = torch.all(x == 0, dim=0)
    with torch.no_grad():
        params[0][:, :, zero] = 0
    opt = torch.optim.AdamW(params, lr=.003, weight_decay=.01, foreach=False)
    rng = torch.Generator(device='cuda').manual_seed(750075)
    first, best, history = 0, [None]*len(TRIALS), []
    ident = identity(job, data)
    if resume:
        state = torch.load(target, map_location='cpu', weights_only=True)
        if (state['id'] != ident or state['step'] > stop or state['period'] != period):
            raise ValueError('wrong resume identity or step')
        first, best, history = state['step'], state['best'], state['history']
        with torch.no_grad():
            for p, old in zip(params, state['params'], strict=True):
                p.copy_(old)
        opt.load_state_dict(state['optimizer'])
        rng.set_state(state['rng'])
    elif target.exists():
        raise FileExistsError('explicit resume required')
    start = time.monotonic()
    for step in range(first+1, stop+1):
        opt.param_groups[0]['lr'] = .003 if step <= 500 else .001
        idx = torch.randint(len(x), (len(SEEDS), BATCH), device='cuda',
                            generator=rng).repeat(len(METHODS), 1)
        loss = objective(predict_torch(params, x[idx]), gain[idx], weight[idx])
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step % period:
            continue
        weights = [p.detach().cpu() for p in params]
        if not torch.isfinite(loss).all() or any(not torch.isfinite(p).all() for p in weights):
            raise ValueError('nonfinite candidate')
        keys = []
        for j in range(len(TRIALS)):
            trial = [p[j].clone() for p in weights]
            key = selection(quantize([v.numpy() for v in trial]), data['valid'])
            if best[j] is None or key < best[j]['key']:
                best[j] = dict(step=step, key=key, state=trial)
            keys.append(key)
        history.append(dict(step=step, validation=keys, loss=loss.detach().cpu().tolist()))
        scratch = target.with_suffix('.tmp')
        torch.save(dict(id=ident, period=period, step=step, best=best, history=history,
                        params=weights, optimizer=opt.state_dict(), rng=rng.get_state()), scratch)
        scratch.replace(target)
        best_delta = -min(x['key'][0] for x in best)/(24*data['valid']['groups'])
        print('step', step, 'best vs rule', round(best_delta, 3),
              'seconds', round(time.monotonic()-start, 2), flush=True)
    return torch.load(target, map_location='cpu', weights_only=True)


def trial_smoke(data, folder, job):
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        p = Path(temp)
        fit(data, p/'a', job, stop=20, period=20)
        a = fit(data, p/'a', job, stop=40, period=20, resume=True)
        b = fit(data, p/'b', job, stop=40, period=20)
        if (not all(torch.equal(x, y) for x, y in zip(a['params'], b['params'], strict=True))
                or not torch.equal(a['rng'], b['rng']) or a['history'] != b['history']
                or any(u['key'] != v['key'] or u['step'] != v['step'] or
                       not all(torch.equal(x, y) for x, y in zip(u['state'], v['state'], strict=True))
                       for u, v in zip(a['best'], b['best'], strict=True))):
            raise ValueError('resume diverged')
    receipt = dict(job=job, resume_exact=True, trials=len(TRIALS), compared_steps=40,
                   seconds=time.monotonic()-t, peak_bytes=torch.cuda.max_memory_allocated())
    (folder/'smoke.json').write_text(json.dumps(receipt, allow_nan=False)+'\n', encoding='utf8')
    print(receipt, flush=True)
    return receipt


def finish(ck, data, folder, job, env):
    if ck['id'] != identity(job, data) or ck['step'] != STEPS or ck['period'] != 100:
        raise ValueError('incomplete study')
    candidates, models = [], []
    valid = data['valid']
    for (method, seed), result in zip(TRIALS, ck['best'], strict=True):
        w, b, v, c = [p.numpy().astype(np.float64) for p in result['state']]
        model = quantize((w, b, v, c))
        key = selection(model, valid)
        if key != result['key']:
            raise ValueError('checkpoint score changed')
        pred = np.maximum(0., valid['x']/8. @ w.T + b) @ v.T + c
        flips = int(np.count_nonzero((pred[:, 3] > pred[:, 2]) != orders(model, valid)))
        models.append(model)
        candidates.append(dict(method=method, seed=seed, step=result['step'], key=key,
                               gain_vs_rule=-key[0]/(24*valid['groups']), flips=flips))
    i = min(range(len(candidates)), key=lambda j: candidates[j]['key'])
    report = dict(job=job, id=ck['id'], step=ck['step'], environment=env,
                  selected=candidates[i], candidates=candidates, history=ck['history'])
    for name, obj in [('summary', report), ('model', models[i]), ('candidates', models)]:
        (folder/(name+'.json')).write_text(json.dumps(
            obj, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf8')
    print('frozen', candidates[i], flush=True)
    return report
