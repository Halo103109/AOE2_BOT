"""Fitted Q iteration in reverse order. One GPU for three rewards and three seeds."""
import tempfile
import time
import torch

if __name__ != '__main__' or 'assess_valid' not in globals():
    import json
    import numpy as np
    from pathlib import Path
    from training.net_reward_panel import (SEEDS, METHODS, TRIALS, N_INPUT, BATCH, STEPS,
                                          WIDTH, INPUT_SCALE, assess_valid, backup, winners)


def start_parameters(outputs, stage):
    all_params = []
    for _, seed in TRIALS:
        torch.manual_seed(1000*stage+seed)
        m = torch.nn.Sequential(torch.nn.Linear(N_INPUT, WIDTH), torch.nn.ReLU(),
                                torch.nn.Linear(WIDTH, outputs))
        all_params.append([v.detach() for v in m.parameters()])
    return [torch.nn.Parameter(torch.stack(part).cuda()) for part in zip(*all_params)]


def forward(params, x):
    w, b, v, c = params
    h = torch.relu(torch.bmm(x, w.transpose(1,2))+b[:, None, :])
    return torch.bmm(h, v.transpose(1,2))+c[:, None, :]


def cpu_state(params):
    return [p.detach().cpu() for p in params]


def tasks(data, next_stage=None):
    """Every state gets only its own legal decisions. Unsupported inputs get neutral weights."""
    def as_cuda(name):
        return torch.as_tensor(data[name], device='cuda',
                               dtype=torch.bool if name.endswith('_mask') else torch.float32)
    def by_reward(returns):
        return returns.permute(2,0,1).repeat_interleave(len(SEEDS), dim=0).contiguous()
    mask0, mask1 = as_cuda('first_mask'), as_cuda('second_mask')
    next_x = as_cuda('next_x') / INPUT_SCALE
    if next_stage is None:
        x = next_x[mask0]
        y = by_reward(as_cuda('r1')[mask0])
        return x, y, mask1[mask0]
    # With complete simulated transitions this is a finite-horizon Bellman backup.
    # The second network is frozen before computing any first-stage targets.
    x = as_cuda('x')/INPUT_SCALE
    with torch.no_grad():
        params = [p.cuda() for p in next_stage]
        states = next_x.flatten(0,1).expand(len(TRIALS), -1, -1).contiguous()
        predicted = forward(params, states).view(len(TRIALS), len(x), 12, 4)
        best = predicted.masked_fill(~mask1[None], -torch.inf).amax(-1)
        y = by_reward(as_cuda('r0')) + best
    return x, y, mask0


def fit(data, folder, job, *, stage_steps=STEPS, stop=2*STEPS, period=100, resume=False):
    """Checkpoint includes phase, optimizer state, current and completed parameters and RNG."""
    if period < 1 or not 0 < stop <= 2*stage_steps or stop%period or stage_steps%period:
        raise ValueError('checkpoint cadence')
    start = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'checkpoint.pt'
    identity = ['ab.reward.q.v1', job, [list(v) for v in TRIALS], WIDTH, BATCH, stage_steps, period]
    ck = None
    if resume:
        ck = torch.load(path, weights_only=True, map_location='cpu')
        if ck['id'] != identity or ck['step'] > stop:
            raise ValueError('unrelated or stale checkpoint')
    elif path.exists():
        raise FileExistsError('explicit resume required')
    done = ck['step'] if ck else 0
    history = ck['history'] if ck else []
    previous = ck['second'] if ck else None
    for phase, output in enumerate((4,12)):
        offset = phase*stage_steps
        end = min(offset+stage_steps, stop)
        if done >= end:
            continue
        x, target, legal = tasks(data['train'], previous)
        params = start_parameters(output, phase)
        with torch.no_grad():
            params[0][:, :, (x==0).all(dim=0)] = 0
        opt = torch.optim.AdamW(params, lr=.003, foreach=False, weight_decay=.01)
        gen = torch.Generator(device='cuda').manual_seed(760076+phase)
        if done > offset:
            if ck['phase'] != phase:
                raise ValueError('wrong phase')
            with torch.no_grad():
                for p, old in zip(params, ck['params'], strict=True):
                    p.copy_(old)
            opt.load_state_dict(ck['optimizer'])
            gen.set_state(ck['rng'])
        lanes = torch.arange(len(TRIALS), device='cuda')[:, None]
        for step in range(done+1, end+1):
            ids = torch.randint(len(x), (len(SEEDS), BATCH), generator=gen,
                                device='cuda').repeat(len(METHODS), 1)
            err = (forward(params, x[ids])-target[lanes, ids]).square()
            loss = ((err*legal[ids]).sum(2)/legal[ids].sum(2)).mean(1)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            opt.step()
            if step % period:
                continue
            weights = cpu_state(params)
            if not torch.isfinite(loss).all() or any(not torch.isfinite(p).all() for p in weights):
                raise ValueError('nonfinite Q fit')
            history.append(dict(step=step, loss=loss.detach().cpu().tolist()))
            if step == stage_steps:
                previous = weights
            ck = dict(id=identity, phase=phase, step=step, history=history, params=weights,
                      optimizer=opt.state_dict(), rng=gen.get_state(), second=previous)
            temp = path.with_suffix('.tmp')
            torch.save(ck, temp)
            temp.replace(path)
            print('step', step, 'max loss', round(max(history[-1]['loss']), 6),
                  'seconds', round(time.monotonic()-start,2), flush=True)
        done = end
    return torch.load(path, weights_only=True, map_location='cpu')


def check_targets(train, previous):
    """Catch a shifted reward column, an illegal maximum, or swapping decision times."""
    _, targets, legal = tasks(train, previous)
    if not np.array_equal(legal.cpu().numpy(), train['first_mask']):
        raise ValueError('first action masks changed')
    errors = []
    for i, (name, _) in enumerate(TRIALS):
        expected = backup(train, [w[i].numpy() for w in previous], name)
        errors.append(float(np.abs(expected-targets[i].cpu().numpy()).max()))
    if not np.isfinite(errors).all() or max(errors) > 1e-5:
        raise ValueError('GPU backup disagrees with NumPy')
    return max(errors)


def check_resume(data, folder, job):
    """Prove equality both within stage two and across the Bellman backup."""
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    with tempfile.TemporaryDirectory(dir=folder) as d:
        root = Path(d)
        # Check the RNG, both sets of weights, losses and optimizer, including a
        # restart inside each stage and one exactly at the stage boundary.
        def exact(a, b):
            if isinstance(a, torch.Tensor):
                return torch.equal(a, b)
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(exact(v, b[k]) for k, v in a.items())
            if isinstance(a, (tuple, list)):
                return len(a) == len(b) and all(exact(p, q) for p, q in zip(a, b))
            return a == b
        for stop in (10, 20, 30, 40):
            left = fit(data, root/'a', job, stage_steps=20, stop=stop, period=10, resume=stop>10)
        right = fit(data, root/'b', job, stage_steps=20, stop=40, period=10)
        if not exact(left, right):
            raise ValueError('resume differs')
        if not exact(tasks(data['train'], left['second']), tasks(data['train'], right['second'])):
            raise ValueError('backup divergence')
        error = check_targets(data['train'], left['second'])
    status = dict(job=job, trials=len(TRIALS), resume_exact=True, backup_exact=True,
                  backup_max_error=error,
                  seconds=time.monotonic()-t, peak_bytes=torch.cuda.max_memory_allocated())
    (folder/'smoke.json').write_text(json.dumps(status, allow_nan=False)+'\n')
    print(status, flush=True)
    return status


def finish(ck, data, folder, job, env):
    if (ck['step'] != 2*STEPS or ck['id'][1] != job or ck['phase'] != 1
            or ck['id'][-2:] != [STEPS, 100]):
        raise ValueError('wrong study')
    models = []
    for i in range(len(TRIALS)):
        models.append(dict(first=[w[i].tolist() for w in ck['params']],
                           second=[w[i].tolist() for w in ck['second']]))
    metrics = [assess_valid(m, data['valid']) for m in models]
    result = dict(id=ck['id'], job=job, environment=env, metrics=metrics,
                  history=ck['history'], selected=winners(metrics), step=ck['step'])
    for name, obj in (('candidates', models), ('summary',result)):
        (folder/(name+'.json')).write_text(json.dumps(
            obj, allow_nan=False, sort_keys=True, separators=(',', ':'))+'\n')
    print('frozen', {n:(j,metrics[j]) for n,j in result['selected'].items()}, flush=True)
    return result
