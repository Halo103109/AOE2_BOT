"""Train only the first actor. Same initialization, optimizer and batches as 0.7.6."""
import json
from pathlib import Path
import tempfile
import time
import torch

if __name__ != '__main__' or 'validate_first' not in globals():
    from training.net_credit_panel import LANES, SEEDS, CREDIT, BATCH, STEPS, INPUT_SCALE, validate_first
    from training.net_reward_fit import cpu_state, forward, start_parameters, TRIALS


def fit(data, folder, job, *, stop=STEPS, period=100, resume=False):
    if ([s for _,s in TRIALS] != [s for _,s in LANES]
            or not 0 < stop <= STEPS or period <= 0 or stop%period):
        raise ValueError('unexpected labels, steps or checkpoint period')
    start = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    file = folder/'checkpoint.pt'
    ident = ['ab.credit.fit.v1',job,[list(q) for q in LANES],STEPS,BATCH,period]
    train = data['train']
    x = torch.as_tensor(train['x'],device='cuda',dtype=torch.float32)/INPUT_SCALE
    targets = torch.as_tensor(train['targets'],device='cuda',dtype=torch.float32)
    legal = torch.as_tensor(train['first_mask'],device='cuda',dtype=torch.bool)
    params = start_parameters(12,1)
    with torch.no_grad():
        params[0][:,:,(x==0).all(dim=0)] = 0
    opt = torch.optim.AdamW(params,lr=.003,weight_decay=.01,foreach=False)
    rng = torch.Generator(device='cuda').manual_seed(760077)
    done, history = 0, []
    if resume:
        ck = torch.load(file, weights_only=True, map_location='cpu')
        if ck['id'] != ident or ck['step'] > stop:
            raise ValueError('wrong study or checkpoint')
        done, history = ck['step'], ck['history']
        with torch.no_grad():
            for p, old in zip(params,ck['params'],strict=True):
                p.copy_(old)
        opt.load_state_dict(ck['optimizer'])
        rng.set_state(ck['rng'])
    elif file.exists():
        raise FileExistsError('explicit resume required')
    lanes = torch.arange(len(LANES), device='cuda')[:,None]
    for step in range(done+1,stop+1):
        ids = torch.randint(len(x), (len(SEEDS),BATCH), device='cuda',
                            generator=rng).repeat(len(CREDIT),1)
        err = (forward(params,x[ids])-targets[lanes,ids]).square()
        loss = ((err*legal[ids]).sum(2)/legal[ids].sum(2)).mean(1)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step%period:
            continue
        saved = cpu_state(params)
        if not torch.isfinite(loss).all() or not all(torch.isfinite(p).all() for p in saved):
            raise ValueError('training diverged')
        history.append(dict(step=step, loss=loss.detach().cpu().tolist()))
        temp = file.with_suffix('.tmp')
        torch.save(dict(id=ident,step=step,history=history,params=saved,
                        optimizer=opt.state_dict(),rng=rng.get_state()),temp)
        temp.replace(file)
        print('step',step,'max loss',round(max(history[-1]['loss']),7),
              'seconds',round(time.monotonic()-start,3),flush=True)
    return torch.load(file,weights_only=True,map_location='cpu')


def smoke_test(data, folder, job):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir=folder) as d:
        root = Path(d)
        fit(data, root/'a', job, stop=20, period=20)
        a = fit(data, root/'a', job, stop=40, period=20, resume=True)
        b = fit(data, root/'b', job, stop=40, period=20)
        if (a['history'] != b['history'] or not torch.equal(a['rng'],b['rng'])
                or any(not torch.equal(p,q) for p,q in zip(a['params'],b['params'],strict=True))):
            raise ValueError('resume differs')
    status = dict(job=job, trials=len(LANES), resume_exact=True, steps=40,
                  peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    (folder/'smoke.json').write_text(json.dumps(status,allow_nan=False)+'\n')
    print(status,flush=True)
    return status


def finish(ck, data, folder, job, env):
    if ck['step']!=STEPS or ck['id'][1]!=job or ck['id'][-1]!=100:
        raise ValueError('not final')
    models = [[a[i].tolist() for a in ck['params']] for i in range(len(LANES))]
    metrics = [validate_first(m,data['valid'],s) for m,(_,s) in zip(models,LANES,strict=True)]
    result = dict(id=ck['id'], job=job, environment=env, metrics=metrics,
                  history=ck['history'], primary=['relative',17], step=ck['step'])
    for name, obj in (('candidates',models), ('summary',result)):
        (folder/(name+'.json')).write_text(json.dumps(
            obj, allow_nan=False, sort_keys=True, separators=(',',':'))+'\n')
    print('frozen', [(m,s,round(r['mean'],2),r['hired']) for (m,s),r in zip(LANES,metrics)],flush=True)
    return result
