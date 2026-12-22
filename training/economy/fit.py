"""Paired imitation with matched initializations and clipped policy updates.

This module is also copied verbatim to the private Colab notebook. Inputs are
public-seat feature vectors and targets, never game files or third-party scripts.
"""
from hashlib import sha256
from io import BytesIO
import json
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch


SEEDS = tuple(17 + 101*i for i in range(32))
SUPERVISED = 'ab.eco.paired-clone.v1'
KEYS = ('w1', 'b1', 'w2', 'b2')
CLONE_STEPS = 320
POLICY_STEPS = 6


def configure(device='cuda'):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('GPU runtime required')
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    return dict(device=device, gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                vram_bytes=torch.cuda.get_device_properties(0).total_memory if device == 'cuda' else 0,
                torch=str(torch.__version__), cuda=torch.version.cuda)


def fingerprint(value):
    blob = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(',', ':')).encode() + b'\n'
    return sha256(blob).hexdigest()


def initial(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        a = torch.nn.Linear(13, 16)
        b = torch.nn.Linear(16, 5)
    return [a.weight.detach(), a.bias.detach(), b.weight.detach(), b.bias.detach()]


def logits(x, params):
    w1, b1, w2, b2 = params
    h = torch.tanh(x @ w1.transpose(1, 2) + b1[:, None])
    return h @ w2.transpose(1, 2) + b2[:, None]


def export(params, i):
    return {k: p.detach()[i].cpu().tolist() for k, p in zip(KEYS, params, strict=True)}


def _unpack(data, device):
    cast = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
    if data['schema'] == SUPERVISED:
        def split(rows):
            x, mixed, control = zip(*rows)
            return cast(x), cast([mixed, control]).repeat_interleave(len(SEEDS), dim=0)
        initializations = [initial(s) for s in SEEDS]*2
        params = [torch.stack(items).to(device) for items in zip(*initializations)]
        return params, *split(data['train']), *split(data['valid'])
    if data['schema'] != 'ab.eco.ppo.v1':
        raise ValueError('invalid job')
    x, actions, old, advantages = zip(*data['steps'])
    params = [cast([data['model'][k]]) for k in KEYS]
    return params, cast(x), torch.tensor(actions, device=device), cast(old), cast(advantages)


def _loss(params, tensors, supervised):
    x, y, a, b = tensors
    lp = logits(x, params).log_softmax(-1)
    if supervised:
        return -(lp*y).sum(-1).mean(-1)
    chosen = lp[0].gather(1, y[:, None]).squeeze(1)
    ratio = chosen.exp() / a
    surrogate = torch.minimum(ratio*b, ratio.clamp(.8, 1.2)*b)
    entropy = -(lp.exp()*lp).sum(-1)
    return -surrogate.mean() - .005*entropy.mean()


def fit(data, *, device='cuda', stop=None, checkpoint=None):
    key = fingerprint(data)
    supervised = data['schema'] == SUPERVISED
    total = CLONE_STEPS if supervised else POLICY_STEPS
    goal = total if stop is None else stop
    params, *tensors = _unpack(data, device)
    for p in params:
        p.requires_grad_()
    optimizer = torch.optim.Adam(params, lr=.025 if supervised else .004, foreach=False)
    start, history = 0, []
    if checkpoint is not None:
        state = torch.load(BytesIO(checkpoint), map_location='cpu', weights_only=True)
        if state['job'] != key:
            raise ValueError('wrong checkpoint')
        start, history = state['step'], state['history']
        with torch.no_grad():
            for p, src in zip(params, state['weights'], strict=True):
                p.copy_(src)
        optimizer.load_state_dict(state['optimizer'])
    if not start <= goal <= total:
        raise ValueError('invalid step boundary')
    x, y, a, b = tensors
    if not supervised and not start:
        with torch.no_grad():
            probabilities = logits(x, params)[0].softmax(-1).gather(1, y[:, None]).squeeze(1)
            if (probabilities - a).abs().max().item() > 2e-5 or a.min().item() <= 0:
                raise ValueError('mismatched rollout probabilities')
    for step in range(start+1, goal+1):
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(params, tensors, supervised).sum()
        loss.backward()
        # No candidate may rescale the gradients of a different initialization.
        if supervised:
            if not torch.isfinite(loss).item():
                raise ValueError('nonfinite supervised loss')
        else:
            torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
        optimizer.step()
        if step % (40 if supervised else 1) == 0:
            with torch.no_grad():
                row = dict(step=step, loss=_loss(params, tensors, supervised).reshape(-1).tolist())
                if supervised:
                    logp = logits(a, params).log_softmax(-1)
                    row['valid'] = -(logp*b).sum(-1).mean(-1)
                    row['valid'] = row['valid'].tolist()
                    row['agreement'] = (logp.argmax(-1) == b.argmax(-1)).float().mean(-1).tolist()
                else:
                    probs = logits(x, params)[0].softmax(-1).gather(1, y[:, None]).squeeze(1)
                    ratio = probs / a
                    row['clip_fraction'] = ((ratio-1).abs() > .2).float().mean().item()
                    row['approx_kl'] = (ratio-1-ratio.log()).mean().item()
                history.append(row)
    ck = dict(job=key, step=goal, history=history, weights=[p.detach().cpu() for p in params],
              optimizer=optimizer.state_dict())
    buffer = BytesIO()
    torch.save(ck, buffer)
    best = 0
    if supervised and history:
        best = min(range(len(SEEDS)), key=history[-1]['valid'].__getitem__)
    result = dict(job=key, step=goal, history=history, best=best,
                  seeds=list(SEEDS) if supervised else [],
                  models=[export(params, i) for i in range(len(params[0]))])
    fingerprint(result)
    return result, buffer.getvalue()


def compare_devices(data):
    """Compare initial action distributions using exactly the same rows and parameters."""
    key = 'train' if data['schema'] == SUPERVISED else 'steps'
    batch = dict(data)
    batch[key] = data[key][:128]
    if key == 'train':
        batch['valid'] = data['valid'][:64]
    with torch.no_grad():
        weights, x, *_ = _unpack(batch, 'cpu')
        reference = logits(x, weights).softmax(-1)
        result = logits(x.cuda(), [p.cuda() for p in weights]).softmax(-1).cpu()
        error = (result-reference).abs().max().item()
        changed = (result.argmax(-1) != reference.argmax(-1)).sum().item()
        if not error < 2e-5:
            raise ValueError('CPU/GPU probabilities disagree')
        return dict(n=reference.shape[0]*reference.shape[1], max_error=error, changed=changed)


def smoke_test(data, device='cuda'):
    probe = dict(data)
    if data['schema'] == SUPERVISED:
        probe.update(train=data['train'][:256], valid=data['valid'][:96])
    expected, _ = fit(probe, device=device, stop=6)
    _, saved = fit(probe, device=device, stop=3)
    resumed, _ = fit(probe, device=device, stop=6, checkpoint=saved)
    if fingerprint(expected) != fingerprint(resumed):
        raise RuntimeError('checkpoint mismatch')
    return dict(job=fingerprint(data), steps=6, resume_exact=True, digest=fingerprint(resumed),
                parity=compare_devices(data) if device == 'cuda' else None)
