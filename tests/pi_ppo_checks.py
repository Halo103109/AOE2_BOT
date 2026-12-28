"""Public tiny PPO fixture only. No access to study outputs, no changes to learner arithmetic."""
from __future__ import annotations

from contextlib import contextmanager
from math import isclose, isfinite
import os
import platform
from unittest.mock import patch

from pi_ppo import plan
from training.loop import predict
from training.loop.protocol import digest, encode, require

BIAS = 'actor.compare.2.bias'


def emit(**report):
    print(encode(dict(software_only=True, **report)).decode(), flush=True)


def environment(torch):
    flags = dict(torch=str(torch.__version__), python=platform.python_version(),
                 gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                 threads=torch.get_num_threads(), workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'),
                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                 cudnn_tf32=torch.backends.cudnn.allow_tf32,
                 override=os.getenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'),
                 cudnn_deterministic=torch.backends.cudnn.deterministic)
    emit(environment=flags)
    require(not flags['matmul_tf32'] and not flags['cudnn_tf32'] and flags['override'] != '1'
            and flags['cudnn_deterministic']
            and flags['threads'] == 1 and flags['workspace'] == ':4096:8', 'unexpected FP32 runtime')


def compare(cpu, other, mask):
    """Compare every slot, including unchosen, singleton and padded actions."""
    for out in (cpu, other):
        predict.policy_choice(out, mask)
        require(isfinite(out['critic']) and len(out['logits']) == len(mask)
                and all(isfinite(x) if ok else x == -float('inf')
                        for x, ok in zip(out['logits'], mask, strict=True)), 'invalid critic or masked logits')
    pairs = dict(critic=[(cpu['critic'], other['critic'])],
                 logits=[(x, y) for x, y, ok in zip(cpu['logits'], other['logits'], mask, strict=True) if ok],
                 pi=list(zip(cpu['pi'], other['pi'], strict=True)))
    errors = {}
    for name, values in pairs.items():
        errors[name] = max(abs(x-y) for x, y in values)
        require(all(abs(x-y) <= plan.MODEL_TOL*(1+abs(x)) for x, y in values),
                f'same-weight {name} mismatch, max_abs={errors[name]}')
    return errors


def forward(learn, spec, rows, size, *, origin):
    """Two restores of one exact export. Observe the native check, including its actual batching."""
    torch = learn.torch
    outputs, kl = {}, {}
    inputs, weights = digest(rows), digest(spec)
    if origin:
        for r in rows:
            predict.policy_choice(dict(pi=r['distribution']), r['mask'])
            action = r['action']
            require(r['behavior'] == weights and type(action) is int and 0 <= action < len(r['mask'])
                    and r['mask'][action] and r['probability'] == r['distribution'][action] > 0,
                    'wrong source actor, action or propensity')
    for device in ('cpu', 'cuda'):
        model = learn.Structured.restore(spec).to(device).eval()
        require(all(p.device.type == device and p.dtype == torch.float32 for p in model.parameters())
                and digest(model.export(spec['reference'])['tensors']) == digest(spec['tensors']),
                'changed weights or wrong device')
        saved = outputs[device] = []

        class Observer:
            def outputs(self, batch, phase):
                out = model.outputs(batch, phase)
                logits, critic = out['logits'], out['critic']
                width = max(len(r['mask']) for r in batch)
                require(logits.device.type == critic.device.type == device
                        and logits.dtype == critic.dtype == torch.float32
                        and logits.shape == (len(batch), width) and critic.shape == (len(batch),),
                        'wrong inference device, precision or shape')
                for r, z, p, v in zip(batch, logits.tolist(), logits.softmax(-1).tolist(),
                                      critic.tolist(), strict=True):
                    mask = list(r['mask'])+[False]*(width-len(r['mask']))
                    saved.append(dict(row=digest(r), mask=mask, logits=z, pi=p, critic=v))
                return out

        kl[device] = learn._ppo_check(Observer(), rows, device, size, origin=origin)
        require(digest(rows) == inputs and (not origin or kl[device] < 1.e-5), 'inputs changed or origin KL')
    errors = []
    for r, a, b in zip(rows, outputs['cpu'], outputs['cuda'], strict=True):
        require(a['row'] == b['row'] == digest(r) and a['mask'] == b['mask'], 'changed decision or menu')
        errors.append(compare(a, b, a['mask']))
    sampling = {}
    if origin:
        for device, saved in outputs.items():
            sampling[device] = dict(
                pi=max(abs(x-y) for r, o in zip(rows, saved, strict=True)
                       for x, y in zip(r['distribution'], o['pi'][:len(r['mask'])], strict=True)),
                critic=max(abs(r['value']-o['critic']) for r, o in zip(rows, saved, strict=True)))
    emit(same_weights=weights, inputs=inputs, rows=len(rows), origin=origin, kl=kl, sampling_max_abs=sampling,
         max_abs={k: max(e[k] for e in errors) for k in errors[0]})


def check_update(fit, device, positions, steps, max_kl):
    change = fit['policy_change']
    require(fit['updates'] == steps and fit['status'] == 'fitted' and not fit['hold']
            and change['device'] == device and change['threshold'] == plan.MIN_DELTA
            and change['positions'] == positions and 0 < change['changed'] <= positions
            and plan.MIN_DELTA < change['max_abs'] <= 1. and 0 < change['mean_abs'] <= change['max_abs']
            and 0 <= change['origin_kl'] < 1.e-5 and 0 <= change['decision_kl'] <= max_kl
            and isclose(change['decision_kl'], fit['curve'][-1]['decision_kl'], abs_tol=1.e-6, rel_tol=1.e-5)
            and any(e['grad_norm_max'] > 0 for e in fit['curve']), 'missing PPO update or bad KL')


@contextmanager
def trace(learn, cfg):
    """Observe the real learner, without an extra forward, backward or optimizer step."""
    torch = learn.torch
    objective, clip, step = learn.Structured.objective, torch.nn.utils.clip_grad_norm_, torch.optim.AdamW.step
    records, current = [], {}

    def loss(model, phase, batch, **kwargs):
        require(phase == 'ppo' and not current, 'unexpected objective')
        current.update(batch=digest(batch), size=len(batch),
                       params=dict(model.actor.named_parameters(prefix='actor')))
        # The gradient arriving at the last Linear has one entry per candidate.
        # Its sum is the gradient of the bias common to all logits.
        def capture(layer, args, out):
            out.retain_grad()
            current['scores'] = out

        handle = model.actor.compare[2].register_forward_hook(capture)
        try:
            return objective(model, phase, batch, **kwargs)
        finally:
            handle.remove()

    def snapshot(items):
        return {k: t.detach().cpu().clone() for k, t in items}

    def clipping(params, *args, **kwargs):
        named = current['params']
        require([id(p) for p in params] == [id(p) for p in named.values()]
                and all(p.grad is not None and p.device.type == p.grad.device.type == cfg.device
                        and p.dtype == p.grad.dtype == torch.float32 for p in params),
                'missing gradient or wrong device')
        current['raw'] = snapshot((k, p.grad) for k, p in named.items())
        current['upstream'] = current.pop('scores').grad.detach().cpu().double().sum().item()
        return clip(params, *args, **kwargs)

    def observe(opt, *args, **kwargs):
        named = current.pop('params')
        group, = opt.param_groups
        require([id(p) for p in group['params']] == [id(p) for p in named.values()]
                and group['lr'] == cfg.lr and group['foreach'] is False
                and group['eps'] == 1.e-8, 'unexpected AdamW inputs')
        before = snapshot(named.items())
        if records:
            require(all(torch.equal(v, records[-1]['after'][k]) for k, v in before.items())
                    and digest(learn._dump_optimizer(opt, named.values())) == records[-1]['moments'],
                    'discontinuous weights or AdamW state at resume')
        else:
            require(not opt.state, 'unexpected initial optimizer state')
        clipped = snapshot((k, p.grad) for k, p in named.items())
        result = step(opt, *args, **kwargs)
        for p in named.values():
            state = opt.state[p]
            # With foreach=False, the scalar step can live on the host.
            require(state['step'].item() == len(records)+1 and all(
                state[k].device == p.device and state[k].shape == p.shape and state[k].dtype == p.dtype
                for k in ('exp_avg', 'exp_avg_sq')), 'wrong AdamW step or moment device')
        records.append(dict(current, before=before, after=snapshot(named.items()), clipped=clipped,
                            moments=digest(learn._dump_optimizer(opt, named.values()))))
        current.clear()
        return result

    with patch.object(learn.Structured, 'objective', loss), patch.object(torch.nn.utils, 'clip_grad_norm_', clipping), \
            patch.object(torch.optim.AdamW, 'step', observe):
        yield records
    require(not current and records, 'missing AdamW step')


def check_trace(records, warm, state):
    def matches(named, spec):
        return all(t.tolist() == spec['tensors'][k] for k, t in named.items())

    require(matches(records[0]['before'], warm) and matches(records[-1]['after'], state['model'])
            and len(records) == state['updates'] and records[-1]['moments'] == digest(state['optimizer']),
            'trace does not match initial model or published checkpoint')
    require(any(g.abs().max().item() > 0 for r in records for k, g in r['clipped'].items()
                if k.startswith('actor.compare.') and k != BIAS), 'no policy gradient')


def _errors(torch, cuda, cpu):
    """Largest coordinate (with name), and relative L2 when the CPU reference is nonzero."""
    errors = {k: (cuda[k]-v).double() for k, v in cpu.items()}
    peaks = {k: v.abs().max().item() for k, v in errors.items()}
    name = max(peaks, key=peaks.get)
    error = torch.cat([v.flatten() for v in errors.values()]).norm().item()
    norm = torch.cat([v.double().flatten() for v in cpu.values()]).norm().item()
    return dict(tensor=name, max_abs=peaks[name], l2=error, relative_l2=error/norm if norm else None)


def steps(learn, cfg, gpu, cpu):
    """Also replay only the captured CUDA gradients through CPU AdamW, without another fit."""
    torch = learn.torch
    initial = cpu[0]['before']
    require(all(torch.equal(v, gpu[0]['before'][k]) for k, v in initial.items()), 'different initial weights')
    shadow = {k: torch.nn.Parameter(v.clone()) for k, v in initial.items()}
    opt = torch.optim.AdamW(shadow.values(), lr=cfg.lr, foreach=False)

    def delta(record, start):
        return {k: v-start[k] for k, v in record['after'].items()}

    def bias(record):
        return dict(upstream_sum_fp64=record['upstream'], raw=record['raw'][BIAS].item(),
                    reduction_error=record['raw'][BIAS].item()-record['upstream'],
                    clipped=record['clipped'][BIAS].item(), after=record['after'][BIAS].item())

    for i, (a, b) in enumerate(zip(gpu, cpu, strict=True), 1):
        require(a['batch'] == b['batch'] and a['size'] == b['size'], 'different normalized minibatches')
        for k, p in shadow.items():
            p.grad = a['clipped'][k].clone()
        opt.step()
        emit(step=i, batch=a['batch'], size=a['size'], raw_grad=_errors(torch, a['raw'], b['raw']),
             clipped_grad=_errors(torch, a['clipped'], b['clipped']),
             step_delta=_errors(torch, delta(a, a['before']), delta(b, b['before'])),
             cumulative=_errors(torch, delta(a, initial), delta(b, initial)),
             same_grads_adamw=_errors(torch, a['after'], {k: v.detach() for k, v in shadow.items()}),
             bias=dict(cuda=bias(a), cpu=bias(b), eps=opt.param_groups[0]['eps'],
                       gap=(a['after'][BIAS]-b['after'][BIAS]).item()))


def independent(learn, outputs, rows, state, cpu):
    """Report every old comparison before the first failing assert_close can abort the test."""
    torch = learn.torch
    gpu_out, cpu_out = outputs  # both evaluated on CPU, as in #218
    mask = torch.tensor([list(r['mask'])+[False]*(gpu_out['logits'].size(1)-len(r['mask'])) for r in rows])
    for out in outputs:
        require(torch.equal(torch.isneginf(out['logits']), ~mask)
                and bool(torch.isfinite(out['logits'][mask]).all())
                and bool(torch.isfinite(out['critic']).all()) and bool(torch.isfinite(out['pi']).all())
                and bool((out['pi'][~mask] == 0).all()), 'invalid legacy mask')

    def stats(actual, expected):
        valid = torch.isfinite(expected)
        require(bool(torch.isfinite(actual[valid]).all()) and torch.equal(actual[~valid], expected[~valid]),
                'nonfinite discrepancy')
        gap = torch.where(valid, (actual-expected).abs(), 0.)
        failed = ~torch.isclose(actual, expected, atol=1.e-4, rtol=1.e-4)
        ratio = torch.where(gap == 0, 0., gap/expected.abs()).max().item()
        return dict(shape=list(actual.shape), elements=actual.numel(), finite=int(valid.sum()),
                    failed=int(failed.sum()), max_abs=gap.max().item(),
                    max_rel=ratio if isfinite(ratio) else 'inf', worst_flat=int(gap.argmax()))

    legacy = {k: stats(gpu_out[k], cpu_out[k]) for k in ('critic', 'logits', 'pi')}
    # Counterfactual on a disposable CPU restore only. Never change either
    # checkpoint, the two original outputs, or the tensors used by the assertion.
    candidate = learn.Structured.restore(state['model'])
    with torch.no_grad():
        candidate.actor.compare[2].bias.copy_(torch.tensor(cpu['model']['tensors'][BIAS]))
        replaced = candidate.outputs(rows, 'ppo')['logits']
    failures = [k for k, v in legacy.items() if v['failed']]
    counts = mask.sum(1).tolist()
    emit(independent_fits=dict(cuda=digest(state['model']), cpu=digest(cpu['model'])),
         legacy_atol_rtol=1.e-4, legacy=legacy, failed_tensors=failures,
         legal_per_row=counts, legal=sum(counts), mutable_pi=sum(n for n in counts if n > 1),
         diagnostic_only={BIAS: dict(logits_with_cpu_bias=stats(replaced, cpu_out['logits']),
                                     pi_with_cpu_bias=stats(replaced.softmax(-1), cpu_out['pi']))})
