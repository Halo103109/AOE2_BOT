"""Bind the native PPO optimizer to a single sampled behavior and an audited predecessor."""
from __future__ import annotations

from math import isclose, isfinite
from statistics import fmean

from training.loop import archive, predict, stages
from training.loop.protocol import digest, require

from .plan import MIN_DELTA


def parameters(model):
    """Exclude phase markers, the unused reference V and the intervention head."""
    return {name: digest({k: v for k, v in model['tensors'].items() if k.startswith(prefix)})
            for name, prefix in [('actor', 'actor.'), ('policy', 'actor.compare.'), ('critic', 'actor.baseline.')]}


def _score(spec, rows, cfg, *, origin):
    """Collect multi-choice distributions during the learner's streamed KL check."""
    from training.loop import learner
    model = learner.Structured.restore(spec).to(cfg.device).eval()
    decisions = []

    class Observer:
        def outputs(self, batch, phase):
            out = model.outputs(batch, phase)
            require(out['logits'].device.type == out['critic'].device.type == cfg.device,
                    'policy check on wrong device')
            for r, p in zip(batch, out['logits'].softmax(-1).tolist(), strict=True):
                mask = r['mask']
                p = p[:len(mask)]  # variable-width menus are padded within a batch
                predict.policy_choice(dict(pi=p), mask)
                if sum(mask) > 1:
                    decisions.append((r['id'], mask, p))
            return out

    kl = learner._ppo_check(Observer(), rows, cfg.device, cfg.batch, origin=origin)
    return decisions, kl


def policy_change(initial, result, rows, cfg):
    """Also run on a cached fit. Neither a changed digest nor a critic gradient proves movement."""
    before, origin_kl = _score(initial, rows, cfg, origin=True)
    after, kl = _score(result['model'], rows, cfg, origin=False)
    require(isclose(kl, result['curve'][-1]['decision_kl'], abs_tol=1.e-6, rel_tol=1.e-5)
            and (kl > cfg.max_kl) == result['kl_stop'], 'checkpoint policy KL mismatch')
    # Count changes between two same-device forwards. CPU rollout vs GPU
    # rounding alone must never turn a stationary policy into an update.
    deltas = []
    for (key, mask, p), (other, menu, q) in zip(before, after, strict=True):
        require(key == other and mask == menu, 'policy comparison changed decisions')
        deltas.append(max(abs(a-b) for a, b, ok in zip(p, q, mask, strict=True) if ok))
    require(deltas, 'no controllable action')
    return dict(device=cfg.device, threshold=MIN_DELTA, positions=len(deltas),
                changed=sum(d > MIN_DELTA for d in deltas), max_abs=max(deltas),
                mean_abs=fmean(deltas), origin_kl=origin_kl, decision_kl=kl)


def _validate(c, ds, cfg, counts, state, plan):
    from training.loop import learner
    offset = c.previous['updates'] if c.previous else 0
    phases = set(c.initial['phases']) | {'ppo'}
    epoch, updates, curve = learner._resume_identity(ds, cfg, ds['rows'], plan, counts, c.initial,
                                                     phases, c.initial['temperature'], offset, state)
    require(digest(state['plan']) == digest(plan) and digest(state['counts']) == digest(counts)
            and type(updates) is int and all(state['model'][k] == c.initial[k]
                for k in ('schema', 'features', 'layout', 'vocab')), 'changed checkpoint inputs or encoding')
    steps = -(-len(ds['rows'])//cfg.batch)
    for i, row in enumerate(curve, 1):
        require(row['epoch'] == i and row['updates'] == offset+i*steps and isfinite(row['loss'])
                and 0 <= row['grad_norm_max'] < float('inf') and 0 <= row['decision_kl'] < float('inf')
                and (i == epoch or row['decision_kl'] <= cfg.max_kl), 'invalid PPO curve')
    stopped = curve[-1]['decision_kl'] > cfg.max_kl
    require(state['kl_stop'] is stopped and state['finished'] is (stopped or epoch == cfg.epochs),
            'incorrect completion or KL stop')
    params = learner._parts(learner.Structured.restore(state['model']), 'ppo')
    opt = learner.torch.optim.AdamW(params, lr=cfg.lr, foreach=False)
    learner._restore_optimizer(opt, params, state['optimizer'], updates)


def _epochs(c, ds, cfg, stats, plan, *, create):
    """An orphaned last checkpoint can acquire its receipt only after native validation."""
    root = c.final.parent
    epochs = sorted(root.glob('epoch-*.json.gz'))
    marks = sorted(root.glob('saved-*.json.gz'))
    require(len(epochs) <= cfg.epochs and len(marks) <= len(epochs), 'missing PPO checkpoint')
    state, prior = None, None
    for i, path in enumerate(epochs, 1):
        require(path.name == f'epoch-{i:06}.json.gz', 'missing or reordered PPO epoch')
        record = archive.read(path)
        require(record['epoch'] == i and (not state or not state['finished']
                and state['curve'] == record['curve'][:-1]), 'changed PPO history')
        mark = root/f'saved-{i:06}.json.gz'
        receipt = dict(previous=prior, state=digest(record), epoch=i, sample=c.sample)
        if i == len(epochs):
            _validate(c, ds, cfg, stats, record, plan)
            if create and not c.final.exists() and not mark.exists():
                archive.write(mark, receipt)
        archive.read(mark, digest(receipt))
        state, prior = record, digest(receipt)
    return state, prior


def fit(ex, c, ds, stats, *, create):
    """Return (checkpoint, reasons). Only native insufficient support or rejected lines can skip a fit."""
    from training.loop import learner
    cfg = ex._settings('ppo', c.step)
    plan = learner.protocol(ds, cfg, c.initial)
    if c.previous:
        plan['prior_update'] = digest(c.previous)
    state, prior = _epochs(c, ds, cfg, stats, plan, create=create)
    reasons = list(c.outcomes['hold'])
    if c.refused:
        reasons.append('rejected-policy-line')
    if not stats['samples']:
        reasons.append('no resolved on-policy trajectory')
    # A cached checkpoint confers no exemption from the current support checks.
    if not reasons:
        try:
            learner.prepare(ds, cfg, c.initial)
            learner._normalized(ds['rows'])
        except learner.InsufficientSupport as exc:
            reasons.append(str(exc))
    if reasons:
        require(state is None and not c.final.exists(), 'checkpoint despite insufficient support')
        return None, reasons

    if not c.final.exists():
        require(create, 'fit this round first')

        def checkpoint(s):
            nonlocal prior
            ex.budget.room()
            epoch = s['epoch']
            key = archive.write(c.final.parent/f'epoch-{epoch:06}.json.gz', s)
            prior = archive.write(c.final.parent/f'saved-{epoch:06}.json.gz',
                                  dict(previous=prior, state=key, epoch=epoch, sample=c.sample))

        if not state or not state['finished']:
            ex.budget.room(start=True)
            state = learner.fit(ds, cfg, initial=c.initial, previous=c.previous, resume=state,
                                checkpoint=checkpoint)
            _validate(c, ds, cfg, stats, state, plan)
        archive.write(c.final, state)
    result = stages._result(ex, c, ds, stats)
    require(state and digest(result) == digest(state), 'different final checkpoint')
    return result, []
