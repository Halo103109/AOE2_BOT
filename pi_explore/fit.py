"""One train batch per arm. Reuse native PPO numerics and immutable epoch recovery."""
from random import Random

from pi_ppo import cycle, update
from training.loop import archive, shards, stages
from training.loop.protocol import digest, require

from .policy import ActorTemperature, comparison, score


def _optimize(ex, c, ds, counts, cfg, plan, state, prior):
    """The native fit factory restores bare models. Install the local actor hook on each restore."""
    from training.loop import learner
    torch = learner.torch
    rows = learner._normalized(ds['rows'])
    model = learner.Structured.restore(state['model'] if state else c.initial)
    ActorTemperature(c.temperature).attach(model).to(cfg.device)
    params = learner._parts(model, 'ppo')
    opt = torch.optim.AdamW(params, lr=cfg.lr, foreach=False)
    curve, updates = [], 0
    if state:
        curve, updates = list(state['curve']), state['updates']
        learner._restore_optimizer(opt, params, state['optimizer'], updates)
    for epoch in range(len(curve)+1, cfg.epochs+1):
        rng = Random(digest([cfg.seed, 'ppo', epoch]))
        loss_sum = norm_max = 0.
        for batch in shards.batches(rows, cfg.batch, rng):
            opt.zero_grad(set_to_none=True)
            loss = model.objective('ppo', batch, epsilon=cfg.clip, entropy=cfg.entropy, critic=cfg.critic)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, cfg.norm, error_if_nonfinite=True)
            opt.step()
            updates += 1
            loss_sum += loss.detach().item()*len(batch)
            norm_max = max(norm_max, norm.item())
        kl = learner._ppo_check(model, rows, cfg.device, cfg.batch, origin=False)
        stopped = kl > cfg.max_kl
        curve.append(dict(epoch=epoch, updates=updates, loss=loss_sum/len(rows),
                          grad_norm_max=norm_max, decision_kl=kl))
        spec = model.export(ds['reference'], phases=['clone', 'ppo'], temperature=c.initial['temperature'])
        state = dict(plan=plan, counts=counts, epoch=epoch, updates=updates, curve=list(curve),
                     model=spec, optimizer=learner._dump_optimizer(opt, params), sample=c.sample,
                     finished=epoch == cfg.epochs or stopped, kl_stop=stopped)
        update._validate(c, ds, cfg, counts, state, plan)
        ex.budget.room()
        key = archive.write(c.final.parent/f'epoch-{epoch:06}.json.gz', state)
        prior = archive.write(c.final.parent/f'saved-{epoch:06}.json.gz',
                              dict(previous=prior, state=key, epoch=epoch, sample=c.sample))
        if state['finished']:
            return state
    raise ValueError('missing final epoch')


def fit(ex, c, ds, stats, *, create):
    from training.loop import learner
    cfg = ex._settings('ppo', c.step)
    plan = learner.protocol(ds, cfg, c.initial)
    build = create and not c.fit.exists()
    reasons = list(c.outcomes['hold'])
    if c.refused:
        reasons.append('rejected-policy-line')
    if not stats['samples']:
        reasons.append('no resolved on-policy trajectory')
    if not reasons:
        try:
            require(learner.prepare(ds, cfg, c.initial) == stats, 'changed PPO support')
            learner._normalized(ds['rows'])
        except learner.InsufficientSupport as exc:
            reasons.append(str(exc))
    report = dict(sample=c.sample, actor_temperature=c.temperature, initial=c.behavior,
                  candidate=None, hold=reasons, status='held')
    if reasons:
        require(not c.final.parent.exists(), 'checkpoint despite insufficient support')
        cycle._commit(c.fit, report, build)
        return None, report

    # Check the sample binding before native recovery can publish an orphan receipt.
    for path in c.final.parent.glob('epoch-*.json.gz'):
        require(archive.read(path)['sample'] == c.sample, 'checkpoint from another sampler')
    origin = score(c.initial, ds['rows'], cfg, c.temperature, origin=True)
    state, prior = update._epochs(c, ds, cfg, stats, plan, create=build)
    if not c.final.exists():
        require(build, 'fit both arms first')
        if not state or not state['finished']:
            if state:
                resumed = score(state['model'], ds['rows'], cfg, c.temperature, origin=False)
                comparison(ds['rows'], origin, resumed, cfg, state['curve'], state['kl_stop'])
            ex.budget.room(start=True)
            state = _optimize(ex, c, ds, stats, cfg, plan, state, prior)
        archive.write(c.final, state)
    result = stages._result(ex, c, ds, stats)
    require(state and digest(result) == digest(state), 'different final checkpoint')
    candidate = score(result['model'], ds['rows'], cfg, c.temperature, origin=False)
    change = comparison(ds['rows'], origin, candidate, cfg, result['curve'], result['kl_stop'])
    reasons.extend(cycle._policy_holds(result, change))
    report.update(checkpoint=digest(result), candidate=digest(result['model']), policy_change=change,
                  updates=result['updates'], curve=result['curve'], status='held' if reasons else 'fitted')
    cycle._commit(c.fit, report, build)
    return result, report
