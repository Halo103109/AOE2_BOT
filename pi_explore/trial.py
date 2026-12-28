"""One paired attempt. Resume each stage from the full immutable prefix, never cherry-pick."""
from types import SimpleNamespace

from pi_ppo import cycle, parents
from pi_ppo_4628.registration import FLAGS
from training.loop import archive
from training.loop.protocol import digest, require

from . import audit, evidence, fit
from .plan import ARMS
from .policy import ActorTemperature


def _sample(root, study, warm, config, budget, name, create):
    arm = config['arms'][name]
    require(arm['actor_temperature'] == ARMS[name] and config['stream'] == 1, 'unregistered sampler')
    binding = dict(config, salt=arm['salt'], arm=name)
    ex = cycle.Cycle(root, study, warm, binding, budget)
    pool = study.pool(dict(behavior=warm))
    actor = digest(warm)
    # This new CPU pool is used only for this arm, including verification and
    # interrupted-game replay. A fresh, unmodified pool handles all dev jobs.
    ActorTemperature(arm['actor_temperature']).attach(pool.models[actor].net)
    c = SimpleNamespace(step=config['stream'], root=root, initial=warm, previous=None, prior=None,
                        behavior=actor, pool=pool, jobs=arm['jobs'], temperature=arm['actor_temperature'],
                        index=root/'datasets/ppo/index.json.gz', final=root/'fit/final.json.gz',
                        fit=root/'fit.json.gz', review=root/'coverage.json.gz', suffix='')
    ds, stats, sample = ex._sample(c, create=create)
    rows = archive.read(root/'results.json.gz', ds.index['results'])
    coverage = evidence.diagnostics(root, pool, rows, sample['receipts'], sample=True, budget=budget)
    receipt = dict(native_sample=c.sample, sampler=digest(binding), actor_temperature=c.temperature,
                   coverage=coverage)
    c.sample = cycle._commit(c.review, receipt, create)
    return (ex, c, ds, stats), dict(sample, **receipt)


def execute(root, study, warm, config, budget, action):
    require(action in ('sample', 'fit', 'audit', 'verify', 'run'), 'unknown exploration stage')
    create = action in ('sample', 'run')
    sample_path, fit_path, final = (root/(name+'.json.gz') for name in ('sampling', 'fitting', 'evaluation'))
    require(not final.exists() or fit_path.exists(), 'comparison without both fits')
    require(not fit_path.exists() or sample_path.exists(), 'fits without both samples')
    contexts, samples = {}, {}
    for name in ARMS:
        contexts[name], samples[name] = _sample(root/name, study, warm, config, budget, name,
                                                create and not sample_path.exists())
    sampling = dict(**FLAGS, status='ready', protocol=digest(config), samples=samples,
                    coverage_delta=evidence.training_comparison(samples))
    sampling_id = cycle._commit(sample_path, sampling, create)
    if action == 'sample':
        return sampling

    results, fits = {}, {}
    for name in ARMS:
        results[name], fits[name] = fit.fit(*contexts[name],
                                           create=action in ('fit', 'run') and not fit_path.exists())
    reasons = [name+'/'+reason for name in ARMS for reason in fits[name]['hold']]
    if not reasons and fits['control']['candidate'] == fits['explore']['candidate']:
        reasons.append('identical-candidates')
    fitting = dict(**FLAGS, sampling=sampling_id, fits=fits, hold=reasons, status='held' if reasons else 'fitted')
    fitting_id = cycle._commit(fit_path, fitting, action in ('fit', 'run'))
    if reasons:
        require(not final.exists() and not (root/'dev').exists(), 'unexpected evaluation after hold')
        return fitting
    if action == 'fit':
        return fitting

    models = dict(warm=warm, **{name: result['model'] for name, result in results.items()})
    pool = study.pool(models)
    create = action in ('audit', 'run') and not final.exists()
    options = dict(contexts['control'][0].options, tasks=[])
    rows, receipts = parents.collect(root/'dev', pool, config['audit'], options, budget, create=create)
    details = evidence.diagnostics(root/'dev', pool, rows, receipts, sample=False, budget=budget)
    report = audit.summarize(config, rows, fits, results, study.limits)
    if any(r['refused_lines'] for r in receipts):
        report['hold'].append('rejected-policy-line')
    review = dict(**FLAGS, protocol=digest(config), fitting=fitting_id, results=digest(rows),
                  models={name: digest(spec) for name, spec in models.items()},
                  games=details['games'], status='held' if report['hold'] else 'complete', **report)
    cycle._commit(final, review, create)
    return dict(review, coverage_delta=sampling['coverage_delta'], fits=fits)
