"""One paired attempt. Resume each stage from the full immutable prefix, never cherry-pick."""
from types import SimpleNamespace

from pi_ppo import cycle, parents
from pi_ppo_4628.registration import FLAGS
from training.loop import archive
from training.loop.protocol import digest, require

from . import audit, evidence, fit
from .plan import ARMS, MIN_PAID_FAMILIES
from .policy import ActorTemperature, greedy_comparison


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


def _sample_holds(samples, delta):
    reasons = []
    for name, sample in samples.items():
        reasons.extend(name+'/'+reason for reason in sample['outcomes']['hold'])
        if any(r['refused_lines'] for r in sample['receipts']):
            reasons.append(name+'/rejected-policy-line')
        if sample['outcomes']['unresolved']:
            reasons.append(name+'/insufficient-terminal-coverage')
    coverage = samples['explore']['coverage']
    if not coverage['non_top']:
        reasons.append('explore/no-non-top-decision')
    elif not coverage['support']['non_top_paid_decisions']['count']:
        reasons.append('explore/no-non-delegated-non-top-payment')
    elif delta['changed_paid_families'] < MIN_PAID_FAMILIES:
        reasons.append('explore/too-few-changed-paid-families')
    return reasons


def execute(root, study, warm, config, budget, action):
    require(action in ('sample', 'fit', 'audit', 'verify', 'run'), 'unknown exploration stage')
    create = action in ('sample', 'run')
    sample_path, fit_path, final = (root/(name+'.json.gz') for name in ('sampling', 'fitting', 'evaluation'))
    require(not (final.exists() or (root/'dev').exists()) or fit_path.exists(), 'comparison without both fits')
    require(not fit_path.exists() or sample_path.exists(), 'fits without both samples')
    require(create or sample_path.is_file(), 'sample both arms first')
    contexts, samples = {}, {}
    for name in ARMS:
        contexts[name], samples[name] = _sample(root/name, study, warm, config, budget, name,
                                                create and not sample_path.exists())
    delta = evidence.training_comparison(samples)
    reasons = _sample_holds(samples, delta)
    sampling = dict(**FLAGS, stage='sample', status='held' if reasons else 'ready', hold=reasons,
                    protocol=digest(config), samples=samples, coverage_delta=delta)
    sampling_id = cycle._commit(sample_path, sampling, create and not sample_path.exists())
    if reasons or action == 'verify' and not fit_path.exists():
        require(not fit_path.exists() and not any((root/name/file).exists()
                for name in ARMS for file in ('fit', 'fit.json.gz')), 'unexpected fit or missing fit receipt')
        return sampling
    if create:
        return sampling

    require(action == 'fit' or fit_path.is_file(), 'fit both arms first')
    results, fits = {}, {}
    for name in ARMS:
        results[name], fits[name] = fit.fit(*contexts[name], create=action == 'fit' and not fit_path.exists())
    reasons = [name+'/'+reason for name in ARMS for reason in fits[name]['hold']]
    if not reasons and fits['control']['candidate'] == fits['explore']['candidate']:
        reasons.append('identical-candidates')
    greedy = None
    if not reasons:
        models = dict(warm=warm, **{name: result['model'] for name, result in results.items()})
        greedy = greedy_comparison(models, contexts['explore'][2]['rows'], budget)
        if not greedy['vs_both']:
            reasons.append('explore/no-distinct-greedy-choice')
    fitting = dict(**FLAGS, stage='fit', sampling=sampling_id, fits=fits, greedy=greedy, hold=reasons,
                   status='held' if reasons else 'fitted')
    fitting_id = cycle._commit(fit_path, fitting, action == 'fit' and not fit_path.exists())
    if reasons or action == 'verify' and not final.exists():
        require(not final.exists() and not (root/'dev').exists(), 'unexpected evaluation or missing audit receipt')
        return fitting
    if action == 'fit':
        return fitting

    pool = study.pool(models)
    create = action == 'audit' and not final.exists()
    options = dict(contexts['control'][0].options, tasks=[])
    rows, receipts = parents.collect(root/'dev', pool, config['audit'], options, budget, create=create)
    details = evidence.diagnostics(root/'dev', pool, rows, receipts, sample=False, budget=budget)
    report = audit.summarize(config, rows, fits, results, study.limits)
    if any(r['refused_lines'] for r in receipts):
        report['hold'].append('rejected-policy-line')
    review = dict(**FLAGS, stage='audit', protocol=digest(config), fitting=fitting_id, results=digest(rows),
                  models={name: digest(spec) for name, spec in models.items()},
                  games=details['games'], status='held' if report['hold'] else 'complete', **report)
    cycle._commit(final, review, create)
    return dict(review, coverage_delta=sampling['coverage_delta'], fits=fits)
