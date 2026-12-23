"""One PPO update in three restartable stages, each on whichever machine suits it.

    sample       play the frozen on-policy jobs and build their shards
    fit_policy   optimize on those shards, or record why they cannot be fitted
    audit        check the finished fit against its data, then review it

The archive carries all state between stages. A stage repeated after completion only
checks and reports it. Invalid evidence raises. Valid evidence that is too thin
becomes a hold, stored as the review of that update.
"""
from __future__ import annotations

from types import SimpleNamespace

from . import data, league, shards
from .archive import read, write
from .protocol import digest, require


def _open(ex, step):
    """Admission shared by all stages: frozen study, passed clone and passed prior update."""
    require(type(step) is int and 1 <= step <= ex.p['policy']['updates'], 'unplanned update')
    ex.freeze()
    imitation, previous = ex._imitation_policy(), None
    if step > 1:
        prior = ex._round(step-1)
        path = prior/'reward-review'/'review.json.gz'
        require(path.is_file(), 'previous update was not audited')
        review = read(path)
        require(review['update'] == step-1 and not review['hold'], 'previous update held or changed')
        previous = read(prior/'fit'/'final.json.gz')
        require(previous['finished'] and review['candidate'] == digest(previous['model']),
                'previous update held or changed')
    initial = previous['model'] if previous else imitation
    actors, opponents = dict(behavior=initial), ex.study.policy_opponents(step)
    if 'imitation' in opponents:
        actors['imitation'] = imitation
    if 'historical' in opponents:
        actors['historical'] = read(ex._round(step-2)/'fit'/'final.json.gz')['model']
    root = ex._round(step)
    return SimpleNamespace(step=step, root=root, initial=initial, previous=previous, behavior=digest(initial),
                           pool=ex.study.pool(actors), jobs=ex.study.policy_jobs(step),
                           index=root/'datasets'/'ppo'/'index.json.gz', final=root/'fit'/'final.json.gz',
                           review=root/'reward-review'/'review.json.gz')


def _samples(ex, c):
    """The complete scheduled data set of this exact behavior, fully revalidated."""
    require(c.index.is_file(), 'sample this update first')
    ds = shards.open_index(c.index.parent)
    results = read(c.root/'results.json.gz', ds.index['results'])
    require(ds['task'] == 'ppo' and ds['split'] == 'train' and ds['behavior'] == c.behavior
            and ds['reference'] == ex.study.reference and ds['engine'] == c.pool.engine
            and ds['salt'] == ex.p['salt'], 'samples from another policy or study')
    league.verify(c.pool, c.jobs, results)
    chunks = ds.index['chunks']
    require(not ds.index['untriggered'] and len(chunks) == len(results)
            and {s['match']: (s['family'], s['seed'], s['source']) for s in chunks} ==
            {r['match']: (r['job']['family'], r['job']['seed'], r['source']) for r in results},
            'incomplete on-policy data')
    return ds, data.validate(ds)


def _result(ex, c, ds, stats):
    """Accept a finished fit from any machine. Everything but the torch build must match."""
    from .learner import protocol
    from .predict import validate
    cfg = ex._settings('ppo', c.step)
    require(c.final.is_file(), 'policy fit is not finished')
    result = read(c.final)
    plan, model = result['plan'], result['model']
    expected = dict(protocol(ds, cfg, c.initial), torch=plan['torch'])
    if c.previous is not None:
        expected['prior_update'] = digest(c.previous)
    require(isinstance(plan['torch'], str) and plan['torch'] and plan == expected
            and result['counts'] == stats, 'fit from other data, settings, policy or optimizer')
    epoch, curve = result['epoch'], result['curve']
    require(type(epoch) is int and 1 <= epoch <= cfg.epochs and [r['epoch'] for r in curve] == [*range(1, epoch+1)],
            'invalid training curve')
    stopped = curve[-1]['decision_kl'] > cfg.max_kl
    updates = (c.previous['updates'] if c.previous else 0)+epoch*-(-len(ds['rows'])//cfg.batch)
    require(result['finished'] is True and result['kl_stop'] is stopped and (stopped or epoch == cfg.epochs)
            and result['updates'] == curve[-1]['updates'] == updates and result['optimizer']
            and all(row['step'] == updates for row in result['optimizer']), 'unfinished or altered fit')
    # The final file repeats the last checkpoint, so a stray later or missing epoch shows.
    saved = sorted(c.final.parent.glob('epoch-*.json.gz'))
    require(saved and saved[-1].name == f'epoch-{epoch:06}.json.gz', 'final fit without its last checkpoint')
    read(saved[-1], digest(result))
    validate(model)

    def fixed(spec):
        return dict({k: v for k, v in spec.items() if k not in ('phases', 'tensors')},
                    tensors={k: v for k, v in spec['tensors'].items() if not k.startswith('actor.')})

    require(fixed(model) == fixed(c.initial) and
            model['phases'] == sorted({*c.initial['phases'], 'ppo'}), 'unrelated weights changed')
    return result


def _held(c, ds):
    """A hold recorded instead of a fit, or None."""
    if not c.review.is_file() or (review := read(c.review))['candidate'] is not None:
        return None
    require(review['update'] == c.step and review['hold'] and review['behavior'] == c.behavior
            and review['results'] == ds.index['results'] and review['schedule'] == digest(c.jobs)
            and not c.final.exists(), 'hold does not match its samples')
    return review


def sample(ex, step):
    """Play only what is missing. A complete data set is checked without any game."""
    c = _open(ex, step)
    reused = c.index.is_file()
    if not reused:
        require(not c.review.exists() and not any(c.final.parent.glob('*.json.gz')),
                'a later stage exists without its samples')
        opts = ex.p['settings']
        rows = ex._record(c.root, c.pool, c.jobs, tasks=('ppo',), stream=step, lam=opts['lam'], gamma=opts['gamma'])
        shards.build(c.root, 'ppo', rows, reference=ex.study.reference, engine=c.pool.engine,
                     split='train', salt=ex.p['salt'], behavior=c.behavior)
    ds, stats = _samples(ex, c)
    from .strata import report
    outcomes = report(read(c.root/'results.json.gz', ds.index['results']))
    return dict(stage='sample', update=step, status='ready', reused=reused, games=len(c.jobs),
                behavior=c.behavior, data=shards.dataset_id(ds), outcomes=outcomes, **stats)


def fit_policy(ex, step):
    """Fit or resume through ex._fit, which keeps its strict checkpoint rules. No games."""
    from .learner import InsufficientSupport
    c = _open(ex, step)
    ds, stats = _samples(ex, c)
    require(stats['source'] == 'sim', 'need simulator observations')
    report = dict(stage='fit-policy', update=step, behavior=c.behavior, data=shards.dataset_id(ds))
    if review := _held(c, ds):
        return dict(report, status='held', reused=True, candidate=None, hold=review['hold'])
    reused = c.final.is_file()
    if not reused:
        require(not c.review.exists(), 'review without a finished fit')
        try:
            if not stats['samples']:
                raise InsufficientSupport('no resolved on-policy trajectory')
            ex._fit(c.final.parent, ds, step=step, initial=c.initial, previous=c.previous)
        except InsufficientSupport as exc:
            write(c.review, dict(update=step, candidate=None, behavior=c.behavior, hold=[str(exc)],
                                 decision='insufficient-evidence', investigate=['on-policy-labels'],
                                 results=ds.index['results'], schedule=digest(c.jobs)))
            return dict(report, status='held', reused=False, candidate=None, hold=[str(exc)])
    result = _result(ex, c, ds, stats)
    return dict(report, status='fitted', reused=reused, candidate=digest(result['model']), hold=[],
                epoch=result['epoch'], updates=result['updates'], kl_stop=result['kl_stop'],
                torch=result['plan']['torch'])


def audit(ex, step):
    """Return the review of this update. Needs neither CUDA nor the torch build of the fit."""
    c = _open(ex, step)
    ds, stats = _samples(ex, c)
    if review := _held(c, ds):
        return review
    result = _result(ex, c, ds, stats)
    if not c.review.is_file():
        return ex._review_policy(step, c.initial, result)
    review = read(c.review)
    require(review['update'] == step and review['candidate'] == digest(result['model'])
            and review['behavior'] == c.behavior and review['curve'] == result['curve']
            and review['schedule'] == digest(ex.study.audit_jobs(step)), 'review of another fit')
    read(c.review.with_name('results.json.gz'), review['results'])
    return review
