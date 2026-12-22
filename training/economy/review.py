"""Independent time-shifted score diagnostic and final economic study summaries."""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

from tools.net_eco_audit import audit
from tools.net_eco_changes import historical_support
from tools.net_eco_verify import verify
from tools.net_eco_gate import SAFETY_LIMITS
from tools.net_eco_horizon import select
from tools.net_eco_pairs import summarize
from tools.net_eco_rivals import report as rivals
from . import batch, demand, holdout, labels, progress, reinforce


def reasons(metrics):
    issues = []
    if metrics['future']['lo'] <= 0:
        issues.append('five-minute gain not established')
    if metrics['delivered']['delta'] < 0:
        issues.append('lower total delivery')
    for minute, name, direction, limit in SAFETY_LIMITS:
        key = name+'20' if minute == '20' and name in ('military','no_army') else name
        delta = metrics[key]['delta']
        if (direction == 'min' and delta < limit) or (direction == 'max' and delta > limit):
            issues.append(key)
    return issues


def forecast(directory):
    """Use the later training blocks only. No training, no official test seeds."""
    arms = {}
    for arm in reinforce.BASE:
        rows = []
        for i in range(5, reinforce.ROUNDS+1):
            model = reinforce.model_at(directory, arm, i-1)
            jobs = list(reinforce.schedule(arm, i, model))
            rows.extend(labels.records(directory/f'{arm}-{i:02d}/rollouts', jobs))
        selected = select(rows)
        summaries = {k:summarize(selected, baseline='old', treatment=k)
                     for k in ('joint','income','no_loss')}
        if any((v['n_seeds'], v['n_pairs']) != (192,384) for v in summaries.values()):
            raise ValueError('incomplete later training blocks')
        arms[arm] = dict(games=len(rows), records=batch.digest(rows), comparisons=summaries,
                         issues=reasons(summaries['joint']['metrics']))
    return dict(schema='ab.eco.forecast.v1', start=5, end=reinforce.ROUNDS,
                test_joint_next=not any(a['issues'] for a in arms.values()), arms=arms)


def support(directory):
    """Measure decisions on unchanged validation states, never in holdout games."""
    data = batch.read(directory/'paired.json')
    fit = batch.read(directory/'clone/result.json')
    if fit['job'] != batch.digest(data) or data['history'] != labels.HISTORY:
        raise ValueError('unexpected imitation input')
    proof = verify(data, fit)
    for arm, offset in (('C', 0), ('C0', len(fit['seeds']))):
        if fit['models'][proof['index']+offset] != reinforce.model_at(directory, arm, 0):
            raise ValueError('unexpected imitation weights')

    def inspect(model):
        return historical_support(model, data['valid'])

    n = len(fit['seeds'])
    pairs = [dict(seed=seed, C=inspect(fit['models'][i]), C0=inspect(fit['models'][i+n]))
             for i, seed in enumerate(fit['seeds'])]
    updates = {}
    for arm in reinforce.BASE:
        updates[arm] = {}
        for index in progress.STOPS:
            model = reinforce.model_at(directory, arm, index)
            updates[arm][str(index)] = dict(model=batch.digest(model), **inspect(model))
    return dict(schema='ab.eco.support.v1', scope='imitation validation only',
                job=fit['job'], selected=proof['seed'], pairs=pairs, updates=updates)


def production(directory):
    report = {}
    for name in holdout.ARMS:
        cases = demand.collect(directory, name)
        observed = batch.read(directory/'production'/(name+'.json'))
        means = {}
        for (_, ref), obs in zip(cases, observed, strict=True):
            if any(obs[k] != ref[k] for k in ('arm','seed','slot','sample','checksum')):
                raise ValueError('production results mismatch')
        for minute, point in holdout.HORIZONS.items():
            frames = [r['points'][point] for r in observed if point in r['points']]
            if len(frames) != len(cases):
                raise ValueError('incomplete production observation')
            metrics = {k:fmean(v[k] for v in frames) for k in frames[0] if k != 'feudal_idle_s'}
            metrics['feudal_idle_s'] = {k:fmean(v['feudal_idle_s'].get(k,0) for v in frames)
                                       for k in ('no_range','busy','pop','stock','other')}
            means[minute] = metrics
        report[name] = dict(n=len(cases), records=batch.digest(observed), means=means)
    return dict(schema='ab.eco.production.v1', scope='development only', arms=report)


def summarize_test(directory, group):
    roster = holdout.roster(directory)
    freeze = batch.read(directory/'holdout.json')
    folder = directory/('test-'+group)
    jobs = holdout.schedule(roster, group)
    if (freeze['models'] != {k:batch.digest(v) for k,v in roster.items()} or
            batch.digest(jobs) != freeze['schedules'][group]):
        raise ValueError('wrong holdout schedule or model')
    rows = labels.records(folder,jobs)
    results = holdout.report(rows, group=group)
    if batch.digest(results) != batch.digest(batch.read(folder/'report.json')):
        raise ValueError('unreproduced results')
    gate = results.pop('gate', None)
    results['scope'] = 'primary' if group=='duel' else 'transfer only'
    if group=='duel':
        results['gate'] = gate or dict(eligible=False,issues=['incomplete test'])
    pairs = ('D-C','D-B','D2-C','C-C0')
    results['audit'] = {p:audit(rows,treatment=p.split('-')[0],baseline=p.split('-')[1])
                        for p in pairs}
    if not results['incomplete_seeds']:
        results['opponents'] = {p:rivals(jobs,rows,treatment=p.split('-')[0],baseline=p.split('-')[1])
                                for p in pairs}
    for contrast in results['comparisons'].values():
        for item in contrast.values():
            item['metrics'] = {k:m for k,m in item['metrics'].items() if k in progress.KEYS}
    return dict(schema='ab.eco.test.v1', group=group, freeze=freeze,
                sample=batch.read(folder/'summary.json'), results=results)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('study', choices=('duel','team','forecast','production','support'))
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.study in ('duel','team'):
        result = summarize_test(args.directory, args.study)
    else:
        study = {'production': production, 'forecast': forecast, 'support': support}
        result = study[args.study](args.directory)
    batch.save(args.output, result)
    print(args.study, batch.digest(result))
