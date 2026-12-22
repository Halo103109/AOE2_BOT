"""Verify a returned GPU selection before revealing any test outcomes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from tools import (net_branch_gain, net_branch_stump as stump, net_branch_support,
                   net_decode, net_fork_data as source, net_fork_guard, net_fork_job as job,
                   net_fork_losses, net_fork_scope, net_fork_stability, net_fork_strata,
                   net_fork_xs, net_league as lab)
from tools.net_retreat_data import snapshot
from training.net_fork_panel import compact, selection, unpack

METHODS = ('mse', 'huber', 'weighted-sign', 'expected-return')
TRIALS = [[m, s] for m in METHODS for s in (17, 41, 73)]
FILES = ('model.json', 'summary.json', 'candidates.json', 'smoke.json', 'checkpoint.pt')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _exact(model):
    script = net_fork_xs.render(model)
    parsed = net_fork_xs.decode(script)
    require(parsed == model and len(model['w1']) == 16, 'XS round trip or model width changed')
    require(not any(model['b2'][:2]) and not any(any(row) for row in model['w2'][:2]),
            'nonzero reserved outputs')
    return parsed


def _choose(model, x):
    y = net_decode.score(model, x)
    return y[3] > y[2]


def _valid_key(model, rows):
    sizes = Counter(r['group'] for r in rows)
    score = diff = changes = 0
    for r in rows:
        w = 12//sizes[r['group']]
        act = _choose(model, r['x'])
        score -= w * int(r['gain']*2) * (act - r['rule'])
        diff += w * (act != r['rule'])
        changes += w * act
    return score, diff, changes


def neutral_columns(train, candidates):
    """Reject random initialization surviving on a channel absent from every training view."""
    if not train or not candidates:
        raise ValueError('empty training sample or candidate panel')
    zeros = [i for i in range(12) if all(r['x'][i] == 0 for r in train)]
    for model in candidates:
        require(all(unit[j] == 0 for unit in model['w1'] for j in zeros),
                'non-neutral weight on an unobserved feature')
    return zeros


def verify_candidates(report, candidates, winner, valid, task, digest):
    ident = ['ab.fork.fit.v1', task, digest, TRIALS, 16, 128, 800, 200.]
    require(report['id'] == ident and report['job'] == task and report['step'] == 800
            and len(report['candidates']) == len(candidates) == len(TRIALS),
            'study identity, step or candidate count mismatch')
    history = report['history']
    require([r['step'] for r in history] == list(range(100, 801, 100)), 'incomplete history')
    for h in history:
        require(len(h['loss']) == len(h['validation']) == len(TRIALS)
                and all(math.isfinite(x) for x in h['loss'])
                and all(len(y) == 3 and all(type(x) is int for x in y) for y in h['validation']),
                'missing or invalid checkpoint metrics')
    check = unpack(compact(valid, 'valid'), 'valid')
    ranking = []
    for i, (method, seed) in enumerate(TRIALS):
        item = report['candidates'][i]
        model = _exact(candidates[i])
        key = _valid_key(model, valid)
        best = min((v['validation'][i], v['step']) for v in history)
        require((item['method'], item['seed']) == (method, seed)
                and selection(model, check) == key and list(key) == item['key']
                and (item['key'], item['step']) == best
                and item['gain_vs_rule'] == -key[0]/(24*check['groups'])
                and type(item['flips']) is int and 0 <= item['flips'] <= len(valid),
                'validation mismatch')
        ranking.append(key)
    pick = min(range(len(ranking)), key=ranking.__getitem__)
    require(report['selected'] == report['candidates'][pick] and winner == candidates[pick],
            'selected candidate changed')


def _load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=lab.net_team_payoff._unique)


def freeze(plan):
    """Receipt commits to one model and all sources before loading the test split."""
    folder = plan.parent.parent/'training'/job.STUDY
    rows, meta = source.read(plan)
    manifest = _load(folder/'sources.json')
    for split in job.SPLITS:
        raw = compact([r for r in rows if r['split'] == split], split)
        require((folder/(split+'.bin')).read_bytes() == raw, 'input rows changed')
    task, notebook = job.notebook(folder)
    digest = job.checksum(job.panels(folder))
    require(manifest['job'] == task and manifest['sources'] == meta
            and manifest['digest'] == digest and _load(folder/'net_075.ipynb') == notebook,
            'unexpected training inputs')
    model, result, candidates, smoke = [_load(folder/name) for name in FILES[:4]]
    require((folder/FILES[-1]).stat().st_size > 0 and smoke['resume_exact'] is True
            and smoke['trials'] == 12 and smoke['compared_steps'] == 40 and smoke['job'] == task
            and result['environment']['gpu'] and result['environment']['cuda'], 'missing GPU receipt')
    train = [r for r in rows if r['split'] == 'train']
    valid = [r for r in rows if r['split'] == 'valid']
    verify_candidates(result, candidates, model, valid, task, digest)
    zeros = neutral_columns(train, candidates)
    receipt = dict(schema='ab.fork.selection.v1', job=task, input=meta, selected=result['selected'],
                   neutral_features=[source.net_fork_batch.FIELDS[i] for i in zeros],
                   environment=result['environment'], smoke=smoke, threshold=stump.fit(train),
                   files={n: sha256((folder/n).read_bytes()).hexdigest() for n in FILES},
                   xs_sha256=sha256(net_fork_xs.render(model).encode()).hexdigest())
    snapshot(folder/'frozen.json', lab.encode(receipt))
    return receipt, rows, model


def comparison(rows, model, threshold):
    names = ('never', 'always', 'rule', 'net', 'stump')
    trials = []
    for r in rows:
        base = dict(never=False, always=True, rule=r['rule'], net=r['net'],
                    stump=stump.take(threshold, r['x']))
        trials.append(dict(r, take=_choose(model, r['x']), controls=base))
    result = net_branch_gain.summarize(trials)
    contrasts = {}
    for k in names:
        data = [dict(r, base=r['controls'][k]) for r in trials]
        delta = [dict(group=r['group'], take=True,
                      gain=(r['take']-r['base'])*r['gain']) for r in data]
        contrasts[k] = dict(net_branch_gain.summarize(delta)['vs_never'],
                            changes=sum(r['base'] for r in data),
                            economy=net_fork_guard.summarize(data))
    result.update(contrasts=contrasts, strata=net_fork_strata.summarize(
        [dict(r, base=r['rule']) for r in trials]))
    return result


def diagnostics(rows, model, peers):
    """Fixed secondary checks. Peers vote only, with no selection by holdout value."""
    require(len(peers) == 3 and model in peers, 'missing same-method initializations')
    trials, votes = [], []
    for row in rows:
        decisions = [_choose(peer, row['x']) for peer in peers]
        votes.append(decisions)
        trials.append(dict(row, **row['parts'], take=_choose(model, row['x']), base=row['rule']))
    losses = net_fork_losses.summarize(trials)
    scope = net_fork_scope.summarize(trials)
    require(math.isclose(losses['exchange'], scope['total']['mean'], abs_tol=1.e-8),
            'inconsistent exchange decomposition')
    return dict(scope=scope, losses=losses, stability=net_fork_stability.summarize(
        votes, [r['group'] for r in rows]))


def passes(results):
    """Exploratory screen only. Require a benefit over all controls in each mode."""
    if set(results) != set(source.MODES):
        return False
    for study in results.values():
        if set(study['contrasts']) != {'never','always','rule','net','stump'}:
            return False
        for d in study['contrasts'].values():
            if not d['ci95'] or not math.isfinite(d['ci95'][0]) or d['ci95'][0] <= 0:
                return False
        guard = study['contrasts']['rule']['economy']
        if guard['villagers']['mean'] < 0 or guard['produced_villagers']['mean'] < 0:
            return False
    return True


def evaluate(plan):
    folder = plan.parent.parent/'training'/job.STUDY
    require((folder/'frozen.json').is_file(), 'first freeze the development-only selection')
    receipt, dev, model = freeze(plan)
    peers = [v for (method, seed), v in zip(TRIALS, _load(folder/'candidates.json'), strict=True)
             if method == receipt['selected']['method']]
    test, meta = source.read(plan, splits=('test',))
    modes = {}
    for mode in source.MODES:
        subset = [r for r in test if r['mode'] == mode]
        if subset:
            result = comparison(subset, model, receipt['threshold'])
            result['diagnostics'] = diagnostics(subset, model, peers)
            require(result['diagnostics']['scope']['total']['ci95'] ==
                    result['contrasts']['rule']['ci95'], 'scope decomposition changed intervals')
            modes[mode] = result
    return dict(schema='ab.fork.assessment.v1', receipt=receipt, holdout=meta, modes=modes,
                support=net_branch_support.summarize(dev+test),
                passed_for_simulation_check=passes(modes), authority='none',
                scope='one-order conditional exchange, not an outcome or policy win rate')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan', type=Path)
    p.add_argument('--freeze', action='store_true')
    args = p.parse_args()
    print(json.dumps(freeze(args.plan)[0] if args.freeze else evaluate(args.plan),
                     indent=2, sort_keys=True, allow_nan=False))
