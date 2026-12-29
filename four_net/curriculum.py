"""Stage claims are possible only from complete, independently scheduled simulator pairs."""
from collections import Counter

from training.loop import archive, metrics
from training.loop.protocol import digest, fingerprint, recorded, require

from .plan import FLAGS, SCHEMA, THRESHOLDS, protocol


def counts(rows):
    totals = Counter(dict.fromkeys(('win', 'loss', 'draw', 'timeout', 'failure'), 0))
    for s in rows:
        if s['status'] == 'failure':
            totals['failure'] += 1
            continue
        result = recorded(s, s['job']['seat'])
        require(result == s['subject']['target'], 'label disagrees with ending')
        totals['timeout' if result == 'unresolved' else result] += 1
    return dict(totals)


def evaluate(p, rows, candidate):
    jobs = p['jobs']['test']
    require(not p['missing_hosts'] and fingerprint(candidate) and candidate != p['warm'] and len(rows) == len(jobs)
            and [digest(j) for j in jobs] == [digest(s['job']) for s in rows], 'wrong candidate or slate')
    expected = dict(p['bindings'])
    if p['stage'] == 'self':
        expected['history'] = p['history_model']
    require(set(expected) == {j['opponent'] for j in jobs} and all(map(fingerprint, expected.values()))
            and len(expected) == len(set(expected.values()))
            and candidate not in expected.values(), 'unbound opponent')
    results, holds = {}, []
    for name in sorted({j['opponent'] for j in jobs}):
        games = [s for s in rows if s['job']['opponent'] == name]
        sides = set()
        samples = []
        for s in games:
            j = s['job']
            require(j['split'] == 'test' and j['stage'] == 'independent' and j['subject'] == 'candidate'
                    and j['seat'] == 2 and j['against'] == 1 and s['source'] == 'sim'
                    and s['engine'] == p['engine'] and s['actor'] == candidate
                    and s['opponent_id'] == expected[name], 'not a frozen independent duel')
            sides.add((j['seed'], j['reverse']))
            samples.append(dict(family=j['family'], candidate=int(s['status'] != 'failure'
                                and recorded(s, 2) == 'win'), baseline=0))
        require(sides == {(seed, rev) for seed in p['seeds']['test'] for rev in (False, True)}
                and len(sides) == len(samples), 'incomplete mirror pairs')
        stats = metrics.paired(samples, draws=p['criteria']['draws'], seed=p['criteria']['seed'])
        total = counts(games)
        threshold = THRESHOLDS.get(name)
        reasons = []
        if stats['families'] < p['criteria']['min_families']:
            reasons.append('small-sample')
        if total['failure']:
            reasons.append('execution-failure')
        if threshold and 100*total['win'] <= threshold*len(games):
            reasons.append('threshold')
        results[name] = dict(counts=total, games=len(games), families=stats['families'],
                             win_rate=stats['delta'], ci95=[stats['low'], stats['high']],
                             strict_percent=threshold, hold=reasons)
        holds.extend(name+'/'+r for r in reasons)
    return dict(**FLAGS, schema=SCHEMA, stage=p['stage'], candidate=candidate, protocol=digest(p),
                results=digest(rows), by_opponent=results, hold=holds,
                status='held' if holds else 'REVIEW_ONLY')


def prior(root, expected, stage, current):
    """Import an independently pinned earlier evaluation and its exact actor, never optimizer or rows."""
    report = archive.read(root/'evaluation.json.gz', expected)
    p = archive.read(root/'pi-ppo.json.gz', report['protocol'])
    original = protocol(p['config'])
    require(all(digest(p[k]) == digest(v) for k, v in original.items() if k not in ('warm', 'critic')),
            'prior schedule or registration changed')
    require(p['schema'] == SCHEMA and p['stage'] == stage and not p['missing_hosts']
            and all(digest(p[k]) == digest(current[k]) for k in
                    ('bot', 'engine', 'simulator', 'profile', 'reference', 'criteria', 'joint', 'reward'))
            and all(current['scripts'][k] == v for k, v in p['scripts'].items())
            and all(current['bindings'][k] == v for k, v in p['bindings'].items())
            and set(sum(p['seeds'].values(), [])).isdisjoint(sum(current['seeds'].values(), [])),
            'wrong prior stage, version or openings')
    rows = archive.read(root/'test/results.json.gz', report['results'])
    result = evaluate(p, rows, report['candidate'])
    require(result['status'] == 'REVIEW_ONLY' and all(result[k] == report[k] for k in result),
            'prior independent criteria not met')
    review = archive.read(root/'dev/review.json.gz', report['review'])
    fit = archive.read(root/'fit.json.gz', review['fit'])
    state = archive.read(root/'fit/final.json.gz', fit['checkpoint'])
    model = state['model']
    require(review['protocol'] == report['protocol'] and not review['hold'] and not fit['hold']
            and fit['behavior'] == p['warm'] == state['plan']['initial'] and state['finished']
            and not state['kl_stop'] and state['plan']['phase'] == 'ppo'
            and model['reference'] == current['reference'] and model['phases'] == ['clone', 'ppo']
            and digest(model) == fit['candidate'] == review['candidate'] == report['candidate'],
            'prior checkpoint identity mismatch')
    return model, p
