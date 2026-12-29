"""Stage claims are possible only from complete, independently scheduled simulator pairs."""
from collections import Counter

from training.loop import archive, metrics
from training.loop.protocol import digest, fingerprint, recorded, require

from .plan import CASTLE, FLAGS, ROLES, SCHEMA, THRESHOLDS, protocol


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


def domain(p):
    """The only loadable head archives in this revision belong to the frozen castle study."""
    from pi_match import contract
    from joint_review.plan import registration
    from training.referee_data import schema

    joint = p['joint']
    require(set(joint['pins']) == {'pi', 'v', 'q', 'g'} and not joint['blocked_heads'],
            'four verified heads required')
    require(p['schema'] == SCHEMA and p['domain'] == CASTLE and p['promotion'] is False
            and p['roles'] == ROLES and digest(p['cases']) == digest(contract.target()['cases'])
            and p['reference'] == joint['reference'] == contract.REFERENCE
            and p['profile'] == joint['profile_order'] == contract.ORDERED_PROFILE
            and p['study'] == joint['study'] == contract.STUDY
            and p['simulator'] == joint['simulator'] == schema.PIN_V4 and p['engine'] == schema.V4.build
            and digest(joint) == digest(registration(**p['config']['heads'])), 'unregistered four-head domain')


def bound(p, heads):
    from .referee import Referee, preflight, registered
    domain(p)
    status, pins = p.get('heads', {}), p['joint']['pins']
    require(status.get('mode') == 'four-net' and status['pi'] == 'VERIFIED'
            and status['v'] == 'VISIBLE_ESTIMATE' and status['q'] == 'READ_ONLY'
            and status['g'] == 'POST_HOC_ONLY' and status['new_game_g'] == 'AWAITING_FRAMES'
            and status['reward_from_g'] is False and fingerprint(status['review'])
            and status['models'] == {k: v['model'] for k, v in pins.items()}
            and heads and len(heads) == 3 and all(heads), 'missing or blocked head')
    from training.loop.rich import StructuredScorer
    v, q, g = heads
    require(isinstance(v, StructuredScorer) and isinstance(q, StructuredScorer) and isinstance(g, Referee)
            and not any(h.net.training for h in heads)
            and v.sha256 == pins['v']['model'] and v.phases == {'value'}
            and q.sha256 == pins['q']['model'] and q.phases == {'q'}
            and g.key == pins['g']['model'] and g.report == pins['g']['report']
            and g.calibration == status['calibration'], 'unbound observer')
    g.check_inputs()
    # runtime.bind adds vocabulary only after observers have been bound. At the
    # evaluation entry this catches a known refusal even before parent replay.
    if 'vocabulary' in p:
        preflight(g.spec, registered(p), p['jobs']['test'], pending_candidate=True)
        require(g.calibration['status'] == 'PREFIX_ONLY', 'G prefix calibration blocked before dispatch')


def statistics(p, rows, candidate):
    """Threshold arithmetic only. It has no authority to issue an evaluation or a prior."""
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
    return dict(by_opponent=results, hold=holds)


def evaluate(p, root, candidate, *, actors=None, options=None, budget=None, heads=None, create=False):
    """No public route from summary rows to an independent report."""
    from . import collect, evidence, referee
    bound(p, heads)
    require(actors is not None and options and budget and not options['tasks'] and options['stream'] == 0
            and options['source'] == 'sim' and actors.entries['candidate']['controller']['sha256'] == candidate
            and set(actors.models) == {candidate} and isinstance(actors.models[candidate], evidence.Policy)
            and actors.models[candidate].phases == {'clone', 'ppo'} and actors.models[candidate].sha256 == candidate,
            'independent candidate pool required')
    original = protocol(p['config'])
    require(all(digest(p[k]) == digest(v) for k, v in original.items() if k not in ('warm', 'critic')),
            'independent schedule changed')
    require(digest(actors.entries) == digest(referee.registered(p, candidate))
            and actors.engine == p['engine'], 'G controller differs from registration')
    referee.preflight(heads[2].spec, actors.entries, p['jobs']['test'])
    require(heads[2].calibration['status'] == 'PREFIX_ONLY', 'G prefix calibration blocked before dispatch')
    rows, receipts = collect.collect(root, actors, p['jobs']['test'], options, budget, heads, create=create)
    stats = statistics(p, rows, candidate)
    models = dict(p['heads']['models'], pi=candidate)
    require(len(rows) == len(receipts) and all(
        r['summary'] == digest(s) and r['result'] == recorded(s, 2) and r['heads'] == models
        and all(fingerprint(r[k]) for k in ('advice', 'terminal', 'referee'))
        and r['g_status'] in ('POST_HOC_ONLY', 'BLOCKED') for r, s in zip(receipts, rows, strict=True)),
        'incomplete four-head evidence')
    unsupported = sum(r['g_status'] != 'POST_HOC_ONLY' for r in receipts)
    support = Counter()
    for r in receipts:
        support.update(r['g_support'])
    errors = {}
    for name in stats['by_opponent']:
        scored = [(s['job']['family'], r['g_losses']) for s, r in zip(rows, receipts, strict=True)
                  if s['job']['opponent'] == name and r['g_losses'] is not None and r['g_status'] == 'POST_HOC_ONLY']
        errors[name] = {k: metrics.paired([dict(family=f, candidate=v[k], baseline=0) for f, v in scored],
                                          draws=p['criteria']['draws'], seed=p['criteria']['seed'])
                        for k in ('brier', 'log_loss')} if scored else None
    status = 'held' if stats['hold'] else 'DIAGNOSTIC_ONLY'
    if unsupported:
        status = 'BLOCKED'
        stats['hold'].append('unsupported-new-game-g')
    if p['heads']['calibration']['status'] == 'BLOCKED':
        stats['hold'].append('prefix-g-calibration')
        status = 'BLOCKED'
    stats['hold'].extend(['new-domain-calibration-required', 'castle-diagnostic-only'])
    return dict(**FLAGS, schema=SCHEMA, stage=p['stage'], candidate=candidate, protocol=digest(p),
                results=digest(rows), receipts=digest(receipts), **stats, models=models, promotion=False,
                new_game_g=dict(unsupported=unsupported, evaluated=len(rows)-unsupported, reward=False,
                                support=dict(support), natural_by_opponent=errors),
                status=status)


def prior(root, expected, stage, current, *, paths=None):
    """Only a complete native verify can import a prior. Never take a candidate from a results table."""
    from pi_parallel.runner import Budget, Limits
    from pi_parallel.store import _locked
    from pi_ppo import __main__ as producer
    from . import runtime

    require(fingerprint(expected) and current.get('promotion') is True and current.get('domain') != CASTLE
            and paths and stage in ('official', 'teachers'), 'diagnostic or unbound prior')
    with _locked(root, 'prior-busy'):
        folder = root/'round'
        report = archive.read(folder/'evaluation.json.gz', expected)
        p = archive.read(root/'pi-ppo.json.gz', report['protocol'])
        require(p['stage'] == stage and p['promotion'] is True and p['domain'] == current['domain']
                and report['status'] == 'REVIEW_ONLY' and report['promotion'] is True and not report['hold']
                and all(digest(p[k]) == digest(current[k]) for k in
                        ('bot', 'engine', 'simulator', 'profile', 'reference', 'criteria', 'joint', 'reward',
                         'roles', 'heads', 'torch', 'cases'))
                and all(current['scripts'][k] == v for k, v in p['scripts'].items())
                and all(current['bindings'][k] == v for k, v in p['bindings'].items())
                and set(sum(p['seeds'].values(), [])).isdisjoint(sum(current['seeds'].values(), [])),
                'wrong prior stage, version or openings')
        producer._prepare(root, p, False)
        original = protocol(p['config'])
        require(original['stage'] == stage and original['promotion'] is True, 'unregistered promotion domain')
        local = dict(paths)
        if stage == 'teachers':
            require(p['config']['prior'] == current['config']['history'], 'unrelated history')
            local['prior'] = paths['history']
        ex = runtime.bind(original, local)
        require(digest(ex.p) == report['protocol'], 'prior input binding changed')
        budget = Budget(root, Limits(workers=p['workers']))
        budget.room(start=True)
        checked = ex.execute('verify', folder, budget, None)
        require(digest(checked) == expected, 'prior evidence does not reproduce evaluation')
        review = archive.read(folder/'dev/review.json.gz', checked['review'])
        fit = archive.read(folder/'fit.json.gz', review['fit'])
        model = archive.read(folder/'fit/final.json.gz', fit['checkpoint'])['model']
        require(model['reference'] == current['reference'] and model['phases'] == ['clone', 'ppo']
                and digest(model) == fit['candidate'] == review['candidate'] == checked['candidate'],
                'prior checkpoint identity mismatch')
        return model, p
