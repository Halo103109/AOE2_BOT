"""Post-game only. The referee never receives a policy or returns an action."""
from __future__ import annotations

from collections import Counter
from math import isclose, log

from continuity.source import equal
from training.loop import metrics, predict
from training.loop.protocol import OUTCOMES, digest, require
from training.referee_data import schema


def _artifact(root, pin, source):
    from referee_trends import checkpoints as cp
    from training.referee_value import store

    with cp.directory(root, reading=True) as (folder, count):
        require(count == len(cp.NAMES), 'incomplete G experiment')
        report = store.read(folder/cp.REPORT, pin['report'])
        protocol = store.read(folder/cp.PROTOCOL, report['run'])
        equal(protocol['source'], source, 'G reviewed evidence')
        # A complete journal is read-only. Never instantiate a zero-length journal (initializes a run).
        journal = cp.Journal(folder, count, protocol)
        checked = journal.completed(pin['report'])
        model = journal.models(checked['models_sha256'])['history']
    binding = model['binding']
    require(digest(model) == pin['model'] and model['schema'] == 'aoe2.referee.model.v1'
            and model['view'] == 'history' and model['architecture'] == 'shared'
            and model['spec']['names'] == list(schema.V4.names)
            and model['spec']['channels'] == list(schema.V4.channels)
            and binding['identity'] == dict(schema=cp.TRIAL) and binding['synthetic'] is False
            and binding['code'] == source['learner_code'] and binding['data'] == report['data']['train']
            and report['scores']['outcomes'] == list(OUTCOMES[:3]), 'wrong G role, layout or labels')
    return model, report


def forecasts(home, root, cache, plan):
    """Use only the original scheduled V4 cache. No new measurements or fitted transformations."""
    from referee_trends import audit, experiment, trial
    from training.referee_value import contract, evaluate, inputs, model

    p = plan['prefixes']
    approvals = dict(train=p['target'], dev=p['evaluate'], calibration=p['calibrate'])
    tickets = []
    review = audit.review(home, approvals, cache=cache, retained=tickets)
    ready = trial.prepare(review, tickets)
    require(review['study'] == plan['study'] and ready['status'] == 'EVIDENCE_READY', 'G evidence held')
    artifact, report = _artifact(root, plan['pins']['g'], ready['source'])
    identities = frozenset(t.match[k] for t in tickets for k in (*contract.UNIQUE, 'family', 'opening'))
    whole = experiment._load('dev', review, tickets, identities)
    status, _ = inputs.support(artifact['spec'], whole, 'history')
    keep = [s != inputs.REFUSED and y >= 0 for s, y in zip(status, whole.target, strict=True)]
    dev = whole.take(keep)
    require(contract.content_id(dev) == report['data']['dev'], 'G dev frame or label mismatch')
    encoded = inputs.encode(artifact['spec'], dev, 'history')
    logits = model.logits(model.restore(artifact), encoded, device='cpu')
    probs = evaluate.probabilities(logits, artifact['temperature'])
    scores = report['scores']['metrics']['history']['families']
    errors = {}
    for name, values in evaluate.losses(probs, dev.target).items():
        by_family = evaluate.by_family(values, dev.meta)
        require(by_family.keys() == scores[name].keys()
                and all(isclose(v, scores[name][k], rel_tol=1.e-4, abs_tol=1.e-5)
                        for k, v in by_family.items()), 'G error differs from report')
        errors[name] = evaluate.interval(by_family)
    for source in {t.inputs for t in tickets}:
        source.check()
    rows = [dict(r, probs=p, target=OUTCOMES[int(y)])
            for r, p, y in zip(dev.meta, probs.tolist(), dev.target, strict=True)]
    return rows, dict(scheduled=len(whole), supported_natural=len(rows), support=Counter(status),
                      unresolved=int((whole.target < 0).sum()), errors=errors)


def _loss(p, target):
    i = OUTCOMES.index(target)
    return dict(brier=sum((a-int(k == i))**2 for k, a in enumerate(p)),
                log_loss=-log(max(p[i], 1.e-12)))


def compare(visible, forecasts):
    """Matched natural errors only. Never assign V's unresolved mass to a win, draw or loss."""
    index = {(r['match'], r['tick'], r['seat']): r for r in visible}
    require(len(index) == len(visible), 'duplicate seat decision')
    parents = {r['match']: (r['family'], r['hz'], r['target']) for r in visible if r['seat'] == 1}
    seen, matched = set(), []
    missing = Counter()
    for row in forecasts:
        match, tick = row['match'], row['tick']
        require((match, tick) not in seen and all(type(k) is int for k in row['sides'])
                and sorted(row['sides']) == [1, 2] and type(tick) is int and tick >= 0
                and row['split'] == 'dev' and row['target'] in OUTCOMES[:3]
                and predict.valid_probabilities(row['probs'], 3), 'invalid G forecast')
        seen.add((match, tick))
        # Reference measures seat 1 in both mirrors. G player order is explicit per frame.
        first = row['sides'][0] == 1
        target = row['target'] if first else OUTCOMES[2-OUTCOMES.index(row['target'])]
        require(parents.get(match) == (row['family'], row['hz'], target), 'different G and V parent')
        seat = index.get((match, tick, 1))
        if seat is None:
            missing['no_exact_tick'] += 1
            continue
        if seat['v'] is None or sum(seat['v'][:3]) == 0:
            missing['no_conditional_v'] += 1
            continue
        v = [a/sum(seat['v'][:3]) for a in seat['v'][:3]]
        g = row['probs'] if first else row['probs'][::-1]
        matched.append((seat, _loss(g, target), _loss(v, target)))
    counts = Counter(s['match'] for s, _, _ in matched)
    pairs = {k: metrics.paired([dict(family=s['family'], weight=1/counts[s['match']],
                                     candidate=g[k], baseline=v[k]) for s, g, v in matched])
             for k in ('brier', 'log_loss')} if matched else None
    return dict(matched=len(matched), missing=missing, g_minus_conditional_v=pairs)
