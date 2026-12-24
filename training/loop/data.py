"""Turn audited simulator episodes into task-specific, family-weighted examples.

Only x or structured state and the mask enter the networks. Other fields are labels, behavior
probabilities, grouping keys or provenance. Never infer a win from stock,
points, an engine error or the amount of time the game has run.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import fmean

from .actions import ACTIONS_ID
from . import comparison, identity
from .branches import attempt_record, audit_claims, audit_gap, consistent, intervention_audit, paired_labels
from .observation import FIELDS, HISTORY
from .predict import N, STATE, vector
from .protocol import NATURAL, OUTCOMES, digest, fingerprint, require
from .rewards import REWARD, gae, terminal
from . import representation
from .splits import PARTITIONS, check

SCHEMA = 'ab.loop.dataset.v3'
TASKS = ('clone', 'value', 'q', 'ppo')
BASE = ('tick', 'seat', 'x', 'state', 'mask', 'seed', 'family', 'split', 'match', 'source')


def _features(r):
    vector(r['x'], STATE)
    require(all(-1. <= v <= 4. for v in r['x']) and r['x'][-1] == 1., 'unscaled observation')
    mask = r['mask']
    representation.validate(r['state'], mask)
    require(isinstance(mask, list) and len(mask) >= N and all(type(b) is bool for b in mask)
            and mask[0], 'invalid observation mask')
    require(type(r['seat']) is int and r['seat'] > 0 and type(r['tick']) is int and r['tick'] >= 0,
            'invalid seat or clock')


def _legal(row, name):
    k = row[name]
    require(type(k) is int and 0 <= k < len(row['mask']) and row['mask'][k], 'illegal label')


def episode(run, seat, task, *, behavior=None, imitation='rule', lam=.95, gamma=1.):
    """One seat's complete trajectory, including its separate censoring audit.

    gamma is a discount per game minute. At 1, waiting cannot improve an
    eventual loss. Only terminal outcomes carry extrinsic reward.
    """
    require(task in ('clone', 'value', 'ppo') and run.session.done and not run.error
            and not run.intervened, 'need a complete unintervened trajectory')
    require(0 < gamma <= 1 and 0 <= lam <= 1, 'invalid discount')
    cfg = run.players[seat]
    label = run.label(seat)
    rows = [r for r in run.decisions if r['seat'] == seat]
    require(rows and all(not r['forced'] and r['counter'] == i and r['match'] == run.match
                         for i, r in enumerate(rows)), 'missing decisions')
    audit = dict(match=run.match, seat=seat, family=run.family, seed=run.seed, split=run.partition,
                 source=run.source, target=label, ending=run.ending, count=len(rows),
                 continuation=identity.match(run._header()), stop=run.session.tick,
                 receipt=run.snapshot()['sha256'], controller=digest(cfg))
    if task == 'clone':
        require(imitation in ('rule', 'executed'), 'unknown imitation source')
        require(imitation != 'executed' or cfg['kind'] in ('fixed', 'network'),
                'raw engine orders are not an expert menu action')
        audit['teacher'] = digest(cfg) if imitation == 'executed' else 'visible-rule-v1'
    if task == 'ppo':
        require(fingerprint(behavior) and cfg['kind'] == 'network' and cfg.get('sample') is True
                and cfg['sha256'] == behavior, 'need sampled on-policy decisions')
        audits = [r['outputs'] for r in rows]
        for r, z in zip(rows, audits, strict=True):
            a = r['action']
            require(z is not None and r['suggested'] == a and r['behavior'] == behavior
                    and r['permission'] == 'accepted' and r['probability'] > 0
                    and isclose(r['probability'], z['pi'][a], abs_tol=1e-8), 'changed behavior')
        audit.update(behavior=behavior, reward=REWARD, lam=lam, gamma=gamma)
        if label == 'unresolved':
            return [], audit
        ends = [r['tick'] for r in rows[1:]] + [run.session.tick]
        times = [(b-r['tick'])/r['hz'] for r, b in zip(rows, ends, strict=True)]
        require(all(v > 0 for v in times), 'non-positive decision interval')
        discounts = [gamma**(v/60.) for v in times]
        rewards = [0.] * (len(rows)-1) + [2*terminal(label)-1]
        values = [out['critic'] for out in audits]
        adv, target = gae(rewards, values+[0.], discounts, lam=lam)
    samples = []
    for i, row in enumerate(rows):
        sample = {k: row[k] for k in BASE}
        sample.update(id=row['id'], target=label)
        if task == 'clone':
            sample.update(expert=row['expert'] if imitation == 'rule' else row['action'],
                          teacher=audit['teacher'])
        if task == 'ppo':
            sample.update(action=row['action'], probability=row['probability'], behavior=behavior,
                          distribution=list(row['outputs']['pi']),
                          value=values[i], advantage=adv[i], reward=rewards[i],
                          elapsed=times[i], **{'return': target[i]})
        samples.append(sample)
    return samples, audit


def _ended(audit, for_fit):
    """The label of a whole trajectory has to follow from its recorded cause.

    Data from before the cause was recorded stays readable. It cannot enter a fit, and a
    study cannot load it either, because its results lack the cause as well.
    """
    if 'ending' not in audit:
        return not for_fit
    return (audit['target'] != 'unresolved') == (audit['ending'] in NATURAL)


def _group(r, task):
    return (r['start'] if task == 'q' else r['match'], r['seat'])


def _weights(rows, task):
    # Equal mass per opening, then equal mass per recorded seat trajectory
    # (or per intervention start), then equal weight per point inside it.
    per = defaultdict(set)
    count = Counter()
    for r in rows:
        key = _group(r, task)
        per[r['family']].add(key)
        count[key] += 1
    return [len(rows)/(len(per)*len(per[r['family']])*count[_group(r, task)]) for r in rows]


def dataset(task, *, episodes, reference, salt, engine, split, behavior=None):
    """Build a single immutable partition. Censored runs remain in the manifest."""
    require(fingerprint(reference) and fingerprint(engine), 'unversioned reference or engine')
    require(task in TASKS and split in PARTITIONS, 'unknown task or partition')
    rows, audits = [], []
    if task == 'q':
        for group in episodes:
            group = list(group)
            labels, reports = paired_labels(group)
            require(len(reports) == 1, 'expected one intervention point')
            audits.append(intervention_audit(group, reports[0]))
            if labels:
                siblings = [v['action'] for v in labels]
                mean = fmean(v['score'] for v in labels)
                rows.extend(dict(r, id=r['decision'], siblings=siblings,
                                 relative_score=r['score']-mean) for r in labels)
    else:
        for batch, audit in episodes:
            rows.extend(dict(r) for r in batch)
            audits.append(dict(audit))
    for row, w in zip(rows, _weights(rows, task), strict=True):
        row['weight'] = w
    result = dict(schema=SCHEMA, task=task, reference=reference, salt=salt, engine=engine,
                  split=split, actions=ACTIONS_ID, features=digest([FIELDS, HISTORY, representation.SCHEMA_ID]),
                  behavior=behavior, rows=rows, audits=audits)
    validate(result)
    return result


def _policy_targets(batch, audit, behavior):
    require(audit['reward'] == REWARD and audit['behavior'] == behavior
            and 0 < audit['gamma'] <= 1 and 0 <= audit['lam'] <= 1, 'stale reward or policy')
    if audit['target'] == 'unresolved':
        require(not batch, 'censored policy reward')
        return
    rows = sorted(batch, key=lambda r: r['tick'])
    for r in rows:
        require(r['behavior'] == behavior and 0 < r['probability'] <= 1 and r['elapsed'] > 0
                and isfinite(r['elapsed']), 'invalid behavior data')
        p = r['distribution']
        require(len(p) == len(r['mask']) and all(isfinite(v) and 0. <= v <= 1. and (ok or v == 0)
                for v, ok in zip(p, r['mask'], strict=True)) and abs(sum(p)-1.) <= 1e-5
                and isclose(p[r['action']], r['probability'], abs_tol=1e-8), 'invalid behavior distribution')
    rewards = [0.]*(len(rows)-1)+[2*terminal(audit['target'])-1]
    discounts = [audit['gamma']**(r['elapsed']/60.) for r in rows]
    adv, ret = gae(rewards, [r['value'] for r in rows]+[0.], discounts, lam=audit['lam'])
    for r, delta, target, score in zip(rows, adv, ret, rewards, strict=True):
        require(r['reward'] == score and isclose(delta, r['advantage'], abs_tol=1e-7)
                and isclose(target, r['return'], abs_tol=1e-7), 'PPO targets changed')


def _check_branches(a, batch):
    """Censor a whole intervention, never drop the evidence for its other arms.

    The audit keeps every attempt. Only arms with an executed difference have rows.
    An older audit has no comparison. Its rows stay readable and never support a fit.
    """
    trials = a['attempts']
    if 'comparison' in a:
        trials = [t for t in trials if t['action'] in a['comparison']['actions']]
    elif a['censored']:
        trials = []
    require(len(batch) == len(trials), 'missing sibling')
    if batch:
        paired_labels(batch)
        mean = fmean(r['score'] for r in batch)
        choices = [r['action'] for r in batch]
        require(all(r['siblings'] == choices and r['relative_score'] == r['score']-mean
                    for r in batch), 'altered within-start comparison')
        first = batch[0]
        require(first['parent'] == a['match'] and first['continuation'] == a['continuation']
                and first['tick'] == a['tick'] and first['state']['choices'] == a['legal']
                and trials == [attempt_record(r) for r in batch], 'branch outcome mismatch')


def _one_ending(audits):
    """Compare all recorded trials, censored groups and other starts included."""
    consistent([t for a in audits for t in audit_claims(a)])


def validate(data, *, for_fit=False):
    from .shards import DiskData
    if isinstance(data, DiskData):
        stats = data.validate(for_fit=for_fit)
        if data['task'] == 'q':
            _one_ending(data['audits'])
        return stats
    task, rows, split, audits = data['task'], data['rows'], data['split'], data['audits']
    require(data['schema'] == SCHEMA and data['actions'] == ACTIONS_ID
            and data['features'] == digest([FIELDS, HISTORY, representation.SCHEMA_ID]) and fingerprint(data['reference'])
            and fingerprint(data['engine']) and task in TASKS and split in PARTITIONS,
            'incompatible dataset')
    require((fingerprint(data['behavior']) if task == 'ppo' else data['behavior'] is None),
            'wrong behavior ID')
    if for_fit:
        require(split == 'train' and rows, 'fit requires nonempty training partition')
    if task == 'q':
        for a in audits:
            reason = audit_gap(a, split=split, salt=data['salt'])
            require(reason is None, 'invalid intervention evidence/'+str(reason))
        require(all(isinstance(r, dict) and fingerprint(r.get('start')) for r in rows),
                'invalid intervention evidence/no-identity')
    manifest = audits+rows
    stats = check(manifest, salt=data['salt'])
    require(all(row['split'] == split for row in manifest), 'mixed partitions')
    expected = 'sim-branch' if task == 'q' else 'sim'
    sources = {r['source'] for r in manifest}
    require(sources == {expected} or (not for_fit and sources == {'synthetic'}), 'wrong source')
    require(len({r['id'] for r in rows}) == len(rows), 'duplicate samples')
    groups = defaultdict(list)
    for r, w in zip(rows, _weights(rows, task), strict=True):
        _features(r)
        require(r['target'] in OUTCOMES and r['weight'] == w, 'wrong label or sample weight')
        if task in ('clone', 'ppo', 'q'):
            _legal(r, 'expert' if task == 'clone' else 'action')
        groups[_group(r, task)].append(r)
    seen = set()
    for a in audits:
        key = _group(a, task)
        require(key not in seen and a['count'] > 0, 'duplicate or empty audit')
        seen.add(key)
        batch = groups.pop(key, [])
        require(all(all(r[k] == a[k] for k in ('source', 'seed', 'family', 'split')) for r in batch),
                'trajectory provenance mismatch')
        if task == 'q':
            _check_branches(a, batch)
        else:
            require(_ended(a, for_fit), 'terminal cause missing or against the label')
            n = 0 if task == 'ppo' and a['target'] == 'unresolved' else a['count']
            require(a['target'] in OUTCOMES and len(batch) == len({r['tick'] for r in batch}) == n
                    and all(r['target'] == a['target'] and r['tick'] < a['stop'] for r in batch),
                    'trajectory outcome mismatch')
            if task == 'ppo':
                _policy_targets(batch, a, data['behavior'])
            if task == 'clone':
                require(all(r['teacher'] == a['teacher'] for r in batch), 'changed teacher')
    require(audits and not groups, 'missing audit')
    if task == 'q':
        _one_ending(audits)
    if task == 'ppo':
        require(len({(a['gamma'], a['lam']) for a in audits}) == 1, 'mixed discount settings')
    # Use the same training-support definition as DiskData: only openings
    # with actual rows have weight. Q/PPO censored-only families remain in the
    # attempted manifest, not in the independent labeled-family gate. Clone
    # and V already retain their unresolved-game rows.
    return dict(families=len({r['family'] for r in rows}), attempted_families=stats['families'],
                episodes=len(audits), samples=len(rows), source=next(iter(sources)),
                censored=sum(bool(a.get('censored', a.get('target') == 'unresolved')) for a in audits),
                **(comparison.counts(audits) if task == 'q' else {}))


def compatible(*datasets):
    """Enforce disjoint family assignment across shards, tasks and mirrors."""
    require(datasets, 'empty collection')
    keys = ('reference', 'engine', 'salt')
    require(len({tuple(d[k] for k in keys) for d in datasets}) == 1, 'reference conditions changed')
    for data in datasets:
        validate(data)
    # A complete session identity cannot acquire a different result or become
    # a second independent opening just by being put in another dataset.
    _one_ending(a for d in datasets if d['task'] == 'q' for a in d['audits'])
    return check([a for d in datasets for a in d['audits']], salt=datasets[0]['salt'])
