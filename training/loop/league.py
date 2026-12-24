"""Precommitted paired league. No rankings or releases from incomplete fixtures."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from math import isfinite
from statistics import fmean

from . import siege
from .games import schedule
from .metrics import paired, tournament
from .protocol import digest, fingerprint, recorded, require
from .rewards import audit, bounds, REWARD

QUALIFICATION = 'ab.loop.qualify.v2'


@dataclass(frozen=True)
class Limits:
    min_families: int = 32
    min_cases: int = 4
    max_timeout: float = .1
    max_regression: float = .05
    min_gain: float = 0.
    min_income_ratio: float = .95
    max_workers_lost: float = 2.
    qualification: float = .5
    draws: int = 2000

    def __post_init__(self):
        require(type(self.min_families) is int and self.min_families >= 2
                and type(self.min_cases) is int and self.min_cases >= 1
                and type(self.draws) is int and self.draws >= 100
                and all(isfinite(v) for v in asdict(self).values()) and 0 <= self.max_timeout < 1
                and 0 <= self.max_regression < 1 and 0 <= self.min_gain < 1
                and 0 < self.min_income_ratio <= 1 and self.max_workers_lost >= 0
                and .5 <= self.qualification <= 1, 'invalid league thresholds')


def slate(cases, seeds, *, salt, split, contenders, common, challenges):
    """One opponent pool, then mutual play, then challenge. Fixed teammates rotate."""
    require(split in ('dev', 'test') and len(contenders) >= 2, 'invalid evaluation stage')
    require(not set(common) & set(challenges), 'overlapping opponent tiers')
    yield from schedule(cases, seeds, contenders, common, salt=salt, split=split, stage='common')
    for left, right in combinations(contenders, 2):
        yield from schedule(cases, seeds, [left], [right], salt=salt, split=split, stage='mutual')
    yield from schedule(cases, seeds, contenders, challenges, salt=salt, split=split, stage='challenge')


def verify(pool, jobs, summaries):
    require(jobs and len(jobs) == len(summaries), 'missing games')
    expected = {digest(job) for job in jobs}
    require(len(expected) == len(jobs), 'duplicated scheduled game')
    matches = set()
    for s in summaries:
        job = s['job']
        key = digest(job)
        require(key in expected and s['pool'] == pool.identity and s['engine'] == pool.engine
                and fingerprint(s['match']) and fingerprint(s['evidence']) and fingerprint(s['hash'])
                and s['match'] not in matches, 'extra, duplicate or mismatched game')
        for seat, role in ((job['seat'], 'subject'), (job['against'], 'opponent')):
            require(s[role]['target'] == recorded(s, seat), 'inconsistent winner')
        require(not (s['subject']['target'] == s['opponent']['target'] == 'win'), 'allied competitors')
        matches.add(s['match'])
        expected.remove(key)
    require(len({s['source'] for s in summaries}) == 1, 'mixed simulator sources')


def _rate(group, draws):
    rows = [dict(family=s['job']['family'], candidate=bounds(s['subject']['target'])[0],
                 baseline=0.) for s in group]
    return paired(rows, draws=draws)


def _strong(record, limits):
    """The only strength rule. Review reapplies it instead of trusting a stored flag."""
    score = record['score']
    return (record['source'] == 'sim' and score['families'] >= limits.min_families
            and score['low'] >= limits.qualification and record['unresolved'] <= limits.max_timeout
            and record['produced'] >= 1-limits.max_timeout)


def qualify(pool, jobs, summaries, limits):
    """Measure strength on development openings only, by scope and against each anchor.

    The anchors come from the schedule, so a weak or missing pairing stays visible.
    """
    verify(pool, jobs, summaries)
    groups, records = defaultdict(list), []
    for s in summaries:
        j = s['job']
        require(j['split'] == 'dev' and j['stage'] == 'qualification', 'invalid qualification game')
        require(pool.policy_id(j['subject']) != pool.policy_id(j['opponent']), 'self qualification')
        groups[j['subject'], j['case']['name'], j['opponent']].append(s)
    for (name, case, anchor), group in sorted(groups.items()):
        pairs = defaultdict(set)
        for s in group:
            j = s['job']
            pairs[j['family'], j['seat']].add(j['reverse'])
        require(all(v == {False, True} for v in pairs.values()), 'missing mirror')
        metric = _rate(group, limits.draws)
        unresolved = fmean(s['subject']['target'] == 'unresolved' for s in group)
        active = fmean(s['subject']['military'] > 0 for s in group)
        record = dict(name=name, policy=pool.policy_id(name), origin=pool.entries[name]['origin'],
                      case=case, setting=digest(group[0]['job']['case']), source=group[0]['source'],
                      anchor=anchor, anchor_policy=pool.policy_id(anchor),
                      score=metric, unresolved=unresolved, produced=active)
        records.append(dict(record, strong=_strong(record, limits)))
    return dict(schema=QUALIFICATION, engine=pool.engine, limits=asdict(limits), records=records,
                anchors={n: pool.policy_id(n) for n in sorted({j['opponent'] for j in jobs})},
                schedule=digest(jobs), results=digest(summaries),
                families=sorted({s['job']['family'] for s in summaries}))


def verify_qualification(pool, jobs, summaries, evidence, limits):
    """Recompute stored evidence from its games. Return it only when nothing differs.

    Use the pool and the schedule of the qualification stage. A league pool has
    more entries and another identity.
    """
    expected = qualify(pool, jobs, summaries, limits)
    # The digest also separates values Python calls equal, such as True and 1.
    require(evidence == expected and digest(evidence) == digest(expected),
            'qualification evidence does not match its games')
    return evidence


def _qualified(pool, qualification, name, case, limits):
    """Exactly one trusted, matching and strong record against every declared anchor."""
    anchors = qualification['anchors']
    entry = pool.entries[name]
    for anchor, policy in anchors.items():
        found = [r for r in qualification['records']
                 if (r['name'], r['case'], r['anchor']) == (name, case['name'], anchor)]
        if len(found) != 1 or anchor not in pool.entries:
            return False
        r = found[0]
        if (r['policy'] != pool.policy_id(name) or r['origin'] != entry['origin']
                or r['origin'] == 'host-diagnostic' or r['setting'] != digest(case)
                or not r['anchor_policy'] == policy == pool.policy_id(anchor)
                or r['strong'] is not True or not _strong(r, limits)):
            return False
    return bool(anchors)


def _paired(cells, subject, control, limits):
    rows, economy = [], []
    strata = defaultdict(list)
    cases = []
    effect = dict(pairs=0, session_changed=0, accepted_changed=0, production_changed=0)
    for pair in cells.values():
        require(subject in pair and control in pair, 'incomplete matched comparison')
        candidate, ref = pair[subject], pair[control]
        j = candidate['job']
        # A recommendation can differ while both command tapes stay identical.
        # Compare only paired sensor/authority runs, never policy identifiers.
        if all(fingerprint(s['subject'].get(k)) for k in ('accepted_trace', 'paid_trace')
               for s in (candidate, ref)):
            effect['pairs'] += 1
            effect['session_changed'] += candidate['hash'] != ref['hash']
            for key, name in (('accepted_trace', 'accepted_changed'), ('paid_trace', 'production_changed')):
                effect[name] += (candidate['hash'] != ref['hash']
                                 and candidate['subject'][key] != ref['subject'][key])
        one = dict(family=j['family'], candidate=candidate['subject']['target'],
                   baseline=ref['subject']['target'])
        rows.append(one)
        strata[(j['stage'], j['case']['name'], j['opponent'])].append(one)
        a, b = candidate['economy'], ref['economy']
        if a and b and a['second'] == b['second']:
            economy.append((j['family'], a, b))
        for case in ref['subject']['cases']:
            cases.append(dict(case=case, family=j['family'], candidate=one['candidate'],
                              reference=one['baseline']))
    metric = tournament(rows, draws=limits.draws)
    by_foe = {('/'.join(key)): tournament(batch, draws=limits.draws)['pessimistic']
              for key, batch in sorted(strata.items())}
    budget = {}
    if economy:
        for k in ('income', 'workers', 'military', 'losses'):
            factor = limits.min_income_ratio if k == 'income' else 1.
            budget[k] = paired([dict(family=f, candidate=a[k], baseline=b[k]*factor)
                                for f, a, b in economy], draws=limits.draws)
    guard = audit(cases)
    for key, report in guard['cases'].items():
        report['families'] = len({r['family'] for r in cases if r['case'] == key})
    return dict(outcomes=metric, strata=by_foe, economy=budget, matched_clock=len(economy),
                reward=guard, n=len(rows), effect=effect)


def _complete_slate(jobs):
    first = jobs[0]
    cases = {job['case']['name']: job['case'] for job in jobs}
    seeds = list(dict.fromkeys(job['seed'] for job in jobs))

    def distinct(stage, key):
        return list(dict.fromkeys(j[key] for j in jobs if j['stage'] == stage))

    expected = slate(list(cases.values()), seeds, salt=first['salt'], split=first['split'],
                     contenders=distinct('common', 'subject'), common=distinct('common', 'opponent'),
                     challenges=distinct('challenge', 'opponent'))
    require([digest(j) for j in expected] == [digest(j) for j in jobs],
            'incomplete or reordered predeclared schedule')


def review(pool, jobs, summaries, *, candidate, controls, qualification, limits):
    """Review one frozen candidate. Missing evidence leads to a hold, never a tie."""
    verify(pool, jobs, summaries)
    _complete_slate(jobs)
    require(controls and candidate not in controls and len(set(controls)) == len(controls),
            'invalid controls')
    require({j['stage'] for j in jobs} == {'common', 'mutual', 'challenge'}, 'missing league stage')
    require(qualification['schema'] == QUALIFICATION and qualification['engine'] == pool.engine
            and qualification['limits'] == asdict(limits), 'wrong qualification')
    reasons = set()
    rivals = {(j['opponent'], j['case']['name']): j['case'] for j in jobs if j['stage'] == 'challenge'}
    if not all(_qualified(pool, qualification, name, case, limits)
               for (name, _), case in rivals.items()):
        reasons.add('unqualified-opponent')
    if pool.entries[candidate]['origin'] != 'checkpoint':
        reasons.add('not-a-checkpoint')
    if not {'sim-proxy', 'visible-rule', 'checkpoint'} <= {pool.entries[n]['origin'] for n in controls}:
        reasons.add('missing-control-type')
    trial = pool.entries[candidate]['controller']
    if siege.experimental(trial.get('siege')):
        reasons.add('experimental-siege-plan')  # kept for comparison, whatever it wins
    for name in controls:
        baseline = pool.entries[name]['controller']
        if pool.entries[candidate]['strategy'] != pool.entries[name]['strategy'] or any(
                trial.get(k, default) != baseline.get(k, default) for k, default in
                (('bottom', None), ('siege', None), ('extras', {}), ('reserve', [0]*4),
                 ('tactics', False), ('scope', 'order'))):
            reasons.add('control-authority/'+name)
        if pool.policy_id(candidate) == pool.policy_id(name):
            reasons.add('identical-policy/'+name)
    cells = defaultdict(dict)
    matrix = defaultdict(Counter)
    direct = defaultdict(list)
    behavior = []
    unique = set()
    for s in summaries:
        j = s['job']
        name, other = j['subject'], j['opponent']
        key = '/'.join((j['stage'], j['case']['name'], name, other))
        matrix[key][s['subject']['target']] += 1
        unique.add(j['family'])
        if j['split'] != 'test' or s['source'] != 'sim':
            reasons.add('diagnostic-only')
        if j['stage'] == 'mutual':
            if candidate in (name, other):
                left = name == candidate
                peer = other if left else name
                a, b = ('subject', 'opponent') if left else ('opponent', 'subject')
                direct[peer].append(dict(family=j['family'], candidate=s[a]['target'],
                                         baseline=s[b]['target']))
            continue
        require(name not in cells[j['pair']], 'duplicate pair member')
        cells[j['pair']][name] = s
        if name == candidate:
            behavior.append(s['subject'])
    require(cells and behavior and all(set(c) == {candidate, *controls} for c in cells.values())
            and set(direct) == set(controls), 'wrong contender coverage')
    if len(unique) < limits.min_families:
        reasons.add('small-sample')
    if not unique.isdisjoint(qualification['families']):
        reasons.add('qualification-overlap')
    if not any(len(j['actors']) == 2 for j in jobs):
        reasons.add('missing-duel')
    if not any(len(j['actors']) == 4 and len(set(j['case']['game']['teams'])) == 2 and
               all(t is not None and j['case']['game']['teams'].count(t) == 2
                   for t in j['case']['game']['teams']) for j in jobs):
        reasons.add('missing-team')
    if any(fmean(s['subject']['target'] == 'unresolved' for s in group.values()) > limits.max_timeout
           for group in _strata(summaries).values()):
        reasons.add('censored-outcomes')
    if not any(b['changes'] and b['opportunities'] for b in behavior):
        reasons.add('no-intervention')
    if any(b['no_production'] for b in behavior):
        reasons.add('suppressed-military')
    if any(b['refused'] for b in behavior):
        reasons.add('rejected-production')
    results = {}
    for control in controls:
        r = _paired(cells, candidate, control, limits)
        r['mutual'] = tournament(direct[control], draws=limits.draws)
        results[control] = r
        if r['effect']['pairs'] != r['n'] or not r['effect']['accepted_changed']:
            reasons.add('no-accepted-order-difference/'+control)
        if not trial.get('tactics') and not r['effect']['production_changed']:
            reasons.add('no-production-difference/'+control)
        if r['outcomes']['pessimistic']['low'] <= limits.min_gain:
            reasons.add('no-proven-gain/'+control)
        if any(x['low'] < -limits.max_regression for x in r['strata'].values()):
            reasons.add('stratum-regression/'+control)
        if r['mutual']['pessimistic']['low'] < -limits.max_regression:
            reasons.add('mutual-regression/'+control)
        b = r['economy']
        if (not b or b['income']['families'] < limits.min_families
                or b['income']['low'] < 0 or b['workers']['low'] < -limits.max_workers_lost):
            reasons.add('economic-floor/'+control)
        guard = r['reward']
        if (not guard['complete'] or any(k['families'] < limits.min_cases
                for k in guard['cases'].values())):
            reasons.add('incomplete-reward-review/'+control)
        elif not guard['noninferior']:
            reasons.add('reward-regression/'+control)
    return dict(schema='ab.loop.review.v1', eligible=not reasons, reasons=sorted(reasons),
                candidate=pool.policy_id(candidate), artifact=pool.entries[candidate]['controller'].get('sha256'),
                controls={n: pool.policy_id(n) for n in controls}, matrix=dict(matrix),
                families=len(unique), openings=sorted(unique), comparisons=results, reward=REWARD,
                control_artifacts={n: pool.entries[n]['controller'].get('sha256') for n in controls},
                sources=sorted({s['source'] for s in summaries}),
                partitions=sorted({s['job']['split'] for s in summaries}),
                engine=pool.engine, pool=pool.identity, qualification=digest(qualification),
                limits=asdict(limits), schedule=digest(jobs), results=digest(summaries))


def _strata(summaries):
    strata = defaultdict(dict)
    for s in summaries:
        j = s['job']
        key = (j['stage'], j['case']['name'], j['subject'], j['opponent'])
        strata[key][j['pair']] = s
    return strata
