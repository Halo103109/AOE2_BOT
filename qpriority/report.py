"""Recompute the two policies on exactly the same completed starts. No fitted scores."""
from __future__ import annotations

from collections import defaultdict

from qdiagnose import coverage
from training.loop import comparison, rewards
from training.loop.protocol import digest, require

from .selection import FLAGS
from .source import check_group


def _turn(e, tick):
    return next((r for r in e['turns'] if r[0] == tick), None)


def _option(item, attempt, verdict):
    result = dict(item, stages=['legal'], refusal=None)
    stages = result['stages']
    if attempt is None:
        stages.append('untried')
        return result
    stages.append('attempted')
    e = attempt['execution']
    turn = _turn(e, verdict['turn'])
    for active, stage in ((not e['complete'], 'incomplete_window'), (e['accepted'], 'accepted_order'),
                          (e['paid'], 'paid_train_research'), (e['charged'], 'charged'),
                          (turn and turn[2] != comparison.NOTHING and not turn[3], 'clean_divergent_debit'),
                          (attempt['target'] == 'unresolved', 'unresolved')):
        if active:
            stages.append(stage)
    reason = verdict['refused'].get(str(item['action']))
    stages.append('undecided' if verdict['status'] == 'undecided' else 'refused' if reason else 'labelled')
    return dict(result, refusal=reason, match=attempt['match'], final=attempt['final'],
                target=attempt['target'], stop=attempt['stop'],
                accepted=e['accepted'], rejected=e['rejected'], charged=e['charged'], paid=e['paid'],
                line_paid=e['line_paid'], divergent_turn=turn, execution=digest(e))


def _start(point, audit):
    verdict = audit['comparison']
    require(verdict['status'] in ('comparable', 'refused', 'undecided'), 'unverified comparison')
    attempts = {t['action']: t for t in audit['attempts']}
    options = [_option(o, attempts.get(o['action']), verdict) for o in point['menu']]
    return dict(position=point['position'], start=point['start'], tick=point['tick'], seat=point['seat'],
                parent=point['parent'], family=point['family'], scene=point['scene'],
                verdict=verdict, contrast=comparison.separated(audit), options=options)


def _counts(entries):
    raw = coverage._counts(entries)
    # No network forward pass. Only report stages that are actually measured.
    keys = coverage.STAGES[:coverage.STAGES.index('full_first')]
    arms = {k: raw['arms'][k] for k in keys}
    refusals = raw['refusals']
    n = arms['attempted']
    return dict(arms=arms, families={k: raw['families'][k] for k in keys}, refusals=refusals,
                paid_rate=arms['charged']/n if n else None,
                line_paid_rate=sum(i.get('line_paid', 0) > 0 for _, i in entries)/n if n else None,
                clean_divergent_rate=arms['clean_divergent_debit']/n if n else None,
                duplicate_rate=refusals.get('duplicate-recording', 0)/n if n else None,
                no_execution_difference_rate=refusals.get('no-executed-difference', 0)/n if n else None,
                no_alternative_rate=refusals.get('no-comparable-alternative', 0)/n if n else None,
                refused_rate=raw['refused_per_attempt'], untried_rate=raw['untried_per_legal'])


def _summary(starts):
    entries, categories = [], defaultdict(list)
    for start in starts:
        for opt in start['options']:
            entry = start['family'], opt
            entries.append(entry)
            categories[opt['category']].append(entry)
    counts = _counts(entries)
    return dict(**counts, starts=len(starts), contrasts=sum(s['contrast'] for s in starts),
                comparable=sum(s['verdict']['status'] == 'comparable' for s in starts),
                undecided=sum(s['verdict']['status'] == 'undecided' for s in starts),
                contrast_families=len({s['family'] for s in starts if s['contrast']}),
                attempted_categories=sum(any('attempted' in i['stages'] for _, i in items)
                                         for items in categories.values()))


def _policy(starts, parents):
    result = dict(total=_summary(starts), starts=starts)
    for key in ('parent', 'family', 'scene'):
        groups = defaultdict(list)
        if key != 'scene':
            for p in parents:
                groups[p[key]]
        for s in starts:
            groups[s[key]].append(s)
        result['by_'+key] = {k: _summary(v) for k, v in groups.items()}
    categories = defaultdict(list)
    for s in starts:
        for o in s['options']:
            categories[o['category']].append((s['family'], o))
    result['by_category'] = {k: _counts(v) for k, v in categories.items()}
    return result


def _challenge(point, fixed, rows, choice, salt, recordings):
    """Native paired probe plus unchanged archive siblings. Never count the anchor twice."""
    k = choice['challenge']
    check_group(point, rows, [point['fixed'][0], k], salt)
    require(digest(rows[0]) == digest(fixed[0]), 'anchor replay drift')
    available = {r['action']: r for r in [*fixed, rows[1]]}
    audit = check_group(point, [available[a] for a in choice['choices']], choice['choices'], salt)
    scored = _start(point, audit)
    # A challenge can duplicate even the displaced recording. A good group
    # can also consist exclusively of old siblings after a refusal.
    repeat = rows[1]['final'] in recordings
    turn = audit['comparison']['turn']
    debit = _turn(rows[1]['execution'], turn)
    seen = [_turn(r['execution'], turn) for r in fixed]
    same = bool(debit and any(t and not t[3] and t[2] == debit[2] for t in seen))
    paid = bool(debit and debit[2] != comparison.NOTHING and not debit[3] and rows[1]['execution']['line_paid'])
    labelled = comparison.labelled(audit)
    novel = k in labelled and paid and not repeat and not same
    # A split between old labels is not a contrast created by the challenge.
    # Work only with the siblings admitted by this start's native verdict.
    old_scores = {rewards.terminal(available[a]['target']) for a in labelled if a != k}
    retained_contrast = len(old_scores) > 1
    changed = novel and len(old_scores) == 1 and rewards.terminal(rows[1]['target']) not in old_scores
    return dict(scored, challenge=k, repeats_known_final=repeat, repeats_archived_debit=same,
                novel_comparison=novel, retained_contrast=retained_contrast, novel_contrast=changed)


def _prefix_contrasts(archive, candidate):
    """Replace only completed starts. Each untouched sibling remains evidence for its family."""
    replaced = {s['start'] for s in candidate}
    before = {s['family'] for s in archive.values() if s['contrast']}
    after = {s['family'] for key, s in archive.items() if key not in replaced and s['contrast']}
    # Dropping an undecided arm may expose a split between old arms. Conversely,
    # a repeated final or debit cannot supply the only new evidence for a split.
    after.update(s['family'] for s in candidate if s['retained_contrast'] or s['novel_contrast'])
    novel = {s['family'] for s in candidate if s['novel_contrast']} - before
    return dict(before=sorted(before), after=sorted(after), gained=sorted(after-before),
                lost=sorted(before-after), novel=sorted(novel))


def analyze(train, proposal, completed):
    """An absent native receipt never becomes an outcome or a partial paired comparison."""
    require(digest(train.proposal(proposal['budget'], batch=proposal.get('batch'))) == digest(proposal), 'plan drift')
    schedule = proposal['allocation']['selected']
    require(len(completed) <= len(schedule), 'extra attempts')
    train.consistent([r for pair in completed for r in pair])
    points = {p['start']: p for p in train.points}
    archive = {}
    for start, p in points.items():
        archive[start] = _start(p, check_group(p, train.groups[start], p['fixed'], train.salt))
    control, candidate = [], []
    recordings = set(train.endings) | {r['final'] for group in train.groups.values() for r in group}
    for choice, rows in zip(schedule, completed):
        start = choice['start']
        control.append(archive[start])
        candidate.append(_challenge(points[start], train.groups[start], rows, choice, train.salt, recordings))
        recordings.add(rows[1]['final'])
    paired = dict(control=_policy(control, []), candidate=_policy(candidate, []))
    a, b = (policy['total'] for policy in paired.values())
    require(a['arms']['attempted'] == b['arms']['attempted'], 'unequal branch budgets')
    pending = [dict(start=o['start'], untried=o['challenge']) for o in schedule[len(completed):]]
    delta = None
    if completed and not pending:
        delta = {k: b[k]-a[k] for k in ('paid_rate', 'line_paid_rate', 'clean_divergent_rate', 'duplicate_rate',
                                       'no_execution_difference_rate', 'no_alternative_rate',
                                       'comparable', 'contrast_families', 'attempted_categories')}
    families = _prefix_contrasts(archive, candidate)
    train.inputs.check()
    return dict(schema='ab.qpriority.replay.v2', plan=digest(proposal), budget=proposal['budget'],
                status='BLOCKED' if pending or not completed else 'INDETERMINATE',
                independent_dev='not-evaluated', archive=_policy(list(archive.values()), train.parents),
                allocation=proposal['allocation'], paired=paired, completed=len(completed), pending=pending,
                candidate_minus_control=delta,
                novel_comparisons=sum(s['novel_comparison'] for s in candidate),
                prefix_contrasts=families, novel_contrast_families=len(families['novel']),
                net_contrast_families=len(families['after'])-len(families['before']), **FLAGS)
