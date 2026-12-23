"""Fail closed between learning stages. None of these checks awards a reward."""
from __future__ import annotations

from collections import Counter

from . import league
from .protocol import digest, require
from .rewards import REWARD


def imitation(report, *, screen=False):
    """Only a demonstrably useful clone may be the starting policy for PPO."""
    reasons = []
    if not report['nontrivial_fraction']:
        reasons.append('no-choice')
    elif report['nontrivial_accuracy'] <= report['always_base_accuracy']:
        reasons.append('no-gain-over-delegating')
    for name in (['override', 'screen_switch'] if screen else ['override']):
        row = report[name]
        if not row['opportunities']:
            reasons.append('no-examples/'+name)
        elif row['top_accuracy'] <= .5:
            reasons.append('most-choices-missed/'+name)
    return reasons


def policy(step, pool, jobs, summaries, initial, result, limits, *, tactics, rule='rule'):
    """Compare against the actual behavior, the original clone, and fixed controls."""
    league.verify(pool, jobs, summaries)
    cells = {}
    for row in summaries:
        j = row['job']
        require(j['split'] == 'dev' and j['stage'] == 'audit', 'not development feedback')
        cells.setdefault(j['pair'], {})[j['subject']] = row
    names = {j['subject'] for j in jobs}
    require({'candidate', 'behavior', 'base', rule} <= names and (step == 1 or 'imitation' in names)
            and all(set(p) == names for p in cells.values()), 'missing policy control')
    # Step 1 starts from the frozen clone. Do not play the identical game twice.
    comparisons = {name: league._paired(cells, 'candidate', name, limits)
                   for name in sorted(names-{'candidate'})}
    if step == 1:
        comparisons['imitation'] = comparisons['behavior']
    problems, holds, checks = [], [], []
    counts = {}
    for name in sorted(names):
        labels = Counter(pair[name]['subject']['target'] for pair in cells.values())
        counts[name] = dict(labels)
        if labels['unresolved'] > limits.max_timeout * len(cells):
            holds.append('terminal-coverage/'+name)
    if step == 1:
        counts['imitation'] = counts['behavior']
    for name, comparison in comparisons.items():
        outcome = comparison['outcomes']
        if outcome['optimistic']['high'] < -limits.max_regression:
            problems.append('regression/'+name)
        elif outcome['pessimistic']['low'] < -limits.max_regression:
            holds.append('uncertain-noninferiority/'+name)
        budget = comparison['economy']
        if budget and (budget['income']['high'] < 0 or
                       budget['workers']['high'] < -limits.max_workers_lost):
            problems.append('economic-regression/'+name)
        if not comparison['reward']['complete']:
            checks.append('missing-situations/'+name)
        if not comparison['reward']['noninferior']:
            checks.append('inspect-case-regressions/'+name)
    observed, baseline = comparisons['behavior'], comparisons['base']
    tests = [pair['candidate']['subject'] for pair in cells.values()]
    if not observed['effect']['accepted_changed']:
        checks.append('unchanged-greedy-orders')
    if not any(s['opportunities'] for s in tests):
        holds.append('no-production-opportunity')
    elif baseline['effect']['pairs'] != len(cells) or not baseline['effect']['accepted_changed']:
        problems.append('no-effective-orders')
    elif not tactics and not baseline['effect']['production_changed']:
        problems.append('no-production-difference')
    if result['kl_stop']:
        problems.append('policy-shift')
    if any(s['no_production'] for s in tests):
        problems.append('military-stall')
    decision = 'stop' if problems else 'insufficient-evidence' if holds else 'keep-frozen-reward'
    return dict(update=step, observed=observed, versus_base=baseline,
                comparisons=comparisons, outcomes=counts, reward=REWARD, behavior=digest(initial),
                candidate=digest(result['model']), curve=result['curve'], hold=problems+holds,
                investigate=checks, decision=decision,
                rationale='Review of prespecified controls. The reward stays frozen.',
                next_test='Use fresh development openings before revising the protocol.',
                results=digest(summaries), schedule=digest(jobs))
