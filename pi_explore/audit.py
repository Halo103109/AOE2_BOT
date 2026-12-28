"""Compare all three frozen policies on the same complete family × opponent × mirror grid."""
from collections import Counter, defaultdict
from statistics import fmean

from pi_ppo import cycle
from training.loop import league
from training.loop.protocol import OUTCOMES, digest, recorded, require

from .plan import ARMS, SUBJECTS


def _balance(cells, name, control, clock):
    """Only complete, same-clock families enter the raw economic difference."""
    by_family = defaultdict(list)
    for cell in cells.values():
        family = cell[name]['job']['family']
        by_family[family].append(cell)
    complete = [pairs for pairs in by_family.values() if all(
        row['economy'] and row['economy']['second'] == clock for pair in pairs for row in pair.values())]
    deltas = {}
    if complete:
        for key in ('income', 'workers', 'military', 'losses', 'completed'):
            deltas[key] = fmean(fmean(cell[name]['economy'][key] - cell[control]['economy'][key]
                                     for cell in pairs) for pairs in complete)
    return dict(second=clock, complete_families=len(complete), missing_families=len(by_family)-len(complete),
                delta=deltas or None)


def summarize(config, rows, fits, results, limits):
    cells, counts = defaultdict(dict), defaultdict(Counter)
    for job, row in zip(config['audit'], rows, strict=True):
        who, foe = job['subject'], job['opponent']
        target = row['subject']['target']
        require(digest(row['job']) == digest(job) and target == recorded(row, job['seat'])
                and who not in cells[job['pair']], 'wrong evaluation cell or terminal cause')
        cells[job['pair']][who] = row
        counts[who, foe][target] += 1
    require(all(set(cell) == set(SUBJECTS) for cell in cells.values()), 'incomplete evaluation grid')
    outcomes = {who: {foe: {k: counts[who, foe][k] for k in OUTCOMES} for foe in config['opponents']}
                for who in SUBJECTS}
    reports, hold = {}, []
    for name in ARMS:
        # Reuse the original terminal, economic and frozen reward review
        # against warm. Rename only local views after validating the slate.
        pairs = [dict(cell[key], job=dict(cell[key]['job'], subject=role)) for cell in cells.values()
                 for key, role in (('warm', 'behavior'), (name, 'candidate'))]
        report = cycle._audit(pairs, limits, results[name], fits[name]['policy_change'])
        reports[name+'-warm'] = report
        hold.extend(name+'/'+reason for reason in report['hold'])
    reports['explore-control'] = dict(paired=league._paired(cells, 'explore', 'control', limits))
    for key, report in reports.items():
        name, control = key.split('-')
        report['economy'] = _balance(cells, name, control, config['settings']['economy_s'])
    return dict(hold=hold, by_opponent=outcomes, comparisons=reports, pairs=len(cells),
                families=len({r['job']['family'] for r in rows}), diagnostic_only=True,
                strength_established=False, reward_decision='keep-terminal-signed-v1')
