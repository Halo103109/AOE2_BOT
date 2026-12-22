"""Audit proxy rewards *after* freezing. Never rank competing actions in the actor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from tools import (net_reward_abuse as abuse, net_reward_arena as arena, net_reward_data as data,
                   net_reward_rank as rank)


def scores(row, method):
    """Only distinct legal paths. Ignore insignificant telescoping round-off in ties."""
    if 'reference' not in row:
        raise ValueError('the audit requires the independent follow-up')
    k = data.METHODS.index(method)
    values, future = {}, {}
    for action, path in enumerate(data.PATHS):
        first, second = divmod(action, len(arena.POSTURES))
        if not row['first_mask'][first] or not row['second_mask'][first][second]:
            continue
        values[path] = round(row['r0'][first][k] + row['r1'][first][second][k], 12)
        future[path] = row['reference'][action]
    return dict(score=values, reference=future)


def _summary(rows):
    """Also keep track of cases where saving really is as good as the best army."""
    result = rank.summarize(rows)
    result['paths'] = sum(len(r['score']) for r in rows)
    result['behaviors'] = abuse.summarize(rows)
    stats = defaultdict(int)
    for r in rows:
        score, ref = r['score'], r['reference']
        winners = [name for name in score if score[name] == max(score.values())]
        for name, labels in (('no_military', ('save', 'worker')), ('army', ('army',))):
            subset = [p for p in ref if p.split('_')[0] in labels]
            preferred = [p for p in winners if p in subset]
            feasible = max(ref[p] for p in subset) == max(ref.values())
            stats[name+'_can_be_best'] += int(feasible)
            stats[name+'_among_top'] += int(bool(preferred))
            stats[name+'_only_top'] += int(len(preferred) == len(winners))
            stats[name+'_wrong_top'] += int(bool(preferred) and not feasible)
            stats[name+'_wrong_forced'] += int(len(preferred) == len(winners) and not feasible)
    result['production'] = dict(stats)
    return result


def review(episodes, meta):
    result = {}
    for method in data.METHODS:
        by_family = defaultdict(list)
        for job, row in episodes:
            if job['split'] not in ('smoke', 'test'):
                raise ValueError('never tune on the evaluation reference')
            by_family[job['family']].append(dict(group=str(job['seed']), **scores(row, method)))
        all_rows = [r for group in by_family.values() for r in group]
        result[method] = dict(overall=_summary(all_rows),
                              groups={k: _summary(v) for k, v in by_family.items()})
        for group in result[method]['groups'].values():
            del group['behaviors']
    return dict(schema='ab.reward.audit.v1', source=meta, methods=result,
                reference='change in paired capital after 144s, not an in-game outcome',
                interpretation='diagnostic only; rank the complete paths using outcome access')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('plan', type=Path)
    args = ap.parse_args()
    print(json.dumps(review(*data.read(args.plan, ('smoke',))), indent=2, sort_keys=True))
