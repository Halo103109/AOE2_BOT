"""Reconcile paired site-search runs and separate coverage from playing strength."""
import argparse
import json
from pathlib import Path

from tools import (net_closure_pair, net_finish as study, net_league as lab,
                   net_league_report as audit, net_study)


def prefix(a, b):
    """Every minute sample before any seat advances to Castle must agree."""
    count = 0
    for x, y in zip(a['checkpoints'], b['checkpoints']):
        if any(p['age'] >= 2 for z in (x, y) for p in z['players']):
            break
        if x != y:
            raise ValueError('divergence before site policy became available')
        count += 1
    if count == 0:
        raise ValueError('missing pre-treatment checkpoints')
    return count


def evaluate(folder, *, smoke=False):
    plan, rows = net_study.read(folder, study.protocol(smoke=smoke))
    model = folder.parent.parent/net_study.WEIGHTS
    if (plan['files']['weights'] != lab.sha256(model.read_bytes()).hexdigest()
            or plan['files']['engine'] != net_study.ENGINE):
        raise ValueError('unmatched engine or model')
    loaded = lab.net_capture.read_wide(model)
    for row in rows:
        result = row['result']
        if result['source'] != 'simulation' or result['game'] != row['job']['game']:
            raise ValueError('wrong source or job')
        audit._check(result, loaded, plan['limit'])
    pairs, points, same = [], 0, 0
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (a['job']['config'] != 'base' or b['job']['config'] != 'extra'
                or a['job']['game'] != b['job']['game']):
            raise ValueError('unmatched pair')
        g = a['job']['game']
        x, y = a['result'], b['result']
        points += prefix(x, y)
        same += x['checksum'] == y['checksum']
        pairs.append(dict(slot=g['slot'], seed=g['seed'], mode='1v1' if len(g['players'])==2 else '2v2',
                          base=x['report'], extra=y['report']))
    return dict(schema='ab.closure.report.v1', plan=lab.digest(plan),
                files=plan['files'], role=plan['role'], horizon=plan['limit'], extra=plan['extra'],
                seeds=plan['seeds'], matches=len(rows), matching_pre_castle_points=points,
                same_final_state=same, result_index=lab.digest([lab.digest(row) for row in rows]),
                modes=net_closure_pair.summarize(pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, smoke=args.smoke), indent=2, allow_nan=False))
