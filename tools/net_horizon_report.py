"""Evaluate paired time horizons without assuming that unfinished matches are draws."""
from collections import Counter
import json
from pathlib import Path
import re

from tools import (net_branch_gain, net_branch_value, net_decode, net_fork, net_fork_guard,
                   net_horizon as study, net_horizon_bounds, net_horizon_sign,
                   net_league as lab, net_match_policy, net_study)


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _hash(s):
    return isinstance(s, str) and re.fullmatch('[a-f0-9]{64}', s) is not None


def _result(report, game):
    status, slot = report['status'], game['slot']
    score = lab.net_team_payoff.score(report, slot)
    _check(report['seed'] == game['seed'] and len(report['players']) == len(game['teams'])
           and all(report['players'][str(k)]['team'] == t
                   for k, t in enumerate(game['teams'], 1)), 'branch seed or teams changed')
    if status == 'win':
        return 'win' if score['won'] else 'loss'
    _check(status in {'draw', 'timeout'}, 'unexpected endpoint')
    return status


def _endpoint(v, game, t, hz, item):
    end = v['end']
    _check(t < end['tick'] == end['time'] * hz <= study.LIMIT*hz
           and (end['status'] != 'timeout' or end['tick'] == study.LIMIT*hz)
           and _hash(v['checksum']), 'incorrect final clock or checksum')
    expected = {str(d) for d in study.DELAYS if t+d*hz <= end['tick']}
    _check(set(v['points']) == set(v['hashes']) == expected, 'missing checkpoint')
    for k, point in v['points'].items():
        _check(point['tick'] == point['time']*hz == t+int(k)*hz and _hash(v['hashes'][k])
               and (point['status'] == 'timeout' or point == end), 'misaligned checkpoint')
        _result(point, game)
    done = v['trained']
    kinds = ('archer', 'crossbowman') if item == 'archer' else ('skirmisher', 'elite_skirmisher')
    _check(done is None or (t < done['tick'] <= end['tick'] and done['kind'] in kinds),
           'completion not linked to selected line')
    return _result(end, game)


def extract(job, v, model):
    game, log, hz, frame = job['game'], v['orders'], v['hz'], v['frame']
    _check(v['source'] == 'simulation' and v['game'] == game and v['profile'] == job['profile']
           and type(hz) is int and hz > 0 and 0 <= v['end_search'] <= study.CUTOFF*hz,
           'changed game or clock')
    previous, opportunities = -1, []
    for order in log:
        x = order['inputs']
        scores = net_decode.score(model, x)
        item, blocks = net_match_policy.decide(lab.REFERENCE, x, scores, order['budget'],
                                                'unavailable' not in order['blocked'], False)
        _check(previous < order['tick'] <= v['end_search'] and order['tick'] < study.CUTOFF*hz
               and order['tick'] % (hz*net_fork.PERIOD) == 0 and order['scores'] == scores
               and order['blocked'] == blocks and order['item'] == item, 'invalid prior order')
        previous = order['tick']
        if study.eligible(order):
            opportunities.append(order)
    row = dict(group=str(game['seed']), profile=v['profile'], intervened=frame is not None,
               original=None, switched=None, win_delta=None, samples={}, seen_three=any(
                   order['inputs'][7] >= 3 for order in log), orders=len(log))
    if frame is None:
        _check(not opportunities and not set(v).intersection(net_fork.NAMES),
               'missing or unexpected intervention')
        return row
    t = frame['tick']
    _check(log and opportunities == [log[-1]] and t == log[-1]['tick'] == v['end_search']
           and _hash(frame['start']) and frame['blockers'] == [] and
           all(frame[k] == log[-1][k] for k in ('actor', 'target', 'scores', 'budget'))
           and frame['prior_x'] == log[-1]['inputs'] and frame['x'] == net_fork.encode(frame['raw'])
           and frame['raw'][:5] == [frame['prior_x'][i] for i in (2, 3, 6, 7, 5)]
           and frame['raw'][11]*hz == t, 'did not use the first eligible order')
    a, b = v['archer'], v['skirmisher']
    old, new = [_endpoint(v[k], game, t, hz, k) for k in net_fork.NAMES]
    values = dict(win=1, draw=.5, loss=0)
    row.update(original=old, switched=new, raw=frame['raw'], both_trained=all(
        z['trained'] is not None for z in (a, b)))
    if old in values and new in values:
        row['win_delta'] = values[new]-values[old]
    for k in sorted(set(a['points']) & set(b['points'])):
        row['samples'][k] = net_branch_value.evaluate(a['points'][k], b['points'][k],
                                                       slot=game['slot'])
    return row


def summarize(rows):
    fired = [r for r in rows if r['intervened']]
    totals = net_horizon_bounds.summarize(rows)
    counts = {p: dict(scheduled=sum(r['profile'] == p for r in rows),
                      intervention=sum(r['profile'] == p for r in fired))
              for p in study.PROFILES}
    coverage = dict(seen_three_on_request=sum(r['seen_three'] for r in rows), profiles=counts,
                    intervention=len(fired), both_trained=sum(r['both_trained'] for r in fired),
                    own_skirm=sum(r['raw'][1] > 0 for r in fired),
                    enemy_spear=sum(r['raw'][4] > 0 for r in fired),
                    endpoints=dict(Counter(r['original']+'/'+r['switched'] for r in fired)))
    metrics = {}
    for delay in study.DELAYS:
        k = str(delay)
        x = [dict(group=r['group'], take=True, base=False, gain=r['samples'][k]['exchange'],
                  **r['samples'][k]) for r in fired if k in r['samples']]
        if x:
            metrics[k] = dict(net_branch_gain.summarize(x)['vs_never'], orders=len(x),
                              positive=sum(r['gain'] > 0 for r in x),
                              negative=sum(r['gain'] < 0 for r in x),
                              economy=net_fork_guard.summarize(x))
    signs = {}
    for label in ('terminal', '60', '360'):
        if fired:
            pairs = [dict(group=r['group'],
                          early=r['samples'].get('180', {}).get('exchange'),
                          late=(r['win_delta'] if label == 'terminal' else
                                r['samples'].get(label, {}).get('exchange'))) for r in fired]
            signs[label] = net_horizon_sign.summarize(pairs)
    return dict(coverage=coverage, terminal_bounds=totals, exchange=metrics, signs_vs_180=signs)


def evaluate(folder, *, smoke=False):
    plan, records = net_study.read(folder, study.protocol(smoke=smoke))
    path = folder.parent.parent/net_study.WEIGHTS
    _check(lab.sha256(path.read_bytes()).hexdigest() == plan['files']['weights']
           and plan['files']['engine'] == net_study.ENGINE, 'wrong model or simulation')
    model = lab.net_capture.read_wide(path)
    modes = {}
    for r in records:
        mode = '1v1' if len(r['job']['game']['teams']) == 2 else '2v2'
        modes.setdefault(mode, []).append(extract(r['job'], r['result'], model))
    return dict(schema='ab.horizon.report.v1', plan=lab.digest(plan), files=plan['files'],
                index=lab.digest([lab.digest(r) for r in records]), scope=plan['scope'],
                smoke=smoke, seeds=plan['seeds'], modes={k: summarize(v) for k, v in modes.items()})


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    print(json.dumps(evaluate(args.folder, smoke=args.smoke), indent=2, sort_keys=True))
