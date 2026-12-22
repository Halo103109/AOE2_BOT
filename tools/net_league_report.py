"""Audit all three treatments before estimating any effect. No training imports."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean

from tools import (net_arm_contrast, net_arm_prefix, net_capture, net_decode, net_league as lab,
                   net_match_policy as policy, net_order_horizon, net_pair_join, net_range,
                   net_siege_coverage, net_team_payoff, net_time_bracket, project_data)


LABEL = {lab.REFERENCE: 'off', lab.NETWORK: 'net', lab.RULE: 'rule'}
RECORDS = Path(__file__).resolve().parents[1]/'experiments/teachers'


def _check(row, model, limit):
    game, report = row['game'], row['report']
    slot = game['slot']
    if (report['seed'] != game['seed'] or list(map(int, sorted(report['players']))) !=
            list(range(1, len(game['players'])+1)) or
            any(report['players'][str(i)]['team'] != t for i, t in enumerate(game['teams'], 1))
            or report['winners'] != row['winners'] or report['time'] > limit
            or report['status'] == 'timeout' and report['time'] != limit
            or report['tick'] != row['hz'] * report['time']):
        raise ValueError('world does not match schedule')
    for key, value in net_team_payoff.score(report, slot).items():
        if row[key] != value:
            raise ValueError(f'inconsistent result: {key}')
    free = changes = trained = resume = 0
    for order in row['orders']:
        x, tick, scores = order['inputs'], order['tick'], order['scores']
        if (tick >= report['tick'] or scores != net_decode.score(model, x)
                or order['target'] is not None and order['target'] not in row['enemy_seats']):
            raise ValueError('illegal target or invalid decision')
        item, blocked = policy.decide(lab.identify(game), x, scores, order['budget'],
                                      'unavailable' not in order['blocked'], tick < resume)
        if item != order['item'] or blocked != order['blocked']:
            raise ValueError('policy mismatch')
        free += not blocked
        if item == 'skirmisher':
            changes += 1
            if 'trained' in order:
                if not tick < order['trained']['tick'] <= report['tick']:
                    raise ValueError('impossible production time')
                trained += 1
            resume = tick + net_range.COOLDOWN*row['hz']
    if (free, changes, trained) != (row['opportunities'], row['changes'], row['completed_changes']):
        raise ValueError('inconsistent action counts')


def _diagnostics(rows):
    return dict(matches=len(rows), wins=sum(r['won'] for r in rows),
                losses=sum(r['outcome'] == 0 for r in rows),
                draws=sum(r['status'] == 'draw' for r in rows),
                timeouts=sum(r['timeout'] for r in rows),
                mean_utility=fmean(r['utility'] for r in rows),
                mean_balance=fmean(r['balance'] for r in rows),
                no_opportunity=sum(r['opportunities']==0 for r in rows),
                matches_changed=sum(r['changes']>0 for r in rows),
                opportunities=sum(r['opportunities'] for r in rows),
                changed=sum(r['changes'] for r in rows),
                completed=sum(r['completed_changes'] for r in rows),
                orders=sum(len(r['orders']) for r in rows),
                blockers=dict(Counter(k for r in rows for o in r['orders'] for k in o['blocked'])))


def _side(row):
    return dict(seat=row['slot'], hz=row['hz'], checkpoints=row['checkpoints'])


def summarize(plan, results, model):
    key = lab.digest(plan)
    if (plan['schema'] != lab.SCHEMA or plan['games'] != lab.games(plan['seeds'])
            or len(results) != len(plan['games']) or any(r['plan'] != key for r in results)):
        raise ValueError('incomplete, changed, or mixed studies')
    for candidate in (lab.NETWORK, lab.RULE):
        pair = [r for r in results if lab.identify(r['game']) in (lab.REFERENCE, candidate)]
        net_pair_join.join(lab.schedule(plan['seeds'], candidate), pair)
    blocks, table, index = defaultdict(dict), [], {}
    for row in results:
        _check(row, model, plan['limit'])
        game = row['game']
        arm = LABEL[lab.identify(game)]
        mode = '1v1' if len(game['players']) == 2 else '2v2'
        blocks[mode, game['block']][arm] = row
        # Outcome and losses are from the tested player's perspective.
        table.append(dict(mode=mode, block=game['block'], arm=arm,
                          cluster=json.dumps([game['map'], game['seed']]),
                          checksum=lab.digest([row['slot'], row['checksum']]),
                          status=row['status'], utility=row['utility'], outcome=row['outcome']))
        index[lab.digest(game)] = lab.digest(row)
    result = net_arm_contrast.summarize(table, draws=2000, seed=735)
    for mode, group in result['modes'].items():
        selected = [v for (m, _), v in sorted(blocks.items()) if m == mode]
        group['arms'] = {a: _diagnostics([v[a] for v in selected]) for a in LABEL.values()}
        group['resolved_wins_or_losses'] = sum(s['wins']+s['losses'] for s in group['arms'].values())
        for name, contrast in group['contrasts'].items():
            b, a = name.split('-')
            samples = []
            for v in selected:
                tick = net_arm_prefix.audit(v[a], v[b])['tick']
                samples.append(dict(tick=tick, a=_side(v[a]), b=_side(v[b])))
            contrast['diagnostic'] = net_order_horizon.summarize(samples)
            contrast['no_different_order'] = all(p['tick'] is None for p in samples)
            contrast['balance_delta'] = fmean(v[b]['balance']-v[a]['balance'] for v in selected)
    return dict(schema='ab.league.report.v1', plan=key, result_index=lab.digest(index),
                matches=len(results), files=plan['files'], seeds=plan['seeds'], limit=plan['limit'],
                primary=plan['primary'], timeout=plan['timeout'], scope=plan['promotion'],
                contrasts=result)


def calibration(results):
    """Bracket cumulative observations. Do not impute, tune, or add to rewards."""
    out = []
    for slot, version in ((1, '070'), (2, '071')):
        game = json.loads((RECORDS/f'ab-net-{version}-arabia-01.json').read_bytes())
        reference = game['checkpoints']
        matches = [r for r in results if lab.identify(r['game']) == lab.NETWORK and
                   len(r['game']['players']) == 2 and r['slot'] == slot]
        comparisons = [net_time_bracket.compare(reference, r['checkpoints'], slot=slot)
                       for r in matches]
        covered = [v for c in comparisons for v in c['rows']]
        out.append(dict(version=version, slot=slot, reference_points=len(reference),
                        simulated_matches=len(matches), covered=len(covered),
                        missing=sum(len(v['missing']) for v in comparisons),
                        mean_abs_gap_lower={k: fmean(abs(v['gap'][k]) for v in covered)
                                            for k in net_time_bracket.FIELDS} if covered else None,
                        note=net_time_bracket.BOUND_NOTE))
    return out


def evaluate(folder):
    meta = project_data.verify(folder)
    if meta['kind'] != 'league-plan' or meta['group'] != 'simulations':
        raise ValueError('expected league protocol record')
    plan = json.loads((folder/'result.json').read_bytes())
    directory = folder.parent.parent
    model = directory/'training/ab-net-066-v1/model.json'
    if lab.sha256(model.read_bytes()).hexdigest() != plan['files']['weights']:
        raise ValueError('wrong model file')
    rows = list(lab.existing(directory, plan).values())
    result = summarize(plan, rows, net_capture.read_wide(model))
    result['historical_diagnostic'] = calibration(rows)
    result['siege'] = net_siege_coverage.summarize(rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan_folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.plan_folder), indent=2, sort_keys=True, allow_nan=False))
