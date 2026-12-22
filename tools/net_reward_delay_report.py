"""Audit fixed production and an observation-based wait against two kinds of raid."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tools import net_reward_ci, net_reward_data as data, net_reward_delay as delay
from tools import net_reward_timing, net_study
from tools.net_reward_data import require

PLANS = {True: 'cbabcad271325602df339e2896dbdd1248782a2e44e48bc9b01e30e851eec565',
         False: '04aae08bf278776f535e22572b155b19592f11d5d1aa309e1a00677b7db1d5d0'}


def inspect(record):
    v = record['result']
    j = record['job']
    require(data._x(v['x'], 0)[7] == 0 and data._hash(v['checksum'])
            and set(v['results']) == set(delay.FUTURES), 'unexpected opening')
    initial = data._point(v['initial'], 0)
    entries = {}
    for name, result in v['results'].items():
        visible = data._x(result['visible'], 1)
        require(result['choice'] == delay.respond(visible)
                and set(result['paths']) == set(delay.PATHS), 'unmatched response')
        outcomes = {}
        for strategy, times in result['paths'].items():
            row = {}
            for second in (72, 108, 144):
                p = data._point(times[str(second)], second)
                require(p['own']['made'] == 2*int(strategy.endswith('_army'))
                        and p['own']['workers'] == int(strategy.endswith('_worker')),
                        'mismatched production')
                require(0 <= p['outpost_hp'] <= v['outpost_hp']
                        and (name=='raid' or p['outpost_hp'] == v['outpost_hp']),
                        'unexpected diversion')
                row['capital'+str(second)] = round(data.margin(p,'capital')-data.margin(initial,'capital'),4)
                if second == 72:
                    row['loss72'] = data.margin(p,'exchange')-data.margin(initial,'exchange')
                if second == 144:
                    row['workers'] = p['own']['miners']
                    row['delivered'] = p['own']['delivered']
            outcomes[strategy] = row
        outcomes['respond'] = outcomes[result['choice']]
        entries[name] = dict(scores=outcomes, chosen=result['choice'],
                             diversion=result['paths']['hold']['108']['outpost_hp'] < v['outpost_hp'])
    return dict(group=str(j['seed']), **entries)


def compare(records, threat, metric):
    """One row per opening. Share all quiet branches across the two sensitivity checks."""
    rows = []
    for item in records:
        def values(name):
            return {k:v[metric] for k,v in item[name]['scores'].items()}
        rows.append(dict(group=item['group'], quiet=values('quiet'), raid=values(threat)))
    result = net_reward_timing.summarize(rows)
    if metric == 'capital144':
        paired = []
        for row in rows:
            mixed = {k:(row['quiet'][k]+row['raid'][k])/2 for k in row['quiet']}
            paired.append(dict(group=row['group'], family='balanced',
                               reference=mixed.pop('respond'), controls=mixed))
        result['paired_at_half'] = net_reward_ci.intervals(paired, draws=2000, seed=77)
    return result


def purchases(plan, exercises):
    """Diagnostic only. Keep unit orders fixed to protection after the chosen purchase."""
    from tools import net_reward_freeze as frozen

    folder = plan.parent.parent/'training'/frozen.job.STUDY
    require((folder/'frozen.json').is_file(), 'models must already be frozen')
    receipt, models = frozen.freeze(plan)
    return compare_purchases(exercises, models, receipt['manifest']['job'])


def compare_purchases(exercises, models, job_id):
    """Use only the opening observation and a fixed posture across hidden futures."""
    import math

    require(data._hash(job_id) and models, 'missing training record')
    _, records = _records(exercises, smoke=False)
    rows = [inspect(r) for r in records]
    openings = [r['result']['x'] for r in records]
    diagnostics = {}
    for name, model in models.items():
        chosen = opening_choices(openings, model['first'])
        effects = {}
        for label in delay.FUTURES:
            decisions = [row[label]['scores'][a] for row,a in zip(rows, chosen, strict=True)]
            effects[label] = {k:math.fsum(y[k] for y in decisions)/len(rows)
                              for k in ('capital144','workers','delivered')}
        diagnostics[name] = dict(counts=dict(Counter(chosen)), effects=effects)
    return dict(job=job_id, models=diagnostics,
                scope='exploratory, only initial purchase transferred; protection forced in all arms')


def opening_choices(openings, first):
    """No scenario labels or future outcomes. No command aliases when no troops exist."""
    import numpy as np
    from training import net_reward_panel as panel

    require(bool(openings), 'missing openings')
    x = np.asarray([data._x(row, 0) for row in openings])
    require(not x[:, :2].any() and not x[:, 7].any(), 'unexpected initial threat or army')
    legal = [k for k,(p,a) in enumerate(delay.arena.STARTS) if a=='idle' or p=='army']
    purchases = {'army':'now_army','worker':'now_worker','save':'hold'}
    q = panel.scorer(first, x)
    require(np.isfinite(q).all(), 'invalid network scores')
    return [purchases[delay.arena.STARTS[legal[j]][0]] for j in q[:,legal].argmax(1)]


def _records(folder, *, smoke):
    plan, records = net_study.read(folder, delay.protocol(smoke=smoke))
    require(net_study.lab.digest(plan) == PLANS[smoke], 'unexpected study')
    for name in delay.MODULES:
        src = Path(__file__).with_name(name+'.py').read_text('utf8')
        require(sha256(src.encode()).hexdigest() == plan['files']['sources'][name],
                'simulation source changed')
    return plan, records


def evaluate(folder, *, smoke=False):
    _, records = _records(folder, smoke=smoke)
    rows = [inspect(r) for r in records]
    result = {}
    for threat in ('raid','bypass'):
        result[threat] = {m:compare(rows, threat, m)
                          for m in ('loss72','capital72','capital108','capital144')}
        for m in ('workers','delivered'):
            result[threat][m] = compare(rows, threat, m)['raid']
    return dict(schema='ab.reward.delay-check.v1', smoke=smoke, plan=PLANS[smoke],
                index=net_study.lab.digest([net_study.lab.digest(r) for r in records]),
                openings=len(rows), comparisons=result, authority='none',
                choices={f:dict(Counter(r[f]['chosen'] for r in rows)) for f in delay.FUTURES},
                outpost_hurt_108_hold={f:sum(r[f]['diversion'] for r in rows) for f in delay.FUTURES},
                scope='hand-coded response and fixed alternatives; synthetic attack frequencies')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--frozen-plan', type=Path)
    args = p.parse_args()
    result = evaluate(args.folder, smoke=args.smoke)
    if args.frozen_plan:
        result['purchase_only'] = purchases(args.frozen_plan, args.folder)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
