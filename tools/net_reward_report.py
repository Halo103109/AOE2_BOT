"""Evaluate frozen policies and audit alternative scores on the independent follow-up."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from tools import (net_reward_arena as arena, net_reward_audit as audit, net_reward_ci,
                   net_reward_data as data, net_reward_diversity, net_reward_freeze as locked,
                   net_reward_job as job, net_reward_production)
from tools.net_retreat_data import snapshot
from tools.net_reward_data import require
from training import net_reward_panel as panel

FIXED = ('save_idle_idle', 'worker_protect_protect', 'army_attack_attack',
         'army_protect_protect', 'army_regroup_regroup')
DIAGNOSTICS = ('workers', 'delivered', 'troops')
PROPOSED = locked.PROPOSED
BASELINE = locked.BASELINE


def fixed(name, row):
    return locked.canonical(row, *divmod(data.PATHS.index(name), 4))


def choices(candidates, episodes):
    """Construct the actor inputs explicitly. Do not pass rewards or the scenario label."""
    visible = {k: np.asarray([row[k] for _, row in episodes])
               for k in ('x','next_x','first_mask','second_mask')}
    return {name: list(zip(a.tolist(), b.tolist(), strict=True))
            for name, model in candidates.items() for a, b in [panel.decisions(model, visible)]}


def play(episodes, actions):
    """Read each chosen path once. Its 144s ledger is never an actor input."""
    require(len(actions) == len(episodes) > 0, 'wrong number of predictions')
    results = []
    for (j, r), (a, b) in zip(episodes, actions, strict=True):
        require(0 <= a < len(arena.STARTS) and 0 <= b < len(arena.POSTURES)
                and (a,b) == locked.canonical(r, a, b), 'action was unavailable')
        i = a*4+b
        production, first = arena.STARTS[a]
        values = {}
        for name in arena.PRODUCTION:
            ai, bi = locked.canonical(r, arena.STARTS.index((name,first)), b)
            values[name] = r['reference'][ai*4+bi]
        results.append(dict(group=str(j['seed']), family=j['family'], production=production,
                            first=first, second=arena.POSTURES[b], order=i,
                            first_orders=sum(r['first_mask']), second_orders=sum(r['second_mask'][a]),
                            reference=r['reference'][i], values=values,
                            **{k:r[k][i] for k in DIAGNOSTICS}))
    return results


def means(rows):
    def avg(key):
        return math.fsum(r[key] for r in rows)/len(rows)
    swaps = net_reward_production.summarize([dict(chosen=r['production'], values=r['values'])
                                             for r in rows])
    return dict(rows=len(rows), **{k:avg(k) for k in ('reference', *DIAGNOSTICS)},
                production=swaps, no_choice_second=sum(r['second_orders']==1 for r in rows),
                paths=dict(sorted(Counter(data.PATHS[r['order']] for r in rows).items())))


def stats(rows):
    return dict(overall=means(rows),
                families={f:means([r for r in rows if r['family']==f])
                          for f in sorted(set(r['family'] for r in rows))},
                digest=sha256(bytes(r['order'] for r in rows)).hexdigest())


def compare(evaluated, *, draws=2000, seed=76, proposed=PROPOSED, previous=BASELINE):
    """Paired by opening, never by trajectory. Use the prespecified primary, even if worse."""
    primary = evaluated[proposed]
    controls = {k:v for k,v in evaluated.items() if k != proposed}
    for control in controls.values():
        require(len(primary) == len(control) and
                all((a['group'],a['family']) == (b['group'],b['family'])
                    for a,b in zip(primary,control)), 'controls must use the same openings')
    paired = [dict(**r, controls={k:c[i]['reference'] for k,c in controls.items()})
              for i,r in enumerate(primary)]
    intervals = net_reward_ci.intervals(paired, draws=draws, seed=seed)
    diversity = net_reward_diversity.summarize(paired)
    policy = {k:stats(v) for k,v in evaluated.items()}
    problems = []
    for name, item in intervals.items():
        if item['ci95'][0] <= 0:
            problems.append('lower-bound:'+name)
    for family, result in policy[proposed]['families'].items():
        for key in ('reference','workers'):
            if result[key] < policy[previous]['families'][family][key]:
                problems.append(f'family:{family}:{key}')
    if diversity['all']['paths'] <= 1:
        problems.append('constant-policy')
    return dict(proposed=proposed, previous=previous, policy=policy, ci95=intervals, draws=draws,
                bootstrap_seed=seed, diversity=diversity, problems=problems,
                passed_numerical_checks=not problems, authority='none')


def observability(episodes):
    """Optimistic sample-specific cost of indistinguishable initial observations."""
    from tools import net_reward_visibility
    rows = []
    for _, r in episodes:
        values = {}
        for i, ok in enumerate(r['first_mask']):
            if ok:
                key = '_'.join(arena.STARTS[i])
                values[key] = max(r['reference'][4*i+j] for j, valid in enumerate(r['second_mask'][i])
                                  if valid)
        rows.append(dict(view=r['x'], values=values))
    return net_reward_visibility.summarize(rows)


def diagnostic(episodes, predictions, method):
    """Compare the reward and the frozen actor to the same feasible alternatives."""
    from tools import net_reward_alignment, net_reward_regret
    rows = []
    for (j, r), chosen in zip(episodes, predictions, strict=True):
        require(chosen['group'] == str(j['seed']), 'unexpected attribution group')
        rows.append(dict(family=j['family'], picked=data.PATHS[chosen['order']],
                         **audit.scores(r, method)))

    def summarize(group):
        gaps = net_reward_regret.summarize(group)
        same = net_reward_alignment.summarize(group)
        require(math.isclose(gaps['total'], same['future_gap'], abs_tol=1e-9)
                and math.isclose(gaps['total'], math.fsum(gaps[k] for k in ('production','first','second')),
                                 abs_tol=1e-9)
                and gaps['optimal'] == same['agree'] + same['future_only'],
                'inconsistent attribution')
        return dict(gaps=gaps, alignment=same)

    return dict(overall=summarize(rows),
                families={f:summarize([r for r in rows if r['family']==f])
                          for f in sorted(set(r['family'] for r in rows))})


def evaluate(plan):
    folder = plan.parent.parent/'training'/job.STUDY
    permit = folder/'frozen.json'
    require(permit.is_file(), 'freeze all selections first')
    receipt, models = locked.freeze(plan)
    candidates = (folder/'candidates.json').read_bytes()
    require(sha256(candidates).hexdigest() == receipt['artifacts']['candidates.json'],
            'candidate file changed')
    episodes, meta = data.read(plan, ('test',))
    actions = choices(models, episodes)
    actions['threshold'] = [locked.simple(receipt['threshold'], r) for _,r in episodes]
    for name in FIXED:
        actions[name] = [fixed(name, r) for _,r in episodes]
    evaluated = {k:play(episodes, preds) for k,preds in actions.items()}
    report = compare(evaluated)
    # Secondary analysis only. Do not use the other seeds to replace a validation winner.
    candidates = dict(zip([f'{m}-{s}' for m,s in panel.TRIALS], json.loads(candidates), strict=True))
    seeds = {}
    for name, pairs in choices(candidates, episodes).items():
        rows = play(episodes, pairs)
        seeds[name] = dict(mean=math.fsum(r['reference'] for r in rows)/len(rows),
                           hired=sum(r['production']=='army' for r in rows),
                           digest=sha256(bytes(r['order'] for r in rows)).hexdigest())
    for name, index in receipt['summary']['selected'].items():
        tag = name+'-'+str(panel.TRIALS[index][1])
        require(seeds[tag]['digest'] == report['policy'][name]['digest'], 'selection drift')
    attribution = {m:diagnostic(episodes, evaluated[m], m) for m in panel.METHODS}
    details = dict(attribution=attribution, schema='ab.reward.holdout.v1', frozen=sha256(permit.read_bytes()).hexdigest(),
                   test=meta, seeds=seeds, visibility=observability(episodes), **report)
    snapshot(folder/'test-decisions.json', locked.serialize(evaluated))
    snapshots = {'selection':receipt, 'report':details, 'audit':audit.review(episodes,meta)}
    for name, result in snapshots.items():
        snapshot(folder/(name+'-report.json'), locked.serialize(result))
    return snapshots


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    result = evaluate(parser.parse_args().plan)['report']
    print(json.dumps({k:result[k] for k in ('problems','ci95','seeds')},indent=2))
