"""Recheck the frozen first-step correction against a disjoint set of simulator starts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from tools import (net_credit_errors, net_credit_holdout as holdout, net_credit_job as job,
                   net_reward_data as source, net_reward_freeze as parent,
                   net_reward_report as review, net_study as study)
from tools.net_reward_data import require
from tools.net_reward_freeze import serialize
from tools.net_retreat_data import snapshot
from training import net_credit_panel as panel

PROTOCOL = '531eed3451bbb1fcbd90a20d47c75fb8cbecf477b31c0c2023ab0299337717e0'
PRIMARY = 'relative'
PREVIOUS = 'capital108'


def diagnostic(train, actor, families):
    """Explain the original bias on train only, in bounded reward units."""
    scores = panel.feedback(train, actor['second'])
    scores['trained'] = panel.scorer(actor['first'],train['x'])
    entries = []
    for i, mask in enumerate(train['first_mask']):
        row = {k:{f'{j:02}':float(scores[k][i,j]) for j in np.flatnonzero(mask)}
               for k in ('observed','bootstrap','trained')}
        entries.append(row)
    require(len(entries)==len(families), 'family alignment')
    result = {}
    for family in sorted(set(families)):
        rows = [row for name,row in zip(families,entries) if name==family]
        outcome = net_credit_errors.summarize(rows)
        for key in ('observed','bootstrap','trained'):
            def pick(values):
                j = min(values,key=lambda a:(-values[a],a))
                return source.arena.STARTS[int(j)][0]
            outcome[key] = dict(Counter(pick(r[key]) for r in rows))
        result[family] = outcome
    return result


def verify(task, data, run, smoke, params):
    lanes = panel.LANES
    ident = ['ab.credit.fit.v1', task, [list(q) for q in lanes], panel.STEPS, panel.BATCH, 100]
    require(smoke['job']==task and smoke['trials']==len(lanes) and smoke['steps']==40
            and smoke['resume_exact'] is True, 'resume check missing')
    require(run['id']==ident and run['step']==panel.STEPS and run['job']==task
            and run['environment']['cuda'] and run['environment']['gpu']
            and run['primary']==[PRIMARY,17], 'task, GPU or candidate mismatch')
    require([h['step'] for h in run['history']]==[100,200,300,400]
            and len(run['metrics'])==len(params)==len(lanes), 'missing lanes')
    for h in run['history']:
        require(len(h['loss'])==len(lanes) and all(type(x) in (float,int)
                and math.isfinite(x) and x >= 0 for x in h['loss']), 'loss history')
    neutral = (data['train']['x']==0).all(axis=0)
    for (_,s),model,v in zip(lanes, params,run['metrics'],strict=True):
        q = panel.validate_first(model,data['valid'],s)
        require(q['digest']==v['digest'] and q['hired']==v['hired']
                and math.isclose(q['mean'],v['mean'],rel_tol=0.,abs_tol=1e-9),
                'validation changed')
        require(not np.any(np.asarray(model[0])[:,neutral]), 'unobserved channel')


def freeze(plan):
    folder = plan.parent.parent/'training'/job.STUDY
    manifest, inputs, arrays, old = job.inputs(plan)
    for key, value in inputs.items():
        require((folder/key).read_bytes()==value,'development changed')
    raw = {k:(folder/k).read_bytes() for k in parent.FILES}
    task = manifest['job']
    require(all(raw.values()) and task.encode() in raw['log.txt']
            and b'step 400 max loss' in raw['log.txt'], 'incomplete artifacts')
    report, weights, smoke = [json.loads(raw[k]) for k in parent.FILES[:3]]
    verify(task, arrays, report, smoke, weights)
    models = {(m,s):dict(first=w,second=old[s]['second'])
              for (m,s),w in zip(panel.LANES,weights,strict=True)}
    base = folder.parent/job.original.STUDY
    receipt = json.loads((base/'frozen.json').read_bytes())
    train = job.previous.unpack_rows((base/'train.bin').read_bytes(),'train')
    families = [j['family'] for j in source.batch.protocol()['jobs'] if j['split']=='train']
    chosen = dict(schema='ab.credit.frozen.v1', input=manifest, smoke=smoke, report=report,
                  primary=[PRIMARY,17], original=[PREVIOUS,17], threshold=receipt['threshold'],
                  bias=diagnostic(train,old[17],families),
                  artifacts={k:sha256(v).hexdigest() for k,v in raw.items()}, authority='none')
    snapshot(folder/'frozen.json', serialize(chosen))
    return chosen,models,old


def test_rows(folder):
    plan, entries = study.read(folder,holdout.protocol())
    require(study.lab.digest(plan)==PROTOCOL,'unregistered exercise panel')
    for name in holdout.MODULES:
        raw = Path(__file__).with_name(name+'.py').read_text('utf8')
        require(sha256(raw.encode()).hexdigest()==plan['files']['sources'][name], 'source drift')
    episodes = [(a['job'],source.drill(a,assessment=True)) for a in entries]
    return episodes,study.lab.digest([study.lab.digest(a) for a in entries])


def evaluate(plan, hold):
    folder = plan.parent.parent/'training'/job.STUDY
    require((folder/'frozen.json').is_file(), 'freeze before opening the independent panel')
    receipt, models, old = freeze(plan)
    sessions, index = test_rows(hold)
    all_models = {**models, **{(PREVIOUS,s):m for s,m in old.items()}}
    predictions = review.choices(all_models,sessions)
    selected = {name:p for (name,s),p in predictions.items() if s==17}
    selected['threshold'] = [parent.simple(receipt['threshold'],row) for _,row in sessions]
    for arm in review.FIXED:
        selected[arm] = [review.fixed(arm,row) for _,row in sessions]
    actual = {k:review.play(sessions,p) for k,p in selected.items()}
    comparison = review.compare(actual,seed=77,proposed=PRIMARY,previous=PREVIOUS)
    seeds = {}
    for (m,s),p in predictions.items():
        results = review.play(sessions,p)
        baseline = review.play(sessions,predictions[(PREVIOUS,s)])
        rows = [dict(group=r['group'],family=r['family'],reference=r['reference'],
                     controls={PREVIOUS:b['reference']}) for r,b in zip(results,baseline,strict=True)]
        stats = review.stats(results)
        seeds[f'{m}-{s}'] = dict(mean=stats['overall']['reference'],
                                   purchase=stats['overall']['production'],
                                   digest=stats['digest'],
                                   vs_previous=review.net_reward_ci.intervals(rows,seed=77)[PREVIOUS])
    outcome = dict(schema='ab.credit.assessment.v1', protocol=PROTOCOL, index=index,
                   frozen=sha256(serialize(receipt)).hexdigest(), sensitivity=seeds,
                   attribution=review.diagnostic(sessions,actual[PRIMARY],PREVIOUS),
                   visibility=review.observability(sessions), **comparison)
    snapshot(folder/'test-decisions.json',serialize(actual))
    snapshot(folder/'test-report.json',serialize(outcome))
    return outcome


def stress(plan, exercises):
    """Repeat the old hidden-raid check. These exercises are already known."""
    from tools import net_reward_delay_report as delay

    folder = plan.parent.parent/'training'/job.STUDY
    require((folder/'frozen.json').is_file(), 'freeze all actors before diagnostic')
    receipt, models, old = freeze(plan)
    actors = {name:model for (name,seed),model in models.items() if seed == 17}
    actors[PREVIOUS] = old[17]
    result = delay.compare_purchases(exercises, actors, receipt['input']['job'])
    outcome = dict(schema='ab.credit.delay.v1', authority='none', seed=17,
                   base=job.SOURCE, exercise=delay.PLANS[False],
                   frozen=sha256(serialize(receipt)).hexdigest(), **result)
    snapshot(folder/'timing-report.json', serialize(outcome))
    return outcome


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('development',type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--holdout',type=Path)
    modes.add_argument('--stress',type=Path)
    args = p.parse_args()
    if args.holdout:
        record = evaluate(args.development, args.holdout)
    elif args.stress:
        record = stress(args.development, args.stress)
    else:
        record = freeze(args.development)[0]
    print(json.dumps(record,sort_keys=True,indent=2,allow_nan=False))
