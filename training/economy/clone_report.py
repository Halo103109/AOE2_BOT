"""Recheck local fingerprints, CPU inference and early economic behavior."""
from argparse import ArgumentParser
from pathlib import Path
from tools.net_eco_pairs import summarize
from tools.net_eco_verify import verify
from . import batch, holdout, labels, reinforce, trials


def clone_report(out):
    data = batch.read(out/'paired.json')
    fit = batch.read(out/'clone/result.json')
    info = batch.read(out/'clone/info.json')
    receipt = batch.read(out/'clone/receipt.json')
    proof = verify(data, fit)
    if info['job'] != fit['job'] or receipt['job'] != fit['job'] or not info['smoke']['resume_exact']:
        raise ValueError('invalid training receipt')
    arms = ('A', 'B', 'C0', 'C')
    rows = []
    for arm in arms:
        model = reinforce.model_at(out, arm, 0) if arm.startswith('C') else None
        rows.extend(labels.records(out/('dev-'+arm), trials.development(arm, model)))
    if any(len({r['start'] for r in rows if r['seed'] == seed and r['slot'] == slot}) != 1
           for seed in range(801000, 801016) for slot in (1, 2)):
        raise ValueError('initial states differ')
    comparisons = {}
    for t in ('1200.0','1500.0'):
        frames = holdout.measurements(rows, t)
        table = comparisons[t] = {}
        for a in ('A','B','C0'):
            q = summarize(frames, baseline=a, treatment='C')
            table[a] = {**q, 'metrics': {k: v for k, v in q['metrics'].items() if k in (
                'delivered','villagers','trained','military','feudal_capped_s','castle','idle_need_s',
                'blocked_s','lost_villagers','no_army','reward')}}
    return dict(schema='ab.eco.clone.audit.v1', environment=info, receipt=receipt,
                train=len(data['train']), valid=len(data['valid']), episodes=len(rows),
                initialization=fit['seeds'], steps=fit['step'], selected=proof,
                models=len(fit['models']), records=batch.digest(rows),
                sample={k: batch.read(out/k/'summary.json') for k in ('expanded','demonstrations')},
                selected_model={a:batch.digest(reinforce.model_at(out,a,0)) for a in ('C','C0')},
                comparisons=comparisons, scope='development only; no release decision')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('report', type=Path)
    args = p.parse_args()
    batch.save(args.report, clone_report(args.directory))
