"""Evaluate the fixed Colab selection against intact groups, using quantized scores."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from tools import net_retreat_data as data, net_lure, net_decode, net_emit, net_fire_xs
from training import net_retreat as rt, net_choice


def recheck(folder):
    meta = json.loads((folder / 'sources.json').read_bytes())
    s = json.loads((folder / 'summary.json').read_bytes())
    m = json.loads((folder / 'model.json').read_bytes())
    if net_emit.validate(m) != (12, 32) or net_decode.decode(net_emit.render(m)) != m:
        raise ValueError('model export')
    panels = {k: rt.decode_fire((folder / (k + '.bin')).read_bytes(), k) for k in ('train', 'valid')}
    arms = [[a, seed] for a in ('delta', 'robust', 'auxiliary', 'precision') for seed in (17, 41, 73)]
    if (meta['digest'] != rt.digest(panels) or len(meta['sources']) != 60
            or s['id'] != ['ab.net.fire.v1', meta['job'], meta['digest'], arms, 2000, 512]
            or s['step'] != 2000 or [e['step'] for e in s['history']] != list(range(100, 2001, 100))):
        raise ValueError('job identity')
    for j, (entry, config) in enumerate(zip(s['candidates'], arms, strict=True)):
        best = min((row['validation'][j], row['step']) for row in s['history'])
        if [entry['arm'], entry['seed']] != config or best != (entry['key'], entry['step']):
            raise ValueError('candidate did not use its best checkpoint')
    selected = min(s['candidates'], key=lambda e: (e['key'], e['step']))
    score, calls = rt.fire_key(m, panels['valid'])
    if (s['selected'] != selected or abs(score - selected['key'][0]) > 1.e-14
            or calls != selected['key'][1] or not np.isfinite(score)):
        raise ValueError('validation score')
    return m, s, panels


def scores(model, x, *, codec=net_fire_xs):
    source = codec.render(model)
    copy = codec.decode(source)
    if copy != model:
        raise ValueError('XS parameter mismatch')
    ref = net_choice.score_policy(model, x)
    restored = np.array([net_decode.score(copy, row.tolist()) for row in x], dtype='<i8')
    if not np.array_equal(restored, ref):
        raise ValueError('integer XS mismatch')
    return sha256(restored.tobytes()).hexdigest()


def heldout(folder, files):
    m, s, panels = recheck(folder)
    cases, sources = [], []
    if len(files) != net_lure.SPLITS['test']:
        raise ValueError('incomplete test shards')
    for i, path in enumerate(files):
        rows, fp = data.read_part(path, 'test', i)
        cases.extend(rows)
        sources.append(dict(split='test', part=i, sha256=fp))
    raw = rt.serialize(cases)
    panel = rt.decode_fire(raw, 'test')
    all_x = np.concatenate([x['x'] for x in (*panels.values(), panel)])
    if len(set(map(tuple, all_x))) != len(all_x):
        raise ValueError('overlapping contexts')
    signatures = {k: scores(m, d['x']) for k, d in {**panels, 'test': panel}.items()}
    return cases, panel, s, rt.decisions(m, panel), signatures, sources, raw


def summary(cases, panel, policy):
    y, x = panel['targets'], panel['x']
    arms = {**rt.baselines(panel), 'model': policy}
    effects = {k: y[:, 3] * decision for k, decision in arms.items()}
    totals = {}
    for k, decision in arms.items():
        combat = [q['leave' if flag else 'stay'] for case, flag in zip(cases, decision, strict=True)
                  for q in case['samples']]
        totals[k] = dict(regret=float(rt.regret(decision, y).mean()),
                         withdrawals=int(decision.sum()), gain=float(effects[k].mean()),
                         **{name: sum(r[name] for r in combat) for name in ['lost', 'kills', 'villagers']})
    groups = {}
    for j, name in enumerate((*net_lure.TROOPS, *net_lure.DEFENSES)):
        mask = x[:, j] == 8
        groups[name] = dict(n=int(mask.sum()), withdrawals=int(policy[mask].sum()),
                            relative=float((effects['model'] - effects['range'])[mask].mean()))
    return totals, groups, effects


def evaluate(folder, files):
    from training.net_fire_ci import interval
    cases, panel, s, policy, signatures, sources, raw = heldout(folder, files)
    totals, groups, effects = summary(cases, panel, policy)
    intervals = {k: interval((effects['model'] - v).tolist())
                 for k, v in effects.items() if k != 'model'}
    checks = dict(benefit=all(v['low'] > 0 for v in intervals.values()),
                  subgroups=min(v['relative'] for v in groups.values()) >= -.02,
                  loss=totals['model']['lost'] <= totals['attack']['lost'],
                  economy=4 * totals['model']['villagers'] >= 3 * totals['attack']['villagers'])
    names = ('train.bin', 'valid.bin', 'net_068.ipynb', 'model.json', 'summary.json',
             'checkpoint.pt', 'sources.json', 'log.txt')
    return dict(schema='ab.fire.assessment.v1', job=s['id'][1], env=s['env'], steps=s['step'],
                selected=s['selected'], candidates=s['candidates'], signatures=signatures,
                files={k: sha256((folder / k).read_bytes()).hexdigest() for k in names},
                test=dict(n=len(cases), paired_trials=6*len(cases), sha256=sha256(raw).hexdigest(),
                          sources=sources, totals=totals, groups=groups, intervals=intervals,
                          checks=checks, eligible=all(checks.values())), mode='observe')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('files', nargs=net_lure.SPLITS['test'], type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.files), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
