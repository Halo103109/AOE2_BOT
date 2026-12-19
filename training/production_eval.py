"""Evaluate frozen campaign-v3 actors. NumPy only. See docs/production-protocol.md."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from training.campaign import EXP, TABLE, TEST
from training.matches import LAYOUTS, V2, legacy, run
from training.prepare_campaign import RESERVE
from training.production import LABELS, ACTIONS, SCALE, actor, quantize

DATA = EXP/'campaign-v3'
ARCHIVE = EXP.parent/'build/colab/ppo-production.zip'
SEEDS = (6101, 6201, 6301, 6401, 6501)
PRIMARY = ('duel', 'two_teams', 'three_way')
BATCH = 2048
STEPS = 320
FINGERPRINT = '8800d4c15181022a089af982c65997b894ad148e2c36400166135342d1b3218a'


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def unpack(archive, dest, *, seeds=SEEDS, fingerprint=FINGERPRINT, version='production-ppo-v3'):
    """Use the JSON exports only. Never deserialize executable checkpoint contents."""
    models, history = [], []
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('invalid archive')
        for seed in seeds:
            config = json.loads(z.read(f'{seed}/actor.json'))
            progress = json.loads(z.read(f'{seed}/progress.json'))
            metrics = json.loads(z.read(f'{seed}/metrics.json'))
            setup = config['config']
            if (progress['config'] != setup or setup['seed'] != seed
                    or setup['version'] != version or setup['source'] != fingerprint
                    or setup['batch'] != BATCH or progress['step'] != STEPS
                    or not progress.get('checkpoint_verified') or progress['phase'] != 'completed'
                    or progress['games'] != STEPS*BATCH or progress['target'] != STEPS
                    or config['features'] != LABELS or config['actions'] != ACTIONS
                    or [m['step'] for m in metrics] != [1]+list(range(10, STEPS+1, 10))
                    or config['scale'] != SCALE or not z.getinfo(f'{seed}/checkpoint.pt').file_size):
                raise ValueError(f'incomplete or wrong run for seed {seed}')
            w = np.asarray(config['weights'])
            quantize(w)
            models.append(w)
            for r in metrics:
                history.append([seed, r['step'], r['loss'], r['entropy'],
                                r['sampled_margin'], r['value_mse']])
    dest.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(history).all():
        raise ValueError('training reported non-finite metrics')
    with (dest/'learning.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('seed', 'step', 'loss', 'entropy', 'sampled_margin', 'value_mse'))
        writer.writerows(history)
    spec = dict(source=fingerprint, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                seeds=seeds, batch=BATCH, updates=STEPS, games=BATCH*STEPS*len(seeds),
                scale=SCALE, actions=ACTIONS, features=LABELS)
    save(dest/'actors.json', dict(spec, weights=[w.tolist() for w in models]))
    save(dest/'policy.json', dict(spec, weights=np.mean(models, axis=0).tolist()))


def stratified(diffs):
    """Equal-weight strata with independent starts. Keep all observations in each pair together."""
    means = np.array([x.mean() for x in diffs])
    var = sum(x.var(ddof=1)/len(x) for x in diffs)/len(diffs)**2
    mean = means.mean()*100
    interval = 1.96*np.sqrt(var)*100
    return dict(delta_pp=round(float(mean), 4),
                ci95_pp=np.round([mean-interval, mean+interval], 4).tolist())


def old(env):
    return legacy(env, V2)


def evaluate(models, stage):
    if stage == 'reserve':
        source = json.loads((DATA/'reserve.json').read_text())
        labels, start, n = tuple(RESERVE), 931000, 2048
    elif stage == 'development':
        source = TABLE['traces']
        labels, start, n = TEST, 821000, 512
    else:
        raise ValueError(stage)
    if not np.isfinite(models).all() or models.shape != (5, len(LABELS), len(ACTIONS)):
        raise ValueError('incorrect replicas')
    candidate = actor(quantize(np.mean(models, axis=0)))
    individuals = [actor(quantize(w)) for w in models]
    report = dict(stage=stage, n=n, seeds=SEEDS, scenes={})
    rows = {}
    for i, name in enumerate(labels):
        scene = {}
        for j, layout in enumerate(LAYOUTS):
            seed = start+100*i+j
            def score(w, opponent=legacy):
                return run(layout, seed, n, w, opponent, traces=(name,), source=source)[0]
            base = score(old)
            points = score(candidate)
            diff = points-base
            res = dict(seed=seed, old=round(float(base.mean()), 6),
                       new=round(float(points.mean()), 6), improved=int((diff > 0).sum()),
                       regressed=int((diff < 0).sum()),
                       first_regression=int(np.flatnonzero(diff < 0)[0]) if (diff < 0).any() else None,
                       **stratified([diff]))
            if layout in PRIMARY:
                res['by_seed_pp'] = [round(float((score(w)-base).mean()*100), 4) for w in individuals]
                d2 = score(candidate, old)-score(old, old)
                res['vs_v2'] = stratified([d2])
            else:
                d2 = None
            rows[layout, name] = (base, points, diff, d2)
            scene[layout] = res
            print(name, layout, res['delta_pp'], res['ci95_pp'], flush=True)
        report['scenes'][name] = scene

    def summarize(layouts):
        sample = [rows[label, name] for label in layouts for name in labels]
        summary = dict(old=round(float(np.mean([r[0] for r in sample])), 6),
                       new=round(float(np.mean([r[1] for r in sample])), 6),
                       **stratified([r[2] for r in sample]))
        if all(r[3] is not None for r in sample):
            summary['vs_v2'] = stratified([r[3] for r in sample])
            summary['by_seed_pp'] = np.mean([report['scenes'][name][key]['by_seed_pp']
                                             for key in layouts for name in labels], axis=0).round(4).tolist()
        return summary
    report['by_layout'] = {k: summarize([k]) for k in LAYOUTS}
    report['primary'] = summarize(PRIMARY)
    if stage == 'reserve':
        report['passed'] = (report['primary']['ci95_pp'][0] > 0
                            and report['by_layout']['duel']['ci95_pp'][0] >= -2)
    print(stage, report['primary'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack', type=Path, help='validate the GPU ZIP and export numeric actors')
    parser.add_argument('--stage', choices=('development', 'reserve'))
    parser.add_argument('--out', type=Path, default=DATA)
    args = parser.parse_args()
    if not args.unpack and not args.stage:
        parser.error('choose --unpack or --stage')
    if args.unpack:
        unpack(args.unpack, args.out)
    if args.stage:
        spec = json.loads((args.out/'actors.json').read_text())
        w = np.array(spec['weights'])
        if list(SEEDS) != spec['seeds'] or spec['source'] != FINGERPRINT:
            raise ValueError('models do not match the protocol')
        result = evaluate(w, args.stage)
        result['actors_sha256'] = hashlib.sha256((args.out/'actors.json').read_bytes()
                                                .replace(b'\r\n', b'\n')).hexdigest()
        save(args.out/f'{args.stage}-report.json', result)


if __name__ == '__main__':
    main()
