"""Evaluate the prespecified raid models locally, without PyTorch or pickle."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from training.raid_confirm import BATCH, SEEDS, STEPS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'build/colab/raid-confirm.zip'
OUT = ROOT / 'experiments/raid-confirm'
SPLITS = (('standard', 811901, False), ('contact_in_choke', 811902, True))
N = 32768
WAITS = np.arange(0, 20, 2)


def states(n, seed, shift=False):
    u = np.random.default_rng(seed).random((n, 8))
    narrow = (u[:, 2] < 0.45) | shift
    engaged = ((u[:, 3] < 0.55) & ~narrow) | shift
    return np.column_stack((18+u[:, 0]*37, 12+u[:, 1]*22, narrow, engaged,
                            2+np.floor(11*u[:, 4]), u[:, 5], u[:, 6], u[:, 7]))


def expected_late(delta, width, cap):
    """Average clipped delay over U(0, width) and independent U(-4, 4)."""
    def positive(x):
        # Integral of max(0, x + u + v), u in [0,width], v in [0,8].
        def primitive(z):
            return np.maximum(z, 0)**3
        return ((primitive(x+width+8) - primitive(x+width)
                 - primitive(x+8) + primitive(x)) / (48*width))

    start = delta + .35*width - 4
    return np.clip(positive(start) - positive(start-cap), 0, cap)


def expected(x, cap=16, mean_only=False):
    """Analytic conditional expectation of raid_gpu.returns for each legal wait."""
    eta, road, narrow, engaged, workers, spears, urgency, exposed = x.T[:, :, None]
    width = 1+5*narrow+3*engaged
    delta = WAITS+road-eta
    late = (np.clip(delta+.85*width, 0, cap) if mean_only
            else expected_late(delta, width, cap))
    block_prob = .04 + .5*narrow*spears
    loss_prob = (WAITS/18)*spears*(.25+.3*engaged+.3*block_prob)
    denied = workers * (WAITS - .023*WAITS**2) / 110
    return denied - .9*loss_prob - WAITS*spears*.012 - late*(.035+.07*urgency+.06*exposed)


def rule(x):
    margin = x[:, 0] - x[:, 1] - 2 - 5*x[:, 2] - 3*x[:, 3]
    return np.clip(np.floor(margin/2).astype(int), 0, len(WAITS)-1)


def predict(model, x):
    h = x.astype(np.float32) / model['scale']
    params = [(model[f'net.{i}.weight'], model[f'net.{i}.bias']) for i in (0, 2, 4)]
    for i, (weights, bias) in enumerate(params):
        h = h @ weights.T + bias
        if i != len(params)-1:
            h = h / (1+np.exp(-np.clip(h, -80, 80)))
    return h


def summarize(sample):
    mean = sample.mean()
    radius = 1.96 * sample.std(ddof=1) / np.sqrt(len(sample))
    return dict(mean=round(float(mean), 7),
                ci95=[round(float(mean-radius), 7), round(float(mean+radius), 7)])


def load_models(path, version='raid-v1'):
    models, reports, history = [], [], []
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError('CRC error')
        for seed in SEEDS:
            report = json.loads(z.read(f'{seed}/status.json'))
            log = [json.loads(r) for r in z.read(f'{seed}/metrics.jsonl').splitlines()]
            ideal_steps = [1, 200, 201] + list(range(400, STEPS+1, 200))
            best = max(log, key=lambda r: r['validation']['policy'])
            if (report['step'] != STEPS or report['target'] != STEPS
                    or report['resumed_from'] != 200 or report['phase'] != 'completed'
                    or not report['checkpoint_verified'] or report['config']['seed'] != seed
                    or report['config']['version'] != version or report['config']['batch'] != BATCH
                    or best['step'] != report['best_step']
                    or any(r['config'] != report['config'] for r in log)
                    or [r['step'] for r in log] != ideal_steps
                    or any(not z.getinfo(f'{seed}/{f}.pt').file_size for f in ('best', 'last'))):
                raise ValueError(f'bad run: {seed}')
            with np.load(io.BytesIO(z.read(f'{seed}/weights.npz')), allow_pickle=False) as packed:
                model = dict(packed)
            if not all(np.isfinite(v).all() for v in model.values()):
                raise ValueError('nonfinite model data')
            probe = model.pop('probe')
            ref = model.pop('expected')
            err = float(np.max(np.abs(predict(model, probe)-ref)))
            if err > 1e-5:
                raise ValueError(f'inference mismatch: {err}')
            reports.append(dict(seed=seed, best_step=report['best_step'],
                                max_export_error=err, gpu=report['gpu'], torch=report['torch'],
                                cuda=report['cuda'], peak_mib=report['peak_mib']))
            for r in log:
                history.append((seed, r['step'], r['loss'], r['validation']['policy'],
                                r['validation']['rule'], r['best_step']))
            models.append(model)
    return models, reports, history


def evaluate_group(x, models):
    rows = np.arange(len(x))
    actions = np.array([predict(w, x).argmax(axis=1) for w in models])
    baselines = {'rule': rule(x), 'mean_delay': expected(x, mean_only=True).argmax(axis=1),
                 'now': np.zeros(len(x), dtype=int), 'wait10': np.full(len(x), 5)}
    result = {}
    for cap in (16, 32):
        utility = expected(x, cap)
        observed = utility[rows, actions]
        base = {k: utility[rows, a] for k, a in baselines.items()}
        averages = observed.mean(axis=0)
        diff = observed - base['rule']
        per_seed = diff.mean(axis=1)
        effect = summarize(diff.mean(axis=0))
        result[str(cap)] = {
            'mean': {k: round(float(v.mean()), 7) for k, v in
                     dict(base, learned=averages, oracle=utility.max(axis=1)).items()},
            'gain_vs_rule': effect,
            'gain_vs_mean_delay': summarize(averages-base['mean_delay']),
            'gain_per_seed': per_seed.round(7).tolist(),
            'pass_vs_rule': bool(np.all(per_seed > 0) and effect['ci95'][0] > 0),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    models, reports, history = load_models(args.source)
    result = {'archive_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest(),
              'train_steps': STEPS, 'batch': BATCH, 'runs': reports}
    for label, seed, shift in SPLITS:
        table = evaluate_group(states(N, seed, shift), models)
        result[label] = dict(seed=seed, n=N, caps=table)
        print(label, table)
    result['passed'] = all(result[label]['caps']['16']['pass_vs_rule'] for label, _, _ in SPLITS)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (args.out / 'learning.csv').open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['seed', 'step', 'loss', 'validation_policy', 'validation_rule', 'best_step'])
        out.writerows(history)


if __name__ == '__main__':
    main()
