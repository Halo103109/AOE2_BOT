"""Audit raw numeric pairs, retain per-start endpoint differences and check sampling uncertainty."""
import argparse
from hashlib import sha256
import json

import numpy as np

from training.lines_stress import OPPONENTS
from training.sentry import DEFENSE, FREE
from training.series_check import save
from training.zip_battle import LOCAL, PROTOCOL, REPORT, SIDES, configurations, leader, PLAY

DELTA = REPORT.with_name('zip-pairs.npz')
REVIEW = REPORT.with_name('zip-review.json')
ENDPOINTS = ('gap', 'exposed', 'points', 'losses')
REPS = 4096
STREAM = 174301


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compress(raw, report):
    """Reject missing arms, wrong rotation, silently dropped starts and inconsistent action tallies."""
    plan = list(configurations())
    if report['protocol'] != PROTOCOL or len(report['cells']) != len(plan):
        raise ValueError('incomplete run')
    used, defend, free = set(), [], []
    for cell, (spec, record) in enumerate(zip(plan, report['cells'], strict=True)):
        if spec != record['spec'] or record['index'] != cell:
            raise ValueError('different sampling plan')
        fields = DEFENSE if 'mode' in spec else FREE
        n = spec['n']
        arms = []
        for j, opponent in enumerate(OPPONENTS):
            evidence = record['pairs'][opponent]
            if evidence['leader'] != PLAY[leader(cell, j)].name:
                raise ValueError('unexpected commander')
            blocks = []
            for key in SIDES:
                label = f'cell_{cell}_{opponent}_{key}'
                x = raw[label]
                used.add(label)
                counts = evidence['counts'][key]
                if x.shape != (n, len(fields)) or not np.isfinite(x).all():
                    raise ValueError('bad sample')
                actions = x[:, fields.index('orders')].sum()
                if (counts['scans'] != n*346 or counts['decisions'] != n*24
                        or counts['train']+counts['research'] != actions or counts['wait']+actions != n*24
                        or counts['recalled'] != x[:, fields.index('extra')].sum()):
                    raise ValueError('wrong number of actions or scans')
                points = x[:, fields.index('points')]
                if not np.isin(points, [0, 1/3, .5, 1]).all():
                    raise ValueError('invalid points')
                blocks.append(x)
            arms.append(blocks[1]-blocks[0])
        avg = np.mean(arms, axis=0)
        if fields is DEFENSE:
            defend.append(avg[:, [fields.index(k) for k in ENDPOINTS]])
        else:
            free.append(avg[:, fields.index('points')])
    if used != set(raw):
        raise ValueError('unexpected or missing arrays')
    return dict(defense=np.stack(defend), ffa=np.stack(free))


def resample(pairs, stream, reps=REPS):
    """Resample whole paired starts within each stratum. No resampling of individual opponents."""
    pairs = np.asarray(pairs, dtype=float)
    if pairs.ndim != 2 or pairs.shape[1] < 2 or not np.isfinite(pairs).all():
        raise ValueError('paired rows required')
    rng = np.random.default_rng(stream)
    strata, n = pairs.shape
    mean = float(pairs.mean())
    error = float(np.sqrt((pairs.var(1, ddof=1)/n).sum())/strata)
    boot = np.zeros(reps)
    for row in pairs:
        for k in range(0, reps, 128):
            block = boot[k:k+128]
            block += row[rng.integers(n, size=(len(block), n))].mean(axis=1)/strata
    return dict(mean=round(mean, 6), normal=np.round([mean-1.96*error, mean+1.96*error], 6).tolist(),
                bootstrap=np.round(np.quantile(boot, [.025, .975]), 6).tolist(),
                quantiles=np.round(np.quantile(pairs, [.05, .5, .95]), 6).tolist(),
                lower=int((pairs < -1.e-9).sum()), equal=int((np.abs(pairs) <= 1.e-9).sum()),
                higher=int((pairs > 1.e-9).sum()))


def consistent(pairs, reported, stream, pp=False):
    key, ci, tolerance = ('delta_pp', 'ci95_pp', 5.2e-5) if pp else ('delta', 'ci95', 5.6e-6)
    result = resample(pairs*100 if pp else pairs, stream)
    if not np.allclose([result['mean'], *result['normal']], [reported[key], *reported[ci]],
                       rtol=0, atol=tolerance):
        raise ValueError('main estimate does not match paired observations')
    return result


def audit(samples, data):
    if (samples['defense'].shape != (20, 512, 4) or samples['ffa'].shape != (4, 4096)
            or data['protocol'] != PROTOCOL):
        raise ValueError('wrong shape or version')
    table = data['defense']['overall']['delta']['latch']
    primary = {key: consistent(samples['defense'][:, :, i], table[key], STREAM+i)
               for i, key in enumerate(ENDPOINTS)}
    tests = ('short_strongest', 'short_ring', 'short_random', 'sustained_strongest')
    ffa = {key: consistent(samples['ffa'][i:i+1], data['ffa'][key]['delta']['latch']['points_pp'],
                           STREAM+10+i, pp=True) for i, key in enumerate(tests)}
    return dict(replicates=REPS, initial_stream=STREAM, defense=primary, ffa=ffa,
                paired_sha256=sha256(DELTA.read_bytes()).hexdigest(),
                source_sha256=sha256(REPORT.read_bytes().replace(b'\r\n', b'\n')).hexdigest())


def run(capture=False):
    data = json.loads(REPORT.read_text())
    if capture:
        samples = compress(load(LOCAL/'paired.npz'), data)
        np.savez_compressed(DELTA, **samples)
    result = audit(load(DELTA), data)
    save(REVIEW, result)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--capture', action='store_true', help='compress raw evaluator output first')
    print(run(cli.parse_args().capture)['defense']['gap'])
