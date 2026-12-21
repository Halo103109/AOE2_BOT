"""Evaluate the frozen 0.6.7 auxiliary MLP locally, after GPU validation."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from tools import net_aux, net_choice_job, net_decode, net_emit
from training import net_choice as study, net_policy_eval, net_paired_ci

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/training/ab-net-067-v1'
PUBLIC = ROOT / 'experiments/teachers/ab-net-067-train.json'
MODEL = '6ac68847edfe2816bd5afe70d42007b0394763e7c52e2d4a4e85b497c4fb98b3'
TRAINING = 'd36ac528c39e5b9b81087404d623c1302effa603e90ad14c5c382429bf64de5e'
SOURCES = '2c44703b7dba8d99fa3c89ee004de47145b61d104763ac8c37de477858bff0d6'
CHECKPOINT = '09ce2e3d251d082dc1e88db17165f69a0bb316c0161ca8cf83fc13c399a077d5'
GPU_SCORES = 'edbe5c781891f885786d2ad6f6f0605902b86a093485f56c32a2955bdc2bd4aa'


def check(raw, target):
    if sha256(raw).hexdigest() != target:
        raise ValueError('unrecognized training artifact')
    return raw


def read_model(path):
    model = json.loads(check(path.read_bytes(), MODEL))
    if net_emit.validate(model) != (12, 32) or net_aux.decode(net_aux.render(model)) != model:
        raise ValueError('model does not survive static export')
    return model


def paired_metrics(data, candidate):
    base = data['gate']
    x, labels = data['x'], data['targets']
    simple = base & ~((x[:, 6] < 10) & (x[:, 9] <= 6))
    if np.any(candidate & ~base):
        raise ValueError('policy escalates an original hold')
    actions = lambda values: np.where(values, 7, 4).tolist()
    def evaluate(mask, other):
        return net_policy_eval.evaluate(labels[mask, 3].tolist(), actions(candidate[mask]),
                                        actions(other[mask]))
    comparison = evaluate(base, base)
    vs_simple = evaluate(base, simple)
    gain = study.regret(base, labels) - study.regret(candidate, labels)
    # Preserve complete blocks even if a future legacy policy abstains for a roster.
    if (len(base) % study.SAMPLES
            or not np.all(base.reshape(-1, study.SAMPLES) == base[::study.SAMPLES, None])):
        raise ValueError('legacy gate splits an army block')
    ci = net_paired_ci.interval(gain[base].tolist(), group_size=study.SAMPLES)
    if not math.isclose(ci['mean'], comparison['change']['gain'], abs_tol=1e-10):
        raise ValueError('inconsistent independent evaluations')
    pure = (x[:, 4] == 0) & (x[:, 5] == 0)
    changed = base & ~candidate
    # Opportunity costs of *choosing* the skirmisher instead of the archer.
    lost = -labels[:, 1]
    def delta(mask):
        return float(np.mean(np.where(changed, labels[:, 0], 0)[mask]))
    pure_loss = delta(pure & base)
    old_idle = float(lost[base].mean())
    new_idle = float(np.where(candidate, lost, 0)[base].mean())
    gates = dict(positive_gain=ci['low'] > 0, villager_idle=new_idle <= old_idle,
                 pure_exchange=pure_loss <= 2, beats_simple=vs_simple['change']['gain'] > 0)
    groups = dict(pure=pure, spear=x[:, 4] > 0, scout=x[:, 5] > 0, noisy=data['noisy'],
                  clean=~data['noisy'], low_food=(x[:, 6] < 10) & (x[:, 9] <= 6))
    strata = {name: evaluate(mask & base, base) for name, mask in groups.items()
              if (mask & base).any()}
    return dict(versus_old=comparison, versus_simple=vs_simple, groups=strata,
                paired=ci, mean_tc_idle_penalty_s=dict(old=old_idle, new=new_idle),
                pure_exchange_loss=pure_loss, checks=gates, promote=all(gates.values()))


def receipt(folder):
    model = read_model(folder / 'model.json')
    s = json.loads(check((folder / 'summary.json').read_bytes(), TRAINING))
    sources = json.loads(check((folder / 'sources.json').read_bytes(), SOURCES))
    check((folder / 'checkpoint.pt').read_bytes(), CHECKPOINT)
    job, nb = net_choice_job.notebook(folder)
    if json.loads((folder / 'net_067.ipynb').read_bytes()) != nb:
        raise ValueError('saved training procedure differs from source')
    sets = {}
    for k in ('train', 'valid', 'test'):
        blob = check((folder / (k + '.bin')).read_bytes(), sources[k]['input_sha256'])
        z = study.expand(blob, k)
        with np.load(folder / (k + '.npz'), allow_pickle=False) as archive:
            if (set(archive) != set(z) or any(not np.array_equal(z[q], archive[q]) for q in z)
                    or study.digest({k: z}) != sources[k]['samples']):
                raise ValueError('split changed')
        sets[k] = z
    test = sets.pop('test')
    best = min(s['candidates'], key=lambda a: a['key'])
    loss, changes = study.validation_key(model, sets['valid'])
    if (s['step'] != 2800 or len(s['history']) != 14 or len(s['candidates']) != 12
            or s['id'][1:3] != [job, study.digest(sets)] or best != s['selected']
            or abs(loss - best['key'][0]) > 1e-12 or changes != best['key'][1]):
        raise ValueError('frozen selection cannot be reproduced')
    scores = study.score_policy(model, sets['valid']['x'])
    check(scores.astype('<i8').tobytes(), GPU_SCORES)
    decoded = net_aux.decode(net_aux.render(model))
    direct = study.score_policy(model, test['x'])
    if not np.array_equal(direct, [net_decode.score(decoded, row) for row in test['x'].tolist()]):
        raise ValueError('integer XS transcription drift')
    metrics = paired_metrics(test, study.decisions(model, test))
    return dict(schema='ab.net.choice.v1', job=job, step=s['step'], env=s['env'],
                files={'model.json': MODEL, 'summary.json': TRAINING, 'sources.json': SOURCES,
                       'checkpoint.pt': CHECKPOINT}, candidates=s['candidates'], selected=best,
                valid_scores=GPU_SCORES, data=sources, test=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DATA)
    args = parser.parse_args()
    row = receipt(args.folder)
    if PUBLIC.exists() and json.loads(PUBLIC.read_bytes()) != row:
        raise ValueError('unexpected report drift')
    print(json.dumps(row, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
