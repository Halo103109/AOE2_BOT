"""Finite-horizon fitted action values, pooled across five independent streams of queue arrivals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training.campaign import EXP
from training.pending_world import (ARMS, HORIZON, NATIVE, PULSE, RISK, STATES, check, draw, payoff,
                                    release)
from training.series_check import save

ROOT = EXP.parent
FOLDER = EXP/'pending-v1'
WORK = ROOT/'build/pending'
POLICY = FOLDER/'policy.json'
PILOT = FOLDER/'pilot.json'
SEEDS = (995001, 995002, 995003, 995004, 995005)
N = 4608
SOURCES = ('training/pending_fit.py', 'training/pending_world.py', 'training/rescue.py',
           'training/field_economy.py', 'experiments/lines-v1/kernel.json')


def digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def configuration(seeds, n):
    files = {k: sha256((ROOT/k).read_bytes().replace(b'\r\n', b'\n')).hexdigest() for k in SOURCES}
    return dict(version=1, seeds=list(seeds), per_line=n, horizon=HORIZON, risk=RISK, interval=PULSE,
                arrival_currency='previously_paid', observation='regular_woodline', arms=list(ARMS),
                native=list(NATIVE), loss=.12, sources=files, numpy=np.__version__)


def reduce_rows(s):
    advantage = np.stack([r['gain'] for r in s])
    mean = advantage.mean(axis=0)
    votes = (advantage > 0).sum(axis=0)
    chosen = (mean > 5) & (votes >= 4)
    return dict(gain=np.round(mean, 6).tolist(), votes=votes.tolist(), wait=chosen.tolist())


def episode(scene, turn, state, later):
    """Roll out the selected policy from the next observation, without access to future arrivals."""
    current = payoff(scene, *release(scene, turn))['reward']
    next_reward = payoff(scene, *release(scene, turn+1))['reward']
    if turn == 0:
        following = scene.at(1)['state']
        wait = (following >= 0) & np.asarray(later, bool)[np.maximum(0, following)]
        next_reward = np.where(wait, payoff(scene, *release(scene, 2))['reward'], next_reward)
    keep = state >= 0
    buckets = state[keep]
    counts = np.bincount(buckets, minlength=STATES)
    if (counts == 0).any() or not (np.isfinite(current).all() and np.isfinite(next_reward).all()):
        raise ValueError('insufficient or nonfinite return')

    def mean(v):
        return np.bincount(buckets, weights=v[keep], minlength=STATES)/counts

    a, b = mean(current), mean(next_reward)
    return dict(n=counts.tolist(), send=a.tolist(), delay=b.tolist(), gain=(b-a).tolist())


def stage(seed, n, turn, policy):
    info = {}
    for layer, arm in enumerate(ARMS):
        s = draw([seed, layer], n, layer, balanced=True)
        state = s.at(turn)['state']
        future = policy[arm]['wait'] if turn == 0 else ()
        info[arm] = episode(s, turn, state, future)
    return dict(seed=seed, turn=turn, results=info)


def aggregate(records, turn):
    group = [r for r in records if r['turn'] == turn]
    return {arm: reduce_rows([r['results'][arm] for r in group]) for arm in ARMS}


def write_checkpoint(path, cfg, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(config=cfg, records=records)
    tmp = path.with_suffix('.tmp')
    save(tmp, dict(checksum=digest(data), **data))
    tmp.replace(path)


def recover(path, cfg):
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    if data.pop('checksum', '') != digest(data) or data['config'] != cfg:
        raise ValueError('checkpoint content or run configuration changed')
    return data['records']


def train(path, seeds=SEEDS, n=N, limit=None, verbose=False):
    if len(set(seeds)) != 5 or n < STATES or n % STATES:
        raise ValueError('five distinct streams and balanced state sizes required')
    cfg = configuration(seeds, n)
    records = recover(path, cfg)
    sequence = [(t, s) for t in (1, 0) for s in seeds]
    if [(r['turn'], r['seed']) for r in records] != sequence[:len(records)]:
        raise ValueError('invalid or reordered training steps')
    while len(records) < len(sequence):
        if limit is not None and len(records) >= limit:
            return None
        turn, seed = sequence[len(records)]
        future = aggregate(records, 1) if turn == 0 else {}
        records.append(stage(seed, n, turn, future))
        write_checkpoint(path, cfg, records)
        if verbose:
            print('completed', len(records), '/', len(sequence), 'turn', turn, 'seed', seed, flush=True)
    return dict(config=cfg, complete=len(records), starts=len(seeds)*len(ARMS)*n,
                checkpoint=digest(records), policy={str(t): aggregate(records, t) for t in (0, 1)})


def pilot(n=768):
    parity = check()
    seeds = tuple(range(994911, 994916))
    with TemporaryDirectory() as folder:
        a, b = Path(folder)/'whole.json', Path(folder)/'split.json'
        full = train(a, seeds, n)
        for stop in (3, 7):
            if train(b, seeds, n, limit=stop) is not None:
                raise AssertionError('did not stop at checkpoint')
        restored = train(b, seeds, n)
        if full != restored or a.read_bytes() != b.read_bytes():
            raise AssertionError('different resumed policy')
        try:
            train(b, seeds, n+STATES)
        except ValueError as e:
            if 'configuration' not in str(e):
                raise
        else:
            raise AssertionError('stale checkpoint accepted')
    return dict(parity=parity, starts=full['starts'], sources=full['config']['sources'],
                continuous=digest(full), restored=digest(restored), stops=[3, 7], rejects_wrong_spec=True)


def formal(path=WORK/'fit.json'):
    evidence = json.loads(PILOT.read_text())
    if (evidence['sources'] != configuration(SEEDS, N)['sources'] or not evidence['rejects_wrong_spec']
            or evidence['continuous'] != evidence['restored'] or evidence['parity'] != 4608):
        raise ValueError('repeat pilot with matching inputs')
    model = train(path, verbose=True)
    if train(path) != model:
        raise ValueError('cannot reload policy')
    save(POLICY, model)
    history = recover(path, model['config'])
    save(FOLDER/'traces.json', history)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pilot', 'train'))
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.mode == 'pilot':
        test = pilot()
        save(PILOT, test)
        print(test['parity'], test['continuous'], test['restored'])
    else:
        result = formal()
        print(result['starts'], result['checkpoint'])
        for t, table in result['policy'].items():
            print('turn', t, {k: sum(v['wait']) for k, v in table.items()})
