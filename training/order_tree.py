"""Cost-sensitive compression of one-shot decisions with restricted reports."""
import argparse
import hashlib
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from tools.per_program import Program, setg
from tools.per_vm import Reader, Machine
from training.raid_eval import WAITS
from training.raid_world import CELLS, World, draw
from training.series_check import save
from training.stopping import (OUT, TRAIN, features, fingerprint, forward, read_actors,
                               training_set, dataset_id)

DEST = OUT.parent/'order-v1'
MIN_LEAF = 96
DEPTH = 6
EARLY = ('eta', 'road', 'choke', 'contact', 'woodcutters', 'guards', 'gold', 'reserve', 'margin')
LOCAL = ('raiders', 'melee', 'incoming', 'gold', 'reserve', 'balance', 'edge')
FULL = tuple(dict.fromkeys(EARLY+LOCAL+('miners', 'due')))
SCHEMAS = {'eight': EARLY, 'full': FULL, 'local': LOCAL, 'direct': LOCAL}
INPUTS = dict(zip(LOCAL, range(301, 301+len(LOCAL))))
ORDER = 310
DIRECT_SHA = '68a4108bbc2cae8beea6770d7478b55604d08425ea60d548f09485bec351c8a0'


def first(scene):
    world = World(scene, 18)
    world.simulate(seconds=1, record=True, verify=True)
    return world.records[0]


def table(obs):
    if obs.ndim != 2 or obs.shape[1] != 19 or not np.all(obs[:, 8] == 0):
        raise ValueError('need an initial report')
    return {key: np.rint(value).astype(int) for key, value in dict(
        eta=obs[:, 0], road=obs[:, 1], choke=obs[:, 2], contact=obs[:, 3],
        woodcutters=obs[:, 4], guards=obs[:, 5]*3, gold=obs[:, 14], reserve=obs[:, 16],
        margin=obs[:, 0]-obs[:, 1]-2-5*obs[:, 2]-3*obs[:, 3],
        raiders=obs[:, 9], melee=obs[:, 11], incoming=obs[:, 13], miners=obs[:, 15],
        due=obs[:, 17], balance=obs[:, 9]+obs[:, 16]-obs[:, 13], edge=obs[:, 9]-obs[:, 11]
    ).items()}


def fit(observation, y, schema, depth=DEPTH, min_leaf=MIN_LEAF):
    """Maximize expected policy value, using explained variance only to break ties."""
    if (depth < 0 or min_leaf < 1 or y.ndim != 2 or y.shape[1] != len(WAITS)
            or not np.isfinite(y).all() or not len(y)):
        raise ValueError('invalid training labels or tree budget')
    columns = table(observation)
    if len(y) != len(observation):
        raise ValueError('mismatched training observations')
    y = y.astype(np.float64)
    y -= y[:, :1].copy()

    def recurse(ids, remaining):
        v, n = y[ids], len(ids)
        total = v.sum(axis=0)
        best = None
        if remaining > 0 and n >= min_leaf*2:
            for key in SCHEMAS[schema]:
                x = columns[key][ids]
                values, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
                idx = idx.ravel()
                lower = counts.cumsum()
                eligible = np.flatnonzero((lower >= min_leaf) & (n-lower >= min_leaf))
                if not len(eligible):
                    continue
                sums = np.stack([np.bincount(idx, weights=a) for a in v.T], axis=1).cumsum(axis=0)
                left, nl = sums[eligible], lower[eligible]
                right, nr = total-left, n-nl
                gain = left.max(axis=1)+right.max(axis=1)-total.max()
                explained = (left**2).sum(axis=1)/nl+(right**2).sum(axis=1)/nr-(total**2).sum()/n
                for j in range(len(eligible)):
                    rank = (round(float(gain[j]), 8), round(float(explained[j]), 8))
                    if rank > (0., 0.) and (best is None or rank > best[0]):
                        best = rank, key, int(values[eligible[j]])
        if best is None:
            return dict(n=n, wait=int(WAITS[total.argmax()]))
        _, key, cut = best
        mask = columns[key][ids] <= cut
        return dict(n=n, key=key, cut=cut, left=recurse(ids[mask], remaining-1),
                    right=recurse(ids[~mask], remaining-1))

    return recurse(np.arange(len(y)), depth)


def leaves(node, path=()):
    if 'wait' in node:
        yield path, node['wait']
    else:
        for side, op in (('left', '<='), ('right', '>')):
            yield from leaves(node[side], path+((node['key'], op, node['cut']),))


def choose(tree, obs):
    values = table(obs)
    out = np.full(len(obs), -1)

    def visit(node, rows):
        if 'wait' in node:
            out[rows] = node['wait']
        else:
            test = values[node['key']][rows] <= node['cut']
            visit(node['left'], rows[test])
            visit(node['right'], rows[~test])
    visit(tree, np.arange(len(obs)))
    if not np.isin(out, WAITS).all():
        raise ValueError('invalid tree output')
    return out//2


def compile_per(tree):
    p = Program()
    p.section('Lab fixture only. Populate all inputs from one report before evaluating.')
    for name, goal in INPUTS.items():
        p.section(f'Goal {goal} = {name}')
    p.section(f'Goal {ORDER} = chosen wait in seconds. This fragment issues no movement orders.')
    for path, seconds in leaves(tree):
        facts = [f'(up-compare-goal {INPUTS[k]} c:{op} {value})' for k, op, value in path]
        p.rule(facts or ['(true)'], [setg(ORDER, seconds)])
    return p.text()


def verify(reader, tree, obs):
    state = Machine(reader, len(obs))
    values = table(obs)
    for k, g in INPUTS.items():
        state.goals[g][:] = values[k]
    state.goals[ORDER][:] = -1
    state.scan({})
    np.testing.assert_array_equal(state.goals[ORDER], choose(tree, obs)*2)
    return state.goals[ORDER]//2


def query(models, observation):
    x = features(observation)
    return np.stack([forward(model, 'plan', x) for model in models]).mean(axis=0)


def labels(cache=None):
    direct = np.concatenate([first(draw(TRAIN, 891200+i, *c)) for i, c in enumerate(CELLS)])
    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as f:
            if f['version'].item() != fingerprint():
                raise ValueError('stale training source')
            x, u, dataset = f['x'], f['u'], f['dataset'].item()
    else:
        arrays = training_set()
        x, u = arrays[0][:, 0], arrays[1]
        dataset = dataset_id(arrays)
        if cache is not None:
            cache.parent.mkdir(exist_ok=True, parents=True)
            np.savez(cache, x=x, u=u, version=fingerprint(), dataset=dataset)
    np.testing.assert_array_equal(x, features(direct))
    if hashlib.sha256(u.astype('<f4').tobytes()).hexdigest() != DIRECT_SHA:
        raise ValueError('local counterfactual outcomes differ from the reference')
    return direct, u, dataset


def train(dest=DEST, cache=None):
    models = read_actors()
    obs = np.concatenate([first(draw(TRAIN, 915100+i, *c)) for i, c in enumerate(CELLS)])
    pred = query(models, obs)
    trees = {name: fit(obs, pred, name) for name in ('eight', 'full', 'local')}
    direct, y, dataset = labels(cache)
    trees['direct'] = fit(direct, y, 'direct')
    script = compile_per(trees['local'])
    reader = Reader(script)
    verify(reader, trees['local'], obs)
    dest.mkdir(exist_ok=True, parents=True)
    save(dest/'trees.json', dict(dataset=dataset, outcomes_sha256=DIRECT_SHA,
                                  min_leaf=MIN_LEAF, depth=DEPTH, trees=trees))
    (dest/'wait.per').write_text(script, encoding='ascii', newline='\n')
    return {name: len(list(leaves(t))) for name, t in trees.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--out', type=Path, default=DEST)
    arg = cli.parse_args()
    print(train(arg.out, arg.cache))
