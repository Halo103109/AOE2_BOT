"""Observable state and NumPy inference for the one-shot and optimal stopping arms."""
import hashlib
import json
from pathlib import Path

import numpy as np

from training.raid_eval import WAITS, predict
from training.raid_pack import read
from training.raid_world import CELLS, World, draw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/stopping-v1'
SEEDS = (9121, 9221, 9321, 9421, 9521)
TRAIN = 4096
WARM, TARGET, BATCH = 100, 1600, 2048
VERSION = 'stopping-v1'
SCALES = np.array([55, 34, 1, 1, 12, 1, 1, 1, 18, 5, 5, 4, 4, 6, 200, 12, 2, 34, 5], np.float32)
D = len(SCALES)+4
ARCH = {'plan': (D, 96, 64, 10), 'stop': (D, 96, 64, 1)}
FILES = ('training/campaign.py', 'training/production.py', 'training/lines.py',
         'training/field_economy.py', 'training/raid_world.py', 'training/raid_confirm.py',
         'training/raid_eval.py', 'training/raid_pack.py', 'training/stopping.py', 'training/stopping_gpu.py',
         'experiments/campaign-v2/inputs.json', 'experiments/counters-v1/policy.json',
         'experiments/lines-v1/kernel.json', 'experiments/lines-v1/policy.json',
         'experiments/raid-duration/inference.npz')


def fingerprint():
    h = hashlib.sha256()
    for file in FILES:
        data = (ROOT/file).read_bytes()
        h.update(file.encode()+b'\0')
        h.update(data if file.endswith('.npz') else data.replace(b'\r\n', b'\n'))
    return h.hexdigest()


def features(observation):
    """Transform only the current observation, never the future part of a trajectory."""
    x = observation.astype(np.float32)
    if x.shape[-1] != len(SCALES):
        raise ValueError('unexpected local observation')
    slack = x[..., 0]-x[..., 1]-x[..., 8]
    safety = slack-2-5*x[..., 2]-3*x[..., 3]
    relief = x[..., 9]+x[..., 18]+x[..., 16]-x[..., 13]
    pressure = x[..., 9]-x[..., 11]
    extra = np.stack((slack/32, safety/32, relief/6, pressure/5), axis=-1)
    return np.concatenate((x/SCALES, extra), axis=-1).astype(np.float32)


def training_set(per_cell=TRAIN, start=891200, show=True):
    teacher = read()
    chunks = []
    for i, cell in enumerate(CELLS):
        source = draw(per_cell, start+i, *cell)
        # Freeze the previous five teachers. These predictions are labels only.
        initial = np.mean([predict(m, source.observed) for m in teacher], axis=0)
        # Keep batches small on ordinary Colab host RAM. Each scene's last
        # action provides its full stay-on-site history for stopping decisions.
        for a in range(0, per_cell, 512):
            end = min(a+512, per_cell)
            rows = np.arange(a, end)
            full = source.take(np.repeat(rows, len(WAITS)))
            world = World(full, np.tile(WAITS, len(rows)))
            results = world.simulate(record=True, capture=slice(len(WAITS)-1, None, len(WAITS)))
            world.audit()
            u = results['utility'].reshape(-1, len(WAITS)).astype(np.float32)
            obs = np.stack(world.records, axis=1)
            x = features(obs)
            np.testing.assert_allclose(obs[:, 0, :8], source.observed[rows])
            if not all(np.isfinite(v).all() for v in (u, x, initial[rows])):
                raise ValueError('nonfinite trajectory')
            chunks.append((x, u, initial[rows].astype(np.float32)))
        if show:
            print('GENERATED', i+1, '/', len(CELLS), 'starts', (i+1)*per_cell,
                  'outcomes', (i+1)*per_cell*len(WAITS), flush=True)
    return tuple(np.concatenate(block) for block in zip(*chunks))


def dataset_id(inputs):
    h = hashlib.sha256()
    for x in inputs:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def parameters(model, kind):
    return [(model[f'{kind}.{i*2}.weight'], model[f'{kind}.{i*2}.bias'])
            for i in range(len(ARCH[kind])-1)]


def validate(model):
    for k, shape in ARCH.items():
        for (a, b), (w, bias) in zip(zip(shape, shape[1:]), parameters(model, k)):
            if (w.shape != (b, a) or bias.shape != (b,) or w.dtype != np.float32 or bias.dtype != np.float32
                    or not np.isfinite(w).all() or not np.isfinite(bias).all()):
                raise ValueError('bad network shape or value')


def forward(model, kind, x):
    z = x.astype(np.float32)
    for i, (w, bias) in enumerate(parameters(model, kind)):
        z = z @ w.T + bias
        if i != len(ARCH[kind])-2:
            z /= 1+np.exp(-np.clip(z, -80, 80))
    return z


def decide(plan, stop, alive):
    """Convert regressions to actions. A later row cannot undo a previous stop."""
    if plan.shape != stop.shape or plan.shape != alive.shape or plan.shape[-1] != len(WAITS):
        raise ValueError('decision grid mismatch')
    condition = (stop <= 0) | ~alive
    condition[..., -1] = True
    return plan.argmax(axis=-1), condition.argmax(axis=-1)


def read_actors(folder=OUT):
    meta = json.loads((folder/'training.json').read_text())
    path = folder/'inference.npz'
    if (meta['phase'] != 'completed' or meta['verified'] != len(SEEDS)
            or meta['inference_sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError('unverified inference archive')
    with np.load(path, allow_pickle=False) as f:
        models = []
        for seed in SEEDS:
            model = {k.split('/', 1)[1]: f[k] for k in f.files if k.startswith(str(seed)+'/')}
            validate(model)
            models.append(model)
    return models
