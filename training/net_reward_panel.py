"""Arrays shared by the GPU learner and independent CPU evaluator for two-step drills."""
from hashlib import sha256
import json
from pathlib import Path
import zlib
import numpy as np

METHODS = ('loss72', 'capital72', 'capital108')
SEEDS = (17, 41, 73)
TRIALS = [(m, s) for m in METHODS for s in SEEDS]
N_INPUT = 20
WIDTH = 32
BATCH = 64
STEPS = 400
# Fixed before fitting. View counts are small, continuous HP features are in unit equivalents.
INPUT_SCALE = 6.
FILES = {'x': (20,), 'next_x': (12,20), 'first_mask': (12,), 'second_mask': (12,4),
         'r0': (12,3), 'r1': (12,4,3)}


def pack_rows(rows, split):
    """Serialize only simulator observations, valid masks, labels and validation utility."""
    if split not in ('train', 'valid') or not rows:
        raise ValueError('not a training partition')
    fields = list(FILES) + (['validation'] if split == 'valid' else [])
    plain = []
    for job, r in rows:
        if job['split'] != split or set(r) != set(FILES) | {'validation'}:
            raise ValueError('mixed or contaminated training row')
        plain.append({k:r[k] for k in fields})
    return zlib.compress(json.dumps(plain, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode(), 9)


def unpack_rows(blob, split):
    if split not in ('train','valid'):
        raise ValueError('no test split allowed')
    rows = json.loads(zlib.decompress(blob))
    expected = dict(FILES)
    if split == 'valid':
        expected['validation'] = (12,4)
    if not rows or any(set(row) != set(expected) for row in rows):
        raise ValueError('unexpected fields')
    arrays = {}
    for name, shape in expected.items():
        arr = np.asarray([r[name] for r in rows])
        mask = name.endswith('_mask')
        if (arr.shape != (len(rows), *shape) or arr.dtype.kind not in ('b' if mask else 'fiu')
                or not np.isfinite(arr).all() or (mask and not np.any(arr, axis=-1).all())):
            raise ValueError('invalid field '+name)
        arrays[name] = arr if mask else arr.astype(np.float64)
    return arrays


def scorer(parameters, x):
    """Use double precision for deterministic re-evaluation of saved FP32 weights."""
    w, b, v, c = [np.asarray(a, dtype=np.float64) for a in parameters]
    if (w.shape != (WIDTH, N_INPUT) or b.shape != (WIDTH,) or c.shape not in ((12,), (4,))
            or v.shape != (len(c), WIDTH) or not all(np.isfinite(a).all() for a in (w, b, v, c))):
        raise ValueError('model dimensions')
    return np.maximum(0., x/INPUT_SCALE @ w.T+b) @ v.T+c


def backup(data, second, method):
    """Independent NumPy reference for the 12 first-action targets of one trial."""
    q = scorer(second, data['next_x'])
    if q.shape != data['second_mask'].shape:
        raise ValueError('wrong second actor')
    continuation = np.where(data['second_mask'], q, -np.inf).max(axis=-1)
    return data['r0'][:, :, METHODS.index(method)] + continuation


def decisions(model, data):
    """The actor does not consume either reward, the assessment or the opponent's action."""
    n = len(data['x'])
    index = np.arange(n)
    q0 = scorer(model['first'], data['x'])
    if q0.shape != (n, 12):
        raise ValueError('first actor has wrong number of actions')
    a = np.where(data['first_mask'], q0, -np.inf).argmax(-1)
    q1 = scorer(model['second'], data['next_x'][index, a])
    if q1.shape != (n, 4):
        raise ValueError('second actor has wrong number of actions')
    b = np.where(data['second_mask'][index, a], q1, -np.inf).argmax(-1)
    return a, b


def assess_valid(model, valid):
    a, b = decisions(model, valid)
    values = valid['validation'][np.arange(len(a)), a, b]
    codes = (a*4+b).tolist()
    return dict(mean=float(values.mean()), order_digest=sha256(bytes(codes)).hexdigest(),
                paths=len(set(codes)), hired=int(np.sum(a//4 == 2)))


def winners(metrics):
    if len(metrics) != len(TRIALS) or any(not np.isfinite(row['mean']) for row in metrics):
        raise ValueError('incomplete or nonfinite validation')
    return {m: max((j for j, (name, _) in enumerate(TRIALS) if name == m),
                   key=lambda j: metrics[j]['mean']) for m in METHODS}
