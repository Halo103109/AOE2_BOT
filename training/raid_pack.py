"""Export only safe, numeric forward-pass tensors for the five frozen raid models."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from training.raid_eval import SEEDS, SOURCE, load_models, predict, states

FOLDER = Path(__file__).resolve().parents[1]/'experiments/raid-duration'
DATA = FOLDER/'inference.npz'
DIMS = {'scale': (8,), 'net.0.weight': (128, 8), 'net.0.bias': (128,),
        'net.2.weight': (128, 128), 'net.2.bias': (128,),
        'net.4.weight': (10, 128), 'net.4.bias': (10,)}


def read(path=DATA):
    models = []
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {str(s)+'/'+f for s in SEEDS for f in DIMS}:
            raise ValueError('unexpected network schema')
        for seed in SEEDS:
            w = {f: archive[str(seed)+'/'+f] for f in DIMS}
            if not all(w[k].shape == shape and w[k].dtype == np.float32 and
                       np.isfinite(w[k]).all() for k, shape in DIMS.items()):
                raise ValueError('invalid parameters')
            if (w['scale'] <= 0).any():
                raise ValueError('invalid input scale')
            models.append(w)
    return models


def export(source, path):
    expected = json.loads((FOLDER/'report.json').read_text())['new_sha256']
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError('expected the frozen raid-duration archive')
    models, _, _ = load_models(source, 'raid-v2')
    with ZipFile(path, 'w') as z:
        for seed, w in zip(SEEDS, models):
            for name in DIMS:
                f = BytesIO()
                np.lib.format.write_array(f, w[name], allow_pickle=False)
                entry = ZipInfo(str(seed)+'/'+name+'.npy')
                entry.create_system = 3
                entry.compress_type = ZIP_DEFLATED
                z.writestr(entry, f.getvalue())
    x = states(256, 20261)
    for a, b in zip(models, read(path)):
        np.testing.assert_array_equal(predict(a, x), predict(b, x))
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    print(export(SOURCE.with_name('raid-duration.zip'), DATA))
