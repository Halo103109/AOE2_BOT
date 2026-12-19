"""Read JSON model exports after seed, counters and training metadata have been checked."""
import csv
import json
from zipfile import ZipFile

import numpy as np

from training.studies import snapshot, studies


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')


def collect(archive, dest, name, features, actions, scale):
    job = next(t for t in studies() if t['id'] == name)
    report = snapshot(job, archive)
    if report['phase'] != 'completed' or report['verified'] != len(job['seeds']):
        raise ValueError('not all training seeds verified')
    keys = ('step', 'loss', 'entropy', 'sampled_margin', 'value_mse')
    matrices, history = [], []
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('invalid zip contents')
        for seed in job['seeds']:
            def read(filename):
                path = f'{seed}/{filename}.json'
                if z.getinfo(path).file_size > 8*1024**2:
                    raise ValueError(f'oversized {filename}')
                return json.loads(z.read(path))

            model, status, metrics = read('actor'), read('progress'), read('metrics')
            values = np.array(model['weights'], dtype=np.float64)
            if (model['config'] != status['config'] or model['features'] != features or
                    model['actions'] != actions or model['scale'] != scale
                    or values.shape != (len(features), len(actions)) or not np.isfinite(values).all()
                    or not metrics or metrics[-1] != status['last']
                    or [r['step'] for r in metrics] != [1]+list(range(10, job['target']+1, 10))):
                raise ValueError(f'wrong actor or metrics for {seed}')
            matrices.append(values)
            history.extend([seed]+[record[k] for k in keys] for record in metrics)
    if not np.isfinite(history).all():
        raise ValueError('invalid metric history')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'learning.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('seed', *keys))
        writer.writerows(history)
    spec = dict(source=job['config']['source'], archive_sha256=report['archive_sha256'],
                seeds=job['seeds'], batch=job['config']['batch'], updates=job['target'],
                games=report['target']*job['config']['batch'], scale=scale,
                actions=actions, features=features)
    matrix = np.array(matrices)
    save(dest/'actors.json', dict(spec, weights=matrix.tolist()))
    save(dest/'policy.json', dict(spec, weights=matrix.mean(axis=0).tolist()))
    save(dest/'training.json', report)
    return matrix
