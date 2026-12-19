"""Verify the paired Colab run without executing any pickled checkpoint."""
import argparse
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from training.series_check import save
from training.stopping import (ARCH, D, OUT, SEEDS, TARGET, WARM, fingerprint, forward,
                               read_actors, validate)
from training.studies import snapshot, studies


def checked_metrics(rows, progress):
    expected = [1]+list(range(20, TARGET+1, 20))
    if [r['step'] for r in rows] != expected or rows[-1] != progress['last']:
        raise ValueError('training log missing steps or wrong final snapshot')
    for row in rows:
        values = np.asarray([row[k] for k in ('loss', 'plan', 'stop')], float)
        if (row['stage'] != ('teacher' if row['step'] <= WARM else 'field')
                or not np.isfinite(values).all() or (values < 0).any()
                or not np.isclose(values[0], values[1:].sum(), atol=1e-7, rtol=1e-6)):
            raise ValueError('inconsistent stage or loss')


def checked_weights(raw):
    with ZipFile(BytesIO(raw)) as src:
        if any(i.file_size > 2**20 for i in src.infolist()) or len(src.namelist()) != 15:
            raise ValueError('unexpected contents of weights')
    names = {f'{head}.{i}.{param}' for head in ARCH for i in (0, 2, 4)
             for param in ('weight', 'bias')}
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        if set(f.files) != names | {'probe', 'expected_plan', 'expected_stop'}:
            raise ValueError('missing or surplus arrays')
        model = {k: f[k] for k in sorted(names)}
        validate(model)
        probe = f['probe']
        if probe.shape != (48, 10, D) or not np.isfinite(probe).all():
            raise ValueError('malformed probe')
        peak = 0.
        for head in ARCH:
            expected = f['expected_'+head]
            output = forward(model, head, probe)
            if expected.shape != output.shape or not np.isfinite(expected).all():
                raise ValueError('malformed check values')
            np.testing.assert_allclose(output, expected, atol=2e-5, rtol=1e-5)
            peak = max(peak, float(np.abs(output-expected).max()))
    return model, probe, peak


def bundle(models):
    raw = BytesIO()
    with ZipFile(raw, 'w') as z:
        for seed, model in zip(SEEDS, models, strict=True):
            for k in sorted(model):
                payload = BytesIO()
                np.save(payload, model[k], allow_pickle=False)
                z.writestr(ZipInfo(f'{seed}/{k}.npy'), payload.getvalue(), compress_type=ZIP_DEFLATED)
    return raw.getvalue()


def collect(archive, dest=OUT):
    job = next(j for j in studies() if j['id'] == 'field-stop')
    report = snapshot(job, archive)
    if report['phase'] != 'completed' or report['verified'] != len(SEEDS):
        raise ValueError('not all training seeds verified')
    if job['config']['source'] != fingerprint() or list(SEEDS) != job['seeds']:
        raise ValueError('source differs from reference')
    models, history, errors = [], [], []
    common, control = None, None
    with ZipFile(archive) as z:
        if any(i.file_size > 8*2**20 for i in z.infolist()) or z.testzip() is not None:
            raise ValueError('corrupted or oversized file')
        for seed in SEEDS:
            def get(name):
                return json.loads(z.read(f'{seed}/{name}.json'))

            actor, status, metrics = get('actor'), get('progress'), get('metrics')
            config = dict(actor['config'])
            if (config != status['config'] or actor['network'] != {k: list(v) for k, v in ARCH.items()}
                    or actor['max_error'] != status['max_error'] or config['device'] != 'cuda'
                    or config.pop('seed') != seed or len(config['dataset']) != 64):
                raise ValueError('invalid actor metadata')
            if common is not None and common != config:
                raise ValueError('different training data or configuration')
            common = config
            checked_metrics(metrics, status)
            model, probe, error = checked_weights(z.read(f'{seed}/weights.npz'))
            if control is not None:
                np.testing.assert_array_equal(probe, control)
            control = probe
            models.append(model)
            errors.append(error)
            history.extend(dict(seed=seed, **row) for row in metrics)
    raw = bundle(models)
    report.update(config=common, revision=job['revision'], inference_sha256=hashlib.sha256(raw).hexdigest(),
                  local_probe_max_error=max(errors), probe_rows=int(np.prod(control.shape[:2])))
    dest.mkdir(exist_ok=True, parents=True)
    (dest/'inference.npz').write_bytes(raw)
    with (dest/'learning.csv').open('w', encoding='utf8', newline='') as f:
        csv_out = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator='\n')
        csv_out.writeheader()
        csv_out.writerows(history)
    save(dest/'training.json', report)
    for model, stored in zip(models, read_actors(dest), strict=True):
        for k in model:
            np.testing.assert_array_equal(model[k], stored[k])
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('--out', type=Path, default=OUT)
    arg = cli.parse_args()
    result = collect(arg.archive, arg.out)
    print(result['verified'], 'pairs', result['config'], 'max error', result['local_probe_max_error'])
