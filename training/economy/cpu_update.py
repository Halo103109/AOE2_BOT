"""Run the same small on-policy update locally if the single Colab runtime is unavailable.

The device is explicit in the receipt. Never label a CPU update as CUDA.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from pathlib import Path

from . import batch, policy


def verify(data, smoke, result):
    key = batch.digest(data)
    if (result['job'] != key or result['step'] != 6 or smoke['job'] != key
            or not smoke['resume_exact'] or smoke['digest'] != batch.digest(result)
            or not isfinite(result['history'][-1]['approx_kl'])):
        raise ValueError('invalid output')
    reference, = result['models']
    if reference == data['model']:
        raise ValueError('no policy update')
    for x, action, prob, _ in data['steps']:
        if not 0 < prob <= 1 or abs(policy.forward(data['model'], x)[action]-prob) > 2e-6:
            raise ValueError('wrong starting policy')
        if not all(isfinite(p) for p in policy.forward(reference, x)):
            raise ValueError('nonfinite probabilities')


def run(directory):
    from . import fit
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = batch.read(directory/'ppo.json')
    prepared = batch.read(directory/'input.json')
    if (data['schema'] != 'ab.eco.ppo.v1' or batch.digest(data) != prepared['job']
            or sha256(Path(fit.__file__).read_text('utf8').encode()).hexdigest() != prepared['trainer']):
        raise ValueError('invalid update')
    if any((directory/k).exists() for k in ('receipt.json', 'info.json', 'result.json', 'checkpoint.pt')):
        raise FileExistsError('existing training artifacts')
    env = fit.configure(device='cpu')
    smoke = fit.smoke_test(data, device='cpu')
    result, ck = fit.fit(data, device='cpu')
    verify(data, smoke, result)
    info = dict(engine=env, smoke=smoke, job=prepared['job'], peak=None,
                checkpoint=sha256(ck).hexdigest())
    with (directory/'checkpoint.pt').open('xb') as f:
        f.write(ck)
    batch.save(directory/'result.json', result)
    batch.save(directory/'info.json', info)
    batch.save(directory/'receipt.json', dict(job=prepared['job'], model=batch.digest(result),
               files={k: sha256((directory/k).read_bytes()).hexdigest()
                      for k in ('info.json','result.json','checkpoint.pt')}))
    return info, result['history'][-1]


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    print(run(args.directory))
