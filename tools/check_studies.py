"""Replay a pinned Colab manifest in a clean offline directory. Requires local Git history."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from training.studies import studies


def verify(job, cpu=False):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for rel, expected in job['files'].items():
            body = subprocess.check_output(['git', 'show', job['revision']+':'+rel])
            if hashlib.sha256(body).hexdigest() != expected:
                raise ValueError(f'hash mismatch in {rel}')
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.suffix == '.py':
                compile(body, rel, 'exec')
            dest.write_bytes(body)
        print('Verified', job['id'], len(job['files']), 'files', flush=True)
        if cpu:
            code = ['import torch', 'torch.set_num_threads(1)', job['entry'].splitlines()[0]]
            if job['id'].startswith('raid-'):
                code += ['from training import raid_gpu as r',
                         'assert r.RaidQ()(r.sample(8, torch.Generator().manual_seed(1))).shape == (8, 10)']
            elif job['id'] == 'field-stop':
                code += ['from training.stopping_gpu import smoke, fingerprint',
                         'smoke("cpu")', 'assert fingerprint() == ' + repr(job['config']['source'])]
            elif job['id'] == 'ppo-waves':
                code += ['from training.waves_ppo import verify, smoke, Defender',
                         'verify("cpu")', 'smoke("cpu", Defender)',
                         'assert Defender(42, 64, "cpu").config["source"] == ' + repr(job['config']['source'])]
            elif job['id'] == 'ppo-lines':
                code += ['from training.lines_ppo import verify, smoke, LineLearner',
                         'verify("cpu")', 'smoke("cpu", LineLearner)',
                         'assert LineLearner(42, 64, "cpu").config["source"] == ' + repr(job['config']['source'])]
            else:
                code += ['from training.check_tensor import verify',
                         'from training.ppo import smoke, Learner', 'verify("cpu")']
                if job['id'] == 'ppo-crowd':
                    code += ['from training.crowd_ppo import verify_crowd, Specialist as Learner',
                             'verify_crowd("cpu")']
                code += ['smoke("cpu", Learner)' if job['id'] == 'ppo-crowd' else 'smoke("cpu")',
                         'assert Learner(42, 64, "cpu").config["source"] == ' + repr(job['config']['source'])]
            subprocess.run([sys.executable, '-c', '\n'.join(code)], cwd=folder, check=True,
                           env=dict(os.environ, PYTHONPATH=folder, OPENBLAS_NUM_THREADS='1',
                                    OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true', help='also import PyTorch and test the local trainers')
    args = parser.parse_args()
    for study in studies():
        verify(study, args.cpu)
