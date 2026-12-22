"""Frozen simulator-only studies. One immutable result and receipt per scheduled job."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess

from tools import net_league as lab

ENGINE = '0ef813dc3d176ec38309b1a8f51e5421ec4db06f'
WEIGHTS = 'training/ab-net-066-v1/model.json'


def options(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--sim-root', required=True, type=Path)
    p.add_argument('--profile', required=True, type=Path)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--resume', help='complete SHA256 of a saved study plan')
    return p


def check(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args]).decode().strip()
    if (git('rev-parse', 'HEAD') != ENGINE or git('status', '--porcelain')
            or not (root/'sim/__init__.py').is_file()):
        raise ValueError('expected clean AOE2_sim '+ENGINE)


def inputs(profile, weights, modules):
    locked = lab.hashes(profile, weights)
    locked['engine'] = ENGINE
    for name in ('net_study', *modules):
        src = Path(__file__).with_name(name+'.py').read_text('utf8')
        locked['sources'][name] = lab.sha256(src.encode()).hexdigest()
    return locked


def existing(directory, plan):
    key = lab.digest(plan)
    expected = {lab.digest(j) for j in plan['jobs']}
    if not expected or len(expected) != len(plan['jobs']):
        raise ValueError('empty or duplicate schedule')
    found = {}
    for folder in sorted((directory/'simulations').glob('*-study-'+key[:20]+'-*')):
        lab.project_data.verify(folder)
        row = json.loads((folder/'result.json').read_bytes())
        k = lab.digest(row['job'])
        if (row['source'] != 'simulation' or row['plan'] != key
                or k not in expected or k in found):
            raise ValueError('duplicate, unmatched or mixed study record')
        found[k] = row
    return found


def read(folder, protocol):
    if lab.project_data.verify(folder)['kind'] != 'study-plan':
        raise ValueError('expected simulation study plan')
    plan = json.loads((folder/'result.json').read_bytes())
    if {k: v for k, v in plan.items() if k != 'files'} != protocol or 'files' not in plan:
        raise ValueError('protocol mismatch')
    rows = existing(folder.parent.parent, plan)
    if len(rows) != len(plan['jobs']):
        raise ValueError('study not complete')
    return plan, [rows[lab.digest(job)] for job in plan['jobs']]


def _init(root, profile, weights, modules, locked):
    global _inputs
    if inputs(profile, weights, modules) != locked:
        raise ValueError('study inputs changed')
    _inputs = lab.load_model(root, profile, weights)


def _job(fn, job):
    return fn(job, *_inputs)


def run(args, protocol, modules, fn):
    root, profile = args.sim_root.resolve(strict=True), args.profile.resolve(strict=True)
    check(root)
    directory = lab.project_data.data_root(args.data_dir)
    weights = directory/WEIGHTS
    lab.net_capture.read_wide(weights)
    plan = dict(protocol, files=inputs(profile, weights, modules))
    key = lab.digest(plan)
    found = existing(directory, plan)
    if (args.resume is not None or found) and args.resume != key:
        raise ValueError('resume requires matching --resume '+key)
    todo = [j for j in plan['jobs'] if lab.digest(j) not in found]
    total = len(plan['jobs'])
    name = lab.save(directory, 'study-plan', plan)
    print(key, name, 'pending', len(todo), 'of', total, flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(root, profile, weights, modules, plan['files'])) as pool:
        futures = {pool.submit(_job, fn, j): j for j in todo}
        try:
            for i, f in enumerate(as_completed(futures), len(found)+1):
                row = dict(plan=key, job=futures[f], result=f.result(), source='simulation')
                lab.save(directory, 'study-'+key[:20], row)
                if i % 4 == 0 or i == total:
                    print(f'{i}/{total}', flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    check(root)
    if (inputs(profile, weights, modules) != plan['files']
            or len(existing(directory, plan)) != total):
        raise ValueError('inputs changed or study incomplete')
