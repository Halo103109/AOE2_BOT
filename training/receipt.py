"""Three frozen ZIPs, new paired starts. Cache each completed block, never start Colab."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from tools.package_receipt import NAME, PACKING, readers
from tools.package_roster import OUT, bundles
from tools.roster import PLAY
from training.campaign import EXP
from training.lines_stress import OPPONENTS
from training.sentry import play
from training.series_check import save
from training.zip_battle import agents, configurations, leader
from training.zip_driver import NativeSeat

PROTOCOL = '89278ebef30d6b03ce41530f7761a5e695866526'
WORK = EXP.parent/'build/receipt'
VERSIONS = ('instant', 'latch', 'once')
MEMORIES = (0, 15, 'once')


def plans(pilot=False):
    for i, spec in enumerate(configurations(pilot)):
        spec['seed'] = 1940001+i if pilot else spec['seed']+210000
        for j, opponent in enumerate(OPPONENTS):
            if not pilot or j == 1:
                yield dict(cell=i, spec=spec, opponent=opponent, actor=leader(i, j))


def checked(dest=OUT):
    scripts, hashes = agents()
    digest = sha256(bundles(dest, NAME)[0].read_bytes()).hexdigest()
    if digest != json.loads(PACKING.read_text())['play']['archive_sha256']:
        raise ValueError('untested script bytes')
    scripts.append(readers(dest)[0])
    return scripts, hashes+[digest]


def identity(hashes):
    # A component update invalidates the resumable runs without deleting previous blocks.
    fingerprint = sha256((PROTOCOL+''.join(hashes)).encode())
    root = Path(__file__).resolve().parent
    for module in ('receipt', 'zip_battle', 'zip_driver', 'sentry', 'sentry_check', 'waves',
                   'lines', 'campaign', 'lines_stress', 'waves_eval', 'field_eval', 'per_eval',
                   'lines_eval', 'matches', '../tools/per_vm', '../tools/per_signals'):
        fingerprint.update((root/(module+'.py')).read_bytes().replace(b'\r\n', b'\n'))
    for name in ('lines-v1/kernel.json', 'lines-v1/policy.json', 'campaign-v2/inputs.json',
                 'campaign-v3/reserve.json', 'campaign-v3/policy.json'):
        fingerprint.update((EXP/name).read_bytes().replace(b'\r\n', b'\n'))
    return fingerprint.hexdigest()


def compare(scripts, spec, opponent, actor, **unused):
    results = {}
    audit = {}
    for key, memory, candidates in zip(VERSIONS, MEMORIES, scripts, strict=True):
        seat = NativeSeat(candidates[actor], memory)
        results[key] = play(**spec, opponent=opponent, memory=memory, controller=seat)
        results[key+'_orders'] = np.stack(seat.commands, axis=1).astype(np.int8)
        audit[key] = seat.summary()
    return results, audit


def read_block(path, spec, identity_key):
    with np.load(path, allow_pickle=False) as content:
        arrays = {k: content[k] for k in content.files}
    meta = json.loads(str(arrays.pop('record')))
    if meta['plan'] != spec or meta['identity'] != identity_key:
        raise ValueError('changed plan or code')
    for key in VERSIONS:
        size = spec['spec']['n']
        width = 11 if 'mode' in spec['spec'] else 8
        orders = arrays[key+'_orders']
        if (arrays[key].shape != (size, width) or orders.shape != (size, 24)
                or not np.isfinite(arrays[key]).all() or orders.min() < 0 or orders.max() > 7
                or meta['audit'][key]['scans'] != size*346 or meta['audit'][key]['decisions'] != size*24):
            raise ValueError('incomplete block')
    return arrays, meta['audit']


def run(pilot=False):
    scripts, hashes = checked()
    key = identity(hashes)
    prefix = 'pilot' if pilot else 'formal'
    directory = WORK/key/prefix
    directory.mkdir(parents=True, exist_ok=True)
    pending = list(plans(pilot))
    state = dict(phase='running', archives=hashes, protocol=PROTOCOL, identity=key, pairs=len(pending),
                 completed=0, resumed=0, elapsed=0)
    target = WORK/(prefix+'.json')
    save(target, state)
    start = monotonic()
    for i, plan in enumerate(pending):
        dest = directory/f'{i:02d}.npz'
        if dest.exists() and not pilot:
            read_block(dest, plan, key)
            state['resumed'] += 1
        else:
            arrays, audit = compare(scripts, **plan)
            meta = json.dumps(dict(plan=plan, identity=key, audit=audit), sort_keys=True)
            temp = dest.with_suffix('.part.npz')
            np.savez_compressed(temp, **arrays, record=meta)
            copied, report = read_block(temp, plan, key)
            if report != audit or any(not np.array_equal(copied[k], v) for k, v in arrays.items()):
                raise ValueError('failed to recover intermediate results')
            temp.replace(dest)
        elapsed = monotonic()-start
        remaining = round(elapsed*(len(pending)-i-1)/max(1, i+1-state['resumed']))
        state.update(completed=i+1, elapsed=round(elapsed), eta=remaining)
        save(target, state)
        print(f"{prefix} {i+1}/{len(pending)} {PLAY[plan['actor']].name} {round(elapsed)}s ETA {remaining}s",
              flush=True)
    state.update(phase='completed')
    save(target, state)
    print(state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    run(parser.parse_args().pilot)
