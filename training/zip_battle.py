"""Evaluate production requests from both release ZIPs. Protocol acd1c08, CPU only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from time import monotonic

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from tools import package_pending, package_sentry
from tools.package_roster import SHELF, bundles
from tools.roster import PLAY
from training.campaign import EXP
from training.lines import ACTIONS, GROUPS
from training.lines_stress import OPPONENTS
from training.pending_check import REPORT as BASE
from training.sentry import DEFENSE, FREE, play
from training.sentry_check import REPORT as CURRENT
from training.sentry_eval import table
from training.series_check import save
from training.waves import WAVES
from training.waves_eval import THREATS, difference
from training.zip_driver import NativeSeat

PROTOCOL = 'acd1c0801e7d2f336b0d137e06ecee6ee35a0f71'
REPORT = EXP/'sentry-v1/zip-battle.json'
LOCAL = EXP.parent/'build/zip-battle'
SIDES = ('instant', 'latch')


def agents():
    files, hashes = [], []
    for release, verification in ((package_pending, BASE), (package_sentry, CURRENT)):
        expected = json.loads(verification.read_text())
        archive = bundles(SHELF, release.NAME)[0]
        actual = sha256(archive.read_bytes()).hexdigest()
        if not expected['passed'] or expected['archives'][0] != actual:
            raise ValueError('untested release')
        hashes.append(actual)
        files.append(release.readers(SHELF)[0])
    return files, hashes


def configurations(pilot=False):
    if pilot:
        yield dict(seed=1730001, n=48, scenario='short', mode='relay', defender=1, group='normal')
        yield dict(seed=1730002, n=48, scenario='short', selection='strongest')
        return
    for i, group in enumerate(GROUPS):
        for j, mode in enumerate(WAVES):
            yield dict(seed=1731000+10*i+j, n=512, scenario='short', group=group, mode=mode,
                       defender=(i*len(WAVES)+j) % 3)
    for selection in THREATS:
        yield dict(seed=1732000, n=4096, scenario='short', selection=selection)
    yield dict(seed=1732000, n=4096, scenario='sustained', selection='strongest')


def leader(cell, rival):
    if cell >= len(GROUPS)*len(WAVES):
        cell -= len(GROUPS)*len(WAVES)
        if cell == len(THREATS):
            cell = THREATS.index('strongest')
    return (cell*len(OPPONENTS)+rival) % len(PLAY)


def compare(spec, scripts, actor, rival):
    result, audit, commands = {}, {}, {}
    for key, memory, files in zip(SIDES, (0, 15), scripts, strict=True):
        driver = NativeSeat(files[actor], memory)
        result[key] = play(**spec, opponent=rival, memory=memory, controller=driver)
        audit[key] = driver.summary()
        commands[key] = np.stack(driver.commands, 1)
    return result, audit, commands


def defense_table(cells, pilot=False):
    modes = ('relay',) if pilot else WAVES
    if len(cells) != (1 if pilot else len(GROUPS)*len(WAVES)):
        raise ValueError('incomplete defense grid')
    return dict(starts=sum(len(c['instant']) for c in cells), overall=table(cells, DEFENSE),
                modes={m: table(cells[j::len(modes)], DEFENSE) for j, m in enumerate(modes)})


def check(defense, free):
    effect = defense['overall']['delta']['latch']
    gates = dict(improvement=effect['gap']['delta'] >= 10,
                 positive=effect['gap']['ci95'][0] > 0,
                 all_modes=all(c['delta']['latch']['gap']['delta'] >= 0 for c in defense['modes'].values()),
                 exposure=effect['exposed']['delta'] <= .01,
                 ffa=all(free['short_'+s]['delta']['latch']['points_pp']['ci95_pp'][0] >= -2
                         for s in THREATS))
    return dict(checks=gates, passed=all(gates.values()))


def example(change, moves, index):
    return dict(index=int(index), delta=round(float(change[index]), 6),
                orders={key: [ACTIONS[i] for i in moves[key][index]] for key in SIDES})


def run(pilot=False):
    start = monotonic()
    crew, hashes = agents()
    specs = list(configurations(pilot))
    totals = {k: Counter() for k in SIDES}
    defenses, free, rows = [], {}, []
    LOCAL.mkdir(parents=True, exist_ok=True)
    status = LOCAL/('pilot.json' if pilot else 'status.json')
    samples = {}
    target = len(specs)*(1 if pilot else len(OPPONENTS))
    progress = dict(protocol=PROTOCOL, archives=hashes, phase='running', completed=0, pairs=target)
    save(status, progress)
    for i, spec in enumerate(specs):
        defense = 'mode' in spec
        block, details = [], {}
        for j, rival in enumerate(OPPONENTS):
            if pilot and rival != 'counter':
                continue
            seat = leader(i, j)
            result, counts, moves = compare(spec, crew, seat, rival)
            block.append(result)
            for key in SIDES:
                totals[key].update(counts[key])
                samples[f'cell_{i}_{rival}_{key}'] = result[key]
            # First decline and first improvement by original row number, with no resampling.
            metric = 0 if defense else FREE.index('points')
            delta = result['latch'][:, metric]-result['instant'][:, metric]
            cases = {}
            for label, selected in (('up', delta > 0), ('down', delta < 0)):
                idx = np.flatnonzero(selected)
                if idx.size:
                    cases[label] = example(delta, moves, idx[0])
            details[rival] = dict(leader=PLAY[seat].name, change=difference([delta]), counts=counts,
                                  changed=int((moves['instant'] != moves['latch']).sum()), examples=cases)
            progress['completed'] += 1
            done = progress['completed']
            elapsed = monotonic()-start
            progress.update(cell=i, rival=rival, seconds=round(elapsed), eta=round(elapsed*(target-done)/done))
            save(status, progress)
            print(f"{done}/{target} {i} {rival} {PLAY[seat].name} {round(elapsed)}s ETA {progress['eta']}s",
                  flush=True)
        mean = {k: np.mean([part[k] for part in block], axis=0) for k in SIDES}
        rows.append(dict(index=i, spec=spec, pairs=details))
        if defense:
            defenses.append(mean)
        else:
            free[spec['scenario']+'_'+spec['selection']] = table([mean], FREE)
    result = defense_table(defenses, pilot=pilot)
    decision = None if pilot else check(result, free)
    data = dict(protocol=PROTOCOL, archives=hashes, totals=totals, defense=result, ffa=free,
                decision=decision, cells=rows)
    if not pilot:
        np.savez_compressed(LOCAL/'paired.npz', **samples)
        save(REPORT, data)
    progress['phase'] = 'completed'
    save(status, progress)
    print('decision', decision, 'totals', totals)
    return data


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pilot', action='store_true')
    run(cli.parse_args().pilot)
