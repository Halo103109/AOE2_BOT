"""Check numeric output and occupancy switches from the standalone seven-unit files."""
import json

import numpy as np

from tools.export_per import AI, build
from tools.field import CANDIDATES, ROOT, render
from tools.per_vm import Machine, Reader
from training.lines import (ACTIONS, BUILDINGS, FOLDER, IDLE, INDEX, Lines, SLOT, STEP,
                            STEPS, THRESHOLDS, load_actor)
from training.lines_eval import WARM, command
from training.per_eval import (CROWD, GENERAL, TROOPS, UPGRADES, check, generate_states,
                               setup, supply)
from training.production import from_file
from training.series_check import save

OUT = FOLDER/'per.json'
NUMBERS = TROOPS+('93', '4', '7')
POLICY = load_actor(FOLDER/'policy.json')


def inject(info, raw, mask, target):
    supply(info, raw, mask, target)
    for i, tag in enumerate(NUMBERS[4:]):
        info['unit-type-count', tag] = raw[:, 14+i]
        rows = np.zeros((len(raw), 9), dtype=int)
        rows[np.arange(len(raw)), target] = raw[:, 17+i]
        info['players-unit-type-count', tag] = rows
        info['can-train', tag] = mask[:, 4+i]
    for j, building in enumerate(BUILDINGS):
        info['building-type-count', building] = raw[:, 20+j]
        info['building-type-count-total', building] = raw[:, 20+j]+raw[:, 23+j]


def generate(n, seed):
    # Synthetic command masks also include unavailable civ lines. Keep base
    # training, tech and shared building activity internally consistent.
    rng = np.random.default_rng(seed)
    raw, old_mask = generate_states(n, seed+1)
    counts = rng.integers(0, 9, (n, 6))
    counts[raw[:, 7:11].sum(axis=1) == 0, 3:] = 0
    status = rng.choice([0, 1, 2], (n, 3), p=[.12, .10, .78])
    open_slots = (status == 2) & (rng.random((n, 3)) > .13)
    mask = rng.random((n, IDLE+1)) > .25
    mask[:, :4] = old_mask[:, :4]
    mask[:, 4:7] &= raw[:, 11:14] == 0
    mask[:, :IDLE] &= open_slots[:, SLOT]
    mask[:, IDLE] = True
    observed = np.column_stack((raw, counts, status == 2, status == 1, mask[:, :IDLE]))
    return observed, mask


def scan(machine, info, raw, mask, target, probe=False):
    inject(info, raw, mask, target)
    machine.scan(info)
    np.testing.assert_array_equal(machine.goals[109], 2)
    np.testing.assert_array_equal(machine.sns['sn-target-player-number'], target)
    x = np.column_stack((np.ones(len(raw), dtype=bool), raw[:, INDEX] >= THRESHOLDS))
    expected = command(x, mask, POLICY)
    np.testing.assert_array_equal(x @ POLICY, np.stack([machine.goals[i] for i in range(131, 139)], axis=1))
    seen = np.full(len(raw), IDLE)
    requests = np.zeros_like(seen)
    upgraded = np.zeros_like(seen)
    for (order, item), count in machine.orders.items():
        if order == 'train':
            i = NUMBERS.index(item)
            if i in (1, 2, 3) and np.any(count & (raw[:, 10+i] == 0)):
                raise AssertionError('training before the upgrade')
            if 4 <= i <= 6 and np.any(count & (raw[:, 7+i] != 0)):
                raise AssertionError('base train after upgrade')
        elif order == 'research':
            i = UPGRADES.index(item)
            if np.any(count & (raw[:, 10+i] != 0)):
                raise AssertionError('duplicate upgrade')
            upgraded += count
        else:
            raise ValueError((order, item))
        if (count[~mask[:, i]] > 0).any():
            raise AssertionError('masked order')
        requests += count
        seen[count > 0] = i
    if (requests > 1).any():
        raise AssertionError('duplicate order')
    np.testing.assert_array_equal(expected, seen)
    np.testing.assert_array_equal(expected, machine.goals[110])
    expected_codes = np.where(upgraded, 10+expected, np.where(expected == IDLE, 0, expected+1))
    np.testing.assert_array_equal(expected_codes, machine.goals[112])
    if probe:
        np.testing.assert_array_equal(machine.logs['choice'], seen)
        np.testing.assert_array_equal(machine.logs['sent'], expected_codes)
    elif machine.logs:
        raise AssertionError('unrequested log output')
    return seen, upgraded


def metrics(raw, mask, move, upgraded):
    x = np.column_stack((np.ones(len(raw), dtype=bool), raw[:, INDEX] >= THRESHOLDS))
    fp = np.array(json.loads((FOLDER/'policy.json').read_text())['weights'])
    floating = command(x, mask, fp)
    changed = floating != move
    return dict(n=len(raw), floating_changed=int(changed.sum()), float_to_integer=round(float(1-changed.mean()), 8),
                integer_to_per=1, illegal=0, duplicate=0, upgrades=int(upgraded.sum()),
                only_wait=int((~mask[:, :IDLE].any(axis=1)).sum()),
                counts={k: int((move == i).sum()) for i, k in enumerate(ACTIONS)},
                float_changed_by_action={k: int(((floating == i) & changed).sum()) for i, k in enumerate(ACTIONS)})


def continuous(reader, layout, seed, n):
    teams = (1, 2) if layout == 'duel' else (1, 1, 2, 2)
    game = Lines(n, seed, teams=teams)
    info = setup(n, 5, (7,) if len(teams) == 2 else (2, 7), (3,) if len(teams) > 2 else ())
    machine = Machine(reader, n)
    samples = []
    for t in range(STEPS):
        info['game-time',] = t*STEP
        mask = game.legal()
        raw = game.observed(mask)[:n]
        actual, upgraded = scan(machine, info, raw, mask[:n], 7)
        samples.append((raw, mask[:n], actual, upgraded))
        orders = command(game.features(mask), mask, WARM)
        orders[:n] = actual
        game.step(orders)
    return dict(seed=seed, games=n, **metrics(*(np.concatenate(a) for a in zip(*samples))))


def evaluate(dest=ROOT):
    report = build(dest, CANDIDATES, render)
    n, seed = 24576, 784412
    readers = {k: Reader((dest/AI/(k+'.per')).read_text(encoding='ascii')) for k in report['scripts']}
    raw, legal = generate(n, seed)
    seen = []
    for item in CANDIDATES:
        info = setup(n, 6, (3, 7), (8,))
        seen.append(scan(Machine(readers[item.name], n), info, raw, legal, 7, item.probe))
    np.testing.assert_array_equal(*seen)
    report['random'] = dict(seed=seed, **metrics(raw, legal, *seen[0]))
    standard = readers['AB-Field']
    report['continuous'] = {name: continuous(standard, name, 784521+i, 384)
                            for i, name in enumerate(('duel', 'two_teams'))}
    # Verify existing branches remain identical for the same visible states.
    old, old_legal = generate_states(16384, 830617)
    for crowd, players, path in ((False, (3, 7), GENERAL), (True, (1, 2, 3, 7), CROWD)):
        check(Machine(standard, len(old)), from_file(path), old, old_legal,
              setup(len(old), 6, players), 7, crowd)
    report['older_branch_checks'] = 2*len(old)
    report['passed'] = all(x['float_to_integer'] >= .95 for x in
                           [report['random'], *report['continuous'].values()])
    return report


if __name__ == '__main__':
    result = evaluate()
    save(OUT, result)
    for item in [result['random'], *result['continuous'].values()]:
        print(item['n'], item['float_to_integer'], item['counts'], 'upgrades', item['upgrades'])
    if not result['passed']:
        raise SystemExit('failed validation')
