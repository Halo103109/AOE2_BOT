"""Exercise actual exported .per bytes against the frozen NumPy production policies."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from tools.export_per import AI, DEST, build
from tools.per_vm import Machine, Reader
from training.campaign import Campaign, COST, EXP, PERIOD, SLOT, STEP, STEPS, TEST, UPGRADE, WAIT
from training.matches import legacy
from training.production import ACTIONS, COLUMNS, TESTS, encode, facts, from_file, pick, quantize, warm_start

OUT = EXP/'per-v3/report.json'
# Independent unit/tech declarations, not imported from the compiler.
TROOPS = ('38', '358', '24', '6')
UPGRADES = (None, 'ri-pikeman', 'ri-crossbow', 'ri-elite-skirmisher')
GENERAL = EXP/'campaign-v3/policy.json'
CROWD = EXP/'crowd-v1/policy.json'
LAYOUTS = {'duel': (0, 1), 'outnumbered': (0, 1, 1), 'five_way': (0, 1, 2, 3, 4)}


def generate_states(n, seed):
    rng = np.random.default_rng(seed)
    resources = rng.integers(0, [500, 470, 370], (n, 3))
    counts = rng.integers(0, 10, (n, 8))
    flags = rng.integers(0, 2, (n, 3))
    raw = np.column_stack((resources, counts, flags))
    # Put half of each column on or next to exact decision boundaries.
    for i, name in enumerate(COLUMNS[:-3]):
        edge = rng.choice([c for label, c in TESTS if label == name], n)
        near = edge + rng.integers(-1, 2, n)
        raw[::2, i] = near[::2]
    raw[::5, 7:11] = 0
    ready = np.column_stack((np.ones(n, dtype=bool), flags.astype(bool)))
    present = rng.random((n, 4)) > .16
    available = rng.random((n, 3)) > .22
    available[::17] = False
    prices = np.where(ready[:, :, None], COST, UPGRADE)
    legal = present & available[:, SLOT] & (raw[:, None, :3] >= prices).all(axis=-1)
    return raw, np.column_stack((legal, np.ones(n, dtype=bool)))


def setup(n, own, enemies, allies=(), neutral=()):
    info = {('game-time',): 0, ('current-age',): 2, ('player-number',): own}
    active = np.zeros((n, 9), dtype=bool)
    relation = np.zeros_like(active, dtype='int8')
    rows = np.arange(n)
    active[rows, own] = True
    relation[rows, own] = 2
    for code, players in enumerate((enemies, allies, neutral), 1):
        for p in players:
            active[rows, p] = True
            relation[rows, p] = code
    info[('player-in-game',)] = active
    info[('stance-toward',)] = relation
    info[('players-stance',)] = relation.copy()
    return info


def supply(info, raw, mask, target):
    n = len(raw)
    for i, name in enumerate(('food', 'wood', 'gold')):
        info[(name+'-amount',)] = raw[:, i]
    for i, unit in enumerate(TROOPS):
        info['unit-type-count', unit] = raw[:, 3+i]
        seen = np.zeros((n, 9), dtype=int)
        seen[np.arange(n), target] = raw[:, 7+i]
        info['players-unit-type-count', unit] = seen
        if i:
            ready = raw[:, 10+i].astype(bool)
            info['research-completed', UPGRADES[i]] = ready
            info['can-research', UPGRADES[i]] = ~ready & mask[:, i]
            info['can-train', unit] = ready & mask[:, i]
        else:
            info['can-train', unit] = mask[:, 0]


def observe_orders(machine, raw, mask):
    """Read issued train/research calls, counting duplicate and illegal commands."""
    n = len(raw)
    count = np.zeros(n, dtype=int)
    commands = np.full(n, WAIT)
    wrong = np.zeros(n, dtype=bool)
    upgrades = np.zeros(n, dtype=bool)
    code = np.zeros(n, dtype=int)
    for key, values in machine.orders.items():
        sent = values != 0
        if key[0] == 'train' and key[1] in TROOPS:
            i = TROOPS.index(key[1])
            if i:
                wrong |= sent & (raw[:, 10+i] == 0)
            code[sent] = 1+i
        elif key[0] == 'research' and key[1] in UPGRADES:
            i = UPGRADES.index(key[1])
            wrong |= sent & (raw[:, 10+i] != 0)
            upgrades |= sent
            code[sent] = 10+i
        else:
            raise ValueError('unexpected command in isolated production fixture: '+repr(key))
        count += values
        commands[sent] = i
        wrong |= sent & ~mask[:, i]
    np.testing.assert_array_equal(machine.goals[112], code)
    np.testing.assert_array_equal(machine.goals[110], commands)
    return commands, wrong, count > 1, upgrades


def check(machine, w, raw, mask, info, target, crowd, probe=False):
    supply(info, raw, mask, target)
    machine.scan(info)
    np.testing.assert_array_equal(machine.sns['sn-target-player-number'], target)
    np.testing.assert_array_equal(machine.goals[109], int(crowd))
    np.testing.assert_array_equal(np.stack([machine.goals[k] for k in range(113, 118)], axis=-1),
                                  encode(raw) @ quantize(w))
    commands, illegal, duplicate, upgrade = observe_orders(machine, raw, mask)
    if probe:
        for key, expected in [('choice', commands), ('time', info['game-time',]),
                              ('start', info['player-number',]), ('end', info['player-number',]),
                              ('sent', machine.goals[112])]:
            np.testing.assert_array_equal(machine.logs[key], expected)
    elif machine.logs:
        raise ValueError('non-probe candidate logged a decision')
    return np.stack((pick(raw, mask, w), pick(raw, mask, quantize(w)), commands,
                     illegal, duplicate, upgrade, ~raw[:, 7:11].any(axis=1),
                     ~mask[:, :4].any(axis=1)), axis=1)


def statistics(items):
    floating, fixed, parsed, illegal, duplicate, upgrade, unseen, blocked = items.T
    per_action = {}
    for i, name in enumerate(ACTIONS):
        rows = floating == i
        per_action[name] = dict(float_count=int(rows.sum()), integer_count=int((fixed == i).sum()),
                                float_changed=int(((floating != fixed) & rows).sum()),
                                rule_changed=int(((fixed != parsed) & (fixed == i)).sum()))
    report = dict(n=len(items), float_to_integer=round(float((floating == fixed).mean()), 8),
                  integer_to_per=round(float((fixed == parsed).mean()), 8),
                  illegal=int(illegal.sum()), duplicates=int(duplicate.sum()), upgrades=int(upgrade.sum()),
                  no_intel=int(unseen.sum()), wait_only=int(blocked.sum()), actions=per_action)
    report['passed'] = (report['float_to_integer'] >= .95 and report['integer_to_per'] == 1
                        and not report['illegal'] and not report['duplicates'])
    return report


def trajectory(reader, name, seed, n):
    """Follow the same cyclic target in the simulation and in the native fixture."""
    layout = LAYOUTS[name]
    env = Campaign(n, seed, TEST, teams=layout)
    crowd = name == 'five_way'
    w = from_file(CROWD if crowd else GENERAL)
    machine = Machine(reader, n)
    info = setup(n, 1, list(range(2, len(layout)+1)))
    order = []
    for i, team in enumerate(layout):
        enemy = next(j % len(layout) for j in range(i+1, i+len(layout)) if team != layout[j % len(layout)])
        order.extend([enemy]*n)
    full = []
    for t in range(STEPS):
        info['game-time',] = t*STEP
        raw = facts(env)[:n]
        mask = env.legal()[:n]
        result = check(machine, w, raw, mask, info, 2, crowd)
        actions = legacy(env)
        actions[:n] = result[:, 2]
        env.step(actions, np.asarray(order) if (t+1) % PERIOD == 0 else None)
        full.append(result)
    return dict(seed=seed, games=n, **statistics(np.concatenate(full)))


def evaluate(dest, n=16384, games=256):
    report = build(dest)
    readers = {k: Reader((dest/AI/(k+'.per')).read_text(encoding='ascii')) for k in report['scripts']}
    seed = 830617
    raw, legal = generate_states(n, seed)
    report['seed'] = seed
    report['random'] = {}
    for variant, crowd, w, name in (
            ('AB-Counter', False, warm_start(), 'prior'),
            ('AB-General', False, from_file(GENERAL), 'general'),
            ('AB-General', True, from_file(CROWD), 'crowd'),
            ('AB-Probe', False, from_file(GENERAL), 'probe_general'),
            ('AB-Probe', True, from_file(CROWD), 'probe_crowd')):
        info = setup(n, 6, (2, 3, 5, 8) if crowd else (2, 8))
        result = check(Machine(readers[variant], n), w, raw, legal, info, 8, crowd, variant == 'AB-Probe')
        report['random'][name] = statistics(result)
    report['rollouts'] = {name: trajectory(readers['AB-General'], name, 830701+i, games)
                          for i, name in enumerate(LAYOUTS)}
    report['passed'] = (n >= 16384 and games >= 256 and
                        all(v['passed'] for k in ('random', 'rollouts') for v in report[k].values()))
    return report


if __name__ == '__main__':
    main = argparse.ArgumentParser(description=__doc__)
    main.add_argument('--dest', type=Path, default=DEST)
    main.add_argument('--report', type=Path, default=OUT)
    opt = main.parse_args()
    result = evaluate(opt.dest)
    opt.report.parent.mkdir(parents=True, exist_ok=True)
    opt.report.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for field in ('random', 'rollouts'):
        for label, x in result[field].items():
            print(label, x['n'], x['float_to_integer'], x['integer_to_per'],
                  'illegal', x['illegal'], 'upgrades', x['upgrades'], 'wait', x['actions']['wait']['integer_count'])
    if not result['passed']:
        raise SystemExit('PER validation failed')
