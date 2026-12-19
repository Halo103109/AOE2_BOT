"""Paired test of a three-pulse production fallback, including emitted PER command parity."""
import json
import os

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from tools.export_per import AI, build
from tools.per_program import Variant
from tools.per_vm import Machine, Reader
from training.availability import cases
from training.campaign import Campaign, EXP, COST, STEP, STEPS, TEST, WAIT
from training.matches import award, legacy
from training.per_eval import GENERAL, CROWD, LAYOUTS, observe_orders, setup, supply
from training.production import encode, facts, from_file, quantize
from training.production_eval import stratified

GROUPS = ('normal', 'limited', 'temporary', 'gold_shortage')
CANDIDATE = Variant('AB-Guard', guard=True)
DEST = EXP.parent/'build/AOE2_BOT-Guard'
OUT = EXP/'per-v3/guard.json'


def choose(w, raw, mask, counter=None):
    """Return orders and new streak lengths. None disables the fallback."""
    scores = np.where(mask, encode(raw) @ w, -np.inf)
    move = scores.argmax(axis=1)
    new = np.zeros(len(raw), dtype=int)
    if counter is not None:
        streak = (move == WAIT) & (raw[:, 3:7].sum(axis=1) < 4) & mask[:, :WAIT].any(axis=1)
        new[streak] = counter[streak]+1
        due = new >= 3
        move[due] = scores[due, :WAIT].argmax(axis=1)
        new[due] = 0
    return move, new


def compare(machine, info, raw, mask, tick, chosen, streak):
    info['game-time',] = tick*STEP
    info['military-population',] = raw[:, 3:7].sum(axis=1)
    info['town-under-attack',] = True  # isolate production orders
    supply(info, raw, mask, 2)
    machine.scan(info)
    parsed, illegal, duplicated, _ = observe_orders(machine, raw, mask)
    np.testing.assert_array_equal(parsed, chosen)
    np.testing.assert_array_equal(machine.goals[124], streak)
    if illegal.any() or duplicated.any():
        raise RuntimeError('invalid order')


def fixed(reader, crowd):
    raw, mask, _ = cases()
    n = len(raw)
    w = quantize(from_file(CROWD if crowd else GENERAL))
    machine = Machine(reader, n)
    info = setup(n, 1, (2, 3, 4, 5) if crowd else (2,))
    counter = np.zeros(n, dtype=int)
    first = np.full(n, 3)
    for t in range(3):
        move, counter = choose(w, raw, mask, counter)
        compare(machine, info, raw, mask, t, move, counter)
        first[(move != WAIT) & (first == 3)] = t
    return np.bincount(first, minlength=4).tolist()


def run(group, layout, seed, n, reader=None, trace=None, index=0):
    teams = LAYOUTS[layout]
    crowd = layout == 'five_way'
    w = quantize(from_file(CROWD if crowd else GENERAL))
    env = Campaign(n, seed, TEST, teams=teams)
    if group in ('limited', 'temporary'):
        env.stock[:n] = (380, 390, 250)
        env.hp[:n] = 0
    elif group == 'gold_shortage':
        env.stock[:n, 2] *= .1
        env.flow[:n, :, 2] *= .1
    elif group != 'normal':
        raise ValueError(group)
    if reader is not None:
        machine = Machine(reader, n)
        info = setup(n, 1, tuple(range(2, len(teams)+1)))
    counter = np.zeros(n, dtype=int)
    first = np.full(n, STEPS*STEP)
    skipped = np.zeros(n, dtype=int)
    overrides = np.zeros(n, dtype=int)
    for tick in range(STEPS):
        raw = facts(env)[:n]
        mask = env.legal()[:n]
        if group == 'limited' or (group == 'temporary' and tick < 6):
            mask[:, :2] = False
        action, streak = choose(w, raw, mask, counter if reader is not None else None)
        if reader is not None:
            compare(machine, info, raw, mask, tick, action, streak)
            overrides += action != choose(w, raw, mask)[0]
        if trace is not None:
            i = int(action[index])
            op = 'wait' if i == WAIT else ('train' if env.tech[index, i] else 'upgrade')
            trace.append(dict(time=tick*STEP, stock=env.stock[index].round(2).tolist(),
                              hp=env.hp[index].tolist(), tech=env.tech[index].tolist(),
                              seen=env.last_seen[index].tolist(), legal=mask[index].tolist(),
                              action=i, op=op, skips=int(streak[index])))
        counter = streak
        first[(first == STEPS*STEP) & (action != WAIT)] = tick*STEP
        skipped += (action == WAIT) & mask[:, :WAIT].any(axis=1)
        orders = legacy(env)
        orders[:n] = action
        env.step(orders)
        if trace is not None:
            trace[-1].update(after_hp=env.hp[index].tolist(), score=round(float(env.score[index]), 6))
    points = award(env, np.arange(n))
    return points, dict(points=round(float(points.mean()), 7),
                        first_s=round(float(first.mean()), 4), no_order=int((first == STEPS*STEP).sum()),
                        active_waits=round(float(skipped.mean()), 4),
                        interventions=int(overrides.sum()),
                        trained_cost=round(float((env.trained[:n] @ COST).sum(axis=1).mean()), 3),
                        tech_cost=round(float(env.investment[:n].sum(axis=1).mean()), 3),
                        units_lost=round(float(env.losses[:n].sum(axis=1).mean()), 3))


def evaluate(dest, n=2048):
    report = build(dest, variants=(CANDIDATE,))
    reader = Reader((dest/AI/(CANDIDATE.name+'.per')).read_text(encoding='ascii'))
    report['first_order_by_pulse'] = [fixed(reader, crowd) for crowd in (False, True)]
    report.update(n=n, results={}, checked_commands=0)
    effects = {}
    for i, group in enumerate(GROUPS):
        detail = report['results'][group] = {}
        for j, layout in enumerate(LAYOUTS):
            seed = 841000+100*i+j
            old, base = run(group, layout, seed, n)
            new, limited = run(group, layout, seed, n, reader)
            diff = new-old
            effects[group, layout] = diff
            detail[layout] = dict(seed=seed, base=base, candidate=limited,
                                  delta=stratified([diff]), improved=int((diff > 0).sum()),
                                  regressions=int((diff < 0).sum()),
                                  first_regression=int(np.flatnonzero(diff < 0)[0]) if (diff < 0).any() else None)
            report['checked_commands'] += len(diff)*STEPS
            print(group, layout, detail[layout]['delta']['delta_pp'], 'pp, overrides', limited['interventions'],
                  'never', base['no_order'], limited['no_order'], flush=True)
    for k, groups in (('restricted', GROUPS[1:3]), ('control', (GROUPS[0], GROUPS[3]))):
        report[k] = stratified([v for (g, _), v in effects.items() if g in groups])
    case = report['results']['temporary']['duel']
    if case['first_regression'] is not None:
        index = case['first_regression']
        pair = dict(group='temporary', layout='duel', seed=case['seed'], n=n, index=index)
        for label, candidate in [('base', None), ('guard', reader)]:
            trace = []
            scores, _ = run('temporary', 'duel', case['seed'], n, candidate, trace, index)
            pair[label] = dict(points=float(scores[index]), steps=trace)
        report['temporary_duel_example'] = pair
    report['passed'] = (n == 2048 and report['restricted']['ci95_pp'][0] > 0
                        and report['control']['ci95_pp'][0] >= -1
                        and all(x[-1] == 0 for x in report['first_order_by_pulse']))
    return report


if __name__ == '__main__':
    r = evaluate(DEST)
    OUT.write_text(json.dumps(r, indent=2, allow_nan=False)+'\n')
    print(r['restricted'], r['control'], 'passed', r['passed'])
