"""Paired comparison of defender policies. See docs/waves-protocol.md."""
import argparse
import json
import os
from pathlib import Path
if __name__ == '__main__':
    for thread_key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[thread_key] = '1'

import numpy as np

from training.campaign import EXP, PERIOD, STEPS
from training.lines import ACTIONS, FEATURES, GROUPS, HP, IDLE, Lines, SCALE, load_actor, quantize
from training.lines_eval import OLD, RESERVE, command
from training.lines_stress import OPPONENTS, TRAINED, pressure
from training.matches import award
from training.production_eval import stratified
from training.series_check import collect, save
from training.waves import CONTACTS, SEEDS, WAVES, Waves

FOLDER = EXP/'waves-v1'
MEASURES = ('gap', 'incoming', 'standing', 'exposed', 'silent', 'points', 'losses', 'upgrades')
THREATS = ('strongest', 'ring', 'random')
BASE = dict(v3=OLD, lines=TRAINED, counter=None)


def actors():
    raw = json.loads((FOLDER/'actors.json').read_text())
    if raw['seeds'] != list(SEEDS):
        raise ValueError('missing or different seeds')
    all_seeds = np.asarray(raw['weights'])
    average = load_actor(FOLDER/'policy.json')
    np.testing.assert_equal(average, quantize(all_seeds.mean(axis=0)))
    return dict(BASE, waves=average, **{str(s): quantize(w) for s, w in zip(SEEDS, all_seeds)})


def moves(env, enemy, policy, focus, alarm):
    legal = env.legal()
    x = env.features(legal)
    if enemy == 'trained':
        orders = command(x, legal, TRAINED)
    elif enemy in ('rush', 'counter'):
        orders = pressure(env.observed(legal), legal, enemy == 'counter')
    else:
        raise ValueError(enemy)
    choice = (pressure(env.observed(legal)[focus], legal[focus], True) if policy is None else
              command(x[focus], legal[focus], policy))
    if alarm is not True:
        choice = np.where(alarm, choice, command(x[focus], legal[focus], OLD))
    orders[focus] = choice
    return orders


def wave_game(group, mode, seat, seed, n, rival, weights, late=False):
    teams = tuple(int(i != seat) for i in range(3))
    env = Waves(n, seed, teams=teams, defender=seat, mode=mode, group=group,
                traces=tuple(RESERVE), source=RESERVE)
    rows = env.focus
    readings = []
    for t in range(STEPS):
        env.step(moves(env, rival, weights, rows, not late or t >= PERIOD))
        if (t+1) % PERIOD == 0:
            gap, own = env.gap[rows], env.front[rows]
            readings.append(np.column_stack((gap, own-gap, own > 0, (own == 0) & (gap < 0))))
    if len(readings) != CONTACTS:
        raise ValueError('contact count')
    # There is a single local differential. Never pick an arbitrary attacker as
    # team representative since that army might be away from the fight.
    local = env.score[rows]
    points = (local > 1.e-9)+.5*(np.abs(local) <= 1.e-9)
    return np.column_stack((np.mean(readings, axis=0), env.trained[rows].sum(axis=1)==0,
                            points, env.losses[rows].sum(axis=1), env.researches[rows]))


def summary(data):
    return {k: round(float(v), 6) for k, v in zip(MEASURES, data.mean(axis=0))}


def difference(samples):
    if not samples or min(map(len, samples)) < 2:
        raise ValueError('insufficient independent starts')
    means = np.array([v.mean() for v in samples])
    error = np.sqrt(sum(v.var(ddof=1)/len(v) for v in samples))/len(samples)
    estimate = float(means.mean())
    return dict(delta=round(estimate, 5),
                ci95=np.round([estimate-1.96*error, estimate+1.96*error], 5).tolist())


def compare(cells, candidate, rival):
    diffs = [cell[candidate]-cell[rival] for cell in cells]
    return {field: difference([d[:, j] for d in diffs]) for j, field in enumerate(MEASURES)}


def study(cells, names):
    result = {key: summary(np.concatenate([c[key] for c in cells], axis=0)) for key in names}
    result['difference'] = {a+'_'+b: compare(cells, a, b) for a, b in
                            (('waves', 'lines'), ('waves', 'v3'), ('lines', 'v3'), ('waves', 'counter'),
                             ('late_waves', 'v3'), ('late_lines', 'v3'))}
    return result


def decision(overall, schedules):
    focal = overall['difference']['waves_lines']
    gain = focal['gap']
    special = dict(improvement=gain['delta'] >= 5, positive=gain['ci95'][0] > 0,
                   exposure=focal['exposed']['delta'] <= .01,
                   floor=min(r['difference']['waves_lines']['gap']['delta'] for r in schedules.values()) >= -25)
    selected = 'waves' if all(special.values()) else 'lines'
    metric = selected+'_v3'
    effects = overall['difference'][metric]
    gates = dict(positive=effects['gap']['ci95'][0] > 0,
                 all_modes=all(r['difference'][metric]['gap']['delta'] > 0 for r in schedules.values()),
                 no_extra_silent=effects['silent']['delta'] <= 0)
    return dict(special=special, selected=selected, gates=gates, pass_defense=all(gates.values()))


def defense(students, n=512, quiet=False):
    rows, all_cells = [], []
    names = (*students, 'late_lines', 'late_waves')
    for i, group in enumerate(GROUPS):
        for j, mode in enumerate(WAVES):
            seed = 976000+i*10+j
            seat = (i*len(WAVES)+j)%3
            spec = dict(group=group, mode=mode, seat=seat, seed=seed, n=n)
            outcomes = {}
            for enemy in OPPONENTS:
                outcomes[enemy] = {
                    name: wave_game(**spec, rival=enemy, weights=students[name.removeprefix('late_')],
                                    late=name.startswith('late_')) for name in names}
            cell = {k: np.mean([item[k] for item in outcomes.values()], axis=0) for k in names}
            all_cells.append(cell)
            per_enemy = {rival: {k: summary(value) for k, value in result.items() if k in ('v3', 'lines', 'waves',
                          'counter')} for rival, result in outcomes.items()}
            rows.append(dict(**spec, rivals=per_enemy, stats={k: summary(value) for k, value in cell.items()}))
            if not quiet:
                print(group, mode, [round(cell[k][:, 0].mean(), 1) for k in ('v3', 'lines', 'waves')], flush=True)
    table = study(all_cells, names)
    modes = {k: study(all_cells[j::len(WAVES)], names) for j, k in enumerate(WAVES)}
    groups = {k: study(all_cells[i*len(WAVES):(i+1)*len(WAVES)], names) for i, k in enumerate(GROUPS)}
    return dict(total_starts=n*len(rows), per_cell=n, overall=table, schedules=modes, groups=groups,
                decision=decision(table, modes), cells=rows)


def free_for_all(seed, n, selection, enemy, weights):
    env = Lines(n, seed, teams=(None,)*3, traces=tuple(RESERVE), source=RESERVE, group='normal')
    rng = np.random.default_rng([seed, 202])
    seat = np.arange(n) % env.players
    focus = seat*n+np.arange(n)
    seats = np.arange(env.size)//n
    ring = np.where(env._hostile[:, :, None], env.priority, env.players).argmin(axis=1).ravel()
    alarm = np.zeros(n, bool)
    active = np.zeros(n)
    for t in range(STEPS):
        orders = moves(env, enemy, weights, focus, alarm)
        active += alarm
        target = None
        contact = (t+1) % PERIOD == 0
        if contact:
            if selection == 'ring':
                target = ring
            elif selection == 'random':
                target = (seats+rng.integers(1, env.players, env.size)) % env.players
            elif selection != 'strongest':
                raise ValueError(selection)
        prior = np.ceil(env.hp/HP).sum(1)
        recruited = env.trained.sum(1)
        env.step(orders, target)
        if contact:
            # Include recruits that completed on the exact boundary. An empty
            # force merely pointing at someone cannot trigger their alarm.
            nonempty = prior+env.trained.sum(1)-recruited > 0
            alarm = ((env.contacts.reshape(env.players, n) == seat[None, :]) &
                     nonempty.reshape(env.players, n)).any(axis=0)
    return np.column_stack((award(env, focus), active/STEPS))


def ffa_guard(candidate, n=2048):
    result = {}
    for mode in THREATS:
        fixed = [free_for_all(977100, n, mode, e, OLD) for e in OPPONENTS]
        enabled = [free_for_all(977100, n, mode, e, candidate) for e in OPPONENTS]
        a, b = np.mean(fixed, axis=0), np.mean(enabled, axis=0)
        detail = {e: [float(l[:, 0].mean()), float(r[:, 0].mean())]
                  for e, l, r in zip(OPPONENTS, fixed, enabled)}
        result[mode] = dict(control=float(a[:, 0].mean()), enabled=float(b[:, 0].mean()),
                            duty_cycle=float(b[:, 1].mean()), by_enemy=detail,
                            **stratified([b[:, 0]-a[:, 0]]))
        print('FFA', mode, result[mode]['delta_pp'], result[mode]['ci95_pp'], flush=True)
    return dict(seed=977100, n=n, results=result,
                passed=all(r['ci95_pp'][0] >= -2 for r in result.values()))


def run():
    students = actors()
    data = defense(students)
    print('defense', data['decision'], flush=True)
    selected = data['decision']['selected']
    data['ffa'] = ffa_guard(students[selected])
    data['approved'] = data['decision']['pass_defense'] and data['ffa']['passed']
    print('approved', data['approved'], flush=True)
    save(FOLDER/'results.json', data)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path)
    args = p.parse_args()
    if args.archive:
        collect(args.archive, FOLDER, 'ppo-waves', FEATURES, ACTIONS, SCALE)
    run()
