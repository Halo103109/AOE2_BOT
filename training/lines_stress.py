"""Frozen longer trajectories and non-idling opponents for the seven-unit actor."""
import os
if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.campaign import COUNTER, PERIOD
from training.lines import COST, FOLDER, HP, IDLE, Lines, STEPS, VALUE, load_actor
from training.lines_eval import MODES, OLD, RESERVE, WARM, command
from training.matches import LAYOUTS, award
from training.production_eval import stratified
from training.series_check import save

OPPONENTS = ('rush', 'counter', 'trained')
STUDENTS = ('v3', 'warm', 'trained', 'counter')
TRAINED = load_actor(FOLDER/'policy.json')
MODELS = {'v3': OLD, 'warm': WARM, 'trained': TRAINED}
OUT = FOLDER/'long.json'


def pressure(raw, legal, counter):
    """Hand policies see the same observations and masks as the learner."""
    n = len(raw)
    # Prefer fielding a knight or an unlocked line. Cheap base units precede
    # their unresearched upgrades unless a counter army already exists.
    scores = np.broadcast_to([12, 10, 6, 8, 9, 5, 7, -20], (n, 8)).copy()
    scores[:, 1:4] -= (1-raw[:, 11:14])*6
    if counter:
        seen = raw[:, 7:11]*COST[:4].sum(axis=1)
        seen[:, 1:4] += raw[:, 17:20]*COST[4:].sum(axis=1)
        needed = COUNTER[seen.argmax(axis=1)]
        line = np.array([0, 1, 2, 3, 1, 2, 3, -1])
        scores += ((needed[:, None] == line) & (seen.sum(axis=1)[:, None] > 0))*20
        scores[:, 1:4] += (raw[:, 14:17] >= 2)*9
    choice = np.where(legal, scores, -50).argmax(axis=1)
    if np.any((choice == IDLE) & legal[:, :IDLE].any(axis=1)):
        raise AssertionError('hand policy waited unnecessarily')
    return choice


def play(layout, seed, n, targets, student, opponent, trace=None, index=0):
    teams, candidates = LAYOUTS[layout]
    env = Lines(n, seed, teams=teams, group='normal', traces=tuple(RESERVE), source=RESERVE)
    focus = np.resize(candidates, n)*n+np.arange(n)
    rng = np.random.default_rng([seed, 831])
    if targets == 'ring':
        circle = np.where(env._hostile[:, :, None], env.priority, env.players).argmin(axis=1).ravel()
    results = {}
    for t in range(STEPS*3):
        # All buildings in this protocol are complete from the beginning.
        # Restart only the input-flow index; every dynamic state is retained.
        if env.turn == STEPS:
            env.turn = 0
        legal = env.legal()
        raw = env.observed(legal)
        x = None
        if opponent in MODELS or student in MODELS:
            x = env.features(legal)

        def order(mode, rows):
            if mode in MODELS:
                return command(x[rows], legal[rows], MODELS[mode])
            if mode not in ('counter', 'rush'):
                raise ValueError(mode)
            return pressure(raw[rows], legal[rows], mode == 'counter')
        move = order(opponent, slice(None))
        if student != opponent:
            move[focus] = order(student, focus)
        aim = None
        if (t+1) % PERIOD == 0 and targets != 'strongest':
            if targets == 'ring':
                aim = circle
            elif targets == 'random':
                aim = (np.arange(env.size)//n + rng.integers(1, env.players, env.size)) % env.players
            else:
                raise ValueError(targets)
        if trace is not None:
            row = focus[index]
            trace.append((t, int(move[row]), env.stock[row].round(1).tolist(),
                          np.ceil(env.hp[row]/HP).tolist()))
        env.step(move, aim)
        if t+1 in (STEPS, STEPS*3):
            pts = award(env, focus)
            results[str((t+1)//STEPS*6)] = (pts, dict(
                points=round(float(pts.mean()), 6),
                power=round(float((env.hp[focus]*VALUE).sum(axis=1).mean()), 4),
                upgrades=round(float(env.researches[focus].mean()), 6),
                losses=round(float(env.losses[focus].sum(axis=1).mean()), 4),
                recruits=env.trained[focus].mean(axis=0).round(4).tolist()))
    return results


def evaluate(n):
    report = dict(n=n, layouts={})
    for i, mode in enumerate(MODES):
        seed = 874100+i
        modes = ['strongest', 'ring', 'random'] if mode == 'three_way' else ['strongest']
        rows = report['layouts'][mode] = dict(seed=seed)
        for targeting in modes:
            cells = {}
            for enemy in OPPONENTS:
                cells[enemy] = {p: play(mode, seed, n, targeting, p, enemy) for p in STUDENTS}
            item = rows[targeting] = {}
            for duration in ('6', '18'):
                summary = item[duration] = {}
                for enemy in OPPONENTS:
                    summary[enemy] = {a: trial[duration][1] for a, trial in cells[enemy].items()}
                def across(name):
                    return np.mean([v[name][duration][0] for v in cells.values()], axis=0)
                averages = {a: across(a) for a in STUDENTS}
                summary['average'] = {a: round(float(v.mean()), 6) for a, v in averages.items()}
                summary['comparisons'] = {a: stratified([averages['trained']-averages[a]])
                                          for a in STUDENTS if a != 'trained'}
                print(mode, targeting, duration, summary['average'], flush=True)
        short, long = (rows['strongest'][t]['comparisons'] for t in ('6', '18'))
        rows['passed'] = (n == 1024 and mode != 'outnumbered'
                          and all(long[k]['ci95_pp'][0] > 0 for k in ('warm', 'counter'))
                          and min(t['v3']['ci95_pp'][0] for t in (short, long)) >= -2)
        print('Selected', mode, rows['passed'], flush=True)
    return report


if __name__ == '__main__':
    save(OUT, evaluate(1024))
