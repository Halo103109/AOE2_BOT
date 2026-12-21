"""Paired team evaluation and exact decision traces for offline campaigns."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from training.campaign import (Campaign, DATA, TABLE, STEP, STEPS,
                               PERIOD, NAMES, TEST, WAIT)
from training.train_campaign import choose, observe

LAYOUTS = {
    'duel': ((0, 1), (0, 1)),
    'outnumbered': ((0, 1, 1), (0,)),
    'paired': ((0, 1, 1), (1, 2)),
    'two_teams': ((0, 1, 0, 1), (0, 1, 2, 3)),
    'three_way': ((0, 1, 2), (0, 1, 2)),
    'five_way': (tuple(range(5)), tuple(range(5))),
    'full': (tuple(range(8)), tuple(range(8))),
}
V2 = np.array(json.loads((DATA / 'policy.json').read_text())['weights'])


def team_points(env):
    """Tied top sides split one point equally. Never count teammates as opponents."""
    by_seat = env.score.reshape(env.players, env.n)
    standings = by_seat[[side[0] for side in env.sides]]
    top = np.abs(standings-standings.max(axis=0)) <= 1e-9
    return top / top.sum(axis=0)


def award(env, focus):
    sides = np.empty(env.players, dtype=int)
    for index, seats in enumerate(env.sides):
        sides[seats] = index
    return team_points(env)[sides[focus // env.n], np.arange(env.n)]


def legacy(env, w=None):
    """Restrict both baselines to counts at the last contact with one opponent."""
    x, prior, mask = observe(env, remembered=True)
    return choose(prior if w is None else prior + x @ w, mask)


def snapshot(env, game):
    rows = np.arange(env.players)*env.n + game
    return {k: getattr(env, k)[rows].tolist() for k in (
        'stock', 'efficiency', 'hp', 'tech', 'eta', 'job', 'last_seen', 'trained',
        'losses', 'investment', 'score')}


def play(env, focus, actor, opponent=legacy, record=None):
    """Replace just one seat per game. All commands are committed simultaneously."""
    trace = []
    if record is not None:
        rows = np.arange(env.players)*env.n + record
    for t in range(STEPS):
        moves = opponent(env)
        moves[focus] = actor(env)[focus]
        if record is not None:
            actions = [
                'wait' if a == WAIT else ('train ' if env.tech[r, a] else 'research ')+NAMES[a]
                for r, a in zip(rows, moves[rows])]
            detail = dict(turn=t, seconds=t*STEP, before=snapshot(env, record),
                          legal=env.legal()[rows].tolist(), orders=actions,
                          income=(env.flow[rows, t]*env.efficiency[rows, None]).tolist())
        reward = env.step(moves)
        if record is not None:
            detail.update(after=snapshot(env, record), reward=reward[rows].tolist(),
                          targets=env.contacts[rows].tolist() if env.turn % PERIOD == 0 else None)
            trace.append(detail)
    return award(env, focus), trace


def effect(delta):
    radius = 1.96*delta.std(ddof=1)/np.sqrt(len(delta))
    return dict(delta_pp=round(float(delta.mean()*100), 3),
                paired_ci95_pp=np.round(100*np.array([delta.mean()-radius, delta.mean()+radius]), 3).tolist())


def run(layout, seed, n, actor, opponent=legacy, traces=TEST, record=None, source=None):
    teams, seats = LAYOUTS[layout]
    env = Campaign(n, seed, traces, teams=teams, source=source)
    if record is not None and not 0 <= record < n:
        raise ValueError('record index outside batch')
    focus = np.resize(seats, n)*n + np.arange(n)
    points, events = play(env, focus, actor, opponent, record)
    details = None
    if record is not None:
        details = {'schema': 1, 'teams': teams, 'batch': n, 'seed': seed, 'index': record,
                   'focus': int(focus[record]//n), 'trace': traces[env.trace[record]],
                   'patch': TABLE['patch'], 'units': NAMES, 'events': events,
                   'points': float(points[record])}
    return points, details


def paired(layout, n, seed, actor, control=legacy, opponent=legacy, traces=TEST):
    baseline, _ = run(layout, seed, n, control, opponent, traces)
    candidate, _ = run(layout, seed, n, actor, opponent, traces)
    delta = candidate - baseline
    losses = np.flatnonzero(delta < 0)
    return dict(n=n, seed=seed, baseline=round(float(baseline.mean()), 6),
                candidate=round(float(candidate.mean()), 6),
                improved=int((delta > 0).sum()), regressed=int(len(losses)),
                example_regression=int(losses[0]) if len(losses) else None,
                **effect(delta))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--seed', type=int, default=819200)
    p.add_argument('--out', type=Path, help='default: unique run in project data/simulations')
    p.add_argument('--layout', choices=LAYOUTS)
    p.add_argument('--record', type=int)
    args = p.parse_args()
    if args.batch < 2 or (args.record is not None and args.layout is None):
        p.error('batch >= 2 and --layout for --record')
    if args.out is None:
        from tools.project_data import next_folder
        args.out = next_folder("simulations", "layouts")
        print(args.out)
    def v2(env):
        return legacy(env, V2)
    args.out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for i, label in enumerate(LAYOUTS):
        if args.layout and label != args.layout:
            continue
        seed = args.seed + i
        if args.record is None:
            reports[label] = paired(label, args.batch, seed, v2)
            print(label, reports[label], flush=True)
        else:
            for version, actor in [('baseline', legacy), ('v2', v2)]:
                _, data = run(label, seed, args.batch, actor, record=args.record)
                path = args.out / f'{label}-{args.record}-{version}.json'
                path.write_text(json.dumps(data, indent=2)+'\n')
                print(path, data['points'])
    if reports:
        name = args.layout or 'report'
        (args.out / f'{name}.json').write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
