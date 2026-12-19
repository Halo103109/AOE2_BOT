"""Paired, measured upgrade-versus-basic production study. See docs/lines-protocol.md."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'

import numpy as np

from training.lines import (ACTIONS, EXP, FEATURES, FOLDER, GROUPS, IDLE, Lines, SCALE, SEEDS,
                            STEP, STEPS, V3_FEATURES, VALUE, initial_weights, load_actor, quantize)
from training.matches import LAYOUTS, award
from training.production_eval import stratified
from training.series_check import collect, save

RESERVE = json.loads((EXP/'campaign-v3/reserve.json').read_text())
MODES = ('duel', 'two_teams', 'outnumbered', 'three_way')
PRIMARY = ('duel', 'two_teams', 'three_way')
WARM = quantize(initial_weights())
OLD = WARM.copy()
OLD[len(V3_FEATURES):] = 0
OLD[:, 4:7] = 0
OLD[0, 4:7] = -(2**28)


def command(x, legal, w):
    score = x @ w
    return np.where(legal, score, -(2**30)).argmax(axis=1)


def run(group, layout, seed, n, w, opponent=WARM, trace=None, index=0):
    teams, candidates = LAYOUTS[layout]
    env = Lines(n, seed, teams=teams, group=group, traces=tuple(RESERVE), source=RESERVE)
    rows = np.resize(candidates, n)*n+np.arange(n)
    first = np.full(n, STEP*STEPS)
    for t in range(STEPS):
        mask = env.legal()
        x = env.features(mask)
        orders = command(x, mask, opponent)
        if w is not opponent:
            orders[rows] = command(x[rows], mask[rows], w)
        issued = orders[rows] != IDLE
        first[issued] = np.minimum(first[issued], t*STEP)
        if trace is not None:
            k = rows[index]
            trace.append(dict(second=t*STEP, slot=int(k//n), action=ACTIONS[orders[k]],
                              stock=env.stock[k].round(3).tolist(), tech=env.tech[k].tolist(),
                              hp=env.hp[k].tolist(), visible=env.last_seen[k].tolist(),
                              legal=mask[k].tolist(), prior_score=round(float(env.score[k]), 6)))
        env.step(orders)
    points = award(env, rows)
    return points, dict(points=round(float(points.mean()), 7),
                        first_order=round(float(first.mean()), 4), no_order=int((first == STEP*STEPS).sum()),
                        no_recruits=int((env.trained[rows].sum(axis=1) == 0).sum()),
                        recruits=env.trained[rows].mean(axis=0).round(4).tolist(),
                        upgrades=round(float(env.researches[rows].mean()), 4),
                        converted=round(float(env.converted[rows].sum(axis=1).mean()), 4),
                        losses=round(float(env.losses[rows].sum(axis=1).mean()), 4),
                        power=round(float((env.hp[rows]*VALUE).sum(axis=1).mean()), 4))


def contrast(diff):
    return dict(**stratified([diff]), wins=int((diff > 0).sum()), regressions=int((diff < 0).sum()),
                first_regression=int(np.flatnonzero(diff < 0)[0]) if (diff < 0).any() else None)


def evaluate(folder, n):
    data = json.loads((folder/'actors.json').read_text())
    if tuple(data['seeds']) != SEEDS:
        raise ValueError('wrong seeds')
    w = np.asarray(data['weights'])
    candidate = load_actor(folder/'policy.json')
    np.testing.assert_array_equal(candidate, quantize(w.mean(axis=0)))
    result = dict(n=n, seeds=SEEDS, conditions={})
    trials = {}
    for i, group in enumerate(GROUPS):
        entries = result['conditions'][group] = {}
        for j, mode in enumerate(MODES):
            seed = 851000+100*i+j
            def play(policy, other=WARM):
                return run(group, mode, seed, n, policy, other)
            base, b = play(OLD)
            warm, h = play(WARM)
            learned, p = play(candidate)
            detail = dict(seed=seed, v3=b, warm=h, learned=p,
                          vs_v3=contrast(learned-base), vs_warm=contrast(learned-warm))
            alt = play(candidate, OLD)[0] - play(OLD, OLD)[0]
            detail['vs_v3_opponent_v3'] = contrast(alt)
            partial = None
            if mode == 'duel':
                partial = np.stack([play(quantize(v))[0]-base for v in w])
                detail['by_seed_vs_v3_pp'] = (partial.mean(axis=1)*100).round(4).tolist()
            entries[mode] = detail
            trials[group, mode] = (base, warm, learned, alt, partial)
            print(group, mode, 'old/warm/new', b['points'], h['points'], p['points'],
                  'vs v3', detail['vs_v3']['delta_pp'], flush=True)

    def combine(groups, modes):
        selected = [trials[g, m] for g in groups for m in modes]
        means = np.mean([[v.mean() for v in cell[:3]] for cell in selected], axis=0)
        summary = {k: round(float(v), 7) for k, v in zip(('v3', 'warm', 'learned'), means)}
        summary.update(vs_v3=stratified([x[2]-x[0] for x in selected]),
                       vs_warm=stratified([x[2]-x[1] for x in selected]),
                       vs_v3_opponent_v3=stratified([x[3] for x in selected]))
        if modes == ('duel',):
            individual = np.mean([x[4].mean(axis=1) for x in selected], axis=0)
            summary['by_seed_vs_v3_pp'] = np.round(individual*100, 4).tolist()
        return summary

    main = result['primary'] = combine(GROUPS, PRIMARY)
    by_group = result['by_condition'] = {g: combine([g], PRIMARY) for g in GROUPS}
    result['by_layout'] = {m: combine(GROUPS, (m,)) for m in MODES}
    result['passed'] = (n == 2048 and main['vs_v3']['ci95_pp'][0] > 0
                        and main['vs_warm']['ci95_pp'][0] > 0
                        and by_group['normal']['vs_v3']['ci95_pp'][0] >= -2
                        and by_group['short_gold']['vs_v3']['ci95_pp'][0] > 0)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unpack', type=Path)
    parser.add_argument('--out', type=Path, default=FOLDER)
    parser.add_argument('--trace', nargs=3, metavar=('CONDITION', 'MODE', 'INDEX'))
    args = parser.parse_args()
    if args.unpack:
        collect(args.unpack, args.out, 'ppo-lines', FEATURES, ACTIONS, SCALE)
    if args.trace:
        group, mode, index = args.trace
        seed = 851000+100*GROUPS.index(group)+MODES.index(mode)
        if not 0 <= int(index) < 2048:
            parser.error('index must be in [0,2048)')
        results = {}
        for label, policy in [('v3', OLD), ('warm', WARM), ('candidate', load_actor(args.out/'policy.json'))]:
            steps = []
            scores, _ = run(group, mode, seed, 2048, policy, trace=steps, index=int(index))
            results[label] = dict(result=float(scores[int(index)]), steps=steps)
        print(json.dumps(results, indent=2))
    else:
        report = evaluate(args.out, 2048)
        save(args.out/'report.json', report)
        print('Primary', report['primary'], 'passed', report['passed'])
