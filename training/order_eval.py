"""Evaluate frozen compressed policies under opponent and observation shifts."""
import argparse
import json
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from tools.per_vm import Reader
from training.field_economy import Depot
from training.order_tree import DEST, choose, query, verify
from training.raid_eval import WAITS, predict, rule
from training.raid_pack import read
from training.raid_trials import extract, interval, summarize
from training.raid_world import CELLS, World
from training.series_check import save
from training.stopping import read_actors
from training.stopping_eval import scenario

STARTS = dict(standard=916100, pressure=917100, spears=918100, noise=919100)
N = 256


class SpearDefence(Depot):
    def decision(self, extra_knights, extra_spears):
        selected = super().decision(extra_knights, extra_spears)
        n = self.size//2
        mask = self.legal()[n:]
        # Force a different opponent only. Research and training share a lane.
        order = np.asarray([4, 1, 2, 5, 3, 6, 0, 7])
        selected[n:] = order[mask[:, order].argmax(axis=1)]
        return selected


def interfere(obs, seed):
    """Perturb the initial report for a decision, never the units in the world."""
    rng = np.random.default_rng([seed, 551])
    out = obs.copy()
    n = len(obs)
    errors = rng.choice([-1, 0, 1], (n, 2), p=[.25, .50, .25])
    out[:, 13] = np.maximum(0, obs[:, 13]+errors[:, 0])
    guards = np.maximum(0, np.rint(obs[:, 5]*3)+errors[:, 1])
    out[:, 5] = guards/3
    out[:, 11] = guards*(obs[:, 11] > 0)
    out[:, 3] = out[:, 11] > 0
    return out


def collect(scene, spears):
    n = len(scene)
    world = World(scene.take(np.repeat(np.arange(n), len(WAITS))), np.tile(WAITS, n))
    if spears:
        world.depot = SpearDefence(world.depot.initial, world.depot.travel)
    outcomes = world.simulate(record=True, capture=slice(len(WAITS)-1, None, len(WAITS)))
    world.audit()
    return {k: v.reshape(n, len(WAITS)) for k, v in outcomes.items()}, world.records[0]


def game(split, i, models, teachers, trees, reader, n=N):
    scene = scenario(split, i, n, starts=STARTS)
    data, obs = collect(scene, split == 'spears')
    if split == 'noise':
        obs = interfere(obs, STARTS[split]+i)
    selected = {k: choose(tree, obs) for k, tree in trees.items()}
    selected['local'] = verify(reader, trees['local'], obs)
    selected['rule'] = rule(obs[:, :8])
    selected['average'] = np.mean([predict(model, obs[:, :8]) for model in teachers], 0).argmax(axis=1)
    selected['plan'] = query(models, obs).argmax(axis=1)
    selected['now'] = np.zeros(n, dtype=int)
    return {k: extract(data, value) for k, value in selected.items()}


def compare(cells, candidate, base):
    differences = [cell[candidate]['utility']-cell[base]['utility'] for cell in cells]
    pooled = np.concatenate(differences)
    n = max(1, int(np.ceil(len(pooled)*.05)))
    return dict(**interval(differences), worse_200=int((pooled < -200).sum()),
                lower_5_mean=round(float(np.sort(pooled)[:n].mean()), 4))


def assess(cells):
    report = {}
    for k, data in cells[0].items():
        summary = summarize({item: np.concatenate([c[k][item] for c in cells]) for item in data})
        bases = ['rule', 'average', 'plan', 'direct']
        contrast = {base: compare(cells, k, base) for base in bases if base != k}
        report[k] = dict(stats=summary, vs=contrast)
    return report


def evaluate(dest=DEST):
    trees = json.loads((dest/'trees.json').read_text())['trees']
    script = Reader((dest/'wait.per').read_text(encoding='ascii'))
    models, teachers = read_actors(), read()
    results, by_cell = {}, {}
    for split in STARTS:
        cells = [game(split, i, models, teachers, trees, script) for i in range(len(CELLS))]
        results[split] = assess(cells)
        by_cell[split] = [dict(cell=c, seed=STARTS[split]+i,
                               local_vs_rule=compare([cells[i]], 'local', 'rule'),
                               local_vs_plan=compare([cells[i]], 'local', 'plan'))
                          for i, c in enumerate(CELLS)]
        print(split, 'vs rule', {k: r['vs']['rule']['delta'] for k, r in results[split].items()
                                if k != 'rule'}, flush=True)
    standard = results['standard']['local']['vs']
    checks = dict(over_rule=standard['rule']['ci95'][0] > 0,
                  over_old=standard['average']['ci95'][0] > 0,
                  matched_target=standard['plan']['delta'] >= -15,
                  other_groups=all(results[k]['local']['vs']['rule']['ci95'][0] >= -5
                                   for k in STARTS if k != 'standard'),
                  rule_count=len(script.rules) <= 64, exact=True)
    count = len(STARTS)*len(CELLS)*N
    return dict(per_cell=N, verified=count, outcomes=count*len(WAITS), checks=checks,
                passed=all(checks.values()), script=script.summary(), splits=results, by_cell=by_cell)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=DEST)
    args = cli.parse_args()
    study = evaluate(args.out)
    save(args.out/'report.json', study)
    print(study['checks'], 'passed', study['passed'])
