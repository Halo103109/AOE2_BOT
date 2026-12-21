"""Recover narrow withdrawal decisions from two frozen, selected Colab MLPs.

This retrospective export never fits a model or looks at teacher labels. Only
the training rows vote. Other panels can veto, never select, an action. Counts
refer to observations from synthetic arenas, not independent games or wins.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from training.apprentice import batch_data, compiled

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'experiments'
RECEIPT = RUNS / 'teachers/ab-withdraw-061.json'
PANELS = ('train', 'validation', 'final')
# The scenario fixtures use one TC or watch tower in cavalry.py and one
# shoreline castle in naval.py. The live adapters may cover a strict subset.
CASES = {'knight_tc': ('cavalry', 'garrison'), 'knight_tower': ('cavalry', 'fixed'),
         'galley_castle': ('naval', 'fixed')}
MIN_TRAIN_GROUPS = 20


def read_panel(folder, spec, name):
    if name not in PANELS:
        raise ValueError('unknown panel')
    path = Path(folder) / (name + '.json')
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 80 << 20:
        raise ValueError('invalid panel file')
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != spec[name]['sha256']:
        raise ValueError(f'{name} panel fingerprint mismatch')
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != spec[name]['rows']:
        raise ValueError('row count mismatch')
    return rows


def scenario(row):
    topic = row['topic']
    if topic not in ('cavalry', 'naval'):
        return None
    x = row['x']
    if (x['defense_fire_margin_ct'] > 0 or x['in_defense_fire_count'] != 1 or
            x['ally_support_near'] or x['ally_same_medium_near']):
        return None
    if (topic == 'cavalry' and x['self_is_cavalry'] != 1 or
            topic == 'naval' and x['self_is_water'] != 1):
        return None
    threats = [key for key, (kind, field) in CASES.items() if topic == kind and
               x[field + '_fire_margin_ct'] <= 0]
    if len(threats) != 1:
        return None
    return threats[0]


def panel_votes(rows, predictors):
    counts = {key: Counter() for key in CASES}
    groups = {key: set() for key in CASES}
    for row in rows:
        key = scenario(row)
        if key is None:
            continue
        model, predict = predictors[row['topic']]
        known = [a for a in row['legal'] if a in model['actions']]
        if 'withdraw' not in known or len(known) < 2:
            raise ValueError('no meaningful withdrawal choice')
        features = batch_data.transformed(model, row['x'], row['legal'])
        counts[key][predict(features, known)] += 1
        groups[key].add(row['group'])
    return {key: dict(votes=dict(votes), groups=len(groups[key]), rows=sum(votes.values()))
            for key, votes in counts.items()}


def decision(panels, key):
    """Abstain on missing evidence, model disagreement, or ambiguous cases."""
    if panels['train'][key]['groups'] < MIN_TRAIN_GROUPS:
        return None
    for split in PANELS:
        cell = panels[split][key]
        if not 0 < cell['groups'] <= cell['rows'] or cell['votes'] != {'withdraw': cell['rows']}:
            return None
    return 'withdraw'


def sources():
    selection = json.loads((RUNS / 'apprentice-results-v1.json').read_bytes())
    runs = json.loads((RUNS / 'apprentice-gpu-v1.json').read_bytes())['verified']
    study = json.loads((RUNS / 'apprentice-battle-v2.json').read_bytes())
    return dict(controls=selection['controls'], splits=study['splits'],
                models={topic: dict(run=run, sha256=runs[run]['model'])
                        for topic, run in selection['models'].items() if topic in ('cavalry', 'naval')})


def reproduce(controls, battle):
    from tools.learned_controls import load_controls
    specs = load_controls(controls)
    refs = sources()
    predictors = {}
    for topic, entry in refs['models'].items():
        model = specs[topic]['student']
        if batch_data.digest(model) != entry['sha256']:
            raise ValueError('selected model changed')
        predictors[topic] = model, compiled.compile_model(model).predict
    seen = set()
    panels = {}
    for split in PANELS:
        rows = read_panel(battle, refs['splits'], split)
        groups = {row['group'] for row in rows}
        if groups & seen:
            raise ValueError('arena group crossed panel boundary')
        seen.update(groups)
        panels[split] = panel_votes(rows, predictors)
    return dict(schema='ab.withdraw.v1', sources=refs, panels=panels,
                minimum_train_groups=MIN_TRAIN_GROUPS,
                actions={key: decision(panels, key) for key in CASES})


def load():
    report = json.loads(RECEIPT.read_bytes())
    if (report['schema'] != 'ab.withdraw.v1' or report['sources'] != sources() or
            report['minimum_train_groups'] != MIN_TRAIN_GROUPS or
            report['actions'] != {key: decision(report['panels'], key) for key in CASES}):
        raise ValueError('withdrawal evidence mismatch')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', type=Path, required=True)
    parser.add_argument('--battle', type=Path, required=True)
    args = parser.parse_args(argv)
    result = reproduce(args.controls, args.battle)
    if result != load():
        parser.error('MLP votes differ from the frozen projection')
    print(json.dumps(result['actions'], sort_keys=True))


if __name__ == '__main__':
    main()
