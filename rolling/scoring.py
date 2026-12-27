"""Validate native π/V reports before publishing them or reusing their receipts."""
from __future__ import annotations

from math import isclose, isfinite, log

from continuity.source import equal
from training.loop import evaluation, value_strata
from training.loop.predict import valid_probabilities
from training.loop.protocol import OUTCOMES, digest, require

BASELINE_PROTOCOL = dict(schema='ab.loop.baseline.v1', features=list(evaluation.LINEAR), steps=100, l2=.01)


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _loss(x):
    # Native log loss floors each probability at 1e-15.
    return _number(x) and 0 <= x <= -log(1e-15)+1e-9


def _rate(x):
    return _number(x) and 0 <= x <= 1.+1e-9


def check_baseline(ref, train, identity):
    equal({k: ref[k] for k in BASELINE_PROTOCOL}, BASELINE_PROTOCOL, 'baseline protocol')
    require(ref['train'] == identity and all(ref[k] == train[k] for k in ('reference', 'engine', 'salt')),
            'wrong baseline provenance')
    require(valid_probabilities(ref['prior'], len(OUTCOMES))
            and len(ref['linear']) == len(evaluation.LINEAR)+1
            and all(len(row) == len(OUTCOMES) and all(map(_number, row)) for row in ref['linear']),
            'invalid baseline parameters')


def _temperature(scale, identity, counts):
    grid = evaluation.TEMPERATURES
    t, invalid = scale['temperature'], scale['invalid_temperatures']
    require(type(t) is float and t in grid and scale['original'] == identity['model']
            and scale['set'] == identity['calibration'], 'wrong calibration')
    equal(scale['families'], counts['families'], 'calibration support')
    equal(scale['selected_from'], list(grid), 'temperature grid')
    require(isinstance(invalid, list) and all(type(x) is float and x in grid for x in invalid)
            and invalid == sorted(set(invalid)) and t not in invalid and 1. not in invalid
            and scale['boundary'] == ('lower' if t == grid[0] else 'upper' if t == grid[-1] else None),
            'invalid temperature selection')
    before, after = scale['before'], scale['after']
    require(_loss(before) and _loss(after) and after <= before and (t == 1.) == (after == before),
            'invalid calibration loss')
    return t


def _policy(report):
    require(_loss(report['log_loss']) and _rate(report['accuracy']) and _rate(report['nontrivial_fraction']),
            'invalid imitation metrics')
    for key in ('sampled_disagreement', 'always_base_accuracy', 'nontrivial_accuracy'):
        require(_rate(report[key]) if report['nontrivial_fraction'] else report[key] is None, 'invalid '+key)
    for name in ('override', 'screen_switch', 'screen_immediate'):
        row = report[name]
        n, families = row['opportunities'], row['families']
        require(type(n) is type(families) is int and 0 <= families <= n <= report['counts']['samples']
                and families <= report['counts']['families'] and bool(n) == bool(families), 'invalid '+name)
        for key in ('top_accuracy', 'expected_agreement'):
            require(_rate(row[key]) if n else row[key] is None, 'invalid '+name+' '+key)


def _value(report, identity):
    counts, scores, gain = report['counts'], report['scores'], report['gain']
    require(report['baseline'] == identity['baseline'] and report['strata']['schema'] == value_strata.SCHEMA
            and report['strata']['split'] == 'dev', 'wrong value evaluation')
    require(set(scores) == {'v', 'prior', 'logistic'} and report['by_phase']
            and set(report['by_phase']) <= {'early', 'mid', 'late'}, 'missing value scores')
    for row in [*scores.values(), *report['by_phase'].values()]:
        require(_loss(row['log_loss']) and _number(row['brier']) and 0 <= row['brier'] <= 2.+1e-5
                and _rate(row['win_ece']) and _rate(row['unresolved_rate']), 'invalid value metrics')
    expected = {name+'_'+kind for name in ('prior', 'logistic') for kind in ('brier', 'log_loss')}
    require(set(gain) == expected, 'wrong paired comparisons')
    for row in [*scores.values(), *gain.values()]:
        equal([row['families'], row['n']], [counts['families'], counts['samples']], 'evaluation support')
    for name, row in gain.items():
        control, metric = name.split('_', 1)
        require(all(_number(row[k]) for k in ('low', 'high', 'delta')) and row['low'] <= row['high']
                and isclose(row['delta'], scores[control][metric]-scores['v'][metric], abs_tol=1e-9),
                'invalid paired gain')
    require(report['beats_both'] is all(row['low'] > 0 for row in gain.values()), 'wrong gain verdict')


def validate(saved, identity, state, dev_counts, cal_counts):
    require(saved['snapshot'] == identity['snapshot'] and saved['formal_admission'] is False,
            'wrong score provenance')
    score = saved['score']
    equal(score['fit'], state['plan'], 'score plan')
    equal(score['curve'], state['curve'], 'score curve')
    require(score['checkpoint'] == identity['checkpoint'], 'score of another checkpoint')
    model, scale, report = state['model'], score['calibration'], score['evaluation']
    equal(report['counts'], dev_counts, 'development counts')
    if identity['head'] == 'value':
        model = dict(model, temperature=_temperature(scale, identity, cal_counts))
        _value(report, identity)
    else:
        require(scale is None and report.get('baseline') is None, 'unexpected calibration or baseline')
        _policy(report)
    equal(score['model'], model, 'scored model')
    require(report['model'] == digest(model) and report['dataset'] == identity['dev'],
            'wrong development evaluation')
    return dict(score=digest(saved), model=report['model'], evaluation=report, calibration=scale)
