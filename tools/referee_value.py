"""Offline match referee: inspect a package, fit matched models, calibrate, judge, predict.

    python -m tools.referee_value inspect PACKAGE
    python -m tools.referee_value fit PACKAGE --plan PLAN --confirm-training
    python -m tools.referee_value calibrate|compare PACKAGE --plan PLAN
    python -m tools.referee_value final PACKAGE --plan PLAN [--holdout SEALED_PACKAGE]
    python -m tools.referee_value predict PACKAGE --plan PLAN [--input OTHER] --split dev --output FILE
    python -m tools.referee_value fixture FOLDER
    python -m tools.referee_value acceptance FOLDER --confirm-training

inspect and fixture need no PyTorch. fit and acceptance run an optimizer and
refuse to start without --confirm-training. Only final opens the sealed split.
"""
from __future__ import annotations

from argparse import ArgumentParser, RawDescriptionHelpFormatter
import json
import os
from pathlib import Path
from runpy import run_path

from training.loop.protocol import digest, require
from training.referee_value import contract, fixture, store, study

PROJECT = Path(__file__).resolve().parents[1]
SIZES = dict(train=24, dev=12, calibration=12, test=12)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def acceptance(folder):
    """The whole path on invented data, including an interrupted fit. No claim about real matches."""
    from training.referee_value.learner import fit
    from training.referee_value.model import restore
    folder = Path(folder)
    package = fixture.write(folder/'package', *fixture.build(SIZES))
    run = study.Study(package, study.fixture_plan(), folder/'out')
    train, spec, reasons = run.prepare()
    require(not reasons, 'fixture held: '+', '.join(reasons))
    checks = {}
    for architecture, view in study.VARIANTS:
        settings, bound, states = run.settings(architecture, view, 0), run.binding(train), []
        whole = fit(train, spec, settings, bound, checkpoint=states.append)
        again = fit(train, spec, settings, bound)
        # Through JSON, as a real restart would read it.
        resumed = fit(train, spec, settings, bound, resume=json.loads(json.dumps(states[0])))
        key = study.name(architecture, view)
        checks[key+'/repeat'] = digest(whole) == digest(again)
        checks[key+'/resume'] = states[0]['epoch'] < whole['epoch'] and digest(whole) == digest(resumed)
        checks[key+'/moved'] = digest(whole['model']['tensors']) != whole['initial']
        checks[key+'/learned'] = whole['curve'][-1] < whole['curve'][0]
        restore(whole['model'])
    run.fit()
    calibrated = run.calibrate()
    checks['calibration/no-worse'] = all(t['after'] <= t['before'] for t in calibrated.values())
    chosen = run.compare()
    final = run.final()
    checks['synthetic-never-eligible'] = not chosen['gate']['eligible'] and not final['gate']['eligible']
    checks['final-kept-selection'] = final['selected'] == chosen['selected']
    dev = contract.load(package, ('dev',), fields=run.fields)
    rows = run.predictor()(dev)
    checks['predictions'] = len(rows) == len(dev) and all(
        r['synthetic'] and abs(sum(r['probabilities'].values())-1) < 1.e-6 for r in rows if r['probabilities'])
    return dict(ok=all(checks.values()), synthetic=True, checks=checks, selected=chosen['selected'])


def main(argv=None):
    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('inspect', 'fit', 'calibrate', 'compare', 'final', 'predict', 'fixture',
                                     'acceptance'))
    p.add_argument('folder', type=Path, help='package folder, or a new folder for fixture and acceptance')
    p.add_argument('--plan', type=Path, default=study.DEFAULT)
    p.add_argument('--out', type=Path, help='result folder, default DATA_ROOT/training/referee-value')
    p.add_argument('--holdout', type=Path, help='separate package with the sealed split, for final')
    p.add_argument('--input', type=Path, help='predict this package with the models fitted on the first one')
    p.add_argument('--split', choices=contract.OPEN, default='dev')
    p.add_argument('--variant', help='predict with this variant instead of the selected one')
    p.add_argument('--output', type=Path, help='new immutable .json.gz file for predictions')
    p.add_argument('--confirm-training', action='store_true')
    a = p.parse_args(argv)
    if a.stage in ('fit', 'acceptance') and not a.confirm_training:
        p.error(f'{a.stage} runs an optimizer, add --confirm-training on the training machine')
    if a.stage == 'predict' and a.output is None:
        p.error('predict needs --output')
    if a.stage == 'fixture':
        emit(dict(package=contract.manifest(fixture.write(a.folder, *fixture.build(SIZES))).id, synthetic=True))
        return 0
    # Must be set before CUDA starts for a repeatable fit.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if a.stage == 'acceptance':
        result = acceptance(a.folder)
        emit(result)
        return 0 if result['ok'] else 1
    out = a.out or run_path(str(PROJECT/'tools'/'project_data.py'))['data_root']()/'training'/'referee-value'
    run = study.Study(a.folder, study.load_plan(a.plan), out)
    if a.stage == 'inspect':
        report = run.describe()
        emit(report)
        return 1 if report['holds'] else 0
    if a.stage == 'fit':
        run.fit(progress=emit)
    elif a.stage == 'calibrate':
        emit(run.calibrate())
    elif a.stage == 'predict':
        examples = contract.load(a.input or a.folder, (a.split,), fields=run.fields)
        rows = run.predictor(a.variant)(examples)
        emit(dict(rows=len(rows), sha256=store.write(a.output, rows), synthetic=examples.manifest.synthetic,
                  status={s: sum(r['status'] == s for r in rows) for s in ('ok', 'out-of-range', 'unsupported')}))
    elif a.stage == 'final':
        emit(study.summary(run.final(a.holdout)))
    else:
        emit(study.summary(run.compare()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
