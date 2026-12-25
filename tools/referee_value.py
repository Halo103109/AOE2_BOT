"""Offline match referee: inspect a package, fit matched models, calibrate, judge, predict.

    python -m tools.referee_value inspect PACKAGE --collection COLLECTION --sources STUDY
    python -m tools.referee_value fit PACKAGE --collection COLLECTION --sources STUDY --plan PLAN --confirm-training
    python -m tools.referee_value calibrate|compare PACKAGE --collection COLLECTION --plan PLAN
    python -m tools.referee_value registry NEW_FOLDER
    python -m tools.referee_value authorize PACKAGE --collection COLLECTION --sources STUDY --plan PLAN
                                          --holdout SEALED_REQUEST
    python -m tools.referee_value final PACKAGE --collection COLLECTION --plan PLAN --holdout SEALED_PACKAGE
    python -m tools.referee_value predict PACKAGE --collection COLLECTION --plan PLAN [--input OTHER] --split dev
                                          --output FILE
    python -m tools.referee_value handoff EXPORT_ACCEPTANCE_OR_PILOT_FOLDER --output NEW_FOLDER
    python -m tools.referee_value fixture FOLDER
    python -m tools.referee_value acceptance FOLDER --confirm-training

inspect, registry, handoff and fixture need no PyTorch. fit and acceptance run an optimizer and
refuse to start without --confirm-training. authorize spends the sealed games on the frozen
selection for good. Real ones need its recording permit and the finished host root, see
docs/referee-sealed-host.md. Only final opens the package. Every formal stage names the
collection, because models are bound to it and to its sealed schedule. Public test packages need
--synthetic, which formal data refuses.
"""
from __future__ import annotations

from argparse import ArgumentParser, RawDescriptionHelpFormatter
import json
import os
from pathlib import Path
from runpy import run_path
from shutil import copytree

from training.loop.protocol import digest, require
from training.referee_data import registry as studies
from training.referee_value import contract, fixture, handoff, inputs, store, study

PROJECT = Path(__file__).resolve().parents[1]
SIZES = dict(train=24, dev=12, calibration=12)
HOLDOUT = dict(test=12)


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True), flush=True)


def refusal(act):
    """The message of the ValueError that act must raise, or None."""
    try:
        act()
    except ValueError as exc:
        return str(exc)
    return None


def acceptance(folder):
    """The whole path on invented data, including an interrupted fit. No claim about real matches."""
    from training.referee_value.learner import fit
    from training.referee_value.model import restore
    folder = Path(folder)
    registry = studies.create(folder/'registry')
    package = fixture.write(folder/'package', *fixture.build(SIZES))
    holdout = fixture.write(folder/'sealed', *fixture.build(HOLDOUT, seed=1, seal=registry.id))
    checks = {}
    with handoff.Watch(holdout) as watch:
        run = study.Study(package, study.fixture_plan(), folder/'out', synthetic=True, registry=registry)
        train, spec, reasons = run.prepare()
        require(not reasons, 'fixture held: '+', '.join(reasons))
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
        checks['sealed/needs-authorization'] = 'no holdout authorization' in (refusal(lambda: run.final(holdout)) or '')
        run.authorize(holdout)
    checks['sealed/unopened-until-final'] = not watch.opened
    final = run.final(holdout)
    checks['synthetic-never-eligible'] = not chosen['gate']['eligible'] and not final['gate']['eligible']
    checks['final-kept-selection'] = final['selected'] == chosen['selected']
    checks['support/complete'] = all(s['share'] == 1. for s in final['support'].values())
    # A copied result folder may repeat the same selection, read-only. Another selection may not follow it.
    copytree(folder/'out', folder/'copied')
    with handoff.Watch(holdout) as watch:
        same = study.Study(package, run.plan, folder/'copied', synthetic=True, registry=registry)
        checks['sealed/same-selection-is-read-back'] = digest(same.final(holdout)) == digest(final)
        other = study.Study(package, study.fixture_plan(seeds=[0]), folder/'elsewhere', synthetic=True,
                            registry=registry)
        other.fit()
        other.calibrate()
        other.compare()
        checks['sealed/spent-in-any-folder'] = (
            'already spent' in (refusal(lambda: other.authorize(holdout)) or '')
            and 'no holdout authorization' in (refusal(lambda: other.final(holdout)) or ''))
    checks['sealed/not-reopened'] = not watch.opened
    dev = contract.load(package, ('dev',), fields=run.fields, synthetic=True)
    rows = run.predictor()(dev)
    checks['predictions'] = len(rows) == len(dev) and all(
        r['synthetic'] and abs(sum(r['probabilities'].values())-1) < 1.e-6 for r in rows if r['probabilities'])
    # Policies nobody trained on: the comparison must refuse exactly what the predictor refuses.
    strange = fixture.write(folder/'strange', *fixture.build(SIZES, policies=dict(dev=('gamma', 'delta'))))
    blind = study.Study(strange, study.fixture_plan(seeds=[0]), folder/'strange-out', synthetic=True)
    blind.fit()
    blind.calibrate()
    judged = blind.compare()
    answers = blind.predictor('linear-snapshot')(blind.data()['dev'])
    checks['support/unseen-policies-refused'] = (
        judged['selected'] is None and judged['models'] == {}
        and 'no-supported-prediction/dev' in judged['gate']['reasons']
        and all(r['status'] == inputs.REFUSED and r['probabilities'] is None for r in answers))
    return dict(ok=all(checks.values()), synthetic=True, checks=checks, selected=chosen['selected'])


def main(argv=None):
    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=('inspect', 'fit', 'calibrate', 'compare', 'registry', 'authorize', 'final',
                                     'predict', 'handoff', 'fixture', 'acceptance'))
    p.add_argument('folder', type=Path, help='package folder, or a new folder for registry, fixture and acceptance')
    p.add_argument('--plan', type=Path, default=study.DEFAULT)
    p.add_argument('--out', type=Path, help='result folder, default DATA_ROOT/training/referee-value')
    p.add_argument('--registry', type=Path, help='study registry, default DATA_ROOT/training/referee-registry')
    p.add_argument('--collection', type=Path, help='folder of referee_export.py collect that holds this package. '
                   'Every formal stage needs it')
    p.add_argument('--sources', type=Path, help='recorded study folder behind the collection, or a complete copy. '
                   'Its files are read again. inspect, fit and authorize need it')
    p.add_argument('--holdout', type=Path, help='sealed package for final, sealed export request for authorize')
    p.add_argument('--synthetic', action='store_true', help='read a public test package, never formal data')
    p.add_argument('--input', type=Path, help='predict this package with the models fitted on the first one')
    p.add_argument('--split', choices=contract.OPEN, default='dev')
    p.add_argument('--variant', help='predict with this variant instead of the selected one')
    p.add_argument('--output', type=Path, help='new immutable .json.gz file for predictions, or new folder for handoff')
    p.add_argument('--confirm-training', action='store_true')
    a = p.parse_args(argv)
    if a.stage in ('fit', 'acceptance') and not a.confirm_training:
        p.error(f'{a.stage} runs an optimizer, add --confirm-training on the training machine')
    if a.stage in ('predict', 'handoff') and a.output is None:
        p.error(f'{a.stage} needs --output')
    if a.stage in ('authorize', 'final') and a.holdout is None:
        p.error(f'{a.stage} needs --holdout')
    if a.stage == 'registry':
        made = studies.create(a.folder)
        emit(dict(registry=made.id, root=str(made.root)))
        return 0
    if a.stage == 'handoff':
        # A pilot leaves a whole collection, an export acceptance leaves single packages.
        result = (handoff.collection if (a.folder/'collected').is_dir() else handoff.run)(a.folder, a.output)
        emit(result)
        return 0 if result['ok'] else 1
    if a.stage == 'fixture':
        emit(dict(package=contract.manifest(
            fixture.write(a.folder, *fixture.build(SIZES)), synthetic=True).id, synthetic=True))
        return 0
    # Must be set before CUDA starts for a repeatable fit.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if a.stage == 'acceptance':
        result = acceptance(a.folder)
        emit(result)
        return 0 if result['ok'] else 1
    root = run_path(str(PROJECT/'tools'/'project_data.py'))['data_root']()/'training'
    run = study.Study(a.folder, study.load_plan(a.plan), a.out or root/'referee-value', synthetic=a.synthetic,
                      registry=a.registry or root/'referee-registry', collection=a.collection,
                      sources=a.sources)
    if a.stage == 'inspect':
        report = run.describe()
        emit(report)
        return 1 if report['holds'] or not (a.synthetic or report['formal']['ready']) else 0
    if a.stage == 'fit':
        run.fit(progress=emit)
    elif a.stage == 'calibrate':
        emit(run.calibrate())
    elif a.stage == 'predict':
        examples = contract.load(a.input or a.folder, (a.split,), fields=run.fields, synthetic=a.synthetic)
        rows = run.predictor(a.variant)(examples)
        emit(dict(rows=len(rows), sha256=store.write(a.output, rows), synthetic=examples.manifest.synthetic,
                  status={s: sum(r['status'] == s for r in rows) for s in ('ok', 'out-of-range', 'unsupported')}))
    elif a.stage == 'authorize':
        emit(run.authorize(a.holdout))
    elif a.stage == 'final':
        emit(study.summary(run.final(a.holdout)))
    else:
        report = run.compare()
        emit(study.summary(report))
        return 0 if report['selected'] else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
