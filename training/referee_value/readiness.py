"""May the formal, planned fit begin? Counts and coverage only, no score, win rate or model output.

`holds` of a study says whether a fit could run at all. This adds what a planned study needs before
its first update: the complete frozen schedule, enough answered openings in every open split, and
sealed openings chosen in advance. It changes no threshold, weight or selection.

The sealed games will be exported by the code that runs then, and the final evaluation accepts them only
under the very identity of the open package. `outdated` compares the two before anything is fitted or
reserved. An older package stays readable and keeps its name, it only starts nothing new.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from training.loop import archive, engines, pool, siege, study as seats
from training.loop.protocol import digest, require
from training.referee_data import collection, package, schema, tasks

from . import store
from .contract import HORIZONS, OPEN, SEALED, SHARED_IDENTITY, window


def bind(folder, manifest, sources=None):
    """The checked collection behind exactly this package. `sources` is the recorded study folder or its copy."""
    ledger = collection.confirm(folder, sources)
    require(ledger['package'] == manifest.id, 'collection of another package')
    # confirm has compared this protocol with the ledger.
    plan = archive.read(Path(folder)/'protocol.json.gz')['plan']
    return dict(ledger, plan=plan, purpose=plan.get('purpose'))


def check_sealed(ledger, schedule):
    """The schedule that a sealed request carries is the one frozen before the fit, game by game."""
    plan = ledger and ledger['sealed_schedule']
    require(plan, 'the frozen sealed schedule is needed, name the collection')
    require(schedule is not None, 'the sealed request names no schedule')
    require(digest(schedule) == digest(plan), 'sealed games differ from the frozen schedule')


def check_exported(ledger, receipt, matches):
    """A sealed package holds the authorized recording of every task. Reads its manifest records only."""
    rows, task = tasks.scheduled(ledger['sealed_schedule']), dict(map(tuple, receipt['tasks']))
    require(set(task.values()) == set(rows) and set(task) == {m['recording'] for m in matches}, 'sealed games differ '
            'from the frozen schedule')
    for m in matches:
        job = rows[task[m['recording']]]['job']
        require((m['family'], m['seed']) == (job['family'], job['seed']), 'sealed game of another task')


def build(profile):
    """The build with which this checkout records and replays on the pinned simulator, named without loading it."""
    pin = next(p for p in (engines.ORIGINAL, schema.PIN_V2, schema.PIN_V4)
               if p['revision'] == profile.engine['revision'])
    return digest(dict(sim=pin['build'], loop=pool._tree(Path(pool.__file__).resolve().parent), siege=siege.micro_id()))


def current(manifest):
    """The shared identity that this code would write into a package of the same registered profile."""
    profile = package.profile_of(manifest.raw)
    return dict(schema=profile.package, feature_schema=profile.feature_schema, input_schema=schema.INPUT_SCHEMA,
                feature_names=list(profile.names), grid_channels=list(profile.channels),
                engine=dict(profile.engine, build=build(profile)), rule=profile.rule, producer=package.producer())


def outdated(manifest, schedule=None):
    """What would keep sealed games of this schedule, made by this code, from matching the open package.

    Names of shared identity fields, and 'schedule' for one of another engine build or salt. Empty means they
    can match. Reads the manifest and this checkout only. The final evaluation still compares everything itself.
    """
    made, now = manifest.identity(), current(manifest)
    out = [k for k in SHARED_IDENTITY if digest(made[k]) != digest(now[k])]
    if schedule is not None and (schedule['engine'], schedule['salt']) != (made['engine']['build'], manifest.salt):
        out.append('schedule')
    return out


def advice(fields):
    """What a person can do about the fields that `outdated` names, or None."""
    if not fields:
        return None
    if 'engine' in fields:      # another export would not help, the strict replay refuses these recordings
        return ('the games were played by another build of training/loop, which this code can neither replay nor '
                'record. Use the checkout of that build, or plan a new study')
    if fields == ['schedule']:
        return 'name the sealed schedule that was frozen for this very study'
    return ('another version of the exporter wrote this package. Collect the same recordings again with this code '
            '(referee_export.py collect, new output folder) and fit that package')


def _versions(run):
    """Which code made the package and which code runs now, by digest."""
    made, now = run.manifest.identity(), current(run.manifest)
    old, new = made['producer']['files'], now['producer']['files']
    found = run.outdated()
    return dict(outdated=found, advice=advice(found), model=store.code_id(),
                producer=dict(package=digest(made['producer']), current=digest(now['producer']),
                              changed=sorted(k for k in {*old, *new} if old.get(k) != new.get(k))),
                build=dict(package=made['engine']['build'], current=now['engine']['build']))


def _windows(run):
    """Openings per split in which each window was really observed."""
    out = {}
    for split, x in run.data().items():
        families = np.array([r['family'] for r in x.meta])
        out[split] = {}
        for h in HORIZONS:
            columns = [window(n) == h for n in x.manifest.names]
            seen = x.mask[:, :, columns].any(axis=(1, 2))
            out[split][f'{h}s'] = len(set(families[seen]))
    return out


def _policies(run, spec):
    """Controller versions per split, split by whether the vocabulary covers them. Counted in openings."""
    known = set(dict(spec['vocab']['own']).get('controller.version', ())) if spec else set()
    out = {}
    for split, x in run.data().items():
        seen = {(p['controller.version'], r['family']) for own, r in zip(x.own, x.meta)
                for p in own if 'controller.version' in p}
        families = Counter(v for v, _ in seen)
        out[split] = {name: {v: families[v] for v in sorted(families) if (v in known) == want}
                      for name, want in (('known', True), ('unknown', False))}
    return out


def _gates(run, report):
    """Need and state of every open split, by the rule that fit, calibration and comparison use."""
    from .study import holds, unsupported
    out = {}
    for split in OPEN:
        c, support = report['coverage']['splits'][split], report['support'].get(split)
        reasons = holds(split, report['coverage'], run.plan)
        reasons += unsupported(split, support, run.plan) if support else [f'no-supported-prediction/{split}']
        out[split] = dict(
            need=run.plan['min_families'][split], families=c['families'], natural_families=c['natural_families'],
            supported_families=support['scorable']['supported_families'] if support else 0,
            share=support['share'] if support else 0., min_share=run.plan['min_support'],
            unresolved=c['unresolved'], max_unresolved=run.plan['max_unresolved'], outcomes=c['outcomes'],
            reasons=sorted(set(reasons)))
    return out


def reasons(run, report):
    """Everything that keeps the planned formal fit from starting. An empty list means go."""
    out = {*report['holds'], *(r for g in _gates(run, report).values() for r in g['reasons'])}
    if run.manifest.synthetic:
        out.add('synthetic-data')
    else:
        out |= {f'outdated-package/{k}' for k in run.outdated()}
    if run.collection is None:
        return sorted(out | {'no-collection-proof'})
    out |= {f'collection/{h}' for h in run.collection['holds']}
    if run.collection.get('purpose') == seats.PILOT:
        out.add('pilot-plan-never-fits')        # whatever its size, as for the other three heads
    plan = run.collection['sealed_schedule']
    if plan is None:
        out.add('no-frozen-sealed-schedule')
    elif len(plan['families']) < run.plan['min_families'][SEALED]:
        out.add(f'too-few-planned-openings/{SEALED}')
    return sorted(out)


def describe(run, report):
    """The report for people. `ready` is the only verdict and follows from `reasons`."""
    why, ledger = reasons(run, report), run.collection
    plan = ledger and ledger['sealed_schedule']
    return dict(
        ready=not why, reasons=why, versions=None if run.manifest.synthetic else _versions(run),
        gates=_gates(run, report), policies=_policies(run, run.training()[1]),
        history_openings=_windows(run),
        schedule=ledger and dict(study=ledger['study'], complete=not ledger['holds'], partitions=ledger['counts']),
        sealed=plan and {k: plan[k] for k in ('role', 'games', 'controllers', 'diagnostic')} | dict(
            families=len(plan['families']), need=run.plan['min_families'][SEALED]),
        # Judged by the policy/value/Q study's own limits. Neither side qualifies the other.
        other_heads=ledger and {k: v['holds'] for k, v in ledger['heads'].items()})
