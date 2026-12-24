"""May the formal, planned fit begin? Counts and coverage only, no score, win rate or model output.

`holds` of a study says whether a fit could run at all. This adds what a planned study needs before
its first update: the complete frozen schedule, enough answered openings in every open split, and
sealed openings chosen in advance. It changes no threshold, weight or selection.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from training.loop import archive, study as seats
from training.loop.protocol import digest, require
from training.referee_data import collection, tasks

from .contract import HORIZONS, OPEN, SEALED, window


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
        ready=not why, reasons=why, gates=_gates(run, report), policies=_policies(run, run.training()[1]),
        history_openings=_windows(run),
        schedule=ledger and dict(study=ledger['study'], complete=not ledger['holds'], partitions=ledger['counts']),
        sealed=plan and {k: plan[k] for k in ('role', 'games', 'controllers', 'diagnostic')} | dict(
            families=len(plan['families']), need=run.plan['min_families'][SEALED]),
        # Judged by the policy/value/Q study's own limits. Neither side qualifies the other.
        other_heads=ledger and {k: v['holds'] for k, v in ledger['heads'].items()})
