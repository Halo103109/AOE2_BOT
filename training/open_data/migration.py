"""An independent successor to open-study-v1. No rewriting or importing old evidence."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import subprocess

from training import loop
from training.loop import archive, pool, study
from training.loop.protocol import digest, require
from training.referee_data import schema

from . import sheet as sheets

TARGET = sheets.FOLDER/'open-study-v2.json'
SOURCE_ID = 'ad9d749a14b9f4b471b536328df9f04193cbc347e6a23e721aca813f26eb6982'
TARGET_ID = 'e81233f14b6292d1887998aa681860e36ff672c3a96e702b760610649afc5302'
LEGACY = '52e5426e4158b34be2e2a225127cae9f64ab4703'
COORDINATOR = 'f51992775d0042ebd5c5d0f71275d8ca5f641bc3'
MARKER = 'open-migration.json.gz'
REGISTRATION = 'registration.json.gz'
# digest of the published preflight with status=registered. Workers check it
# without enumerating both complete reference schedules on every process start.
CONTRACT = 'e5a7851ee3e8c997a13cb10d48dd242596761f90e05b71dbbfb35ac7cf187c25'


def plans(sheet):
    """The formal variants share their allocation. Count it once."""
    cells = sheet['matrix']['cells']
    return [*(sheets.cell(sheet, c['name']) for c in cells), sheets.formal(sheet, cells[0]['name'], sheets.FULL)]


def candidates(sheet):
    return [*plans(sheet)[:-1], *(p for _, _, p in sheets.variants(sheet))]


def allocation(sheet):
    groups = {p['name']: study.assignments(p) for p in plans(sheet)}
    # collection.plan_sealed starts above every reservation in this dedicated root.
    groups[sheet['formal']['name']]['referee'] = sheets.referee_seeds(sheet, seeds(groups))
    return groups


def seeds(groups):
    numbers = [n for parts in groups.values() for group in parts.values() for n in group]
    require(len(numbers) == len(set(numbers)), 'repeated opening across partitions')
    return set(numbers)


def separate(old, new):
    parts = plans(old)+plans(new)
    require(all(len({p[k] for p in parts}) == len(parts) for k in ('name', 'salt')), 'shared name or salt')
    require(seeds(allocation(old)).isdisjoint(seeds(allocation(new))), 'opening shared with the earlier study')
    jobs = [digest(j) for p in parts for j in sheets.jobs(p)]
    require(len(jobs) == len(set(jobs)), 'duplicate job')


def preflight():
    """Committed inputs only. No checkout, study folder or training eligibility is inferred."""
    old, new = sheets.load(), sheets.load(TARGET)
    require(digest(old) == SOURCE_ID and digest(new) == TARGET_ID, 'changed migration sheet')
    require(old['common']['engine'] == schema.PIN_V2 and new['common']['engine'] == schema.PIN_V4
            and new['common'] == dict(old['common'], engine=schema.PIN_V4), 'changed engine or workload')
    separate(old, new)

    def describe(sheet, sources):
        groups = allocation(sheet)
        return dict(name=sheet['name'], sheet=digest(sheet), engine=sheet['common']['engine'],
                    profile=sheet['common']['profile'], code=sources, build=digest(sources),
                    openings=len(seeds(groups)), allocation=digest(groups),
                    parts=[dict(name=p['name'], groups={k: len(v) for k, v in groups[p['name']].items()},
                                tasks=len(sheets.jobs(p)), order=digest([digest(j) for j in sheets.jobs(p)]))
                           for p in plans(sheet)])

    return dict(schema='ab.loop.open-migration.v1', status='plans-only', training_eligible=False,
                relation='independent-recalibration', coordinator_base=COORDINATOR,
                source=dict(describe(old, schema.V2.sources), producer=LEGACY),
                target=dict(describe(new, schema.V4.sources), referee=schema.V4.package))


@lru_cache(maxsize=1)
def producer_sources():
    """Same source set as loop_open_transfer. Resolve from this producer, even in a worker."""
    root = Path(__file__).resolve().parents[2]
    return {k: pool._tree(root/k) for k in ('training', 'tools', 'experiments/learning')}


def check_record(record, plan, study_id, engine):
    fixed = {k: v for k, v in record.items() if k not in ('producer', 'previous', 'studies')}
    revision = record['producer']['revision']
    require(digest(fixed) == CONTRACT and engine == schema.V4.build
            and record['studies'].get(digest(plan)) == study_id and record['previous']['studies']
            and len(revision) == 40 and set(revision) <= set('0123456789abcdef')
            and record['producer']['sources'] == producer_sources(),
            'other migration, producer or study')


@lru_cache(maxsize=1)
def producer_revision():
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True,
                                   env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')}).strip()


def pin(base):
    """Bind serial preparation to the same descriptor-checked inputs used by Part."""
    from training.open_parallel.initialization import Inputs
    inputs = Inputs(loop)
    try:
        inputs.pin(Path(base)/MARKER, single=True)
    except FileNotFoundError as exc:
        raise ValueError('register a new data root with tools.loop_open_migrate') from exc
    return inputs


def recheck(run):
    """Only the two migration controls are immutable across all writes of this run."""
    inputs = getattr(run, '_migration_inputs', None)
    if inputs is not None:
        inputs.pin(run.base/MARKER, single=True)
        registration = run.home/'open'/REGISTRATION
        if registration.absolute() in inputs.stamps:
            inputs.pin(registration, single=True)


@contextmanager
def writes(run):
    """Fence the pinned producer's two write bindings during a serial v2 command.

    A game can take hours between permission and publication. Experiment imports
    write by value, whereas collection and dataset assembly use archive.write.
    """
    from training.loop import experiment
    from training.open_parallel import initialization

    def checked(write):
        def publish(path, value):
            if Path(path).is_relative_to(run.base):
                recheck(run)
            return write(path, value)
        return publish

    with initialization._LOCK:
        recheck(run)
        previous = archive.write, experiment.write
        try:
            archive.write, experiment.write = map(checked, previous)
            yield
            recheck(run)
        finally:
            archive.write, experiment.write = previous


def guard(run, *, freeze=True, handoff=None):
    """Authority is the default, including play and re-freeze. Handoffs bind a checked registration digest."""
    path = Path(run.base)/MARKER
    plan = run.study.config
    if plan.get('engine') != schema.PIN_V4 and (not freeze or not path.exists()):
        return
    sheet = sheets.load(TARGET)
    require(digest(sheet) == TARGET_ID, 'changed migration sheet')
    key = digest(plan)
    member = any(digest(p) == key for p in candidates(sheet))
    if not member:
        require(not path.exists(), 'dedicated open-study-v2 root')
        return
    formal = plan['name'] == sheet['formal']['name']
    registration = run.home/'open'/REGISTRATION
    if handoff is not None:
        require(formal and not os.path.lexists(path), 'expected a transferred formal study')
        record = archive.read(registration, handoff)['migration']
    else:
        inputs = getattr(run, '_migration_inputs', None)
        if inputs is None:
            run._migration_inputs = inputs = pin(run.base)
        marker = inputs.pin(path, single=True)
        # The first freeze creates the registration. Once present, its provenance
        # must match the root even if the selection or admission is cached.
        registered = formal and (os.path.lexists(registration) or registration.absolute() in inputs.stamps)
        if registered:
            inputs.pin(registration, single=True)
        record = inputs.archive(marker)
        require(record['producer']['revision'] == producer_revision(), 'other migration producer revision')
        if registered:
            require(digest(inputs.archive(registration)['migration']) == digest(record),
                    'migration marker differs from registration')
    check_record(record, plan, run.study.id, run.study.engine)
    if not freeze:
        recheck(run)
        return record
    # A foreign reservation must not displace the referee schedule, even with an equal split.
    groups = allocation(sheet)
    del groups[sheet['formal']['name']]['referee']
    allowed = seeds(groups)
    require(all(int(p.name.split('.')[0]) in allowed for p in (run.base/'openings').glob('*.json.gz')),
            'foreign reservation in migrated root')
    recheck(run)
    return record
