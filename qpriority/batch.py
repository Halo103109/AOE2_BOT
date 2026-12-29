"""Single-process native probe. Reserve before doing work, never retry an uncertain spend."""
from __future__ import annotations

from itertools import combinations
import json
import os
from pathlib import Path
import resource
import secrets
import time

from rolling.store import Store
from training.loop import branches, engines, pool
from training.loop.protocol import digest, fingerprint, require, unseal
from training.loop.runner import Runner
from training.open_parallel import guard, safeio

from . import report, selection


def constrain(limits):
    """For a fresh CLI process only. Each invocation can spend at most one slot."""
    selection.budget(**limits)
    memory = limits['memory_mib'] << 20
    if guard.cpu_slots() < 1 or guard.memory() < memory:
        raise guard.Paused('insufficient resources')
    os.environ.update(dict.fromkeys(guard.THREADS, '1'))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    seconds = limits['cpu_seconds']//limits['parents']
    for name, value in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_CPU, seconds)):
        soft, hard = resource.getrlimit(name)
        cap = min(n for n in (soft, hard, value) if n != resource.RLIM_INFINITY)
        resource.setrlimit(name, (cap, cap))


def _check_limits(limits):
    seconds = limits['cpu_seconds']//limits['parents']
    memory = limits['memory_mib'] << 20
    require(len(os.sched_getaffinity(0)) == 1 and 0 < resource.getrlimit(resource.RLIMIT_CPU)[1] <= seconds
            and 0 < resource.getrlimit(resource.RLIMIT_AS)[1] <= memory, 'unbounded execution process')


def native(train, point, challenge):
    """Reconstruct just the recorded prefix. Never sample a new opening or finish the parent."""
    body = unseal(train.document(point)['snapshot'])
    run = Runner(players={int(k): v for k, v in body['players'].items()},
                 **json.loads(body['specification']), family=body['family'], period=body['period'],
                 salt=body['salt'], engine=body['engine'], source=body['source'])
    require(run.match == point['parent'] and run.partition == 'train', 'different parent or partition')
    for frame in body['tape'][:point['frames']]:
        require(not frame['forced'], 'intervened parent')
        run.step(ticks=frame['ticks'])
        require(digest(run.tape[-1]) == digest(frame), 'divergent parent replay')
    preview = run.preview(point['seat'])
    require(run.snapshot()['sha256'] == point['start'] and digest(selection.visible(preview)) == point['visible'],
            'different start or legal menu')
    rows = branches.intervene(run, point['seat'], [point['fixed'][0], challenge])
    for row in rows:
        require(row['execution']['turns'][0][1] == digest(preview['orders'][row['action']]),
                'first issued orders differ from the legal menu')
    return rows


def _directory(path):
    path = Path(path).absolute()
    require(path.anchor == '/' and '..' not in path.parts, 'unsafe batch path')
    # Walk all components with O_NOFOLLOW. resolve() alone would accept aliases.
    with safeio.directory(path) as fd:
        st = os.fstat(fd)
    return dict(path=str(path), device=st.st_dev, inode=st.st_ino)


def _identity(train, root, registry, batch_id):
    require(fingerprint(batch_id), 'independent batch id required')
    output, external = _directory(root), _directory(registry)
    paths = (Path(output['path']), Path(external['path']), train.home.parent)
    require((output['device'], output['inode']) != (external['device'], external['inode'])
            and not any(p.is_relative_to(q) or q.is_relative_to(p) for p, q in combinations(paths, 2)),
            'overlapping source, output or batch record')
    return dict(id=batch_id, store=output, registry=external)


def bound_plan(train, limits, root, registry, batch_id):
    return train.proposal(limits, batch=_identity(train, root, registry, batch_id))


def _permit(plan):
    return dict(schema='ab.qpriority.permit.v1', plan=digest(plan), batch=plan['batch'],
                budget=plan['budget'], native_branches=plan['allocation']['native_branches'])


def _append(store, name, body):
    """Never treat Store.save's idempotent return as permission to spend again."""
    path = store.root/name
    require(store.stamp(path) is None, 'batch entry already exists')
    store.save(path, body)
    store.load(path, digest(body))


def bind(train, limits, root, registry):
    """Register one new random identity. No caller-supplied IDs, execution or automatic rebinding."""
    plan = bound_plan(train, limits, root, registry, secrets.token_hex(32))
    require(plan['status'] == 'PLAN_ONLY', 'no selected starts')
    require(not safeio.children(root) and not safeio.children(registry), 'binding requires two empty directories')
    with Store(registry).open(source=train.home) as external, Store(root).open(source=train.home) as store:
        require(_identity(train, root, registry, plan['batch']['id']) == plan['batch'], 'batch directory changed')
        require(all(safeio.children(s.root) == ['store.gz'] for s in (external, store)), 'batch already bound')
        train.inputs.check()
        for destination in (external, store):
            _append(destination, 'permit.gz', _permit(plan))
    return plan


def _files(store, plan):
    store.load(store.root/'permit.gz', digest(_permit(plan)))
    return {n for n in safeio.children(store.root) if not n.startswith('.pending-')} - {'store.gz', 'permit.gz'}


def _history(store, external, plan):
    """Match every local reservation and receipt against the independent append-only record."""
    files, records = _files(store, plan), _files(external, plan)
    pairs, head = [], 'new'
    for choice in plan['allocation']['selected']:
        name = str(choice['rank'])
        mark, receipt, commit = 'reserve-'+name+'.gz', 'pair-'+name+'.gz', 'checkpoint-'+name+'.gz'
        reservation = dict(schema='ab.qpriority.reserve.v2', plan=digest(plan), previous=head,
                           choice=choice, native_branches=2, cpu_seconds=plan['allocation']['cpu_seconds_per_pair'])
        if mark not in records:
            require(not files and not records, 'foreign files or missing batch reservations')
            return pairs, head, reservation, receipt, commit
        key = digest(reservation)
        external.load(external.root/mark, key)
        require(mark in files and receipt in files and commit in records,
                'interrupted reservation or rollback, spent slot cannot be retried')
        store.load(store.root/mark, key)
        pair = store.load(store.root/receipt)
        require(set(pair) == {'reservation', 'rows'} and pair['reservation'] == key, 'other reservation')
        pairs.append(pair['rows'])
        head = digest(pair)
        external.load(external.root/commit, digest(dict(reservation=key, checkpoint=head)))
        files.difference_update((mark, receipt))
        records.difference_update((mark, commit))
    require(not files and not records, 'foreign files or over budget')
    return pairs, head, None, None, None


def process(train, plan, root, checkpoint, *, authorize=None):
    """Neither run nor replay can initialize, replace or repair a batch."""
    execute = authorize is not None
    batch = plan.get('batch')
    require(batch is not None, 'bound batch required')
    registry = Path(batch['registry']['path'])
    require(digest(bound_plan(train, plan['budget'], root, registry, batch['id'])) == digest(plan), 'plan drift')
    require(not execute or (authorize == digest(plan) and plan['status'] == 'PLAN_ONLY'), 'authorization mismatch')
    inspect = not execute and checkpoint is None
    require(inspect or (execute and checkpoint == 'new') or fingerprint(checkpoint), 'retained checkpoint required')
    if execute:
        _check_limits(plan['budget'])
    with Store(registry).open() as external, Store(root).open() as store:
        require(_identity(train, root, registry, batch['id']) == batch, 'batch directory changed')
        pairs, head, reservation, receipt, commit = _history(store, external, plan)
        require(inspect or checkpoint == head, 'checkpoint rollback or drift')
        result = report.analyze(train, plan, pairs)
        if inspect:
            return dict(status='BLOCKED', schema='ab.qpriority.inspect.v1', plan=digest(plan),
                        observed_checkpoint=head, completed=len(pairs), reason='independent checkpoint required',
                        **selection.FLAGS)
        added = 0
        if execute and reservation:
            engines.admit(train.frozen.plan['engine'])
            require(pool.build_id() == train.binding['code'], 'native code drift')
            choice = reservation['choice']
            point = next(p for p in train.points if p['start'] == choice['start'])
            external.room(start=True)
            store.room(start=True)
            train.inputs.check()
            require(time.process_time() < reservation['cpu_seconds'], 'cpu budget exhausted')
            mark = 'reserve-'+str(choice['rank'])+'.gz'
            _append(external, mark, reservation)
            _append(store, mark, reservation)
            rows = native(train, point, choice['challenge'])
            pairs.append(rows)
            result = report.analyze(train, plan, pairs)
            pair = dict(reservation=digest(reservation), rows=rows)
            head = digest(pair)
            _append(store, receipt, pair)
            _append(external, commit, dict(reservation=digest(reservation), checkpoint=head))
            added = 2
        return dict(result, checkpoint=head, new_native_branches=added, native_branches=2*len(pairs),
                    cpu_seconds_reserved=len(pairs)*plan['allocation']['cpu_seconds_per_pair'])
