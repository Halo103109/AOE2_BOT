"""Single-process native probe. Reserve before doing work, never retry an uncertain spend."""
from __future__ import annotations

import json
import os
from pathlib import Path
import resource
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


def _history(store, plan):
    """Every slot has its own immutable reservation and receipt in a contiguous chain."""
    files = {n for n in safeio.children(store.root) if not n.startswith('.pending-')}
    files.remove('store.gz')
    pairs, head = [], 'new'
    for choice in plan['allocation']['selected']:
        name = str(choice['rank'])
        mark, receipt = 'reserve-'+name+'.gz', 'pair-'+name+'.gz'
        reservation = dict(schema='ab.qpriority.reserve.v1', plan=digest(plan), previous=head,
                           choice=choice, native_branches=2, cpu_seconds=plan['allocation']['cpu_seconds_per_pair'])
        if mark not in files:
            require(not files, 'foreign files or missing reservations')
            return pairs, head, reservation, receipt
        key = digest(reservation)
        store.load(store.root/mark, key)
        require(receipt in files, 'interrupted reservation, spent slot cannot be retried')
        pair = store.load(store.root/receipt)
        require(set(pair) == {'reservation', 'rows'} and pair['reservation'] == key, 'other reservation')
        pairs.append(pair['rows'])
        head = digest(pair)
        files.difference_update((mark, receipt))
    require(not files, 'foreign files or over budget')
    return pairs, head, None, None


def process(train, plan, root, checkpoint, *, authorize=None):
    """Read-only unless the exact rebuilt plan is explicitly authorized for one next slot."""
    execute = authorize is not None
    require(digest(train.proposal(plan['budget'])) == digest(plan), 'plan drift')
    require(not execute or (authorize == digest(plan) and plan['status'] == 'PLAN_ONLY'), 'authorization mismatch')
    root = Path(root).absolute()
    require(not root.is_relative_to(train.home.parent) and not train.home.parent.is_relative_to(root),
            'overlapping source and output')
    fresh = checkpoint == 'new'
    inspect = not execute and checkpoint is None
    require(inspect or (execute and fresh) or fingerprint(checkpoint), 'retained checkpoint required')
    if execute:
        _check_limits(plan['budget'])
    if fresh:
        require(not safeio.children(root), 'new batch needs an empty private directory')
    if execute:
        engines.admit(train.frozen.plan['engine'])
        require(pool.build_id() == train.binding['code'], 'native code drift')
    with Store(root).open(source=train.home if fresh else None) as store:
        pairs, head, reservation, receipt = _history(store, plan)
        require(inspect or checkpoint == head, 'checkpoint rollback or drift')
        result = report.analyze(train, plan, pairs)
        if inspect:
            return dict(status='BLOCKED', schema='ab.qpriority.inspect.v1', plan=digest(plan),
                        observed_checkpoint=head, completed=len(pairs), reason='independent checkpoint required',
                        **selection.FLAGS)
        added = 0
        if execute and reservation:
            choice = reservation['choice']
            point = next(p for p in train.points if p['start'] == choice['start'])
            store.room(start=True)
            train.inputs.check()
            require(time.process_time() < reservation['cpu_seconds'], 'cpu budget exhausted')
            store.save(root/('reserve-'+str(choice['rank'])+'.gz'), reservation)
            rows = native(train, point, choice['challenge'])
            pairs.append(rows)
            result = report.analyze(train, plan, pairs)
            pair = dict(reservation=digest(reservation), rows=rows)
            head = digest(pair)
            store.save(root/receipt, pair)
            store.load(root/receipt, head)
            added = 2
        return dict(result, checkpoint=head, new_native_branches=added, native_branches=2*len(pairs),
                    cpu_seconds_reserved=len(pairs)*plan['allocation']['cpu_seconds_per_pair'])
