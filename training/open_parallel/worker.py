"""One process, one job. Reads the study, writes only below its own attempt folder.

The coordinator starts it with a task file. It refuses to run for another parent process, for a job that
a living worker still holds, and for an attempt that already has a result. result.json is written last.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from . import branching, closure, guard, ledger, shard_branch, source

HELD = 75
SPACE_EXIT = {'low-disk': 76, 'low-inodes': 77, 'no-space': 78}
INSPECT, CLOSURE, SHARD_GAME, SHARD_VERIFY = 'inspect', 'closure', 'shard-game', 'shard-verify'


def fenced(archive, folder):
    """Refuse every archive write of this process outside its folder. The coordinator is the only publisher."""
    original = archive.write

    def write(path, value):
        target = Path(os.path.abspath(path))
        source.require(folder is not None and folder in target.parents and Path(path).resolve() == target,
                       f'a worker may not write {path}')
        return original(path, value)
    return write


def play(part, position, stage):
    """The producer's own recorder, on one job of its own schedule, in another folder."""
    archive, job = part.source.archive, part.jobs[position-1]
    root, study = stage/'reference'/job['split'], part.run.study
    try:
        archive.collect(root, study.pool(), study.reference_jobs(job['split']), workers=1,
                        select=[part.keys[position-1]], **part.options(job['split']))
    except Exception:
        # The recorder keeps a failed game as a record of its own. Anything else is a fault of this attempt.
        if part.state(position, stage) != 'failed':
            raise


def prove(part, position, role, stage):
    """The producer's own replay of one recorded game, compared with the only proof it can have."""
    job, s = part.jobs[position-1], part.summary(position)
    source.require(s is not None, 'no recorded game to prove')
    found = part.source.proof.prove(part.home/'reference'/job['split'], part.run.study.pool(), s,
                                    branches=role == source.FORKS, options=part.options(job['split']))
    assembled = branching.finalize_replay_proof(part, position, role, found)
    part.source.archive.write(stage/part.proof_path(position, role), assembled)


def _inspect_batch(folder, task):
    """Read-only batch verification of historical recorded games; reports only identity verdicts and file digests.

    Never returns derived Watch rows or proof trust claims; the coordinator always computes referee rows,
    trajectories and proof verdicts directly from the original study files.
    """
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, None)
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=True, read_only=bool(task.get('read_only', False)), **task['select'])
    source.require(part.binding() == task['binding'], 'task of another study')
    positions = task['positions']
    source.require(isinstance(positions, list) and positions and len(set(positions)) == len(positions),
                   'invalid inspection batch')
    results = []
    for position in positions:
        game_folder = part.home/part.folder(position)
        try:
            files_before = {n: ledger.describe(game_folder/n) for n in source.FILES}
            part.inspect(position, part.home)
            files_after = {n: ledger.describe(game_folder/n) for n in source.FILES}
            source.require(files_after == files_before, 'files changed during inspection')
            results.append(dict(
                position=position, ok=True, artifact=game_folder.name, files=files_before,
            ))
        except Exception as e:
            results.append(dict(position=position, ok=False, error=str(e)))
    return results


def _closure_batch(folder, task):
    """Verify recorded games and write staged dataset shards strictly below folder/shards."""
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    shard_root = folder/'shards'
    shard_root.mkdir(parents=True, exist_ok=True)
    producer.archive.write = fenced(producer.archive, shard_root)
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=True, **task['select'])
    part.claim()
    source.require(part.binding() == task['binding'], 'task of another study')
    split, tasks = task['split'], tuple(task['tasks'])
    part._check_schedule_file(part.home/'reference'/split, split)
    positions = task['positions']
    source.require(isinstance(positions, list) and positions and len(set(positions)) == len(positions),
                   'invalid closure batch')
    return [closure.build_game_shards(part, split, tasks, pos, shard_root) for pos in positions]


def _begin_activity(folder):
    """Start the measured interval after producer loading and identity checks, before actual work."""
    ledger.dump(folder/'activity.json', dict(pid=os.getpid(), begin_ns=time.monotonic_ns(),
                                              initial_cpu_ns=time.process_time_ns()))


def _shard_game(folder, task):
    """Play one isolated formal shard job strictly inside folder/study, plus fork replay when required."""
    stage = folder/'study'
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, folder)
    meta = Path(task['meta'])
    room = ledger.remote_room.get()
    if room is not None:
        from . import space
        producer.archive.write = space.remote_archive_write(producer.archive.write, room, meta.parent/'writing.lock')
    frozen = producer.archive.read(meta/'protocol.json.gz')
    order = producer.archive.read(meta/'pilot/order.json.gz')
    source.require(producer.digest(frozen) == task['binding']['study']
                   and order['code'] == task['binding']['code'], 'task of another study')
    producer.pilot.reference.use_engine(task['engine'])
    study = producer.pilot.reference.build(frozen['plan'], task['profile'])
    source.require(study.id == task['binding']['study']
                   and producer.digest(study.frozen) == producer.digest(frozen)
                   and producer.pool.build_id() == task['binding']['code'], 'study or code mismatch')
    jobs = producer.pilot._jobs(frozen)
    keys = [producer.digest(j) for j in jobs]
    position = task['position']
    source.require(order['jobs'] == keys and 1 <= position <= len(jobs) and keys[position-1] == task['job'],
                   'task of another study')
    job = jobs[position-1]
    split = job['split']
    source.require(split in source.SPLITS and split == task['split'], 'invalid shard split')
    _begin_activity(folder)
    if task['kind'] in branching.BRANCH_KINDS:
        part = shard_branch.RemotePart(producer, study, frozen, order, task['shard_stage'])
        source.require(part.binding() == task['binding'] and Path(task['shard_stage']) == folder.parent/'study',
                       'wrong remote shard stage')
        return _branch_step(part, position, folder, task)
    for name, value in zip(source.COPIES, (frozen, order)):
        producer.archive.write(stage/name, value)
    run = producer.tool.Experiment(study, folder/'unused-base')
    options = producer.proof.planned_options(run, split)
    root = stage/'reference'/split
    try:
        producer.archive.collect(root, study.pool(), study.reference_jobs(split), workers=1,
                                 select=[task['job']], **options)
    except Exception as e:
        if isinstance(e, guard.Paused) or guard.full(e):
            raise
        s, failed = producer.pilot._state(stage, frozen, job)
        if not (s is None and failed):
            raise
    s, _ = producer.pilot._state(stage, frozen, job)
    if s is not None and task.get('require_fork_replay'):
        from . import shard
        ev_doc = producer.archive.read(root/'games'/s['artifact']/'evidence.json.gz', s['evidence'])
        found = producer.proof.prove(root, study.pool(), s, branches=True, options=options)
        wanted = shard.expected_proof(producer, frozen, order, job, s, source.FORKS, ev_doc)
        other = sorted(k for k in found if k not in wanted or producer.digest(found[k]) != producer.digest(wanted[k]))
        source.require(set(found) == shard.BASE_PROOF_KEYS and not other,
                       f'the replay and the archive disagree: {", ".join(other)}')
        producer.archive.write(stage/'pilot'/source.FOLDERS[source.FORKS]/f'{task["job"]}.json.gz', wanted)
    names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
    return {name: ledger.describe(stage/name) for name in names if name not in source.COPIES}


def _shard_verify(folder, task):
    """Authoritatively verify staged remote recordings via Part.check_game + proof.prove (zero writes)."""
    from . import shard
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, None)
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=True, **task['select'])
    source.require(part.binding() == task['binding'], 'task of another study')
    if part.history is not None:
        print(json.dumps(dict(stage='history', **part.history.stats)), file=sys.stderr, flush=True)
    items = task['items']
    source.require(isinstance(items, list) and items, 'invalid shard-verify batch')
    _begin_activity(folder)
    results = []
    for item in items:
        pos = item['position']
        item_stage = Path(item['item_stage'])
        expected_files = item['game_files']
        remote_proof = Path(item['remote_proof_path']) if item.get('remote_proof_path') else None
        try:
            before = {rel: ledger.describe(item_stage/rel) for rel in sorted(expected_files)}
            source.require(before == expected_files, f'staged files changed before verify at pos {pos}')
            if 'piece' in task:
                source.require(part.keys[pos-1] == task['job'], 'wrong shard replay job')
                view = shard_branch.staged(part, item_stage)
                piece = task['piece']
                if piece['kind'] == branching.FORKS_PARENT:
                    found = shard.verify_staged_parent(view, pos, expected_files, piece)
                    report = dict(found=found)
                else:
                    source.require(piece['kind'] == branching.FORKS_BRANCH, 'unknown shard replay task')
                    doc = branching.replay_branch_document(view, pos, piece)
                    report = dict(row_digest=doc['row_digest'])
                after = {rel: ledger.describe(item_stage/rel) for rel in sorted(expected_files)}
                source.require(after == expected_files, f'staged files changed during verify at pos {pos}')
                results.append(dict(position=pos, ok=True, job=task['job'], piece=piece, **report))
                continue
            checked = shard.verify_staged_game(
                part, pos, item_stage, expected_files,
                require_fork_replay=bool(item['require_fork_replay']),
                remote_proof_path=remote_proof,
            )
            after = {rel: ledger.describe(item_stage/rel) for rel in sorted(expected_files)}
            source.require(after == expected_files, f'staged files changed during verify at pos {pos}')
            results.append(dict(
                position=pos,
                ok=True,
                state=checked['state'],
                replay_branches=checked['replay_branches'],
                proof_role=checked['proof_role'],
                proof_digest=checked['proof_digest'],
                files=after,
            ))
        except (MemoryError, OSError):
            raise                   # this machine failed, which says nothing about the recording
        except Exception as e:
            results.append(dict(position=pos, ok=False, error=str(e)))
    return results


def _branch_work(folder, task):
    """Execute one isolated parent-pass or single-branch worker strictly inside `folder`."""
    position = task['position']
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, folder)
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=True, **task['select'])
    part.claim()
    source.require(part.binding() == task['binding'] and part.keys[position-1] == task['job'], 'task of another study')
    return _branch_step(part, position, folder, task)


def _branch_step(part, position, folder, task):
    kind = task['kind']
    if kind == branching.GAME_PARENT:
        return branching.run_collect_parent(part, position, folder)
    if kind == branching.GAME_BRANCH:
        return branching.run_collect_branch(part, position, folder, task)
    if kind == branching.FORKS_PARENT:
        return branching.run_replay_parent(part, position, folder, task)
    if kind == branching.FORKS_BRANCH:
        return branching.run_replay_branch(part, position, folder, task)
    raise ValueError(f'unknown branch worker kind: {kind}')


def work(folder, task):
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)
    kind = task['kind']
    if kind == INSPECT:
        return _inspect_batch(folder, task)
    if kind == CLOSURE:
        return _closure_batch(folder, task)
    if kind == SHARD_GAME or (kind in branching.BRANCH_KINDS and 'shard_stage' in task):
        return _shard_game(folder, task)
    if kind == SHARD_VERIFY:
        return _shard_verify(folder, task)
    if kind in branching.BRANCH_KINDS:
        return _branch_work(folder, task)
    source.require(kind in source.KINDS, 'unknown kind of job')
    stage, position = folder/'study', task['position']
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, folder)
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=True, **task['select'])
    part.claim()
    source.require(part.binding() == task['binding'] and part.keys[position-1] == task['job'], 'task of another study')
    part.prepare_stage(stage)
    if kind == source.GAME:
        play(part, position, stage)
    else:
        prove(part, position, kind, stage)
    names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
    return {name: ledger.describe(stage/name) for name in names if name not in source.COPIES}


def main(path):
    folder = Path(path).resolve().parent
    task = ledger.load(path)
    guard.die_with(task['parent'])
    kind = task['kind']
    token = held = None
    try:
        if kind == SHARD_GAME or 'shard_stage' in task:
            from . import space
            room = space.RemoteSpace(folder, int(os.environ['AOE_SHARD_DISK_FLOOR']))
            room.bill['scratch'] = room.costs.replay()
            token = ledger.remote_room.set(room)
            room.check()
        if 'claim' in task:
            held = guard.lock(task['claim'])
            if held is None:
                print('this job is held by another living worker', file=sys.stderr)
                return HELD
        # A delayed child must still have its original parent after obtaining its claim.
        guard.die_with(task['parent'])
        return _finish(folder, task, kind)
    except (guard.Paused, OSError) as e:
        if token is None or not (isinstance(e, guard.Paused) or guard.full(e)):
            raise
        return SPACE_EXIT[getattr(e, 'why', 'no-space')]
    finally:
        if held is not None:
            held.close()
        if token is not None:
            ledger.remote_room.reset(token)


def _finish(folder, task, kind):
    source.require(not (folder/'result.json').exists(), 'this attempt is already finished')
    begun = time.monotonic()
    try:
        output = work(folder, task)
        if kind in (SHARD_GAME, SHARD_VERIFY) or 'shard_stage' in task:
            path = folder/'activity.json'
            span = ledger.load(path)
            span.update(end_ns=time.monotonic_ns(), cpu_ns=time.process_time_ns()-span.pop('initial_cpu_ns'))
            ledger.dump(path, span)
    except guard.Paused:
        raise
    except Exception as e:
        ledger.dump(folder/'error.json', dict(error=type(e).__name__, reason=str(e)[:512]))
        raise
    elapsed = round(time.monotonic()-begun, 3)
    if kind in (INSPECT, CLOSURE, SHARD_VERIFY):
        ledger.dump(folder/'result.json', dict(kind=kind, items=output, seconds=elapsed))
    elif kind in (branching.GAME_PARENT, branching.FORKS_PARENT):
        ledger.dump(folder/'result.json', dict(job=task['job'], kind=kind, parent=output, seconds=elapsed))
    elif kind in (branching.GAME_BRANCH, branching.FORKS_BRANCH):
        ledger.dump(folder/'result.json', dict(job=task['job'], kind=kind, branch=output, seconds=elapsed))
    else:
        ledger.dump(folder/'result.json', dict(job=task['job'], kind=kind, files=output, seconds=elapsed))
    return 0
