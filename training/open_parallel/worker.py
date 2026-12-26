"""One process, one job. Reads the study, writes only below its own attempt folder.

The coordinator starts it with a task file. It refuses to run for another parent process, for a job that
a living worker still holds, and for an attempt that already has a result. result.json is written last.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from . import closure, guard, ledger, source

HELD = 75
INSPECT, CLOSURE, SHARD_GAME, SHARD_VERIFY = 'inspect', 'closure', 'shard-game', 'shard-verify'


def fenced(archive, folder):
    """Refuse every archive write of this process outside its folder. The coordinator is the only publisher."""
    original = archive.write

    def write(path, value):
        source.require(folder is not None and folder in Path(os.path.abspath(path)).parents,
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
    job, s, digest = part.jobs[position-1], part.summary(position), part.source.digest
    source.require(s is not None, 'no recorded game to prove')
    found = part.source.proof.prove(part.home/'reference'/job['split'], part.run.study.pool(), s,
                                    branches=role == source.FORKS, options=part.options(job['split']))
    wanted = part.proof(position, role)
    other = sorted(k for k in found if k not in wanted or digest(found[k]) != digest(wanted[k]))
    source.require(not other, f'the replay and the archive disagree: {", ".join(other)}')
    part.source.archive.write(stage/part.proof_path(position, role), wanted)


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


def _shard_game(folder, task):
    """Play one isolated formal shard job strictly inside folder/study, plus fork replay when required."""
    stage = folder/'study'
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, folder)
    meta = Path(task['meta'])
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
    for name, value in zip(source.COPIES, (frozen, order)):
        producer.archive.write(stage/name, value)
    run = producer.tool.Experiment(study, folder/'unused-base')
    options = producer.proof.planned_options(run, split)
    root = stage/'reference'/split
    try:
        producer.archive.collect(root, study.pool(), study.reference_jobs(split), workers=1,
                                 select=[task['job']], **options)
    except Exception:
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
    items = task['items']
    source.require(isinstance(items, list) and items, 'invalid shard-verify batch')
    results = []
    for item in items:
        pos = item['position']
        item_stage = Path(item['item_stage'])
        expected_files = item['game_files']
        remote_proof = Path(item['remote_proof_path']) if item.get('remote_proof_path') else None
        try:
            before = {rel: ledger.describe(item_stage/rel) for rel in sorted(expected_files)}
            source.require(before == expected_files, f'staged files changed before verify at pos {pos}')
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
        except Exception as e:
            results.append(dict(position=pos, ok=False, error=str(e)))
    return results


def work(folder, task):
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)
    kind = task['kind']
    if kind == INSPECT:
        return _inspect_batch(folder, task)
    if kind == CLOSURE:
        return _closure_batch(folder, task)
    if kind == SHARD_GAME:
        return _shard_game(folder, task)
    if kind == SHARD_VERIFY:
        return _shard_verify(folder, task)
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
    held = None
    if 'claim' in task:
        held = guard.lock(task['claim'])
        if held is None:
            print('this job is held by another living worker', file=sys.stderr)
            return HELD
    source.require(not (folder/'result.json').exists(), 'this attempt is already finished')
    begun = time.monotonic()
    try:
        output = work(folder, task)
    except Exception as e:
        ledger.dump(folder/'error.json', dict(error=type(e).__name__, reason=str(e)[:512]))
        raise
    finally:
        if held is not None:
            held.close()
    if kind in (INSPECT, CLOSURE, SHARD_VERIFY):
        ledger.dump(folder/'result.json', dict(kind=kind, items=output, seconds=round(time.monotonic()-begun, 3)))
    else:
        ledger.dump(folder/'result.json', dict(job=task['job'], kind=kind, files=output,
                                               seconds=round(time.monotonic()-begun, 3)))
    return 0
