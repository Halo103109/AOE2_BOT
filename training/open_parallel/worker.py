"""One process, one job. Reads the study, writes only below its own attempt folder.

The coordinator starts it with a task file. It refuses to run for another parent process, for a job that
a living worker still holds, and for an attempt that already has a result. result.json is written last.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

from . import cache, closure, guard, ledger, source

HELD = 75
INSPECT, CLOSURE = 'inspect', 'closure'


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
    """Read-only batch verification of historical recorded games; reports per-position verdicts."""
    producer = source.Source(task['producer'])
    source.require(producer.describe() == task['source'], 'the producer checkout changed since this task was given')
    producer.archive.write = fenced(producer.archive, None)
    want_row = bool(task.get('want_row', False))
    check_trusted = bool(task.get('check_trusted', False))
    part = source.Part(producer, task['base'], engine=task['engine'], profile=task['profile'],
                       for_worker=not want_row, **task['select'])
    source.require(part.binding() == task['binding'], 'task of another study')
    study_files = (ledger.describe(part.home/'protocol.json.gz'),
                   ledger.describe(part.home/'pilot/order.json.gz'))
    results = []
    for position in task['positions']:
        job = part.jobs[position-1]
        game_folder = part.home/part.folder(position)
        try:
            if not all((game_folder/n).is_file() for n in source.FILES):
                part.inspect(position, part.home)
            inputs_before = cache.game_inputs(
                part.home, job['split'], part.keys[position-1], game_folder, study_files=study_files)
            row, forks_trusted = part.inspect_and_row(
                position, part.home, check_trusted=check_trusted, want_row=want_row)
            inputs_after = cache.game_inputs(
                part.home, job['split'], part.keys[position-1], game_folder, study_files=study_files)
            source.require(inputs_after == inputs_before, 'files changed during inspection')
            files = {
                'evidence.json.gz': inputs_before['evidence'],
                'recording.json.gz': inputs_before['recording'],
                'summary.json.gz': inputs_before['summary'],
            }
            results.append(dict(
                position=position, ok=True, artifact=game_folder.name, files=files,
                inputs=inputs_before, row=row, has_trajectory=want_row and row is not None,
                forks_proof_trusted=forks_trusted,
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
    return [closure.build_game_shards(part, split, tasks, pos, shard_root) for pos in task['positions']]


def work(folder, task):
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)
    kind = task['kind']
    if kind == INSPECT:
        return _inspect_batch(folder, task)
    if kind == CLOSURE:
        return _closure_batch(folder, task)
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
    if kind in (INSPECT, CLOSURE):
        ledger.dump(folder/'result.json', dict(kind=kind, items=output, seconds=round(time.monotonic()-begun, 3)))
    else:
        ledger.dump(folder/'result.json', dict(job=task['job'], kind=kind, files=output,
                                               seconds=round(time.monotonic()-begun, 3)))
    return 0
