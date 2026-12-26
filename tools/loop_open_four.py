"""Linux acceptance of the first four public short pilot games, without a test host.

python -B -E -m tools.loop_open_four run --engine CLEAN_SIM --output NEW_DIRECTORY
python -B -E -m tools.loop_open_four verify --engine CLEAN_SIM --output SAME_DIRECTORY

Only run starts the ordinary bench CLI. Verify reads its original files in place.
Keep the directory private. Only the JSON verdict on stdout is intended for sharing.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from training.loop import engines
from training.loop.protocol import digest, require
from training.open_parallel import branching, coordinator, guard, ledger, report, source

ROOT = source.OWN
PLANS = ROOT/'experiments/learning'
POSITIONS = (1, 2, 3, 4)


def short_plan():
    plan = ledger.load(PLANS/'reference-pilot-v2.json')
    plan['cases'][0]['game']['limit_s'] = 120
    plan['settings'].update(probes=[30, 60, 180], alternatives=3, economy_s=60)
    return plan


def preflight(folder):
    defaults = coordinator.Limits(1)
    cpus, memory, disk = guard.cpus(), guard.memory(), shutil.disk_usage(folder).free
    load = os.getloadavg()
    need = defaults.reserve + 4*defaults.worker
    blockers = []
    try:
        coordinator.Limits(4)
    except ValueError as e:
        blockers.append(str(e))
    if memory < need:
        blockers.append('memory')
    if disk < defaults.disk:
        blockers.append('disk')
    if cpus >= 4 and load[0] > cpus-4:
        blockers.append('load')
    return dict(cpus=cpus, load=load, available_bytes=memory, needed_bytes=need,
                disk_bytes=disk, needed_disk_bytes=defaults.disk, blockers=blockers)


def _stat(pid):
    # Linux /proc/PID/stat fields 3, 4, 5, 14, 15 and 22, after the parenthesized comm.
    fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=pid, state=fields[0], parent=int(fields[1]), group=int(fields[2]),
                cpu=int(fields[11])+int(fields[12]), born=int(fields[19]))


def observe(bench, desk):
    """Sample only the four collection children. Never signal or gate a worker."""
    samples = []
    while bench.poll() is None:
        time.sleep(.05)
        rows, _ = ledger.events(desk)
        if any(r['event'] in ('parent_staged', 'parent_lost', 'end') for r in rows):
            break
        parents = sorted((r for r in rows if r['event'] == 'parent_started'), key=lambda r: r['position'])
        ready = {r['position'] for r in rows if r['event'] == 'probe_ready' and r['probe_idx'] == 0}
        if len(parents) != 4 or ready != set(POSITIONS):
            continue
        try:
            start = time.time_ns()
            workers = [_stat(r['pid']) for r in parents]
            coordinator_pid = workers[0]['parent']
            if _stat(coordinator_pid)['parent'] != bench.pid:
                break
            sample = dict(start=start, end=time.time_ns(), workers=workers)
        except (ProcessLookupError, FileNotFoundError):
            break
        if not samples:
            samples.append(sample)
        elif all(b['cpu'] > a['cpu'] for a, b in zip(samples[0]['workers'], workers)):
            samples.append(sample)
            break
    return samples


def run(root, engine):
    resources = preflight(root.parent)
    if resources['blockers']:
        return dict(status='BLOCKED', resources=resources)
    root.mkdir(mode=0o700)
    env = dict(os.environ, TMPDIR=str(root), PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    plan = short_plan()
    # Preserve the source JSON key order of the public game.
    (root/'plan.json').write_text(json.dumps(plan), encoding='utf8')
    subprocess.run([sys.executable, '-B', '-m', 'tools.loop_siege_course', 'profile',
                    '--course', PLANS/'siege-course-v4.json', '--engine', engine, '--out', root/'profile'],
                   cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    command = [sys.executable, '-B', 'tools/loop_open_parallel.py', 'bench', '--plan', root/'plan.json',
               '--engine', engine, '--profile', root/'profile', '--output', root/'bench',
               '--branch-parallel', '--games', '4', '--workers', '4']
    with (root/'bench.log').open('xb') as log, subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=log) as bench:
        # Freeze creates just one study in this new arm. Avoid inspecting other data roots.
        base = root/'bench/parallel/training'/ledger.ROOT
        samples = []
        while bench.poll() is None:
            desk = next(base.glob('*/events.jsonl'), None)
            if desk:
                samples = observe(bench, desk.parent)
                break
            time.sleep(.1)
        code = bench.wait()
    ledger.dump(root/'observation.json', dict(resources=resources, samples=samples, exit=code))
    require(code == 0, 'bench failed, see the private bench.log')
    return verify(root, engine)


def stage(rows, kind, keys, probes, stats):
    """Pair starts and successful wait4 exits by identity, even when exits are out of order."""
    first, last = rows[0], rows[-1]
    defaults = vars(coordinator.Limits(1)) | dict(workers=4, ahead=4)
    require(first['event'] == 'start' and first['kind'] == kind and first['branch_parallel'] is True
            and first['upto'] == 4 and first['limits']['cpus'] >= 5
            and all(first['limits'][k] == v for k, v in defaults.items()), 'wrong call or resource limits')
    require(last['event'] == 'end' and all(r['run'] == first['run'] for r in rows)
            and digest({k: v for k, v in last.items() if k not in ('run', 'time', 'event')}) == digest(stats),
            'incomplete call or inconsistent bench report')
    expected = {(p, i, j): action for (p, i), probe in probes.items() for j, action in enumerate(probe['choices'])}
    active, finished, attempts, staged, published = {}, {}, set(), set(), []
    parents, ready, releases, starts = {}, {}, [], []
    peak = parent_peak = branch_peak = 0
    for n, r in enumerate(rows[1:-1], 1):
        event = r['event']
        if event == 'checked':
            continue
        require(event in ('started', 'parent_started', 'parent_staged', 'probe_ready', 'branch_started',
                          'branch_staged', 'staged', 'published'), 'unexpected event: '+event)
        p = r['position']
        require(type(p) is int and p in POSITIONS, 'unknown position')
        job = keys[p-1]
        attempt = f'{kind}-{p:04d}-{job[:16]}-1'
        require(r['attempt'] == attempt, 'wrong or repeated attempt')
        if event == 'started':
            require(p == len(attempts)+1 and r['kind'] == kind and r['job'] == job
                    and r['branch_parallel'] is True, 'wrong start order')
            attempts.add(p)
            continue
        require(p in attempts, 'unknown attempt')
        if event == 'probe_ready':
            idx = (p, r['probe_idx'])
            require(r['kind'] == kind == source.GAME and type(idx[1]) is int
                    and (p,) in active and idx not in ready and idx in probes
                    and all(r[k] == probes[idx][k] for k in ('tick', 'start', 'choices')), 'wrong probe')
            ready[idx] = n
        elif event == 'staged':
            require(r['kind'] == kind and p not in staged and (p,) in finished
                    and all(k in finished for k in expected if k[0] == p),
                    'premature or repeated staging')
            staged.add(p)
        elif event == 'published':
            require(p in staged and r['kind'] == kind and p == len(published)+1, 'wrong publication order')
            published.append(p)
        else:
            parent = event.startswith('parent_')
            role = 'parent' if parent else 'branch'
            require(r['kind'] == kind+'_'+role and r[role+'_run'] == 'run-1', 'unexpected worker')
            key = (p,) if parent else (p, r['probe_idx'], r['choice_idx'])
            if not parent:
                require(all(type(v) is int for v in (*key, r['action'])) and key in expected and r['action'] == expected[key]
                        and (kind == source.FORKS or key[:2] in ready), 'wrong branch')
            if event.endswith('_started'):
                pid = r['pid']
                require(r['job'] == job and type(pid) is int and pid > 0 and pid not in active.values()
                        and key not in active and key not in finished, 'duplicate worker or PID')
                active[key] = pid
                if parent:
                    parents[p] = pid
                else:
                    starts.append((n, key))
                require(len(active) <= 4, 'worker budget exceeded')
                count = sum(len(k) == 1 for k in active)
                peak = max(peak, len(active))
                parent_peak = max(parent_peak, count)
                branch_peak = max(branch_peak, len(active)-count)
            else:
                require(key in active and type(r['exit']) is int and r['exit'] == 0 and r['processor_seconds'] > 0,
                        'missing or failed worker')
                del active[key]
                finished[key] = n
                if parent:
                    require(r['status'] == 'ok', 'parent failed')
                    releases.append(n)
    require(not active and published == list(POSITIONS) and len(finished) == 4+len(expected)
            and set(ready) == (set(probes) if kind == source.GAME else set()), 'incomplete work')
    fields = dict(kind=kind, published=published, jobs_started=4, jobs_completed=4, branch_jobs_started=len(expected),
                  branch_jobs_completed=len(expected), parent_jobs_reused=0, branch_jobs_reused=0, lost=[],
                  branch_jobs_lost=0, branch_lost=[], waiting=[], outside=[], stopped=None,
                  observed_workers=peak, observed_parent_workers=parent_peak, observed_branch_workers=branch_peak)
    require(all(digest(stats[k]) == digest(v) for k, v in fields.items()), 'event totals disagree')
    require(stats['peak']['threads'] == 1 and stats['phases']['branch_overlap'] > 0 and branch_peak >= 2,
            'missing branch concurrency')
    first_start, first_key = starts[0]
    result = dict(parents=len(parents), distinct_parent_pids=len(set(parents.values())),
                  branches=len(expected), peak=peak, parent_peak=parent_peak,
                  branch_peak=branch_peak, active_at_exit=len(active), published=published,
                  first_parent_staged=releases[0], first_branch_started=first_start,
                  parents_reaped_before_branch=sum(n < first_start for n in releases),
                  first_branch=first_key, first_branch_staged=finished[first_key], degraded=stats['degraded'])
    if kind == source.GAME:
        result['first_probes'] = [ready[p, 0] for p in POSITIONS]
    return result, parents


def overlap(events, parents, samples, ready_ns, done_ns, coordinator_pid):
    """Require both independent orders and actual CPU progress by the same four live processes."""
    first_done = min(done_ns)
    events.update(process_samples=len(samples), ready_relative_ns=[t-first_done for t in ready_ns],
                  done_relative_ns=[t-first_done for t in done_ns])
    if not (events['parent_peak'] == 4 and len(set(parents.values())) == 4
            and max(events['first_probes']) < events['first_parent_staged'] < events['first_branch_started']
            and events['first_branch'] == (1, 0, 0) and max(ready_ns) < first_done and len(samples) == 2):
        return False
    a, b = samples
    if not (max(ready_ns) <= a['start'] <= a['end'] < b['start'] <= b['end'] < first_done):
        return False
    deltas = []
    for p, x, y in zip(POSITIONS, a['workers'], b['workers'], strict=True):
        for w in (x, y):
            require(w['pid'] == w['group'] == parents[p] and w['parent'] == coordinator_pid
                    and w['state'] in ('R', 'S', 'D'), 'not a live parent worker')
        require(x['born'] == y['born'], 'PID reused')
        deltas.append(y['cpu']-x['cpu'])
    events.update(cpu_ticks=deltas, sample_relative_ns=[a['start']-first_done, b['end']-first_done])
    return min(deltas) > 0


def check_group(producer, probe, group, collected, replayed):
    require(len(group) == len(probe['choices']) == 3 and [r['action'] for r in group] == probe['choices'],
            'wrong action menu')
    require(digest(group) == digest(collected) == digest(replayed), 'branch differs from sequential evidence')
    for r in group:
        if r['target'] == 'unresolved' or r['execution']['ending'] == 'timeout':
            require(r['target'] == 'unresolved' and r['execution']['ending'] == 'timeout' and r['stop'] == 240,
                    'unfinished fork or incorrect timeout label')
    branches = producer.branches
    execution = branches.execution_group(group, probe['tick'])
    require(execution['status'] == 'complete' and digest(execution) == digest(probe['execution'])
            and digest(producer.comparison.compare(group)) == digest(probe['comparison'])
            and digest([branches.attempt_record(r) for r in group]) == probe['attempts'], 'wrong probe receipts')
    return dict(paid_variants=execution['paid_variants'], rows=[digest(r) for r in group],
                paid_counts=[r['execution']['paid'] for r in group],
                paid_digests=[r['execution']['paid_digest'] for r in group])


def check_game(original, parallel, desk, p):
    """Read both natural recordings and fork proofs, then check each retained worker receipt."""
    prod = parallel.source
    for part in (original, parallel):
        part.inspect(p, part.home)
        require(part.proved(p, source.FORKS), 'missing fork proof')
    row = original.row(p, original.home)
    require(digest(row) == digest(parallel.row(p, parallel.home)) and row['forks_replayed']
            and not row['failures'] and row['source']['source'] == 'sim', 'pilot game mismatch')
    summary = original.summary(p)
    if row['ending'] == 'timeout':
        require(row['seconds'] == 120 and all(side['target'] == 'unresolved' for side in row['sides'].values()),
                'unfinished parent or incorrect timeout label')
    evidence = prod.archive.read(original.home/original.folder(p)/'evidence.json.gz', summary['evidence'])
    probes = summary['probes']
    require([q['requested'] for q in probes] == [30, 60, 180]
            and [q['status'] for q in probes] == ['branched', 'branched', 'not-reached']
            and len(evidence['branches']) == 2, 'unexpected probe coverage')
    plan = branching.plan_replay_branches(parallel, p)
    inputs = plan['source_files'], plan['schedule_desc']
    key = parallel.keys[p-1]
    collect, replay = [desk/'attempts'/f'{kind}-{p:04d}-{key[:16]}-1' for kind in (source.GAME, source.FORKS)]
    parent = collect/'parent/run-1'
    done, doc = branching.verify_collect_parent(parallel, p, parent)
    require(done['status'] == 'ok' and done['branched_count'] == 2 and done['match'] == summary['match']
            and all(digest(doc[k]) == digest(evidence[k]) for k in ('snapshot', 'execution', 'jobs', 'decisions')),
            'wrong collection parent')
    replay_run = replay/'parent/run-1'
    receipt, _ = branching.verify_replay_parent(parallel, p, replay_run, *inputs, 2)
    require(digest(ledger.load(replay_run/'result.json')['parent']) == digest(receipt), 'parent receipt mismatch')
    for i, group in enumerate(evidence['branches']):
        ready = parent/'probes'/f'probe-{i:03d}.ready.json'
        pm = branching.verify_probe_ready(parallel, p, ready, parent)
        require(ledger.load(ready) == done['probes'][i] and pm['probe_idx'] == i
                and pm['start_sha256'] == probes[i]['start'] and pm['parent_match'] == summary['match'],
                'wrong probe checkpoint')
        collected, replayed = [], []
        for j in range(len(group)):
            run_dir = Path('branches')/f'p{i:03d}-c{j:03d}'/'run-1'
            _, a = branching.verify_collect_branch(parallel, p, pm, collect/run_dir)
            _, b = branching.verify_replay_branch(parallel, p, plan['probes'][i], replay/run_dir, *inputs)
            collected.append(a)
            replayed.append(b)
        row['probes'][i].update(check_group(prod, probes[i], group, collected, replayed))
    row['proof_sha256'] = ledger.describe(original.home/original.proof_path(p, source.FORKS))['sha256']
    return row, probes[:2], parent


def verify(root, engine):
    plan = branching.ordinary_file(root, root/'plan.json')
    require(digest(ledger.load(plan)) == digest(short_plan()), 'only the public short pilot is supported')
    require(not any(p.is_symlink() for p in root.rglob('*')), 'expected original bench files')
    bench = root/'bench'
    observation, found = ledger.load(root/'observation.json'), ledger.load(bench/'bench.json')
    require(observation['exit'] == 0 and not observation['resources']['blockers'] and found['status'] == 'PASS'
            and found['games'] == found['workers'] == 4 and found['branch_parallel'] is True, 'wrong benchmark')
    engines.checkout(engine, short_plan()['engine'])
    prod = source.Source()
    original, parallel = [source.Part(prod, prod.base(bench/arm), plan=plan, engine=engine,
                                      profile=root/'profile', read_only=True)
                          for arm in ('original', 'parallel')]
    for part in (original, parallel):
        expected = dict(prod.pilot._order(part.frozen, part.jobs), code=prod.pool.build_id())
        require(digest(part.order) == digest(expected) and not prod.pilot._later(part.home),
                'wrong pilot order, producer or stage')
    same = report.compare(prod.archive, original.home, parallel.home)
    require(same['identical'] and same['games'] == same['proofs'] == 4 and same['forks'] == 24
            and digest(same) == digest(found['comparison']), 'incomplete or unequal arms')
    desk = ledger.Desk(parallel.base, parallel.home).folder
    rows, torn = ledger.events(desk)
    ends = [i for i, r in enumerate(rows) if r['event'] == 'end']
    require(not torn and len(ends) == 2 and ends[1] == len(rows)-1 and rows[0]['run'] != rows[-1]['run'],
            'incomplete events')
    keys = parallel.keys[:4]
    require(len(set(keys)) == 4, 'duplicate frozen games')
    games, probes, ready_ns, done_ns, snapshot_ns = [], {}, [], [], []
    coordinator_pid = int(rows[0]['run'].rsplit('-', 1)[1])
    for p in POSITIONS:
        game, reached, parent = check_game(original, parallel, desk, p)
        games.append(game)
        probes.update({(p, i): q for i, q in enumerate(reached)})
        require(ledger.load(parent/'task.json')['parent'] == coordinator_pid, 'wrong coordinator')
        ready_ns.append((parent/'probes/probe-000.ready.json').stat().st_mtime_ns)
        snapshot_ns.append((parent/'parent.json.gz').stat().st_mtime_ns)
        done_ns.append((parent/'parent.done.json').stat().st_mtime_ns)
        require((parent/'probes/probe-000.json.gz').stat().st_mtime_ns <= ready_ns[-1]
                and snapshot_ns[-1] <= done_ns[-1], 'checkpoint modified after its manifest')
    require(games[0]['probes'][0]['paid_variants'] >= 2, 'missing known payment difference')
    arms = found['arms']['parallel']
    cut = ends[0]+1
    require(rows[0]['source'] == rows[cut]['source'] == found['producer']
            and found['producer']['loop'] == prod.loop, 'different producers across phases')
    collect, parents = stage(rows[:cut], source.GAME, keys, probes, arms['collect']['parallel'])
    replay, _ = stage(rows[cut:], source.FORKS, keys, probes, arms['replay']['parallel'])
    covered = overlap(collect, parents, observation['samples'], ready_ns, done_ns, coordinator_pid)
    collect['parent_snapshot_relative_ns'] = [t-min(done_ns) for t in snapshot_ns]
    p, i, j = collect['first_branch']
    first = desk/'attempts'/f'game-{p:04d}-{keys[p-1][:16]}-1/branches/p{i:03d}-c{j:03d}/run-1'
    collect['first_task_relative_ns'] = (first/'task.json').stat().st_mtime_ns-min(done_ns)
    collect['first_result_relative_ns'] = (first/'result.json').stat().st_mtime_ns-min(done_ns)
    covered = (covered and max(ready_ns) < min(snapshot_ns)
               and 0 < collect['first_task_relative_ns'] < collect['first_result_relative_ns'])
    return dict(status='PASS' if covered else 'UNCOVERED', engine=short_plan()['engine']['revision'],
                bot=found['producer']['revision'], tracked_changes=found['producer']['changed'],
                study=parallel.binding()['study'], resources=observation['resources'],
                collect=collect, replay=replay, games=games, comparison=same)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    engine, root = args.engine.resolve(), args.output.resolve()
    require(not root.is_relative_to(ROOT) and not root.is_relative_to(engine), 'use an independent directory')
    result = (run if args.action == 'run' else verify)(root, engine)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {'PASS': 0, 'UNCOVERED': 1, 'BLOCKED': 2}[result['status']]


if __name__ == '__main__':
    sys.exit(main())
