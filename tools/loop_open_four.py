"""Linux acceptance of the first four public short pilot games, without a test host.

python -B -E -m tools.loop_open_four run --engine CLEAN_SIM --output NEW_DIRECTORY
python -B -E -m tools.loop_open_four verify --engine CLEAN_SIM --output SAME_DIRECTORY

Only run starts the ordinary bench CLI. Verify reads its original files in place.
Keep the directory private. Only the JSON verdict on stdout is intended for sharing.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from training.loop import engines, pool, sim_evidence
from training.loop.protocol import digest, require
from training.open_parallel import bench as benchmark, branching, coordinator, guard, ledger, report, source

ROOT = source.OWN
PLANS = ROOT/'experiments/learning'
POSITIONS = (1, 2, 3, 4)
TIMEOUT_SECONDS = 3600


def clean_producer(root, recorded=None):
    """Use the checkout running this audit, never a path supplied by the report."""
    env = sim_evidence._inspection_environment(os.environ)

    def git(*args):
        return subprocess.check_output(['git', '-C', root, '-c', 'core.fsmonitor=false', *args],
                                       env=env, timeout=30).decode().strip()

    revision = git('rev-parse', '--verify', 'HEAD^{commit}')
    require(git('rev-parse', '--show-toplevel') == str(root)
            and not git('status', '--porcelain', '--untracked-files=all', '--ignored=matching',
                        '--ignore-submodules=none')
            and all(line.startswith('H ') for line in git('ls-files', '-v').splitlines()),
            'expected a clean BOT checkout including untracked and ignored files')
    expected = dict(root=str(root), changed=False, revision=revision, loop=pool._tree(root/'training/loop'))
    if recorded is not None:
        require(digest(recorded) == digest(expected), 'producer differs from the clean BOT checkout')
    return expected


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


class _Expired(BaseException):
    """Interrupt even a blocking wait, without being caught as a worker failure."""


def _interrupt(signum, frame):
    raise _Expired


def _reap_private_children():
    """Only called inside the dedicated single-threaded subreaper. Never trust PIDs in files.

    Every child here belongs to this run. Unreaped children retain their PIDs. Workers
    create their own sessions, so repeat after each adoption, including after a crash.
    """
    children = Path('/proc/thread-self/children')
    until = time.monotonic()+5
    killed = False
    while True:
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return killed
        for pid in map(int, children.read_text().split()):
            try:
                # Confirm parentage in our PID namespace without releasing the PID.
                if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                    continue
                if os.getsid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    os.kill(pid, signal.SIGKILL)
                killed = True
            except (ChildProcessError, ProcessLookupError):
                pass
        require(time.monotonic() < until, 'private benchmark children failed to exit')
        time.sleep(.02)


def _bounded(call, seconds):
    """Keep unrelated children of the caller outside the Linux subreaper boundary."""
    require(type(seconds) is int and 0 < seconds <= 86400, 'timeout must be 1..86400 seconds')
    caller = os.getpid()
    reader, writer = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(reader)
        try:
            os.setsid()
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            signal.signal(signal.SIGALRM, _interrupt)
            signal.signal(signal.SIGTERM, _interrupt)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGALRM, signal.SIGTERM])
            libc = ctypes.CDLL(None, use_errno=True)
            # PR_SET_CHILD_SUBREAPER and PR_SET_PDEATHSIG. Check for death before prctl too.
            if libc.prctl(36, 1, 0, 0, 0) or libc.prctl(1, signal.SIGTERM, 0, 0, 0):
                raise OSError(ctypes.get_errno(), 'cannot isolate benchmark children')
            require(os.getppid() == caller, 'caller exited')
            Path('/proc/thread-self/children').read_text()
            try:
                signal.alarm(seconds)
                result = call()
            except _Expired:
                result = dict(status='TIMEOUT', timeout_seconds=seconds)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                killed = _reap_private_children()
            require(not killed or result['status'] == 'TIMEOUT', 'benchmark left running descendants')
            with os.fdopen(writer, 'w') as stream:
                json.dump(result, stream, allow_nan=False)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    os.close(writer)
    try:
        with os.fdopen(reader, 'rb') as stream:
            data = stream.read()
    except BaseException:
        os.kill(pid, signal.SIGTERM)
        raise
    finally:
        _, status = os.waitpid(pid, 0)
    require(status == 0, 'isolated benchmark failed')
    return json.loads(data)


def run(root, engine, timeout=TIMEOUT_SECONDS):
    resources = preflight(root.parent)
    if resources['blockers']:
        return dict(status='BLOCKED', resources=resources)
    return _bounded(lambda: _run(root, engine, resources), timeout)


def _run(root, engine, resources):
    producer = clean_producer(ROOT)
    root.mkdir(mode=0o700)
    env = dict(os.environ, TMPDIR=str(root), PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    plan = short_plan()
    # Preserve the source JSON key order of the public game.
    (root/'plan.json').write_text(json.dumps(plan), encoding='utf8')
    subprocess.run([sys.executable, '-B', '-m', 'tools.loop_siege_course', 'profile',
                    '--course', PLANS/'siege-course-v4.json', '--engine', engine, '--out', root/'profile'],
                   cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL, start_new_session=True)
    command = [sys.executable, '-B', 'tools/loop_open_parallel.py', 'bench', '--plan', root/'plan.json',
               '--engine', engine, '--profile', root/'profile', '--output', root/'bench',
               '--branch-parallel', '--games', '4', '--workers', '4']
    with (root/'bench.log').open('xb') as log:
        bench = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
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
    verdict = verify(root, engine)
    require(verdict['bot'] == producer['revision'], 'producer changed during benchmark')
    return verdict


def check_times(stats, cpu, receipts):
    """wait4 events and totals are rounded independently to milliseconds.

    Wall times, in contrast, are sums of the already-rounded worker receipts.
    """
    phase = stats['phase_cpu']
    require(phase['helper'] == 0 and type(phase['helper']) in (int, float), 'unexpected helper CPU')
    for role, readings in cpu.items():
        actual = seconds(phase[role])
        require(actual == seconds(stats[role+'_processor_seconds'])
                and abs(actual-math.fsum(readings)) <= .0005*(len(readings)+1)+1e-9,
                role+' CPU disagrees with wait4 events')
    workers = seconds(stats['processor_seconds'])
    require(abs(workers-phase['parent']-phase['branch']) <= .0015+1e-9
            and abs(seconds(phase['total'])-workers-seconds(phase['coordinator'])) <= .0015+1e-9,
            'inconsistent phase CPU total')
    totals = dict(parent_worker_seconds=sum(r['parent'] for r in receipts.values()),
                  branch_worker_seconds=sum(sum(r['branches'].values()) for r in receipts.values()),
                  worker_seconds=sum(r['total'] for r in receipts.values()))
    require(all(abs(seconds(stats[k])-v) < 1e-7 for k, v in totals.items()), 'worker receipt times disagree')


def stage(rows, kind, keys, probes, stats, receipts):
    """Pair starts and successful wait4 exits by identity, even when exits are out of order."""
    first, last = rows[0], rows[-1]
    defaults = vars(coordinator.Limits(1)) | dict(workers=4, ahead=4)
    require(first['event'] == 'start' and first['kind'] == kind and first['branch_parallel'] is True
            and first['branch_parallel_requested'] is True and set(receipts) == set(POSITIONS)
            and first['upto'] == 4 and first['limits']['cpus'] >= 5
            and all(first['limits'][k] == v for k, v in defaults.items()), 'wrong call or resource limits')
    require(last['event'] == 'end' and all(r['run'] == first['run'] for r in rows)
            and digest({k: v for k, v in last.items() if k not in ('run', 'time', 'event')}) == digest(stats),
            'incomplete call or inconsistent bench report')
    expected = {(p, i, j): action for (p, i), probe in probes.items() for j, action in enumerate(probe['choices'])}
    require(len(expected) == 24 and {(p, *k) for p, r in receipts.items() for k in r['branches']} == set(expected),
            'incomplete branch receipts')
    active, finished, attempts, staged, published = {}, {}, set(), set(), []
    parents, ready, releases, starts = {}, {}, [], []
    cpu = dict(parent=[], branch=[])
    rss = []
    peak = parent_peak = branch_peak = 0
    for n, r in enumerate(rows[1:-1], 1):
        event = r['event']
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
            if kind == source.FORKS:
                require(r['probes'] == 2, 'wrong replay probe count')
            attempts.add(p)
            continue
        require(p in attempts, 'unknown attempt')
        if event in ('staged', 'published'):
            require(digest(r['files']) == digest(receipts[p]['files']), 'wrong publication manifest')
        if event == 'probe_ready':
            idx = (p, r['probe_idx'])
            require(r['kind'] == kind == source.GAME and type(idx[1]) is int
                    and (p,) in active and idx not in ready and idx in probes
                    and all(r[k] == probes[idx][k] for k in ('tick', 'start', 'choices')), 'wrong probe')
            ready[idx] = n
        elif event == 'staged':
            require(r['kind'] == kind and p not in staged and (p,) in finished
                    and r['branch_parallel'] is True and seconds(r['seconds']) == receipts[p]['total']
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
                require(key in active and type(r['exit']) is int and r['exit'] == 0,
                        'missing or failed worker')
                del active[key]
                finished[key] = n
                cpu[role].append(seconds(r['processor_seconds']))
                require(type(r['peak']) is int and r['peak'] > 0 and type(r['threads']) is int
                        and r['threads'] == 1, 'invalid worker measurements')
                rss.append(r['peak'])
                if parent:
                    # Replay records probe_count in the receipt, but has no branched_count.
                    require(r['status'] == 'ok' and type(r['branched_count']) is int
                            and r['branched_count'] == (2 if kind == source.GAME else 0), 'wrong parent result')
                    releases.append(n)
                else:
                    require(seconds(r['seconds']) == receipts[p]['branches'][key[1:]], 'wrong branch time')
    require(not active and published == list(POSITIONS) and len(finished) == 4+len(expected)
            and set(ready) == (set(probes) if kind == source.GAME else set()), 'incomplete work')
    fields = dict(kind=kind, workers=4, requested_workers=4, branch_parallel=True, branch_parallel_requested=True,
                  degraded=False, degraded_events=0, degradation_reasons=[], unverified=[], repaired=[], reused=[],
                  proofs=dict(landed=[], pending=[]),
                  published=published, jobs_started=4, jobs_completed=4, branch_jobs_started=len(expected),
                  branch_jobs_completed=len(expected), parent_jobs_reused=0, branch_jobs_reused=0, lost=[],
                  branch_jobs_lost=0, branch_lost=[], waiting=[], outside=[], stopped=None,
                  observed_workers=peak, observed_parent_workers=parent_peak, observed_branch_workers=branch_peak)
    require(all(digest(stats[k]) == digest(v) for k, v in fields.items()), 'event totals disagree')
    peaks = dict(threads=1, workers=peak, parent_workers=parent_peak, branch_workers=branch_peak, one=max(rss))
    require(all(digest(stats['peak'][k]) == digest(v) for k, v in peaks.items())
            and seconds(stats['phases']['branch_overlap']) > 0 and branch_peak >= 2,
            'missing branch concurrency')
    check_times(stats, cpu, receipts)
    first_start, first_key = starts[0]
    result = dict(parents=len(parents), distinct_parent_pids=len(set(parents.values())),
                  branches=len(expected), peak=peak, parent_peak=parent_peak,
                  branch_peak=branch_peak, active_at_exit=len(active), published=published,
                  first_parent_staged=releases[0], first_branch_started=first_start,
                  parents_reaped_before_branch=sum(n < first_start for n in releases),
                  first_branch=first_key, first_branch_staged=finished[first_key], degraded=stats['degraded'],
                  requested_workers=stats['requested_workers'], unverified=stats['unverified'],
                  cpu_seconds=stats['phase_cpu'], worker_seconds=stats['worker_seconds'],
                  parent_worker_seconds=stats['parent_worker_seconds'], branch_worker_seconds=stats['branch_worker_seconds'])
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


def inventory(bench, desk, keys):
    """Enumerate the expected attempts independently of which results survived."""
    attempts = desk/'attempts'
    expected = {f'{kind}-{p:04d}-{keys[p-1][:16]}-1' for kind in (source.GAME, source.FORKS) for p in POSITIONS}
    require(attempts.is_dir() and {d.name for d in attempts.iterdir()} == expected, 'missing or unexpected attempt')
    branches = {f'p{i:03d}-c{j:03d}' for i in range(2) for j in range(3)}
    runs = set()
    for name in expected:
        base = attempts/name
        require({d.name for d in (base/'branches').iterdir()} == branches, 'wrong branch inventory')
        for folder in (base/'parent', *(base/'branches'/b for b in branches)):
            require([d.name for d in folder.iterdir()] == ['run-1'], 'missing or repeated worker run')
        runs.update([base, base/'parent/run-1', *(base/'branches'/b/'run-1' for b in branches)])
    # Sequential pilot commands never write worker tasks. Reject strays in either arm.
    for file in ('task.json', 'result.json'):
        require(len(runs) == 64 and set(bench.rglob(file)) == {r/file for r in runs}
                and all((r/file).is_file() for r in runs), f'incomplete or extra {file} scan')


def seconds(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid worker time')
    return value


def worker_receipt(folder, task, role, payload):
    """Neither the result envelope nor the task is authoritative about its identity."""
    require(digest(ledger.load(folder/'task.json')) == digest(task), 'worker task mismatch')
    result = ledger.load(folder/'result.json')
    elapsed = seconds(result['seconds'])
    expected = dict(kind=task['kind'], job=task['job'], seconds=elapsed, **{role: payload})
    require(digest(result) == digest(expected), 'worker receipt mismatch')
    return elapsed


def check_attempt(folder, common, kind, plan, parent, checks, files):
    """Reconstruct one attempt and its seven worker orders from verified archives."""
    key = common['job']
    claims = folder.parent.parent/'claims'
    replay = kind == source.FORKS
    inputs = {k: plan[k] for k in ('source_files', 'schedule_desc')} if replay else {}
    extra = dict(inputs, probe_plan=plan['probes']) if replay else {}
    task = dict(common, kind=kind, claim=str(claims/f'{kind}-{key}.lock'), branch_parallel=True, **extra)
    require(digest(ledger.load(folder/'task.json')) == digest(task), 'attempt task mismatch')
    parent_kind = kind+'_parent'
    extra = dict(inputs, probe_count=len(plan['probes'])) if replay else {}
    parent_task = dict(common, kind=parent_kind, claim=str(claims/f'{parent_kind}-{key}.lock'), **extra)
    elapsed = worker_receipt(folder/'parent/run-1', parent_task, 'parent', parent)
    times = {}
    for (i, j), (probe, meta) in checks.items():
        label = f'p{i:03d}-c{j:03d}'
        branch_kind = kind+'_branch'
        extra = inputs if replay else dict(probe_root=probe['probe_root'], probe_file=probe['path'],
                                           probe_desc=probe['desc'], preview_digest=probe['preview_digest'])
        order = dict(common, kind=branch_kind, claim=str(claims/f'{branch_kind}-{key}-{label}.lock'),
                     probe_idx=i, choice_idx=j, action=probe['choices'][j], start_sha256=probe['start_sha256'],
                     tick=probe['tick'], tape_frames=probe['tape_frames'], **extra)
        times[i, j] = worker_receipt(folder/'branches'/label/'run-1', order, 'branch', meta)
    total = round(elapsed + sum(times.values()), 3)
    expected = dict(job=key, kind=kind, branch_parallel=True, probes=2, branches=6, files=files, seconds=total)
    require(len(times) == 6 and digest(ledger.load(folder/'result.json')) == digest(expected),
            'attempt result differs from workers or published files')
    return dict(parent=elapsed, branches=times, files=files, total=total)


def collect_parent(part, p, folder, summary, evidence, recording):
    """Reconstruct the pre-assembly parent, including the probes before sibling comparisons."""
    done, doc = branching.verify_collect_parent(part, p, folder)
    require(done['status'] == 'ok' and len(done['probes']) == 2, 'wrong collection parent')
    common = dict(schema=branching.PARENT_COLLECT_SCHEMA, binding=part.binding(), job=part.keys[p-1],
                  position=p, match=summary['match'], continuation=summary['match'], branched_count=2)
    expected = dict(common, status='ok', file='parent.json.gz', desc=ledger.describe(folder/'parent.json.gz'),
                    probes=[ledger.load(folder/'probes'/f'probe-{i:03d}.ready.json') for i in range(2)])
    require(digest(done) == digest(expected), 'wrong parent manifest')
    skeleton = [{k: v for k, v in q.items() if k not in ('execution', 'comparison', 'attempts')}
                for q in summary['probes']]
    base = {k: v for k, v in summary.items() if k not in ('artifact', 'evidence', 'recording', 'probes')}
    expected = dict(common, seat=summary['job']['seat'], probes=skeleton, summary_base=base,
                    non_q_inputs={k: v for k, v in recording.items() if k != 'q'},
                    **{k: evidence[k] for k in ('snapshot', 'execution', 'jobs', 'decisions')})
    require(digest(doc) == digest(expected), 'wrong collection parent document')
    return done


def check_game(original, parallel, desk, p, tasks):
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
    recording = prod.archive.read(original.home/original.folder(p)/'recording.json.gz', summary['recording'])
    done = collect_parent(parallel, p, parent, summary, evidence, recording)
    collected_checks, replayed_checks = {}, {}
    replay_run = replay/'parent/run-1'
    receipt, _ = branching.verify_replay_parent(parallel, p, replay_run, *inputs, 2)
    require(receipt['job'] == key and receipt['probe_count'] == 2, 'wrong parent proof identity')
    for i, group in enumerate(evidence['branches']):
        ready = parent/'probes'/f'probe-{i:03d}.ready.json'
        pm = branching.verify_probe_ready(parallel, p, ready, parent)
        require(pm['file'] == f'probe-{i:03d}.json.gz' and pm['probe_idx'] == pm['status_idx'] == i
                and pm['start_sha256'] == probes[i]['start'] and pm['parent_match'] == summary['match']
                and pm['continuation'] == done['continuation']
                and all(pm[k] == probes[i][k] for k in ('choices', 'tick', 'tape_frames')),
                'wrong probe checkpoint')
        collected, replayed = [], []
        for j in range(len(group)):
            run_dir = Path('branches')/f'p{i:03d}-c{j:03d}'/'run-1'
            cm, a = branching.verify_collect_branch(parallel, p, pm, collect/run_dir)
            rm, b = branching.verify_replay_branch(parallel, p, plan['probes'][i], replay/run_dir, *inputs)
            for meta, probe, checks in ((cm, pm, collected_checks), (rm, plan['probes'][i], replayed_checks)):
                require(meta['choice_idx'] == j and meta['file'] == 'branch.json.gz', 'misplaced branch')
                checks[i, j] = probe, {k: v for k, v in meta.items() if k not in ('run_dir', 'path', 'seconds')}
            collect_doc = prod.archive.read(collect/run_dir/'branch.json.gz')
            require(collect_doc['probe_desc'] == pm['desc'] and cm['target'] == a['target'],
                    'wrong branch checkpoint or outcome')
            collected.append(a)
            replayed.append(b)
        row['probes'][i].update(check_group(prod, probes[i], group, collected, replayed))
    row['proof_sha256'] = ledger.describe(original.home/original.proof_path(p, source.FORKS))['sha256']
    files = {(parallel.folder(p)/name).as_posix(): desc for name, desc in inputs[0].items()}
    files[f"reference/{summary['job']['split']}/{source.SCHEDULE}"] = inputs[1]
    proof = parallel.proof_path(p, source.FORKS)
    job = dict(position=p, job=key)
    receipts = {
        source.GAME: check_attempt(collect, dict(tasks[source.GAME], **job), source.GAME, plan,
                                   done, collected_checks, files),
        source.FORKS: check_attempt(replay, dict(tasks[source.FORKS], **job), source.FORKS, plan,
                                    receipt, replayed_checks, {proof.as_posix(): ledger.describe(parallel.home/proof)}),
    }
    return row, probes[:2], parent, receipts


def check_bench(found, plan):
    require(found['schema'] == benchmark.SCHEMA and found['plan'] == str(plan) and found['status'] == 'PASS'
            and all(type(found[k]) is int for k in ('games', 'requested_workers', 'workers', 'workers_seen',
                                                    'observed_workers', 'observed_branch_workers'))
            and found['games'] == found['requested_workers'] == found['workers'] == 4
            and found['branch_parallel'] is True and found['degraded'] is False and not found.get('unverified'),
            'wrong or degraded benchmark')
    phases = [found['arms']['parallel'][k] for k in ('collect', 'replay')]
    peak = max(p['parallel']['observed_workers'] for p in phases)
    require(found['workers_seen'] == found['observed_workers'] == peak
            and found['observed_branch_workers'] == max(p['parallel']['observed_branch_workers'] for p in phases),
            'inconsistent benchmark peaks')
    for arm in ('original', 'parallel'):
        for name in ('freeze', 'collect', 'replay'):
            seconds(found['arms'][arm][name]['processor_seconds'])
    for phase in phases:
        # The outer wait4 also includes startup, Git checks and shutdown.
        require(seconds(phase['processor_seconds'])+.001 >= seconds(phase['parallel']['phase_cpu']['total']),
                'phase CPU exceeds the whole command')


def verify(root, engine):
    plan = branching.ordinary_file(root, root/'plan.json')
    require(digest(ledger.load(plan)) == digest(short_plan()), 'only the public short pilot is supported')
    require(not any(p.is_symlink() for p in root.rglob('*')), 'expected original bench files')
    bench = root/'bench'
    observation, found = ledger.load(root/'observation.json'), ledger.load(bench/'bench.json')
    resources = observation['resources']
    defaults = coordinator.Limits(1)
    require(type(observation['exit']) is int and observation['exit'] == 0 and resources['blockers'] == []
            and resources['cpus'] >= 5 and 0 <= resources['load'][0] <= resources['cpus']-4
            and resources['available_bytes'] >= resources['needed_bytes'] == defaults.reserve + 4*defaults.worker
            and resources['disk_bytes'] >= resources['needed_disk_bytes'] == defaults.disk,
            'blocked or failed benchmark')
    check_bench(found, plan)
    require(isinstance(found['producer'], dict), 'missing producer')
    producer = clean_producer(ROOT, found['producer'])
    engines.checkout(engine, short_plan()['engine'])
    prod = source.Source()
    require(digest(prod.describe()) == digest(producer), 'wrong loaded producer')
    original, parallel = [source.Part(prod, prod.base(bench/arm), plan=plan, engine=engine,
                                      profile=root/'profile', read_only=True)
                          for arm in ('original', 'parallel')]
    for arm, part in (('original', original), ('parallel', parallel)):
        expected = dict(prod.pilot._order(part.frozen, part.jobs), code=prod.pool.build_id())
        require(found['homes'][arm] == str(part.home) and part.order['code']['loop'] == producer['loop']
                and digest(part.order) == digest(expected) and not prod.pilot._later(part.home),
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
    inventory(bench, desk, keys)
    require(digest(ledger.load(desk/'binding.json')) == digest(parallel.binding()), 'wrong study binding')
    cut = ends[0]+1
    tasks = {}
    for kind, first in ((source.GAME, rows[0]), (source.FORKS, rows[cut])):
        pid = int(first['run'].rsplit('-', 1)[1])
        require(pid > 0 and digest(first['source']) == digest(producer), 'wrong coordinator or producer')
        tasks[kind] = dict(select=dict(plan=str(plan)), engine=str(engine), profile=str(root/'profile'),
                           base=str(parallel.base), producer=str(ROOT), source=producer,
                           binding=parallel.binding(), parent=pid)
    receipts = {kind: {} for kind in tasks}
    games, probes, ready_ns, done_ns, snapshot_ns = [], {}, [], [], []
    for p in POSITIONS:
        game, reached, parent, checked = check_game(original, parallel, desk, p, tasks)
        for kind in tasks:
            receipts[kind][p] = checked[kind]
        games.append(game)
        probes.update({(p, i): q for i, q in enumerate(reached)})
        ready_ns.append((parent/'probes/probe-000.ready.json').stat().st_mtime_ns)
        snapshot_ns.append((parent/'parent.json.gz').stat().st_mtime_ns)
        done_ns.append((parent/'parent.done.json').stat().st_mtime_ns)
        require((parent/'probes/probe-000.json.gz').stat().st_mtime_ns <= ready_ns[-1]
                and snapshot_ns[-1] <= done_ns[-1], 'checkpoint modified after its manifest')
    require(games[0]['probes'][0]['paid_variants'] >= 2, 'missing known payment difference')
    arms = found['arms']['parallel']
    collect, parents = stage(rows[:cut], source.GAME, keys, probes, arms['collect']['parallel'], receipts[source.GAME])
    replay, _ = stage(rows[cut:], source.FORKS, keys, probes, arms['replay']['parallel'], receipts[source.FORKS])
    covered = overlap(collect, parents, observation['samples'], ready_ns, done_ns, tasks[source.GAME]['parent'])
    collect['parent_snapshot_relative_ns'] = [t-min(done_ns) for t in snapshot_ns]
    p, i, j = collect['first_branch']
    first = desk/'attempts'/f'game-{p:04d}-{keys[p-1][:16]}-1/branches/p{i:03d}-c{j:03d}/run-1'
    collect['first_task_relative_ns'] = (first/'task.json').stat().st_mtime_ns-min(done_ns)
    collect['first_result_relative_ns'] = (first/'result.json').stat().st_mtime_ns-min(done_ns)
    covered = (covered and max(ready_ns) < min(snapshot_ns)
               and 0 < collect['first_task_relative_ns'] < collect['first_result_relative_ns'])
    return dict(status='PASS' if covered else 'UNCOVERED', engine=short_plan()['engine']['revision'],
                bot=producer['revision'], loop=producer['loop'], tracked_changes=producer['changed'],
                study=parallel.binding()['study'], resources=resources,
                collect=collect, replay=replay, games=games, comparison=same)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=('run', 'verify'))
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=int, help='run only, wall clock limit (1..86400, default 3600)')
    args = parser.parse_args(argv)
    engine, root = args.engine.resolve(), args.output.resolve()
    require(not root.is_relative_to(ROOT) and not root.is_relative_to(engine), 'use an independent directory')
    if args.timeout_seconds is not None and (args.action != 'run' or not 1 <= args.timeout_seconds <= 86400):
        parser.error('--timeout-seconds requires run and a value in 1..86400')
    result = run(root, engine, args.timeout_seconds or TIMEOUT_SECONDS) if args.action == 'run' else verify(root, engine)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {'PASS': 0, 'UNCOVERED': 1, 'BLOCKED': 2, 'TIMEOUT': 124}[result['status']]


if __name__ == '__main__':
    sys.exit(main())
