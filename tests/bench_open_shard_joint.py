"""Dot-only public 60 s parity and process audit. No study path, checkout creation or engine overrides.

PYTHONPATH=tests python3 -B -m tests.bench_open_shard_joint --engine ENGINE --earlier EARLIER --output NEW
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import wraps
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
BASE = 'f51992775d0042ebd5c5d0f71275d8ca5f641bc3'
OLD = '52e5426e4158b34be2e2a225127cae9f64ab4703'
ARMS = [('single', 1, False), ('batch', 1, False), ('fork1', 1, True),
        ('fork2', 2, True), ('fork4', 4, True)]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=1, allow_nan=False)+'\n')


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def baseline(folder):
    # The original serial CLI, coordinator and workers. Use this checkout's local objects.
    for base in ('training/open_parallel', 'tools/loop_open_parallel.py'):
        for rel in git(ROOT, 'ls-tree', '-r', '--name-only', BASE, '--', base).decode().splitlines():
            if rel.endswith('.py'):
                (folder/rel).parent.mkdir(parents=True, exist_ok=True)
                (folder/rel).write_bytes(git(ROOT, 'show', BASE+':'+rel))


class Meter:
    """Per-interpreter instrumentation. Count successful real reads, including helpers."""
    def __init__(self, code):
        from open_parallel import cache, ledger
        self.start = time.monotonic()
        self.phase = 'init'
        self.counts = defaultdict(Counter)
        self.history = []
        self.starts = []
        self.stage(code.source.Part, '__init__', 'part_init')
        self.hook(cache, 'read_snapshot')
        if hasattr(ledger, 'safeio'):
            self.hook(ledger.safeio, 'describe')
            self.measure_guards(ledger.safeio)
            from open_parallel.initialization import Inputs
            self.stage(Inputs, 'pin', 'input_pin')
            self.stage(Inputs, 'check', 'input_recheck')
        else:
            self.hook(ledger, 'describe')
        parse = json.load

        def counted(stream, *args, **kw):
            out = parse(stream, *args, **kw)
            if isinstance(stream, gzip.GzipFile):
                c = self.counts[self.phase]
                c['gzip_json'] += 1
                body = out.get('body') if isinstance(out, dict) else None
                if isinstance(body, dict):
                    if {'snapshot', 'decisions', 'branches'} <= body.keys():
                        c['proof' if 'frames' in body else 'evidence'] += 1
                    elif 'value' in body and ('q' in body or len(body) == 1):
                        c['recording'] += 1
            return out

        json.load = counted
        for module, name in ((code.coordinator.Coordinator, '_survey'), (code.shard, '_registration_binding'),
                             (code.shard, '_authoritative_prologue'), (code.shard, '_export_one'),
                             (code.shard, '_import_one'), (code.coordinator.Coordinator, '_run_replays'),
                             (code.shard, '_drain_ordered_publication'), (code.shard, '_boundary')):
            if hasattr(module, name):
                self.stage(module, name)

    def measure_guards(self, safeio):
        # Exclude caller work (decompression, parsing and hashing) between entry and exit.
        reader = safeio.reader

        @contextmanager
        def measured(*args, **kw):
            c = self.counts[self.phase]
            start = time.monotonic()
            with reader(*args, **kw) as stream:
                c['reader_entries'] += 1
                c['reader_enter_seconds'] += time.monotonic()-start
                try:
                    yield stream
                finally:
                    close = time.monotonic()
            c['reader_exit_seconds'] += time.monotonic()-close

        safeio.reader = measured

    def stage(self, module, name, label=None):
        fn = getattr(module, name)
        label = label or name

        @wraps(fn)
        def scoped(*args, **kw):
            old, self.phase = self.phase, label
            start = time.monotonic()
            try:
                return fn(*args, **kw)
            finally:
                c = self.counts[label]
                c['calls'] += 1
                c['inclusive_seconds'] += time.monotonic()-start
                self.phase = old

        setattr(module, name, scoped)

    def hook(self, module, name):
        fn = getattr(module, name)

        @wraps(fn)
        def measured(path, *args, **kw):
            answer = fn(path, *args, **kw)
            direct = name != '_read_doc' or module.archive.read is module._RAW_ARCHIVE_READ
            if direct and str(path).endswith('.gz') and answer is not None:
                self.counts[self.phase]['archive_hashes'] += 1
            return answer

        setattr(module, name, measured)

    def report(self, root, command):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        save(root/f'{os.getpid()}-{time.monotonic_ns()}.json', dict(
            pid=os.getpid(), role=command, seconds=time.monotonic()-self.start, peak_kib=usage.ru_maxrss,
            cpu=usage.ru_utime+usage.ru_stime, phases=self.counts, history=self.history, starts=self.starts))


def driver(root):
    # The simulator checkout also has a top-level tools package.
    spec = spec_from_file_location('host_cli', Path(root)/'tools/loop_open_parallel.py')
    cli = module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def host(config, command, *argv):
    """Load exactly one producer per interpreter, including every new child process."""
    cfg = json.loads(Path(config).read_bytes())
    cli = driver(cfg['driver'])
    code = cli.package()
    code.source.OWN = ROOT  # for the extracted baseline the producer remains this checkout
    meter = Meter(code)
    begin = code.source.Source.__init__

    def source_init(self, *args, **kw):
        begin(self, *args, **kw)
        self.sheets.FOLDER = Path(cfg['sheet']).parent
        meter.stage(self.pilot.reference, 'prepare')
        meter.stage(self.pilot.reference, 'build')
        if self.gate is not None:
            meter.hook(self.gate, '_file_digest')
        if hasattr(self.tool, '_file_desc'):
            meter.hook(self.tool, '_file_desc')
            meter.hook(self.tool, '_read_doc')

    code.source.Source.__init__ = source_init
    progress = cli.progress
    started = 0

    def observe(row):
        nonlocal started
        progress(row)
        if row['stage'] == 'shard-started':
            meter.starts.append(row)
        if row['stage'] == 'history':
            meter.history.append(row)
        if row['stage'] == 'verify-started' and cfg['interrupt']:
            started += 1
            if started == 4:  # one actual group, before the second parent starts
                os.kill(os.getpid(), signal.SIGINT)

    cli.progress = observe
    try:
        if command == 'original':
            return code.source.Source(cfg['producer']).tool.main(list(argv)) or 0
        launch = [sys.executable, '-B', str(HERE), '--host', config, 'worker']
        return cli.main([command, *argv], launch=launch)
    finally:
        meter.report(Path(cfg['metrics']), command)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def journal(folder):
    return [json.loads(line) for line in (folder/'events.jsonl').read_bytes().splitlines()]


def read(path, expected=None):
    from training.loop import archive
    return archive.read(path, expected)


def evidence(home, legacy):
    from training.loop.branches import execution_group
    from training.open_data import proofs as contracts
    files = {p.relative_to(home).as_posix(): digest(p) for p in home.rglob('*') if p.is_file()}
    payments = {}
    for summary in (home/'reference/train/games').glob('*/summary.json.gz'):
        s = read(summary)
        ev = read(summary.with_name('evidence.json.gz'), s['evidence'])
        rec = read(summary.with_name('recording.json.gz'), s['recording'])
        probe, = s['probes']
        group, = ev['branches']
        check(probe['status'] == 'branched' and len(set(probe['choices'])) == len(group) == 3
              and [r['action'] for r in group] == probe['choices'] and rec['q'] == ev['branches']
              and probe['execution'] == execution_group(group, probe['tick'])
              and probe['execution']['paid_variants'] >= 2, 'missing reached Q probe, alternative or payment')
        payments[s['artifact']] = [r['execution'] for r in group]
    proofs = list((home/'pilot/replayed-forks').glob('*.json.gz'))
    check(len(payments) == 4 and len(proofs) == 5, 'wrong number of new games or final proofs')
    for path in proofs:
        proof = read(path)
        native = (len(proof) == 9 if legacy else
                  proof.get('schema') == contracts.SCHEMA and proof.get('role') == contracts.FORKS)
        check(native and proof['branches'] and proof['forks'] == 3, 'wrong producer proof or missing arms')
    return dict(files=files, payments=payments)


def audit_workers(rows, reports, n, split, remote):
    done = ('piece_done' if split else 'completed') if remote else ('verify_piece_done' if split else 'verify_done')
    starts = [r for r in rows if r['event'] == ('started' if remote else 'verify_started')]
    units = [r for r in rows if r['event'] == done]
    wanted = 4*((8 if remote else 4) if split else 1)
    check(len(starts) == len(units) == wanted, 'worker missing or repeated on resume')
    for events in (starts, units):
        check(len({(r['position'], r.get('unit')) for r in events}) == wanted, 'duplicate job')

    def identities(events):
        return Counter((r['position'], r['unit'] if split else None, r['pid']) for r in events)

    check(identities(starts) == identities(units), 'wrong job or PID')
    check(all(r['exit'] == 0 and r['processor_seconds'] > 0 for r in units), 'failed worker or missing CPU')
    check({r['position'] for r in units} == {1, 2, 3, 4}, 'wrong parent ordinals')
    activities = [r['activity'] for r in reports if 'activity' in r]
    peak = max(r['peak']['workers'] if remote else r['observed_workers'] for r in reports)
    check(peak <= n and all(x['peak'] <= n for x in activities), 'combined worker cap exceeded')
    check(peak == n, 'requested worker count never reached')
    check(all(r['peak']['memory_left'] >= 1 << 30 and r['peak']['disk_left'] >= 5 << 30
              for r in reports), 'resource floor breached')
    if split:
        kinds = ('game', 'forks') if remote else ('forks',)
        expected = {f'{kind}_parent' for kind in kinds} | {
            f'{kind}_branch-p000-c{i:03d}' for kind in kinds for i in range(3)}
        for pos in range(1, 5):
            check({r['unit'] for r in units if r['position'] == pos} == expected,
                  'incomplete parent or wrong Q branch')
        check(len(activities) == len(reports) and sum(x['measured'] for x in activities) == wanted
              and all(len(x['cpu_peak']) <= n for x in activities), 'incomplete or excess CPU measurements')
        check(all(r['cpu_ns'] > 0 and r['end_ns'] > r['begin_ns'] for r in units), 'no actual work span')
        check(any(x['parent_branch_seconds'] > 0 and len(x['cpu_mixed']) >= 2 for x in activities)
              and any(x['branch_overlap_seconds'] > 0 and len(x['cpu_forks']) >= 2 for x in activities),
              'no simultaneous positive CPU deltas for parent/fork or fork/fork')
    return dict(workers=units, peak=peak, activity=activities)


class Run:
    def __init__(self, directory, engine, producer, driver, sheet, profile):
        self.dir = directory
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        self.env.update(PYTHONPATH=str(engine), HOME=str(directory/'private'))
        directory.mkdir()
        (directory/'private').mkdir(mode=0o700)
        self.common = ['--engine', engine, '--profile', profile, '--sheet', sheet]
        self.cfg = dict(driver=str(driver), producer=str(producer), sheet=str(sheet))
        self.calls = []

    def call(self, cmd, *args, interrupt=False):
        tick = time.monotonic()
        stage = self.dir/f'{len(self.calls):02d}-{cmd}'
        stage.mkdir()
        metrics = stage/'metrics'
        metrics.mkdir()
        config = stage/'config.json'
        save(config, dict(self.cfg, metrics=str(metrics), interrupt=interrupt))
        extra = [] if cmd == 'original' else ['--producer', self.cfg['producer']]
        command = [sys.executable, '-B', str(HERE), '--host', str(config), cmd,
                   *map(str, [*args, *self.common, *extra])]
        with (stage/'stdout').open('w') as out, (stage/'stderr').open('w') as err:
            result = subprocess.run(command, stdout=out, stderr=err, env=self.env)
        elapsed = time.monotonic()-tick
        measurements = [json.loads(p.read_bytes()) for p in sorted(metrics.glob('*.json'))]
        self.calls.append(dict(command=cmd, wall=elapsed, exit=result.returncode, processes=measurements))
        save(self.dir/'calls.json', self.calls)
        check(result.returncode == (75 if interrupt else 0), f'{stage} exit {result.returncode}, see stderr')
        if cmd != 'original':
            return json.loads((stage/'stdout').read_text().strip().splitlines()[-1])


def trial(run, template, name, n, flag, legacy):
    root, single, split = run.dir, name == 'single', flag and n > 1
    auth = root/'authority'
    shutil.copytree(template, auth)
    data = ['--data-root', auth, '--workers', n]
    flags = ['--branch-parallel'] if flag else []
    specs = [dict(output=str(root/f'task-{p}'), positions=[p, p+1], fork_replay='all') for p in (1, 3)]
    begin = time.monotonic()
    if single:
        packs = [run.call('shard-export', *data, '--positions', *s['positions'], '--fork-replay', 'all',
                          '--output', s['output']) for s in specs]
    else:
        save(root/'export.json', specs)
        packs = run.call('shard-export-batch', *data, '--manifest', root/'export.json')['packs']
    check([p['positions'] for p in packs] == [[1, 2], [3, 4]], 'overlapping lease')
    check(all(p['producer_role'] == ('earlier' if legacy else 'current') for p in packs), 'wrong producer')
    remote, rows, incoming, wrappers, payloads = [], [], [], [], []
    start = time.monotonic()
    for i, pack in enumerate(packs):
        work, dest = root/f'work-{i}', root/f'result-{i}'
        out = run.call('shard-run', '--shard', pack['output'], '--seal', pack['task_seal'],
                       '--workers', n, *flags, '--work-dir', work, '--output', dest)
        check(out['status'] == 'completed' and out['played'] == out['forks_replayed'] == pack['positions'],
              'remote game or fork missing')
        remote.append(out)
        incoming.append(dict(result=str(dest), seal=out['result_seal']))
    returned = time.monotonic()
    incoming.reverse()
    request = root/'import.json'
    save(request, incoming)
    args = ['--manifest', request, *data, *flags]
    replays = []
    pause_wall = 0.
    if single:
        results = [run.call('shard-import', *data, '--result', p['result'], '--seal', p['seal']) for p in incoming]
    else:
        if name == 'fork4':
            stopped = run.call('shard-import-batch', *args, interrupt=True)
            pause_wall = run.calls[-1]['wall']
            first, = stopped['packs']
            check(first['stopped'] == 'signal' and first['paused']['replayed'] == [3]
                  and first['paused']['remaining'] == [4] and stopped['unprocessed'] == [1], 'bad pause')
            replays.append(first['verified_replay'])
        imported = run.call('shard-import-batch', *args)
        check(imported['ready'] == [1, 2, 3, 4], 'missing authoritative games')
        results = imported['packs']
        if name == 'fork4':
            check(results[0]['verified_replay']['reused'] == [3], 'whole group failed to resume')
    end = time.monotonic()
    check([r['published'] for r in results] == [[], [1, 2, 3, 4]], 'publication order')
    replays.extend(p['verified_replay'] for p in results)
    check([r['verified_replay']['with_forks'] for r in results] == [[3, 4], [1, 2]], 'missing fork verification')
    histories = []
    if single:
        for p in incoming:
            check(run.call('shard-import', *data, '--result', p['result'], '--seal', p['seal'])['duplicate'],
                  'duplicate changed the study')
    else:
        for _ in range(2):
            check(all(r['duplicate'] for r in run.call('shard-import-batch', *args)['packs']), 'not idempotent')
        phases = ['cold', 'hot'] + (['resume'] if pause_wall else []) + ['incremental', 'hot_after_append']
        calls = [c for c in run.calls if c['command'].endswith('-batch')]
        for phase, call in zip(phases, calls, strict=True):
            audit, = [h for m in call['processes'] if m['role'] == call['command'] for h in m['history']]
            histories.append(dict(phase=phase, command_wall=call['wall'], audit=audit))
        expected = [(1, 0), (0, 1)] + ([(0, 1)] if pause_wall else []) + [(4, 1), (0, 5)]
        check([(h['audit']['games_full'], h['audit']['games_hit']) for h in histories] == expected,
              'expected cold, hot, incremental and hot history')
    for i, pack in enumerate(packs):
        events = journal(root/f'work-{i}')
        if single:
            # f519927 records the actual PID in shard-started stderr only.
            launched = {r['position']: r['pid'] for c in run.calls for m in c['processes'] for r in m['starts']}
            for row in events:
                if row['event'] in ('started', 'completed'):
                    row['pid'] = launched[row['position']]
        rows.extend(events)
        dest = root/f'result-{i}'
        task = json.loads((Path(pack['output'])/'shard.json').read_bytes())['body']
        wrappers.append(dict(id=pack['shard_id'], created=task['created_at'], expires=task['expires_at'],
                             task_seal=pack['task_seal'], result_seal=remote[i]['result_seal']))
        payloads.append(dict(task=digest(Path(pack['output'])/'task.tar'), result=digest(dest/'result.tar')))
    home, = (auth/'training/rl-loop').glob('*/open/registration.json.gz')
    home = home.parents[1]
    desk = auth/'training/rl-loop-parallel'/home.name
    events = journal(desk)
    check([(r['kind'], r['position']) for r in events if r['event'] == 'published']
          == [(k, i) for i in range(1, 5) for k in ('game', 'forks')], 'duplicate or missing publication')
    report = dict(arm=name, workers=n, floors=dict(memory=1 << 30, worker=2 << 30, disk=5 << 30, inodes=1024),
                  export_wall=start-begin, remote_wall=returned-start, import_wall=end-returned,
                  export_to_authority_wall=end-begin, pause_wall=pause_wall, histories=histories,
                  remote_to_authority_wall=end-start, wrappers=wrappers, remote=remote, replays=replays,
                  remote_workers=audit_workers(rows, remote, n, split, True),
                  local_workers=audit_workers(events, replays, n, split, False),
                  content=dict(tars=payloads, **evidence(home, legacy)))
    save(root/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('engine', 'earlier', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--only-producer', choices=('earlier', 'current'), help='partial audit, never PASS')
    parser.add_argument('--only-arm', choices=[a[0] for a in ARMS[1:]],
                        help='partial audit against single, never PASS')
    args = parser.parse_args()
    engine, earlier, output = (p.resolve() for p in (args.engine, args.earlier, args.output))
    check(git(earlier, 'rev-parse', 'HEAD').decode().strip() == OLD, 'wrong earlier revision')
    check(not git(earlier, 'status', '--porcelain') and not git(ROOT, 'status', '--porcelain'), 'dirty producer')
    check(not any(output.is_relative_to(p) for p in (engine, earlier, ROOT)), 'use a new scratch output')
    sys.path.insert(0, str(engine))
    from tests.test_open_study import small
    from tests.loop_cases import siege_profile
    from training.loop import engines

    code = driver(ROOT).package()
    sheet = small(1)
    cell, = sheet['matrix']['cells']
    cell.update(limit_s=60, probes=[30])
    sheet['matrix']['rules'] = dict(max_unresolved=1., min_outcome_families=0,
                                   max_undecided=1., min_contrast_families=0)
    engines.checkout(engine, sheet['common']['engine'])
    check(code.coordinator.guard.cpu_slots() >= 5 and code.coordinator.guard.memory() >= 9 << 30
          and shutil.disk_usage(output.parent).free > 6 << 30, 'insufficient resources for 4 workers and floors')
    output.mkdir(mode=0o700)
    baseline(output/'base')
    (output/'sheets').mkdir()
    path = output/'sheets/open-study-unit.json'
    save(path, sheet)
    profile = output/'profile'
    profile.mkdir()
    siege_profile(profile)
    summary = {}
    save(output/'inputs.json', dict(base=BASE, earlier=OLD, head=git(ROOT, 'rev-parse', 'HEAD').decode().strip(),
                                    tree=git(ROOT, 'rev-parse', 'HEAD^{tree}').decode().strip(),
                                    engine=sheet['common']['engine'], sheet_sha256=digest(path),
                                    only_producer=args.only_producer, only_arm=args.only_arm))
    for role, producer in [('earlier', earlier), ('current', ROOT)]:
        if args.only_producer and args.only_producer != role:
            continue
        legacy = role == 'earlier'
        label = '52e5426e' if legacy else 'current'
        root = output/label
        root.mkdir()
        setup = Run(root/'setup', engine, producer, ROOT, path, profile)
        template = root/'template'
        for action in [('freeze',), ('collect', '--part', cell['name']),
                       ('replay', '--part', cell['name'], '--branches'), ('freeze', '--part', 'formal'),
                       ('collect', '--part', 'formal', '--split', 'dev', '--upto', 1),
                       ('replay', '--part', 'formal', '--split', 'dev', '--upto', 1, '--branches')]:
            setup.call('original', *action, '--data-root', template)
        summary[label] = {}
        for name, workers, flag in ARMS:
            if args.only_arm and name not in ('single', args.only_arm):
                continue
            run = Run(root/name, engine, producer, output/'base' if name == 'single' else ROOT, path, profile)
            report = trial(run, template, name, workers, flag, legacy)
            if name == 'single':
                expected = report['content']
            check(report['content'] == expected, f'{label} {name} byte or payment mismatch')
            summary[label][name] = {k: v for k, v in report.items() if k.endswith('_wall')}
            save(output/'timings.json', summary)
            print(label, name, summary[label][name], flush=True)
    print('PARTIAL' if args.only_producer or args.only_arm else 'PASS', output)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--host']:
        sys.exit(host(*sys.argv[2:]))
    main()
