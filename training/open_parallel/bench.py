"""The same few public games with the original one-process command and with several workers.

Both arms start from nothing in data roots of their own, and both keep everything they recorded. The
report passes only if the two study folders are equal byte by byte. The speed is reported, not judged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import coordinator, guard, ledger, report, source

SCHEMA = 'ab.loop.parallel-bench.v1'


def _call(command, cwd, log):
    """Run one command to its end. Returns its last line and what it used, children included."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **dict.fromkeys(guard.THREADS, '1'))
    begun = time.monotonic()
    with open(log, 'wb') as err:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=err, text=True)
        lines = process.stdout.read().splitlines()
        _, status, used = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
    source.require(process.returncode == 0, f'{" ".join(map(str, command[:6]))} failed, see {log}')
    return json.loads(lines[-1]), dict(seconds=round(time.monotonic()-begun, 3), peak=used.ru_maxrss*1024,
                                       processor_seconds=round(used.ru_utime+used.ru_stime, 3))


def run(producer, plan, *, engine, profile, output, games=4, workers=2, limits=(), original=None, launch=None,
        say=None, branch_parallel=False):
    """limits are further options of the parallel command. original and launch replace the commands in tests."""
    say, output = say or (lambda row: None), Path(output).resolve()
    min_games = 1 if branch_parallel else 2
    source.require(type(games) is int and games >= min_games and workers >= 2,
                   f'need at least {min_games} game(s) and two workers')
    source.pilot_plan(producer, plan)               # before either arm plays anything
    output.mkdir(parents=True)                      # never into an existing folder
    plan, engine, profile = (str(Path(p).resolve()) for p in (plan, engine, profile))
    shared = ['--plan', plan, '--engine', engine, '--profile', profile]
    pilot = original or [sys.executable, '-B', '-m', 'tools.loop_reference_pilot']
    mine = launch or [sys.executable, '-B', str(coordinator.TOOL)]
    arms, homes = {}, {}
    for arm in ('original', 'parallel'):
        root = output/arm
        root.mkdir()
        rows = {}
        for stage in ('freeze', 'collect', 'replay'):
            more = [] if stage == 'freeze' else ['--upto', str(games)]
            more += ['--branches'] if stage == 'replay' else []
            command = [*pilot, stage, *shared, '--data-root', str(root), *more]
            if arm == 'parallel' and stage != 'freeze':
                extra = ['--branch-parallel'] if branch_parallel else []
                command = [*mine, stage, '--producer', str(producer.root), *shared, '--data-root', str(root), *more,
                           '--workers', str(workers), *extra, *limits]
            say(dict(stage=stage, arm=arm))
            found, used = _call(command, producer.root, root/f'{stage}.log')
            rows[stage] = dict(used, **({'parallel': found['parallel']} if 'parallel' in found else {}))
            homes[arm] = found['home'] if 'home' in found else homes[arm]
        arms[arm] = rows
    same = report.compare(producer.archive, homes['original'], homes['parallel'])
    together = max(arms['parallel'][s]['parallel']['peak']['workers'] for s in ('collect', 'replay'))
    branch_together = max(arms['parallel'][s]['parallel']['peak'].get('branch_workers', 0) for s in ('collect', 'replay'))
    degraded = any(arms['parallel'][s]['parallel'].get('degraded', False) for s in ('collect', 'replay'))
    done = same['games'] == games and same['proofs'] == games and together >= 2
    if branch_parallel and same['forks'] >= 2:
        done = done and branch_together >= 2
    found = dict(schema=SCHEMA, status='PASS' if same['identical'] and done else 'FAIL', plan=plan, games=games,
                 workers=workers, requested_workers=workers, workers_seen=together, observed_workers=together,
                 branch_parallel=bool(branch_parallel), observed_branch_workers=branch_together,
                 degraded=degraded, producer=producer.describe(), cpus=guard.cpus(), homes=homes,
                 comparison=same, arms=arms, speedup={s: round(arms['original'][s]['seconds']/arms['parallel'][s]['seconds'], 3)
                                                     for s in ('collect', 'replay')},
                 note='public qualification of the scheduler, never training data')
    ledger.dump(output/'bench.json', found)
    return found
