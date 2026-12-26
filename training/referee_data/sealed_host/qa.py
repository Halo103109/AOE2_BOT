"""A public rehearsal of the sealed host on the real engine. Run it on Dot only.

A tiny public study is frozen and its first training opening is played by the ordinary reference stage.
Its sealed schedule is then recorded as source 'synthetic' under a throwaway registry and a stand-in
selection. Neither the plan, the source nor the selection can pass for a formal one, so nothing made
here can enter a sealed request. Four-minute games end on the clock and supervise nothing.

One host is really killed while its worker lives. Only processes started here are ever signalled.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import signal
import sys
import time

from training.loop import study
from training.loop.protocol import digest, encode, require

from .. import collection, pilot, registry as studies, replay, tasks

NAME = dict(name='referee-host-qa', salt='referee-host-qa-v1', first_seed=10200, known=['pressure'], purpose=study.PILOT)
# Every field the host may print about a run. A new one has to be added here on purpose.
FIELDS = frozenset(('status', 'permit', 'schedule', 'synthetic', 'planned', 'counts', 'receipts', 'problems', 'stopped',
                    'reused', 'recorded', 'pending', 'interrupted', 'failed', 'damaged', 'task', 'state', 'reason',
                    'recording', 'sha256', 'identity'))
_watched, _seen = [], []


def plan(version):
    return dict(pilot.plan('single' if version == 'v1' else 'joint', version=version), **NAME)


# --- worker, inside the isolated process ---

def work(job):
    if job['task'] == 'rehearsal':
        return _study(Path(job['folder']), replay.identities(job['version']), job['version'])
    require(job['task'] == 'replay', 'unknown job')
    build = replay.identities(job['version'])
    for item in job['items']:
        replay.extract(replay.load(item['recording'], item['sha256']), family=item['family'], salt=job['salt'],
                       engine=build, fixture=True)
    return len(job['items'])


def _study(folder, build, version):
    """Freeze the public study and play its first training opening, with both mirrors."""
    from training.loop.experiment import Experiment
    frozen = study.Study(plan(version), **({} if version == 'v1' else pilot.written_out()))
    require(frozen.engine == build, 'the study runs on another build')
    run = Experiment(frozen, folder)
    return dict(home=str(run.home), games=len(run.preview()['games']))


# --- parent ---

def _worker_of(host):
    """A handle of the worker that this host process, our own child, runs right now, or None. Needs Linux."""
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            pid = int(stat.parent.name)
            handle = os.pidfd_open(pid)
        except OSError:
            continue
        try:        # with the handle open, what is read here belongs to the very process that is signalled
            mine = int(stat.read_text().rpartition(')')[2].split()[1]) == host
            if mine and b'sealed_host._worker(' in (stat.parent/'cmdline').read_bytes():
                return handle
        except (OSError, ValueError, IndexError):
            pass
        os.close(handle)
    return None


def _gone(handle, seconds):
    return bool(select.select([handle], [], [], seconds)[0])


def crash(folder, play, *, wait=120):
    """Kill the host of the next game, and only it, while its worker lives.

    folder is where that game goes and play records one game. The worker is held still for a moment, so that
    a second host surely meets it. Returns what was seen: the exit of the host, whether its worker was alive
    after it, what the second host was told, how many attempts there were then, and whether the worker ended.
    """
    host = os.fork()
    if not host:
        try:
            play()
        finally:
            os._exit(0)
    worker, end, code = None, time.monotonic()+wait, None
    try:
        # The attempt is written just before the worker of the game starts, and after every other worker.
        while worker is None:
            done, state = os.waitpid(host, os.WNOHANG)
            code = os.waitstatus_to_exitcode(state) if done else None
            require(code is None and time.monotonic() < end, 'no worker of the game was found')
            worker = _worker_of(host) if (folder/'attempt-0001.json').exists() else None
            time.sleep(.005)
        signal.pidfd_send_signal(worker, signal.SIGSTOP)
        os.kill(host, signal.SIGKILL)
        code = os.waitstatus_to_exitcode(os.waitpid(host, 0)[1])
        alive, told = not _gone(worker, 0), None
        try:
            play()
        except ValueError as exc:
            told = str(exc)
        tried = len(list(folder.glob('attempt-*.json')))
        signal.pidfd_send_signal(worker, signal.SIGCONT)
        return dict(exit=code, alive=alive, told=told, attempts=tried, ended=_gone(worker, 30))
    finally:        # whatever went wrong above, neither of our own two processes stays behind
        if code is None:
            os.kill(host, signal.SIGKILL)
            os.waitpid(host, 0)
        if worker is not None:
            if not _gone(worker, 0):
                signal.pidfd_send_signal(worker, signal.SIGKILL)
            os.close(worker)


def _hook(event, args):
    if _watched and event in ('open', 'os.listdir', 'os.scandir') and isinstance(args[0], (str, bytes, Path)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).absolute()
        if any(path == w or w in path.parents for w in _watched):
            _seen.append(str(path))


class Untouched:
    """Collects every open and every listing below a folder, by this process and whichever library asks."""
    installed = False

    def __init__(self, folder):
        self.folder = Path(folder).absolute()

    def __enter__(self):
        if not Untouched.installed:
            sys.addaudithook(_hook)     # cannot be removed, idle outside a with block
            Untouched.installed = True
        _watched[:], _seen[:] = [self.folder], []
        self.touched = _seen
        return self

    def __exit__(self, *exc):
        self.touched = list(_seen)
        _watched.clear()


def ordinary(home):
    """The read-only work on open games that must never notice a sealed root."""
    from .. import joint
    collection.audit(home)
    joint.report(home)
    collection.plan_sealed(home, pilot.FAMILIES)


def quiet(report):
    """Only registered fields, so no result, length or size."""
    if isinstance(report, dict):
        return all(k in FIELDS and quiet(v) for k, v in report.items())
    return all(map(quiet, report)) if isinstance(report, (list, tuple)) else True


def run(engine, output, *, version='v1', timeout=7200, progress=None):
    """{status, checks}. PASSED only if every check holds."""
    from . import approve, create_root, isolated, mapping, preview, record, status
    engine, output = Path(engine).absolute(), Path(output).absolute()
    require(not output.exists(), 'the output already exists')
    output.mkdir(parents=True)
    made, report = isolated(engine, dict(task='rehearsal', folder=str(output/'study')), timeout=timeout,
                            version=version), pilot.Report()
    home, check = Path(made['home']), report.check
    sealed = collection.plan_sealed(home, pilot.FAMILIES)
    collection.save(output/'sealed-schedule.json', sealed)
    host, book = create_root(output/'host'), studies.create(output/'registry')
    places = dict(registry=book.root, root=host.root)
    budget = dict(run=None, engine=engine, timeout=timeout, max_seconds=timeout*(1+len(sealed['jobs'])), min_free=1,
                  progress=progress)

    def play(limit):
        return record(home, sealed, limit=limit, **places, **budget)
    shown = preview(home, sealed)
    check('the preview names every planned game and starts none', len(shown['jobs']) == sealed['games'] == 4
          and shown['rehearsal_only'] and not (host.root/'games').exists())
    report.refused('no game without a permit', 'no_recording_permit', lambda: play(1))
    ask = dict(places, run=None, approval='public rehearsal, not an approval of sealed games')
    wanted = approve(home, sealed, **ask)
    check('showing a permit publishes nothing', wanted['status'] == 'APPROVAL_NEEDED' and not (book.root/'claims').exists())
    report.refused('another digest approves nothing', 'approved_another_permit',
                   lambda: approve(home, sealed, confirm='0'*64, **ask))
    approve(home, sealed, confirm=wanted['permit'], **ask)
    first = play(1)
    check('a batch of one records one game', (first['status'], first['counts']['recorded'], first['stopped'])
          == ('INCOMPLETE', 1, None), first['problems'])
    report.refused('no mapping of an unfinished schedule', 'sealed_schedule_incomplete',
                   lambda: mapping(home, sealed, **places))
    task = first['recorded'][0]['task']
    # As after a crash between the recording and its record: the same game is played again and must be equal.
    (host.folder(task)/'game.json').rename(output/'record-before.json')
    again = play(1)
    check('the engine repeats an interrupted game exactly', again['recorded'] == first['recorded'], again['problems'])
    kept, second = pilot._tree(host.folder(task)), next(t for t in tasks.scheduled(sealed) if t != task)
    seen = crash(host.folder(second), lambda: play(1))
    check('a killed host leaves its worker, and no second host starts beside it', (
        seen['exit'], seen['alive'], seen['told'], seen['attempts'])
        == (-9, True, 'another_recording_process_is_running', 1), seen)
    check('the worker of a killed host ends itself', seen['ended'], seen)
    lost = status(home, sealed, **places)
    check('a killed host loses only the game it was at', {k: n for k, n in lost['counts'].items() if n}
          == dict(recorded=1, interrupted=1, pending=2) and pilot._tree(host.folder(task)) == kept, lost['problems'])
    rest = play(len(sealed['jobs']))
    check('the rest of the schedule is recorded, finished games are kept', (
        rest['status'], rest['reused'], len(rest['recorded'])) == ('COMPLETE', 1, 3), rest['problems'])
    check('every game was tried as often as it was started', [
        len(list(host.folder(t).glob('attempt-*.json'))) for t in tasks.scheduled(sealed)] == [2, 2, 1, 1])
    before = pilot._tree(host.root/'games')
    idle = play(1)
    check('a finished schedule plays nothing', (idle['status'], idle['recorded'], idle['reused']) == ('COMPLETE', [], 4)
          and pilot._tree(host.root/'games') == before)
    given = mapping(home, sealed, **places)
    rows = tasks.scheduled(sealed)
    check('every recording is exactly its own task', {k: v['identity'] for k, v in given.items()}
          == {k: digest(dict(r['expected'], source='synthetic')) for k, r in rows.items()})
    (output/'mapping.json').write_bytes(encode(given)+b'\n')
    report.refused('rehearsed games never enter a sealed request', 'sealed_identity_mismatch',
                   lambda: collection.sealed_request(home, sealed, json.loads((output/'mapping.json').read_bytes()), book.id))
    replayed = isolated(engine, dict(task='replay', salt=sealed['salt'], items=[
        dict(v, family=rows[k]['job']['family']) for k, v in given.items()]), timeout=timeout, version=version)
    check('the strict replay accepts every recording', replayed == 4)
    with Untouched(host.root) as watch:
        ordinary(home)
    check('ordinary work never opens or lists the sealed root', not watch.touched, watch.touched)
    check('no report tells a result, a length or a size', all(map(quiet, (first, again, rest, idle, *given.values()))))
    path = Path(given[task]['recording'])
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole)//2])
    hurt = status(home, sealed, **places)
    check('a truncated recording is found', hurt['counts']['damaged'] == 1, hurt['problems'])
    report.refused('a damaged root records nothing more', 'sealed_recording_damaged', lambda: play(1))
    path.write_bytes(whole)
    check('nothing was authorized or exported', not (book.root/'receipts').exists())
    ok = all(c['ok'] for c in report.checks)
    result = dict(status='PASSED' if ok else 'FAILED', version=version, build=collection.Frozen.open(home).engine,
                  public_rehearsal=True, open_games=made['games'], checks=report.checks)
    collection.save(output/'report.json', result)
    return result
