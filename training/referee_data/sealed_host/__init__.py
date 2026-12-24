"""Record the referee's own sealed games on the trusted host, under a permit that a person approved.

The study registry can only authorize recordings that exist, because its receipt names their digests.
Recording therefore needs an earlier, separate statement: a permit. It binds one published selection,
one frozen sealed schedule and one host root, and it opens nothing. After the last game the ordinary
path continues unchanged: mapping, sealed-request, authorize, export, final. A permit never replaces
the receipt, and no code here writes a receipt or approves its own permit.

The host reports tasks, places, digests and states. Never a result, a length, a size or a duration.

This folder is outside the files that name a package producer, so it changes no cache, package or model.
Like the registry it is bookkeeping for honest hosts. Whoever rewrites the registry, the root and the
recordings together is not stopped by it.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from secrets import token_hex
import shutil
import subprocess
import sys
import time

from training.loop import archive, study
from training.loop.protocol import digest, encode, fingerprint, load, require
from training.loop.sim_evidence import PROJECT, Refused, _under, need

from .. import batches, collection, registry as studies, replay, schema, tasks

ROOT, PERMIT, GAME = 'aoe2.referee.sealed-host.v1', 'aoe2.referee.sealed-permit.v1', 'aoe2.referee.sealed-game.v1'
HEAD, RECORDING, DONE = 'host.json', 'recording.json.gz', 'game.json'
PERMIT_KEYS = frozenset((
    'schema', 'registry', 'synthetic', 'study', 'selection', 'selected', 'package', 'proof', 'salt', 'schedule',
    'version', 'engine', 'pool', 'settings', 'tasks', 'host', 'root', 'approval'))
STATES = ('recorded', 'pending', 'interrupted', 'failed', 'damaged')
MB = 1024*1024


# --- the frozen schedule, from metadata only ---

class Schedule:
    """One frozen study and its sealed schedule. Opens the protocol and lists claimed openings, nothing else."""
    def __init__(self, home, plan):
        self.home, self.plan = Path(home).resolve(), plan
        self.frozen = collection.Frozen.open(self.home)
        collection.check_sealed_schedule(plan, self.frozen)
        need(collection._reserved(self.home).isdisjoint(plan['seeds']), 'sealed_opening_claimed_by_another_study', 'BLOCKED')
        self.id, self.rows = digest(plan), tasks.scheduled(plan)
        # The whole pool is built again to compare its identity, so every entry must need no outside program.
        need(all(e['controller']['kind'] in replay.BUILTIN and 'bottom' not in e['controller']
                 for e in self.frozen.entries.values()), 'controller_binding_required', 'BLOCKED')
        # A plan that can never be fitted has no selection to judge. Only such a plan may be used for a rehearsal.
        self.rehearsal = self.frozen.plan.get('purpose') == study.PILOT

    def wanted(self, task, synthetic):
        expected = self.rows[task]['expected']
        return dict(expected, source='synthetic') if synthetic else expected


def preview(home, plan):
    """What would be recorded and with which settings. Reads no recording and writes nothing."""
    s = Schedule(home, plan)
    frozen, profile = s.frozen, schema.PROFILES[s.frozen.version]
    configs = {digest(r['expected']['config']): r['expected']['config'] for r in s.rows.values()}
    return dict(
        status='PREVIEW', study=frozen.id, schedule=s.id, rehearsal_only=s.rehearsal, version=frozen.version,
        engine=dict(profile.engine, build=frozen.engine), pool=frozen.pool, rules=frozen.rules, book=frozen.book,
        period=frozen.plan['settings']['period'], games=len(s.rows), families=len(plan['families']),
        controllers=plan['controllers'], configurations=list(configs.values()),
        jobs=[dict(task=k, family=r['job']['family'], seed=r['job']['seed'], case=r['job']['case']['name'],
                   reverse=r['job']['reverse'], seat=r['job']['seat'], actors=r['job']['actors'])
              for k, r in s.rows.items()])


def authored(s):
    """The rules and openings as the open games really started from them, as text.

    The protocol keeps them with sorted keys, but the engine gives the order of some of them a meaning.
    Only a recording has the original order. The first open game of every recorded partition must agree.
    """
    frozen, found = s.frozen, {}
    if all(frozen.body[k] is None for k in ('rules', 'book')):
        return json.dumps(dict(rules=None, book=None))      # the engine's own, in its own order
    for identity, job in frozen.planned():
        path = s.home/'reference'/identity['split']/'games'/identity['key']/'evidence.json.gz'
        if identity['split'] in found or collection.outside(job['case']) or not path.is_file():
            continue
        body = archive.read(path)['snapshot']['body']
        tasks.check(body, frozen.expected(job))
        spec = json.loads(body['specification'])
        found[identity['split']] = json.dumps({k: None if frozen.body[k] is None else spec[k] for k in ('rules', 'book')})
    need(found, 'no_open_recording_shows_the_settings', 'BLOCKED')
    need(len(set(found.values())) == 1, 'open_games_started_from_different_settings', 'MISMATCH')
    return next(iter(found.values()))


# --- the host root ---

def create_root(root):
    """A new empty root. An existing folder is never adopted."""
    root = Path(root).resolve()
    root.mkdir(parents=True)
    require(studies.publish(root/HEAD, dict(schema=ROOT, id=token_hex(32), root=str(root))), 'root already exists')
    return Host(root)


class Host:
    """The persistent folder of the sealed recordings. It knows its own location."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        need((self.root/HEAD).is_file(), 'no_sealed_host_root', 'BLOCKED')
        try:
            head = load(self.root/HEAD)
            known = set(head) == {'schema', 'id', 'root'} and head['schema'] == ROOT and fingerprint(head['id'])
        except batches.DAMAGE:
            known = False
        need(known, 'unknown_sealed_host_root', 'BLOCKED')
        need(head['root'] == str(self.root), 'sealed_host_root_copied_or_moved', 'BLOCKED')
        self.id = head['id']

    def folder(self, task):
        return self.root/'games'/task

    def apart(self, *others):
        """No folder that ordinary work lists or replaces may hold the root, or lie inside it."""
        for other in (Path(o).resolve() for o in others):
            need(not _under(self.root, other) and not _under(other, self.root), 'sealed_host_root_not_separate')

    @contextmanager
    def alone(self):
        """One recording process per root. The system frees the lock when a process dies."""
        import fcntl
        with (self.root/'.lock').open('a') as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Refused('another_recording_process_is_running', 'BLOCKED') from None
            yield

    def bytes(self):
        return sum(p.stat().st_size for p in (self.root/'games').rglob('*') if p.is_file())

    def state(self, task, wanted, permit):
        """(state, what the mapping needs or None, why). The reason names a setting or a file, never a result."""
        folder = self.folder(task)
        if not folder.is_dir():
            return 'pending', None, None
        if not (folder/DONE).exists():
            tried = len(list(folder.glob('attempt-*.json')))
            if tried and (folder/f'failed-{tried:04}.json').exists():
                return 'failed', None, None
            return ('interrupted' if tried else 'pending'), None, None
        try:
            done = load(folder/DONE)
            require(set(done) == {'schema', 'permit', 'task', 'sha256', 'identity'} and done['schema'] == GAME
                    and (done['permit'], done['task']) == (permit, task), 'record of another task or permit')
            return 'recorded', dict(recording=str(folder/RECORDING), **_declared(folder/RECORDING, done['sha256'], wanted,
                                                                               done['identity'])), None
        except Refused as exc:
            return 'damaged', None, exc.reason
        except batches.DAMAGE as exc:
            return 'damaged', None, str(exc)[:200] if type(exc) is ValueError else type(exc).__name__

    def survey(self, s, permit, synthetic):
        """{task: state row} in schedule order. A folder that no task explains stops everything."""
        games = self.root/'games'
        extra = {p.name for p in games.iterdir()}-set(s.rows) if games.is_dir() else ()
        need(not extra, 'unplanned_games_in_the_sealed_host_root', 'MISMATCH')
        out = {}
        for task in s.rows:
            state, item, reason = self.state(task, s.wanted(task, synthetic), permit)
            out[task] = dict(task=task, state=state, reason=reason, item=item)
        shas = [r['item']['sha256'] for r in out.values() if r['item']]
        need(len(set(shas)) == len(shas), 'one_recording_under_two_tasks', 'MISMATCH')
        return out


def _declared(path, sha256, wanted, identity):
    """What tasks.declaration says about the stored file, once it is whole and exactly the wanted game."""
    snapshot = replay.load(path, sha256)
    tasks.check(snapshot['body'], wanted)
    found = tasks.declaration(snapshot)
    require(found == dict(sha256=sha256, identity=identity) and identity == digest(wanted), 'another recorded identity')
    return found


# --- the permit ---

def _selected(s, run):
    """The published selection of a formal study, read again from its files. A rehearsal has only a stand-in."""
    if run is None:
        need(s.rehearsal, 'rehearsal_needs_a_pilot_plan')
        mark = digest(['public rehearsal, no model', s.id])
        return dict(study=mark, selection=mark, selected='rehearsal', package=mark,
                    proof=dict(study=s.frozen.id, collection=mark, schedule=s.id))
    need(not s.rehearsal and not run.manifest.synthetic, 'formal_selection_needs_a_formal_plan', 'BLOCKED')
    try:
        chosen = run._selection()
    except OSError as exc:
        raise Refused('no_frozen_selection', 'BLOCKED') from exc
    need(chosen['gate']['eligible'] is True, 'selection_failed_on_dev', 'BLOCKED')
    need(run.proof and (run.proof['study'], run.proof['schedule']) == (s.frozen.id, s.id),
         'selection_of_another_study_or_schedule', 'MISMATCH')
    return dict(study=run.id, selection=digest(chosen), selected=chosen['selected'], package=run.manifest.id, proof=run.proof)


def _claims(s, host):
    # Openings are claimed without the salt: a seed is the same map in every study.
    return {('sealed-schedule', s.id), ('sealed-host', host.id), *(('sealed-opening', f) for f in s.plan['families'])}


def _permit_path(registry, holder):
    return registry.root/'sealed-permits'/f'{holder}.json'


def _body(s, registry, host, run, approval, settings):
    frozen = s.frozen
    return dict(_selected(s, run), schema=PERMIT, registry=registry.id, synthetic=run is None, salt=frozen.salt, schedule=s.id,
                version=frozen.version, engine=frozen.engine, pool=frozen.pool, settings=digest(settings),
                tasks=sorted(s.rows), host=host.id, root=str(host.root), approval=approval)


def _separate(host, s, registry, run, *more):
    host.apart(s.home.parent, registry.root, *([] if run is None else (run.out, run.package.parent)), *more)


def approve(home, plan, *, registry, root, run, approval, confirm=None):
    """Publish the permit that a person approved by repeating its digest. Without the digest, only show it.

    run is the opened model study whose comparison is published, or None for a public rehearsal.
    approval says where the person's decision is written down. Nothing here can check that it was a person.
    """
    s, registry, host = Schedule(home, plan), studies.Registry(registry), Host(root)
    need(type(approval) is str and approval.strip(), 'name_the_written_approval')
    _separate(host, s, registry, run)
    if run is not None:
        need(run.registry().id == registry.id, 'another_study_registry', 'MISMATCH')
        need(run.collection and not run.collection['holds'], 'collection_held', 'BLOCKED')
    body = _body(s, registry, host, run, approval.strip(), authored(s))
    holder = digest(body)
    shown = dict(permit=holder, body={k: v for k, v in body.items() if k != 'tasks'}, games=len(s.rows))
    if confirm is None:
        return dict(status='APPROVAL_NEEDED', **shown)
    need(confirm == holder, 'approved_another_permit', 'MISMATCH')
    if not _permit_path(registry, holder).exists():
        need(not (host.root/'games').exists(), 'sealed_host_root_already_used', 'BLOCKED')
        need(not any(registry._claim_path('family', s.frozen.salt+'\0'+f).exists() for f in plan['families']),
             'sealed_games_already_authorized', 'BLOCKED')
    registry._claim(_claims(s, host), holder)
    require(studies.publish(_permit_path(registry, holder), body), 'damaged permit')
    return dict(status='APPROVED', **shown)


def permitted(s, registry, host):
    """(digest, body) of the permit that the registry really holds for this schedule and this root."""
    try:
        path = registry._claim_path('sealed-schedule', s.id)
        need(path.is_file(), 'no_recording_permit', 'BLOCKED')
        holder = load(path)['holder']
        need(fingerprint(holder) and _permit_path(registry, holder).is_file(), 'no_recording_permit', 'BLOCKED')
        body = load(_permit_path(registry, holder))
        need(type(body) is dict and body.get('schema') == PERMIT and set(body) == PERMIT_KEYS,
             'older_or_unknown_permit', 'BLOCKED')
        need(digest(body) == holder and body['registry'] == registry.id, 'damaged_permit', 'BLOCKED')
        need((body['host'], body['root']) == (host.id, str(host.root)), 'permit_for_another_host_root', 'BLOCKED')
        for kind, value in _claims(s, host):
            claim = registry._claim_path(kind, value)
            need(claim.is_file() and load(claim)['holder'] == holder, 'damaged_permit', 'BLOCKED')
    except Refused:
        raise
    except batches.DAMAGE as exc:
        raise Refused('damaged_permit', 'BLOCKED') from exc
    found = dict(schedule=s.id, salt=s.frozen.salt, version=s.frozen.version, engine=s.frozen.engine, pool=s.frozen.pool,
                 tasks=sorted(s.rows))
    need(all(body[k] == v for k, v in found.items()) and body['synthetic'] is s.rehearsal, 'permit_of_another_plan', 'MISMATCH')
    return holder, body


# --- recording ---

BOOT = ('import sys; engine, bot = sys.argv[1:3]; sys.path[:0] = [engine, bot]; '
        'from training.referee_data import sealed_host; sealed_host._worker()')


def _play(job):
    """Inside the isolated worker: the one natural game of this task, without probes, forks or training rows."""
    from training.loop import games
    from training.loop.pool import Pool
    need(replay.identities(job['version']) == job['engine'], 'another_build', 'MISMATCH')
    pool = Pool(job['entries'])
    need(pool.engine == job['engine'] and pool.identity == job['pool'], 'another_pool', 'MISMATCH')
    settings = json.loads(job['settings'])
    result = games.play(pool, job['job'], period=job['period'], book=settings['book'], rules=settings['rules'],
                        source=job['source'])
    # The file is the sealed snapshot itself. An existing one is kept, and only equal content is accepted.
    snapshot = result['evidence']['snapshot']
    require(archive.write(job['recording'], snapshot['body']) == snapshot['sha256'], 'snapshot changed')
    return tasks.declaration(snapshot)


def _worker():
    job = json.load(sys.stdin)
    try:
        if job['task'] == 'play':
            reply = dict(ok=_play(job))
        else:
            from . import qa
            reply = dict(ok=qa.work(job))
    except Refused as exc:
        reply = dict(refused=[exc.reason, exc.status])
    sys.stdout.write(json.dumps(reply, ensure_ascii=True, allow_nan=False))


def isolated(engine, job, *, timeout, version):
    """As replay.isolated, whose worker knows only its own jobs."""
    root = replay.checkout(engine, version)
    done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', BOOT, str(root), str(PROJECT)], cwd=root,
                          input=encode(dict(job, version=version)), capture_output=True, timeout=timeout, check=False)
    if done.returncode:
        raise Refused('worker_failed: '+done.stderr.decode('utf8', 'replace')[-1500:], 'BLOCKED')
    reply = json.loads(done.stdout)
    if 'refused' in reply:
        raise Refused(*reply['refused'])
    replay.checkout(root, version)
    return reply['ok']


def _record(s, host, task, *, engine, settings, permit, synthetic, timeout):
    """One attempt at one task. Returns None, or the kind of failure. Its details stay in the root."""
    folder, wanted = host.folder(task), s.wanted(task, synthetic)
    n = 1+len(list(folder.glob('attempt-*.json')))
    require(studies.publish(folder/f'attempt-{n:04}.json', dict(permit=permit, task=task, number=n)), 'attempt already exists')
    frozen = s.frozen
    try:
        reply = isolated(engine, dict(
            task='play', job=s.rows[task]['job'], entries=frozen.entries, pool=frozen.pool, engine=frozen.engine,
            period=frozen.plan['settings']['period'], settings=settings, source=wanted['source'],
            recording=str(folder/RECORDING)), timeout=timeout, version=frozen.version)
        # Read again here: the digests come from the stored file and not from the schedule or the worker.
        found = _declared(folder/RECORDING, reply['sha256'], wanted, reply['identity'])
        require(studies.publish(folder/DONE, dict(schema=GAME, permit=permit, task=task, **found)), 'another record exists')
        return None
    except subprocess.TimeoutExpired:
        kind, reason = 'host-timeout', f'the worker did not finish in {timeout} seconds, the game has no result'
    except Refused as exc:
        kind, reason = 'refused', exc.reason
    except (*batches.DAMAGE, subprocess.SubprocessError) as exc:
        kind, reason = 'error', f'{type(exc).__name__}: {exc}'
    require(studies.publish(folder/f'failed-{n:04}.json', dict(permit=permit, task=task, number=n, kind=kind,
                                                              reason=reason[:2000])), 'attempt already ended')
    return kind


def _report(s, host, registry, permit, body, rows, **more):
    """Everything an operator may see before the final evaluation."""
    receipts, seen = set(), set()
    for task, row in rows.items():
        if row['item'] and row['item']['sha256'] not in seen:
            try:
                receipt = registry.issued([[s.rows[task]['job']['family'], row['item']['sha256']]])
            except studies.Older:
                receipts.add('older')
                continue
            receipts.add('none' if receipt is None else
                         'this-selection' if receipt['selection'] == body['selection'] else 'another-selection')
            if receipt is not None:
                seen |= {r for _, r in receipt['games']}
    counts = {k: sum(r['state'] == k for r in rows.values()) for k in STATES}
    return dict(status='COMPLETE' if counts['recorded'] == len(rows) else 'INCOMPLETE', permit=permit, schedule=s.id,
                synthetic=body['synthetic'], planned=len(rows), counts=counts, receipts=sorted(receipts),
                problems=[{k: r[k] for k in ('task', 'state', 'reason')} for r in rows.values()
                          if r['state'] in ('interrupted', 'failed', 'damaged')], **more)


def _opened(home, plan, registry, root):
    s, registry, host = Schedule(home, plan), studies.Registry(registry), Host(root)
    return s, registry, host, *permitted(s, registry, host)


def status(home, plan, *, registry, root):
    """Reads the root and the registry. Starts nothing."""
    s, registry, host, permit, body = _opened(home, plan, registry, root)
    return _report(s, host, registry, permit, body, host.survey(s, permit, body['synthetic']))


def record(home, plan, *, registry, root, run, engine, limit, max_seconds, timeout=7200, min_free=4096*MB, max_bytes=None,
           retry=False, progress=None):
    """Play the next `limit` tasks in schedule order. Finished tasks are checked and never played again.

    A game starts only if its whole timeout still fits into max_seconds. The first failure ends the batch.
    """
    need(all(type(n) is int and n > 0 for n in (limit, max_seconds, timeout, min_free))
         and (max_bytes is None or type(max_bytes) is int and max_bytes > 0), 'invalid_budget')
    need(max_seconds >= timeout, 'time_budget_below_one_game')
    began = time.monotonic()
    s, registry, host, permit, body = _opened(home, plan, registry, root)
    _separate(host, s, registry, run, engine)
    # The selection is read again from its models now, not remembered from the approval.
    need(body['synthetic'] is (run is None), 'permit_of_another_plan', 'MISMATCH')
    need(all(body[k] == v for k, v in _selected(s, run).items()), 'permit_of_another_selection', 'MISMATCH')
    new, stopped = [], None
    with host.alone():
        rows = host.survey(s, permit, body['synthetic'])
        need(not any(r['state'] == 'damaged' for r in rows.values()), 'sealed_recording_damaged', 'MISMATCH')
        reused = sum(r['state'] == 'recorded' for r in rows.values())
        todo = [t for t, r in rows.items() if r['state'] in ('pending', 'interrupted') or retry and r['state'] == 'failed']
        if todo:
            settings = authored(s)
            need(digest(settings) == body['settings'], 'settings_changed_since_the_permit', 'MISMATCH')
            collection._check_engine(engine, s.frozen, [r['job'] for r in s.rows.values()], timeout)
        for task in todo[:limit]:
            if time.monotonic()-began+timeout > max_seconds:
                stopped = 'time-budget'
            elif shutil.disk_usage(host.root).free < min_free or max_bytes is not None and host.bytes() >= max_bytes:
                stopped = 'disk-budget'
            else:
                failure = _record(s, host, task, engine=engine, settings=settings, permit=permit, synthetic=body['synthetic'],
                                  timeout=timeout)
                stopped = failure and f'failed/{failure}'
            if stopped:
                break
            new.append(task)
            if progress is not None:
                progress(dict(task=task, state='recorded', done=len(new), batch=min(limit, len(todo))))
        rows = host.survey(s, permit, body['synthetic'])
    return _report(s, host, registry, permit, body, rows, stopped=stopped, reused=reused,
                   recorded=[dict(task=t, **rows[t]['item']) for t in new if rows[t]['item']])


def mapping(home, plan, *, registry, root):
    """{task: {recording, sha256, identity}} for the existing sealed-request. Only for the whole schedule."""
    s, registry, host, permit, body = _opened(home, plan, registry, root)
    rows = host.survey(s, permit, body['synthetic'])
    need(all(r['state'] == 'recorded' for r in rows.values()), 'sealed_schedule_incomplete', 'BLOCKED')
    return {t: r['item'] for t, r in rows.items()}
