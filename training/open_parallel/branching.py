"""Branch-level parallel execution, verification and deterministic aggregation.

Reuses the producer's own setup, restoration, rollout, payment comparison and official replay
contracts without modifying `training/loop/` or changing any frozen study identity.

Isolation and security boundary:
- Every parent pass and every individual Q branch runs in its own OS process with single-threaded
  compute, fenced writes strictly inside its own run directory, and PR_SET_PDEATHSIG bound to the
  single coordinator.
- No branch shares a mutable World, Session, Runner, RNG, ledger or log with the parent or with any
  sibling branch. Each branch reconstructs independently from an immutable, SHA-256 verified probe
  checkpoint (collect) or from the verified archived parent tape prefix (replay).
- Before assembling final staged study files, the coordinator cryptographically verifies every
  parent checkpoint, probe checkpoint and branch artifact against exact file digests, binding, job,
  parent match, probe start SHA-256, tick, action, legal menu/preview and execution receipts, then
  runs the producer's full original validation (`part.check_game` / `part.proved`) before publishing.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path

from . import guard, ledger, source

GAME_PARENT = 'game_parent'
GAME_BRANCH = 'game_branch'
FORKS_PARENT = 'forks_parent'
FORKS_BRANCH = 'forks_branch'
BRANCH_KINDS = (GAME_PARENT, GAME_BRANCH, FORKS_PARENT, FORKS_BRANCH)

PARENT_COLLECT_SCHEMA = 'ab.loop.parallel-parent.v1'
PROBE_SCHEMA = 'ab.loop.parallel-probe.v1'
BRANCH_COLLECT_SCHEMA = 'ab.loop.parallel-branch.v1'
PARENT_REPLAY_SCHEMA = 'ab.loop.parallel-replay-parent.v1'
BRANCH_REPLAY_SCHEMA = 'ab.loop.parallel-replay-branch.v1'

PARENT_REPLAY_DONE_KEYS = frozenset((
    'schema', 'status', 'binding', 'job', 'position',
    'source_files', 'schedule_desc', 'file', 'desc', 'probe_count',
))
PARENT_REPLAY_DOC_KEYS = frozenset((
    'schema', 'binding', 'job', 'position', 'source_files', 'schedule_desc', 'found',
))
BRANCH_REPLAY_META_KEYS = frozenset((
    'schema', 'binding', 'job', 'position', 'probe_idx', 'choice_idx', 'action',
    'start_sha256', 'tick', 'source_files', 'schedule_desc', 'row_digest', 'file', 'desc',
))
BRANCH_REPLAY_DOC_KEYS = frozenset((
    'schema', 'binding', 'job', 'position', 'probe_idx', 'choice_idx', 'action',
    'start_sha256', 'tick', 'source_files', 'schedule_desc', 'row', 'row_digest',
))
V2_REPLAY_PROOF_SCHEMA = 'ab.loop.replay-proof.v2'
V2_ENVELOPE_KEYS = frozenset(('schema', 'role', 'study', 'job', 'code', 'groups'))


def ordinary_file(root, path):
    """Ensure `path` is an ordinary non-symlink file strictly inside `root` (no symlinked ancestors)."""
    root_abs = Path(os.path.abspath(root))
    path_abs = Path(os.path.abspath(path))
    source.require(root_abs in path_abs.parents, f'path outside allowed directory: {path}')
    cur = path_abs
    while True:
        source.require(not cur.is_symlink(), f'symlink refused: {cur}')
        if cur == root_abs:
            break
        cur = cur.parent
    source.require(path_abs.is_file(), f'missing ordinary file: {path_abs}')
    return path_abs


def _is_desc(value):
    return (isinstance(value, dict) and set(value) == {'bytes', 'sha256'}
            and type(value['bytes']) is int and value['bytes'] >= 0
            and isinstance(value['sha256'], str) and len(value['sha256']) == 64
            and all(c in '0123456789abcdef' for c in value['sha256']))


def _check_desc(root, path, expected_desc, label='file'):
    source.require(_is_desc(expected_desc), f'malformed {label} descriptor')
    checked = ordinary_file(root, path)
    actual = ledger.describe(checked)
    source.require(actual == expected_desc, f'{label} changed or corrupted: {checked.name}')
    return checked, actual


def _diff_exact(found, expected, *, digest):
    """Return sorted field names that are missing, extra, or differ in value/type (e.g. True != 1)."""
    if not isinstance(found, dict) or not all(type(k) is str for k in found):
        return ['form']
    if not isinstance(expected, dict):
        return ['form']
    bad = []
    for k in sorted({*found, *expected}):
        if k not in found or k not in expected:
            bad.append(k)
            continue
        try:
            same = digest(found[k]) == digest(expected[k])
        except (TypeError, ValueError):
            same = False
        if not same:
            bad.append(k)
    return bad


def rollout_one_branch(producer, child, seat, action, preview):
    """Run one legal intervention branch on an isolated restored Runner.

    Exact single-action equivalent of `training.loop.branches.intervene`, calling the producer's
    own execution, payment, ending, terminal and digest functions.
    """
    branches = producer.branches
    comparison = producer.comparison
    identity = producer.identity
    digest = producer.digest
    require = producer.protocol.require

    mask = preview['mask']
    require(type(action) is int and 0 <= action < len(mask) and mask[action], 'need legal branch')
    initial = child.snapshot()['sha256']
    now = child.session.tick
    parent_branch = child.branch
    continuation = identity.match(child._header())

    start = len(child.decisions)
    rowmark, jobmark = len(child.ledger.rows), len(child.ledger.jobs)
    execution = window = None
    while not child.session.done:
        child.step({seat: action} if child.session.tick == now else {})
        if execution is None:
            complete = (child.session.done or seat not in child.session.active
                        or child.session.tick >= child.next_tick[seat])
            if complete:
                execution, _ = branches._execution(child, seat, now, rowmark, jobmark, action, complete)
                window = len(child.ledger.rows)
    first = next(d for d in child.decisions[start:] if d['seat'] == seat)
    require(first['x'] == preview['x'] and first['state'] == preview['state']
            and first['mask'] == mask and first['action'] == action
            and first['forced'], 'intervention mismatch')
    label = child.label(seat) if child.session.done else 'unresolved'
    require(execution is not None, 'missing intervention receipt window')
    execution.update(ending=comparison.ending(child.session) if child.session.done else None,
                     **branches._payments(child, seat, now, rowmark, window))
    return dict(
        start=initial, tick=now, seat=seat, family=child.family, seed=child.seed,
        parent=parent_branch, match=child.branch,
        source='sim-branch' if child.source == 'sim' else child.source,
        split=child.partition, action=action, target=label, score=branches.terminal(label),
        x=preview['x'], state=preview['state'], mask=mask, stop=child.session.tick,
        decision=first['id'], expert=preview['expert'], suggested=preview['suggested'],
        continuation=continuation,
        order_digest=digest([first['issued'], first['mandate']]), final=child.session.checksum,
        execution=execution,
    )


def _restore_natural_prefix(producer, pool, job, options, snapshot, match, *, frames=None, expected_start=None,
                            expected_tick=None):
    """Reopen the recorded game via `proof.reopen` and deterministically replay a natural tape prefix."""
    require = producer.protocol.require
    body = producer.protocol.unseal(snapshot)
    run, bindings = producer.proof.reopen(pool, job, options, snapshot, match)
    tape = body['tape'] if frames is None else body['tape'][:frames]
    if frames is not None:
        require(len(tape) == frames, 'probe tape prefix out of range')
    for frame in tape:
        require(not frame['forced'], 'non-natural source')
        run.step(ticks=frame['ticks'])
        require(run.tape[-1] == frame, 'divergent replay')
    if expected_start is not None:
        require(run.snapshot()['sha256'] == expected_start, 'branch snapshot mismatch')
    if expected_tick is not None:
        require(run.session.tick == expected_tick, 'branch tick mismatch')
    return run, bindings


def _play_options(options):
    return dict(
        tasks=tuple(options.get('tasks', ())),
        probes=tuple(options.get('probes', ())),
        alternatives=options.get('alternatives', 4),
        period=options.get('period', 15),
        stream=options.get('stream', 0),
        rules=options.get('rules'),
        book=options.get('book'),
        source=options.get('source', 'sim'),
        gamma=options.get('gamma', 1.),
        lam=options.get('lam', .95),
        economy_s=options.get('economy_s', 900),
        screen_probe=options.get('screen_probe', False),
    )


def has_q_branches(part, position):
    """Whether this scheduled game can produce Q intervention probes."""
    job = part.jobs[position-1]
    opts = _play_options(part.options(job['split']))
    return 'q' in opts['tasks'] and (bool(opts['probes']) or bool(opts['screen_probe']))


# ---------------------------------------------------------------------------
# Collect: parent pass + branch worker + verification + aggregation
# ---------------------------------------------------------------------------

def run_collect_parent(part, position, run_dir):
    """Play the natural parent game, streaming immutable verified probe checkpoints as soon as reached."""
    prod = part.source
    archive, digest, games, branches, response, identity, Runner = (
        prod.archive, prod.digest, prod.games, prod.branches, prod.response, prod.identity, prod.runner.Runner)
    require = prod.protocol.require
    job, key = part.jobs[position-1], part.keys[position-1]
    pool = part.pool()
    opts = _play_options(part.options(job['split']))
    run_dir = Path(run_dir)
    probes_dir = run_dir/'probes'
    probes_dir.mkdir(parents=True, exist_ok=True)

    tasks = opts['tasks']
    probes = opts['probes']
    alternatives = opts['alternatives']
    period = opts['period']
    stream = opts['stream']
    rules = opts['rules']
    book = opts['book']
    src_name = opts['source']
    gamma = opts['gamma']
    lam = opts['lam']
    economy_s = opts['economy_s']
    screen_probe = opts['screen_probe']

    try:
        require(not tasks or src_name != 'diagnostic', 'diagnostics cannot produce datasets')
        require(not set(tasks)-{'value', 'q', 'clone', 'ppo'} and
                ('ppo' not in tasks or tuple(tasks) == ('ppo',)), 'incompatible recording jobs')
        require('q' not in tasks or (type(alternatives) is int and type(screen_probe) is bool
                and alternatives >= (5 if screen_probe else 2)
                and (probes or screen_probe) and list(probes) == sorted(set(probes))
                and all(type(t) is int and t >= 0 for t in probes)), 'invalid branch budget')
        require(type(economy_s) is int and economy_s > 0, 'invalid economic audit clock')

        seat = job['seat']
        run, bindings = games.setup(pool, job, sample='ppo' in tasks, period=period, stream=stream,
                                    rules=rules, book=book, source=src_name)
        status = []
        probe_manifests = []
        economy = None
        points = list(probes) if 'q' in tasks else []
        seek_switch = 'q' in tasks and screen_probe
        continuation = identity.match(run._header())

        while not run.session.done:
            s = run.session
            ready = seat in s.active and s.tick >= run.next_tick[seat]
            timed = ready and points and s.time >= points[0]
            contact = ready and seek_switch and games._screen_contact(s.observe(seat))
            peek = run.preview(seat) if timed or contact else None
            switch = response.intents(peek) if contact else ()
            if timed or switch:
                desired = points.pop(0) if timed else None
                choices = games._alternatives(peek, alternatives, run.seed, switch)
                item = dict(requested=desired, tick=s.tick, choices=choices, status='no-alternative',
                            trigger='screen-switch' if switch else 'clock')
                if switch:
                    seek_switch = False
                    item['immediate'] = bool(response.alternatives(peek))
                    item['effect'] = branches.production_effect(run, seat, choices)
                    if item['effect']['variants'] < 2:
                        item['status'] = 'no-payment-difference'
                if len(choices) >= 2 and item['status'] != 'no-payment-difference':
                    start = run.snapshot()
                    other = Runner.restore(start, bindings, expected=start['sha256'], engine=pool.engine)
                    require(other.preview(seat) == peek, 'inconsistent continuation')
                    del other
                    probe_idx = len(probe_manifests)
                    item.update(status='branched', start=start['sha256'], tape_frames=len(run.tape))
                    probe_file = f'probe-{probe_idx:03d}.json.gz'
                    probe_path = probes_dir/probe_file
                    probe_doc = dict(
                        schema=PROBE_SCHEMA,
                        binding=part.binding(),
                        job=key,
                        position=position,
                        probe_idx=probe_idx,
                        status_idx=len(status),
                        seat=seat,
                        parent_match=run.match,
                        continuation=continuation,
                        start=start,
                        start_sha256=start['sha256'],
                        tick=s.tick,
                        tape_frames=len(run.tape),
                        choices=choices,
                        preview=peek,
                        preview_digest=digest(peek),
                        switch=bool(switch),
                        item=deepcopy(item),
                    )
                    archive.write(probe_path, probe_doc)
                    desc = ledger.describe(probe_path)
                    ready_manifest = dict(
                        schema=PROBE_SCHEMA,
                        binding=part.binding(),
                        job=key,
                        position=position,
                        probe_idx=probe_idx,
                        status_idx=len(status),
                        parent_match=run.match,
                        continuation=continuation,
                        file=probe_file,
                        desc=desc,
                        start_sha256=start['sha256'],
                        tick=s.tick,
                        tape_frames=len(run.tape),
                        choices=choices,
                        preview_digest=digest(peek),
                        switch=bool(switch),
                    )
                    ledger.dump(probes_dir/f'probe-{probe_idx:03d}.ready.json', ready_manifest)
                    probe_manifests.append(ready_manifest)
                status.append(item)
                while points and s.time >= points[0]:
                    status.append(dict(requested=points.pop(0), status='same-boundary'))
            run.step()
            if economy is None and s.time >= economy_s:
                economic = games._outcomes(run, seat)
                economy = dict(second=s.time, **{k: economic[k] for k in (
                    'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})

        status.extend(dict(requested=t, status='not-reached') for t in points)
        if seek_switch:
            status.append(dict(requested=None, trigger='screen-switch', status='not-reached'))

        non_q_inputs = {}
        for task_name in tasks:
            if task_name != 'q':
                behavior = run.players[seat]['sha256'] if task_name == 'ppo' else None
                non_q_inputs[task_name] = [games.episode(
                    run, seat, task_name, behavior=behavior, gamma=gamma, lam=lam,
                    imitation='executed' if task_name == 'clone' else 'rule')]

        parent_doc = dict(
            schema=PARENT_COLLECT_SCHEMA,
            binding=part.binding(),
            job=key,
            position=position,
            seat=seat,
            match=run.match,
            continuation=continuation,
            snapshot=run.snapshot(),
            execution=run.ledger.rows,
            jobs=run.ledger.jobs,
            decisions=run.decisions,
            probes=status,
            branched_count=len(probe_manifests),
            non_q_inputs=non_q_inputs,
            summary_base=dict(
                job=job, pool=pool.identity, engine=run.engine, source=src_name, match=run.match,
                hash=run.session.checksum, seconds=run.session.time,
                status=run.session.turn.status, winners=list(run.session.turn.winners),
                ending=run.ending,
                subject=games._outcomes(run, seat), opponent=games._outcomes(run, job['against']),
                economy=economy,
                diagnostics={str(k): a.report() for k, (a, _) in run.agents.items()
                             if run.players[k].get('diagnostic')},
            ),
        )
        parent_path = run_dir/'parent.json.gz'
        archive.write(parent_path, parent_doc)
        done = dict(
            schema=PARENT_COLLECT_SCHEMA,
            status='ok',
            binding=part.binding(),
            job=key,
            position=position,
            match=run.match,
            continuation=continuation,
            file='parent.json.gz',
            desc=ledger.describe(parent_path),
            branched_count=len(probe_manifests),
            probes=probe_manifests,
        )
        ledger.dump(run_dir/'parent.done.json', done)
        return done
    except Exception as e:
        if isinstance(e, guard.Paused) or guard.full(e):
            raise
        error = dict(job=job, pool=pool.identity, error=type(e).__name__, reason=str(e)[:512])
        err_name = f'failed-{digest(error)}.json.gz'
        err_path = run_dir/err_name
        archive.write(err_path, error)
        done = dict(
            schema=PARENT_COLLECT_SCHEMA,
            status='failed',
            binding=part.binding(),
            job=key,
            position=position,
            error_file=err_name,
            error_desc=ledger.describe(err_path),
            error=error,
            branched_count=0,
            probes=[],
        )
        ledger.dump(run_dir/'parent.done.json', done)
        return done


def run_collect_branch(part, position, run_dir, task):
    """Restore one verified immutable probe checkpoint and roll out exactly one legal branch."""
    prod = part.source
    archive, digest = prod.archive, prod.digest
    require = prod.protocol.require
    job, key = part.jobs[position-1], part.keys[position-1]
    pool = part.pool()
    options = part.options(job['split'])

    probe_idx = task['probe_idx']
    choice_idx = task['choice_idx']
    action = task['action']
    probe_root = Path(task['probe_root'])
    probe_path, _ = _check_desc(probe_root, Path(task['probe_file']), task['probe_desc'], 'probe checkpoint')
    probe_doc = archive.read(probe_path)

    require(probe_doc.get('schema') == PROBE_SCHEMA
            and probe_doc.get('binding') == part.binding()
            and probe_doc.get('job') == key
            and probe_doc.get('position') == position
            and probe_doc.get('probe_idx') == probe_idx
            and probe_doc.get('seat') == job['seat']
            and probe_doc.get('start_sha256') == task['start_sha256'] == probe_doc['start']['sha256']
            and probe_doc.get('tick') == task['tick']
            and probe_doc.get('tape_frames') == task['tape_frames']
            and probe_doc.get('preview_digest') == task['preview_digest']
            and isinstance(probe_doc.get('choices'), list)
            and 0 <= choice_idx < len(probe_doc['choices'])
            and probe_doc['choices'][choice_idx] == action,
            'probe checkpoint identity mismatch')

    run, _ = _restore_natural_prefix(
        prod, pool, job, options, probe_doc['start'], probe_doc['parent_match'],
        expected_start=probe_doc['start_sha256'], expected_tick=probe_doc['tick'])
    preview = run.preview(job['seat'])
    require(digest(preview) == probe_doc['preview_digest'] == digest(probe_doc['preview']),
            'restored probe preview mismatch')

    row = rollout_one_branch(prod, run, job['seat'], action, preview)
    # Confirm probe checkpoint was untouched throughout rollout.
    _check_desc(probe_root, probe_path, task['probe_desc'], 'probe checkpoint')

    branch_doc = dict(
        schema=BRANCH_COLLECT_SCHEMA,
        binding=part.binding(),
        job=key,
        position=position,
        probe_idx=probe_idx,
        choice_idx=choice_idx,
        action=action,
        start_sha256=probe_doc['start_sha256'],
        tick=probe_doc['tick'],
        parent_match=probe_doc['parent_match'],
        continuation=probe_doc['continuation'],
        probe_desc=task['probe_desc'],
        row=row,
    )
    out_path = Path(run_dir)/'branch.json.gz'
    archive.write(out_path, branch_doc)
    return dict(
        schema=BRANCH_COLLECT_SCHEMA,
        binding=part.binding(),
        job=key,
        position=position,
        probe_idx=probe_idx,
        choice_idx=choice_idx,
        action=action,
        start_sha256=probe_doc['start_sha256'],
        tick=probe_doc['tick'],
        parent_match=probe_doc['parent_match'],
        match=row['match'],
        target=row['target'],
        file='branch.json.gz',
        desc=ledger.describe(out_path),
    )


def verify_probe_ready(part, position, ready_path, run_dir):
    """Verify one newly emitted probe ready manifest + sealed probe checkpoint on disk."""
    require = part.source.protocol.require
    ready_checked = ordinary_file(run_dir, ready_path)
    manifest = ledger.load(ready_checked)
    key = part.keys[position-1]
    require(isinstance(manifest, dict) and manifest.get('schema') == PROBE_SCHEMA
            and manifest.get('binding') == part.binding()
            and manifest.get('job') == key
            and manifest.get('position') == position
            and type(manifest.get('probe_idx')) is int and manifest['probe_idx'] >= 0
            and isinstance(manifest.get('choices'), list) and len(manifest['choices']) >= 2
            and len(set(manifest['choices'])) == len(manifest['choices']),
            f'malformed probe manifest: {ready_checked.name}')
    probe_path = Path(run_dir)/'probes'/manifest['file']
    probe_checked, desc = _check_desc(run_dir, probe_path, manifest['desc'], 'probe checkpoint')
    probe_doc = part.source.archive.read(probe_checked)
    require(probe_doc.get('schema') == PROBE_SCHEMA
            and probe_doc.get('binding') == part.binding()
            and probe_doc.get('job') == key
            and probe_doc.get('position') == position
            and probe_doc.get('probe_idx') == manifest['probe_idx']
            and probe_doc.get('status_idx') == manifest['status_idx']
            and probe_doc.get('start_sha256') == manifest['start_sha256'] == probe_doc['start']['sha256']
            and probe_doc.get('tick') == manifest['tick']
            and probe_doc.get('tape_frames') == manifest['tape_frames']
            and probe_doc.get('choices') == manifest['choices']
            and probe_doc.get('preview_digest') == manifest['preview_digest'] == part.source.digest(probe_doc['preview'])
            and probe_doc.get('parent_match') == manifest['parent_match']
            and probe_doc.get('continuation') == manifest['continuation'],
            f'probe checkpoint content mismatch: {probe_checked.name}')
    return dict(manifest, path=str(probe_checked), probe_root=str(Path(run_dir).resolve()), desc=desc)


def verify_collect_parent(part, position, run_dir):
    """Verify completed collect parent manifest and sealed parent document on disk."""
    require = part.source.protocol.require
    done_path = ordinary_file(run_dir, Path(run_dir)/'parent.done.json')
    done = ledger.load(done_path)
    key = part.keys[position-1]
    require(isinstance(done, dict) and done.get('schema') == PARENT_COLLECT_SCHEMA
            and done.get('binding') == part.binding()
            and done.get('job') == key
            and done.get('position') == position
            and done.get('status') in ('ok', 'failed'),
            'malformed parent completion record')
    if done['status'] == 'failed':
        err_path, _ = _check_desc(run_dir, Path(run_dir)/done['error_file'], done['error_desc'], 'parent error record')
        err_doc = part.source.archive.read(err_path)
        require(err_doc == done['error'] and err_doc.get('job') == part.jobs[position-1]
                and err_doc.get('pool') == part.frozen['pool']
                and done['error_file'] == f'failed-{part.source.digest(err_doc)}.json.gz',
                'parent failure record mismatch')
        return done, None
    parent_path, _ = _check_desc(run_dir, Path(run_dir)/done['file'], done['desc'], 'parent checkpoint')
    parent_doc = part.source.archive.read(parent_path)
    require(parent_doc.get('schema') == PARENT_COLLECT_SCHEMA
            and parent_doc.get('binding') == part.binding()
            and parent_doc.get('job') == key
            and parent_doc.get('position') == position
            and parent_doc.get('match') == done['match']
            and parent_doc.get('continuation') == done['continuation']
            and parent_doc.get('branched_count') == done['branched_count'] == len(done.get('probes', [])),
            'parent checkpoint mismatch')
    return done, parent_doc


def verify_collect_branch(part, position, probe_meta, branch_run_dir, *, probe_doc=None):
    """Cryptographically verify a completed collect branch artifact against its exact probe state."""
    prod = part.source
    require, digest, branches = prod.protocol.require, prod.digest, prod.branches
    job, key = part.jobs[position-1], part.keys[position-1]
    branch_run_dir = Path(branch_run_dir)

    res_path = ordinary_file(branch_run_dir, branch_run_dir/'result.json')
    res = ledger.load(res_path)
    require(isinstance(res, dict) and res.get('kind') == GAME_BRANCH
            and isinstance(res.get('branch'), dict), 'malformed branch result')
    meta = res['branch']
    probe_idx = probe_meta['probe_idx']
    choice_idx = meta.get('choice_idx')
    require(meta.get('schema') == BRANCH_COLLECT_SCHEMA
            and meta.get('binding') == part.binding()
            and meta.get('job') == key
            and meta.get('position') == position
            and meta.get('probe_idx') == probe_idx
            and type(choice_idx) is int and 0 <= choice_idx < len(probe_meta['choices'])
            and meta.get('action') == probe_meta['choices'][choice_idx]
            and meta.get('start_sha256') == probe_meta['start_sha256']
            and meta.get('tick') == probe_meta['tick']
            and meta.get('parent_match') == probe_meta['parent_match'],
            f'branch metadata mismatch for probe {probe_idx}')
    branch_path, actual_desc = _check_desc(branch_run_dir, branch_run_dir/meta['file'], meta['desc'], 'branch artifact')
    doc = prod.archive.read(branch_path)
    require(doc.get('schema') == BRANCH_COLLECT_SCHEMA
            and doc.get('binding') == part.binding()
            and doc.get('job') == key
            and doc.get('position') == position
            and doc.get('probe_idx') == probe_idx
            and doc.get('choice_idx') == choice_idx
            and doc.get('action') == probe_meta['choices'][choice_idx]
            and doc.get('start_sha256') == probe_meta['start_sha256']
            and doc.get('tick') == probe_meta['tick']
            and doc.get('parent_match') == probe_meta['parent_match']
            and doc.get('continuation') == probe_meta['continuation'],
            f'branch document identity mismatch for probe {probe_idx} choice {choice_idx}')

    row = doc.get('row')
    action = probe_meta['choices'][choice_idx]
    expected_match = digest([probe_meta['parent_match'], probe_meta['tick'], [[job['seat'], action]]])
    require(isinstance(row, dict)
            and row.get('start') == probe_meta['start_sha256']
            and row.get('tick') == probe_meta['tick']
            and row.get('seat') == job['seat']
            and row.get('parent') == probe_meta['parent_match']
            and row.get('continuation') == probe_meta['continuation']
            and row.get('family') == job['family']
            and row.get('seed') == job['seed']
            and row.get('split') == job['split']
            and row.get('action') == action
            and row.get('match') == expected_match
            and meta.get('match') == expected_match
            and branches.valid_execution(row, probe_meta['tick']),
            f'branch row violates parent/probe contract for probe {probe_idx} choice {choice_idx}')
    if probe_doc is None and 'path' in probe_meta and 'probe_root' in probe_meta:
        p_checked, _ = _check_desc(probe_meta['probe_root'], Path(probe_meta['path']),
                                   probe_meta['desc'], f'probe {probe_idx}')
        probe_doc = prod.archive.read(p_checked)
    if probe_doc is not None:
        preview = probe_doc['preview']
        for k in ('x', 'state', 'mask', 'expert', 'suggested'):
            require(digest(row.get(k)) == digest(preview[k]),
                    f'branch row {k} differs from probe preview for probe {probe_idx} choice {choice_idx}')
        require(0 <= action < len(preview['mask']) and preview['mask'][action],
                f'illegal branch action {action} for probe {probe_idx}')
    return dict(meta, run_dir=str(branch_run_dir.resolve()), path=str(branch_path), desc=actual_desc,
                seconds=res.get('seconds', 0.)), row


def assemble_collect_attempt(part, position, attempt_dir, parent_run_dir, probes_by_idx, branches_by_key,
                             *, total_seconds=0., write_result=True):
    """Verify parent + every branch in deterministic order and write the exact study staging files."""
    prod = part.source
    archive, digest, branches_mod, comparison = prod.archive, prod.digest, prod.branches, prod.comparison
    require = prod.protocol.require
    job, key = part.jobs[position-1], part.keys[position-1]
    attempt_dir, parent_run_dir = Path(attempt_dir), Path(parent_run_dir)
    stage = attempt_dir/'study'
    part.prepare_stage(stage)

    done, parent_doc = verify_collect_parent(part, position, parent_run_dir)
    split = job['split']
    root = stage/'reference'/split
    archive.write(root/source.SCHEDULE, part.schedule(split))

    if done['status'] == 'failed':
        err_path, _ = _check_desc(parent_run_dir, parent_run_dir/done['error_file'], done['error_desc'], 'parent error')
        err_doc = archive.read(err_path)
        game_dir = stage/part.folder(position)
        archive.write(game_dir/done['error_file'], err_doc)
        names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
        files = {name: ledger.describe(stage/name) for name in names if name not in source.COPIES}
        if write_result:
            ledger.dump(attempt_dir/'result.json', dict(
                job=key, kind=source.GAME, files=files, seconds=round(total_seconds, 3),
                branch_parallel=True, probes=0, branches=0))
        return files

    branched_count = parent_doc['branched_count']
    require(sorted(probes_by_idx) == list(range(branched_count)),
            f'incomplete probes: expected {branched_count}, found {sorted(probes_by_idx)}')
    status = deepcopy(parent_doc['probes'])
    branch_groups = []
    all_rows = []

    for probe_idx in range(branched_count):
        pm = probes_by_idx[probe_idx]
        # Cross-check against the parent's own final manifest list.
        expected_pm = done['probes'][probe_idx]
        require(pm['desc'] == expected_pm['desc'] and pm['start_sha256'] == expected_pm['start_sha256']
                and pm['tick'] == expected_pm['tick'] and pm['choices'] == expected_pm['choices'],
                f'probe {probe_idx} differs from parent final manifest')
        probe_checked, _ = _check_desc(parent_run_dir, Path(pm['path']), pm['desc'], f'probe {probe_idx}')
        probe_doc = archive.read(probe_checked)
        status_idx = probe_doc['status_idx']
        item = status[status_idx]
        require(item.get('status') == 'branched' and item.get('start') == probe_doc['start_sha256']
                and item.get('tick') == probe_doc['tick'] and item.get('choices') == probe_doc['choices']
                and item.get('tape_frames') == probe_doc['tape_frames'],
                f'parent probe skeleton mismatch at {probe_idx}')

        batch = []
        for choice_idx in range(len(probe_doc['choices'])):
            entry = branches_by_key.get((probe_idx, choice_idx))
            require(entry is not None, f'missing branch ({probe_idx}, {choice_idx})')
            _, row = verify_collect_branch(part, position, pm, Path(entry['run_dir']), probe_doc=probe_doc)
            batch.append(row)
        # Validate sibling pairing, distinct actions/orders and execution consistency.
        branches_mod.paired_labels(batch)
        item['execution'] = branches_mod.execution_group(batch, probe_doc['tick'])
        if probe_doc.get('switch'):
            require(item['execution']['status'] == 'complete'
                    and item['execution']['line_paid_variants'] == item['effect']['variants'],
                    'continuation differs from the production payment precheck')
        item['comparison'] = comparison.compare(batch)
        item['attempts'] = digest([branches_mod.attempt_record(r) for r in batch])
        branch_groups.append(batch)
        all_rows.extend(batch)

    if all_rows:
        branches_mod.consistent(all_rows)

    # Verify every remaining probe entry has a valid non-branched status (never silently incomplete).
    branched_status_indices = {archive.read(Path(probes_by_idx[i]['path']))['status_idx'] for i in range(branched_count)}
    for idx, item in enumerate(status):
        if idx in branched_status_indices:
            require(item.get('status') == 'branched' and 'comparison' in item and 'attempts' in item
                    and 'execution' in item, f'incomplete branched probe at index {idx}')
        else:
            require(item.get('status') in ('not-reached', 'same-boundary', 'no-alternative', 'no-payment-difference'),
                    f'unexpected non-branched probe status at index {idx}: {item.get("status")}')

    options = _play_options(part.options(split))
    inputs = deepcopy(parent_doc['non_q_inputs'])
    if 'q' in options['tasks']:
        inputs['q'] = branch_groups

    evidence = dict(
        snapshot=parent_doc['snapshot'],
        execution=parent_doc['execution'],
        jobs=parent_doc['jobs'],
        decisions=parent_doc['decisions'],
        branches=branch_groups,
        probes=status,
    )
    summary = deepcopy(parent_doc['summary_base'])
    summary['evidence'] = digest(evidence)
    summary['probes'] = status

    game_dir = stage/part.folder(position)
    artifact = game_dir.name
    require(archive.write(game_dir/'evidence.json.gz', evidence) == summary['evidence'], 'evidence changed')
    summary.update(recording=archive.write(game_dir/'recording.json.gz', inputs), artifact=artifact)
    archive.write(game_dir/'summary.json.gz', summary)

    names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
    files = {name: ledger.describe(stage/name) for name in names if name not in source.COPIES}
    if write_result:
        ledger.dump(attempt_dir/'result.json', dict(
            job=key, kind=source.GAME, files=files, seconds=round(total_seconds, 3),
            branch_parallel=True, probes=branched_count, branches=len(all_rows)))
    return files


# ---------------------------------------------------------------------------
# Official Replay (--branches): plan + parent worker + branch worker + assembly
# ---------------------------------------------------------------------------

def _replay_source_descs(part, position):
    job = part.jobs[position-1]
    folder = part.home/part.folder(position)
    sched_path = part.home/'reference'/job['split']/source.SCHEDULE
    source_files = {n: ledger.describe(folder/n) for n in source.FILES}
    schedule_desc = ledger.describe(sched_path)
    return source_files, schedule_desc


def _verified_replay_archive(part, position, *, probe_count=None):
    """Read and cross-check archived summary and sealed evidence for one recorded game."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    s = part.summary(position)
    require(s is not None, 'no recorded game to prove')
    ev_path = part.home/part.folder(position)/'evidence.json.gz'
    document = prod.archive.read(ev_path, s['evidence'])
    body = prod.protocol.unseal(document['snapshot'])
    probes = [p for p in document['probes'] if p['status'] == 'branched']
    require(digest(document['probes']) == digest(s['probes'])
            and len(probes) == len(document['branches'])
            and body['branch'] == s['match']
            and digest([document['execution'], document['jobs']]) == body['execution']
            and body['session'] == s['hash'],
            'evidence mismatch')
    require(len({p['tape_frames'] for p in probes}) == len(probes), 'two forks at one decision')
    if probe_count is not None:
        require(type(probe_count) is int and len(probes) == probe_count, 'probe count mismatch')
    return s, document, body, probes


def _replay_proof_contract(part, position, role, s, document, probes):
    """Derive exact (expected_core, expected_full, v2_sources) from the producer's real version contract.

    Never hardcodes an assumed set of core `proof.prove` fields: derives the exact required core
    dictionary from the producer's authoritative proof specification (`proofs.expected` or
    `part.proof`), separating ONLY the explicitly verified modern v2 outer envelope fields when
    `proofs.producer(...) == 'current'` and `schema == 'ab.loop.replay-proof.v2'`. Fails closed
    for unknown producers or unrecognized schemas.
    """
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    require(role in (source.PARENT, source.FORKS), 'unknown replay proof role')
    job, key = part.jobs[position-1], part.keys[position-1]
    proofs_mod = prod.proofs

    if proofs_mod is not None:
        origin = proofs_mod.producer(part.frozen, part.order)
        require(origin is not None, 'unknown replay proof producer')
        expected_full = proofs_mod.expected(part.frozen, part.order, job, s, role, document)
        require(isinstance(expected_full, dict), 'invalid producer proof contract')
        if origin == 'current':
            schema = expected_full.get('schema')
            require(schema == V2_REPLAY_PROOF_SCHEMA
                    and getattr(proofs_mod, 'SCHEMA', None) == V2_REPLAY_PROOF_SCHEMA,
                    f'unsupported replay proof schema: {schema!r}')
            expected_groups = (
                [[p['start'], p['tick'], len(g), p['attempts']] for p, g in zip(probes, document['branches'])]
                if role == source.FORKS else []
            )
            envelope = dict(
                schema=V2_REPLAY_PROOF_SCHEMA,
                role=role,
                study=digest(part.frozen),
                job=key,
                code=part.order['code'],
                groups=expected_groups,
            )
            require(set(envelope) == V2_ENVELOPE_KEYS, 'invalid v2 envelope specification')
            for k, v in envelope.items():
                require(k in expected_full and digest(expected_full[k]) == digest(v),
                        f'producer proof envelope mismatch in {k}')
            expected_core = {k: v for k, v in expected_full.items() if k not in V2_ENVELOPE_KEYS}
            require(bool(expected_core), 'empty producer proof core contract')
            require(expected_core.get('branches') is (role == source.FORKS), 'invalid proof branches flag')
            if role == source.PARENT:
                require(type(expected_core.get('forks')) is int and expected_core['forks'] == 0,
                        'invalid parent proof forks count')
            v2_sources = dict(
                schema=V2_REPLAY_PROOF_SCHEMA,
                study=digest(part.frozen),
                job=key,
                code=part.order['code'],
            )
            return expected_core, dict(expected_full), v2_sources
        require(not (set(expected_full) & V2_ENVELOPE_KEYS),
                'earlier producer proof contract unexpectedly contains v2 envelope fields')
        require(bool(expected_full), 'empty earlier producer proof core contract')
        require(expected_full.get('branches') is (role == source.FORKS), 'invalid proof branches flag')
        if role == source.PARENT:
            require(type(expected_full.get('forks')) is int and expected_full['forks'] == 0,
                    'invalid parent proof forks count')
        return dict(expected_full), dict(expected_full), None

    # Earlier producer without `training.open_data.proofs` (e.g. frozen 52e5426e):
    # `part.proof(position, role)` IS the exact bare producer proof returned by `proof.prove`.
    expected_full = part.proof(position, role)
    require(isinstance(expected_full, dict) and bool(expected_full), 'invalid earlier producer proof contract')
    require(not (set(expected_full) & V2_ENVELOPE_KEYS),
            'earlier producer proof contract unexpectedly contains v2 envelope fields')
    require(expected_full.get('branches') is (role == source.FORKS), 'invalid proof branches flag')
    if role == source.PARENT:
        require(type(expected_full.get('forks')) is int and expected_full['forks'] == 0,
                'invalid parent proof forks count')
    return dict(expected_full), dict(expected_full), None


def finalize_replay_proof(part, position, role, found):
    """Verify exact `proof.prove` facts and assemble the official proof without backfilling core fields."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    s, document, _, probes = _verified_replay_archive(part, position)
    expected_core, expected_full, v2_sources = _replay_proof_contract(
        part, position, role, s, document, probes)
    diff = _diff_exact(found, expected_core, digest=digest)
    require(not diff, f'the replay and the archive disagree: {", ".join(diff)}')

    assembled = deepcopy(found)
    if v2_sources is not None:
        groups = (
            [[p['start'], p['tick'], len(g), p['attempts']] for p, g in zip(probes, document['branches'])]
            if role == source.FORKS else []
        )
        envelope = dict(
            schema=v2_sources['schema'],
            role=role,
            study=v2_sources['study'],
            job=v2_sources['job'],
            code=v2_sources['code'],
            groups=groups,
        )
        require(not (set(assembled) & set(envelope)),
                'ambiguous overlap between replay proof and v2 envelope')
        assembled.update(envelope)

    wanted = part.proof(position, role)
    require(not _diff_exact(expected_full, wanted, digest=digest),
            'replay proof contract disagrees with producer')
    other = _diff_exact(assembled, wanted, digest=digest)
    require(not other, f'the replay and the archive disagree: {", ".join(other)}')
    return assembled


def plan_replay_branches(part, position, *, include_empty=False):
    """Inspect a recorded game to build an immutable branch-replay plan, or None if 0 forks exist."""
    prod = part.source
    require = prod.protocol.require
    source_files, schedule_desc = _replay_source_descs(part, position)
    _, document, _, probes = _verified_replay_archive(part, position)
    if not probes and not include_empty:
        return None
    plan = []
    for idx, (probe, group) in enumerate(zip(probes, document['branches'])):
        require(isinstance(probe.get('choices'), list) and len(probe['choices']) == len(group) >= 2
                and all(type(a) is int for a in probe['choices'])
                and len(set(probe['choices'])) == len(group),
                'branch probe count mismatch')
        plan.append(dict(
            probe_idx=idx,
            start_sha256=probe['start'],
            tick=probe['tick'],
            tape_frames=probe['tape_frames'],
            choices=list(probe['choices']),
        ))
    return dict(source_files=source_files, schedule_desc=schedule_desc, probes=plan)


def run_replay_parent(part, position, run_dir, task):
    """Run the producer's own `proof.prove(..., branches=False)` for full natural parent verification."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    job, key = part.jobs[position-1], part.keys[position-1]
    source_files, schedule_desc = _replay_source_descs(part, position)
    require(source_files == task['source_files'] and schedule_desc == task['schedule_desc'],
            'recorded files changed before replay')
    s, document, _, probes = _verified_replay_archive(part, position, probe_count=task['probe_count'])
    found = prod.proof.prove(part.home/'reference'/job['split'], part.pool(), s,
                             branches=False, options=part.options(job['split']))
    expected_parent_core, _, _ = _replay_proof_contract(
        part, position, source.PARENT, s, document, probes)
    diff = _diff_exact(found, expected_parent_core, digest=digest)
    require(not diff, f'parent replay proof differs in {", ".join(diff)}')
    after_files, after_sched = _replay_source_descs(part, position)
    require(after_files == source_files and after_sched == schedule_desc,
            'recorded files changed during replay')

    doc = dict(
        schema=PARENT_REPLAY_SCHEMA,
        binding=part.binding(),
        job=key,
        position=position,
        source_files=source_files,
        schedule_desc=schedule_desc,
        found=found,
    )
    out_path = Path(run_dir)/'parent.json.gz'
    prod.archive.write(out_path, doc)
    done = dict(
        schema=PARENT_REPLAY_SCHEMA,
        status='ok',
        binding=part.binding(),
        job=key,
        position=position,
        source_files=source_files,
        schedule_desc=schedule_desc,
        file='parent.json.gz',
        desc=ledger.describe(out_path),
        probe_count=task['probe_count'],
    )
    ledger.dump(Path(run_dir)/'parent.done.json', done)
    return done


def replay_branch_document(part, position, task):
    """Replay one recorded Q branch from the verified archived parent tape prefix and compare exact output."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    job, key = part.jobs[position-1], part.keys[position-1]
    source_files, schedule_desc = _replay_source_descs(part, position)
    require(source_files == task['source_files'] and schedule_desc == task['schedule_desc'],
            'recorded files changed before branch replay')

    s = part.summary(position)
    require(s is not None, 'no recorded game to prove')
    root = part.home/'reference'/job['split']
    options = part.options(job['split'])
    pool = part.pool()
    recorded_options, document = prod.proof.evidence(root, pool, s)
    require(digest(options) == digest(recorded_options), 'recorded under other options')

    probes = [p for p in document['probes'] if p['status'] == 'branched']
    require(digest(document['probes']) == digest(s['probes']) and len(probes) == len(document['branches'])
            and document['snapshot']['body']['branch'] == s['match'], 'evidence mismatch')
    probe_idx = task['probe_idx']
    choice_idx = task['choice_idx']
    action = task['action']
    require(0 <= probe_idx < len(probes), 'probe index out of range')
    probe = probes[probe_idx]
    group = document['branches'][probe_idx]
    require(probe['start'] == task['start_sha256'] and probe['tick'] == task['tick']
            and probe['tape_frames'] == task['tape_frames']
            and 0 <= choice_idx < len(probe['choices']) == len(group)
            and probe['choices'][choice_idx] == action,
            'replay branch specification mismatch')

    run, _ = _restore_natural_prefix(
        prod, pool, job, recorded_options, document['snapshot'], s['match'],
        frames=probe['tape_frames'], expected_start=probe['start'], expected_tick=probe['tick'])
    actual_row = rollout_one_branch(prod, run, job['seat'], action, run.preview(job['seat']))
    expected_row = group[choice_idx]
    require(digest(actual_row) == digest(expected_row), 'a replayed fork ended differently')

    after_files, after_sched = _replay_source_descs(part, position)
    require(after_files == source_files and after_sched == schedule_desc,
            'recorded files changed during branch replay')

    return dict(
        schema=BRANCH_REPLAY_SCHEMA,
        binding=part.binding(),
        job=key,
        position=position,
        probe_idx=probe_idx,
        choice_idx=choice_idx,
        action=action,
        start_sha256=probe['start'],
        tick=probe['tick'],
        source_files=source_files,
        schedule_desc=schedule_desc,
        row=actual_row,
        row_digest=digest(actual_row),
    )


def run_replay_branch(part, position, run_dir, task):
    branch_doc = replay_branch_document(part, position, task)
    out_path = Path(run_dir)/'branch.json.gz'
    part.source.archive.write(out_path, branch_doc)
    return dict({k: v for k, v in branch_doc.items() if k != 'row'},
                file='branch.json.gz', desc=ledger.describe(out_path))


def verify_replay_parent(part, position, run_dir, source_files, schedule_desc, probe_count):
    """Verify completed replay parent receipt against immutable source digests and exact producer proof contract."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    cur_files, cur_sched = _replay_source_descs(part, position)
    require(cur_files == source_files and cur_sched == schedule_desc,
            'recorded files changed before replay parent verification')

    done_path = ordinary_file(run_dir, Path(run_dir)/'parent.done.json')
    done = ledger.load(done_path)
    key = part.keys[position-1]
    require(isinstance(done, dict) and set(done) == PARENT_REPLAY_DONE_KEYS
            and done['schema'] == PARENT_REPLAY_SCHEMA
            and done['status'] == 'ok'
            and done['binding'] == part.binding()
            and done['job'] == key
            and type(done['position']) is int and done['position'] == position
            and done['source_files'] == source_files
            and done['schedule_desc'] == schedule_desc
            and done['file'] == 'parent.json.gz'
            and _is_desc(done['desc'])
            and type(done['probe_count']) is int and done['probe_count'] == probe_count,
            'malformed replay parent record')
    parent_path, _ = _check_desc(run_dir, Path(run_dir)/done['file'], done['desc'], 'replay parent')
    doc = prod.archive.read(parent_path)
    require(isinstance(doc, dict) and set(doc) == PARENT_REPLAY_DOC_KEYS
            and doc['schema'] == PARENT_REPLAY_SCHEMA
            and doc['binding'] == part.binding()
            and doc['job'] == key
            and type(doc['position']) is int and doc['position'] == position
            and doc['source_files'] == source_files
            and doc['schedule_desc'] == schedule_desc
            and isinstance(doc['found'], dict),
            'replay parent content mismatch')

    s, document, _, probes = _verified_replay_archive(part, position, probe_count=probe_count)
    expected_parent_core, _, _ = _replay_proof_contract(
        part, position, source.PARENT, s, document, probes)
    diff = _diff_exact(doc['found'], expected_parent_core, digest=digest)
    require(not diff, f'replay parent proof differs in {", ".join(diff)}')

    after_files, after_sched = _replay_source_descs(part, position)
    require(after_files == source_files and after_sched == schedule_desc,
            'recorded files changed during replay parent verification')
    return done, doc


def verify_replay_branch(part, position, probe_entry, branch_run_dir, source_files, schedule_desc):
    """Verify completed replay branch artifact against archived source digests and probe contract."""
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    key = part.keys[position-1]
    branch_run_dir = Path(branch_run_dir)
    res_path = ordinary_file(branch_run_dir, branch_run_dir/'result.json')
    res = ledger.load(res_path)
    require(isinstance(res, dict) and set(res) <= {'job', 'kind', 'branch', 'seconds'}
            and res.get('kind') == FORKS_BRANCH
            and ('job' not in res or res['job'] == key)
            and isinstance(res.get('branch'), dict), 'malformed replay branch result')
    meta = res['branch']
    probe_idx = probe_entry['probe_idx']
    choice_idx = meta.get('choice_idx')
    require(set(meta) == BRANCH_REPLAY_META_KEYS
            and meta['schema'] == BRANCH_REPLAY_SCHEMA
            and meta['binding'] == part.binding()
            and meta['job'] == key
            and type(meta['position']) is int and meta['position'] == position
            and type(meta['probe_idx']) is int and meta['probe_idx'] == probe_idx
            and type(choice_idx) is int and 0 <= choice_idx < len(probe_entry['choices'])
            and type(meta['action']) is int and meta['action'] == probe_entry['choices'][choice_idx]
            and meta['start_sha256'] == probe_entry['start_sha256']
            and type(meta['tick']) is int and meta['tick'] == probe_entry['tick']
            and meta['source_files'] == source_files
            and meta['schedule_desc'] == schedule_desc
            and meta['file'] == 'branch.json.gz'
            and _is_desc(meta['desc']),
            f'replay branch metadata mismatch for probe {probe_idx}')
    branch_path, actual_desc = _check_desc(branch_run_dir, branch_run_dir/meta['file'], meta['desc'], 'replay branch')
    doc = prod.archive.read(branch_path)
    require(isinstance(doc, dict) and set(doc) == BRANCH_REPLAY_DOC_KEYS
            and doc['schema'] == BRANCH_REPLAY_SCHEMA
            and doc['binding'] == part.binding()
            and doc['job'] == key
            and type(doc['position']) is int and doc['position'] == position
            and type(doc['probe_idx']) is int and doc['probe_idx'] == probe_idx
            and type(doc['choice_idx']) is int and doc['choice_idx'] == choice_idx
            and type(doc['action']) is int and doc['action'] == probe_entry['choices'][choice_idx]
            and doc['start_sha256'] == probe_entry['start_sha256']
            and type(doc['tick']) is int and doc['tick'] == probe_entry['tick']
            and doc['source_files'] == source_files
            and doc['schedule_desc'] == schedule_desc
            and isinstance(doc['row'], dict)
            and doc['row'].get('start') == probe_entry['start_sha256']
            and doc['row'].get('tick') == probe_entry['tick']
            and doc['row'].get('action') == probe_entry['choices'][choice_idx]
            and digest(doc['row']) == doc['row_digest'] == meta['row_digest'],
            f'replay branch content mismatch for probe {probe_idx} choice {choice_idx}')
    return dict(meta, run_dir=str(branch_run_dir.resolve()), path=str(branch_path), desc=actual_desc,
                seconds=res.get('seconds', 0.)), doc['row']


def assemble_replay_attempt(part, position, attempt_dir, parent_run_dir, probe_plan, branches_by_key,
                            source_files, schedule_desc, *, total_seconds=0., write_result=True):
    """Verify parent replay + every replayed branch against the archive and write the exact official proof."""
    prod = part.source
    archive, require = prod.archive, prod.protocol.require
    key = part.keys[position-1]
    attempt_dir, parent_run_dir = Path(attempt_dir), Path(parent_run_dir)

    cur_files, cur_sched = _replay_source_descs(part, position)
    require(cur_files == source_files and cur_sched == schedule_desc,
            'recorded files changed before replay proof assembly')

    _, parent_doc = verify_replay_parent(part, position, parent_run_dir, source_files, schedule_desc, len(probe_plan))

    def read_row(probe, choice, entry, expected):
        meta, row = verify_replay_branch(part, position, probe, Path(entry['run_dir']), source_files, schedule_desc)
        require(meta['choice_idx'] == choice, 'replay branch returned for another choice')
        return row

    assembled = combine_replay(part, position, parent_doc['found'], probe_plan, branches_by_key,
                               source_files, schedule_desc, read_row)
    total_forks = assembled['forks']
    stage = attempt_dir/'study'
    part.prepare_stage(stage)
    archive.write(stage/part.proof_path(position, source.FORKS), assembled)
    names = sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
    files = {name: ledger.describe(stage/name) for name in names if name not in source.COPIES}
    if write_result:
        ledger.dump(attempt_dir/'result.json', dict(
            job=key, kind=source.FORKS, files=files, seconds=round(total_seconds, 3),
            branch_parallel=True, probes=len(probe_plan), branches=total_forks))
    return files


def combine_replay(part, position, parent_found, probe_plan, branches_by_key, source_files, schedule_desc, read_row):
    """Check the exact parent facts and every independent fork, without publishing a proof.

    read_row verifies one local worker receipt against this exact choice. Import workers report
    the digest of the entire replayed row so their scratch stays bounded even for long games.
    """
    prod = part.source
    require, digest = prod.protocol.require, prod.digest
    branches_mod, comparison = prod.branches, prod.comparison
    s, document, _, probes = _verified_replay_archive(part, position, probe_count=len(probe_plan))
    expected_parent_core, _, v2_sources = _replay_proof_contract(
        part, position, source.PARENT, s, document, probes)
    parent_diff = _diff_exact(parent_found, expected_parent_core, digest=digest)
    require(not parent_diff, f'replay parent proof differs in {", ".join(parent_diff)}')

    expected_branch_keys = {
        (idx, choice_idx)
        for idx, probe in enumerate(probes)
        for choice_idx in range(len(probe['choices']))
    }
    require(isinstance(branches_by_key, dict) and set(branches_by_key) == expected_branch_keys,
            'replay branch set mismatch')

    total_forks = 0
    verified_groups = []
    for idx, (probe_entry, probe, group) in enumerate(zip(probe_plan, probes, document['branches'])):
        expected_entry = dict(
            probe_idx=idx,
            start_sha256=probe['start'],
            tick=probe['tick'],
            tape_frames=probe['tape_frames'],
            choices=list(probe['choices']),
        )
        require(probe_entry == expected_entry, f'replay probe plan mismatch at {idx}')
        again = []
        for choice_idx in range(len(probe['choices'])):
            entry = branches_by_key.get((idx, choice_idx))
            require(entry is not None, f'missing replay branch ({idx}, {choice_idx})')
            again.append(read_row(probe_entry, choice_idx, entry, group[choice_idx]))
        # Exact `proof._fork` invariants.
        require(digest(again) == digest(group), 'a replayed fork ended differently')
        attempts_digest = digest([branches_mod.attempt_record(r) for r in again])
        require(attempts_digest == probe['attempts']
                and digest(comparison.compare(again)) == digest(probe['comparison'])
                and digest(branches_mod.execution_group(again, probe['tick'])) == digest(probe['execution']),
                'a replayed fork contradicts its probe')
        require(len(again) >= 2
                and all(r['start'] == probe['start'] and r['tick'] == probe['tick'] for r in again),
                'replayed fork start/tick mismatch')
        verified_groups.append([again[0]['start'], again[0]['tick'], len(again), attempts_digest])
        total_forks += len(again)

    # Assemble strictly from verified actual parent replay facts + verified replayed branches;
    # never backfill missing parent replay facts from the archive.
    assembled = deepcopy(parent_found)
    assembled['forks'] = total_forks
    assembled['branches'] = True
    if v2_sources is not None:
        envelope = dict(
            schema=v2_sources['schema'],
            role=source.FORKS,
            study=v2_sources['study'],
            job=v2_sources['job'],
            code=v2_sources['code'],
            groups=verified_groups,
        )
        require(not (set(assembled) & set(envelope)),
                'ambiguous overlap between parent replay proof and v2 envelope')
        assembled.update(envelope)

    _, expected_forks_full, _ = _replay_proof_contract(
        part, position, source.FORKS, s, document, probes)
    wanted = part.proof(position, source.FORKS)
    require(not _diff_exact(expected_forks_full, wanted, digest=digest),
            'replay forks proof contract disagrees with producer')
    other = _diff_exact(assembled, wanted, digest=digest)
    require(not other, f'the replay and the archive disagree: {", ".join(other)}')

    after_files, after_sched = _replay_source_descs(part, position)
    require(after_files == source_files and after_sched == schedule_desc,
            'recorded files changed during replay proof assembly')
    return assembled
