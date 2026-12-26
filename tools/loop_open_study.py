"""Open data preparation of one committed sheet: diagnostic cells first, then the formal reference study.

    python -m tools.loop_open_study preview [--output NEW_FILE]
    python -m tools.loop_open_study freeze  --engine DIR --profile DIR --data-root DIR [--part formal]
    python -m tools.loop_open_study collect --part PART --engine DIR --profile DIR --data-root DIR
                                            [--split S] [--upto N] [--max-games N] [--max-minutes M] [--retry-failed]
    python -m tools.loop_open_study replay  --part PART ... [--branches]
    python -m tools.loop_open_study status  --data-root DIR
    python -m tools.loop_open_study quality --data-root DIR [--collection DIR] [--output NEW_FILE]
    python -m tools.loop_open_study fit     --heads clone value ... --collection DIR

PART is the name of a diagnostic cell or `formal`. Every command takes --sheet, by default
experiments/learning/open-study-v1.json. preview, status and quality need no simulator and play nothing.

The sheet fixes all openings, opponents, time limits, probes and rules before the first game. Cells
are collected strictly in its order. One stops as soon as its missing games could no longer let it
pass. The formal study can be frozen only after the rules selected its cell, and freezing also plans
the referee's own sealed openings without recording or opening any.

Games are real and slow. Run them on Dot. A stopped call resumes with the same command. On v1, two
processes may collect the formal study at once only with different --split. For v2, register a fresh
root with tools.loop_open_migrate first. Use one coordinator per study, including serial commands.

quality judges every head by itself. fit repeats that judgement and starts only heads that pass. A
diagnostic cell never fits. training.loop and every other command ask the same rules before they play or
fit the formal study (training/open_data/gate.py), so none of them leads around this one.

Cells that an earlier registered revision recorded are read and judged here, with the proofs it made. They
are continued with that revision only. All cells of a sheet belong to one producer.

No command here opens a test, qualification or sealed game.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
import gzip
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import sys
import time

from training.loop import archive
from training.loop.__main__ import data_root, emit
from training.loop.experiment import Experiment
from training.loop.protocol import digest, load, require, save, unseal
from training.open_data import admission, decision, gate, migration, proofs, sheet as sheets
from training.referee_data import tasks

_RAW_ARCHIVE_READ = archive.read
_MAX_READ_RETRIES = 4


def _sibling(name):
    # AOE2_sim has its own tools package. Load this repository's file by its path.
    spec = spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pilot = _sibling('loop_reference_pilot')
FORMAL = 'formal'
SEALED = 'sealed-schedule.json'
REGISTRATION = 'ab.loop.open-registration.v2'


# --- what the sheet fixes ---

def preview(sheet):
    """Every study this sheet can lead to, with upper bounds. The formal study has the same openings in each variant."""
    cells = {c['name']: sheets.scale(sheets.cell(sheet, c['name'])) for c in sheet['matrix']['cells']}
    formal = [dict(cell=name, mode=mode, **sheets.scale(plan)) for name, mode, plan in sheets.variants(sheet)]
    f = sheet['formal']
    return dict(status='preview', sheet=digest(sheet), opponents=sheet['common']['known'], rules=sheet['matrix']['rules'],
                cells=cells, formal=formal, sealed_families=f['sealed_families'], fork_proof_families=f['fork_proof_families'],
                bounds=dict(matrix_parents=sum(c['max_parents'] for c in cells.values()),
                            matrix_forks=sum(c['max_forks'] for c in cells.values()),
                            formal_parents=max(v['max_parents'] for v in formal),
                            formal_forks=max(v['max_forks'] for v in formal)))


def schedule(sheet):
    """One line per planned game, for reading before anything is frozen."""
    plans = {c['name']: sheets.cell(sheet, c['name']) for c in sheet['matrix']['cells']}
    plans[FORMAL] = sheets.formal(sheet, sheet['matrix']['cells'][0]['name'], sheets.FULL)
    return {name: [dict(position=i, **{k: j[k] for k in ('split', 'seed', 'opponent', 'reverse', 'seat')})
                   for i, j in enumerate(sheets.jobs(plan), 1)] for name, plan in plans.items()}


# --- what is on disk ---

def _base(root):
    return data_root(root)/'training'/pilot.reference.ROOT


def _home(base, plan):
    """The folder of exactly this plan, or None."""
    found = []
    for path in sorted(base.glob(plan['name']+'-*/protocol.json.gz')):
        frozen = archive.read(path)
        if frozen['plan'] == plan:
            require(path.parent.name == f'{plan["name"]}-{digest(frozen)[:16]}', 'folder of another study')
            found.append(path.parent)
    require(len(found) < 2, f'{plan["name"]} was frozen on two builds, use another data root')
    return found[0] if found else None


def _producer(home):
    """(who recorded this study, its code). Every study read here has its frozen order beside it."""
    frozen, order = archive.read(home/'protocol.json.gz'), pilot._frozen_order(home)
    require({k: v for k, v in order.items() if k != 'code'} == pilot._order(frozen, pilot._jobs(frozen)),
            'frozen for other games')
    return proofs.producer(frozen, order), order['code']


def _cells(sheet, base):
    return {c['name']: _home(base, sheets.cell(sheet, c['name'])) for c in sheet['matrix']['cells']}


def diagnosed(sheet, base):
    """The code of all frozen cells of the sheet, or None. Cells of two producers are no one diagnosis."""
    found = [(name, *_producer(home)) for name, home in _cells(sheet, base).items() if home]
    for name, who, _ in found:
        require(who, f'{name} was recorded by a producer that is not registered here')
    require(len({digest(code) for *_, code in found}) < 2, 'the cells were frozen by two producers')
    return found[0][2] if found else None


def _own(sheet, base):
    """Only the producer that froze the cells may freeze or play any of them."""
    for name, home in _cells(sheet, base).items():
        who = 'current' if home is None else _producer(home)[0]
        require(who == 'current', f'{name} was frozen by revision {who}, continue the cells with that checkout')


def _file_desc(path):
    """Real (bytes, sha256) of one file on disk, or None if absent."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, 'rb') as f:
        digest_hex = file_digest(f, 'sha256').hexdigest()
        size = f.tell()
    return size, digest_hex


def _read_doc(path, expected=None):
    """Atomically read `(body, (bytes, sha256))` where digest and canonical unseal come from identical bytes."""
    path = Path(path)
    if archive.read is _RAW_ARCHIVE_READ:
        for _ in range(_MAX_READ_RETRIES):
            with open(path, 'rb') as f:
                raw = f.read()
            desc = len(raw), sha256(raw).hexdigest()
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as gz:
                record = json.load(gz)
            body = unseal(record, expected)
            del raw
            if _file_desc(path) == desc:
                return body, desc
        raise ValueError(f'{path} changed concurrently during read')
    for _ in range(_MAX_READ_RETRIES):
        before = _file_desc(path)
        body = archive.read(path, expected)
        after = _file_desc(path)
        if before is not None and after == before:
            return body, after
    raise ValueError(f'{path} changed concurrently during read')


class Watch:
    """The rows of one cell, re-verified whenever any game file or proof changes."""
    def __init__(self, sheet, name, home):
        self.home = Path(home)
        self.frozen, self._proto_desc = _read_doc(self.home/'protocol.json.gz')
        self.jobs, self.kept, self._kept_inputs = pilot._jobs(self.frozen), {}, {}
        self._keys = [digest(j) for j in self.jobs]
        self._split_jobs = {s: [j for j in self.jobs if j['split'] == s] for s in pilot.SPLITS}
        self.rules = sheet['matrix']['rules']
        self.probes = len(self.frozen['plan']['settings']['probes'])

    def _refresh_protocol(self):
        cur_proto = _file_desc(self.home/'protocol.json.gz')
        if cur_proto != self._proto_desc:
            self.frozen, self._proto_desc = _read_doc(self.home/'protocol.json.gz')
            self.jobs = pilot._jobs(self.frozen)
            self._keys = [digest(j) for j in self.jobs]
            self._split_jobs = {s: [j for j in self.jobs if j['split'] == s] for s in pilot.SPLITS}
            self.probes = len(self.frozen['plan']['settings']['probes'])
            self.kept.clear()
            self._kept_inputs.clear()
        return self._proto_desc

    def _game_inputs(self, i, folder, proto_desc, order_desc, sched_desc):
        key = self._keys[i-1]
        failed = []
        if folder.is_dir():
            with os.scandir(folder) as it:
                for entry in it:
                    if entry.name.startswith('failed-') and entry.name.endswith('.json.gz') and entry.is_file():
                        failed.append(Path(entry.path))
            failed.sort()
        return (
            proto_desc,
            order_desc,
            sched_desc,
            _file_desc(folder/'summary.json.gz'),
            _file_desc(folder/'recording.json.gz'),
            _file_desc(folder/'evidence.json.gz'),
            _file_desc(self.home/'pilot'/proofs.FOLDERS[proofs.PARENT]/f'{key}.json.gz'),
            _file_desc(self.home/'pilot'/proofs.FOLDERS[proofs.FORKS]/f'{key}.json.gz'),
            tuple((p.name, _file_desc(p)) for p in failed),
        )

    def _schedule(self, split, sched_cache):
        if split in sched_cache:
            return sched_cache[split]
        root = self.home/'reference'/split
        sched_path = root/'schedule.json.gz'
        if not sched_path.is_file():
            sched_cache[split] = None
            return None
        spec, sched_desc = _read_doc(sched_path)
        require(spec['pool'] == self.frozen['pool'] and spec['engine'] == self.frozen['engine']
                and spec['jobs'] == self._split_jobs[split], 'archive of another schedule')
        entry = (spec, sched_desc)
        sched_cache[split] = entry
        return entry

    def _read_game(self, i, job, *, spec=None, folder=None, order_box=None):
        root = self.home/'reference'/job['split']
        if spec is None:
            sched_path = root/'schedule.json.gz'
            if not sched_path.is_file():
                s, failed = None, []
            else:
                spec, _ = _read_doc(sched_path)
                require(spec['pool'] == self.frozen['pool'] and spec['engine'] == self.frozen['engine']
                        and spec['jobs'] == self._split_jobs[job['split']], 'archive of another schedule')
                folder = pilot._folder(root, spec, job)
                s, failed = self._state_in_folder(job, folder)
        else:
            s, failed = self._state_in_folder(job, folder)
        row = dict(position=i, job=self._keys[i-1], **{k: job[k] for k in (
            'split', 'family', 'seed', 'opponent', 'reverse', 'seat')},
            state='played' if s else 'failed' if failed else 'pending',
            failures=[dict(error=f['error'], reason=f['reason']) for f in failed])
        if s is None:
            return row
        if order_box is not None and order_box[0] is not None:
            order = order_box[0]
        else:
            order_path = self.home/'pilot'/'order.json.gz'
            require(order_path.is_file(), 'no frozen order beside this study')
            order, _ = _read_doc(order_path)
            if order_box is not None:
                order_box[0] = order
        ev_path = folder/'evidence.json.gz'

        @lru_cache(maxsize=1)
        def load_evidence():
            return _read_doc(ev_path, s['evidence'])[0]

        proved = {role: proofs.problem(self.home, self.frozen, order, job, s, role, load_evidence)
                  for role in proofs.FOLDERS}
        sides = {role: {k: s[role][k] for k in ('target', 'military', 'losses', 'workers', 'income', 'issued', 'paid',
                                                'completed', 'refused')} for role in ('subject', 'opponent')}
        probes = pilot._forks(folder, s)
        ev = load_evidence()
        return dict(
            row, sides=sides, natural=s['ending'] in pilot.NATURAL, status=s['status'], ending=s['ending'],
            seconds=s['seconds'], probes=probes,
            traces={role: {k: s[role][k] for k in ('accepted_trace', 'paid_trace')}
                    for role in ('subject', 'opponent')},
            source=dict({k: s[k] for k in ('match', 'hash', 'evidence', 'recording', 'artifact', 'source')},
                        summary=digest(s)),
            replayed=proved[proofs.PARENT] is None, forks_replayed=proved[proofs.FORKS] is None,
            rejected_proofs={k: v for k, v in proved.items() if v not in (None, 'missing')},
            trajectory=tasks.trajectory(ev['snapshot']['body']),
        )

    def _state_in_folder(self, job, folder):
        if not folder.is_dir():
            return None, []
        failed_paths = []
        has_summary = False
        with os.scandir(folder) as it:
            for entry in it:
                if entry.name == 'summary.json.gz' and entry.is_file():
                    has_summary = True
                elif entry.name.startswith('failed-') and entry.name.endswith('.json.gz') and entry.is_file():
                    failed_paths.append(Path(entry.path))
        failed_paths.sort()
        failed = [_read_doc(p)[0] for p in failed_paths]
        require(all(f['job'] == job for f in failed), 'failure of another game')
        if not has_summary:
            return None, failed
        s, _ = _read_doc(folder/'summary.json.gz')
        require(s['job'] == job and s['pool'] == self.frozen['pool'] and s['engine'] == self.frozen['engine']
                and s['artifact'] == folder.name, 'summary of another game')
        for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
            require(s[role]['target'] == pilot.recorded(s, seat), 'label without its terminal cause')
        return s, failed

    def rows(self):
        proto_desc = self._refresh_protocol()
        order_desc = _file_desc(self.home/'pilot'/'order.json.gz')
        sched_cache, order_box = {}, [None]
        for i, job in enumerate(self.jobs, 1):
            sched = self._schedule(job['split'], sched_cache)
            if sched is None:
                self._kept_inputs.pop(i, None)
                self.kept[i] = dict(position=i, job=self._keys[i-1],
                                    **{k: job[k] for k in ('split', 'family', 'seed', 'opponent', 'reverse', 'seat')},
                                    state='pending', failures=[])
                continue
            spec, sched_desc = sched
            root = self.home/'reference'/job['split']
            folder = pilot._folder(root, spec, job)
            if folder.is_dir() and (folder/'summary.json.gz').is_file():
                inputs = self._game_inputs(i, folder, proto_desc, order_desc, sched_desc)
                if (self.kept.get(i, {}).get('state') == 'played'
                        and self._kept_inputs.get(i) == inputs
                        and None not in inputs[3:6]):
                    continue
                row = self._read_game(i, job, spec=spec, folder=folder, order_box=order_box)
                after_inputs = self._game_inputs(
                    i, folder, _file_desc(self.home/'protocol.json.gz'),
                    _file_desc(self.home/'pilot'/'order.json.gz'), _file_desc(root/'schedule.json.gz'))
                self.kept[i] = deepcopy(row)
                if row.get('state') == 'played' and after_inputs == inputs:
                    self._kept_inputs[i] = inputs
                else:
                    self._kept_inputs.pop(i, None)
            else:
                self._kept_inputs.pop(i, None)
                self.kept[i] = self._read_game(i, job, spec=spec, folder=folder, order_box=order_box)
        return [deepcopy(self.kept[i]) for i in range(1, len(self.jobs)+1)]

    def _read(self, i, job):
        return self._read_game(i, job)

    def verdict(self):
        return decision.verdict(self.rows(), self.rules, self.probes)


def _cell_verdicts(sheet, base):
    cells = _cells(sheet, base)
    found = [(name, *_producer(home)) for name, home in cells.items() if home]
    for name, who, _ in found:
        require(who, f'{name} was recorded by a producer that is not registered here')
    require(len({digest(code) for *_, code in found}) < 2, 'the cells were frozen by two producers')
    code = found[0][2] if found else None
    out = {}
    for c in sheet['matrix']['cells']:
        home = cells[c['name']]
        played = home is not None and any((home/'reference').glob('*/games/*/summary.json.gz'))
        require(home is None or not pilot._later(home), 'a later stage touched this diagnostic cell')
        out[c['name']] = Watch(sheet, c['name'], home).verdict() if played else None
    return out, code


def verdicts(sheet, base):
    return _cell_verdicts(sheet, base)[0]


def status(sheet, base):
    found = verdicts(sheet, base)
    step = decision.decide(sheet, found)
    home = _formal(sheet, base, step)[1] if step['status'] == 'selected' else None
    return dict(step, cells=found, formal=home and str(home))


def _formal(sheet, base, step):
    """(plan, folder or None) of the one formal study that the diagnosis selected."""
    require(step['status'] == 'selected', f'the diagnosis selected no formal study yet: {step["status"]}')
    plan = sheets.formal(sheet, step['cell'], step['mode'])
    return plan, _home(base, plan)


def _diagnose(sheet, base):
    found, code = _cell_verdicts(sheet, base)
    return decision.decide(sheet, found), code


def diagnosis(sheet, base):
    """(next step, diagnosis producer code) derived together in one verified pass over all cells."""
    base = Path(base)
    names = [c['name'] for c in sheet['matrix']['cells']]
    roots = [p for n in names for p in sorted(base.glob(n+'-*'))]
    return gate.once(('diagnosis', digest(sheet), str(base.resolve())), roots,
                     lambda: _diagnose(sheet, base))


def decided(sheet, base):
    """The one next step by the rules, from the files of all cells."""
    return diagnosis(sheet, base)[0]


# --- freeze, collect, replay ---

def _experiment(plan, args, base):
    pilot.reference.use_engine(args.engine)
    return Experiment(pilot.reference.build(plan, args.profile), base, progress=emit)


@contextmanager
def _freezing(sheet, run):
    """A first freeze has no study folder yet. Take the same lock without opening a desk."""
    if digest(sheet) != migration.TARGET_ID:
        yield migration.guard(run)
        return
    from training.open_parallel import guard, ledger
    migration.guard(run)
    held = guard.lock(ledger.Desk(run.base, run.home).folder/'coordinator.lock')
    require(held is not None, f'another coordinator works on {run.home.name}')
    with held, migration.writes(run):
        yield migration.guard(run)


def freeze_formal(sheet, run, step, code=None):
    """Fix the study, its order and the referee's sealed openings. Records and opens no game."""
    from training.referee_data import collection
    # Written first: without it neither this nor any other command may freeze the study.
    with _freezing(sheet, run) as origin:
        if code is None:
            code = diagnosed(sheet, run.base)
        selected = gate.selection(sheet, run.study.id, step, code)
        archive.write(run.home/'open'/gate.SELECTION, selected)
        out = pilot.freeze(run)
        path = run.home/'open'/SEALED
        if path.exists():
            collection.check_sealed_schedule(load(path), collection.Frozen.open(run.home))
        else:
            schedule = collection.plan_sealed(run.home, sheet['formal']['sealed_families'])
            migration.recheck(run)
            save(path, schedule)
        record = dict(
            schema=REGISTRATION, sheet=digest(sheet), study=run.study.id, cell=step['cell'], mode=step['mode'],
            decision=step, selection=digest(selected), sealed=digest(load(path)),
            **({'migration': origin} if origin else {}))
        archive.write(run.home/'open'/gate.REGISTRATION, record)
        return dict(out, sealed_schedule=str(path))


def freeze(sheet, args, base):
    inputs = migration.pin(base) if digest(sheet) == migration.TARGET_ID else None

    def experiment(plan):
        run = _experiment(plan, args, base)
        if inputs is not None:
            run._migration_inputs = inputs
        return run

    if args.part == FORMAL:
        step, code = diagnosis(sheet, base)
        plan, home = _formal(sheet, base, step)
        if inputs is not None and home is not None and os.path.lexists(home/'open'/gate.REGISTRATION):
            inputs.pin(home/'open'/gate.REGISTRATION, single=True)
        run = experiment(plan)
        require(home in (None, run.home), f'{home} holds this study from another producer, use another data root')
        return freeze_formal(sheet, run, step, code=code)
    names = [c['name'] for c in sheet['matrix']['cells']]
    require(args.part is None or args.part in names, 'no such part of this sheet')
    _own(sheet, base)
    # Reserves openings only. Which cell may play is decided later, by the rules.
    cells = []
    for name in names:
        if args.part in (None, name):
            run = experiment(sheets.cell(sheet, name))
            with _freezing(sheet, run):
                cells.append(pilot.freeze(run))
    return dict(status='frozen', cells=cells)


class Budget:
    """Ends a call before the next new game. A running game is never cut."""
    def __init__(self, games=None, minutes=None, also=None):
        require(games is None or games > 0, 'invalid game budget')
        require(minutes is None or minutes > 0, 'invalid time budget')
        self.games, self.also, self.started, self.why = games, also, 0, None
        self.until = None if minutes is None else time.monotonic()+60*minutes

    def __call__(self):
        if self.games is not None and self.started >= self.games:
            self.why = 'max-games'
        elif self.until is not None and time.monotonic() >= self.until:
            self.why = 'max-minutes'
        elif self.also is not None and self.also():
            self.why = 'cell-decided'
        self.started += self.why is None
        return self.why is not None


def _run(sheet, args, base, *, fit=False):
    """(experiment, watch or None) of a frozen part, rebuilt from its inputs and compared before any write."""
    inputs = migration.pin(base) if not fit and digest(sheet) == migration.TARGET_ID else None
    if args.part == FORMAL:
        plan, home = _formal(sheet, base, decided(sheet, base))
        watch = None
    else:
        plan = sheets.cell(sheet, args.part)
        home = _home(base, plan)
        _own(sheet, base)
        watch = home and Watch(sheet, args.part, home)
    require(home is not None, 'freeze this part first')
    if args.part == FORMAL:
        if inputs is not None:
            inputs.pin(home/'open'/gate.REGISTRATION, single=True)
        registered(sheet, home)
    run = pilot.reference.prepare(home, 'train', plan=plan, engine=args.engine, profile=args.profile, progress=emit)
    if inputs is not None:
        inputs.check()
        run._migration_inputs = inputs
    return run, watch


def _scope(run, args):
    count = sum(args.split in (None, j['split']) for j in pilot._jobs(run.study.frozen))
    return dict(upto=count if args.upto is None else args.upto, split=args.split, brief=True)


@contextmanager
def _writer(sheet, run, args):
    """Serial v2 commands share the coordinator's lock and respect its offline leases."""
    if digest(sheet) != migration.TARGET_ID:
        yield
        return
    from training.loop import protocol
    from training.open_parallel import ledger, shard
    run._permit('reference')
    binding = dict(study=run.study.id, code=pilot.build_id())
    desk = ledger.Desk(run.base, run.home).open('serial', binding, recheck=lambda: migration.recheck(run))
    try:
        leased = shard.open_positions(desk, protocol, binding)
        scope = _scope(run, args)
        jobs = pilot._jobs(run.study.frozen)
        positions = [i for i, j in enumerate(jobs, 1) if args.split in (None, j['split'])]
        require(set(positions[:scope['upto']]).isdisjoint(leased), 'task leased to an offline shard')
        run._permit('reference')
        with migration.writes(run):
            yield
    finally:
        desk.close()


def collect(sheet, args, base):
    if args.part != FORMAL:
        step = decided(sheet, base)
        require(step['next'] == args.part, f'the rules do not allow this cell now, next: {step["next"] or step["status"]}')
    run, watch = _run(sheet, args, base)
    budget = Budget(args.max_games, args.max_minutes, watch and (lambda: decision.finished(watch.verdict())))
    with _writer(sheet, run, args):
        done = pilot.collect(run, retry=args.retry_failed, stop=budget, **_scope(run, args))
    return dict(done, started=budget.started, stopped=budget.why, verdict=watch and watch.verdict())


def replay(sheet, args, base):
    run, watch = _run(sheet, args, base)
    budget = Budget(args.max_games, args.max_minutes)
    with _writer(sheet, run, args):
        done = pilot.replay(run, branches=args.branches, stop=budget, **_scope(run, args))
    # A row read before its proof existed says so. Read the finished rows once more.
    return dict(done, started=budget.started, stopped=budget.why,
                verdict=watch and Watch(sheet, args.part, watch.home).verdict())


# --- what each head may do ---

def _check_registered(sheet, home):
    record = archive.read(home/'open'/gate.REGISTRATION)
    frozen = archive.read(home/'protocol.json.gz')
    require(record['schema'] == REGISTRATION and record['sheet'] == digest(sheet) and record['study'] == digest(frozen)
            and frozen['plan'] == sheets.formal(sheet, record['cell'], record['mode'])
            and record['selection'] == digest(archive.read(home/'open'/gate.SELECTION))
            and record['sealed'] == digest(load(home/'open'/SEALED)), 'the registration describes another study')
    require(_producer(home)[0] == 'current', 'formal data of another producer, it is never joined with this one')
    if record['sheet'] == migration.TARGET_ID:
        migration.check_record(record['migration'], frozen['plan'], record['study'], frozen['engine'])
        require(load(home/'open'/SEALED)['seeds'] == migration.allocation(sheet)[sheet['formal']['name']]['referee'],
                'changed referee opening allocation')
    return record


def registered(sheet, home):
    """The registration written before the first formal game, still true for the files beside it."""
    home = Path(home)
    roots = [home/'open'/gate.REGISTRATION, home/'protocol.json.gz', home/'open'/gate.SELECTION,
             home/'open'/SEALED, home/'pilot'/'order.json.gz']
    return gate.once(('registered-record', digest(sheet), str(home.resolve())), roots,
                     lambda: _check_registered(sheet, home))


def _referee(home, folder):
    """Why the referee's own formal fit may not start. Its thresholds are those of its own plan."""
    if folder is None:
        return ['no-collection-proof']
    from training.referee_value import study as referee
    run = referee.Study(folder/'package', referee.load_plan(), folder.parent/'unused', collection=folder, sources=home)
    why = list(run.describe()['formal']['reasons'])
    plan = run.collection['sealed_schedule']
    if plan is None or digest(plan) != digest(load(home/'open'/SEALED)):
        why.append('other-sealed-schedule')
    return why


def _reports(home, folder):
    """Everything a verdict needs, read from the study and the collection. A later stage changes none of it."""
    from training.referee_data import joint
    roots = [home/'protocol.json.gz', *(home/'reference'/s for s in pilot.SPLITS), home/'pilot',
             home/'open'/gate.REGISTRATION, home/'open'/SEALED, *([folder] if folder else [])]
    return gate.once(('reports', str(home), str(folder)), roots, lambda: (
        pilot.report(home), joint.report(home, folder), pilot.support.report(home), _referee(home, folder)))


def quality(sheet, base, folder=None):
    """The report before any formal fit: counts, reasons and one verdict per head. Starts nothing."""
    step = decided(sheet, base)
    plan, home = _formal(sheet, base, step)
    require(home is not None, 'the formal study is not frozen')
    folder = folder and Path(folder).resolve()
    record = registered(sheet, home)
    collected, shared, support, referee = _reports(home, folder)
    verdict = admission.judge(sheet, plan=plan, registration=record, decision=step, collected=collected, joint=shared,
                              support=support, referee=referee)
    return dict(status='COMPLETE' if len(verdict['admitted']) == len(admission.HEADS) else 'INCOMPLETE', home=str(home),
                admission=verdict, partitions=shared['partitions'], seats=collected['splits'],
                repeats=collected['repeats'], problems=shared['problems'], rejected_proofs=[
                    dict(position=g['position'], split=g['split'], **g['rejected_proofs'])
                    for g in collected['games'] if g.get('rejected_proofs')], limits={
                    k: h['limits'] for k, h in support['heads'].items()})


def fit(sheet, args, base):
    """Start the asked policy, value and Q fits, if every one of them is admitted now."""
    found = quality(sheet, base, args.collection)
    admission.allow(found['admission'], args.heads)
    run, _ = _run(sheet, argparse.Namespace(part=FORMAL, engine=args.engine, profile=args.profile), base, fit=True)
    if digest(sheet) == migration.TARGET_ID:
        if os.path.lexists(base/migration.MARKER):
            migration.guard(run, freeze=False)
        else:
            run._fit_registration = _sibling('loop_open_transfer').fit_registration(run)
    try:
        record = gate.admitted(found['admission'], args.heads, args.collection and Path(args.collection).resolve())
        archive.write(run.home/'open'/f'admission-{digest(record)[:16]}.json.gz', record)
        return dict(status='fitted', heads=run.fit_heads(tasks=tuple(args.heads), parallel=args.parallel_heads))
    finally:
        if hasattr(run, '_fit_registration'):
            del run._fit_registration


def arguments(argv):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_open_study', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('preview', 'freeze', 'collect', 'replay', 'status', 'quality', 'fit'):
        sub = stages.add_parser(name)
        sub.add_argument('--sheet', type=Path, default=sheets.DEFAULT)
        if name != 'preview':
            sub.add_argument('--data-root', type=Path)
        if name in ('freeze', 'collect', 'replay', 'fit'):
            sub.add_argument('--engine', type=Path, required=True)
            sub.add_argument('--profile', type=Path, required=True)
        if name in ('freeze', 'collect', 'replay'):
            sub.add_argument('--part', required=name != 'freeze', help='a cell of the sheet, or formal')
        if name in ('collect', 'replay'):
            sub.add_argument('--split', choices=pilot.SPLITS)
            sub.add_argument('--upto', type=int, help='only the first N games of the frozen order, or of --split')
            sub.add_argument('--max-games', type=int, help='start at most N new games in this call')
            sub.add_argument('--max-minutes', type=float, help='start no new game after this time')
        if name == 'collect':
            sub.add_argument('--retry-failed', action='store_true')
        if name == 'replay':
            sub.add_argument('--branches', action='store_true', help='also play every Q fork again')
        if name in ('preview', 'quality'):
            sub.add_argument('--output', type=Path, help='new file: every planned game, or the whole report')
        if name in ('quality', 'fit'):
            sub.add_argument('--collection', type=Path, help='the referee data collected from this study')
        if name == 'fit':
            sub.add_argument('--heads', nargs='+', required=True, choices=admission.SEATS)
            sub.add_argument('--parallel-heads', type=int, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    sheet = sheets.load(args.sheet)
    require(args.stage in ('preview', 'status') or sheets.FOLDER in Path(args.sheet).resolve().parents,
            'only a committed sheet may be used')
    if args.stage == 'preview':
        if args.output is not None:
            require(not args.output.exists(), 'the output already exists')
            args.output.write_text(json.dumps(schedule(sheet), indent=1), encoding='utf8')
        print(json.dumps(preview(sheet), indent=2))
        return 0
    base = _base(args.data_root)
    if args.stage == 'status':
        print(json.dumps(status(sheet, base), indent=2))
        return 0
    if args.stage == 'quality':
        require(args.output is None or not args.output.exists(), 'the output already exists')
        found = quality(sheet, base, args.collection)
        if args.output is not None:
            save(args.output, found)
        print(json.dumps(found, indent=2, sort_keys=True))
        return 0 if found['status'] == 'COMPLETE' else 3
    emit(dict(freeze=freeze, collect=collect, replay=replay, fit=fit)[args.stage](sheet, args, base))
    return 0


if __name__ == '__main__':
    sys.exit(main())
