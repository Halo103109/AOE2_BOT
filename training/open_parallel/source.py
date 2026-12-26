"""The code that owns a recorded study, and one frozen part of it.

The producer is this checkout, or the clean checkout of a registered earlier revision. All of its
packages come from that one folder. Neither its files nor its modules are changed.
"""
from __future__ import annotations

from argparse import Namespace
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import deepcopy
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import sys

from . import cache, ledger, safeio

OWN = Path(__file__).resolve().parents[2]
# Earlier producers whose unfinished diagnosis may be continued: revision -> digest of its training/loop.
EARLIER = {'52e5426e4158b34be2e2a225127cae9f64ab4703': 'fc0b8b75755b340b6633433c789dffaeb5f1662f281000b81e04c7f0fe521f1d'}
GAME, PARENT, FORKS = 'game', 'parent', 'forks'
KINDS = (GAME, PARENT, FORKS)
FOLDERS = {PARENT: 'replayed', FORKS: 'replayed-forks'}
SPLITS = ('train', 'dev', 'calibration')
SCHEDULE = 'schedule.json.gz'
FILES = ('evidence.json.gz', 'recording.json.gz', 'summary.json.gz')     # one recorded game, no more and no less
COPIES = ('protocol.json.gz', 'pilot/order.json.gz')                    # what a stage has beside its results
MAX_SCHED_CACHE = 32
MAX_CLAIM_RETRIES = 4


def _same_path(a, b):
    pa, pb = Path(a), Path(b)
    return pa.name == pb.name and pa.parent.resolve() == pb.parent.resolve()


def _order_key(path, desc):
    if desc is None:
        return None
    return (os.path.abspath(path), desc['bytes'], desc['sha256'])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _git(root, *args):
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def checkout(root):
    """(folder, revision or None, whether tracked files were changed). An earlier producer must be exact."""
    root = Path(root).resolve()
    head = _git(root, 'rev-parse', 'HEAD')
    changed = _git(root, 'status', '--porcelain', '--untracked-files=no')
    if root != OWN:
        require(head in EARLIER, f'{root} is no registered producer checkout, found revision {head}')
        require(changed == '', f'{root} has changed files, use a clean checkout of {head[:8]}')
    return root, head, changed != ''


class Source:
    """The modules of one producer, loaded once per process."""
    def __init__(self, root=OWN):
        self.root, self.revision, self.changed = checkout(root)
        for name, module in list(sys.modules.items()):
            require(name.partition('.')[0] != 'training' or name == 'training' or self._mine(module),
                    f'{name} was already loaded from another checkout')
        # Neither this checkout nor its tools folder may fill a gap in an older producer.
        sys.path[:] = [str(self.root), *(p for p in sys.path
                                         if Path(p or '.').resolve() not in (OWN, OWN/'tools', self.root, self.root/'tools'))]
        if not any(name.startswith('training.') for name in sys.modules):
            sys.modules.pop('training', None)       # a namespace that was looked up on the old path
        self.tool = self._tool()
        self.pilot, self.sheets, self.decision = self.tool.pilot, self.tool.sheets, self.tool.decision
        self.archive, self.digest = self.tool.archive, self.tool.digest
        self.proof, self.pool = (import_module('training.loop.'+n) for n in ('proof', 'pool'))
        self.protocol = import_module('training.loop.protocol')
        self.shards = import_module('training.loop.shards')
        self.data = import_module('training.loop.data')
        self.games = import_module('training.loop.games')
        self.branches = import_module('training.loop.branches')
        self.runner = import_module('training.loop.runner')
        self.identity = import_module('training.loop.identity')
        self.response = import_module('training.loop.response')
        self.comparison = import_module('training.loop.comparison')
        self.splits = import_module('training.loop.splits')
        self.seats = import_module('training.referee_data.seats')
        self.tasks = import_module('training.referee_data.tasks')
        self.gate = getattr(self.tool, 'gate', None)
        # Only the producer after the earlier ones checks proofs as a whole.
        self.proofs = getattr(self.pilot, 'proofs', None)
        for name, module in list(sys.modules.items()):
            require(not name.startswith('training.') or self._mine(module), f'{name} is not from {self.root}')
        self.loop = self.pool._tree(self.root/'training/loop')
        require(self.root == OWN or self.loop == EARLIER[self.revision], 'the producer has other files than its revision')
        self._raw_archive_read = self.archive.read
        self._session = None
        self._read_cache = None
        self._session_stats = None
        self._watch_patched = set()
        self._diagnosing = ContextVar('formal_diagnosis', default=None)

    def _mine(self, module):
        path = getattr(module, '__file__', None)
        return path is not None and self.root in Path(path).resolve().parents

    def _tool(self):
        spec = spec_from_file_location('loop_open_study', self.root/'tools/loop_open_study.py')
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def base(self, data_root):
        return self.tool._base(data_root)

    def describe(self):
        return dict(root=str(self.root), revision=self.revision, changed=self.changed, loop=self.loop)

    @contextmanager
    def _read_cache_scope(self, read_cache, *, desc_map=None):
        """Temporarily serve archive.read / proof.read through a bounded in-process ReadCache."""
        if read_cache is None or self.archive.read is not self._raw_archive_read:
            yield
            return
        archive_mod, proof_mod = self.archive, self.proof
        orig_read, orig_proof_read = archive_mod.read, proof_mod.read

        def cached_read(path, expected=None):
            return read_cache.read(orig_read, Path(path), expected)

        archive_mod.read = cached_read
        proof_mod.read = cached_read
        try:
            yield
        finally:
            archive_mod.read = orig_read
            proof_mod.read = orig_proof_read

    def attach_session(self, session, *, read_cache=None, stats=None):
        """Wire the session and the scoped formal diagnosis into the producer's tool.Watch.

        Registration and data admission in gate.py remain untouched and always read original files directly.
        """
        self._session = session
        if read_cache is not None:
            self._read_cache = read_cache
        if stats is not None:
            self._session_stats = stats
        self._patch_watch(self.tool.Watch)

    def _patch_watch(self, watch_cls):
        if watch_cls in self._watch_patched:
            return
        self._watch_patched.add(watch_cls)
        orig_verdict = watch_cls.verdict
        orig_rows = watch_cls.rows
        orig_read = watch_cls._read
        src = self

        def _watch_meta(watch):
            order_path = watch.home/'pilot/order.json.gz'
            proto_path = watch.home/'protocol.json.gz'
            if not order_path.is_file() or not proto_path.is_file():
                return None
            proto_desc = ledger.describe(proto_path)
            order_desc = ledger.describe(order_path)
            meta = getattr(watch, '_op_meta', None)
            if meta is not None and meta['study_files'] == (proto_desc, order_desc):
                return meta
            rc = src._read_cache
            if rc is not None:
                frozen, proto_desc = rc.read_with_desc(src._raw_archive_read, proto_path)
                order, order_desc = rc.read_with_desc(src._raw_archive_read, order_path)
            else:
                frozen = src.archive.read(proto_path)
                proto_desc = ledger.describe(proto_path)
                order = src.archive.read(order_path)
                order_desc = ledger.describe(order_path)
            if meta is None or meta['study_files'][0] != proto_desc:
                watch.frozen = frozen
                watch.jobs = src.pilot._jobs(frozen)
                watch.probes = len(frozen['plan']['settings']['probes'])
                watch.kept.clear()
                kept_inputs = getattr(watch, '_op_kept_inputs', None)
                if kept_inputs is not None:
                    kept_inputs.clear()
            keys = [src.digest(j) for j in watch.jobs]
            if order.get('jobs') != keys:
                return None
            binding = dict(study=src.digest(watch.frozen), code=order['code'])
            split_jobs = {s: [j for j in watch.jobs if j['split'] == s] for s in SPLITS}
            meta = dict(binding=binding, keys=keys, split_jobs=split_jobs,
                        study_files=(proto_desc, order_desc))
            watch._op_meta = meta
            return meta

        def _fast_schedule(watch, meta, split, sched_cache):
            root = watch.home/'reference'/split
            sched_path = root/SCHEDULE
            if not sched_path.is_file():
                return None, None
            rc = src._read_cache
            if rc is not None:
                spec, desc = rc.read_with_desc(src._raw_archive_read, sched_path)
            else:
                spec = src.archive.read(sched_path)
                desc = ledger.describe(sched_path)
            key = (os.path.abspath(sched_path), desc['bytes'], desc['sha256'])
            hit = sched_cache.get(key)
            if hit is None:
                require(spec['pool'] == watch.frozen['pool'] and spec['engine'] == watch.frozen['engine']
                        and spec['jobs'] == meta['split_jobs'][split], 'archive of another schedule')
                hit = (spec, desc)
                sched_cache[key] = hit
            return hit

        def _compute_row(watch, i, job, desc_map=None):
            """Compute a row directly from real original study files with in-process decompression reuse."""
            session, rc = src._session, src._read_cache
            with src._read_cache_scope(rc, desc_map=desc_map):
                if src.proofs is None and session is not None:
                    # Earlier producer (52e5426e): pilot._game does not read evidence.json.gz; reuse
                    # trajectory ONLY if THIS process already verified this exact evidence file.
                    row = src.pilot._game(watch.home, watch.frozen, i, job)
                    if row.get('state') != 'played':
                        return row
                    ev_path = watch.home/'reference'/job['split']/'games'/row['source']['artifact']/'evidence.json.gz'
                    ev_desc = ledger.describe(ev_path)
                    traj = session.lookup_trajectory(ev_path, ev_desc, row['source']['evidence'])
                    if traj is None:
                        if rc is not None:
                            ev, actual_ev_desc = rc.read_with_desc(
                                src._raw_archive_read, ev_path, row['source']['evidence'])
                            traj = src.tasks.trajectory(ev['snapshot']['body'])
                            session.remember_trajectory(
                                ev_path, actual_ev_desc, row['source']['evidence'], traj)
                        else:
                            ev = src.archive.read(ev_path, row['source']['evidence'])
                            traj = src.tasks.trajectory(ev['snapshot']['body'])
                    return dict(row, trajectory=traj)
                return orig_read(watch, i, job)

        def _lookup_row(watch, meta, i, job, folder, study_files, sched_desc, desc_map=None):
            session = src._session
            if session is None:
                return None, None
            desc_fn = (lambda p: desc_map[Path(p)]) if desc_map is not None else ledger.describe
            try:
                inputs = cache.game_inputs(
                    watch.home, job['split'], meta['keys'][i-1], folder,
                    describe=desc_fn, study_files=study_files, schedule_desc=sched_desc)
            except OSError:
                return None, None
            hit = session.lookup_row(watch.home.name, meta['binding'], i, meta['keys'][i-1],
                                     job['split'], folder.name, inputs)
            return hit, inputs

        def rows(watch):
            # During diagnosis, the original Watch methods use the gate's exact
            # inventory. The session fast path would reopen paths outside it.
            if src._diagnosing.get() is not None:
                return orig_rows(watch)
            kept_inputs = getattr(watch, '_op_kept_inputs', None)
            if kept_inputs is None:
                kept_inputs = {}
                watch._op_kept_inputs = kept_inputs
            session = src._session
            if session is None:
                if src.proofs is None:
                    # 52e5426e's original Watch.rows skips played games without rechecking proofs.
                    watch.kept.clear()
                    kept_inputs.clear()
                return orig_rows(watch)
            meta = _watch_meta(watch)
            if meta is None:
                if src.proofs is None:
                    watch.kept.clear()
                    kept_inputs.clear()
                return orig_rows(watch)
            sched_cache = {}
            study_files = meta['study_files']
            candidates = []     # (i, job, folder, sched_desc)
            paths_to_hash = []
            # Re-verify real input digests for EVERY game (including already-played rows in watch.kept)
            # so any proof deletion, addition, recompression or file change takes effect immediately.
            for i, job in enumerate(watch.jobs, 1):
                spec, sched_desc = _fast_schedule(watch, meta, job['split'], sched_cache)
                if spec is None:
                    kept_inputs.pop(i, None)
                    watch.kept[i] = dict(position=i, job=meta['keys'][i-1],
                                         **{k: job[k] for k in ('split', 'family', 'seed', 'opponent', 'reverse', 'seat')},
                                         state='pending', failures=[])
                    continue
                art = src.digest(dict(pool=spec['pool'], job=job, options=spec['settings']))
                folder = watch.home/'reference'/job['split']/'games'/art
                if not folder.is_dir():
                    kept_inputs.pop(i, None)
                    watch.kept[i] = dict(position=i, job=meta['keys'][i-1],
                                         **{k: job[k] for k in ('split', 'family', 'seed', 'opponent', 'reverse', 'seat')},
                                         state='pending', failures=[])
                    continue
                if all((folder/n).is_file() for n in FILES):
                    candidates.append((i, job, folder, sched_desc))
                    paths_to_hash.extend(folder/n for n in FILES)
                    for role in (PARENT, FORKS):
                        pf = cache.proof_file(watch.home, meta['keys'][i-1], role)
                        if pf.is_file():
                            paths_to_hash.append(pf)
                    paths_to_hash.extend(cache.failed_files(folder))
                else:
                    kept_inputs.pop(i, None)
                    watch.kept[i] = orig_read(watch, i, job)
            desc_map = cache.describe_many(paths_to_hash) if paths_to_hash else {}
            stats = src._session_stats
            for i, job, folder, sched_desc in candidates:
                hit, inputs = _lookup_row(watch, meta, i, job, folder, study_files, sched_desc, desc_map)
                if (inputs is not None
                        and watch.kept.get(i, {}).get('state') == 'played'
                        and kept_inputs.get(i) == inputs):
                    if stats is not None:
                        stats['rows_cached'] = stats.get('rows_cached', 0) + 1
                    continue
                if hit is not None:
                    watch.kept[i] = hit
                    if inputs is not None:
                        kept_inputs[i] = deepcopy(inputs)
                    if stats is not None:
                        stats['rows_cached'] = stats.get('rows_cached', 0) + 1
                    continue
                row = _compute_row(watch, i, job, desc_map=desc_map)
                watch.kept[i] = deepcopy(row)
                if stats is not None:
                    stats['rows_computed'] = stats.get('rows_computed', 0) + 1
                if row.get('state') == 'played' and inputs is not None:
                    try:
                        after = cache.game_inputs(watch.home, job['split'], meta['keys'][i-1], folder)
                    except OSError:
                        after = None
                    if after == inputs:
                        kept_inputs[i] = deepcopy(inputs)
                        if watch.home.name != 'study':
                            session.remember_row(watch.home.name, meta['binding'], i, meta['keys'][i-1],
                                                 job['split'], folder.name, inputs, row)
                    else:
                        kept_inputs.pop(i, None)
                else:
                    kept_inputs.pop(i, None)
            return [deepcopy(watch.kept[i]) for i in range(1, len(watch.jobs)+1)]

        def read_one(watch, i, job):
            if src._diagnosing.get() is not None:
                return orig_read(watch, i, job)
            session = src._session
            if session is None:
                return orig_read(watch, i, job)
            meta = _watch_meta(watch)
            if meta is None:
                return orig_read(watch, i, job)
            sched_cache = {}
            spec, sched_desc = _fast_schedule(watch, meta, job['split'], sched_cache)
            if spec is None:
                return orig_read(watch, i, job)
            art = src.digest(dict(pool=spec['pool'], job=job, options=spec['settings']))
            folder = watch.home/'reference'/job['split']/'games'/art
            if not all((folder/n).is_file() for n in FILES):
                return orig_read(watch, i, job)
            study_files = meta['study_files']
            hit, inputs = _lookup_row(watch, meta, i, job, folder, study_files, sched_desc)
            if hit is not None:
                if src._session_stats is not None:
                    src._session_stats['rows_cached'] = src._session_stats.get('rows_cached', 0) + 1
                return hit
            row = _compute_row(watch, i, job)
            if src._session_stats is not None:
                src._session_stats['rows_computed'] = src._session_stats.get('rows_computed', 0) + 1
            if row.get('state') == 'played' and inputs is not None and watch.home.name != 'study':
                try:
                    after = cache.game_inputs(watch.home, job['split'], meta['keys'][i-1], folder)
                except OSError:
                    after = None
                if after == inputs:
                    session.remember_row(watch.home.name, meta['binding'], i, meta['keys'][i-1],
                                         job['split'], folder.name, inputs, row)
            return row

        def verdict(watch):
            audit = src._diagnosing.get()
            return orig_verdict(watch) if audit is None else audit.verdict(watch, orig_verdict)

        watch_cls.verdict = verdict
        watch_cls.rows = rows
        watch_cls._read = read_one


def pilot_plan(source, path):
    """A plan without a sheet. A cell has rules about its turn and its end, which a plan file would hide."""
    plan, sheets, digest = json.loads(safeio.read(path)), source.sheets, source.digest
    require(plan.get('purpose') == 'reference-pilot', 'a plan file must be a pilot, name a formal study by its sheet')
    for known in sorted(sheets.FOLDER.glob('open-study-*.json')):
        s = sheets.load(known)
        require(all(digest(plan) != digest(sheets.cell(s, c['name'])) for c in s['matrix']['cells']),
                'this plan is a cell of a sheet, use --part so that its rules apply')
    return plan


class Part:
    """One frozen study: a cell of a committed sheet, its formal study, or a pilot plan without a sheet.

    engine=None gives a view for reports. It can neither play nor check a worker's files.
    """
    history = None
    marker = None

    def __init__(self, source, base, *, sheet=None, part=None, plan=None, engine=None, profile=None,
                 session=None, read_cache=None, for_worker=False, read_only=False):
        from .initialization import Inputs
        self.source, self.base, self.name = source, Path(base).absolute(), part
        self._inputs = inputs = Inputs(source)
        self._read_only = bool(read_only)
        self.session = session if session is not None else cache.SessionCache()
        self._read_cache = read_cache if read_cache is not None else cache.ReadCache()
        self.source.attach_session(self.session, read_cache=self._read_cache)
        tool, sheets = source.tool, source.sheets
        self.watch = self.run = self._pool = None
        if plan is not None:
            with inputs.sheets():
                self.sheet, wanted = None, pilot_plan(source, inputs.pin(plan))
        else:
            self.path = Path(sheet or sheets.DEFAULT).absolute()
            self.sheet = inputs.sheet(self.path)
            migration = getattr(tool, 'migration', None)
            if migration is not None and source.digest(self.sheet) == migration.TARGET_ID:
                # A coordinator owns the registered root. It must never fall back
                # to the registration-only copy used by a transferred study.
                self.marker = inputs.pin(self.base/migration.MARKER)
                require(safeio.info(self.marker).st_nlink == 1, 'linked migration marker')
            if part == tool.FORMAL:
                from .history import History
                self.history = History(self)
                decision = self.step()
                with self.history.gate_reads():
                    wanted, self.home = tool._formal(self.sheet, self.base, decision)
            else:
                wanted = sheets.cell(self.sheet, part)
        if self.history is None:
            own = not read_only and engine is not None and self.sheet is not None and hasattr(tool, '_own')
            names = [c['name'] for c in self.sheet['matrix']['cells']] if own else [wanted['name']]
            with inputs.cells(self.base, names, orders=own):
                self.home = tool._home(self.base, wanted)
                if own:
                    tool._own(self.sheet, self.base)
        require(self.home is not None, 'freeze this part first')
        for rel in COPIES:
            inputs.pin(self.home/rel)
        if self.marker is not None:
            self.check_migration()
            self._check_migration(wanted)
        frozen_override = None
        if engine is not None:
            with inputs.reference(profile, home=self.home, plan=wanted) as read:
                if self.history is not None:
                    with self.history.gate_reads():
                        tool.registered(self.sheet, self.home)
                elif read_only and self.sheet is not None and source.proofs is not None:
                    frozen_override = self._earlier_cell(wanted, engine, profile, read)
                if self.run is None:
                    self.run = source.pilot.reference.prepare(
                        self.home, 'train', plan=wanted, engine=engine, profile=profile,
                        progress=tool.emit if self.sheet is not None else None)
        if not for_worker and self.sheet is not None and self.history is None:
            self.refresh_watch()
        if frozen_override is not None:
            self.frozen = frozen_override
        elif self.run is not None:
            self.frozen = self.run.study.frozen
        else:
            self.frozen = inputs.archive(self.home/'protocol.json.gz')
        if self.marker is not None and self.run is not None:
            self.run._migration_inputs = inputs
        self.order = inputs.archive(self.home/'pilot/order.json.gz')
        self._index_jobs()
        require(source.digest(self.frozen['plan']) == source.digest(wanted)
                and self.home.name == wanted['name']+'-'+self._binding['study'][:16]
                and self.frozen['engine'] == source.digest(self.order['code'])
                and self.order == dict(source.pilot._order(self.frozen, self.jobs), code=self.order['code']),
                'unexpected frozen study or order')
        inputs.check()

    def _check_migration(self, plan):
        prod = self.source
        frozen = self._inputs.archive(self.home/'protocol.json.gz')
        expected = None
        if self.history is not None:
            registration = self._inputs.archive(self.home/'open'/prod.gate.REGISTRATION)
            expected = prod.digest(registration['migration'])
        record = self._inputs.archive(self.marker, expected)
        prod.tool.migration.check_record(record, plan, prod.digest(frozen), frozen['engine'])
        require(record['producer']['revision'] == prod.revision, 'other migration producer revision')

    def refresh_watch(self):
        with self._inputs.cells(self.base, [self.name]):
            self.watch = self.source.tool.Watch(self.sheet, self.name, self.home)

    def _earlier_cell(self, wanted, engine, profile, read):
        """Inspect a registered older cell with today's producer, without changing its identity."""
        source, tool, part = self.source, self.source.tool, self.name
        frozen_disk, order_disk = (self._inputs.archive(self.home/name) for name in COPIES)
        who = source.proofs.producer(frozen_disk, order_disk)
        if who == 'current':
            return None
        require(who in EARLIER, f'{part} was frozen by an unregistered producer: {who}')
        source.pilot.reference.use_engine(engine)
        study = source.pilot.reference.build(wanted, profile)
        live_code = source.pool.build_id()
        require(order_disk['code']['loop'] == EARLIER[who]
                and order_disk['code']['sim'] == live_code['sim']
                and order_disk['code']['siege'] == live_code['siege'],
                f'{part} earlier producer code mismatch')
        for k in ('plan', 'openings', 'entries', 'reward', 'incumbent', 'sensors', 'profile', 'rules', 'book'):
            require(source.digest(frozen_disk[k]) == source.digest(study.frozen[k]),
                    f'earlier diagnostic cell {part} differs in {k}')
        pool = study.pool()
        pool.engine = frozen_disk['engine']
        pool.identity = source.digest(dict(entries=pool.entries, engine=pool.engine, receipts={}))
        expected_ref = source.digest(dict(
            engine=pool.engine, cases=wanted['cases'], authority=wanted['settings'],
            subject=pool.policy_id(wanted['teach']),
            opponents=[pool.policy_id(k) for k in wanted['known']],
            seats={n: pool.policy_id(n) for n in study.fixed_partners()},
            profile=study.profile,
        ))
        require(frozen_disk['engine'] == source.digest(order_disk['code'])
                and frozen_disk['pool'] == pool.identity
                and frozen_disk['reference'] == expected_ref
                and self.home.name == f'{wanted["name"]}-{source.digest(frozen_disk)[:16]}',
                f'earlier diagnostic cell {part} has mismatched frozen identity')
        frozen_id = source.digest(frozen_disk)
        for seed in (s for group in frozen_disk['openings'].values() for s in group):
            sp = source.splits.partition(source.games.family(seed), wanted['salt'])
            rec = dict(seed=seed, split=sp, test_owner=frozen_id if sp == 'test' else None)
            read(self.base/'openings'/f'{seed}.json.gz', source.digest(rec))
        self._pool = pool
        self.run = tool.Experiment(study, self.base)
        return frozen_disk

    def _index_jobs(self):
        """Index the frozen schedule, also used by the isolated remote shard view."""
        source = self.source
        self.jobs = source.pilot._jobs(self.frozen)
        self.keys = [source.digest(j) for j in self.jobs]
        require(self.order['jobs'] == self.keys, 'frozen for other games')
        self._binding = dict(study=self.source.digest(self.frozen), code=self.order['code'])
        self._key_to_pos = {k: i for i, k in enumerate(self.keys, 1)}
        self._split_jobs = {s: [j for j in self.jobs if j['split'] == s] for s in SPLITS}
        self._split_positions = {s: [i for i, j in enumerate(self.jobs, 1) if j['split'] == s] for s in SPLITS}
        self._plans = {}
        self._schedules = {}
        self._schedule_digests = {}
        self._folders = {}
        self._verified_scheds = OrderedDict()
        self._claimed_order = None
        self._checked_sched_files = OrderedDict()

    def binding(self):
        return dict(self._binding)

    def pool(self):
        if self._pool is None:
            self._pool = self.run.study.pool()
        return self._pool

    # --- the producer's own rules ---

    def step(self):
        tool = self.source.tool
        decide = getattr(tool, 'decided', None) or tool._step
        from .history import Diagnosis
        audit = self.history or Diagnosis(self)
        return audit.step(lambda: decide(self.sheet, self.base))

    def allow(self):
        """The rules of the sheet still ask for games of this part."""
        if self.watch is not None:
            step = self.step()
            require(step['next'] == self.name, 'the rules do not allow this cell now, next: '
                    f'{step["next"] or step["status"]}')

    def others(self):
        """The other cells of the sheet that hold recorded games. The rules read all of them to name the next cell."""
        names = [c['name'] for c in self.sheet['matrix']['cells']] if self.sheet is not None else []
        names = [n for n in names if n != self.name]
        if not names:
            return []
        with self.history.gate_reads() if self.history else self._inputs.cells(self.base, names):
            homes = {n: self.source.tool._home(self.base, self.source.sheets.cell(self.sheet, n)) for n in names}
        return [self.cell(n) for n, home in homes.items() if home is not None
                and any(any((home/'reference'/sp).glob('games/*/summary.json.gz')) for sp in SPLITS)]

    def cell(self, name, **options):
        """Another cell of this sheet, for reading only. With engine and profile its games can be inspected."""
        options.setdefault('session', self.session)
        options.setdefault('read_cache', self._read_cache)
        return Part(self.source, self.base, sheet=self.path, part=name, **options)

    @staticmethod
    def _describe_order(order_path):
        try:
            return ledger.describe(order_path) if order_path.is_file() else None
        except OSError:
            return None

    def _claim_order_once(self, order_path):
        """Run pilot._claim(self.run) while atomically binding to the exact immutable order bytes verified."""
        pilot = self.source.pilot
        archive_mod = pilot.archive
        orig_read = archive_mod.read
        unseal_fn = cache._unseal_from_reader(orig_read)
        raw_unseal_fn = cache._unseal_from_reader(self.source._raw_archive_read)
        verified_reads = []
        raced = [False]

        def tracked_read(path, expected=None):
            p = Path(path)
            if not _same_path(p, order_path):
                return orig_read(path, expected)
            if unseal_fn is not None:
                raw, actual_desc = cache.read_snapshot(p)
                body, _ = cache._parse_sealed_bytes(raw, unseal_fn, expected)
                del raw
                verified_reads.append(actual_desc)
                return body
            # Custom/wrapped reader: require identical before/after snapshots AND exact canonical match to disk bytes.
            _, before_desc = cache.read_snapshot(p)
            body = orig_read(path, expected)
            try:
                after_raw, after_desc = cache.read_snapshot(p)
            except OSError:
                raced[0] = True
                return body
            try:
                if after_desc != before_desc or raw_unseal_fn is None:
                    raced[0] = True
                else:
                    try:
                        expected_body, _ = cache._parse_sealed_bytes(after_raw, raw_unseal_fn, expected)
                    except Exception:
                        raced[0] = True
                    else:
                        if self.source.digest(body) != self.source.digest(expected_body):
                            raced[0] = True
                        else:
                            verified_reads.append(after_desc)
            finally:
                del after_raw
            return body

        archive_mod.read = tracked_read
        try:
            claimed = pilot._claim(self.run)
        finally:
            archive_mod.read = orig_read
        require(claimed == self.jobs, 'the schedule differs from the frozen order')
        if raced[0]:
            return None, True
        if not verified_reads:
            return None, False
        first = verified_reads[0]
        if any(d != first for d in verified_reads[1:]):
            return None, True
        return first, False

    def claim(self):
        """What the producer asks before every game: the frozen order, its code and the right to play."""
        reads = self.history.gate_reads() if self.history else nullcontext()
        if self.marker is not None:
            self._inputs.pin(self.marker)
            if self.history is None:  # A diagnostic cell has no formal history.
                reads = self._inputs.cell_reads({self.marker, self.home/'pilot/order.json.gz'})
        with self._inputs.sheets(), reads:
            self._claim()
        self.check_migration()

    def check_migration(self):
        if self.marker is not None:
            self._inputs.pin(self.marker, single=True)
            if self.history is not None:
                self._inputs.pin(self.home/'open'/self.source.gate.REGISTRATION, single=True)

    def _claim(self):
        require(not self._read_only, 'a read-only part may not be claimed for writing')
        pilot = self.source.pilot
        order_path = self.home/'pilot/order.json.gz'
        for _ in range(MAX_CLAIM_RETRIES):
            if self._claimed_order is not None:
                order_desc = self._describe_order(order_path)
                if _order_key(order_path, order_desc) == self._claimed_order:
                    self.run._permit('reference')
                    after_desc = self._describe_order(order_path)
                    if _order_key(order_path, after_desc) != self._claimed_order:
                        self._claimed_order = None
                        continue
                    require(not pilot._later(self.home), 'a later stage already used this study')
                    return
            self._claimed_order = None
            verified_desc, raced = self._claim_order_once(order_path)
            if raced:
                continue
            if verified_desc is not None:
                if self.source.gate is None:
                    self.run._permit('reference')
                after_desc = self._describe_order(order_path)
                if after_desc != verified_desc:
                    continue
                require(not pilot._later(self.home), 'a later stage already used this study')
                self._claimed_order = _order_key(order_path, verified_desc)
            else:
                if self.source.gate is None:
                    self.run._permit('reference')
                require(not pilot._later(self.home), 'a later stage already used this study')
            return
        raise ValueError(f'{order_path} changed concurrently during claim')

    def scope(self, upto, split):
        """Positions in the frozen order that this call may work on."""
        count = len(self._split_positions[split]) if split is not None else len(self.jobs)
        chosen = self.source.pilot._part(self.jobs, count if upto is None else upto, split)
        return [self._key_to_pos[self.source.digest(j)] for j in chosen]

    def verdict(self, staged=None):
        """The judgement of the published games, or as if these staged rows were published too."""
        if self.watch is None:
            return None
        rows = [(staged or {}).get(row['position'], row) for row in self.watch.rows()]
        return self.source.decision.verdict(rows, self.watch.rules, self.watch.probes)

    def finished(self, staged=None):
        """The stop rule. Another finished game can only turn it from no to yes, never back."""
        found = self.verdict(staged)
        return found is not None and self.source.decision.finished(found)

    # --- games ---

    def _verified_schedule(self, home, split):
        """Read and verify schedule.json.gz once per exact cryptographic (path, bytes, sha256)."""
        root = Path(home)/'reference'/split
        sched_path = root/SCHEDULE
        if not sched_path.is_file():
            return None
        desc = ledger.describe(sched_path)
        key = (os.path.abspath(sched_path), desc['bytes'], desc['sha256'])
        hit = self._verified_scheds.get(key)
        if hit is not None:
            self._verified_scheds.move_to_end(key)
            return hit
        spec, actual_desc = self._read_cache.read_with_desc(self.source._raw_archive_read, sched_path)
        require(spec['pool'] == self.frozen['pool'] and spec['engine'] == self.frozen['engine']
                and spec['jobs'] == self._split_jobs[split], 'archive of another schedule')
        actual_key = (os.path.abspath(sched_path), actual_desc['bytes'], actual_desc['sha256'])
        entry = (spec, actual_desc, {})
        self._verified_scheds[actual_key] = entry
        while len(self._verified_scheds) > MAX_SCHED_CACHE:
            self._verified_scheds.popitem(last=False)
        return entry

    def _state_of(self, position, home=None):
        """Fast, provably equivalent version of pilot._state, validating schedule once per SHA-256."""
        home = Path(home) if home is not None else self.home
        job = self.jobs[position-1]
        split = job['split']
        sched = self._verified_schedule(home, split)
        if sched is None:
            return None, [], None
        spec, _, art_cache = sched
        art = art_cache.get(position)
        if art is None:
            art = self.source.digest(dict(pool=spec['pool'], job=job, options=spec['settings']))
            art_cache[position] = art
        folder = home/'reference'/split/'games'/art
        if not folder.is_dir():
            return None, [], folder
        failed_paths = []
        has_summary = False
        with os.scandir(folder) as it:
            for entry in it:
                if entry.name == 'summary.json.gz' and entry.is_file():
                    has_summary = True
                elif entry.name.startswith('failed-') and entry.name.endswith('.json.gz') and entry.is_file():
                    failed_paths.append(Path(entry.path))
        failed_paths.sort()
        failed = [self._read_cache.read(self.source._raw_archive_read, p) for p in failed_paths]
        require(all(f['job'] == job for f in failed), 'failure of another game')
        if not has_summary:
            return None, failed, folder
        s = self._read_cache.read(self.source._raw_archive_read, folder/'summary.json.gz')
        require(s['job'] == job and s['pool'] == self.frozen['pool'] and s['engine'] == self.frozen['engine']
                and s['artifact'] == folder.name, 'summary of another game')
        recorded_label = self.source.protocol.recorded
        for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
            require(s[role]['target'] == recorded_label(s, seat), 'label without its terminal cause')
        return s, failed, folder

    def state(self, position, home=None):
        """'played', 'failed' or None, by the producer's reader."""
        s, failed, _ = self._state_of(position, home)
        return 'played' if s else 'failed' if failed else None

    def summary(self, position):
        return self._state_of(position)[0]

    def recorded(self):
        """{position: folder} of the games that the producer calls played. Needs no engine."""
        out = {}
        for i in range(1, len(self.jobs)+1):
            s, _, folder = self._state_of(i)
            if s is not None:
                out[i] = folder
        return out

    def broken(self, recorded=None):
        """Positions that the producer calls played although a file of the game is missing. Needs no engine."""
        recorded = self.recorded() if recorded is None else recorded
        return [i for i, folder in recorded.items() if not all((folder/n).is_file() for n in FILES)]

    def progress(self):
        """Exact equivalent of pilot.progress(self.home, self.frozen) without O(N^2) schedule re-parsing."""
        if self.history is not None and self.source.proofs is not None:
            with self.history.report() as lookup:
                return self._progress(lookup)
        return self._progress(None)

    def _progress(self, lookup):
        out = {}
        natural = self.source.protocol.NATURAL
        proofs_mod = self.source.proofs
        order = self.order if proofs_mod is None else self._inputs.archive(
            self.home/'pilot/order.json.gz', self.source.digest(self.order))
        for split in SPLITS:
            positions = self._split_positions[split]
            states = [self._state_of(i) for i in positions]
            played = [(i, s) for i, (s, _, _) in zip(positions, states) if s is not None]
            if proofs_mod is not None:
                counts = dict.fromkeys(proofs_mod.FOLDERS.values(), 0)
                for i, (summary, _, path) in zip(positions, states):
                    if summary is None:
                        continue
                    verified = lookup(i, path) if lookup else None
                    for role, folder in proofs_mod.FOLDERS.items():
                        if verified is not None:
                            counts[folder] += folder in verified
                        else:
                            counts[folder] += proofs_mod.problem(
                                self.home, self.frozen, order, summary['job'], summary, role) is None
            else:
                counts = {folder: sum((self.home/'pilot'/folder/f'{self.keys[i-1]}.json.gz').is_file()
                                      for i, _ in played)
                          for folder in ('replayed', 'replayed-forks')}
            out[split] = dict(
                scheduled=len(positions), played=len(played),
                failed=sum(s is None and bool(f) for s, f, _ in states),
                unresolved=sum(s['ending'] not in natural for _, s in played),
                finished=(self.home/'reference'/split/'counts.json.gz').is_file(),
                **counts,
            )
        return dict(study=self.source.digest(self.frozen), home=str(self.home), splits=out)

    def options(self, split):
        """The settings with which the producer itself records this partition."""
        if split not in self._plans:
            self._plans[split] = self.source.proof.planned_options(self.run, split)
        return self._plans[split]

    def schedule(self, split):
        if split not in self._schedules:
            pool = self.pool()
            self._schedules[split] = dict(jobs=self.run.study.reference_jobs(split), pool=pool.identity,
                                          entries=pool.entries, engine=pool.engine, settings=self.options(split))
        return self._schedules[split]

    def schedule_digest(self, split):
        if split not in self._schedule_digests:
            self._schedule_digests[split] = self.source.digest(self.schedule(split))
        return self._schedule_digests[split]

    def prepare_stage(self, stage):
        """The two small files by which the producer's readers recognize a study folder."""
        write = self.source.archive.write
        for name, value in zip(COPIES, (self.frozen, self.order)):
            write(stage/name, value)

    @contextmanager
    def _scoped_reads(self, preloaded):
        """Temporarily serve already-unsealed documents by exact (abspath, bytes, sha256, expected)."""
        archive_mod, proof_mod = self.source.archive, self.source.proof
        orig_read, orig_proof_read = archive_mod.read, proof_mod.read
        by_key = {}
        for path, (desc, body, expected) in preloaded.items():
            by_key[(os.path.abspath(path), desc['bytes'], desc['sha256'], expected)] = body
            if expected is not None:
                by_key[(os.path.abspath(path), desc['bytes'], desc['sha256'], None)] = body

        def fast_read(path, expected=None):
            p = Path(path)
            desc = ledger.describe(p)
            hit = by_key.get((os.path.abspath(p), desc['bytes'], desc['sha256'], expected))
            if hit is not None:
                return hit if p.name in cache.LARGE_FILES else deepcopy(hit)
            return orig_read(path, expected)

        archive_mod.read = fast_read
        proof_mod.read = fast_read
        try:
            yield
        finally:
            archive_mod.read = orig_read
            proof_mod.read = orig_proof_read

    def row(self, position, stage, *, preloaded=None):
        """One staged game as the producer's report shows it, which also checks its forks."""
        job = self.jobs[position-1]
        if preloaded:
            with self._scoped_reads(preloaded):
                if self.watch is None:
                    return self.source.pilot._game(stage, self.frozen, position, job)
                return self.source.tool.Watch(self.sheet, self.name, stage)._read(position, job)
        if self.watch is None:
            return self.source.pilot._game(stage, self.frozen, position, job)
        return self.source.tool.Watch(self.sheet, self.name, stage)._read(position, job)

    def folder(self, position):
        """Where this game belongs inside a study, by its frozen job and the producer's own settings."""
        hit = self._folders.get(position)
        if hit is None:
            job = self.jobs[position-1]
            key = self.source.digest(dict(pool=self.frozen['pool'], job=job, options=self.options(job['split'])))
            hit = Path('reference')/job['split']/'games'/key
            self._folders[position] = hit
        return hit

    def manifest(self, position, stage):
        """The exact result files of this stage: a whole recording, or one failure record. Anything else is refused."""
        folder = self.folder(position)
        there = {p.relative_to(stage).as_posix(): p for p in stage.rglob('*') if p.is_symlink() or not p.is_dir()}
        odd = sorted(k for k, p in there.items() if p.is_symlink() or not p.is_file())
        require(not odd, f'no ordinary files: {", ".join(odd)}')
        failed = [k for k in there if Path(k).parent == folder and Path(k).name.startswith('failed-')]
        names = [Path(k).name for k in failed] if len(failed) == 1 and (folder/FILES[-1]).as_posix() not in there else FILES
        wanted = {(folder.parents[1]/SCHEDULE).as_posix(), *((folder/n).as_posix() for n in names)}
        self._exact(there, wanted | set(COPIES), 'the staged files')
        for name, value in zip(COPIES, (self.frozen, self.order)):
            require(self.source.digest(self.source.archive.read(there[name])) == self.source.digest(value),
                    f'{name} of another study')
        return wanted

    @staticmethod
    def _exact(found, wanted, what):
        missing, more = sorted(set(wanted)-set(found)), sorted(set(found)-set(wanted))
        require(not missing and not more, f'{what} are not exactly those of this job, missing: '
                f'{", ".join(missing) or "none"}, not expected: {", ".join(more) or "none"}')

    def _check_schedule_file(self, root, split):
        sched_path = root/SCHEDULE
        desc = ledger.describe(sched_path)
        key = (os.path.abspath(sched_path), desc['bytes'], desc['sha256'])
        hit = self._checked_sched_files.get(key)
        if hit is not None:
            self._checked_sched_files.move_to_end(key)
            return hit
        spec, actual_desc = self._read_cache.read_with_desc(self.source._raw_archive_read, sched_path)
        require(self.source.digest(spec) == self.schedule_digest(split), 'recorded under another schedule')
        actual_key = (os.path.abspath(sched_path), actual_desc['bytes'], actual_desc['sha256'])
        self._checked_sched_files[actual_key] = (actual_desc, spec)
        while len(self._checked_sched_files) > MAX_SCHED_CACHE:
            self._checked_sched_files.popitem(last=False)
        return actual_desc, spec

    def inspect(self, position, home, *, return_docs=False):
        """Prove from the files that this is the frozen game, as far as that is possible without playing it.

        A summary only names its job. Who really played, from which seats, opening, seed, mirror and rules is
        in the sealed recording, so that is compared by the producer's own replay setup with the frozen job.
        Then the producer's own reader compares every seat row and fork with the decisions of that recording.
        """
        proof = self.source.proof
        home = Path(home)
        job, folder = self.jobs[position-1], self.folder(position)
        root, options, pool = home/'reference'/job['split'], self.options(job['split']), self.pool()
        sched_desc, sched_spec = self._check_schedule_file(root, job['split'])
        s, _, _ = self._state_of(position, home)
        require(s is not None and s['artifact'] == folder.name, 'not a recording of this game')
        sum_path = home/folder/'summary.json.gz'
        rec_path = home/folder/'recording.json.gz'
        ev_path = home/folder/'evidence.json.gz'
        s, sum_desc = self._read_cache.read_with_desc(self.source._raw_archive_read, sum_path)
        require(s['job'] == job and s['pool'] == self.frozen['pool'] and s['engine'] == self.frozen['engine']
                and s['artifact'] == folder.name, 'summary of another game')
        for role, seat in (('subject', job['seat']), ('opponent', job['against'])):
            require(s[role]['target'] == self.source.protocol.recorded(s, seat), 'label without its terminal cause')
        stored, rec_desc = self._read_cache.read_with_desc(self.source._raw_archive_read, rec_path, s['recording'])
        evidence_doc, ev_desc = self._read_cache.read_with_desc(self.source._raw_archive_read, ev_path, s['evidence'])
        with self._scoped_reads({
                root/SCHEDULE: (sched_desc, sched_spec, None),
                ev_path: (ev_desc, evidence_doc, s['evidence']),
        }):
            _, evidence = proof.evidence(root, pool, s)
        proof.reopen(pool, job, options, evidence['snapshot'], s['match'])
        body = evidence['snapshot']['body']
        require(body['branch'] == s['match'] and body['source'] == s['source']
                and not any(f['forced'] for f in body['tape']), 'not the natural game of this job')
        self.source.seats.check(stored, evidence, s, job, options)
        if return_docs:
            return {
                root/SCHEDULE: (sched_desc, sched_spec, None),
                sum_path: (sum_desc, s, None),
                rec_path: (rec_desc, stored, s['recording']),
                ev_path: (ev_desc, evidence, s['evidence']),
            }
        return None

    def inspect_and_row(self, position, home=None, *, check_trusted=False, want_row=False):
        """Single-pass inspect + optional proof trust + optional Watch row, reading each large file once."""
        home = Path(home) if home is not None else self.home
        preloaded = self.inspect(position, home, return_docs=True)
        if check_trusted:
            with self._scoped_reads(preloaded):
                self.trusted(position)
        row = None
        if want_row:
            # Always compute row freshly from the verified preloaded docs.
            saved_session = self.source._session
            self.source._session = None
            try:
                row = self.row(position, home, preloaded=preloaded)
            finally:
                self.source._session = saved_session
        return row

    def check_game(self, position, stage, files):
        """Accept only the complete recording of exactly this job, or its failure record. Returns its row.

        files are the names that the worker reported. They must be the names that this job has to leave.
        """
        self._exact(files, self.manifest(position, stage), 'the reported files')
        archive, digest, job = self.source.archive, self.source.digest, self.jobs[position-1]
        s, failed, _ = self._state_of(position, stage)
        if s is not None:
            preloaded = self.inspect(position, stage, return_docs=True)
            saved_session = self.source._session
            self.source._session = None
            try:
                return self.row(position, stage, preloaded=preloaded)
            finally:
                self.source._session = saved_session
        require(digest(archive.read(stage/'reference'/job['split']/SCHEDULE)) == self.schedule_digest(job['split']),
                'staged under another schedule')
        require(len(failed) == 1 and set(failed[0]) == {'job', 'pool', 'error', 'reason'}
                and failed[0]['pool'] == self.frozen['pool']
                and (self.folder(position)/f'failed-{digest(failed[0])}.json.gz').as_posix() in files,
                'neither a game nor its failure record')
        return self.row(position, stage)

    # --- proofs ---

    def proof_path(self, position, role):
        return Path('pilot')/FOLDERS[role]/f'{self.keys[position-1]}.json.gz'

    def proof(self, position, role, *, describe=None):
        """The only proof this recorded game can have in this role, from its archive."""
        describe = describe or ledger.describe
        job, s = self.jobs[position-1], self.summary(position)
        require(s is not None, 'no recorded game to prove')
        digest = self.source.digest
        ev_path = self.home/'reference'/job['split']/'games'/s['artifact']/'evidence.json.gz'
        if self.source.archive.read is not self.source._raw_archive_read:
            document = self.source.archive.read(ev_path, s['evidence'])
            ev_desc = None
        else:
            document, ev_desc = self._read_cache.read_with_desc(
                self.source._raw_archive_read, ev_path, s['evidence'])
        if self.session is not None and ev_desc is not None:
            try:
                traj = self.source.tasks.trajectory(document['snapshot']['body'])
                self.session.remember_trajectory(ev_path, ev_desc, s['evidence'], traj)
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if self.source.proofs is not None:
            return self.source.proofs.expected(self.frozen, self.order, job, s, role, document)
        return dict(summary=digest(s), match=s['match'], snapshot=document['snapshot']['sha256'], ending=s['ending'],
                    frames=len(document['snapshot']['body']['tape']), decisions=len(document['decisions']),
                    probes=len(document['branches']), branches=role == FORKS,
                    forks=sum(map(len, document['branches'])) if role == FORKS else 0)

    def proved(self, position, role, home=None, *, describe=None):
        """Whether the proof exists. Any other content of that file is an error, as in the original replay."""
        describe = describe or ledger.describe
        base = Path(home) if home is not None else self.home
        path = base/self.proof_path(position, role)
        if not path.is_file():
            return False
        p_inputs = None
        folder = None
        if home is None and self.session is not None:
            s, _, folder = self._state_of(position)
            if s is not None and all((folder/n).is_file() for n in FILES):
                try:
                    p_inputs = cache.proof_inputs(self.home, self.jobs[position-1]['split'],
                                                  self.keys[position-1], folder, role, describe=describe)
                except OSError:
                    p_inputs = None
                if p_inputs is not None and self.session.lookup_proof(
                        self.home.name, self._binding, position, self.keys[position-1],
                        self.jobs[position-1]['split'], folder.name, role, p_inputs):
                    return True
        found = (self._read_cache.read(self.source._raw_archive_read, path)
                 if home is None else self.source.archive.read(path))
        require(self.source.digest(found) == self.source.digest(self.proof(position, role, describe=describe)),
                f'{path} is no proof of this game. Look at it and move it away first')
        if home is None and self.session is not None and p_inputs is not None and folder is not None:
            try:
                after = cache.proof_inputs(self.home, self.jobs[position-1]['split'],
                                           self.keys[position-1], folder, role)
            except OSError:
                after = None
            if after == p_inputs:
                self.session.remember_proof(self.home.name, self._binding, position, self.keys[position-1],
                                            self.jobs[position-1]['split'], folder.name, role, p_inputs)
        return True

    def trusted(self, position, *, describe=None):
        """Raise if the producer would take a file for a fork proof of this game that is none."""
        if self.source.proofs is None:
            self.proved(position, FORKS, describe=describe or ledger.describe)
