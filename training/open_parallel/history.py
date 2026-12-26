"""Authenticated, local reuse for a *formal* desk only.

There are two distinct questions. The diagnostic cells are immutable once they
have selected a formal study. Cache each Watch verdict, never the registration,
selection, or permission to play. The formal archive grows per split. Cache only
that inspect and the two exact proof checks succeeded for a set of inputs. No
staged path, label, replay result, or worker-supplied row enters this file.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import time

from . import cache, initialization, inventory, ledger, local, safeio, source

NAME = 'history-v1.mac'
DOMAIN = b'formal-history-v1'
LIMIT = 2 << 20


def verifier(producer):
    """Also cover the producer files outside its frozen loop, including a legacy checkout."""
    root = producer.root
    paths = [root/'tools'/name for name in ('loop_open_study.py', 'loop_reference_pilot.py', 'loop_reference.py')]
    for folder in (Path(__file__).parent, root/'training/open_data', Path(producer.seats.__file__).parent):
        paths.extend(sorted(folder.rglob('*.py')))
    # build_id is memoized in the producer. Re-read its actual loop and micro sources.
    paths.extend(sorted(p for p in (root/'training/loop').rglob('*') if p.suffix in ('.py', '.json')))
    paths.append(producer.pool.siege.MICRO)
    return cache._digest([sys.version, producer.describe(), [(str(p), ledger.describe(p)) for p in paths]])


def _tree(roots):
    if isinstance(roots, dict):
        return roots
    # Control paths name individual files, never a subtree.
    found = {path: safeio.stamp(safeio.info(path)) for path in roots}
    source.require(not any(s[0] for s in found.values()), 'unsafe history control file')
    return found


class Snapshot:
    def __init__(self, roots, stats):
        start = time.monotonic()
        self.stamps = _tree(roots())
        self.children = defaultdict(list)
        for path in self.stamps:
            self.children[path.parent].append(path)
        files = [p for p, s in self.stamps.items() if not s[0]]
        # A thread pool costs more than hashing a handful of tiny control files.
        workers = 1 if sum(self.stamps[p][3] for p in files) < 256*1024 else 4
        self.files = cache.describe_many(files, max_workers=workers, stamps=self.stamps)
        source.require(_tree(roots()) == self.stamps, 'history changed during hashing')
        stats['hashes'] += len(self.files)
        stats['bytes'] += sum(d['bytes'] for d in self.files.values())
        stats['hash_seconds'] += time.monotonic()-start

    def entry(self, p):
        stamp = self.stamps.get(p)
        if stamp is None:
            return None
        # Directory times change on a legitimate append. Linking an unchanged
        # schedule into a verification stage changes its ctime too.
        return [stamp[:3] if stamp[0] else stamp[:5], self.files.get(p)]

    def digest(self):
        return cache._digest([(str(p), self.entry(p)) for p in sorted(self.stamps)])

    def same(self, other):
        return self.stamps == other.stamps and self.files == other.files


def _dirs(*paths):
    out = []
    for path in paths:
        st = safeio.info(path)
        source.require(stat.S_ISDIR(st.st_mode), f'unsafe history directory {path}')
        out.append([str(path.absolute()), st.st_dev, st.st_ino])
    return out


def _journals(desk, cells, expected=None):
    """The formal journal includes checks of other cells performed by this desk."""
    found = {}
    for name in sorted({desk.home.name, *cells}):
        path = desk.folder.parent/name/'events.jsonl'
        if name != desk.home.name and not os.path.lexists(path):
            continue
        length = None if expected is None or name not in expected else expected[name]['bytes']
        found[name] = local.prefix(path, length)
    return found


class Diagnosis:
    """Short-lived inventory when a diagnostic cell asks for the next step."""
    def __init__(self, part):
        self.part = part
        self.layouts = {}
        self.stamps = self._diagnostics()

    def step(self, decide):
        scope = self.part.source._diagnosing
        token = scope.set(self)
        try:
            with self.gate_reads():
                result = decide()
        finally:
            scope.reset(token)
        source.require(self.stamps == self._diagnostics(), 'diagnostic files changed during decision')
        return result

    def verdict(self, watch, original):
        return original(watch)

    def _diagnostics(self):
        found = {}
        for cell in self.part.sheet['matrix']['cells']:
            for home in inventory.homes(self.part.base, cell['name']):
                plan = self.part.source.sheets.cell(self.part.sheet, cell['name'])
                found.update(inventory.public(self.part, home, plan=plan, layouts=self.layouts))
        return found

    def _allowed(self, path):
        path = Path(path)
        source.require(path in self.stamps, f'unexpected history gate path {path}')
        return self.stamps[path]

    def read_archive(self, path, expected=None):
        return inventory.metadata(self.part.source, path, self._allowed(path), expected)

    @contextmanager
    def gate_reads(self):
        """Fence both recursive gate hashes and direct producer reads during diagnosis/registration."""
        prod = self.part.source
        gate = prod.gate

        def file_digest(path):
            stamp = self._allowed(path)
            desc = safeio.describe(path, stamp)
            return str(path), desc['bytes'], stamp[4], stamp[2], desc['sha256']

        def file_desc(path):
            if not os.path.lexists(path):
                return None
            desc = safeio.describe(path, self._allowed(path))
            return desc['bytes'], desc['sha256']

        def load(path, expected=None):
            return prod.protocol.unseal(json.loads(safeio.read(path, self._allowed(path))), expected)

        # The gate's digest threads finish under this same re-entrant lock. Its tool
        # module and the CLI's are distinct. Load both before changing any globals.
        with initialization._LOCK, ExitStack() as stack:
            def replace(module, name, fn):
                stack.callback(setattr, module, name, getattr(module, name))
                setattr(module, name, fn)

            modules = [prod.tool]
            if gate is not None:
                stack.enter_context(gate._LOCK)
                modules.append(gate._tool())
                replace(gate, '_file_digest', file_digest)
            for tool in modules:
                replace(tool, 'load', load)
                if hasattr(tool, '_file_desc'):
                    replace(tool, '_file_desc', file_desc)
            replace(prod.archive, 'read', self.read_archive)
            replace(prod.proof, 'read', self.read_archive)
            yield


class History(Diagnosis):
    def __init__(self, part):
        self.part = part
        self.stats = dict(load='missing', diagnosis_hits=0, diagnosis_full=0, games_hit=0, games_full=0,
                          hashes=0, bytes=0, hash_seconds=0., diagnosis_seconds=0., survey_seconds=0., proof_seconds=0.,
                          written=False)
        self.decided = False
        self.cells = {}
        self.candidate = {}
        self.prefix = None
        self.active = False
        self.code = verifier(part.source)
        self.sheet = cache._digest(part.sheet)
        self.layouts = {}
        self.diagnostic = Snapshot(self._diagnostics, self.stats)
        self.stamps = self.diagnostic.stamps
        self.cell_names = [p.name for p in self.diagnostic.stamps if p.parent == part.base]
        homes = inventory.homes(part.base, part.sheet['formal']['name'])
        self.formal_files = set()
        self.migration_files = set()
        if homes:
            home, = homes
            files = [*(home/n for n in source.COPIES), *self._registration_files(home)]
            self.formal_files = {part._inputs.pin(path) for path in files}
            if part.marker is not None:
                self.migration_files = {part.marker, home/'open'/part.source.gate.REGISTRATION}
            self._load(ledger.Desk(part.base, home))

    def _registration_files(self, home):
        prod = self.part.source
        names = {'registration.json.gz', prod.tool.SEALED}
        if prod.gate is not None:
            names.add(prod.gate.SELECTION)
        folder = home/'open'
        source.require(set(safeio.children(folder)) == names, 'unexpected history registration path')
        return [folder/n for n in sorted(names)]

    def _allowed(self, path):
        path = Path(path)
        if path in self.migration_files:
            return self.part._inputs.stamp(path)
        if path in self.formal_files:
            # Initialization binds one identity from discovery through prepare.
            # Subsequent claims must still be able to retry a valid recompression.
            if not hasattr(self.part, 'order'):
                return self.part._inputs.stamp(path)
            return safeio.stamp(safeio.info(path))
        return super()._allowed(path)

    def _controls(self, desk):
        p, home = self.part, desk.home
        paths = [p.path, desk.folder/'binding.json', *(home/n for n in source.COPIES),
                 *self._registration_files(home)]
        dirs = _dirs(p.base, home, home/'open', home/'pilot', desk.folder.parent, desk.folder)

        def controls():
            stamps = _tree(paths)
            # Both copies of the provenance stay pinned, including on a cold
            # survey and at pack boundaries that do not run another claim.
            for path in self.migration_files:
                p._inputs.pin(path)
                stamps[path] = p._inputs.stamp(path)
            return stamps

        return cache._digest([self.code, self.sheet, dirs, Snapshot(controls, self.stats).digest()])

    def _load(self, desk):
        secret = local.key()
        if not secret:
            self.stats['load'] = 'no-local-key'
            return
        try:
            raw = local.read(desk.folder/NAME, LIMIT)
            signature, _, data = raw.partition(b'\n')
            if not hmac.compare_digest(signature, local.tag(secret, DOMAIN, data).encode()):
                self.stats['load'] = 'invalid-mac'
                return
            body = json.loads(data)
            self.stats['load'] = 'identity-changed'
            if body['controls'] != self._controls(desk):
                return
            self.stats['load'] = 'journal-changed'
            if _journals(desk, self.cell_names, body['journals']) != body['journals']:
                return
            self.stats['load'] = 'diagnostics-changed'
            if body['diagnostics'] != self.diagnostic.digest():
                return
            self.candidate = body
            self.cells = deepcopy(body['cells'])
            self.stats['load'] = 'authenticated'
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            self.stats['load'] = 'unreadable'

    def step(self, decide):
        """Use the producer's own cell discovery, decision and gate.once, on every call."""
        start = time.monotonic()
        if self.decided:
            self._check_diagnostics()
        scope = self.part.source._diagnosing
        token = scope.set(self)
        try:
            with self.gate_reads():
                value = decide()
        finally:
            scope.reset(token)
            self.stats['diagnosis_seconds'] += time.monotonic()-start
        self._check_diagnostics()
        self.decided = True
        return value

    def verdict(self, watch, original):
        name = watch.home.name
        source.require(watch.home.parent == self.part.base and name in self.cell_names,
                       'unexpected diagnostic study')
        if name in self.cells:
            self.stats['diagnosis_hits'] += 1
            return deepcopy(self.cells[name])
        self.stats['diagnosis_full'] += 1
        value = original(watch)
        self.cells[name] = deepcopy(value)
        return value

    def _check_diagnostics(self):
        source.require(self.diagnostic.same(Snapshot(self._diagnostics, self.stats)),
                       'diagnostic history changed during audit')
        if self.candidate:
            self._check_identity(self.candidate)

    def _check_identity(self, body):
        desk = ledger.Desk(self.part.base, self.part.base/body['home'])
        source.require(body['controls'] == self._controls(desk)
                       and body['journals'] == _journals(desk, self.cell_names, body['journals']),
                       'history identity or journal changed during audit')

    def _roots(self):
        return inventory.public(self.part, self.part.home, layouts=self.layouts)

    def begin(self, coord):
        """Called under the coordinator lock, before discovering recorded games."""
        self.start = time.monotonic()
        p, desk = self.part, coord.desk
        source.require(desk.held is not None and not desk.held.closed, 'history requires the coordinator lock')
        self._check_diagnostics()
        self.controls = self._controls(desk)
        for name, value in zip(source.COPIES, (p.frozen, p.order)):
            self.read_archive(p.home/name, p.source.digest(value))
        self.prefix = _journals(desk, self.cell_names)
        self.before = Snapshot(self._roots, self.stats)
        self.study_files = [ledger.describe(p.home/n) for n in source.COPIES]
        live = p.source.pool.build_id()
        source.require(live == p.order['code'] and p.source.digest(live) == p.frozen['engine'],
                       'history belongs to another producer or simulator')
        self.identity = cache._digest([p.binding(), p.order, p.keys, live])
        self.previous = self.candidate.get('games', {}) if self.candidate.get('identity') == self.identity else {}
        self.replay_scope = cache._digest([self.controls, self.identity, self.diagnostic.digest()])
        self.games = {}
        self.proved = set()
        self.placed = {}
        self.profile = None
        self.bound_prefix = None
        self.active = True

    def _game(self, pos, folder, snap):
        part = self.part
        split, key = part.jobs[pos-1]['split'], part.keys[pos-1]
        root = part.home/'reference'/split
        proofs = [part.home/part.proof_path(pos, role) for role in source.FOLDERS]
        files = [root/source.SCHEDULE, root/'games', folder, *sorted(snap.children[folder]), *proofs]
        dirs = _dirs(root.parent, root, *(pf.parent for pf in proofs if pf in snap.files))
        return dict(inputs=cache._digest([pos, key, split, dirs, [(str(q), snap.entry(q)) for q in files]]),
                    proofs=[pf.parent.name for pf in proofs if pf in snap.files])

    def match(self, part, pos, folder):
        """A digest in events.jsonl alone never mints a persistent verdict."""
        if part is not self.part:
            return bool(self.candidate)
        key = str(pos)
        self.games[key] = self._game(pos, folder, self.before)
        if key in self.previous:
            source.require(set(self.previous[key]['proofs']) <= set(self.games[key]['proofs']),
                           f'previously verified proof missing for game {pos}')
        hit = self.previous.get(key) == self.games[key]
        self.stats['games_hit' if hit else 'games_full'] += 1
        return hit

    @contextmanager
    def report(self):
        """A report has no simulator and no lock. Count only proofs of exact, unchanged inputs."""
        p, body = self.part, self.candidate
        if (not body or body['home'] != p.home.name
                or body['identity'] != cache._digest([p.binding(), p.order, p.keys, p.order['code']])
                or p.source.proofs is not None and p.source.proofs.producer(p.frozen, p.order) is None):
            yield None
            return
        self._check_identity(body)
        snap = Snapshot(self._roots, self.stats)

        def lookup(pos, folder):
            prior = body['games'].get(str(pos))
            if prior is None or self._game(pos, folder, snap) != prior:
                return None
            self.stats['report_hits'] = self.stats.get('report_hits', 0)+1
            return prior['proofs']

        yield lookup
        source.require(_tree(self._roots()) == snap.stamps, 'history changed during report')
        self._check_identity(body)

    def _remember(self, part, pos, folder, role, snapshot):
        key, split = part.keys[pos-1], part.jobs[pos-1]['split']
        if part.home/part.proof_path(pos, role) not in snapshot.files:
            return
        inputs = cache.proof_inputs(part.home, split, key, folder, role,
                                    describe=snapshot.files.__getitem__,
                                    study_files=self.study_files if part is self.part else None)
        if inputs is not None:
            part.session.remember_proof(part.home.name, part.binding(), pos, key, split, folder.name, role, inputs)

    def prime_legacy(self, part, pos, folder):
        if self.candidate and part.source.proofs is None:
            self._remember(part, pos, folder, source.FORKS, self.diagnostic)

    def verify(self, pos):
        # For serial inspection the recording and evidence are still in the bounded
        # ReadCache. Get the proof verdicts now, using the archive, never a session hit.
        start = time.monotonic()
        for role in source.FOLDERS:
            expected = self.part.home/self.part.proof_path(pos, role) in self.before.files
            source.require(self.part.proved(pos, role, home=self.part.home) == expected,
                           f'proof changed during audit for game {pos}')
        self.stats['proof_seconds'] += time.monotonic()-start
        self.proved.add(pos)

    def replay(self, recorded, role):
        """A replay can consume a previous survey, never certify an uninspected game."""
        for pos, folder in recorded.items():
            if self.match(self.part, pos, folder):
                self._remember(self.part, pos, folder, role, self.before)
        source.require(self.previous.keys() <= self.games.keys(), 'verified game missing from history')
        self.unchanged()
        self.stats['survey_seconds'] = time.monotonic()-self.start

    def finish(self, coord, recorded):
        part = self.part
        source.require(self.previous.keys() <= self.games.keys(), 'verified game missing from history')
        for pos, folder in recorded.items():
            if self.previous.get(str(pos)) != self.games[str(pos)] and pos not in self.proved:
                self.verify(pos)
            for role in source.FOLDERS:
                self._remember(part, pos, folder, role, self.before)
        self._check_diagnostics()
        source.require(self.before.same(Snapshot(self._roots, self.stats))
                       and self.controls == self._controls(coord.desk)
                       and self.prefix == _journals(coord.desk, self.cell_names, self.prefix)
                       and self.code == verifier(part.source), 'history changed during audit')
        self.prefix = _journals(coord.desk, self.cell_names)
        body = dict(home=part.home.name, controls=self.controls, identity=self.identity,
                    diagnostics=self.diagnostic.digest(), cells=self.cells, games=self.games, journals=self.prefix)
        self.stats['survey_seconds'] = time.monotonic()-self.start
        secret = coord.audit_key
        if not secret or self.candidate and self.games == self.previous and self.cells == self.candidate['cells']:
            return
        data = cache._encode(body)
        if len(data)+65 <= LIMIT:
            try:
                local.publish(coord, coord.desk.folder/NAME,
                              local.tag(secret, DOMAIN, data).encode()+b'\n'+data)
                self.stats['written'] = True
                self.candidate = body
            except OSError:
                self.stats['write_failed'] = True

    def published(self, names):
        # An authorized repair, new game or proof extends the in-call guard only.
        # It will first be eligible for persistence at the next locked survey.
        for name in names:
            p = self.part.home/name
            if p not in self.before.files and p not in self.placed:
                desc = ledger.describe(p)
                if isinstance(names, dict):
                    source.require(desc == names[name], 'files changed during publication')
                self.placed[p] = (safeio.stamp(safeio.info(p))[:5], desc)

    def bind_shard(self, profile):
        """Pin the physical inputs not covered by the producer's canonical JSON digests."""
        self.profile_paths = tuple(profile)
        self.profile = Snapshot(lambda: self.profile_paths, self.stats)
        self.shard_code = self._shard_code()
        self.replay_scope = cache._digest([self.replay_scope, self.shard_code, self.profile.digest()])

    def _shard_code(self):
        producer = self.part.source
        source.require(self.code == verifier(producer), 'history verifier or producer changed')
        # build_id is memoized. The real engine is loaded by prepare before the survey.
        session = sys.modules.get('sim.session')
        sim = None
        if self.part.run is not None and session is not None:
            sim = producer.pool._tree(Path(session.__file__).resolve().parents[1])
            source.require(sim == self.part.order['code']['sim'], 'simulator changed')
        return cache._digest([self.code, sim, source.checkout(producer.root)[1:]])

    def boundary(self, desk):
        """Extend the authenticated journal prefix only after checking the previous prefix."""
        source.require(self.profile.same(Snapshot(lambda: self.profile_paths, self.stats))
                       and self.shard_code == self._shard_code(), 'shard profile or producer changed')
        if self.bound_prefix is not None:
            source.require(self.bound_prefix == _journals(desk, self.cell_names, self.bound_prefix),
                           'shard journal changed')
        self.bound_prefix = _journals(desk, self.cell_names)

    def unchanged(self):
        self._check_diagnostics()
        if self.prefix != self.candidate.get('journals'):
            self._check_identity(dict(home=self.part.home.name, controls=self.controls, journals=self.prefix))
        # Give Evidence.lost these fresh hashes too, including legitimate appends.
        snap = Snapshot(self._roots, self.stats)
        for p in self.before.stamps:
            source.require(self.before.entry(p) == snap.entry(p), f'history file changed: {p}')
        source.require(snap.files.keys()-self.before.files.keys() == self.placed.keys()
                       and all(snap.stamps[p][:5] == stamp and snap.files[p] == desc
                               for p, (stamp, desc) in self.placed.items()),
                       'files changed after publication')
        return {**snap.files, **self.diagnostic.files}
