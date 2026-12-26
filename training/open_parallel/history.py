"""Authenticated, local reuse for a *formal* desk only.

There are two distinct questions. The diagnostic cells are immutable once they
have selected a formal study. Cache each Watch verdict, never the registration,
selection, or permission to play. The formal archive grows per split. Cache only
that inspect and the two exact proof checks succeeded for a set of inputs. No
staged path, label, replay result, or worker-supplied row enters this file.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hmac
import json
import os
from pathlib import Path
import stat
import sys
import time

from . import cache, ledger, local, source

NAME = 'history-v1.mac'
DOMAIN = b'formal-history-v1'
LIMIT = 2 << 20


def verifier(producer):
    """Also cover the producer files outside its frozen loop, including a legacy checkout."""
    root = producer.root
    paths = [root/'tools'/name for name in ('loop_open_study.py', 'loop_reference_pilot.py', 'loop_reference.py')]
    for folder in (Path(__file__).parent, root/'training/open_data', root/'training/referee_data'):
        paths.extend(sorted(folder.rglob('*.py')))
    return cache._digest([sys.version, producer.describe(), [(str(p), ledger.describe(p)) for p in paths]])


def _tree(roots):
    """Complete inventory including empty directories. Refuse links and special files."""
    pending = list(roots)
    found = {}
    while pending:
        p = pending.pop()
        st = p.lstat()
        directory = stat.S_ISDIR(st.st_mode)
        source.require(directory or stat.S_ISREG(st.st_mode), f'unsafe history path {p}')
        found[p] = (directory, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if directory:
            pending.extend(p.iterdir())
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
        self.files = cache.describe_many(files, max_workers=workers)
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
        st = path.lstat()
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


class History:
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
        self.diagnostic = Snapshot(self._diagnostics, self.stats)
        self.cell_names = [p.name for p in self._diagnostics()]
        homes = list(part.base.glob(part.sheet['formal']['name']+'-*/protocol.json.gz'))
        if len(homes) == 1:
            self._load(ledger.Desk(part.base, homes[0].parent))

    def _diagnostics(self):
        return [p for c in self.part.sheet['matrix']['cells']
                for p in self.part.base.glob(c['name']+'-*')]

    def _controls(self, desk):
        p, home = self.part, desk.home
        paths = [p.path, desk.folder/'binding.json', *(home/n for n in source.COPIES),
                 home/'open/registration.json.gz', home/'open'/p.source.tool.SEALED]
        if p.source.gate is not None:
            paths.append(home/'open'/p.source.gate.SELECTION)
        dirs = _dirs(p.base, home, home/'open', home/'pilot', desk.folder.parent, desk.folder)
        return cache._digest([self.code, self.sheet, dirs, Snapshot(lambda: paths, self.stats).digest()])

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
        home = self.part.home
        paths = [home/'pilot'/d for d in source.FOLDERS.values()]
        for split in source.SPLITS:
            root = home/'reference'/split
            for parent in (root.parent, root):
                if os.path.lexists(parent):
                    _dirs(parent)
            paths.extend([root/source.SCHEDULE, root/'games'])
        return [p for p in paths if os.path.lexists(p)]

    def begin(self, coord):
        """Called under the coordinator lock, before discovering recorded games."""
        self.start = time.monotonic()
        p, desk = self.part, coord.desk
        source.require(desk.held is not None and not desk.held.closed, 'history requires the coordinator lock')
        self._check_diagnostics()
        self.controls = self._controls(desk)
        for name, value in zip(source.COPIES, (p.frozen, p.order)):
            p.source.archive.read(p.home/name, p.source.digest(value))
        self.prefix = _journals(desk, self.cell_names)
        self.before = Snapshot(self._roots, self.stats)
        self.study_files = [ledger.describe(p.home/n) for n in source.COPIES]
        self._index()
        live = p.source.pool.build_id()
        source.require(live == p.order['code'] and p.source.digest(live) == p.frozen['engine'],
                       'history belongs to another producer or simulator')
        self.identity = cache._digest([p.binding(), p.order, p.keys, live])
        self.previous = self.candidate.get('games', {}) if self.candidate.get('identity') == self.identity else {}
        self.replay_scope = cache._digest([self.controls, self.identity, self.diagnostic.digest()])
        self.games = {}
        self.proved = set()
        self.placed = {}
        self.active = True

    def _index(self):
        """Do not let an ignored file, directory or unassigned proof disappear from the manifest."""
        part = self.part
        folders = {part.home/part.folder(i) for i in range(1, len(part.jobs)+1)}
        roots = {part.home/'reference'/split for split in source.SPLITS}
        proof_dirs = {part.home/'pilot'/name for name in source.FOLDERS.values()}
        directories = folders | {root/'games' for root in roots} | proof_dirs
        for path, stamp in self.before.stamps.items():
            if stamp[0]:
                valid = path in directories
            elif path.parent in proof_dirs:
                pos = part._key_to_pos.get(path.name.removesuffix('.json.gz'))
                valid = (path.name.endswith('.json.gz') and pos is not None
                         and part.home/part.folder(pos)/'summary.json.gz' in self.before.files)
            elif path.parent in folders:
                valid = (path.name in source.FILES
                         or path.name.startswith('failed-') and path.name.endswith('.json.gz'))
            else:
                valid = path.parent in roots and path.name == source.SCHEDULE
            source.require(valid, f'unexpected history path {path}')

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
                self.placed[p] = ledger.describe(p)

    def unchanged(self):
        self._check_diagnostics()
        if self.prefix != self.candidate.get('journals'):
            self._check_identity(dict(home=self.part.home.name, controls=self.controls, journals=self.prefix))
        # Give Evidence.lost these fresh hashes too, including legitimate appends.
        snap = Snapshot(self._roots, self.stats)
        for p in self.before.stamps:
            source.require(self.before.entry(p) == snap.entry(p), f'history file changed: {p}')
        source.require(snap.files.keys()-self.before.files.keys() == self.placed.keys()
                       and all(snap.files.get(p) == desc for p, desc in self.placed.items()),
                       'files changed after publication')
        return {**snap.files, **self.diagnostic.files}
