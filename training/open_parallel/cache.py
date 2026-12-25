"""Strictly in-process verified caches for game reads, rows, trajectories and proof checks.

Security boundary:
- A SHA-256 that the same storage or process can recompute is only a content identifier. It NEVER
  grants authenticity to a derived row, trajectory, outcome, game identity, proof verdict or
  partition closure result loaded from disk across runs.
- Therefore NO persistent cross-run index file (such as rl-loop-parallel/<study>/index.json) is
  ever loaded or trusted to answer referee, routing, stop-rule, registration, admission, proof or
  closure questions.
- Within a single trusted process, `SessionCache` and `ReadCache` may reuse results that THIS
  process itself just computed and verified from the real original study files, keyed strictly by
  exact real cryptographic file digests ({bytes, sha256}) verified on disk. Any byte change
  (including same-size, preserved-mtime edits or gzip recompression) misses immediately and falls
  back to full original verification.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

from . import guard, ledger, source

MAX_SESSION_ENTRIES = 4096
SMALL_CACHE_LIMIT = 128
LARGE_CACHE_LIMIT = 2
LARGE_FILES = frozenset(('evidence.json.gz', 'recording.json.gz'))


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf8')


def _digest(value) -> str:
    return sha256(_encode(value)).hexdigest()


def stat_stamp(path):
    """(size, mtime_ns, ctime_ns, ino) snapshot used only to detect concurrent edits during a read."""
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino


def describe_many(paths, *, max_workers=4):
    """Hash many files with real SHA-256 in parallel (OpenSSL file_digest releases the GIL)."""
    unique = list(dict.fromkeys(Path(p) for p in paths))
    if not unique:
        return {}
    workers = min(max_workers, len(unique), max(1, guard.cpus()))
    if workers <= 1 or len(unique) < 4:
        return {p: ledger.describe(p) for p in unique}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(ledger.describe, unique))
    return dict(zip(unique, results))


def failed_files(folder):
    """Sorted paths of failure records inside one game folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    with os.scandir(folder) as it:
        for entry in it:
            if entry.name.startswith('failed-') and entry.name.endswith('.json.gz') and entry.is_file():
                out.append(Path(entry.path))
    out.sort()
    return out


def proof_file(home, key, role):
    return Path(home)/'pilot'/source.FOLDERS[role]/f'{key}.json.gz'


def game_inputs(home, split, key, folder, *, describe=None, study_files=None, schedule_desc=None):
    """Exact cryptographic {bytes, sha256} of EVERY file that determines a recorded game's row and proofs.

    Always hashes real bytes on disk (via `describe`, which must itself verify real file bytes).
    """
    describe = describe or ledger.describe
    home, folder = Path(home), Path(folder)
    if study_files is None:
        protocol_desc = describe(home/'protocol.json.gz')
        order_desc = describe(home/'pilot/order.json.gz')
    else:
        protocol_desc, order_desc = study_files
    if schedule_desc is None:
        schedule_desc = describe(home/'reference'/split/source.SCHEDULE)
    parent_p = proof_file(home, key, source.PARENT)
    forks_p = proof_file(home, key, source.FORKS)
    failed = failed_files(folder)
    return dict(
        protocol=protocol_desc,
        order=order_desc,
        schedule=schedule_desc,
        summary=describe(folder/'summary.json.gz'),
        recording=describe(folder/'recording.json.gz'),
        evidence=describe(folder/'evidence.json.gz'),
        parent_proof=describe(parent_p) if parent_p.is_file() else None,
        forks_proof=describe(forks_p) if forks_p.is_file() else None,
        failed=[[p.name, describe(p)] for p in failed],
    )


def proof_inputs(home, split, key, folder, role, *, describe=None, study_files=None, schedule_desc=None):
    """Exact cryptographic {bytes, sha256} of every file that determines `Part.proved(pos, role)`.

    Returns None if the proof file itself is absent.
    """
    describe = describe or ledger.describe
    home, folder = Path(home), Path(folder)
    pf = proof_file(home, key, role)
    if not pf.is_file():
        return None
    if study_files is None:
        protocol_desc = describe(home/'protocol.json.gz')
        order_desc = describe(home/'pilot/order.json.gz')
    else:
        protocol_desc, order_desc = study_files
    if schedule_desc is None:
        schedule_desc = describe(home/'reference'/split/source.SCHEDULE)
    return dict(
        protocol=protocol_desc,
        order=order_desc,
        schedule=schedule_desc,
        summary=describe(folder/'summary.json.gz'),
        evidence=describe(folder/'evidence.json.gz'),
        proof=describe(pf),
    )


class ReadCache:
    """Bounded in-process LRU cache for archive.read, keyed strictly by (resolved path, bytes, sha256).

    Large files (evidence/recording) keep at most 2 entries so coordinator RSS stays flat even on 832 games.
    Small files return deep copies so callers can never alias-mutate cached documents.
    """
    def __init__(self, small_limit=SMALL_CACHE_LIMIT, large_limit=LARGE_CACHE_LIMIT):
        self._small_limit, self._large_limit = small_limit, large_limit
        self._small = OrderedDict()
        self._large = OrderedDict()

    def read(self, reader, path, expected=None, *, desc=None, stamp=None):
        """Read via `reader(path, expected)` with in-process reuse keyed strictly by real SHA-256."""
        path = Path(path)
        is_large = path.name in LARGE_FILES
        store, limit = (self._large, self._large_limit) if is_large else (self._small, self._small_limit)
        before_stamp = stat_stamp(path)
        if desc is None or stamp != before_stamp:
            desc = ledger.describe(path)
            before_stamp = stat_stamp(path)
        key = (os.path.abspath(path), desc['bytes'], desc['sha256'])
        hit = store.get(key)
        if hit is not None:
            store.move_to_end(key)
            body, body_sha = hit
            if expected is None or body_sha == expected:
                return body if is_large else deepcopy(body)
            # Stored without expected (or mismatched expected): run real reader so exact exception is raised.
            body = reader(path, expected)
            after_stamp = stat_stamp(path)
            if after_stamp == before_stamp:
                store[key] = (body if is_large else deepcopy(body), expected)
                store.move_to_end(key)
            return body
        body = reader(path, expected)
        try:
            after_stamp = stat_stamp(path)
        except OSError:
            after_stamp = None
        if after_stamp == before_stamp:
            store[key] = (body if is_large else deepcopy(body), expected)
            while len(store) > limit:
                store.popitem(last=False)
        return body

    def put(self, path, body, *, expected=None, desc=None):
        """Record an already-unsealed object returned by the producer's own archive.read."""
        path = Path(path)
        is_large = path.name in LARGE_FILES
        if desc is None:
            desc = ledger.describe(path)
        key = (os.path.abspath(path), desc['bytes'], desc['sha256'])
        store, limit = (self._large, self._large_limit) if is_large else (self._small, self._small_limit)
        store[key] = (body if is_large else deepcopy(body), expected)
        store.move_to_end(key)
        while len(store) > limit:
            store.popitem(last=False)


class SessionCache:
    """Strictly in-process, non-persistent cache of results verified by THIS process from real files.

    Never reads from or writes to disk. Every entry is keyed by exact real file SHA-256 digests and
    expires when the process ends.
    """
    def __init__(self, max_entries=MAX_SESSION_ENTRIES):
        self._max = max_entries
        self._rows = OrderedDict()          # (study, binding_sha, pos, job, split, artifact) -> (inputs, row)
        self._proofs = OrderedDict()        # (study, binding_sha, pos, job, split, artifact, role) -> proof_inputs
        self._trajectories = OrderedDict()  # (abspath, bytes, sha256, expected_evidence_sha) -> trajectory

    def _put(self, store, key, value):
        store[key] = value
        store.move_to_end(key)
        while len(store) > self._max:
            store.popitem(last=False)

    def lookup_row(self, study_name, binding, position, job_key, split, artifact, inputs):
        key = (study_name, _digest(binding), position, job_key, split, artifact)
        hit = self._rows.get(key)
        if hit is not None and hit[0] == inputs:
            self._rows.move_to_end(key)
            return deepcopy(hit[1])
        return None

    def remember_row(self, study_name, binding, position, job_key, split, artifact, inputs, row):
        key = (study_name, _digest(binding), position, job_key, split, artifact)
        self._put(self._rows, key, (deepcopy(inputs), deepcopy(row)))

    def lookup_proof(self, study_name, binding, position, job_key, split, artifact, role, p_inputs):
        if p_inputs is None:
            return False
        key = (study_name, _digest(binding), position, job_key, split, artifact, role)
        hit = self._proofs.get(key)
        if hit is not None and hit == p_inputs:
            self._proofs.move_to_end(key)
            return True
        return False

    def remember_proof(self, study_name, binding, position, job_key, split, artifact, role, p_inputs):
        if p_inputs is None:
            return
        key = (study_name, _digest(binding), position, job_key, split, artifact, role)
        self._put(self._proofs, key, deepcopy(p_inputs))

    def lookup_trajectory(self, ev_path, ev_desc, expected_sha):
        if ev_desc is None or not expected_sha:
            return None
        key = (os.path.abspath(ev_path), ev_desc['bytes'], ev_desc['sha256'], expected_sha)
        hit = self._trajectories.get(key)
        if hit is not None:
            self._trajectories.move_to_end(key)
        return hit

    def remember_trajectory(self, ev_path, ev_desc, expected_sha, trajectory):
        if ev_desc is None or not expected_sha or not isinstance(trajectory, str):
            return
        key = (os.path.abspath(ev_path), ev_desc['bytes'], ev_desc['sha256'], expected_sha)
        self._put(self._trajectories, key, trajectory)
