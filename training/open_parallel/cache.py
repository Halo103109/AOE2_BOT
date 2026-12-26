"""Strictly in-process verified caches for game reads, rows, trajectories and proof checks.

Security boundary:
- A SHA-256 that the same storage or process can recompute is only a content identifier. It NEVER
  grants authenticity to a derived row, trajectory, outcome, game identity, proof verdict or
  partition closure result loaded from disk across runs.
- No unauthenticated cross-run index (such as rl-loop-parallel/<study>/index.json) is
  ever loaded or trusted to answer referee, routing, stop-rule, registration, admission, proof or
  closure questions.
- Within a single trusted process, `SessionCache` and `ReadCache` may reuse results that THIS
  process itself just computed and verified from the real original study files, keyed strictly by
  exact real cryptographic file digests ({bytes, sha256}) verified on disk. Any byte change
  (including same-size, preserved-mtime edits or gzip recompression) misses immediately and falls
  back to full original verification. See history.py for the separate authenticated formal audit.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path

from . import guard, ledger, safeio, source

MAX_SESSION_ENTRIES = 4096
SMALL_CACHE_LIMIT = 128
LARGE_CACHE_LIMIT = 2
LARGE_FILES = frozenset(('evidence.json.gz', 'recording.json.gz'))
_MAX_ATOMIC_RETRIES = 4


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf8')


def _digest(value) -> str:
    return sha256(_encode(value)).hexdigest()


def stat_stamp(path):
    """(size, mtime_ns, ctime_ns, ino) snapshot (advisory only; never authorizes cache hits)."""
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino


def read_snapshot(path):
    """Read raw file bytes from a single open descriptor and hash that exact immutable buffer."""
    raw = safeio.read(path)
    return raw, dict(bytes=len(raw), sha256=sha256(raw).hexdigest())


def _unseal_from_reader(reader):
    """Return the producer's exact `unseal` function when `reader` is `training.loop.archive.read`."""
    if (getattr(reader, '__name__', None) == 'read'
            and getattr(reader, '__module__', None) == 'training.loop.archive'
            and isinstance(getattr(reader, '__globals__', None), dict)):
        fn = reader.__globals__.get('unseal')
        if callable(fn):
            return fn
    return None


def _parse_sealed_bytes(raw, unseal_fn, expected=None):
    """Decompress, JSON-parse and unseal directly from one immutable bytes buffer `raw`."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as gz:
        record = json.load(gz)
    body = unseal_fn(record, expected)
    return body, record['sha256']


def describe_many(paths, *, max_workers=4, stamps=None):
    """Hash many files with real SHA-256 in parallel (OpenSSL file_digest releases the GIL)."""
    unique = list(dict.fromkeys(Path(p) for p in paths))
    if not unique:
        return {}
    workers = min(max_workers, len(unique), max(1, guard.cpus()))
    def describe(path):
        return ledger.describe(path) if stamps is None else safeio.describe(path, stamps[path])

    if workers <= 1 or len(unique) < 4:
        return {p: describe(p) for p in unique}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(describe, unique))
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
        recording=describe(folder/'recording.json.gz'),
        proof=describe(pf),
    )


class ReadCache:
    """Bounded in-process LRU cache for archive.read, keyed strictly by (resolved path, bytes, sha256).

    Atomic read guarantee:
    - For standard `training.loop.archive.read`, raw bytes are read once into an immutable `bytes`
      buffer; BOTH the cryptographic `{bytes, sha256}` key AND gzip/JSON/canonical `unseal` parsing
      come from that exact same buffer. A post-read byte-digest check verifies the file on disk did
      not change during parsing; if it changed or was replaced, the read is retried and verified
      against the new bytes without caching or returning a mismatched binding.
    - For custom/wrapped readers, real SHA-256 is verified both before and after calling `reader`;
      any byte change during `reader` prevents caching under the old SHA and retries until verified.
    - Caller-supplied `desc`/`stamp` hints are never trusted to bypass real byte SHA-256 verification.
    - Large files (evidence/recording) keep at most 2 entries so coordinator RSS stays flat on 832 games.
    - Small files return deep copies so callers can never alias-mutate cached documents.
    """
    def __init__(self, small_limit=SMALL_CACHE_LIMIT, large_limit=LARGE_CACHE_LIMIT):
        self._small_limit, self._large_limit = small_limit, large_limit
        self._small = OrderedDict()
        self._large = OrderedDict()

    def _evict(self, store, limit):
        while len(store) > limit:
            store.popitem(last=False)

    def read_with_desc(self, reader, path, expected=None, *, desc=None, stamp=None):
        """Atomically read `(body, actual_desc)` where `body` and `actual_desc` bind to identical bytes."""
        path = Path(path)
        abspath = os.path.abspath(path)
        is_large = path.name in LARGE_FILES
        store, limit = (self._large, self._large_limit) if is_large else (self._small, self._small_limit)
        unseal_fn = _unseal_from_reader(reader)

        if unseal_fn is not None:
            # Fast streaming hit check for large files when the large cache is non-empty:
            # avoids allocating a compressed bytes buffer on a cache hit, and discards `probe_desc` on miss.
            if is_large and store:
                probe_desc = ledger.describe(path)
                probe_key = (abspath, probe_desc['bytes'], probe_desc['sha256'])
                hit = store.get(probe_key)
                if hit is not None:
                    body, inner_sha = hit
                    if inner_sha is not None:
                        if expected is not None and inner_sha != expected:
                            raise ValueError('artifact digest mismatch')
                        store.move_to_end(probe_key)
                        return body, probe_desc
            for _ in range(_MAX_ATOMIC_RETRIES):
                raw, actual_desc = read_snapshot(path)
                key = (abspath, actual_desc['bytes'], actual_desc['sha256'])
                hit = store.get(key)
                if hit is not None:
                    body, inner_sha = hit
                    if inner_sha is not None:
                        del raw
                        if expected is not None and inner_sha != expected:
                            raise ValueError('artifact digest mismatch')
                        store.move_to_end(key)
                        return (body if is_large else deepcopy(body)), actual_desc
                # Parse and unseal strictly from the exact immutable `raw` buffer whose digest is `actual_desc`.
                body, inner_sha = _parse_sealed_bytes(raw, unseal_fn, expected)
                del raw
                try:
                    after_desc = ledger.describe(path)
                except OSError:
                    after_desc = None
                if after_desc != actual_desc:
                    # File was replaced or modified during parsing: never cache/return stale read; re-read & verify.
                    continue
                store[key] = (body if is_large else deepcopy(body), inner_sha)
                store.move_to_end(key)
                self._evict(store, limit)
                return (body if is_large else deepcopy(body)), actual_desc
            raise ValueError(f'{path} changed concurrently during read')

        # Custom / wrapped reader path: verify exact real SHA-256 before AND after calling `reader`.
        for _ in range(_MAX_ATOMIC_RETRIES):
            before_desc = ledger.describe(path)
            key = (abspath, before_desc['bytes'], before_desc['sha256'])
            hit = store.get(key)
            if hit is not None:
                body, cached_sha = hit
                if expected is None or (cached_sha is not None and cached_sha == expected):
                    store.move_to_end(key)
                    return (body if is_large else deepcopy(body)), before_desc
            body = reader(path, expected)
            try:
                after_desc = ledger.describe(path)
            except OSError:
                after_desc = None
            if after_desc != before_desc:
                # File changed during reader(): never cache under `before_desc`; re-read & verify.
                continue
            store[key] = (body if is_large else deepcopy(body), expected)
            store.move_to_end(key)
            self._evict(store, limit)
            return (body if is_large else deepcopy(body)), after_desc
        raise ValueError(f'{path} changed concurrently during read')

    def read(self, reader, path, expected=None, *, desc=None, stamp=None):
        """Read via `reader(path, expected)` with atomic in-process reuse keyed strictly by real SHA-256."""
        return self.read_with_desc(reader, path, expected, desc=desc, stamp=stamp)[0]

    def put(self, path, body, *, expected=None, desc=None):
        """Record an already-unsealed object only if its exact bytes and canonical body match disk."""
        path = Path(path)
        raw, actual_desc = read_snapshot(path)
        if desc is not None and actual_desc != desc:
            return
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode='rb') as gz:
            record = json.load(gz)
        del raw
        if not (isinstance(record, dict) and set(record) == {'body', 'sha256'}):
            raise ValueError('artifact digest mismatch')
        inner_sha = record['sha256']
        if expected is not None and inner_sha != expected:
            raise ValueError('artifact digest mismatch')
        if _digest(record['body']) != inner_sha or _digest(body) != inner_sha:
            raise ValueError('artifact digest mismatch')
        is_large = path.name in LARGE_FILES
        key = (os.path.abspath(path), actual_desc['bytes'], actual_desc['sha256'])
        store, limit = (self._large, self._large_limit) if is_large else (self._small, self._small_limit)
        store[key] = (body if is_large else deepcopy(body), inner_sha)
        store.move_to_end(key)
        self._evict(store, limit)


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
