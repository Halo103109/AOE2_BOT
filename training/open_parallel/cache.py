"""Cryptographically bound caches for verified game reads, proofs and rows.

Every persistent entry lives only beside the study inside rl-loop-parallel/<study>/index.json, is
written only by the coordinator holding coordinator.lock, and is sealed with SHA-256.

A cached entry is reused ONLY when the real cryptographic SHA-256 of EVERY input file currently on
disk matches the exact input digests recorded when the producer's own checks succeeded. Never trust
mtime, file size, inode or an external claim to skip real evidence. Any mismatch, missing file,
corruption, schema change, binding change or producer change forces full real re-verification.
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

SCHEMA = 'ab.open-parallel.index.v1'
INDEX = 'index.json'
MAX_INDEX_ENTRIES = 4096
SMALL_CACHE_LIMIT = 128
LARGE_CACHE_LIMIT = 2
LARGE_FILES = frozenset(('evidence.json.gz', 'recording.json.gz'))


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('utf8')


def _digest(value) -> str:
    return sha256(_encode(value)).hexdigest()


def producer_tag(prod):
    """Exact identity of the producer whose rows and proof verdicts are cached."""
    return dict(revision=prod.revision, loop=prod.loop, changed=bool(prod.changed),
                has_proofs=prod.proofs is not None)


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


def _valid_desc(value):
    return (isinstance(value, dict) and set(value) == {'bytes', 'sha256'}
            and type(value['bytes']) is int and value['bytes'] >= 0
            and isinstance(value['sha256'], str) and len(value['sha256']) == 64)


def _valid_inputs(inputs):
    if not isinstance(inputs, dict):
        return False
    req = {'protocol', 'order', 'schedule', 'summary', 'recording', 'evidence',
           'parent_proof', 'forks_proof', 'failed'}
    if set(inputs) != req:
        return False
    for k in ('protocol', 'order', 'schedule', 'summary', 'recording', 'evidence'):
        if not _valid_desc(inputs[k]):
            return False
    for k in ('parent_proof', 'forks_proof'):
        if inputs[k] is not None and not _valid_desc(inputs[k]):
            return False
    failed = inputs['failed']
    if not isinstance(failed, list):
        return False
    return all(isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and _valid_desc(item[1])
               for item in failed)


class ReadCache:
    """Bounded in-process LRU cache for archive.read, keyed strictly by (resolved path, bytes, sha256).

    Large files (evidence/recording) keep at most 2 entries so coordinator RSS stays flat even on 832 games.
    """
    def __init__(self, small_limit=SMALL_CACHE_LIMIT, large_limit=LARGE_CACHE_LIMIT):
        self._small_limit, self._large_limit = small_limit, large_limit
        self._small = OrderedDict()
        self._large = OrderedDict()

    def read(self, archive_mod, path, expected=None, *, desc=None):
        path = Path(path)
        if desc is None:
            desc = ledger.describe(path)
        key = (os.path.abspath(path), desc['bytes'], desc['sha256'])
        store, limit = ((self._large, self._large_limit) if path.name in LARGE_FILES
                        else (self._small, self._small_limit))
        hit = store.get(key)
        if hit is not None:
            store.move_to_end(key)
            body, body_sha = hit
            if expected is not None and body_sha != expected:
                # Re-run real archive.read so the producer's exact exception is raised.
                return archive_mod.read(path, expected)
            return body
        body = archive_mod.read(path, expected)
        body_sha = expected
        if body_sha is None:
            # Small files only or compute from canonical unsealed payload only when needed;
            # store None when expected wasn't provided (if a later caller passes expected, re-verify once).
            body_sha = None
        if expected is None and path.name not in LARGE_FILES:
            # For small files (summary, schedule, protocol, order), store body_sha cheaply via raw lookup?
            # We only ever compare expected when expected is not None, so None triggers a single re-check if needed.
            pass
        store[key] = (body, body_sha)
        while len(store) > limit:
            store.popitem(last=False)
        return body

    def put(self, path, body, *, expected=None, desc=None):
        """Record an already-unsealed object returned by the producer's own archive.read."""
        path = Path(path)
        if desc is None:
            desc = ledger.describe(path)
        key = (os.path.abspath(path), desc['bytes'], desc['sha256'])
        store, limit = ((self._large, self._large_limit) if path.name in LARGE_FILES
                        else (self._small, self._small_limit))
        store[key] = (body, expected)
        store.move_to_end(key)
        while len(store) > limit:
            store.popitem(last=False)


class Index:
    """Read-all, single-desk-write persistent index of cryptographically verified game rows and proofs."""
    def __init__(self, base, producer, *, own_desk=None):
        self.base = Path(base)
        self.tag = producer_tag(producer)
        self.own_desk = Path(own_desk) if own_desk is not None else None
        # (study_name, binding_sha, position) -> list of verified entry dicts
        self._entries = {}
        # Entries owned/written by this coordinator desk: (study_name, binding_sha, position) -> entry dict
        self._owned = OrderedDict()
        self._dirty = False
        self._load_all()

    def _load_file(self, path, *, is_own=False):
        try:
            raw = json.loads(Path(path).read_bytes())
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict) or set(raw) != {'body', 'sha256'}:
            return
        body, claimed = raw.get('body'), raw.get('sha256')
        if not isinstance(body, dict) or not isinstance(claimed, str) or _digest(body) != claimed:
            return
        if body.get('schema') != SCHEMA or body.get('producer') != self.tag:
            return
        items = body.get('entries')
        if not isinstance(items, list):
            return
        for item in items:
            if not self._valid_entry(item):
                continue
            key = (item['study'], item['binding'], item['position'])
            bucket = self._entries.setdefault(key, [])
            if item not in bucket:
                bucket.append(item)
            if is_own:
                self._owned[key] = item
                self._owned.move_to_end(key)

    @staticmethod
    def _valid_entry(item):
        if not isinstance(item, dict):
            return False
        if not (isinstance(item.get('study'), str) and isinstance(item.get('binding'), str)
                and len(item['binding']) == 64 and type(item.get('position')) is int and item['position'] > 0
                and isinstance(item.get('job'), str) and len(item['job']) == 64
                and isinstance(item.get('split'), str) and isinstance(item.get('artifact'), str)
                and _valid_inputs(item.get('inputs'))):
            return False
        for flag in ('has_trajectory', 'parent_proof_valid', 'forks_proof_valid', 'forks_proof_trusted'):
            v = item.get(flag)
            if v is not None and type(v) is not bool:
                return False
        row = item.get('row')
        if row is not None and not isinstance(row, dict):
            return False
        return True

    def _load_all(self):
        root = self.base.parent/ledger.ROOT
        if not root.is_dir():
            return
        own_path = (self.own_desk/INDEX).resolve() if self.own_desk is not None else None
        for path in sorted(root.glob(f'*/{INDEX}')):
            is_own = own_path is not None and path.resolve() == own_path
            self._load_file(path, is_own=is_own)

    def lookup(self, study_name, binding, position, job_key, split, artifact, inputs):
        """Return matching verified entry ONLY if every cryptographic input digest matches exactly."""
        b_sha = _digest(binding)
        for item in reversed(self._entries.get((study_name, b_sha, position), ())):
            if (item['job'] == job_key and item['split'] == split and item['artifact'] == artifact
                    and item['inputs'] == inputs):
                return item
        return None

    def lookup_with_other_proof(self, study_name, binding, position, job_key, split, artifact, inputs, changed_proof_key):
        """Return an entry with identical game files and unchanged other proof, when only one proof file was added."""
        b_sha = _digest(binding)
        same_keys = ('protocol', 'order', 'schedule', 'summary', 'recording', 'evidence', 'failed',
                     'parent_proof' if changed_proof_key == 'forks_proof' else 'forks_proof')
        for item in reversed(self._entries.get((study_name, b_sha, position), ())):
            if (item['job'] == job_key and item['split'] == split and item['artifact'] == artifact
                    and item.get('row') is not None
                    and all(item['inputs'].get(k) == inputs.get(k) for k in same_keys)):
                return item
        return None

    def remember(self, study_name, binding, position, job_key, split, artifact, inputs, *,
                 row=None, has_trajectory=None, parent_proof_valid=None,
                 forks_proof_valid=None, forks_proof_trusted=None):
        """Store a newly verified result for exact cryptographic input digests."""
        b_sha = _digest(binding)
        existing = self.lookup(study_name, binding, position, job_key, split, artifact, inputs)
        merged = dict(
            study=study_name, binding=b_sha, position=position, job=job_key, split=split,
            artifact=artifact, inputs=deepcopy(inputs),
            row=deepcopy(existing['row']) if existing and existing.get('row') is not None else None,
            has_trajectory=existing.get('has_trajectory') if existing else None,
            parent_proof_valid=existing.get('parent_proof_valid') if existing else None,
            forks_proof_valid=existing.get('forks_proof_valid') if existing else None,
            forks_proof_trusted=existing.get('forks_proof_trusted') if existing else None,
        )
        if row is not None:
            merged['row'] = deepcopy(row)
            merged['has_trajectory'] = bool(has_trajectory)
        if parent_proof_valid is not None:
            merged['parent_proof_valid'] = bool(parent_proof_valid)
        if forks_proof_valid is not None:
            merged['forks_proof_valid'] = bool(forks_proof_valid)
        if forks_proof_trusted is not None:
            merged['forks_proof_trusted'] = bool(forks_proof_trusted)
        if existing == merged:
            return
        key = (study_name, b_sha, position)
        bucket = self._entries.setdefault(key, [])
        bucket[:] = [e for e in bucket if e['inputs'] != inputs]
        bucket.append(merged)
        if len(bucket) > 4:
            del bucket[:-4]
        self._owned[key] = merged
        self._owned.move_to_end(key)
        while len(self._owned) > MAX_INDEX_ENTRIES:
            self._owned.popitem(last=False)
        self._dirty = True

    def save(self, desk):
        """Atomically persist owned entries inside this coordinator's desk. Caller must hold coordinator.lock."""
        if not self._dirty or desk.held is None:
            return
        body = dict(schema=SCHEMA, producer=self.tag, entries=list(self._owned.values()))
        ledger.dump(desk.folder/INDEX, dict(body=body, sha256=_digest(body)))
        self._dirty = False
