"""Write-once gzip JSON shards for knight-search runs: save, verify and reuse.

A shard lives at ``root/<split>/<key>.json.gz``. Its single gzip member holds one
canonical UTF-8 JSON envelope that binds the split, key, study digest and the
SHA-256 of the canonical payload. A root therefore serves exactly one study: a
different study under the same split and key is refused as different data.
Existing shards are reused when their verified canonical JSON is identical,
even if another zlib build compressed it to different bytes.
Only the Python standard library is used.
"""
from __future__ import annotations

from hashlib import sha256
import gzip
import json
import math
import os
from pathlib import Path
import re
import secrets
import zlib

SCHEMA = "knight-search.shard.v1"
SPLITS = ("train", "validation", "final", "smoke")
LIMIT = 32 * 1024 * 1024
KEY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")
STUDY = re.compile(r"[0-9a-f]{64}")
RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10))}


class ShardError(ValueError):
    """Invalid argument, corrupt shard or conflicting existing data."""


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf8")


def _native(value):
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ShardError("non-finite number")
    elif type(value) is list:
        for item in value:
            _native(item)
    elif type(value) is dict:
        for k, item in value.items():
            if type(k) is not str:
                raise ShardError("object keys must be strings")
            _native(item)
    else:
        raise ShardError(f"not a native JSON value: {type(value).__name__}")


def _pairs(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ShardError("duplicate key")
    return dict(pairs)


def _path(root, split, key, study):
    if type(split) is not str or split not in SPLITS:
        raise ShardError("unknown split")
    if type(key) is not str or not KEY.fullmatch(key) or key.lower() in RESERVED:
        raise ShardError("key must be a portable ASCII name")
    if type(study) is not str or not STUDY.fullmatch(study):
        raise ShardError("study must be 64 lowercase hex digits")
    return Path(root) / split, Path(root) / split / f"{key}.json.gz"


def _envelope(split, key, study, payload):
    if type(payload) is not dict:
        raise ShardError("payload must be a dict")
    _native(payload)
    head = dict(schema=SCHEMA, split=split, key=key, study=study,
                sha256=sha256(_encoded(payload)).hexdigest())
    return dict(head, payload=payload), sha256(_encoded(head)).hexdigest()


def _read(path, split, key, study):
    """Return (canonical bytes, payload, digest); raise on anything but a valid shard."""
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ShardError(f"not a regular shard file: {path.name}")
    with path.open("rb") as f:
        blob = f.read(LIMIT + (1 << 20))
    unzip = zlib.decompressobj(wbits=31)
    try:
        raw = unzip.decompress(blob, LIMIT + 1)
    except zlib.error as e:
        raise ShardError(f"corrupt gzip: {path.name}") from e
    if len(raw) > LIMIT:
        raise ShardError("shard exceeds size limit")
    if not unzip.eof or unzip.unused_data or unzip.unconsumed_tail:
        raise ShardError(f"truncated or trailing data: {path.name}")
    try:
        doc = json.loads(raw.decode("utf8"), object_pairs_hook=_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ShardError(f"invalid JSON: {path.name}") from e
    if type(doc) is not dict or set(doc) != {"schema", "split", "key", "study", "sha256", "payload"}:
        raise ShardError("unexpected envelope")
    if (doc["schema"], doc["split"], doc["key"], doc["study"]) != (SCHEMA, split, key, study):
        raise ShardError(f"shard is bound to another split, key or study: {path.name}")
    again, digest = _envelope(split, key, study, doc["payload"])
    if again != doc or _encoded(doc) != raw:
        raise ShardError(f"content hash or canonical form mismatch: {path.name}")
    return raw, doc["payload"], digest


def save(root, split, key, payload, *, study):
    """Write a shard once and return its 64-hex logical digest; identical data is reused."""
    folder, path = _path(root, split, key, study)
    doc, digest = _envelope(split, key, study, payload)
    raw = _encoded(doc)
    if len(raw) > LIMIT:
        raise ShardError("shard exceeds size limit")
    if folder.is_symlink():
        raise ShardError("split folder is a symbolic link")
    if os.path.lexists(path):
        return _reuse(path, split, key, study, raw, digest)
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f".{key}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            blob = gzip.compress(raw, compresslevel=9, mtime=0)
            f.write(blob[:9] + b"\xff" + blob[10:])  # same header on every OS
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(temp, path)  # never replaces an existing name, unlike rename on POSIX
        except FileExistsError:
            return _reuse(path, split, key, study, raw, digest)
    finally:
        temp.unlink(missing_ok=True)
    return digest


def _reuse(path, split, key, study, raw, digest):
    if _read(path, split, key, study)[0] != raw:
        raise ShardError(f"different data already stored: {path.name}")
    return digest


def load(root, split, key, *, study):
    """Return the verified payload of an existing shard."""
    return _read(_path(root, split, key, study)[1], split, key, study)[1]


def exists(root, split, key, *, study):
    """False only when nothing is at the shard path; True for a valid shard; raise otherwise."""
    path = _path(root, split, key, study)[1]
    if not os.path.lexists(path):
        return False
    _read(path, split, key, study)
    return True
