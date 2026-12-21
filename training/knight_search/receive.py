"""Receive a raw LAB-02 Colab results archive offline: check structure, then publish once.

The archive is the ZIP written by the notebook's export cell. It may hold only
``results/(smoke|train)/<name>.json.gz`` shards and flat ``run-<digits>.txt`` logs.
Everything is checked in a private staging folder, which is then renamed to an unused
target holding the original archive bytes, the original entry bytes and
``receive.json``. Passing here proves structure and integrity only. Scores are
replayed independently by ``python -m training.knight_search.fit --verify``.
Only the Python standard library is used; nothing is downloaded or trained.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
import struct
import sys
import zipfile
import zlib

from training.tactical_clone.archive import encoded, stamp
from . import evolution, fit, notebook, protocol as pr, shards

SCHEMA = "knight-search.receive.v1"
BACKENDS = ("python", "numpy", "cuda", "torch-cpu")  # fit --backend choices
SPLITS = ("smoke", "train")
ARCHIVE_LIMIT = 512 << 20
TOTAL_LIMIT = 1 << 30
SHARD_LIMIT = shards.LIMIT + (1 << 20)  # largest file shards will read
LOG_LIMIT = 16 << 20
MAX_LOGS = 512
RATIO, RATIO_FLOOR = 256, 1 << 16  # deflate bombs: limit expansion of non-trivial entries
ENTRY = re.compile(r"results/(smoke|train)/([A-Za-z][A-Za-z0-9_-]{0,63})\.json\.gz|run-[0-9]{1,20}\.txt")
HEX = re.compile(r"[0-9a-f]{64}")
MANIFEST = {"schema", "plan", "source", "training_data", "split", "seeds", "population", "generations",
            "checkpoint_every", "priors"}


class ReceiveError(ValueError):
    """The archive, digest or target is refused; nothing was published."""


def _require(condition, what):
    if not condition:
        raise ReceiveError(what)


def default_manifests():
    """The manifests fit itself writes for the notebook's registered training inputs."""
    return {split: fit.manifest(notebook.DIGESTS[split], split) for split in SPLITS}


def _schedule(cfg, split):
    """[(key, prior, seed, end)] in the exact order fit writes checkpoints."""
    _require(type(cfg) is dict and set(cfg) == MANIFEST and cfg["schema"] == "knight.fit.v1"
             and cfg["split"] == split and cfg["plan"] == pr.PLAN_HASH, f"not a fit manifest for {split}")
    n, every = cfg["generations"], cfg["checkpoint_every"]
    _require(type(n) is int and type(every) is int and 0 < every <= n and n % every == 0,
             "manifest checkpoint schedule")
    return [(fit.run_key(prior, seed, end), prior, seed, end)
            for prior in cfg["priors"] for seed in cfg["seeds"] for end in range(every, n + 1, every)]


def _layout(raw, infos):
    """Entries must tile the file from byte 0 up to one plain central directory."""
    _require(len(raw) >= 22 and raw[-22:-18] == b"PK\x05\x06",
             "archive must end with a plain ZIP directory and no comment")
    disk, cd_disk, here, total, size, offset, comment = struct.unpack("<HHHHIIH", raw[-18:])
    _require(not (disk or cd_disk or comment) and here == total == len(infos)
             and offset + size + 22 == len(raw), "unexpected ZIP directory layout")
    pos = 0
    for info in sorted(infos, key=lambda i: i.header_offset):
        _require(info.header_offset == pos, "gap, overlap or extra data between ZIP entries")
        head = raw[pos:pos + 30]
        _require(len(head) == 30 and head[:4] == b"PK\x03\x04", "bad local ZIP header")
        name, extra = struct.unpack("<HH", head[26:30])
        pos += 30 + name + extra + info.compress_size
        if info.flag_bits & 8:
            pos += 16 if raw[pos:pos + 4] == b"PK\x07\x08" else 12
    _require(pos == offset, "extra data before the ZIP directory")


def _entries(raw, limit):
    """Return {name: original bytes} after every per-entry check."""
    try:
        archive = zipfile.ZipFile(BytesIO(raw))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, EOFError) as e:
        raise ReceiveError("not a readable ZIP archive") from e
    files, total, logs = {}, 0, 0
    with archive:
        infos = archive.infolist()
        _require(0 < len(infos) <= limit, "archive has no entries or too many entries")
        _layout(raw, infos)
        names = [i.orig_filename for i in infos]
        _require(len({n.lower() for n in names}) == len(names), "duplicate entry name")
        for info in infos:
            name = info.filename
            _require(name == info.orig_filename and ENTRY.fullmatch(name), f"unexpected entry {name!r}")
            mode = info.external_attr >> 16
            _require(not info.is_dir() and not info.external_attr & 0x10
                     and stat.S_IFMT(mode) in (0, stat.S_IFREG), f"link or non-regular entry {name!r}")
            _require(not info.flag_bits & 1, f"encrypted entry {name!r}")
            _require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                     f"unsupported compression {name!r}")
            is_log = name.startswith("run-")
            logs += is_log
            size = info.file_size
            _require(0 < size <= (LOG_LIMIT if is_log else SHARD_LIMIT), f"unreasonable size {name!r}")
            _require(size <= RATIO_FLOOR or size <= RATIO * info.compress_size,
                     f"compression ratio too high {name!r}")
            _require(info.compress_type == zipfile.ZIP_DEFLATED or size == info.compress_size,
                     f"stored size mismatch {name!r}")
            total += size
            _require(total <= TOTAL_LIMIT and logs <= MAX_LOGS, "archive expands beyond limits")
            try:
                with archive.open(info) as f:
                    data = f.read(size + 1)  # CRC is checked when the end is reached
            except (zipfile.BadZipFile, EOFError, zlib.error, OSError, ValueError) as e:
                raise ReceiveError(f"corrupt entry {name!r}") from e
            _require(len(data) == size, f"corrupt entry {name!r}")
            if is_log:
                try:
                    _require("\0" not in data.decode("utf8"), f"binary log {name!r}")
                except UnicodeDecodeError as e:
                    raise ReceiveError(f"log is not UTF-8 text {name!r}") from e
            files[name] = data
    return files


def _population(pop, seed, size, what):
    try:  # the generation-0 form checks only the population itself
        evolution.validate(dict(seed=seed, size=size, generation=0, population=pop, best=None, score=None))
    except ValueError as e:
        raise ReceiveError(f"{what}: {e}") from e


def _checkpoint(block, prior, seed, end, cfg, previous, key):
    """Shape and continuity only. Scores are trusted to nothing until fit --verify."""
    every, size = cfg["checkpoint_every"], cfg["population"]
    _require(type(block) is dict and set(block) == {"prior", "evaluations", "next"}
             and block["prior"] == prior, f"{key}: not a checkpoint of this prior")
    records = block["evaluations"]
    _require(type(records) is list and len(records) == every, f"{key}: wrong number of generations")
    for i, rec in enumerate(records):
        _require(type(rec) is dict and set(rec) == {"generation", "population", "scores"}
                 and type(rec["generation"]) is int and rec["generation"] == end - every + i, f"{key}: generation record {i}")
        _population(rec["population"], seed, size, key)
        scores = rec["scores"]
        _require(type(scores) is list and len(scores) == size and all(type(s) is int for s in scores),
                 f"{key}: scores must be {size} integers")
    _require(records[0]["population"] == previous["population"]
             and records[0]["generation"] == previous["generation"],
             f"{key}: does not continue the previous checkpoint of seed {seed}")
    state = block["next"]
    try:
        evolution.validate(state)
    except ValueError as e:
        raise ReceiveError(f"{key}: {e}") from e
    _require((state["seed"], state["size"], state["generation"]) == (seed, size, end),
             f"{key}: next state is not seed {seed}, generation {end}")


def _split(root, split, names, cfg, smoke):
    """Check one phase against its manifest; return its summary."""
    order = _schedule(cfg, split)
    study = stamp(encoded(cfg))
    allowed = {k for k, *_ in order} | {"finish"}
    if split == "smoke":
        allowed |= {"passed-" + b for b in BACKENDS}
    unknown = sorted(names - allowed)
    _require(not unknown, f"{split}: names outside the manifest schedule: {unknown[:3]}")
    present = [row for row in order if row[0] in names]
    _require(present == order[:len(present)],
             f"{split}: checkpoints are not a gap-free prefix of the schedule")

    def load(key, at=study):
        try:
            return shards.load(root, split, key, study=at)
        except shards.ShardError as e:
            raise ReceiveError(f"{split}/{key}: {e}") from e

    payloads, states = {}, {}
    for key, prior, seed, end in present:
        block = payloads[key] = load(key)
        previous = states.get((prior, seed)) or evolution.start(seed, cfg["population"])
        _checkpoint(block, prior, seed, end, cfg, previous, f"{split}/{key}")
        states[prior, seed] = block["next"]
    finish = None
    if "finish" in names:
        _require(len(present) == len(order), f"{split}: finish without every checkpoint")
        every = cfg["checkpoint_every"]
        winners = {prior: [dict(seed=seed, genes=states[prior, seed]["best"],
                                train_score=states[prior, seed]["score"],
                                checkpoints=[stamp(encoded(payloads[fit.run_key(prior, seed, end)]))
                                             for end in range(every, cfg["generations"] + 1, every)])
                           for seed in cfg["seeds"]] for prior in cfg["priors"]}
        finish = load("finish")
        _require(encoded(finish) == encoded(dict(manifest=cfg, winners=winners)),
                 f"{split}: finish does not match its manifest and checkpoints")
    passed = sorted(n[7:] for n in names if n.startswith("passed-"))
    for backend in passed:
        _require(finish is not None, "pilot receipt without a finished pilot")
        receipt = load("passed-" + backend, pr.PLAN_HASH)
        expect = dict(plan=pr.PLAN_HASH, source=cfg["source"], backend=backend, experiment=study,
                      validated=True, result=stamp(encoded(finish)))
        _require(encoded(receipt) == encoded(expect), f"pilot receipt passed-{backend} does not match")
    if split == "train" and names:
        _require(smoke["passed"], "train results without a passed pilot")
        _require(smoke["source"] == cfg["source"], "train and pilot used different sources")
    return dict(study=study, training_data=cfg["training_data"], source=cfg["source"],
                checkpoints=len(present), scheduled=len(order), finish=finish is not None,
                passed=passed, complete=finish is not None and (split != "smoke" or bool(passed)))


def _write(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def receive(archive, digest, target, *, interrupted=False, manifests=None):
    """Publish a checked copy of ``archive`` at the unused ``target``; return the receipt.

    ``interrupted`` must be set for a mid-run backup; checkpoints must still be a
    gap-free prefix of the schedule. ``manifests`` defaults to what fit writes for
    the notebook's registered inputs and exists so synthetic tests can shrink it.
    """
    archive, target = Path(archive), Path(target)
    _require(type(digest) is str and HEX.fullmatch(digest), "expected sha256 must be 64 lowercase hex digits")
    _require(type(interrupted) is bool, "interrupted must be a bool")
    _require(not os.path.lexists(target), "target already exists")
    _require(target.name not in ("", ".", "..") and target.parent.is_dir(), "target parent folder must exist")
    _require(not archive.is_symlink() and archive.is_file(), "archive must be a regular file")
    _require(22 <= archive.stat().st_size <= ARCHIVE_LIMIT, "unreasonable archive size")
    with archive.open("rb") as f:
        raw = f.read(ARCHIVE_LIMIT + 1)
    _require(len(raw) <= ARCHIVE_LIMIT, "unreasonable archive size")
    _require(sha256(raw).hexdigest() == digest, "archive sha256 differs from the expected value")
    manifests = default_manifests() if manifests is None else manifests
    _require(type(manifests) is dict and set(manifests) == set(SPLITS), "manifests for smoke and train")
    orders = {split: _schedule(manifests[split], split) for split in SPLITS}
    files = _entries(raw, sum(len(o) + 1 for o in orders.values()) + len(BACKENDS) + MAX_LOGS)

    stage = target.parent / f".{target.name}.receiving-{secrets.token_hex(6)}"
    os.mkdir(stage)
    try:
        for name, data in files.items():
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            _write(stage / name, data)
        names = {split: set() for split in SPLITS}
        for name in files:
            if name.startswith("results/"):
                _, split, leaf = name.split("/")
                names[split].add(leaf[:-len(".json.gz")])
        splits = {}
        for split in SPLITS:
            splits[split] = _split(stage / "results", split, names[split], manifests[split],
                                   splits.get("smoke"))
        complete = all(s["complete"] for s in splits.values())
        _require(interrupted or complete,
                 "archive is incomplete; pass interrupted only for a known mid-run backup")
        verify = [f"python -m training.knight_search.fit --folder INPUT_FOLDER --out {target / 'results'} "
                  f"--split {split} --expected {s['training_data']} --backend python --verify"
                  for split, s in splits.items() if s["complete"]]
        receipt = dict(
            schema=SCHEMA, archive=dict(name=archive.name, sha256=digest, bytes=len(raw)),
            declared_interrupted=interrupted, complete=complete, splits=splits,
            logs=sum(n.startswith("run-") for n in files),
            entries=[dict(name=n, bytes=len(d), sha256=stamp(d)) for n, d in sorted(files.items())],
            structure="verified", scores="not replayed; numbers count only after fit --verify passes",
            verify=verify)
        _write(stage / "archive.zip", raw)
        _write(stage / "receive.json", encoded(receipt))
        for name, data in files.items():  # what is published is what was checked
            _require((stage / name).read_bytes() == data, f"staged copy changed: {name}")
        _require(not os.path.lexists(target), "target appeared while receiving")
        os.rename(stage, target)  # never replaces a non-empty folder or a file
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("archive", type=Path, help="raw lab02-*.zip downloaded from Colab")
    ap.add_argument("--sha256", required=True, help="outer archive digest printed by the export cell")
    ap.add_argument("--into", type=Path, required=True, help="unused target folder")
    ap.add_argument("--interrupted", action="store_true", help="the archive is a known mid-run backup")
    args = ap.parse_args(argv)
    try:
        receipt = receive(args.archive, args.sha256, args.into, interrupted=args.interrupted)
    except (ValueError, OSError) as e:
        print(f"refused, nothing published: {e}", file=sys.stderr)
        return 2
    brief = {k: receipt[k] for k in
             ("complete", "declared_interrupted", "logs", "structure", "scores", "verify")}
    brief["splits"] = {s: {k: v[k] for k in ("checkpoints", "scheduled", "finish", "passed")}
                       for s, v in receipt["splits"].items()}
    print(json.dumps(brief, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
