"""Immutable, restartable project-local snapshots for small deterministic CPU studies."""
from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def stamp(raw):
    return sha256(raw).hexdigest()


def read(f):
    raw = f.read_bytes()
    return json.loads(gzip.decompress(raw) if f.suffix == ".gz" else raw)


def write(f, obj, verify=False):
    raw = encode(obj)
    if f.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=3, mtime=0)
    if f.exists() or verify:
        if f.read_bytes() != raw:
            raise ValueError("content differs: " + f.name)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as stream:
            stream.write(raw)
    return stamp(raw)


def checked_path(root, name):
    dst = root / name
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./-]+", name)
        or ".." in name
        or Path(name).is_absolute()
        or not dst.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("invalid source path")
    return dst


def take(root, name, revision=None, expected=None):
    f = checked_path(root, name)
    raw = f.read_text(encoding="utf8").encode() if f.is_file() else None
    if expected and (raw is None or stamp(raw) != expected):
        if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("unknown reference commit")
        raw = subprocess.run(
            ["git", "show", f"{revision}:{name}"], cwd=root, capture_output=True, check=True
        ).stdout
        raw = raw.decode("utf8").replace("\r\n", "\n").encode()
    if raw is None or (expected and stamp(raw) != expected):
        raise ValueError("wrong version: " + name)
    return raw


def prepare(package, label, phase, plan_path, plan_pin, extra=(), root=ROOT):
    prefix = package.replace("_", "-") + "-"
    if not re.fullmatch(re.escape(prefix) + "[a-z0-9][a-z0-9-]{0,35}", label) or phase not in (
        "study",
        "pilot",
    ):
        raise ValueError("invalid run name or phase")
    folder = checked_path(root, "build/study-inputs/" + label)
    if folder.exists():
        raise FileExistsError(folder)
    config = take(root, plan_path, expected=plan_pin)
    protocol = json.loads(config)
    sources = {plan_path: config}
    for name, pin in protocol["frozen_environment"].items():
        sources[name] = take(root, name, protocol["source_revision"], pin)
    code = checked_path(root, "training/" + package)
    names = ["training/paired_runs.py", *extra] + [
        f.relative_to(root).as_posix()
        for f in sorted(code.iterdir())
        if f.suffix in (".py", ".ipynb") and f.is_file()
    ]
    for name in names:
        if name in sources:
            raise ValueError("source already pinned")
        sources[name] = take(root, name)
    folder.mkdir(exist_ok=False, parents=True)
    for name, raw in sources.items():
        dest = checked_path(folder / "source", name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    write(
        folder / "environment.json",
        dict(
            schema="paired-run.source.v1",
            phase=phase,
            package=package,
            python=platform.python_version(),
            implementation=sys.implementation.name,
            dependencies="Python standard library",
            plan=plan_path,
            sources={k: stamp(v) for k, v in sources.items()},
        ),
    )
    return folder / "source"


def frozen(package, plan_path, pin, root=ROOT):
    if root.name != "source":
        raise ValueError("run from the prepared local source/ directory")
    env = read(root.parent / "environment.json")
    files = {
        p.relative_to(root).as_posix(): stamp(p.read_bytes())
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if env["package"] != package or env["plan"] != plan_path or env["phase"] not in ("pilot", "study"):
        raise ValueError("unknown source snapshot")
    if files != env["sources"] or files.get(plan_path) != pin:
        raise ValueError("source or configuration changed")
    plan = read(root / plan_path)
    if any(files.get(k) != h for k, h in plan["frozen_environment"].items()):
        raise ValueError("wrong execution layer")
    if plan["native_trials"] or plan["calibrated"] or plan["release"]:
        raise ValueError("offline pre-calibration study only")
    return plan, env["phase"], stamp(encode(env))


def resume(f, source, verify=False):
    checkpoint = f.with_suffix(".receipt.json")
    if verify or not checkpoint.exists():
        return None
    meta = read(checkpoint)
    if meta["source"] != source or meta["sha256"] != stamp(f.read_bytes()):
        raise ValueError("changed checkpoint: " + f.name)
    return read(f)


def save(f, data, source, verify=False):
    key = write(f, data, verify)
    write(f.with_suffix(".receipt.json"), dict(source=source, sha256=key), verify)
    return key


def manifest(folder, sections, verify=False):
    files = {}
    for name in sections:
        p = folder / name
        if not p.exists():
            raise ValueError("missing section " + name)
        for path in sorted(p.rglob("*")) if p.is_dir() else (p,):
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = stamp(path.read_bytes())
    write(folder / "checksums.json", files, verify)
    return dict(files=len(files), checksums=stamp(encode(files)))
