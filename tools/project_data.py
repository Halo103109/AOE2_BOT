"""Local result folders, separate from the simulator checkout and tracked summaries."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
ENV = "AOE2_DATA_DIR"
SCHEMA = "aoe2-bot.run.v1"
GROUPS = ("matches", "simulations", "training")
TOKEN = re.compile(r"[a-z][a-z0-9_-]{0,47}")
ARTIFACTS = ("result.json", "replay.html", "observations.csv")


def setting(key):
    """Read only the requested project setting. Do not modify the process environment."""
    if key in os.environ:
        return os.environ[key]
    file = PROJECT / ".env"
    if not file.is_file():
        return None
    with file.open(encoding="utf-8-sig") as f:
        for line in f:
            name, sep, value = line.partition("=")
            if sep and name.strip() == key:
                value = value.strip()
                if value[:1] in ('"', "'"):
                    if len(value) < 2 or value[-1] != value[0]:
                        raise ValueError(f"unclosed path for {key}")
                    return value[1:-1]
                return value
    return None


def data_root(directory=None):
    """Relative overrides are always interpreted from the BOT project."""
    value = str(directory) if directory is not None else setting(ENV)
    if value is None:
        return PROJECT / "data"
    p = Path(value)
    if not value.strip() or (p.anchor and not p.is_absolute()):
        raise ValueError(f"choose a dedicated, unambiguous {ENV} directory")
    p = Path(os.path.abspath(PROJECT / p))
    if p in (PROJECT, Path(p.anchor)) or p.is_relative_to(PROJECT / "sim") or p.is_relative_to(PROJECT / ".git"):
        raise ValueError(f"choose a data directory outside the simulator for {ENV}")
    return p


def _plain(path, directory=False):
    info = path.lstat()
    valid = stat.S_ISDIR if directory else stat.S_ISREG
    if not valid(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"expected an ordinary local path: {path}")


def _folder(group, directory=None):
    if group not in GROUPS:
        raise ValueError("unknown data group")
    root = data_root(directory)
    root.mkdir(parents=True, exist_ok=True)
    _plain(root, True)
    base = root / group
    base.mkdir(exist_ok=True)
    _plain(base, True)
    return base


def _name(kind):
    if not isinstance(kind, str) or not TOKEN.fullmatch(kind):
        raise ValueError("invalid record kind")
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{kind}-{uuid4().hex[:10]}"


def next_folder(group, kind, *, directory=None):
    """Allocate a unique name for multi-file exporters that insist on a fresh directory."""
    path = _folder(group, directory) / _name(kind)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path


def sheet_path(kind):
    """A mutable plan is separate from sealed measurements."""
    folder = _folder("matches") / "plans"
    folder.mkdir(exist_ok=True)
    _plain(folder, True)
    return folder / (_name(kind) + ".csv")


def _describe(path):
    _plain(path)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest}


def publish(group, kind, write, *, filename="result.json", metadata=None, directory=None):
    """Pass a fresh path to write(). Expose a run only after the result is complete."""
    if filename not in ARTIFACTS:
        raise ValueError("unknown artifact type")
    destination = next_folder(group, kind, directory=directory)
    base, run_id = destination.parent, destination.name
    # Move from a sibling on the same filesystem. A failed run leaves no visible manifest.
    with TemporaryDirectory(dir=base, prefix=".pending-") as tmp:
        stage = Path(tmp) / run_id
        stage.mkdir()
        result = stage / filename
        write(result)
        if set(stage.iterdir()) != {result}:
            raise ValueError("expected exactly one output")
        record = dict(schema=SCHEMA, id=run_id, group=group, kind=kind,
                      artifact=_describe(result), metadata=metadata or {})
        with (stage / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return destination / filename


def save_json(group, kind, value, *, metadata=None):
    def write(path):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")

    return publish(group, kind, write, metadata=metadata)


def verify(folder):
    """Verify one local record without interpreting the artifact or following manifest paths."""
    folder = Path(folder)
    _plain(folder, True)
    manifest = folder / "manifest.json"
    _plain(manifest)
    info = json.loads(manifest.read_bytes())
    if (not isinstance(info, dict) or info.get("schema") != SCHEMA or info.get("id") != folder.name
            or info.get("group") not in GROUPS or info.get("group") != folder.parent.name
            or not isinstance(info.get("kind"), str) or not TOKEN.fullmatch(info["kind"])
            or not isinstance(info.get("artifact"), dict)
            or info["artifact"].get("file") not in ARTIFACTS):
        raise ValueError("invalid local result manifest")
    path = folder / info["artifact"]["file"]
    if (_describe(path) != info["artifact"] or set(folder.iterdir()) != {manifest, path}):
        raise ValueError(f"changed result: {folder.name}")
    return info
