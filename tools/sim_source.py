"""Check the standalone sim/ snapshot, including rule, viewer and native sources."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from tools.project_data import PROJECT, _plain

PIN = PROJECT / "experiments/simulator-source.json"


def inventory(root):
    # Same content on Git checkouts with LF and CRLF. No .git or global installation needed.
    source = Path(root) / "sim"
    if not (source / "__init__.py").is_file():
        raise ValueError("sim/ is unavailable. In AOE2_BOT run git submodule update --init -- sim "
                         "or point --sim-root to an AOE2_sim checkout")
    _plain(source, True)
    files = []

    def fail(exc):
        raise exc

    for folder, dirs, names in os.walk(source, onerror=fail):
        parent = Path(folder)
        dirs[:] = [x for x in dirs if x != "__pycache__" and not (parent == source and x == ".git") and
                   not (parent == source / "native" and x == "target")]
        for name in dirs:
            _plain(parent / name, True)
        for name in names:
            p = parent / name
            key = p.relative_to(source).as_posix()
            if key in (".git", "native/Cargo.lock"):
                continue
            _plain(p)
            digest = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            files.append([key, digest])
    raw = json.dumps(sorted(files), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return {"files": len(files), "sha256": sha256(raw).hexdigest()}


def check(root):
    pin = json.loads(PIN.read_bytes())
    observed = inventory(root)
    if observed == pin["content"]:
        return pin
    for release in pin.get("compatible_cli", []):
        if observed == release["content"]:
            return release
    raise ValueError("sim/ differs from the pinned simulator releases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, default=PROJECT, nargs="?")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.root), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
