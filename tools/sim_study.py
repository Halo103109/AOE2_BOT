"""Pin the sources of a local experiment. Never import or execute arbitrary recorded paths."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from tools.sim_campaign_report import canonical, persist


def fingerprint(root, files):
    return {
        p.relative_to(root).as_posix(): sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        for p in files
    }


def begin(root, files, output, verify):
    """An existing runner cannot be overwritten. Normalize line endings like the receipt."""
    lock = fingerprint(root, files)
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
    runner = output / "runner"
    for key, pin in lock.items():
        body = (root / key).read_text(encoding="utf8").encode()
        dest = runner / key
        if not verify:
            dest.parent.mkdir(parents=True, exist_ok=True)
        if persist(dest, body, verify) != pin:
            raise ValueError("source changed during capture")
    persist(runner / "manifest.json", canonical(lock, pretty=True), verify)
    return lock


def finish(root, files, lock, output, summary, verify):
    if fingerprint(root, files) != lock:
        raise ValueError("source changed during run")
    summary["source"] = lock
    persist(output / "summary.json", canonical(summary, pretty=True), verify)
    return summary


def ordered(function, jobs, workers):
    if workers < 1 or not jobs:
        raise ValueError("requires jobs and positive worker count")
    if workers == 1:
        yield from map(function, jobs)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            yield from pool.map(function, jobs)
