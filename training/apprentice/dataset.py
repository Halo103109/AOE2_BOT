"""Create resumable local, grouped teaching data. Never send evaluator traces to a model."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import stat

from tools.project_data import PROJECT, next_folder
from tools.sim_output import write_new_file
from tools.sim_source import check
from .split_check import SPLITS, audit


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def digest(x):
    return sha256(encode(x).encode("utf8")).hexdigest()


def fingerprint(paths):
    return {p: sha256((PROJECT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(set(paths) | {"training/apprentice/dataset.py", "training/apprentice/split_check.py"})}


def _plain(path, directory=False):
    info = path.lstat()
    if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode)):
        raise ValueError(f"expected ordinary local {'directory' if directory else 'file'}: {path}")


def _publish_or_check(path, obj):
    raw = encode(obj)
    if path.exists():
        _plain(path)
        if path.read_bytes() != raw.encode():
            raise ValueError(f"does not match frozen {path.name}")
    else:
        write_new_file(path, raw)


def _one(job, fn, folder, run_id):
    index, spec = job
    items = fn(spec)
    if not isinstance(items, list) or not items:
        raise ValueError("expected a nonempty list of observations")
    for item in items:
        row = item["row"]
        if not isinstance(item["evidence"], dict) or (row is not None and row["group"] != spec["group"]):
            raise ValueError("missing evidence or group mismatch")
    group = dict(index=index, run=run_id, spec=spec, items=items)
    _publish_or_check(folder / f"{index:05}.json", dict(data=group, sha256=digest(group)))
    return index


def _read(path, index, spec, run_id):
    _plain(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    group = data["data"]
    if (raw != encode(dict(data=group, sha256=digest(group))).encode()
            or group["index"] != index or group["run"] != run_id or group["spec"] != spec):
        raise ValueError(f"damaged or incompatible group {index}")
    return group["items"]


def _materialize(jobs, fn, folder, run_id, workers):
    if workers == 1:
        for job in jobs:
            yield _one(job, fn, folder, run_id)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(_one, job, fn, folder, run_id) for job in jobs]
            for task in as_completed(tasks):
                yield task.result()


def collect(kind, specs, fn, *, protocol, sources, workers=1, directory=None, resume=None):
    """Allocate one fresh directory, or verify and finish a previous run with unchanged code."""
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be in 1..32")
    if resume is not None and directory is not None:
        raise ValueError("choose either a new data root or an existing run")
    if (not specs or any(d["split"] not in SPLITS or not re.fullmatch(r"[\w.-]+:[\w.-]+", d["group"])
                         for d in specs) or len(set(d["group"] for d in specs)) != len(specs)):
        raise ValueError("require unique groups and valid splits")
    source = check(PROJECT)
    plan = dict(schema="apprentice.collection.v1", kind=kind, protocol=protocol, sources=fingerprint(sources),
                simulator=source["package_commit"], content=source["content"], groups=specs)
    run_id = digest(plan)
    if resume is None:
        root = next_folder("training", kind, directory=directory)
        root.mkdir()
        (root / "groups").mkdir()
        write_new_file(root / "plan.json", encode(plan))
    else:
        root = Path(resume)
        _plain(root, True)
        _plain(root / "plan.json")
        _publish_or_check(root / "plan.json", plan)
    folder = root / "groups"
    _plain(folder, True)
    jobs = []
    for i, spec in enumerate(specs):
        part = folder / f"{i:05}.json"
        if part.exists() or part.is_symlink():
            _read(part, i, spec, run_id)
        else:
            jobs.append((i, spec))
    n = len(specs)
    done = n - len(jobs)
    print(f"{root}  {run_id}  validated {done}/{n}", flush=True)
    for _ in _materialize(jobs, fn, folder, run_id, workers):
        done += 1
        if done == n or done % max(1, n // 40) == 0:
            print(f"groups {done}/{n}", flush=True)

    panels = {split: [] for split in SPLITS}
    excluded = Counter()
    hashes = []
    for i, spec in enumerate(specs):
        path = folder / f"{i:05}.json"
        items = _read(path, i, spec, run_id)
        hashes.append(sha256(path.read_bytes()).hexdigest())
        for item in items:
            row = item["row"]
            if row is None:
                excluded[item["evidence"]["failure"] or "unspecified"] += 1
            elif row["group"] != spec["group"]:
                raise ValueError("wrong teaching group")
            else:
                panels[spec["split"]].append(row)
    report = audit(panels, strict=True)
    if report["empty_splits"]:
        raise ValueError("empty split")
    _publish_or_check(root / "audit.json", report)
    # Separate files let a trainer read development rows without opening the final set.
    for split, rows in panels.items():
        _publish_or_check(root / (split + ".json"), rows)
    result = dict(schema="apprentice.collection.v1", run=run_id, groups=hashes,
                  splits={k: dict(rows=len(v), sha256=digest(v)) for k, v in panels.items()},
                  excluded=dict(excluded), audit=digest(report), totals=report["totals"])
    _publish_or_check(root / "manifest.json", result)
    print(encode({k: result[k] for k in ("run", "totals", "splits")}).strip(), flush=True)
    return root
