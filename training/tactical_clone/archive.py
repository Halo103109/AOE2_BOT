"""Preserve exact source and experimental artifacts without executing saved models."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
PLANS = Path("experiments/tactical-clone")
PACKAGE = Path("training/tactical_clone")
REVISION = "052711ba72f876b55f5848a875ba20e8b5c508d6"
ENGINE_FILES = "9f493319f1ac7fc32230c0c41d2b51c5f7dc583e6b4b1ff08c49e27c545129f3"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf8")


def stamp(raw):
    return sha256(raw).hexdigest()


def load(path):
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix == ".gz" else blob)


def store(path, value, verify=False):
    blob = encoded(value)
    if path.suffix == ".gz":
        blob = gzip.compress(blob, compresslevel=3, mtime=0)
    if verify or path.exists():
        if path.read_bytes() != blob:
            raise ValueError(f"does not reproduce {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)
    return stamp(blob)


def engine(root):
    path = root / PLANS / "simulator-v1.json"
    if stamp(path.read_text(encoding="utf8").encode()) != ENGINE_FILES:
        raise ValueError("unexpected simulation manifest")
    spec = load(path)
    if spec["revision"] != REVISION:
        raise ValueError("unexpected version")
    return spec


def validate(plan):
    if plan["phase"] not in ("pilot", "pilot2", "study") or plan["engine_sha256"] != ENGINE_FILES:
        raise ValueError("unknown plan")
    if plan["calibrated"] or plan["native_trials"] or plan["release"]:
        raise ValueError("offline simulation only")
    if plan["teacher"]["id"] not in ("local-forks-v1", "local-forks-v2"):
        raise ValueError("unknown teacher version")
    if set(plan["actions"]) != {"front", "raid", "withdraw"} or (
            sorted(plan["actions"]) != sorted(plan["teacher"]["tie_break"])):
        raise ValueError("inconsistent branch actions")
    timing = plan["timing"]
    step = timing["decision_s"]
    if (min(step, timing["teacher_s"], timing["hz"]) <= 0 or timing["teacher_s"] % step
            or timing["horizon_s"] % step or min(timing["anchors_s"]) < 0
            or any(x % step for x in timing["anchors_s"])
            or max(timing["anchors_s"]) + timing["teacher_s"] > timing["horizon_s"]):
        raise ValueError("unaligned or truncated counterfactual horizon")
    seen = [set() for _ in range(4)]
    for split in ("train", "diagnostics"):
        cols = plan[split]
        if any(not re.fullmatch(r"[a-z][0-9]+", row[0]) for row in cols["layouts"]):
            raise ValueError("invalid layout identifier")
        if any(type(n) is not int or n < 1 for n in cols["riders"]):
            raise ValueError("invalid army size")
        keys = [[v[0] for v in cols["layouts"]], [v[1] for v in cols["layouts"]],
                [tuple(v[2:7]) for v in cols["layouts"]], cols["riders"]]
        for index, values in enumerate(keys):
            if not values or len(values) != len(set(values)):
                raise ValueError("empty or duplicate family")
            if plan["phase"] == "study" and seen[index].intersection(values):
                raise ValueError("train and held-out families overlap")
            seen[index].update(values)
    if plan["phase"].startswith("pilot") and plan["train"] != plan["diagnostics"]:
        raise ValueError("pilot is in-sample only")


def prepare(name, phase):
    """Copy code from the locally available Git object, never from a moving checkout."""
    if not re.fullmatch(r"tactical-clone-[A-Za-z0-9_-]+", name):
        raise ValueError("choose a new tactical-clone-* run name")
    path = ROOT / "build/study-inputs" / name
    spec = engine(ROOT)
    plan_file = PLANS / f"{phase}-plan-v1.json"
    plan = load(ROOT / plan_file)
    validate(plan)
    if plan["phase"] != phase:
        raise ValueError("mismatched phase")
    sources = {}
    for file, expected in spec["files"].items():
        raw = subprocess.check_output(["git", "show", f"{REVISION}:sim/{file}"], cwd=ROOT)
        if stamp(raw) != expected:
            raise ValueError(f"simulation hash differs for {file}")
        sources[f"sim/{file}"] = raw
    for p in sorted((ROOT / PACKAGE).iterdir()):
        if p.is_file() and p.suffix in (".py", ".ipynb"):
            sources[p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf8").encode()
    for p in (plan_file, PLANS / "simulator-v1.json"):
        sources[p.as_posix()] = (ROOT / p).read_text(encoding="utf8").encode()
    test = "tests/test_tactical_clone.py"
    if (ROOT / test).is_file():
        sources[test] = (ROOT / test).read_text(encoding="utf8").encode()
    path.mkdir(parents=True, exist_ok=False)
    for name, raw in sources.items():
        f = path / "source" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("xb") as stream:
            stream.write(raw)
    store(path / "environment.json", dict(
        schema="tactical-clone.snapshot.v1", phase=phase, revision=REVISION,
        python=platform.python_version(), packages="Python standard library",
        sources={name: stamp(raw) for name, raw in sources.items()},
    ))
    return path


def frozen(root=ROOT):
    if root.name != "source":
        raise ValueError("run under the trusted saved source directory")
    manifest = load(root.parent / "environment.json")
    sources = {p.relative_to(root).as_posix(): stamp(p.read_bytes()) for p in root.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    if sources != manifest["sources"] or manifest["revision"] != REVISION:
        raise ValueError("snapshot has changed")
    spec = engine(root)
    if any(sources.get("sim/" + name) != sig for name, sig in spec["files"].items()):
        raise ValueError("wrong simulator deployment")
    phase = manifest["phase"]
    plan = load(root / PLANS / f"{phase}-plan-v1.json")
    validate(plan)
    return plan, spec, stamp(encoded(manifest))
