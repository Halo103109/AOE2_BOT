"""Offline CPU clone of explicit worker allocations. All models and labels stay local."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
import re

import sim
from tools import teacher_schedule as source
from .evaluation import dataset, evaluate, Fixtures, METHODS
from .model import GOODS, fit, Model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT / "experiments/worker-clone/protocol-v1.json"
INDEX = PLAN.with_name("results-v1.json")
IS_COPY = ROOT.name == "source" and (ROOT.parent / "manifest.json").is_file()
RUNS = ROOT.parent.parent if IS_COPY else ROOT / "build/study-inputs"
FILES = [
    *[ROOT / "sim" / k for k in source.CORE_FILES],
    *[HERE / k for k in ("__init__.py", "model.py", "evaluation.py", "__main__.py", "imitation.ipynb")],
    *[ROOT / "tools" / k for k in ("teacher_schedule.py", "teacher_audit.py", "audit_ai.py")],
    ROOT / "experiments/teachers/sources.json",
    PLAN,
]


def encode(data, *, pretty=False):
    return (
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    ).encode()


def store(path, body, verify=False, compressed=False):
    if verify:
        if compressed:
            with gzip.open(path, "rb") as inp:
                saved = inp.read(len(body) + 1)
        else:
            saved = path.read_bytes()
        if saved != body:
            raise ValueError("unexpected data in " + path.name)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as output:
            output.write(gzip.compress(body, compresslevel=4, mtime=0) if compressed else body)
    return sha256(body).hexdigest()


def locked_inputs():
    """Snapshot only allowlisted files. Never ingest scripts, inferred orders or unknown dependencies."""
    declaration = json.loads(source.audit.MANIFEST.read_bytes())
    source.audit.validate(declaration)
    data = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf8").encode() for p in FILES}
    for key, (folder, revision, digest) in source.LOCKS.items():
        saved = declaration["builder"][key]
        if saved["commit"] != revision or source.audit.summary(saved["files"]) != digest:
            raise ValueError("unrecognized template source")
        for rel, check in saved["files"].items():
            item = source.audit.local(source.SOURCE / folder, rel)
            raw = item.read_bytes()
            source.audit.verify_file(raw, check, rel)
            data[item.relative_to(ROOT).as_posix()] = raw
    return data


def settings():
    plan = json.loads(PLAN.read_bytes())
    suite = plan["physical"]
    if (
        tuple(plan["models"]) != METHODS
        or plan["schema"] != "worker.clone.plan.v1"
        or tuple(GOODS) != source.GOODS
        or tuple(suite["arms"]) != ("teacher", *METHODS)
        or (suite["hz"], suite["seconds"], suite["seed"], suite["mirror"])
        != (source.HZ, source.SECONDS, source.SEED, True)
        or plan["native_trials"]
        or plan["eligible_for_release"]
    ):
        raise ValueError("unsupported protocol")
    return plan


def experiment(label, *, verify=False):
    if not re.fullmatch(r"worker-clone-[a-z0-9-]{1,30}", label):
        raise ValueError("use a new worker-clone- identifier")
    folder = RUNS / label
    if not folder.resolve().is_relative_to(RUNS.resolve()) or (
        IS_COPY and (not verify or folder != ROOT.parent)
    ):
        raise ValueError("use the audited study location")
    if not verify and folder.exists():
        raise FileExistsError("existing study, use verify or a new name")
    data = locked_inputs()
    plan = settings()
    receipts = {}
    if not verify:
        folder.mkdir(exist_ok=False, parents=True)
    for rel, body in sorted(data.items()):
        receipts["source/" + rel] = store(folder / "source" / rel, body, verify)
    books = source.read_locked(folder / "source/build/teacher-source")
    rows = tuple(dataset(books))
    if len(rows) != len({r.state for r in rows}):
        raise ValueError("duplicate template point")

    def save(name, obj):
        receipts[name] = store(folder / name, encode(obj), verify, name.endswith(".gz"))

    save(
        "environment.json",
        dict(
            python=platform.python_version(),
            runtime=platform.python_implementation(),
            os=platform.system(),
            packages=[],
            accelerator="cpu",
            schema="worker-clone.env.v1",
        ),
    )
    save(
        "labels.json",
        dict(goods=GOODS, source="public Builder plan anchors", rows=[asdict(r) for r in rows]),
    )
    book = json.loads(data["sim/openings.json"])
    fixtures = Fixtures(sim.Rules.load(), book)
    summary = dict(
        schema="worker.clone.results.v1",
        source="TMB-2197 Strategy Builder input quotas",
        revisions={name: rev for name, (_, rev, _) in source.LOCKS.items()},
        native_trials=0,
        original_ai_traces=0,
        eligible_for_release=False,
        rules=fixtures.rules.fingerprint,
        protocol=receipts["source/experiments/worker-clone/protocol-v1.json"],
        books=len(books),
        rows=len(rows),
        unique_quotas=len(source.unique_fixed(books)),
        contexts=len({r.state.context for r in rows}),
        tests={},
    )
    print("templates checked", summary["rows"], "rows", summary["contexts"], "contexts", flush=True)
    for split in ("context", "book"):
        report, details = evaluate(rows, plan["penalty"], fixtures, split)
        summary["tests"][split] = report
        save(split + ".json", details)
        print(split, report["folds"], "folds", dict(fixtures.assignments), flush=True)
    # This artifact is fit after evaluation. No holdout scores are computed from it.
    deployment = fit(rows, plan["penalty"])
    save("model.json", asdict(deployment))
    restored = Model.restore(json.loads((folder / "model.json").read_bytes()))
    if deployment != restored or any(
        restored.predict(r.state) != deployment.predict(r.state) for r in rows
    ):
        raise ValueError("model round trip failed")
    for key, record in sorted(fixtures.trace.items()):
        save("traces/" + key + ".json.gz", record)
    if data != locked_inputs():
        raise ValueError("source changed during study")
    summary["physical"] = dict(
        **fixtures.assignments,
        matched_orientations=len(fixtures.trace),
        seconds=source.SECONDS,
        seed=source.SEED,
        hz=source.HZ,
    )
    summary["source_sha256"] = sha256(
        encode({k: v for k, v in receipts.items() if k.startswith("source/")})
    ).hexdigest()
    summary["fit_sha256"] = receipts["model.json"]
    save("report.json", summary)
    store(
        folder / "manifest.json",
        encode(
            dict(
                schema="worker.clone.manifest.v1",
                compressed_hashes="sha256 of uncompressed bytes",
                files=receipts,
            ),
            pretty=True,
        ),
        verify,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("label")
    parser.add_argument(
        "--index", action="store_true", help="on verified original run only, save aggregate report"
    )
    options = parser.parse_args(argv)
    if options.index and (IS_COPY or options.action != "verify"):
        parser.error("verify in the original checkout before indexing")
    results = experiment(options.label, verify=options.action == "verify")
    if options.index:
        store(INDEX, encode(results, pretty=True), INDEX.exists())
    print(json.dumps({k: g["pooled"]["methods"] for k, g in results["tests"].items()}))


if __name__ == "__main__":
    main()
