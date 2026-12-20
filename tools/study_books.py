"""Rebuild clean Colab entry points and a network-free preparation kit. Never run a notebook."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import inspect
import json
from pathlib import Path
import re
import stat
import tempfile
from textwrap import indent
from zipfile import ZipFile

from training.colab_jobs import prepare
from training.studies import LAUNCH, snapshot, studies

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "baseline-20261220-e38ca91"
OUTPUT = ROOT / "build/study-inputs/colab-notebooks-v1"
INDEX = ROOT / "experiments/archive/books-v1.json"
IDS = ("raid-confirm", "raid-duration", "ppo-production", "ppo-crowd", "ppo-lines", "field-stop", "ppo-waves")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected=None):
    p = ROOT
    for part in path.relative_to(ROOT).parts:
        require(part != "..", "path escapes repository")
        p /= part
        info = p.lstat()
        require(not stat.S_ISLNK(info.st_mode) and
                not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT, "linked input")
    require(path.is_file(), "missing study file")
    data = path.read_bytes()
    require(expected is None or digest(data) == expected, "study file hash mismatch")
    return data


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, indent=1).encode()


def checked_sources(spec, pool):
    """Decode only the selected inputs. This function is also embedded in the offline notebook."""
    result = {}
    for name, expected in spec["files"].items():
        if not re.fullmatch(r"(?:training/[a-z0-9_]+\.py|experiments/[a-z0-9_-]+/[a-z0-9_-]+\.(?:json|npz))", name):
            raise ValueError("unexpected study member")
        body = base64.b64decode(pool[expected], validate=True)
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError("frozen input mismatch")
        result[name] = body
    return result


def stage(spec, pool, parent, folders):
    """Use a fresh directory per study and keep the same directory for in-session resume."""
    sources = checked_sources(spec, pool)
    key = spec["id"], spec["revision"]
    if key not in folders:
        folder = Path(tempfile.mkdtemp(prefix="study-", dir=parent))
        for name, body in sources.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(body)
        folders[key] = folder
    folder = folders[key]
    for name, body in sources.items():
        path = folder / name
        if path.resolve() != path or path.read_bytes() != body:
            raise ValueError("workspace changed")
    return folder


def offline_book(spec, pool_hash):
    book = prepare(spec)
    launch = LAUNCH.replace("Select a GPU in this Colab session first", "A CUDA-capable runtime is required")
    body = {
        "intro": "# AOE2_BOT · 离线准备版（重新生成）\n\n"
                 "请将本文件与 inputs.json 放在同一个空目录内并从该目录启动。"
                 "默认仅还原并核对选中任务的输入，保留在新建的 study- 子目录。"
                 "不下载依赖。训练另需兼容的 NumPy、PyTorch 和 CUDA GPU。"
                 "如确需复训，确认本地环境和磁盘容量后，手动开启运行单元的开关。"
                 "同一内核内重新准备同一任务会复用原目录。内核重启后新建目录。",
        "prepare": (
            "import base64, hashlib, json, os, re, subprocess, sys, tempfile\nfrom pathlib import Path\n\n"
            + inspect.getsource(checked_sources) + "\n" + inspect.getsource(stage) + "\n"
            "spec = plans[study]\n"
            "raw = Path('inputs.json').read_bytes()\n"
            f"if hashlib.sha256(raw).hexdigest() != '{pool_hash}':\n    raise ValueError('input kit changed')\n"
            "pool = json.loads(raw)\n"
            "folders = globals().setdefault('_offline_study_dirs', {})\n"
            "workspace = stage(spec, pool, Path.cwd(), folders)\n"
            "bundle = workspace / (study + '.zip')\n"
            "def check_sources():\n"
            "    if stage(spec, pool, Path.cwd(), folders) != workspace:\n"
            "        raise ValueError('unexpected workspace')\n"
            "print(study, len(spec['files']), 'verified inputs', workspace)\n"
        ),
        "run": ("RUN_TRAINING = False\nif RUN_TRAINING:\n" + indent(launch, "    ") +
                "else:\n    print('Prepared only. No training requested.')\n"),
        "download": ("if study == spec['id'] and bundle.is_file():\n"
                     "    print(bundle, hashlib.sha256(bundle.read_bytes()).hexdigest())\n"),
    }
    for cell in book["cells"]:
        key = cell["metadata"]["id"]
        if key in body:
            cell["source"] = body[key].splitlines(keepends=True)
    book["metadata"].pop("accelerator", None)
    return book


def validate_book(book, selected):
    require([c["metadata"]["id"] for c in book["cells"]] == ["intro", "study", "prepare", "run", "download"],
            "unexpected cell layout")
    for cell in book["cells"]:
        if cell["cell_type"] == "code":
            require(cell["outputs"] == [] and cell["execution_count"] is None, "execution evidence in a copy")
            compile("".join(cell["source"]), "<generated>", "exec")
    assignments = ast.parse("".join(book["cells"][1]["source"])).body
    require(ast.literal_eval(assignments[0].value) == selected, "wrong preselection")
    require(ast.literal_eval(assignments[1].value) == {job["id"]: job for job in studies()}, "wrong plans")


def history(restored, runs):
    """Read only the known notebooks and text streams. Do not display rich outputs or cell code."""
    index = json.loads(read(ROOT / f"experiments/archive/{BASELINE}.json"))
    books = [read(ROOT / x) for x in ("training/selfplay.ipynb", "build/colab/ppo-crowd.ipynb")]
    for item in index["notebook_history"]:
        folder = restored / "notebooks" / item["revision"] / "training"
        data = [read(folder / name) for name in ("selfplay.ipynb", "raid.ipynb") if (folder / name).is_file()]
        books.append(next(b for b in data if digest(b) == item["sha256"]))
    selected, results = set(), {}
    for book in books:
        cells = json.loads(book)["cells"]
        for cell in cells:
            match = re.match(r'study = "([a-z-]+)" ', "".join(cell["source"]))
            if match and match[1] in runs:
                key = match[1]
                selected.add(key)
                stream = "".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", [])
                                 if o.get("output_type") == "stream")
                if runs[key]["archive_sha256"] in stream:
                    results[key] = dict(re.findall(r"\b(PyTorch|NumPy|CUDA) ([0-9.+a-z]+)", stream))
    return selected, results


def progress(job, run):
    """Confirm all five progress files and retain only recorded runtime versions."""
    path = ROOT / "build/colab" / (job["id"] + ".zip")
    read(path, run["archive_sha256"])
    state = snapshot(job, path, now=0)
    require(state["phase"] == "completed" and state["verified"] == len(job["seeds"])
            and state["archive_sha256"] == run["archive_sha256"] and run["revision"] == job["revision"],
            "result identity mismatch")
    versions = []
    name = "status.json" if job["id"].startswith("raid-") else "progress.json"
    with ZipFile(path) as z:
        for seed in job["seeds"]:
            row = json.loads(z.read(f"{seed}/{name}"))
            config = row["config"]
            versions.append(dict(seed=seed, torch=row.get("torch", config.get("torch")),
                                 cuda=row.get("cuda"), device=config.get("device"), gpu=row.get("gpu")))
    return versions


def build(restored):
    plans = studies()
    require(tuple(job["id"] for job in plans) == IDS, "formal study set changed")
    runs = json.loads(read(ROOT / "experiments/colab-runs.json"))
    selected, streams = history(restored, runs)
    sources = ("training/studies.py", "training/studies.json", "training/colab_jobs.py")
    generator = {s: digest(read(ROOT / s).replace(b"\r\n", b"\n")) for s in sources}
    pool, files, env, reports = {}, {}, {}, []
    for job in plans:
        key = job["id"]
        for rel, expected in job["files"].items():
            body = read(restored / "frozen" / key / rel, expected)
            if rel.endswith(".py"):
                compile(body, rel, "exec")
            elif rel.endswith(".json"):
                json.loads(body)
            pool[expected] = base64.b64encode(body).decode("ascii")
        checked_sources(job, pool)
        book = prepare(job)
        validate_book(book, key)
        raw = files[key + ".ipynb"] = encoded(book)
        versions = progress(job, runs[key])
        env[key] = dict(seeds=versions, notebook_versions=streams.get(key))
        reports.append(dict(id=key, revision=job["revision"], inputs=len(job["files"]),
                            prior_preselection=key in selected, saved_output_matches_result=key in streams,
                            verified_seeds=len(versions), torch_records=sum(bool(v["torch"]) for v in versions),
                            cuda_records=sum(bool(v["cuda"]) for v in versions),
                            numpy_in_saved_output="NumPy" in streams.get(key, {}), regenerated_sha256=digest(raw)))
    files["inputs.json"] = encoded(pool)
    local = offline_book(plans[-1], digest(files["inputs.json"]))
    validate_book(local, "ppo-waves")
    files["offline.ipynb"] = encoded(local)
    files["environment-evidence.json"] = encoded(dict(generator=generator, observed=env,
                                                       locked_environment=False, wheels_included=False))
    summary = dict(schema="study.books.v1", regenerated=True, notebook_executions=0, training_updates=0,
                   generator=generator, formal_inputs=sum(x["inputs"] for x in reports), unique_inputs=len(pool),
                   inputs_sha256=digest(files["inputs.json"]), offline_book_sha256=digest(files["offline.ipynb"]),
                   studies=reports)
    return files, summary


def test_staging(summary):
    """Exercise only the local file-preparation helper. Do not evaluate notebook cells."""
    pool = json.loads(read(OUTPUT / "inputs.json", summary["inputs_sha256"]))
    read(OUTPUT / "offline.ipynb", summary["offline_book_sha256"])
    plans = studies()
    require(set(pool) == {h for job in plans for h in job["files"].values()}, "unexpected payload set")
    with tempfile.TemporaryDirectory(dir=OUTPUT) as temp:
        folders = {}
        for job in plans:
            folder = stage(job, pool, Path(temp), folders)
            require(stage(job, pool, Path(temp), folders) == folder, "workspace was not reused")
            for rel, expected in job["files"].items():
                read(folder / rel, expected)
        require(len(folders) == len(IDS), "workspace collision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored", default=BASELINE + "-check", help="folder name below build/archive-restore")
    parser.add_argument("--build", action="store_true", help="make the new private set once")
    parser.add_argument("--index", action="store_true", help="write a new public summary once")
    parser.add_argument("--stage-check", action="store_true", help="test the input kit without the original archive")
    args = parser.parse_args()
    if args.stage_check:
        require(not args.build and not args.index, "stage check uses existing files only")
        test_staging(json.loads(read(INDEX)))
        print("Staged and rechecked all seven workspaces without launching trainers")
        return
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", args.restored), "invalid restore label")
    files, summary = build(ROOT / "build/archive-restore" / args.restored)
    if args.build:
        OUTPUT.mkdir(exist_ok=False)
        for name, data in files.items():
            with (OUTPUT / name).open("xb") as target:
                target.write(data)
    for name, expected in files.items():
        require(read(OUTPUT / name) == expected, "collection mismatch")
    if args.index:
        with INDEX.open("xb") as target:
            target.write(encoded(summary) + b"\n")
    require(json.loads(read(INDEX)) == summary, "public summary mismatch")
    print(f"Verified {len(summary['studies'])} regenerated selections, "
          f"{summary['formal_inputs']} frozen inputs, {summary['unique_inputs']} unique payloads")


if __name__ == "__main__":
    main()
