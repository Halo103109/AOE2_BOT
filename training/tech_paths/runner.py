"""Offline training, checkpointing, artifact freezing, and independent verification."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import platform
import re
import sys

from sim import Rules
from . import ranker, study
from .solver import work

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
STANDARD_RULES = ROOT / "sim/standard.json"
DEFAULT_OUTPUT_ROOT = ROOT / "build/study-inputs"

SOURCE_FILES = (
    "__init__.py",
    "solver.py",
    "study.py",
    "ranker.py",
    "runner.py",
    "__main__.py",
    "tech_paths.ipynb",
)
SIM_DEPS = (
    "sim/rules.py",
    "sim/civilizations.py",
    "sim/reference.json",
    "sim/standard.json",
)
FINAL_FILES = (
    "model.json",
    "held/queries.json",
    "evaluations.json",
    "metrics.json",
    "failures.json",
)
CHECKPOINT_STEP = 8
RELPATH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
CKPT_NAME_RE = re.compile(r"^checkpoints/epoch-(\d{3})\.json$")
DISCLAIMERS = {
    "static_only": True,
    "legality_is_not_win_rate": True,
    "tuned_on_held": False,
    "native_trials": 0,
    "calibrated": False,
    "eligible_for_release": False,
}


def encode(obj) -> bytes:
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf8")


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _reject_constant(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def parse_json(raw: bytes, label: str = "archive"):
    try:
        text = raw.decode("utf8")
        return json.loads(text, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupt JSON in {label}: {exc}") from exc


def safe_relpath(base: Path, rel: str) -> Path:
    if (
        not isinstance(rel, str)
        or not rel
        or not RELPATH_RE.fullmatch(rel)
        or rel.startswith("/")
        or ".." in Path(rel).parts
    ):
        raise ValueError(f"unsafe archive path: {rel!r}")
    target = base / rel
    if target.is_symlink():
        raise ValueError(f"symlink not allowed in archive: {rel}")
    resolved_base = base.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base) or resolved_target == resolved_base:
        raise ValueError(f"archive path escapes output directory: {rel!r}")
    return target


def read_strict_json(base: Path, rel: str):
    path = safe_relpath(base, rel)
    if not path.is_file():
        raise ValueError(f"missing archive file: {rel}")
    raw = path.read_bytes()
    data = parse_json(raw, rel)
    if encode(data) != raw:
        raise ValueError(f"non-canonical JSON in {rel}")
    return data, raw


def write_new_bytes(path: Path, raw: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
    return digest(raw)


def write_new_json(path: Path, obj) -> tuple[bytes, str]:
    raw = encode(obj)
    return raw, write_new_bytes(path, raw)


def replace_json(path: Path, obj) -> str:
    raw = encode(obj)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(raw)
    os.replace(tmp, path)
    return digest(raw)


def load_profiles(catalog=None) -> dict[str, Rules]:
    if not STANDARD_RULES.is_file():
        raise ValueError(f"missing public baseline rules: {STANDARD_RULES}")
    profiles = {"standard": Rules.load(STANDARD_RULES)}
    if catalog is not None:
        cat_path = Path(catalog)
        if not cat_path.is_file():
            raise ValueError(f"catalog file not found: {cat_path}")
        profiles["local"] = Rules.load(cat_path)
    return profiles


def snapshot_sources() -> dict[str, bytes]:
    sources = {}
    for name in SOURCE_FILES:
        path = PACKAGE_DIR / name
        if not path.is_file():
            raise ValueError(f"missing package source file: {name}")
        rel = f"training/tech_paths/{name}"
        sources[rel] = path.read_text(encoding="utf8").encode("utf8")
    return sources


def sim_dep_hashes() -> dict[str, str]:
    hashes = {}
    for rel in SIM_DEPS:
        path = ROOT / rel
        if not path.is_file():
            raise ValueError(f"missing simulator file: {rel}")
        hashes[rel] = digest(path.read_text(encoding="utf8").encode("utf8"))
    return hashes


def source_bundle_sha(sources: dict[str, bytes]) -> str:
    return digest(encode({k: digest(v) for k, v in sorted(sources.items())}))


def rules_metadata(profiles: dict[str, Rules]) -> dict:
    info = {}
    for name, rules in sorted(profiles.items()):
        info[name] = {
            "label": rules.label,
            "fingerprint": rules.fingerprint,
            "types": len(rules.types),
            "techs": len(rules.techs),
            "civilizations": len(rules.civilizations),
            "source": "sim/standard.json" if name == "standard" else "external-local-catalog (not bundled)",
        }
    return {
        "schema": "tech-paths.rules.v1",
        "profiles": info,
        "sim_files_sha256": sim_dep_hashes(),
    }


def plan_document(profiles: dict[str, Rules], smoke: bool) -> dict:
    cfg = study.config(profiles, smoke=smoke)
    study.validate_split(profiles, cfg)
    max_epochs = cfg["model"]["epochs"]
    return {
        "schema": "tech-paths.plan.v1",
        "config": cfg,
        "checkpoint_step": CHECKPOINT_STEP,
        "default_checkpoint_epochs": planned_stops(0, max_epochs, max_epochs),
        "teacher": {
            "kind": "exact-static-proof-solver",
            "module": "training.tech_paths.solver",
            "monotone_fragment": True,
            "verified_by_replay": True,
        },
        "rules_fingerprints": {k: v.fingerprint for k, v in sorted(profiles.items())},
        "disclaimers": dict(DISCLAIMERS),
    }


def environment_document(has_local: bool) -> dict:
    return {
        "schema": "tech-paths.env.v1",
        "python": platform.python_version(),
        "implementation": sys.implementation.name,
        "dependencies": "Python standard library",
        "accelerator": "cpu",
        "offline": True,
        "network": False,
        "game_client": False,
        "standard_rules_file": "sim/standard.json",
        "has_local_catalog": bool(has_local),
    }


def planned_stops(start_epoch: int, target_epoch: int, max_epochs: int, step: int = CHECKPOINT_STEP) -> list[int]:
    if type(start_epoch) is not int or type(target_epoch) is not int or type(max_epochs) is not int:
        raise ValueError("epoch bounds must be integers")
    if not (0 <= start_epoch < target_epoch <= max_epochs):
        raise ValueError(f"invalid epoch range: start={start_epoch}, stop={target_epoch}, max={max_epochs}")
    stops = [e for e in range(step, target_epoch, step) if e > start_epoch]
    stops.append(target_epoch)
    return stops


def collect_split(profiles: dict[str, Rules], cfg: dict, split: str):
    items = list(study.queries(profiles, cfg, split))
    queries = [q for _, q in items]
    return items, queries


def queries_document(split: str, queries: list[dict], plan_sha: str, fingerprints: dict[str, str]) -> dict:
    return {
        "schema": "tech-paths.queries.v1",
        "split": split,
        "plan_sha256": plan_sha,
        "rules_fingerprints": fingerprints,
        "counts": study.counts(queries),
        "rows": queries,
    }


def examples_document(batch, informative: int, pairs: int, plan_sha: str, train_queries_sha: str) -> dict:
    return {
        "schema": "tech-paths.examples.v1",
        "plan_sha256": plan_sha,
        "train_queries_sha256": train_queries_sha,
        "features": list(ranker.FEATURES),
        "informative_queries": informative,
        "ordered_pairs": pairs,
        "unique_deltas": len(batch),
        "batch": [{"delta": list(d), "weight": w} for d, w in batch],
    }


def batch_from_document(doc: dict) -> list[tuple[tuple[float, ...], float]]:
    if (
        not isinstance(doc, dict)
        or type(doc.get("informative_queries")) is not int
        or doc["informative_queries"] < 1
        or type(doc.get("ordered_pairs")) is not int
        or doc["ordered_pairs"] < 1
        or type(doc.get("unique_deltas")) is not int
        or not isinstance(doc.get("batch"), list)
        or len(doc["batch"]) != doc["unique_deltas"]
        or not doc["batch"]
    ):
        raise ValueError("invalid train/examples.json batch metadata")
    out = []
    width = len(ranker.FEATURES)
    for row in doc["batch"]:
        if not isinstance(row, dict) or set(row) != {"delta", "weight"}:
            raise ValueError("invalid pairwise example row")
        delta = row["delta"]
        weight = row["weight"]
        if (
            not isinstance(delta, list)
            or len(delta) != width
            or any(type(x) not in (int, float) or not isfinite(x) for x in delta)
            or type(weight) not in (int, float)
            or not isfinite(weight)
            or weight <= 0
        ):
            raise ValueError("invalid pairwise delta or weight")
        out.append((tuple(float(x) for x in delta), float(weight)))
    return out


def checkpoint_relpath(epoch: int) -> str:
    return f"checkpoints/epoch-{epoch:03d}.json"


def build_checkpoint(
    epoch: int,
    previous_epoch: int,
    previous_sha: str | None,
    weights: list[float],
    log: list[dict],
    context: dict,
    params: dict,
) -> dict:
    body = {
        "schema": "tech-paths.checkpoint.v1",
        "epoch": epoch,
        "previous_epoch": previous_epoch,
        "previous_sha256": previous_sha,
        "plan_sha256": context["plan_sha256"],
        "rules_fingerprints": context["rules_fingerprints"],
        "examples_sha256": context["examples_sha256"],
        "source_sha256": context["source_sha256"],
        "params": params,
        "features": list(ranker.FEATURES),
        "weights": list(weights),
        "log": log,
    }
    return {**body, "sha256": digest(encode(body))}


def validate_weights(weights) -> list[float]:
    if not isinstance(weights, list) or len(weights) != len(ranker.FEATURES):
        raise ValueError("invalid model weight vector length")
    out = []
    for w in weights:
        if type(w) not in (int, float) or not isfinite(w):
            raise ValueError(f"non-finite or invalid weight: {w!r}")
        out.append(float(w))
    return out


def enrich_metrics_block(block: dict) -> dict:
    denom = block["denominator"]
    enriched = {}
    for method, stats in block["methods"].items():
        enriched[method] = {
            **stats,
            "completion_rate": round(stats["completed"] / denom, 6) if denom else None,
            "first_optimal_rate": round(stats["first_optimal"] / denom, 6) if denom else None,
            "first_dead_rate": round(stats["first_dead"] / denom, 6) if denom else None,
            "path_optimal_rate": round(stats["path_optimal"] / denom, 6) if denom else None,
        }
    learned = enriched["learned"]
    relative = {}
    for ref_name in ("cheap", "near", "teacher"):
        ref = enriched[ref_name]
        mean_ex_delta = (
            round(learned["mean_excess"] - ref["mean_excess"], 4)
            if learned["mean_excess"] is not None and ref["mean_excess"] is not None
            else None
        )
        vec_diff = (
            [
                round(a - b, 4)
                for a, b in zip(
                    learned["mean_delta_food_wood_gold_stone_ms"],
                    ref["mean_delta_food_wood_gold_stone_ms"],
                    strict=True,
                )
            ]
            if learned["mean_delta_food_wood_gold_stone_ms"] is not None
            and ref["mean_delta_food_wood_gold_stone_ms"] is not None
            else None
        )
        relative[ref_name] = {
            "completed_delta": learned["completed"] - ref["completed"],
            "completion_rate_delta": (
                round(learned["completion_rate"] - ref["completion_rate"], 6)
                if learned["completion_rate"] is not None and ref["completion_rate"] is not None
                else None
            ),
            "path_optimal_delta": learned["path_optimal"] - ref["path_optimal"],
            "first_optimal_delta": learned["first_optimal"] - ref["first_optimal"],
            "first_dead_delta": learned["first_dead"] - ref["first_dead"],
            "mean_excess_delta": mean_ex_delta,
            "mean_delta_food_wood_gold_stone_ms_diff": vec_diff,
        }
    return {"denominator": denom, "methods": enriched, "learned_vs": relative}


def summarize_split(eval_rows: list[dict]) -> dict:
    base = study.summary(eval_rows)
    base["feasible"] = enrich_metrics_block(base["feasible"])
    base["informative"] = enrich_metrics_block(base["informative"])

    def grouped(field: str):
        buckets = defaultdict(list)
        for row in eval_rows:
            buckets[row[field]].append(row)
        out = {}
        for key, group_rows in sorted(buckets.items()):
            s = study.summary(group_rows)
            s["feasible"] = enrich_metrics_block(s["feasible"])
            s["informative"] = enrich_metrics_block(s["informative"])
            out[key] = s
        return out

    base["by_profile"] = grouped("profile")
    base["by_condition"] = grouped("condition")
    return base


def extract_failures(eval_rows: list[dict]) -> dict:
    incomplete = []
    suboptimal = []
    negative_starts = []
    for row in eval_rows:
        teacher = row["teacher"]
        if teacher["status"] == "ok":
            method_details = {}
            any_incomplete = False
            for name in ("cheap", "near", "learned"):
                outcome = row["results"][name]
                first_val = teacher["values"][outcome["path"][0]]
                excess = (
                    round((work(outcome["spent"]) - teacher["cost"]) / 1000, 4)
                    if outcome["complete"]
                    else None
                )
                if not outcome["complete"]:
                    any_incomplete = True
                method_details[name] = {
                    "complete": outcome["complete"],
                    "path": outcome["path"],
                    "spent": list(outcome["spent"]),
                    "first_dead": first_val is None,
                    "excess": excess,
                }
            record = {
                "id": row["id"],
                "profile": row["profile"],
                "civ": row["civ"],
                "group": row["group"],
                "target": row["target"],
                "resolved": row["resolved"],
                "condition": row["condition"],
                "opening": row["opening"],
                "bank": list(row["bank"]),
                "teacher": {
                    "cost": teacher["cost"],
                    "spent": list(teacher["spent"]),
                    "path": teacher["path"],
                },
                "methods": method_details,
            }
            if any_incomplete:
                incomplete.append(record)
            if method_details["learned"]["complete"] and method_details["learned"]["excess"] > 0:
                suboptimal.append(record)
        else:
            learned = row["results"]["learned"]
            if learned["path"]:
                negative_starts.append({
                    "id": row["id"],
                    "profile": row["profile"],
                    "civ": row["civ"],
                    "group": row["group"],
                    "target": row["target"],
                    "resolved": row["resolved"],
                    "condition": row["condition"],
                    "opening": row["opening"],
                    "bank": list(row["bank"]),
                    "teacher_status": teacher["status"],
                    "legal_candidates": sorted(row["features"]),
                    "learned_path": learned["path"],
                    "learned_spent": list(learned["spent"]),
                    "learned_complete": learned["complete"],
                })
    incomplete.sort(key=lambda r: r["id"])
    suboptimal.sort(key=lambda r: (-r["methods"]["learned"]["excess"], r["id"]))
    negative_starts.sort(key=lambda r: r["id"])
    return {
        "counts": {
            "incomplete": len(incomplete),
            "learned_incomplete": sum(not r["methods"]["learned"]["complete"] for r in incomplete),
            "suboptimal_learned": len(suboptimal),
            "negative_starts_learned": len(negative_starts),
        },
        "incomplete": incomplete,
        "suboptimal_learned": suboptimal,
        "negative_starts_learned": negative_starts,
    }


def evaluate_split(items, weights: list[float]) -> tuple[list[dict], list[dict]]:
    eval_rows = []
    compact_rows = []
    for board, query in items:
        results = study.evaluate(board, query, weights)
        eval_rows.append({**query, "results": results})
        compact_rows.append({
            "id": query["id"],
            "profile": query["profile"],
            "civ": query["civ"],
            "group": query["group"],
            "target": query["target"],
            "resolved": query["resolved"],
            "condition": query["condition"],
            "teacher_status": query["teacher"]["status"],
            "results": results,
        })
    return eval_rows, compact_rows


def _scan_archive_files(folder: Path) -> set[str]:
    found = set()
    for root, dirs, files in os.walk(folder, followlinks=False):
        root_path = Path(root)
        for d in dirs:
            if (root_path / d).is_symlink():
                raise ValueError(f"symlink directory in archive: {d}")
        for f in files:
            p = root_path / f
            if p.is_symlink():
                raise ValueError(f"symlink file in archive: {f}")
            rel = p.relative_to(folder).as_posix()
            if rel != "manifest.json":
                found.add(rel)
    return found


def _validate_archive_base(
    folder: Path,
    profiles: dict[str, Rules],
    sources: dict[str, bytes],
    expected_smoke: bool | None = None,
):
    if not folder.is_dir():
        raise ValueError(f"archive directory not found: {folder}")
    if folder.is_symlink():
        raise ValueError(f"archive root cannot be a symlink: {folder}")

    manifest, _ = read_strict_json(folder, "manifest.json")
    required_manifest = {
        "schema",
        "status",
        "smoke",
        "epoch",
        "target_epochs",
        "rules_fingerprints",
        "checkpoints",
        "files",
    }
    if not isinstance(manifest, dict) or set(manifest) != required_manifest:
        raise ValueError("invalid manifest structure")
    if manifest["schema"] != "tech-paths.manifest.v1":
        raise ValueError(f"unsupported manifest schema: {manifest['schema']!r}")
    if manifest["status"] not in ("partial", "complete"):
        raise ValueError(f"invalid manifest status: {manifest['status']!r}")
    if type(manifest["smoke"]) is not bool:
        raise ValueError("invalid smoke flag in manifest")
    if expected_smoke is not None and manifest["smoke"] != expected_smoke:
        raise ValueError(
            f"smoke flag mismatch: archive has smoke={manifest['smoke']}, expected {expected_smoke}"
        )
    if (
        type(manifest["epoch"]) is not int
        or type(manifest["target_epochs"]) is not int
        or not (0 < manifest["epoch"] <= manifest["target_epochs"])
    ):
        raise ValueError("invalid epoch bounds in manifest")
    if manifest["status"] == "complete" and manifest["epoch"] != manifest["target_epochs"]:
        raise ValueError("manifest marked complete before target epoch")
    if not isinstance(manifest["files"], dict) or not manifest["files"]:
        raise ValueError("invalid files table in manifest")

    actual_files = _scan_archive_files(folder)
    declared_files = set(manifest["files"])
    if actual_files != declared_files:
        missing = sorted(declared_files - actual_files)
        extra = sorted(actual_files - declared_files)
        raise ValueError(f"archive file inventory mismatch: missing={missing}, extra={extra}")

    for rel, expected_sha in sorted(manifest["files"].items()):
        path = safe_relpath(folder, rel)
        if not path.is_file():
            raise ValueError(f"missing declared file: {rel}")
        actual_sha = digest(path.read_bytes())
        if actual_sha != expected_sha:
            raise ValueError(f"checksum mismatch for {rel}")

    env, _ = read_strict_json(folder, "environment.json")
    if (
        not isinstance(env, dict)
        or env.get("schema") != "tech-paths.env.v1"
        or env.get("offline") is not True
        or env.get("network") is not False
        or env.get("game_client") is not False
        or env.get("dependencies") != "Python standard library"
    ):
        raise ValueError("invalid environment record")

    rules_doc, rules_raw = read_strict_json(folder, "rules.json")
    expected_rules = rules_metadata(profiles)
    if rules_raw != encode(expected_rules):
        raise ValueError("rules metadata or fingerprints mismatch")

    expected_fingerprints = {k: v.fingerprint for k, v in sorted(profiles.items())}
    if manifest["rules_fingerprints"] != expected_fingerprints:
        raise ValueError("manifest rule fingerprints mismatch")
    if bool(env.get("has_local_catalog")) != ("local" in profiles):
        raise ValueError("local catalog presence mismatch")

    plan_doc, plan_raw = read_strict_json(folder, "plan.json")
    expected_plan = plan_document(profiles, smoke=manifest["smoke"])
    if plan_raw != encode(expected_plan):
        raise ValueError("plan.json differs from expected frozen configuration")
    plan_sha = digest(plan_raw)
    if manifest["target_epochs"] != plan_doc["config"]["model"]["epochs"]:
        raise ValueError("target_epochs mismatch with plan")

    # Verify source snapshots as data bytes only; never execute code from the archive.
    expected_source_paths = {f"source/{rel}": raw for rel, raw in sources.items()}
    archived_source_paths = {rel for rel in declared_files if rel.startswith("source/")}
    if archived_source_paths != set(expected_source_paths):
        raise ValueError("archived source file set mismatch")
    for rel, expected_raw in sorted(expected_source_paths.items()):
        actual_raw = safe_relpath(folder, rel).read_bytes()
        if actual_raw != expected_raw:
            raise ValueError(f"archived source differs from current code: {rel}")
    src_sha = source_bundle_sha(sources)

    train_q_doc, train_q_raw = read_strict_json(folder, "train/queries.json")
    if (
        train_q_doc.get("schema") != "tech-paths.queries.v1"
        or train_q_doc.get("split") != "train"
        or train_q_doc.get("plan_sha256") != plan_sha
        or train_q_doc.get("rules_fingerprints") != expected_fingerprints
    ):
        raise ValueError("invalid train/queries.json header")
    train_q_sha = digest(train_q_raw)

    examples_doc, examples_raw = read_strict_json(folder, "train/examples.json")
    if (
        examples_doc.get("schema") != "tech-paths.examples.v1"
        or examples_doc.get("plan_sha256") != plan_sha
        or examples_doc.get("train_queries_sha256") != train_q_sha
        or examples_doc.get("features") != list(ranker.FEATURES)
    ):
        raise ValueError("invalid train/examples.json header")
    batch_from_document(examples_doc)
    examples_sha = digest(examples_raw)

    context = {
        "plan_sha256": plan_sha,
        "rules_fingerprints": expected_fingerprints,
        "examples_sha256": examples_sha,
        "source_sha256": src_sha,
    }

    ckpts_on_disk = sorted(rel for rel in declared_files if rel.startswith("checkpoints/"))
    if not isinstance(manifest["checkpoints"], list) or not manifest["checkpoints"]:
        raise ValueError("manifest has no checkpoints")
    declared_ckpt_files = []
    checkpoints = []
    prev_epoch = 0
    prev_file_sha = None
    params = plan_doc["config"]["model"]
    for idx, entry in enumerate(manifest["checkpoints"]):
        if not isinstance(entry, dict) or set(entry) != {"epoch", "file", "sha256"}:
            raise ValueError(f"invalid checkpoint manifest entry #{idx}")
        rel = entry["file"]
        match = CKPT_NAME_RE.fullmatch(rel)
        if not match or int(match.group(1)) != entry["epoch"]:
            raise ValueError(f"invalid checkpoint filename or epoch: {rel}")
        declared_ckpt_files.append(rel)
        ckpt, ckpt_raw = read_strict_json(folder, rel)
        file_sha = digest(ckpt_raw)
        if file_sha != entry["sha256"] or file_sha != manifest["files"].get(rel):
            raise ValueError(f"checkpoint hash mismatch: {rel}")
        if ckpt.get("schema") != "tech-paths.checkpoint.v1":
            raise ValueError(f"invalid checkpoint schema: {rel}")
        saved_body_sha = ckpt.get("sha256")
        body = {k: v for k, v in ckpt.items() if k != "sha256"}
        if not isinstance(saved_body_sha, str) or digest(encode(body)) != saved_body_sha:
            raise ValueError(f"checkpoint self-checksum mismatch: {rel}")
        epoch = ckpt.get("epoch")
        if (
            type(epoch) is not int
            or epoch != entry["epoch"]
            or not (prev_epoch < epoch <= manifest["target_epochs"])
            or ckpt.get("previous_epoch") != prev_epoch
            or ckpt.get("previous_sha256") != prev_file_sha
        ):
            raise ValueError(f"broken checkpoint chain at {rel}")
        if (
            ckpt.get("plan_sha256") != context["plan_sha256"]
            or ckpt.get("rules_fingerprints") != context["rules_fingerprints"]
            or ckpt.get("examples_sha256") != context["examples_sha256"]
            or ckpt.get("source_sha256") != context["source_sha256"]
            or ckpt.get("params") != params
            or ckpt.get("features") != list(ranker.FEATURES)
        ):
            raise ValueError(f"checkpoint context mismatch at {rel}")
        validate_weights(ckpt.get("weights"))
        log = ckpt.get("log")
        if not isinstance(log, list) or len(log) != epoch - prev_epoch:
            raise ValueError(f"invalid loss log length in {rel}")
        for offset, step_row in enumerate(log, start=prev_epoch + 1):
            if (
                not isinstance(step_row, dict)
                or set(step_row) != {"epoch", "loss_before_step"}
                or step_row["epoch"] != offset
                or type(step_row["loss_before_step"]) not in (int, float)
                or not isfinite(step_row["loss_before_step"])
            ):
                raise ValueError(f"invalid loss log entry in {rel}")
        checkpoints.append((rel, ckpt, file_sha))
        prev_epoch = epoch
        prev_file_sha = file_sha

    if sorted(declared_ckpt_files) != ckpts_on_disk:
        raise ValueError("checkpoint files on disk do not match manifest")
    if prev_epoch != manifest["epoch"]:
        raise ValueError("final checkpoint epoch disagrees with manifest")

    if manifest["status"] == "partial":
        for name in FINAL_FILES:
            if name in declared_files or (folder / name).exists():
                raise ValueError(f"final evaluation file present in partial archive: {name}")
    else:
        for name in FINAL_FILES:
            if name not in declared_files:
                raise ValueError(f"missing final artifact in complete archive: {name}")

    return {
        "manifest": manifest,
        "environment": env,
        "rules": rules_doc,
        "plan": plan_doc,
        "context": context,
        "train_queries": train_q_doc,
        "examples": examples_doc,
        "checkpoints": checkpoints,
    }


def manifest_document(status: str, smoke: bool, epoch: int, max_epochs: int, fingerprints: dict,
                      checkpoints: list[dict], files: dict[str, str]) -> dict:
    return {
        "schema": "tech-paths.manifest.v1",
        "status": status,
        "smoke": smoke,
        "epoch": epoch,
        "target_epochs": max_epochs,
        "rules_fingerprints": fingerprints,
        "checkpoints": list(checkpoints),
        "files": dict(files),
    }


def _replay_training(folder: Path, profiles: dict[str, Rules], state: dict):
    """Regenerate training rows and replay every saved checkpoint with current code.

    Shared by ``verify`` and ``train --resume`` so a self-consistent but forged
    checkpoint (hashes rewritten) is never carried forward into a final model.
    """
    cfg = state["plan"]["config"]
    context = state["context"]
    params = cfg["model"]
    train_items, train_queries = collect_split(profiles, cfg, "train")
    expected_train_q = queries_document("train", train_queries, context["plan_sha256"], context["rules_fingerprints"])
    if encode(expected_train_q) != safe_relpath(folder, "train/queries.json").read_bytes():
        raise ValueError("regenerated train/queries.json differs from archive")

    batch, informative, pairs = ranker.examples(train_queries)
    expected_examples = examples_document(
        batch, informative, pairs, context["plan_sha256"], digest(encode(expected_train_q))
    )
    if encode(expected_examples) != safe_relpath(folder, "train/examples.json").read_bytes():
        raise ValueError("regenerated train/examples.json differs from archive")

    prev_ckpt = None
    prev_sha = None
    full_log = []
    for rel, saved_ckpt, saved_file_sha in state["checkpoints"]:
        stop = saved_ckpt["epoch"]
        prev_epoch = 0 if prev_ckpt is None else prev_ckpt["epoch"]
        next_ckpt, log = ranker.optimize(batch, stop, checkpoint=prev_ckpt, params=params)
        expected_ckpt = build_checkpoint(stop, prev_epoch, prev_sha, next_ckpt["weights"], log, context, params)
        if encode(expected_ckpt) != safe_relpath(folder, rel).read_bytes():
            raise ValueError(f"replayed checkpoint differs at {rel}")
        full_log.extend(log)
        prev_ckpt = next_ckpt
        prev_sha = saved_file_sha
    return train_items, batch, expected_examples, prev_ckpt, prev_sha, full_log


def _finalize_outputs(
    folder: Path,
    profiles: dict[str, Rules],
    plan_doc: dict,
    context: dict,
    train_items,
    examples_doc: dict,
    checkpoints: list[tuple[str, dict, str]],
    files: dict[str, str],
):
    cfg = plan_doc["config"]
    final_rel, final_ckpt, final_ckpt_sha = checkpoints[-1]
    weights = validate_weights(final_ckpt["weights"])
    full_log = [row for _, ckpt, _ in checkpoints for row in ckpt["log"]]
    if len(full_log) != cfg["model"]["epochs"]:
        raise ValueError("incomplete loss history at finalization")

    model_doc = {
        "schema": "tech-paths.model.v1",
        "plan_sha256": context["plan_sha256"],
        "rules_fingerprints": context["rules_fingerprints"],
        "examples_sha256": context["examples_sha256"],
        "source_sha256": context["source_sha256"],
        "final_checkpoint_file": final_rel,
        "final_checkpoint_sha256": final_ckpt_sha,
        "epoch": final_ckpt["epoch"],
        "params": cfg["model"],
        "features": list(ranker.FEATURES),
        "weights": weights,
        "named_weights": dict(zip(ranker.FEATURES, weights, strict=True)),
        "loss_initial": full_log[0]["loss_before_step"],
        "loss_final": full_log[-1]["loss_before_step"],
        "loss_log": full_log,
    }
    _, model_sha = write_new_json(folder / "model.json", model_doc)
    files["model.json"] = model_sha

    reloaded_model, _ = read_strict_json(folder, "model.json")
    if validate_weights(reloaded_model["weights"]) != weights:
        raise ValueError("model serialization round-trip mismatch")

    held_items, held_queries = collect_split(profiles, cfg, "held")
    held_q_doc = queries_document("held", held_queries, context["plan_sha256"], context["rules_fingerprints"])
    _, held_q_sha = write_new_json(folder / "held/queries.json", held_q_doc)
    files["held/queries.json"] = held_q_sha

    train_eval, train_compact = evaluate_split(train_items, weights)
    held_eval, held_compact = evaluate_split(held_items, weights)

    eval_doc = {
        "schema": "tech-paths.evaluations.v1",
        "model_sha256": model_sha,
        "train": train_compact,
        "held": held_compact,
    }
    _, eval_sha = write_new_json(folder / "evaluations.json", eval_doc)
    files["evaluations.json"] = eval_sha

    metrics_doc = {
        "schema": "tech-paths.metrics.v1",
        "smoke": cfg["smoke"],
        "profiles": sorted(profiles),
        "rules_fingerprints": context["rules_fingerprints"],
        "plan_sha256": context["plan_sha256"],
        "model_sha256": model_sha,
        "source_sha256": context["source_sha256"],
        "disclaimers": dict(DISCLAIMERS),
        "training": {
            "informative_queries": examples_doc["informative_queries"],
            "ordered_pairs": examples_doc["ordered_pairs"],
            "unique_deltas": examples_doc["unique_deltas"],
            "epochs": final_ckpt["epoch"],
            "loss_initial": full_log[0]["loss_before_step"],
            "loss_final": full_log[-1]["loss_before_step"],
        },
        "splits": {
            "train": summarize_split(train_eval),
            "held": summarize_split(held_eval),
        },
    }
    _, metrics_sha = write_new_json(folder / "metrics.json", metrics_doc)
    files["metrics.json"] = metrics_sha

    failures_doc = {
        "schema": "tech-paths.failures.v1",
        "model_sha256": model_sha,
        "train": extract_failures(train_eval),
        "held": extract_failures(held_eval),
    }
    _, failures_sha = write_new_json(folder / "failures.json", failures_doc)
    files["failures.json"] = failures_sha

    return model_doc, metrics_doc, failures_doc


def _cli_summary(action: str, folder: Path, manifest: dict, metrics_doc=None, failures_doc=None, extra=None) -> dict:
    out = {
        "action": action,
        "status": manifest["status"],
        "output": str(folder),
        "smoke": manifest["smoke"],
        "epoch": manifest["epoch"],
        "target_epochs": manifest["target_epochs"],
        "rules_fingerprints": manifest["rules_fingerprints"],
        "checkpoints": len(manifest["checkpoints"]),
        "files": len(manifest["files"]),
    }
    if metrics_doc is not None:
        held_f = metrics_doc["splits"]["held"]["feasible"]
        train_f = metrics_doc["splits"]["train"]["feasible"]
        out["disclaimers"] = metrics_doc["disclaimers"]
        out["train_feasible"] = {
            m: {
                "completed": v["completed"],
                "completion_rate": v["completion_rate"],
                "path_optimal": v["path_optimal"],
                "mean_excess": v["mean_excess"],
            }
            for m, v in train_f["methods"].items()
        }
        out["held_feasible"] = {
            m: {
                "completed": v["completed"],
                "completion_rate": v["completion_rate"],
                "path_optimal": v["path_optimal"],
                "mean_excess": v["mean_excess"],
            }
            for m, v in held_f["methods"].items()
        }
        out["held_learned_vs"] = held_f["learned_vs"]
    if failures_doc is not None:
        out["failure_counts"] = {
            "train": failures_doc["train"]["counts"],
            "held": failures_doc["held"]["counts"],
        }
    if extra:
        out.update(extra)
    return out


def train(
    output: str | Path,
    *,
    smoke: bool = False,
    catalog: str | Path | None = None,
    stop_epoch: int | None = None,
    resume: bool = False,
) -> dict:
    folder = Path(output)
    profiles = load_profiles(catalog)
    sources = snapshot_sources()

    if resume:
        state = _validate_archive_base(folder, profiles, sources, expected_smoke=smoke)
        manifest = state["manifest"]
        plan_doc = state["plan"]
        cfg = plan_doc["config"]
        max_epochs = cfg["model"]["epochs"]
        target_epoch = max_epochs if stop_epoch is None else stop_epoch
        if manifest["status"] == "complete":
            raise ValueError("run is already complete; refusing to overwrite or rewind")
        # A run interrupted after its last checkpoint but before finalization resumes
        # straight into evaluation (start == target == max).
        finishing = manifest["epoch"] == target_epoch == max_epochs
        if type(target_epoch) is not int or not (
                manifest["epoch"] < target_epoch <= max_epochs or finishing):
            raise ValueError(
                f"invalid --stop-epoch {target_epoch} for resume from epoch {manifest['epoch']} (max {max_epochs})"
            )
        context = state["context"]
        # Never trust archived weights or pairwise rows: regenerate and replay first.
        train_items, batch, examples_doc, prev_ckpt, prev_sha, _ = _replay_training(folder, profiles, state)
        checkpoints = list(state["checkpoints"])
        files = dict(manifest["files"])
        ckpt_manifest = list(manifest["checkpoints"])
        start_epoch = manifest["epoch"]
    else:
        if folder.exists():
            raise FileExistsError(f"output already exists (refusing to overwrite): {folder}")
        plan_doc = plan_document(profiles, smoke=smoke)
        cfg = plan_doc["config"]
        max_epochs = cfg["model"]["epochs"]
        target_epoch = max_epochs if stop_epoch is None else stop_epoch
        if type(target_epoch) is not int or not (1 <= target_epoch <= max_epochs):
            raise ValueError(f"invalid --stop-epoch {target_epoch} (expected 1..{max_epochs})")

        # Validate rules, openings, queries, and pairwise batch before creating output directory.
        train_items, train_queries = collect_split(profiles, cfg, "train")
        batch, informative, pairs = ranker.examples(train_queries)

        folder.mkdir(parents=True, exist_ok=False)
        files = {}
        _, files["environment.json"] = write_new_json(
            folder / "environment.json", environment_document("local" in profiles)
        )
        _, files["rules.json"] = write_new_json(folder / "rules.json", rules_metadata(profiles))
        plan_raw, plan_sha = write_new_json(folder / "plan.json", plan_doc)
        files["plan.json"] = plan_sha
        for rel, raw in sorted(sources.items()):
            dest_rel = f"source/{rel}"
            files[dest_rel] = write_new_bytes(folder / dest_rel, raw)
        src_sha = source_bundle_sha(sources)

        fingerprints = plan_doc["rules_fingerprints"]
        train_q_doc = queries_document("train", train_queries, plan_sha, fingerprints)
        _, train_q_sha = write_new_json(folder / "train/queries.json", train_q_doc)
        files["train/queries.json"] = train_q_sha

        examples_doc = examples_document(batch, informative, pairs, plan_sha, train_q_sha)
        _, examples_sha = write_new_json(folder / "train/examples.json", examples_doc)
        files["train/examples.json"] = examples_sha

        context = {
            "plan_sha256": plan_sha,
            "rules_fingerprints": fingerprints,
            "examples_sha256": examples_sha,
            "source_sha256": src_sha,
        }
        checkpoints = []
        ckpt_manifest = []
        start_epoch = 0
        prev_ckpt = None
        prev_sha = None

    params = cfg["model"]
    fingerprints = plan_doc["rules_fingerprints"]
    stops = planned_stops(start_epoch, target_epoch, max_epochs) if start_epoch < target_epoch else []
    for stop in stops:
        next_ckpt, log = ranker.optimize(batch, stop, checkpoint=prev_ckpt, params=params)
        prev_epoch = 0 if prev_ckpt is None else prev_ckpt["epoch"]
        ckpt_doc = build_checkpoint(stop, prev_epoch, prev_sha, next_ckpt["weights"], log, context, params)
        rel = checkpoint_relpath(stop)
        _, ckpt_sha = write_new_json(folder / rel, ckpt_doc)
        files[rel] = ckpt_sha
        ckpt_manifest.append({"epoch": stop, "file": rel, "sha256": ckpt_sha})
        checkpoints.append((rel, ckpt_doc, ckpt_sha))
        prev_ckpt = next_ckpt
        prev_sha = ckpt_sha
        # Record every checkpoint at once so an interrupted run can resume from it.
        replace_json(folder / "manifest.json", manifest_document(
            "partial", smoke, stop, max_epochs, fingerprints, ckpt_manifest, files))

    metrics_doc = None
    failures_doc = None
    status = "partial"
    if target_epoch == max_epochs:
        _, metrics_doc, failures_doc = _finalize_outputs(
            folder, profiles, plan_doc, context, train_items, examples_doc, checkpoints, files
        )
        status = "complete"

    manifest = manifest_document(status, smoke, target_epoch, max_epochs, fingerprints, ckpt_manifest, files)
    replace_json(folder / "manifest.json", manifest)
    if snapshot_sources() != sources:
        raise ValueError("source files changed during run")
    return _cli_summary("train", folder, manifest, metrics_doc, failures_doc)


def verify(
    output: str | Path,
    *,
    smoke: bool | None = None,
    catalog: str | Path | None = None,
) -> dict:
    folder = Path(output)
    profiles = load_profiles(catalog)
    sources = snapshot_sources()
    state = _validate_archive_base(folder, profiles, sources, expected_smoke=smoke)
    manifest = state["manifest"]
    if manifest["status"] != "complete":
        raise ValueError(
            f"cannot verify incomplete run (epoch {manifest['epoch']}/{manifest['target_epochs']})"
        )

    plan_doc = state["plan"]
    cfg = plan_doc["config"]
    context = state["context"]
    params = cfg["model"]
    max_epochs = params["epochs"]

    # Independently regenerate training rows and replay the checkpoint chain.
    train_items, batch, expected_examples, prev_ckpt, _, full_log = _replay_training(folder, profiles, state)

    uninterrupted, _ = ranker.optimize(batch, max_epochs, checkpoint=None, params=params)
    if uninterrupted["weights"] != prev_ckpt["weights"]:
        raise ValueError("checkpointed weights diverge from uninterrupted training")

    weights = prev_ckpt["weights"]
    final_rel, final_ckpt, final_ckpt_sha = state["checkpoints"][-1]
    expected_model = {
        "schema": "tech-paths.model.v1",
        "plan_sha256": context["plan_sha256"],
        "rules_fingerprints": context["rules_fingerprints"],
        "examples_sha256": context["examples_sha256"],
        "source_sha256": context["source_sha256"],
        "final_checkpoint_file": final_rel,
        "final_checkpoint_sha256": final_ckpt_sha,
        "epoch": final_ckpt["epoch"],
        "params": params,
        "features": list(ranker.FEATURES),
        "weights": weights,
        "named_weights": dict(zip(ranker.FEATURES, weights, strict=True)),
        "loss_initial": full_log[0]["loss_before_step"],
        "loss_final": full_log[-1]["loss_before_step"],
        "loss_log": full_log,
    }
    expected_model_raw = encode(expected_model)
    if expected_model_raw != safe_relpath(folder, "model.json").read_bytes():
        raise ValueError("regenerated model.json differs from archive")
    model_sha = digest(expected_model_raw)

    held_items, held_queries = collect_split(profiles, cfg, "held")
    expected_held_q = queries_document("held", held_queries, context["plan_sha256"], context["rules_fingerprints"])
    if encode(expected_held_q) != safe_relpath(folder, "held/queries.json").read_bytes():
        raise ValueError("regenerated held/queries.json differs from archive")

    train_eval, train_compact = evaluate_split(train_items, weights)
    held_eval, held_compact = evaluate_split(held_items, weights)

    expected_eval = {
        "schema": "tech-paths.evaluations.v1",
        "model_sha256": model_sha,
        "train": train_compact,
        "held": held_compact,
    }
    if encode(expected_eval) != safe_relpath(folder, "evaluations.json").read_bytes():
        raise ValueError("regenerated evaluations.json differs from archive")

    expected_metrics = {
        "schema": "tech-paths.metrics.v1",
        "smoke": cfg["smoke"],
        "profiles": sorted(profiles),
        "rules_fingerprints": context["rules_fingerprints"],
        "plan_sha256": context["plan_sha256"],
        "model_sha256": model_sha,
        "source_sha256": context["source_sha256"],
        "disclaimers": dict(DISCLAIMERS),
        "training": {
            "informative_queries": expected_examples["informative_queries"],
            "ordered_pairs": expected_examples["ordered_pairs"],
            "unique_deltas": expected_examples["unique_deltas"],
            "epochs": final_ckpt["epoch"],
            "loss_initial": full_log[0]["loss_before_step"],
            "loss_final": full_log[-1]["loss_before_step"],
        },
        "splits": {
            "train": summarize_split(train_eval),
            "held": summarize_split(held_eval),
        },
    }
    if encode(expected_metrics) != safe_relpath(folder, "metrics.json").read_bytes():
        raise ValueError("regenerated metrics.json differs from archive")

    expected_failures = {
        "schema": "tech-paths.failures.v1",
        "model_sha256": model_sha,
        "train": extract_failures(train_eval),
        "held": extract_failures(held_eval),
    }
    if encode(expected_failures) != safe_relpath(folder, "failures.json").read_bytes():
        raise ValueError("regenerated failures.json differs from archive")

    if snapshot_sources() != sources:
        raise ValueError("source files changed during verification")

    return _cli_summary(
        "verify",
        folder,
        manifest,
        expected_metrics,
        expected_failures,
        extra={"verified": True, "uninterrupted_match": True},
    )
