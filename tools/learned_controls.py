"""Verify and load the five frozen Colab control bundles from an explicit local directory."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from tools.project_data import _plain
from training.apprentice import baselines, batch_data as bd, compact, student, tree

TOPICS = ("E03", "E04", "cavalry", "siege", "naval")
SPEC_KEYS = frozenset(("topic", "student", "tree", "full_tree", "mask"))
RESULTS_PATH = bd.HERE / "experiments" / "apprentice-results-v1.json"
GPU_PATH = bd.HERE / "experiments" / "apprentice-gpu-v1.json"
MAX_BYTES = 32 << 20


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    bd.require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _finite_float(text: str) -> float:
    value = float(text)
    bd.require(math.isfinite(value), f"non-finite JSON number: {text}")
    return value


def _read_json(path: Path) -> dict:
    _plain(path)
    bd.require(path.stat().st_size <= MAX_BYTES, f"oversize JSON file: {path.name}")
    data = json.loads(
        path.read_bytes().decode("utf-8"),
        parse_constant=_finite_float,
        parse_float=_finite_float,
        object_pairs_hook=_unique_object,
    )
    bd.require(type(data) is dict, f"expected JSON object in {path.name}")
    return data


def _check_spec(topic: str, spec: dict, expected_spec: str, expected_student: str) -> dict:
    bd.require(set(spec) == SPEC_KEYS, f"{topic}: unexpected control bundle fields")
    bd.require(spec["topic"] == topic, f"{topic}: spec topic mismatch")
    bd.require(
        all(type(spec[key]) is dict for key in ("student", "tree", "full_tree", "mask")),
        f"{topic}: control bundle components must be JSON objects",
    )
    bd.require(bd.digest(spec) == expected_spec, f"{topic}: spec digest mismatch")
    bd.require(bd.digest(spec["student"]) == expected_student, f"{topic}: student digest mismatch")

    student.check(spec["student"])
    compact.check(spec["tree"])
    tree.check(spec["full_tree"])
    baselines.check(spec["mask"])
    bd.require(
        spec["student"]["topic"] == topic
        and spec["tree"]["topic"] == topic
        and spec["full_tree"]["topic"] == topic
        and spec["mask"]["topic"] == topic,
        f"{topic}: component topic mismatch",
    )
    return spec


def load_controls(folder: Path) -> dict[str, dict]:
    """Load and cryptographically verify receipt.json and the five topic control bundles."""
    if not isinstance(folder, (str, os.PathLike)):
        raise TypeError("folder must be a path")
    if isinstance(folder, str) and not folder.strip():
        raise ValueError("folder path must not be empty")
    root = Path(folder)
    _plain(root, directory=True)

    results = _read_json(RESULTS_PATH)
    gpu = _read_json(GPU_PATH)
    expected_controls = results.get("controls")
    selected = results.get("models")
    verified = gpu.get("verified")
    bd.require(
        type(expected_controls) is str and bool(expected_controls)
        and type(selected) is dict and set(selected) == set(TOPICS)
        and all(type(selected[t]) is str and bool(selected[t]) for t in TOPICS)
        and type(verified) is dict,
        "invalid tracked provenance metadata",
    )
    if "selected" in gpu:
        bd.require(gpu["selected"] == selected, "selected models disagree between results and GPU receipt")

    receipt = _read_json(root / "receipt.json")
    bd.require(bd.digest(receipt) == expected_controls, "controls receipt digest mismatch")
    if "plan" in results:
        bd.require(receipt.get("plan") == results["plan"], "controls plan digest mismatch")
    receipt_models = receipt.get("models")
    bd.require(
        type(receipt_models) is dict and set(receipt_models) == set(TOPICS)
        and all(type(receipt_models[t]) is str and bool(receipt_models[t]) for t in TOPICS),
        "controls receipt missing expected topics",
    )

    controls: dict[str, dict] = {}
    for topic in TOPICS:
        model_id = selected[topic]
        record = verified.get(model_id)
        bd.require(
            type(record) is dict and type(record.get("model")) is str and bool(record["model"]),
            f"{topic}: missing GPU verification record for {model_id}",
        )
        if "topic" in record:
            bd.require(record["topic"] == topic, f"{topic}: GPU verification topic mismatch")
        spec = _read_json(root / f"{topic}.json")
        controls[topic] = _check_spec(topic, spec, receipt_models[topic], record["model"])
    return controls
