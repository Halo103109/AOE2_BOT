"""Black-box CLI parity checker for two standalone sim/ root directories."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

SCHEMA = "sim.parity.v1"
DEFAULT_TIMEOUT = 120.0
VOLATILE_BATCH_SUMMARY_KEYS = (
    "elapsed_s", "games_per_s", "ticks_per_s", "executor_peaks_bytes", "parent_peak_bytes",
)
PROBES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("arena", ("sim", "arena", "--left", "knight:4,archer:2", "--right", "pikeman:6", "--seed", "0"), "arena"),
    ("coast_2v1", ("sim", "match", "--terrain", "coast", "--teams", "1,1,2",
                   "--strategies", "rush,balanced,boom", "--seconds", "60", "--seed", "0"), "match"),
    ("shore", ("sim", "scenario", "sim/examples/shore.json"), "scenario"),
    ("batch_verify", ("sim.batch", "--workers", "2", "--repeats", "1", "--verify"), "batch"),
)
REQUIRED_SIM_FILES = ("__init__.py", "__main__.py", "batch.py", "examples/shore.json")


class ParityError(ValueError):
    """Raised on invalid roots, symlink escapes, failed runs, or corrupt payloads."""


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_nonneg(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token!r}")


def loads_strict(text: str, source: str) -> dict[str, object]:
    if not text or not text.strip():
        raise ParityError(f"{source}: empty JSON output")
    try:
        doc = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        raise ParityError(f"{source}: invalid JSON ({exc})") from exc
    if not isinstance(doc, dict):
        raise ParityError(f"{source}: expected JSON object, got {type(doc).__name__}")
    return doc


def canonical_digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def _join_key(path: str, key: str) -> str:
    if key and all(ch.isalnum() or ch in "_-" for ch in key):
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key)}]"


def _preview(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 200 else value[:197] + "..."
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
    if len(encoded) <= 240:
        return value
    return {"type": type(value).__name__, "len": len(value), "preview": encoded[:200] + "..."}


def find_first_divergence(left: object, right: object, path: str = "$") -> dict[str, object] | None:
    """Recursively find the first deterministic JSON divergence in canonical key order."""
    for side, val in (("left", left), ("right", right)):
        if isinstance(val, float) and not math.isfinite(val):
            raise ParityError(f"non-finite float in {side} at {path}")
    if type(left) is not type(right):
        return {"path": path, "kind": "type_mismatch", "left_type": type(left).__name__,
                "right_type": type(right).__name__, "left": _preview(left), "right": _preview(right)}
    if isinstance(left, dict):
        for key in sorted(left.keys() | right.keys()):
            child = _join_key(path, key)
            if key not in left:
                return {"path": child, "kind": "missing_in_left", "right": _preview(right[key])}
            if key not in right:
                return {"path": child, "kind": "missing_in_right", "left": _preview(left[key])}
            diff = find_first_divergence(left[key], right[key], child)
            if diff is not None:
                return diff
        return None
    if isinstance(left, list):
        for idx in range(min(len(left), len(right))):
            diff = find_first_divergence(left[idx], right[idx], f"{path}[{idx}]")
            if diff is not None:
                return diff
        if len(left) != len(right):
            return {"path": path, "kind": "length_mismatch", "left_len": len(left), "right_len": len(right)}
        return None
    if isinstance(left, float):
        if left != right or math.copysign(1.0, left) != math.copysign(1.0, right):
            return {"path": path, "kind": "value_mismatch", "left": left, "right": right}
        return None
    if left != right:
        return {"path": path, "kind": "value_mismatch", "left": _preview(left), "right": _preview(right)}
    return None


def validate_root(raw_path: Path, label: str) -> Path:
    """Validate a user-supplied local root containing sim/ and reject symlink escapes."""
    raw = Path(raw_path)
    try:
        st = os.lstat(raw)
    except OSError as exc:
        raise ParityError(f"{label} root unavailable: {raw} ({exc})") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ParityError(f"{label} root must not be a symlink: {raw}")
    if not stat.S_ISDIR(st.st_mode):
        raise ParityError(f"{label} root is not a directory: {raw}")
    root = raw.resolve(strict=True)

    sim_dir = root / "sim"
    try:
        sim_st = os.lstat(sim_dir)
    except OSError as exc:
        raise ParityError(f"{label} missing sim/ directory under {root}") from exc
    if stat.S_ISLNK(sim_st.st_mode) or not stat.S_ISDIR(sim_st.st_mode):
        raise ParityError(f"{label} sim/ must be a real directory, not a symlink")
    sim_real = sim_dir.resolve(strict=True)
    if sim_real != root / "sim" or not sim_real.is_relative_to(root):
        raise ParityError(f"{label} sim/ resolved outside root")

    def _walk_error(exc: OSError) -> None:
        raise ParityError(f"{label} unreadable directory under sim/: {exc}") from exc

    for dirpath, dirnames, filenames in os.walk(sim_real, followlinks=False, onerror=_walk_error):
        base = Path(dirpath)
        for name in (*dirnames, *filenames):
            entry = base / name
            rel = entry.relative_to(root).as_posix()
            try:
                entry_st = os.lstat(entry)
            except OSError as exc:
                raise ParityError(f"{label} unreadable entry {rel}: {exc}") from exc
            if stat.S_ISLNK(entry_st.st_mode):
                try:
                    target = entry.resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    raise ParityError(f"{label} broken or cyclic symlink {rel}: {exc}") from exc
                if not target.is_relative_to(sim_real):
                    raise ParityError(f"{label} symlink escape under sim/: {rel}")

    for rel_file in REQUIRED_SIM_FILES:
        candidate = sim_real / rel_file
        try:
            file_st = os.lstat(candidate)
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ParityError(f"{label} missing required sim/{rel_file}") from exc
        if not resolved.is_relative_to(sim_real):
            raise ParityError(f"{label} symlink escape for sim/{rel_file}")
        if not (stat.S_ISREG(file_st.st_mode) or resolved.is_file()):
            raise ParityError(f"{label} sim/{rel_file} is not a regular file")
    return root


def _validate_sim_result(doc: dict[str, object], context: str, expected_mode: str | None) -> None:
    if expected_mode is not None and doc.get("mode") != expected_mode:
        raise ParityError(f"{context}: expected mode {expected_mode!r}, got {doc.get('mode')!r}")
    for key in ("fingerprint", "rules", "status"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise ParityError(f"{context}: invalid {key}")
    if not _is_int(doc.get("seed")) or not _is_int(doc.get("tick")) or doc["tick"] < 0:
        raise ParityError(f"{context}: invalid seed or tick")
    if not _is_finite_nonneg(doc.get("time")):
        raise ParityError(f"{context}: invalid time")
    winners = doc.get("winners")
    if not isinstance(winners, list) or any(not _is_int(w) for w in winners):
        raise ParityError(f"{context}: invalid winners")
    events = doc.get("events")
    if not isinstance(events, dict) or any(not isinstance(k, str) or not _is_int(v) or v < 0 for k, v in events.items()):
        raise ParityError(f"{context}: invalid events")
    players = doc.get("players")
    if not isinstance(players, dict) or not players or any(not isinstance(k, str) or not isinstance(v, dict) for k, v in players.items()):
        raise ParityError(f"{context}: invalid players")


def _normalize_batch_section(section: object, name: str, expected_jobs: int, expected_workers: int) -> dict[str, object]:
    if not isinstance(section, dict):
        raise ParityError(f"batch {name}: expected object")
    if not _is_int(section.get("workers")) or section["workers"] != expected_workers:
        raise ParityError(f"batch {name}: expected workers={expected_workers}, got {section.get('workers')!r}")
    if not _is_int(section.get("ticks")) or section["ticks"] < 0:
        raise ParityError(f"batch {name}: invalid ticks")
    if section.get("counts") != {"ok": expected_jobs}:
        raise ParityError(f"batch {name}: unexpected counts {section.get('counts')!r}")
    for key in ("elapsed_s", "games_per_s", "ticks_per_s"):
        if key not in section or not _is_finite_nonneg(section[key]):
            raise ParityError(f"batch {name}: invalid volatile field {key}")
    peaks = section.get("executor_peaks_bytes")
    if not isinstance(peaks, list) or any(not _is_int(v) or v < 0 for v in peaks):
        raise ParityError(f"batch {name}: invalid volatile field executor_peaks_bytes")
    if "parent_peak_bytes" not in section:
        raise ParityError(f"batch {name}: missing volatile field parent_peak_bytes")
    parent_peak = section["parent_peak_bytes"]
    if parent_peak is not None and (not _is_int(parent_peak) or parent_peak < 0):
        raise ParityError(f"batch {name}: invalid volatile field parent_peak_bytes")
    return {k: v for k, v in section.items() if k not in VOLATILE_BATCH_SUMMARY_KEYS}


def _validate_and_normalize_batch(full_doc: dict[str, object], stdout_doc: dict[str, object]) -> dict[str, object]:
    if full_doc.get("schema") != "sim.batch.results.v1":
        raise ParityError(f"batch: unexpected schema {full_doc.get('schema')!r}")
    rows = full_doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ParityError("batch: expected non-empty rows list")
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ParityError(f"batch rows[{idx}]: invalid row or id")
        if row.get("status") != "ok":
            raise ParityError(f"batch rows[{idx}] ({row['id']}): status={row.get('status')!r}")
        for key in ("input", "trajectory", "state"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ParityError(f"batch rows[{idx}]: invalid {key}")
        for key in ("samples", "events"):
            if not _is_int(row.get(key)) or row[key] < 0:
                raise ParityError(f"batch rows[{idx}]: invalid {key}")
        if not isinstance(row.get("result"), dict):
            raise ParityError(f"batch rows[{idx}]: missing result")
        _validate_sim_result(row["result"], f"batch rows[{idx}].result", expected_mode=None)

    comp = full_doc.get("comparison")
    if not isinstance(comp, dict) or comp.get("all_match") is not True or comp.get("counts") != {"match": len(rows)}:
        raise ParityError("batch: serial/parallel verification failed")
    comp_rows = comp.get("rows")
    if not isinstance(comp_rows, list) or len(comp_rows) != len(rows):
        raise ParityError("batch: comparison.rows length mismatch")
    for idx, (job_row, comp_row) in enumerate(zip(rows, comp_rows)):
        if not isinstance(comp_row, dict) or comp_row.get("id") != job_row["id"] or comp_row.get("status") != "match":
            raise ParityError(f"batch: comparison.rows[{idx}] invalid or not match")

    expected_stdout = {k: v for k, v in full_doc.items() if k != "rows"}
    expected_stdout["comparison"] = {k: v for k, v in comp.items() if k != "rows"}
    stdout_diff = find_first_divergence(expected_stdout, stdout_doc)
    if stdout_diff is not None:
        raise ParityError(f"batch: stdout disagrees with output file at {stdout_diff['path']}")

    normalized = dict(full_doc)
    normalized["summary"] = _normalize_batch_section(full_doc.get("summary"), "summary", len(rows), expected_workers=2)
    normalized["reference"] = _normalize_batch_section(full_doc.get("reference"), "reference", len(rows), expected_workers=1)
    return normalized


def run_probe(root: Path, command: tuple[str, ...], mode: str, tmp_dir: Path, side: str, timeout: float) -> dict[str, object]:
    args = list(command)
    output_path: Path | None = None
    if mode == "batch":
        output_path = tmp_dir / f"{side}_batch.json"
        if output_path.exists() or output_path.is_symlink():
            raise ParityError(f"temporary output path already exists: {output_path}")
        args.extend(["--output", str(output_path)])

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
    # Newer releases may keep an automatic copy of stdout. Contain it in this probe.
    env["AOE2_DATA_DIR"] = str(tmp_dir / (side + "_results"))
    cmd = [sys.executable, "-B", "-E", "-S", "-X", "utf8", "-m", *args]
    try:
        proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="strict", timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ParityError(f"timed out after {timeout}s") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ParityError(f"subprocess failed: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr.strip() or proc.stdout.strip() or "no output")[-400:]
        raise ParityError(f"exit {proc.returncode}: {detail}")

    stdout_doc = loads_strict(proc.stdout, f"{side} stdout")
    if mode == "batch":
        assert output_path is not None
        try:
            out_st = os.lstat(output_path)
        except OSError as exc:
            raise ParityError(f"{side} batch output file missing") from exc
        if stat.S_ISLNK(out_st.st_mode) or not stat.S_ISREG(out_st.st_mode):
            raise ParityError(f"{side} batch output file is not a regular file")
        try:
            raw_text = output_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ParityError(f"{side} unreadable batch output file: {exc}") from exc
        return _validate_and_normalize_batch(loads_strict(raw_text, f"{side} batch output"), stdout_doc)

    _validate_sim_result(stdout_doc, f"{side} {mode}", expected_mode=mode)
    return stdout_doc


def _summarize_doc(mode: str, doc: dict[str, object]) -> dict[str, object]:
    if mode == "batch":
        rows = doc["rows"]
        assert isinstance(rows, list)
        return {
            "schema": doc["schema"], "jobs": len(rows), "all_match": doc["comparison"]["all_match"],
            "counts": doc["comparison"]["counts"], "ticks": doc["summary"]["ticks"],
            "fingerprints": sorted({row["result"]["fingerprint"] for row in rows}),
        }
    return {
        "mode": doc["mode"], "status": doc["status"], "winners": doc["winners"], "tick": doc["tick"],
        "fingerprint": doc["fingerprint"], "events_total": sum(doc["events"].values()),
        "players": sorted(doc["players"].keys()),
    }


def _format_summary(counts: dict[str, int], first_div: dict[str, object] | None, cases: list[dict[str, object]]) -> str:
    if counts["mismatch"] == 0 and counts["error"] == 0:
        return f"PASS: {counts['match']}/{counts['total']} cases matched ({', '.join(str(c['name']) for c in cases)})"
    head = f"FAIL: {counts['match']}/{counts['total']} matched, {counts['mismatch']} mismatch, {counts['error']} error"
    if first_div is None:
        return head
    if first_div["kind"] == "error":
        return f"{head}; first error at {first_div['case']} ({first_div['side']}): {first_div['detail']}"
    return f"{head}; first divergence at {first_div['case']} {first_div['path']} ({first_div['kind']})"


def compare_roots(left: Path, right: Path, *, timeout: float = DEFAULT_TIMEOUT) -> dict[str, object]:
    if not _is_finite_nonneg(timeout) or timeout <= 0:
        raise ParityError(f"timeout must be a positive finite number, got {timeout!r}")
    left_root, right_root = validate_root(left, "left"), validate_root(right, "right")
    cases: list[dict[str, object]] = []
    counts = {"total": len(PROBES), "match": 0, "mismatch": 0, "error": 0}
    first_divergence: dict[str, object] | None = None

    with TemporaryDirectory(prefix="sim-parity-") as tmp_name:
        tmp_dir = Path(tmp_name).resolve(strict=True)
        if tmp_dir.is_relative_to(left_root) or tmp_dir.is_relative_to(right_root):
            raise ParityError("temporary directory must not reside inside left or right root")

        for name, command, mode in PROBES:
            docs: dict[str, dict[str, object]] = {}
            errors: dict[str, str] = {}
            for side, root in (("left", left_root), ("right", right_root)):
                try:
                    docs[side] = run_probe(root, command, mode, tmp_dir, side, timeout)
                except ParityError as exc:
                    errors[side] = str(exc)

            entry: dict[str, object] = {"name": name, "command": list(command)}
            if mode == "batch":
                entry["excluded_volatile_fields"] = [
                    f"{sec}.{key}" for sec in ("summary", "reference") for key in VOLATILE_BATCH_SUMMARY_KEYS
                ]
            for side in ("left", "right"):
                if side in docs:
                    entry[f"{side}_summary"] = _summarize_doc(mode, docs[side])

            if errors:
                counts["error"] += 1
                side = "left" if "left" in errors else "right"
                case_div = {"case": name, "path": "$", "kind": "error", "side": side, "detail": errors[side]}
                first_divergence = first_divergence or case_div
                entry.update(status="error", errors=errors, first_divergence=case_div)
            else:
                left_digest, right_digest = canonical_digest(docs["left"]), canonical_digest(docs["right"])
                diff = find_first_divergence(docs["left"], docs["right"])
                if diff is None and left_digest != right_digest:
                    diff = {"path": "$", "kind": "digest_mismatch", "left": left_digest, "right": right_digest}
                entry.update(left_digest=left_digest, right_digest=right_digest)
                if diff is None:
                    counts["match"] += 1
                    entry.update(status="match", first_divergence=None)
                else:
                    counts["mismatch"] += 1
                    case_div = {"case": name, **diff}
                    first_divergence = first_divergence or case_div
                    entry.update(status="mismatch", first_divergence=case_div)
            cases.append(entry)

    return {
        "schema": SCHEMA,
        "ok": counts["mismatch"] == 0 and counts["error"] == 0,
        "left": str(left_root),
        "right": str(right_root),
        "summary": _format_summary(counts, first_divergence, cases),
        "counts": counts,
        "first_divergence": first_divergence,
        "cases": cases,
    }


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python -m tools.sim_parity", description=__doc__)
    cli.add_argument("--left", type=Path, required=True, help="trusted local root containing sim/")
    cli.add_argument("--right", type=Path, required=True, help="trusted local root to compare against")
    cli.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="per-command timeout in seconds")
    return cli


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report = compare_roots(args.left, args.right, timeout=args.timeout)
    except ParityError as exc:
        report = {
            "schema": SCHEMA, "ok": False, "left": str(args.left), "right": str(args.right),
            "summary": f"FAIL: {exc}",
            "counts": {"total": len(PROBES), "match": 0, "mismatch": 0, "error": 1},
            "error": str(exc),
            "first_divergence": {"case": "preflight", "path": "$", "kind": "error", "detail": str(exc)},
            "cases": [],
        }
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
