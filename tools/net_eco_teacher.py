"""Read-only adapter for local historical labor quota archives.

This repository intentionally excludes third-party Strategy Builder workbooks,
private local quota exports, and game traces (see ``docs/teachers-audit.md``,
``docs/teacher-schedule.md``, ``docs/worker-clone.md``, and
``docs/apprentice-economy.md``). Public JSON files under ``experiments/`` store
aggregate statistics and digests only, so no redistributable historical quota
records exist in Git.

Callers must supply ``path`` pointing to an existing local archive produced or
audited by this repository:

1. ``labels.json`` or its run directory (e.g. ``build/study-inputs/worker-clone-01``),
   written by ``python -m training.worker_clone``.
2. ``schedule.json`` (schema ``local-schedule-v1``) or its run directory (e.g.
   ``build/study-inputs/teacher-schedule-v1/runs/<label>``), written by
   ``python -m tools.teacher_schedule --local <label>``.
3. ``points.json`` or its run directory (e.g. ``data/training/<run>``), written by
   ``python -m training.apprentice.quota_control``.
4. Audited Strategy Builder cache root (e.g. ``build/teacher-source``) or a single
   pinned revision directory (``strategy-builder`` / ``strategy-builder-1.0``),
   verified offline against ``experiments/teachers/sources.json``.

Units and ordering:
- ``age``: completed AoE2 age ``1..4`` (Dark=1, Feudal=2, Castle=3, Imperial=4;
  Strategy Builder ``age_status`` ``0/100/200/300`` maps via ``1 + age_status // 100``).
- ``workers``: positive integer villager head count ``V``.
- ``shares``: four non-negative integers summing to 100 in canonical
  ``[food, wood, gold, stone]`` order (Strategy Builder workbooks and
  ``tools.teacher_schedule.Point`` place ``stone`` before ``gold``; all point
  mappings are read by resource name). Rounded with exact-integer largest-remainder
  (Hamilton) apportionment, breaking remainder ties by ``(food, wood, gold, stone)``.

Limitations:
- Static pre-game Strategy Builder anchor quotas only; not real-game gameplay
  demonstrations, not Immortal execution traces, and not villager dispatch order.
- Skips ``origin`` (``workers == 0``), ``transition`` (``age_status % 100 != 0``),
  and ``requires_allocator`` (``unallocated > 0``) anchors; never interpolates or
  interprets build orders or map/civ selectors.
- Audited Strategy Builder workbooks have no independently assignable Imperial Age
  (``age == 4``) fixed anchors; ``age`` accepts ``1..4`` for schema completeness.
- Strictly read-only and offline: fits no model, downloads nothing, writes no files.
"""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from tools import teacher_audit as audit, teacher_schedule as schedule

GOODS: tuple[str, str, str, str] = schedule.GOODS
POINT_KEYS: frozenset[str] = frozenset(
    {"villagers", "age_status", "food", "wood", "stone", "gold", "unallocated"}
)
ARCHIVE_FILES: tuple[str, ...] = ("labels.json", "schedule.json", "points.json")


def _plain_int(value: object, label: str, *, low: int = 0, high: int | None = None) -> int:
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"{label} must be an int in [{low}, {high if high is not None else 'inf'}]")
    return value


def _nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def to_shares(counts: Sequence[int]) -> list[int]:
    """Convert four head counts ``[food, wood, gold, stone]`` to integer shares summing to 100.

    Uses exact-integer largest-remainder (Hamilton) apportionment; remainder ties
    break deterministically by ``(food, wood, gold, stone)`` order.
    """
    if isinstance(counts, (str, bytes)) or not isinstance(counts, Sequence) or len(counts) != 4:
        raise ValueError("counts must be a 4-element sequence in [food, wood, gold, stone] order")
    clean = [_plain_int(value, f"counts[{i}]", low=0) for i, value in enumerate(counts)]
    total = sum(clean)
    if total < 1:
        raise ValueError("counts must sum to at least 1 worker")
    parts = [divmod(value * 100, total) for value in clean]
    shares = [quotient for quotient, _ in parts]
    rem = 100 - sum(shares)
    for idx in sorted(range(4), key=lambda i: (-parts[i][1], i))[:rem]:
        shares[idx] += 1
    return shares


def _parse_point(raw: object) -> schedule.Point:
    if type(raw) is not dict or set(raw) != POINT_KEYS:
        raise ValueError("expected Point dict with exact seven quota fields")
    return schedule.Point(**raw)


def _record(
    source: str, age: int, workers: int, counts: list[int]
) -> tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]:
    _nonempty_str(source, "source")
    _plain_int(age, "age", low=1, high=4)
    _plain_int(workers, "workers", low=1)
    if len(counts) != 4 or any(type(c) is not int or c < 0 for c in counts) or sum(counts) != workers:
        raise ValueError("counts must be four non-negative ints summing to workers")
    row: dict[str, object] = {
        "source": source,
        "age": age,
        "workers": workers,
        "shares": to_shares(counts),
    }
    return (source, age, workers, tuple(counts)), row


def _ordered(
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]],
) -> list[dict[str, object]]:
    if not items:
        raise ValueError("archive contains no fixed quota records")
    items.sort(key=lambda pair: pair[0])
    return [row for _, row in items]


def _from_books(books: dict[str, Sequence[schedule.Point]]) -> list[dict[str, object]]:
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]] = []
    for plan, points in sorted(books.items()):
        _nonempty_str(plan, "plan")
        seen_coords: set[tuple[int, int]] = set()
        for point in points:
            coord = (point.villagers, point.age_status)
            if coord in seen_coords:
                raise ValueError(f"duplicate coordinate {coord} in plan {plan!r}")
            seen_coords.add(coord)
            if point.state != "fixed":
                continue
            fixed = point.fixed()
            counts = [fixed[good] for good in GOODS]
            items.append(_record(f"strategy-builder:{plan}", 1 + point.age_status // 100, point.villagers, counts))
    return _ordered(items)


def _from_labels(payload: dict[str, object]) -> list[dict[str, object]]:
    if not ({"goods", "rows"} <= set(payload) <= {"goods", "source", "rows"}):
        raise ValueError("unexpected worker-clone labels.json keys")
    if payload["goods"] != list(GOODS):
        raise ValueError(f"labels.json goods must be {list(GOODS)!r}")
    if "source" in payload:
        _nonempty_str(payload["source"], "source")
    rows = payload["rows"]
    if type(rows) is not list or not rows:
        raise ValueError("labels.json rows must be a non-empty list")

    seen: set[tuple[str, int, int]] = set()
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]] = []
    for idx, row in enumerate(rows):
        if type(row) is not dict or set(row) != {"state", "counts"}:
            raise ValueError(f"rows[{idx}] must have exact keys 'state' and 'counts'")
        state = row["state"]
        if type(state) is not dict or set(state) != {"age", "villagers", "plan"}:
            raise ValueError(f"rows[{idx}].state must have exact keys 'age', 'villagers', 'plan'")
        age = _plain_int(state["age"], f"rows[{idx}].state.age", low=1, high=4)
        workers = _plain_int(state["villagers"], f"rows[{idx}].state.villagers", low=1)
        plan = _nonempty_str(state["plan"], f"rows[{idx}].state.plan")
        counts = row["counts"]
        if type(counts) is not list or len(counts) != 4:
            raise ValueError(f"rows[{idx}].counts must be a 4-element list")
        clean = [_plain_int(c, f"rows[{idx}].counts[{i}]", low=0) for i, c in enumerate(counts)]
        if sum(clean) != workers:
            raise ValueError(f"rows[{idx}].counts do not sum to villagers")
        key = (plan, age, workers)
        if key in seen:
            raise ValueError(f"duplicate (plan, age, villagers) entry: {key!r}")
        seen.add(key)
        items.append(_record(f"strategy-builder:{plan}", age, workers, clean))
    return _ordered(items)


def _from_schedule(payload: dict[str, object]) -> list[dict[str, object]]:
    if payload.get("schema") != "local-schedule-v1":
        raise ValueError("expected schema 'local-schedule-v1'")
    if "age_scale" in payload and (type(payload["age_scale"]) is not int or payload["age_scale"] != 100):
        raise ValueError("unsupported age_scale; expected 100")
    raw_books = payload.get("books")
    if type(raw_books) is not dict or not raw_books:
        raise ValueError("schedule.json books must be a non-empty dict")
    books: dict[str, list[schedule.Point]] = {}
    for plan, book in raw_books.items():
        _nonempty_str(plan, "plan")
        if type(book) is not dict or type(book.get("points")) is not list or not book["points"]:
            raise ValueError(f"book {plan!r} must have a non-empty points list")
        books[plan] = [_parse_point(raw) for raw in book["points"]]
    return _from_books(books)


def _from_points(payload: list[object]) -> list[dict[str, object]]:
    if not payload:
        raise ValueError("points.json must be a non-empty list")
    seen: set[schedule.Point] = set()
    items: list[tuple[tuple[str, int, int, tuple[int, ...]], dict[str, object]]] = []
    for raw in payload:
        point = _parse_point(raw)
        if point.state != "fixed":
            raise ValueError("points.json must contain only fixed quotas")
        if point in seen:
            raise ValueError("duplicate quota point in points.json")
        seen.add(point)
        fixed = point.fixed()
        counts = [fixed[good] for good in GOODS]
        items.append(_record("apprentice-quota:unique-fixed", 1 + point.age_status // 100, point.villagers, counts))
    return _ordered(items)


def _from_single_builder(folder: Path) -> list[dict[str, object]]:
    manifest = json.loads(audit.MANIFEST.read_text(encoding="utf8"))
    audit.validate(manifest)
    readme_digest = sha256(audit.local(folder, "readme.md").read_bytes()).hexdigest()
    matched = None
    for key, (_, commit, expected) in schedule.LOCKS.items():
        entry = manifest["builder"][key]
        if entry["commit"] != commit or audit.summary(entry["files"]) != expected:
            raise ValueError("unknown source revision or dependency tree")
        if entry["files"]["readme.md"] == readme_digest:
            matched = entry
    if matched is None:
        raise ValueError("unrecognized or modified Strategy Builder revision")
    audit.inputs(folder, matched, restore=False)
    books: dict[str, tuple[schedule.Point, ...]] = {}
    for name in audit.ORDERS:
        relative = f"data/build-orders/{name}.xlsx"
        data = audit.local(folder, relative).read_bytes()
        audit.verify_file(data, matched["files"][relative], relative)
        points, _ = schedule.parse_book(audit.values(BytesIO(data)))
        books[name] = points
    return _from_books(books)


def _from_json(file_path: Path) -> list[dict[str, object]]:
    try:
        payload = json.loads(file_path.read_text(encoding="utf8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid UTF-8 JSON archive: {file_path}") from exc
    if type(payload) is list:
        return _from_points(payload)
    if type(payload) is dict:
        if payload.get("schema") == "local-schedule-v1":
            return _from_schedule(payload)
        if "goods" in payload and "rows" in payload:
            return _from_labels(payload)
    raise ValueError(f"unsupported local quota archive format: {file_path}")


def examples(path: str | Path) -> list[dict[str, object]]:
    """Load fixed historical labor quota examples from a caller-provided local archive.

    Returns deterministically ordered dicts with keys
    ``{'source': str, 'age': int (1..4), 'workers': int (>=1), 'shares': [food, wood, gold, stone]}``.
    """
    if isinstance(path, str):
        if not path.strip():
            raise ValueError("path must be a non-empty string or Path")
        target = Path(path)
    elif isinstance(path, Path):
        target = path
    else:
        raise ValueError("path must be a str or pathlib.Path")

    if not target.exists():
        raise FileNotFoundError(f"local quota archive not found: {target}")
    if target.is_file():
        return _from_json(target)
    if target.is_dir():
        found = [target / name for name in ARCHIVE_FILES if (target / name).is_file()]
        if len(found) > 1:
            raise ValueError("ambiguous archive directory; pass a specific JSON file")
        if len(found) == 1:
            return _from_json(found[0])
        if all((target / subdir).is_dir() for subdir, _, _ in schedule.LOCKS.values()):
            books = schedule.read_locked(target)
            return _from_books({name: book["points"] for name, book in books.items()})
        if (target / "data" / "build-orders").is_dir():
            return _from_single_builder(target)
        raise ValueError(f"no supported local quota archive found under: {target}")
    raise ValueError(f"unsupported path type: {target}")
