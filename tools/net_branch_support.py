"""Group-split hygiene and observation-support summary for single-decision studies.

Pure Python 3.11+ standard-library helper. Uses only ``split``, ``group``,
``mode``, and the 12-int observation ``x`` at decision time; extra fields (e.g.
future payoffs) are ignored. Output is descriptive only: never drop samples
based on this summary.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

SPLITS = ("train", "valid", "test")
MODES = ("1v1", "2v2")
DIM = 12


def _parse_row(row: object, idx: int) -> tuple[str, str, str, tuple[int, ...]]:
    label = f"rows[{idx}]"
    if not isinstance(row, Mapping):
        raise ValueError(f"{label} must be a mapping")
    for key in ("split", "group", "mode", "x"):
        if key not in row:
            raise ValueError(f"{label} missing required key {key!r}")
    split, group, mode, x = row["split"], row["group"], row["mode"], row["x"]
    if type(split) is not str or split not in SPLITS:
        raise ValueError(f"{label}.split must be one of {SPLITS}")
    if type(group) is not str or not group.strip():
        raise ValueError(f"{label}.group must be a non-empty str")
    if type(mode) is not str or mode not in MODES:
        raise ValueError(f"{label}.mode must be one of {MODES}")
    if type(x) is not list or len(x) != DIM or any(type(v) is not int or not 0 <= v <= 15 for v in x):
        raise ValueError(f"{label}.x must be a list of {DIM} ints in 0..15")
    return split, group, mode, tuple(x)


def summarize(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, dict[str, object]]]:
    """Check split/group isolation and same-mode ``train`` observation support.

    Requires non-empty ``train`` and rejects any ``group`` appearing in multiple
    splits. Returns ``{split: {mode: stats}}`` for present splits and modes only
    with ``rows``, ``groups``, ``unique_x``, ``seen_in_train_rows``,
    ``outside_train_range_rows`` (``None`` when ``train`` lacks that mode),
    ``min_x``, and ``max_x``. Descriptive only; do not filter samples with it.
    """
    if isinstance(rows, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of row mappings")

    group_split: dict[str, str] = {}
    buckets: dict[str, dict[str, tuple[set[str], list[tuple[int, ...]]]]] = {}
    for idx, raw in enumerate(rows):
        split, group, mode, x_vec = _parse_row(raw, idx)
        prev = group_split.get(group)
        if prev is not None and prev != split:
            raise ValueError(f"group {group!r} leaked across {prev!r} and {split!r}")
        group_split[group] = split
        groups_set, xs = buckets.setdefault(split, {}).setdefault(mode, (set(), []))
        groups_set.add(group)
        xs.append(x_vec)

    train_modes = buckets.get("train")
    if not train_modes:
        raise ValueError("train split must be non-empty")

    train_xs = {m: set(xs) for m, (_, xs) in train_modes.items()}
    train_bounds = {
        m: ([min(c) for c in zip(*xs)], [max(c) for c in zip(*xs)])
        for m, (_, xs) in train_modes.items()
    }

    report: dict[str, dict[str, dict[str, object]]] = {}
    for split in SPLITS:
        if split not in buckets:
            continue
        split_out: dict[str, dict[str, object]] = {}
        for mode in MODES:
            if mode not in buckets[split]:
                continue
            groups_set, xs = buckets[split][mode]
            cols = list(zip(*xs))
            seen_set = train_xs.get(mode)
            if seen_set is None:
                seen_rows, out_rows = 0, None
            else:
                lo, hi = train_bounds[mode]
                seen_rows = sum(1 for x in xs if x in seen_set)
                out_rows = sum(1 for x in xs if any(v < a or v > b for v, a, b in zip(x, lo, hi)))
            split_out[mode] = {
                "rows": len(xs), "groups": len(groups_set), "unique_x": len(set(xs)),
                "seen_in_train_rows": seen_rows, "outside_train_range_rows": out_rows,
                "min_x": [min(c) for c in cols], "max_x": [max(c) for c in cols],
            }
        report[split] = split_out
    return report
