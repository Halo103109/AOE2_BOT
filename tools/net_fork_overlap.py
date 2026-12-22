"""Describe whether partly observed historical inputs lie within training support.

Pure Python 3.11+ standard-library helper, in-memory only. Historical orders
lack the observations at 0-based indices 9 and 10, so those two dimensions are
never compared and ``None`` is never read as zero. Output is descriptive only:
do not select models or drop samples based on it.
"""

from __future__ import annotations

DIM = 12
MAX = 15
MISSING = (9, 10)
KNOWN = tuple(i for i in range(DIM) if i not in MISSING)


def _is_code(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX


def _known_part(row: object, label: str, *, query: bool) -> tuple[int, ...]:
    """Validate one full row and return its values at ``KNOWN``."""
    if type(row) is not list or len(row) != DIM:
        raise ValueError(f"{label} must be a list of {DIM} values")
    for i, value in enumerate(row):
        if query and i in MISSING:
            if value is not None:
                raise ValueError(f"{label}[{i}] must be None (unobserved)")
        elif not _is_code(value):
            raise ValueError(f"{label}[{i}] must be an int in 0..{MAX}")
    return tuple(row[i] for i in KNOWN)


def summarize(train_x: list[list[int]], queries: list[list[int | None]]) -> list[dict[str, object]]:
    """Compare each query with the training rows on the 10 known dimensions.

    Returns one dict per query, in order:

    - ``outside``: original indices whose value is beyond that column's training
      ``min..max``, ascending.
    - ``unseen``: original indices whose value never occurs in that training
      column, ascending. Superset of ``outside``; the rest are interior holes.
    - ``matches``: training rows equal on all known dimensions, duplicates counted.
    - ``nearest_l1``: smallest Manhattan distance to a training row.
    - ``nearest_mismatches``: smallest count of differing dimensions, minimized
      independently, so it may come from a different row than ``nearest_l1``.

    Raises ``ValueError`` on any malformed shape or value.
    """
    for name, rows in (("train_x", train_x), ("queries", queries)):
        if type(rows) is not list or not rows:
            raise ValueError(f"{name} must be a non-empty list")
    train = [_known_part(row, f"train_x[{i}]", query=False) for i, row in enumerate(train_x)]
    wanted = [_known_part(row, f"queries[{i}]", query=True) for i, row in enumerate(queries)]

    columns = [set(column) for column in zip(*train)]
    bounds = [(min(column), max(column)) for column in columns]

    report: list[dict[str, object]] = []
    for query in wanted:
        gaps = [[abs(a - b) for a, b in zip(query, row)] for row in train]
        mismatches = [sum(gap != 0 for gap in row) for row in gaps]
        report.append({
            "outside": [i for i, v, (lo, hi) in zip(KNOWN, query, bounds) if not lo <= v <= hi],
            "unseen": [i for i, v, seen in zip(KNOWN, query, columns) if v not in seen],
            "matches": mismatches.count(0),
            "nearest_l1": min(map(sum, gaps)),
            "nearest_mismatches": min(mismatches),
        })
    return report
