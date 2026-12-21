"""Raw domain-rejection counts for sampled tactical fire frames (kind=4, fort>0).

Counts cover only parsed kind=4 probe samples with fort>0 rather than full-match
proportions; sampling is biased and may overlap with actual calls (kind=2).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tools import net_fire_vector as vec

REASONS = (
    "mode", "n", "majority", "upgrade", "unit",
    "fort", "reach", "crew", "army", "workers", "distance",
)


def _int(rec: Mapping[str, object], key: str) -> int:
    val = rec[key]
    if type(val) is not int:
        raise TypeError(f"{key} must be an int")
    return val


def _reasons(rec: Mapping[str, object]) -> list[str]:
    m, n, maj = _int(rec, "mode"), _int(rec, "n"), _int(rec, "majority")
    u, up = _int(rec, "unit"), _int(rec, "upgrade")
    f, r, c = _int(rec, "fort"), _int(rec, "reach"), _int(rec, "crew")
    a, tot, d = _int(rec, "army"), _int(rec, "total"), _int(rec, "distance")
    return [name for name, bad in (
        ("mode", m not in (0, 1)),
        ("n", not 1 <= n <= 8),
        ("majority", maj != n),
        ("upgrade", up != u),
        ("unit", u not in vec.UNITS),
        ("fort", f not in vec.REACH),
        ("reach", f in vec.REACH and r != vec.REACH[f]),
        ("crew", c not in (0, 1)),
        ("army", not 0 <= a <= 4),
        ("workers", not 0 <= tot - a <= 6),
        ("distance", not r - 250 <= d <= r + 500),
    ) if bad]


def summarize(records: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Return raw first/overlap rejection counts over kind=4, fort>0 frames.

    Sampling is biased and may duplicate actual tactical fire calls.
    """
    if isinstance(records, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError("records must be an iterable of frame mappings")
    sampled = eligible = 0
    first, overlap = dict.fromkeys(REASONS, 0), dict.fromkeys(REASONS, 0)
    for rec in records:
        if not isinstance(rec, Mapping):
            raise TypeError("each record must be a mapping")
        if _int(rec, "kind") != 4 or _int(rec, "fort") <= 0:
            continue
        sampled += 1
        bad = _reasons(rec)
        if not bad:
            eligible += 1
        else:
            first[bad[0]] += 1
            for name in bad:
                overlap[name] += 1
    return {"sampled": sampled, "eligible": eligible, "first": first, "overlap": overlap}
