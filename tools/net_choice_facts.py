"""Quantize PER economy facts for abChoice and audit count anomalies."""

from __future__ import annotations

_CAP = 15
_X_LEN = 12
_RAW_LEN = 15


def _seq(val: object, name: str, size: int) -> list[int] | tuple[int, ...]:
    if not isinstance(val, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple")
    if len(val) != size:
        raise ValueError(f"{name} must have length {size}, got {len(val)}")
    for i, item in enumerate(val):
        if type(item) is not int:
            raise TypeError(f"{name}[{i}] must be an int")
    return val


def _clamp(value: int) -> int:
    if value < 0:
        return 0
    if value > _CAP:
        return _CAP
    return value


def derive(x: object, raw: object) -> dict[str, object]:
    """Derive 12 clamped abChoice inputs and count anomaly checks from (x, raw)."""
    xv = _seq(x, "x", _X_LEN)
    for i, item in enumerate(xv):
        if item < 0 or item > _CAP:
            raise ValueError(f"x[{i}] out of range [0, {_CAP}]: {item}")

    rv = _seq(raw, "raw", _RAW_LEN)
    (
        food,
        wood,
        gold,
        vill_food,
        vill_wood,
        vill_gold,
        vill_total,
        archer_live,
        archer_total,
        skirm_live,
        skirm_total,
        civ_id,
        enemy_scout,
    ) = rv[:13]

    out_x = [
        _clamp(xv[2]),
        _clamp(xv[3]),
        _clamp(xv[6]),
        _clamp(xv[7]),
        _clamp(xv[5]),
        _clamp(enemy_scout),
        _clamp(food // 10),
        _clamp(wood // 10),
        _clamp(gold // 15),
        _clamp(vill_food),
        _clamp(vill_wood),
        _clamp(vill_gold),
    ]
    excess = max(0, vill_food + vill_wood + vill_gold - vill_total)
    archer_gap = archer_total - archer_live
    skirm_gap = skirm_total - skirm_live
    valid = (
        all(v >= 0 for v in rv[:13])
        and civ_id > 0
        and vill_total > 0
        and excess == 0
        and archer_gap >= 0
        and skirm_gap >= 0
        and _clamp(archer_live) == xv[2]
        and _clamp(skirm_live) == xv[3]
    )
    return {
        "x": out_x,
        "excess": excess,
        "archer_gap": archer_gap,
        "skirm_gap": skirm_gap,
        "valid": valid,
    }
