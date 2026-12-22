"""Additive decomposition of simulated-vs-actual economic growth gaps.

Pure offline helper operating on the in-memory ``result`` mapping returned by
``tools.net_colony.result`` (and compatible published records such as
``experiments/teachers/ab-net-069b-colony.json`` or
``experiments/teachers/ab-net-070-colony.json`` ``["result"]``).

Identity (for every checkpoint and every interval delta):
    civilians_gap = created_gap - net_loss_gap

where, using ``sim - actual`` sign convention:
    civilians_gap = sim_civilians - actual_civilians
    created_gap   = sim_created - actual_created
    net_loss      = created - civilians
    net_loss_gap  = sim_net_loss - actual_net_loss

Interpretation boundary:
    ``net_loss`` (and ``net_loss_gap``) is a net accounting residual
    (``created - civilians``), NOT a villager combat-death count. It must not
    be attributed solely to combat: besides enemy kills, it also absorbs
    conversions (gained or lost), non-villager civilian population (such as
    fishing ships, trade carts, or trade cogs), self-deletions, Gaia or other
    non-player losses, and starting-population accounting differences. It can
    therefore be negative, zero, or positive.

Never reads local files, never mutates caller inputs, and never imputes
missing town-center counts (``None`` is preserved).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

MS_PER_MINUTE = 60_000
DIFF_CONVENTION = "sim - actual"
IDENTITY = "civilians_gap = created_gap - net_loss_gap"
NET_LOSS_DEFINITION = "created - civilians"
NET_LOSS_NOTE = (
    "net_loss (created - civilians) and net_loss_gap "
    "(sim_net_loss - actual_net_loss) are net accounting residuals and must "
    "not be attributed solely to combat; they also absorb conversions, "
    "non-villager civilians (such as fishing ships or trade units), "
    "self-deletions, Gaia/non-player losses, and starting-population "
    "accounting differences."
)

_REQUIRED_COUNTS = ("created", "civilians", "military")


@dataclass(frozen=True, slots=True)
class _Point:
    world_ms: int
    created: int
    civilians: int
    military: int
    centers: int | None


def _non_negative_int(value: object, label: str) -> int:
    if type(value) is int:
        if value < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
        return value
    if type(value) is float:
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
        return int(value)
    raise ValueError(f"{label} must be a non-negative integer, got {type(value).__name__}")


def _optional_non_negative_int(value: object, label: str) -> int | None:
    if value is None:
        return None
    return _non_negative_int(value, label)


def _rate_per_min(delta: int, duration_ms: int, label: str) -> float:
    if delta == 0:
        return 0.0
    try:
        rate = (delta * MS_PER_MINUTE) / duration_ms
    except OverflowError as exc:
        raise ValueError(f"non-finite per-minute rate for {label}") from exc
    if not math.isfinite(rate):
        raise ValueError(f"non-finite per-minute rate for {label}")
    return rate


def _mean_abs(values: list[int], label: str) -> float:
    if not values:
        raise ValueError(f"cannot compute MAE for empty series {label}")
    total = sum(abs(v) for v in values)
    try:
        avg = 0.0 if total == 0 else total / len(values)
    except OverflowError as exc:
        raise ValueError(f"non-finite MAE for {label}") from exc
    if not math.isfinite(avg):
        raise ValueError(f"non-finite MAE for {label}")
    return avg


def _normalize_series(series: object, label: str) -> list[_Point]:
    if not isinstance(series, (list, tuple)):
        raise ValueError(f"{label} must be a list or tuple, got {type(series).__name__}")
    if not series:
        raise ValueError(f"{label} must contain at least one checkpoint")

    parsed: list[_Point] = []
    prev_ms: int | None = None
    prev_created: int | None = None

    for idx, raw_point in enumerate(series):
        if not isinstance(raw_point, Mapping):
            raise ValueError(
                f"{label}[{idx}] must be a mapping, got {type(raw_point).__name__}"
            )

        if "world_ms" not in raw_point or raw_point["world_ms"] is None:
            raise ValueError(f"{label}[{idx}] is missing 'world_ms'")
        world_ms = _non_negative_int(raw_point["world_ms"], f"{label}[{idx}]['world_ms']")
        if prev_ms is not None and world_ms <= prev_ms:
            raise ValueError(
                f"{label}[{idx}]['world_ms']={world_ms} must be strictly greater than "
                f"previous world_ms={prev_ms}"
            )
        prev_ms = world_ms

        counts: dict[str, int] = {}
        for field in _REQUIRED_COUNTS:
            if field not in raw_point or raw_point[field] is None:
                raise ValueError(f"{label}[{idx}] is missing {field!r}")
            counts[field] = _non_negative_int(raw_point[field], f"{label}[{idx}][{field!r}]")

        created = counts["created"]
        if prev_created is not None and created < prev_created:
            raise ValueError(
                f"{label}[{idx}]['created'] decreased from {prev_created} to {created} "
                f"at world_ms={world_ms}"
            )
        prev_created = created

        centers = _optional_non_negative_int(
            raw_point.get("centers"), f"{label}[{idx}]['centers']"
        )

        parsed.append(
            _Point(
                world_ms=world_ms,
                created=created,
                civilians=counts["civilians"],
                military=counts["military"],
                centers=centers,
            )
        )

    return parsed


def _point_summary(actual: _Point, sim: _Point) -> dict[str, int | None]:
    act_net_loss = actual.created - actual.civilians
    sim_net_loss = sim.created - sim.civilians

    created_gap = sim.created - actual.created
    net_loss_gap = sim_net_loss - act_net_loss
    civilians_gap = sim.civilians - actual.civilians
    military_gap = sim.military - actual.military

    centers_gap = (
        None
        if (actual.centers is None or sim.centers is None)
        else sim.centers - actual.centers
    )

    return {
        "world_ms": actual.world_ms,
        "actual_created": actual.created,
        "sim_created": sim.created,
        "created_gap": created_gap,
        "actual_civilians": actual.civilians,
        "sim_civilians": sim.civilians,
        "civilians_gap": civilians_gap,
        "actual_net_loss": act_net_loss,
        "sim_net_loss": sim_net_loss,
        "net_loss_gap": net_loss_gap,
        "actual_military": actual.military,
        "sim_military": sim.military,
        "military_gap": military_gap,
        "actual_centers": actual.centers,
        "sim_centers": sim.centers,
        "centers_gap": centers_gap,
    }


def _interval_summary(
    start: dict[str, int | None],
    end: dict[str, int | None],
    label: str,
) -> dict[str, int | float | None]:
    start_ms = int(start["world_ms"])  # type: ignore[arg-type]
    end_ms = int(end["world_ms"])  # type: ignore[arg-type]
    duration_ms = end_ms - start_ms
    try:
        duration_min = duration_ms / MS_PER_MINUTE
    except OverflowError as exc:
        raise ValueError(f"invalid interval duration for {label}: {duration_ms}") from exc
    if not math.isfinite(duration_min) or duration_min <= 0.0:
        raise ValueError(f"invalid interval duration for {label}: {duration_ms}")

    def _int_delta(key: str) -> int:
        return int(end[key]) - int(start[key])  # type: ignore[arg-type]

    act_created_d = _int_delta("actual_created")
    sim_created_d = _int_delta("sim_created")
    created_gap_d = sim_created_d - act_created_d

    act_civ_d = _int_delta("actual_civilians")
    sim_civ_d = _int_delta("sim_civilians")
    civ_gap_d = sim_civ_d - act_civ_d

    act_net_loss_d = _int_delta("actual_net_loss")
    sim_net_loss_d = _int_delta("sim_net_loss")
    net_loss_gap_d = sim_net_loss_d - act_net_loss_d

    act_mil_d = _int_delta("actual_military")
    sim_mil_d = _int_delta("sim_military")
    mil_gap_d = sim_mil_d - act_mil_d

    act_c0, act_c1 = start["actual_centers"], end["actual_centers"]
    sim_c0, sim_c1 = start["sim_centers"], end["sim_centers"]
    act_centers_d = None if (act_c0 is None or act_c1 is None) else act_c1 - act_c0
    sim_centers_d = None if (sim_c0 is None or sim_c1 is None) else sim_c1 - sim_c0
    centers_gap_d = (
        None
        if (act_centers_d is None or sim_centers_d is None)
        else sim_centers_d - act_centers_d
    )

    return {
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": duration_ms,
        "duration_min": duration_min,
        "actual_created_delta": act_created_d,
        "sim_created_delta": sim_created_d,
        "created_gap_delta": created_gap_d,
        "actual_created_per_min": _rate_per_min(act_created_d, duration_ms, f"{label}.actual_created"),
        "sim_created_per_min": _rate_per_min(sim_created_d, duration_ms, f"{label}.sim_created"),
        "created_gap_per_min": _rate_per_min(created_gap_d, duration_ms, f"{label}.created_gap"),
        "actual_civilians_delta": act_civ_d,
        "sim_civilians_delta": sim_civ_d,
        "civilians_gap_delta": civ_gap_d,
        "actual_civilians_per_min": _rate_per_min(act_civ_d, duration_ms, f"{label}.actual_civilians"),
        "sim_civilians_per_min": _rate_per_min(sim_civ_d, duration_ms, f"{label}.sim_civilians"),
        "civilians_gap_per_min": _rate_per_min(civ_gap_d, duration_ms, f"{label}.civilians_gap"),
        "actual_net_loss_delta": act_net_loss_d,
        "sim_net_loss_delta": sim_net_loss_d,
        "net_loss_gap_delta": net_loss_gap_d,
        "actual_net_loss_per_min": _rate_per_min(act_net_loss_d, duration_ms, f"{label}.actual_net_loss"),
        "sim_net_loss_per_min": _rate_per_min(sim_net_loss_d, duration_ms, f"{label}.sim_net_loss"),
        "net_loss_gap_per_min": _rate_per_min(net_loss_gap_d, duration_ms, f"{label}.net_loss_gap"),
        "actual_military_delta": act_mil_d,
        "sim_military_delta": sim_mil_d,
        "military_gap_delta": mil_gap_d,
        "actual_military_per_min": _rate_per_min(act_mil_d, duration_ms, f"{label}.actual_military"),
        "sim_military_per_min": _rate_per_min(sim_mil_d, duration_ms, f"{label}.sim_military"),
        "military_gap_per_min": _rate_per_min(mil_gap_d, duration_ms, f"{label}.military_gap"),
        "actual_centers_start": act_c0,
        "actual_centers_end": act_c1,
        "actual_centers_delta": act_centers_d,
        "sim_centers_start": sim_c0,
        "sim_centers_end": sim_c1,
        "sim_centers_delta": sim_centers_d,
        "centers_gap_delta": centers_gap_d,
    }


def summarize(record: object) -> dict[str, object]:
    """Decompose economic growth gaps for every arm in a ``net_colony.result`` record.

    Compares each arm's ``active`` timeline 1-to-1 against ``active_actual`` using
    the exact additive identity:

        civilians_gap = created_gap - net_loss_gap

    where ``net_loss = created - civilians`` and all gaps follow ``sim - actual``.
    ``net_loss_gap`` is a net accounting residual and must not be interpreted as
    combat deaths alone.

    Reports:
      - ``points``: per-checkpoint decomposition, military gap, and town-center
        counts/gap (``None`` preserved when missing on either side).
      - ``intervals``: consecutive-interval net changes (``*_delta``) and
        per-minute rates (``*_per_min``).
      - ``final``: endpoint decomposition at the final checkpoint.
      - ``span``: overall net change and per-minute rates from the first to the
        final checkpoint (``None`` when only one checkpoint is present).
      - ``mae``: mean absolute error across checkpoints for ``created``,
        ``civilians``, ``net_loss``, ``military``, and ``centers`` (``None`` if
        no checkpoints have town-center counts on both sides).

    Input invariants enforced (raising ``ValueError`` on violation):
      - Non-empty ``active_actual`` and non-empty ``arms`` mapping.
      - Strictly increasing, non-negative integer ``world_ms``.
      - Exact 1-to-1 length and ``world_ms`` alignment between every arm's
        ``active`` series and ``active_actual`` (and ``missing == 0`` if present).
      - Non-negative integer counts (accepting integral floats such as ``1.0``,
        rejecting ``bool``, negatives, non-integers, and non-finite floats).
      - Non-decreasing cumulative ``created`` along every series.
      - Caller inputs are never mutated.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {type(record).__name__}")

    if "active_slot" in record:
        raw_slot = record["active_slot"]
        if type(raw_slot) is not int or not 1 <= raw_slot <= 8:
            raise ValueError(f"active_slot must be an int in 1..8, got {raw_slot!r}")
        active_slot: int | None = raw_slot
    else:
        active_slot = None

    if "active_actual" not in record:
        raise ValueError("record is missing 'active_actual'")
    actual_series = _normalize_series(record["active_actual"], "active_actual")
    actual_times = [p.world_ms for p in actual_series]

    if "arms" not in record:
        raise ValueError("record is missing 'arms'")
    raw_arms = record["arms"]
    if not isinstance(raw_arms, Mapping) or not raw_arms:
        raise ValueError("record['arms'] must be a non-empty mapping")

    arms_out: dict[str, dict[str, object]] = {}
    for arm_name, raw_arm in raw_arms.items():
        if not isinstance(arm_name, str) or not arm_name:
            raise ValueError(f"arm name must be a non-empty str, got {arm_name!r}")
        if not isinstance(raw_arm, Mapping):
            raise ValueError(
                f"arms[{arm_name!r}] must be a mapping, got {type(raw_arm).__name__}"
            )
        if "missing" in raw_arm and raw_arm["missing"] is not None:
            missing_val = _non_negative_int(
                raw_arm["missing"], f"arms[{arm_name!r}]['missing']"
            )
            if missing_val != 0:
                raise ValueError(
                    f"arms[{arm_name!r}] has missing={missing_val}, violating 1-to-1 alignment"
                )
        if "active" not in raw_arm:
            raise ValueError(f"arms[{arm_name!r}] is missing 'active'")

        sim_series = _normalize_series(raw_arm["active"], f"arms[{arm_name!r}]['active']")
        if len(sim_series) != len(actual_series):
            raise ValueError(
                f"arms[{arm_name!r}]['active'] length ({len(sim_series)}) does not match "
                f"active_actual length ({len(actual_series)})"
            )
        sim_times = [p.world_ms for p in sim_series]
        if sim_times != actual_times:
            raise ValueError(
                f"arms[{arm_name!r}]['active'] world_ms sequence {sim_times} does not match "
                f"active_actual world_ms sequence {actual_times}"
            )

        points = [
            _point_summary(act_pt, sim_pt)
            for act_pt, sim_pt in zip(actual_series, sim_series, strict=True)
        ]
        intervals = [
            _interval_summary(p0, p1, f"arms[{arm_name!r}].intervals[{idx}]")
            for idx, (p0, p1) in enumerate(zip(points, points[1:]))
        ]
        span = (
            _interval_summary(points[0], points[-1], f"arms[{arm_name!r}].span")
            if len(points) >= 2
            else None
        )

        created_gaps = [p["created_gap"] for p in points]
        civ_gaps = [p["civilians_gap"] for p in points]
        net_loss_gaps = [p["net_loss_gap"] for p in points]
        mil_gaps = [p["military_gap"] for p in points]
        center_gaps = [p["centers_gap"] for p in points if p["centers_gap"] is not None]

        arms_out[arm_name] = {
            "points": points,
            "intervals": intervals,
            "final": dict(points[-1]),
            "span": span,
            "mae": {
                "created": _mean_abs(created_gaps, f"{arm_name}.created"),
                "civilians": _mean_abs(civ_gaps, f"{arm_name}.civilians"),
                "net_loss": _mean_abs(net_loss_gaps, f"{arm_name}.net_loss"),
                "military": _mean_abs(mil_gaps, f"{arm_name}.military"),
                "centers": (
                    _mean_abs(center_gaps, f"{arm_name}.centers")
                    if center_gaps
                    else None
                ),
            },
            "centers_compared": len(center_gaps),
            "centers_missing": len(points) - len(center_gaps),
        }

    return {
        "active_slot": active_slot,
        "world_ms": list(actual_times),
        "checkpoint_count": len(actual_series),
        "interval_count": len(actual_series) - 1,
        "diff_convention": DIFF_CONVENTION,
        "identity": IDENTITY,
        "net_loss_definition": NET_LOSS_DEFINITION,
        "net_loss_note": NET_LOSS_NOTE,
        "arms": arms_out,
    }
