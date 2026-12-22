"""Segment-by-segment economic growth audit for short real-match snapshots.

Pure standard-library offline helper operating on two or more observed
checkpoints (each with ``world_ms`` and ``players``), such as early-ending
matches like ``experiments/teachers/ab-net-071-arabia-01.json`` (3 checkpoints)
and full-length matches like ``experiments/teachers/ab-net-070-arabia-01.json``
(4 checkpoints).

Design boundaries:
  - Never fabricates or extrapolates unreached checkpoints (e.g. a 4th
    checkpoint in a match that ended early).
  - Audits each observed seat independently as post-match diagnostics only;
    opponent seat measurements must never be used as training inputs.
  - Distinguishes cumulative flow counters (monotonic non-decreasing per seat)
    from point-in-time population stocks (which may rise or fall).
  - Never mutates caller inputs and never imputes missing values.
  - Reports ``idle_seconds_per_100_villager_seconds_est`` explicitly as an
    endpoint-mean approximation, and explicitly reports missingness (``None``
    with ``idle_rate_missing_reason='zero_denominator'``) whenever the
    estimated villager-seconds denominator is zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

SCHEMA = "aoe2.net.growth_short.v1"
MS_PER_SECOND = 1_000
MS_PER_MINUTE = 60_000

CUMULATIVE_FIELDS = (
    "food_total",
    "wood_total",
    "gold_total",
    "stone_total",
    "villagers_created",
    "villager_idle_seconds",
)
STOCK_FIELDS = (
    "civilian_population",
    "military_population",
)

_RESOURCE_SPECS = (
    ("food", "food_total"),
    ("wood", "wood_total"),
    ("gold", "gold_total"),
    ("stone", "stone_total"),
)
_CUMULATIVE_FLOAT_FIELDS = (
    "food_total",
    "wood_total",
    "gold_total",
    "stone_total",
    "villager_idle_seconds",
)
_AGES = (0, 1, 2, 3)

_CHECKPOINT_IDENTITY_KEYS = (
    "kind",
    "build",
    "match_id",
    "game_id",
    "run_id",
    "seed",
    "map",
    "source",
)
_PLAYER_IDENTITY_KEYS = ("ai", "civilization", "civ", "team")

IDLE_RATE_METHOD_INTERVAL = "endpoint_mean_approximation"
IDLE_RATE_METHOD_SPAN_PIECEWISE = "piecewise_endpoint_mean_approximation"

NOTES = {
    "no_extrapolation": (
        "Only observed checkpoints are audited; unreached future checkpoints "
        "(such as a 4th snapshot in an early-ending match) are never fabricated "
        "or extrapolated."
    ),
    "diagnostic_only": (
        "Per-seat metrics are post-match diagnostics only; opponent seat data "
        "must never be used as policy training inputs."
    ),
    "villager_loss_lower_bound": (
        "Defined as max(0, villagers_created_delta - civilian_population_net_delta), "
        "reported alongside the signed residual "
        "(villagers_created_delta - civilian_population_net_delta). Assuming no net "
        "loss of non-villager civilians (such as fishing ships or trade units), this "
        "is an interpretable lower bound on villager losses; actual losses can be "
        "higher if conversions or non-villager civilians were gained. It does not "
        "separate combat deaths, Gaia losses, self-deletions, conversions lost, or "
        "non-villager civilian losses."
    ),
    "idle_rate_estimate": (
        "idle_seconds_per_100_villager_seconds_est is an estimate only, not an exact "
        "continuous integral: villager-seconds are approximated from the endpoint "
        "mean of civilian_population over each interval (and piecewise trapezoidal "
        "sum across multi-interval spans), so mid-interval population swings and "
        "non-villager civilians are not separated. A zero denominator is reported as "
        "None with idle_rate_missing_reason='zero_denominator'."
    ),
}


@dataclass(frozen=True, slots=True)
class _PlayerPoint:
    age: int | None
    food_total: float | None
    wood_total: float | None
    gold_total: float | None
    stone_total: float | None
    villagers_created: int | None
    villager_idle_seconds: float | None
    civilian_population: int | None
    military_population: int | None


def _strict_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    return value


def _non_negative_int(value: object, label: str) -> int:
    if type(value) is int:
        if value < 0:
            raise ValueError(f"{label} must be non-negative, got {value!r}")
        return value
    if type(value) is float:
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
        return int(value)
    raise ValueError(
        f"{label} must be a non-negative integer, got {type(value).__name__}"
    )


def _non_negative_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{label} must be a finite non-negative number, got {type(value).__name__}"
        )
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{label} must be a finite non-negative number, got {value!r}"
        )
    return 0.0 if value == 0 else float(value)


def _same_identity(expected: tuple[bool, object], current: tuple[bool, object]) -> bool:
    exp_present, exp_val = expected
    cur_present, cur_val = current
    if exp_present != cur_present:
        return False
    if not exp_present:
        return True
    return type(exp_val) is type(cur_val) and exp_val == cur_val


def _clean_float(value: float, label: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"non-finite value for {label}: {value!r}")
    return 0.0 if value == 0.0 else float(value)


def _rate_per_min(delta: int | float, duration_ms: int, label: str) -> float:
    if delta == 0:
        return 0.0
    try:
        rate = (delta * MS_PER_MINUTE) / duration_ms
    except OverflowError as exc:
        raise ValueError(f"non-finite per-minute rate for {label}") from exc
    return _clean_float(rate, label)


def _float_delta(v0: float | None, v1: float | None, label: str) -> float | None:
    if v0 is None or v1 is None:
        return None
    delta = v1 - v0
    return _clean_float(delta, label)


def _int_delta(v0: int | None, v1: int | None) -> int | None:
    if v0 is None or v1 is None:
        return None
    return v1 - v0


def _idle_rate(
    delta_idle_s: float | None,
    villager_seconds_est: float | None,
    label: str,
) -> tuple[float | None, str | None]:
    if villager_seconds_est is None:
        return None, "missing_input"
    if villager_seconds_est == 0.0:
        if delta_idle_s is None:
            return None, "missing_input_and_zero_denominator"
        return None, "zero_denominator"
    if delta_idle_s is None:
        return None, "missing_input"
    if delta_idle_s == 0.0:
        return 0.0, None
    try:
        rate = (delta_idle_s * 100.0) / villager_seconds_est
    except OverflowError as exc:
        raise ValueError(f"non-finite idle rate for {label}") from exc
    return _clean_float(rate, label), None


def _normalize_checkpoints(
    checkpoints: object,
) -> tuple[list[int], list[int], list[tuple[int, dict[int, _PlayerPoint]]]]:
    if not isinstance(checkpoints, (list, tuple)):
        raise ValueError(
            f"checkpoints must be a list or tuple, got {type(checkpoints).__name__}"
        )
    if len(checkpoints) < 2:
        raise ValueError(
            f"checkpoints must contain at least 2 snapshots, got {len(checkpoints)}"
        )

    world_times: list[int] = []
    expected_slots: tuple[int, ...] | None = None
    expected_cp_identity: dict[str, tuple[bool, object]] | None = None
    expected_player_identity: dict[int, dict[str, tuple[bool, object]]] = {}
    last_cumulative: dict[int, dict[str, int | float]] = {}
    normalized: list[tuple[int, dict[int, _PlayerPoint]]] = []

    for idx, cp in enumerate(checkpoints):
        if not isinstance(cp, Mapping):
            raise ValueError(
                f"checkpoints[{idx}] must be a mapping, got {type(cp).__name__}"
            )

        if "replay_used" in cp and cp["replay_used"] is not None:
            if type(cp["replay_used"]) is not bool:
                raise ValueError(
                    f"checkpoints[{idx}]['replay_used'] must be bool, "
                    f"got {type(cp['replay_used']).__name__}"
                )
            if cp["replay_used"]:
                raise ValueError(f"checkpoints[{idx}] uses replay data, which is forbidden")

        if "kind" in cp and isinstance(cp["kind"], str) and cp["kind"].strip().lower() == "replay":
            raise ValueError(f"checkpoints[{idx}] kind='replay' is forbidden")

        if "world_ms" not in cp or cp["world_ms"] is None:
            raise ValueError(f"checkpoints[{idx}] is missing 'world_ms'")
        world_ms = _strict_int(cp["world_ms"], f"checkpoints[{idx}]['world_ms']")
        if world_ms < 0:
            raise ValueError(
                f"checkpoints[{idx}]['world_ms'] must be non-negative, got {world_ms}"
            )
        if world_times and world_ms <= world_times[-1]:
            raise ValueError(
                f"checkpoints[{idx}]['world_ms']={world_ms} must be strictly greater "
                f"than previous world_ms={world_times[-1]}"
            )
        world_times.append(world_ms)

        cp_identity = {k: (k in cp, cp.get(k)) for k in _CHECKPOINT_IDENTITY_KEYS}
        if expected_cp_identity is None:
            expected_cp_identity = cp_identity
        else:
            for key in _CHECKPOINT_IDENTITY_KEYS:
                if not _same_identity(expected_cp_identity[key], cp_identity[key]):
                    raise ValueError(
                        f"checkpoints[{idx}] metadata {key!r} changed across snapshots "
                        f"(possible cross-match contamination)"
                    )

        if "players" not in cp or cp["players"] is None:
            raise ValueError(f"checkpoints[{idx}] is missing 'players'")
        players = cp["players"]
        if not isinstance(players, (list, tuple)):
            raise ValueError(
                f"checkpoints[{idx}]['players'] must be a list or tuple, "
                f"got {type(players).__name__}"
            )
        if not players:
            raise ValueError(f"checkpoints[{idx}]['players'] must not be empty")

        by_slot: dict[int, _PlayerPoint] = {}
        for p_idx, player in enumerate(players):
            p_label = f"checkpoints[{idx}]['players'][{p_idx}]"
            if not isinstance(player, Mapping):
                raise ValueError(
                    f"{p_label} must be a mapping, got {type(player).__name__}"
                )
            if "slot" not in player or player["slot"] is None:
                raise ValueError(f"{p_label} is missing 'slot'")
            slot = _strict_int(player["slot"], f"{p_label}['slot']")
            if slot < 1:
                raise ValueError(f"{p_label}['slot'] must be >= 1, got {slot}")
            if slot in by_slot:
                raise ValueError(f"checkpoints[{idx}] has duplicate slot {slot}")

            p_identity = {k: (k in player, player.get(k)) for k in _PLAYER_IDENTITY_KEYS}
            if slot not in expected_player_identity:
                expected_player_identity[slot] = p_identity
            else:
                for key in _PLAYER_IDENTITY_KEYS:
                    if not _same_identity(expected_player_identity[slot][key], p_identity[key]):
                        raise ValueError(
                            f"checkpoints[{idx}] slot {slot} metadata {key!r} changed "
                            f"across snapshots (possible cross-match or seat swap)"
                        )

            slot_last = last_cumulative.setdefault(slot, {})

            raw_age = player.get("age")
            if raw_age is None:
                age: int | None = None
            else:
                age = _non_negative_int(raw_age, f"{p_label}['age']")
                if age not in _AGES:
                    raise ValueError(f"{p_label}['age'] must be in {_AGES}, got {age!r}")
                prev_age = slot_last.get("age")
                if prev_age is not None and age < prev_age:
                    raise ValueError(
                        f"checkpoints[{idx}] slot {slot} age decreased from "
                        f"{prev_age} to {age} at world_ms={world_ms}"
                    )
                slot_last["age"] = age

            cum_floats: dict[str, float | None] = {}
            for field in _CUMULATIVE_FLOAT_FIELDS:
                raw_val = player.get(field)
                if raw_val is None:
                    cum_floats[field] = None
                else:
                    val = _non_negative_float(raw_val, f"{p_label}[{field!r}]")
                    prev_val = slot_last.get(field)
                    if prev_val is not None and val < prev_val:
                        raise ValueError(
                            f"checkpoints[{idx}] slot {slot} cumulative {field!r} "
                            f"decreased from {prev_val} to {val} at world_ms={world_ms}"
                        )
                    slot_last[field] = val
                    cum_floats[field] = val

            raw_created = player.get("villagers_created")
            if raw_created is None:
                villagers_created: int | None = None
            else:
                villagers_created = _non_negative_int(
                    raw_created, f"{p_label}['villagers_created']"
                )
                prev_created = slot_last.get("villagers_created")
                if prev_created is not None and villagers_created < prev_created:
                    raise ValueError(
                        f"checkpoints[{idx}] slot {slot} cumulative 'villagers_created' "
                        f"decreased from {prev_created} to {villagers_created} "
                        f"at world_ms={world_ms}"
                    )
                slot_last["villagers_created"] = villagers_created

            raw_civ = player.get("civilian_population")
            civilian_population = (
                None
                if raw_civ is None
                else _non_negative_int(raw_civ, f"{p_label}['civilian_population']")
            )

            raw_mil = player.get("military_population")
            military_population = (
                None
                if raw_mil is None
                else _non_negative_int(raw_mil, f"{p_label}['military_population']")
            )

            by_slot[slot] = _PlayerPoint(
                age=age,
                food_total=cum_floats["food_total"],
                wood_total=cum_floats["wood_total"],
                gold_total=cum_floats["gold_total"],
                stone_total=cum_floats["stone_total"],
                villagers_created=villagers_created,
                villager_idle_seconds=cum_floats["villager_idle_seconds"],
                civilian_population=civilian_population,
                military_population=military_population,
            )

        slots_sorted = tuple(sorted(by_slot))
        if expected_slots is None:
            expected_slots = slots_sorted
        elif slots_sorted != expected_slots:
            raise ValueError(
                f"checkpoints[{idx}] slot set mismatch: expected {list(expected_slots)}, "
                f"got {list(slots_sorted)}"
            )

        normalized.append((world_ms, by_slot))

    assert expected_slots is not None
    return world_times, list(expected_slots), normalized


def _segment_summary(
    t0: int,
    t1: int,
    p0: _PlayerPoint,
    p1: _PlayerPoint,
    *,
    label: str,
    villager_seconds_est: float | None,
    civilian_mean: float | None,
    idle_rate_method: str,
) -> dict[str, object]:
    duration_ms = t1 - t0
    try:
        duration_s = duration_ms / MS_PER_SECOND
        duration_min = duration_ms / MS_PER_MINUTE
    except OverflowError as exc:
        raise ValueError(f"invalid interval duration for {label}: {duration_ms}") from exc
    if not (math.isfinite(duration_s) and math.isfinite(duration_min) and duration_ms > 0):
        raise ValueError(f"invalid interval duration for {label}: {duration_ms}")

    cross_age = (
        None
        if (p0.age is None or p1.age is None)
        else (p1.age > p0.age)
    )

    created_delta = _int_delta(p0.villagers_created, p1.villagers_created)
    created_per_min = (
        None
        if created_delta is None
        else _rate_per_min(created_delta, duration_ms, f"{label}.villagers_created_per_min")
    )

    out: dict[str, object] = {
        "start_ms": t0,
        "end_ms": t1,
        "duration_ms": duration_ms,
        "duration_s": _clean_float(duration_s, f"{label}.duration_s"),
        "duration_min": _clean_float(duration_min, f"{label}.duration_min"),
        "age_start": p0.age,
        "age_end": p1.age,
        "cross_age": cross_age,
        "villagers_created_delta": created_delta,
        "villagers_created_per_min": created_per_min,
    }

    resource_deltas: list[float] = []
    for name, field in _RESOURCE_SPECS:
        delta = _float_delta(
            getattr(p0, field), getattr(p1, field), f"{label}.{name}_delta"
        )
        out[f"{name}_delta"] = delta
        out[f"{name}_per_min"] = (
            None
            if delta is None
            else _rate_per_min(delta, duration_ms, f"{label}.{name}_per_min")
        )
        if delta is not None:
            resource_deltas.append(delta)

    if len(resource_deltas) == len(_RESOURCE_SPECS):
        total_res_delta = _clean_float(
            sum(resource_deltas), f"{label}.resources_total_delta"
        )
        total_res_per_min = _rate_per_min(
            total_res_delta, duration_ms, f"{label}.resources_total_per_min"
        )
    else:
        total_res_delta = None
        total_res_per_min = None
    out["resources_total_delta"] = total_res_delta
    out["resources_total_per_min"] = total_res_per_min

    civ_net_delta = _int_delta(p0.civilian_population, p1.civilian_population)
    civ_net_per_min = (
        None
        if civ_net_delta is None
        else _rate_per_min(
            civ_net_delta, duration_ms, f"{label}.civilian_population_net_per_min"
        )
    )
    mil_net_delta = _int_delta(p0.military_population, p1.military_population)
    mil_net_per_min = (
        None
        if mil_net_delta is None
        else _rate_per_min(
            mil_net_delta, duration_ms, f"{label}.military_population_net_per_min"
        )
    )

    if created_delta is None or civ_net_delta is None:
        loss_residual: int | None = None
        loss_lower_bound: int | None = None
        loss_lower_bound_per_min: float | None = None
    else:
        loss_residual = created_delta - civ_net_delta
        loss_lower_bound = max(0, loss_residual)
        loss_lower_bound_per_min = _rate_per_min(
            loss_lower_bound, duration_ms, f"{label}.villager_loss_lower_bound_per_min"
        )

    idle_delta = _float_delta(
        p0.villager_idle_seconds,
        p1.villager_idle_seconds,
        f"{label}.villager_idle_seconds_delta",
    )
    idle_rate_est, idle_missing_reason = _idle_rate(
        idle_delta,
        villager_seconds_est,
        f"{label}.idle_seconds_per_100_villager_seconds_est",
    )

    out.update(
        {
            "civilian_population_start": p0.civilian_population,
            "civilian_population_end": p1.civilian_population,
            "civilian_population_net_delta": civ_net_delta,
            "civilian_population_net_per_min": civ_net_per_min,
            "military_population_start": p0.military_population,
            "military_population_end": p1.military_population,
            "military_population_net_delta": mil_net_delta,
            "military_population_net_per_min": mil_net_per_min,
            "villager_loss_residual": loss_residual,
            "villager_loss_lower_bound": loss_lower_bound,
            "villager_loss_lower_bound_per_min": loss_lower_bound_per_min,
            "villager_idle_seconds_delta": idle_delta,
            "civilian_population_endpoint_mean": civilian_mean,
            "villager_seconds_est": villager_seconds_est,
            "idle_seconds_per_100_villager_seconds_est": idle_rate_est,
            "idle_rate_is_estimate": True,
            "idle_rate_method": idle_rate_method,
            "idle_rate_missing_reason": idle_missing_reason,
        }
    )
    return out


def summarize(checkpoints: object) -> dict[str, object]:
    """Audit per-seat, adjacent-interval economic growth for 2+ real checkpoints.

    Accepts any sequence of two or more checkpoint mappings containing
    ``world_ms`` and ``players`` (including early-ending matches with 2 or 3
    snapshots such as ``ab-net-071-arabia-01.json`` as well as 4+ snapshot
    matches such as ``ab-net-070-arabia-01.json``).

    Returns a JSON-serializable dictionary organized by seat (``seats`` sorted
    by ascending ``slot``), where each seat contains its adjacent ``intervals``
    and its observed first-to-last ``span``. Never fabricates unreached
    checkpoints and never mixes opponent data as training input.

    Invariants enforced (raising ``ValueError`` on violation):
      - At least 2 checkpoints, strictly increasing non-negative int ``world_ms``.
      - Non-empty ``players`` with unique positive integer ``slot`` values;
        slots may be non-contiguous or interleaved across snapshots, but the
        set of slots must be identical across all checkpoints.
      - Non-negative finite values for cumulative counters (``food_total``,
        ``wood_total``, ``gold_total``, ``stone_total``, ``villagers_created``,
        ``villager_idle_seconds``) and point-in-time population stocks
        (``civilian_population``, ``military_population``); ``bool`` values are
        rejected.
      - Cumulative counters (and optional ``age``) must be monotonic
        non-decreasing per seat; point-in-time stocks may rise or fall.
      - Missing metric fields are preserved as ``None`` without imputation.
      - A zero villager-seconds denominator yields ``None`` for
        ``idle_seconds_per_100_villager_seconds_est`` with
        ``idle_rate_missing_reason='zero_denominator'``.
    """
    world_times, slots, normalized = _normalize_checkpoints(checkpoints)

    seats_out: list[dict[str, object]] = []
    for slot in slots:
        intervals: list[dict[str, object]] = []
        interval_vil_secs: list[float | None] = []

        for idx, ((t0, m0), (t1, m1)) in enumerate(zip(normalized, normalized[1:])):
            p0, p1 = m0[slot], m1[slot]
            duration_ms = t1 - t0
            if p0.civilian_population is None or p1.civilian_population is None:
                civ_mean: float | None = None
                vil_sec_est: float | None = None
            else:
                civ_sum = p0.civilian_population + p1.civilian_population
                civ_mean = _clean_float(
                    civ_sum / 2.0,
                    f"slot[{slot}].intervals[{idx}].civilian_population_endpoint_mean",
                )
                try:
                    vil_sec_raw = (civ_sum * duration_ms) / (2 * MS_PER_SECOND)
                except OverflowError as exc:
                    raise ValueError(
                        f"non-finite villager_seconds_est for slot {slot} interval {idx}"
                    ) from exc
                vil_sec_est = _clean_float(
                    vil_sec_raw,
                    f"slot[{slot}].intervals[{idx}].villager_seconds_est",
                )
            interval_vil_secs.append(vil_sec_est)

            seg = _segment_summary(
                t0,
                t1,
                p0,
                p1,
                label=f"slot[{slot}].intervals[{idx}]",
                villager_seconds_est=vil_sec_est,
                civilian_mean=civ_mean,
                idle_rate_method=IDLE_RATE_METHOD_INTERVAL,
            )
            seg["index"] = idx
            intervals.append(seg)

        first_t, first_m = normalized[0]
        last_t, last_m = normalized[-1]
        span_duration_ms = last_t - first_t
        if all(v is not None for v in interval_vil_secs):
            span_vil_sec_est: float | None = _clean_float(
                sum(v for v in interval_vil_secs if v is not None),
                f"slot[{slot}].span.villager_seconds_est",
            )
            try:
                span_civ_mean: float | None = _clean_float(
                    (span_vil_sec_est * MS_PER_SECOND) / span_duration_ms,
                    f"slot[{slot}].span.civilian_population_endpoint_mean",
                )
            except OverflowError as exc:
                raise ValueError(
                    f"non-finite span civilian_population_endpoint_mean for slot {slot}"
                ) from exc
        else:
            span_vil_sec_est = None
            span_civ_mean = None

        span_method = (
            IDLE_RATE_METHOD_INTERVAL
            if len(intervals) == 1
            else IDLE_RATE_METHOD_SPAN_PIECEWISE
        )
        span = _segment_summary(
            first_t,
            last_t,
            first_m[slot],
            last_m[slot],
            label=f"slot[{slot}].span",
            villager_seconds_est=span_vil_sec_est,
            civilian_mean=span_civ_mean,
            idle_rate_method=span_method,
        )

        seats_out.append(
            {
                "slot": slot,
                "intervals": intervals,
                "span": span,
            }
        )

    return {
        "schema": SCHEMA,
        "world_ms": list(world_times),
        "slots": list(slots),
        "checkpoint_count": len(world_times),
        "interval_count": len(world_times) - 1,
        "extrapolated_checkpoints": 0,
        "field_kinds": {
            "cumulative": list(CUMULATIVE_FIELDS),
            "stock": list(STOCK_FIELDS),
        },
        "notes": dict(NOTES),
        "seats": seats_out,
    }
