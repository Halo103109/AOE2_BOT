"""Compute per-game-minute checkpoint tempo and strict real-vs-sim deltas.

Pure offline helpers for integrating real-match aggregate checkpoints with
simulator calibration checkpoints. Never reads raw game files or replays,
never writes calibration outputs, and never imputes, interpolates, or smooths
missing values.
"""
from collections.abc import Mapping
import math

MS_PER_MINUTE = 60_000

# (output_rate_key, checkpoint_player_field, integer_only, cumulative)
_METRIC_SPECS = (
    ("food_per_min", "food_total", False, True),
    ("wood_per_min", "wood_total", False, True),
    ("gold_per_min", "gold_total", False, True),
    ("stone_per_min", "stone_total", False, True),
    ("villagers_created_per_min", "villagers_created", True, True),
    ("military_population_net_per_min", "military_population", False, False),
    ("kills_per_min", "kills_vs_players", True, True),
    ("losses_per_min", "lost_to_players", True, True),
)

RATE_METRICS = tuple(spec[0] for spec in _METRIC_SPECS)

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
_REAL_SOURCES = frozenset({"real", "native", "live"})
_SIM_SOURCES = frozenset({"sim", "simulator", "simulated"})


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_non_negative_number(value, field: str, *, integer_only: bool):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    if integer_only:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{field} must be an integer count, got {value!r}")
        return int(value)
    return 0.0 if value == 0 else float(value)


def _validate_age(value) -> int:
    age = _validate_non_negative_number(value, "age", integer_only=True)
    if age not in _AGES:
        raise ValueError(f"age must be in {_AGES}, got {age!r}")
    return age


def _same_identity(expected: tuple[bool, object], current: tuple[bool, object]) -> bool:
    exp_present, exp_val = expected
    cur_present, cur_val = current
    if exp_present != cur_present:
        return False
    if not exp_present:
        return True
    return type(exp_val) is type(cur_val) and exp_val == cur_val


def _normalize_checkpoints(checkpoints, *, label: str = "checkpoints"):
    if not isinstance(checkpoints, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple, got {type(checkpoints).__name__}")
    if len(checkpoints) < 2:
        raise ValueError(f"{label} must contain at least 2 checkpoints, got {len(checkpoints)}")

    world_times: list[int] = []
    expected_slots: tuple[int, ...] | None = None
    expected_cp_identity: dict[str, tuple[bool, object]] | None = None
    expected_player_identity: dict[int, dict[str, tuple[bool, object]]] = {}
    last_cumulative: dict[int, dict[str, int | float]] = {}
    normalized: list[tuple[int, dict[int, dict[str, int | float | None]]]] = []

    for idx, cp in enumerate(checkpoints):
        if not isinstance(cp, Mapping):
            raise TypeError(f"{label}[{idx}] must be a mapping, got {type(cp).__name__}")

        if "replay_used" in cp and cp["replay_used"] is not None:
            if not isinstance(cp["replay_used"], bool):
                raise TypeError(
                    f"{label}[{idx}]['replay_used'] must be bool, "
                    f"got {type(cp['replay_used']).__name__}"
                )
            if cp["replay_used"]:
                raise ValueError(f"{label}[{idx}] uses replay data, which is forbidden")

        if "world_ms" not in cp or cp["world_ms"] is None:
            raise ValueError(f"{label}[{idx}] is missing 'world_ms'")
        world_ms = cp["world_ms"]
        if not _is_strict_int(world_ms):
            raise TypeError(
                f"{label}[{idx}]['world_ms'] must be int, got {type(world_ms).__name__}"
            )
        if world_ms < 0:
            raise ValueError(f"{label}[{idx}]['world_ms'] must be non-negative, got {world_ms}")
        if world_times and world_ms <= world_times[-1]:
            raise ValueError(
                f"{label}[{idx}]['world_ms']={world_ms} is not strictly greater than "
                f"previous world_ms={world_times[-1]}"
            )
        world_times.append(world_ms)

        if "source" in cp and cp["source"] is not None:
            if not isinstance(cp["source"], str):
                raise TypeError(
                    f"{label}[{idx}]['source'] must be str, got {type(cp['source']).__name__}"
                )
            if not cp["source"].strip():
                raise ValueError(f"{label}[{idx}]['source'] must be non-empty")

        if "kind" in cp and isinstance(cp["kind"], str) and cp["kind"].strip().lower() == "replay":
            raise ValueError(f"{label}[{idx}] kind='replay' is forbidden")

        cp_identity = {k: (k in cp, cp.get(k)) for k in _CHECKPOINT_IDENTITY_KEYS}
        if expected_cp_identity is None:
            expected_cp_identity = cp_identity
        else:
            for key in _CHECKPOINT_IDENTITY_KEYS:
                if not _same_identity(expected_cp_identity[key], cp_identity[key]):
                    raise ValueError(
                        f"{label}[{idx}] metadata {key!r} changed across checkpoints "
                        f"(possible cross-match contamination)"
                    )

        if "players" not in cp or cp["players"] is None:
            raise ValueError(f"{label}[{idx}] is missing 'players'")
        players = cp["players"]
        if not isinstance(players, (list, tuple)):
            raise TypeError(
                f"{label}[{idx}]['players'] must be a list or tuple, "
                f"got {type(players).__name__}"
            )
        if not players:
            raise ValueError(f"{label}[{idx}]['players'] must not be empty")

        by_slot: dict[int, dict[str, int | float | None]] = {}
        for p_idx, player in enumerate(players):
            if not isinstance(player, Mapping):
                raise TypeError(
                    f"{label}[{idx}]['players'][{p_idx}] must be a mapping, "
                    f"got {type(player).__name__}"
                )
            if "slot" not in player or player["slot"] is None:
                raise ValueError(f"{label}[{idx}]['players'][{p_idx}] is missing 'slot'")
            slot = player["slot"]
            if not _is_strict_int(slot):
                raise TypeError(
                    f"{label}[{idx}]['players'][{p_idx}]['slot'] must be int, "
                    f"got {type(slot).__name__}"
                )
            if slot < 1:
                raise ValueError(
                    f"{label}[{idx}]['players'][{p_idx}]['slot'] must be >= 1, got {slot}"
                )
            if slot in by_slot:
                raise ValueError(f"{label}[{idx}] has duplicate slot {slot}")

            p_identity = {k: (k in player, player.get(k)) for k in _PLAYER_IDENTITY_KEYS}
            if slot not in expected_player_identity:
                expected_player_identity[slot] = p_identity
            else:
                for key in _PLAYER_IDENTITY_KEYS:
                    if not _same_identity(expected_player_identity[slot][key], p_identity[key]):
                        raise ValueError(
                            f"{label}[{idx}] slot {slot} metadata {key!r} changed across "
                            f"checkpoints (possible cross-match or seat swap)"
                        )

            parsed: dict[str, int | float | None] = {}
            slot_last = last_cumulative.setdefault(slot, {})

            raw_age = player.get("age")
            if raw_age is None:
                parsed["age"] = None
            else:
                age = _validate_age(raw_age)
                prev_age = slot_last.get("age")
                if prev_age is not None and age < prev_age:
                    raise ValueError(
                        f"{label}[{idx}] slot {slot} age decreased from {prev_age} to {age} "
                        f"at world_ms={world_ms} (possible cross-match)"
                    )
                slot_last["age"] = age
                parsed["age"] = age

            for _, field, integer_only, cumulative in _METRIC_SPECS:
                raw_val = player.get(field)
                if raw_val is None:
                    parsed[field] = None
                    continue
                val = _validate_non_negative_number(raw_val, field, integer_only=integer_only)
                if cumulative:
                    prev_val = slot_last.get(field)
                    if prev_val is not None and val < prev_val:
                        raise ValueError(
                            f"{label}[{idx}] slot {slot} cumulative counter {field!r} decreased "
                            f"from {prev_val} to {val} at world_ms={world_ms} "
                            f"(possible cross-match)"
                        )
                    slot_last[field] = val
                parsed[field] = val

            by_slot[slot] = parsed

        slots_sorted = tuple(sorted(by_slot))
        if expected_slots is None:
            expected_slots = slots_sorted
        elif slots_sorted != expected_slots:
            raise ValueError(
                f"{label}[{idx}] slot set mismatch: expected {list(expected_slots)}, "
                f"got {list(slots_sorted)}"
            )

        normalized.append((world_ms, by_slot))

    source_tag = checkpoints[0].get("source")
    return world_times, list(expected_slots), normalized, source_tag


def _compute_tempo(world_times, slots, normalized):
    intervals = []
    for (t0, p0_map), (t1, p1_map) in zip(normalized, normalized[1:]):
        duration_ms = t1 - t0
        duration_min = duration_ms / MS_PER_MINUTE
        player_rows = []
        for slot in slots:
            a, b = p0_map[slot], p1_map[slot]
            age_start, age_end = a["age"], b["age"]
            if age_start is None or age_end is None:
                cross_age = None
            else:
                cross_age = age_end > age_start

            row: dict[str, object] = {
                "slot": slot,
                "age_start": age_start,
                "age_end": age_end,
                "cross_age": cross_age,
            }
            for rate_key, field, _, _ in _METRIC_SPECS:
                v0, v1 = a[field], b[field]
                if v0 is None or v1 is None:
                    row[rate_key] = None
                else:
                    delta = v1 - v0
                    rate = 0.0 if delta == 0 else (delta / duration_min)
                    if not math.isfinite(rate):
                        raise ValueError(
                            f"non-finite rate for slot {slot} {rate_key} "
                            f"over [{t0}, {t1}]"
                        )
                    row[rate_key] = rate
            player_rows.append(row)

        cross_age_slots = [r["slot"] for r in player_rows if r["cross_age"] is True]
        if cross_age_slots:
            interval_cross_age = True
        elif any(r["cross_age"] is None for r in player_rows):
            interval_cross_age = None
        else:
            interval_cross_age = False

        intervals.append(
            {
                "start_ms": t0,
                "end_ms": t1,
                "duration_ms": duration_ms,
                "duration_min": duration_min,
                "cross_age": interval_cross_age,
                "cross_age_slots": cross_age_slots,
                "players": player_rows,
            }
        )

    return {
        "world_ms": list(world_times),
        "slots": list(slots),
        "metrics": list(RATE_METRICS),
        "intervals": intervals,
    }


def tempo(checkpoints):
    """Return per-game-minute rates aligned by world_ms and slot across adjacent checkpoints.

    Metrics per slot and interval:
      - food_per_min, wood_per_min, gold_per_min, stone_per_min (from *_total)
      - villagers_created_per_min (strictly from villagers_created, never civilian_population)
      - military_population_net_per_min (net stock change from military_population, not production)
      - kills_per_min, losses_per_min (from kills_vs_players, lost_to_players)

    Missing metric values or ages yield None without imputation or interpolation.
    Cross-age intervals are annotated per slot and per interval.
    """
    world_times, slots, normalized, _ = _normalize_checkpoints(checkpoints, label="checkpoints")
    return _compute_tempo(world_times, slots, normalized)


def compare(real, sim):
    """Compare strictly clock- and slot-matched real and simulator checkpoints.

    Returns signed per-interval, per-slot differences (sim - real) and mean
    absolute errors (MAE) across all valid (non-None) pairs. Missing metrics on
    either side yield None in interval diffs and are excluded from MAE without
    imputation; compared and missing pair counts are reported explicitly.
    """
    r_times, r_slots, r_norm, r_source = _normalize_checkpoints(real, label="real")
    s_times, s_slots, s_norm, s_source = _normalize_checkpoints(sim, label="sim")

    if r_source is not None and r_source.strip().lower() in _SIM_SOURCES:
        raise ValueError(f"real checkpoints must not carry simulator source {r_source!r}")
    if s_source is not None and s_source.strip().lower() in _REAL_SOURCES:
        raise ValueError(f"sim checkpoints must not carry real/native source {s_source!r}")
    if (
        r_source is not None
        and s_source is not None
        and r_source.strip().lower() == s_source.strip().lower()
    ):
        raise ValueError(
            f"real and sim checkpoints must come from separated sources, both are {r_source!r}"
        )

    if r_times != s_times:
        raise ValueError(
            f"world_ms sequence mismatch between real ({r_times}) and sim ({s_times})"
        )
    if r_slots != s_slots:
        raise ValueError(
            f"slot set mismatch between real ({r_slots}) and sim ({s_slots})"
        )

    real_tempo = _compute_tempo(r_times, r_slots, r_norm)
    sim_tempo = _compute_tempo(s_times, s_slots, s_norm)

    abs_errors: dict[str, list[float]] = {m: [] for m in RATE_METRICS}
    slot_abs_errors: dict[int, dict[str, list[float]]] = {
        slot: {m: [] for m in RATE_METRICS} for slot in r_slots
    }
    missing_counts: dict[str, int] = {m: 0 for m in RATE_METRICS}
    diff_intervals = []

    for r_int, s_int in zip(real_tempo["intervals"], sim_tempo["intervals"]):
        diff_players = []
        for r_p, s_p in zip(r_int["players"], s_int["players"]):
            slot = r_p["slot"]
            row: dict[str, object] = {
                "slot": slot,
                "real_age_start": r_p["age_start"],
                "real_age_end": r_p["age_end"],
                "real_cross_age": r_p["cross_age"],
                "sim_age_start": s_p["age_start"],
                "sim_age_end": s_p["age_end"],
                "sim_cross_age": s_p["cross_age"],
            }
            for metric in RATE_METRICS:
                rv, sv = r_p[metric], s_p[metric]
                if rv is None or sv is None:
                    row[metric] = None
                    missing_counts[metric] += 1
                else:
                    diff = 0.0 if sv == rv else (sv - rv)
                    if not math.isfinite(diff):
                        raise ValueError(
                            f"non-finite diff for slot {slot} {metric} "
                            f"over [{r_int['start_ms']}, {r_int['end_ms']}]"
                        )
                    row[metric] = diff
                    err = abs(diff)
                    abs_errors[metric].append(err)
                    slot_abs_errors[slot][metric].append(err)
            diff_players.append(row)

        diff_intervals.append(
            {
                "start_ms": r_int["start_ms"],
                "end_ms": r_int["end_ms"],
                "duration_ms": r_int["duration_ms"],
                "duration_min": r_int["duration_min"],
                "real_cross_age": r_int["cross_age"],
                "sim_cross_age": s_int["cross_age"],
                "real_cross_age_slots": list(r_int["cross_age_slots"]),
                "sim_cross_age_slots": list(s_int["cross_age_slots"]),
                "players": diff_players,
            }
        )

    mae = {
        metric: (sum(vals) / len(vals) if vals else None)
        for metric, vals in abs_errors.items()
    }
    mae_by_slot = {
        slot: {
            metric: (sum(vals) / len(vals) if vals else None)
            for metric, vals in slot_abs_errors[slot].items()
        }
        for slot in r_slots
    }
    compared_counts = {metric: len(abs_errors[metric]) for metric in RATE_METRICS}

    return {
        "world_ms": list(r_times),
        "slots": list(r_slots),
        "metrics": list(RATE_METRICS),
        "diff_convention": "sim - real",
        "intervals": diff_intervals,
        "mae": mae,
        "mae_by_slot": mae_by_slot,
        "compared_counts": compared_counts,
        "missing_counts": missing_counts,
    }
