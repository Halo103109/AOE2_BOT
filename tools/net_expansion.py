"""Segment-level town center expansion and villager creation audit.

Pure offline helper operating on in-memory aggregate match checkpoints (such as
``experiments/teachers/ab-net-067-arabia-01.json`` ``checkpoints``). Reuses
``tools.net_tempo.tempo`` and ``tools.net_pressure.summarize`` to validate
checkpoint structure, clock ordering, slot alignment, and cumulative counters,
and works for arbitrary player counts and slot sets without mutating inputs.

Interpretation caveats:
- Endpoint ``buildings.town_center`` counts may include unfinished foundations,
  not only completed town centers.
- Exact town center completion/commissioning times and destruction times inside
  an interval are unobserved; ``proxy_capacity`` linearly interpolates between
  endpoint counts assuming 25 seconds per villager.
- Town center time spent on technologies (e.g. Age advances, Loom, Wheelbarrow,
  Hand Cart) and population-cap limits are unknown.
- Consequently, ``created_ratio`` must NOT be treated as an exact TC
  utilization or idle rate, and values above ``1.0`` are preserved un-clamped.
"""

from __future__ import annotations

from collections.abc import Mapping
import math

from tools.net_pressure import summarize as pressure_summarize
from tools.net_tempo import tempo

MS_PER_SECOND = 1_000
VILLAGER_TRAIN_SECONDS = 25


def _extract_town_center(player: Mapping[str, object], idx: int, slot: int) -> int | None:
    buildings = player.get("buildings")
    if buildings is None:
        return None
    if not isinstance(buildings, Mapping):
        raise TypeError(
            f"checkpoints[{idx}] slot {slot} 'buildings' must be a mapping or None, "
            f"got {type(buildings).__name__}"
        )

    raw_tc = buildings.get("town_center")
    if raw_tc is None:
        return None
    if isinstance(raw_tc, bool) or not isinstance(raw_tc, (int, float)):
        raise TypeError(
            f"checkpoints[{idx}] slot {slot} 'buildings.town_center' must be int or float, "
            f"got {type(raw_tc).__name__}"
        )
    if not math.isfinite(raw_tc):
        raise ValueError(
            f"checkpoints[{idx}] slot {slot} 'buildings.town_center' must be finite, "
            f"got {raw_tc!r}"
        )
    if raw_tc < 0:
        raise ValueError(
            f"checkpoints[{idx}] slot {slot} 'buildings.town_center' must be non-negative, "
            f"got {raw_tc!r}"
        )
    if isinstance(raw_tc, float) and not raw_tc.is_integer():
        raise ValueError(
            f"checkpoints[{idx}] slot {slot} 'buildings.town_center' must be an integer count, "
            f"got {raw_tc!r}"
        )
    return int(raw_tc)


def summarize(checkpoints: object) -> list[dict[str, int | float | None]]:
    """Summarize per-interval, per-slot town center counts and villager pace.

    Reuses ``tools.net_tempo.tempo`` and ``tools.net_pressure.summarize`` and
    returns a JSON-serializable list ordered by interval and ascending ``slot``.

    Each output item contains:
      - ``start_ms``, ``end_ms``, ``slot``: interval endpoints and seat ID.
      - ``created``: ``villagers_created`` delta (int or ``None``).
      - ``civilian_change``: net ``civilian_population`` change (int or ``None``).
      - ``start_tc``, ``end_tc``: endpoint ``buildings.town_center`` counts
        (non-negative int or ``None``; may include unfinished foundations).
      - ``proxy_capacity``: ``interval_seconds * (start_tc + end_tc) / 50``
        under linear TC interpolation and 25s/villager (float or ``None``).
      - ``created_ratio``: ``created / proxy_capacity`` when inputs are present
        and ``proxy_capacity > 0`` (float or ``None``; never clamped to 1.0 and
        not an exact TC idle-rate metric).
    """
    tempo_summary = tempo(checkpoints)
    pressure_rows = pressure_summarize(checkpoints)

    slots: list[int] = tempo_summary["slots"]
    pressure_by_key = {
        (row["start_ms"], row["end_ms"], row["slot"]): row for row in pressure_rows
    }

    tc_by_checkpoint: list[dict[int, int | None]] = []
    for idx, cp in enumerate(checkpoints):
        by_slot: dict[int, int | None] = {}
        for player in cp["players"]:
            slot = player["slot"]
            by_slot[slot] = _extract_town_center(player, idx, slot)
        tc_by_checkpoint.append(by_slot)

    rows: list[dict[str, int | float | None]] = []
    denominator_scale = 2.0 * VILLAGER_TRAIN_SECONDS
    for idx, interval in enumerate(tempo_summary["intervals"]):
        start_ms = interval["start_ms"]
        end_ms = interval["end_ms"]
        interval_seconds = interval["duration_ms"] / MS_PER_SECOND
        tc_start_map = tc_by_checkpoint[idx]
        tc_end_map = tc_by_checkpoint[idx + 1]

        for slot in slots:
            pressure = pressure_by_key[(start_ms, end_ms, slot)]
            created = pressure["created"]
            civilian_change = pressure["civilian_change"]
            start_tc = tc_start_map[slot]
            end_tc = tc_end_map[slot]

            if start_tc is None or end_tc is None:
                proxy_capacity = None
            else:
                cap = interval_seconds * (start_tc + end_tc) / denominator_scale
                if not math.isfinite(cap):
                    raise ValueError(
                        f"non-finite proxy_capacity for slot {slot} over [{start_ms}, {end_ms}]"
                    )
                proxy_capacity = 0.0 if cap == 0 else cap

            if created is None or proxy_capacity is None or proxy_capacity <= 0.0:
                created_ratio = None
            else:
                ratio = 0.0 if created == 0 else (created / proxy_capacity)
                if not math.isfinite(ratio):
                    raise ValueError(
                        f"non-finite created_ratio for slot {slot} over [{start_ms}, {end_ms}]"
                    )
                created_ratio = ratio

            rows.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "slot": slot,
                    "created": created,
                    "civilian_change": civilian_change,
                    "start_tc": start_tc,
                    "end_tc": end_tc,
                    "proxy_capacity": proxy_capacity,
                    "created_ratio": created_ratio,
                }
            )

    return rows
