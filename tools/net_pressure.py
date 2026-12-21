"""Segment-level economic pressure audit for AoE2 aggregate match checkpoints.

Applicability and scope:
- Pure offline helper operating on in-memory aggregate checkpoint sequences
  (the same structure as ``experiments/teachers/ab-net-066-arabia-01.json``
  ``checkpoints``). Never reads local game or replay files and never mutates
  caller inputs.
- Supports any valid player count and slot set (1v1, asymmetric teams, FFA,
  8-player matches, or non-contiguous slot IDs) without hardcoding seat counts.
- Reuses ``tools.net_tempo.tempo`` for strict validation of checkpoint
  structure, replay rejection, strictly increasing ``world_ms``, match/player
  metadata consistency, slot alignment, and cumulative counters
  (``villagers_created``, ``kills_vs_players``, ``lost_to_players``), and adds
  matching validation for ``civilian_population`` (non-negative integer stock)
  and ``villager_idle_seconds`` (non-negative cumulative counter).
- Missing optional metrics yield ``None`` (JSON ``null``) without imputation or
  interpolation. Decreases in cumulative counters raise ``ValueError``.

Interpretation boundary:
- ``unexplained`` is the signed residual ``created - civilian_change``. It must
  NOT be treated or labeled as a villager kill count: besides enemy kills, it
  absorbs conversions (gained or lost), non-villager civilian population
  changes (such as fishing ships, trade carts, or trade cogs), self-deletions,
  and Gaia/non-player losses, and can therefore be negative, zero, or positive.
- ``lost`` and ``killed`` reflect all unit types against players, not villagers
  alone.
"""

from __future__ import annotations

import math

from tools.net_tempo import tempo


def _validate_non_negative(value: object, field: str, *, integer_only: bool) -> int | float:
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


def summarize(checkpoints: object) -> list[dict[str, int | float | None]]:
    """Summarize per-interval, per-slot economic pressure metrics from checkpoints.

    Scope:
        Accepts a strictly validated sequence of at least two aggregate
        checkpoints (reusing ``tools.net_tempo.tempo``) for any slot set and
        player ordering, returning a JSON-serializable list ordered by input
        time interval and ascending ``slot``.

    Each output item contains:
        - ``start_ms``, ``end_ms``, ``slot``: interval endpoints and seat ID.
        - ``civilian_change``: net ``civilian_population`` change over the
          interval (signed int or ``None``).
        - ``created``: ``villagers_created`` delta (non-negative int or ``None``).
        - ``unexplained``: signed residual ``created - civilian_change`` (int or
          ``None``). This is NOT a villager kill count; it also reflects
          conversions, non-villager civilian units (e.g. fishing ships, trade
          carts/cogs), deletions, and non-player losses.
        - ``lost``: ``lost_to_players`` delta across all unit types (int or ``None``).
        - ``killed``: ``kills_vs_players`` delta across all unit types (int or ``None``).
        - ``idle_s``: ``villager_idle_seconds`` cumulative delta (float or ``None``).

    Missing optional metrics produce ``None`` without imputation. Decreasing
    cumulative counters (``villagers_created``, ``lost_to_players``,
    ``kills_vs_players``, ``villager_idle_seconds``) raise ``ValueError``.
    """
    validated = tempo(checkpoints)
    slots: list[int] = validated["slots"]

    last_idle: dict[int, float] = {}
    parsed: list[tuple[int, dict[int, dict[str, int | float | None]]]] = []

    for idx, cp in enumerate(checkpoints):
        world_ms: int = cp["world_ms"]
        by_slot: dict[int, dict[str, int | float | None]] = {}
        for player in cp["players"]:
            slot: int = player["slot"]

            raw_civ = player.get("civilian_population")
            civ = (
                None
                if raw_civ is None
                else int(_validate_non_negative(raw_civ, "civilian_population", integer_only=True))
            )

            raw_created = player.get("villagers_created")
            created_val = None if raw_created is None else int(raw_created)

            raw_lost = player.get("lost_to_players")
            lost_val = None if raw_lost is None else int(raw_lost)

            raw_killed = player.get("kills_vs_players")
            killed_val = None if raw_killed is None else int(raw_killed)

            raw_idle = player.get("villager_idle_seconds")
            if raw_idle is None:
                idle_val = None
            else:
                idle_val = float(
                    _validate_non_negative(
                        raw_idle, "villager_idle_seconds", integer_only=False
                    )
                )
                prev_idle = last_idle.get(slot)
                if prev_idle is not None and idle_val < prev_idle:
                    raise ValueError(
                        f"checkpoints[{idx}] slot {slot} cumulative counter "
                        f"'villager_idle_seconds' decreased from {prev_idle} to "
                        f"{idle_val} at world_ms={world_ms}"
                    )
                last_idle[slot] = idle_val

            by_slot[slot] = {
                "civilian_population": civ,
                "villagers_created": created_val,
                "lost_to_players": lost_val,
                "kills_vs_players": killed_val,
                "villager_idle_seconds": idle_val,
            }
        parsed.append((world_ms, by_slot))

    rows: list[dict[str, int | float | None]] = []
    for (t0, p0_map), (t1, p1_map) in zip(parsed, parsed[1:]):
        for slot in slots:
            a, b = p0_map[slot], p1_map[slot]

            civ0, civ1 = a["civilian_population"], b["civilian_population"]
            civilian_change = None if (civ0 is None or civ1 is None) else int(civ1 - civ0)

            cr0, cr1 = a["villagers_created"], b["villagers_created"]
            created = None if (cr0 is None or cr1 is None) else int(cr1 - cr0)

            unexplained = (
                None
                if (created is None or civilian_change is None)
                else int(created - civilian_change)
            )

            lo0, lo1 = a["lost_to_players"], b["lost_to_players"]
            lost = None if (lo0 is None or lo1 is None) else int(lo1 - lo0)

            ki0, ki1 = a["kills_vs_players"], b["kills_vs_players"]
            killed = None if (ki0 is None or ki1 is None) else int(ki1 - ki0)

            id0, id1 = a["villager_idle_seconds"], b["villager_idle_seconds"]
            if id0 is None or id1 is None:
                idle_s = None
            else:
                delta_idle = 0.0 if id1 == id0 else float(id1 - id0)
                if not math.isfinite(delta_idle):
                    raise ValueError(
                        f"non-finite idle_s delta for slot {slot} over [{t0}, {t1}]"
                    )
                idle_s = delta_idle

            rows.append(
                {
                    "start_ms": t0,
                    "end_ms": t1,
                    "slot": slot,
                    "civilian_change": civilian_change,
                    "created": created,
                    "unexplained": unexplained,
                    "lost": lost,
                    "killed": killed,
                    "idle_s": idle_s,
                }
            )

    return rows
