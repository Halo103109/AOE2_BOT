"""Select maps for limited real-match verification by objective exposure.

Pure Python 3.11 standard-library tool that ranks compatible maps using only
match-level opportunity observations and heuristic map priors. This module
never accepts wins, losses, match scores, or win rates.

Each ``prior`` (integer in ``1..4``) is a heuristic trust rank indicating
expected compatibility for an objective, not an empirical or actual
probability. Maps are ranked deterministically by:

    priority = (prior + 2 * covered) / (5 + 2 * games)

with exact rational comparison, breaking exact ties by ``untried`` (``games == 0``)
first and then ascending map name. Unobserved matches (``observed=False``) are
recorded in ``missing`` and are never counted as zero-opportunity observed games.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

VALID_MODES: tuple[str, ...] = ("1v1", "2v2")
MIN_PRIOR: int = 1
MAX_PRIOR: int = 4
PRIOR_DENOMINATOR: int = 5
OBSERVATION_WEIGHT: int = 2
RECORD_FIELDS: frozenset[str] = frozenset(
    {"match_id", "map", "mode", "objective", "observed", "opportunities"}
)


def _validate_arg_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_field_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _validate_priors(priors: object) -> dict[str, dict[str, int]]:
    if not isinstance(priors, Mapping):
        raise TypeError("priors must be a mapping")

    validated: dict[str, dict[str, int]] = {}
    for map_name, objective_ranks in priors.items():
        valid_map = _validate_field_str(map_name, "priors map key")
        if not isinstance(objective_ranks, Mapping):
            raise TypeError(f"priors[{valid_map!r}] must be a mapping")

        ranks: dict[str, int] = {}
        for obj_name, rank_val in objective_ranks.items():
            valid_obj = _validate_field_str(
                obj_name, f"priors[{valid_map!r}] objective key"
            )
            if type(rank_val) is not int:
                raise ValueError(
                    f"priors[{valid_map!r}][{valid_obj!r}] must be a strict int"
                )
            if not (MIN_PRIOR <= rank_val <= MAX_PRIOR):
                raise ValueError(
                    f"priors[{valid_map!r}][{valid_obj!r}]={rank_val} "
                    f"must be in {MIN_PRIOR}..{MAX_PRIOR}"
                )
            ranks[valid_obj] = rank_val
        validated[valid_map] = ranks

    return validated


def _validate_history(
    history: object,
    known_maps: Mapping[str, Mapping[str, int]],
) -> list[tuple[str, str, str, bool, int | None]]:
    if isinstance(history, (str, bytes, bytearray, memoryview)) or not isinstance(
        history, Sequence
    ):
        raise TypeError("history must be a sequence of record mappings")

    seen_match_ids: set[str] = set()
    parsed: list[tuple[str, str, str, bool, int | None]] = []

    for idx, raw_record in enumerate(history):
        label = f"history[{idx}]"
        if not isinstance(raw_record, Mapping):
            raise TypeError(f"{label} must be a mapping")

        keys = set(raw_record)
        missing_keys = RECORD_FIELDS - keys
        if missing_keys:
            raise ValueError(
                f"{label}: missing required fields {sorted(missing_keys)}"
            )
        extra_keys = keys - RECORD_FIELDS
        if extra_keys:
            raise ValueError(
                f"{label}: unexpected fields {sorted(extra_keys)}"
            )

        match_id = _validate_field_str(
            raw_record["match_id"], f"{label}.match_id"
        )
        if match_id in seen_match_ids:
            raise ValueError(f"{label}: duplicate match_id {match_id!r}")
        seen_match_ids.add(match_id)

        rec_map = _validate_field_str(raw_record["map"], f"{label}.map")
        if rec_map not in known_maps:
            raise ValueError(f"{label}: unknown map {rec_map!r}")

        rec_mode = raw_record["mode"]
        if not isinstance(rec_mode, str) or rec_mode not in VALID_MODES:
            raise ValueError(
                f"{label}.mode must be one of {VALID_MODES}, got {rec_mode!r}"
            )

        rec_objective = _validate_field_str(
            raw_record["objective"], f"{label}.objective"
        )

        observed = raw_record["observed"]
        if type(observed) is not bool:
            raise ValueError(f"{label}.observed must be a strict bool")

        opportunities = raw_record["opportunities"]
        if not observed:
            if opportunities is not None:
                raise ValueError(
                    f"{label}.opportunities must be None when observed is False"
                )
        else:
            if type(opportunities) is not int or opportunities < 0:
                raise ValueError(
                    f"{label}.opportunities must be a non-negative strict int "
                    "when observed is True"
                )

        parsed.append((rec_map, rec_mode, rec_objective, observed, opportunities))

    return parsed


def rank(
    priors: Mapping[str, Mapping[str, int]],
    history: Sequence[Mapping[str, object]],
    *,
    objective: str,
    mode: str,
) -> list[dict[str, object]]:
    """Rank maps compatible with ``objective`` for ``mode`` verification budget.

    Args:
        priors: Mapping ``{map_name: {objective_name: heuristic_trust_rank}}``,
            where each trust rank is a strict integer in ``1..4`` (heuristic
            level only, not an actual probability). Omitting an objective marks
            the map as incompatible with that objective.
        history: Sequence of per-match observation mappings containing exactly
            ``match_id``, ``map``, ``mode``, ``objective``, ``observed``, and
            ``opportunities``. Match outcome, score, and win-rate fields are
            not accepted.
        objective: Target verification objective name (keyword-only).
        mode: Target match mode, strictly ``'1v1'`` or ``'2v2'`` (keyword-only).

    Returns:
        List of newly constructed dicts, one per map supporting ``objective``,
        with keys ``map``, ``prior``, ``games``, ``covered``, ``missing``,
        ``untried``, and ``priority``, deterministically sorted by descending
        exact priority, ``untried`` first, then ascending map name.
    """
    valid_objective = _validate_arg_str(objective, "objective")
    valid_mode = _validate_arg_str(mode, "mode")
    if valid_mode not in VALID_MODES:
        raise ValueError(
            f"mode must be one of {VALID_MODES}, got {valid_mode!r}"
        )

    validated_priors = _validate_priors(priors)
    records = _validate_history(history, validated_priors)

    supported_priors: dict[str, int] = {
        map_name: obj_ranks[valid_objective]
        for map_name, obj_ranks in validated_priors.items()
        if valid_objective in obj_ranks
    }

    games: dict[str, int] = dict.fromkeys(supported_priors, 0)
    covered: dict[str, int] = dict.fromkeys(supported_priors, 0)
    missing: dict[str, int] = dict.fromkeys(supported_priors, 0)

    for rec_map, rec_mode, rec_objective, observed, opportunities in records:
        if rec_objective != valid_objective or rec_mode != valid_mode:
            continue
        if rec_map not in supported_priors:
            continue
        if not observed:
            missing[rec_map] += 1
        else:
            games[rec_map] += 1
            if opportunities is not None and opportunities > 0:
                covered[rec_map] += 1

    scored: list[tuple[Fraction, dict[str, object]]] = []
    for map_name, prior in supported_priors.items():
        map_games = games[map_name]
        map_covered = covered[map_name]
        map_missing = missing[map_name]
        untried = map_games == 0
        exact_priority = Fraction(
            prior + OBSERVATION_WEIGHT * map_covered,
            PRIOR_DENOMINATOR + OBSERVATION_WEIGHT * map_games,
        )
        row: dict[str, object] = {
            "map": map_name,
            "prior": prior,
            "games": map_games,
            "covered": map_covered,
            "missing": map_missing,
            "untried": untried,
            "priority": float(exact_priority),
        }
        scored.append((exact_priority, row))

    scored.sort(
        key=lambda item: (-item[0], not item[1]["untried"], item[1]["map"])
    )
    return [row for _, row in scored]
