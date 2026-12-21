"""Paired casualty and villager-kill opportunity breakdown for defense-fire panels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

GROUPS = ("all", "no_workers", "workers_no_army", "workers_screened")
_BUCKET_KEYS = (
    "contexts",
    "trials",
    "retreats",
    "opportunities",
    "opportunity_contexts",
    "attack_villagers",
    "model_villagers",
    "lost_opportunities",
    "tradeoff_contexts",
    "attack_lost",
    "model_lost",
)


def _sequence(value: object, name: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(
        value, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(f"{name} must be a sequence")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _require(mapping: Mapping[str, object], key: str, name: str) -> object:
    if key not in mapping:
        raise ValueError(f"{name} missing required field: {key}")
    return mapping[key]


def _nonneg_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _arm(sample: Mapping[str, object], arm: str, name: str) -> tuple[int, int]:
    aname = f"{name}.{arm}"
    data = _mapping(_require(sample, arm, name), aname)
    villagers = _nonneg_int(_require(data, "villagers", aname), f"{aname}.villagers")
    lost = _nonneg_int(_require(data, "lost", aname), f"{aname}.lost")
    return villagers, lost


def _group_name(workers: int, army: int) -> str:
    if workers == 0:
        return "no_workers"
    return "workers_screened" if army > 0 else "workers_no_army"


def summarize(
    cases: Sequence[Mapping[str, object]],
    retreat: Sequence[bool],
) -> dict[str, dict[str, int]]:
    """Summarize paired villager-kill opportunities and casualty tradeoffs by target group."""
    case_seq = _sequence(cases, "cases")
    retreat_seq = _sequence(retreat, "retreat")
    n = len(case_seq)
    if n != len(retreat_seq):
        raise ValueError("cases and retreat must have the same length")
    if n == 0:
        raise ValueError("cases must be non-empty")

    out = {name: dict.fromkeys(_BUCKET_KEYS, 0) for name in GROUPS}
    for i in range(n):
        flag = retreat_seq[i]
        if type(flag) is not bool:
            raise TypeError(f"retreat[{i}] must be a bool")
        row = _mapping(case_seq[i], f"cases[{i}]")
        cname = f"cases[{i}].case"
        meta = _mapping(_require(row, "case", f"cases[{i}]"), cname)
        workers = _nonneg_int(_require(meta, "workers", cname), f"{cname}.workers")
        army = _nonneg_int(_require(meta, "army", cname), f"{cname}.army")
        samples = _sequence(_require(row, "samples", f"cases[{i}]"), f"cases[{i}].samples")
        if len(samples) == 0:
            raise ValueError(f"cases[{i}].samples must be non-empty")

        opps = atk_v = mod_v = lost_opps = atk_l = mod_l = 0
        has_tradeoff = False
        for j in range(len(samples)):
            sname = f"cases[{i}].samples[{j}]"
            sample = _mapping(samples[j], sname)
            stay_v, stay_l = _arm(sample, "stay", sname)
            leave_v, leave_l = _arm(sample, "leave", sname)
            atk_v += stay_v
            atk_l += stay_l
            mod_v += leave_v if flag else stay_v
            mod_l += leave_l if flag else stay_l
            if stay_v > leave_v:
                opps += 1
                if flag:
                    lost_opps += stay_v - leave_v
                if stay_l > leave_l:
                    has_tradeoff = True

        updates = (
            1, len(samples), int(flag), opps, int(opps > 0),
            atk_v, mod_v, lost_opps, int(has_tradeoff), atk_l, mod_l,
        )
        for bucket in (out["all"], out[_group_name(workers, army)]):
            for key, delta in zip(_BUCKET_KEYS, updates):
                bucket[key] += delta
    return out
