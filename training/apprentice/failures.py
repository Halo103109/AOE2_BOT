"""Read-only selection of worst reproducible failure samples from apprentice battles.

Reasons may overlap (one episode can appear under multiple reasons). Zero-damage
buckets (``no_worker_damage``, ``never_fired``) are replay-inspection tags only,
not automatic proof of weakness (safe withdrawal legitimately deals zero damage).
Never reads files, infers opponents, or trains models.

Scores (higher is worse, recomputable from ``outcome``):
building_or_spear_damage=shore+spears (>0), no_worker_damage=received (worker==0),
market_without_production=market (market>0 & production==0), shore_damage=shore (>0),
dead=received-dealt (dead==1), never_fired=received (never_fired==1).
"""
from __future__ import annotations

from math import fsum, isfinite

TOPICS = ("cavalry", "siege", "naval")
RECORD_KEYS = frozenset(("group", "index", "variant", "outcome", "commands_sha256"))
DEALT_KEYS = ("worker", "military", "defense", "production", "market", "other_building", "other")
NUM_KEYS = ("dealt", *DEALT_KEYS, "received", "shore", "spears", "hp")
COUNT_KEYS = ("fired", "worker_kills", "military_kills", "production_kills")
FLAG_KEYS = ("dead", "never_fired")
BASE_OUTCOME_KEYS = frozenset((*NUM_KEYS, *COUNT_KEYS, *FLAG_KEYS))
NAVAL_OUTCOME_KEYS = BASE_OUTCOME_KEYS | frozenset(("advance_ct", "advanced_alive"))
HEX = frozenset("0123456789abcdef")
_COMMON = (("dead", lambda o: (o["received"] - o["dealt"]) if o["dead"] else None),
           ("never_fired", lambda o: o["received"] if o["never_fired"] else None))
_RULES = {
    "cavalry": (("building_or_spear_damage", lambda o: (o["shore"] + o["spears"]) if o["shore"] + o["spears"] > 0 else None),
                ("no_worker_damage", lambda o: o["received"] if o["worker"] == 0 else None), *_COMMON),
    "siege": (("market_without_production", lambda o: o["market"] if o["market"] > 0 and o["production"] == 0 else None), *_COMMON),
    "naval": (("shore_damage", lambda o: o["shore"] if o["shore"] > 0 else None), *_COMMON),
}


def _need(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _check_outcome(topic: str, out: object) -> None:
    expected = NAVAL_OUTCOME_KEYS if topic == "naval" else BASE_OUTCOME_KEYS
    _need(type(out) is dict and out.keys() == expected, "invalid outcome keys")
    _need(all(type(out[k]) is int and out[k] >= 0 for k in COUNT_KEYS), "invalid outcome count")
    _need(all(type(out[k]) is int and out[k] in (0, 1) for k in FLAG_KEYS), "invalid outcome flag")
    _need(all(type(out[k]) in (int, float) and isfinite(out[k]) and out[k] >= 0 for k in NUM_KEYS), "invalid outcome number")
    if topic == "naval":
        _need(type(out["advance_ct"]) is int and type(out["advanced_alive"]) is int and out["advanced_alive"] in (0, 1),
              "invalid naval outcome fields")
        _need(not (out["dead"] and out["advanced_alive"]), "dead naval unit cannot be advanced_alive")
    _need(out["never_fired"] == int(out["fired"] == 0), "never_fired disagrees with fired")
    _need(not (out["dead"] and out["hp"] != 0), "dead unit must have zero hp")
    _need(not (out["never_fired"] and out["dealt"] > 0), "never_fired unit cannot deal damage")
    try:
        total = fsum(out[k] for k in DEALT_KEYS)
    except OverflowError as exc:
        raise ValueError("outcome dealt overflow") from exc
    _need(isfinite(total) and abs(out["dealt"] - total) <= 1e-6, "dealt does not sum parts")
    _need(out["shore"] <= out["received"] + 1e-6 and out["spears"] <= out["received"] + 1e-6, "hazard exceeds received")


def select(topic: str, records, *, per_reason: int = 3) -> dict[str, list[dict]]:
    """Select up to ``per_reason`` worst reproducible samples per reason (<= 1 per group)."""
    _need(type(topic) is str and topic in _RULES, "invalid topic")
    _need(type(per_reason) is int and per_reason >= 1, "per_reason must be a positive int")
    _need(type(records) in (list, tuple), "records must be a list or tuple")
    seen: set[tuple[str, int, int]] = set()
    for rec in records:
        _need(type(rec) is dict and rec.keys() == RECORD_KEYS, "invalid record keys")
        g, idx, var, sha = rec["group"], rec["index"], rec["variant"], rec["commands_sha256"]
        _need(type(g) is str and bool(g) and g == g.strip() and not any(ord(c) < 32 or ord(c) == 127 for c in g), "invalid group")
        _need(type(idx) is int and idx >= 0 and type(var) is int and 0 <= var < 4, "invalid index or variant")
        _need(type(sha) is str and len(sha) == 64 and all(c in HEX for c in sha), "invalid commands_sha256")
        _check_outcome(topic, rec["outcome"])
        key = (g, idx, var)
        _need(key not in seen, f"duplicate record key: {key}")
        seen.add(key)

    result: dict[str, list[dict]] = {}
    for reason, scorer in _RULES[topic]:
        hits = []
        for rec in records:
            raw = scorer(rec["outcome"])
            if raw is not None:
                _need(isfinite(raw), f"non-finite score for {reason}")
                hits.append((raw + 0, rec))
        hits.sort(key=lambda item: (-item[0], item[1]["group"], item[1]["index"], item[1]["variant"], item[1]["commands_sha256"]))
        picked, groups = [], set()
        for score, rec in hits:
            if rec["group"] not in groups:
                groups.add(rec["group"])
                picked.append({"group": rec["group"], "index": rec["index"], "variant": rec["variant"],
                               "score": score, "commands_sha256": rec["commands_sha256"]})
                if len(picked) == per_reason:
                    break
        result[reason] = picked
    return result
