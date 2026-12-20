"""Translate a reviewed subset of the local technology commands to declarative effects."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math

from tools import sim_data as data

# Positive selection is deliberate. The same opcode also appears in scenario scripts,
# dormant technology trees and composite bonuses with conditions the simulator cannot see.
BASE_BONUSES = {
    284, 300, 301, 312, 314, 337, 340, 342, 344, 349, 385, 386, 397, 404, 425, 452,
    505, 511, 519, 520, 559, 585, 595, 607, 632, 845, 876, 888, 1011, 1368,
}
WORK = {
    202: "wood", 203: "wood", 221: "wood", 55: "gold", 182: "gold",
    278: "stone", 279: "stone", 300: "gold", 385: "wood",
}
ROLES = {"wood": {"VMLUM", "VFLUM"}, "gold": {"VMGLD", "VFGLD"}, "stone": {"VMMIN", "VFMIN"}}
STATS = {0: "hp", 1: "sight", 5: "speed", 10: "reload", 12: "reach", 14: "capacity", 101: "seconds"}
PRICES = {103: "food", 104: "wood", 105: "gold", 106: "stone"}


def commands(cache, tid):
    effect = cache["techs"][str(tid)]["effect_id"]
    return cache["effects"].get(str(effect), ())


def compact(patches):
    """Merge only identical patches. An explicit target name takes precedence over a group."""
    rows = {}
    for name, patch in sorted(patches.items()):
        if patch:
            key = data.encode(patch)
            rows.setdefault(key, []).append(name)
    return [dict(targets=targets, **json.loads(key)) for key, targets in rows.items()]


def value(v):
    if type(v) not in (int, float) or not math.isfinite(v):
        raise ValueError("invalid effect value")
    v = round(v, 6)
    return int(v) if v == int(v) else v


def worker_rate(cache, tid):
    """Check both worker forms against their actual task inputs. Never multiply twice."""
    resource = WORK[tid]
    factors = {}
    for op, uid, group, attr, amount in commands(cache, tid):
        if (op, group, attr) != (5, -1, 13):
            continue
        worker = cache["economy"]["workers"][str(uid)]
        role = worker["role"]
        if (role not in ROLES[resource] or role in factors
                or data.RESOURCES.index(resource) not in {t["input"] for t in worker["tasks"]}):
            raise ValueError("unexpected worker rate target")
        factors[role] = value(amount)
    if set(factors) != ROLES[resource] or len(set(factors.values())) != 1 or min(factors.values()) <= 0:
        raise ValueError("inconsistent gatherer upgrade")
    return {resource: next(iter(factors.values()))}


def farm_bonus(cache, tid):
    amounts = [value(v) for op, rid, mode, _, v in commands(cache, tid) if (op, rid, mode) == (1, 36, 1)]
    if len(amounts) != 1 or type(amounts[0]) is not int or amounts[0] <= 0:
        raise ValueError("unexpected farm yield command")
    return {"farm": amounts[0]}


def component(row, op, attr, quantity):
    """No generic interpreter. Ignore unsupported attributes instead of inventing equivalents."""
    if op not in (4, 5):
        return None
    quantity = value(quantity)
    if attr in (8, 9):
        if op != 4 or type(quantity) is not int or quantity <= 0:
            return None
        cls, amount = divmod(quantity, 256)
        # The engine knows paired damage classes, but a flat patch adjusts only its
        # main weapon and two base armour classes. Do not fold other bonuses into them.
        if cls not in (3, 4) or not 0 < amount < 128:
            return None
        if attr == 9:
            if not row.get("attack") or cls != (3 if row.get("pierce") else 4):
                return None
            return "add", "attack", amount
        if str(cls) not in row["armors"]:
            return None
        return "add", "shield" if cls == 3 else "armor", amount
    if attr not in STATS:
        return None
    key = STATS[attr]
    if (key == "capacity" and not row.get("gathers")
            or key == "speed" and row.get("footprint")
            or key in ("reach", "reload") and not row.get("attack")):
        return None
    if op == 5 and 0 < quantity <= 5:
        return "multiply", key, quantity
    if op == 4 and quantity > 0:
        return "add", key, quantity
    return None


def update(patch, mode, key, amount):
    target = patch.setdefault(mode, {})
    target[key] = value(target.get(key, 0) + amount if mode == "add" else target.get(key, 1) * amount)


def translate(cache, names, specs, tid):
    """Select exact units and DAT classes, never a substring or a display name."""
    by_class = defaultdict(list)
    for uid in names:
        by_class[cache["units"][str(uid)]["class_id"]].append(uid)
    result, skips = defaultdict(dict), Counter()
    for op, uid, group, attr, amount in commands(cache, tid):
        if op not in (4, 5):
            skips["other_operation"] += 1
            continue
        target_ids = by_class.get(group, []) if uid == -1 else ([uid] if uid in names else [])
        if not target_ids:
            skips["out_of_scope_target"] += 1
            continue
        for target in target_ids:
            key = names[target]
            row = specs[key]
            if tid == 315 and op == 5 and attr == 13 and 1 < amount <= 2:
                # Faster producers affect trained mobile units, not construction times.
                for item, item_row in specs.items():
                    if item_row.get("producer") == key and not item_row.get("footprint"):
                        update(result[item], "multiply", "seconds", value(1 / value(amount)))
                continue
            if op == 5 and (attr == 100 or attr in PRICES) and 0 < amount <= 5:
                resources = data.RESOURCES if attr == 100 else [PRICES[attr]]
                for resource in resources:
                    if row["cost"].get(resource, 0):
                        update(result[key], "cost", resource, value(amount))
                continue
            change = component(row, op, attr, amount)
            if change is not None:
                update(result[key], *change)
            else:
                skips["unsupported_or_inapplicable_attribute"] += 1
    return compact(result), dict(skips)


def research(cache, names, specs, tid):
    if tid in WORK:
        return dict(rates=worker_rate(cache, tid)), {}
    if tid in (12, 13, 14):
        return dict(supplies=farm_bonus(cache, tid)), {"other_farm_effects_not_applied": True}
    effects, skipped = translate(cache, names, specs, tid)
    return (dict(effects=effects) if effects else {}), skipped


def passive(cache, names, specs):
    """Only reviewed hidden bonuses with no prerequisite, not team bonuses or age triggers."""
    patches, rates, audit = defaultdict(list), defaultdict(dict), {}
    for tid in sorted(BASE_BONUSES):
        tech = cache["techs"][str(tid)]
        civ = tech["civ_id"]
        if (str(civ) not in cache["civs"] or tech["producer_id"] != -1 or tech["required_count"]
                or tech["required"] or not tech["name"].startswith("C-Bonus")):
            raise ValueError(f"unexpected conditional civilization bonus {tid}")
        effects, skipped = research(cache, names, specs, tid)
        audit[str(tid)] = dict(civ=civ, active=bool(effects), skipped=skipped)
        patches[civ].extend(effects.get("effects", []))
        for resource, factor in effects.get("rates", {}).items():
            rates[civ][resource] = value(rates[civ].get(resource, 1) * factor)
    return patches, rates, audit


def civ_research(cache, civ, keys, techs):
    """Direct, positive factors only. A scripted free/automatic tech is a different mechanism."""
    patches = defaultdict(dict)
    for op, tid, resource, mode, factor in cache["effects"][str(civ["tree_effect_id"])]:
        if tid not in keys or mode != 2 or not 0 < factor <= 5:
            continue
        name = keys[tid]
        if op == 103 and resource == -1:
            update(patches[name], "multiply", "seconds", value(factor))
        elif op == 101 and resource in (-1, 0, 1, 2, 3):
            codes = data.RESOURCES if resource == -1 else [data.RESOURCES[resource]]
            for r in codes:
                if techs[name]["cost"].get(r, 0):
                    update(patches[name], "cost", r, value(factor))
    return compact(patches)
