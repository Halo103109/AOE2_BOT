"""Select the reviewed worker bonuses for the local work profile, never apply whole DAT effects."""
from __future__ import annotations

from tools import sim_catalog_effects as fx, sim_profile


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def hidden(cache, index, tid, cid, trigger=None):
    tech = cache["techs"][str(tid)]
    civ = cache["civs"][str(cid)]["tree"].lower()
    require(index["civilizations"][civ]["id"] == tech["civ_id"] == cid
            and tech["producer_id"] == -1 and tech["name"].startswith("C-Bonus")
            and tech["required"] == ([] if trigger is None else [trigger])
            and tech["required_count"] == int(trigger is not None), "ambiguous civilization effect")
    return civ


def tree(cache, index, name, cid):
    civ = cache["civs"][str(cid)]
    require(index["civilizations"][name]["id"] == cid == civ["id"] and civ["tree"].lower() == name,
            "tree does not match target civilization")
    return cache["effects"][str(civ["tree_effect_id"])]


def select(records, op, uid, group, attr):
    values = [fx.value(v) for a, b, c, d, v in records
              if (a, b, c, d) == (op, uid, group, attr)]
    require(len(values) == 1 and values[0] > 0, "missing or repeated work effect")
    if op == 4:
        require(type(values[0]) is int, "fractional capacity increase")
    return values[0]


def command(cache, tid, op, uid, group, attr):
    return select(fx.commands(cache, tid), op, uid, group, attr)


def per_role(rows, forms, op, attr):
    values = {select(rows, op, uid, -1, attr) for uid in forms}
    require(len(values) == 1, "worker forms do not receive the same effect")
    return values.pop()


def technology(index, tid):
    key = index["tech_keys"]["tech"+str(tid)]
    require(index["techs"][key]["id"] == tid, "technology mismatch")
    return key


def unit_effects(doc, cache, index):
    """Apply base and age-triggered effects independently of research chosen by a controller."""
    # Villager-wide bonuses are applied to the ordinary unit spec first.
    # An explicit per-role capacity starts from the DAT form instead, below.
    extra = select(tree(cache, index, "aztecs", 15), 4, -1, 4, 14)
    doc["civilizations"]["aztecs"]["effects"].append(
        {"targets": ["villager"], "add": {"capacity": extra}})
    romans = hidden(cache, index, 887, 43)
    speed = command(cache, 887, 5, -1, 4, 13)
    doc["civilizations"][romans]["effects"].append(
        {"targets": ["villager"], "multiply": {"work_multiplier": speed}})

    name = hidden(cache, index, 844, 40)
    ship = "fishing_ship"
    extra = command(cache, 844, 4, -1, 21, 14)
    doc["civilizations"][name]["effects"].append({"targets": [ship], "add": {"capacity": extra}})
    for tid, stage in ((306, 104), (422, 101), (423, 102), (424, 103)):
        civ = hidden(cache, index, tid, 5, stage)
        record = doc["civilizations"][civ]
        speed = command(cache, tid, 5, -1, 21, 13)
        bonus = {"targets": [ship], "multiply": {"work_multiplier": speed}}
        if stage == 104:
            bonus["multiply"]["hp"] = command(cache, tid, 5, -1, 21, 0)
            record["effects"].append(bonus)
        else:
            key = technology(index, stage)
            record.setdefault("on_research", {}).setdefault(key, []).append(bonus)


def workers(sources, roles, cache, index):
    """A speed or capacity modifier may affect only one villager role on one food source."""
    def forms(source):
        return roles[source]["villager"][0]

    def patch(source, section, name, **effects):
        settings = sources[source].setdefault("worker_effects", {}).setdefault("villager", {})
        record = settings.setdefault(section, {}).setdefault(name, {})
        require(not record.keys() & effects.keys(), "duplicate role modifier")
        record.update(effects)

    for tid, cid, source in ((383, 1, "herd"), (389, 12, "hunt"), (524, 2, "berry")):
        civ = hidden(cache, index, tid, cid)
        patch(source, "civilizations", civ, rate=per_role(fx.commands(cache, tid), forms(source), 5, 13))

    for cid, civ, source in ((18, "koreans", "stone_vein"), (23, "slavs", "farm")):
        records = tree(cache, index, civ, cid)
        patch(source, "civilizations", civ,
              rate=per_role(records, forms(source), 5, 13))
    # Only the additional farmer attribute belongs here. Separate farm
    # production limits and building work speed are not villager attributes.
    patch("farm", "civilizations", hidden(cache, index, 887, 43),
          rate=per_role(fx.commands(cache, 887), forms("farm"), 5, 13))

    # With explicit per-role capacities, class-wide cart technologies must
    # be evaluated again on the local form's BASE instead of the generic spec.
    extra = select(tree(cache, index, "aztecs", 15), 4, -1, 4, 14)
    for source in ("hunt", "shore_fish", "farm"):
        start = {cache["economy"]["workers"][str(uid)]["capacity"] for uid in forms(source)}
        require(len(start) == 1, "different base capacities")
        sources[source].setdefault("gatherer_capacities", {})["villager"] = start.pop()
        patch(source, "civilizations", "aztecs", add_capacity=extra)
        for tid in (213, 249):
            patch(source, "technologies", technology(index, tid),
                  multiply_capacity=command(cache, tid, 5, -1, 4, 14))
    patch("farm", "technologies", technology(index, 13),
          add_capacity=per_role(fx.commands(cache, 13), forms("farm"), 4, 14))
    for tid, cid, source in ((844, 40, "shore_fish"), (402, 3, "hunt")):
        civ = hidden(cache, index, tid, cid)
        patch(source, "civilizations", civ, add_capacity=per_role(fx.commands(cache, tid), forms(source), 4, 14))
    # Do not apply the isolated Goths' hunt-rate reduction. Its paired
    # resource-efficiency command has different semantics from work speed.
    rows = [w for s in sources.values() for w in s.get("worker_effects", {}).values()]
    return {"role_civs": len({k for w in rows for k in w.get("civilizations", {})}),
            "role_techs": len({k for w in rows for k in w.get("technologies", {})})}


def resources(doc, cache, index, fields):
    """Enable one water supply structure in a new copy of the local catalog."""
    trap = "fish_trap"
    source = cache["units"]["199"]
    require(trap not in doc["types"] and trap not in doc["supplies"]
            and index["types"]["fishing_ship"]["id"] == source["producer_id"] == 13
            and source["kind"] == "building" and source["class_id"] == 49
            and source["terrain_restriction"] == 13 and source["age"] == 2
            and fields[trap]["capacity"] == source["capacity"],
            "unexpected fishing site template")
    row, meta = sim_profile.spec(cache["units"], 199, age=source["age"],
                                 template={"group": "building", "age": source["age"]})
    require(row["footprint"] == 1 and not meta["notes"], "unexpected water site conversion")
    require(cache["techs"]["357"]["required"] == [101]
            and fx.commands(cache, 357) == [[2, 199, 1, -1, 0.0]], "unresolved water site prerequisite")
    for civ in doc["civilizations"]:
        entries = index["civilizations"][civ]["entries"]
        require(any(e["id"] == 199 and e["kind"] == "building" and e["age"] == row["age"]
                    and e["status"] == "ResearchedCompleted" for e in entries),
                "water site availability differs across profiles")
    row["medium"] = "water"
    doc["types"][trap] = row
    # The initial store is part of the total. Adding it to resource 88 is
    # an explicit conversion assumption to calibrate, not a second income.
    initial = fields[trap]["capacity"]
    doc["supplies"][trap] = ["food", fields["water_reserve"] + initial]
    civ = hidden(cache, index, 635, 29)
    require(hidden(cache, index, 637, 29) == civ, "different water site bonus owners")
    record = doc["civilizations"][civ]
    discount = command(cache, 635, 5, 199, -1, 100)
    record["effects"].append(dict(targets=[trap], cost={"wood": discount}))
    reserve = command(cache, 637, 1, 88, 0, -1)
    require(type(reserve) is int, "invalid alternate supply")
    record.setdefault("starting_supplies", {})[trap] = reserve + initial


def growth(cache, index, fields):
    """Farm building production bonuses differ from the farmer speed bonuses."""
    forms = (50, 1187)
    slavs = per_role(tree(cache, index, "slavs", 23), forms, 5, 13)
    romans = per_role(fx.commands(cache, 887), forms, 5, 13)
    return {"farm": dict(fields["farm"], initial=0,
                         civilizations={"slavs": slavs, hidden(cache, index, 887, 43): romans}),
            "fish_trap": dict(fields["fish_trap"], initial=fields["fish_trap"]["capacity"])}


# Commands the conversion consumes, keyed by (origin, source id): (op, target, class, attribute).
# A string target is the villager forms of that work source and None any attribute. Taken from
# unit_effects, workers, resources, growth, sim_work.boat_upgrades and the catalog worker_rate
# (fx.WORK) and farm_bonus (12, 13, 14). Another command of the same source stays deferred.
FIELDS, FISHING = (50, 1187), 21
APPLIED = {
    ("tree", 15): {(4, -1, 4, 14)},
    ("tree", 18): {(5, "stone_vein", -1, 13)},
    ("tree", 23): {(5, "farm", -1, 13), (5, FIELDS, -1, 13)},
    ("research", 12): {(1, 36, 1, None)},
    ("research", 13): {(1, 36, 1, None), (4, "farm", -1, 14)},
    ("research", 14): {(1, 36, 1, None)},
    ("research", 213): {(5, -1, 4, 14)},
    ("research", 249): {(5, -1, 4, 14)},
    ("research", 383): {(5, "herd", -1, 13)},
    ("research", 389): {(5, "hunt", -1, 13)},
    ("research", 524): {(5, "berry", -1, 13)},
    ("research", 402): {(4, "hunt", -1, 14)},
    ("research", 637): {(1, 88, 0, -1)},
    ("research", 844): {(4, -1, FISHING, 14), (4, "shore_fish", -1, 14)},
    ("research", 887): {(5, -1, 4, 13), (5, "farm", -1, 13), (5, FIELDS, -1, 13)},
    **{("research", t): {(5, -1, FISHING, 13)} for t in (306, 422, 423, 424)},
    **{("research", t): {(5, -1, FISHING, 13), (4, -1, FISHING, 14)} for t in (65, 906)},
    **{("research", t): {(5, {"wood": "forest", "gold": "gold_vein", "stone": "stone_vein"}[r], -1, 13)}
       for t, r in fx.WORK.items()},
}


def effect(cache, eid):
    """Only -1 means no effect. A missing or malformed identifier is an error, never empty."""
    require(type(eid) is int and eid >= -1, "invalid effect identifier")
    if eid == -1:
        return ()
    require(str(eid) in cache["effects"], f"missing effect {eid}")
    return cache["effects"][str(eid)]


def coverage(cache, index, roles, fields):
    """Count work, carry and supply commands. Explicit scope, independent of runtime checks."""
    actors = {uid for group in roles.values() for forms, *_ in group.values() for uid in forms}
    actors.update((*FIELDS, 199))
    resources = {36, 88, *map(int, fields["multipliers"])}
    civ_names = {c["id"]: name for name, c in index["civilizations"].items()}
    require(len(civ_names) == len(index["civilizations"]), "ambiguous civilization identifiers")
    civ_ids = set(civ_names)
    tech_ids = {t["id"] for t in index["techs"].values()}
    require(all(str(t) in cache["techs"] for t in tech_ids), "indexed technology missing from cache")

    def relevant(op, uid, group, attr):
        if op in (1, 6):
            return uid in resources
        return (op in (0, 4, 5) and attr in (13, 14)
                and (uid in actors or (uid == -1 and group in (4, FISHING))))

    def records():
        for cid in sorted(civ_ids):
            civ = cache["civs"][str(cid)]
            for category in ("tree", "team"):
                yield category, cid, effect(cache, civ[category + "_effect_id"])
        for key, tech in cache["techs"].items():
            tid = int(key)
            if tid in tech_ids or tech["civ_id"] in civ_ids:
                yield "research", tid, effect(cache, tech["effect_id"])

    def applied(origin, key):
        for op, target, group, attr in APPLIED.get((origin, key), ()):
            forms = roles.get(target, {}).get("villager", ((),))[0] if type(target) is str else target
            for uid in (forms,) if type(forms) is int else forms:
                yield op, uid, group, attr

    count = {"selected": 0, "neutral": 0, "deferred": 0}
    omitted = {}
    by_scope = {"civilization": {}, "team": {}, "unassigned": 0}
    groups = 0
    for origin, key, commands in records():
        rows = [r for r in commands if relevant(*r[:4])]
        groups += bool(rows)
        known = set(applied(origin, key))
        used = set()
        for op, uid, group, attr, amount in rows:
            amount = fx.value(amount)
            match = next((k for k in ((op, uid, group, attr), (op, uid, group, None)) if k in known), None)
            if match is not None:
                require(match not in used, f"repeated work effect in {origin}:{key}")
                used.add(match)
            if (op in (5, 6) and amount == 1) or (op == 4 and amount == 0):
                count["neutral"] += 1
            elif match is not None:
                require(amount > 0 and (op == 5 or type(amount) is int),
                        f"invalid applied work effect in {origin}:{key}")
                count["selected"] += 1
            else:
                count["deferred"] += 1
                ref = f"{origin}:{key}"
                omitted[ref] = omitted.get(ref, 0) + 1
                cid = cache["techs"][str(key)].get("civ_id") if origin == "research" else key
                if cid not in civ_names:
                    by_scope["unassigned"] += 1
                else:
                    bucket = by_scope["team" if origin == "team" else "civilization"]
                    name = civ_names[cid]
                    bucket[name] = bucket.get(name, 0) + 1
    return dict(command_groups=groups, total=sum(count.values()), **count,
                by_deferred_source=omitted, by_deferred_scope=by_scope)
