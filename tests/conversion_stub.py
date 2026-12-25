"""Public synthetic build with new objects, bonuses, variants and gaps. No game data."""
from copy import deepcopy

from tests.test_catalog_effect_roundtrip import make_tech, make_unit
from tests.test_sim_mechanism_audit import fixture

BUILD = 999001
NEW_UNIT, NEW_BUILDING, NEW_TECH, TWIN = 3001, 3002, 3003, 3004
FEUDAL, CASTLE, TRADE_OFF, OTHER_ERA, EMPTY, LOCKED, UNLISTED, UNKNOWN = range(8101, 8109)


def cache(build=BUILD):
    data, reference = fixture()
    data["build"] = build
    units, techs, effects, civs = (data[k] for k in ("units", "techs", "effects", "civs"))

    def tech(tid, commands, **fields):
        effects[str(5000 + tid)] = commands
        techs[str(tid)] = make_tech(tid, effect_id=5000 + tid, **{"age": 2, "producer_id": 12, **fields})

    # The two forms that the catalog always resolves to another entry.
    for uid, target in ((293, 83), (1258, 35)):
        units[str(uid)] = dict(deepcopy(units[str(target)]), id=uid, other_form_of=target)
    units[str(NEW_UNIT)] = make_unit(NEW_UNIT, name="New Rider", class_id=36, producer_id=87, age=3,
                                     attacks={"3": 6}, displayed_attack=6, projectile_id=600, projectile_speed=5.0)
    units[str(TWIN)] = dict(deepcopy(units[str(NEW_UNIT)]), id=TWIN)   # same name, another object
    units[str(NEW_BUILDING)] = make_unit(NEW_BUILDING, name="New Hall", kind="building", class_id=3, producer_id=83,
                                         collision=1.5)
    tech(NEW_TECH, [[4, NEW_UNIT, -1, 12, 1], [4, NEW_UNIT, -1, 9, 256 + 2]], name="New Drill", age=3)
    tech(FEUDAL, [[4, 74, -1, 0, 5]], name="C-Bonus step one", civ_id=1, producer_id=-1, required=[101])
    tech(CASTLE, [[4, 74, -1, 0, 5]], name="C-Bonus step two", civ_id=1, producer_id=-1, required=[102])
    # Half of this one translates. Applying only that half would distort the civilization.
    tech(TRADE_OFF, [[5, 74, -1, 5, 1.1], [4, 74, -1, 9, 21 * 256 + 3]], name="C-Bonus trade", civ_id=1,
         producer_id=-1, required=[101])
    tech(OTHER_ERA, [[4, 74, -1, 0, 5]], civ_id=77, producer_id=-1)
    tech(EMPTY, [], producer_id=-1)
    tech(LOCKED, [[4, 74, -1, 0, 5]], producer_id=-1, required=[101], required_count=2)
    tech(UNLISTED, [[4, 74, -1, 0, 5]], name="Leftover research")
    tech(UNKNOWN, [[57, 74, -1, 0, 5]], name="Unknown operation", age=2)
    for tid in (NEW_TECH, UNKNOWN):
        civs["1"]["entries"].append(entry(tid, "tech", 12))
    civs["1"]["entries"] += [entry(NEW_UNIT, "unit", 87), entry(TWIN, "unit", 87), entry(NEW_BUILDING, "building", 83)]
    for civ in civs.values():
        civ["entries"] += [entry(1258, "unit", 49)]
    data["economy"] = dict(
        workers={**data["economy"]["workers"], "123": dict(id=123, role="VMLUM", tasks=[{"input": 1}])},
        nodes={"66": dict(id=66, name="Gold", class_id=8), "285": dict(id=285, name="Relic", class_id=42)},
        drops={"562": [dict(worker_class=4)], str(NEW_BUILDING): [dict(worker_class=4)]})
    return data, reference


def bonus(data, tid, commands, **fields):
    """Add an automatic record of civilization 1 that the first age unlocks."""
    data["effects"][str(5000 + tid)] = commands
    data["techs"][str(tid)] = make_tech(tid, effect_id=5000 + tid, **{
        "age": 2, "producer_id": -1, "civ_id": 1, "required": [101], "name": f"C-Bonus {tid}", **fields})


def tree(data, civ, *commands, team=False):
    """Append commands to the technology tree or team effect of one civilization."""
    key = str(data["civs"][str(civ)]["team_effect_id" if team else "tree_effect_id"])
    data["effects"].setdefault(key, []).extend(commands)


def entry(uid, kind, building, age=3):
    return dict(id=uid, kind=kind, age=age, building_id=building, trigger_tech_id=None, status="ResearchRequired")


def census(data):
    """The same slots as the cache, plus one example of each class outside the tech trees."""
    civs = sorted(int(k) for k in data["civs"])

    def item(uid, **fields):
        row = dict(dict(id=uid, name=f"Object {uid}", type=70, class_id=6, hp=10, hidden=False, start_civs=[], sites=[],
                        displayed_attack=2, reload_s=2.0, links={}, civs=civs, gaia_sites=[], variants={},
                        resources={}), **fields)
        return dict(dict(civ_sites={str(c): row["sites"] for c in civs if row["sites"]}), **row)

    def stated(u):
        """The slot values that a real census reads from the same record."""
        same = ("hp", "class_id", "speed", "los", "capacity", "garrison", "collision", "displayed_attack", "reload_s",
                "range", "min_range", "accuracy")
        return dict({k: u[k] for k in same}, cost=u["cost_entries"], build_times=u["train_locations"],
                    attacks=u["attack_entries"], armors=u["armor_entries"], built_tech=u["built_tech_id"],
                    projectiles=[u["projectiles"], u["max_projectiles"]], blast=[u["blast_radius"], u["blast_level"]])
    rows = {k: item(int(k), name=u["name"], sites=sorted({s for s, _ in u["train_locations"]}), **stated(u))
            for k, u in data["units"].items()}
    rows["74"]["links"] = {"dead": 4001, "transform": 4002}
    extra = {4001: dict(type=30), 4002: {}, 4003: dict(type=10), 4004: dict(type=60),
             4005: dict(start_civs=[1], sites=[12]), 4006: dict(start_civs=[1]), 4007: dict(name="Snake")}
    for uid, fields in extra.items():
        rows[str(uid)] = item(uid, **fields)
    for key in ("66", "285", "123"):
        rows[key] = item(int(key))
    slots = max(map(int, rows)) + 1
    return dict(schema="ab.census.v1", build=data["build"], civs=civs, objects=rows, scope=dict(
        slots={str(i): slots for i in (0, *civs)}, empty=[i for i in range(slots) if str(i) not in rows],
        populated=len(rows), other_civs=[77]))
