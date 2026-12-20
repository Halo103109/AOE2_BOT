"""Synthetic end-to-end round-trip checks from cache fragments through catalog to derive()."""
from __future__ import annotations

from copy import deepcopy
from math import floor
import unittest

from sim import Rules
from sim.civilizations import derive
from sim.combat import damage
from sim.rules import RESOURCES as SIM_RESOURCES
from tools import sim_catalog as catalog
from tools import sim_catalog_effects as fx
from tools import sim_data as data
from tools import sim_profile as base


def make_cost(food=0, wood=0, stone=0, gold=0):
    """Build DAT-order cost dict + entries (0=food, 1=wood, 2=stone, 3=gold)."""
    values = {"food": food, "wood": wood, "stone": stone, "gold": gold}
    entries = [[idx, values[name], 1] for idx, name in enumerate(data.RESOURCES) if values[name]]
    return values, entries


def make_unit(
    uid,
    *,
    name=None,
    kind="unit",
    class_id=6,
    age=1,
    producer_id=12,
    time_s=25,
    cost=(0, 0, 0, 0),
    hp=50,
    speed=1.0,
    los=6.0,
    collision=0.25,
    capacity=10,
    population=1,
    population_space=0,
    garrison=0,
    head_id=-1,
    stack_id=-1,
    attacks=None,
    armors=None,
    displayed_attack=0,
    attack_range=0.0,
    min_range=0.0,
    reload_s=2.0,
    accuracy=100,
    attack_delay_s=0.0,
    projectile_id=-1,
    projectile_speed=None,
    secondary_projectile_speed=None,
    projectiles=1,
    age_variants=None,
):
    cost_dict, cost_entries = make_cost(*cost)
    if kind == "building":
        speed = 0.0
        population = 0
    if armors is None:
        armors = {"3": 0, "4": 0}
    if attacks is None:
        attacks = {}
    record = {
        "id": uid,
        "name": name or f"Unit {uid}",
        "name_zh": f"单位{uid}",
        "kind": kind,
        "class_id": class_id,
        "age": age,
        "producer_id": producer_id,
        "time_s": time_s,
        "train_locations": [[producer_id, time_s]],
        "cost": cost_dict,
        "cost_entries": cost_entries,
        "population": population,
        "population_space": population_space,
        "hp": hp,
        "speed": speed,
        "los": los,
        "garrison": garrison,
        "garrison_firepower": 0,
        "head_id": head_id,
        "stack_id": stack_id,
        "built_tech_id": -1,
        "capacity": capacity,
        "collision": [collision, collision],
        "clearance": [collision, collision],
        "terrain_restriction": 0,
        "range": attack_range,
        "min_range": min_range,
        "reload_s": reload_s,
        "accuracy": accuracy,
        "frame_delay": 0,
        "attack_delay_s": attack_delay_s,
        "projectile_id": projectile_id,
        "projectile_speed": projectile_speed,
        "secondary_projectile_id": -1,
        "secondary_projectile_speed": secondary_projectile_speed,
        "projectiles": projectiles,
        "max_projectiles": projectiles,
        "blast_radius": 0.0,
        "blast_level": 0,
        "displayed_attack": displayed_attack,
        "attacks": attacks,
        "armors": armors,
        "attack_entries": [[int(k), v] for k, v in attacks.items()],
        "armor_entries": [[int(k), v] for k, v in armors.items()],
        "base_armor": 10000,
    }
    if age_variants:
        record["age_variants"] = age_variants
    return record


def make_tech(
    tid,
    *,
    name=None,
    age=1,
    civ_id=-1,
    producer_id=109,
    time_s=30,
    cost=(0, 0, 0, 0),
    required=(),
    required_count=None,
    effect_id=-1,
    research_locations=None,
):
    cost_dict, cost_entries = make_cost(*cost)
    locs = research_locations if research_locations is not None else [[producer_id, time_s]]
    return {
        "id": tid,
        "name": name or f"Tech {tid}",
        "name_zh": f"科技{tid}",
        "age": age,
        "civ_id": civ_id,
        "producer_id": producer_id,
        "time_s": time_s,
        "research_locations": locs,
        "cost": cost_dict,
        "cost_entries": cost_entries,
        "required": list(required),
        "required_count": len(required) if required_count is None else required_count,
        "effect_id": effect_id,
    }


def make_workers():
    return {
        "1001": {"id": 1001, "role": "VMLUM", "tasks": [{"input": 1}]},
        "1002": {"id": 1002, "role": "VFLUM", "tasks": [{"input": 1}]},
        "1003": {"id": 1003, "role": "VMMIN", "tasks": [{"input": 2}]},
        "1004": {"id": 1004, "role": "VFMIN", "tasks": [{"input": 2}]},
        "1005": {"id": 1005, "role": "VMGLD", "tasks": [{"input": 3}]},
        "1006": {"id": 1006, "role": "VFGLD", "tasks": [{"input": 3}]},
    }


def work_commands(resource, factor):
    ids = {"wood": (1001, 1002), "stone": (1003, 1004), "gold": (1005, 1006)}[resource]
    return [[5, uid, -1, 13, factor] for uid in ids]


def build_synthetic_catalog_cache():
    """Build a self-contained synthetic cache accepted by catalog.convert() and catalog.validate()."""
    reference = data.load(base.REFERENCE)
    units = {}

    # Seed every reference alias unit/building with synthetic stats in DAT format.
    for alias, uid in base.ALIASES.items():
        ref = reference["types"][alias]
        is_building = bool(ref.get("footprint"))
        is_water = ref.get("medium") == "water"
        kind = "building" if is_building else ("ship" if is_water else "unit")
        class_id = {
            "worker": 4,
            "infantry": 6,
            "cavalry": 12,
            "archer": 0,
            "skirmisher": 0,
            "siege": 13,
            "ship": 22,
            "building": 3,
        }[ref.get("group", "building" if is_building else "infantry")]
        producer_id = base.ALIASES[ref["producer"]] if ref.get("producer") else 83
        # Reference JSON uses sim order (food, wood, gold, stone); convert to DAT (food, wood, stone, gold).
        rf, rw, rg, rs = ref.get("cost", [0, 0, 0, 0])
        attack = ref.get("attack", 0)
        pierce = bool(ref.get("pierce", False))
        attacks = {}
        if attack:
            attacks["3" if pierce else "4"] = attack
            if alias == "knight":
                attacks["8"] = 3
            elif alias == "archer":
                attacks["15"] = 2
            elif alias == "tower":
                attacks["11"] = 7
        armors = {"3": ref.get("shield", 0), "4": ref.get("armor", 0)}
        if alias == "knight":
            armors["8"] = 0
        elif is_building:
            armors["11"] = 0
        proj_id = 500 if (ref.get("projectile", 0) and uid not in base.CREW) else -1
        proj_speed = ref.get("projectile") if proj_id >= 0 else None
        sec_speed = ref.get("projectile") if (uid in base.CREW and attack) else None
        units[str(uid)] = make_unit(
            uid,
            name=alias.replace("_", " ").title(),
            kind=kind,
            class_id=class_id,
            age=1 if uid == 109 else ref.get("age", 1),
            producer_id=producer_id,
            time_s=ref.get("seconds", 25),
            cost=(rf, rw, rs, rg),
            hp=ref["hp"],
            speed=ref.get("speed", 0),
            los=ref.get("sight", 7),
            collision=ref["footprint"] / 2 if is_building else ref.get("radius", 0.25),
            capacity=ref.get("capacity", 10),
            population=0 if is_building else ref.get("pop", 1),
            population_space=ref.get("housing", 0),
            garrison=ref.get("garrison", 0) or ref.get("transport", 0),
            head_id=621 if uid == 109 else -1,
            attacks=attacks,
            armors=armors,
            displayed_attack=attack,
            attack_range=ref.get("reach", 0.45 if attack else 0.0),
            min_range=ref.get("minimum", 0.0),
            reload_s=ref.get("reload", 2.0),
            accuracy=int(round(ref.get("accuracy", 1) * 100)),
            attack_delay_s=ref.get("windup", 0.0),
            projectile_id=proj_id,
            projectile_speed=proj_speed,
            secondary_projectile_speed=sec_speed,
            projectiles=ref.get("shots", 1),
        )

    # Distinct synthetic four-resource unit cost on castle (82) and knight (38) for gold/stone checks.
    # knight: food=60, wood=40, stone=25, gold=75 -> sim tuple (60, 40, 75, 25)
    units["38"]["cost"], units["38"]["cost_entries"] = make_cost(food=60, wood=40, stone=25, gold=75)
    # tower: food=0, wood=50, stone=125, gold=20 -> sim tuple (0, 50, 20, 125)
    units["79"]["cost"], units["79"]["cost_entries"] = make_cost(food=0, wood=50, stone=125, gold=20)

    # Town Center head unit (621) with age-variant build times (tests head_id age_forms + negative delta).
    units["621"] = make_unit(
        621, name="TC Head", kind="building", class_id=3, age=1, producer_id=83, time_s=150,
        cost=(0, 275, 100, 0), hp=2400, collision=2.0, stack_id=109,
        age_variants={"2": 622, "3": 623, "4": 624},
    )
    units["622"] = make_unit(
        622, name="TC Head Feudal", kind="building", class_id=3, age=2, producer_id=83, time_s=150,
        cost=(0, 275, 100, 0), hp=2400, collision=2.0, stack_id=141,
    )
    units["623"] = make_unit(
        623, name="TC Head Castle", kind="building", class_id=3, age=3, producer_id=83, time_s=140,
        cost=(0, 275, 100, 0), hp=2400, collision=2.0, stack_id=142,
    )
    units["624"] = make_unit(
        624, name="TC Head Imperial", kind="building", class_id=3, age=4, producer_id=83, time_s=140,
        cost=(0, 275, 100, 0), hp=2400, collision=2.0, stack_id=143,
    )

    # Town Center dense age variants (ages 2, 3, 4).
    units["109"]["age_variants"] = {"2": 141, "3": 142, "4": 143}
    for vid, vage, armor, shield, atk, reach, los, housing in (
        (141, 2, 4, 6, 5, 6, 9, 5),
        (142, 3, 5, 7, 6, 6, 10, 5),
        (143, 4, 6, 8, 6, 7, 10, 10),
    ):
        v = deepcopy(units["109"])
        v.pop("age_variants", None)
        v.update(
            id=vid, age=vage, displayed_attack=atk, attacks={"3": atk},
            attack_entries=[[3, atk]], armors={"3": shield, "4": armor, "11": vage - 1},
            armor_entries=[[3, shield], [4, armor], [11, vage - 1]],
            range=reach, los=los, population_space=housing,
        )
        units[str(vid)] = v

    # Barracks sparse age variants (ages 2 and 4 only; age 3 inherits age 2).
    units["12"]["age_variants"] = {"2": 1012, "4": 3012}
    for vid, vage, hp, armor, shield, los in (
        (1012, 2, 1500, 1, 6, 7),
        (3012, 4, 2100, 3, 8, 8),
    ):
        v = deepcopy(units["12"])
        v.pop("age_variants", None)
        v.update(
            id=vid, age=vage, hp=hp, los=los,
            armors={"3": shield, "4": armor, "11": 0},
            armor_entries=[[3, shield], [4, armor], [11, 0]],
        )
        units[str(vid)] = v

    # Ram canonical tech-tree entry (1258) -> mapped to 35 by FORM_IDS.
    units["1258"] = deepcopy(units["35"])
    units["1258"]["id"] = 1258

    # Extra units/buildings for multi-step upgrades, multi-conversion, building upgrades, and civ replacement.
    units["492"] = make_unit(
        492, name="Arbalester", kind="unit", class_id=0, age=4, producer_id=87, time_s=27,
        cost=(0, 25, 0, 45), hp=40, speed=0.96, los=7, attacks={"3": 6, "15": 3},
        armors={"3": 0, "4": 0}, displayed_attack=6, attack_range=5, reload_s=2.0,
        accuracy=90, projectile_id=500, projectile_speed=7.0,
    )
    units["21"] = make_unit(
        21, name="War Galley", kind="ship", class_id=22, age=3, producer_id=45, time_s=36,
        cost=(0, 90, 0, 30), hp=135, speed=1.43, los=8, collision=0.45, attacks={"3": 7},
        armors={"3": 6, "4": 0}, displayed_attack=7, attack_range=6, reload_s=3.0,
        accuracy=90, projectile_id=500, projectile_speed=7.0,
    )
    units["1103"] = make_unit(
        1103, name="Fire Galley", kind="ship", class_id=22, age=2, producer_id=45, time_s=60,
        cost=(0, 75, 0, 45), hp=100, speed=1.3, los=6, collision=0.45, attacks={"3": 1},
        armors={"3": 4, "4": 0}, displayed_attack=1, attack_range=2.5, reload_s=0.25,
        accuracy=0, projectile_id=500, projectile_speed=7.0,
    )
    units["234"] = make_unit(
        234, name="Guard Tower", kind="building", class_id=3, age=3, producer_id=83, time_s=80,
        cost=(0, 50, 125, 0), hp=1500, los=10, collision=1.0, garrison=5,
        attacks={"3": 7}, armors={"3": 8, "4": 2, "11": 0}, displayed_attack=7,
        attack_range=8, min_range=1, reload_s=2.0, projectile_id=500, projectile_speed=7.0,
    )
    units["235"] = make_unit(
        235, name="Keep", kind="building", class_id=3, age=4, producer_id=83, time_s=80,
        cost=(0, 50, 125, 0), hp=2250, los=10, collision=1.0, garrison=5,
        attacks={"3": 8}, armors={"3": 9, "4": 3, "11": 0}, displayed_attack=8,
        attack_range=8, min_range=1, reload_s=2.0, projectile_id=500, projectile_speed=7.0,
    )
    units["155"] = make_unit(
        155, name="Fortified Wall", kind="building", class_id=3, age=3, producer_id=83, time_s=8,
        cost=(0, 0, 5, 0), hp=1800, los=2, collision=0.5, armors={"3": 12, "4": 12, "11": 0},
    )
    units["104"] = make_unit(
        104, name="Monastery", kind="building", class_id=3, age=3, producer_id=83, time_s=40,
        cost=(0, 175, 0, 0), hp=2100, los=6, collision=1.5, armors={"3": 7, "4": 0, "11": 0},
    )
    units["1806"] = make_unit(
        1806, name="Fortified Church", kind="building", class_id=3, age=3, producer_id=83, time_s=45,
        cost=(0, 200, 0, 0), hp=2100, los=6, collision=1.5, garrison=10,
        attacks={"3": 6}, armors={"3": 8, "4": 1, "11": 0}, displayed_attack=6,
        attack_range=6, reload_s=2.0, projectile_id=-1, secondary_projectile_speed=7.5,
    )
    units["209"] = make_unit(
        209, name="University", kind="building", class_id=3, age=3, producer_id=83, time_s=60,
        cost=(0, 200, 0, 0), hp=2100, los=6, collision=2.0, armors={"3": 7, "4": 0, "11": 0},
    )
    units["1734"] = make_unit(
        1734, name="Folwark", kind="building", class_id=3, age=1, producer_id=83, time_s=40,
        cost=(0, 125, 0, 0), hp=900, los=6, collision=1.5, armors={"3": 7, "4": 0, "11": 0},
    )
    units["2556"] = make_unit(
        2556, name="Settlement", kind="building", class_id=3, age=1, producer_id=83, time_s=50,
        cost=(0, 125, 0, 0), hp=1200, los=7, collision=1.5, population_space=5,
        armors={"3": 7, "4": 1, "11": 0},
    )
    units["1251"] = make_unit(
        1251, name="Krepost", kind="building", class_id=3, age=3, producer_id=83, time_s=150,
        cost=(0, 0, 350, 0), hp=2600, los=11, collision=1.5, garrison=20,
        attacks={"3": 9}, armors={"3": 11, "4": 8, "11": 0}, displayed_attack=9,
        attack_range=7, min_range=1, reload_s=2.0, projectile_id=500, projectile_speed=8.0,
    )

    techs = {}
    effects = {}

    def add_tech(tid, cmds, **kwargs):
        eid = 5000 + tid
        effects[str(eid)] = cmds
        techs[str(tid)] = make_tech(tid, effect_id=eid, **kwargs)

    # Age techs (101, 102, 103); Feudal (101) also adds a direct scout combat boost.
    add_tech(101, [[4, 448, -1, 9, 4 * 256 + 2], [5, 448, -1, 5, 1.2]],
             name="Feudal Age", age=1, producer_id=109, time_s=130, cost=(500, 0, 0, 0))
    add_tech(102, [], name="Castle Age", age=2, producer_id=109, time_s=160, cost=(800, 0, 0, 200))
    add_tech(103, [], name="Imperial Age", age=3, producer_id=109, time_s=190, cost=(1000, 0, 120, 800))

    # Gather rate techs (wood, gold, stone).
    for tid, res, factor, prod, age in (
        (202, "wood", 1.2, 562, 2),
        (203, "wood", 1.2, 562, 3),
        (221, "wood", 1.1, 562, 4),
        (55, "gold", 1.15, 584, 2),
        (182, "gold", 1.15, 584, 3),
        (278, "stone", 1.15, 584, 2),
        (279, "stone", 1.15, 584, 3),
    ):
        add_tech(tid, work_commands(res, factor), age=age, producer_id=prod, time_s=25, cost=(100, 50, 0, 0))

    # Farm supply techs (14, 13, 12); heavy_plow (13) includes an extra ignored villager command.
    add_tech(14, [[1, 36, 1, -1, 75.0]], age=2, producer_id=68, time_s=20, cost=(75, 75, 0, 0))
    add_tech(13, [[1, 36, 1, -1, 125], [4, 83, -1, 14, 1]],
             age=3, producer_id=68, time_s=40, cost=(125, 125, 0, 0), required=[14])
    add_tech(12, [[1, 36, 1, -1, 175]],
             age=4, producer_id=68, time_s=70, cost=(250, 250, 0, 0), required=[13])

    # Featured combat/economy/production techs with explicit hand-verifiable commands.
    featured = {
        67: ([[4, -1, 6, 9, 4 * 256 + 1], [4, -1, 12, 9, 4 * 256 + 2],
              [4, -1, 12, 9, 8 * 256 + 5], [4, -1, 12, 9, 3 * 256 + 4]], 103, 2, (150, 0, 0, 0)),
        81: ([[4, -1, 12, 8, 4 * 256 + 1], [4, -1, 12, 8, 3 * 256 + 2],
              [4, -1, 12, 8, 8 * 256 + 9]], 103, 2, (150, 0, 0, 0)),
        199: ([[4, -1, 0, 9, 3 * 256 + 1], [4, -1, 0, 12, 1], [4, 79, -1, 9, 3 * 256 + 1],
               [4, 79, -1, 12, 1], [5, 79, -1, 5, 1.2]], 103, 2, (100, 0, 0, 50)),
        435: ([[4, -1, 12, 0, 20]], 101, 2, (150, 0, 0, 100)),
        213: ([[5, 83, -1, 5, 1.1], [4, 83, -1, 14, 3], [4, 38, -1, 14, 3]], 109, 2, (175, 50, 0, 0)),
        249: ([[5, 83, -1, 5, 1.1], [4, 83, -1, 14, 7]], 109, 3, (300, 200, 0, 0)),
        315: ([[5, 101, -1, 13, 1.33], [5, 12, -1, 13, 1.33]], 82, 4, (150, 0, 0, 150)),
        373: ([[5, 539, -1, 104, 0.8], [5, 539, -1, 101, 0.75]], 45, 4, (1000, 0, 0, 300)),
        47: ([[4, 4, -1, 9, 3 * 256 + 1]], 209, 4, (300, 0, 0, 200)),
    }
    for tid, (cmds, prod, age, tcost) in featured.items():
        add_tech(tid, cmds, age=age, producer_id=prod, time_s=30, cost=tcost)

    # Fill remaining ACTIVE_RESEARCH techs with minimal valid effects so catalog.convert succeeds.
    for tid in sorted(catalog.ACTIVE_RESEARCH - set(int(k) for k in techs)):
        add_tech(tid, [[4, 74, -1, 1, 1]], age=2, producer_id=103, time_s=20, cost=(50, 0, 0, 0))

    # Upgrade techs (unit direct, unit shadow, multi-conversion, and building upgrades).
    add_tech(197, [[3, 93, 358, -1, 0]], age=3, producer_id=12, time_s=35, cost=(160, 0, 0, 90))
    add_tech(100, [[3, 4, 24, -1, 0]], age=3, producer_id=87, time_s=35, cost=(175, 0, 0, 100))
    add_tech(98, [[3, 7, 6, -1, 0]], age=3, producer_id=87, time_s=50, cost=(0, 230, 0, 130))
    # Shadow upgrade: visible tech 237 unlocks hidden tech 9237 which issues op=3 24 -> 492.
    add_tech(237, [], age=4, producer_id=87, time_s=50, cost=(350, 0, 0, 300))
    add_tech(9237, [[3, 24, 492, -1, 0]], age=4, producer_id=-1, time_s=1, required=[237], required_count=1)
    # Multi-conversion tech 34: galley (539) -> war_galley (21) AND fire_galley (1103) -> fire_ship (529).
    add_tech(34, [[3, 539, 21, -1, 0], [3, 1103, 529, -1, 0]], age=3, producer_id=45, time_s=50, cost=(230, 0, 0, 100))
    # Building upgrades (BUILDING_UPGRADES): 140 (tower->guard_tower), 63 (guard_tower->keep), 194 (wall->fortified_wall).
    add_tech(140, [[3, 79, 234, -1, 0]], age=3, producer_id=209, time_s=30, cost=(100, 250, 0, 0))
    add_tech(63, [[3, 234, 235, -1, 0]], age=4, producer_id=209, time_s=75, cost=(500, 350, 120, 200))
    add_tech(194, [[3, 117, 155, -1, 0]], age=3, producer_id=209, time_s=50, cost=(200, 100, 0, 0))

    triggers = {
        "358": {"trigger": 197, "via": [197], "relation": "upgrade"},
        "24": {"trigger": 100, "via": [100], "relation": "upgrade"},
        "6": {"trigger": 98, "via": [98], "relation": "upgrade"},
        "492": {"trigger": 9237, "via": [9237], "relation": "upgrade"},
        "21": {"trigger": 34, "via": [34], "relation": "upgrade"},
        "529": {"trigger": 34, "via": [34], "relation": "upgrade"},
    }

    # Passive BASE_BONUSES (all 30 IDs). Attach test bonuses to civ 1 (alpha) and civ 2 (beta).
    for tid in sorted(fx.BASE_BONUSES):
        if tid == 300:
            # Civ 1 passive gold rate x1.2.
            add_tech(tid, work_commands("gold", 1.2), name="C-Bonus Gold", civ_id=1, producer_id=-1, time_s=1)
        elif tid == 385:
            # Civ 2 passive wood rate x1.15.
            add_tech(tid, work_commands("wood", 1.15), name="C-Bonus Wood", civ_id=2, producer_id=-1, time_s=1)
        elif tid == 284:
            # Civ 1 passive unit cost/stat bonuses:
            # knight: gold cost *0.8 (attr 105), stone cost *0.6 (attr 106), hp *1.2 (attr 0), reload *0.85 (attr 10)
            # archer: hp *1.15 (30 * 1.15 = 34.5 -> half-up 35)
            # barracks: hp *1.2 (tests passive multiplier before additive age_forms delta)
            add_tech(
                tid,
                [
                    [5, 38, -1, 105, 0.8],
                    [5, 38, -1, 106, 0.6],
                    [5, 38, -1, 0, 1.2],
                    [5, 38, -1, 10, 0.85],
                    [5, 4, -1, 0, 1.15],
                    [5, 12, -1, 0, 1.2],
                ],
                name="C-Bonus CombatCost", civ_id=1, producer_id=-1, time_s=1,
            )
        elif tid == 301:
            # Civ 2 passive all-resource + gold-only cost multiplier on tower (79):
            # attr 100 *0.75 + attr 105 *0.8 => wood *0.75, stone *0.75, gold *0.6 (0.75*0.8), food stays 0.
            add_tech(
                tid,
                [[5, 79, -1, 100, 0.75], [5, 79, -1, 105, 0.8]],
                name="C-Bonus TowerDiscount", civ_id=2, producer_id=-1, time_s=1,
            )
        else:
            add_tech(tid, [], name=f"C-Bonus Stub {tid}", civ_id=1, producer_id=-1, time_s=1)

    # Civilization tech-tree effects:
    # Civ 1 (alpha): imperial (103) stone cost (resource 2) *0.5, gold cost (resource 3) *0.75, time *0.8;
    #                upgrade_keep (63) all resources (resource -1) *0.67.
    effects["9001"] = [
        [101, 103, 2, 2, 0.5],
        [101, 103, 3, 2, 0.75],
        [103, 103, -1, 2, 0.8],
        [101, 63, -1, 2, 0.67],
        [101, 103, 0, 1, 50],   # mode=1 (add), ignored
        [101, 103, 0, 2, 0],    # factor=0, ignored
    ]
    # Civ 2 (beta): free_housing (no house 70; resource 4 += 200) and monastery -> fortified_church replacement.
    effects["9002"] = [[1, 4, 1, -1, 200]]
    # Civ 3 (gamma): no naval upgrade targets (disables medium_warships).
    effects["9003"] = []

    base_unit_ids = [
        1258 if uid == 35 else uid
        for uid in sorted(set(base.ALIASES.values()) | {492, 21, 1103, 234, 235, 155, 104, 209, 1734, 2556, 1251})
    ]
    all_tech_ids = sorted(catalog.ACTIVE_RESEARCH | {197, 100, 98, 237, 34, 140, 63, 194})

    def make_entries(unit_ids, tech_ids):
        rows = []
        for uid in unit_ids:
            u = units[str(uid)]
            rows.append({
                "id": uid,
                "kind": "building" if u["kind"] == "building" else "unit",
                "age": u["age"],
                "building_id": u["producer_id"],
                "trigger_tech_id": None,
                "status": "ResearchRequired",
            })
        for tid in tech_ids:
            t = techs[str(tid)]
            rows.append({
                "id": tid,
                "kind": "tech",
                "age": t["age"],
                "building_id": t["producer_id"],
                "trigger_tech_id": None,
                "status": "ResearchRequired",
            })
        return rows

    beta_units = [u for u in base_unit_ids if u not in (70, 104, 529, 235)] + [1806]
    gamma_units = [u for u in base_unit_ids if u not in (21, 529)]

    civs = {
        "1": {"id": 1, "name": "Alpha", "tree": "ALPHA", "tree_effect_id": 9001, "team_effect_id": -1,
              "entries": make_entries(base_unit_ids, all_tech_ids)},
        "2": {"id": 2, "name": "Beta", "tree": "BETA", "tree_effect_id": 9002, "team_effect_id": -1,
              "entries": make_entries(beta_units, all_tech_ids)},
        "3": {"id": 3, "name": "Gamma", "tree": "GAMMA", "tree_effect_id": 9003, "team_effect_id": -1,
              "entries": make_entries(gamma_units, all_tech_ids)},
    }

    cache = {
        "schema": 1,
        "build": 999999,
        "units": units,
        "techs": techs,
        "effects": effects,
        "civs": civs,
        "lines": {"1": [4, 24, 492], "2": [539, 21], "3": [79, 234, 235]},
        "triggers": triggers,
        "economy": {"workers": make_workers(), "nodes": {}, "drops": {}},
    }
    return cache, reference


class SyntheticCatalogEffectRoundtripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.reference = build_synthetic_catalog_cache()
        cls.doc, cls.index = catalog.convert(cls.cache, cls.reference)
        cls.rules = catalog.validate(cls.doc, cls.index)

    def test_synthetic_catalog_validates_and_roundtrips_without_local_build(self):
        report = catalog.coverage(self.doc, self.index)
        self.assertEqual(report["source_build"], 999999)
        self.assertEqual(report["civilizations"]["indexed"], 3)
        self.assertEqual(report["civilizations"]["derived_through_age_four"], 3)
        self.assertEqual(report["civilizations"]["with_housing_override"], 1)
        self.assertEqual(report["civilizations"]["with_replacements"], 1)
        self.assertEqual(self.index["unit_keys"]["id1258"], "ram")
        self.assertEqual(self.index["unit_keys"]["id143"], "town_center")
        self.assertEqual(self.index["unit_keys"]["id624"], "town_center")
        reloaded = Rules.from_dict(deepcopy(self.rules.export()))
        self.assertEqual(reloaded.fingerprint, self.rules.fingerprint)

    def test_resource_order_gold_vs_stone_across_unit_and_tech_costs(self):
        # Verify DAT resource order (food, wood, stone, gold) vs sim order (food, wood, gold, stone).
        self.assertEqual(data.RESOURCES, ("food", "wood", "stone", "gold"))
        self.assertEqual(SIM_RESOURCES, ("food", "wood", "gold", "stone"))

        # Base costs parsed into sim tuple order: (food, wood, gold, stone).
        self.assertEqual(self.rules.types["knight"].cost, (60, 40, 75, 25))
        self.assertEqual(self.rules.types["tower"].cost, (0, 50, 20, 125))
        self.assertEqual(self.rules.techs["imperial"].cost, (1000, 0, 800, 120))
        self.assertEqual(self.rules.techs["upgrade_keep"].cost, (500, 350, 200, 120))

        # Civ alpha:
        # - knight: attr 105 (gold) *0.8 -> 75*0.8=60, attr 106 (stone) *0.6 -> 25*0.6=15
        # - imperial: op=101 resource=2 (DAT stone!) *0.5 -> 120*0.5=60 at sim index 3;
        #             op=101 resource=3 (DAT gold!) *0.75 -> 800*0.75=600 at sim index 2;
        #             op=103 seconds *0.8 -> 190*0.8=152.0
        # - upgrade_keep: op=101 resource=-1 *0.67 -> floor(q*0.67 + 0.5) on all four resources
        types_a, techs_a, _, _, _, _ = derive(self.rules, "alpha")
        self.assertEqual(types_a["knight"].cost, (60, 40, 60, 15))
        self.assertEqual(techs_a["imperial"].cost, (1000, 0, 600, 60))
        self.assertAlmostEqual(techs_a["imperial"].seconds, 190 * 0.8)
        self.assertEqual(
            techs_a["upgrade_keep"].cost,
            tuple(floor(q * 0.67 + 0.5) for q in (500, 350, 200, 120)),
        )
        self.assertEqual(techs_a["upgrade_keep"].cost, (335, 235, 134, 80))

        # Civ beta: tower gets attr 100 (*0.75) + attr 105 (*0.8) in one passive effect ->
        # wood: floor(50*0.75+0.5)=38, gold: floor(20*0.6+0.5)=12, stone: floor(125*0.75+0.5)=94, food=0.
        types_b, techs_b, _, _, _, _ = derive(self.rules, "beta")
        self.assertEqual(types_b["tower"].cost, (0, 38, 12, 94))
        # Unmodified seat/base rules keep original values.
        self.assertEqual(types_b["knight"].cost, (60, 40, 75, 25))
        self.assertEqual(techs_b["imperial"].cost, (1000, 0, 800, 120))
        self.assertEqual(self.rules.types["knight"].cost, (60, 40, 75, 25))

    def test_combat_stat_modifiers_paired_classes_rounding_and_conscription(self):
        base_knight = self.rules.types["knight"]
        base_archer = self.rules.types["archer"]
        base_tower = self.rules.types["tower"]
        base_galley = self.rules.types["galley"]

        types_a, _, _, _, _, _ = derive(
            self.rules,
            "alpha",
            ["forging", "scale", "fletching", "bloodlines", "conscription", "shipwright"],
        )

        # Knight: passive hp*1.2 (100->120) + bloodlines (+20 -> 140); reload 1.8*0.85=1.53;
        # forging +2 melee attack (class 4 only; class 8 and class 3 ignored);
        # scale +1 armor (class 4) +2 shield (class 3); class 8 armor ignored;
        # conscription (producer=stable, work rate 1.33) -> seconds * round(1/1.33, 6).
        k = types_a["knight"]
        self.assertEqual(k.hp, 140)
        self.assertAlmostEqual(k.reload, 1.8 * 0.85)
        self.assertEqual(k.attack, base_knight.attack + 2)
        self.assertEqual(dict(k.attacks), {4: base_knight.attack + 2, 8: 3})
        self.assertEqual(k.armor, base_knight.armor + 1)
        self.assertEqual(k.shield, base_knight.shield + 2)
        self.assertEqual(dict(k.armors), {4: base_knight.armor + 1, 3: base_knight.shield + 2, 8: 0})
        self.assertAlmostEqual(k.seconds, base_knight.seconds * round(1 / 1.33, 6))

        # Archer: passive hp*1.15 -> 30*1.15 = 34.5 -> half-up 35; fletching +1 attack (class 3) +1 reach;
        # producer=range was NOT targeted by conscription, so train seconds stay unchanged.
        a = types_a["archer"]
        self.assertEqual(a.hp, 35)
        self.assertEqual(a.attack, base_archer.attack + 1)
        self.assertEqual(dict(a.attacks), {3: base_archer.attack + 1, 15: 2})
        self.assertEqual(a.reach, base_archer.reach + 1)
        self.assertEqual(a.seconds, base_archer.seconds)

        # Tower: fletching adds +1 pierce attack (class 3) and +1 reach, while speed*1.2 is ignored on buildings.
        t = types_a["tower"]
        self.assertEqual(t.attack, base_tower.attack + 1)
        self.assertEqual(dict(t.attacks), {3: base_tower.attack + 1, 11: 7})
        self.assertEqual(t.reach, base_tower.reach + 1)
        self.assertEqual(t.speed, 0)

        # Shipwright: galley wood cost *0.8 (90->72), gold unchanged (30), train seconds *0.75 (45->33.75).
        g = types_a["galley"]
        self.assertEqual(g.cost, (0, 72, 30, 0))
        self.assertAlmostEqual(g.seconds, base_galley.seconds * 0.75)

        # Cross-check paired-class damage() on derived specs vs base specs:
        # knight vs knight: base (10-2)+(3-0)=11 -> derived (12-3)+(3-0)=12
        # archer vs knight: base (4-2)=2 -> derived (5-4)=1 (class 15 absent from knight armors)
        self.assertEqual(damage(base_knight, base_knight), 11)
        self.assertEqual(damage(k, k), 12)
        self.assertEqual(damage(base_archer, base_knight), 2)
        self.assertEqual(damage(a, k), 1)

        # Conscription does not change producer building build time itself.
        self.assertEqual(types_a["stable"].seconds, self.rules.types["stable"].seconds)

    def test_gather_rates_villager_capacity_and_farm_supplies_hand_verified(self):
        base_rates = self.rules.rates
        # Civ alpha has passive gold x1.2 (tid 300) + gold_mining (1.15) + gold_shaft_mining (1.15)
        # + stone_mining (1.15) + stone_shaft_mining (1.15) + farm techs + wheelbarrow + hand_cart.
        types_a, _, rates_a, supplies_a, _, _ = derive(
            self.rules,
            "alpha",
            [
                "gold_mining",
                "gold_shaft_mining",
                "stone_mining",
                "stone_shaft_mining",
                "horse_collar",
                "heavy_plow",
                "crop_rotation",
                "wheelbarrow",
                "hand_cart",
            ],
        )
        self.assertAlmostEqual(rates_a["gold"], base_rates["gold"] * 1.2 * 1.15 * 1.15)
        self.assertAlmostEqual(rates_a["stone"], base_rates["stone"] * 1.15 * 1.15)
        self.assertAlmostEqual(rates_a["wood"], base_rates["wood"])
        self.assertAlmostEqual(rates_a["food"], base_rates["food"])

        # Farm supplies: 175 + 75 + 125 + 175 = 550; heavy_plow extra villager capacity +1 was not applied.
        self.assertEqual(supplies_a["farm"], ("food", 550))
        self.assertEqual(self.index["techs"]["heavy_plow"]["skipped"], {"other_farm_effects_not_applied": True})

        # Villager: speed 0.8 * 1.1 * 1.1 = 0.968; capacity 10 + 3 + 7 = 20.
        # Non-gatherer (knight) ignores attr 14 capacity increase.
        self.assertAlmostEqual(types_a["villager"].speed, self.rules.types["villager"].speed * 1.1 * 1.1)
        self.assertEqual(types_a["villager"].capacity, 20)
        self.assertEqual(types_a["knight"].capacity, self.rules.types["knight"].capacity)

        # Civ beta has passive wood x1.15 (tid 385) + double_bit_axe (1.2) + bow_saw (1.2) + two_man_saw (1.1).
        _, _, rates_b, _, _, _ = derive(self.rules, "beta", ["double_bit_axe", "bow_saw", "two_man_saw"])
        self.assertAlmostEqual(rates_b["wood"], base_rates["wood"] * 1.15 * 1.2 * 1.2 * 1.1)
        self.assertAlmostEqual(rates_b["gold"], base_rates["gold"])

    def test_worker_rate_rejects_swapped_gold_and_stone_task_inputs(self):
        # DAT input 2 is stone and input 3 is gold. Swapping them must raise ValueError.
        bad_gold = {
            "techs": {"55": {"id": 55, "effect_id": 1}},
            "effects": {"1": [[5, 1, -1, 13, 1.15], [5, 2, -1, 13, 1.15]]},
            "economy": {
                "workers": {
                    "1": {"role": "VMGLD", "tasks": [{"input": 2}]},
                    "2": {"role": "VFGLD", "tasks": [{"input": 2}]},
                }
            },
        }
        self.assertRaises(ValueError, fx.worker_rate, bad_gold, 55)

        bad_stone = {
            "techs": {"278": {"id": 278, "effect_id": 1}},
            "effects": {"1": [[5, 1, -1, 13, 1.15], [5, 2, -1, 13, 1.15]]},
            "economy": {
                "workers": {
                    "1": {"role": "VMMIN", "tasks": [{"input": 3}]},
                    "2": {"role": "VFMIN", "tasks": [{"input": 3}]},
                }
            },
        }
        self.assertRaises(ValueError, fx.worker_rate, bad_stone, 278)

        # Invalid farm yield (fractional or duplicate) must fail.
        bad_farm = {"techs": {"14": {"id": 14, "effect_id": 1}}, "effects": {"1": [[1, 36, 1, -1, 75.5]]}}
        self.assertRaises(ValueError, fx.farm_bonus, bad_farm, 14)

    def test_building_age_deltas_dense_sparse_negative_and_civ_composition(self):
        # Step through ages 2, 3, 4 on neutral seat (no civ modifier) and verify exact variant stats.
        t2, _, _, _, _, _ = derive(self.rules, "", ["feudal"])
        t3, _, _, _, _, _ = derive(self.rules, "", ["feudal", "castle_age"])
        t4, _, _, _, _, _ = derive(self.rules, "", ["feudal", "castle_age", "imperial"])

        # Town Center dense variants + head_id build-time negative delta (150 -> 140 at age 3).
        for derived_types, exp_armor, exp_shield, exp_atk, exp_reach, exp_los, exp_sec, exp_house in (
            (t2, 4, 6, 5, 6, 9, 150, 5),
            (t3, 5, 7, 6, 6, 10, 140, 5),
            (t4, 6, 8, 6, 7, 10, 140, 10),
        ):
            tc = derived_types["town_center"]
            self.assertEqual((tc.armor, tc.shield, tc.attack, tc.reach, tc.sight, tc.seconds, tc.housing),
                             (exp_armor, exp_shield, exp_atk, exp_reach, exp_los, exp_sec, exp_house))
            self.assertEqual(dict(tc.attacks)[3], exp_atk)
            # Base armor classes 3 and 4 track deltas; non-base building class 11 stays at Dark Age value 0.
            self.assertEqual(dict(tc.armors), {3: exp_shield, 4: exp_armor, 11: 0})

        # Barracks sparse variants: age 2 (+300 hp, +1 armor/shield, +1 sight), age 3 unchanged, age 4 (+600 hp, +2 armor/shield, +1 sight).
        self.assertEqual((t2["barracks"].hp, t2["barracks"].armor, t2["barracks"].shield, t2["barracks"].sight),
                         (1500, 1, 6, 7))
        self.assertEqual((t3["barracks"].hp, t3["barracks"].armor, t3["barracks"].shield, t3["barracks"].sight),
                         (1500, 1, 6, 7))
        self.assertEqual((t4["barracks"].hp, t4["barracks"].armor, t4["barracks"].shield, t4["barracks"].sight),
                         (2100, 3, 8, 8))

        # Feudal Age tech also applied its direct scout command (+2 melee attack, *1.2 speed).
        self.assertEqual(t2["scout"].attack, self.rules.types["scout"].attack + 2)
        self.assertAlmostEqual(t2["scout"].speed, self.rules.types["scout"].speed * 1.2)

        # Civ alpha passive barracks hp*1.2 applies before additive age deltas:
        # dark: 1200*1.2 = 1440 -> feudal: 1440+300 = 1740 -> imperial: 1740+600 = 2340.
        a4, _, _, _, _, _ = derive(self.rules, "alpha", ["feudal", "castle_age", "imperial"])
        self.assertEqual(a4["barracks"].hp, 2340)

        # Incompatible age variant footprint must be rejected by age_forms.
        bad_cache = deepcopy(self.cache)
        bad_cache["units"]["1012"]["collision"] = [2.0, 2.0]
        self.assertRaisesRegex(ValueError, "incompatible age variant", catalog.convert, bad_cache, self.reference)

    def test_upgrade_chains_multi_conversion_building_upgrades_and_civ_replacements(self):
        # Alpha has all unit/building upgrade chains enabled.
        _, _, _, _, aliases_a, disabled_a = derive(
            self.rules,
            "alpha",
            ["crossbows", "upgrade_arbalester", "medium_warships", "upgrade_guard_tower", "upgrade_keep", "upgrade_wall"],
        )
        self.assertEqual(aliases_a["archer"], "arbalester")
        self.assertEqual(aliases_a["crossbowman"], "arbalester")
        self.assertEqual(aliases_a["galley"], "war_galley")
        self.assertEqual(aliases_a["fire_galley"], "fire_ship")
        self.assertEqual(aliases_a["tower"], "keep")
        self.assertEqual(aliases_a["guard_tower"], "keep")
        self.assertEqual(aliases_a["wall"], "fortified_wall")
        self.assertNotIn("arbalester", disabled_a)
        self.assertIn("upgrade_arbalester", self.rules.types["arbalester"].requires)
        self.assertIn("upgrade_guard_tower", self.rules.types["guard_tower"].requires)
        self.assertIn("upgrade_keep", self.rules.types["keep"].requires)

        # Beta: free_housing=True (no house), monastery -> fortified_church replacement,
        # fire_ship disabled (partial multi-conversion on medium_warships), keep disabled.
        self.assertTrue(self.rules.civilizations["beta"].free_housing)
        self.assertTrue(self.rules.types["fortified_church"].needs_crew)
        self.assertAlmostEqual(self.rules.types["fortified_church"].projectile, 7.5)

        _, _, _, _, aliases_b0, disabled_b = derive(self.rules, "beta")
        self.assertEqual(aliases_b0, {"monastery": "fortified_church"})
        self.assertIn("house", disabled_b)
        self.assertIn("monastery", disabled_b)
        self.assertIn("fire_ship", disabled_b)
        self.assertIn("keep", disabled_b)
        self.assertIn("upgrade_keep", disabled_b)
        self.assertNotIn("medium_warships", disabled_b)

        _, _, _, _, aliases_b1, _ = derive(self.rules, "beta", ["medium_warships", "upgrade_guard_tower"])
        self.assertEqual(aliases_b1["monastery"], "fortified_church")
        self.assertEqual(aliases_b1["galley"], "war_galley")
        self.assertEqual(aliases_b1["tower"], "guard_tower")
        self.assertNotIn("fire_galley", aliases_b1)

        # Also verify upgrade tech + stat tech composition is independent of research order.
        types_1, _, _, _, aliases_1, _ = derive(self.rules, "alpha", ["fletching", "crossbows", "upgrade_arbalester"])
        types_2, _, _, _, aliases_2, _ = derive(self.rules, "alpha", ["crossbows", "upgrade_arbalester", "fletching"])
        self.assertEqual(aliases_1, aliases_2)
        self.assertEqual(types_1["arbalester"], types_2["arbalester"])
        self.assertEqual(types_1["arbalester"].attack, self.rules.types["arbalester"].attack + 1)
        self.assertEqual(dict(types_1["arbalester"].attacks), {3: self.rules.types["arbalester"].attack + 1, 15: 3})

        # Gamma: both naval upgrade targets (war_galley and fire_ship) absent -> medium_warships disabled.
        _, _, _, _, _, disabled_g = derive(self.rules, "gamma")
        self.assertIn("medium_warships", disabled_g)
        self.assertRaises(ValueError, derive, self.rules, "gamma", ["medium_warships"])

    def test_effect_rounding_order_combined_vs_sequential_cost_and_mixed_add_multiply(self):
        # Small standalone fragment checking exact arithmetic contracts of translate() + derive():
        # 1) Same effect combines cost factors (0.5 * 0.5 = 0.25 -> floor(45*0.25+0.5)=11),
        #    while two sequential effects round half-up at each step (45->23->12).
        # 2) Same effect with both add (+10) and multiply (*1.15) computes base*1.15 + 10.
        cache = {
            "units": {"1": {"class_id": 6}},
            "techs": {
                "901": {"id": 901, "effect_id": 901},
                "902": {"id": 902, "effect_id": 902},
                "903": {"id": 903, "effect_id": 903},
            },
            "effects": {
                "901": [
                    [5, 1, -1, 103, 0.5],
                    [5, 1, -1, 103, 0.5],
                    [4, 1, -1, 0, 10],
                    [5, 1, -1, 0, 1.15],
                    [5, 1, -1, 14, 1.25],
                ],
                "902": [[5, 1, -1, 103, 0.5]],
                "903": [[5, 1, -1, 103, 0.5]],
            },
        }
        specs_raw = {
            "tester": {
                "hp": 30,
                "gathers": ["food"],
                "capacity": 10,
                "cost": {"food": 45, "wood": 0, "stone": 0, "gold": 0},
            }
        }
        p10, _ = fx.research(cache, {1: "tester"}, specs_raw, 901)
        p11, _ = fx.research(cache, {1: "tester"}, specs_raw, 902)
        p12, _ = fx.research(cache, {1: "tester"}, specs_raw, 903)

        rules = Rules.from_dict({
            "schema": "sim.rules.v1",
            "label": "synthetic-rounding",
            "types": {
                "base": {"hp": 100, "footprint": 2},
                "tester": {
                    "hp": 30,
                    "gathers": ["food"],
                    "capacity": 10,
                    "cost": [45, 0, 0, 0],
                    "producer": "base",
                    "seconds": 10,
                },
            },
            "techs": {
                "combined": {"producer": "base", "age": 1, "seconds": 5, "cost": [0, 0, 0, 0], **p10},
                "step1": {"producer": "base", "age": 1, "seconds": 5, "cost": [0, 0, 0, 0], **p11},
                "step2": {"producer": "base", "age": 1, "seconds": 5, "cost": [0, 0, 0, 0], **p12},
            },
        })
        t_combined, _, _, _, _, _ = derive(rules, "", ["combined"])
        t_seq, _, _, _, _, _ = derive(rules, "", ["step1", "step2"])
        self.assertEqual(t_combined["tester"].cost[0], 11)
        self.assertEqual(t_combined["tester"].hp, floor(30 * 1.15 + 10 + 0.5))
        self.assertEqual(t_combined["tester"].hp, 45)
        # Integral half-up rounding on multiplicative carry capacity: 10 * 1.25 = 12.5 -> 13.
        self.assertEqual(t_combined["tester"].capacity, 13)
        self.assertEqual(t_seq["tester"].cost[0], 12)


if __name__ == "__main__":
    unittest.main()
