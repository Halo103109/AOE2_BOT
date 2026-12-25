"""Synthetic public tests for version-bound wildlife conversion, RMS extraction, and SIM PR #106 reader.

No real game files, no real DAT numbers, and no demo-value fallbacks. All synthetic stats are
explicitly fabricated public stand-ins chosen to exercise schema, provenance, error refusal,
cross-version rule binding, map completeness, and real SIM setup/accounting parity.
"""
from __future__ import annotations

import contextlib
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

from tools import dat_strict
from tools import sim_data as data
from tools import sim_wildlife as sw
from tools import wildlife_rms as rms

BUILD = 999137
DAT_BYTES = b"synthetic-public-dat-v137"
DAT_SHA = sha256(DAT_BYTES).hexdigest()
OPEN_RMS_BODY = """/* Synthetic public map script for open terrain */
#const SYN_HERD_A 9001
#const SYN_HERD_B 9002
#const SYN_HERD_C 9003
#const SYN_PREY   9010
#const SYN_BOAR_A 9020
#const SYN_BOAR_B 9021
#const SYN_WOLF_A 9030
#const SYN_WOLF_B 9031

start_random
  percent_chance 34
    #const HERD_PICK 9001
  percent_chance 33
    #const HERD_PICK 9002
  percent_chance 33
    #const HERD_PICK 9003
end_random

start_random
  percent_chance 50
    #const BOAR_PICK 9020
  percent_chance 50
    #const BOAR_PICK 9021
end_random

start_random
  percent_chance 50
    #const WOLF_PICK 9030
  percent_chance 50
    #const WOLF_PICK 9031
end_random

<OBJECTS_GENERATION>
create_object TOWN_CENTER {
  set_place_for_every_player
}
create_object HERD_PICK {
  number_of_objects 4
  min_distance_to_players 4
  max_distance_to_players 6
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
create_object HERD_PICK {
  number_of_objects 2
  number_of_groups 2
  min_distance_to_players 10
  max_distance_to_players 13
  set_loose_grouping
  set_gaia_object_only
  set_place_for_every_player
  avoid_forest_zone 2
}
create_object SYN_PREY {
  number_of_objects 3
  min_distance_to_players 11
  max_distance_to_players 15
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
create_object BOAR_PICK {
  number_of_objects 1
  number_of_groups 2
  min_distance_to_players 10
  max_distance_to_players 14
  set_gaia_object_only
  set_place_for_every_player
}
create_object WOLF_PICK {
  number_of_objects 2
  min_distance_to_players 16
  max_distance_to_players 20
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
/* Neutral predator spawn not placed per player: audited, not duplicated per seat */
create_object SYN_WOLF_A {
  number_of_objects 1
  min_distance_to_players 20
  max_distance_to_players 25
  set_gaia_object_only
}
"""

COAST_RMS_BODY = """/* Synthetic public map script for coast terrain */
#include_drs shared_consts.inc
<OBJECTS_GENERATION>
if TINY_MAP
create_object SYN_HERD_A {
  number_of_objects 4
  min_distance_to_players 4
  max_distance_to_players 6
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
create_object SYN_PREY {
  number_of_objects 3
  min_distance_to_players 11
  max_distance_to_players 15
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
create_object SYN_BOAR_A {
  number_of_objects 1
  min_distance_to_players 10
  max_distance_to_players 14
  set_gaia_object_only
  set_place_for_every_player
}
else
create_object SYN_HERD_A {
  number_of_objects 2
  min_distance_to_players 5
  max_distance_to_players 7
  group_placement_radius 2
  set_gaia_object_only
  set_place_for_every_player
}
endif
"""

SHARED_INC_BODY = """#const SYN_HERD_A 9001
#const SYN_PREY   9010
#const SYN_BOAR_A 9020
"""


def _find_sim_root():
    env = os.environ.get("AOE2_SIM_ROOT")
    if env:
        p = Path(env)
        if (p / "sim" / "wildlife.py").is_file():
            return p
    # Check if sim.wildlife is already importable from PYTHONPATH.
    _, wmod = sw._load_sim(None)
    if wmod is not None:
        return Path(wmod.__file__).resolve().parents[1]
    return None


SIM_ROOT = _find_sim_root()


def _make_dat_unit(
    uid,
    name,
    *,
    class_id,
    dat_type=70,
    hp=10,
    speed=1.0,
    los=4.0,
    collision=(0.3, 0.3),
    capacity=0,
    decay=0.0,
    storages=(),
    attacks=(),
    armors=(),
    displayed_attack=0,
    base_armor=10000,
    max_range=0.0,
    min_range=0.0,
    reload_time=2.0,
    accuracy=100,
    frame_delay=0,
    projectile_id=-1,
    with_type50=True,
    search_radius=0.0,
    work_rate=0.0,
    tasks=(),
    drop_sites=(),
    with_bird=True,
    dead_unit_id=-1,
):
    t50 = None
    if with_type50:
        t50 = Obj(
            displayed_attack=displayed_attack,
            base_armor=base_armor,
            max_range=max_range,
            min_range=min_range,
            reload_time=reload_time,
            accuracy_percent=accuracy,
            frame_delay=frame_delay,
            attack_graphic=-1,
            projectile_unit_id=projectile_id,
            blast_width=0.0,
            blast_attack_level=2,
            attacks=[Obj(class_=c, amount=v) for c, v in attacks],
            armours=[Obj(class_=c, amount=v) for c, v in armors],
        )
    bird = None
    if with_bird:
        bird = Obj(
            search_radius=search_radius,
            work_rate=work_rate,
            drop_sites=list(drop_sites),
            tasks=[
                Obj(
                    action_type=t["action"],
                    unit_id=t.get("target_id", -1),
                    class_id=t.get("target_class", -1),
                    resource_in=t.get("input", -1),
                    resource_out=t.get("output", 0),
                    resource_multiplier=t.get("multiplier", -1),
                    work_value_1=t.get("work", 0.0),
                    work_value_2=t.get("secondary_work", 0.0),
                    work_range=t.get("work_range", 0.0),
                )
                for t in tasks
            ],
        )
    return Obj(
        id=uid,
        name=name,
        language_dll_name=10000 + uid,
        type=dat_type,
        class_=class_id,
        hide_in_editor=0,
        enabled=1,
        hit_points=hp,
        speed=speed,
        line_of_sight=los,
        collision_size_x=collision[0],
        collision_size_y=collision[1],
        clearance_size=list(collision),
        terrain_restriction=0,
        resource_capacity=capacity,
        resource_decay=decay,
        resource_storages=[Obj(type=t, amount=a, flag=f) for t, a, f in storages],
        dead_unit_id=dead_unit_id,
        type_50=t50,
        bird=bird,
    )


def synthetic_bindings():
    return {
        "schema": sw.BINDINGS_SCHEMA,
        "label": "synthetic-public-bindings",
        "species": {
            "sheep": {"unit_id": 9001, "behavior": "herd", "harvest_source": "herd", "expected_class_id": 58},
            "goat": {"unit_id": 9002, "behavior": "herd", "alias_of": "sheep",
                     "harvest_source": "herd", "expected_class_id": 58},
            "turkey": {"unit_id": 9003, "behavior": "herd", "alias_of": "sheep",
                       "harvest_source": "herd", "expected_class_id": 58},
            "deer": {"unit_id": 9010, "behavior": "prey", "harvest_source": "hunt", "expected_class_id": 9},
            "boar": {"unit_id": 9020, "behavior": "defensive", "harvest_source": "hunt", "expected_class_id": 9},
            "javelina": {"unit_id": 9021, "behavior": "defensive", "alias_of": "boar",
                         "harvest_source": "hunt", "expected_class_id": 9},
            "wolf": {"unit_id": 9030, "behavior": "predator", "expected_class_id": 10},
            "jaguar": {"unit_id": 9031, "behavior": "predator", "alias_of": "wolf", "expected_class_id": 10},
        },
        "workers": {
            "herd": {"unit_key": "villager", "unit_ids": [9101, 9102], "target_class": 58, "target_id": -1, "input": 0},
            "hunt": {"unit_key": "villager", "unit_ids": [9103, 9104], "target_class": -1, "target_id": 9020, "input": 15},
        },
    }


def synthetic_dat():
    """Construct a synthetic in-memory DatFile object with 4 wildlife classes + worker forms."""
    max_id = 9110
    slots = [None] * max_id

    # Herd representatives (all share synthetic values so goat/turkey prove alias equivalence)
    for uid, name in ((9001, "SYN_SHEEP"), (9002, "SYN_GOAT"), (9003, "SYN_TURKEY")):
        slots[uid] = _make_dat_unit(
            uid, name, class_id=58, hp=7, speed=0.72, los=3.0, collision=(0.25, 0.25),
            decay=0.25, storages=[(0, 110.0, 2)], with_type50=False,
        )

    # Prey representative
    slots[9010] = _make_dat_unit(
        9010, "SYN_DEER", class_id=9, hp=8, speed=1.15, los=3.5, collision=(0.3, 0.3),
        decay=0.4, storages=[(15, 145.0, 2)], armors=[(3, 0), (4, 0)],
    )

    # Defensive representatives (melee max_range=0 -> reach from collision; melee!=pierce armor -> approx)
    for uid, name in ((9020, "SYN_BOAR"), (9021, "SYN_JAVELINA")):
        slots[uid] = _make_dat_unit(
            uid, name, class_id=9, hp=65, speed=0.92, los=4.0, collision=(0.45, 0.45),
            decay=0.4, storages=[(15, 320.0, 2)],
            attacks=[(4, 7), (1, 2)], displayed_attack=7,
            armors=[(3, 1), (4, 0)], max_range=0.0, reload_time=2.1,
        )

    # Predator representatives (no food storage; search_radius differs from los -> audit notice)
    for uid, name in ((9030, "SYN_WOLF"), (9031, "SYN_JAGUAR")):
        slots[uid] = _make_dat_unit(
            uid, name, class_id=10, hp=24, speed=1.05, los=5.5, collision=(0.35, 0.35),
            decay=0.0, storages=[], attacks=[(4, 4)], displayed_attack=4,
            armors=[(3, 0), (4, 0)], max_range=0.0, reload_time=1.9, search_radius=6.0,
        )

    # Worker forms: male/female shepherd (9101, 9102) and male/female hunter (9103, 9104)
    for uid, name in ((9101, "VMSHP_SYN"), (9102, "VFSHP_SYN")):
        slots[uid] = _make_dat_unit(
            uid, name, class_id=4, hp=25, speed=0.8, los=4.0, capacity=10,
            work_rate=1.0, drop_sites=[109, 68],
            tasks=[dict(action=5, target_class=58, target_id=-1, input=0, output=0, multiplier=2, work=0.33)],
            with_type50=False,
        )
    for uid, name in ((9103, "VMHUN_SYN"), (9104, "VFHUN_SYN")):
        slots[uid] = _make_dat_unit(
            uid, name, class_id=4, hp=25, speed=0.8, los=4.0, capacity=35,
            work_rate=1.0, drop_sites=[109, 68],
            tasks=[dict(action=110, target_class=-1, target_id=9020, input=15, output=0, multiplier=3, work=0.41)],
            attacks=[(3, 3)], displayed_attack=3, armors=[(3, 0), (4, 0)],
            max_range=3.2, reload_time=2.2, accuracy=100, projectile_id=-1,
        )

    resources = [0.0, 0.0, 1.0, 1.0, 0.0]
    gaia = Obj(name="Gaia", units=slots, resources=list(resources))
    civ1 = Obj(name="Alpha", units=deepcopy(slots), resources=list(resources))
    civ2 = Obj(name="Beta", units=deepcopy(slots), resources=list(resources))
    return Obj(version="VER 8.9", graphics=[], civs=[gaia, civ1, civ2])


def synthetic_intake(dat_sha=DAT_SHA, *, admitted=True):
    return dict(
        schema=dat_strict.SCHEMA,
        dat_version="VER 8.9",
        parser_sha256=data.WHEEL_HASH,
        file_sha256=dat_sha,
        file_bytes=len(DAT_BYTES),
        content_bytes=64,
        rewritten_pointers={"Graphic": 0, "Unit": 0},
        operations={},
        attributes={},
        unknown_operations=[] if admitted else [250],
        states=dict(structure="complete", conversion="admitted" if admitted else "refused", behavior="not_assessed"),
        admission=dict(
            scope="dat_only",
            build_verified=False,
            only_for_build=None,
            basis="known_operations" if admitted else None,
            refusals=[] if admitted else ["unknown_effect_operations"],
        ),
    )


def synthetic_inventory(dat_sha=DAT_SHA):
    files = {rel: sha256(rel.encode()).hexdigest() for rel in data.INPUTS}
    files[data.RULES] = dat_sha
    return dict(exe_version=None, steam_build=None, files=files, tree_count=2, trees_sha256="1" * 64)


def synthetic_source(raw=None, bindings=None, *, build=BUILD, dat_sha=DAT_SHA, admitted=True):
    raw = raw or synthetic_dat()
    bindings = bindings or synthetic_bindings()
    ai_res = {
        "ResourceTypes": [
            {"Resource": "Food", "Types": [{"ID": 9001, "Name": "SynSheep"}, {"ID": 9020, "Name": "SynBoar"}]}
        ]
    }
    drops = {"drop_site_list": [{"building_id": 109, "accepts_livestock": True, "target_list": []}]}
    labels_en = {19001: "Synthetic Sheep", 19002: "Synthetic Goat", 19003: "Synthetic Turkey",
                 19010: "Synthetic Deer", 19020: "Synthetic Boar", 19021: "Synthetic Javelina",
                 19030: "Synthetic Wolf", 19031: "Synthetic Jaguar"}
    labels_zh = {19001: "合成绵羊", 19010: "合成鹿", 19020: "合成野猪", 19030: "合成狼"}
    return sw.extract_source_from_dat(
        raw,
        build=build,
        dat_intake=synthetic_intake(dat_sha, admitted=admitted),
        inventory=synthetic_inventory(dat_sha),
        airesourcetypes=ai_res,
        dropsites=drops,
        labels_en=labels_en,
        labels_zh=labels_zh,
        bindings=bindings,
        base_civs=[1, 2],
    )


def synthetic_rules(sim_root=SIM_ROOT):
    """Return a clean public sim.rules.v1 document (expanded standard.json when SIM is present)."""
    if sim_root is not None:
        rules_mod, _ = sw._load_sim(sim_root)
        return rules_mod.Rules.load(sim_root / "sim" / "standard.json").export()
    return {
        "schema": "sim.rules.v1",
        "label": "synthetic-rules-v1",
        "rates": {"food": 0.4, "wood": 0.4, "gold": 0.4, "stone": 0.4},
        "types": {
            "villager": {"hp": 25, "speed": 0.8, "sight": 4, "gathers": ["food", "wood", "gold", "stone"],
                         "capacity": 10, "attack": 3, "reload": 2, "reach": 0.4, "cost": [50, 0, 0, 0],
                         "seconds": 25, "age": 1, "producer": "town_center"},
            "town_center": {"hp": 2400, "footprint": 4, "housing": 5, "pop": 0, "accepts": ["food", "wood", "gold", "stone"],
                            "cost": [0, 275, 0, 100], "seconds": 150, "age": 1},
        },
        "techs": {},
        "civilizations": {},
    }


def synthetic_opening(sim_root=SIM_ROOT):
    """Return an opening book with explicit DAT-matched herd/hunt harvest sources."""
    if sim_root is not None:
        book = json.loads((sim_root / "sim" / "combined.json").read_text(encoding="utf-8"))
    else:
        book = {
            "schema": "sim.openings.v1",
            "systems": {"harvest": {"farm_sources": {"farm": "farm"}}},
            "site_sources": ["herd", "berry", "hunt", "forest"],
            "sites": [["food", -2.5, 0.5, 670], ["food", -4.5, -2.5, 920],
                      ["food", -7.5, -1.5, 2100], ["wood", 3.5, 2.5, 350]],
        }
    # Align herd/hunt harvest sources with synthetic DAT rates/capacities/decay for clean reconciliation.
    rules = synthetic_rules(sim_root)
    base_food = rules["rates"]["food"]
    farm_sources = dict(book["systems"]["harvest"].get("farm_sources") or {"farm": "farm"})
    book["systems"]["harvest"] = {
        "schema": "sim.harvest.v1",
        "label": "synthetic-harvest-v1",
        "farm_sources": farm_sources,
        "sources": {
            "berry": {"kinds": ["food"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 0.775},
            "herd": {"kinds": ["food"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 1.0,
                     "gatherer_multipliers": {"villager": round(0.33 / base_food, 6)},
                     "decay_start": "on_harvest", "decay_rate": 0.25},
            "hunt": {"kinds": ["food"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 1.0,
                     "gatherer_multipliers": {"villager": round(0.41 / base_food, 6)},
                     "gatherer_capacities": {"villager": 35},
                     "decay_start": "on_harvest", "decay_rate": 0.4},
            "farm": {"kinds": ["food"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 0.8},
            "forest": {"kinds": ["wood"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 1.0},
            "gold_vein": {"kinds": ["gold"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 1.0},
            "stone_vein": {"kinds": ["stone"], "medium": "land", "gatherers": ["villager"], "rate_multiplier": 1.0},
            "deep_fish": {"kinds": ["food"], "medium": "water", "gatherers": ["fishing_ship"], "rate_multiplier": 1.0},
            "shore_fish": {"kinds": ["food"], "medium": "land", "gatherers": ["villager", "fishing_ship"], "rate_multiplier": 1.0},
        },
    }
    return book


def write_rms_fixtures(root):
    """Write synthetic open.rms, coast.rms, and shared_consts.inc into root."""
    open_p = root / "open.rms"
    coast_p = root / "coast.rms"
    inc_dir = root / "includes"
    inc_dir.mkdir(parents=True, exist_ok=True)
    inc_p = inc_dir / "shared_consts.inc"
    open_p.write_text(OPEN_RMS_BODY, encoding="utf-8")
    coast_p.write_text(COAST_RMS_BODY, encoding="utf-8")
    inc_p.write_text(SHARED_INC_BODY, encoding="utf-8")
    return open_p, coast_p, inc_dir


def synthetic_supplement(root, rules_sha, *, build=BUILD, dat_sha=DAT_SHA):
    open_p, coast_p, inc_dir = write_rms_fixtures(root)
    islands_src_sha = sha256(b"synthetic-islands-map-table-v1").hexdigest()
    return {
        "schema": sw.SUPPLEMENT_SCHEMA,
        "build": build,
        "dat_sha256": dat_sha,
        "rules_sha256": rules_sha,
        "note": "Synthetic public test supplement; not real game values.",
        "grouping_spread": {"tight": 1.0, "loose": 1.5},
        "behavior_parameters": {
            "sheep": {
                "capture_radius": {
                    "value": 3.5,
                    "origin": "engine_approximation",
                    "evidence": "synthetic livestock capture test stand-in",
                }
            },
            "deer": {
                "flee_distance": {
                    "value": 3.5,
                    "origin": "engine_approximation",
                    "evidence": "synthetic prey flee test stand-in",
                },
                "alarm_radius": {
                    "value": 2.5,
                    "origin": "engine_approximation",
                    "evidence": "synthetic prey alarm test stand-in",
                },
            },
            "boar": {
                "leash": {
                    "value": 11.0,
                    "origin": "engine_approximation",
                    "evidence": "synthetic boar leash test stand-in",
                }
            },
            "wolf": {
                "leash": {
                    "value": 9.0,
                    "origin": "engine_approximation",
                    "evidence": "synthetic predator leash test stand-in",
                }
            },
        },
        "maps": {
            "open": {
                "kind": "rms",
                "path": open_p.name,
                "sha256": sha256(open_p.read_bytes()).hexdigest(),
            },
            "coast": {
                "kind": "rms",
                "path": coast_p.name,
                "sha256": sha256(coast_p.read_bytes()).hexdigest(),
                "includes_dir": inc_dir.name,
                "defines": {"TINY_MAP": True},
            },
            "islands": {
                "kind": "table",
                "source_file": "synthetic_islands.rms",
                "source_sha256": islands_src_sha,
                "origin": "direct_source",
                "evidence": "synthetic islands placement table",
                "groups": [
                    {"species": ["sheep", "goat", "turkey"], "count": 4, "distance": [4, 6], "spread": 2},
                    {"species": "deer", "count": 3, "distance": [7, 10], "spread": 2},
                ],
            },
        },
    }


class RmsExtractorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sp_by_id = {v["unit_id"]: k for k, v in synthetic_bindings()["species"].items()}

    def test_parses_open_and_coast_rms_with_includes_and_defines(self):
        open_p, coast_p, inc_dir = write_rms_fixtures(self.root)
        parsed_open = rms.parse_rms_file(
            open_p,
            species_by_id=self.sp_by_id,
            terrain="open",
            expected_sha256=sha256(open_p.read_bytes()).hexdigest(),
            grouping_spread={"loose": 1.5},
        )
        self.assertEqual(parsed_open["blockers"], [])
        # 1 herd + 2 repeated herd + 1 deer + 2 repeated boar + 1 wolf = 7 groups
        self.assertEqual(len(parsed_open["groups"]), 7)
        # Neutral non-per-player wolf recorded separately, not duplicated per seat
        self.assertEqual(len(parsed_open["neutral_wildlife"]), 1)
        self.assertIn("neutral_map_wildlife_unmodeled:open:SYN_WOLF_A", parsed_open["notices"])
        # avoid_forest_zone recorded on repeated herd groups as engine_approximation
        herd2 = parsed_open["groups"][1]
        self.assertEqual(herd2["field_origins"]["spread"], "engine_approximation")
        self.assertEqual(herd2["field_origins"]["distance"], "engine_approximation")
        self.assertIn("avoid_forest_zone:2", herd2["unmodeled_conditions"])

        parsed_coast = rms.parse_rms_file(
            coast_p,
            species_by_id=self.sp_by_id,
            terrain="coast",
            includes_dir=inc_dir,
            defines={"TINY_MAP": True},
        )
        self.assertEqual(parsed_coast["blockers"], [])
        self.assertEqual(len(parsed_coast["groups"]), 3)
        self.assertIn("shared_consts.inc", parsed_coast["file_digests"])

    def test_rms_refuses_unresolved_include_undeclared_if_and_bad_directives(self):
        _, coast_p, inc_dir = write_rms_fixtures(self.root)
        # Missing includes_dir
        self.assertRaisesRegex(rms.RmsError, "unresolved RMS include",
                               rms.parse_rms_file, coast_p, species_by_id=self.sp_by_id, terrain="coast")
        # Undeclared if flag
        self.assertRaisesRegex(rms.RmsError, "undeclared RMS conditional",
                               rms.parse_rms_file, coast_p, species_by_id=self.sp_by_id,
                               terrain="coast", includes_dir=inc_dir)
        # SHA mismatch
        self.assertRaisesRegex(rms.RmsError, "SHA-256 mismatch",
                               rms.parse_rms_file, coast_p, species_by_id=self.sp_by_id,
                               terrain="coast", expected_sha256="0" * 64, includes_dir=inc_dir,
                               defines={"TINY_MAP": True})
        # Conflicting #const
        bad_const = "#const A 9001\n#const A 9002\n<OBJECTS_GENERATION>\n"
        self.assertRaisesRegex(rms.RmsError, "conflicting #const",
                               rms.parse_rms_text, bad_const, species_by_id=self.sp_by_id, terrain="open")
        # Partial percent_chance (< 100)
        partial = "start_random\n percent_chance 50\n #const H 9001\nend_random\n<OBJECTS_GENERATION>\n"
        self.assertRaisesRegex(rms.RmsError, "100%",
                               rms.parse_rms_text, partial, species_by_id=self.sp_by_id, terrain="open")
        # Unclosed comment
        self.assertRaisesRegex(rms.RmsError, "unclosed", rms.strip_comments, "/* open")
        # resource_delta != 0 produces blocker
        delta_rms = (
            "<OBJECTS_GENERATION>\ncreate_object 9020 {\n number_of_objects 1\n"
            " min_distance_to_players 10\n max_distance_to_players 14\n resource_delta 50\n"
            " set_gaia_object_only\n set_place_for_every_player\n}\n"
        )
        res = rms.parse_rms_text(delta_rms, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual([b["code"] for b in res["blockers"]], ["rms_resource_delta_unsupported"])
        # Missing distance bounds + missing spread for count > 1 produce blockers (never demo defaults)
        missing_rms = (
            "<OBJECTS_GENERATION>\ncreate_object 9010 {\n number_of_objects 3\n"
            " min_distance_to_players 10\n set_gaia_object_only\n set_place_for_every_player\n}\n"
        )
        res2 = rms.parse_rms_text(missing_rms, species_by_id=self.sp_by_id, terrain="open")
        codes = {b["code"] for b in res2["blockers"]}
        self.assertEqual(codes, {"rms_missing_distance_bounds", "rms_missing_spread"})
        # Spread too small for lattice (count=2, spread=0)
        tight_rms = (
            "<OBJECTS_GENERATION>\ncreate_object 9010 {\n number_of_objects 2\n"
            " min_distance_to_players 10\n max_distance_to_players 14\n group_placement_radius 0\n"
            " set_gaia_object_only\n set_place_for_every_player\n}\n"
        )
        res3 = rms.parse_rms_text(tight_rms, species_by_id=self.sp_by_id, terrain="open")
        self.assertIn("rms_spread_too_small", [b["code"] for b in res3["blockers"]])

        # Non-uniform percent_chance + group_variance -> engine_approximation
        non_uniform = (
            "start_random\n percent_chance 70\n #const H 9001\n percent_chance 30\n #const H 9002\nend_random\n"
            "<OBJECTS_GENERATION>\ncreate_object H {\n number_of_objects 3\n group_variance 1\n"
            " min_distance_to_players 5\n max_distance_to_players 7\n group_placement_radius 2\n"
            " set_gaia_object_only\n set_place_for_every_player\n}\n"
        )
        res4 = rms.parse_rms_text(non_uniform, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res4["blockers"], [])
        self.assertEqual(res4["groups"][0]["field_origins"]["species"], "engine_approximation")
        self.assertEqual(res4["groups"][0]["field_origins"]["count"], "engine_approximation")
        self.assertIn("non_uniform_percent_chance", res4["groups"][0]["unmodeled_conditions"])

        # Mixed wildlife and non-wildlife inside start_random -> blocker
        mixed_pool = (
            "start_random\n percent_chance 50\n #const M 9001\n percent_chance 50\n #const M 7777\nend_random\n"
            "<OBJECTS_GENERATION>\ncreate_object M {\n number_of_objects 2\n"
            " min_distance_to_players 5\n max_distance_to_players 7\n group_placement_radius 2\n"
            " set_gaia_object_only\n set_place_for_every_player\n}\n"
        )
        res5 = rms.parse_rms_text(mixed_pool, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual([b["code"] for b in res5["blockers"]], ["rms_mixed_species_pool"])

        # Path traversal & circular include refused
        inc_dir = self.root / "inc_sec"
        inc_dir.mkdir()
        (inc_dir / "a.inc").write_text("#include b.inc\n", encoding="utf-8")
        (inc_dir / "b.inc").write_text("#include a.inc\n", encoding="utf-8")
        (self.root / "loop.rms").write_text("#include a.inc\n<OBJECTS_GENERATION>\n", encoding="utf-8")
        self.assertRaisesRegex(rms.RmsError, "circular",
                               rms.parse_rms_file, self.root / "loop.rms",
                               species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir)
        (self.root / "escape.rms").write_text("#include ../open.rms\n<OBJECTS_GENERATION>\n", encoding="utf-8")
        self.assertRaisesRegex(rms.RmsError, "unresolved RMS include",
                               rms.parse_rms_file, self.root / "escape.rms",
                               species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir)

    def test_rms_weight_aggregation_duplicate_species_and_uniform_cases(self):
        # Counterexample 2a: 34% sheep + 33% sheep + 33% goat => actual 67/33,
        # exported uniform ["sheep", "goat"] (50/50) MUST be engine_approximation, never provable_derivation.
        dup_skew = (
            "#const SHEEP_ID 9001\n"
            "#const GOAT_ID 9002\n"
            "start_random\n"
            "  percent_chance 34\n"
            "    #const HERD_PICK SHEEP_ID\n"
            "  percent_chance 33\n"
            "    #const HERD_PICK 9001\n"
            "  percent_chance 33\n"
            "    #const HERD_PICK GOAT_ID\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object HERD_PICK {\n"
            "  number_of_objects 4\n"
            "  min_distance_to_players 4\n"
            "  max_distance_to_players 6\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "}\n"
        )
        res = rms.parse_rms_text(dup_skew, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res["blockers"], [])
        g = res["groups"][0]
        self.assertEqual(g["group"]["species"], ["sheep", "goat"])
        self.assertEqual(g["field_origins"]["species"], "engine_approximation")
        self.assertIn("non_uniform_percent_chance", g["unmodeled_conditions"])
        self.assertIn("non_uniform_start_random:open:HERD_PICK", res["notices"])
        self.assertIn("duplicate_start_random_species:open:HERD_PICK", res["notices"])
        w = g["species_weights"]
        self.assertEqual(w["source_kind"], "start_random")
        self.assertEqual(w["raw_branches"], [
            {"unit_id": 9001, "species": "sheep", "percent_chance": 34},
            {"unit_id": 9001, "species": "sheep", "percent_chance": 33},
            {"unit_id": 9002, "species": "goat", "percent_chance": 33},
        ])
        self.assertEqual(w["aggregated_percent"], {"sheep": 67, "goat": 33})
        self.assertEqual(w["exported_uniform_percent"], {"sheep": 50.0, "goat": 50.0})
        self.assertFalse(w["exact_uniform"])
        self.assertTrue(w["duplicate_species_merged"])
        self.assertEqual(w["max_abs_diff_percent"], 17.0)
        self.assertEqual(w["weight_diffs_percent"], {"sheep": 17.0, "goat": -17.0})
        self.assertEqual(w["sim_limitation"], "sim.wildlife.v1_uniform_species_sampling_only")

        # Positive: duplicate species aggregating to exact uniform 50/50 (25+25 / 50) -> provable_derivation
        dup_uniform = (
            "start_random\n"
            "  percent_chance 25\n    #const H 9001\n"
            "  percent_chance 25\n    #const H 9001\n"
            "  percent_chance 50\n    #const H 9002\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object H {\n"
            "  number_of_objects 4\n  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n  set_gaia_object_only\n  set_place_for_every_player\n"
            "}\n"
        )
        res_u = rms.parse_rms_text(dup_uniform, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res_u["blockers"], [])
        gu = res_u["groups"][0]
        self.assertEqual(gu["group"]["species"], ["sheep", "goat"])
        self.assertEqual(gu["field_origins"]["species"], "provable_derivation")
        self.assertNotIn("non_uniform_percent_chance", gu["unmodeled_conditions"])
        self.assertTrue(gu["species_weights"]["exact_uniform"])
        self.assertEqual(gu["species_weights"]["aggregated_percent"], {"sheep": 50, "goat": 50})
        self.assertEqual(len(gu["species_weights"]["raw_branches"]), 3)

        # Positive: duplicate species collapsing to single species 100% -> scalar "sheep", provable_derivation
        dup_single = (
            "start_random\n"
            "  percent_chance 34\n    #const H 9001\n"
            "  percent_chance 33\n    #const H 9001\n"
            "  percent_chance 33\n    #const H 9001\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object H {\n"
            "  number_of_objects 4\n  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n  set_gaia_object_only\n  set_place_for_every_player\n"
            "}\n"
        )
        res_s = rms.parse_rms_text(dup_single, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res_s["blockers"], [])
        gs = res_s["groups"][0]
        self.assertEqual(gs["group"]["species"], "sheep")
        self.assertEqual(gs["field_origins"]["species"], "provable_derivation")
        self.assertEqual(gs["species_weights"]["aggregated_percent"], {"sheep": 100})
        self.assertTrue(gs["species_weights"]["exact_uniform"])

        # 3-way 34/33/33 across distinct species is slightly non-uniform vs 33.333...% -> engine_approximation
        three_way = (
            "start_random\n"
            "  percent_chance 34\n    #const H 9001\n"
            "  percent_chance 33\n    #const H 9002\n"
            "  percent_chance 33\n    #const H 9003\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object H {\n"
            "  number_of_objects 4\n  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n  set_gaia_object_only\n  set_place_for_every_player\n"
            "}\n"
        )
        res_3 = rms.parse_rms_text(three_way, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res_3["blockers"], [])
        g3 = res_3["groups"][0]
        self.assertEqual(g3["field_origins"]["species"], "engine_approximation")
        self.assertFalse(g3["species_weights"]["exact_uniform"])
        self.assertAlmostEqual(g3["species_weights"]["max_abs_diff_percent"], 0.666667, places=5)

    def test_rms_scaling_directives_never_claim_direct_source_and_block_unknown_cases(self):
        # Counterexample 2b: same map combining 34+33/33 start_random + set_scaling_to_map_size + set_scaling_to_player_number
        scaled_rms = (
            "start_random\n"
            "  percent_chance 34\n    #const HERD_PICK 9001\n"
            "  percent_chance 33\n    #const HERD_PICK 9001\n"
            "  percent_chance 33\n    #const HERD_PICK 9002\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object HERD_PICK {\n"
            "  number_of_objects 4\n"
            "  number_of_groups 2\n"
            "  min_distance_to_players 4\n"
            "  max_distance_to_players 6\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n"
            "}\n"
            "create_object 9010 {\n"
            "  number_of_objects 3\n"
            "  min_distance_to_players 11\n"
            "  max_distance_to_players 15\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "  set_scaling_to_player_number\n"
            "}\n"
            "create_object 9020 {\n"
            "  number_of_objects 1\n"
            "  number_of_groups 1\n"
            "  min_distance_to_players 10\n"
            "  max_distance_to_players 14\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n"
            "}\n"
        )
        res = rms.parse_rms_text(scaled_rms, species_by_id=self.sp_by_id, terrain="open")
        self.assertEqual(res["blockers"], [])
        # 2 repeated herd groups + 1 deer group + 1 boar group = 4 groups
        self.assertEqual(len(res["groups"]), 4)
        herd_g = res["groups"][0]
        self.assertEqual(herd_g["field_origins"]["species"], "engine_approximation")
        self.assertEqual(herd_g["field_origins"]["repeats"], "engine_approximation")
        self.assertEqual(herd_g["field_origins"]["count"], "direct_source")
        self.assertEqual(herd_g["scaling"]["scaled_field"], "repeats")
        self.assertEqual(herd_g["scaling"]["directives"], ["set_scaling_to_map_size"])
        self.assertEqual(herd_g["scaling"]["resolution"], "engine_approximation")
        self.assertFalse(herd_g["scaling"]["dynamic_scaling_supported_by_sim"])
        self.assertIn("set_scaling_to_map_size", herd_g["unmodeled_conditions"])
        self.assertIn("dynamic_repeats_scaling_unmodeled", herd_g["unmodeled_conditions"])

        deer_g = res["groups"][2]
        self.assertEqual(deer_g["field_origins"]["count"], "engine_approximation")
        self.assertEqual(deer_g["field_origins"]["repeats"], "provable_derivation")
        self.assertEqual(deer_g["scaling"]["scaled_field"], "count")
        self.assertEqual(deer_g["scaling"]["directives"], ["set_scaling_to_player_number"])
        self.assertIn("set_scaling_to_player_number", deer_g["unmodeled_conditions"])
        self.assertIn("dynamic_count_scaling_unmodeled", deer_g["unmodeled_conditions"])

        # Explicit number_of_groups 1 + scaling must NOT be forced back to direct_source
        boar_g = res["groups"][3]
        self.assertEqual(boar_g["field_origins"]["repeats"], "engine_approximation")
        self.assertEqual(boar_g["scaling"]["scaled_field"], "repeats")

        # Conflicting scaling directives (both map_size & player_number on one block) -> unknown + blocker
        conflict_rms = (
            "<OBJECTS_GENERATION>\n"
            "create_object 9010 {\n"
            "  number_of_objects 3\n"
            "  number_of_groups 2\n"
            "  min_distance_to_players 10\n"
            "  max_distance_to_players 14\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n"
            "  set_scaling_to_player_number\n"
            "}\n"
        )
        res_conf = rms.parse_rms_text(conflict_rms, species_by_id=self.sp_by_id, terrain="open")
        self.assertIn("rms_conflicting_scaling_directives", [b["code"] for b in res_conf["blockers"]])
        self.assertEqual(res_conf["groups"][0]["field_origins"]["repeats"], "unknown")
        self.assertEqual(res_conf["groups"][0]["scaling"]["resolution"], "unknown")

        # Dynamically scaled count=1 without group_placement_radius or grouping_spread -> unknown spread + blocker
        scaled_no_spread = (
            "<OBJECTS_GENERATION>\n"
            "create_object 9020 {\n"
            "  number_of_objects 1\n"
            "  min_distance_to_players 10\n"
            "  max_distance_to_players 14\n"
            "  set_gaia_object_only\n"
            "  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n"
            "}\n"
        )
        res_ns = rms.parse_rms_text(scaled_no_spread, species_by_id=self.sp_by_id, terrain="open")
        self.assertIn("rms_missing_spread", [b["code"] for b in res_ns["blockers"]])
        self.assertEqual(res_ns["groups"][0]["field_origins"]["count"], "engine_approximation")
        self.assertEqual(res_ns["groups"][0]["field_origins"]["spread"], "unknown")

    def test_rms_include_whitespace_variants_unknown_illegal_circular_and_valid_deps(self):
        inc_dir = self.root / "inc_ws"
        sub_dir = inc_dir / "nested"
        sub_dir.mkdir(parents=True)
        (inc_dir / "valid.inc").write_text("#const SYN_HERD_A 9001\n", encoding="utf-8")
        (sub_dir / "deep.inc").write_text("#const SYN_PREY 9010\n", encoding="utf-8")
        (inc_dir / "chain.inc").write_text("#include\tnested/deep.inc\n", encoding="utf-8")
        body_tail = (
            "<OBJECTS_GENERATION>\n"
            "create_object SYN_HERD_A {\n"
            "  number_of_objects 4\n  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n  set_gaia_object_only\n  set_place_for_every_player\n"
            "}\n"
        )

        # Counterexample 3: missing include with single space, double space, tab, mixed whitespace,
        # #include_drs tab, uppercase, comment prefix, inline brace -> ALL must refuse.
        bad_missing_lines = [
            "#include missing.inc",
            "#include  missing.inc",
            "#include\tmissing.inc",
            " \t #include \t  missing.inc \t ",
            "#include_drs\tmissing.inc",
            "#include_drs  \t missing.inc \t 54321",
            "#INCLUDE\tmissing.inc",
            "#Include_DRS\tmissing.inc",
            "/* comment */ #include\tmissing.inc",
            '#include\t"missing.inc"',
        ]
        for idx, line in enumerate(bad_missing_lines):
            with self.subTest(missing_case=line):
                p = self.root / f"miss_{idx}.rms"
                p.write_text(f"{line}\n{body_tail}", encoding="utf-8")
                self.assertRaisesRegex(
                    rms.RmsError, "unresolved RMS include",
                    rms.parse_rms_file, p, species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir,
                )
                # Also refused when includes_dir is None
                self.assertRaisesRegex(
                    rms.RmsError, "unresolved RMS include",
                    rms.parse_rms_file, p, species_by_id=self.sp_by_id, terrain="open", includes_dir=None,
                )

        # Unknown, malformed, attached-quote, extra-token, or inline preprocessor directives -> ALL refused.
        bad_directive_lines = [
            "#include",
            "#include_drs",
            '#include"missing.inc"',
            '#include_drs"missing.inc"',
            "#include valid.inc extra.inc",
            "#include_drs valid.inc not_an_int",
            "#include_drs valid.inc 123 extra",
            "#include_xs helper.xs",
            "#include_rms other.rms",
            "#import valid.inc",
            "#undef TINY_MAP",
            "#ifdef TINY_MAP",
            '#include ""',
            '#include "unclosed.inc',
            "#const A 9001 #include\tmissing.inc",
            "create_object 9001 {#include\tmissing.inc}",
        ]
        for idx, line in enumerate(bad_directive_lines):
            with self.subTest(bad_directive=line):
                p = self.root / f"bad_dir_{idx}.rms"
                p.write_text(f"{line}\n{body_tail}", encoding="utf-8")
                self.assertRaises(
                    rms.RmsError,
                    rms.parse_rms_file, p, species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir,
                )

        # Direct parse_rms_text also refuses unexpanded #include / #include_drs / #include_xs with tabs
        for bad_text in (
            "#include\tmissing.inc\n<OBJECTS_GENERATION>\n",
            "#include_drs\tmissing.inc\n<OBJECTS_GENERATION>\n",
            "#include_xs\thelper.xs\n<OBJECTS_GENERATION>\n",
            "\ufeff#include\tmissing.inc\n<OBJECTS_GENERATION>\n",
        ):
            self.assertRaises(
                rms.RmsError, rms.parse_rms_text, bad_text, species_by_id=self.sp_by_id, terrain="open",
            )

        # Illegal paths: absolute path, traversal with tab, symlink escaping includes_dir
        outside = self.root / "outside.inc"
        outside.write_text("#const SYN_HERD_A 9001\n", encoding="utf-8")
        sym = inc_dir / "escape_link.inc"
        sym.symlink_to(outside)
        for idx, line in enumerate((
            f"#include\t{outside}",
            "#include\t../outside.inc",
            "#include\tescape_link.inc",
        )):
            p = self.root / f"illegal_{idx}.rms"
            p.write_text(f"{line}\n{body_tail}", encoding="utf-8")
            self.assertRaises(
                rms.RmsError,
                rms.parse_rms_file, p, species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir,
            )

        # Circular includes using tabs and mixed whitespace
        (inc_dir / "cyc_a.inc").write_text("#include\tcyc_b.inc\n", encoding="utf-8")
        (inc_dir / "cyc_b.inc").write_text("  #include  \t cyc_a.inc\n", encoding="utf-8")
        cyc_p = self.root / "cyc_tab.rms"
        cyc_p.write_text("#include\tcyc_a.inc\n<OBJECTS_GENERATION>\n", encoding="utf-8")
        self.assertRaisesRegex(
            rms.RmsError, "circular",
            rms.parse_rms_file, cyc_p, species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir,
        )

        # Valid authorized includes across single space, double space, tab, mixed, quoted, #include_drs+id, nested
        valid_lines = [
            "#include valid.inc",
            "#include  valid.inc",
            "#include\tvalid.inc",
            " \t #include \t  valid.inc \t ",
            '#include\t"valid.inc"',
            "#include_drs\tvalid.inc\t54321",
            "#include\tvalid.inc\n#include_drs  \t chain.inc",
        ]
        for idx, header in enumerate(valid_lines):
            with self.subTest(valid_case=header):
                p = self.root / f"valid_{idx}.rms"
                p.write_text(f"{header}\n{body_tail}", encoding="utf-8")
                parsed = rms.parse_rms_file(
                    p, species_by_id=self.sp_by_id, terrain="open", includes_dir=inc_dir,
                )
                self.assertEqual(parsed["blockers"], [])
                self.assertEqual(len(parsed["groups"]), 1)
                self.assertIn("valid.inc", parsed["file_digests"])
                self.assertTrue(parsed["resolved_includes"])
                if "chain.inc" in header:
                    self.assertIn("chain.inc", parsed["file_digests"])
                    self.assertIn("nested/deep.inc", parsed["file_digests"])


class WildlifeConversionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bindings = synthetic_bindings()
        self.source = synthetic_source(bindings=self.bindings)
        self.rules = synthetic_rules()
        self.rules_sha, _ = sw.rules_binding(self.rules, sim_root=SIM_ROOT)
        self.opening = synthetic_opening()
        self.supplement = synthetic_supplement(self.root, self.rules_sha)

    def test_full_conversion_covers_four_behaviors_aliases_and_provenance(self):
        rules_before = sw.sim_digest(self.rules)
        opening_before = sw.sim_digest(self.opening)
        lookup = {"build": BUILD, "rules_sha256": self.rules_sha, "units": {"74": {"key": "militia"}}}

        doc, cov, summ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=self.supplement,
            opening_book=self.opening, lookup=lookup, sim_root=SIM_ROOT, base_dir=self.root,
        )
        # Old rules and opening documents are untouched.
        self.assertEqual(sw.sim_digest(self.rules), rules_before)
        self.assertEqual(sw.sim_digest(self.opening), opening_before)

        self.assertTrue(cov["publishable"], cov["blockers"])
        self.assertFalse(cov["calibrated"])
        self.assertFalse(cov["training_eligible"])
        self.assertEqual(doc["schema"], sw.SIM_SCHEMA)
        self.assertEqual(doc["provenance"]["kind"], "converted")
        self.assertEqual(doc["provenance"]["build"], str(BUILD))
        self.assertEqual(doc["provenance"]["rules_sha256"], self.rules_sha)

        # All four behaviors + aliases resolved properly
        self.assertEqual(doc["species"]["sheep"], {"behavior": "herd", "food": 110, "speed": 0.72, "capture_radius": 3.5})
        self.assertEqual(doc["species"]["goat"], {"as": "sheep"})
        self.assertEqual(doc["species"]["turkey"], {"as": "sheep"})
        self.assertEqual(doc["species"]["deer"], {
            "behavior": "prey", "food": 145, "speed": 1.15, "hp": 8, "armor": 0,
            "flee_distance": 3.5, "alarm_radius": 2.5,
        })
        self.assertEqual(doc["species"]["boar"], {
            "behavior": "defensive", "food": 320, "speed": 0.92, "hp": 65,
            "attack": 7, "reload": 2.1, "reach": 0.45, "leash": 11.0, "armor": 1,
        })
        self.assertEqual(doc["species"]["javelina"], {"as": "boar"})
        self.assertEqual(doc["species"]["wolf"], {
            "behavior": "predator", "hp": 24, "speed": 1.05,
            "attack": 4, "reload": 1.9, "reach": 0.35, "leash": 9.0, "sight": 5.5, "armor": 0,
        })
        self.assertEqual(doc["species"]["jaguar"], {"as": "wolf"})

        # Hunters & harvest sources
        self.assertEqual(doc["hunters"], {"villager": {"range": 3.2, "damage": 3, "reload": 2.2}})
        self.assertEqual(doc["sources"], {"sheep": "herd", "deer": "hunt", "boar": "hunt"})
        self.assertEqual(doc["replaces"], ["herd", "hunt"])
        self.assertTrue(cov["harvest_checks"]["herd"]["opening_comparison"]["rate_matches"])
        self.assertTrue(cov["harvest_checks"]["hunt"]["opening_comparison"]["capacity_matches"])

        # Provenance classification distinguishes direct_source / provable_derivation / engine_approximation
        boar_fields = cov["species"]["boar"]["fields"]
        self.assertEqual(boar_fields["hp"]["origin"], "direct_source")
        self.assertEqual(boar_fields["reach"]["origin"], "engine_approximation")
        self.assertEqual(boar_fields["attack"]["origin"], "engine_approximation")  # bonus class 1 omitted
        self.assertEqual(boar_fields["armor"]["origin"], "engine_approximation")   # melee 0 vs pierce 1 collapsed
        self.assertEqual(cov["species"]["javelina"]["alias_resolution"]["origin"], "provable_derivation")
        self.assertEqual(cov["harvest_checks"]["hunt"]["effective_rate"]["origin"], "provable_derivation")

        # Sanitized summary leaks NO species names, unit IDs, or file paths
        summ_text = json.dumps(summ, ensure_ascii=False)
        for secret in ("sheep", "boar", "javelina", "9001", "9020", "open.rms", "Synthetic"):
            self.assertNotIn(secret, summ_text)
        self.assertEqual(summ["species_counts"]["total"], 8)
        self.assertEqual(summ["species_counts"]["aliases"], 4)
        self.assertEqual(summ["map_summary"]["covered_terrains"], 3)
        self.assertEqual(summ["map_summary"]["missing_terrains"], 0)
        self.assertEqual(summ["blocker_count"], 0)

    def test_missing_supplement_reports_unknown_and_blocks_without_demo_values(self):
        # DAT only, no supplement -> behavior fields & maps are unknown, NEVER demo-filled
        doc, cov, summ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=None, sim_root=SIM_ROOT,
        )
        self.assertFalse(cov["publishable"])
        self.assertIsNone(doc["species"]["sheep"]["capture_radius"])
        self.assertIsNone(doc["species"]["deer"]["flee_distance"])
        self.assertIsNone(doc["species"]["boar"]["leash"])
        self.assertIsNone(doc["species"]["wolf"]["leash"])
        self.assertEqual(cov["missing_terrains"], ["open", "coast", "islands"])
        self.assertGreater(summ["field_origins"]["unknown"], 0)
        self.assertIn("missing_terrains", summ["blocker_counts"])
        self.assertIn("unknown_species_field", summ["blocker_counts"])
        # Refuses to publish incomplete draft
        self.assertRaisesRegex(
            ValueError, "refusing to publish",
            sw.publish_wildlife, self.root / "out", doc, cov, summ, build=BUILD,
        )

    def test_incomplete_maps_blocks_publication(self):
        supp = deepcopy(self.supplement)
        del supp["maps"]["islands"]
        doc, cov, summ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=supp,
            sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov["publishable"])
        self.assertEqual(cov["missing_terrains"], ["islands"])
        self.assertIn("missing_terrains", summ["blocker_counts"])
        self.assertRaisesRegex(
            ValueError, "refusing to publish",
            sw.publish_wildlife, self.root / "out", doc, cov, summ, build=BUILD,
        )

    def test_unit_id_mapping_aliases_and_duplicate_sources_rejected(self):
        # Duplicate unit_id across two species
        bad_dup = deepcopy(self.bindings)
        bad_dup["species"]["javelina"]["unit_id"] = 9020
        self.assertRaisesRegex(ValueError, "duplicate DAT unit_id", sw.validate_bindings, bad_dup)

        # Chained alias
        bad_chain = deepcopy(self.bindings)
        bad_chain["species"]["turkey"]["alias_of"] = "goat"
        self.assertRaisesRegex(ValueError, "chained alias", sw.validate_bindings, bad_chain)

        # Alias stats differ from canonical -> cannot collapse into {"as": "boar"}
        diff_dat = synthetic_dat()
        diff_dat.civs[0].units[9021].hit_points = 70
        diff_src = synthetic_source(raw=diff_dat, bindings=self.bindings)
        _, cov, _ = sw.convert_wildlife(
            diff_src, self.rules, bindings=self.bindings, supplement=self.supplement,
            sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov["publishable"])
        self.assertIn("alias_stats_differ", [b["code"] for b in cov["blockers"]])

        # Wildlife ID colliding with playable catalog lookup
        bad_lookup = {"build": BUILD, "rules_sha256": self.rules_sha, "units": {"9001": {"key": "sheep_unit"}}}
        self.assertRaisesRegex(
            ValueError, "collides with playable catalog",
            sw.convert_wildlife, self.source, self.rules, bindings=self.bindings,
            supplement=self.supplement, lookup=bad_lookup, sim_root=SIM_ROOT, base_dir=self.root,
        )

        # Duplicate terrain between supplement and extra_rms
        open_p = self.root / "open.rms"
        _, cov_dup, _ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=self.supplement,
            extra_rms={"open": {"kind": "rms", "path": str(open_p)}},
            sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_dup["publishable"])
        self.assertIn("duplicate_terrain_source", [b["code"] for b in cov_dup["blockers"]])

        # Duplicate JSON key rejected by parse_strict
        self.assertRaisesRegex(ValueError, "duplicate key", sw.parse_strict, '{"a": 1, "a": 2}')

    def test_error_and_corrupt_dat_fields_rejected(self):
        # Unadmitted DAT intake receipt rejected immediately
        bad_src = deepcopy(self.source)
        bad_src["dat_intake"] = synthetic_intake(admitted=False)
        self.assertRaisesRegex(ValueError, "conversion=admitted",
                               sw.convert_wildlife, bad_src, self.rules, bindings=self.bindings, sim_root=SIM_ROOT)

        # Negative armor on boar -> refused/blocked
        neg_dat = synthetic_dat()
        neg_dat.civs[0].units[9020].type_50.armours = [Obj(class_=3, amount=-1), Obj(class_=4, amount=0)]
        _, cov_neg, _ = sw.convert_wildlife(
            synthetic_source(raw=neg_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_neg["publishable"])
        self.assertIn("negative_armor_unsupported_by_sim", [b["code"] for b in cov_neg["blockers"]])

        # Fractional food amount -> blocked
        frac_dat = synthetic_dat()
        frac_dat.civs[0].units[9010].resource_storages = [Obj(type=15, amount=145.5, flag=2)]
        _, cov_frac, _ = sw.convert_wildlife(
            synthetic_source(raw=frac_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_frac["publishable"])
        self.assertIn("fractional_food_amount", [b["code"] for b in cov_frac["blockers"]])

        # Predator with food storage -> blocked
        pred_dat = synthetic_dat()
        pred_dat.civs[0].units[9030].resource_storages = [Obj(type=15, amount=50.0, flag=2)]
        _, cov_pred, _ = sw.convert_wildlife(
            synthetic_source(raw=pred_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_pred["publishable"])
        self.assertIn("predator_has_food_storage", [b["code"] for b in cov_pred["blockers"]])

        # Hunter male/female disagreement -> blocked
        hun_dat = synthetic_dat()
        hun_dat.civs[0].units[9104].type_50.max_range = 4.5
        _, cov_hun, _ = sw.convert_wildlife(
            synthetic_source(raw=hun_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_hun["publishable"])
        self.assertIn("hunter_forms_disagree", [b["code"] for b in cov_hun["blockers"]])

        # Passive species carrying positive attack -> blocked
        pas_dat = synthetic_dat()
        pas_dat.civs[0].units[9010].type_50.attacks = [Obj(class_=4, amount=2)]
        _, cov_pas, _ = sw.convert_wildlife(
            synthetic_source(raw=pas_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_pas["publishable"])
        self.assertIn("unexpected_attack_on_passive_species", [b["code"] for b in cov_pas["blockers"]])

        # Illustrative origin in supplement rejected
        bad_supp = deepcopy(self.supplement)
        bad_supp["behavior_parameters"]["boar"]["leash"]["origin"] = "illustrative"
        self.assertRaisesRegex(
            ValueError, "illustrative",
            sw.convert_wildlife, self.source, self.rules, bindings=self.bindings,
            supplement=bad_supp, sim_root=SIM_ROOT, base_dir=self.root,
        )

        # Rectangular collision on combat animal -> blocked
        rect_dat = synthetic_dat()
        rect_dat.civs[0].units[9020].collision_size_x = 0.5
        rect_dat.civs[0].units[9020].collision_size_y = 0.25
        _, cov_rect, _ = sw.convert_wildlife(
            synthetic_source(raw=rect_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_rect["publishable"])
        self.assertIn("rectangular_wildlife_collision", [b["code"] for b in cov_rect["blockers"]])

        # Missing type_50 on combat animal -> blocked
        not50_dat = synthetic_dat()
        not50_dat.civs[0].units[9030].type_50 = None
        _, cov_t50, _ = sw.convert_wildlife(
            synthetic_source(raw=not50_dat, bindings=self.bindings), self.rules,
            bindings=self.bindings, supplement=self.supplement, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_t50["publishable"])
        self.assertIn("unknown_species_field", [b["code"] for b in cov_t50["blockers"]])

        # Table map with spread too small / empty terrain groups -> blocked
        bad_tbl = deepcopy(self.supplement)
        bad_tbl["maps"]["islands"]["groups"] = [
            {"species": "deer", "count": 2, "distance": [7, 10], "spread": 0}
        ]
        _, cov_tbl, _ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=bad_tbl,
            sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_tbl["publishable"])
        self.assertIn("group_spread_too_small", [b["code"] for b in cov_tbl["blockers"]])

    def test_optional_alarm_radius_civ_variants_decay_diff_and_game_extract_guards(self):
        # Optional alarm_radius omitted -> still publishable, omitted in wildlife.json, recorded unknown in audit
        supp = deepcopy(self.supplement)
        del supp["behavior_parameters"]["deer"]["alarm_radius"]
        var_dat = synthetic_dat()
        var_dat.civs[1].units[9001].hit_points = 9  # playable civ differs from Gaia
        var_src = synthetic_source(raw=var_dat, bindings=self.bindings)
        # Opening book with differing hunt decay triggers engine_approximation notice
        diff_opening = deepcopy(self.opening)
        diff_opening["systems"]["harvest"]["sources"]["hunt"]["decay_rate"] = 0.25
        doc, cov, summ = sw.convert_wildlife(
            var_src, self.rules, bindings=self.bindings, supplement=supp,
            opening_book=diff_opening, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertTrue(cov["publishable"], cov["blockers"])
        self.assertNotIn("alarm_radius", doc["species"]["deer"])
        self.assertEqual(cov["species"]["deer"]["fields"]["alarm_radius"]["origin"], "unknown")
        self.assertEqual(cov["species"]["sheep"]["civ_variants"], {"hp": [1]})
        self.assertIn("species_civ_variants:sheep", cov["notices"])
        self.assertEqual(cov["species"]["boar"]["aux"]["decay_rate"]["origin"], "engine_approximation")
        self.assertIn("species_decay_differs_from_opening:boar", cov["notices"])
        self.assertGreater(summ["field_origins"]["unknown"], 0)

        # Stock combined-style opening without explicit harvest.sources succeeds with audit notice
        stock_opening = deepcopy(self.opening)
        stock_opening["systems"]["harvest"] = {"farm_sources": {"farm": "farm"}}
        _, cov_stock, _ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=self.supplement,
            opening_book=stock_opening, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertTrue(cov_stock["publishable"], cov_stock["blockers"])
        self.assertIn("opening_uses_default_harvest_sources_not_dat_work", cov_stock["notices"])

        # extract_from_game enforces pinned 188329 guard and mid-read stability
        pinned_inv = data.load(data.PIN)["inventory"]
        game_dir = self.root / "fake_game"
        (game_dir / data.DAT).mkdir(parents=True)
        with patch.object(data, "inventory", return_value=pinned_inv):
            self.assertRaisesRegex(
                ValueError, "pinned Build 188329",
                sw.extract_from_game, game_dir, BUILD, self.bindings,
            )
        inv1 = synthetic_inventory()
        inv2 = dict(inv1, steam_build=99)
        views = iter([inv1, inv2])
        with (patch.object(data, "inventory", side_effect=lambda _: next(views)),
              patch.object(data, "read_dat", return_value=synthetic_dat())):
            self.assertRaisesRegex(
                ValueError, "changed while reading",
                sw.extract_from_game, game_dir, BUILD, self.bindings,
            )

    def test_cross_rule_version_and_build_mismatches_rejected(self):
        # Supplement with different build or old DAT SHA or different rules SHA
        other_rules = deepcopy(self.rules)
        other_rules["types"]["villager"]["hp"] += 1
        other_sha, _ = sw.rules_binding(other_rules, sim_root=SIM_ROOT)
        self.assertNotEqual(other_sha, self.rules_sha)

        for label, change in (
            ("wrong_build", lambda s: s.update(build=BUILD - 1)),
            ("wrong_dat", lambda s: s.update(dat_sha256="a" * 64)),
            ("wrong_rules", lambda s: s.update(rules_sha256=other_sha)),
        ):
            with self.subTest(case=label):
                supp = deepcopy(self.supplement)
                change(supp)
                self.assertRaises(
                    ValueError, sw.convert_wildlife, self.source, self.rules,
                    bindings=self.bindings, supplement=supp, sim_root=SIM_ROOT, base_dir=self.root,
                )

        # Published profile bound to rules A is rejected when checked against rules B
        doc, cov, summ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=self.supplement,
            opening_book=self.opening, sim_root=SIM_ROOT, base_dir=self.root,
        )
        folder = sw.default_output(BUILD, self.rules_sha, root=self.root / "releases")
        sw.publish_wildlife(folder, doc, cov, summ, build=BUILD)
        self.assertRaisesRegex(
            ValueError, "binds rules",
            sw.load_published, folder, BUILD, expected_rules_sha256=other_sha,
        )

    def test_supplement_missing_null_empty_invalid_rules_sha_blocked_and_report_only_draft(self):
        # Counterexample 1: deleting rules_sha256 or setting null/empty/invalid/mismatched
        # MUST be refused by validate_supplement, convert_wildlife, and real CLI publish.
        other_rules = deepcopy(self.rules)
        other_rules["types"]["villager"]["hp"] += 1
        other_sha, _ = sw.rules_binding(other_rules, sim_root=SIM_ROOT)
        self.assertNotEqual(other_sha, self.rules_sha)

        b_path = self.root / "bindings.json"
        s_path = self.root / "source.json"
        r_path = self.root / "rules_b.json"
        o_path = self.root / "openings.json"
        for p, obj in ((b_path, self.bindings), (s_path, self.source), (r_path, other_rules), (o_path, self.opening)):
            p.write_bytes(data.encode(obj))

        bad_cases = [
            ("deleted_rules_sha256", lambda s: s.pop("rules_sha256", None), "supplement_rules_sha256_missing"),
            ("null_rules_sha256", lambda s: s.__setitem__("rules_sha256", None), "supplement_rules_sha256_null"),
            ("empty_rules_sha256", lambda s: s.__setitem__("rules_sha256", ""), "supplement_rules_sha256_empty"),
            ("blank_rules_sha256", lambda s: s.__setitem__("rules_sha256", "   "), "supplement_rules_sha256_empty"),
            ("uppercase_rules_sha256", lambda s: s.__setitem__("rules_sha256", other_sha.upper()), "supplement_rules_sha256_invalid"),
            ("short_rules_sha256", lambda s: s.__setitem__("rules_sha256", other_sha[:12]), "supplement_rules_sha256_invalid"),
            ("non_str_rules_sha256", lambda s: s.__setitem__("rules_sha256", 12345), "supplement_rules_sha256_invalid"),
            ("mismatch_rules_a_vs_b", lambda s: s.__setitem__("rules_sha256", self.rules_sha), "supplement_rules_sha256_mismatch"),
        ]

        sim_args = ["--sim", str(SIM_ROOT)] if SIM_ROOT is not None else []
        for label, mutate, expected_code in bad_cases:
            with self.subTest(case=label):
                supp = deepcopy(self.supplement)
                mutate(supp)
                # 1. Direct validate_supplement refuses
                self.assertRaises(
                    ValueError, sw.validate_supplement, supp,
                    build=BUILD, dat_sha256=DAT_SHA, rules_sha256=other_sha,
                )
                # 2. Normal convert_wildlife refuses
                self.assertRaises(
                    ValueError, sw.convert_wildlife, self.source, other_rules,
                    bindings=self.bindings, supplement=supp, sim_root=SIM_ROOT, base_dir=self.root,
                )
                # 3. Real CLI publish (subprocess) exits non-zero and writes NOTHING
                supp_path = self.root / f"supp_{label}.json"
                supp_path.write_bytes(data.encode(supp))
                out_dir = self.root / f"out_{label}"
                proc = subprocess.run(
                    [sys.executable, "-m", "tools.sim_wildlife", "publish",
                     "--source", str(s_path), "--build", str(BUILD),
                     "--bindings", str(b_path), "--rules", str(r_path),
                     "--openings", str(o_path), "--supplement", str(supp_path),
                     "--output", str(out_dir), *sim_args],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(proc.returncode, 0, f"{label} unexpectedly exited 0: {proc.stdout}")
                self.assertFalse(out_dir.exists(), f"{label} must not write release folder")
                self.assertIn("rules_sha256", proc.stderr)

                # 4. Independent report-only draft is allowed, clearly reports blocker,
                # NEVER auto-fills target rules_sha256, NEVER claims version-matched or trainable, and exits 3.
                draft, cov, summ = sw.convert_wildlife(
                    self.source, other_rules, bindings=self.bindings, supplement=supp,
                    sim_root=SIM_ROOT, base_dir=self.root, report_only=True,
                )
                self.assertFalse(cov["publishable"])
                self.assertFalse(cov["version_matched"])
                self.assertFalse(cov["calibrated"])
                self.assertFalse(cov["training_eligible"])
                self.assertFalse(summ["publishable"])
                self.assertFalse(summ["version_matched"])
                self.assertFalse(summ["calibrated"])
                self.assertFalse(summ["training_eligible"])
                self.assertIn(expected_code, [b["code"] for b in cov["blockers"]])
                self.assertNotEqual(draft["provenance"]["rules_sha256"], other_sha)
                self.assertNotIn("version-matched", draft["provenance"]["note"].lower())
                self.assertRaises(
                    ValueError, sw.publish_wildlife, out_dir, draft, cov, summ, build=BUILD,
                )
                self.assertRaises(
                    ValueError, sw.validate_wildlife_doc, draft, expected_rules_sha256=other_sha,
                )

                # Real CLI --report-only exits 3 with structured JSON report and writes NOTHING
                proc_ro = subprocess.run(
                    [sys.executable, "-m", "tools.sim_wildlife", "publish",
                     "--source", str(s_path), "--build", str(BUILD),
                     "--bindings", str(b_path), "--rules", str(r_path),
                     "--supplement", str(supp_path), "--output", str(out_dir),
                     "--report-only", *sim_args],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc_ro.returncode, data.NOT_PASSED, proc_ro.stderr)
                self.assertFalse(out_dir.exists())
                report = json.loads(proc_ro.stdout)
                self.assertFalse(report["summary"]["publishable"])
                self.assertFalse(report["summary"]["version_matched"])
                self.assertFalse(report["summary"]["training_eligible"])
                self.assertFalse(report["rules_binding"]["matched"])
                self.assertIn(expected_code, [b["code"] for b in report["blockers"]])

    def test_real_cli_blocks_tab_include_and_audits_weights_scaling_and_table_duplicates(self):
        b_path = self.root / "cli_bindings.json"
        s_path = self.root / "cli_source.json"
        r_path = self.root / "cli_rules.json"
        o_path = self.root / "cli_openings.json"
        for p, obj in ((b_path, self.bindings), (s_path, self.source), (r_path, self.rules), (o_path, self.opening)):
            p.write_bytes(data.encode(obj))
        sim_args = ["--sim", str(SIM_ROOT)] if SIM_ROOT is not None else []

        # Real CLI Counterexample 3: #include\tmissing.inc MUST block formal publish & report-only
        tab_rms = self.root / "tab_missing.rms"
        tab_rms.write_text("#include\tmissing.inc\n" + OPEN_RMS_BODY, encoding="utf-8")
        supp_tab = deepcopy(self.supplement)
        supp_tab["maps"]["open"] = {
            "kind": "rms",
            "path": tab_rms.name,
            "sha256": sha256(tab_rms.read_bytes()).hexdigest(),
        }
        supp_tab_p = self.root / "supp_tab.json"
        supp_tab_p.write_bytes(data.encode(supp_tab))
        out_tab = self.root / "out_tab"
        proc_tab = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "publish",
             "--source", str(s_path), "--build", str(BUILD),
             "--bindings", str(b_path), "--rules", str(r_path),
             "--openings", str(o_path), "--supplement", str(supp_tab_p),
             "--output", str(out_tab), *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc_tab.returncode, 0)
        self.assertFalse(out_tab.exists())
        proc_tab_ro = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "publish",
             "--source", str(s_path), "--build", str(BUILD),
             "--bindings", str(b_path), "--rules", str(r_path),
             "--supplement", str(supp_tab_p), "--report-only", *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_tab_ro.returncode, data.NOT_PASSED)
        rep_tab = json.loads(proc_tab_ro.stdout)
        self.assertIn("rms_parse_error", [b["code"] for b in rep_tab["blockers"]])

        # Real CLI Counterexample 2: 34% sheep + 33% sheep + 33% goat + scaling directives audited accurately
        skew_scale_rms = self.root / "skew_scale.rms"
        skew_scale_rms.write_text(
            "start_random\n"
            "  percent_chance 34\n    #const HERD_PICK 9001\n"
            "  percent_chance 33\n    #const HERD_PICK 9001\n"
            "  percent_chance 33\n    #const HERD_PICK 9002\n"
            "end_random\n"
            "<OBJECTS_GENERATION>\n"
            "create_object HERD_PICK {\n"
            "  number_of_objects 4\n  number_of_groups 2\n"
            "  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n"
            "}\n"
            "create_object 9010 {\n"
            "  number_of_objects 3\n"
            "  min_distance_to_players 11\n  max_distance_to_players 15\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n  set_place_for_every_player\n"
            "  set_scaling_to_player_number\n"
            "}\n",
            encoding="utf-8",
        )
        supp_ss = deepcopy(self.supplement)
        supp_ss["maps"]["open"] = {
            "kind": "rms",
            "path": skew_scale_rms.name,
            "sha256": sha256(skew_scale_rms.read_bytes()).hexdigest(),
        }
        supp_ss_p = self.root / "supp_ss.json"
        supp_ss_p.write_bytes(data.encode(supp_ss))
        out_ss = self.root / "out_ss"
        proc_ss = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "publish",
             "--source", str(s_path), "--build", str(BUILD),
             "--bindings", str(b_path), "--rules", str(r_path),
             "--openings", str(o_path), "--supplement", str(supp_ss_p),
             "--output", str(out_ss), *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_ss.returncode, 0, proc_ss.stderr)
        cov_disk = json.loads((out_ss / "wildlife.coverage.json").read_text(encoding="utf-8"))
        summ_disk = json.loads((out_ss / "wildlife.summary.json").read_text(encoding="utf-8"))
        open_groups = cov_disk["maps"]["open"]["groups"]
        self.assertEqual(open_groups[0]["field_origins"]["species"], "engine_approximation")
        self.assertEqual(open_groups[0]["field_origins"]["repeats"], "engine_approximation")
        self.assertEqual(open_groups[0]["species_weights"]["aggregated_percent"], {"sheep": 67, "goat": 33})
        self.assertEqual(open_groups[2]["field_origins"]["count"], "engine_approximation")
        self.assertEqual(open_groups[2]["field_origins"]["repeats"], "provable_derivation")
        self.assertGreaterEqual(summ_disk["map_summary"]["non_uniform_weight_groups"], 2)
        self.assertGreaterEqual(summ_disk["map_summary"]["scaled_groups"], 3)
        # Sanitized summary still leaks no names/IDs/paths
        summ_text = json.dumps(summ_disk, ensure_ascii=False)
        for secret in ("sheep", "goat", "9001", "skew_scale.rms", "shared_consts.inc"):
            self.assertNotIn(secret, summ_text)

        # Table map duplicate species blocked (cannot smuggle weights via duplicate names)
        supp_dup_tbl = deepcopy(self.supplement)
        supp_dup_tbl["maps"]["islands"]["groups"][0]["species"] = ["sheep", "sheep", "goat"]
        _, cov_dup_tbl, _ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=supp_dup_tbl,
            sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertFalse(cov_dup_tbl["publishable"])
        self.assertIn("duplicate_group_species", [b["code"] for b in cov_dup_tbl["blockers"]])

        # Real CLI positive: valid tab/mixed-whitespace #include & #include_drs publish + check pass
        valid_tab_rms = self.root / "coast_tab_valid.rms"
        valid_tab_rms.write_text(
            " \t #include_drs \t shared_consts.inc \t 54321\n"
            "<OBJECTS_GENERATION>\n"
            "create_object SYN_HERD_A {\n"
            "  number_of_objects 4\n  min_distance_to_players 4\n  max_distance_to_players 6\n"
            "  group_placement_radius 2\n  set_gaia_object_only\n  set_place_for_every_player\n"
            "}\n",
            encoding="utf-8",
        )
        supp_ok_tab = deepcopy(self.supplement)
        supp_ok_tab["maps"]["coast"] = {
            "kind": "rms",
            "path": valid_tab_rms.name,
            "sha256": sha256(valid_tab_rms.read_bytes()).hexdigest(),
            "includes_dir": "includes",
        }
        supp_ok_tab_p = self.root / "supp_ok_tab.json"
        supp_ok_tab_p.write_bytes(data.encode(supp_ok_tab))
        out_ok_tab = self.root / "out_ok_tab"
        proc_ok = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "publish",
             "--source", str(s_path), "--build", str(BUILD),
             "--bindings", str(b_path), "--rules", str(r_path),
             "--openings", str(o_path), "--supplement", str(supp_ok_tab_p),
             "--output", str(out_ok_tab), *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
        cov_ok = json.loads((out_ok_tab / "wildlife.coverage.json").read_text(encoding="utf-8"))
        self.assertEqual(cov_ok["maps"]["coast"]["resolved_includes"][0]["directive"], "#include_drs")
        self.assertEqual(cov_ok["maps"]["coast"]["resolved_includes"][0]["resolved"], "shared_consts.inc")
        self.assertEqual(cov_ok["maps"]["coast"]["resolved_includes"][0]["drs_id"], 54321)
        proc_chk = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "check",
             "--profile", str(out_ok_tab), "--build", str(BUILD),
             "--rules", str(r_path), "--openings", str(o_path), *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_chk.returncode, 0, proc_chk.stderr)
        self.assertTrue(json.loads(proc_chk.stdout)["ok"])

        # Real CLI negative: conflicting scaling directives (map_size + player_number) block formal publish
        conf_rms = self.root / "conf_scale.rms"
        conf_rms.write_text(
            "<OBJECTS_GENERATION>\n"
            "create_object 9010 {\n"
            "  number_of_objects 3\n  number_of_groups 2\n"
            "  min_distance_to_players 10\n  max_distance_to_players 14\n"
            "  group_placement_radius 2\n"
            "  set_gaia_object_only\n  set_place_for_every_player\n"
            "  set_scaling_to_map_size\n  set_scaling_to_player_number\n"
            "}\n",
            encoding="utf-8",
        )
        supp_conf = deepcopy(self.supplement)
        supp_conf["maps"]["open"] = {
            "kind": "rms",
            "path": conf_rms.name,
            "sha256": sha256(conf_rms.read_bytes()).hexdigest(),
        }
        supp_conf_p = self.root / "supp_conf.json"
        supp_conf_p.write_bytes(data.encode(supp_conf))
        out_conf = self.root / "out_conf"
        proc_conf = subprocess.run(
            [sys.executable, "-m", "tools.sim_wildlife", "publish",
             "--source", str(s_path), "--build", str(BUILD),
             "--bindings", str(b_path), "--rules", str(r_path),
             "--openings", str(o_path), "--supplement", str(supp_conf_p),
             "--output", str(out_conf), *sim_args],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc_conf.returncode, 0)
        self.assertFalse(out_conf.exists())

    def test_write_once_private_profile_never_overwrites_and_rejects_tampering(self):
        doc, cov, summ = sw.convert_wildlife(
            self.source, self.rules, bindings=self.bindings, supplement=self.supplement,
            opening_book=self.opening, sim_root=SIM_ROOT, base_dir=self.root,
        )
        folder = sw.default_output(BUILD, self.rules_sha, root=self.root / "releases")
        sw.publish_wildlife(folder, doc, cov, summ, build=BUILD)
        # Idempotent identical publish succeeds
        sw.publish_wildlife(folder, doc, cov, summ, build=BUILD)
        # Different publish into same folder refused
        doc2 = deepcopy(doc)
        doc2["label"] = "altered"
        cov2 = deepcopy(cov)
        cov2["wildlife_sha256"] = sw.sim_digest(doc2)
        summ2 = json.loads(data.encode(sw.summarize(cov2)))
        self.assertRaisesRegex(
            ValueError, "different conversion",
            sw.publish_wildlife, folder, doc2, cov2, summ2, build=BUILD,
        )
        # Tampering wildlife.json or setting calibrated=true fails load_published
        w_path = folder / "wildlife.json"
        orig = w_path.read_bytes()
        w_path.write_text(json.dumps(doc2), encoding="utf-8")
        self.assertRaisesRegex(ValueError, "changed after publication", sw.load_published, folder, BUILD)
        w_path.write_bytes(orig)
        # Tampering calibrated=true in release.json (even with valid file digests) fails load_published
        m_path = folder / sw.MANIFEST
        m_orig = m_path.read_bytes()
        m_bad = json.loads(m_orig)
        m_bad["calibrated"] = True
        m_path.write_bytes(data.encode(m_bad))
        self.assertRaisesRegex(ValueError, "calibrated=false", sw.load_published, folder, BUILD)
        m_path.write_bytes(m_orig)
        # Validate clean load still works
        loaded, meta = sw.load_published(folder, BUILD, expected_rules_sha256=self.rules_sha)
        self.assertEqual(meta["calibrated"], False)
        self.assertEqual(meta["training_eligible"], False)
        self.assertEqual(loaded["wildlife.json"], doc)

    def test_discover_and_cli_roundtrip(self):
        # Discovery helper lists candidate Gaia animal slots without publishing
        cands = sw.discover_gaia_animals(synthetic_dat())
        ids = {c["id"] for c in cands}
        self.assertTrue({9001, 9002, 9003, 9010, 9020, 9021, 9030, 9031} <= ids)

        # Write inputs for CLI publish --report-only, publish, and check
        b_path = self.root / "bindings.json"
        s_path = self.root / "source.json"
        r_path = self.root / "rules.json"
        o_path = self.root / "openings.json"
        supp_path = self.root / "supplement.json"
        for p, obj in ((b_path, self.bindings), (s_path, self.source), (r_path, self.rules),
                       (o_path, self.opening), (supp_path, self.supplement)):
            p.write_bytes(data.encode(obj))

        # Report-only without supplement exits NOT_PASSED (3) and writes nothing
        rel_root = self.root / "cli_releases"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
            sw.main(["publish", "--source", str(s_path), "--build", str(BUILD),
                     "--bindings", str(b_path), "--rules", str(r_path), "--report-only"])
        self.assertEqual(ctx.exception.code, data.NOT_PASSED)
        self.assertFalse(rel_root.exists())

        # Full CLI publish + check
        sim_args = ["--sim", str(SIM_ROOT)] if SIM_ROOT is not None else []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sw.main(["publish", "--source", str(s_path), "--build", str(BUILD),
                     "--bindings", str(b_path), "--rules", str(r_path), "--openings", str(o_path),
                     "--supplement", str(supp_path), "--root", str(rel_root), *sim_args])
        out = json.loads(buf.getvalue())
        profile_dir = Path(out["folder"])
        self.assertTrue((profile_dir / "wildlife.json").is_file())
        self.assertTrue((profile_dir / "wildlife.coverage.json").is_file())
        self.assertTrue((profile_dir / "wildlife.summary.json").is_file())

        chk_buf = io.StringIO()
        with contextlib.redirect_stdout(chk_buf):
            sw.main(["check", "--profile", str(profile_dir), "--build", str(BUILD),
                     "--rules", str(r_path), "--openings", str(o_path), *sim_args])
        chk = json.loads(chk_buf.getvalue())
        self.assertTrue(chk["ok"])
        self.assertEqual(chk["rules_sha256"], self.rules_sha)


@unittest.skipIf(SIM_ROOT is None, "AOE2_sim PR #106+ checkout not available (set AOE2_SIM_ROOT or PYTHONPATH)")
class RealSimReaderAcceptanceTests(unittest.TestCase):
    """End-to-end verification against the real AOE2_sim PR #106 wildlife reader, match, and ledger."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bindings = synthetic_bindings()
        self.source = synthetic_source(bindings=self.bindings)
        self.rules_doc = synthetic_rules(SIM_ROOT)
        self.opening_doc = synthetic_opening(SIM_ROOT)
        self.rules_sha, _ = sw.rules_binding(self.rules_doc, sim_root=SIM_ROOT)
        self.supplement = synthetic_supplement(self.root, self.rules_sha)
        self.doc, self.cov, self.summ = sw.convert_wildlife(
            self.source, self.rules_doc, bindings=self.bindings, supplement=self.supplement,
            opening_book=self.opening_doc, sim_root=SIM_ROOT, base_dir=self.root,
        )
        self.assertTrue(self.cov["publishable"], self.cov["blockers"])
        self.rules_mod, self.wildlife_mod = sw._load_sim(SIM_ROOT)

    def test_real_sim_match_setup_preflight_session_and_ledger_pass(self):
        import importlib
        match_mod = importlib.import_module("sim.match")
        econ_mod = importlib.import_module("sim.economy")
        acct_mod = importlib.import_module("sim.accounting")
        preflight_mod = importlib.import_module("sim.preflight")
        session_mod = importlib.import_module("sim.session")

        rules = self.rules_mod.Rules.from_dict(self.rules_doc)
        base_digest = sw.sim_digest(self.opening_doc)
        # Load through wildlife.load() from actual published JSON file on disk
        folder = sw.publish_wildlife(self.root / "pub", self.doc, self.cov, self.summ, build=BUILD)
        loaded_profile = self.wildlife_mod.load(folder / "wildlife.json")
        extended = self.wildlife_mod.opening(self.opening_doc, loaded_profile, rules=rules)

        # Original opening is unchanged; extended opening has distinct digest
        self.assertEqual(sw.sim_digest(self.opening_doc), base_digest)
        self.assertNotEqual(sw.sim_digest(extended), base_digest)

        # Preflight passes
        pf = preflight_mod.preflight(rules, extended)
        self.assertTrue(pf["ok"], pf)

        # Real match setup, stepping, audit, and accounting reconciliation pass across all 3 terrains
        for terrain in ("open", "coast", "islands"):
            with self.subTest(terrain=terrain):
                res = match_mod.play(
                    match_mod.Match(terrain=terrain, limit_s=30), seed=17, rules=rules, book=extended,
                )
                wrep = res["systems"]["wildlife"]
                self.assertEqual(wrep["provenance"]["kind"], "converted")
                self.assertEqual(wrep["provenance"]["rules_sha256"], rules.fingerprint)
                self.assertEqual(wrep["provenance"]["build"], str(BUILD))
                self.assertTrue(wrep["species"])
                w, _ = match_mod.setup(match_mod.Match(terrain=terrain, limit_s=30), seed=17,
                                       rules=rules, book=extended, trace=True)
                for _ in range(16):
                    w.step()
                w.systems.wildlife.audit(w)
                econ_mod.audit(w)
                self.assertTrue(acct_mod.summarize(w)["reconciliation"]["ok"])

        # Batch runner accepts matching rules and rejects cross-rule mismatch as unsupported
        batch_mod = importlib.import_module("sim.batch")
        other_doc = deepcopy(self.rules_doc)
        other_doc["types"]["villager"]["hp"] += 1
        other_rules = self.rules_mod.Rules.from_dict(other_doc)
        mcfg_dict = {"terrain": "open", "limit_s": 8}
        batch_good = batch_mod.run_batch(
            [{"id": "ok", "mode": "match", "seed": 1, "config": mcfg_dict, "book": extended}],
            rules=rules,
        )
        self.assertEqual(batch_good["rows"][0]["status"], "ok")
        batch_bad = batch_mod.run_batch(
            [{"id": "cross", "mode": "match", "seed": 1, "config": mcfg_dict, "book": extended}],
            rules=other_rules,
        )
        self.assertEqual(batch_bad["rows"][0]["status"], "unsupported")

        # Session save/load/fork parity
        sess = session_mod.Session.match(match_mod.Match(limit_s=12), seed=5, rules=rules, book=extended, manual=(1, 2))
        sess.step({1: [], 2: []})
        reloaded = session_mod.Session.loads(sess.dumps())
        self.assertEqual(reloaded.checksum, sess.checksum)
        forked = reloaded.fork()
        sess.step({1: [], 2: []})
        forked.step({1: [], 2: []})
        self.assertEqual(forked.checksum, sess.checksum)

    def test_real_sim_rejects_cross_rule_version_bad_sha_and_incomplete_draft(self):
        rules = self.rules_mod.Rules.from_dict(self.rules_doc)
        other_doc = deepcopy(self.rules_doc)
        other_doc["types"]["villager"]["hp"] += 1
        other_rules = self.rules_mod.Rules.from_dict(other_doc)
        self.assertNotEqual(rules.fingerprint, other_rules.fingerprint)

        # Cross-rules mismatch rejected by real SIM reader
        with self.assertRaisesRegex(ValueError, "规则指纹"):
            self.wildlife_mod.opening(self.opening_doc, self.doc, rules=other_rules)

        # Empty, malformed, 64-zero SHA, illustrative+SHA, extra provenance key -> all rejected
        bad_cases = [
            dict(self.doc, provenance={"kind": "converted", "rules_sha256": ""}),
            dict(self.doc, provenance={"kind": "converted", "rules_sha256": "0" * 64}),
            dict(self.doc, provenance={"kind": "converted", "rules_sha256": self.rules_sha.upper()}),
            dict(self.doc, provenance={"kind": "illustrative", "rules_sha256": self.rules_sha}),
            dict(self.doc, provenance={"kind": "converted", "rules_sha256": self.rules_sha, "extra": 1}),
            dict(self.doc, extra_top=True),
        ]
        for idx, bad in enumerate(bad_cases):
            with self.subTest(bad=idx), self.assertRaises(ValueError):
                self.wildlife_mod.opening(self.opening_doc, bad, rules=rules)

        # Non-publishable DAT-only draft (contains explicit nulls) rejected by real SIM UnknownParameter
        draft, cov, _ = sw.convert_wildlife(
            self.source, self.rules_doc, bindings=self.bindings, supplement=None, sim_root=SIM_ROOT,
        )
        self.assertFalse(cov["publishable"])
        with self.assertRaises(self.wildlife_mod.UnknownParameter):
            self.wildlife_mod.opening(self.opening_doc, draft, rules=rules)

        # Unbound report-only drafts (deleted/null/mismatched supplement rules_sha256) are ALSO rejected by real SIM
        for label, mutate in (
            ("deleted", lambda s: s.pop("rules_sha256", None)),
            ("null", lambda s: s.__setitem__("rules_sha256", None)),
            ("mismatch", lambda s: s.__setitem__("rules_sha256", other_rules.fingerprint)),
        ):
            with self.subTest(unbound_draft=label):
                supp_bad = deepcopy(self.supplement)
                mutate(supp_bad)
                unbound_draft, ucov, _ = sw.convert_wildlife(
                    self.source, self.rules_doc, bindings=self.bindings, supplement=supp_bad,
                    sim_root=SIM_ROOT, base_dir=self.root, report_only=True,
                )
                self.assertFalse(ucov["publishable"])
                self.assertFalse(ucov["version_matched"])
                with self.assertRaises(ValueError):
                    self.wildlife_mod.opening(self.opening_doc, unbound_draft, rules=rules)


if __name__ == "__main__":
    unittest.main()
