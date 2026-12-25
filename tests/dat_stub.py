"""Synthetic DAT bytes in the 8.9 layout, written by the real parser. No game data.

The parser is not part of this repository. Set AOE2_GENIEUTILS to the pinned wheel or to a source
folder of genieutils-py 0.1.2, or keep the wheel in build/sim-data/wheels. Otherwise the tests that
need it are skipped. A source folder is packed into a temporary archive first.
"""
import atexit
from functools import lru_cache
from hashlib import sha256
import importlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
from zipfile import ZipFile
import zlib

from tools import sim_data as data

SOURCE = Path(os.environ.get("AOE2_GENIEUTILS") or data.WORK / "wheels" / data.WHEEL)
AVAILABLE = SOURCE.is_file() or (SOURCE / "genieutils" / "datfile.py").is_file()
REASON = "genieutils-py 0.1.2 is not on this computer, see tests/dat_stub.py"


@lru_cache
def wheel():
    if SOURCE.is_file():
        return SOURCE
    folder = Path(mkdtemp())
    atexit.register(shutil.rmtree, folder, True)
    path = folder / "local-source.zip"
    with ZipFile(path, "w") as out:
        for item in sorted((SOURCE / "genieutils").glob("*.py")):
            out.write(item, f"genieutils/{item.name}")
    return path


def wheel_hash():
    return sha256(wheel().read_bytes()).hexdigest()


@lru_cache
def module(name="datfile"):
    sys.path.insert(0, str(wheel().resolve()))
    try:
        return importlib.import_module(f"genieutils.{name}")
    finally:
        sys.path.pop(0)


def blank(class_, lead=b""):
    """A record whose fields are all zero, except for the first bytes. Every count is zero as well."""
    common = module("common")

    class Zeros(common.ByteHandler):
        first = lead

        def consume_range(self, length):
            given, self.first = self.first[:length], b""
            self.offset += length
            return memoryview(given.ljust(length, b"\0"))

        def read_debug_string(self):
            return ""

    source = Zeros(memoryview(b""))
    source.version = common.Version.VER_89
    return class_.from_bytes(source)


@lru_cache
def content():
    """A small but complete file: every section exists, and the counted ones have members."""
    lib = module()
    dat = blank(lib.DatFile, b"VER 8.9")
    restriction = lib.TerrainRestriction([1.0, 0.0], [blank(module("terrainrestriction").TerrainPassGraphic)] * 2)
    dat.terrain_restrictions, dat.float_ptr_terrain_tables, dat.terrain_pass_graphic_pointers = [restriction], [7], [9]
    dat.player_colours, dat.sounds = [blank(lib.PlayerColour)], [blank(lib.Sound)]
    drawn = blank(lib.Graphic)
    drawn.name = "drawn"
    dat.graphics = [drawn, None, blank(lib.Graphic)]
    command = module("effect").EffectCommand
    dat.effects = [lib.Effect("first", [command(4, 1, -1, 0, 5.0), command(3, 0, 1, -1, 0.0)]), lib.Effect("empty", [])]
    dat.unit_headers = [blank(lib.UnitHeaders)]
    parts = module("unit")
    soldier = blank(parts.Unit, bytes([70]))
    soldier.name, soldier.id = "soldier", 1
    soldier.type_50.attacks = [blank(parts.AttackOrArmor)]
    soldier.creatable.train_locations = [parts.TrainLocation(21, 12, 1, 16000), parts.TrainLocation(15, 87, 2, 16001)]
    house = blank(parts.Unit, bytes([80]))
    for name in ("Gaia", "Test"):
        civ = blank(lib.Civ)
        civ.name, civ.resources, civ.units = name, [1.0, 2.0], [house, soldier, None]
        dat.civs.append(civ)
    tech = blank(lib.Tech)
    tech.name, tech.research_locations = "research", [blank(module("tech").ResearchLocation)] * 2
    dat.techs = [tech]
    dat.tech_tree.building_connections = [blank(module("techtree").BuildingConnection)]
    return dat.to_bytes()


def pack(raw):
    """One raw-deflate stream, the container of the original file."""
    stream = zlib.compressobj(wbits=-15)
    return stream.compress(raw) + stream.flush()
