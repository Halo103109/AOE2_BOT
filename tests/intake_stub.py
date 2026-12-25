"""A synthetic installation that passes the whole intake, except for the parser itself. No game data."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from tests import conversion_stub
from tools import conversion_release as release
from tools import dat_strict
from tools import sim_data as data

BUILD, VERSION = conversion_stub.BUILD, "VER 8.9"
RAMS, OTHER = "-291", "33"
# Object 35 is in both lines. The trees of the synthetic cache list 1258, but never 35.
SHARED = [(-291, [1258, 35, 422]), (33, [35]), (1, [4, 24, 492])]


def table(rows=SHARED):
    return json.dumps(dict(UnitLines=[dict(LineID=k, IDChain=v) for k, v in rows])).encode()


def cache(build=BUILD, clean=True):
    """Rules that pass the real audit. The two records with an unknown operation can be left out."""
    rules, reference = conversion_stub.cache(build)
    rules["dat_version"] = VERSION
    if clean:
        for rows in rules["effects"].values():
            rows[:] = [c for c in rows if c[0] in dat_strict.OPERATIONS]
    for civ in rules["civs"].values():       # the stub states the links, the audit derives them from the trees
        for e in civ["entries"]:
            if e["kind"] != "tech" and str(e["id"]) in rules["triggers"]:
                e["trigger_tech_id"] = rules["triggers"][str(e["id"])]["trigger"]
    rules["triggers"] = data.trigger_links(rules["civs"], rules["techs"], rules["effects"])
    return rules, reference


def reading(rules, raw=b"synthetic"):
    commands = [(c[0], c[3]) for rows in rules["effects"].values() for c in rows]
    return dict(schema="ab.dat.intake.v1", dat_version=VERSION, parser_sha256=data.WHEEL_HASH,
                file_sha256=sha256(raw).hexdigest(), file_bytes=len(raw), content_bytes=56,
                rewritten_pointers={k: 0 for k in dat_strict.POINTER_SLOTS}, **dat_strict.usage(commands))


def inventory(rules, raw=b"synthetic", lines=None):
    files = {name: sha256(name.encode()).hexdigest() for name in data.INPUTS}
    files.update({data.RULES: sha256(raw).hexdigest(), data.LINES: sha256(lines or table()).hexdigest()})
    return dict(exe_version=None, steam_build=None, files=files, tree_count=len(rules["civs"]), trees_sha256="0" * 64)


def ingest(root, build=BUILD, *, rows=SHARED, observed=None, later=None, clean=True, **changes):
    """Run release.ingest. Only the parser, the inventory and the object census are replaced."""
    rules, _ = cache(build, clean)
    raw = table(rows)
    seen = observed or inventory(rules, lines=raw)
    views, found = iter([seen, later or seen]), {**reading(rules), **changes}
    game = Path(root) / "game"
    (game / data.DAT).mkdir(parents=True, exist_ok=True)
    (game / data.LINES).write_bytes(raw)
    slots = conversion_stub.census(rules)["scope"]["slots"]["0"]

    def extract(folder, dat, pin):
        kept = {k: v for k, v in data.checked_lines(folder / data.LINES, slots) if set(v) & data.tree_objects(rules)}
        return dict(rules, lines=kept, input_sha256=sha256(data.encode(pin)).hexdigest())
    with ExitStack() as stack:
        for module, name, value in ((data, "inventory", lambda game: next(views)), (data, "extract", extract),
                                    (data, "decode_dat", lambda *a: (Obj(version=VERSION), found)),
                                    (data, "labels", lambda path: {}),
                                    (release, "census", lambda *a: conversion_stub.census(rules))):
            stack.enter_context(patch.object(module, name, value))
        return release.ingest(game, build, wheel=Path("wheel"), root=Path(root) / "releases")
