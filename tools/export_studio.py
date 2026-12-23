"""Export the audited joint profile to local, ignored Studio data. No game or training."""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import host_battle_profile as battle, host_opening_check as opening


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def collect(home):
    """Reuse host_battle_profile, including its three-way merge and original input checks."""
    from sim.per.host_catalog import Catalog
    from sim.rules import digest
    rules, lookup, book = battle.components(home, reference=True)
    if lookup["rules_sha256"] != rules.fingerprint or digest(rules.export()) != rules.fingerprint:
        raise ValueError("combined rules cannot round-trip")
    systems = book["systems"]
    # No construction, economy or match victory modules in a free battle.
    weapons = dict(projectiles=systems["projectiles"], timing=systems["timing"],
                   battlefield=dict(weapons=systems["battlefield"]["weapons"]))
    catalog = Catalog(rules, lookup)
    export = {"rules.json": rules.export(), "openings.json": book,
              "systems.json": weapons, "lookup.json": lookup}
    receipt = dict(schema="ab.studio.v1", build=lookup["build"], calibrated=False,
                   training_eligible=False, catalog=catalog.digest, types=len(rules.types),
                   techs=len(rules.techs), civilizations=len(rules.civilizations),
                   files={name: digest(value) for name, value in export.items()})
    return export, receipt


def write(home, target):
    from sim.per.host_catalog import Catalog

    export, receipt = collect(home)
    folder = target / "live-v1"
    if folder.exists():
        # A repeat run accepts identical complete files only. It never repairs or overwrites.
        for name, value in export.items():
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != encode(value):
                raise ValueError(f"{name} differs in {folder}, choose a new directory")
        return receipt
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target, prefix=".studio-") as tmp:
        candidate = Path(tmp) / "live-v1"
        candidate.mkdir()
        for name, value in export.items():
            data = encode(value)
            if sha256(data).hexdigest() != receipt["files"][name]:
                raise ValueError("inconsistent encoding")
            (candidate / name).write_bytes(data)
        loaded = Catalog.load(candidate / "rules.json", candidate / "lookup.json")
        if loaded.digest != receipt["catalog"] or loaded.rules.fingerprint != receipt["files"]["rules.json"]:
            raise ValueError("inconsistent local object index")
        candidate.rename(folder)
    return receipt


def write_civilizations(game, target):
    """Extract only the local numeric slots that the joint PER host can verify."""
    from sim.per.host_catalog import CIVS, Catalog
    from sim.per.host_civs import bind
    from sim.per.language import ScriptError
    from sim.rules import Rules

    data = (game / "resources/_common/dat/civilizations.json").read_bytes()
    if sha256(data).hexdigest() != "04e19a8d86262cf94195b3ebd47f4e1cd0bed24d4e95231d973b478376a05226":
        raise ValueError("expected the paired Build 188329 civilization table")
    raw = json.loads(data)
    live = target / "live-v1"
    rules = Rules.load(live / "rules.json")
    index = json.loads((live / "lookup.json").read_bytes())
    fields = ("internal_name", "era", "unique_unit_id", "elite_unique_unit_id",
              "unique_unit_line", "unique_unit_upgrade_id", "unique_tech_id_1", "unique_tech_id_2")
    rows = [None] * len(raw["civilization_list"])
    labels, unresolved = [], {}
    for name in sorted(rules.civilizations):
        try:
            bind(index, raw, [name], CIVS)
        except ScriptError as error:
            unresolved[name] = str(error)
            continue
        owner = index["civilizations"][name]["id"]
        rows[owner] = {key: raw["civilization_list"][owner][key] for key in fields}
        labels.append(name)
    doc = dict(civilization_list=rows, labels=labels)
    payload = encode(doc)
    if sha256(payload).hexdigest() != "37727884d5c54799dfc85f7bb53a41ba5564a61e8b48c17ef3f2efc5cb2c10d5":
        raise ValueError("unexpected local civilization bindings")
    catalog = Catalog(rules, index, civilizations=doc, labels=labels)
    path = live / "civilizations.json"
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise ValueError("keep existing civilization bindings, choose a new directory")
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    return dict(bound=len(labels), catalog=catalog.digest, unresolved=unresolved)


def write_controllers(releases, target):
    """Copy only two local Bot packages, pinned by the existing startup audit."""
    records = {}
    payloads = {}
    for key, label in (("core060", "AB-Core 0.6.0"), ("net075", "AB-NetK 0.7.5")):
        suffix, entry, expected = opening.ARCHIVES[key]
        filename = f"AOE2_BOT-{suffix}.zip"
        data = (releases / filename).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"local release changed: {filename}")
        payloads[filename] = data
        records[key] = dict(label=label, root=filename, entry=f"resources/_common/ai/{entry}.per",
                            per_root="resources/_common/ai", xs_root="resources/_common/xs",
                            sha256=expected, approximate=True, gather=True, require_civ=True)
    payloads["registry.json"] = encode(records)
    destination = target / "local-ai"
    if destination.exists():
        for filename, data in payloads.items():
            path = destination / filename
            if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
                raise ValueError(f"keep existing {filename}, choose a new directory")
        return sorted(records)
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target, prefix=".controllers-") as tmp:
        staging = Path(tmp) / "local-ai"
        staging.mkdir()
        for filename, data in payloads.items():
            (staging / filename).write_bytes(data)
        staging.rename(destination)
    return sorted(records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True, help="trusted standalone simulator checkout")
    parser.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    parser.add_argument("--output", type=Path, help="local profile directory, defaults to SIM/data/profiles")
    parser.add_argument("--releases", type=Path, help="optional directory of the two audited local Bot ZIPs")
    parser.add_argument("--game", type=Path, help="read the paired civilization table only, never launch")

    args = parser.parse_args()
    opening.use_sim(args.sim)
    target = args.output or args.sim / "data" / "profiles"
    if args.releases and not args.game:
        parser.error("--releases requires --game to verify unique unit and technology identifiers")
    receipt = write(args.profiles, target)
    if args.game:
        receipt["script_civilizations"] = write_civilizations(args.game, target)
    if args.releases:
        receipt["local_controllers"] = write_controllers(args.releases, target)
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
