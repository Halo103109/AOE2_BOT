"""Run one pinned PER/XS package per fixture. Never start the game or train a policy."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from tools import teacher_audit, teacher_library

RECEIPT = teacher_library.CATALOG.with_name("host-startup.json")
SCHEMA = "ab.host.opening.v1"
DEFINES = ("difficulty-extreme", "arabia-map", "low-resources-start", "random-map",
           "tiny-map", "conquest")
ARCHIVES = {
    "net075": ("Net-075", "AB-NetK", "750b4ef6a76ff2d9a617ef996fc586f4cb5983718ab41f3a3b77e6629e7ba13e"),
    "core060": ("Core-060", "AB-Core", "57575ef351f1a19fcfbee71795cd3675c5a861059f83b44f4b78b1b108bf0ba8"),
    "j2074": ("Net-074-2", "AB-NetJ2", "e6e106c8a4fa7ce60982775598715759a9612433517bf557326c1d1356c16d5e"),
}
OPENINGS = ("rehoboam180k", "net075", "core060", "official", "mirror010f")


def use_sim(path):
    """Only import the operator's trusted, explicit simulator checkout."""
    root = path.resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from sim import match
        from sim.per import host, host_scenario, host_probe, host_services, host_vm, sources
    finally:
        sys.path.pop(0)
    for module in (match, host, host_scenario, host_probe, host_services, host_vm, sources):
        expected = root.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise ValueError("simulator import outside --sim")
    return match


def package(key, *, releases=None, game=None):
    from sim.per.sources import Archive, Directory, MappingSource
    if key in ARCHIVES:
        if releases is None:
            raise ValueError(f"{key} needs --releases")
        file, tag, digest = ARCHIVES[key]
        source = Archive(releases / f"AOE2_BOT-{file}.zip", sha256=digest)
        return source, f"resources/_common/ai/{tag}.per", "resources/_common/ai", "resources/_common/xs"
    if key == "official":
        if game is None:
            raise ValueError("official needs --game")
        manifest = json.loads(teacher_audit.MANIFEST.read_bytes())["official"]["files"]
        directory = Directory(game / "resources/_common")
        files = {}
        for name, digest in manifest.items():
            actual = directory.resolve(name)
            data = directory.read(actual)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"official input changed: {name}")
            files[actual] = data
        return MappingSource(files), teacher_audit.ENTRY, "ai", "xs"
    entries = json.loads(teacher_library.CATALOG.read_bytes())["entries"]
    item = entries[key]
    raw = teacher_library.read_entry(teacher_library.LIBRARY, item)
    name = "/".join((*item["folder"], item["stem"] + ".per"))
    return MappingSource({name: raw}), name, "", ""


def expand(key, config, *, releases=None, game=None, civ="briton", owner=1, humans=()):
    from sim.per.host_scenario import load_for_match
    source, entry, per, xs = package(key, releases=releases, game=game)
    return load_for_match(source, entry, config, owner, per_root=per, xs_root=xs,
                          humans=humans, civ=civ, defines=DEFINES)


def run(script, cfg, *, batch_misses=True):
    from sim.per.host import inspect
    from sim.per.host_probe import probe
    from sim.per.host_services import Services
    args = dict(config=cfg, seed=11, seat=1, civ="briton", every=2, batch_misses=batch_misses)
    strict = probe(script, **args)
    result = probe(script, seconds=32, allow_approximate=True, auto_gather=True, **args)
    # Count distinct approximations by category, not hits or a coverage percentage.
    result["approximations"] = dict(Counter(tag.split(":")[0] for tag in result["approximations"]))
    result["strict_first_stop"] = strict.get("error")
    result["inputs"] = dict(entry_sha256=script.files[script.entry], file_count=len(script.files),
                            constants=len(script.symbols))
    result["static_gaps"] = [g["operation"] for g in inspect(script, service=Services)["gaps"]]
    return json.loads(json.dumps(result))


def digest(samples):
    return sha256(json.dumps(samples, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def verify(receipt, actual):
    if (receipt.get("schema") != SCHEMA or set(receipt["samples"]) != set(OPENINGS)
            or receipt["samples_sha256"] != digest(receipt["samples"])):
        raise ValueError("invalid opening receipt")
    if not actual:
        raise ValueError("no samples to verify")
    for key, item in actual.items():
        if (key not in OPENINGS or item.get("training_eligible") is not False
                or item.get("fixture") != "one-active-seat" or item != receipt["samples"][key]):
            raise ValueError(f"opening changed: {key}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--game", type=Path, help="local game root, only used for official")
    parser.add_argument("--releases", type=Path)
    parser.add_argument("--sample", choices=OPENINGS, action="append", help="defaults to all five")
    parser.add_argument("--no-batch", action="store_true", help="repeat sparse lookups one at a time")
    parser.add_argument("--check", action="store_true", help="verify selected samples against frozen receipt")
    args = parser.parse_args()
    match = use_sim(args.sim)
    cfg = match.Match(cap=100, limit_s=60)
    samples = {}
    for key in dict.fromkeys(args.sample or OPENINGS):
        script = expand(key, cfg, releases=args.releases, game=args.game)
        samples[key] = run(script, cfg, batch_misses=not args.no_batch)
        print(key, samples[key]["scans"], "scans", file=sys.stderr, flush=True)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), samples)
        print("Verified", len(samples), "pinned openings", digest(samples))
    else:
        print(json.dumps(dict(schema=SCHEMA, samples=samples, samples_sha256=digest(samples)),
                         sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False))
    return int(not all(s["ok"] for s in samples.values()))


if __name__ == "__main__":
    raise SystemExit(main())
