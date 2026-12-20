"""Review eight pinned sim-env runs. Only export the four absent seat files."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_file_location, spec_from_loader
import json
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "build/study-inputs"
OUTPUT = BASE / "sim-env-export-review"
INDEX = ROOT / "experiments/sim-env/exports.json"

# The pins cover setup, joint commands, all 22 source files, end state and seat digests.
# The first six snapshots matched smoke-v1.json's normalized sources. The last two
# matched the reviewed working sources byte for byte after newline normalization.
RUNS = (
    ("sim-env-arena-01", "eacc8b9737496d91e494ab8609ee903d2a3e092be4730167354252d2da009d2b"),
    ("sim-env-match-01", "183f5ef989800be3382bc0978846b78ba6e64e76523ed9ca0b0c59d5fbd3ec8a"),
    ("sim-env-notebook-cli-01", "7d60cbf270cde4697d24e4b1a9ca855ea379f9abcd5333c964c66dad1492792b"),
    ("sim-env-notebook-cli-02", "da9296651c0d6ddf30764927f67a3d886676d5b343460ea642227cc983f113cc"),
    ("sim-env-parity-01", "161d97af3a0d007bfa6a227b6605c3e159e5b2d4937455bfcaec77101bfab4b5"),
    ("sim-env-v1-runner/build/study-inputs/sim-env-notebook-01",
     "da9296651c0d6ddf30764927f67a3d886676d5b343460ea642227cc983f113cc"),
    ("sim-env-v2/arena", "5dbe5c013cc8784342d6b54ba02fe775c00d8fe3c593cd149af0806eb76e9da6"),
    ("sim-env-v2/match", "59186fdac293beedffb27c67d61f5ebe46c26e64ecb9b6667fab3b4e348f7e3e"),
)
ABSENT = {("E05", 1), ("E05", 2), ("E07", 2), ("E08", 2)}
TRANSITION = set("view actions teacher next_view inactive terminated truncated reward".split())
VIEW = set("tick hz owner allies stock age pop limit techs own visible memory resources".split())
OWN = set("id kind pos hp order ready inside capacity_used finished queue cargo cargo_kind resource_id".split())
CONTACT = set("id owner kind pos hp tick finished".split())
ORDER = set("actor verb target point item".split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, expected=None):
    # Check every parent, including Windows junctions, before opening a local input.
    p = ROOT
    for name in path.relative_to(ROOT).parts:
        require(name != "..", "outside review root")
        p /= name
        info = p.lstat()
        require(not stat.S_ISLNK(info.st_mode) and
                not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT, "linked input")
    require(path.is_file(), "missing input file")
    data = path.read_bytes()
    require(expected is None or sha256(data).hexdigest() == expected, "input hash mismatch")
    return data


class Frozen(MetaPathFinder, Loader):
    """Expose only verified Python bytes. No snapshot directory is put on sys.path."""

    def __init__(self, source, files):
        self.modules = {}
        for path, raw in files.items():
            if path.suffix == ".py":
                package = path.stem == "__init__"
                rel = path.relative_to(source)
                name = ".".join((rel.parent if package else rel.with_suffix("")).parts)
                self.modules[name] = path, raw, package

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "training":
            return spec_from_loader(fullname, self, is_package=True)
        if fullname in self.modules:
            file, _, package = self.modules[fullname]
            return spec_from_file_location(fullname, file, loader=self,
                                           submodule_search_locations=[] if package else None)
        if fullname.startswith(("training.", "sim.")):
            raise ImportError("unverified module")
        return None

    def exec_module(self, module):
        if hasattr(module, "__path__"):
            module.__path__ = []
        if module.__name__ != "training":
            path, data, _ = self.modules[module.__name__]
            exec(compile(data, str(path), "exec", dont_inherit=True), module.__dict__)


@contextmanager
def frozen_api(source, files):
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, "use -I -S -B")
    finder = Frozen(source, files)
    names = {"training", *finder.modules}
    require(not names.intersection(sys.modules), "use a fresh interpreter")
    sys.meta_path.insert(0, finder)
    try:
        from training.sim_env import archive
        yield archive
    finally:
        sys.meta_path.remove(finder)
        for name in names:
            sys.modules.pop(name, None)


def check_view(view, seat):
    require(set(view) == VIEW and view["owner"] == seat, "wrong seat or view fields")
    require(all(set(u) == OWN and set(u["order"]) == ORDER for u in view["own"]), "unexpected own fields")
    for key in ("visible", "memory"):
        require(all(set(u) == CONTACT for u in view[key]), "unexpected contact fields")
    require(all(isinstance(n, list) and len(n) == 6 for n in view["resources"]), "resource shape")


def inspect_rows(raw, seat, batches, header):
    lines = raw.splitlines()
    require(len(lines) == len(batches) == header["steps"] > 0, "wrong trajectory length")
    previous = None
    stats = dict(rows=len(lines), teacher_rows=0, teacher_holds=0, teacher_orders=0)
    for i, (line, joint) in enumerate(zip(lines, batches)):
        row = json.loads(line)
        require(set(row) == TRANSITION and row["reward"] is None, "unexpected transition fields")
        check_view(row["view"], seat)
        check_view(row["next_view"], seat)
        require(previous is None or row["view"] == previous, "view discontinuity")
        previous = row["next_view"]
        final = i + 1 == len(lines)
        for flag in ("terminated", "truncated"):
            require(row[flag] is (final and header[flag]), "wrong episode boundary")
        label = row["teacher"]
        require(row["actions"] == dict(joint["orders"]).get(seat, []), "seat actions disagree")
        require(label == dict(joint["teachers"]).get(seat), "teacher labels disagree")
        for orders in (row["actions"], label or []):
            require(all(set(o) == ORDER for o in orders), "unexpected order fields")
        if label is not None:
            stats["teacher_rows"] += 1
            stats["teacher_holds"] += not label
            stats["teacher_orders"] += len(label)
    require(previous["tick"] == header["tick"], "final tick mismatch")
    return stats


def totals(stats):
    return dict(exports=len(stats), **{key: sum(item[key] for item in stats) for key in stats[0]})


def review():
    episodes, catalog, missing = [], [], {}
    unique, groups, counts = {}, {}, []
    for i, (directory, pin) in enumerate(RUNS, 1):
        label = f"E{i:02d}"
        folder = BASE / directory
        private = folder / "private"
        header = json.loads(read(private / "manifest.json", pin))
        files = {private / k: read(private / k, h) for k, h in header["files"].items()}
        setup = json.loads(files[private / "setup.json"])
        batches = [json.loads(row) for row in files[private / "decisions.jsonl"].splitlines()]
        # replay also checks reissued labels, order receipts, final world and every seat digest.
        with frozen_api(private / "source", files) as api:
            episode = api.replay(private)
            streams = {k: b"".join(api._views(episode, k)) for k in episode.agents}
        hashes = header["seat_sha256"]
        require(set(hashes) == set(map(str, streams)), "missing learning seat")
        key = tuple(sorted(hashes.items()))
        group = groups.setdefault(key, f"G{len(groups) + 1:02d}")
        trial = []
        for seat, raw in streams.items():
            digest = hashes[str(seat)]
            require(sha256(raw).hexdigest() == digest, "unmatched replay")
            stats = inspect_rows(raw, seat, batches, header)
            counts.append(stats)
            fresh = digest not in unique
            unique.setdefault(digest, stats)
            recovered = (label, seat) in ABSENT
            if recovered:
                path = OUTPUT / label / f"seat-{seat}.jsonl"
                missing[path] = raw
            else:
                path = folder / (f"seat{seat}.jsonl" if directory.startswith("sim-env-v2/") else f"seat-{seat}.jsonl")
                require(read(path, digest) == raw, "stored trajectory disagrees")
            trial.append(dict(seat=seat, recovered=recovered, **stats))
            catalog.append(dict(run=label, group=group, seat=seat, first_copy=fresh,
                                path=path.relative_to(BASE).as_posix(), sha256=digest))
        episodes.append(dict(run=label, group=group, mode=setup["definition"]["mode"],
                             steps=header["steps"], tick=header["tick"], terminated=header["terminated"],
                             truncated=header["truncated"], seats=trial))
    require(len(missing) == len(ABSENT), "missing requested exports")
    summary = dict(schema="sim.env.exports.v1", source="sim", calibrated=False, native_trials=0,
                   training_updates=0, experiments=episodes, replayed_steps=sum(e["steps"] for e in episodes),
                   recovered_exports=len(missing), groups=len(groups), all_exports=totals(counts),
                   distinct_exports=totals(list(unique.values())))
    return summary, catalog, missing


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()


def write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="create a new, non-overwriting local export")
    parser.add_argument("--index", action="store_true", help="write the new public counts only if absent")
    args = parser.parse_args()
    if args.export:
        require(not OUTPUT.exists(), "review exists, omit --export to verify it")
    summary, catalog, missing = review()
    private_index = OUTPUT / "catalog.json"
    if args.export:
        OUTPUT.mkdir(exist_ok=False)
        for path, raw in missing.items():
            path.parent.mkdir(exist_ok=True)
            write_new(path, raw)
        write_new(private_index, encoded(catalog))
    require(read(private_index) == encoded(catalog), "catalog mismatch")
    for path, raw in missing.items():
        require(read(path) == raw, "recovered trajectory disagrees")
    if args.index:
        write_new(INDEX, encoded(summary))
    require(json.loads(read(INDEX)) == summary, "summary mismatch")
    print(json.dumps({k: v for k, v in summary.items() if k != "experiments"}))


if __name__ == "__main__":
    main()
