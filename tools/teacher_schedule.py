"""Offline diagnostics for two pinned Strategy Builder inputs. Never compiles AI code."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys

from tools import teacher_audit as audit

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "build/teacher-source"
WORK = ROOT / "build/study-inputs/teacher-schedule-v1"
RECEIPT = ROOT / "experiments/teachers/schedule-v1.json"
LOCKS = {
    "alpha": ("strategy-builder-1.0", "da13a7413e017d31bdb681a2df7f3f78f1c1c450",
              "8e5da94969a70733455ef40426a085d9c7bd97a442331d22cd8df408e23d7cef"),
    "snapshot": ("strategy-builder", "1a3773ee598e070d5f26d9161faf5929b717b488",
                 "c3d74415961e96da1005dce33ef3a8aadabe6f8e0eca937a5ccca84b37aca219"),
}
CORE = "d76811deb89c049f83f869d2186562590b2b0300"
CORE_DIGEST = "ef107a83fffc2a603dc0c23527da223afdbba3af22f13074b0c4228499bb0c36"
CORE_FILES = ("__init__.py", "world.py", "combat.py", "rules.py", "map.py", "model.py", "economy.py",
              "scenario.py", "settlement.py", "openings.json", "reference.json")
COLUMNS = ("V", "A", "F", "W", "S", "G", "U")
GOODS = ("food", "wood", "gold", "stone")
SELECTORS = ("civs", "positions", "map-style", "map-type")
ORDER_COLUMNS = ("item", "limit", "vill-count", "age-status", "deps", "Options", "Comments")
HZ, SECONDS, SEED = 4, 90, 269111


def whole(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class Point:
    """Exact, named head counts. The last column remains a separate unknown allocation."""
    villagers: int
    age_status: int
    food: int
    wood: int
    stone: int
    gold: int
    unallocated: int

    def __post_init__(self):
        if whole(self.age_status) > 300:
            raise ValueError("invalid age status")
        if whole(self.villagers) != sum(whole(v) for v in self.counts().values()):
            raise ValueError("head count not conserved")

    def counts(self):
        return {key: getattr(self, key) for key in (*GOODS, "unallocated")}

    @property
    def state(self):
        if not self.villagers:
            return "origin"
        if self.unallocated:
            return "requires_allocator"
        if self.age_status % 100:
            return "transition"
        return "fixed"

    def fixed(self):
        if self.state != "fixed":
            raise ValueError("not an independently assignable point")
        return {k: getattr(self, k) for k in GOODS}


def header(sheet, names):
    expected = dict(zip("ABCDEFG"[:len(names)], names, strict=True))
    if not sheet or sheet[0] != expected:
        raise ValueError("unexpected workbook header")


def parse_points(rows):
    """Reject guessed defaults, duplicate coordinates and undocumented two-axis segments."""
    header(rows, COLUMNS)
    points = []
    for row in rows[1:]:
        if set(row) != set("ABCDEFG") or any(
                not isinstance(x, str) or not re.fullmatch("0|[1-9][0-9]*", x) for x in row.values()):
            raise ValueError("expected seven literal integer cells")
        p = Point(*(int(row[k]) for k in "ABCDEFG"))
        if points:
            q = points[-1]
            dv, da = p.villagers-q.villagers, p.age_status-q.age_status
            if min(dv, da) < 0 or not ((dv > 0) ^ (da > 0)):
                raise ValueError("ambiguous or nonmonotonic interpolation")
        points.append(p)
    if not points:
        raise ValueError("empty allocation table")
    return tuple(points)


def lookup(points, villagers, age_status):
    """A rational interpolation diagnostic. Only explicit Points can issue an exact quota."""
    whole(villagers)
    if whole(age_status) > 300:
        raise ValueError("age status outside documented scale")
    for p in points:
        if (p.villagers, p.age_status) == (villagers, age_status):
            return "anchor", p.counts()
    for a, b in zip(points, points[1:]):
        if a.villagers == b.villagers == villagers and a.age_status < age_status < b.age_status:
            t = Fraction(age_status-a.age_status, b.age_status-a.age_status)
        elif a.age_status == b.age_status == age_status and a.villagers < villagers < b.villagers:
            t = Fraction(villagers-a.villagers, b.villagers-a.villagers)
        else:
            continue
        left, right = a.counts(), b.counts()
        return "interior", {k: (1-t)*v+t*right[k] for k, v in left.items()}
    return "off_path", None


def parse_book(tabs):
    """Keep unsupported sections as source references only. Never convert build orders."""
    if set(tabs) != {*SELECTORS, "vill-numbers", "build-order", "options"}:
        raise ValueError("unexpected worksheet set")
    header(tabs["build-order"], ORDER_COLUMNS)
    header(tabs["map-type"], ("Type", "If True", "If False"))
    header(tabs["options"], ("option", "value"))
    points = parse_points(tabs["vill-numbers"])
    votes = Counter()
    opaque = {}
    for sheet in SELECTORS:
        values = tabs[sheet][int(sheet == "map-type"):]
        columns = "ABC" if sheet == "map-type" else "AB"
        for row in values:
            if set(row) != set(columns) or not row["A"]:
                raise ValueError("unknown selector shape")
            for key in columns[1:]:
                if row[key] not in ("yes", "no", "maybe"):
                    raise ValueError("unknown selector vocabulary")
                votes[row[key]] += 1
        opaque[sheet] = len(values)
    opaque["build-order"] = sum(bool(r.get("A")) for r in tabs["build-order"][1:])
    opaque["options"] = len(tabs["options"])-1
    return points, dict(opaque=opaque, selector_counts=dict(votes))


def read_locked(root=SOURCE):
    """No network or arbitrary file lists. Recheck the actual workbook bytes before parsing."""
    manifest = json.loads(audit.MANIFEST.read_text(encoding="utf8"))
    audit.validate(manifest)
    materials = {}
    for key, (subdir, commit, expected) in LOCKS.items():
        entry = manifest["builder"][key]
        if entry["commit"] != commit or audit.summary(entry["files"]) != expected:
            raise ValueError("unknown source revision or dependency tree")
        folder = audit.local(root, subdir)
        audit.inputs(folder, entry, restore=False)
        books = {}
        for name in audit.ORDERS:
            relative = f"data/build-orders/{name}.xlsx"
            data = audit.local(folder, relative).read_bytes()
            audit.verify_file(data, entry["files"][relative], relative)
            points, info = parse_book(audit.values(BytesIO(data)))
            books[name] = dict(points=points, source=relative, sha256=entry["files"][relative], **info)
        materials[key] = books
    if materials["alpha"] != materials["snapshot"]:
        raise ValueError("versions differ; do not merge")
    return materials["snapshot"]


def coverage(books):
    tally, votes, opaque = Counter(), Counter(), Counter()
    for book in books.values():
        points = book["points"]
        votes.update(book["selector_counts"])
        opaque.update(book["opaque"])
        for p in points:
            tally[p.state] += 1
            tally["anchors"] += 1
            tally["progress_anchors"] += int(bool(p.age_status % 100))
        for a, b in zip(points, points[1:]):
            dv, da = b.villagers-a.villagers, b.age_status-a.age_status
            tally["age_segments" if da else "count_segments"] += 1
            for n in range(1, dv+da):
                v = a.villagers+(n if dv else 0)
                status = a.age_status+(n if da else 0)
                kind, values = lookup(points, v, status)
                if kind != "interior" or sum(values.values()) != v:
                    raise ValueError("inconsistent interior counts")
                exact = all(x.denominator == 1 for x in values.values())
                tally["interior_integer" if exact else "interior_fractional"] += 1
                tally["interior_unassigned"] += int(bool(values["unallocated"]))
    selected = unique_fixed(books)
    return dict(workbooks=len(books), counts=dict(tally), unique_fixed=len(selected),
                contexts=len({(p.villagers, p.age_status) for p in selected}), opaque=dict(opaque),
                selector_values=dict(votes), interpreted_build_orders=0)


def unique_fixed(books):
    points = {p for book in books.values() for p in book["points"] if p.state == "fixed"}
    return sorted(points, key=lambda p: (p.age_status, p.villagers, *p.fixed().values()))


def projection(books):
    """Private JSON-ready values. No executable path or item orders."""
    return dict(schema="local-schedule-v1", evidence="builder input only",
                age_scale=100, age_origin="dark", order_semantics="unresolved",
                adaptations="unresolved", unallocated="requires_external_allocator",
                sources={k: v[1] for k, v in LOCKS.items()},
                books={name: dict(book, points=[asdict(p) for p in book["points"]])
                       for name, book in books.items()})


def _sim_digest(folder):
    return audit.summary({k: sha256((folder/k).read_text(encoding="utf8").encode()).hexdigest()
                          for k in CORE_FILES})


def pinned():
    folder = WORK / ("core-"+CORE[:7])
    if "sim" in sys.modules or _sim_digest(folder/"sim") != CORE_DIGEST:
        raise ValueError("expected a fresh process and the audited local simulation snapshot")
    sys.path.insert(0, str(folder))


def _ring():
    for edge in (2.5, 3.5, 4.5):
        for step in range(round(edge*2)):
            side = step-edge
            yield from ((edge, side), (-side, edge), (-edge, -side), (side, -edge))


def _scene(p, reverse, rules, book):
    """One noncombat seat, TC and sufficient housing. All four resources are in sight."""
    from sim import Grid, Slot, World
    from sim.settlement import Governor

    p.fixed()
    if not 1 <= p.villagers <= 60:
        raise ValueError("outside fixture capacity")
    side, axis = (7, -1) if reverse else (3, 1)
    w = World(Grid.plain(48, 48), [Slot(side, age=p.age_status//100+1, facing=axis)],
              rules=rules, hz=HZ, seed=SEED)
    home = (24., 24.)
    w.spawn(side, "town_center", home)
    for i in range(12):
        if w.players[side].limit >= p.villagers:
            break
        w.spawn(side, "house", (24+axis*(3*i-17), 4))
    if w.players[side].limit < p.villagers:
        raise ValueError("insufficient setup housing")
    for _, (x, y) in zip(range(p.villagers), _ring()):
        w.spawn(side, "villager", (24+axis*x, 24+y))
    for i in range(8):
        x, y = 6.5, i-3.5
        positions = ((x, y), (-y, x), (-x, -y), (y, -x))
        for kind, (u, v) in zip(GOODS, positions, strict=True):
            w.resource(kind, (24+axis*u, 24+v), 2000)
    gov = Governor(w.grid.rows, rules, book, "balanced", home, (), 200, facing=axis)
    return w, side, gov


def _gather(view, gov, point):
    """Only the initial counts differ. Existing routing assigns the actual sites."""
    from sim.settlement import Decisions

    class Target(Decisions):
        def quotas(self, count, capacity, held=None, *, wood=0):
            desired = point.fixed()
            if (held or wood or point.villagers != count or point.age_status != (view.age-1)*100
                    or any(desired[k] > capacity[k] for k in GOODS)):
                raise ValueError("cannot honor the requested counts")
            return Counter(desired)

    controller = (Decisions if point is None else Target)(gov, view)
    controller.gather()
    orders = list(controller.sent.values())
    if (len(orders) != len(controller.workers)
            or any(o is None or o.verb != "gather" for o in orders)):
        raise ValueError("fixture did not assign every worker")
    goods = {n[0]: n[1] for n in view.resources if n[3] and n[4] == "land"}
    actual = Counter(goods[o.target] for o in orders)
    if point is not None and actual != Counter(point.fixed()):
        raise ValueError("actual orders differ from requested counts")
    return orders, dict(actual)


def _arm(snapshot, side, gov, point):
    from sim.rules import RESOURCES
    w = snapshot.fork()
    orders, quota = _gather(w.observe(side), gov, point)
    acks = w.issue({side: orders})
    if len(acks) != len(orders) or any(rejected for _, _, rejected in acks):
        raise ValueError("unexpected rejected collection order")
    w.advance(until=SECONDS)
    view = w.observe(side)
    receipts = [e for e in w.events if e["event"] == "delivery"]
    paid, cargo = Counter(), Counter()
    for event in receipts:
        paid[event["resource"]] += event["amount"]
    for worker in view.own:
        if worker.cargo:
            cargo[worker.cargo_kind] += worker.cargo
    ledger = w.players[side].totals
    def by_name(values):
        return Counter(dict(zip(RESOURCES, values, strict=True)))
    if (not receipts or paid != by_name(view.stock) or paid != by_name(ledger["delivered"])
            or paid+cargo != by_name(ledger["collected"])):
        raise ValueError("no delivery or inconsistent resource ledger")
    return dict(quota=quota, accepted=len(acks), delivered=dict(paid), carried=dict(cargo),
                first_delivery_tick=receipts[0]["tick"], missing_deliveries=len(set(quota)-set(paid)),
                final=w.checksum(), events=w.events)


def probe(points):
    """Paired component probe. Private per-instance details never enter the public report."""
    import sim
    from sim.rules import RESOURCES

    if tuple(RESOURCES) != GOODS:
        raise ValueError("review changed resource names")
    folder = Path(sim.__file__).parent
    book = json.loads((folder/"openings.json").read_text(encoding="utf8"))
    rules = sim.Rules.load()
    core = _sim_digest(folder)
    stats, details = Counter(), []
    for point in points:
        mirrored = []
        for reverse in (False, True):
            w, side, gov = _scene(point, reverse, rules, book)
            initial = w.checksum()
            current = _arm(w, side, gov, None)
            alternative = _arm(w, side, gov, point)
            if w.checksum() != initial:
                raise ValueError("branch modified the initial state")
            stats["paired_trials"] += 1
            stats["quotas_changed"] += int(current["quota"] != alternative["quota"])
            stats["deliveries_changed"] += int(current["delivered"] != alternative["delivered"])
            for arm in (current, alternative):
                stats["accepted"] += arm["accepted"]
                stats["ledger_checks"] += 1
                stats["active_goods_without_delivery"] += arm["missing_deliveries"]
            mirrored.append(dict(reverse=reverse, initial=initial, default=current, schedule=alternative))
        stats["mirror_differences"] += int(any(
            mirrored[0][arm][key] != mirrored[1][arm][key]
            for arm in ("default", "schedule")
            for key in ("quota", "delivered", "carried", "first_delivery_tick")))
        details.append(dict(point=asdict(point), trials=mirrored))
    return dict(core=core, commit=CORE if core == CORE_DIGEST else None, rules=rules.fingerprint,
                hz=HZ, seconds=SECONDS, seed=SEED, counts=dict(stats),
                details_sha256=audit.summary(details)), details


def _local_path(label):
    if not re.fullmatch("[a-z0-9][a-z0-9-]{0,47}", label):
        raise ValueError("expected a short plain local label")
    path = WORK/"runs"/label
    if not path.resolve().is_relative_to((ROOT/"build").resolve()) or (ROOT/"build").resolve() != ROOT/"build":
        raise ValueError("output must be inside the local build directory")
    return path


def materialize(label, payload, *, check=False):
    """Only under ignored build/. Existing runs are read-only."""
    path = _local_path(label)
    if not check:
        path.mkdir(parents=True, exist_ok=False)
    for name, obj in payload.items():
        if name not in ("schedule", "traces", "report"):
            raise ValueError("unknown result type")
        destination = audit.local(path, name+".json")
        if check:
            if audit.summary(json.loads(destination.read_text(encoding="utf8"))) != audit.summary(obj):
                raise ValueError("local artifact changed")
        else:
            with destination.open("x", encoding="utf8", newline="\n") as out:
                json.dump(obj, out, sort_keys=True, separators=(",", ":"), allow_nan=False)
                out.write("\n")


def run(*, simulate=False, freeze=False, root=SOURCE):
    books = read_locked(root)
    local = {"schedule": projection(books)}
    public = dict(schema="schedule-v1", source="Strategy Builder input workbooks",
                  authority="component diagnostics only", training_eligible=False,
                  inputs={k: dict(commit=v[1], tree_sha256=v[2]) for k, v in LOCKS.items()},
                  changed_files=["readme.md"], input_files_per_revision=len(audit.INPUTS),
                  projection_sha256=audit.summary(local["schedule"]), coverage=coverage(books),
                  driver_sha256=sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest())
    if simulate:
        if freeze:
            pinned()
        public["simulation"], local["traces"] = probe(unique_fixed(books))
    local["report"] = public
    return public, local


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true", help="compare only explicit, fully specified quotas")
    cli.add_argument("--pinned", action="store_true", help="use the locally archived simulator")
    cli.add_argument("--local", help="private run label under ignored build/")
    cli.add_argument("--check", action="store_true", help="recompute and verify public and optional local records")
    args = cli.parse_args(argv)
    if args.pinned and not args.probe:
        cli.error("use --pinned with --probe")
    report, payload = run(simulate=args.probe, freeze=args.pinned)
    if args.check:
        expected = json.loads(RECEIPT.read_text(encoding="utf8"))
        if not args.probe:
            expected.pop("simulation")
        if expected != report:
            raise ValueError("summary changed; check the locked inputs and simulation snapshot")
    if args.local:
        materialize(args.local, payload, check=args.check)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
