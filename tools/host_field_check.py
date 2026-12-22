"""Exercise object-data fields and isolated original instructions without a full match."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools import host_world_check as world


startup = world.startup
RECEIPT = world.RECEIPT.with_name("host-fields.json")
SCHEMA = "ab.host.fields.v1"
TARGETS = ("scout", "spearman", "archer", "villager", "town_center")


def programs(releases, game):
    from sim.match import Match
    from sim.per.host_scenario import load_for_match

    cfg = Match(teams=(None, None), civs=("britons", "britons"), cap=100, hz=2, limit_s=1801)
    for name in startup.OPENINGS:
        source, entry, per_root, xs_root = startup.package(name, releases=releases, game=game)
        yield name, load_for_match(source, entry, cfg, 1, per_root=per_root, xs_root=xs_root,
                                   defines=startup.DEFINES)


def fixture(catalog, kind, *, enemy=False):
    from sim import Grid, Slot, World
    from sim.per import Seat

    grid = Grid.plain(48, 36)
    positions = {1: (9, 10), 2: (17, 10)}
    seat = Seat(1, grid.rows, positions, cap=100, civ="britons")
    w = World(grid, [Slot(i, age=2, cap=100, civ="britons") for i in positions],
              rules=catalog.rules, systems={"incoming": {}, "relations": {}, "projectiles": {}},
              hz=4, limit_s=30)
    for i, pos in positions.items():
        w.spawn(i, "town_center", pos)
    owner = 2 if enemy else 1
    if kind != "town_center":
        w.spawn(owner, kind, (13.5, 14.5))
    return seat, w


def boundary(program, catalog, book, seat, view, *, approximate):
    from sim.per.controller import Scan
    from sim.per.host_controller import HostController
    from sim.per.host_services import Services
    from sim.per.host_vm import Frame

    ai = HostController(program, seat, catalog=catalog, book=book, allow_approximate=approximate)
    service = Services(Scan(ai, view), ai)
    frame = Frame(ai.machine, view.tick*1000//view.hz, service)
    service.begin(frame)
    return frame, service


def select(frame, services, kind, *, enemy):
    frame.sn[251] = 2
    code = str(services.catalog.ids[kind])
    command = "up-find-remote" if enemy else "up-find-local"
    frame.dispatch((command, "c:", code, "c:", "1"), False)
    if not frame.dispatch(("up-set-target-object", "2" if enemy else "1", "c:", "0"), False):
        raise ValueError(f"no selected target: {kind} {enemy}")
    if services.selected.kind != kind or getattr(services.selected, "owner", 1) != (2 if enemy else 1):
        raise ValueError("wrong target selected")


def probe(catalog, book, groups):
    """Each field is independently classified, including fields used only for sorting."""
    from sim.per.host_loader import load
    from sim.per.language import ScriptError
    from sim.per.sources import MappingSource

    blank = load(MappingSource({"test.per": b"(defrule (true) => (do-nothing))"}), "test.per")
    results = {}
    for kind in TARGETS:
        for mode in ("own", "visible", "type"):
            seat, w = fixture(catalog, kind, enemy=mode == "visible")
            f, s = boundary(blank, catalog, book, seat, w.observe(1), approximate=True)
            if mode != "type":
                select(f, s, kind, enemy=mode == "visible")
            ids = groups["type" if mode == "type" else "object"]
            tagged, failed, values = {}, [], {}
            for code in sorted(ids):
                f.state.approximations.clear()
                row = (("up-get-object-type-data", "c:", str(catalog.ids[kind]))
                       if mode == "type" else ("up-get-object-data",))
                try:
                    if not f.dispatch((*row, str(code), "97"), False):
                        raise ValueError("field query had no selected object")
                except ScriptError:
                    failed.append(code)
                    continue
                values[str(code)] = f.get(97)
                if f.state.approximations:
                    tagged[str(code)] = sorted(f.state.approximations)
            results[mode+"/"+kind] = dict(total=len(ids), tagged=tagged, failed=failed,
                                          values_sha256=startup.digest(values))
    return results


def original(program, operation, number, index):
    """Select an action from this exact expanded program. Never export its operands."""
    candidates = []
    for pc, side, row in program.operations():
        if side != "action" or row[0] != operation:
            continue
        if program.resolve(row[index]) == str(number):
            candidates.append((pc, row))
    if not candidates:
        raise ValueError("missing source instruction")
    return candidates[0]


def replay(name, program, catalog, book):
    """Inject selected units and execute only the implicated action, not its surrounding policy."""
    from sim import Order
    from sim.economy import audit

    if name == "rehoboam180k":
        pc, row = original(program, "up-remove-objects", 70, 2)
        seat, w = fixture(catalog, "scout", enemy=True)
        f, s = boundary(program, catalog, book, seat, w.observe(1), approximate=False)
        select(f, s, "scout", enemy=True)
        before = len(s.entries[2])
        f.pc = pc
        f.dispatch(row, False)
        after = len(s.entries[2])
        if (before, after) != (1, 0) or f.state.approximations or s.bank.sent:
            raise ValueError("projectile field did not remove the non-shooter")
        return {"rule": pc, "field": 70, "before": before, "after": after}
    pc, row = original(program, "up-get-object-data", 79, 1)
    result = {"rule": pc, "field": 79, "attempts": {}}
    for kind in ("scout", "spearman"):
        seat, w = fixture(catalog, kind)
        actor = next(u.id for u in w.observe(1).own if u.kind == kind)
        w.spawn(2, "knight", (14.15, 14.5))
        remote = next(u.id for u in w.observe(1).visible if u.kind == "knight")
        if w.issue({1: [Order(actor, "attack", remote)]})[0][-1]:
            raise ValueError("synthetic attack was rejected")
        values = []
        for step in (0, 1):
            if step:
                for _ in range(4*w.hz):
                    w.step()
                    if any(r[1] == actor and r[3] for r in w.observe(1).activity):
                        break
            f, s = boundary(program, catalog, book, seat, w.observe(1), approximate=False)
            select(f, s, kind, enemy=False)
            f.pc = pc
            f.dispatch(row, False)
            values.append(f.get(f.key(row[-1])))
            if f.state.approximations or s.bank.sent:
                raise ValueError("unexpected helper or side effect in isolated action")
        if values != [0, 1]:
            raise ValueError(f"unexpected attack count: {kind} {values}")
        audit(w)
        result["attempts"][kind] = values
    return result


def run(catalog, book, releases, game):
    from sim.per.host import object_fields
    groups = {"object": Counter(), "type": Counter()}
    source, cuts = {}, {}
    for name, program in programs(releases, game):
        found = object_fields(program, catalog.constants)
        if found["unresolved"]:
            raise ValueError(f"unresolved literal fields: {name} {found['unresolved']}")
        for scope in groups:
            groups[scope].update(found[scope])
        source[name] = dict(script=program.digest, references={k: sum(found[k].values()) for k in groups})
        if name != "official":
            cuts[name] = replay(name, program, catalog, book)
    return dict(source=source, cuts=cuts, catalog=catalog.digest,
                fields={k: {str(n): v for n, v in sorted(c.items())} for k, c in groups.items()},
                probes=probe(catalog, book, groups))


def packet(data):
    return dict(schema=SCHEMA, training_eligible=False, isolated=True,
                evidence=data, sha256=startup.digest(data))


def verify(ref, data):
    if (ref != packet(data) or set(data["source"]) != set(startup.OPENINGS)
            or set(data["cuts"]) != set(startup.OPENINGS)-{"official"}
            or len(data["probes"]) != len(TARGETS)*3
            or any(r["failed"] for r in data["probes"].values())):
        raise ValueError("field diagnostics changed or incomplete")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", required=True, type=Path)
    p.add_argument("--profiles", type=Path, default=Path("build/sim-data"))
    p.add_argument("--releases", type=Path)
    p.add_argument("--game", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    startup.use_sim(args.sim)
    catalog, book = world.profile(args.profiles, frames=True)
    data = run(catalog, book, args.releases, args.game)
    if args.check:
        verify(json.loads(RECEIPT.read_bytes()), data)
        print("Verified isolated object data probes", startup.digest(data))
    else:
        print(json.dumps(packet(data), indent=2, sort_keys=True, allow_nan=False))
    return int(any(r["failed"] for r in data["probes"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
