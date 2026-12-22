"""Strict local PER/XS probes of the frozen K advisor and its J2 caller. No fitting or game launch."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from tools import (host_opening_check as opening, net_arc_wire,
                   net_early_wire, net_fork, net_fork_per as bridge, net_fork_session as session,
                   net_fork_shadow as shadow, net_fork_xs as xs, net_house_wire, net_raid_wire)

RECEIPT = opening.RECEIPT.with_name("host-k.json")
SCHEMA = "ab.host.k.v1"
# Entry, return PC and caller registers of the pinned stock J2 and K packages.
ENTRY, RETURN, BINS, RECORD = 708, 712, 9244, 9252
CHOSEN, ACTOR = 15855, 15863
FROZEN = "5aac1410e82cadaa9902a47e04b906f5c411533009b01b1cd8193643cc7688f7"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def controls(script):
    """In-memory fault injections; only the abFork body changes, never a disk archive."""
    require(len(script.includes) == 1, "expected one XS library")
    key, code = next(iter(script.includes.items()))
    start = code.index("void abForkRecord()")
    require(code.startswith("void abFork() {") and code.count("void abFork() {") == 1,
            "unrecognized XS prefix")
    for name, content in (
        ("silent", ""),
        ("tie", "xsSetGoal(12814, 25); xsSetGoal(12815, 25); xsSetGoal(12816, 2);"),
        ("prefer_bow", "xsSetGoal(12814, 26); xsSetGoal(12815, 25); xsSetGoal(12816, 2);"),
    ):
        yield name, replace(script, includes={key: "void abFork() {\n" + content + "\n}\n" + code[start:]})


def scenario(program, *, n=3, hidden=False, gold=120, queued=False,
             age=2, request=4, hostile=True, civ="byzantine", stale=False, extra_house=False):
    """Inject the caller's pending request at a fixed cut, not a simulated 15-minute opening."""
    from sim import Grid, Order, Slot, World
    from sim.economy import audit
    from sim.per import Seat
    from sim.per.host_controller import HostController
    from sim.per.controller import Scan
    from sim.per.host_services import Services

    layout = Grid.plain(42, 37)
    seat = Seat(1, layout.rows, {1: (9, 10), 2: (30, 27)}, cap=100, civ=civ)
    world = World(layout, [Slot(1, age=age, stock=(72, 95, gold, 0), cap=100), Slot(2)],
                  limit_s=1000, hz=4)
    world.spawn(1, "town_center", (9, 10))
    if extra_house:
        world.spawn(1, "house", (5, 6))
    site = world.spawn(1, "range", (13.5, 9.5))
    world.spawn(2, "town_center", (30, 27))
    for j in range(n):
        world.spawn(2, "skirmisher", (30.5 if hidden else 17.5, j+7.5))
    for j in range(4):
        world.spawn(1, "archer", (11.5, 16.5+j))
    # The clock and pre-existing objects are fixture inputs. No time elapses before this cut.
    world.tick = 901 * world.hz
    if queued:
        require(world.issue({1: [Order(site, "train", item="archer")]}) == ((1, site, ""),),
                "queue precondition failed")

    ai = HostController(program, seat, rules=world.rules)
    view = world.observe(1)
    visible = sum(c.kind == "skirmisher" for c in view.visible)
    require(visible == (0 if hidden else n), "unexpected line of sight")
    machine = ai.machine
    last = len(program.rules)-1
    require(program.rules[last].actions == (("do-nothing",),), "bootstrap is not a no-op")
    machine.scan(901000, Services(Scan(ai, view), ai), pc=last)
    ai.goals.update({12000: 1, 12002: 901, 12337: 0, 12418: 1, 2: 9060, 40: 15, 84: request,
                     CHOSEN: request, ACTOR: ai.state.memory["handles"][1, site], 12072: 0})
    if stale:
        ai.goals.update({xs.ACK: 2, bridge.VALID: 1, bridge.ADVICE: 1,
                         **dict.fromkeys(xs.SCORES, 999)})
    ai.strategic[363] = 2 if hostile else -1
    service = Services(Scan(ai, view), ai)
    frame = machine.scan(901000, service, pc=ENTRY, until=RETURN)
    require(not ai.state.approximations and not ai.state.xs.default_reads,
            "strict probe relied on an approximation")
    require(711 in frame.fired and 9204 in frame.fired, "production hook did not return")
    g = ai.goals
    called = 9249 in frame.fired
    if called:
        raw = [g[i] for i in bridge.RAW]
        require(raw == [4, 0, 0, visible, 0, 0, *view.stock[:3], view.limit-view.pop-int(queued),
                        int(queued), 901], f"wrong script observation {raw}")
        require([g[i] for i in xs.INPUTS] == net_fork.encode(raw), "wrong PER feature encoding")
    orders = [o for o in service.bank.sent.values() if o is not None]
    failures = [reason for _, _, reason in service.bank.failures]
    require(g[CHOSEN] == request, "pending J2 request changed")
    result = dict(visible=visible, called=called, ack=g.get(xs.ACK), valid=g.get(bridge.VALID),
                  advice=g.get(bridge.ADVICE), scores=[g.get(i) for i in xs.SCORES] if called else None,
                  blocked=failures, order=None, cost=None, completion_ticks=None)
    if not orders:
        # The pinned 226891f receipt predates detailed reasons. Validate the
        # exact cause on new hosts before projecting it to that receipt schema.
        old = "no_eligible_site_or_budget"
        if queued:
            expected = "producer_queue_busy" if extra_house else "housing_required"
        else:
            expected = "insufficient_resources"
        require((queued or not gold) and failures == [expected if hasattr(service, "denied") else old],
                f"unexpected failure to order: {failures}")
        result["blocked"] = [old]
    else:
        expected = {4: "archer", 7: "skirmisher"}[request]
        require(orders == [Order(site, "train", item=expected)] and not failures,
                "unexpected site, extra order, or wrong unit")
        require(world.issue({1: orders}) == ((1, site, ""),), "engine rejected training")
        after = world.observe(1)
        cost = tuple(x-y for x, y in zip(view.stock, after.stock, strict=True))
        require(cost == world.rules.types[expected].cost and
                next(u for u in after.own if u.id == site).queue == (expected,), "queue or charge mismatch")
        ids = {u.id for u in view.own}
        for step in range(1, 46*world.hz):
            world.step()
            created = [u.kind for u in world.observe(1).own if u.id not in ids]
            if created:
                require(created == [expected], "different unit completed")
                result.update(order=expected, cost=list(cost), completion_ticks=step)
                break
        require(result["order"], "production did not complete")
    audit(world)
    return result


def compare_scripts(cfg, releases):
    # Pin both archives before checking the reversible attachment.
    j2 = opening.expand("j2074", cfg, releases=releases, civ="byzantine")
    k = opening.expand("net075", cfg, releases=releases, civ="byzantine")
    per = []
    for tag in ("j2074", "net075"):
        source, entry, _, _ = opening.package(tag, releases=releases)
        per.append(source.read(entry))
    require(shadow.patch(per[1], reverse=True) == per[0], "K does not restore the pinned J2 PER")
    cases = dict(contact={}, two={"n": 2}, six={"n": 6}, unseen={"hidden": True}, empty={"n": 0},
                 busy={"queued": True}, no_gold={"gold": 0}, castle={"age": 3},
                 nonhostile={"hostile": False}, pending_skirm={"request": 7}, other_civ={"civ": "briton"})
    results = {}
    for key, setup in cases.items():
        parent, child = j2, k
        if setup.get("civ"):
            parent = opening.expand("j2074", cfg, releases=releases, civ=setup["civ"])
            child = opening.expand("net075", cfg, releases=releases, civ=setup["civ"])
        a = scenario(parent, **setup)
        b = scenario(child, **setup)
        require(not a["called"] and all(a[x] == b[x] for x in ("visible", "order", "blocked",
                                                                "cost", "completion_ticks")),
                f"J2/K outcome mismatch: {key}")
        eligible = key not in ("castle", "nonhostile", "pending_skirm", "other_civ")
        require(b["called"] == eligible, f"unexpected hook eligibility: {key}")
        if eligible:
            require((b["ack"], b["valid"]) == (2, 1) and b["advice"] == int(b["scores"][3] > b["scores"][2]),
                    "failed score or acknowledgement gate")
        results[key] = b
    # The original busy fixture also hits the housing limit (4+1 of 5).
    # Free up population to isolate the occupied range on both real scripts.
    for parent_or_child in (j2, k):
        busy = scenario(parent_or_child, queued=True, extra_house=True)
        require(busy["order"] is None, "occupied range accepted a new order")
    require(results["unseen"] == results["empty"], "hidden information reached the decision")
    require(results["contact"]["advice"] == 1 and results["contact"]["order"] == "archer",
            "lost the disagreement control")
    for key, changed in controls(k):
        r = scenario(changed, stale=True)
        expect = (1, 0, 0) if key == "silent" else (2, 1, 0)
        require((r["ack"], r["valid"], r["advice"]) == expect and r["order"] == "archer",
                "stale, tied or counterfactual answer changed caller")
        if key == "silent":
            require(r["scores"] == [0]*4, "stale scores after no reply")
        results[key] = r
    return k, dict(schema=SCHEMA, eligible_for_training=False, order_authority="J2",
                   fixture="pending range request at rule 708, not a match", hz=4,
                   packages={"net075": k.digest, "j2074": j2.digest}, cases=results)


def link(rows, orders):
    """A training request can be identified here. Its acceptance cannot."""
    indexed = {(o["seat"], o["order_serial"]): o for o in orders}
    require(len(indexed) == len(orders), "duplicate order identity")
    used, pairs = set(), []
    for row in rows:
        key = row["seat"], row["serial"]
        require(key in indexed and key not in used, "missing or repeated request")
        used.add(key)
        order = indexed[key]
        require(order["seconds"] == row["seconds"] and order["original"] == 4
                and order["unit"] in (4, 7) and order["row"] == 15
                and row["raw"][6:9] == [order[k] for k in ("food", "wood", "gold")],
                "different request, clock, or stock")
        pairs.append((row, order))
    return pairs


def replay_inputs(program, rows):
    """Only the raw-to-advice portion, with the literal PER and XS from the K ZIP."""
    from sim.per.host_vm import Machine
    machines = {}
    for r in rows:
        if r["seat"] not in machines:
            machines[r["seat"]] = Machine(program, seat=r["seat"])
        m = machines[r["seat"]]
        m.state.goals.update(zip(bridge.RAW, r["raw"], strict=True))
        frame = m.scan(1000*r["seconds"], pc=BINS, stop=RECORD)
        g = m.state.goals
        require(frame.xs_calls == 1 and [g[i] for i in xs.INPUTS] == r["x"]
                and [g[i] for i in xs.SCORES] == r["scores"]
                and [g[xs.ACK], g[bridge.VALID], g[bridge.ADVICE]]
                == [r["ack"], r["valid"], r["advice"]], "PER/XS differs from observed K frame")


def observation(program, path, model_file):
    model = model_file.read_bytes()
    require(sha256(model).hexdigest() == FROZEN, "changed frozen model")
    raw = session.net_session.read(path, shadow.NAME)
    segments = session.split_starts(raw)
    counts, sizes = Counter(), []
    for segment in segments:
        original, rows = session.audit(segment, json.loads(model))
        earlier, _ = net_house_wire.split(original)
        earlier, _ = net_arc_wire.split(earlier)
        earlier, _ = net_early_wire.split(earlier)
        _, _, orders = net_raid_wire.split(earlier)
        replay_inputs(program, rows)
        sizes.append(len(rows))
        for r, o in link(rows, orders):
            require(r["valid"] == 1 and r["ack"] == 2, "missing observed reply")
            counts["verified"] += 1
            counts["advised_skirm"] += r["advice"]
            if r["raw"][3] >= 3:
                counts["reported_at_least_three"] += 1
                counts["advised_skirm_at_least_three"] += r["advice"]
                if o["unit"] == 7:
                    counts["requested_skirm"] += 1
                elif o["can7"] == 0:
                    counts["requested_bow_can7_false"] += 1
                elif o["can4"] == o["can7"] == 1:
                    counts["requested_bow_both_available"] += 1
                else:
                    counts["requested_bow_other"] += 1
            elif r["raw"][3] == 0:
                counts["reported_zero"] += 1
                counts["advised_skirm_at_zero"] += r["advice"]
    require(sum(sizes) > 0, "no K observations")
    return dict(scope="archived requests only, no game acceptance or completion information",
                frames_sha256=sha256(raw).hexdigest(), model_sha256=FROZEN,
                observations_by_segment=sizes, counts=dict(counts))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--releases", type=Path, required=True)
    p.add_argument("--session", type=Path, help="existing local K result.json")
    p.add_argument("--model", type=Path, help="frozen local model.json")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if bool(args.session) != bool(args.model):
        p.error("--session and --model must be supplied together")
    match = opening.use_sim(args.sim)
    program, result = compare_scripts(match.Match(cap=100), args.releases)
    if args.session:
        result["logged"] = observation(program, args.session, args.model)
    if args.check:
        ref = json.loads(RECEIPT.read_bytes())
        if not args.session:
            ref.pop("logged")
        require(ref == result, "K verification changed")
        print("Verified", len(result["cases"]), "cases and",
              result.get("logged", {}).get("counts", {}).get("verified", 0), "archived inputs")
    else:
        print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
