"""Compare isolated scanner proposals. Never turn them into engine receipts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tools import host_request_check as probe


ENGINE = "e605e8a98fda6a96634862b0bfc513c6e7999460"
INPUTS = {
    "britons": "67c1230522628fdb80bed4cfbefb808508d76fa2554dc65ef9b353492eb3fbb0",
    "byzantines": "dcb738c91738c86974d0132cdda1e33da8114636e545cfaed0c6c7ad940179e6",
}


def compare(row, civ):
    cases = row["cases"]
    seen = row["seen"]
    if (row["age"] != 2 or type(seen) is not int or seen < 0 or set(cases) != set(probe.CASES)
            or cases["control"]["checks"] != 1 or cases["control"]["proposals"] != {"archer": 1}):
        raise ValueError("missing reference archer request or altered probe coverage")
    baseline = cases["control"]["reply"]
    out = {}
    for name, (count, kind, age) in probe.CASES.items():
        state = cases[name]
        check, call = state["checks"], state["calls"]
        delta = count if not age and kind in probe.source.SKIRM else 0
        expected = seen+delta if check else None
        proposal = state["proposals"]
        if (type(check) is not int or check not in (0, 1)
                or type(call) is not int or call != int(bool(check) and civ == "byzantines")
                or state["seen_input"] != expected
                or proposal not in ({}, {"archer": 1}, {"skirmisher": 1})):
            raise ValueError("wrong current sight, request, or civilization guard")
        reply = state["reply"]
        if call:
            if (not reply or reply["ack"] != 2 or reply["valid"] != 1 or reply["skirm"] != expected
                    or reply["advice"] not in (0, 1)
                    or any(type(reply[k]) is not int for k in ("counter", "bow"))):
                raise ValueError("invalid advisor reply or input")
        elif reply is not None:
            raise ValueError("stale reply with no call")
        out[name] = dict(proposal=next(iter(proposal), "none"), checks=check, calls=call,
                         visible=expected, changed_scores=bool(reply and baseline and any(
                             reply[k] != baseline[k] for k in ("counter", "bow"))),
                         choice=reply["advice"] if reply else None)
    return out


def summarize(source, civ):
    if (source["schema"] != probe.SCHEMA or source["civ"] != civ or civ not in INPUTS
            or source["scripts"] != probe.source.PINS[civ] or source["training_eligible"] is not False
            or source["input_digest"] != INPUTS[civ] or source["hypothetical"] is not True
            or (source["hz"], source["seconds"], source["tick"]) != (2, 1500, 3000)):
        raise ValueError("wrong session, scope or package")
    trials = source["cases"]
    ticks = [r["tick"] for r in trials]
    if (len(ticks) != 17 or sorted(set(ticks)) != ticks
            or any(t not in range(0, 3000, 2) for t in ticks)):
        raise ValueError("missing, duplicate or out-of-order original check")
    rows = [compare(r, civ) for r in trials]
    out = {}
    for name in probe.CASES:
        group = [r[name] for r in rows]
        out[name] = dict(proposed=dict(Counter(r["proposal"] for r in group)),
                         checks=sum(r["checks"] for r in group), calls=sum(r["calls"] for r in group),
                         score_changes=sum(r["changed_scores"] for r in group),
                         inputs=dict(Counter(str(r["visible"]) for r in group if r["checks"])),
                         advice=dict(Counter(str(r["choice"]) for r in group if r["calls"])),
                         switches=[t for t, r in zip(ticks, group) if r["proposal"] == "skirmisher"],
                         no_order=[t for t, r in zip(ticks, group) if r["proposal"] == "none"],
                         no_check=[t for t, r in zip(ticks, group) if not r["checks"]])
    return dict(civ=civ, input_digest=source["input_digest"], session_digest=source["session_digest"],
                scripts=source["scripts"], first=source["first"], raw_digest=probe.digest(source),
                raw_window_digest=source["raw_window_digest"], cases=out, ticks=ticks,
                two_to_three=[t for t, r in zip(ticks, rows) if r["two"]["proposal"] != r["three"]["proposal"]],
                three_to_six=[t for t, r in zip(ticks, rows) if r["three"]["proposal"] != r["six"]["proposal"]])


def packet(paths):
    return dict(schema="ab.host.request-comparison.v1", engine=ENGINE, training_eligible=False,
                extra_orders_committed=False, hypothetical=True, seed=11, hz=2, seconds=1500,
                runs={c: summarize(json.loads(p.read_bytes()), c) for c, p in zip(INPUTS, paths, strict=True)})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs=2, help="britons then byzantines")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = packet(args.runs)
    if args.check:
        if data != json.loads(probe.RECEIPT.read_bytes()):
            raise ValueError("changed per-request comparison")
        print("Verified", probe.digest(data))
    else:
        print(json.dumps(data, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
