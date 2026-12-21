"""Pure in-memory order funnel summary for AoE2 AB-Net binary trace logs.

A submitted train command (kind=3 with count=1) is not evidence of unit
production, and an eligible call without a kind=3 receipt remains pending
rather than being counted as a failed order.
"""

from __future__ import annotations

from tools import net_proof, net_wire


def summary(raw: bytes | bytearray | memoryview, model: object) -> list[dict[str, object]]:
    """Audit trace frames and summarize per-session order funnel metrics."""
    net_proof.audit(raw, model)
    sessions: list[dict[str, object]] = []
    active: dict[int, dict[str, object]] = {}

    for frame in net_wire.decode(raw):
        kind, seat = frame["kind"], frame["seat"]
        if kind == 1:
            state: dict[str, object] = {
                "seat": seat,
                "calls": 0,
                "eligible": 0,
                "changed": 0,
                "receipts": 0,
                "issued_all": 0,
                "issued": 0,
                "first_call_s": None,
                "first_change_s": None,
                "first_issue_s": None,
                "inputs": set(),
                "pairs": {},
            }
            sessions.append(state)
            active[seat] = state
            continue

        state = active[seat]
        sec = frame["seconds"]
        if kind == 2:
            state["calls"] += 1
            if state["first_call_s"] is None:
                state["first_call_s"] = sec
            state["inputs"].add(tuple(frame["x"]))
            if frame["changed"]:
                state["changed"] += 1
                if state["first_change_s"] is None:
                    state["first_change_s"] = sec
            if frame["first"] >= 0:
                state["eligible"] += 1
                key = (frame["old"], frame["want"])
                pair = state["pairs"].get(key)
                if pair is None:
                    pair = {
                        "old": key[0],
                        "want": key[1],
                        "calls": 0,
                        "receipts": 0,
                        "issued_all": 0,
                    }
                    state["pairs"][key] = pair
                pair["calls"] += 1
        else:
            state["receipts"] += 1
            pair = state["pairs"][(frame["old"], frame["want"])]
            pair["receipts"] += 1
            if frame["count"]:
                state["issued_all"] += 1
                pair["issued_all"] += 1
                if frame["changed"]:
                    state["issued"] += 1
                    if state["first_issue_s"] is None:
                        state["first_issue_s"] = sec

    return [
        {
            "seat": s["seat"],
            "calls": s["calls"],
            "eligible": s["eligible"],
            "changed": s["changed"],
            "receipts": s["receipts"],
            "issued_all": s["issued_all"],
            "issued": s["issued"],
            "pending": s["eligible"] - s["receipts"],
            "first_call_s": s["first_call_s"],
            "first_change_s": s["first_change_s"],
            "first_issue_s": s["first_issue_s"],
            "distinct_inputs": len(s["inputs"]),
            "by_pair": [s["pairs"][key] for key in sorted(s["pairs"])],
        }
        for s in sessions
    ]
