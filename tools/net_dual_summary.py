"""Per-seat summary for dual-network observation trace logs (<33i + <34i).

Auxiliary veto counts indicate where the secondary model would reject a
same-range archer-to-skirmisher option in shadow observation, not suppressed
in-game orders. No civilization filtering is applied here.
"""

from __future__ import annotations

from tools import net_choice_facts, net_dual_wire, net_funnel


def summarize(
    blob: bytes | bytearray | memoryview,
    active: object,
    aux: object,
) -> list[dict[str, object]]:
    """Audit both models against dual frames and return per-seat summaries."""
    legacy, _ = net_dual_wire.split(blob)
    rows = net_dual_wire.audit(blob, aux)
    primaries = iter(net_funnel.summary(legacy, active))

    sessions: list[dict[str, object]] = []
    by_seat: dict[int, dict[str, object]] = {}

    for row in rows:
        frame = row["frame"]
        kind = frame["kind"]
        seat = frame["seat"]
        if kind == 1:
            state: dict[str, object] = {
                "seat": seat,
                "primary": next(primaries),
                "calls": 0,
                "answered": 0,
                "valid": 0,
                "drift": 0,
                "extra": 0,
                "options": 0,
                "veto": 0,
                "issues": [],
            }
            sessions.append(state)
            by_seat[seat] = state
            continue

        state = by_seat[seat]
        raw = row["raw"]
        aux_x = row["x"]
        aux_scores = row["scores"]
        ack = row["ack"]

        if kind == 2:
            state["calls"] += 1
            derived = net_choice_facts.derive(frame["x"], raw)
            if derived["excess"] > 0:
                state["extra"] += 1
            replied = ack == 2
            no_drift = replied and aux_x == derived["x"]
            if replied:
                state["answered"] += 1
                if derived["valid"]:
                    state["valid"] += 1
                if not no_drift:
                    state["drift"] += 1
            if raw[13] == 2 and frame["old"] == 4 and frame["want"] == 7:
                state["options"] += 1
                if (
                    no_drift
                    and derived["valid"]
                    and frame["x"][11] == 0
                    and aux_scores[3] <= aux_scores[2]
                ):
                    state["veto"] += 1
        elif (
            frame["old"] == 4
            and frame["want"] == 7
            and frame["first"] == 15
            and frame["win"] == 15
            and frame["changed"] == 1
            and frame["count"] == 1
        ):
            state["issues"].append({
                "seconds": frame["seconds"],
                "raw": list(raw),
                "x": list(aux_x),
                "scores": list(aux_scores),
                "ack": ack,
                "derived": net_choice_facts.derive(frame["x"], raw),
            })

    return sessions
