"""Pure in-memory audit for AoE2 AB-Net binary trace logs."""

from __future__ import annotations

from tools import net_decode, net_per, net_wire

_MATCH = ("target", "x", "scores", "first", "win", "old", "want", "changed")


def audit(raw: bytes | bytearray | memoryview, model: object) -> list[dict[str, object]]:
    """Verify trace frames against model scores and return per-session summaries."""
    probe = list(net_per.PROBES[-1])
    probe_scores = net_decode.score(model, probe)
    sessions: list[dict[str, object]] = []
    active: dict[int, dict[str, object]] = {}

    for idx, frame in enumerate(net_wire.decode(raw)):
        kind, seat = frame["kind"], frame["seat"]
        if frame["ack"] != 2:
            raise ValueError(f"frame {idx}: bad ack {frame['ack']}")

        if kind == 1:
            if frame["x"] != probe:
                raise ValueError(f"frame {idx}: probe input mismatch")
            if frame["scores"] != probe_scores:
                raise ValueError(f"frame {idx}: probe score mismatch")
            if (frame["calls"], frame["changes"], frame["issued"], frame["issued_all"]) != (0, 0, 0, 0):
                raise ValueError(f"frame {idx}: non-zero counters on kind=1")
            out: dict[str, object] = {
                "seat": seat, "calls": 0, "changes": 0,
                "issued": 0, "issued_all": 0, "inputs": [],
            }
            sessions.append(out)
            active[seat] = {"out": out, "sec": frame["seconds"], "pending": None}
            continue

        state = active.get(seat)
        if state is None:
            raise ValueError(f"frame {idx}: kind={kind} before kind=1 for seat {seat}")
        if frame["seconds"] < state["sec"]:
            raise ValueError(f"frame {idx}: non-monotonic seconds for seat {seat}")
        state["sec"] = frame["seconds"]
        if net_decode.score(model, frame["x"]) != frame["scores"]:
            raise ValueError(f"frame {idx}: score mismatch for seat {seat}")

        out = state["out"]
        if kind == 2:
            if frame["first"] < 0 and frame["changed"]:
                raise ValueError(f"frame {idx}: changed without eligible row")
            out["calls"] += 1
            out["changes"] += frame["changed"]
            out["inputs"].append(frame["x"])
            state["pending"] = None if frame["first"] < 0 else frame
        else:
            prev = state["pending"]
            if prev is None:
                raise ValueError(f"frame {idx}: unexpected kind=3 for seat {seat}")
            for key in _MATCH:
                if frame[key] != prev[key]:
                    raise ValueError(f"frame {idx}: kind=3 {key} mismatch for seat {seat}")
            if frame["count"]:
                out["issued_all"] += 1
                if frame["changed"]:
                    out["issued"] += 1
            state["pending"] = None

        counts = (out["calls"], out["changes"], out["issued"], out["issued_all"])
        if (frame["calls"], frame["changes"], frame["issued"], frame["issued_all"]) != counts:
            raise ValueError(f"frame {idx}: counter mismatch for seat {seat}")

    return sessions
