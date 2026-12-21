"""Independent per-segment auditor for unpacked tactical fire trace frames (<40i).

Kind-3 frames record native anti-lure retreat timer starts by the built-in
script, not retreat orders issued by the neural network.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from tools import net_decode, net_fire_vector

_COUNTERS = ("scans", "matched", "scored", "applied", "retreated")
_KINDS = frozenset((0, 1, 2, 3, 4))


def _int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be a strict int")
    return value


def _ints(value: object, size: int, label: str) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} must be a length-{size} sequence of ints")
    return [_int(v, f"{label}[{i}]") for i, v in enumerate(value)]


def summarize(
    records: Iterable[Mapping[str, object]],
    model: object,
    probe: list[int] | tuple[int, ...],
) -> list[dict[str, object]]:
    """Audit tactical fire frames and return one summary dict per kind-0 segment."""
    if isinstance(records, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError("records must be an iterable of frame mappings")
    if not isinstance(probe, (list, tuple)) or len(probe) != 12:
        raise ValueError("probe must be a length-12 sequence of ints")
    probe_scores = net_decode.score(model, probe)
    probe_x = list(probe)

    segments: list[dict[str, object]] = []
    active: dict[int, dict[str, object]] = {}

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"frame {idx}: record must be a mapping")
        try:
            seat = _int(rec["seat"], f"frame {idx}: seat")
            seconds = _int(rec["seconds"], f"frame {idx}: seconds")
            kind = _int(rec["kind"], f"frame {idx}: kind")
            serial = _int(rec["serial"], f"frame {idx}: serial")
            group = _int(rec["group"], f"frame {idx}: group")
            ack = _int(rec["ack"], f"frame {idx}: ack")
            counters = tuple(_int(rec[n], f"frame {idx}: {n}") for n in _COUNTERS)
        except KeyError as exc:
            raise ValueError(f"frame {idx}: missing field {exc.args[0]}") from exc
        if not 1 <= seat <= 8 or seconds < 0 or kind not in _KINDS:
            raise ValueError(f"frame {idx}: invalid header")

        if kind == 0:
            if ack != 2:
                raise ValueError(f"frame {idx}: probe ack must be 2, got {ack}")
            if _ints(rec.get("x"), 12, f"frame {idx}: x") != probe_x:
                raise ValueError(f"frame {idx}: probe input mismatch")
            if _ints(rec.get("scores"), 4, f"frame {idx}: scores") != probe_scores:
                raise ValueError(f"frame {idx}: probe score mismatch")
            seg: dict[str, object] = {
                "seat": seat, "seconds": seconds, "serial": serial, "counters": counters,
                "calls": 0, "failed": 0, "drift": 0, "advised": 0, "diagnostics": 0, "groups": {},
            }
            segments.append(seg)
            active[seat] = seg
            continue

        seg = active.get(seat)
        if seg is None:
            raise ValueError(f"frame {idx}: kind={kind} before kind=0 for seat {seat}")
        if seconds < seg["seconds"] or serial < seg["serial"] or any(
            cur < prev for cur, prev in zip(counters, seg["counters"])
        ):
            raise ValueError(f"frame {idx}: non-monotonic clock/serial/counter for seat {seat}")
        seg["seconds"], seg["serial"], seg["counters"] = seconds, serial, counters

        groups = seg["groups"]
        key = (serial, group)
        if kind == 1:
            seg["calls"] += 1
            entry = groups.setdefault(key, {"valid": False, "advised": False, "checked": False, "timer": False})
            if ack != 2:
                seg["failed"] += 1
                continue
            x = _ints(rec.get("x"), 12, f"frame {idx}: x")
            scores = _ints(rec.get("scores"), 4, f"frame {idx}: scores")
            if net_decode.score(model, x) != scores:
                raise ValueError(f"frame {idx}: score mismatch for seat {seat}")
            derived = net_fire_vector.derive(rec)
            if derived is None or x != derived:
                seg["drift"] += 1
                continue
            entry["valid"] = True
            if net_fire_vector.recommend(derived, scores):
                seg["advised"] += 1
                entry["advised"] = True
        elif kind in (2, 3):
            entry = groups.get(key)
            if entry is None:
                raise ValueError(f"frame {idx}: orphan kind={kind} for seat {seat} serial={serial} group={group}")
            entry["checked" if kind == 2 else "timer"] = True
        else:
            seg["diagnostics"] += 1

    return [
        {
            "seat": s["seat"], "calls": s["calls"], "failed": s["failed"], "drift": s["drift"],
            "advised": s["advised"], "groups": sum(e["valid"] for e in s["groups"].values()),
            "checked": sum(e["checked"] for e in s["groups"].values()),
            "timers": sum(e["timer"] for e in s["groups"].values()),
            "both": sum(e["timer"] and e["advised"] for e in s["groups"].values()),
            "only_model": sum(e["checked"] and e["advised"] and not e["timer"] for e in s["groups"].values()),
            "only_native": sum(e["timer"] and not e["advised"] for e in s["groups"].values()),
            "diagnostics": s["diagnostics"],
        }
        for s in segments
    ]
