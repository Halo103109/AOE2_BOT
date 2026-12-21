"""Pure in-memory cross-check between AB-Net trace logs and save checkpoints."""

from __future__ import annotations

from collections.abc import Mapping

from tools import net_proof, net_wire

_COUNTERS = ("calls", "changes", "issued", "issued_all")
_STATUSES = ("live", "probe_only")


def _int(value: object, label: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{label} must be int")
    return value


def _ints(value: object, label: str, size: int) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{label} must be a {size}-int sequence")
    if any(type(v) is not int for v in value):
        raise ValueError(f"{label} elements must be int")
    return list(value)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _index_trace(
    sessions: list[dict[str, object]],
    frames: list[dict[str, object]],
) -> tuple[int, dict[tuple[int, int], int]]:
    if len(sessions) != 1 or not frames:
        raise ValueError("trace must contain exactly one single-seat session")
    seat = _int(sessions[0]["seat"], "session.seat")
    if (
        frames[0]["kind"] != 1
        or any(f["seat"] != seat for f in frames)
        or any(f["kind"] == 1 for f in frames[1:])
    ):
        raise ValueError("trace must contain exactly one single-seat session")
    anchors: dict[tuple[int, int], int] = {}
    for idx, frame in enumerate(frames):
        key = (frame["calls"], frame["kind"])
        if key in anchors:
            raise ValueError(f"duplicate trace anchor {key}")
        anchors[key] = idx
    return seat, anchors


def _match_one(
    cp: object,
    pos: int,
    seat: int,
    frames: list[dict[str, object]],
    anchors: dict[tuple[int, int], int],
    prev_ms: int | None,
    prev_idx: int | None,
    prev_net_sec: int | None,
) -> tuple[int, int, int | None]:
    row = _mapping(cp, f"checkpoints[{pos}]")
    world_ms = _int(row.get("world_ms"), f"checkpoints[{pos}].world_ms")
    if world_ms < 0 or (prev_ms is not None and world_ms <= prev_ms):
        raise ValueError(f"checkpoints[{pos}]: world_ms must be non-negative and strictly increasing")

    net = _mapping(row.get("network"), f"checkpoints[{pos}].network")
    status = net.get("status")
    if status not in _STATUSES:
        raise ValueError(f"checkpoints[{pos}]: unsupported network status {status!r}")
    slot = _int(net.get("slot"), f"checkpoints[{pos}].network.slot")
    if slot != seat:
        raise ValueError(f"checkpoints[{pos}]: slot {slot} != trace seat {seat}")

    counts = {k: _int(net.get(k), f"checkpoints[{pos}].network.{k}") for k in _COUNTERS}
    last = _mapping(net.get("last"), f"checkpoints[{pos}].network.last")
    kind = _int(last.get("kind"), f"checkpoints[{pos}].network.last.kind")
    last_sec = _int(last.get("seconds"), f"checkpoints[{pos}].network.last.seconds")
    target = _int(last.get("target"), f"checkpoints[{pos}].network.last.target")
    x = _ints(last.get("x"), f"checkpoints[{pos}].network.last.x", 12)
    scores = _ints(last.get("scores"), f"checkpoints[{pos}].network.last.scores", 4)

    if kind not in (1, 2, 3) or last_sec < 0:
        raise ValueError(f"checkpoints[{pos}]: invalid last packet header")
    is_probe = status == "probe_only"
    if is_probe != (counts["calls"] == 0) or is_probe != (kind == 1):
        raise ValueError(f"checkpoints[{pos}]: status, calls and last.kind disagree")

    world_sec = world_ms // 1000
    if "seconds" in net:
        net_sec = _int(net["seconds"], f"checkpoints[{pos}].network.seconds")
        if not (last_sec <= net_sec <= world_sec):
            raise ValueError(f"checkpoints[{pos}]: inconsistent checkpoint seconds")
        if prev_net_sec is not None and net_sec < prev_net_sec:
            raise ValueError(f"checkpoints[{pos}]: network.seconds regressed")
        cp_sec = net_sec
    else:
        if last_sec > world_sec:
            raise ValueError(f"checkpoints[{pos}]: last.seconds exceeds world_ms")
        net_sec = prev_net_sec
        cp_sec = world_sec

    idx = anchors.get((counts["calls"], kind))
    if idx is None:
        raise ValueError(f"checkpoints[{pos}]: no trace frame for calls={counts['calls']}, kind={kind}")
    if prev_idx is not None and idx < prev_idx:
        raise ValueError(f"checkpoints[{pos}]: call order regressed ({idx} < {prev_idx})")

    frame = frames[idx]
    if (
        frame["seconds"] != last_sec
        or frame["target"] != target
        or frame["x"] != x
        or frame["scores"] != scores
        or any(frame[k] != counts[k] for k in _COUNTERS)
    ):
        raise ValueError(f"checkpoints[{pos}]: frame {idx} payload or counter mismatch")
    if idx + 1 < len(frames) and frames[idx + 1]["seconds"] < cp_sec:
        raise ValueError(f"checkpoints[{pos}]: trace frame {idx + 1} precedes checkpoint time")

    return idx, world_ms, net_sec


def reconcile(
    raw: bytes | bytearray | memoryview,
    model: object,
    checkpoints: object,
) -> list[int]:
    """Cross-check archived save checkpoints against a single-match AB-Net trace."""
    sessions = net_proof.audit(raw, model)
    frames = net_wire.decode(raw)
    seat, anchors = _index_trace(sessions, frames)

    if not isinstance(checkpoints, (list, tuple)) or not checkpoints:
        raise ValueError("checkpoints must be a non-empty list or tuple")

    matched: list[int] = []
    prev_ms: int | None = None
    prev_idx: int | None = None
    prev_net_sec: int | None = None
    for pos, cp in enumerate(checkpoints):
        idx, prev_ms, prev_net_sec = _match_one(
            cp, pos, seat, frames, anchors, prev_ms, prev_idx, prev_net_sec,
        )
        matched.append(idx)
        prev_idx = idx
    return matched
