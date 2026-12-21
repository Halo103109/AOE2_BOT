"""Independently re-execute recorded battle decisions and verify settlement."""
from __future__ import annotations

from . import battle

REQUIRED = frozenset(("outcome", "issued", "decisions", "tick", "commands_sha256"))


def verify(topic, index, variant, report, *, mirror=False, trace=None, group="example:0"):
    """Replay recorded action strings via battle.play and verify every report field."""
    if type(report) is not dict or set(report) - {"features_sha256"} != REQUIRED:
        raise ValueError("invalid report type or keys")
    if (type(report["issued"]) is not int or type(report["tick"]) is not int
            or type(report["commands_sha256"]) is not str or type(report["outcome"]) is not dict):
        raise ValueError("invalid report field types")
    raw = report["decisions"]
    if type(raw) not in (list, tuple) or not raw:
        raise ValueError("decisions must be a non-empty list or tuple")
    recorded = []
    for i, item in enumerate(raw):
        if type(item) not in (list, tuple) or len(item) != 3:
            raise ValueError(f"decision {i} must be a 3-item sequence")
        tick, action, issued_now = item
        if type(tick) is not int or type(action) is not str or type(issued_now) is not bool:
            raise ValueError(f"decision {i} has invalid field types")
        recorded.append((tick, action, issued_now))

    actions = iter(action for _, action, _ in recorded)
    step = 0

    def replay(_topic, _x, legal):
        nonlocal step
        try:
            action = next(actions)
        except StopIteration as exc:
            raise ValueError(f"missing decision at step {step}") from exc
        if action not in legal:
            raise ValueError(f"illegal action {action!r} at step {step}")
        step += 1
        return action

    seen = [] if trace is not None else None
    _, actual = battle.play(topic, index, variant, replay, mirror=mirror, group=group, trace=seen)
    if trace is not None and seen != trace:
        raise ValueError("observations or legal menus differ at replay")
    got = actual["decisions"]
    if len(recorded) != len(got):
        raise ValueError(f"decision count mismatch: recorded {len(recorded)}, replayed {len(got)}")
    for i, (rec, act) in enumerate(zip(recorded, got)):
        if rec != act:
            raise ValueError(f"decision {i} mismatch: recorded {rec!r}, replayed {act!r}")
    for key in ("issued", "commands_sha256", "tick"):
        if report[key] != actual[key]:
            raise ValueError(f"{key} mismatch: recorded {report[key]!r}, replayed {actual[key]!r}")
    rec_out, act_out = report["outcome"], actual["outcome"]
    if set(rec_out) != set(act_out):
        raise ValueError("outcome keys mismatch")
    for key, expected in act_out.items():
        value = rec_out[key]
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"outcome {key!r} mismatch: recorded {value!r}, replayed {expected!r}")
    return True
