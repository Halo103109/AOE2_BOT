"""Audit legacy 0.6.6 AB-NetH/I traces for choices outside always-redirect.

Input ``rows`` must be a single-seat sequence from ``tools.net_dual_wire.audit``
(already verified by ``tools.net_session``). Strictly for original AB-NetH (0.7.0)
and AB-NetI (0.7.1) active 0.6.6 traces; do not apply to new no-redirect builds.
Pure in-memory check: reads no user files and never treats an unconfirmed intent
or a ``count=0`` receipt as an executed redirect.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

UNITS = (38, 93, 4, 7)
ARCHER, SKIRM, TOP_ROW, OPTION_INDEX = 4, 7, 15, 13
_MATCH_KEYS = ("target", "x", "scores", "first", "win", "old", "want", "changed")


def _int(m: Mapping[str, object], key: str, label: str) -> int:
    if key not in m:
        raise ValueError(f"{label}: missing field {key}")
    val = m[key]
    if type(val) is not int:
        raise TypeError(f"{label}.{key} must be an int")
    return val


def _ints(val: object, size: int, label: str) -> list[int]:
    if not isinstance(val, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple")
    if len(val) != size:
        raise ValueError(f"{label} must have length {size}, got {len(val)}")
    if any(type(v) is not int for v in val):
        raise TypeError(f"{label} elements must be ints")
    return list(val)


def summarize(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Audit one seat's dual-wire rows for 0.6.6 same-range option choices and receipts."""
    if isinstance(rows, (str, bytes, bytearray, memoryview, Mapping)) or not isinstance(
        rows, Iterable
    ):
        raise TypeError("rows must be an iterable of mappings")

    seat: int | None = None
    prev_sec = prev_calls = prev_changes = prev_issued = prev_issued_all = 0
    order_frames = option_keep = option_redirect = no_option = 0
    other_rank_changes = other_rank_receipts = redirect_receipts = 0
    pending: tuple[dict[str, object], int, dict[str, object] | None] | None = None
    records: list[dict[str, object]] = []

    for idx, row in enumerate(rows):
        label = f"rows[{idx}]"
        if not isinstance(row, Mapping):
            raise TypeError(f"{label} must be a mapping")
        f = row.get("frame")
        if not isinstance(f, Mapping):
            raise TypeError(f"{label}.frame must be a mapping")
        raw = _ints(row.get("raw"), 15, f"{label}.raw")

        kind, cur_seat, sec = _int(f, "kind", label), _int(f, "seat", label), _int(f, "seconds", label)
        target, ack = _int(f, "target", label), _int(f, "ack", label)
        x, scores = _ints(f.get("x"), 12, f"{label}.x"), _ints(f.get("scores"), 4, f"{label}.scores")
        first, win, old, want = (
            _int(f, "first", label), _int(f, "win", label), _int(f, "old", label), _int(f, "want", label),
        )
        changed, count = _int(f, "changed", label), _int(f, "count", label)
        calls, changes, issued, issued_all = (
            _int(f, "calls", label), _int(f, "changes", label),
            _int(f, "issued", label), _int(f, "issued_all", label),
        )
        if kind not in (1, 2, 3) or not 1 <= cur_seat <= 8 or sec < 0 or ack != 2:
            raise ValueError(f"{label}: invalid header fields")
        if seat is None:
            if kind != 1 or (calls, changes, issued, issued_all) != (0, 0, 0, 0):
                raise ValueError(f"{label}: trace must start with kind=1 and zero counters")
            seat, prev_sec = cur_seat, sec
            continue
        if kind == 1 or cur_seat != seat or sec < prev_sec:
            raise ValueError(f"{label}: multiple sessions, mixed seats, or non-monotonic seconds")
        if not 1 <= target <= 8 or target == seat or changed not in (0, 1):
            raise ValueError(f"{label}: invalid target or changed flag")
        if any(v < 0 or v > 15 for v in x[:8]) or any(v not in (0, 8) for v in x[8:]):
            raise ValueError(f"{label}.x out of range")
        prev_sec = sec
        parsed = {
            "target": target, "x": x, "scores": scores, "first": first,
            "win": win, "old": old, "want": want, "changed": changed,
        }

        if kind == 2:
            if (calls, changes, issued, issued_all) != (
                prev_calls + 1, prev_changes + changed, prev_issued, prev_issued_all
            ):
                raise ValueError(f"{label}: kind=2 counter mismatch")
            action = raw[OPTION_INDEX]
            if action not in (0, 1, 2):
                raise ValueError(f"{label}: unsupported kind=2 option action {action}")
            rec: dict[str, object] | None = None
            if action == 0:
                no_option += 1
                if changed == 0:
                    ok = (first, win, old, want) == (-1, -1, 0, 0) or (
                        0 <= first <= TOP_ROW and first == win and old in UNITS and want == old
                    )
                    if not ok:
                        raise ValueError(f"{label}: inconsistent action=0 unchanged frame")
                else:
                    if not (0 <= first <= TOP_ROW and 0 <= win <= TOP_ROW
                            and first != win and old in UNITS and want in UNITS and old != want):
                        raise ValueError(f"{label}: inconsistent action=0 ranking change")
                    other_rank_changes += 1
            else:
                margin = scores[3] - scores[2]
                if not (old == ARCHER and first == TOP_ROW and win == TOP_ROW
                        and x[2] >= 4 and x[2] > 2 * x[3] and x[7] >= 2):
                    raise ValueError(f"{label}: action={action} violates option preconditions")
                if action == 1:
                    if want != ARCHER or changed != 0 or margin > 0:
                        raise ValueError(f"{label}: action=1 disagrees with want/changed/scores")
                    option_keep += 1
                else:
                    if want != SKIRM or changed != 1 or margin <= 0:
                        raise ValueError(f"{label}: action=2 disagrees with want/changed/scores")
                    option_redirect += 1
                rec = {
                    "calls": calls, "seconds": sec, "x": list(x), "action": action,
                    "margin": margin, "advice": "keep" if action == 1 else "redirect",
                    "redirect_receipts": 0, "outcome": "unknown",
                }
                records.append(rec)
            prev_calls, prev_changes = calls, changes
            pending = None if first < 0 else (parsed, action, rec)
            continue

        order_frames += 1
        if count not in (0, 1) or pending is None:
            raise ValueError(f"{label}: unexpected or invalid kind=3 receipt")
        if (calls, changes, issued, issued_all) != (
            prev_calls, prev_changes,
            prev_issued + int(count == 1 and changed == 1), prev_issued_all + count,
        ):
            raise ValueError(f"{label}: kind=3 counter mismatch")
        pend_frame, pend_action, pend_rec = pending
        if any(parsed[k] != pend_frame[k] for k in _MATCH_KEYS):
            raise ValueError(f"{label}: kind=3 disagrees with paired kind=2")
        if pend_action == 2 and pend_rec is not None:
            if count == 1:
                pend_rec["redirect_receipts"] = int(pend_rec["redirect_receipts"]) + 1
                pend_rec["outcome"] = "receipt"
                redirect_receipts += 1
            else:
                pend_rec["outcome"] = "not_issued"
        elif pend_action == 1 and pend_rec is not None:
            pend_rec["outcome"] = "keep_receipt" if count == 1 else "not_issued"
        elif count == 1 and changed == 1:
            other_rank_receipts += 1
        prev_issued, prev_issued_all = issued, issued_all
        pending = None

    if seat is None:
        raise ValueError("empty trace")
    return {
        "seat": seat, "decisions": prev_calls, "order_frames": order_frames,
        "option_eligible": option_keep + option_redirect,
        "option_keep": option_keep, "option_redirect": option_redirect, "no_option": no_option,
        "diverges_from_always_redirect": option_keep,
        "other_rank_changes": other_rank_changes, "other_rank_receipts": other_rank_receipts,
        "redirect_receipts": redirect_receipts,
        "unconfirmed_redirects": option_redirect - redirect_receipts, "records": records,
    }
