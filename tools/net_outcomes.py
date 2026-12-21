"""Audit post-order same-line troop count time-series for AB-NetC binary logs.

NOTE: Post-order changes in x[3] (own skirmisher-line count, capped at 15) are
troop-count time-series evidence only and must not be treated as attribution
that a redirected order completed training a unit. Observed counts can be
confounded by combat losses, native or other orders, queue delays, sampling
gaps, and the 15-unit saturation cap.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right

from tools import net_wire

_TOP_ROW = 15
_OLD_ARCHER = 4
_WANT_SKIRM = 7
_SKIRM_INDEX = 3
_CAP = 15


def _is_skirm_issued(frame: dict[str, object]) -> bool:
    return frame["kind"] == 3 and frame["count"] == 1 and frame["want"] == _WANT_SKIRM


def _is_same_range_redirect(frame: dict[str, object]) -> bool:
    return (
        _is_skirm_issued(frame)
        and frame["first"] == _TOP_ROW
        and frame["win"] == _TOP_ROW
        and frame["old"] == _OLD_ARCHER
        and frame["changed"] == 1
    )


def summarize(
    blob: bytes | bytearray | memoryview,
    *,
    horizon: int = 40,
) -> list[dict[str, object]]:
    """Summarize post-order skirmisher count trajectories per seat for an AB-NetC log.

    Returns a JSON-serializable list of per-seat summaries sorted by seat number.
    Each audited order (first == win == 15, old == 4, want == 7, changed == 1,
    kind == 3, count == 1) is paired with same-seat kind == 2 observations whose
    delay satisfies 0 < delta <= horizon. This is troop-count time-series
    evidence only, not completion attribution for individual orders.
    """
    if type(horizon) is not int:
        raise TypeError("horizon must be an int")
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    frames = net_wire.decode(blob)

    by_seat: dict[int, list[dict[str, object]]] = {}
    for idx, frame in enumerate(frames):
        seat = frame["seat"]
        seat_frames = by_seat.get(seat)
        if seat_frames is None:
            seat_frames = []
            by_seat[seat] = seat_frames
        else:
            if frame["kind"] == 1:
                raise ValueError(f"frame {idx}: duplicate or late kind=1 for seat {seat}")
            if frame["seconds"] < seat_frames[-1]["seconds"]:
                raise ValueError(f"frame {idx}: non-monotonic seconds for seat {seat}")
        seat_frames.append(frame)

    results: list[dict[str, object]] = []
    for seat in sorted(by_seat):
        seat_frames = by_seat[seat]
        last_seconds = seat_frames[-1]["seconds"]

        obs_secs: list[int] = []
        obs_skirms: list[int] = []
        issued_secs: list[int] = []
        redirects: list[dict[str, object]] = []

        for frame in seat_frames:
            kind = frame["kind"]
            sec = frame["seconds"]
            if kind == 2:
                obs_secs.append(sec)
                obs_skirms.append(frame["x"][_SKIRM_INDEX])
            elif _is_skirm_issued(frame):
                issued_secs.append(sec)
                if _is_same_range_redirect(frame):
                    redirects.append(frame)

        orders: list[dict[str, object]] = []
        for frame in redirects:
            t0 = frame["seconds"]
            start = frame["x"][_SKIRM_INDEX]
            first_gain_s: int | None = None
            last_skirm: int | None = None
            obs_count = 0
            saturated = start == _CAP

            obs_idx = bisect_right(obs_secs, t0)
            while obs_idx < len(obs_secs):
                delta = obs_secs[obs_idx] - t0
                if delta > horizon:
                    break
                skirm = obs_skirms[obs_idx]
                obs_count += 1
                last_skirm = skirm
                if skirm == _CAP:
                    saturated = True
                if first_gain_s is None and skirm > start:
                    first_gain_s = delta
                obs_idx += 1

            lo = bisect_left(issued_secs, t0 - horizon)
            hi = bisect_right(issued_secs, t0 + horizon)
            overlap = (hi - lo) > 1
            censored = last_seconds < t0 + horizon

            orders.append({
                "seconds": t0,
                "start_skirm": start,
                "first_gain_s": first_gain_s,
                "last_skirm": last_skirm,
                "observations": obs_count,
                "overlap": overlap,
                "censored": censored,
                "saturated": saturated,
            })

        totals = {
            "orders": len(orders),
            "observed": sum(1 for o in orders if o["observations"] > 0),
            "gained": sum(1 for o in orders if o["first_gain_s"] is not None),
            "overlap": sum(1 for o in orders if o["overlap"]),
            "censored": sum(1 for o in orders if o["censored"]),
            "saturated": sum(1 for o in orders if o["saturated"]),
        }
        results.append({
            "seat": seat,
            "horizon": horizon,
            "last_seconds": last_seconds,
            "skirm_issued": len(issued_secs),
            "totals": totals,
            "orders": orders,
        })

    return results
