"""Short-horizon queue and live-count trajectory audit for redirected skirmisher orders.

Operates strictly offline on in-memory issue records matching
``trace.dual.issues`` in ``experiments/teachers/ab-net-067-arabia-01.json``.
Never reads local game files or replays, and never mutates caller inputs.

Interpretation boundary (count signals vs. specific order completion):
- Each ``following`` series only records aggregate unit counts (``live`` and
  ``total``) without per-unit or per-order identifiers.
- ``first_pending_s`` (first ``total - live`` increase above the start gap) is
  only an aggregate queue-gap signal, not proof that the specific redirected
  order entered the queue: another building or native order can queue a unit,
  or an existing live unit can be lost while ``total`` stays unchanged.
- ``first_gain_s`` (first ``live`` increase above the start live count) is only
  an aggregate net-gain signal, not attribution that the specific redirected
  order finished training: a pre-existing queued unit may finish first, and
  simultaneous combat losses can mask completion so ``live`` never rises.
- ``first_drop_s`` (first return to ``live <= start_live`` after a net gain)
  only records that the aggregate live count fell back to or below baseline; it
  cannot identify which unit was lost or the cause of loss.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

_FORBIDDEN_ITERABLES = (str, bytes, bytearray, memoryview, Mapping, set, frozenset)


def _require_plain_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    return value


def _require_non_negative_int(value: object, label: str) -> int:
    num = _require_plain_int(value, label)
    if num < 0:
        raise ValueError(f"{label} must be non-negative, got {num}")
    return num


def _require_ordered_iterable(value: object, label: str) -> Iterable[object]:
    if isinstance(value, _FORBIDDEN_ITERABLES) or not isinstance(value, Iterable):
        raise TypeError(
            f"{label} must be an ordered iterable, got {type(value).__name__}"
        )
    return value


def _parse_point(point: object, label: str) -> tuple[int, int, int]:
    if not isinstance(point, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(point).__name__}")
    for key in ("seconds", "live", "total"):
        if key not in point:
            raise ValueError(f"{label} is missing required key {key!r}")
    seconds = _require_non_negative_int(point["seconds"], f"{label}['seconds']")
    live = _require_non_negative_int(point["live"], f"{label}['live']")
    total = _require_non_negative_int(point["total"], f"{label}['total']")
    if total < live:
        raise ValueError(f"{label} has total < live ({total} < {live})")
    return seconds, live, total


def summarize(
    issues: Iterable[Mapping[str, object]],
    *,
    horizon: int = 40,
) -> list[dict[str, int | bool | None]]:
    """Summarize post-order ``following`` unit-count signals within ``horizon`` seconds.

    For each issue mapping containing ``seconds`` and a non-empty, strictly
    time-increasing ``following`` series of ``{seconds, live, total}`` entries
    starting at ``issue["seconds"]``, returns a JSON-serializable dict with:

    - ``seconds``: issue start timestamp in seconds.
    - ``first_pending_s``: first delay in ``(0, horizon]`` where
      ``total - live`` exceeds ``start_total - start_live``, or ``None``.
    - ``first_gain_s``: first delay in ``(0, horizon]`` where ``live`` exceeds
      ``start_live``, or ``None``.
    - ``first_drop_s``: first delay in ``(0, horizon]`` strictly after
      ``first_gain_s`` where ``live <= start_live``, or ``None``.
    - ``censored``: ``True`` iff the last observed absolute timestamp in
      ``following`` is strictly less than ``seconds + horizon`` (exact boundary
      coverage ``last_seconds == seconds + horizon`` is not censored).

    All returned timings reflect aggregate unit-count signals only, not
    attribution that a specific redirected order entered the queue, completed
    training, or suffered a particular loss.
    """
    _require_plain_int(horizon, "horizon")
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")

    issue_iter = _require_ordered_iterable(issues, "issues")
    results: list[dict[str, int | bool | None]] = []

    for idx, issue in enumerate(issue_iter):
        issue_label = f"issues[{idx}]"
        if not isinstance(issue, Mapping):
            raise TypeError(
                f"{issue_label} must be a mapping, got {type(issue).__name__}"
            )
        for key in ("seconds", "following"):
            if key not in issue:
                raise ValueError(f"{issue_label} is missing required key {key!r}")

        issue_seconds = _require_non_negative_int(
            issue["seconds"], f"{issue_label}['seconds']"
        )
        following_iter = _require_ordered_iterable(
            issue["following"], f"{issue_label}['following']"
        )

        started = False
        prev_seconds = -1
        start_live = 0
        start_pending = 0
        first_pending_s: int | None = None
        first_gain_s: int | None = None
        first_drop_s: int | None = None

        for p_idx, point in enumerate(following_iter):
            sec, live, total = _parse_point(
                point, f"{issue_label}['following'][{p_idx}]"
            )
            if not started:
                if sec != issue_seconds:
                    raise ValueError(
                        f"{issue_label}['following'][0]['seconds']={sec} "
                        f"does not match {issue_label}['seconds']={issue_seconds}"
                    )
                started = True
                prev_seconds = sec
                start_live = live
                start_pending = total - live
                continue

            if sec <= prev_seconds:
                raise ValueError(
                    f"{issue_label}['following'][{p_idx}]['seconds']={sec} "
                    f"is not strictly greater than previous {prev_seconds}"
                )
            prev_seconds = sec

            delta = sec - issue_seconds
            if delta <= horizon:
                if first_pending_s is None and (total - live) > start_pending:
                    first_pending_s = delta
                if first_gain_s is None:
                    if live > start_live:
                        first_gain_s = delta
                elif first_drop_s is None and live <= start_live:
                    first_drop_s = delta

        if not started:
            raise ValueError(f"{issue_label}['following'] must not be empty")

        results.append(
            {
                "seconds": issue_seconds,
                "first_pending_s": first_pending_s,
                "first_gain_s": first_gain_s,
                "first_drop_s": first_drop_s,
                "censored": prev_seconds < issue_seconds + horizon,
            }
        )

    return results
