"""Branchless PER constant-division actions for floor binning under nearest rounding.

In AoE2:DE rule scripts, ``up-modify-goal <goal> c:/ <const>`` may round to the
nearest integer rather than floor-dividing like Python ``//``.  Offline training
bins non-negative resource facts via ``max(0, min(15, n // d))``.

For a plain integer ``goal`` in ``1..16384`` and ``divisor`` ``d`` in ``1..100``,
``chunks(goal, d)`` emits a branchless, scratch-free tuple of ``up-modify-goal``
actions acting solely on ``goal`` with constant integer operands from
``{c:max 0, c:min <cap>, c:*, c:+, c:-, c:/}``.

Mathematical proof (for any signed 32-bit integer ``n`` and ``d`` in ``1..100``):
1. First two actions clamp ``n`` to ``x = min(15 * d, max(0, n))`` in
   ``[0, 15 * d]`` (at most ``[0, 1500]``).  For every integer ``n`` and
   ``d >= 1``, ``x // d == max(0, min(15, n // d))`` in ``0..15``.
2. When ``d == 1``, ``x`` already equals ``max(0, min(15, n // 1))`` and no
   division is emitted.
3. When ``d >= 2``, write ``x = q * d + r`` with ``q = x // d`` in ``0..15``
   and ``0 <= r <= d - 1``.  Transform ``x`` to ``y = 2 * x - (d - 1) = 2 * x + 1 - d``
   and divide by ``2 * d``:

       y / (2 * d) = q + (2 * r + 1 - d) / (2 * d)

   Because ``0 <= r <= d - 1``, ``|2 * r + 1 - d| <= d - 1``, so

       |y / (2 * d) - q| <= (d - 1) / (2 * d) = 1/2 - 1 / (2 * d) < 1/2.

   Thus ``q`` is the unique nearest integer to ``y / (2 * d)``, separated from
   every half-integer by at least ``1 / (2 * d) >= 0.005``.  Every nearest-
   integer rounding rule (half-up / half-away-from-zero, half-toward-+inf,
   ties-to-even, and IEEE-754 float32/float64 nearest rounding) returns ``q``.
4. Negative numerators: ``y < 0`` iff ``2 * x < d - 1``, which occurs only when
   ``x < d`` (where ``q == 0`` and ``-1/2 < y / (2 * d) < 0`` rounds to ``0``).
   For all ``x >= d``, ``y >= d + 1 > 0``.
5. Signed 32-bit safety: after clamping, ``x`` is in ``[0, 1500]``, ``2 * x``
   is in ``[0, 3000]``, ``y`` is in ``[-99, 2901]``, and the quotient is in
   ``[0, 15]``; no intermediate value can overflow signed 32-bit arithmetic.

Applicability warning (truncating division):
    This sequence is NOT valid for truncating division toward zero (nor floor
    division).  For every ``d`` in ``2..100``, at ``n = d`` we have
    ``y = d + 1`` with ``0 < d + 1 < 2 * d``, so truncating ``y / (2 * d)``
    yields ``0`` instead of ``1`` (and at ``n = 15 * d`` it yields ``14``
    instead of ``15``).  If live-engine evidence shows ``c:/`` truncates toward
    zero, do NOT apply this sequence.
"""

from __future__ import annotations

MIN_GOAL = 1
MAX_GOAL = 16384
MIN_DIVISOR = 1
MAX_DIVISOR = 100
MAX_BIN = 15


def _strict_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be a plain int, got {type(value).__name__}")
    return value


def chunks(goal: int, divisor: int) -> tuple[str, ...]:
    """Return PER actions computing ``max(0, min(15, n // divisor))`` on ``goal``.

    Requires ``c:/`` to use nearest-integer rounding (half-up or ties-to-even).
    Do NOT apply when ``c:/`` truncates toward zero (for ``divisor >= 2``).
    """
    g = _strict_int(goal, "goal")
    if not MIN_GOAL <= g <= MAX_GOAL:
        raise ValueError(f"goal must be in [{MIN_GOAL}, {MAX_GOAL}], got {g}")
    d = _strict_int(divisor, "divisor")
    if not MIN_DIVISOR <= d <= MAX_DIVISOR:
        raise ValueError(f"divisor must be in [{MIN_DIVISOR}, {MAX_DIVISOR}], got {d}")

    cap = MAX_BIN * d
    clamp = (
        f"(up-modify-goal {g} c:max 0)",
        f"(up-modify-goal {g} c:min {cap})",
    )
    if d == 1:
        return clamp
    return (
        *clamp,
        f"(up-modify-goal {g} c:* 2)",
        f"(up-modify-goal {g} c:- {d - 1})",
        f"(up-modify-goal {g} c:/ {2 * d})",
    )
