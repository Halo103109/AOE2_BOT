"""AB-Core 0.6.3 local geometry kernel rendered as XS that is also valid C++17.

The text mirrors ``training/apprentice/local_view.py`` ``_sep`` and ``_seg_sep``.
All lengths are floats in hundredths of a tile; the formulas are scale-free, so
``100 * _sep`` in tiles equals ``abGap`` in hundredths.

* ``abGap(dx, dy, halfSide, radii)``: signed centre offset, summed footprint
  half sides and summed movement radii -> gap ``>= 0``.
* ``abSegment(ax, ay, bx, by, cx, cy, halfSide, radii)``: exact least gap along
  the straight segment a->b to the square centred on c.  Candidates are the
  ends, the crossings of the inflated square's edge lines and the projections
  of its corners: the distance to a square is linear or a point distance
  between them, so the minimum is exact.  A point segment, ``halfSide = 0``
  (point / circle) and ``radii = 0`` all degenerate cleanly.
* ``abRound(v)``: nearest integer, ties to even, for negative values too.

Negative ``halfSide`` or ``radii`` are clamped to zero.  Only int/float, if,
the four operations, ``sqrt``, ``floor`` and ``xsCeilToInt`` are used; no arrays, globals,
casts, ternaries or Goals.  For C++ the host provides ``<cmath>``.
"""
from __future__ import annotations

__all__ = ("FUNCTIONS", "render")

FUNCTIONS = ("abGap", "abSegment", "abRound")

_SOURCE = """\
// AB-Core 0.6.3 local geometry; lengths in hundredths of a tile.
// Common subset of XS and C++17 (host provides <cmath> and xsCeilToInt).

float abGap(float dx = 0.0, float dy = 0.0, float halfSide = 0.0, float radii = 0.0) {
    float w = 0.0;
    float r = 0.0;
    float ex = 0.0;
    float ey = 0.0;
    float d = 0.0;
    w = halfSide;
    if (w < 0.0) {
        w = 0.0;
    }
    r = radii;
    if (r < 0.0) {
        r = 0.0;
    }
    ex = dx;
    if (ex < 0.0) {
        ex = 0.0 - ex;
    }
    ey = dy;
    if (ey < 0.0) {
        ey = 0.0 - ey;
    }
    ex = ex - w;
    if (ex < 0.0) {
        ex = 0.0;
    }
    ey = ey - w;
    if (ey < 0.0) {
        ey = 0.0;
    }
    d = sqrt((ex * ex) + (ey * ey)) - r;
    if (d < 0.0) {
        d = 0.0;
    }
    return (d);
}

float abSegTry(float t = 0.0, float best = 0.0, float ux = 0.0, float uy = 0.0, float px = 0.0, float py = 0.0, float w = 0.0, float r = 0.0) {
    float g = 0.0;
    float m = 0.0;
    m = best;
    if (t > 0.0) {
        if (t < 1.0) {
            g = abGap((t * ux) - px, (t * uy) - py, w, r);
            if (g < m) {
                m = g;
            }
        }
    }
    return (m);
}

float abSegment(float ax = 0.0, float ay = 0.0, float bx = 0.0, float by = 0.0, float cx = 0.0, float cy = 0.0, float halfSide = 0.0, float radii = 0.0) {
    float w = 0.0;
    float r = 0.0;
    float ux = 0.0;
    float uy = 0.0;
    float px = 0.0;
    float py = 0.0;
    float len2 = 0.0;
    float best = 0.0;
    float g = 0.0;
    w = halfSide;
    if (w < 0.0) {
        w = 0.0;
    }
    r = radii;
    if (r < 0.0) {
        r = 0.0;
    }
    ux = bx - ax;
    uy = by - ay;
    px = cx - ax;
    py = cy - ay;
    len2 = (ux * ux) + (uy * uy);
    best = abGap(0.0 - px, 0.0 - py, w, r);
    g = abGap(ux - px, uy - py, w, r);
    if (g < best) {
        best = g;
    }
    if (ux != 0.0) {
        best = abSegTry((px - w) / ux, best, ux, uy, px, py, w, r);
        best = abSegTry((px + w) / ux, best, ux, uy, px, py, w, r);
    }
    if (uy != 0.0) {
        best = abSegTry((py - w) / uy, best, ux, uy, px, py, w, r);
        best = abSegTry((py + w) / uy, best, ux, uy, px, py, w, r);
    }
    if (len2 > 0.0) {
        best = abSegTry((((px - w) * ux) + ((py - w) * uy)) / len2, best, ux, uy, px, py, w, r);
        best = abSegTry((((px - w) * ux) + ((py + w) * uy)) / len2, best, ux, uy, px, py, w, r);
        best = abSegTry((((px + w) * ux) + ((py - w) * uy)) / len2, best, ux, uy, px, py, w, r);
        best = abSegTry((((px + w) * ux) + ((py + w) * uy)) / len2, best, ux, uy, px, py, w, r);
    }
    return (best);
}

int abRound(float v = 0.0) {
    float f = 0.0;
    float d = 0.0;
    float h = 0.0;
    int n = 0;
    f = floor(v);
    d = v - f;
    if (d > 0.5) {
        f = f + 1.0;
    }
    if (d == 0.5) {
        h = f * 0.5;
        if (floor(h) != h) {
            f = f + 1.0;
        }
    }
    n = xsCeilToInt(f);
    return (n);
}
"""


def render() -> str:
    """Return the ASCII LF kernel source; identical text compiles as XS or C++17."""
    if not _SOURCE.isascii() or "\r" in _SOURCE or "\t" in _SOURCE:
        raise ValueError("unrepresentable XS source")
    return _SOURCE
