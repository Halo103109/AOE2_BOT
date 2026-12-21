"""AB-Core 0.6.3 naval flank candidate: XS text plus a pure-Python twin.

Mirrors training/apprentice/doctrine.py ``_maneuver`` in hundredths of a tile.
Threats are role-6 objects whose slot offset 16 is 1. On a clear detour the XS
writes Goal 12226/12227 (destination, rounded half-even) and returns 1, otherwise
it writes -1 to both and returns 0. It reads Goals only and never orders units;
water reachability is not checked. The caller supplies abRound before this text.
"""
from __future__ import annotations

from math import sqrt

TOPIC, COUNT, OUT_X, OUT_Y = 12204, 12220, 12226, 12227
BASE, STRIDE, ENEMY, NAVAL = 13000, 24, 6, 5
EDGE, LIMIT = 75, 60000

XS = """int abFlank(int ax=0,int ay=0,int hx=0,int hy=0,int width=0,int height=0) {
    int n = 0;
    int i = 0;
    int b = 0;
    int count = 0;
    int lateral = 0;
    int outX = -1;
    int outY = -1;
    int result = 0;
    bool ok = true;
    bool onLeft = false;
    bool onRight = false;
    float fx = 0.0;
    float fy = 0.0;
    float ux = 0.0;
    float uy = 0.0;
    float d = 0.0;
    float tx = 0.0;
    float ty = 0.0;
    float along = 0.0;
    float across = 0.0;
    float total = 0.0;
    float k = 0.0;
    float mean = 0.0;
    float side = 0.0;
    float px = 0.0;
    float py = 0.0;
    float hi = 0.0;
    if (ax < 0 || ax > 60000 || ay < 0 || ay > 60000 || hx < 0 || hx > 60000 || hy < 0 || hy > 60000 || width < 150 || width > 60000 || height < 150 || height > 60000) {
        xsSetGoal(12226, -1);
        xsSetGoal(12227, -1);
        return(0);
    }
    n = xsGetGoal(12220);
    if (xsGetGoal(12204) != 5 || n < 0 || n > 40) {
        ok = false;
        n = 0;
    }
    ux = ax - hx;
    uy = ay - hy;
    d = sqrt(ux * ux + uy * uy);
    if (d < 100.0) {
        ok = false;
        n = 0;
    }
    if (ok) {
        ux = ux / d;
        uy = uy / d;
    }
    while (i < n) {
        b = 13000 + 24 * i;
        if (xsGetGoal(b) == 6 && xsGetGoal(b + 16) == 1) {
            count = count + 1;
            tx = xsGetGoal(b + 3) - ax;
            ty = xsGetGoal(b + 4) - ay;
            along = tx * ux + ty * uy;
            across = ty * ux - tx * uy;
            if (along > 100.0 && along <= 1000.0 && across >= -600.0 && across <= 600.0) {
                lateral = lateral + 1;
                total = total + across;
                if (across < -60.0) {
                    onLeft = true;
                }
                if (across > 60.0) {
                    onRight = true;
                }
            }
        }
        i = i + 1;
    }
    if (count < 2 || lateral < 2 || (onLeft && onRight)) {
        ok = false;
    }
    if (ok) {
        k = lateral;
        mean = total / k;
        if (mean > -60.0 && mean < 60.0) {
            ok = false;
        }
    }
    if (ok) {
        side = 400.0;
        if (mean > 0.0) {
            side = -400.0;
        }
        fx = ax;
        fy = ay;
        px = fx + 600.0 * ux - side * uy;
        py = fy + 600.0 * uy + side * ux;
        hi = width - 75;
        if (px < 75.0) {
            px = 75.0;
        }
        if (px > hi) {
            px = hi;
        }
        hi = height - 75;
        if (py < 75.0) {
            py = 75.0;
        }
        if (py > hi) {
            py = hi;
        }
        outX = abRound(px);
        outY = abRound(py);
        px = outX - ax;
        py = outY - ay;
        if (sqrt(px * px + py * py) < 400.0) {
            ok = false;
        }
    }
    if (ok) {
        result = 1;
    }
    if (result == 0) {
        outX = -1;
        outY = -1;
    }
    xsSetGoal(12226, outX);
    xsSetGoal(12227, outY);
    return(result);
}
"""


def render() -> str:
    """Return the XS function text (ASCII, LF)."""
    return XS


def flank(goals: dict, ax=0, ay=0, hx=0, hy=0, width=0, height=0) -> int:
    """Pure-Python twin of abFlank: reads goals, writes OUT_X/OUT_Y, returns 0/1."""
    goals[OUT_X] = goals[OUT_Y] = -1
    if not (all(0 <= v <= LIMIT for v in (ax, ay, hx, hy))
            and all(2 * EDGE <= v <= LIMIT for v in (width, height))):
        return 0
    n, get = goals.get(COUNT, 0), (lambda key: goals.get(key, 0))
    d = sqrt((ax - hx) ** 2 + (ay - hy) ** 2)
    if get(TOPIC) != NAVAL or not 0 <= n <= 40 or d < 100:
        return 0
    ux, uy = (ax - hx) / d, (ay - hy) / d
    slots = [BASE + STRIDE * i for i in range(n)]
    threats = [(get(b + 3) - ax, get(b + 4) - ay) for b in slots
               if get(b) == ENEMY and get(b + 16) == 1]
    ahead = [(tx * ux + ty * uy, ty * ux - tx * uy) for tx, ty in threats]
    lateral = [c for a, c in ahead if 100 < a <= 1000 and -600 <= c <= 600]
    if len(threats) < 2 or len(lateral) < 2 or min(lateral) < -60 and max(lateral) > 60:
        return 0
    mean = sum(lateral) / len(lateral)
    if -60 < mean < 60:
        return 0
    side = -400 if mean > 0 else 400
    px = round(min(max(ax + 600 * ux - side * uy, EDGE), width - EDGE))
    py = round(min(max(ay + 600 * uy + side * ux, EDGE), height - EDGE))
    if sqrt((px - ax) ** 2 + (py - ay) ** 2) < 400:
        return 0
    goals[OUT_X], goals[OUT_Y] = px, py
    return 1
