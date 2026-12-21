"""Render ``int abCampView()``: E03/E04 camp features in XS (observation only).

Mirrors ``training.apprentice.camp_teacher.features`` on the controller-filtered
object table: role 1 workers, role 2 finished accepting depots, role 3 visible
patch nodes of the topic's resource.  Coordinates and distances are in 1/100
tile; ``*_tenths`` outputs are ``abRound(distance / 10)``, i.e. tenths of a tile
as in the teacher.  ``cost_wood`` is not written (Goal 12223 is an input).

Inputs: 12204 topic (1 E03 wood, 2 E04 stone/gold), 12220 object count 0..40,
12221 resource (1 wood, 2 stone, 3 gold), 12222 wood bank >= 0, 12223 camp wood
cost >= 0, object i at 13000+24*i (0 role, 3 x, 4 y, 14 amount).

Outputs on success (return 1): raw features from Goal 12800 in ``RAW_ORDER``,
patch centre x/y in 1/100 tile at 12224/12225.  On bad input it returns 0
before writing any Goal.  Relies on externally defined ``abRound``.
"""
from __future__ import annotations

TOPIC_GOAL, COUNT_GOAL = 12204, 12220
RESOURCE_GOAL, WOOD_GOAL, COST_GOAL = 12221, 12222, 12223
CENTER_X_GOAL, CENTER_Y_GOAL = 12224, 12225
RAW_GOAL, BASE, STRIDE, MAX_OBJECTS = 12800, 13000, 24, 40
MAX_COORD, MAX_TOTAL = 60000, 1000000
NEAR_SQ = 640000.0  # (8 tiles * 100)^2
FAR = 100000.0  # above any distance on a 0..60000 square
WOOD_ORDER = ("accepting_depots", "amount_per_worker", "bank_margin", "crew_to_patch_tenths",
              "depots_within_8", "haul_max_tenths", "haul_min_tenths", "patch_amount",
              "patch_nodes", "spread_tenths", "workers")
RAW_ORDER = {1: WOOD_ORDER, 2: WOOD_ORDER[:-1] + ("stone", "workers")}

# XS variable holding each feature at write time.
_SOURCE = {
    "accepting_depots": "depots", "amount_per_worker": "perWorker", "bank_margin": "margin",
    "crew_to_patch_tenths": "crewTenths", "depots_within_8": "near", "haul_max_tenths": "hMax",
    "haul_min_tenths": "hMin", "patch_amount": "amount", "patch_nodes": "nodes",
    "spread_tenths": "spreadTenths", "workers": "workers", "stone": "stone",
}

_HEAD = f"""int abCampView() {{
    int topic = 0;
    int res = 0;
    int n = 0;
    int wood = 0;
    int cost = 0;
    int i = 0;
    int j = 0;
    int b = 0;
    int bj = 0;
    int role = 0;
    int x = 0;
    int y = 0;
    int a = 0;
    int workers = 0;
    int depots = 0;
    int nodes = 0;
    int amount = 0;
    int near = 0;
    int stone = 0;
    int margin = 0;
    int perWorker = 0;
    int hMin = 0;
    int hMax = 0;
    int crewTenths = 0;
    int spreadTenths = 0;
    float wx = 0.0;
    float wy = 0.0;
    float px = 0.0;
    float py = 0.0;
    float cx = 0.0;
    float cy = 0.0;
    float dx = 0.0;
    float dy = 0.0;
    float d = 0.0;
    float best = 0.0;
    float lo = 0.0;
    float hi = 0.0;
    float spread = 0.0;
    topic = xsGetGoal({TOPIC_GOAL});
    res = xsGetGoal({RESOURCE_GOAL});
    n = xsGetGoal({COUNT_GOAL});
    wood = xsGetGoal({WOOD_GOAL});
    cost = xsGetGoal({COST_GOAL});
    if ((topic == 1 && res != 1) || (topic == 2 && res != 2 && res != 3)) {{
        return (0);
    }}
    if ((topic != 1 && topic != 2) || n < 1 || n > {MAX_OBJECTS} || wood < 0 || cost < 0) {{
        return (0);
    }}
    while (i < n) {{
        b = {BASE} + {STRIDE} * i;
        role = xsGetGoal(b);
        x = xsGetGoal(b + 3);
        y = xsGetGoal(b + 4);
        if (role >= 1 && role <= 3) {{
            if (x < 0 || x > {MAX_COORD} || y < 0 || y > {MAX_COORD}) {{
                return (0);
            }}
        }}
        if (role == 1) {{
            workers = workers + 1;
            wx = wx + x;
            wy = wy + y;
        }}
        if (role == 2) {{
            depots = depots + 1;
        }}
        if (role == 3) {{
            a = xsGetGoal(b + 14);
            if (a <= 0 || a > {MAX_TOTAL} - amount) {{
                return (0);
            }}
            nodes = nodes + 1;
            amount = amount + a;
            px = px + x;
            py = py + y;
        }}
        i = i + 1;
    }}
    if (workers < 1 || depots < 1 || nodes < 1) {{
        return (0);
    }}
    cx = px / nodes;
    cy = py / nodes;
    wx = wx / workers;
    wy = wy / workers;
    lo = {FAR};
    i = 0;
    while (i < n) {{
        b = {BASE} + {STRIDE} * i;
        role = xsGetGoal(b);
        px = xsGetGoal(b + 3);
        py = xsGetGoal(b + 4);
        if (role == 2) {{
            dx = px - cx;
            dy = py - cy;
            if (dx * dx + dy * dy <= {NEAR_SQ}) {{
                near = near + 1;
            }}
        }}
        if (role == 3) {{
            dx = px - cx;
            dy = py - cy;
            d = sqrt(dx * dx + dy * dy);
            if (d > spread) {{
                spread = d;
            }}
            best = {FAR};
            j = 0;
            while (j < n) {{
                bj = {BASE} + {STRIDE} * j;
                if (xsGetGoal(bj) == 2) {{
                    dx = px - xsGetGoal(bj + 3);
                    dy = py - xsGetGoal(bj + 4);
                    d = sqrt(dx * dx + dy * dy);
                    if (d < best) {{
                        best = d;
                    }}
                }}
                j = j + 1;
            }}
            if (best < lo) {{
                lo = best;
            }}
            if (best > hi) {{
                hi = best;
            }}
        }}
        i = i + 1;
    }}
    dx = wx - cx;
    dy = wy - cy;
    d = sqrt(dx * dx + dy * dy);
    crewTenths = abRound(d / 10.0);
    spreadTenths = abRound(spread / 10.0);
    hMin = abRound(lo / 10.0);
    hMax = abRound(hi / 10.0);
    perWorker = amount / workers;
    if (cost > 0) {{
        margin = wood - cost;
    }}
    if (res == 2) {{
        stone = 1;
    }}
"""


def _writes(topic: int) -> list[str]:
    lines = [f"    if (topic == {topic}) {{"]
    for k, name in enumerate(RAW_ORDER[topic]):
        lines.append(f"        xsSetGoal({RAW_GOAL + k}, {_SOURCE[name]});")
    return lines + ["    }"]


def render() -> str:
    """Return the ASCII+LF XS source of ``int abCampView()``."""
    lines = _HEAD.rstrip("\n").split("\n") + _writes(1) + _writes(2)
    lines += [
        f"    xsSetGoal({CENTER_X_GOAL}, abRound(cx));",
        f"    xsSetGoal({CENTER_Y_GOAL}, abRound(cy));",
        "    return (1);",
        "}",
    ]
    return "\n".join(lines) + "\n"
