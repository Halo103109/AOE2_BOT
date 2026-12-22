"""Coarse estimates from immutable terrain and locally known structures.

No dynamic grid, hidden colliders, live projectile, scripted team target or
pathfinder queries. Distances ignore unit traffic and tree blocking. A remembered
wall may already be gone, so layers are explicitly estimates.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

from .representation import GRID


@lru_cache(maxsize=32)
def _topology(terrain):
    w, h = len(terrain[0]), len(terrain)
    cells = []
    for y, line in enumerate(terrain):
        for x, ch in enumerate(line):
            patch = int((y+.5)*GRID/h)*GRID+int((x+.5)*GRID/w)
            near = [b*w+a for a, b in ((x-1, y), (x+1, y), (x, y-1), (x, y+1))
                    if 0 <= a < w and 0 <= b < h]
            cells.append((ch, near, patch))
    return cells


@lru_cache(maxsize=64)
def _estimate(terrain, blocked, land, sea):
    w = len(terrain[0])
    cells = _topology(terrain)
    occupied = set(blocked)
    count = [0]*(GRID*GRID)
    shore = [0]*(GRID*GRID)
    landfall = [0]*(GRID*GRID)
    closed = [0]*(GRID*GRID)
    for i, (c, near, patch) in enumerate(cells):
        count[patch] += 1
        closed[patch] += i in occupied
        if c in '.=' and any(cells[k][0] in '~=' for k in near):
            shore[patch] += 1
        if c in '~=' and any(cells[k][0] in '.=' for k in near):
            landfall[patch] += 1

    def connected(origin, symbols):
        reached = [0]*(GRID*GRID)
        distance = [None]*(GRID*GRID)
        if origin:
            seen = set()
            queue = deque()
            # Anchors are observed movement cells or perimeter cells of an
            # own town center / dock. Do not flood-fill through its footprint.
            for i in origin:
                if 0 <= i < len(cells) and cells[i][0] in symbols and i not in occupied:
                    queue.append((i, 0))
                    seen.add(i)
            while queue:
                i, d = queue.popleft()
                _, edges, patch = cells[i]
                reached[patch] += 1
                if distance[patch] is None:
                    distance[patch] = d
                for k in edges:
                    if k not in seen and k not in occupied and cells[k][0] in symbols:
                        queue.append((k, d+1))
                        seen.add(k)
        return reached, [0. if d is None else round(1/(1+d/30), 5) for d in distance]

    def scaled(values):
        return [round(n/max(den, 1), 5) for n, den in zip(values, count, strict=True)]

    a, da = connected(land, '.=')
    b, db = connected(sea, '~=')
    return [scaled(shore), scaled(landfall), scaled(closed), scaled(a), scaled(b), da, db]


def topology(terrain, units, owner):
    from sim.map import Grid
    terrain = tuple(terrain)
    w, h = len(terrain[0]), len(terrain)
    blocks, land, sea = set(), set(), set()
    movers = {'land': [], 'water': []}
    for u, t, k, visible in units:
        if t.footprint:
            if t.name in ('farm', 'fish_trap'):
                continue
            occupied = Grid.footprint(u.pos, t.footprint)
            blocks.update(y*w+x for x, y in occupied)
            if k == owner and u.finished and u.kind in ('town_center', 'dock'):
                origins = land if u.kind == 'town_center' else sea
                origins.update(b*w+a for x, y in occupied
                               for a, b in ((x-1, y), (x+1, y), (x, y-1), (x, y+1))
                               if 0 <= a < w and 0 <= b < h)
        elif k == owner and visible and not u.inside:
            movers[t.medium].append(int(u.pos[1])*w+int(u.pos[0]))
    for cells, kind in ((land, 'land'), (sea, 'water')):
        if not cells:
            cells.update(movers[kind])
    return [list(x) for x in _estimate(terrain, tuple(sorted(blocks)), tuple(sorted(land)), tuple(sorted(sea)))]
