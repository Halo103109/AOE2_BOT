"""Conservative seat-only ground observations for ordinary land experiments.

SIM 4628b3e exposes static terrain to the host but not as masked View tiles.
Read the public dimensions and only cells whose four corners fit inside the
sight of one of our own observers. No solid, forest, route, spawn or order
query is made against the world. The host may still reject a proposed site.
"""
from __future__ import annotations

from math import ceil, floor, isfinite, sqrt

from .field import Terrain
from .menu import _subtract_obstacles, check


VERSION = "seat-survey-1"


def _covered(view, types, width, height):
    """One integer mask per row, with each bit representing one fully visible tile."""
    masks = [0] * height
    for u in view.own:
        if u.inside or u.hp <= 0:
            continue
        x, y = u.pos
        radius = types[u.kind].sight if u.finished else 2.
        check(all(isfinite(n) for n in (x, y, radius)) and radius >= 0, "invalid sight")
        r2 = radius*radius
        for j in range(max(0, ceil(y-radius)), min(height, floor(y+radius))):
            dy = max(abs(j-y), abs(j+1-y))
            yy = dy * dy
            if yy > r2:
                continue
            reach = sqrt(r2-yy)
            # Bracket by one extra integer on either side. Check the far corners
            # with the same inequality even at a rounded square-root boundary.
            left = max(0, floor(x-reach))
            right = min(width, ceil(x+reach))
            if (left-x)**2 + yy > r2:
                left += 1
            if (right-x)**2 + yy > r2:
                right -= 1
            if left < right:
                masks[j] |= (1 << right) - (1 << left)
    return masks


def _columns(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask -= bit


def _edges(current, known, width, walk):
    """Visible walkable cells bordering ground outside all earlier sight."""
    full = (1 << width) - 1
    unseen = [0, *(full ^ row for row in known), 0]
    for y, row in enumerate(current):
        near = unseen[y] | unseen[y+2] | (unseen[y+1] << 1) | (unseen[y+1] >> 1)
        for x in _columns(row & near):
            if (x, y) in walk:
                yield x+.5, y+.5


def _distance2(a, b):
    return (a[0]-b[0])**2 + (a[1]-b[1])**2


def _spread(cells, limit, anchors=()):
    """Propose diverse endpoints. The policy can choose none of them."""
    found = []
    choices = set(cells)
    while choices and len(found) < limit:
        refs = (*anchors, *found)
        if not refs:
            point = min(choices)
        else:
            def key(p):
                return -min(_distance2(p, ref) for ref in refs), p
            point = min(choices, key=key)
            if key(point)[0] > -4:
                break
        found.append(point)
        choices.remove(point)
    return tuple(found)


class Survey:
    """Bind one fresh observer per match, generation and seat. Never share its memory."""

    def __init__(self, identity):
        self.identity = identity
        self._shape = None
        self._last = -1
        self._seen = ()
        self._issued = frozenset()

    def observe(self, beat, view, rules, rows, *, moves=()):
        check((beat.match_id, beat.generation, view.owner) == self.identity
              and view.tick == beat.tick and view.tick > self._last, "stale or foreign survey")
        height = len(rows)
        width = len(rows[0]) if height else 0
        check(width and self._shape in (None, (width, height)), "changed terrain dimensions")
        types = rules.profile(view.civ, view.techs)[0]
        current = _covered(view, types, width, height)
        known = [a | b for a, b in zip(current, self._seen, strict=True)] if self._seen else current
        # Read only the spans covered by the seat. Never copy or validate a full row.
        walk, crossings = set(), set()
        for y, mask in enumerate(current):
            if not mask:
                continue
            row = rows[y]
            for x in _columns(mask):
                symbol = row[x]
                if symbol == ".":
                    walk.add((x, y))
                elif symbol == "=":
                    walk.add((x, y))
                    crossings.add((x, y))
                else:
                    check(symbol in ("#", "~"), "bad visible tile")
        _subtract_obstacles(view, types, walk)
        ground = frozenset(walk - crossings)
        bases = sorted(u.pos for u in view.own if u.finished and not u.inside
                       and u.kind == "town_center" and u.hp > 0)
        rally = []
        for base in bases:
            nearby = []
            for x in range(floor(base[0])-6, floor(base[0])+7):
                for y in range(floor(base[1])-6, floor(base[1])+7):
                    point = (x+.5, y+.5)
                    if (x, y) in walk and _distance2(point, base) <= 36 and point not in rally:
                        nearby.append(point)
            if nearby:
                rally.append(min(nearby, key=lambda p: (_distance2(p, base), p)))
            if len(rally) == 2:
                break

        edge = (p for p in _edges(current, known, width, walk) if p not in rally)
        explore = _spread(edge, 6, tuple(rally))

        def keep(p):
            if p not in self._issued:
                return False
            tile = x, y = floor(p[0]), floor(p[1])
            return not (current[y] & (1 << x)) or tile in walk

        # Keep previously approved moves private to recovery even when the
        # boundary has advanced. Never requery a now-hidden destination.
        held = frozenset(p for p in moves if keep(p))
        result = Terrain(ground, explore, tuple(rally), held)
        self._shape = (width, height)
        self._last = view.tick
        self._seen = known
        self._issued = held.union(explore, rally)
        return result
