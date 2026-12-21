"""Offline checks for training.apprentice.lane on real worlds and fixed Views."""
from __future__ import annotations

from dataclasses import replace
from math import dist
import unittest

from sim import Order, Rules
from sim.scenario import reset
from training.apprentice import battle
from training.apprentice.lane import orders

RULES = Rules.load()
W = 32
# label, owner, kind, x, y: own escorts at 1.0 / 1.3 / 1.31, non-escorts and enemies close by.
PLACES = [("ram", 1, "ram", 10, 10), ("spear", 1, "spearman", 9, 10), ("mil", 1, "militia", 10, 11.3),
          ("far", 1, "knight", 8.69, 10), ("arch", 1, "archer", 10, 9.2), ("vil", 1, "villager", 10.6, 10.6),
          ("knight", 1, "knight", 10.8, 9.4), ("foe", 2, "spearman", 10.7, 10),
          ("foek", 2, "knight", 9.4, 9.4), ("barracks", 2, "barracks", 15.5, 10.5)]
NEAR = ("spear", "mil", "knight")


def scene(mirror=False, verb="attack"):
    sx = (lambda x: W - x) if mirror else (lambda x: x)
    units = [{"label": a, "owner": o, "kind": k, "pos": [sx(x), y]} for a, o, k, x, y in PLACES]
    order = {"owner": 1, "actor": "ram", "verb": verb}
    order.update(target="barracks") if verb == "attack" else order.update(point=[sx(12), 10])
    w = reset({"schema": "sim.scenario.v1", "map": ["." * W] * 20,
               "slots": [{"id": 1, "team": 1, "age": 3}, {"id": 2, "team": 2, "age": 3}],
               "hz": 4, "limit_s": 30, "units": units, "orders": [order]}, rules=RULES)
    label = {a: i for (a, o, k, x, y), i in zip(PLACES, sorted(w.units))}
    assert all((w.units[label[a]].kind, w.units[label[a]].pos) == (k, (sx(x), y)) for a, o, k, x, y in PLACES)
    return w, label, (float(sx(2.5)), 10.0)


def oracle(w, seat, actor, home):
    """Independent recomputation from true engine state (tests only)."""
    ram = w.units.get(actor)
    if (not ram or ram.owner != seat or ram.kind != "ram" or ram.inside or ram.builders_needed
            or ram.order.verb != "attack"):
        return []
    return [Order(u.id, "move", point=home) for u in sorted(w.units.values(), key=lambda u: u.id)
            if u.owner == seat and u.kind in ("spearman", "militia", "knight") and not u.inside
            and not u.builders_needed and dist(u.pos, ram.pos) <= 1.3 + 1e-9]


class Lane(unittest.TestCase):
    def test_real_scene_distance_and_identity(self):
        w, label, home = scene()
        view = w.observe(1)
        got = orders(view, label["ram"], RULES, home)
        self.assertEqual(got, [Order(i, "move", point=home) for i in sorted(label[k] for k in NEAR)])
        self.assertEqual(got, oracle(w, 1, label["ram"], home))
        self.assertEqual(orders(w.observe(2), label["ram"], RULES, home), [])  # not our ram
        self.assertEqual(orders(view, 999, RULES, home), [])
        w, label, home = scene(verb="move")  # ram not attacking
        self.assertEqual(orders(w.observe(1), label["ram"], RULES, home), [])

    def test_mirror_and_repeat(self):
        for mirror in (False, True):
            w, label, home = scene(mirror)
            view = w.observe(1)
            before = repr(view), list(home)
            first = orders(view, label["ram"], RULES, list(home))
            self.assertEqual(first, orders(view, label["ram"], RULES, home))
            self.assertEqual((repr(view), list(home)), before)
            self.assertEqual({o.actor for o in first}, {label[k] for k in NEAR})
            self.assertTrue(all(o.point == home and type(o.point) is tuple for o in first))

    def test_fixed_view_states_and_boundary(self):
        w, label, home = scene()
        view = w.observe(1)
        ram, spear = label["ram"], label["spear"]

        def with_unit(uid, **change):
            return replace(view, own=tuple(replace(u, **change) if u.id == uid else u for u in view.own))

        def picked(v, uid=spear):
            return uid in {o.actor for o in orders(v, ram, RULES, home)}

        self.assertTrue(picked(view))
        for change in ({"finished": False}, {"inside": 7}, {"hp": 0}):
            self.assertFalse(picked(with_unit(spear, **change)), change)
            self.assertEqual(orders(with_unit(ram, **change), ram, RULES, home), [], change)
        self.assertEqual(orders(with_unit(ram, order=Order(ram, "idle")), ram, RULES, home), [])
        self.assertEqual(orders(with_unit(spear, order=Order(spear, "attack", 1)), spear, RULES, home), [])
        once = orders(replace(view, own=view.own[::-1] + view.own), ram, RULES, home)
        self.assertEqual(once, orders(view, ram, RULES, home))  # id order, one order per escort
        rx, ry = w.units[ram].pos
        self.assertTrue(picked(with_unit(spear, pos=(rx - 1.3, ry))))
        self.assertFalse(picked(with_unit(spear, pos=(rx - 1.3000001, ry))))
        self.assertFalse(picked(with_unit(spear, kind="scout")))  # armed melee, but not an escort kind
        spec = RULES.types["spearman"]
        for change in ({"attack": 0}, {"footprint": 1, "speed": 0, "pop": 0}, {"medium": "water"},
                       {"pierce": True}, {"projectile": 7}):
            rules = type("R", (), {"types": {**RULES.types, "spearman": replace(spec, **change)}})
            self.assertNotIn(spear, {o.actor for o in orders(view, ram, rules, home)}, change)

    def test_battle_prepare_matches_engine_state(self):
        counts = [0, 0]
        for index in range(12):
            for variant in (1, 3):
                for mirror in (False, True):
                    w, seat, actor, home = battle.prepare("siege", index, variant, mirror)
                    self.assertEqual(orders(w.observe(seat), actor, w.rules, home), [])  # ram idle
                    target = min((c for c in w.observe(seat).visible if RULES.types[c.kind].footprint),
                                 key=lambda c: (dist(c.pos, w.units[actor].pos), c.id), default=None)
                    if target is None:
                        continue
                    w.step({seat: [Order(actor, "attack", target.id)]})
                    for _ in range(24):
                        got = orders(w.observe(seat), actor, w.rules, home)
                        self.assertEqual(got, oracle(w, seat, actor, home))
                        counts[bool(got)] += 1
                        w.step()
        self.assertGreater(counts[1], 0, counts)
        print("lane battle ticks empty/nonempty:", counts)
