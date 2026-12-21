"""Offline checks for the B01-B03 ram scenes in training.apprentice.siege."""
from __future__ import annotations

from collections import deque
import json
from math import floor, hypot
import unittest

from sim import Order, Rules
from sim.combat import separation
from sim.scenario import reset
from training.apprentice.siege import H, W, make

RULES = Rules.load()
SPEC = RULES.types
CASES = [(i, v, m) for i in range(20) for v in range(4) for m in (False, True)]


def world(case):
    return reset(case["scene"], rules=RULES)


def actor(w):
    return next(u for u in w.units.values() if u.owner == 1 and u.kind == "ram")


def targets(w):
    return [u for u in w.units.values() if u.owner == 2 and SPEC[u.kind].footprint and u.kind != "wall"]


def reachable(w, start, building):
    """Tile BFS on the true grid from ``start`` to any tile touching ``building``."""
    goal = {(x + dx, y + dy) for x, y in w.grid.footprint(building.pos, SPEC[building.kind].footprint)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    first = (floor(start[0]), floor(start[1]))
    seen, todo = {first}, deque([first])
    while todo:
        cell = todo.popleft()
        if cell in goal:
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cell[0] + dx, cell[1] + dy)
            if nxt not in seen and w.grid.open(*nxt, "land"):
                seen.add(nxt)
                todo.append(nxt)
    return False


def nearest_attack(w):
    """A test controller only: attack the nearest building the seat currently sees."""
    ram = actor(w)
    seen = [c for c in w.observe(1).visible if SPEC[c.kind].footprint and c.kind != "wall"]
    if not seen or ram.order.verb == "attack":
        return None
    best = min(seen, key=lambda c: hypot(c.pos[0] - ram.x, c.pos[1] - ram.y))
    return {1: [Order(ram.id, "attack", best.id)]}


def play(case, policy, seconds=30):
    w = world(case)
    hp0 = {u.id: u.hp for u in targets(w)}
    ram_id = actor(w).id
    for tick in range(seconds * 4):
        alive = ram_id in w.units
        w.step(policy(w, case) if alive and tick % 8 == 0 else None)
    ram = w.units.get(ram_id)
    damage = sum(hp - (w.units[k].hp if k in w.units else 0) for k, hp in hp0.items())
    return (ram.hp if ram else 0), damage


class Contract(unittest.TestCase):
    def test_keys_types_and_validation(self):
        out = make(3, 2, True)
        self.assertEqual(set(out), {"scene", "home", "seat", "actor", "tags"})
        self.assertEqual(out["scene"]["schema"], "sim.scenario.v1")
        self.assertEqual((out["scene"]["limit_s"], out["scene"]["hz"]), (30, 4))
        self.assertIsInstance(out["home"], tuple)
        self.assertTrue(all(isinstance(x, float) for x in out["home"]))
        self.assertEqual(out["seat"], 1)
        self.assertIn(out["seat"], [s["id"] for s in out["scene"]["slots"]])
        self.assertTrue(all(isinstance(t, str) for t in out["tags"]))
        for bad in ((-1, 0), (1.0, 0), (True, 0), (0, 4), (0, -1)):
            with self.assertRaises(ValueError):
                make(*bad)

    def test_actor_is_a_ram_without_starting_orders(self):
        for i, v, m in CASES:
            out = make(i, v, m)
            rows = [u for u in out["scene"]["units"] if u["label"] == out["actor"]]
            self.assertEqual([(r["owner"], r["kind"]) for r in rows], [(out["seat"], "ram")])
            self.assertFalse([o for o in out["scene"]["orders"] if o["actor"] == out["actor"]])

    def test_scene_carries_no_layout_number_or_tags(self):
        for i, v, m in CASES[::7]:
            out = make(i, v, m)
            text = json.dumps(out["scene"])
            for word in ("primary", "other", "hidden", "band", "variant", "reach", "safe", "threat"):
                self.assertNotIn(word, text)


class Legality(unittest.TestCase):
    def test_first_twenty_reset_place_and_control(self):
        partial = 0
        for i, v, m in CASES:
            with self.subTest(i=i, variant=v, mirror=m):
                case = make(i, v, m)
                w = world(case)  # raises on illegal footprints, media or refused starting orders
                mobile = [u for u in w.units.values() if not SPEC[u.kind].footprint]
                for k, a in enumerate(mobile):
                    self.assertTrue(w.grid.open(floor(a.x), floor(a.y), SPEC[a.kind].medium))
                    for b in mobile[k + 1:]:
                        self.assertGreaterEqual(hypot(a.x - b.x, a.y - b.y),
                                                SPEC[a.kind].radius + SPEC[b.kind].radius)
                ram = actor(w)
                seen = [c for c in w.observe(1).visible if SPEC[c.kind].footprint and c.kind != "wall"]
                self.assertTrue(seen, "at least one target is visible to the seat")
                partial += len(seen) < len(targets(w))
                for tgt in targets(w):
                    self.assertTrue(reachable(w, ram.pos, tgt), tgt.kind)
                home = case["home"]
                self.assertTrue(0 < home[0] < W and 0 < home[1] < H)
                self.assertTrue(w.grid.open(floor(home[0]), floor(home[1]), "land"))
                self.assertFalse([e for e in w.units.values() if e.owner == 2
                                  and hypot(e.x - home[0], e.y - home[1]) < 9])
                for order in (Order(ram.id, "move", point=home), Order(ram.id, "attack", seen[0].id)):
                    self.assertEqual([r for *_, r in w.issue({1: [order]}) if r], [])
        self.assertGreater(partial, 0.9 * len(CASES))

    def test_mirror_reflects_x_and_keeps_seats(self):
        for i, v in ((0, 0), (5, 1), (10, 2), (19, 3)):
            a, b = make(i, v), make(i, v, True)
            self.assertEqual(b["home"], (W - a["home"][0], a["home"][1]))
            self.assertEqual(a["seat"], b["seat"])
            self.assertEqual(b["scene"]["map"], [row[::-1] for row in a["scene"]["map"]])
            for ua, ub in zip(a["scene"]["units"], b["scene"]["units"]):
                self.assertEqual((ua["label"], ua["owner"], ua["kind"]), (ub["label"], ub["owner"], ub["kind"]))
                self.assertEqual(ub["pos"], [W - ua["pos"][0], ua["pos"][1]])
            for oa, ob in zip(a["scene"]["orders"], b["scene"]["orders"]):
                self.assertEqual(ob["point"], [W - oa["point"][0], oa["point"][1]])


class Layouts(unittest.TestCase):
    def test_variants_share_layout_and_change_conditions(self):
        for i in (0, 7, 13):
            fixed = []
            for v in range(4):
                scene = make(i, v)["scene"]
                fixed.append((scene["map"], [u for u in scene["units"] if u["owner"] == 2
                                             and SPEC[u["kind"]].footprint],
                              [u["pos"] for u in scene["units"] if u["label"] == "ram"]))
            self.assertTrue(all(f == fixed[0] for f in fixed))
            self.assertEqual(len({json.dumps(make(i, v)["scene"]["units"]) for v in range(4)}), 4)

    def test_layouts_vary_continuously_and_cover_conditions(self):
        rams, tags = set(), set()
        for i in range(40):
            out = make(i)
            rams.add(tuple(next(u["pos"] for u in out["scene"]["units"] if u["label"] == "ram")))
            tags.update(t.split("/")[0] for v in range(4) for t in make(i, v)["tags"])
        self.assertEqual(len(rams), 40)
        for tag in ("band:reach", "band:sight", "band:out", "band:far", "wall:none", "wall:primary",
                    "wall:other", "safe", "threat", "hidden_group"):
            self.assertIn(tag, tags)

    def test_seat_view_matches_band_and_hidden_group(self):
        for i, v, m in CASES[::3]:
            case = make(i, v, m)
            w = world(case)
            ram, spec = actor(w), SPEC["ram"]
            gaps = [separation(ram, b, spec, SPEC[b.kind]) for b in targets(w)]
            visible = w.players[1].visible
            if "band:reach" in case["tags"]:
                self.assertLessEqual(min(gaps), spec.reach)
            elif "band:far" in case["tags"] or "band:out" in case["tags"]:
                self.assertGreater(min(hypot(ram.x - b.x, ram.y - b.y) for b in targets(w)), spec.sight)
            group = [u for u in w.units.values() if u.owner == 2 and u.kind in ("militia", "spearman", "knight")
                     and abs(u.x - (W - 31.2 if m else 31.2)) < 1e-9]
            self.assertEqual(bool(group), "hidden_group" in case["tags"])
            self.assertFalse([u for u in group if u.id in visible])


class Evolution(unittest.TestCase):
    def test_make_and_rollout_are_deterministic(self):
        self.assertEqual(make(11, 3, True), make(11, 3, True))
        runs = []
        for _ in range(2):
            w = world(make(6, 3))
            trace = []
            for tick in range(48):
                w.step(nearest_attack(w) if tick % 8 == 0 else None)
                trace.append(sorted((u.kind, round(u.x, 6), round(u.y, 6), u.hp) for u in w.units.values()))
            runs.append(trace)
        self.assertEqual(*runs)

    def test_thirty_seconds_separate_variants_choices_and_keep_mirror_outcomes(self):
        home = lambda w, case: {1: [Order(actor(w).id, "move", point=case["home"])]}
        hit = lambda w, case: nearest_attack(w)
        for i in (0, 2):
            safe, danger = play(make(i, 0), hit), play(make(i, 2), hit)
            self.assertEqual(safe[0], SPEC["ram"].hp)
            self.assertLess(danger[0], safe[0] / 2)  # a lone push against hidden knights costs the ram
            retreat = play(make(i, 0), home)
            self.assertEqual(retreat[1], 0)
            self.assertGreater(safe[1], 0)
            self.assertEqual(play(make(i, 2, True), hit), danger)


if __name__ == "__main__":
    unittest.main()
