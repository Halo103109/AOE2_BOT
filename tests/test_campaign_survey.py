"""Field-of-view sentinels only. Never instantiate a World or issue an order."""
from dataclasses import replace
from math import dist
from unittest import TestCase, skipUnless

from tests.test_opening_policy import Rules, fixture, unit

if Rules is not None:
    from opening_policy.menu import Opening
    from opening_policy.survey import Survey


class GuardedMap:
    """Expose dimensions. Fail on even a single lookup outside the approved set."""
    def __init__(self, width, height, approved, tiles=None):
        self.width, self.height = width, height
        self.approved, self.tiles, self.reads = approved, tiles or {}, []

    def __len__(self):
        return self.height

    def __getitem__(self, y):
        source = self

        class Row:
            def __len__(self):
                return source.width

            def __getitem__(self, x):
                if (x, y) not in source.approved:
                    raise AssertionError(("private tile", x, y))
                source.reads.append((x, y))
                return source.tiles.get((x, y), ".")

        return Row()


def allowed(view, rules, width=40, height=40):
    types = rules.profile(view.civ, view.techs)[0]
    sources = [(u.pos, types[u.kind].sight if u.finished else 2)
               for u in view.own if not u.inside and u.hp > 0]
    return {(x, y) for x in range(width) for y in range(height)
            if any(all(dist(p, (x+i, y+j)) <= r for i in (0, 1) for j in (0, 1))
                   for p, r in sources)}


@skipUnless(Rules is not None, "needs SIM definitions")
class SurveyTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def setUp(self):
        self.sensor = Survey(("test", 1, 1))

    def sample(self, frame, tiles=None, moves=(), size=40):
        expected = allowed(frame.view, self.rules, size, size)
        rows = GuardedMap(size, size, expected, tiles)
        result = self.sensor.observe(frame.beat, frame.view, self.rules, rows, moves=moves)
        self.assertCountEqual(rows.reads, expected)
        return result

    def test_dark_opening_without_manual_buildable_cells(self):
        f = fixture()
        no_land = Opening.from_frame(f, self.rules)
        survey = self.sample(f)
        menu = Opening.from_frame(f, self.rules, buildable=survey.buildable)
        self.assertFalse(any(a.verb == "build" for a in no_land.catalog))
        homes = [a for a in menu.catalog if a.verb == "build" and a.item == "house"]
        self.assertTrue(homes)
        self.assertTrue(all(survey.buildable.issuperset(a.tiles) for a in homes))
        self.assertTrue(survey.explore and survey.rally)
        self.assertLessEqual(len(survey.explore + survey.rally), 8)
        self.assertTrue(survey.buildable.isdisjoint({(10, 10), (13, 10), (14, 10)}))

    def test_only_own_active_observers_and_four_corners(self):
        base = unit(1, "house", (10., 10.), finished=False)
        held = unit(2, "scout", (26., 25.), inside=1)
        gone = unit(3, "scout", (8., 32.), hp=0)
        frame = fixture(own=(base, held, gone), resources=())
        self.assertEqual(len(allowed(frame.view, self.rules)), 4)
        self.assertFalse(self.sample(frame).buildable)

    def test_non_land_and_exhausted_frontier(self):
        scout = unit(7, "scout", (2.5, 2.5))
        f = fixture(own=(scout,), resources=())
        result = self.sample(f, {(0, 0): "~", (0, 1): "=", (1, 0): "#"}, size=5)
        self.assertTrue(result.buildable.isdisjoint({(0, 0), (0, 1), (1, 0), (2, 2)}))
        self.assertFalse(result.rally or result.explore)

    def test_seen_ground_and_recovery_are_per_seat(self):
        scout = unit(7, "scout", (8.5, 8.5))
        f = fixture(own=(scout,), resources=())
        first = self.sample(f)
        target = first.explore[0]
        other = fixture(tick=2, own=(replace(scout, pos=(31.5, 31.5)),), resources=())
        far = self.sample(other, moves=(target, (20.5, 20.5)))
        self.assertEqual(far.recovery, frozenset({target}))
        self.assertNotIn(target, far.explore + far.rally)
        # Discover a previously hidden patch. Coming back cannot restore
        # an old move onto newly observed impassable ground.
        changed = fixture(tick=4, own=(scout,), resources=())
        tile = tuple(int(n) for n in target)
        again = self.sample(changed, {tile: "#"}, moves=(target,))
        self.assertFalse(again.recovery)
        self.assertNotIn(tile, again.buildable)

    def test_unobserved_move_cannot_be_invented_by_caller(self):
        f = fixture()
        self.assertFalse(self.sample(f, moves=((3.5, 4.5),)).recovery)
        changed = fixture(tick=2)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.sample(changed, size=45)
        for bad in (f, fixture(owner=2, tick=2)):
            with self.assertRaisesRegex(ValueError, "survey"):
                self.sample(bad)
        changed.beat.generation = 2
        with self.assertRaisesRegex(ValueError, "survey"):
            self.sample(changed)

    def test_hidden_map_updates_no_effect_until_seen(self):
        scout = unit(7, "scout", (8.5, 8.5))
        left = fixture(own=(scout,), resources=())
        right = fixture(own=(replace(scout, pos=(30.5, 30.5)),), tick=2, resources=())

        def inspect(value):
            self.sensor = Survey(("test", 1, 1))
            secret = {(31, 31): value}
            return self.sample(left, secret), self.sample(right, secret)

        a, b = inspect(".")
        x, y = inspect("#")
        self.assertEqual(a, x)
        self.assertNotEqual(b, y)

    def test_row_masks_and_exploration_edges_match_four_corner_reference(self):
        import random
        from opening_policy.survey import _columns, _covered, _edges
        rng = random.Random(318)
        width, height = 17, 13
        all_cells = {(x, y) for x in range(width) for y in range(height)}
        for _ in range(40):
            visited = set()
            known = [0] * height
            for tick in range(4):
                own = tuple(unit(i, "scout", (rng.random()*width, rng.random()*height),
                                 inside=int(rng.random() < .2), finished=rng.random() < .5)
                            for i in range(1, 5))
                view = fixture(tick=tick, own=own, resources=()).view
                types = self.rules.profile(view.civ, view.techs)[0]
                visible = allowed(view, self.rules, width, height)
                mask = _covered(view, types, width, height)
                self.assertEqual({(x, y) for y, r in enumerate(mask) for x in _columns(r)}, visible)
                visited.update(visible)
                known = [a | b for a, b in zip(known, mask, strict=True)]
                unknown = all_cells - visited
                edges = {(x+.5, y+.5) for x, y in visible
                         if any(p in unknown for p in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)))}
                self.assertEqual(set(_edges(mask, known, width, visible)), edges)
