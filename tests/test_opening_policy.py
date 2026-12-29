"""Fixture-only tests. No World, match, trajectory, model, or training job."""
from dataclasses import replace
from math import exp, log
from pathlib import Path
from types import SimpleNamespace as Box
import unittest

try:
    from sim import Rules
    from sim.model import Order, Own, View
except (ModuleNotFoundError, ImportError):
    Rules = None

if Rules is not None:
    from opening_policy.choice import choose, ratio
    from opening_policy.menu import MAX_PLANS, STOP, Opening


CELLS = frozenset((x, y) for x in range(7, 18) for y in range(6, 16))
MODES = dict.fromkeys(("production", "upgrade", "economy", "construction"), "policy")


def unit(i, kind, pos=(10., 10.), **updates):
    return replace(Own(i, kind, pos, 30, Order(i, "idle"), 0, 0, 0, True, (), 0, ""), **updates)


def fixture(**updates):
    own = (unit(1, "town_center"), unit(2, "town_center", (24., 24.)),
           unit(3, "mill", (3., 3.)), unit(4, "lumber_camp", (18., 18.)),
           unit(5, "villager", (13.5, 10.5)), unit(6, "villager", (13.5, 11.5)))
    resources = ((-1, "wood", (14.5, 10.5), 50, "land", 0),)
    view = replace(View(0, 10, 1, (), (500, 200, 50, 0), 1, 2, 10, (), own,
                        (), (), resources), **updates)
    return Box(beat=Box(match_id="test", generation=1, tick=view.tick),
               view=view, modes=dict(MODES), grants={}, replies=())


def pick(menu, actor, verb, item=""):
    return next(a for a in menu.catalog if (a.actor, a.verb, a.item) == (actor, verb, item))


def uniform(query):
    return (0.,) * len(query.options)


@unittest.skipUnless(Rules is not None, "requires BOT's SIM submodule")
class OpeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def setUp(self):
        self.frame = fixture()
        self.menu = self.build()

    def build(self, frame=None, cells=CELLS):
        return Opening.from_frame(frame or self.frame, self.rules, buildable=cells)

    def test_villager_or_age_in_both_directions(self):
        train = pick(self.menu, 1, "train", "villager")
        age = pick(self.menu, 2, "research", "feudal")
        for first, other in ((train, age), (age, train)):
            step = self.menu.step([first])
            self.assertEqual(step.available[0], 500 - first.cost[0])
            self.assertIn((other, "stock"), step.blocked)
            with self.assertRaisesRegex(ValueError, "stock"):
                self.menu.step([first, other])
        rich = self.build(fixture(stock=(550, 200, 50, 0)))
        self.assertEqual(rich.step([age, train]).available[0], 0)

    def test_wait_is_not_stop_or_global_escrow(self):
        hold = pick(self.menu, 1, "wait")
        step = self.menu.step([hold])
        self.assertEqual(step.available, self.frame.view.stock)
        self.assertFalse(any(a.actor == 1 for a in step.legal))
        self.assertIn(pick(self.menu, 2, "train", "villager"), step.legal)
        self.assertIn(STOP, step.legal)
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.menu.step([STOP])

    def test_prerequisites_research_and_actor_are_independent_masks(self):
        age = pick(self.menu, 1, "research", "feudal")
        after = self.menu.step([age])
        self.assertIn((pick(self.menu, 2, "research", "feudal"), "research"), after.blocked)
        self.assertIn((pick(self.menu, 1, "train", "villager"), "actor"), after.blocked)
        no_mill = self.build(fixture(own=tuple(u for u in self.frame.view.own if u.id != 3)))
        self.assertNotIn(age, no_mill.catalog)
        self.assertNotIn(age, self.build(fixture(disabled=("feudal",))).catalog)
        queue = (replace(self.frame.view.own[0], queue=("feudal",)), *self.frame.view.own[1:])
        self.assertFalse(any(a.item == "feudal" for a in self.build(fixture(own=queue)).catalog))

    def test_queued_population_and_busy_queue(self):
        queue = (replace(self.frame.view.own[0], queue=("villager",)), *self.frame.view.own[1:])
        menu = self.build(fixture(own=queue, limit=3))
        self.assertFalse(any(a.actor == 1 for a in menu.catalog))
        self.assertIn((pick(menu, 2, "train", "villager"), "population"), menu.step().blocked)
        self.assertIn(pick(menu, 2, "research", "feudal"), menu.step().legal)

    def test_worker_target_scope_nearest_and_no_repeated_gather(self):
        nodes = (*self.frame.view.resources, (-2, "wood", (40., 40.), 200, "land", 0),
                 (-3, "food", (14., 11.), 20, "water", 0),
                 (-4, "gold", (13., 13.), 0, "land", 0))
        first = self.build(fixture(resources=nodes))
        self.assertEqual([a.target for a in first.catalog if a.verb == "gather"], [-1, -1])
        busy = tuple(replace(u, order=Order(5, "gather", -1)) if u.id == 5 else u
                     for u in self.frame.view.own)
        second = self.build(fixture(resources=nodes, own=busy))
        self.assertEqual([a.actor for a in second.catalog if a.verb == "gather"], [6])

    def test_build_excludes_unknown_space_and_overlapping_sites(self):
        self.assertFalse(any(a.verb == "build" for a in self.build(cells=()).catalog))
        houses = [a for a in self.menu.catalog if a.item == "house"]
        self.assertTrue(houses)
        for a in houses:
            self.assertTrue(CELLS.issuperset(a.tiles))
            self.assertTrue(set(a.tiles).isdisjoint({(13, 10), (13, 11), (14, 10), (11, 9)}))
        frame = fixture(own=(*self.frame.view.own, unit(7, "villager", (13.5, 10.5))))
        menu = self.build(frame)
        first = pick(menu, 5, "build", "barracks")
        other = pick(menu, 7, "build", "house")
        self.assertIn((other, "site"), menu.step([first]).blocked)
        self.assertEqual(menu.step([first]).available[1], 25)

    def test_finish_does_not_pay_twice(self):
        foundation = unit(7, "house", (15., 9.), finished=False)
        menu = self.build(fixture(own=(*self.frame.view.own, foundation), stock=(0, 0, 0, 0)))
        finish = pick(menu, 5, "finish")
        self.assertEqual(finish.target, 7)
        self.assertEqual(menu.step([finish]).available, (0, 0, 0, 0))
        self.assertIn((pick(menu, 6, "build", "house"), "stock"), menu.step([finish]).blocked)

    def test_hidden_order_point_and_raw_feedback_not_passed_to_scorer(self):
        secret = (111.25, 777.5)
        units = tuple(replace(u, order=Order(u.id, "move", point=secret)) if u.id == 5 else u
                      for u in self.frame.view.own)
        other = fixture(own=units)
        other.replies = (Box(secret=secret),)
        self.assertEqual(self.build(other), self.menu)
        self.assertNotIn(str(secret), repr(self.build(other)))

    def test_policy_only_unheld_own_finished_actors(self):
        self.frame.grants = {1: Box(secret="not an observation")}
        self.frame.modes.update(economy="shadow", upgrade="rule", construction="unsupported")
        menu = self.build()
        self.assertEqual({a.actor for a in menu.catalog}, {0, 2})
        self.assertNotIn("not an observation", repr(menu))
        hidden = tuple(replace(u, inside=1) if u.id == 5 else replace(u, finished=False)
                       if u.id == 6 else u for u in fixture().view.own)
        self.assertFalse({5, 6} & {a.actor for a in self.build(fixture(own=hidden)).catalog})

    def test_stale_id_time_resources_and_rights_even_on_empty_plan(self):
        for changed in (fixture(owner=2), fixture(tick=1), fixture(stock=(501, 200, 50, 0))):
            with self.assertRaisesRegex(ValueError, "stale"):
                self.menu.requests(changed, self.rules, (), ttl=2, buildable=CELLS)
        self.frame.beat.generation += 1
        with self.assertRaisesRegex(ValueError, "stale"):
            self.menu.requests(self.frame, self.rules, (), ttl=2, buildable=CELLS)
        self.frame.beat.generation -= 1
        self.frame.grants[1] = object()
        with self.assertRaisesRegex(ValueError, "stale"):
            self.menu.requests(self.frame, self.rules, (), ttl=2, buildable=CELLS)

    def test_rejects_counterfeit_cost_and_excess_prefix(self):
        action = pick(self.menu, 1, "train", "villager")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.menu.step([replace(action, cost=(0, 0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "too many"):
            self.menu.step([action] * (MAX_PLANS + 1))

    def test_permutation_seed_and_joint_replay(self):
        reversed_frame = fixture(own=tuple(reversed(self.frame.view.own)))
        self.assertEqual(self.menu, self.build(reversed_frame, reversed(sorted(CELLS))))
        cases = set()
        for seed in range(80):
            trace = choose(self.menu, uniform, seed=seed, temperature=.9)
            self.assertEqual(trace, choose(self.menu, uniform, seed=seed, temperature=.9))
            self.assertAlmostEqual(ratio(trace, self.menu, uniform), 1.)
            self.menu.step(trace.actions)
            cases.add(len(trace.actions))
            if len(trace.actions) == MAX_PLANS:
                self.assertEqual(sum(p.field == "domain" for p in trace.picks), MAX_PLANS)
        self.assertEqual(cases, {0, 1, 2, 3})

    def test_voluntary_stop_has_probability_and_forced_or_greedy_has_no_gradient(self):
        fixed = replace(self.menu, catalog=(STOP,))
        trace = choose(fixed, self.fail, seed=1)
        self.assertFalse(trace.trainable)
        self.assertEqual(trace.log_prob, 0.)
        greedy = choose(self.menu, uniform, seed=1, greedy=True)
        for item in (trace, greedy):
            with self.assertRaisesRegex(ValueError, "no policy"):
                ratio(item, item.opening, uniform)
        chosen = choose(self.menu, uniform, seed=7)
        self.assertEqual(chosen.actions, ())
        self.assertTrue(chosen.trainable)
        self.assertAlmostEqual(exp(chosen.log_prob), 1 / 5)

    def test_whole_game_example_single_ratio_includes_stop(self):
        # Production with one train option and one wait elsewhere. STOP remains available.
        train = pick(self.menu, 1, "train", "villager")
        wait = pick(self.menu, 2, "wait")
        menu = replace(self.menu, catalog=(STOP, train, wait))

        def scores(prod, unit, stop):
            def score(query):
                p = stop if query.step.prefix else unit if query.field == "verb" else 1 - prod
                self.assertEqual(len(query.options), 2)
                return (log(p), log(1 - p))
            return score

        old = choose(menu, scores(.5, .4, .75), seed=15)
        self.assertEqual(old.actions, (train,))
        self.assertAlmostEqual(exp(old.log_prob), .15)
        self.assertAlmostEqual(ratio(old, menu, scores(.6, .5, .5)), 1.)
        self.assertAlmostEqual(ratio(old, menu, scores(.6, .5, .25)), .5)

    def test_replay_rejects_corruption_and_different_support(self):
        trace = choose(self.menu, uniform, seed=5)
        p, *tail = trace.picks
        for bad in (replace(p, options=tuple(reversed(p.options))),
                    replace(p, log_probs=(0.,) * len(p.options)), replace(p, index=-1)):
            with self.assertRaises(ValueError):
                ratio(replace(trace, picks=(bad, *tail)), self.menu, uniform)
        with self.assertRaisesRegex(ValueError, "stale"):
            ratio(trace, self.build(cells=()), uniform)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ratio(replace(trace, picks=trace.picks[:-1]), self.menu, uniform)
        for score in (lambda q: [0], lambda q: [float("nan")] * len(q.options)):
            with self.assertRaisesRegex(ValueError, "logits"):
                choose(self.menu, score, seed=3)

    def test_standard_loom_and_profile_specific_construction_price(self):
        import sim
        rules = Rules.load(Path(sim.__file__).with_name("standard.json"))
        for civ, expected in (("", 100), ("agrarian", 80), ("maritime", 100), ("cavalry", 100)):
            menu = Opening.from_frame(fixture(civ=civ, stock=(500, 80, 50, 0)), rules,
                                      buildable=CELLS)
            mill = pick(menu, 5, "build", "mill")
            loom = pick(menu, 1, "research", "loom")
            self.assertEqual(mill.cost[1], expected)
            self.assertEqual(mill in menu.step().legal, expected <= 80)
            self.assertIn(loom, menu.step().legal)
            self.assertEqual(menu.step([loom]).available[2], 0)
            self.assertIn((pick(menu, 1, "research", "feudal"), "actor"), menu.step([loom]).blocked)
