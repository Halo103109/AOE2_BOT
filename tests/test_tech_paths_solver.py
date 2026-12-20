"""Independent enumeration, rule mechanics, counterexamples, and split-isolation tests."""

from __future__ import annotations

from copy import deepcopy
import heapq
from pathlib import Path
import unittest

from sim import Rules
from training.tech_paths import ranker, study
from training.tech_paths.solver import Board, Unsupported, work

ROOT = Path(__file__).resolve().parents[1]
STANDARD = ROOT / "sim/standard.json"


def mini_rules() -> Rules:
    """Small synthetic ruleset exercising disables, upgrades, replacements, alt producers, and thresholds."""
    return Rules.from_dict({
        "schema": "sim.rules.v1",
        "label": "mini-tech-paths-test",
        "types": {
            "tc": {"hp": 1000, "footprint": 4, "cost": [0, 300, 0, 100], "seconds": 100},
            "b1": {"hp": 500, "footprint": 2, "cost": [0, 100, 0, 0], "seconds": 20},
            "b2": {"hp": 500, "footprint": 2, "cost": [0, 80, 30, 0], "seconds": 15},
            "b3": {"hp": 500, "footprint": 2, "cost": [0, 120, 0, 0], "seconds": 10},
            "alt_b1": {"hp": 500, "footprint": 2, "cost": [0, 90, 0, 0], "seconds": 25},
            "bypass_b": {"hp": 900, "footprint": 3, "cost": [0, 0, 0, 150], "seconds": 40},
            "prod_a": {"hp": 600, "footprint": 3, "age": 2, "requires": ["b1"], "cost": [0, 150, 0, 0], "seconds": 30},
            "prod_b": {"hp": 600, "footprint": 3, "age": 2, "cost": [0, 100, 80, 0], "seconds": 20},
            "u_base": {
                "hp": 50,
                "speed": 1,
                "age": 2,
                "producer": "prod_a",
                "producers": ["prod_b"],
                "cost": [40, 0, 20, 0],
                "seconds": 15,
            },
            "u_up": {
                "hp": 70,
                "speed": 1,
                "age": 2,
                "producer": "prod_a",
                "producers": ["prod_b"],
                "requires": ["t_up"],
                "cost": [40, 0, 20, 0],
                "seconds": 15,
            },
            "u_peer": {
                "hp": 60,
                "speed": 1,
                "age": 2,
                "producer": "prod_a",
                "cost": [30, 20, 0, 0],
                "seconds": 12,
            },
            "u_peer_up": {
                "hp": 80,
                "speed": 1,
                "age": 2,
                "producer": "prod_a",
                "requires": ["t_up"],
                "cost": [30, 20, 0, 0],
                "seconds": 12,
            },
            "u_repl": {
                "hp": 65,
                "speed": 1,
                "age": 2,
                "producer": "prod_a",
                "cost": [45, 0, 25, 0],
                "seconds": 16,
            },
        },
        "techs": {
            "age2": {
                "producer": "tc",
                "age": 1,
                "new_age": 2,
                "cost": [200, 0, 0, 0],
                "seconds": 50,
                "requires_any": ["b1", "b2", "b3"],
                "min_required": 2,
                "bypass_any": ["bypass_b"],
            },
            "t_up": {
                "producer": "prod_a",
                "producers": ["prod_b"],
                "age": 2,
                "cost": [50, 0, 40, 0],
                "seconds": 25,
                "conversions": [["u_base", "u_up"], ["u_peer", "u_peer_up"]],
            },
        },
        "civilizations": {
            "c_alt": {"replacements": {"b1": "alt_b1", "u_base": "u_repl"}},
            "c_dis": {"disabled": ["prod_b", "b3"]},
            "c_no_up": {"disabled": ["t_up"]},
            "c_no_age": {"disabled": ["age2"]},
            "c_dis_dst": {"disabled": ["u_up"]},
        },
    })


ENUMERATION_BUDGET = 200_000


def relevant_actions(board: Board, goal: str, extra=()) -> frozenset:
    """Transitive prerequisites read from raw rule fields, not from the solver's gates.

    Every action outside this closure is never named by any gate on a path to the
    goal and has a positive price, so a sequence that drops it stays legal and is
    strictly cheaper. Restricting enumeration to the closure therefore keeps every
    optimum and every "no suffix" verdict; the small-graph test re-checks this
    equality against the unrestricted universe.
    """
    keep = set()
    pending = [goal, *extra]
    while pending:
        raw = pending.pop()
        key = board.aliases.get(raw, raw)
        if key in keep or key not in board.items:
            continue
        keep.add(key)
        item = board.items[key]
        pending.extend((*item.requires, *item.requires_any, *item.bypass_any))
        pending.extend(n for n in (item.producer, *item.producers) if n)
        pending.extend(t for t, tech in board.techs.items() if tech.new_age and tech.new_age <= item.age)
    return frozenset(keep)


def brute_force_enumerate(board: Board, goal: str, stock: tuple[int, int, int, int], candidates,
                          universe=None, budget=ENUMERATION_BUDGET):
    """Independent Pareto Dijkstra over action sequences validated solely by board.replay.

    ``universe`` optionally limits the action set (see ``relevant_actions``).
    ``budget`` bounds queue pops so a state explosion fails loudly instead of hanging.
    """
    allowed = [
        k
        for k, item in board.items.items()
        if k not in board.disabled
        and k not in board.aliases
        and (k == goal or k in board.techs or item.footprint > 0)
        and (universe is None or k in universe)
    ]
    pops = 0
    pq = []
    best_overall = None
    best_by_first = {c: None for c in candidates}
    frontier = {}

    def dominated(state_key, vec):
        return any(all(a <= b for a, b in zip(old, vec, strict=True)) for old in frontier.get(state_key, ()))

    def record(state_key, vec):
        kept = [
            old
            for old in frontier.get(state_key, ())
            if not all(b <= a for a, b in zip(old, vec, strict=True))
        ]
        kept.append(vec)
        frontier[state_key] = kept

    for first in sorted(candidates):
        if not board.ready(first, board.initial, stock):
            continue
        try:
            vec = board.replay([first], stock, goal if first == goal else None)
        except ValueError:
            continue
        w = work(vec)
        if first == goal:
            best_overall = w if best_overall is None else min(best_overall, w)
            best_by_first[first] = w
            continue
        state_key = (board.initial | {first}, first)
        record(state_key, vec)
        heapq.heappush(pq, (w, vec, (first,), board.initial | {first}, first))

    while pq:
        pops += 1
        if pops > budget:
            raise AssertionError(f"enumeration budget exceeded ({budget} states); shrink the universe")
        w, vec, path, done, first = heapq.heappop(pq)
        if best_by_first[first] is not None and w >= best_by_first[first]:
            continue
        rem = tuple(s - v for s, v in zip(stock, vec[:4], strict=True))
        for nxt in allowed:
            if nxt in done or not board.ready(nxt, done, rem):
                continue
            new_path = path + (nxt,)
            try:
                new_vec = board.replay(new_path, stock, goal if nxt == goal else None)
            except ValueError:
                continue
            nw = work(new_vec)
            if nxt == goal:
                best_overall = nw if best_overall is None else min(best_overall, nw)
                if best_by_first[first] is None or nw < best_by_first[first]:
                    best_by_first[first] = nw
                continue
            state_key = (done | {nxt}, first)
            if dominated(state_key, new_vec):
                continue
            record(state_key, new_vec)
            heapq.heappush(pq, (nw, new_vec, new_path, done | {nxt}, first))
    return best_overall, best_by_first


class TechPathsSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mini = mini_rules()
        cls.standard = Rules.load(STANDARD)

    def test_exact_match_against_independent_enumeration_on_small_graph(self):
        checked = 0
        saw_ok = saw_budget = saw_unreachable = saw_dead_choice = False
        stocks = (
            (500, 500, 500, 500),
            (500, 340, 140, 0),
            (500, 260, 120, 200),
            (300, 200, 0, 150),
            (200, 100, 0, 0),
        )
        for civ in ("", "c_alt", "c_dis", "c_no_up", "c_no_age"):
            for buildings in (("tc",), ("tc", "b1"), ("tc", "b2", "bypass_b")):
                board = Board(self.mini, civ, buildings)
                for target in ("u_base", "u_up", "u_peer_up"):
                    task = board.goal(target)
                    for stock in stocks:
                        cands = ranker.proposals(board, task.name, board.initial, stock)
                        solved = task.solve(stock, cands)
                        enum_best, enum_values = brute_force_enumerate(board, task.name, stock, cands)
                        # The prerequisite closure used for large boards must not change any answer.
                        closure = relevant_actions(board, task.name, cands)
                        self.assertEqual(
                            brute_force_enumerate(board, task.name, stock, cands, universe=closure),
                            (enum_best, enum_values),
                        )
                        checked += 1
                        if solved["status"] == "ok":
                            saw_ok = True
                            self.assertEqual(solved["cost"], enum_best)
                            self.assertEqual(solved["values"], enum_values)
                            self.assertEqual(board.replay(solved["path"], stock, task.name), solved["spent"])
                            if any(v is None for v in solved["values"].values()):
                                saw_dead_choice = True
                        else:
                            self.assertIsNone(enum_best)
                            if solved["status"] == "budget":
                                saw_budget = True
                            elif solved["status"] == "unreachable":
                                saw_unreachable = True
        self.assertGreaterEqual(checked, 150)
        self.assertTrue(saw_ok and saw_budget and saw_unreachable and saw_dead_choice)

    def test_disabled_items_and_age_transitions(self):
        # Disabled tech makes upgraded unit unreachable (not budget).
        b_no_up = Board(self.mini, "c_no_up", ("tc",))
        res_up = b_no_up.goal("u_up").solve((999, 999, 999, 999), {})
        self.assertEqual(res_up["status"], "unreachable")

        # Disabled age transition makes age-2 unit unreachable.
        b_no_age = Board(self.mini, "c_no_age", ("tc",))
        res_age = b_no_age.goal("u_base").solve((999, 999, 999, 999), {})
        self.assertEqual(res_age["status"], "unreachable")

        # Disabled alternate producer forces prod_a (which requires b1).
        b_dis = Board(self.mini, "c_dis", ("tc",))
        stock = (500, 500, 500, 500)
        task = b_dis.goal("u_base")
        cands = ranker.proposals(b_dis, task.name, b_dis.initial, stock)
        res = task.solve(stock, cands)
        self.assertEqual(res["status"], "ok")
        self.assertIn("prod_a", res["path"])
        self.assertNotIn("prod_b", res["path"])
        self.assertIn("b1", res["path"])

    def test_upgrades_replacements_and_alternative_producers(self):
        # Alternative producer switches from prod_a (wood-heavy + b1) to prod_b when gold is plentiful and wood is tight.
        b = Board(self.mini, "", ("tc", "b2", "b3"), ("age2",))
        task = b.goal("u_up")
        wood_tight = (500, 120, 300, 0)
        cands = ranker.proposals(b, task.name, b.initial, wood_tight)
        res = task.solve(wood_tight, cands)
        self.assertEqual(res["status"], "ok")
        self.assertIn("prod_b", res["path"])
        self.assertNotIn("prod_a", res["path"])
        self.assertIn("t_up", res["path"])

        # Gold-tight switches back to prod_a + b1.
        gold_tight = (500, 300, 60, 0)
        cands_g = ranker.proposals(b, task.name, b.initial, gold_tight)
        res_g = task.solve(gold_tight, cands_g)
        self.assertEqual(res_g["status"], "ok")
        self.assertIn("prod_a", res_g["path"])
        self.assertIn("b1", res_g["path"])

        # Civilization replacement substitutes alt_b1 for b1 and u_repl for u_base.
        b_alt = Board(self.mini, "c_alt", ("tc",))
        task_alt = b_alt.goal("u_base")
        self.assertEqual(task_alt.name, "u_repl")
        stock = (500, 500, 500, 500)
        cands_alt = ranker.proposals(b_alt, task_alt.name, b_alt.initial, stock)
        res_alt = task_alt.solve(stock, cands_alt)
        self.assertEqual(res_alt["status"], "ok")
        self.assertIn("alt_b1", res_alt["path"])
        self.assertNotIn("b1", res_alt["path"])
        self.assertEqual(res_alt["path"][-1], "u_repl")

    def test_optional_prerequisites_threshold_and_bypass(self):
        b = Board(self.mini, "", ("tc",))
        task = b.goal("u_base")

        # Without stone, must build two threshold buildings (b1 + b2 or b1 + b3).
        no_stone = (500, 400, 200, 0)
        cands_ns = ranker.proposals(b, task.name, b.initial, no_stone)
        res_ns = task.solve(no_stone, cands_ns)
        self.assertEqual(res_ns["status"], "ok")
        self.assertNotIn("bypass_b", res_ns["path"])
        self.assertGreaterEqual(len({"b1", "b2", "b3"} & set(res_ns["path"])), 2)

        # With stone and tight wood, bypass_b satisfies age2 without 2 wood buildings (using prod_b).
        stone_rich_wood_tight = (500, 120, 200, 200)
        cands_st = ranker.proposals(b, task.name, b.initial, stone_rich_wood_tight)
        res_st = task.solve(stone_rich_wood_tight, cands_st)
        self.assertEqual(res_st["status"], "ok")
        self.assertIn("bypass_b", res_st["path"])
        self.assertIn("prod_b", res_st["path"])
        self.assertEqual(set(res_st["path"]) & {"b1", "b2", "b3"}, set())

    def test_counterexample_target_replacing_tech_candidate_has_no_suffix(self):
        """Counterexample: weapons_drill is ready for militia in Age 2, but replaces militia."""
        b = Board(self.standard, "", ("town_center", "barracks", "mill", "lumber_camp"), ("feudal",))
        task = b.goal("militia")
        stock = (5000, 5000, 5000, 5000)
        self.assertTrue(b.ready("weapons_drill", b.initial, stock))
        with self.assertRaises(ValueError):
            b.replay(["weapons_drill", "militia"], stock, "militia")
        solved = task.solve(stock, ["militia", "weapons_drill"])
        self.assertEqual(solved["status"], "ok")
        self.assertEqual(solved["values"]["militia"], solved["cost"])
        self.assertIsNone(solved["values"]["weapons_drill"])

        # Cross-check against independent enumeration. The unrestricted standard universe
        # (every building and research, 5000 of each resource) is exponential: the
        # weapons_drill branch never reaches the goal, so nothing bounds it. Enumerate the
        # raw prerequisite closure instead; its equivalence is checked on the small graph.
        cands = ["militia", "weapons_drill"]
        closure = relevant_actions(b, "militia", cands)
        self.assertIn("weapons_drill", closure)
        self.assertLess(len(closure), len(b.items) // 4)
        enum_best, enum_values = brute_force_enumerate(b, "militia", stock, cands, universe=closure)
        self.assertEqual(solved["cost"], enum_best)
        self.assertEqual(solved["values"], enum_values)

    def test_counterexample_target_replacing_tech_on_small_graph_full_universe(self):
        """Same counterexample on the synthetic graph, enumerated over every action."""
        b = Board(self.mini, "", ("tc", "b1", "b2", "prod_a"), ("age2",))
        task = b.goal("u_base")
        stock = (500, 500, 500, 500)
        self.assertTrue(b.ready("t_up", b.initial, stock))
        with self.assertRaises(ValueError):
            b.replay(["t_up", "u_base"], stock, "u_base")
        solved = task.solve(stock, ["u_base", "t_up"])
        self.assertEqual(solved["status"], "ok")
        self.assertEqual(solved["values"]["u_base"], solved["cost"])
        self.assertIsNone(solved["values"]["t_up"])
        enum_best, enum_values = brute_force_enumerate(b, "u_base", stock, ["u_base", "t_up"])
        self.assertEqual(solved["cost"], enum_best)
        self.assertEqual(solved["values"], enum_values)

    def test_enumeration_budget_fails_loudly_instead_of_hanging(self):
        """The unrestricted standard enumeration must raise within its bound, never stall."""
        b = Board(self.standard, "", ("town_center", "barracks", "mill", "lumber_camp"), ("feudal",))
        with self.assertRaisesRegex(AssertionError, "enumeration budget exceeded"):
            brute_force_enumerate(b, "militia", (5000, 5000, 5000, 5000), ["militia", "weapons_drill"],
                                  budget=2_000)

    def test_counterexample_non_target_mobile_candidate_rejected(self):
        """Counterexample: villager is ready on board, but replay forbids non-target mobile units."""
        b = Board(self.standard, "", ("town_center", "barracks"))
        task = b.goal("militia")
        stock = (500, 500, 500, 500)
        self.assertTrue(b.ready("villager", b.initial, stock))
        with self.assertRaises(ValueError):
            b.replay(["villager", "militia"], stock, "militia")
        with self.assertRaisesRegex(ValueError, "illegal proposal"):
            task.solve(stock, ["militia", "villager"])

    def test_disabled_upgrade_destination_does_not_block_source(self):
        """If u_up is disabled, researching t_up does not alias u_base away."""
        b = Board(self.mini, "c_dis_dst", ("tc", "b1", "b2", "prod_a"), ("age2",))
        task = b.goal("u_base")
        stock = (500, 500, 500, 500)
        solved = task.solve(stock, ["u_base", "t_up"])
        self.assertIsNotNone(solved["values"]["t_up"])
        self.assertEqual(
            work(b.replay(["t_up", "u_base"], stock, "u_base")),
            solved["values"]["t_up"],
        )

    def test_mandatory_conversion_with_disabled_destination_is_supported(self):
        """A required tech that would replace the target only blocks it if the destination exists."""
        rules = Rules.from_dict({
            "schema": "sim.rules.v1",
            "label": "mandatory-conversion",
            "types": {
                "tc": {"hp": 1000, "footprint": 4, "cost": [0, 200, 0, 0], "seconds": 50},
                "u_x": {"hp": 50, "speed": 1, "producer": "tc", "requires": ["t_conv"],
                        "cost": [50, 0, 0, 0], "seconds": 20},
                "u_y": {"hp": 70, "speed": 1, "producer": "tc", "cost": [50, 0, 0, 0], "seconds": 20},
            },
            "techs": {
                "t_conv": {"producer": "tc", "age": 1, "cost": [30, 0, 0, 0], "seconds": 10,
                           "conversions": [["u_x", "u_y"]]},
            },
            "civilizations": {"c_off": {"disabled": ["u_y"]}},
        })
        with self.assertRaisesRegex(Unsupported, "replaces the target"):
            Board(rules, "", ("tc",)).goal("u_x")
        b = Board(rules, "c_off", ("tc",))
        stock = (500, 500, 500, 500)
        solved = b.goal("u_x").solve(stock, ["t_conv"])
        self.assertEqual(solved["status"], "ok")
        self.assertEqual(solved["path"], ["t_conv", "u_x"])
        self.assertEqual(b.replay(["t_conv", "u_x"], stock, "u_x"), solved["spent"])
        enum_best, enum_values = brute_force_enumerate(b, "u_x", stock, ["t_conv"])
        self.assertEqual((solved["cost"], solved["values"]), (enum_best, enum_values))

    def test_unsupported_non_monotone_and_cyclic_graphs(self):
        cost_mod = Rules.from_dict({
            "schema": "sim.rules.v1",
            "label": "cost-mod",
            "types": {
                "tc": {"hp": 1000, "footprint": 4, "cost": [0, 200, 0, 0], "seconds": 50},
                "u": {"hp": 50, "speed": 1, "producer": "tc", "cost": [50, 0, 0, 0], "seconds": 20},
            },
            "techs": {
                "discount": {
                    "producer": "tc",
                    "age": 1,
                    "cost": [10, 0, 0, 0],
                    "seconds": 10,
                    "effects": [{"targets": ["u"], "cost": {"food": 0.5}}],
                },
            },
        })
        b = Board(cost_mod, "", ("tc",))
        task = b.goal("u")
        with self.assertRaises(Unsupported):
            task.solve((500, 500, 500, 500), ["u", "discount"])

        cyclic = Rules.from_dict({
            "schema": "sim.rules.v1",
            "label": "cyclic",
            "types": {
                "tc": {"hp": 1000, "footprint": 4, "cost": [0, 200, 0, 0], "seconds": 50},
                "a": {"hp": 200, "footprint": 2, "requires": ["b"], "cost": [0, 50, 0, 0], "seconds": 10},
                "b": {"hp": 200, "footprint": 2, "requires": ["a"], "cost": [0, 50, 0, 0], "seconds": 10},
                "u": {"hp": 50, "speed": 1, "producer": "a", "cost": [20, 0, 0, 0], "seconds": 10},
            },
        })
        with self.assertRaisesRegex(Unsupported, "cyclic"):
            Board(cyclic, "", ("tc",)).goal("u")

    def test_split_isolation_never_crosses_train_and_held(self):
        profiles = {"standard": self.standard}
        plan = study.config(profiles, smoke=False)
        study.validate_split(profiles, plan)

        # Single upgrade edge crossing splits (militia -> swordsman) must fail.
        bad_upgrade = deepcopy(plan)
        bad_upgrade["lines"] = {
            "train": (("militia",),),
            "held": (("swordsman",),),
        }
        with self.assertRaisesRegex(ValueError, "crosses line groups"):
            study.validate_split(profiles, bad_upgrade)

        # Shared multi-conversion tech (naval_drill converts galley->war_galley and fire_ship->heavy_fire_ship) must stay together.
        bad_shared = deepcopy(plan)
        bad_shared["lines"] = {
            "train": (("galley", "war_galley"),),
            "held": (("fire_ship", "heavy_fire_ship"),),
        }
        with self.assertRaisesRegex(ValueError, "crosses line groups"):
            study.validate_split(profiles, bad_shared)

        # Civilization replacement crossing train and held must fail.
        bad_repl = {
            "lines": {
                "train": (("u_base",),),
                "held": (("u_repl",),),
            }
        }
        with self.assertRaisesRegex(ValueError, "crosses line groups"):
            study.validate_split({"mini": self.mini}, bad_repl)

        # Duplicate target across splits must fail.
        bad_dup = {
            "lines": {
                "train": (("militia",),),
                "held": (("militia",),),
            }
        }
        with self.assertRaisesRegex(ValueError, "duplicate target"):
            study.validate_split(profiles, bad_dup)


if __name__ == "__main__":
    unittest.main()
