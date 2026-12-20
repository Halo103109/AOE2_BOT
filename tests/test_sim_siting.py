"""Independent checks for construction attribution and matched continuations."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Grid, Order, Rules, Slot, World
from sim.match import Match, openings, play
from sim.model import Contact
from sim.rules import digest
from sim.settlement import Governor
from tools.sim_siting import branch, dispatch, inspect, panel, simulate


def fixture(hidden=False):
    grid = Grid.plain(40, 32)
    w = World(grid, [Slot(2, stock={"wood": 25}), Slot(9, stock={"wood": 25})], hz=2)
    worker = w.spawn(2, "villager", (9.25, 13.5))
    if hidden:
        w.spawn(9, "stable", (14.5, 14.5))
    order = Order(worker, "build", point=(13, 14), item="house")
    return w, order


class SitingDiagnostics(unittest.TestCase):
    def test_same_batch_race_is_separate_from_hidden_blockers(self):
        w, order = fixture()
        other = w.spawn(9, "villager", (15.5, 13.5))
        orders = {9: lambda v: [replace(order, actor=other)], 2: lambda v: [order]}
        rows = {r["owner"]: r for r in dispatch(w, orders)}
        self.assertEqual(rows[2]["reason"], "")
        self.assertEqual(rows[9]["cause"], "same_batch")
        self.assertEqual(rows[9]["blockers"], [])
        self.assertEqual([w.players[k].stock[1] for k in (2, 9)], [0, 25])

    def test_hidden_center_and_multiple_obstacles_do_not_change_views(self):
        free, order = fixture()
        w, _ = fixture(hidden=True)
        self.assertEqual(free.observe(2), w.observe(2))
        row, = dispatch(w, {2: lambda v: [order]})
        self.assertEqual(row["cause"], "unseen")
        self.assertEqual(row["blockers"][0]["kind"], "stable")
        self.assertEqual(w.players[2].stock[1], 25)
        w.spawn(2, "scout", (15.5, 17.5))
        self.assertEqual(inspect(w, w.observe(2), order)["blockers"][0]["cause"], "visible")
        w.spawn(2, "villager", (12.5, 14.5))
        row, = dispatch(w, {2: lambda v: [order]})
        self.assertEqual(row["cause"], "own")
        self.assertEqual(len(row["blockers"]), 2)

    def test_confirmed_memory_requires_old_position_to_intersect(self):
        w, order = fixture(hidden=True)
        scout = w.spawn(2, "scout", (15.5, 17.5))
        self.assertEqual(len(w.observe(2).visible), 1)
        w.advance({2: [Order(scout, "move", point=(2.5, 26.5))]}, until=14)
        view = w.observe(2)
        self.assertEqual(len(view.memory), 1)
        row = inspect(w, view, order)
        self.assertEqual(row["blockers"][0]["cause"], "structure_memory")
        other = replace(view, memory=(replace(view.memory[0], pos=(29.5, 24.5)),))
        self.assertEqual(inspect(w, other, order)["blockers"][0]["cause"], "unseen")

    def test_known_resource_and_potential_fire_have_different_meaning(self):
        w, order = fixture()
        w.resource("wood", (12.5, 14.5), 200)
        castle = Contact(17, 9, "castle", (22, 14), 3000, 0, True)
        view = replace(w.observe(2), memory=(castle,))
        info = inspect(w, view, order)
        self.assertEqual(info["blockers"][0]["cause"], "known_resource")
        self.assertEqual(info["fire"][0]["kind"], "castle")
        self.assertFalse(inspect(w, replace(view, allies=(2, 9)), order)["fire"])

    def test_reference_variant_matches_standard_match_and_events(self):
        cfg, rules = Match(limit_s=30), Rules.load()
        book = openings()
        book.pop("siting", None)
        normal = play(cfg, seed=9, rules=rules, book=book, trace=True)
        diagnostic, entries, _ = simulate(cfg, 9, rules, False, "baseline")
        self.assertEqual(normal, diagnostic)
        self.assertTrue(entries)

    def test_local_control_branch_preserves_parent_and_trace(self):
        w, order = fixture(hidden=True)
        bot = Governor(w.grid.rows, w.rules, dict(openings(), siting={}), "balanced",
                       (13, 14), [(20, 20)], 100)
        start = w.checksum()
        entry = inspect(w, w.observe(2), order)
        metrics, records = branch(w, {2: bot}, entry, "baseline", 3, 12)
        self.assertEqual(w.checksum(), start)
        self.assertEqual(metrics["blocked"], 4)
        self.assertEqual(metrics["paid_wood"], 0)
        index = len(w.events)
        for t in (3, 6, 9, 12):
            dispatch(w, {2: bot})
            w.advance(until=t)
        self.assertEqual(metrics["trace_sha256"], digest(w.events[index:]))
        self.assertEqual(records["trace"], w.events[index:])

    def test_reject_incomplete_or_duplicate_comparisons(self):
        with TemporaryDirectory() as root:
            p = Path(root)/"out"
            self.assertRaises(ValueError, panel, p, arms=["baseline", "baseline"])
            self.assertRaises(ValueError, panel, p, seats=[3])
            self.assertRaises(ValueError, panel, p, window=30, switches=["memory"])
            self.assertRaises(ValueError, panel, p, window=0, switches=["baseline"])
            self.assertFalse(p.exists())

    def test_archived_evidence_retains_overlap_and_common_endpoints(self):
        folder = Path(__file__).resolve().parents[1]/"experiments/siting"
        matched, repeat = [json.loads((folder/(name+"-v1.json")).read_bytes())
                           for name in ("matched", "repeat")]
        self.assertEqual(matched["rules"], repeat["rules"])
        self.assertEqual(len(matched["pairs"]), 14)
        self.assertEqual(len(repeat["pairs"]), 12)
        baseline = [v for k, v in matched["pairs"].items() if k.endswith("-baseline")]
        self.assertEqual(sum(r["occupied"] for r in baseline), 14)
        self.assertEqual(sum(len(r["branches"]) for r in baseline), 6)
        self.assertTrue(any(len(a["blockers"]) > 1 for r in baseline for a in r["blockers"]))
        for p in baseline:
            for site in p["branches"]:
                self.assertEqual(set(site["variants"]), set(matched["switches"]))
                self.assertEqual(site["variants"]["baseline"]["initial"], "occupied")
        for tag, row in repeat["pairs"].items():
            group = tag.rsplit("-", 1)[0]
            common = min(v["time"] for k, v in repeat["pairs"].items() if k.startswith(group+"-"))
            self.assertEqual(row["common"]["end"], common)
            for key, totals in row["players"].items():
                partial = row["common"]["players"][key]
                self.assertLessEqual(partial["worker_deaths"], totals["worker_deaths"])
                self.assertTrue(all(a <= b for a, b in zip(partial["delivered"], totals["delivered"])))
