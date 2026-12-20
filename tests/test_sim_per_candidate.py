"""Project-only compatibility checks. The copied sim package does not need this ZIP or NumPy."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import unittest
from zipfile import ZipFile

from sim import Grid, Rules, Slot, World
from sim.match import Match, setup
from sim.per import Controller, Seat, bind, for_match, parse
from sim.per.__main__ import arguments, execute
from sim.run import run

ZIP = Path(__file__).resolve().parents[1] / "candidates" / "AOE2_BOT-Commanders-056.zip"
RELEASE = "ecaa67d21be8dd8a112e9639baa7461f925c08357bf8c5d24eb8d65532cffa16"
ROOT = "resources/_common/ai/"
NAMES = ("Control", "Khan", "Pachacuti", "Richard", "Saladin", "SunTzu", "Sundiata")


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sha256(ZIP.read_bytes()).hexdigest() != RELEASE:
            raise ValueError("unexpected candidate ZIP")
        with ZipFile(ZIP) as archive:
            cls.source = {name: archive.read(ROOT + "AB-" + name + ".per") for name in NAMES}
        cls.programs = {name: parse(data) for name, data in cls.source.items()}

    def test_all_released_entries_map_arbitrary_players_and_send_accepted_orders(self):
        cfg = Match(teams=(11, 11, 9), limit_s=80, rotation=2)
        self.assertEqual(len(self.programs["Control"].rules), 756)
        for name, program in self.programs.items():
            with self.subTest(name=name):
                w, _ = setup(cfg, seed=731)
                controller = for_match(program, cfg, 3, humans=(1, 2), numbers={1: 3, 2: 2, 3: 1},
                                       allow_partial=True)
                orders = controller(w.observe(3))
                self.assertEqual([controller.goals[k] for k in (104, 105, 106, 108)], [1, 2, 2, 2])
                self.assertEqual(controller.strategic["sn-target-player-number"], 2)
                self.assertEqual({o.verb for o in orders}, {"train", "build", "gather"})
                self.assertTrue(all(not reason for _, _, reason in w.issue({3: orders})))
                self.assertIn("taunt-detected", controller.coverage.missing_events)
                self.assertIn("flare", controller.coverage.missing_objects)

    def test_actual_costs_delivery_construction_and_training_in_a_short_pass(self):
        cfg = Match(teams=(1, 1, 2), limit_s=160)
        w, _ = setup(cfg, seed=56, trace=True)
        ai = for_match(self.programs["Control"], cfg, 3, allow_partial=True)
        row = run(w, {3: ai}, interval=cfg.interval, until=120)["players"]["3"]
        self.assertGreaterEqual(row["built"].get("house", 0), 1)
        self.assertGreaterEqual(row["produced"].get("villager", 0), 1)
        self.assertGreaterEqual(row["totals"]["spent"][0], 50)
        self.assertGreaterEqual(row["totals"]["spent"][1], 25)
        self.assertGreater(sum(row["totals"]["delivered"]), 0)
        self.assertTrue(any(e["event"] == "accepted" and e["verb"] == "gather" for e in w.events))
        self.assertFalse(any(e["event"] == "rejected" for e in w.events))

    def test_standard_profile_and_verified_local_archive_entry(self):
        path = ZIP.parents[1] / "sim" / "standard.json"
        rules = Rules.load(path)
        for name, program in self.programs.items():
            with self.subTest(name=name):
                _, report = bind(program, rules)
                self.assertEqual(report.missing_objects, ("flare",))
                self.assertTrue(report.partial)
        line = ["--seat", f"3={ZIP}!{ROOT}AB-Control.per", "--archive-sha256", RELEASE,
                "--teams", "1,1,2", "--humans", "1,2", "--rules", str(path), "--seed", "56",
                "--seconds", "120", "--allow-partial"]
        row = execute(arguments().parse_args(line))["seats"]["3"]
        self.assertEqual(row["source_sha256"], self.programs["Control"].digest)
        self.assertFalse(row["rejected"])
        self.assertEqual(set(row["accepted"]), {"build", "train", "gather"})
        self.assertGreater(row["summary"]["built"].get("lumber_camp", 0), 0)
        self.assertGreater(row["summary"]["produced"].get("villager", 0), 0)

    def test_patrol_and_attack_now_use_distinct_observations(self):
        grid = Grid.plain(50, 30)
        for visible in (True, False):
            w = World(grid, [Slot(4, age=3), Slot(17, age=3)])
            w.spawn(4, "town_center", (8, 10))
            for i in range(12):
                w.spawn(4, "knight", (16 + i % 4, 10 + i // 4))
            w.spawn(17, "villager", (22 if visible else 39, 10))
            seat = Seat(4, grid.rows, {4: (8, 10), 17: (40, 10)}, numbers={1: 4, 2: 17})
            bot = Controller(self.programs["Control"], seat, allow_partial=True)
            orders = bot(w.observe(4))
            self.assertEqual(bot.goals[151], 1 if visible else 3)
            self.assertEqual({o.verb for o in orders}, {"assault"})
            self.assertEqual({o.point for o in orders}, {(22, 10) if visible else (40, 10)})
            self.assertTrue(all(not reason for _, _, reason in w.issue({4: orders})))

    @unittest.skipUnless(find_spec("numpy") is not None, "legacy fixture comparison requires project NumPy")
    def test_registers_agree_with_independent_legacy_vm_on_fixed_observations(self):
        import numpy as np
        from tools.per_vm import Machine, Reader

        grid = Grid.plain(48, 24)
        w = World(grid, [Slot(3, 8, cap=100), Slot(5, 8), Slot(7, 9)], hz=2)
        w.spawn(3, "town_center", (8, 8))
        w.spawn(3, "villager", (10.5, 8.5))
        w.spawn(3, "scout", (10.5, 10.5))
        seat = Seat(3, grid.rows, {3: (8, 8), 5: (24, 8), 7: (39, 8)}, cap=100)
        ai = Controller(self.programs["Control"], seat, allow_partial=True)
        legacy = Machine(Reader(self.source["Control"].decode("ascii")), 1)
        active = np.zeros((1, 9), dtype=bool)
        active[0, [3, 5, 7]] = True
        stance = np.zeros((1, 9), dtype=int)
        stance[0, [3, 5, 7]] = (2, 2, 1)
        inputs = {
            ("player-number",): np.array([3]), ("player-in-game",): active,
            ("stance-toward",): stance, ("players-stance",): stance, ("player-computer",): active,
            ("home-xy",): np.array([[8, 8]]), ("unit-type-count", "villager"): 1,
            ("unit-type-count-total", "villager"): 1, ("building-type-count", "town-center"): 1,
            ("building-type-count-total", "town-center"): 1, ("population-headroom",): 98,
            ("housing-headroom",): 3, ("military-population",): 1,
        }
        for second in (0, 3, 15, 16, 31):
            w.advance(until=second)
            self.assertFalse(ai(w.observe(3)))
            inputs["game-time",] = second
            legacy.scan(inputs)
            for scalar, batch in ((ai.goals, legacy.goals), (ai.strategic, legacy.sns)):
                for key in scalar.keys() | batch.keys():
                    self.assertEqual(scalar.get(key, 0), int(batch[key][0]), (second, key))
