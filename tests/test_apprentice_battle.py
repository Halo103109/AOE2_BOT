import unittest
from unittest.mock import patch

from training.apprentice import battle, battle_set, doctrine, siege
from training.apprentice.dataset import digest
from training.apprentice.split_check import audit


class LocalControl(unittest.TestCase):
    def test_actor_bounds_and_types(self):
        for args in [("army", 99, 0), ("siege", True, 0), ("siege", -1, 0),
                     ("cavalry", 0, False), ("naval", 3, 4), ("naval", 2, 0, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                battle.prepare(*args)
        for args in [(1, True), (1, 0.0), (1, 0, None), (-1,)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                siege.make(*args)

    def test_no_implicit_demonstrator(self):
        def independent(topic, x, legal):
            x.clear()
            legal.clear()
            return "guard"

        with patch.object(doctrine, "advise", side_effect=AssertionError):
            trace = []
            rows, report = battle.play("cavalry", 202, 2, independent, trace=trace)
        self.assertEqual(rows, [])
        self.assertEqual(len(trace), len(report["decisions"]))
        self.assertEqual(report["issued"], 1)
        for state in trace:
            self.assertEqual(set(state), {"topic", "group", "x", "legal"})
            self.assertTrue(state["x"])
            self.assertIn("guard", state["legal"])
        for output in ("wrong", [], 0, None):
            with self.assertRaises(ValueError):
                battle.play("siege", 200, 0, lambda *args: output)

    def test_first_observation_and_all_orders_are_local(self):
        choices = set()
        for topic in battle.TOPICS:
            for i in range(200, 206):
                for variant in range(4):
                    w, seat, actor, home = battle.prepare(topic, i, variant)
                    view = w.observe(seat)
                    x, orders = doctrine.observe(view, actor, w.rules, home, (w.grid.width, w.grid.height))
                    visible = {c.id for c in view.visible if c.owner not in (*view.allies, seat)}
                    choices.update(orders)
                    self.assertTrue(all(type(v) is int for v in x.values()))
                    self.assertEqual(len(set(orders.values())), len(orders))
                    self.assertEqual((x, list(orders), doctrine.advise(topic, x, list(orders))),
                                     battle_set.opening(topic, i, variant, True))
                    for name, order in orders.items():
                        if name == "keep":
                            self.assertIsNone(order)
                            continue
                        if order.verb == "attack":
                            self.assertIn(order.target, visible)
                        copy = w.fork()
                        self.assertEqual(copy.issue({seat: [order]})[0][2], "")
                        copy.step()
        self.assertTrue({"attack_second_worker", "flank", "attack_production"} <= choices)

    def test_unseen_defenders_and_hidden_crew(self):
        # Different crews at the same TC must not change the opening.
        for i in (202, 207, 212):
            self.assertEqual(battle_set.opening("cavalry", i, 0, False),
                             battle_set.opening("cavalry", i, 1, False))

    def test_accounting_and_replay(self):
        for topic in battle.TOPICS:
            args = (topic, 204, 2, battle.blind)
            a, rep = battle.play(*args, demonstrate=True)
            self.assertEqual((a, rep), battle.play(*args, demonstrate=True))
            k = rep["outcome"]
            w, _, actor, _ = battle.prepare(*args[:3])
            self.assertAlmostEqual(k["hp"] + k["received"], w.units[actor].hp)
            self.assertEqual(k["dealt"], sum(k[field] for field in
                             ("worker", "military", "defense", "production", "market", "other_building", "other")))
            self.assertEqual(k["never_fired"], int(k["fired"] == 0))
            self.assertEqual(rep["features_sha256"], digest(a))
            self.assertEqual(rep["commands_sha256"], digest(rep["decisions"]))
            self.assertTrue(all(row["label"] in row["legal"] for row in a))
            self.assertTrue(rep["issued"] <= len(a))
            self.assertEqual([d[0] for d in rep["decisions"]],
                             [w.hz*battle.PERIOD_S*i for i in range(len(a))])

    def test_controlled_tactics(self):
        for args in [("naval", 201, 1), ("siege", 206, 0), ("cavalry", 202, 2)]:
            x, legal, decision = battle_set.opening(*args, False)
            self.assertIn(decision, legal)
            if args[0] == "siege":
                self.assertIsNotNone(battle.decoy(args[1]))
                self.assertEqual(decision, "attack_production")
            else:
                self.assertLessEqual(x["defense_fire_margin_ct"], 0)
                self.assertEqual(decision, "withdraw")
        with self.assertRaises(ValueError):
            doctrine.advise("army", {}, [])
        with self.assertRaises(ValueError):
            doctrine.advise("siege", {}, ["guard"])


class Collection(unittest.TestCase):
    def test_frozen_shapes_and_balance(self):
        pilot, study = map(battle_set.design, ("pilot", "study"))
        self.assertEqual((len(pilot), len(study)), (60, 420))
        self.assertEqual(len({g["group"] for g in pilot+study}), 480)
        self.assertEqual(len({k for g in pilot+study for k in g["shapes"]}), 1440)
        self.assertTrue(all(g["index"] >= 2100 for g in pilot+study))
        self.assertTrue(all(g["index"] > 8400 for g in study))
        self.assertEqual(battle_set.geometry(2634)[2], battle_set.geometry(2694)[2])
        self.assertEqual(battle_set.geometry(2460)[2], battle_set.geometry(2292)[2])
        self.assertEqual(battle_set.design("study"), study)
        for split, n in zip(("train", "validation", "final"), (300, 60, 60)):
            ids = [g["index"] for g in study if g["split"] == split]
            self.assertEqual(len(ids), n)
            for period in (3, 4, 5):
                for offset in range(period):
                    self.assertEqual(sum(i % period == offset for i in ids), n // period)
        with self.assertRaises(ValueError):
            battle_set.design("fake")

    def test_decision_reconstruction(self):
        spec = battle_set.design("pilot")[0]
        parts = battle_set.generate(spec)
        episodes = {}
        first = {}
        for item in parts:
            row, e = item["row"], item["evidence"]
            key = row["topic"], e["variant"]
            self.assertEqual(row["group"], spec["group"])
            self.assertIsNone(e["failure"])
            episodes.setdefault(key, []).append(row)
            if "episode" in e:
                self.assertNotIn(key, first)
                first[key] = e
        self.assertEqual(len(first), 12)
        for key, rows in episodes.items():
            ev = first[key]
            self.assertEqual(len(set(map(digest, rows))), len(rows))
            self.assertEqual(digest([rows[i] for i in ev["sequence"]]), ev["episode"]["features_sha256"])
        check = audit({"train": [part["row"] for part in parts], "validation": [], "final": []}, strict=True)
        self.assertTrue(check["ok"])

    def test_mirror_disagreement_blocks_publication(self):
        spec = battle_set.design("pilot")[1]
        with patch.object(battle_set, "opening", return_value=({}, [], "keep")):
            with self.assertRaisesRegex(ValueError, "reflection"):
                battle_set.generate(spec)
