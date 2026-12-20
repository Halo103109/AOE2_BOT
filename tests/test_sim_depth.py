"""Checks of preconditions, analytic vs actual fire, and treatment matching."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json

from sim import Rules
from tools import sim_depth as lab, sim_depth_review as review
from sim.match import openings


class DepthTests(unittest.TestCase):
    def test_geography_from_templates_preserves_supply_and_visibility_is_separate(self):
        plan = lab.protocol()
        info = lab.geography(plan, Rules.load())
        self.assertEqual(set(info["paired_starts"]), set(map(str, plan["seeds"])))
        self.assertEqual(len(set(info["paired_starts"].values())), len(plan["seeds"]))
        shapes = info["geometry"]
        self.assertEqual(shapes["broad"]["water_tiles"], shapes["inland"]["water_tiles"])
        for key in ("small", "broad"):
            self.assertGreater(shapes[key]["guns"]["cannon_galleon"]["firing_tiles"], 0)
        for gun in shapes["inland"]["guns"].values():
            self.assertTrue(gun["unreachable_even_between_centers"])
            self.assertEqual(gun["firing_tiles"], 0)

    def test_deaths_and_damage_are_separate_and_counted_for_the_victim(self):
        raw = dict(
            events=[
                dict(event="spawn", actor=2, owner=1, kind_name="town_center", tick=0),
                dict(event="spawn", actor=7, owner=1, kind_name="villager", tick=1),
                dict(event="spawn", actor=4, owner=2, kind_name="galley", tick=0),
                dict(event="damage", actor=4, target=2, damage=3, weapon="galley", tick=8),
                dict(event="damage", actor=4, target=2, damage=4, weapon="galley", tick=11),
                dict(
                    event="death",
                    actor=2,
                    owner=1,
                    kind_name="town_center",
                    source=4,
                    reason="combat",
                    tick=11,
                ),
                dict(
                    event="death",
                    actor=7,
                    owner=1,
                    kind_name="villager",
                    source=4,
                    reason="carrier_lost",
                    tick=13,
                ),
            ],
            clock=dict(hz=2),
            outcome=dict(players={"1": {"produced": {}}}),
            metric=dict(
                seats={
                    "1": dict(
                        docks=0,
                        deaths=2,
                        workers=0,
                        landed=0,
                        drowned=1,
                        landed_damage=0,
                        observation={"known_industry": 0, "known_ports": 0},
                        first_landing_s=None,
                    )
                }
            ),
        )
        r = lab.losses(raw, Rules.load(), openings())["1"]
        self.assertEqual(r["original_base_lost"], dict(time_s=5.5, cause="galley"))
        self.assertEqual(r["first_hit_from_ship_s"], 4)
        self.assertEqual(r["damage_received"]["town_center"], {"galley": 7})
        self.assertEqual(r["deaths_by_cause"], {"galley": 1, "carrier_lost": 1})
        raw["events"].pop()
        self.assertRaisesRegex(ValueError, "death", lab.losses, raw, Rules.load(), openings())

    def test_missing_extra_and_shifted_pairs(self):
        plan = lab.protocol()
        rows = []
        for c in lab.cases(plan):
            for mirror in (False, True):
                rows.append(
                    dict(
                        case=c["case"],
                        mirror=mirror,
                        ferry=c["ferry"],
                        layout=c["layout"],
                        seed=c["seed"],
                        seats={str(k): dict(landed=0, drowned=0) for k in (1, 2)},
                        status="timeout",
                        winners=[],
                        events="a",
                    )
                )
        self.assertTrue(all(not v for v in lab.pairs(rows, plan).values()))
        self.assertRaises(ValueError, lab.pairs, rows[1:], plan)
        self.assertRaises(ValueError, lab.pairs, rows + rows[:1], plan)
        rows[0]["events"] = "b"
        self.assertEqual(lab.pairs(rows, plan)[rows[0]["case"]], ["events"])
        rows[0]["seed"] += 1
        self.assertRaises(ValueError, lab.pairs, rows, plan)

    def test_prior_failures_are_preserved(self):
        for name in ("reference", "castle"):
            doc = json.loads(lab.PROTOCOL.with_name(f"depth-{name}-v1.json").read_bytes())
            expected = set() if name == "reference" else {"82203-inland-f0", "82203-inland-f1"}
            recomputed = lab.pairs(doc["rows"], lab.protocol())
            self.assertEqual(set(recomputed), set(doc["mirror_differences"]))
            for case, changes in recomputed.items():
                self.assertCountEqual(changes, doc["mirror_differences"][case])
            self.assertEqual({k for k, v in doc["mirror_differences"].items() if v}, expected)
            self.assertFalse(doc["training_eligible"])
            self.assertEqual(doc["native_trials"], 0)

    def test_new_physical_panel_and_changed_endings(self):
        results = review.run()
        for data in results.values():
            self.assertEqual(data["after_mirrors"], 12)
            group = data["layouts"]["inland"]
            self.assertEqual(group["vessel_damage_base"], 0)
            self.assertGreater(group["vessel_damage_worker"], 0)
            self.assertEqual(group["seats_finishing_port"], group["seats"])
            self.assertGreater(group["landed"], 0)
        self.assertEqual(sum(len(r["changed_endings"]) for r in results.values()), 2)
        left, right = [review.selected("castle", v) for v in (1, 2)]
        right["rules"] = "different"
        self.assertRaises(ValueError, review.inspect, left, right)

    def test_locked_runner_detects_changes_without_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "test.txt"
            dst = root / "experiment"
            src.write_bytes(b"test\r\n")
            lock = lab.study.begin(root, [src], dst, False)
            self.assertRaises(FileExistsError, lab.study.begin, root, [src], dst, False)
            self.assertEqual(lock, lab.study.begin(root, [src], dst, True))
            src.write_bytes(b"changed\n")
            self.assertRaises(ValueError, lab.study.finish, root, [src], lock, dst, {}, False)
            self.assertRaises(ValueError, lab.study.begin, root, [src], dst, True)
            self.assertEqual((dst / "runner/test.txt").read_bytes(), b"test\n")
