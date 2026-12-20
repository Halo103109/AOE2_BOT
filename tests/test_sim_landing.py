"""No installed game, GPU or third-party scripts required."""
from collections import defaultdict
import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules
from tools.sim_landing import HZ, PLAN, Layout, _orders, branch, controllers, fleet_setup, layouts
from tools.sim_landing_report import DATA, save, stats, verify_trace


class NavalControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()
        cls.landing = Layout("landing", PLAN["pilot"][0], "east", wave="feint", support=True)
        cls.shore = Layout("shore", PLAN["pilot"][0], "east", "offshore")
        cls.convoy = fleet_setup(cls.landing, cls.rules)

    def test_formation_cost_and_real_boarding(self):
        w = self.convoy
        attacker, _ = self.landing.slots
        self.assertEqual(w.counts["queued"], 7)
        self.assertEqual(w.counts["trained"], 7)
        self.assertEqual(w.counts["boarded"], 5)
        carriers = [u for u in w.observe(attacker).own if u.kind == "transport"]
        self.assertEqual([u.capacity_used for u in carriers], [1, 4])
        cost = sum(sum(self.rules.types[k].cost)*n for k, n in (("scout", 1), ("knight", 4), ("transport", 2)))
        self.assertEqual(cost, sum(w.players[attacker].totals["spent"]))
        self.assertFalse(w.counts["unloaded"])

    def test_first_wave_cannot_reveal_future_sailing_plan(self):
        other = replace(self.landing, wave="rapid")
        original = self.convoy.checksum()
        self.assertEqual(original, fleet_setup(other, self.rules).checksum())
        records = []
        feint = branch(self.convoy, self.landing, "intercept", trace=records.append)
        raid = branch(self.convoy, other, "intercept", trace=records.append)
        end = self.convoy.tick + PLAN["landing"]["departure_s"]["rapid"] * HZ
        before = [[e for e in row["events"] if e["tick"] < end] for row in records]
        self.assertEqual(before[0], before[1])
        self.assertEqual((feint["unloaded"], raid["unloaded"]), (1, 5))
        self.assertLess(feint["landed_s"], PLAN["landing"]["departure_s"]["rapid"])
        self.assertEqual(self.convoy.checksum(), original)

    def test_feint_cost_depends_on_actual_fire_support(self):
        chase = branch(self.convoy, self.landing, "chase")
        intercept = branch(self.convoy, self.landing, "intercept")
        self.assertGreater(chase["defenders_exposed"], 0)
        self.assertGreater(chase["naval_damage_to_pikes"], intercept["naval_damage_to_pikes"])
        self.assertEqual(intercept["fire_support_hits"], 0)
        none = replace(self.landing, support=False)
        bare = branch(fleet_setup(none, self.rules), none, "chase")
        self.assertEqual(bare["naval_damage_to_pikes"], 0)
        self.assertIsNone(bare["second_landing_s"])

    def test_unopposed_second_wave_and_cost_of_stopping_mid_route(self):
        direct = replace(self.landing, wave="delayed", support=False)
        pause = replace(direct, wave="rally")
        snap = fleet_setup(direct, self.rules)
        ignored = branch(snap, direct, "ignore")
        self.assertEqual(ignored["second_landed"], 4)
        self.assertGreater(ignored["leaked"], 0)
        self.assertGreater(ignored["base_hp_lost"], 0)
        sunk = branch(snap, pause, "block")
        self.assertGreater(sunk["ship_hits"], 0)
        self.assertEqual(sunk["transport_losses"], 1)
        self.assertEqual(sunk["carrier_lost"], 4)
        self.assertEqual(sunk["second_landed"], 0)
        self.assertEqual(sunk["unloaded"] + sunk["carrier_lost"], sunk["boarded"])

    def test_visibility_and_real_transfer_cost(self):
        w = fleet_setup(self.shore, self.rules)
        hold = branch(w, self.shore, "hold")
        move = branch(w, self.shore, "transfer")
        self.assertTrue(hold["main_down"])
        self.assertIsNone(hold["sight_s"])
        self.assertGreaterEqual(hold["alert_s"], hold["first_hit_s"])
        self.assertEqual(move["new_wood"], self.rules.types["barracks"].cost[1])
        self.assertGreater(move["first_inland_s"], move["rebuild_s"])
        self.assertLess(move["no_queue_s"], hold["no_queue_s"])
        spotted = replace(self.shore, scout=True)
        known = branch(fleet_setup(spotted, self.rules), spotted, "hold")
        self.assertLess(known["sight_s"], known["first_shot_s"])

    def test_already_safe_or_already_built(self):
        reserve = replace(self.shore, posture="reserve", scout=True)
        moved = branch(fleet_setup(reserve, self.rules), reserve, "transfer")
        self.assertEqual(moved["new_wood"], 0)
        self.assertEqual(moved["reserve_wood"], self.rules.types["barracks"].cost[1])
        inland = replace(self.shore, posture="inland", scout=True)
        safe = branch(fleet_setup(inland, self.rules), inland, "transfer")
        self.assertEqual(safe["main_hp_lost"], 0)
        self.assertIsNone(safe["first_hit_s"])
        self.assertGreater(safe["new_wood"], 0)

    def test_no_invisible_target_or_alarm_from_referee(self):
        case = self.landing
        _, defense = controllers(self.convoy, case, "block")
        v = self.convoy.observe(case.slots[1])
        empty = replace(v, visible=(), memory=v.visible + v.memory)
        self.assertFalse(_orders(defense, empty))
        self.assertIsNone(defense.alarm)
        soldier = next(u.id for u in v.own if u.kind == "pikeman")
        self.assertRaises(ValueError, _orders, lambda _: (Order(soldier, "attack", 998),), empty)

    def test_referee_integrity_and_prevent_overwrite(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = b'{"events":[]}\n'
            digest = sha256(data).hexdigest()
            report = json.dumps(dict(referee_jsonl=dict(records=1, sha256=digest)))
            path = root / "events.jsonl.gz"
            path.write_bytes(gzip.compress(data))
            verify_trace(path, report)
            path.write_bytes(gzip.compress(data + data))
            self.assertRaises(ValueError, verify_trace, path, report)
            save(root, {"report.json": report}, False)
            self.assertRaises(ValueError, save, root, {"report.json": "changed"}, False)
            save(root, {"report.json": report}, True)
        self.assertRaises(ValueError, stats, "landing", [])

    def test_panel_integrity_without_local_assets(self):
        self.assertFalse(set(PLAN["pilot"]) & set(PLAN["panel"]))
        for version in ("reference-v1", "imperial-v1"):
            base = DATA/version
            report = json.loads((base/"report.json").read_text(encoding="utf8"))
            self.assertEqual(report["kernel_commit"], PLAN["kernel_commit"])
            self.assertEqual(report["kernel_sha256"], PLAN["kernel_sha256"])
            self.assertEqual(report["referee_jsonl"]["records"], 640)
            for stage in ("shore", "landing"):
                text = (base/(stage+".csv")).read_text(encoding="utf8")
                self.assertEqual(sha256(text.encode()).hexdigest(), report[stage]["sha256"])
                blocks = defaultdict(list)
                for row in csv.DictReader(text.splitlines()):
                    blocks[tuple(row[key] for key in Layout.__dataclass_fields__)].append(row)
                expected = {tuple(str(v) for v in vars(t).values()) for t in layouts(stage, "panel")}
                self.assertEqual(set(blocks), expected)
                for block in blocks.values():
                    self.assertEqual(len({row["snapshot"] for row in block}), 1)
                    self.assertEqual([row["arm"] for row in block], PLAN[stage]["arms"])


if __name__ == "__main__":
    unittest.main()
