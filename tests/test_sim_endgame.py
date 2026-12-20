"""Audit harness controls, independent of the optional experimental controller."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Grid, Rules, Slot, World
from sim.match import Match, openings, play
from sim.rules import digest
from sim.run import run
from tools import sim_endgame as eg


def final_worker(*, building=None, foundation=False, destroyed=False):
    rules = Rules.load()
    world = World(Grid.plain(48, 28), [Slot(3), Slot(9)], rules=rules, limit_s=5,
                  victory="conquest", hz=2, trace=True)
    world.spawn(3, "villager", (10, 15))
    world.spawn(9, "villager", (40, 15))
    if building:
        pos = (16.5, 15.5) if rules.types[building].footprint % 2 else (16, 15)
        key = world.spawn(3, building, pos, foundation=foundation)
        if destroyed:
            world.kill(world.units[key], 0)
    d = run(world)
    d.update(trace=world.events, config=dict(hz=2, interval=1), openings="test", reverse=False)
    for p in d["players"].values():
        p["strategy"] = "control"
    return d, rules


class DiagnosticControls(unittest.TestCase):
    def test_last_worker_depends_on_finished_producers_not_houses(self):
        for kind, unfinished, gone, expected in (
            (None, False, False, True), ("house", False, False, True),
            ("barracks", False, False, False), ("workshop", True, False, True),
            ("town_center", False, True, True),
        ):
            with self.subTest(kind=kind):
                d, r = final_worker(building=kind, foundation=unfinished, destroyed=gone)
                row = eg.diagnose(d, r)
                self.assertEqual(row["players"]["3"]["last_worker_only"], expected)
                self.assertTrue(row["players"]["9"]["last_worker_only"])
                self.assertIsNone(row["players"]["3"]["tail"]["view"])
                self.assertIsNone(row["last_damage_gap_s"])

    def test_refuse_incomplete_or_contradictory_reports(self):
        d, r = final_worker()
        for changed in (dict(trace=d["trace"][:-1]), dict(winners=[3]), dict(fingerprint="other"),
                        dict(tick=d["tick"]+1), dict(status="win")):
            with self.assertRaises(ValueError):
                eg.diagnose(dict(d, **changed), r)

    def test_target_change_excludes_dead_previous_target_and_fired_order(self):
        def aim(unit):
            return dict(event="accepted", actor=3, verb="attack", target=unit)

        events = [aim(7), aim(7), aim(8), dict(event="fire", actor=3), aim(7),
                  dict(event="death", actor=7), aim(8),
                  dict(event="accepted", actor=3, verb="guard"), aim(9)]
        self.assertEqual(eg.target_changes(events),
                         dict(attack_orders=6, same_before_fire=1, changed_before_fire=1))

    def test_observation_wrapper_leaves_public_match_unchanged(self):
        rules = Rules.load()
        cfg = Match(teams=(2, 7, 7), terrain="coast", limit_s=34)
        data = eg.trial(cfg, 843191, False, rules, openings(), 12)
        original = play(cfg, rules=rules, seed=843191, trace=True)
        self.assertEqual(data["report"], original)
        row = eg.diagnose(original, rules, views=data["views"], seconds=12)
        view = row["players"]["1"]["tail"]["view"]
        self.assertEqual(view["decisions"], 4)
        self.assertEqual(view["saw_enemy"], 0)
        self.assertEqual(view["knew_producer"], 0)

    def test_no_hidden_information_from_distant_buildings(self):
        rules = Rules.load()
        cfg = Match(limit_s=9)
        w, bots = eg.setup(cfg, seed=843192, rules=rules)
        snapshots = []
        record = eg.observer(bots[1], snapshots, openings())
        before = record(w.observe(1))
        w.spawn(2, "barracks", (52.5, 8.5))
        after = record(w.observe(1))
        self.assertEqual(before, after)
        self.assertEqual(snapshots[0], snapshots[1])
        self.assertFalse(snapshots[1]["known_land_producer"])

    def test_protocol_rejects_stale_arms_settings_and_missing_observations(self):
        plan = eg.read(eg.PROTOCOL)
        cfg = Match(limit_s=10)
        rules = Rules.load()
        data = eg.trial(cfg, 843193, False, rules, openings(), plan["tail_s"])
        data.update(protocol=digest(plan), source_policy=plan["policies"]["base"],
                    arm="base", profile="reference")

        def check(d):
            eg.validate(d, plan, "base", "reference", cfg, 843193, False)

        check(data)
        for changed in (dict(arm="reserve"), dict(protocol="old"), dict(source_policy="x"),
                        dict(profile="castle"), dict(views={}),
                        dict(report=dict(data["report"], reverse=True))):
            with self.assertRaises(ValueError):
                check(dict(data, **changed))
        data["views"]["1"].pop()
        with self.assertRaises(ValueError):
            check(data)
        hashes = dict(plan["simulation_files"], **{"settlement.py": plan["policies"]["base"]})
        with patch.object(eg, "source_hashes", return_value=hashes):
            with self.assertRaises(ValueError):
                eg.settings(plan, "reserve")

    def test_immutable_compressed_output_and_logical_verification(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "episode.json.gz"
            d, _ = final_worker()
            eg.write(path, d)
            self.assertEqual(digest(eg.read(path)), digest(d))
            with self.assertRaises(FileExistsError):
                eg.write(path, d)

    def test_frozen_plan_has_disjoint_new_seeds_and_does_not_count_reflections(self):
        plan = eg.read(eg.PROTOCOL)
        jobs = list(eg.tasks(plan))
        self.assertEqual((len(jobs), sum(reverse for _, _, _, reverse in jobs)), (10, 4))
        self.assertEqual({seed for tag, _, seed, _ in jobs if "extra" in tag}, {843121, 843122})
        self.assertFalse(plan["calibrated"] or plan["native_trials"] or plan["training"])
        self.assertEqual(len({tag for tag, *_ in jobs}), len(jobs))

    def test_extension_rejects_a_changed_pre_cutoff_event(self):
        cfg = Match(limit_s=9)
        plan = eg.read(eg.PROTOCOL)
        game = eg.trial(cfg, 843194, False, Rules.load(), openings(), plan["tail_s"])
        source = plan["policies"]["base"]
        game.update(arm="base", profile="reference", protocol=digest(plan), source_policy=source)
        with patch.object(eg, "tasks", return_value=[("short", cfg, 843194, False)]), \
                patch.object(eg, "settings", return_value=(openings(), source)):
            summary, extended = eg.extend(game, plan, "short", 9)
            self.assertEqual(extended["time"], 18)
            self.assertEqual(summary["cutoff_s"], 9)
            game["report"]["trace"][0]["hp"] += 1
            with self.assertRaisesRegex(ValueError, "diverged"):
                eg.extend(game, plan, "short", 9)

    def test_published_audit_and_post_hoc_run_are_separate(self):
        plan = eg.read(eg.PROTOCOL)
        data = eg.read(eg.PROTOCOL.with_name("audit-v1.json"))
        follow = eg.read(eg.PROTOCOL.with_name("extension-v1.json"))
        self.assertEqual(data["protocol_sha256"], digest(plan))
        self.assertEqual(follow["protocol_sha256"], digest(plan))
        for arms in data["profiles"].values():
            self.assertEqual(arms["archive04"]["verified"], 8)
            for name, rows in arms.items():
                self.assertEqual(eg.counts(rows["games"]), rows["counts"])
                if name == "archive04":
                    continue
                self.assertEqual((len(rows["games"]), len(rows["mirrors"])), (6, 4))
                for result in rows["mirrors"].values():
                    self.assertTrue(all(v for k, v in result.items() if k.startswith("same_")))
        old = data["profiles"][follow["profile"]][follow["arm"]]["games"][follow["case"]]
        self.assertEqual(follow["original_sha256"], old["run_sha256"])
        self.assertEqual(old["status"], "timeout")
        self.assertTrue(follow["post_hoc"] and all(follow["prefix"].values()))
        self.assertEqual(follow["extended_status"], "win")
        self.assertEqual(follow["extra_elapsed_s"], 6)


if __name__ == "__main__":
    unittest.main()
