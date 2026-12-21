"""Port-recovery diagnostic: seed 41 replay against upstream plus minimal harbor counterexamples."""
from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from sim import Order, Rules, Slot, World
from sim.map import Grid
from sim.rules import digest
from tools.sim_coast_chain import ChainConfig, _build_map, run_chain, setup_world
from tools.sim_port_recovery import PortProbe, main, pair, run, trace_run

HZ = 4


def _harbor(reverse: bool, *, blockers: int = 2, parkers_on_berths: int = 0):
    """Attacker cove dock; ``blockers`` defender galleys and ``parkers_on_berths`` own galleys on berths."""
    cfg = ChainConfig(reverse=reverse)
    coast = _build_map(reverse)
    facing = -1 if reverse else 1
    world = World(Grid(coast.rows), sorted((
        Slot(cfg.defender, team=2, age=4, facing=facing),
        Slot(cfg.attacker, team=1, age=4, facing=-facing, stock=(0, 300, 300, 0))), key=lambda s: s.id),
        seed=1, rules=Rules.load(), hz=HZ, limit_s=90.0, victory="sandbox")
    berths = coast.attacker_harbor_berths
    ids = {"dock": world.spawn(cfg.attacker, "dock", coast.attacker_dock),
           "blockers": [world.spawn(cfg.defender, "galley", b) for b in berths[:blockers]],
           "parkers": [world.spawn(cfg.attacker, "galley", b) for b in berths[blockers:blockers + parkers_on_berths]]}
    world.spawn(cfg.attacker, "town_center", coast.pt(58.0, 8.0))
    world.spawn(cfg.defender, "town_center", coast.pt(10.0, 7.0))
    return cfg, coast, world, ids


def _drive(cfg, world, script, hooks=None) -> PortProbe:
    probe = PortProbe(world, cfg.attacker, cfg.exit_radius)
    while world.tick < world.limit:
        (hooks or {}).get(world.tick, lambda: None)()
        batch = {s: o for s, o in script.get(world.tick, {}).items() if o}
        if batch:
            world.issue(batch)
        world.step()
        probe.sample(world)
    return probe


def _report(probe, world, anchor=None):
    return probe.report(anchor, HZ, 30 * HZ, 20 * HZ, world.tick)


class HarborCounterexamples(unittest.TestCase):
    def test_lost_exit_then_unblock_counts_carried_paid_job(self):
        for reverse in (False, True):
            cfg, coast, world, ids = _harbor(reverse)
            away = tuple(Order(b, "move", point=coast.pt(20.5, 30.5)) for b in ids["blockers"])
            train = (Order(ids["dock"], "train", item="galley"),)
            probe = _drive(cfg, world, {0: {cfg.attacker: train}, 55 * HZ: {cfg.defender: away}})
            rec, mode = probe.recovery()
            r = _report(probe, world, rec)
            self.assertEqual(mode, "unblock")
            self.assertGreater(r["wait_total_s"]["sealed"], 0)
            self.assertEqual(r["wait_total_s"]["self"], 0)
            self.assertEqual((r["jobs"]["launched"], r["jobs"]["carried_over_anchor"], r["jobs"]["carried_launched"]),
                             (1, 1, 1))
            self.assertEqual((r["post"]["intercepted"], r["intercepted_total"]), (0, 0))
            self.assertTrue(r["jobs"]["balanced"])
            self.assertEqual(r["unattributable"], [])

    def test_own_congestion_is_not_a_lost_exit(self):
        for reverse in (False, True):
            cfg, coast, world, ids = _harbor(reverse, blockers=0, parkers_on_berths=2)
            probe = _drive(cfg, world, {0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),)}})
            r = _report(probe, world)
            self.assertGreater(r["wait_total_s"]["self"], 30)
            self.assertEqual(r["wait_total_s"]["sealed"], 0)
            self.assertEqual(probe.recovery(), (None, "none"))
            self.assertEqual(r["jobs"]["pending"], 1)

    def test_reopened_berth_under_fire_is_interception(self):
        for reverse in (False, True):
            cfg, coast, world, ids = _harbor(reverse)
            step = tuple(Order(b, "move", point=coast.pt(49.5 + 3 * i, 21.5)) for i, b in enumerate(ids["blockers"]))
            probe = _drive(cfg, world, {0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),)},
                                        55 * HZ: {cfg.defender: step},
                                        62 * HZ: {cfg.defender: tuple(Order(b, "guard") for b in ids["blockers"])}})
            rec, mode = probe.recovery()
            r = _report(probe, world, rec)
            self.assertEqual((mode, r["post"]["launched"], r["post"]["intercepted"], r["intercepted_total"],
                              r["post"]["exited"]), ("unblock", 1, 1, 1, 0))
            self.assertIsNotNone(r["after_anchor"]["first_damage_taken_s"])

    def test_mixed_berths_are_flagged_unattributable(self):
        cfg, coast, world, ids = _harbor(False, blockers=1, parkers_on_berths=1)
        r = _report(_drive(cfg, world, {0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),)}}), world)
        self.assertGreater(r["wait_total_s"]["mixed"], 0)
        self.assertIn("mixed_wait", r["unattributable"])

    def test_cancelled_and_destroyed_dock_jobs_reconcile(self):
        cfg, coast, world, ids = _harbor(False)
        dock = ids["dock"]
        train = (Order(dock, "train", item="galley"),)
        script = {0: {cfg.attacker: train}, HZ: {cfg.attacker: train}, 2 * HZ: {cfg.attacker: train},
                  3 * HZ: {cfg.attacker: (Order(dock, "cancel"),)}}
        hooks = {60 * HZ: lambda: world.kill(world.units[dock], ids["blockers"][0])}
        r = _report(_drive(cfg, world, script, hooks), world)
        jobs = r["jobs"]
        self.assertEqual((jobs["skipped"], jobs["lost"], jobs["launched"], jobs["pending"]), (1, 2, 0, 0))
        self.assertEqual(jobs["refunded"], [0, 90, 30, 0])
        self.assertTrue(jobs["balanced"])
        self.assertIn("no_recovery_observed", r["unattributable"])

    def test_cli_raw_refuses_existing_path_and_writes_new_file(self):
        with TemporaryDirectory() as tmp:
            existing = Path(tmp) / "taken.json"
            existing.write_text("keep\n", encoding="utf8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                main(["--seeds", "41", "--no-mirror", "--raw", str(existing)])
            self.assertEqual(cm.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf8"), "keep\n")


class Seed41Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = run((41,), (False, True))

    def test_replay_matches_upstream_and_reconciles(self):
        out = self.out
        for key in ("all_upstream_match", "all_accounting_ok", "all_cross_checked", "all_jobs_balanced"):
            self.assertTrue(out[key], key)
        self.assertEqual(out["rejected_total"], 0)
        self.assertTrue(all(out["mirror_views_equal"].values()))

    def test_event_runs_and_zero_event_control(self):
        for p in self.out["pairs"]:
            rows = p["variants"]
            base = rows["baseline"]["views"]["baseline"]
            ps = rows["port_switch"]["views"]["port_switch"]
            nb_base = rows["no_blockade"]["views"]["at_baseline"]
            nb_ps = rows["no_blockade"]["views"]["at_port_switch"]
            self.assertEqual((base["recovery_mode"], base["recovery_s"]), ("unblock", 107.75))
            self.assertEqual(base["after_anchor"]["first_launch_s"], 107.75)
            self.assertEqual(base["final_economy"], nb_base["final_economy"])
            self.assertEqual((base["at_anchor"]["queued"], base["at_anchor"]["spent"]), (3, [0, 270, 90, 0]))
            self.assertEqual((nb_base["at_anchor"]["queued"], nb_base["at_anchor"]["spent"]), (4, [0, 360, 120, 0]))
            self.assertEqual((ps["at_anchor"]["queued"], nb_ps["at_anchor"]["queued"]), (4, 6))
            self.assertEqual((base["intercepted_total"], base["post"]["intercepted"], nb_base["intercepted_total"]),
                             (1, 0, 0))
            self.assertEqual((base["jobs"]["carried_over_anchor"], base["jobs"]["carried_launched"],
                              base["jobs"]["carried_pending"]), (2, 2, 0))
            self.assertEqual((ps["recovery_mode"], ps["recovery_s"]), ("port_switch", 186.0))
            self.assertEqual((ps["jobs"]["carried_over_anchor"], ps["jobs"]["carried_launched"],
                              ps["jobs"]["carried_pending"]), (3, 2, 1))
            self.assertEqual(ps["final_economy"]["delivered"], [0, 240, 70, 0])
            self.assertEqual(nb_ps["final_economy"]["delivered"], [0, 240, 90, 0])
            for view in (nb_base, nb_ps):
                self.assertEqual(view["wait_total_s"], dict.fromkeys(view["wait_total_s"], 0.0))
                self.assertEqual((view["recovery_mode"], view["unattributable"]), ("none", []))
                self.assertIn("post", view)

    def test_no_alt_cove_is_unrecovered_lost_exit_matching_upstream(self):
        rules = Rules.load()
        cfg = ChainConfig(variant="no_alt_cove", seed=41, reverse=False)
        world, coast = setup_world(cfg, rules=rules)
        summary, probe, end_world = trace_run(cfg, world, coast)
        upstream = run_chain(cfg, rules=rules, world=world, coast=coast)
        self.assertEqual(digest(summary), digest(upstream))
        self.assertTrue(summary["economy"]["accounting_ok"])
        self.assertEqual(summary["commands"]["rejected"], 0)
        rep = probe.report(probe.recovery()[0], world.hz, 30 * world.hz, 20 * world.hz, end_world.tick)
        self.assertEqual((rep["recovery_mode"], rep["recovery_s"]), ("none", None))
        self.assertGreater(rep["wait_total_s"]["sealed"], 100.0)
        self.assertEqual(rep["unattributable"], ["no_recovery_observed"])
        self.assertTrue(rep["jobs"]["balanced"])

    def test_rerun_is_reproducible(self):
        again = pair(41, False, rules=Rules.load(), window_s=30.0)
        self.assertEqual(digest(again), digest(self.out["pairs"][0]))

    def test_cli_raw_writes_new_sample_file(self):
        with TemporaryDirectory() as tmp:
            out_raw = Path(tmp) / "samples.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--seeds", "41", "--no-mirror", "--raw", str(out_raw)])
            self.assertEqual(code, 0)
            summary = json.loads(buf.getvalue())
            samples = json.loads(out_raw.read_text(encoding="utf8"))
            self.assertTrue(summary["all_upstream_match"])
            self.assertEqual(len(samples), 3)


if __name__ == "__main__":
    unittest.main()
