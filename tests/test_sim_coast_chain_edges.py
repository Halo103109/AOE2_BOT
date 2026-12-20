"""Attribution counterexamples and output protection for tools/sim_coast_chain.py.

Minimal harbor fixtures reuse the public chain map and drive the read-only ChainReferee with
explicit orders, so each blockade, release or fort-range claim needs direct same-tick evidence.
"""
from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from sim import Order, Rules, Slot, World
from sim.map import Grid
from tools.sim_coast_chain import (
    ChainConfig,
    ChainReferee,
    _build_map,
    main,
    run_suite,
    write_new_file,
)

HZ = 4


def _harbor(reverse: bool, limit_s: float, *, blockers: bool = True):
    """Attacker cove dock with a queued galley; optional defender galleys parked on both berths."""
    cfg = ChainConfig(reverse=reverse, limit_s=limit_s)
    coast = _build_map(reverse)
    facing = -1 if reverse else 1
    world = World(
        Grid(coast.rows),
        sorted(
            (
                Slot(cfg.defender, team=2, age=4, facing=facing),
                Slot(cfg.attacker, team=1, age=4, facing=-facing, stock=(0, 300, 300, 0)),
            ),
            key=lambda s: s.id,
        ),
        seed=1,
        rules=Rules.load(),
        hz=HZ,
        limit_s=limit_s,
        victory="sandbox",
    )
    ids = {
        "dock": world.spawn(cfg.attacker, "dock", coast.attacker_dock),
        "tc": world.spawn(cfg.attacker, "town_center", coast.pt(58.0, 8.0)),
        "blockers": [world.spawn(cfg.defender, "galley", p) for p in coast.attacker_harbor_berths] if blockers else [],
        "parkers": [world.spawn(cfg.attacker, "galley", coast.pt(x, 25.5)) for x in (60.5, 61.5)],
    }
    world.spawn(cfg.defender, "town_center", coast.pt(10.0, 7.0))
    return cfg, coast, world, ids


def _drive(cfg, coast, world, script, hooks=None) -> dict:
    referee = ChainReferee(cfg, coast, world)
    hooks = hooks or {}
    while world.tick < world.limit:
        if world.tick in hooks:
            hooks[world.tick]()
        batch = {seat: orders for seat, orders in script.get(world.tick, {}).items() if orders}
        if batch:
            referee.record_commands(batch)
            world.issue(batch)
        world.step()
        referee.sample_tick(world)
    return referee.summarize(world, initial_checksum=world.checksum())


def _away(coast, ids):
    return tuple(Order(b, "move", point=coast.pt(20.5, 30.5)) for b in ids["blockers"])


class BlockadeAttributionTests(unittest.TestCase):
    def test_early_seal_then_own_congestion_is_not_a_blockade(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                cfg, coast, world, ids = _harbor(reverse, 80.0)
                park = tuple(Order(p, "move", point=b) for p, b in zip(ids["parkers"], coast.attacker_harbor_berths))
                r = _drive(cfg, coast, world, {
                    0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),), cfg.defender: _away(coast, ids)},
                    20 * HZ: {cfg.attacker: park},
                })
                b = r["blockade"]
                # The old rule (any sealed tick and any stalled job) would fire on these two facts.
                self.assertGreater(b["blockade_sealed_s"], 0.0)
                self.assertEqual(b["completed_unlaunched_ships"], 1)
                self.assertLess(b["last_seal_s"], 1.0)
                # But the stall starts after the defender left and the attacker's own galleys sit on the berths.
                self.assertIsNone(b["first_stall_s"])
                self.assertEqual(b["sealed_stalled_s"], 0.0)
                self.assertEqual(b["sealed_unlaunched_ships"], 0)
                self.assertGreater(b["other_stalled_s"], 30.0)
                self.assertEqual(b["stalled_completed_s"], b["sealed_stalled_s"] + b["other_stalled_s"])
                self.assertGreater(b["berths_congested_s"], b["blockade_sealed_s"])
                self.assertEqual(r["stages"]["port_blockade"], {"triggered": False, "start_s": None, "end_s": None})
                self.assertEqual(r["release"]["mode"], "none")
                self.assertEqual(r["release"]["post_release_launched"], 0)
                self.assertEqual(r["economy"]["rejected_orders"], 0)

    def test_sealed_stall_release_and_survival_window_overlap(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                cfg, coast, world, ids = _harbor(reverse, 80.0)
                r = _drive(cfg, coast, world, {
                    0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),)},
                    55 * HZ: {cfg.defender: _away(coast, ids)},
                })
                b, rel = r["blockade"], r["release"]
                self.assertTrue(r["stages"]["port_blockade"]["triggered"])
                self.assertLessEqual(b["first_seal_s"], b["first_stall_s"])
                self.assertLessEqual(b["first_stall_s"], b["last_seal_s"])
                self.assertGreater(b["sealed_stalled_s"], 5.0)
                self.assertEqual(b["other_stalled_s"], 0.0)
                self.assertEqual(b["sealed_unlaunched_ships"], 1)
                self.assertEqual(rel["mode"], "unblock")
                self.assertEqual(rel["sealed_stalled_released"], 1)
                self.assertGreater(rel["first_sealed_release_s"], b["last_seal_s"])
                self.assertEqual(r["stages"]["release_or_switch"]["start_s"], rel["first_sealed_release_s"])
                self.assertEqual(rel["post_release_launched"], 1)
                self.assertEqual(rel["post_release_observed"] + rel["post_release_censored"], 1)
                self.assertLessEqual(rel["post_release_survived"], rel["post_release_observed"])

    def test_population_cap_under_seal_is_not_a_blockade_stall(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                cfg, coast, world, ids = _harbor(reverse, 60.0)
                # Losing the only housing after queueing makes the population cap, not the berths, the
                # first reason sim.economy.produce refuses the launch.
                hooks = {10 * HZ: lambda: world.kill(world.units[ids["tc"]], 0)}
                r = _drive(cfg, coast, world, {0: {cfg.attacker: (Order(ids["dock"], "train", item="galley"),)}}, hooks)
                b = r["blockade"]
                self.assertGreater(b["blockade_sealed_s"], 50.0)
                self.assertEqual(b["completed_unlaunched_ships"], 1)
                self.assertEqual(b["sealed_stalled_s"], 0.0)
                self.assertGreater(b["other_stalled_s"], 10.0)
                self.assertFalse(r["stages"]["port_blockade"]["triggered"])
                self.assertEqual(r["release"]["mode"], "none")


class FortRangeTests(unittest.TestCase):
    def _fort_kill(self, reverse: bool, stop_gap: float) -> dict:
        cfg = ChainConfig(reverse=reverse, limit_s=6.0)
        coast = _build_map(reverse)
        facing = -1 if reverse else 1
        world = World(
            Grid(coast.rows),
            sorted((Slot(cfg.defender, team=2, age=4, facing=facing), Slot(cfg.attacker, team=1, age=4, facing=-facing)),
                   key=lambda s: s.id),
            seed=1, rules=Rules.load(), hz=HZ, limit_s=6.0, victory="sandbox",
        )
        world.spawn(cfg.defender, "castle", coast.fort_pos)
        world.spawn(cfg.attacker, "dock", coast.attacker_dock)
        # Castle box edge at y=14; galley radius 0.45. Start 7.5 inside reach 8, then stop at stop_gap.
        ship = world.spawn(cfg.attacker, "galley", coast.pt(22.0, 14.45 + 7.5))
        world.units[ship].hp = 1
        r = _drive(cfg, coast, world, {0: {cfg.attacker: (Order(ship, "move", point=coast.pt(22.0, 14.45 + stop_gap)),)}})
        death = [e for e in world.events if e["event"] == "death" and e["actor"] == ship]
        self.assertEqual(len(death), 1)
        return r["lure"]

    def test_fort_kill_that_lands_after_leaving_range_is_not_an_in_range_loss(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                outside = self._fort_kill(reverse, 8.1)
                self.assertEqual(outside["fort_kills"], 1)
                self.assertEqual(outside["losses_in_fort_range"], 0)
                self.assertEqual(outside["losses_in_fort_range_by_fort"], 0)
                inside = self._fort_kill(reverse, 7.8)
                self.assertEqual(inside["fort_kills"], 1)
                self.assertEqual(inside["losses_in_fort_range"], 1)
                self.assertEqual(inside["losses_in_fort_range_by_fort"], 1)


class ChainAttributionInvariantTests(unittest.TestCase):
    def test_baseline_port_switch_and_no_blockade_have_overlapping_evidence(self):
        payload = run_suite(variants=("baseline", "port_switch", "no_blockade"), seeds=(41,))
        self.assertEqual(payload["total_runs"], 6)
        self.assertTrue(payload["all_accounting_ok"])
        self.assertEqual(payload["rejected_orders_total"], 0)
        for r in payload["runs"]:
            variant = r["config"]["variant"]
            b, rel = r["blockade"], r["release"]
            with self.subTest(variant=variant, reverse=r["config"]["reverse"]):
                self.assertEqual(b["stalled_completed_s"], round(b["sealed_stalled_s"] + b["other_stalled_s"], 4))
                self.assertEqual(b["other_stalled_s"], 0.0)
                self.assertGreaterEqual(b["berths_congested_s"], b["blockade_sealed_s"])
                if variant == "no_blockade":
                    self.assertFalse(r["stages"]["port_blockade"]["triggered"])
                    self.assertEqual(b["sealed_stalled_s"], 0.0)
                    self.assertEqual(rel["mode"], "none")
                    self.assertEqual(rel["post_release_launched"], 0)
                    continue
                self.assertTrue(r["stages"]["port_blockade"]["triggered"])
                self.assertLessEqual(b["first_seal_s"], b["first_stall_s"])
                self.assertLessEqual(b["first_stall_s"], b["last_seal_s"])
                self.assertEqual(b["sealed_unlaunched_ships"], b["completed_unlaunched_ships"])
                self.assertEqual(rel["sealed_stalled_released"], 1)
                self.assertGreaterEqual(rel["first_sealed_release_s"], rel["first_unblock_s"])
                self.assertEqual(rel["mode"], "unblock" if variant == "baseline" else "both")
                self.assertEqual(rel["post_release_observed"] + rel["post_release_censored"], rel["post_release_launched"])


class OutputProtectionTests(unittest.TestCase):
    ARGS = ["--variants", "no_blockade", "--seeds", "41", "--no-mirror", "--limit-s", "5", "--compact"]

    def _refused(self, path: Path) -> None:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            main([*self.ARGS, "--output", str(path)])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("refusing to overwrite", err.getvalue())
        self.assertEqual(out.getvalue(), "")

    def test_existing_file_is_kept(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            path.write_bytes(b'{"keep": true}\n')
            self._refused(path)
            self.assertEqual(path.read_bytes(), b'{"keep": true}\n')
            with self.assertRaises(FileExistsError):
                write_new_file(path, "{}\n")
            self.assertEqual(path.read_bytes(), b'{"keep": true}\n')

    def test_symlinks_are_not_followed(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.json"
            target.write_bytes(b"prior\n")
            link = Path(tmp) / "link.json"
            dangling = Path(tmp) / "dangling.json"
            missing = Path(tmp) / "never.json"
            try:
                link.symlink_to(target)
                dangling.symlink_to(missing)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            for path in (link, dangling):
                self._refused(path)
                with self.assertRaises(OSError):
                    write_new_file(path, "{}\n")
                self.assertTrue(path.is_symlink())
            self.assertEqual(target.read_bytes(), b"prior\n")
            self.assertFalse(os.path.lexists(missing))

    def test_directory_is_refused(self):
        with TemporaryDirectory() as tmp:
            self._refused(Path(tmp))
            self.assertTrue(Path(tmp).is_dir())

    def test_error_does_not_publish_partial_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(UnicodeEncodeError):
                write_new_file(root / "partial.json", "bad\ud800")
            self.assertEqual(list(root.iterdir()), [])

    def test_new_name_taken_during_write(self):
        from unittest.mock import patch

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "race.json"
            path.write_bytes(b"other")
            # Simulate the destination appearing just after the early check.
            with patch("tools.sim_coast_chain.os.path.lexists", return_value=False):
                with self.assertRaises(FileExistsError):
                    write_new_file(path, "ours")
            self.assertEqual(path.read_bytes(), b"other")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_new_file_is_created_once(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "out.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([*self.ARGS, "--output", str(path)]), 0)
            first = path.read_bytes()
            self.assertTrue(first.startswith(b"{") and first.endswith(b"}\n"))
            self._refused(path)
            self.assertEqual(path.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
