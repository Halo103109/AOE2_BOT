from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import fields, replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Order, Rules, View
from sim.model import Contact, Own
from tools.sim_coast_chain import AttackerPolicy, ChainConfig, run_chain, setup_world
from tools.sim_fleet_control import (
    GuardedFleetController,
    PublicSeaBrief,
    PluggableAttackerPolicy,
    main,
    run_matrix,
    run_trial,
)


def _own_galley(uid: int, pos: tuple[float, float], hp: float = 110.0) -> Own:
    return Own(uid, "galley", pos, hp, Order(uid, "idle"), 0, 0, 0, True, (), 0, "")


def _view(
    tick: int,
    own: tuple[Own, ...],
    visible: tuple[Contact, ...] = (),
    memory: tuple[Contact, ...] = (),
    *,
    owner: int = 9,
) -> View:
    return View(tick, 4, owner, (owner,), (0, 200, 100, 0), 4, len(own), 20, (), own, visible, memory, ())


class FleetControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_army_commands_leave_fish_and_transport_to_the_economic_controller(self):
        brief = PublicSeaBrief((36.5, 22.5), (50.5, 15.5), (50.5, 18.0))
        fighter = _own_galley(10, (39.5, 21.5))
        own = (fighter, replace(_own_galley(11, fighter.pos), kind="fishing_ship"),
               replace(_own_galley(12, fighter.pos), kind="transport"))
        foe = Contact(901, 4, "fishing_ship", (40.0, 21.5), 60.0, 0, True)
        view = _view(0, own, visible=(foe,))
        fleet = GuardedFleetController(brief, self.rules)
        self.assertEqual(fleet(view), (Order(10, "attack", target=901),))
        self.assertEqual(fleet.vanguard_ids, {10})
        base_orders = (Order(11, "move", point=(50.0, 15.0)), Order(12, "guard"))
        policy = PluggableAttackerPolicy(lambda v: base_orders, fleet, self.rules)
        self.assertEqual(tuple(o for o in policy(view) if o.actor != 10), base_orders)

    def test_public_brief_excludes_hidden_fort_and_defender(self):
        _, coast = setup_world(ChainConfig("baseline", seed=41, reverse=False), rules=self.rules)
        brief = PublicSeaBrief.from_coast(coast)
        self.assertEqual(
            {f.name for f in fields(PublicSeaBrief)},
            {"channel_center", "attacker_dock", "harbor_mouth"},
        )
        self.assertEqual(brief.channel_center, coast.channel_center)
        self.assertEqual(brief.attacker_dock, coast.attacker_dock)
        self.assertEqual(brief.harbor_mouth, coast.attacker_harbor_mouth)

    def test_visible_fort_stops_pursuit_and_regroups_without_seat_assumptions(self):
        brief = PublicSeaBrief((36.5, 22.5), (50.5, 15.5), (50.5, 18.0))
        ctrl = GuardedFleetController(brief, self.rules)
        fort = Contact(901, 4, "castle", (22.0, 12.0), 4800.0, 4, True)
        bait = Contact(902, 4, "galley", (23.0, 17.5), 110.0, 4, True)
        ships = (_own_galley(101, (28.0, 18.0)), _own_galley(102, (29.0, 19.0)))
        orders = {o.actor: o for o in ctrl(_view(4, ships, visible=(fort, bait)))}
        self.assertEqual(ctrl.shore_guard_events, 1)
        self.assertEqual(ctrl.mode, "regroup")
        self.assertEqual(orders[101].verb, "move")
        self.assertEqual(orders[101].point, brief.rally_point)
        # Once both ships regroup safely at rally_point, mode advances to contest.
        rallied = (_own_galley(101, brief.rally_point), _own_galley(102, (brief.rally_point[0] + 1.0, brief.rally_point[1])))
        ctrl(_view(8, rallied, memory=(fort,)))
        self.assertEqual(ctrl.regroup_cycles, 1)
        self.assertEqual(ctrl.mode, "contest")

    def test_fog_shore_fire_vs_explainable_ship_damage(self):
        brief = PublicSeaBrief((36.5, 22.5), (50.5, 15.5), (50.5, 18.0))
        bait = Contact(902, 4, "galley", (25.0, 18.0), 110.0, 4, True)
        # Case A: small HP drop explainable by one enemy galley in reach -> no shore guard.
        ctrl_ok = GuardedFleetController(brief, self.rules)
        ctrl_ok(_view(4, (_own_galley(101, (29.0, 18.0), 110.0),), visible=(bait,)))
        ctrl_ok(_view(8, (_own_galley(101, (29.0, 18.0), 104.0),), visible=(bait,)))
        self.assertEqual(ctrl_ok.shore_guard_events, 0)
        self.assertEqual(ctrl_ok.fire_hazards, [])
        # Case B: large unexplained HP drop from fog -> records hazard & disengages.
        ctrl_fog = GuardedFleetController(brief, self.rules)
        ctrl_fog(_view(4, (_own_galley(101, (29.0, 18.0), 110.0),), visible=(bait,)))
        orders = {o.actor: o for o in ctrl_fog(_view(8, (_own_galley(101, (29.0, 18.0), 65.0),), visible=(bait,)))}
        self.assertEqual(ctrl_fog.shore_guard_events, 1)
        self.assertEqual(len(ctrl_fog.fire_hazards), 1)
        self.assertEqual(orders[101].verb, "move")
        self.assertEqual(orders[101].point, brief.rally_point)

    def test_baseline_paired_comparison_and_original_preservation(self):
        cfg = ChainConfig("baseline", seed=41, reverse=False, limit_s=120.0)
        world, coast = setup_world(cfg, rules=self.rules)
        snap = world.checksum()
        blind = run_trial(cfg, "blind_chase", world=world, coast=coast)
        guarded = run_trial(cfg, "guarded_regroup", world=world, coast=coast)
        orig = run_chain(cfg, rules=self.rules)
        self.assertEqual(world.checksum(), snap)
        self.assertEqual(blind["initial_checksum"], guarded["initial_checksum"])
        self.assertEqual(blind["final_checksum"], orig["final_checksum"])
        self.assertEqual(blind["fort"]["damage"], orig["lure"]["fort_damage"])
        self.assertLess(guarded["fort"]["damage"], blind["fort"]["damage"])
        self.assertEqual(guarded["fort"]["losses_in_range"], 0)
        self.assertGreaterEqual(guarded["fleet"]["shore_guard_events"], 1)
        self.assertGreaterEqual(guarded["fleet"]["regroup_cycles"], 1)
        self.assertGreater(guarded["channel"]["attacker_held_s"], blind["channel"]["attacker_held_s"])
        self.assertTrue(guarded["channel"]["reengaged_active"])
        self.assertTrue(guarded["port"]["can_relaunch"])
        self.assertTrue(guarded["integrity"]["active_hold_ok"])
        self.assertEqual(blind["integrity"]["rejected_orders"], 0)
        self.assertEqual(guarded["integrity"]["rejected_orders"], 0)

    def test_no_fort_negative_control_and_seat_id_invariance(self):
        cfg_nf = ChainConfig("no_fort", seed=41, reverse=False, limit_s=100.0)
        w_nf, coast_nf = setup_world(cfg_nf, rules=self.rules)
        nf = run_trial(cfg_nf, "guarded_regroup", world=w_nf, coast=coast_nf)
        self.assertFalse(nf["fort"]["present"])
        self.assertEqual(nf["fort"]["damage"], 0.0)
        self.assertEqual(nf["fleet"]["shore_guard_events"], 0)
        self.assertEqual(nf["fleet"]["regroup_cycles"], 0)
        self.assertTrue(nf["integrity"]["active_hold_ok"])
        self.assertEqual(nf["integrity"]["rejected_orders"], 0)

        cfg_alt = ChainConfig("baseline", seed=41, reverse=False, limit_s=80.0, defender=4, attacker=9)
        w_alt, c_alt = setup_world(cfg_alt, rules=self.rules)
        r_alt = run_trial(cfg_alt, "guarded_regroup", world=w_alt, coast=c_alt)
        self.assertEqual(r_alt["fort"]["damage"], 35.0)
        self.assertEqual(r_alt["fort"]["losses_in_range"], 0)
        self.assertEqual(r_alt["fleet"]["shore_guard_events"], 1)
        self.assertEqual(r_alt["fleet"]["regroup_cycles"], 1)
        self.assertTrue(r_alt["integrity"]["active_hold_ok"])
        self.assertEqual(r_alt["integrity"]["rejected_orders"], 0)

    def test_mirror_symmetry_baseline_and_no_fort(self):
        payload = run_matrix(
            variants=("baseline", "no_fort"),
            seeds=(41,),
            mirrors=(False, True),
            limit_s=120.0,
            rules=self.rules,
        )
        self.assertEqual(payload["total_runs"], 8)
        self.assertTrue(payload["all_accounting_ok"])
        self.assertEqual(payload["rejected_orders_total"], 0)
        for group in payload["summary"].values():
            self.assertEqual(group["mirror_pairs"], 1)
            self.assertEqual(group["mirror_diffs"], 0)

    def test_pure_retreat_is_not_marked_success(self):
        cfg = ChainConfig("baseline", seed=41, reverse=False, limit_s=80.0)
        world, coast = setup_world(cfg, rules=self.rules)
        base = AttackerPolicy(coast, self.rules, "unblock")
        corner = coast.attacker_relief_anchor

        def retreat_only(view: View) -> tuple[Order, ...]:
            galleys = {u.id for u in view.own if u.kind == "galley" and not u.inside}
            out = {o.actor: o for o in base(view) if o.actor not in galleys}
            for u in view.own:
                if u.id in galleys:
                    out[u.id] = Order(u.id, "move", point=corner)
            return tuple(out.values())

        res = run_trial(cfg, "pure_retreat", world=world, coast=coast, attacker_policy=retreat_only)
        self.assertEqual(res["fort"]["damage"], 0.0)
        self.assertEqual(res["fort"]["losses_in_range"], 0)
        self.assertFalse(res["channel"]["reengaged_active"])
        self.assertFalse(res["integrity"]["active_hold_ok"])

    def test_cli_compact_and_refuse_overwrite(self):
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "fleet.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--seeds", "41",
                    "--variants", "baseline",
                    "--no-mirror",
                    "--limit-s", "40",
                    "--compact",
                    "--output", str(out_path),
                ])
            self.assertEqual(rc, 0)
            printed = json.loads(buf.getvalue())
            self.assertNotIn("runs", printed)
            self.assertEqual(printed["total_runs"], 2)
            saved = json.loads(out_path.read_text(encoding="utf8"))
            self.assertEqual(len(saved["runs"]), 2)
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                main(["--seeds", "41", "--variants", "baseline", "--no-mirror", "--limit-s", "40", "--output", str(out_path)])
            self.assertNotEqual(ctx.exception.code, 0)
            self.assertIn("refusing to overwrite", err.getvalue())


if __name__ == "__main__":
    unittest.main()
