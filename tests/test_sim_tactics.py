from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules, View
from sim.economy import audit
from sim.run import run
from tools.sim_tactics import KINDS, VARIANTS, Tactic, demonstrated, main, paired, play, setup


class TacticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = Rules.load()

    def test_each_treatment_has_a_matched_control_and_real_orders(self):
        for i, kind in enumerate(KINDS):
            for variant in VARIANTS:
                with self.subTest(kind=kind, variant=variant):
                    pair = paired(Tactic(kind, variant), seed=11+i, reverse=variant == "late",
                                  rules=self.rules)
                    active, control = pair["active"], pair["control"]
                    self.assertEqual(active["initial"], control["initial"])
                    self.assertTrue(demonstrated(pair), active["attackers"])
                    self.assertNotEqual(active["trace_sha256"], control["trace_sha256"])
                    self.assertFalse(active["result"]["events"].get("rejected"))
                    self.assertFalse(control["result"]["events"].get("rejected"))
                    self.assertTrue(active["first_seen_s"]["1"])
                    self.assertNotIn("wall", control["first_seen_s"]["1"])
                    facts = active["attackers"]["2"]
                    if kind == "turtle":
                        self.assertTrue(facts["sealed"])
                        self.assertEqual(active["result"]["events"]["foundation"], facts["built"]["wall"])
                        self.assertEqual(control["attackers"]["2"]["spent"], (0, 0, 0, 0))
                    elif kind in ("forward_tc", "tower"):
                        self.assertTrue(facts["boarded"])
                        self.assertGreater(facts["first_hit_s"], 0)
                    else:
                        self.assertEqual(active["result"]["events"]["queued"], 9)
                        self.assertEqual(facts["peak_fronts"], 1 if kind == "all_in" else 2)

    def test_observation_and_initial_controls_hide_the_treatment(self):
        for kind in KINDS:
            worlds = [setup(Tactic(kind, active=flag), rules=self.rules) for flag in (True, False)]
            first, second = (w.observe(1) for w, _ in worlds)
            self.assertEqual(first, second)
            self.assertEqual(first.visible, ())
            self.assertEqual(tuple(worlds[0][1][1](first)), tuple(worlds[1][1][1](second)))
        seen = []

        def factory(slot):
            def observe(view):
                self.assertIsInstance(view, View)
                self.assertEqual(view.owner, slot)
                seen.append(view.tick)
                return ()
            return observe

        play(Tactic("tower", limit_s=3), rules=self.rules, policy_factory=factory)
        self.assertEqual(seen, [0, 2, 4])

    def test_unseen_forward_center_can_fire_without_a_building_sighting(self):
        profile = self.rules.export()
        for kind, sight in (("town_center", 8), ("scout", 4), ("villager", 4)):
            profile["types"][kind]["sight"] = sight
        short = Rules.from_dict(profile)
        far = play(Tactic("forward_tc", "late", limit_s=95), rules=short)
        near = play(Tactic("forward_tc", "early", limit_s=95), rules=short)
        self.assertIn("town_center", near["first_seen_s"]["1"])
        self.assertIn("villager", far["first_seen_s"]["1"])
        self.assertNotIn("town_center", far["first_seen_s"]["1"])
        self.assertGreater(far["attackers"]["2"]["damage"], 0)

    def test_queues_replay_from_snapshot_without_script_state(self):
        w, controllers = setup(Tactic("two_front"), rules=self.rules, seed=44)
        self.assertFalse(any(u.kind in ("archer", "spearman") for u in w.units.values()))
        run(w, controllers, until=5)
        self.assertEqual(w.counts["queued"], 9)
        self.assertEqual(w.counts["trained"], 0)
        self.assertEqual(w.players[2].stock, [0, 0, 0, 0])
        fork = w.fork()
        self.assertEqual(run(w, controllers), run(fork, controllers))
        self.assertEqual(w.events, fork.events)
        self.assertEqual(w.checksum(), fork.checksum())
        audit(fork)

    def test_noncontiguous_teams_unbalanced_sides_and_delayed_start(self):
        for attackers, defenders in [((6,), (4, 9)), ((3, 8), (12,))]:
            cfg = Tactic("tower", attackers=attackers, defenders=defenders,
                         delay_s=12, limit_s=60)
            w, bots = setup(cfg, seed=3, rules=self.rules, reverse=True)
            self.assertEqual(set(bots), set(attackers+defenders))
            for side in (attackers, defenders):
                self.assertEqual(set(w.observe(side[0]).allies), set(side))
            run(w, bots, until=12)
            self.assertFalse(w.counts["foundation"])
            run(w, bots)
            self.assertEqual(w.counts["foundation"], 2*len(attackers))
            audit(w)

    def test_short_window_is_not_counted_as_a_success(self):
        pair = paired(Tactic("turtle", delay_s=20, limit_s=3), rules=self.rules)
        self.assertFalse(demonstrated(pair))
        self.assertEqual(pair["active"]["final"], pair["control"]["final"])
        self.assertEqual(pair["active"]["first_seen_s"], {"1": {}})

    def test_invalid_inputs_and_protected_output(self):
        for changes in (dict(attackers=[]), dict(defenders=[1, 2]), dict(attackers=[0]),
                        dict(variant="other"), dict(hz=False), dict(delay_s=-1)):
            self.assertRaises(ValueError, Tactic, "tower", **changes)
        self.assertRaises(ValueError, Tactic, "unknown")
        self.assertRaises(ValueError, setup, Tactic("tower"), reverse="yes")
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()):
            path = Path(folder) / "existing.json"
            path.write_bytes(b"unchanged")
            self.assertRaises(SystemExit, main, ["--output", str(path)])
            self.assertEqual(path.read_bytes(), b"unchanged")


if __name__ == "__main__":
    unittest.main()
