from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase

from tools import host_posture_check as pose
from tools import host_posture_window as window


class PostureEvidence(TestCase):
    def setUp(self):
        self.record = json.loads(pose.RECEIPT.read_bytes())

    def test_legacy_and_enabled_have_different_consequences(self):
        pose.check(self.record)
        for package in ("net075", "core060"):
            old, new = (self.record["cases"][package][k] for k in ("legacy", "posture"))
            self.assertEqual(old["patrol"]["orders"], ["assault"])
            self.assertTrue(old["patrol"]["target_lost_hp"])
            self.assertTrue(new["patrol"]["returned"])
            self.assertFalse(new["patrol"]["target_lost_hp"])
            self.assertTrue(new["attack"]["explicit_test_order"])
            self.assertFalse(new["silent"]["fired_weapon"])

    def test_firing_input_scope_and_return_must_be_proven(self):
        for key, value in (("travelled", False), ("returned", False), ("fired_weapon", True),
                           ("target_lost_hp", True), ("stance", 1), ("orders", ["assault"])):
            record = deepcopy(self.record)
            record["cases"]["net075"]["posture"]["patrol"][key] = value
            with self.assertRaises(ValueError):
                pose.check(record)
        with self.assertRaises(ValueError):
            pose.check(self.record | {"training_eligible": True})

    def test_orders_measure_receipts_separately_from_timers(self):
        def actor(uid, stance, ready, cargo=0):
            return SimpleNamespace(id=uid, kind="archer", finished=True, inside=0, cargo=cargo,
                                   stance=stance, ready=ready, queue=(), order=SimpleNamespace(verb="idle"))

        def sample(tick, ready):
            return SimpleNamespace(tick=tick, age=2, own=(actor(4, 3, ready),), hz=2, stock=(0, 0, 0, 0))

        before = sample(0, 0)
        view = sample(1, 4)
        orders = [SimpleNamespace(verb=k, actor=4, target=3, item="") for k in ("attack", "stance")]
        frame = SimpleNamespace(view=view, step=SimpleNamespace(tick=1), orders=orders,
                                receipts=[SimpleNamespace(accepted=True),
                                          SimpleNamespace(accepted=False, reason="conflict")])
        row = {"events": {}}
        window.note(None, 1, frame, before, row, {"archer"}, False)
        d = row["posture"]
        self.assertEqual(d["accepted"], {"attack": 1})
        self.assertEqual(d["denied"], {"stance/3/conflict": 1})
        self.assertEqual(d["action_ticks"], {"3/idle": 1, "3/weapon_clock": 1})
