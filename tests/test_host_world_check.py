"""Evidence tests that need neither private scripts nor a game installation."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

from tools import host_world_check as world


class WorldCheckTests(TestCase):
    def setUp(self):
        self.receipt = json.loads(world.RECEIPT.read_bytes())
        self.samples = self.receipt["samples"]

    def test_local_class_binding_checks_identity_and_all_rows_before_mutating(self):
        index = {"types": {"farm": {"id": 1}, "scout": {"id": 2}}}
        before = deepcopy(index)
        for bad in (None, True, -1, 70, "47"):
            raw = json.dumps({"units": {"1": {"id": 1, "class_id": 49},
                                        "2": {"id": 2, "class_id": bad}}}).encode()
            with self.assertRaisesRegex(ValueError, "scout"):
                world.bind_classes(index, raw, sha256(raw).hexdigest())
            self.assertEqual(index, before)
        raw = b'{"units":{"1":{"id":1,"class_id":49},"2":{"id":2,"class_id":47}}}'
        with self.assertRaisesRegex(ValueError, "changed"):
            world.bind_classes(index, raw, "0"*64)
        self.assertEqual(index, before)
        world.bind_classes(index, raw, sha256(raw).hexdigest())
        self.assertEqual([d["class_id"] for d in index["types"].values()], [49, 47])

    def test_audited_openings_and_balance(self):
        world.verify(self.receipt, self.samples)
        original = json.loads(world.startup.RECEIPT.read_bytes())["samples"]
        profile = json.loads((world.RECORDS / "work-v1.json").read_bytes())
        for name, sample in self.samples.items():
            with self.subTest(name=name):
                self.assertTrue(sample["ok"] and sample["allow_approximate"] and sample["auto_gather"])
                self.assertTrue(sample["approximations"] and sample["strict_first_stop"])
                for field in ("inputs", "digest", "defines", "rules"):
                    self.assertEqual(sample[field], original[name][field])
                self.assertEqual(sample["engine_rules"], profile["rules"])
                self.assertEqual(sample["opening_digest"], profile["openings"])
                self.assertEqual((sample["end_tick"], sample["scans"]), (360, 181))
                self.assertEqual(sample["resource_order"], ["food", "wood", "gold", "stone"])
                self.assertEqual(sample["initial_stock"], [200, 200, 100, 150])
                self.assertFalse(sample["rejected"])
                self.assertTrue(sample["blocked"])
                balance = list(sample["initial_stock"])
                for key, sign in (("spent", -1), ("refund", 1), ("delivered", 1)):
                    amounts = sample["accounts"].get(key, [0]*4)
                    self.assertEqual(len(amounts), 4)
                    balance = [a + sign*b for a, b in zip(balance, amounts)]
                self.assertEqual(balance, sample["final_stock"])

    def test_progress_and_negative_controls(self):
        core, net, im, re = (self.samples[k] for k in ("core060", "net075", "mirror010f", "rehoboam180k"))
        self.assertEqual(net["order_digest"], core["order_digest"])
        self.assertNotEqual(net["xs_calls"], core["xs_calls"])
        self.assertEqual(im["deliveries"], 0)
        self.assertNotIn("collected", im["accounts"])
        self.assertGreater(im["worker_observations"]["move"], 0)
        self.assertEqual(re["accepted"]["gather"], 4)
        self.assertNotIn("helper/gather", re["accepted"])
        self.assertEqual(re["accounts"]["delivered"], [110, 0, 0, 0])
        self.assertEqual(re["deliveries"], 11)
        self.assertEqual(sum(c["item"] == "villager" for c in re["completed"]), 1)

    def test_cannot_promote_a_fixture_or_hide_changed_receipts(self):
        item = deepcopy(self.samples["core060"])
        item["accounts"]["delivered"][0] += 1
        for actual in ({"core060": item}, {}, {"unknown": self.samples["core060"]}):
            with self.assertRaises(ValueError):
                world.verify(self.receipt, actual)
        self.samples["net075"]["training_eligible"] = True
        with self.assertRaises(ValueError):
            world.verify(self.receipt, {"official": self.samples["official"]})
        self.receipt["samples_sha256"] = world.startup.digest(self.samples)
        with self.assertRaises(ValueError):
            world.verify(self.receipt, self.samples)
