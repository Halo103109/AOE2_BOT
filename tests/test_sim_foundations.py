"""Teacher-inspired contrasts are deterministic View policies, never authentic game demos."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

from sim import Order, Rules
from tools import sim_foundations as lab, sim_foundations_review as review, site_agents as agents


class BuildingStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = lab.protocol()
        cls.rules = Rules.load()
        cls.data = json.loads(lab.PROTOCOL.with_name("results-v1.json").read_bytes())

    def case(self, **opts):
        spec = next(
            c for c in lab.fixtures.cases(self.plan) if all(c.get(k) == v for k, v in opts.items())
        )
        return lab.fixtures.prepare(spec, self.plan, False, self.rules)

    def test_frozen_public_metrics(self):
        r = review.review(self.data)
        self.assertEqual(self.data["checks"]["pairs"], 264)
        self.assertEqual(self.data["checks"]["directions"], 528)
        self.assertEqual(self.data["checks"]["rejected"], 0)
        support = r["assist"]["all"]
        self.assertEqual(support["lower_hp"]["completed"], 32)
        self.assertEqual(support["keep"]["completed"], 16)
        self.assertLess(support["lower_hp"]["wood"], support["keep"]["wood"])
        self.assertGreater(support["lower_hp"]["loss_workers"], support["keep"]["loss_workers"])
        attack = r["raid"]["all"]
        self.assertEqual(attack["structure"]["completed"], 24)
        self.assertEqual(attack["working"]["first_order"]["decoy"], 8)
        self.assertEqual(attack["working_near"]["loss_builders"], 48)
        self.assertEqual(attack["working_near"]["status"], {"unstaffed": 24})
        self.assertEqual(attack["working_near"]["delay_through_cutoff_s"], 432)
        self.assertEqual(r["raid"]["pikes=2"]["working_near"]["rider_hp"], 1728)
        self.assertEqual(r["raid"]["pikes=0"]["working_near"]["rider_hp"], 0)

    def test_no_hidden_allied_or_finished_site_targets(self):
        s = self.case(study="raid", decoy="adjacent", pikes=0)
        v = s.w.observe(s.away)

        def strike(v, method="working_near"):
            return [o for o in agents.raid(v, s.case["kind"], method, 3, 3.3) if o.verb == "attack"]

        self.assertEqual(len(strike(v)), 2)
        for invalid in (
            replace(v, visible=(), memory=v.visible),
            replace(v, allies=(*v.allies, s.home)),
            replace(v, building_workers=()),
            replace(v, visible=tuple(replace(u, finished=True) for u in v.visible)),
            replace(
                v, visible=tuple(replace(u, owner=909) if u.kind == "villager" else u for u in v.visible)
            ),
        ):
            self.assertFalse(strike(invalid))
        self.assertNotEqual(strike(v), strike(v, "nearest"))
        with self.assertRaisesRegex(ValueError, "foreign"):
            lab.game.legal(v, (Order(v.own[0].id, "attack", s.decoy),))

    def test_only_available_woodcutters_reassigned(self):
        s = self.case(study="assist", pressure="late")
        v = s.w.observe(s.home)
        a = agents.dispatch(v, s.case["kind"], "lower_hp")
        self.assertEqual({o.actor for o in a}, set(s.reserves))
        self.assertEqual({o.target for o in a}, {s.sites["late"]})
        self.assertEqual(a, agents.dispatch(v, s.case["kind"], "pressure"))
        invalid = replace(
            v,
            own=tuple(
                replace(u, order=Order(u.id, "attack", 99)) if u.id == a[0].actor else u for u in v.own
            ),
        )
        self.assertEqual(len(agents.dispatch(invalid, s.case["kind"], "lower_hp")), 2)
        self.assertFalse(agents.dispatch(v, "castle", "lower_hp"))
        self.assertFalse(agents.dispatch(v, s.case["kind"], "keep"))

    def test_reseed_and_order_replay_from_disk_format(self):
        s = self.case(study="raid", decoy="reseeding", pikes=2, kind="castle")
        self.assertEqual(s.w.counts["reseeding"], 1)
        seen = lab.game.play(s, self.plan, "working")
        filtered = lab.game.play(s, self.plan, "working_near")
        self.assertEqual(seen["metrics"]["first_order"], "decoy")
        self.assertEqual(filtered["metrics"]["first_order"], "builder")
        self.assertEqual(seen["initial"], filtered["initial"])
        replay = json.loads(json.dumps(filtered))
        lab.game.replay(s, replay)
        replay["orders"][0]["away"] = []
        with self.assertRaisesRegex(ValueError, "observations changed|playback mismatch"):
            lab.game.replay(s, replay)

    def test_unresolved_mirror_is_not_a_success(self):
        changed = deepcopy(self.data)
        changed["rows"][0]["members"][1]["metrics"]["keep"]["wood"] += 10
        with self.assertRaisesRegex(ValueError, "mirror"):
            review.review(changed)
        changed["rows"][0]["differences"] = {"keep": ["wood"]}
        with self.assertRaisesRegex(ValueError, "matching"):
            review.review(changed)
        changed["rows"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            review.review(changed)
