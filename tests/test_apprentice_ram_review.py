from copy import deepcopy
from itertools import product
import json
import unittest

from training.apprentice import ram_review
from training.apprentice.ram_review import diagnose

from training.apprentice import battle, doctrine

MENU = ("keep", "guard", "withdraw", "attack_economy", "attack_building")


def episode(steps, fired=0, dealt=0):
    """steps: (action, issued, melee_ct[, legal]) per decision; ticks advance by 12."""
    trace, decisions = [], []
    for i, (action, issued, melee, *legal) in enumerate(steps):
        x = dict(enemy_melee_threat_dist_ct=melee, self_hp_pct=100)
        trace.append(dict(topic="siege", group="arena:t", x=x, legal=list(legal[0] if legal else MENU)))
        decisions.append((12 * i, action, issued))
    return trace, dict(outcome=dict(fired=fired, dealt=dealt), issued=sum(d[2] for d in decisions),
                       decisions=decisions, tick=12 * len(steps))


class Buckets(unittest.TestCase):
    def check(self, steps, bucket, **kw):
        result = diagnose(*episode(steps, **kw))
        self.assertEqual((result["bucket"], bucket in ram_review.BUCKETS), (bucket, True))
        return result

    def test_priority_order(self):
        both = [("attack_building", True, 99999), ("withdraw", True, 200)]
        self.check(both, "fired", fired=2)
        r = self.check(both, "assault_and_withdraw")
        self.assertEqual((r["withdraw_after_assault"], r["intercept_steps"]), (1, 1))
        self.check([("attack_building", True, 99999)], "assault_no_fire")
        r = self.check([("withdraw", True, 99999)], "withdraw_no_assault")
        self.assertEqual(r["target_steps"], 1)
        self.check([("guard", True, 99999)], "target_no_assault")
        self.check([("guard", True, 99999, ("keep", "guard", "withdraw"))], "no_target")
        r = self.check([("withdraw", True, 250), ("attack_building", True, 400)], "assault_and_withdraw")
        self.assertEqual(r["withdraw_after_assault"], 0)

    def test_fire_comes_only_from_outcome_and_continued_attack_counts(self):
        self.assertEqual(self.check([("attack_building", True, 9)], "fired", fired=4, dealt=0)["fired"], 4)
        self.check([("attack_building", True, 99999)], "assault_no_fire", fired=0, dealt=30)
        menu = ("keep", "guard", "withdraw", "attack_defense", "attack_production")
        r = self.check([("attack_production", True, 99999, menu), ("attack_production", False, 99999, menu),
                        ("attack_defense", False, 99999, menu)], "assault_no_fire")
        self.assertEqual((r["assault_steps"], r["assault_orders"], r["issued"]), (3, 1, 1))

    def test_intercept_threshold_matches_doctrine(self):
        r = diagnose(*episode([("guard", True, 299), ("keep", False, 300), ("keep", False, 99999)]))
        self.assertEqual(r["intercept_steps"], 1)
        x = dict(home_dist_ct=800, enemy_in_reach=0, defense_fire_margin_ct=99999, ally_same_medium_near=0,
                 enemy_threatening_here=0, recent_loss=0, self_hp_pct=100, primary_is_market=0)
        for melee, expected in [(ram_review.INTERCEPT_CT-1, "withdraw"),
                                (ram_review.INTERCEPT_CT, "attack_building")]:
            x["enemy_melee_threat_dist_ct"] = melee
            self.assertEqual(doctrine.advise("siege", x, MENU), expected)

    def test_json_round_trip_and_no_mutation(self):
        trace, report = episode([("attack_building", True, 100), ("keep", False, 9), ("withdraw", True, 90)])
        frozen = deepcopy((trace, report))
        result = diagnose(trace, report)
        self.assertEqual((trace, report), frozen)
        self.assertEqual(diagnose(*json.loads(json.dumps([trace, report]))), result)
        self.assertEqual(diagnose(tuple(trace), report), result)
        counts = {k: v for k, v in result.items() if k not in ("group", "bucket")}
        self.assertTrue(len(counts) == 9 and all(type(v) is int and v >= 0 for v in counts.values()))


class Invalid(unittest.TestCase):
    def test_rejections(self):
        def broken(change):
            trace, report = episode([("attack_building", True, 100), ("withdraw", True, 200)])
            change(trace, report)
            with self.assertRaises(ValueError):
                diagnose(trace, report)
        for change in (
                lambda t, r: t.clear(), lambda t, r: t.pop(), lambda t, r: t[0].update(topic="cavalry"),
                lambda t, r: t[1].update(group="arena:other"), lambda t, r: t[0].update(legal=["keep"] * 2),
                lambda t, r: t[0]["x"].pop("enemy_melee_threat_dist_ct"),
                lambda t, r: t[0]["x"].update(enemy_melee_threat_dist_ct=-1),
                lambda t, r: r["decisions"].__setitem__(1, (24, "attack_defense", True)),
                lambda t, r: r["decisions"].__setitem__(1, (0, "withdraw", True)),
                lambda t, r: r["decisions"].__setitem__(1, (24, "withdraw", 1)),
                lambda t, r: r["decisions"].__setitem__(1, (24, "keep", True)),
                lambda t, r: r["decisions"].__setitem__(1, (24, "withdraw")),
                lambda t, r: r.update(issued=1), lambda t, r: r.update(tick=6),
                lambda t, r: r["outcome"].update(fired=True), lambda t, r: r["outcome"].pop("fired")):
            broken(change)
        for args in (([], {}), (None, {}), (episode([("keep", False, 1)])[0], [])):
            self.assertRaises(ValueError, diagnose, *args)


class RealPlay(unittest.TestCase):
    def test_play_outputs_reconcile(self):
        policies = (doctrine.advise, lambda topic, x, legal: "withdraw", battle.blind)
        for index, variant, mirror, (p, policy) in product(range(6), range(4), (0, 1), enumerate(policies)):
            trace = []
            _, report = battle.play("siege", index, variant, policy, mirror=bool(mirror), trace=trace)
            r = diagnose(trace, report)
            self.assertEqual(diagnose(*json.loads(json.dumps([trace, report]))), r)
            self.assertEqual((r["fired"], r["steps"]), (report["outcome"]["fired"], len(trace)))
            self.assertLessEqual(r["assault_orders"], min(r["assault_steps"], r["issued"]))
            self.assertLessEqual(r["assault_steps"], r["target_steps"])
            if p == 1:
                self.assertEqual((r["withdraw_steps"], r["assault_steps"]), (r["steps"], 0))
                self.assertIn(r["bucket"], ("fired", "withdraw_no_assault"))
