"""Offline unit tests for training.apprentice.grace."""
from random import Random
import unittest
from training.apprentice.grace import wrap

LEGAL = ["keep", "guard", "withdraw", "attack_economy", "attack_second_worker", "attack_threat"]


def _x(**kw):
    return {"busy_fighting": 1, "self_hp_pct": 51, "defense_fire_margin_ct": 76, "worker_path_margin": 76,
            "second_path_margin": 76, "enemy_spear_near": 2, "enemy_spear_dist_ct": 90, **kw}


def _seq(*actions):
    it, calls = iter(actions), []
    def choose(topic, x, legal):
        calls.append((topic, dict(x), list(legal)))
        return next(it)
    return choose, calls


class GraceTests(unittest.TestCase):
    def test_both_workers_boundaries_and_consecutive(self):
        for act, other in (("attack_economy", "second_path_margin"), ("attack_second_worker", "worker_path_margin")):
            choose, calls = _seq(act, "withdraw")
            p = wrap(choose)
            self.assertEqual((p("cavalry", _x(), list(LEGAL)), p("cavalry", _x(**{other: -50}), list(LEGAL))), (act, "keep"))
            self.assertEqual(len(calls), 2)
        p = wrap(_seq("attack_economy", "attack_second_worker", "withdraw")[0])
        self.assertEqual([p("cavalry", _x(worker_path_margin=-50), list(LEGAL)) for _ in range(3)],
                         ["attack_economy", "attack_second_worker", "keep"])
        for x, leg, prev_act in [
            (_x(self_hp_pct=50), LEGAL, "attack_economy"), (_x(defense_fire_margin_ct=75), LEGAL, "attack_economy"),
            (_x(worker_path_margin=75), LEGAL, "attack_economy"), (_x(second_path_margin=75), LEGAL, "attack_second_worker"),
            (_x(busy_fighting=0), LEGAL, "attack_economy"), (_x(busy_fighting=2), LEGAL, "attack_economy"),
            (_x(), ["keep", "withdraw", "attack_second_worker"], "attack_economy"),
            (_x(), ["keep", "withdraw", "attack_economy"], "attack_second_worker"),
            (_x(), ["guard", "withdraw", "attack_economy"], "attack_economy"),
            (_x(), LEGAL, "attack_threat"), (_x(), LEGAL, "guard"), (_x(), LEGAL, "keep")]:
            p = wrap(_seq(prev_act, "withdraw")[0])
            self.assertEqual((p("cavalry", _x(), list(LEGAL)), p("cavalry", x, list(leg))), (prev_act, "withdraw"))
        for acts, xs, want in [
            (("withdraw", "attack_economy", "guard", "withdraw"), [_x()] * 4, ["withdraw", "attack_economy", "guard", "withdraw"]),
            (("attack_economy", "withdraw", "withdraw", "attack_second_worker", "withdraw"), [_x()] * 5,
             ["attack_economy", "keep", "withdraw", "attack_second_worker", "withdraw"]),
            (("attack_economy", "withdraw", "attack_second_worker", "withdraw", "withdraw"),
             [_x(), _x(self_hp_pct=50), _x(), _x(), _x()], ["attack_economy", "withdraw", "attack_second_worker", "keep", "withdraw"])]:
            p = wrap(_seq(*acts)[0])
            self.assertEqual([p("cavalry", x, list(LEGAL)) for x in xs], want)

    def test_isolation_input_protection_and_non_cavalry(self):
        count = 0
        def mutating(topic, x, legal):
            nonlocal count
            count += 1
            x.clear()
            legal[:] = ["bogus"]
            return "attack_economy" if count % 2 else "withdraw"
        a, b, x_in, leg_in = wrap(mutating), wrap(mutating), _x(), list(LEGAL)
        self.assertEqual((a("cavalry", x_in, leg_in), b("cavalry", x_in, leg_in), a("cavalry", x_in, leg_in),
                          a("cavalry", x_in, leg_in)), ("attack_economy", "withdraw", "attack_economy", "keep"))
        self.assertEqual((x_in, leg_in, count), (_x(), LEGAL, 4))
        for topic in ("siege", "naval"):
            p = wrap(_seq("attack_economy", "withdraw", "attack_second_worker", "withdraw")[0])
            self.assertEqual([p(topic, {}, list(LEGAL)) for _ in range(4)],
                             ["attack_economy", "withdraw", "attack_second_worker", "withdraw"])

    def test_bad_returns_inputs_missing_fields_and_multiseed(self):
        self.assertRaises(TypeError, wrap, "not-callable")
        self.assertRaises(ValueError, wrap(lambda t, x, l: (l.append("bogus"), "bogus")[1]), "cavalry", _x(), list(LEGAL))
        for bad in ("bogus", "", None, 0, True, [], type("S", (str,), {})("withdraw")):
            p = wrap(_seq("attack_economy", bad, "withdraw")[0])
            self.assertEqual(p("cavalry", _x(), list(LEGAL)), "attack_economy")
            self.assertRaises(ValueError, p, "cavalry", _x(), list(LEGAL))
            self.assertEqual(p("cavalry", _x(), list(LEGAL)), "keep")
        choose, calls = _seq("keep")
        for args in [("", _x(), LEGAL), (None, _x(), LEGAL), ("cavalry", [], LEGAL), ("cavalry", {1: 2}, LEGAL),
                     ("cavalry", _x(), ()), ("cavalry", _x(), []), ("cavalry", _x(), ["keep", "keep"]), ("cavalry", _x(), [1])]:
            self.assertRaises(ValueError, wrap(choose), *args)
        self.assertEqual(calls, [])
        for act, key in [("attack_economy", k) for k in ("busy_fighting", "self_hp_pct", "defense_fire_margin_ct", "worker_path_margin")] + [
                         ("attack_second_worker", "second_path_margin")]:
            p = wrap(_seq(act, "withdraw", "withdraw")[0])
            self.assertEqual(p("cavalry", _x(), list(LEGAL)), act)
            self.assertRaises(ValueError, p, "cavalry", {k: v for k, v in _x(busy_fighting=int(key == "busy_fighting")).items() if k != key}, list(LEGAL))
            self.assertEqual(p("cavalry", _x(), list(LEGAL)), "keep")
        for bad_val in (True, False, 51.0, "51", None):
            p = wrap(_seq("attack_economy", "withdraw")[0])
            self.assertEqual(p("cavalry", _x(), list(LEGAL)), "attack_economy")
            self.assertRaises(ValueError, p, "cavalry", _x(self_hp_pct=bad_val), list(LEGAL))
        for seed in range(25):
            rng, topic = Random(seed), ("cavalry", "cavalry", "siege", "naval")[seed % 4]
            steps = [(_x(busy_fighting=rng.choice((0, 1)), self_hp_pct=rng.choice((40, 50, 51, 80)),
                         defense_fire_margin_ct=rng.choice((50, 75, 76, 200)), worker_path_margin=rng.choice((50, 75, 76, 200)),
                         second_path_margin=rng.choice((50, 75, 76, 200))),
                      leg := ([a for a in LEGAL if rng.random() > 0.2] or ["withdraw"]), rng.choice(leg)) for _ in range(12)]
            p, prev, used = wrap(_seq(*(a for _, _, a in steps))[0]), None, False
            for x, leg, raw in steps:
                m = "worker_path_margin" if prev == "attack_economy" else "second_path_margin"
                hit = (not used and topic == "cavalry" and raw == "withdraw" and prev in ("attack_economy", "attack_second_worker")
                       and prev in leg and "keep" in leg and x["busy_fighting"] == 1 and x["self_hp_pct"] > 50
                       and x["defense_fire_margin_ct"] > 75 and x[m] > 75)
                prev, used = ("keep", True) if hit else (raw, used)
                self.assertEqual(p(topic, dict(x), list(leg)), prev)
