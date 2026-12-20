"""Search policy over frozen knight priors: neutral defaults, integer deltas, strict configs.

Tree priors use tiny synthetic trees fitted on made-up rows and loaded through
frozen_policy.load with test pins; they never pass as the sealed study.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from random import Random
import tempfile
import time
import unittest

from training.tactical_clone import archive, frozen_policy as fp, search_policy as sp
from training.tactical_clone.learner import fit, predict
from training.tactical_clone.tactics import decide

PLAN = fp.study()
FAR = fp.FAR


def observation(riders=2, workers=1, spears=0, pikes=0, tc=FAR, hp=100.0, loss=0,
                worker_range=12, spear_range=9, worker_hp=25):
    return dict(
        riders=riders, workers=workers, spears=spears, pikes=pikes,
        spears_per_rider=round(spears / max(1, riders), 4),
        worker_range=worker_range if workers and riders else FAR,
        worker_hp=worker_hp if workers else 0,
        spear_range=spear_range if spears and riders else FAR,
        tc_range=tc if riders else FAR, mean_hp=hp if riders else 0, recent_loss=loss)


def random_observation(rng, riders=None):
    riders = rng.randint(1, 4) if riders is None else riders
    spears = rng.choice([0, 0, 1, riders, 2 * riders])
    return observation(riders, rng.randint(0, 2), spears, rng.randint(0, spears),
                       rng.choice([FAR, rng.randint(0, 80), rng.randint(0, 300)]),
                       rng.choice([100.0, 50.0, 37.5, 4.0]), rng.choice([0, 0, rng.randint(1, 60)]),
                       rng.randint(0, 300), rng.choice([4, 16, 17, rng.randint(0, 300)]),
                       rng.choice([25, 5]))


def synthetic_rows(seed, n=40):
    rng, rows = Random(seed), []
    for _ in range(n):
        x = random_observation(rng)
        label = "withdraw" if x["spears"] or x["tc_range"] < 60 else (
            "raid" if x["workers"] else "front")
        rows.append(dict(x=x, label=label))
    return rows


def tiny(seed):
    return fit(synthetic_rows(seed), PLAN["features"], list(fp.ACTIONS),
               dict(PLAN["learner"], max_depth=2))


def bundle_in(folder, model, shuffled):
    folder = Path(folder)
    pins = dict(examples="0" * 64)
    pins["model"] = archive.store(folder / "fit/model.json", model)
    pins["shuffled"] = archive.store(folder / "fit/shuffled.json", shuffled)
    pins["environment"] = archive.store(folder / "environment.json", dict(
        schema="tactical-clone.snapshot.v1", phase="study", revision=fp.PINS["engine"]))
    pins["lock"] = archive.store(folder / "fit/lock.json", dict(
        inputs=pins["examples"], weights=pins["model"], environment=pins["environment"],
        train=dict(shuffled_weights=pins["shuffled"])))
    return fp.load(folder, pins=pins)


def reference(prior_action, deltas, x):
    """Independent restatement of the documented scoring and tie rule."""
    score = {a: sp.BASE * (a == prior_action) for a in fp.ACTIONS}
    for (_, test), row in zip(sp.BUCKETS, deltas):
        if test(x):
            for a, d in zip(fp.ACTIONS, row):
                score[a] += d
    top = max(score.values())
    for a in (prior_action, *sp.TIE):
        if score[a] == top:
            return a


def with_deltas(prior, **rows):
    config = sp.default(prior)
    for name, row in rows.items():
        config["deltas"][sp.NAMES.index(name)] = list(row)
    return config


class Defaults(unittest.TestCase):
    def test_shape_and_json_round_trip(self):
        self.assertLess(len(sp.BUCKETS) * len(fp.ACTIONS), 24)
        self.assertEqual(set(sp.PRIORS), set(fp.POLICIES))
        for prior in sp.PRIORS:
            config = sp.default(prior)
            self.assertEqual(config["features"], PLAN["features"])
            self.assertEqual(config["actions"], list(fp.ACTIONS))
            text = json.dumps(config, sort_keys=True)
            self.assertEqual(sp.check(sp.parse(text), PLAN), config)
        for bad in ("teacher", None, "Manual", ["manual"]):
            with self.assertRaises(ValueError):
                sp.default(bad)

    def test_rule_priors_reproduced_on_every_commandable_observation(self):
        for prior in fp.RULES:
            choose = sp.build(PLAN, None, sp.default(prior))
            self.assertIsNone(choose.official)
            for seed in range(4):
                rng = Random(seed)
                for _ in range(500):
                    x = random_observation(rng)
                    self.assertEqual(choose(x), decide(prior, x))
                    self.assertEqual(choose(dict(reversed(list(x.items())))), choose(x))
        self.assertEqual(sp.build(PLAN, None, sp.default("manual"))(observation()), "raid")
        self.assertEqual(sp.build(PLAN, None, sp.default("manual"))(observation(spears=1)),
                         "withdraw")

    def test_no_riders_returns_none_for_every_prior_and_config(self):
        rng = Random(3)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = bundle_in(tmp, tiny(0), tiny(1))
            for prior in sp.PRIORS:
                config = sp.default(prior)
                config["deltas"] = [[rng.randint(-sp.LIMIT, sp.LIMIT) for _ in range(3)]
                                    for _ in sp.NAMES]
                for cfg in (sp.default(prior), config):
                    choose = sp.build(PLAN, bundle, cfg)
                    for spears in (0, 3):
                        self.assertIsNone(choose(observation(riders=0, spears=spears)))


class TreePriors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)

    def test_missing_weights_are_never_replaced(self):
        for prior in fp.TREES:
            with self.assertRaisesRegex(fp.Unavailable, "needs frozen_policy.load"):
                sp.build(PLAN, None, sp.default(prior))
        with self.assertRaises(fp.Unavailable):
            fp.load(self.run / "absent")

    def test_default_reproduces_each_tree_across_seeds(self):
        for seed in range(5):
            model, control = tiny(seed), tiny(seed + 100)
            bundle = bundle_in(self.run / str(seed), model, control)
            clone = sp.build(PLAN, bundle, sp.default("clone"))
            shuffled = sp.build(PLAN, bundle, sp.default("shuffled"))
            self.assertIs(clone.official, False)
            rng = Random(500 + seed)
            for _ in range(300):
                x = random_observation(rng)
                self.assertEqual(clone(x), predict(model, x))
                self.assertEqual(shuffled(x), predict(control, x))
                self.assertEqual(clone(x), fp.query(x, PLAN, bundle)["policies"]["clone"]["action"])

    def test_bundle_must_be_verified_and_unchanged(self):
        bundle = bundle_in(self.run / "a", tiny(0), tiny(1))
        for fake in (dict(models=bundle.models), "bundle", 0):
            with self.assertRaisesRegex(ValueError, "frozen_policy.load"):
                sp.build(PLAN, fake, sp.default("manual"))
        other = deepcopy(PLAN)
        other["features"] = list(reversed(other["features"]))
        with self.assertRaisesRegex(ValueError, "another plan"):
            sp.build(PLAN, replace(bundle, plan=other), sp.default("clone"))
        with self.assertRaisesRegex(ValueError, "changed after verification"):
            sp.build(PLAN, replace(bundle, models=dict(clone=bundle.models["clone"])),
                     sp.default("shuffled"))
        tampered = bundle_in(self.run / "b", tiny(2), tiny(3))
        tampered.models["shuffled"]["root"]["predict"] = "raid"
        with self.assertRaisesRegex(ValueError, "changed after verification"):
            sp.build(PLAN, tampered, sp.default("shuffled"))
        sp.build(PLAN, tampered, sp.default("clone"))  # the untouched tree still loads

    def test_edits_after_build_do_not_leak_in(self):
        model = tiny(4)
        bundle = bundle_in(self.run / "c", model, tiny(5))
        config = sp.default("clone")
        choose = sp.build(PLAN, bundle, config)
        xs = [random_observation(Random(i)) for i in range(200)]
        before = [choose(x) for x in xs]
        root = bundle.models["clone"]["root"]
        root.clear()
        root.update(predict="front", samples=5, counts=dict(front=5))
        config["deltas"][0] = [3, 3, 3]
        config["prior"] = "blind"
        self.assertEqual([choose(x) for x in xs], before)
        self.assertEqual(before, [predict(model, x) for x in xs])


class Deltas(unittest.TestCase):
    def test_flip_tie_and_conservative_order(self):
        odds = observation(riders=2, spears=2, pikes=1, spear_range=30, workers=0)
        cfg = with_deltas("blind", outnumbered=(0, 0, 2), pikes_seen=(0, 0, 2))
        self.assertEqual(sp.build(PLAN, None, cfg)(odds), "front")  # 4:4 tie keeps the prior
        cfg = with_deltas("blind", outnumbered=(0, 0, 2), pikes_seen=(0, 0, 2),
                          spears_close=(0, 0, 1))
        self.assertEqual(sp.build(PLAN, None, cfg)(odds), "front")  # 30 > NEAR: not active
        self.assertEqual(sp.build(PLAN, None, cfg)(dict(odds, spear_range=16)), "withdraw")
        sunk = dict(outnumbered=(-2, 0, 0), pikes_seen=(-2, 0, 0))
        x = observation(riders=2, spears=2, pikes=2, spear_range=40, workers=1)
        cases = [((0, 1, 1), "withdraw"), ((0, 2, 1), "raid"), ((0, 0, 0), "front"),
                 ((0, -1, -1), "front"), ((1, 1, 1), "front")]
        for row, expect in cases:
            with self.subTest(row=row):
                choose = sp.build(PLAN, None, with_deltas("blind", workers_seen=row, **sunk))
                self.assertEqual(choose(x), expect)
        cfg = with_deltas("withdraw", wounded=(-3, -3, -3))
        self.assertEqual(sp.build(PLAN, None, cfg)(observation(hp=50.0)), "withdraw")

    def test_each_bucket_reads_only_its_public_feature(self):
        calm = observation(riders=3, workers=0, spears=0, hp=100.0, tc=FAR)
        hits = dict(outnumbered=dict(spears=3, spears_per_rider=1.0, spear_range=60),
                    spears_close=dict(spears=1, spears_per_rider=0.3333, spear_range=16),
                    pikes_seen=dict(spears=1, pikes=1, spears_per_rider=0.3333, spear_range=60),
                    tc_danger=dict(tc_range=40), bleeding=dict(recent_loss=1),
                    wounded=dict(mean_hp=50.0),
                    workers_seen=dict(workers=1, worker_range=200, worker_hp=5))
        for name, change in hits.items():
            x = fp.features(dict(calm, **change), PLAN)
            active = [n for n, test in sp.BUCKETS if test(x)]
            self.assertEqual(active, [name])
            choose = sp.build(PLAN, None, with_deltas("blind", **{name: (-2, 3, 0)}))
            self.assertEqual(choose(x), "raid")  # one bucket flips: 2 < 3
            tie = sp.build(PLAN, None, with_deltas("blind", **{name: (-2, 2, 0)}))
            self.assertEqual(tie(x), "front")
            self.assertEqual(choose(calm), "front")

    def test_random_configs_match_reference_across_priors_and_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = bundle_in(tmp, tiny(8), tiny(9))
            for seed in range(6):
                rng = Random(seed)
                for prior in sp.PRIORS:
                    deltas = [[rng.randint(-sp.LIMIT, sp.LIMIT) for _ in range(3)]
                              for _ in sp.NAMES]
                    cfg = sp.default(prior)
                    cfg["deltas"] = deepcopy(deltas)
                    choose = sp.build(PLAN, bundle, cfg)
                    for _ in range(150):
                        x = random_observation(rng)
                        first = (predict(bundle.models[prior], x) if prior in fp.TREES
                                 else decide(prior, x))
                        self.assertEqual(choose(x), reference(first, deltas, x))

    def test_single_choose_is_cheap(self):
        cfg = sp.default("manual")
        cfg["deltas"] = [[1, -2, 3]] * len(sp.NAMES)
        choose = sp.build(PLAN, None, cfg)
        xs = [random_observation(Random(i)) for i in range(2000)]
        start = time.perf_counter()
        for x in xs:
            choose(x)
        self.assertLess((time.perf_counter() - start) / len(xs), 1e-3)


class Strictness(unittest.TestCase):
    def test_illegal_configs_are_refused(self):
        good = sp.default("manual")
        bad = [None, [], "manual", {k: v for k, v in good.items() if k != "deltas"},
               dict(good, extra=1), dict(good, schema="v0"), dict(good, prior="teacher"),
               dict(good, prior=["manual"]), dict(good, actions=list(reversed(fp.ACTIONS))),
               dict(good, actions=["front", "raid"]),
               dict(good, features=list(reversed(PLAN["features"]))),
               dict(good, features=PLAN["features"][:-1] + ["seed"]),
               dict(good, buckets=list(reversed(sp.NAMES))), dict(good, buckets=sp.NAMES[:-1]),
               dict(good, deltas=good["deltas"][:-1]), dict(good, deltas="0"),
               dict(good, deltas=tuple(good["deltas"]))]
        self.assertEqual((sp.BASE, sp.LIMIT), (4, 3))  # documented format, not tunable
        for value in (True, 1.0, float("nan"), float("inf"), -float("inf"), 4, -4,
                      "1", None, [0]):
            rows = deepcopy(good["deltas"])
            rows[2][1] = value
            bad.append(dict(good, deltas=rows))
        rows = deepcopy(good["deltas"])
        rows[0] = [0, 0]
        bad.append(dict(good, deltas=rows))
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                sp.build(PLAN, None, config)
        edge = deepcopy(good)
        edge["deltas"][2] = [sp.LIMIT, -sp.LIMIT, 0]
        sp.build(PLAN, None, edge)
        for text in ('{"deltas": NaN}', '{"deltas": Infinity}', '{"deltas": -Infinity}'):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                sp.parse(text)

    def test_unsealed_plan_and_bad_observations(self):
        plan = deepcopy(PLAN)
        plan["roles"]["mounted"] = "cavalier"
        for p in (plan, None, {}):
            with self.assertRaisesRegex(ValueError, "sealed plan"):
                sp.build(p, None, sp.default("manual"))
        choose = sp.build(PLAN, None, with_deltas("manual", bleeding=(1, 0, 0)))
        good = observation(spears=2, pikes=1)
        for x in (dict(good, seed=866611), dict(good, layout="q1"), dict(good, crew=8),
                  dict(good, mean_hp=float("nan")), dict(good, recent_loss=float("inf")),
                  dict(good, riders=True), dict(good, pikes=3), "riders=2", None,
                  {k: v for k, v in good.items() if k != "recent_loss"}):
            with self.subTest(x=x), self.assertRaises(ValueError):
                choose(x)


if __name__ == "__main__":
    unittest.main()
