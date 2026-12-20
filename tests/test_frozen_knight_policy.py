"""Frozen knight policy entry point: digests, order, observations, seats and layouts.

Synthetic weights below are tiny trees fitted on made-up rows. They only exercise
the loader and are never accepted under the sealed study pins.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
import unittest

from training.tactical_clone import archive, frozen_policy as fp
from training.tactical_clone.learner import fit, predict
from training.tactical_clone.tactics import decide

PLAN = fp.study()
FEATURES = PLAN["features"]
FAR = fp.FAR


def observation(riders=2, workers=1, spears=0, pikes=0, tc=FAR, hp=100.0, loss=0,
                worker_range=12, spear_range=9, worker_hp=25):
    return dict(
        riders=riders, workers=workers, spears=spears, pikes=pikes,
        spears_per_rider=round(spears / max(1, riders), 4),
        worker_range=worker_range if workers and riders else FAR,
        worker_hp=worker_hp if workers else 0,
        spear_range=spear_range if spears and riders else FAR,
        tc_range=tc if riders else FAR, mean_hp=hp if riders else 0, recent_loss=loss,
    )


def random_observation(rng):
    riders = rng.randint(1, 4)
    spears = rng.choice([0, 0, 1, 2 * riders])
    workers = rng.randint(0, 1)
    return observation(riders, workers, spears, rng.randint(0, spears),
                       rng.choice([FAR, rng.randint(0, 300)]), rng.choice([100.0, 37.5, 4.0]),
                       rng.randint(0, 60), rng.randint(0, 300), rng.randint(0, 300),
                       rng.choice([25, 5]))


def synthetic_rows(seed, n=40):
    rng, rows = Random(seed), []
    for _ in range(n):
        x = random_observation(rng)
        label = "withdraw" if x["spears"] or x["tc_range"] < 60 else (
            "raid" if x["workers"] else "front")
        rows.append(dict(x=x, label=label))
    return rows


def write_run(folder, model, shuffled=None, env=None, lock=None):
    """Lay out a run directory like study.run does and return matching pins."""
    folder = Path(folder)
    pins = dict(examples="0" * 64)
    pins["model"] = archive.store(folder / "fit/model.json", model)
    pins["shuffled"] = archive.store(folder / "fit/shuffled.json", shuffled or model)
    pins["environment"] = archive.store(folder / "environment.json", env or dict(
        schema="tactical-clone.snapshot.v1", phase="study", revision=fp.PINS["engine"]))
    pins["lock"] = archive.store(folder / "fit/lock.json", lock or dict(
        inputs=pins["examples"], weights=pins["model"], environment=pins["environment"],
        train=dict(shuffled_weights=pins["shuffled"])))
    return pins


def tiny(seed=0, **change):
    settings = dict(PLAN["learner"], max_depth=2, **change)
    return fit(synthetic_rows(seed), FEATURES, list(fp.ACTIONS), settings)


def chain(depth, leaf=5):
    """A valid-looking tree that is deeper than the plan allows."""
    node = dict(predict="withdraw", samples=leaf, counts=dict(withdraw=leaf))
    for level in range(depth):
        left = dict(predict="front", samples=leaf, counts=dict(front=leaf))
        counts = dict(node["counts"])
        counts["front"] = counts.get("front", 0) + leaf
        n = node["samples"] + leaf
        node = dict(predict=max(fp.ACTIONS, key=lambda a: counts.get(a, 0)), samples=n,
                    counts=counts, split="riders", threshold=level + .5, gain=.1,
                    left=left, right=node)
    return dict(features=list(FEATURES), actions=list(fp.ACTIONS), root=node)


def cli(*args):
    return subprocess.run([sys.executable, "-B", "-E", "-S", "-m",
                           "training.tactical_clone.frozen_policy", *args],
                          cwd=archive.ROOT, capture_output=True, text=True, timeout=60)


class SealedManifest(unittest.TestCase):
    def test_pins_match_both_manifests(self):
        self.assertEqual(tuple(PLAN["actions"]), fp.ACTIONS)
        self.assertEqual(archive.stamp(archive.encoded(PLAN)), fp.PINS["plan"])

    def test_manifest_drift_is_refused(self):
        edits = [
            ("study-plan-v1.json", lambda d: d["actions"].reverse()),
            ("study-plan-v1.json", lambda d: d["features"].reverse()),
            ("study-v1.json", lambda d: d.update(model_sha256="1" * 64)),
            ("verification-v1.json", lambda d: d["cli"]["before_holdout"].update(lock_sha256="2" * 64)),
        ]
        for name, edit in edits:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                shutil.copytree(archive.ROOT / archive.PLANS, Path(tmp) / archive.PLANS)
                path = Path(tmp) / archive.PLANS / name
                data = json.loads(path.read_text(encoding="utf8"))
                edit(data)
                path.write_text(json.dumps(data), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "drift"):
                    fp.study(tmp)


class Loading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_missing_weights_are_unavailable_not_replaced(self):
        with self.assertRaisesRegex(fp.Unavailable, "not on this machine"):
            fp.load(self.run)
        out = fp.query(observation(), PLAN)
        self.assertEqual(set(out["unavailable"]), set(fp.TREES))
        self.assertEqual(set(out["policies"]), set(fp.RULES))
        self.assertIsNone(out["weights"])

    def test_synthetic_weights_never_pass_as_the_study(self):
        pins = write_run(self.run, tiny())
        bundle = fp.load(self.run, pins=pins)
        self.assertFalse(bundle.official)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            fp.load(self.run)
        result = cli("--run", str(self.run))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)["weights"], "invalid")
        empty = cli("--run", str(self.run / "absent"), "--features", json.dumps(observation()))
        self.assertEqual(empty.returncode, 3, empty.stderr)
        report = json.loads(empty.stdout)
        self.assertEqual(report["weights"], "unavailable")
        self.assertEqual(report["query"]["policies"]["manual"]["action"], "raid")
        self.assertNotIn("clone", report["query"]["policies"])

    def test_outputs_match_frozen_predictor_across_seeds(self):
        for seed in range(5):
            model, control = tiny(seed), tiny(seed + 100)
            folder = self.run / str(seed)
            bundle = fp.load(folder, pins=write_run(folder, model, control))
            rng = Random(1000 + seed)
            for _ in range(200):
                x = random_observation(rng)
                out = fp.query(x, PLAN, bundle, layout="t1")
                self.assertEqual(out["coverage"], "train")
                self.assertEqual(out["legal"], list(fp.ACTIONS))
                self.assertFalse(out["weights"]["official"])
                for name, row in out["policies"].items():
                    expect = predict(bundle.models[name], x) if name in fp.TREES else decide(name, x)
                    self.assertEqual(row["action"], expect)
                    self.assertEqual(len(row["scores"]), 3)
                    self.assertAlmostEqual(sum(row["scores"]), 1, places=5)
                    best = max(range(3), key=lambda i: row["scores"][i])
                    self.assertEqual(fp.ACTIONS[best], row["action"])
                self.assertEqual(out, fp.query(dict(reversed(list(x.items()))), PLAN, bundle, layout="t1"))

    def test_action_and_feature_order_and_tampering(self):
        base = tiny()
        cases = {
            "action order": dict(base, actions=list(reversed(fp.ACTIONS))),
            "feature order": dict(base, features=list(reversed(FEATURES))),
            "model fields": dict(base, crew=8),
        }
        root = deepcopy(base["root"])
        root["counts"]["front"] = root["counts"].get("front", 0) + 1
        cases["inconsistent tree node"] = dict(base, root=root)
        depth = PLAN["learner"]["max_depth"]
        fp._tree(chain(depth), PLAN)
        cases["invalid tree split"] = chain(depth + 1)
        cases["inconsistent tree node|small"] = chain(2, leaf=PLAN["learner"]["min_leaf"] - 1)
        for i, (message, model) in enumerate(cases.items()):
            with self.subTest(message):
                folder = self.run / f"m{i}"
                with self.assertRaisesRegex(ValueError, message):
                    fp.load(folder, pins=write_run(folder, model))
        for i, field in enumerate(("weights", "shuffled_weights", "environment", "inputs")):
            folder = self.run / f"lock{i}"
            pins = write_run(folder, base, tiny(7))
            lock = json.loads((folder / "fit/lock.json").read_text(encoding="utf8"))
            (lock["train"] if field == "shuffled_weights" else lock)[field] = "3" * 64
            (folder / "fit/lock.json").unlink()
            pins["lock"] = archive.store(folder / "fit/lock.json", lock)
            with self.subTest(field), self.assertRaisesRegex(ValueError, "lock"):
                fp.load(folder, pins=pins)
        folder = self.run / "phase"
        pins = write_run(folder, base, env=dict(phase="pilot2", revision=fp.PINS["engine"]))
        with self.assertRaisesRegex(ValueError, "phase"):
            fp.load(folder, pins=pins)
        folder = self.run / "bytes"
        pins = write_run(folder, base)
        with (folder / "fit/model.json").open("ab") as f:
            f.write(b" ")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            fp.load(folder, pins=pins)

    def test_symlinked_weights_are_refused(self):
        source = self.run / "src"
        pins = write_run(source, tiny())
        link = self.run / "link"
        shutil.copytree(source, link)
        (link / "fit/model.json").unlink()
        try:
            (link / "fit/model.json").symlink_to(source / "fit/model.json")
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlinks unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "regular file"):
            fp.load(link, pins=pins)

    def test_changed_weights_in_memory_are_caught(self):
        folder = self.run / "mem"
        bundle = fp.load(folder, pins=write_run(folder, tiny()))
        bundle.models["clone"]["root"]["predict"] = "front"
        bundle.models["clone"]["root"].pop("split", None)
        with self.assertRaisesRegex(ValueError, "changed after verification"):
            fp.query(observation(), PLAN, bundle)


class Observations(unittest.TestCase):
    def test_invalid_or_hidden_inputs_are_refused(self):
        good = observation(spears=2, pikes=1)
        fp.features(good, PLAN)
        bad = [
            {k: v for k, v in good.items() if k != "recent_loss"},
            dict(good, crew=8), dict(good, seed=866611), dict(good, layout="q1"),
            dict(good, riders=True), dict(good, mean_hp=float("nan")),
            dict(good, recent_loss=-1), dict(good, riders=2.0), dict(good, pikes=3),
            dict(good, spears_per_rider=0.5), observation(workers=0) | dict(worker_hp=5),
            dict(good, tc_range=FAR + 4), dict(good, spear_range=FAR),
            observation(workers=0) | dict(worker_range=12), observation(riders=0) | dict(mean_hp=50),
            observation(riders=0) | dict(tc_range=26), "riders=2", None,
        ]
        for x in bad:
            with self.subTest(x=x), self.assertRaises(ValueError):
                fp.query(x, PLAN)

    def test_no_riders_means_no_legal_action(self):
        out = fp.query(observation(riders=0, spears=3), PLAN)
        self.assertEqual(out["legal"], [])
        self.assertEqual({r["action"] for r in out["policies"].values()}, {None})

    def test_unknown_policy_and_unsealed_plan(self):
        for policies in (("clone", "teacher"), (), ("shuffle",)):
            with self.assertRaisesRegex(ValueError, "unknown policy"):
                fp.query(observation(), PLAN, policies=policies)
        plan = deepcopy(PLAN)
        plan["roles"]["mounted"] = "cavalier"
        with self.assertRaisesRegex(ValueError, "sealed plan"):
            fp.query(observation(), plan)


class SeatsAndLayouts(unittest.TestCase):
    def test_view_seat_mirror_and_hidden_crew(self):
        from sim import Rules
        from training.tactical_clone.battle import Layout, setup
        rules = Rules.load()
        fixture = Layout("f9", 866930, 7.25, -2.5, 2.875, 1.625, .5, 0, 9)
        for riders in (1, 2):
            for condition in ("empty", "occupied", "wall"):
                xs = []
                for reverse in (False, True):
                    w, pair = setup(PLAN, rules, fixture, riders,
                                    PLAN["variants"][condition], reverse)
                    view = w.observe(pair.player)
                    xs.append(fp.view_features(view, pair.player, PLAN))
                    with self.assertRaisesRegex(ValueError, "belongs to seat"):
                        fp.view_features(view, pair.opponent, PLAN)
                    with self.assertRaisesRegex(ValueError, "belongs to seat"):
                        fp.view_features(w.observe(pair.opponent), pair.player, PLAN)
                self.assertEqual(xs[0], xs[1], condition)
                if condition == "empty":
                    empty = xs[0]
                if condition == "occupied":
                    self.assertEqual(empty, xs[0])
        for args in ((dict(owner=1), 1), (view, 0), (view, "1")):
            with self.assertRaises(ValueError):
                fp.view_features(*args, PLAN)
        with self.assertRaises(ValueError):
            fp.view_features(view, view.owner, PLAN, previous_hp=float("inf"))

    def test_holdout_and_unregistered_layouts_cannot_train(self):
        train, held = PLAN["train"]["layouts"][0], PLAN["diagnostics"]["layouts"][0]
        self.assertEqual(fp.layout_split("t1", PLAN), "train")
        self.assertEqual(fp.layout_split(train, PLAN), "train")
        self.assertEqual(fp.layout_split("q4", PLAN), "holdout")
        self.assertEqual(fp.layout_split(["n1", held[1], *train[2:]], PLAN), "holdout")
        self.assertEqual(fp.layout_split(["n2", 1, *held[2:]], PLAN), "holdout")
        self.assertEqual(fp.layout_split("z9", PLAN), "unregistered")
        fp.trainable("t3", PLAN)
        for layout in ("q1", "z9", ["n3", held[1], *train[2:]]):
            with self.assertRaisesRegex(ValueError, "must not enter training"):
                fp.trainable(layout, PLAN)
        with self.assertRaisesRegex(ValueError, "mixes"):
            fp.layout_split(["n4", train[1], 1, 2, 3, 4, 5, 0, 8], PLAN)
        with self.assertRaises(ValueError):
            fp.layout_split(7, PLAN)


if __name__ == "__main__":
    unittest.main()
