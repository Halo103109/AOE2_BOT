"""Pure training tests and a subprocess control inside 052711b, never the moving sim."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from training.tactical_clone import archive
from training.tactical_clone.checks import privacy
from training.tactical_clone.learner import fit, predict
from training.tactical_clone.study import shuffle


def frozen_checks():
    """Called only from inside the disposable frozen snapshot."""
    plan, spec, _ = archive.frozen()
    from sim import Order, Rules
    from training.tactical_clone.battle import (
        Layout, aggregate, counterfactuals, episode, setup,
    )
    from training.tactical_clone.tactics import legal, orders, vector

    check = unittest.TestCase()
    rules, roles = Rules.load(), plan["roles"]
    check.assertEqual(rules.fingerprint, spec["fingerprint"])
    fixture = Layout("f0", 866910, 6.125, 2.875, 3.125, 1.75, .75, 0, 8)
    blank, (occupied, _) = (
        setup(plan, rules, fixture, 1, plan["variants"][name], False)
        for name in ["empty", "occupied"]
    )
    w, pair = blank
    v = w.observe(1)
    check.assertEqual(v, occupied.observe(1))
    check.assertIn("town_center", [u.kind for u in v.visible])
    occupied.spawn(2, "pikeman", (65.5, 30.5))
    check.assertEqual(v, occupied.observe(1))
    x = vector(v, None, roles)
    check.assertEqual(set(x), set(plan["features"]))
    check.assertEqual(x, vector(occupied.observe(1), None, roles))
    valid = orders(v, "raid", roles, 72, 7, 1)
    check.assertEqual(valid, orders(occupied.observe(1), "raid", roles, 72, 7, 1))
    legal(v, valid, 72, 40)
    actor = v.own[0].id
    for invalid in ((Order(actor, "attack", 9001),), valid + valid,
                    (Order(actor, "move", point=(72, 1)),), (Order(7, "idle"),)):
        with check.assertRaises(ValueError):
            legal(v, invalid, 72, 40)

    initial = w.checksum()
    branches = counterfactuals(w, pair, plan)
    check.assertEqual(initial, w.checksum())
    check.assertEqual(set(branches), set(plan["actions"]))
    check.assertGreater(branches["front"]["result"]["worker_damage"], 0)
    check.assertEqual(branches["withdraw"]["result"]["swings"], 0)

    def item(condition, value):
        return dict(condition=condition, history="same", x=x, branches={
            a: dict(result=dict(utility=value if a == "raid" else 0))
            for a in plan["actions"]})

    # Duplicate prefixes must not overweight one latent treatment.
    records = [item("empty", 10), item("empty", 10), item("occupied", -14)]
    merged = aggregate(plan, "same", records)
    check.assertEqual(merged["utility"]["raid"], -2)
    records[-1]["history"] = "different"
    with check.assertRaises(ValueError):
        aggregate(plan, "same", records)

    sample = {}
    for name in ("clear", "wall", "empty", "occupied"):
        sample[name] = {}
        for policy in ("blind", "manual", "withdraw"):
            a, b = [episode(plan, rules, fixture, 1, name, policy, swap, None)
                    for swap in (False, True)]
            check.assertEqual(a["result"], b["result"])
            check.assertEqual(a["normalized"], b["normalized"])
            check.assertEqual(a["rejected"] + b["rejected"], 0)
            sample[name][policy] = [a, b]
    check.assertGreater(sample["wall"]["blind"][0]["result"]["spear_damage"], 0)
    check.assertEqual(sample["empty"]["blind"][0]["result"]["tc_received"], 0)
    check.assertGreater(sample["occupied"]["blind"][0]["result"]["tc_received"], 0)
    check.assertEqual(sample["clear"]["withdraw"][0]["result"]["utility"], 0)
    check.assertEqual(privacy(sample)[0], 6)
    sample["occupied"]["blind"][0]["steps"][0]["action"] = "withdraw"
    with check.assertRaises(ValueError):
        privacy(sample)


class TacticalClone(unittest.TestCase):
    def setUp(self):
        self.plan = archive.load(archive.ROOT / archive.PLANS / "study-plan-v1.json")
        self.rows = [dict(x={"public": i}, label="raid" if i < 6 else "withdraw")
                     for i in range(12)]

    def test_frozen_controls(self):
        if not (archive.ROOT / ".git").exists():
            self.skipTest("run the source control test in the repository")
        parent = archive.ROOT / "build/study-inputs"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix="tactical-clone-check-") as tmp:
            root = Path(tmp)
            for folder in (archive.PACKAGE, archive.PLANS):
                shutil.copytree(archive.ROOT / folder, root / folder,
                                ignore=shutil.ignore_patterns("__pycache__"))
            (root / "tests").mkdir()
            shutil.copyfile(__file__, root / "tests/test_tactical_clone.py")
            with patch.object(archive, "ROOT", root):
                work = archive.prepare("tactical-clone-controls", "study")
            result = subprocess.run(
                [sys.executable, "-B", "-E", "-S", "-c",
                 "import runpy; runpy.run_path('tests/test_tactical_clone.py')['frozen_checks']()"],
                cwd=work / "source", text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            (work / "source/sim/world.py").write_text("# altered", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "snapshot"):
                archive.frozen(work / "source")

    def test_layout_and_quantity_leakage_rejected(self):
        archive.validate(self.plan)
        for i in (0, 1, 2):
            plan = deepcopy(self.plan)
            src, target = plan["train"]["layouts"][0], plan["diagnostics"]["layouts"][0]
            if i == 2:
                target[2:7] = src[2:7]
            else:
                target[i] = src[i]
            with self.assertRaisesRegex(ValueError, "overlap"):
                archive.validate(plan)
        self.plan["diagnostics"]["riders"] = [1, 4]
        with self.assertRaisesRegex(ValueError, "overlap"):
            archive.validate(self.plan)

    def test_training_boundary_and_deterministic_tree(self):
        settings, actions = self.plan["learner"], self.plan["actions"]
        model = fit(self.rows, ["public"], actions, settings)
        self.assertEqual(model, fit(list(reversed(self.rows)), ["public"], actions, settings))
        for row in self.rows:
            self.assertEqual(predict(model, row["x"]), row["label"])
        with self.assertRaises(ValueError):
            fit([dict(self.rows[0], crew=8)], ["public"], actions, settings)
        with self.assertRaises(ValueError):
            predict(model, {"public": 0, "crew": 8})
        with self.assertRaises(ValueError):
            predict(model, {"public": float("nan")})

    def test_shuffled_control_keeps_frequency_not_pairing(self):
        mixed = shuffle(self.rows, self.plan["shuffle_seed"])
        self.assertEqual(Counter(r["label"] for r in mixed), Counter(r["label"] for r in self.rows))
        self.assertEqual([r["x"] for r in mixed], [r["x"] for r in self.rows])
        self.assertNotEqual(mixed, self.rows)
        self.assertEqual(mixed, shuffle(self.rows, self.plan["shuffle_seed"]))

    def test_refuses_unaligned_branches_and_changed_files(self):
        self.plan["timing"]["anchors_s"] = [14]
        with self.assertRaises(ValueError):
            archive.validate(self.plan)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "small.json.gz"
            digest = archive.store(output, self.rows)
            self.assertEqual(digest, archive.store(output, self.rows, True))
            with self.assertRaises(ValueError):
                archive.store(output, self.rows[1:])
            self.assertEqual(archive.load(output), self.rows)


if __name__ == "__main__":
    unittest.main()
