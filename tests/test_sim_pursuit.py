"""Pursuit audit controls work with either the original or the candidate kernel."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import sim_pursuit as p

REPORTS = Path(__file__).resolve().parents[1] / "experiments" / "pursuit"


class PursuitAuditTests(unittest.TestCase):
    def test_matrix_is_complete_and_mirrors_are_not_independent_trials(self):
        trials = list(p.trials())
        self.assertEqual(len(set(trials)), 128)
        self.assertEqual(sum(t.domain == "arena" for t in trials), 8)
        for bad in (
            ("land", "charge", 4, 0.4),
            ("water", "still", 4, False),
            ("arena", "charge", 4, 0.4),
            ("arena", "focus", 3, None),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                p.Trial(*bad)
        with self.assertRaises(ValueError):
            p.summarize([], p.sources())

    def test_source_incident_and_explicit_attack_are_distinct_commands(self):
        charge, path = p.paired(p.Trial("arena", "charge", 4, None))
        focus, other = p.paired(p.Trial("arena", "focus", 4, None))
        self.assertEqual((charge["command"], focus["command"]), ("assault", "attack"))
        self.assertEqual(charge["seed"], 835001)
        self.assertAlmostEqual(path[8][4], 0.69, places=6)
        self.assertEqual([row[:10] for row in path], [row[:10] for row in other])
        self.assertEqual(charge["first_fire"], focus["first_fire"])
        self.assertEqual(p.digest(path), charge["trace"])

    def test_stationary_and_impossible_cases_are_analytic_controls(self):
        for domain in p.PAIRS:
            for motion in ("still", "equal", "faster"):
                with self.subTest(domain=domain, motion=motion):
                    row, _ = p.paired(p.Trial(domain, motion, 4, 1.15))
                    self.assertEqual(row["first_fire"], p.straight_fire_tick(row))
                    if motion == "still":
                        self.assertEqual(row["first_fire"] - row["first_eligible"], 5)
                        self.assertIsNotNone(row["first_hit"])
                    else:
                        self.assertIsNone(row["first_fire"])
        diagonal, _ = p.paired(p.Trial("land", "diagonal", 4, 0.4))
        with self.assertRaises(ValueError):
            p.straight_fire_tick(diagonal)

    def test_detect_mirror_disagreement_and_speed_violation(self):
        trial = p.Trial("land", "away", 4, 0.4)
        with patch.object(p, "replay", side_effect=[({}, [[1, 0]]), ({}, [[1, 1]])]):
            with self.assertRaisesRegex(ValueError, "mirror"):
                p.paired(trial)
        world, bots = p.setup(trial, False)
        hunter = next(iter(world.units.values()))
        step = world.step

        def overspeed():
            step()
            hunter.x += 1

        with patch.object(world, "step", overspeed), patch.object(
            p, "setup", return_value=(world, bots)
        ):
            with self.assertRaisesRegex(ValueError, "speed"):
                p.replay(trial)

    def test_recompute_detects_tampering_without_overwriting(self):
        subset = [p.Trial("arena", "charge", 4, None)]
        subset += [p.Trial(d, m, 2, 0) for d in p.PAIRS for m in p.MOTION]
        with TemporaryDirectory() as folder, patch.object(p, "trials", lambda: iter(subset)):
            out = Path(folder) / "measurements"
            report = p.audit(out)
            self.assertEqual(report, p.audit(out, verify=True))
            self.assertEqual(report["runs"], 2 * len(subset))
            with self.assertRaises(FileExistsError):
                p.audit(out)
            path = out / "witness.json"
            before = path.read_bytes()
            path.write_bytes(before + b" ")
            with self.assertRaisesRegex(ValueError, "witness"):
                p.audit(out, verify=True)
            self.assertEqual(path.read_bytes(), before + b" ")

    def test_public_comparison_changes_only_combat_and_separates_misses(self):
        before, after = [
            json.loads((REPORTS / name).read_bytes())
            for name in ("original-v1.json", "candidate-v1.json")
        ]
        for report in (before, after):
            self.assertEqual(report["plan"], p.digest([asdict(t) for t in p.trials()]))
            self.assertEqual(report["pairs"], 128)
            self.assertEqual(report["runs"], 256)
            self.assertFalse(report["native_trials"])
            self.assertFalse(report["calibrated"])
            self.assertFalse(report["mirror_mismatches"])
        changed = {
            k
            for k in before["normalized_sources"]
            if before["normalized_sources"][k] != after["normalized_sources"][k]
        }
        self.assertEqual(changed, {"sim/combat.py"})
        for domain in p.PAIRS:
            for motion in ("still", "equal", "faster"):
                k = f"{domain}/{motion}"
                self.assertEqual(before["lanes"][k], after["lanes"][k])
            for motion in ("away", "diagonal"):
                k = f"{domain}/{motion}"
                self.assertEqual(before["lanes"][k]["launches"], 0)
                self.assertEqual(after["lanes"][k]["launches"], 12)
                self.assertEqual(after["lanes"][k]["hits" if domain == "land" else "misses"], 12)
