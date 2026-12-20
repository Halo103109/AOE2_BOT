from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.reward_probe import __main__ as runner, audit, study
from training.sim_lab.environment import Task, cases


class RewardProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = runner.settings()

    def test_split_guards_seed_and_actual_jitter_support(self):
        train = study.layouts(self.plan, "train")
        blind = study.layouts(self.plan, "blind")
        self.assertEqual((len(train), len(blind)), (6, 32))
        for key in ("seed_start", "distances"):
            copy = deepcopy(self.plan)
            copy["blind"][key] = copy["train"][key]
            self.assertRaises(ValueError, study.validate, copy)
        copy = deepcopy(self.plan)
        copy["blind"]["distances"][0] = copy["train"]["distances"][0]+.25
        self.assertRaises(ValueError, study.validate, copy)
        training = study.subset(self.plan, "train", 12)
        self.assertNotIn("blind", training)
        self.assertEqual(training["families"], train)

    def test_surviving_with_injuries_and_true_replacement_cost_are_separate(self):
        task = Task(study.subset(self.plan, "train", 12))
        sample = dict(own_loss_bp=7200, enemy_loss_bp=7272, score_bp=72, value_delta=-53.564,
                      transitions=[dict(reward_bp=72, action=0)])
        result = study.outcomes(task, dict(opponent="pikeman"), sample)
        self.assertEqual(result["rewards"], dict(hp=72, attrition=-53564, replacement=0))
        self.assertEqual(result["replacement"], [0, 0, 0, 0])
        self.assertLess(result["weighted"][2], result["weighted"][0])
        sample["value_delta"] = 10
        self.assertRaises(ValueError, study.outcomes, task, dict(opponent="pikeman"), sample)

    def test_measured_trajectory_cache_honors_all_visited_actions(self):
        task = Task(study.subset(self.plan, "train", 12))
        data = {}
        for case in cases(task.plan, "train"):
            bits = study.CONTROLS["teacher"]
            key = study.collect(task, case, bits, data)
            for i in range(8):
                alt = list(bits)
                alt[i] ^= 1
                if study.sample_id(case, 12, alt) == key:
                    replay = task.play(case, alt.__getitem__)
                    self.assertEqual(replay["transitions"], data[key]["transitions"])
        self.assertEqual(len(data), 12)

    def test_generation_uses_paired_randomness_and_only_training_samples(self):
        data = study.training_data(self.plan)
        self.assertEqual(len(data), 192)
        self.assertTrue(all(k.startswith("train-") for k in data))
        parents, demos = study.start(self.plan)
        self.assertEqual(len(demos["teacher"]), 12)
        children, logs = study.advance(self.plan, data, parents, 1)
        frozen = study.selected(children)
        for seed, trial in logs.items():
            draws = []
            for objective, record in trial.items():
                self.assertEqual(parents[seed][objective], parents[seed]["hp"])
                self.assertEqual(len(record["candidates"]), 6)
                elite = record["candidates"][record["elites"][0]]
                self.assertEqual(frozen[seed+"/"+objective], elite["genome"])
                self.assertEqual(len(elite["episodes"]), 12)
                self.assertEqual(elite["fitness"], sum(
                    data[e["sample"]]["rewards"][objective] for e in elite["episodes"]))
                draws.append([(v["split"], v["mutations"]) for v in record["lineage"]])
            self.assertEqual(draws, [draws[0]]*3)

    def test_interrupted_is_identical_to_continuous_and_tamper_detected(self):
        # Miniature layouts use separate distances and seeds from the blind study.
        tiny = deepcopy(self.plan)
        tiny["seeds"] = [960001, 960002]
        tiny["evolution"]["rounds"] = 2
        tiny["train"].update(seed_start=960101, distances=[3.1])
        tiny["blind"].update(seed_start=960201, distances=[5.25], replicates=1)
        study.validate(tiny)
        with TemporaryDirectory() as d, patch.object(runner, "settings", return_value=tiny), \
                patch.object(runner, "local_path", side_effect=lambda name: Path(d).resolve()/name):
            path = Path(d)/"restart"
            with patch.object(study, "evaluate", side_effect=AssertionError("premature evaluation")):
                runner.operate("start", "restart", 1)
            self.assertFalse((path/"policies.json").exists())
            self.assertFalse((path/"blind.json").exists())
            self.assertRaises(ValueError, runner.operate, "resume", "restart", 0)
            self.assertRaises(FileExistsError, runner.operate, "start", "restart")
            finished = runner.operate("resume", "restart")
            self.assertEqual(finished, runner.operate("start", "direct", 2))
            self.assertTrue(runner.operate("verify", "restart")["replay_equal"])
            damaged = path/"checkpoint-001.json"
            damaged.write_bytes(damaged.read_bytes()+b" ")
            self.assertRaises(ValueError, runner.operate, "status", "restart")

    def test_notebook_is_an_unexecuted_wrapper_for_the_same_cli(self):
        nb = json.loads((runner.ROOT/"training/reward_probe/reward_probe.ipynb").read_bytes())
        code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(code), 4)
        for cell in code:
            self.assertFalse(cell["outputs"])
            self.assertIsNone(cell["execution_count"])
            compile("".join(cell["source"]), "reward_probe.ipynb", "exec")

    def test_public_receipts_are_internally_consistent(self):
        index = json.loads((runner.ROOT/"experiments/reward-probe/summary-v1.json").read_bytes())
        files, result, details = index["identical_artifacts"], index["receipt"], index["audit"]
        self.assertEqual(len(files), 10)
        self.assertEqual(files["receipt.json"], details["verified"])
        self.assertEqual(files["train.json"], result["context"]["train"])
        self.assertEqual(files["policies.json"], result["policies"])
        self.assertEqual(runner.digest(runner.encoded(details)), index["audit_sha256"])
        self.assertEqual(runner.digest(runner.encoded(self.plan)), result["plan"])
        self.assertEqual(result["native_trials"], 0)
        self.assertFalse(result["calibrated"])
        self.assertFalse(result["publishable_policy"])
        expected_games = (len(study.OBJECTIVES)*len(self.plan["seeds"])+len(study.CONTROLS))*32*2*2
        self.assertEqual(details["uncached"]["blind"], expected_games)
        self.assertEqual(details["uncached"]["train"], 256*6*2)
        for window in details["results"].values():
            rows = window["pikeman"]
            self.assertEqual(audit.crossing(rows["hp"], rows["attrition"]), window["injury_weight_crossing"])
            self.assertEqual(len(window["change_by_seed"]), 8)
        self.assertIsNone(audit.crossing(rows["hp"], rows["hp"]))
