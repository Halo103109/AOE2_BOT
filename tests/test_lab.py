import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import generate
import league
import openings


class LabTest(unittest.TestCase):
    def test_extract(self):
        source = """
        ;(defrule (strategic-number cavalry > 4) => (set-goal trainpike yes))
        (defrule (strategic-number cavalry >= 5) => (set-goal trainpike yes))
        (defrule (not (strategic-number cavalry < 3)) => (set-goal trainknight yes))
        (defrule (strategic-number archers > 6) =>
          (set-goal trainarcher yes) (set-goal trainpike yes))
        """
        rows = league.weak_labels(source)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["threshold"], 5)
        self.assertEqual(league.greedy(league.prior(rows))[0], 1)
        self.assertEqual(league.prior(rows), league.prior(rows * 2))

    def test_matrix(self):
        self.assertFalse(set(league.TRAIN) & set(league.TEST))
        rows = [dict(a=a, b=b, budget=t, reward=0)
                for a in league.NAMES for b in league.NAMES for t in league.TRAIN + league.TEST]
        league.matrices(rows)
        for bad in [rows[:-1], rows + rows[:1], [dict(rows[0], reward=1)] + rows[1:]]:
            with self.assertRaises(ValueError):
                league.matrices(bad)

    def test_no_test_budgets_in_training(self):
        tables = {b: [[(i-j)/4 for j in range(4)] for i in range(4)] for b in league.TRAIN}
        prior = [[0.] * 4 for _ in range(4)]
        a = league.train(prior, tables, 17, 500, True)
        self.assertEqual(a, league.train(prior, tables, 17, 500, True))
        self.assertNotEqual(a, prior)
        self.assertTrue(all(abs(sum(row)) < 1e-8 for row in a))

    def test_per(self):
        teacher = generate.overlay()
        self.assertNotIn("(train ", teacher)
        self.assertEqual(teacher.count("ABT1 "), len(generate.FIELDS))
        reply = dict(zip(league.NAMES, league.NAMES[1:] + league.NAMES[:1]))
        student = generate.overlay(reply)
        self.assertNotIn("up-log-data", student)
        for uid in generate.IDS.values():
            self.assertEqual(student.count(f"(train {uid})"), 1)
            self.assertIn(f"(can-train {uid})", student)
        self.assertEqual(student.count("("), student.count(")"))
        with self.assertRaises(ValueError):
            generate.overlay({"knight": "invalid"})

    def test_log(self):
        fields = zip(generate.FIELDS, [1, 1100, 2, 38, 0, 1, 0, 0, 1])
        lines = [f"prefix ABT1 {k}={v}" for k, v in fields]
        rows, errors = generate.parse_log(["unrelated"] + lines)
        self.assertEqual(errors, 0)
        self.assertEqual(rows[0]["intents"], ["pikeman"])
        model = league.prior([])
        self.assertEqual(league.add_intents(model, rows)[0][1], 1)
        self.assertEqual(league.greedy(model)[0], 1)
        for bad in (lines[:-1], lines[1:], lines[:-1] + ["ABT1 end=2"]):
            self.assertEqual(generate.parse_log(bad)[0], [])
        with self.assertRaises(ValueError):
            league.add_intents(model, [dict(rows[0], enemy_id=0)])

    def test_workbench(self):
        text = ("tcIdleTime: 00:00 (0.00s)\nmaxDebt: 0.00\n  clicked age: 06:40\n"
                "  completed house: —\nwarnings: 1\n  - t=05:30 [HOUSED] test\n")
        result = openings.parse(text)
        self.assertIsNone(result["goals"]["completed house"])
        self.assertEqual(result["warnings"], ["HOUSED"])
        with self.assertRaises(ValueError):
            openings.parse(text.replace("warnings: 1", "warnings: 2"))

    def test_generated_mod(self):
        fixture = json.loads(league.FIXTURE.with_name("policy.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            common = base / "game/resources/_common"
            (common / "ai/Promisory").mkdir(parents=True)
            (common / "ai/Promisory/units.per").touch()
            (common / "drs/gamedata_x2").mkdir(parents=True)
            loader = common / "drs/gamedata_x2/PromiDE.per2"
            entry = r'(load "Promisory\units")'
            loader.write_text(entry)
            generate.generate(base / "game", base, fixture["policies"])
            files = base / "AoeBotLab/resources/_common/ai"
            self.assertEqual(len(list(files.glob("*.ai"))), 3)
            self.assertEqual(len(list(files.glob("*.per"))), 3)
            self.assertIn("(goal 15843 358)", (files / "ABStudent.per").read_text())
            for file in files.glob("*.per"):
                script = file.read_text()
                self.assertIn("#load-if-defined DIFFICULTY-HARDEST\n", script)
                self.assertNotIn("DIFFICULTY-EXTREME", script)
            alternate = generate.wrapper(base / "game", generate.overlay(), "extreme")
            self.assertIn("DIFFICULTY-EXTREME", alternate)
            self.assertNotIn("DIFFICULTY-HARDEST", alternate)
            self.assertRaises(ValueError, generate.wrapper, base / "game", "", "hard")
            self.assertEqual(loader.read_text(), entry)
            (common / "ai/Promisory/units.per").write_text("(set-goal 15842 1)")
            with self.assertRaises(ValueError):
                generate.wrapper(base / "game", "")


if __name__ == "__main__":
    unittest.main()
