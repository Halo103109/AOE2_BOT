"""Synthetic unit tests for tools.net_eco_rivals."""
from __future__ import annotations

import copy
import json
import unittest

from tools.net_eco_pairs import summarize
from tools.net_eco_rivals import report
from training.economy import holdout, trials


def _row(seed: int, slot: int, arm: str, start: str = "s0",
         d25: float = 7000.0, v25: int = 36, m25: int = 20, m20: int = 10) -> dict[str, object]:
    return {"seed": seed, "slot": slot, "arm": arm, "start": start, "checkpoints": {
        "1200.0": {"military": m20}, "1500.0": {"delivered": d25, "villagers": v25, "military": m25}}}


class NetEcoRivalsTests(unittest.TestCase):
    def test_multiplayer_swapped_mixed_and_schedules(self) -> None:
        cases = [
            (1, 1, [1, 1, 2, 2], ["balanced", "rush", "boom", "boom"], 100.0, 2, 3, 1),
            (1, 4, [1, 1, 2, 2], ["boom", "boom", "rush", "balanced"], 200.0, 4, 1, 3),
            (2, 2, [1, 1, 2, 2], ["rush", "balanced", "boom", "boom"], 300.0, 2, 5, 2),
            (3, 1, [1, 2], ["balanced", "rush"], -50.0, -1, 0, -2),
            (3, 2, [1, 2], ["rush", "balanced"], 50.0, 1, 2, 0),
            (4, 2, [1, 2], ["rush", "balanced"], 150.0, 3, 4, 2),
            (5, 1, [1, 2, 2], ["balanced", "rush", "boom"], 400.0, 5, 6, 4),
            (6, 3, [1, 1, 2], ["boom", "rush", "balanced"], 200.0, 1, 2, 0),
        ]
        jobs = [{"seed": s, "slot": sl, "arm": a, "teams": list(t), "strategies": list(st)}
                for s, sl, t, st, *_ in cases for a in ("C", "D")]
        rows = [_row(s, sl, a, f"h-{s}-{sl}", 7000.0 + k * dd, 36 + k * dv, 20 + k * dm, 10 + k * dm20)
                for s, sl, _, _, dd, dv, dm, dm20 in cases for a, k in (("C", 0), ("D", 1))]
        jobs.append({"seed": 1, "slot": 1, "arm": "A", "teams": [1, 2], "strategies": ["balanced", "rush"]})
        rows.append({"seed": 1, "slot": 1, "arm": "A", "start": "x", "checkpoints": {}})
        before = (copy.deepcopy(jobs), copy.deepcopy(rows))
        got = report(jobs, rows)
        self.assertEqual((jobs, rows), before)
        json.dumps(got, allow_nan=False)
        self.assertEqual(list(got), ["boom", "boom+rush", "rush"])
        expected_boom = summarize([
            {"seed": s, "slot": sl, "arm": a, "metrics": {
                "delivered": 7000.0 + k * dd, "villagers": 36 + k * dv, "military": 20 + k * dm, "military20": 10 + k * dm20}}
            for s, sl, _, _, dd, dv, dm, dm20 in cases[:3] for a, k in (("C", 0), ("D", 1))
        ], baseline="C", treatment="D")
        self.assertEqual(got["boom"], expected_boom)
        self.assertEqual(set(got["boom"]["metrics"]), {"delivered", "villagers", "military", "military20"})
        self.assertEqual((got["boom"]["metrics"]["delivered"]["delta"], got["rush"]["metrics"]["delivered"]["delta"],
                          got["boom+rush"]["metrics"]["military20"]["delta"]), (225.0, 75.0, 2.0))

        team_jobs = holdout.schedule({arm: None for arm in holdout.ARMS}, "team")[:96]
        team_rows = [_row(j["seed"], j["slot"], j["arm"], f"t-{j['seed']}-{j['slot']}",
                          d25=7100.0 if j["arm"] == "D" else 7000.0) for j in team_jobs]
        self.assertEqual((list(res := report(team_jobs, team_rows)), res["boom"]["n_pairs"]), (["boom", "rush"], 8))
        dev_jobs = trials.development("B")[:8] + trials.development("D")[:8]
        dev_rows = [_row(j["seed"], j["slot"], j["arm"], f"d-{j['seed']}-{j['slot']}",
                         m20=12 if j["arm"] == "D" else 10) for j in dev_jobs]
        self.assertEqual(report(dev_jobs, dev_rows, treatment="D", baseline="B")["rush"]["metrics"]["military20"]["delta"], 2.0)

    def test_rejects_mismatches_missing_data_and_duplicates(self) -> None:
        jobs = [{"seed": s, "slot": sl, "arm": a, "teams": [1, 2],
                 "strategies": ["balanced", "rush"] if sl == 1 else ["rush", "balanced"]}
                for s in (1, 2) for sl in (1, 2) for a in ("C", "D")]
        rows = [_row(j["seed"], j["slot"], j["arm"], f"h-{j['seed']}-{j['slot']}") for j in jobs]
        bad = [
            (jobs[:-1], rows), (jobs, [dict(rows[0], seed=99), *rows[1:]]),
            (jobs, [dict(rows[0], slot=True), *rows[1:]]), (jobs, [dict(rows[0], arm="X"), *rows[1:]]),
            (jobs + [jobs[0]], rows + [rows[0]]), (jobs[:-1], rows[:-1]),
            ([dict(jobs[0], teams=[1, 3]), *jobs[1:]], rows),
            ([dict(jobs[0], strategies=["balanced", "boom"]), *jobs[1:]], rows),
            ([*jobs[:2], dict(jobs[2], teams=[1], strategies=["rush"]), *jobs[3:]], rows),
            (jobs, [dict(rows[0], start="other"), *rows[1:]]),
            (jobs, [{**rows[0], "checkpoints": {"1200.0": {"military": 10}}}, *rows[1:]]),
            (jobs, [{**rows[0], "checkpoints": {**rows[0]["checkpoints"], "1200.0": {}}}, *rows[1:]]),
            (jobs, [{**rows[0], "checkpoints": {**rows[0]["checkpoints"], "1200.0": {"military": float("nan")}}}, *rows[1:]]),
            ([dict(j, teams=[1, 1]) for j in jobs], rows), (jobs[:4], rows[:4]),
        ]
        for idx, (bj, br) in enumerate(bad):
            with self.subTest(case=idx), self.assertRaises(ValueError):
                report(bj, br)
        with self.assertRaises(ValueError):
            report(jobs, rows, treatment="C", baseline="C")


if __name__ == "__main__":
    unittest.main()
