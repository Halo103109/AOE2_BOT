"""Synthetic pilot unit tests for tools.net_eco_scorecard (no simulator or archives)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import net_eco_scorecard as scorecard
from training.economy import batch, league, league_report


def _protocol() -> dict[str, object]:
    return {
        "schema": "ab.eco.league.v1",
        "pilot": True,
        "seeds": list(league.PILOT),
        "arms": list(league.ARMS),
        "settings": league.SETTINGS,
        "stages": [
            {
                "name": stage,
                "games": len(league.schedule(stage, True)),
                "schedule": batch.digest(league.schedule(stage, True)),
            }
            for stage in league.STAGES
        ],
    }


def _row(job: dict[str, object], *, start: str = "open-806002", idx: int = 0) -> list[object]:
    status = "timeout" if idx == 1 else "win"
    winners = [] if status == "timeout" else [1]
    seconds = league.LIMIT if status == "timeout" else 1600
    return [
        job["seed"], job["players"], status, winners, seconds, start, f"end-{idx}",
        [9500, 8800], [38, 34], [200, 350], [14, 12], [1400, 1450], [500, 900],
    ]


def _write_public(dest: Path, stages: tuple[str, ...] = league.STAGES,
                  *, start_by_stage: dict[str, str] | None = None) -> dict[str, object]:
    proto = _protocol()
    batch.save(dest / "league.json", proto)
    for stage in stages:
        expected = league.stage_plan(proto, stage)
        start = (start_by_stage or {}).get(stage, "open-806002")
        games = [_row(job, start=start, idx=i) for i, job in enumerate(expected["jobs"])]
        body = {
            "schema": "ab.eco.matches.v1",
            "stage": stage,
            "columns": list(league_report.COLUMNS),
            "plan": batch.digest(expected),
            "records": batch.digest(games),
            "games": games,
        }
        summary = league_report.summarize(body, proto)
        batch.save(dest / f"league-{stage}-games.json", body)
        batch.save(dest / f"league-{stage}.json", summary)
    return proto


class NetEcoScorecardTests(unittest.TestCase):
    def test_verifies_pilot_stages_and_cli_success(self) -> None:
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            _write_public(dest)
            one = scorecard.run(dest, ["common"])
            self.assertEqual((one["pilot"], one["seeds"], one["games"]), (True, 1, 4))
            self.assertEqual(list(one["stages"]), ["common"])

            full = scorecard.run(dest, league.STAGES)
            self.assertEqual((full["seeds"], full["games"]), (1, 10))
            self.assertEqual({k: v["games"] for k, v in full["stages"].items()},
                             {"common": 4, "mutual": 2, "teachers": 4})

            proc = subprocess.run(
                [sys.executable, "-B", "-m", "tools.net_eco_scorecard", str(dest), "common", "mutual", "teachers"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "ok common=4 mutual=2 teachers=4 total=10")

    def test_rejects_missing_tampered_cross_stage_mismatch_and_bad_args(self) -> None:
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            _write_public(dest)

            # Bad stage names / duplicates / empty
            for bad in ([], "common", ["extra"], ["common", "common"]):
                with self.assertRaises(ValueError):
                    scorecard.run(dest, bad)  # type: ignore[arg-type]

            # Tampered protocol file
            tamper_proto = dest / "tamper_proto"
            _write_public(tamper_proto, ("common",))
            proto = batch.read(tamper_proto / "league.json")
            proto["seeds"] = [999999]
            (tamper_proto / "league.json").write_bytes(batch.encode(proto))
            with self.assertRaises(ValueError):
                scorecard.run(tamper_proto, ["common"])

            # Missing summary file
            missing_dir = dest / "missing"
            _write_public(missing_dir, ("common",))
            (missing_dir / "league-common.json").unlink()
            with self.assertRaises(ValueError):
                scorecard.run(missing_dir, ["common"])

            # Tampered published summary (outcomes changed while ledger unchanged)
            tamper_sum = dest / "tamper_sum"
            _write_public(tamper_sum, ("common",))
            pub = batch.read(tamper_sum / "league-common.json")
            pub["outcomes"]["win"] += 1
            (tamper_sum / "league-common.json").write_bytes(batch.encode(pub))
            with self.assertRaises(ValueError):
                scorecard.run(tamper_sum, ["common"])

            # Tampered ledger digest (game changed without updating summary)
            tamper_led = dest / "tamper_led"
            _write_public(tamper_led, ("common",))
            led = batch.read(tamper_led / "league-common-games.json")
            led["games"][0][6] = "tampered-end"
            (tamper_led / "league-common-games.json").write_bytes(batch.encode(led))
            with self.assertRaises(ValueError):
                scorecard.run(tamper_led, ["common"])

            # Same seed has different start checksum across stages even when each stage self-checks
            drift = dest / "drift"
            _write_public(drift, ("common", "mutual"),
                          start_by_stage={"common": "open-A", "mutual": "open-B"})
            self.assertEqual(scorecard.run(drift, ["common"])["games"], 4)
            self.assertEqual(scorecard.run(drift, ["mutual"])["games"], 2)
            with self.assertRaises(ValueError):
                scorecard.run(drift, ["common", "mutual"])

            # CLI exits non-zero on error and on invalid stage
            bad_cli = subprocess.run(
                [sys.executable, "-B", "-m", "tools.net_eco_scorecard", str(drift), "common", "mutual"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad_cli.returncode, 0)
            self.assertIn("error:", bad_cli.stderr)
            bad_stage = subprocess.run(
                [sys.executable, "-B", "-m", "tools.net_eco_scorecard", str(dest), "invalid"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad_stage.returncode, 0)


if __name__ == "__main__":
    unittest.main()
