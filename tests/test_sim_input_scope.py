"""Seat scope of deferred work bonuses: synthetic profiles, counterexamples and the public counts."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

from sim import Rules
from sim.harvest import Harvest
from sim.rules import digest
from tools import sim_input_scope as scope

ROOT = scope.ROOT


def synthetic(folder, *, calibrated=False, unassigned=0):
    """Tiny profile plus a sim.work.v1 summary whose fingerprints match it."""
    doc = json.loads((ROOT / "sim/reference.json").read_text(encoding="utf-8"))
    doc["civilizations"] = {"alpha": {}, "teamer": {}, "plain": {"rates": {"food": 1.1}}}
    book = json.loads((ROOT / "sim/combined.json").read_text(encoding="utf-8"))
    rules = Rules.from_dict(doc)
    deferred = {"civilization": {"alpha": 4}, "team": {"teamer": 2}, "unassigned": unassigned}
    n = 6 + unassigned
    evidence = dict(schema="sim.work.v1", build=1, rules=rules.fingerprint, openings=digest(book),
                    harvest=Harvest.from_settings(book["systems"]["harvest"]).fingerprint,
                    calibrated=calibrated, training_updates=0, civs=3,
                    included_types=len(rules.types), techs=len(rules.techs),
                    worker_commands=dict(total=n + 3, selected=2, neutral=1, deferred=n,
                                         by_deferred_source={"tree:1": 4, "team:2": 2, **(
                                             {"research:9": unassigned} if unassigned else {})},
                                         by_deferred_scope=deferred))
    paths = {name: Path(folder) / f"{name}.json" for name in ("rules", "openings", "evidence")}
    for name, data in (("rules", doc), ("openings", book), ("evidence", evidence)):
        paths[name].write_text(json.dumps(data), encoding="utf-8")
    return paths, evidence


def by_seat(report):
    return {row["seat"]: row for row in report["seats"]}


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.paths, self.evidence = synthetic(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_scope(self, seats, **kw):
        p = self.paths
        kw.setdefault("rules", p["rules"])
        kw.setdefault("openings", p["openings"])
        return scope.run(seats, evidence_path=p["evidence"], **kw)

    def test_two_versus_one_team_effect_reaches_ally_and_enemy(self):
        # Two humans on team 5 (non-contiguous ids) against one AI.
        rows = by_seat(self.run_scope(["3:5:teamer", "8:5:plain", "2:0:alpha"]))
        self.assertEqual(rows[3]["team_provided"]["commands"], 2)
        self.assertEqual(rows[8]["ally_team"], [dict(seat=3, civ="teamer", scope="team", commands=2)])
        self.assertEqual(rows[8]["own"]["commands"], 0)
        self.assertIn("ally_deferred", rows[8]["label_reasons"])
        self.assertEqual({(i["seat"], i["scope"]) for i in rows[2]["enemy_indirect"]}, {(3, "team")})
        self.assertEqual(rows[2]["own"]["commands"], 4)
        for row in rows.values():
            self.assertEqual(row["offline_trial"], "allowed")
            self.assertEqual(row["real_game_label"], "excluded")
            self.assertIn("profile_uncalibrated", row["label_reasons"])

    def test_free_for_all_has_no_allies_even_for_team_provider(self):
        rows = by_seat(self.run_scope(["1:-:teamer", "2:-:plain", "3:-:alpha", "9:-:plain"]))
        self.assertTrue(all(not r["ally_team"] for r in rows.values()))
        self.assertEqual(rows[1]["team_provided"]["commands"], 2)
        self.assertEqual(len(rows[2]["enemy_indirect"]), 2)
        self.assertEqual({i["seat"] for i in rows[9]["enemy_indirect"]}, {1, 3})

    def test_mirror_and_relabel_give_same_seat_results(self):
        a = by_seat(self.run_scope(["1:1:alpha", "2:1:plain", "3:2:teamer", "4:2:plain"]))
        b = by_seat(self.run_scope(["4:7:plain", "3:7:teamer", "2:0:plain", "1:0:alpha"]))
        for sid in a:
            for key in ("own", "team_provided", "ally_team", "enemy_indirect", "label_reasons"):
                self.assertEqual(a[sid][key], b[sid][key], (sid, key))

    def test_unknown_and_missing_civilizations_stay_unknown(self):
        rows = by_seat(self.run_scope(["1:1:nobody", "2:1:?", "3:2:plain", "4:2:-"]))
        self.assertEqual(rows[1]["civ_status"], "unknown")
        self.assertEqual(rows[2]["civ_status"], "not_provided")
        self.assertEqual(rows[4]["civ_status"], "generic")
        for sid in (1, 2):
            self.assertEqual(rows[sid]["offline_trial"], "unchecked")
        self.assertEqual({i["status"] for i in rows[3]["enemy_indirect"]}, {"unknown", "not_provided"})
        self.assertIn("enemy_unknown", rows[3]["label_reasons"])
        self.assertEqual(rows[1]["ally_team"], [dict(seat=2, civ="?", status="not_provided")])
        self.assertIn("civ_generic", rows[4]["label_reasons"])

    def test_calibrated_clean_seat_is_only_not_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, _ = synthetic(tmp, calibrated=True)
            report = scope.run(["1:1:plain", "2:2:plain"], evidence_path=paths["evidence"],
                               rules=paths["rules"], openings=paths["openings"])
            self.assertEqual({r["real_game_label"] for r in report["seats"]}, {"not_excluded_by_this_check"})
            report = scope.run(["1:1:plain", "2:2:alpha"], evidence_path=paths["evidence"],
                               rules=paths["rules"], openings=paths["openings"])
            self.assertEqual(by_seat(report)[1]["label_reasons"], ["enemy_deferred"])

    def test_unassigned_deferred_reaches_every_seat(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, _ = synthetic(tmp, calibrated=True, unassigned=3)
            report = scope.run(["1:1:plain", "2:2:plain"], evidence_path=paths["evidence"],
                               rules=paths["rules"], openings=paths["openings"])
            for row in report["seats"]:
                self.assertEqual(row["unassigned"], 3)
                self.assertEqual(row["label_reasons"], ["unassigned_deferred"])

    def test_no_profile_leaves_unlisted_names_unverified(self):
        rows = by_seat(self.run_scope(["1:1:plain", "2:2:alpha"], rules=None, openings=None))
        self.assertEqual(rows[1]["civ_status"], "unverified")
        self.assertEqual(rows[2]["civ_status"], "known")
        self.assertTrue(all(r["offline_reasons"] == ["profile_not_provided"] for r in rows.values()))
        self.assertIn("enemy_unknown", rows[2]["label_reasons"])

    def test_profile_mismatch_is_rejected(self):
        doc = json.loads(self.paths["rules"].read_text(encoding="utf-8"))
        doc["civilizations"]["plain"]["rates"]["food"] = 1.2
        self.paths["rules"].write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rules fingerprint"):
            self.run_scope(["1:1:plain", "2:2:alpha"])

    def test_openings_and_harvest_mismatch_are_rejected(self):
        book = json.loads(self.paths["openings"].read_text(encoding="utf-8"))
        book["label"] = "edited"
        self.paths["openings"].write_text(json.dumps(book), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "openings fingerprint"):
            self.run_scope(["1:1:plain", "2:2:alpha"])
        evidence = deepcopy(self.evidence)
        evidence["openings"] = digest(book)
        evidence["harvest"] = "0" * 64
        self.paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "harvest fingerprint"):
            self.run_scope(["1:1:plain", "2:2:alpha"])

    def test_half_profile_and_unlisted_evidence_civ_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "both"):
            self.run_scope(["1:1:plain", "2:2:alpha"], openings=None)
        evidence = deepcopy(self.evidence)
        evidence["worker_commands"]["by_deferred_scope"]["civilization"] = {"ghost": 4}
        self.paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing from the rules"):
            self.run_scope(["1:1:plain", "2:2:alpha"])

    def test_inconsistent_evidence_is_rejected(self):
        cases = [("deferred", 7, "command totals"), ("total", 99, "command totals"),
                 ("selected", 1, "command totals"),
                 ("by_deferred_source", {"tree:1": 4}, "deferred counts")]
        for key, value, message in cases:
            evidence = deepcopy(self.evidence)
            evidence["worker_commands"][key] = value
            self.paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                self.run_scope(["1:1:plain", "2:2:alpha"], rules=None, openings=None)
        evidence = deepcopy(self.evidence)  # totals agree, scope does not
        evidence["worker_commands"]["by_deferred_scope"]["civilization"]["alpha"] = 5
        self.paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "deferred counts"):
            self.run_scope(["1:1:plain", "2:2:alpha"], rules=None, openings=None)
        evidence = deepcopy(self.evidence)
        evidence["rules"] = "abc"
        self.paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "rules fingerprint"):
            self.run_scope(["1:1:plain", "2:2:alpha"], rules=None, openings=None)

    def test_bad_seats_are_rejected(self):
        for seats, message in ((["1:1:plain", "1:2:alpha"], "duplicate"),
                               (["1:1:plain", "2:1:alpha"], "two sides"),
                               (["0:1:plain", "2:2:alpha"], "seat id"),
                               (["1:x:plain", "2:2:alpha"], "team"),
                               (["1:plain", "2:2:alpha"], "ID:TEAM:CIV")):
            with self.subTest(seats=seats), self.assertRaisesRegex(ValueError, message):
                self.run_scope(seats)

    def test_cli_writes_only_new_files(self):
        out = Path(self.tmp.name) / "scope.json"
        argv = ["--seat", "1:1:teamer", "--seat", "2:2:plain", "--output", str(out),
                "--evidence", str(self.paths["evidence"]), "--rules", str(self.paths["rules"]),
                "--openings", str(self.paths["openings"])]
        with redirect_stdout(io.StringIO()) as shown:
            scope.main(argv)
        self.assertIn("profile matched", shown.getvalue())
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["profile"]["status"], "matched")
        self.assertNotIn(self.tmp.name, out.read_text(encoding="utf-8"))
        before = out.read_bytes()
        with self.assertRaises(SystemExit):
            scope.main(argv)
        self.assertEqual(out.read_bytes(), before)


class PublicCounts(unittest.TestCase):
    """The checked-in work-v1 summary, without any private profile."""

    def test_public_summary_is_consistent(self):
        evidence, _ = scope.load_evidence(scope.EVIDENCE)
        self.assertFalse(evidence["calibrated"])
        self.assertEqual(evidence["worker_commands"]["deferred"], 52)

    def test_two_versus_one_on_public_counts(self):
        rows = by_seat(scope.run(["1:1:mayans", "4:1:muisca", "7:2:khmer"]))
        self.assertEqual(rows[1]["own"]["commands"], 25)
        self.assertEqual(rows[1]["ally_team"], [dict(seat=4, civ="muisca", scope="team", commands=3)])
        self.assertEqual(rows[4]["team_provided"]["commands"], 3)
        self.assertEqual(sum(i["commands"] for i in rows[7]["enemy_indirect"]), 28)
        self.assertTrue(all(r["real_game_label"] == "excluded" and r["offline_trial"] == "unchecked"
                            for r in rows.values()))

    def test_eight_seat_free_for_all_on_public_counts(self):
        civs = ["armenians", "goths", "indians", "khmer", "mayans", "tatars", "muisca", "japanese"]
        rows = by_seat(scope.run([f"{i * 2}:-:{c}" for i, c in enumerate(civs, 1)]))
        self.assertEqual(rows[16]["civ_status"], "unverified")  # not listed, profile absent
        self.assertEqual(rows[2]["own"]["commands"], 14)
        known = sum(i.get("commands", 0) for i in rows[16]["enemy_indirect"])
        self.assertEqual(known, 52)
        self.assertTrue(any(i.get("status") == "unverified" for i in rows[2]["enemy_indirect"]))


if __name__ == "__main__":
    unittest.main()
