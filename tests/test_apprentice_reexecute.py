from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from training.apprentice import battle, doctrine, reexecute
from training.apprentice.dataset import digest


def _rehash(report):
    report["commands_sha256"] = digest(report["decisions"])
    return report


def _with_outcome(report, **updates):
    copy = deepcopy(report)
    copy["outcome"].update(updates)
    return copy


class ReexecuteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {
            ("cavalry", 200, 0, False): battle.play("cavalry", 200, 0, doctrine.advise, demonstrate=True)[1],
            ("siege", 200, 0, False): battle.play("siege", 200, 0, doctrine.advise, demonstrate=True)[1],
            ("naval", 200, 0, False): battle.play("naval", 200, 0, doctrine.advise, demonstrate=True)[1],
            ("naval", 200, 1, True): battle.play("naval", 200, 1, doctrine.advise, mirror=True, demonstrate=True)[1],
            ("cavalry", 204, 2, False): battle.play("cavalry", 204, 2, battle.blind)[1],
        }

    def test_valid_reports_replay_without_teacher(self):
        with (patch.object(doctrine, "advise", side_effect=AssertionError("teacher called")),
              patch.object(battle, "blind", side_effect=AssertionError("blind called"))):
            for (topic, index, variant, mirror), report in self.cases.items():
                with self.subTest(topic=topic, index=index, variant=variant, mirror=mirror):
                    self.assertIs(reexecute.verify(topic, index, variant, report, mirror=mirror), True)
                    loaded = json.loads(json.dumps(report))
                    self.assertIs(reexecute.verify(topic, index, variant, loaded, mirror=mirror), True)
                    as_tuple = {**deepcopy(report), "decisions": tuple(report["decisions"]), "features_sha256": "ignored"}
                    self.assertIs(reexecute.verify(topic, index, variant, as_tuple, mirror=mirror), True)
                    no_feat = {k: v for k, v in deepcopy(report).items() if k != "features_sha256"}
                    self.assertIs(reexecute.verify(topic, index, variant, no_feat, mirror=mirror), True)

    def test_rejects_decision_and_digest_tampering(self):
        cav = self.cases[("cavalry", 200, 0, False)]
        siege = self.cases[("siege", 200, 0, False)]
        nav = self.cases[("naval", 200, 0, False)]
        flipped = [(*cav["decisions"][0][:2], not cav["decisions"][0][2]), *cav["decisions"][1:]]
        bad = [
            ("cavalry", 200, 0, _rehash({**deepcopy(cav), "decisions": cav["decisions"][:-1]}), "missing decision"),
            ("naval", 200, 0, _rehash({**deepcopy(nav), "decisions": [*nav["decisions"], (84, "keep", False)]}), "decision count"),
            ("siege", 200, 0, _rehash({**deepcopy(siege), "decisions": []}), "non-empty"),
            ("cavalry", 200, 0, _rehash({**deepcopy(cav), "decisions": [(0, "bogus", True), *cav["decisions"][1:]]}), "illegal action"),
            ("siege", 200, 0, _rehash({**deepcopy(siege), "decisions": [(1, *siege["decisions"][0][1:]), *siege["decisions"][1:]]}), "decision 0 mismatch"),
            ("cavalry", 200, 0, _rehash({**deepcopy(cav), "decisions": flipped, "issued": cav["issued"] - 1}), "decision 0 mismatch"),
            ("cavalry", 200, 0, _rehash({**deepcopy(cav), "decisions": [(0, "withdraw", True), *cav["decisions"][1:]]}), "illegal action"),
            ("siege", 200, 0, _rehash({**deepcopy(siege), "decisions": [(t, "withdraw", i == 0) for i, (t, _, _) in enumerate(siege["decisions"])]}), "outcome "),
            ("cavalry", 200, 0, {**deepcopy(cav), "issued": cav["issued"] + 1}, "issued mismatch"),
            ("siege", 200, 0, {**deepcopy(siege), "commands_sha256": "0" * 64}, "commands_sha256 mismatch"),
            ("naval", 200, 0, {**deepcopy(nav), "tick": nav["tick"] - 1}, "tick mismatch"),
        ]
        with patch.object(doctrine, "advise", side_effect=AssertionError("teacher called")):
            for i, (topic, index, variant, rep, msg) in enumerate(bad):
                with self.subTest(case=i, topic=topic), self.assertRaisesRegex(ValueError, msg):
                    reexecute.verify(topic, index, variant, rep)

    def test_rejects_outcome_type_and_schema_tampering(self):
        cav = self.cases[("cavalry", 200, 0, False)]
        siege = self.cases[("siege", 200, 0, False)]
        nav_dead = self.cases[("naval", 200, 0, False)]
        nav_alive = self.cases[("naval", 200, 1, True)]
        bad = [
            ("cavalry", 200, 0, False, _with_outcome(cav, dealt=cav["outcome"]["dealt"] + 1), "outcome 'dealt'"),
            ("naval", 200, 1, True, _with_outcome(nav_alive, advance_ct=nav_alive["outcome"]["advance_ct"] + 1), "outcome 'advance_ct'"),
            ("naval", 200, 1, True, _with_outcome(nav_alive, advanced_alive=True), "outcome 'advanced_alive'"),
            ("naval", 200, 0, False, _with_outcome(nav_dead, dead=True), "outcome 'dead'"),
            ("siege", 200, 0, False, _with_outcome(siege, never_fired=False), "outcome 'never_fired'"),
            ("siege", 200, 0, False, _with_outcome(siege, hp=float(siege["outcome"]["hp"])), "outcome 'hp'"),
            ("siege", 200, 0, False, {**deepcopy(siege), "issued": True}, "invalid report field types"),
            ("siege", 200, 0, False, {**deepcopy(siege), "tick": False}, "invalid report field types"),
            ("siege", 200, 0, False, _rehash({**deepcopy(siege), "decisions": [(False, *siege["decisions"][0][1:]), *siege["decisions"][1:]]}), "invalid field types"),
            ("siege", 200, 0, False, _rehash({**deepcopy(siege), "decisions": [(*siege["decisions"][0][:2], 1), *siege["decisions"][1:]]}), "invalid field types"),
            ("cavalry", 200, 0, False, {**deepcopy(cav), "outcome": {k: v for k, v in cav["outcome"].items() if k != "hp"}}, "outcome keys"),
            ("cavalry", 200, 0, False, _with_outcome(cav, extra=0), "outcome keys"),
            ("cavalry", 200, 0, False, {**deepcopy(cav), "extra": 1}, "invalid report type or keys"),
            ("cavalry", 200, 0, False, {k: v for k, v in cav.items() if k != "tick"}, "invalid report type or keys"),
            ("cavalry", 200, 0, False, {**deepcopy(cav), "decisions": [(0, "guard")]}, "3-item"),
            ("cavalry", 200, 0, False, "not-a-dict", "invalid report type or keys"),
            ("cavalry", 200, 1, False, cav, "mismatch"),
            ("cavalry", 200, 0, 0, cav, "invalid scenario options"),
        ]
        with patch.object(doctrine, "advise", side_effect=AssertionError("teacher called")):
            for i, (topic, index, variant, mirror, rep, msg) in enumerate(bad):
                with self.subTest(case=i, topic=topic), self.assertRaisesRegex(ValueError, msg):
                    reexecute.verify(topic, index, variant, rep, mirror=mirror)
