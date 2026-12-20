from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import unittest

from sim import Rules, acceptance, match
from sim.rules import digest
from tools import sim_match_review as mr, sim_match_table as mt


class MatchReview(unittest.TestCase):
    def test_camps(self):
        def build(uid, owner, kind="mining_camp"):
            return dict(actor=uid, owner=owner, event="constructed", kind_name=kind, tick=3)

        def cargo(target, resource="gold"):
            return dict(event="delivery", actor=23, target=target, tick=4, resource=resource, amount=7)

        events = [build(3, 1), build(4, 1), build(5, 2), build(6, 1, "lumber_camp"),
                  build(8, 1, "market"), cargo(4), cargo(4, "stone"), cargo(6, "wood"),
                  cargo(7), cargo(8), dict(event="death", actor=3, tick=6)]
        raw = deepcopy(events)
        camps = mr.camp_activity(events, 9)
        self.assertEqual(events, raw)
        self.assertEqual([c["number"] for c in camps], [1, 2, 1, 1])
        self.assertEqual(camps[0]["removed"], 6)
        self.assertEqual(camps[1]["resources"], {"gold": 7, "stone": 7})
        ag = mt._camps(camps)
        self.assertEqual(ag["mining_camp"]["initial"]["used"], 0)
        self.assertEqual(ag["mining_camp"]["later"]["visits"], 2)
        self.assertEqual(ag["lumber_camp"]["initial"]["used"], 1)
        for bad in (build(4, 1), cargo(3), dict(cargo(6), amount=0), dict(cargo(4), tick=10)):
            with self.assertRaises(ValueError):
                mr.camp_activity(events + [bad], 9)

    def test_next_accepted_does_not_imply_completion(self):
        a = dict(event="rejected", tick=3, owner=2, actor=5, verb="build",
                 item="farm", reason="occupied", point=(1, 2))
        b = dict(a, event="accepted", tick=12, point=(2, 3))
        events = [a, dict(b, owner=1), dict(b, item="dock"), dict(b, verb="repair")]
        self.assertIsNone(mr.rejections(events)[0]["next_accepted"])
        pair, = mr.rejections(events + [b, dict(b, tick=15)])
        self.assertEqual(pair["next_accepted"], b)
        row = mt._rejected(pair, 2)
        self.assertEqual(row["next_accepted_s"], 4.5)
        self.assertTrue(row["same_actor"] and row["moved_site"])

    def test_match_bound_to_exact_result(self):
        root = Path(__file__).resolve().parents[1]
        rules = Rules.load(root / "sim" / "standard.json")
        book = match.openings(root / "sim" / "combined.json")
        games = list(acceptance.skirmishes(12))
        w, bots = match.setup(games[0], seed=17, trace=True, rules=rules, book=book)
        row = acceptance.settle(w, bots, games[0].interval)
        row.update(mode="match", reverse=False, config=asdict(games[0]))
        raw = json.dumps(dict(rows=[row] * 4, seed=17, full=True, ok=True, mirror=True,
                              match_rules=rules.fingerprint, match_openings=digest(book))).encode()
        d = mr.review(raw, root, "standard", 17, 0, False)
        self.assertTrue(d["raid"]["trace"]["complete"])
        panel = dict(source_report=sha256(raw).hexdigest())
        view = mt.summarize(d, panel, row, "standard", 0)
        self.assertEqual(view["status"], "timeout")
        self.assertEqual(view["combat"]["rams"], 0)
        for key in ("source", "index", "profile", "hashes", "tick", "reverse"):
            bad = dict(d, **{key: None})
            with self.assertRaises(ValueError):
                mt.summarize(bad, panel, row, "standard", 0)
        with self.assertRaisesRegex(ValueError, "diverged"):
            mr.replay(games[0], dict(row, events="changed"), 17, rules, book)
        with self.assertRaisesRegex(ValueError, "seed"):
            mr.review(raw, root, "standard", 11, 0, False)


if __name__ == "__main__":
    unittest.main()
