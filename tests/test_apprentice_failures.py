"""Offline synthetic tests for training.apprentice.failures."""
from __future__ import annotations

from copy import deepcopy
import json, random, unittest

from training.apprentice.failures import BASE_OUTCOME_KEYS, DEALT_KEYS, NAVAL_OUTCOME_KEYS, select


def _outcome(topic: str, **kw) -> dict:
    out = {k: 0 for k in (NAVAL_OUTCOME_KEYS if topic == "naval" else BASE_OUTCOME_KEYS)}
    out.update(kw)
    out["dealt"] = kw["dealt"] if "dealt" in kw else sum(out[k] for k in DEALT_KEYS)
    out["fired"] = kw["fired"] if "fired" in kw else int(out["dealt"] > 0)
    out["never_fired"] = kw["never_fired"] if "never_fired" in kw else int(out["fired"] == 0)
    out["received"] = kw["received"] if "received" in kw else max(out["shore"], out["spears"])
    out["hp"] = kw["hp"] if "hp" in kw else (0 if out["dead"] else 100)
    return out


def _rec(topic: str, group: str, index: int, variant: int, tag: str, **kw) -> dict:
    return {"group": group, "index": index, "variant": variant,
            "outcome": _outcome(topic, **kw), "commands_sha256": (tag * 64)[:64]}


class FailuresTest(unittest.TestCase):
    def test_cavalry_overlap_group_cap_and_order_invariance(self):
        recs = [
            _rec("cavalry", "g1", 1, 0, "a", shore=15, spears=20, received=35, worker=10),
            _rec("cavalry", "g1", 1, 1, "b", shore=25, spears=25, received=100, dead=1),
            _rec("cavalry", "g2", 2, 0, "c", shore=10, received=40, military=12),
            _rec("cavalry", "g3", 3, 2, "d", spears=40, received=100, dead=1, worker=30),
            _rec("cavalry", "g4", 4, 0, "e", received=0),  # safe zero-damage withdrawal
        ]
        snap = deepcopy(recs)
        res = select("cavalry", recs, per_reason=2)
        self.assertEqual(recs, snap)
        json.dumps(res, allow_nan=False)
        self.assertEqual(list(res), ["building_or_spear_damage", "no_worker_damage", "dead", "never_fired"])
        self.assertEqual([(x["group"], x["variant"], x["score"]) for x in res["building_or_spear_damage"]],
                         [("g1", 1, 50), ("g3", 2, 40)])
        self.assertEqual([(x["group"], x["score"]) for x in res["no_worker_damage"]], [("g1", 100), ("g2", 40)])
        self.assertEqual([(x["group"], x["score"]) for x in res["dead"]], [("g1", 100), ("g3", 70)])
        self.assertEqual([(x["group"], x["score"]) for x in res["never_fired"]], [("g1", 100), ("g4", 0)])
        self.assertEqual(set(res["dead"][0]), {"group", "index", "variant", "score", "commands_sha256"})
        rng = random.Random(7)
        for _ in range(5):
            shuffled = list(recs)
            rng.shuffle(shuffled)
            self.assertEqual(select("cavalry", shuffled, per_reason=2), res)
        self.assertEqual(select("cavalry", tuple(recs), per_reason=2), res)

    def test_siege_naval_ties_empty_and_zero_damage(self):
        sres = select("siege", [
            _rec("siege", "g2", 5, 1, "1", market=30), _rec("siege", "g1", 5, 2, "2", market=30),
            _rec("siege", "g1", 5, 0, "3", market=30), _rec("siege", "g3", 6, 0, "4", market=80, production=20),
            _rec("siege", "g4", 7, 0, "5", fired=1, dealt=0),
        ])
        self.assertEqual([(x["group"], x["variant"], x["score"]) for x in sres["market_without_production"]],
                         [("g1", 0, 30), ("g2", 1, 30)])
        self.assertEqual((sres["dead"], sres["never_fired"]), ([], []))
        nres = select("naval", [
            _rec("naval", "n2", 2, 0, "a", shore=25.5, fired=1, dealt=0),
            _rec("naval", "n1", 1, 3, "b", shore=25.5, fired=1, dealt=0),
            _rec("naval", "n3", 3, 0, "c", fired=1, dealt=0, advance_ct=-150),
        ])
        self.assertEqual([(x["group"], x["score"]) for x in nres["shore_damage"]], [("n1", 25.5), ("n2", 25.5)])
        self.assertEqual((nres["dead"], nres["never_fired"]), ([], []))
        for topic in ("cavalry", "siege", "naval"):
            self.assertTrue(all(v == [] for v in select(topic, []).values()))
        self.assertTrue(all(v == [] for v in select("cavalry", [_rec("cavalry", "g1", 0, 0, "a", worker=20)]).values()))

    def test_strict_input_validation(self):
        ok = _rec("cavalry", "g1", 0, 0, "a", worker=10)
        for args, kw in [(("army", [ok]), {}), (("", [ok]), {}), ((None, [ok]), {}),
                         (("cavalry", [ok]), {"per_reason": 0}), (("cavalry", [ok]), {"per_reason": True}),
                         (("cavalry", [ok]), {"per_reason": 1.0}), (("cavalry", None), {}), (("cavalry", {}), {}),
                         (("cavalry", iter([ok])), {}), (("cavalry", [ok, deepcopy(ok)]), {}),
                         (("cavalry", [ok, _rec("cavalry", "g1", 0, 0, "b", worker=5)]), {})]:
            with self.assertRaises(ValueError):
                select(*args, **kw)
        bad_out = [
            None, _outcome("naval", worker=10), {**_outcome("cavalry", worker=10), "dealt": 99},
            {**_outcome("cavalry", worker=10), "shore": 5, "received": 2}, {**_outcome("cavalry", dead=1), "hp": 10},
            {**_outcome("cavalry"), "fired": 0, "never_fired": 0}, {**_outcome("cavalry", worker=10), "fired": 0, "never_fired": 1},
            {**_outcome("cavalry", worker=10), "hp": float("nan")}, {**_outcome("cavalry", worker=10), "dead": True},
            _outcome("cavalry", shore=1e308, spears=1e308, received=1e308, worker=1),
            _outcome("cavalry", worker=1e308, military=1e308, dealt=1e308),
        ]
        bad_records = [
            {**ok, "extra": 1}, {k: v for k, v in ok.items() if k != "variant"},
            {**ok, "group": " g1"}, {**ok, "group": ""}, {**ok, "group": "g\n1"},
            {**ok, "index": -1}, {**ok, "index": True}, {**ok, "variant": 4}, {**ok, "variant": False},
            {**ok, "commands_sha256": "abc"}, {**ok, "commands_sha256": "A" * 64},
            *({**ok, "outcome": o} for o in bad_out),
        ]
        for rec in bad_records:
            with self.subTest(rec=rec), self.assertRaises(ValueError):
                select("cavalry", [rec])
        for rec in (_rec("naval", "n1", 0, 0, "a", dead=1, advanced_alive=1), _rec("naval", "n1", 0, 0, "a", advance_ct=1.5)):
            with self.assertRaises(ValueError):
                select("naval", [rec])
