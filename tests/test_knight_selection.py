"""Checks on synthetic records. No dependence on the private run or the holdout."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from training.knight_search import assess, protocol as pr, selection as sel
from training.tactical_clone import frozen_policy as fp


def win(prior, seed, value=0):
    return dict(prior=prior, seed=seed, genes=[value] + [0] * 20, train_score=1)


def report():
    metrics = dict(utility=dict(delta=1, ci95=[.25, 2.0]), worker_kills=dict(delta=0),
                   never_fired=dict(delta=.05), tc_received=dict(delta=0), spear_damage=dict(delta=0))
    counts = dict(cases=972, layouts=18, variants=18, mirror_mismatches=dict(candidate=0, baseline=0))
    return dict(counts=counts, overall=dict(metrics=metrics))


class SelectionTests(unittest.TestCase):
    def test_ranking_uses_registered_order(self):
        pool = {"b": win("blind", 29), "c": win("clone", 41), "d": win("manual", 79, -1),
                "a": win("clone", 29), "e": win("manual", 41)}
        totals = dict.fromkeys(pool, 1)
        self.assertEqual(sel.rank(pool, totals), ["e", "a", "c", "b", "d"])
        totals["d"] = 2
        self.assertEqual(sel.rank(pool, totals)[0], "d")
        for bad in ({"a": 2}, dict(totals, d=True), dict(totals, d=1.5)):
            with self.assertRaises(ValueError):
                sel.rank(pool, bad)

    def test_all_branch_indices_and_early_termination(self):
        for leaf in range(27):
            digits = iter((leaf // 9, leaf // 3 % 3, leaf % 3))
            self.assertEqual(sel.choose_leaf([{}] * 13, lambda x: fp.ACTIONS[next(digits)]), leaf)
        self.assertEqual(sel.choose_leaf([{}] + [None] * 12, lambda x: "withdraw"), 18)
        with self.assertRaises(ValueError):
            sel.choose_leaf([{}] * 13, lambda x: None)

    def test_config_and_terminal_checks(self):
        item = win("manual", 29, 2)
        self.assertEqual(sel.configure(item)["deltas"][0], [2, 0, 0])
        with self.assertRaises(ValueError):
            sel.configure(win("manual", 29, -4))
        with self.assertRaises(ValueError):
            sel.score_split(None, None, None, {"a": item, "b": item}, "final", "0" * 64,
                            lock="some text")

    def test_sealed_pool_and_precommit(self):
        pool = {"manual-29": win("manual", 29), "clone-41": win("clone", 41)}
        ranking = [dict(id=k, candidate=sel.digest(v), l1=0, score=3) for k, v in pool.items()]
        key = "manual-29"
        rec = dict(plan=pr.PLAN_HASH, fit=sel.device()["train"]["result"], validation="v", roots=3,
                   ranking=ranking, selected=key, policy=sel.digest(sel.configure(pool[key])),
                   candidates=sel.digest(pool), groups={"v0": "g"})
        pin = assess.public_record(rec)
        self.assertEqual(assess.unlock(rec, pool, pin), {key: pool[key]})
        for changed in (dict(rec, groups={}), dict(rec, selected="clone-41")):
            with self.assertRaises(ValueError):
                assess.unlock(changed, pool, pin)
        wrong = dict(rec, selected="clone-41", policy=sel.digest(sel.configure(pool["clone-41"])))
        with self.assertRaises(ValueError):
            assess.unlock(wrong, pool, assess.public_record(wrong))
        with self.assertRaises(ValueError):
            assess.unlock(rec, dict(pool, extra=win("blind", 29)), pin)

    def test_published_receipts_do_not_contain_weights(self):
        pin = json.loads(assess.LOCK.read_bytes())
        device = sel.device()
        p = pr.plan()
        self.assertEqual(pin["fit"], device["train"]["result"])
        self.assertEqual(pin["selected"], pin["ranking"][0]["id"])
        self.assertEqual(len(pin["ranking"]), len(p["search"]) * len(p["study"]["seeds"]))
        self.assertEqual(device["train"]["candidate_root_scores"],
                         device["train"]["candidates"] * device["train"]["roots"])
        self.assertNotIn("genes", json.dumps(pin))

    def test_no_final_access_if_selection_missing(self):
        with patch.object(sel, "contenders", return_value={}), patch.object(fp, "load"), \
                patch.object(assess.shards, "load", side_effect=ValueError("missing")), \
                patch.object(assess.corpus, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "missing"):
                assess.phase(None, None, None, None, "final")
            prepare.assert_not_called()

    def test_boundaries_and_completeness(self):
        samples = {k: report() for k in pr.plan()["frozen"]}
        self.assertTrue(assess.check_outcome(samples, "final")["passed"])
        for metric, delta in (("never_fired", .050001), ("tc_received", .000001),
                              ("worker_kills", -.000001), ("spear_damage", .000001)):
            edited = deepcopy(samples)
            edited["manual"]["overall"]["metrics"][metric]["delta"] = delta
            for phase in ("validation", "final"):
                self.assertEqual(assess.check_outcome(edited, phase)["failed"], [metric])
        samples["clone"]["overall"]["metrics"]["utility"]["ci95"][0] = 0
        self.assertTrue(assess.check_outcome(samples, "validation")["passed"])
        self.assertEqual(assess.check_outcome(samples, "final")["failed"], ["clone.ci95_low"])
        samples["withdraw"]["overall"]["metrics"]["utility"]["delta"] = 0
        self.assertEqual(assess.check_outcome(samples, "validation")["failed"], ["withdraw.utility"])
        samples["blind"]["counts"]["cases"] -= 1
        with self.assertRaises(ValueError):
            assess.check_outcome(samples, "validation")

    def test_stress_uses_only_two_controls_and_nonnegative_difference(self):
        samples = {k: report() for k in pr.plan()["stress_controls"]}
        samples["manual"]["overall"]["metrics"]["utility"]["delta"] = 0
        self.assertTrue(assess.check_outcome(samples, "stress")["passed"])
        samples["manual"]["counts"]["mirror_mismatches"]["candidate"] = 1
        self.assertIn("manual.candidate.mirror", assess.check_outcome(samples, "stress")["failed"])
        with self.assertRaises(ValueError):
            assess.check_outcome({"manual": samples["manual"]}, "stress")
