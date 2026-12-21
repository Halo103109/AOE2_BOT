"""Offline tests for adapting mirrored battle.play validation runs to weakness rows."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import unittest

from training.apprentice import evidence, weakness as wk

SHAS = {"rule": sha256(b"rule").hexdigest(), "student": sha256(b"student").hexdigest()}
METRICS = {"dealt": "higher", "received": "lower"}


def layouts(n=2):
    return {f"arena:{k}": {"index": 2100 + k, "sha256": sha256(f"lay{k}".encode()).hexdigest()}
            for k in range(n)}


def report(dealt, received, choices=("hold", "charge")):
    decisions = [(12 * i, c, i % 2 == 1) for i, c in enumerate(choices)]
    return dict(outcome=dict(dealt=dealt, received=received, hp=30, dead=False),
                issued=sum(d[2] for d in decisions), decisions=decisions, tick=120,
                commands_sha256=wk.canonical_digest(decisions),
                features_sha256=wk.canonical_digest([]))


def records(lays, score=lambda g, v, m, p: (5.0 if p == "rule" else 3.0, 4)):
    return [dict(topic="cavalry", group=g, index=info["index"], variant=v, mirror=m, policy=p,
                 split="validation", teacher_disconnected=True, model_sha256=SHAS[p],
                 report=report(*score(g, v, m, p)))
            for g, info in lays.items() for v in range(4) for m in (False, True)
            for p in ("student", "rule")]


def adapt(recs, lays, **kw):
    args = dict(topic="cavalry", metrics=METRICS, executor_sha=SHAS, layouts=lays)
    args.update(kw)
    return evidence.rows(recs, **args)


def declaration(lays):
    thresholds = dict(min_layouts=2, min_cases_per_layout=4, require_balanced_layouts=True,
                      max_layout_imbalance_ratio=1.0, require_mirrors=True,
                      mirror_tolerance=0.0, max_mirror_mismatches=0, max_unexplained_diff=0.0,
                      max_rejection_rate=0.0, max_execution_error_rate=0.0,
                      min_weakness_gap=1.0, require_ci_excludes_zero=False,
                      min_worse_layout_share=1.0, bootstrap_seed=3, bootstrap_draws=200)
    return dict(
        skill="cavalry", target="mirror_validation", subject="student",
        executors=dict(rule=dict(id="rule", digest=SHAS["rule"]),
                       student=dict(id="student", digest=SHAS["student"]), teacher=None),
        controls=dict(rule=dict(id="rule", digest=SHAS["rule"], kind="baseline")),
        scope=dict(environment=wk.ENV_UNCALIBRATED_SIM, split="validation",
                   primary_metric="dealt", metrics=METRICS, reference_controls=["rule"],
                   expected_layouts=sorted(lays)),
        thresholds=thresholds)


class Adapt(unittest.TestCase):
    def test_rows_shape_and_assessment(self):
        lays = layouts()
        recs = records(lays)
        before = deepcopy(recs)
        out = adapt(recs, lays)
        self.assertEqual(recs, before)
        self.assertEqual(len(out), 2 * 4 * 2 * 2)
        self.assertEqual({r["case"] for r in out}, {"0", "1", "2", "3"})
        first = out[0]
        self.assertEqual(first["environment"], "uncalibrated_sim")
        self.assertEqual(first["metrics"], {"dealt": 5.0, "received": 4})
        self.assertEqual(first["execution"], dict(orders_issued=1, orders_rejected=0,
                                                  execution_errors=0, executable=True))
        self.assertEqual(first["layout_digest"], lays[first["layout"]]["sha256"])
        self.assertEqual(adapt(list(reversed(recs)), lays), out)
        result = wk.assess_skill(declaration(lays), out)
        self.assertEqual(result["evidence_issues"], [])
        self.assertEqual(result["execution_issues"], [])
        self.assertEqual(result["verdict"], wk.VERDICT_OPTIMIZE)
        self.assertEqual(result["execution_summary"]["orders_issued"], 16)

    def test_mirror_asymmetry_is_passed_through(self):
        lays = layouts()
        def skew(g, v, m, p):
            return (5.0 + (m and v == 2 and p == "student"), 4)
        out = adapt(records(lays, skew), lays)
        result = wk.assess_skill(declaration(lays), out)
        self.assertEqual(result["verdict"], wk.VERDICT_FIX_EXECUTION)
        self.assertIn("unexplained_mirror_asymmetry", result["execution_issues"])

    def test_rejects_bad_records(self):
        lays = layouts()
        bad_sha = "0" * 64

        def field(key, value):
            return lambda rs: rs[3].__setitem__(key, value)

        def rep(key, value):
            return lambda rs: rs[3]["report"].__setitem__(key, value)

        def out(key, value):
            return lambda rs: rs[3]["report"]["outcome"].__setitem__(key, value)

        cases = {
            "missing": lambda rs: rs.pop(5),
            "duplicate": lambda rs: rs.append(deepcopy(rs[0])),
            "duplicate_replaces": lambda rs: rs.__setitem__(1, deepcopy(rs[0])),
            "teacher": field("teacher_disconnected", False),
            "teacher_truthy": field("teacher_disconnected", 1),
            "split": field("split", "final"),
            "topic": field("topic", "siege"),
            "group": field("group", "arena:9"),
            "index": field("index", 1),
            "variant": field("variant", 4),
            "variant_bool": field("variant", True),
            "mirror": field("mirror", 1),
            "policy": field("policy", "teacher"),
            "model": field("model_sha256", SHAS["student"]),
            "model_fake": field("model_sha256", "abc"),
            "extra_key": field("seed", 1),
            "commands": rep("commands_sha256", bad_sha),
            "features": rep("features_sha256", "F" * 64),
            "issued": rep("issued", 2),
            "decision": rep("decisions", [(0, "hold", "yes")]),
            "decision_order": rep("decisions", [(24, "a", False), (12, "b", False)]),
            "report_key": rep("rejected", 0),
            "nan": out("dealt", float("nan")),
            "inf": out("received", float("inf")),
            "bool": out("dealt", True),
            "text": out("dealt", "5"),
            "metric_missing": lambda rs: rs[3]["report"]["outcome"].pop("received"),
            "field_mismatch": out("extra", 0),
        }
        for name, mutate in cases.items():
            recs = records(lays)
            mutate(recs)
            if name in ("decision", "decision_order"):
                recs[3]["report"].update(issued=0, commands_sha256=wk.canonical_digest(
                    recs[3]["report"]["decisions"]))
            with self.subTest(name), self.assertRaises(ValueError):
                adapt(recs, lays)

    def test_rejects_bad_arguments(self):
        lays = layouts()
        recs = records(lays)
        dup = deepcopy(lays)
        dup["arena:1"]["sha256"] = dup["arena:0"]["sha256"]
        same_index = deepcopy(lays)
        same_index["arena:1"]["index"] = 2100
        extra = dict(lays, **{"arena:7": {"index": 7, "sha256": "7" * 64}})
        for kw in [dict(metrics={}), dict(metrics={"dealt": "up"}),
                   dict(executor_sha={"rule": SHAS["rule"]}),
                   dict(executor_sha=dict(SHAS, teacher="1" * 64)),
                   dict(executor_sha={"rule": SHAS["rule"], "student": SHAS["rule"]}),
                   dict(executor_sha=dict(SHAS, student="xyz")),
                   dict(layouts={}), dict(layouts=dup), dict(layouts=same_index),
                   dict(layouts=extra), dict(topic="")]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                adapt(recs, kw.pop("layouts", lays), **kw)
        with self.assertRaises(ValueError):
            adapt(tuple(recs), lays)


class RealPlay(unittest.TestCase):
    def test_battle_play_reports(self):
        from training.apprentice import battle, doctrine

        def student(topic, x, legal):
            return legal[0]

        lays = {"arena:a": {"index": 202, "sha256": "a" * 64},
                "arena:b": {"index": 205, "sha256": "b" * 64}}
        recs = []
        for g, info in lays.items():
            for v in range(4):
                for m in (False, True):
                    for p, choose in (("rule", doctrine.advise), ("student", student)):
                        _, rep = battle.play("cavalry", info["index"], v, choose, mirror=m, group=g)
                        recs.append(dict(topic="cavalry", group=g, index=info["index"],
                                         variant=v, mirror=m, policy=p, split="validation",
                                         teacher_disconnected=True, model_sha256=SHAS[p],
                                         report=rep))
        out = adapt(recs, lays)
        self.assertEqual(len(out), 32)
        result = wk.assess_skill(declaration(lays), out)
        self.assertEqual(result["evidence_issues"], [])
        self.assertIn(result["verdict"], wk.VERDICTS)
        recs[0]["report"]["issued"] += 1
        with self.assertRaises(ValueError):
            adapt(recs, lays)


if __name__ == "__main__":
    unittest.main()
