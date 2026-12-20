"""Synthetic release reports. These fixtures never count as completed matches."""
from copy import deepcopy
from dataclasses import asdict
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sim import acceptance, batch
from tools import sim_mirror_probe as probe, sim_release_review as review


def fixture():
    plans = [asdict(cfg) for cfg in acceptance.skirmishes(4200)]
    control = ["land", "sea", "armies_2v1", "armies_squad_ffa3"]
    rows = []
    for reverse in (False, True):
        for case in [*control, *plans]:
            row = dict(rules="rules", initial="initial", final="rev" if reverse else "fwd",
                       events="events", reverse=reverse, status="timeout", winners=[], reason="time",
                       tick=8400, seconds=4200, rejections=[], transport=dict(outcomes={}, voyages=0),
                       reconciliation=dict(ok=True, state_ok=True, errors=[]), players={}, counts={})
            if isinstance(case, str):
                row.update(mode="arena" if case in control[:2] else "armies", name=case)
            else:
                row.update(mode="match", config=case, players={str(i+1): {"built": {}}
                           for i in range(len(case["teams"]))})
                row["counts"] = dict(delivery=1, constructed=4, trained=1, researched=1,
                                     damage=1, death=1, tree_cleared=2)
                row["players"]["1"]["built"].update(lumber_camp=2, mining_camp=2)
                if case["terrain"] == "islands":
                    row["transport"] = dict(outcomes={"cross_island": 2}, voyages=2)
            rows.append(row)
    jobs = [dict(id=j["id"], status="match", same=dict(job=True, outcome=True, report=True, rules=True,
                 state=True, trajectory=True), hp_error=0, stock_error=0, tick_error=0)
            for j in batch.benchmark_jobs()]
    return dict(schema="sim.acceptance.v1", seed=17, seconds=4200, full=True, mirror=True, strict_mirror=True,
                custom_matches=True, workers=2, match_rules="rules", match_openings="book", rows=rows,
                pairs=list(acceptance.pairs(rows)), observed=acceptance.coverage(rows), accounting_errors=[],
                ok=True, batch=dict(all_match=True, counts={"match": len(jobs)}, rows=jobs))


class Review(unittest.TestCase):
    @staticmethod
    def check(case):
        review.verify_panel(case, 17, "work", "rules", "book")

    def test_recompute_counters_and_scenarios(self):
        data = fixture()
        self.check(data)
        for path, value in (
            (("seconds",), 90), (("rows", 4, "seconds"), 30), (("rows", 4, "tick"), 7000),
            (("rows", 3, "status"), "unknown"), (("rows", 2, "status"), "win"),
            (("rows", 1, "counts"), {"fire": -1}), (("rows", 4, "players"), {}),
            (("match_openings",), "other"), (("strict_mirror",), False),
            (("accounting_errors",), [3]), (("rows", 0, "reconciliation", "state_ok"), False),
            (("rows", 2, "winners"), [2]), (("rows", 4, "counts", "damage"), 20),
            (("rows", 5, "config", "teams"), [1, 2, 2]), (("rows", 6, "transport", "voyages"), 3),
            (("rows", 7, "counts", "rejected"), 4), (("rows", 11, "reverse"), False),
            (("batch", "rows", 3, "same", "trajectory"), False), (("batch", "rows", 0, "id"), "missing"),
        ):
            bad = deepcopy(data)
            obj = bad
            for part in path[:-1]:
                obj = obj[part]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.check(bad)

    def test_trace_must_end_at_the_same_tick_and_use_matching_profiles(self):
        data = fixture()
        row, other = data["rows"][5], data["rows"][13]
        runs = [{k: r[k] for k in ("reverse", "initial", "final", "events")} for r in (row, other)]
        cfg = dict(row["config"], seed=17, seconds=None, pos_tol=1e-5, num_tol=1e-9, rules_fingerprint="rules",
                   openings_digest="book", strategies=["test"]*3)
        trace = dict(schema="sim.mirror_probe.v1", config=cfg, status="matched", divergence=None,
                     ticks_checked=8400, time_s=4200, max_pos_error=0, runs=runs)
        review.verify_trace(trace, data, row, other, "test")
        for changed in (dict(ticks_checked=8320), dict(status="walltime"), dict(max_pos_error=0.02),
                        dict(runs=runs[::-1]), dict(runs=[runs[0], dict(runs[1], events="wrong")]),
                        dict(runs=[dict(runs[0], final="wrong"), runs[1]]), dict(config=dict(cfg, num_tol=.1)),
                        dict(config=dict(cfg, seed=9)), dict(config=dict(cfg, rules_fingerprint="other")),
                        dict(config=dict(cfg, strategies=["test"]*2)), dict(divergence={"kind": "order"})):
            with self.subTest(keys=changed.keys()), self.assertRaises(ValueError):
                review.verify_trace(dict(trace, **changed), data, row, other, "test")

    def test_short_real_pair_must_match_both_full_event_logs(self):
        opts = acceptance.inputs()
        rows = [next(acceptance.matches(17, 24, rev, opts)) for rev in (False, True)]
        rows = json.loads(json.dumps(rows))  # file representation, including teams and strategy lists
        cfg = next(acceptance.skirmishes(24))
        trace = probe.probe_match(cfg, seed=17, **opts)
        trial = dict(seed=17, match_rules=opts["rules"].fingerprint, match_openings=review.digest(opts["book"]))
        review.verify_trace(trace, trial, *rows, opts["book"]["default"])
        rows[1]["events"] = rows[0]["events"]
        with self.assertRaisesRegex(ValueError, "state or events"):
            review.verify_trace(trace, trial, *rows, opts["book"]["default"])
        for arg in ("pos_tol", "num_tol", "seconds", "max_wall_s"):
            with self.subTest(argument=arg), self.assertRaises(ValueError):
                probe.probe_match(cfg, **{arg: float("nan")})

    def test_reject_ambiguous_values_before_comparing_runs(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "summary.json"
            for raw in ('{"a":1,"a":1}', '{"a":NaN}', '{"b":1e900}'):
                p.write_text(raw, encoding="utf8")
                with self.subTest(raw=raw), self.assertRaises(ValueError):
                    review.reviewed(p)

    def test_probe_keeps_failures_and_refuses_overwrites_or_duplicate_runs(self):
        from unittest.mock import patch

        with TemporaryDirectory() as td:
            folder = Path(td)
            for ids in ([], [0, 0], [-1], [4], [True]):
                with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "selection"):
                    review.record_traces("standard", folder, "test", 17, ids)
            rows = [dict(status=s, ticks_checked=42, max_pos_error=0.2) for s in ("diverged", "matched")]
            with patch.object(probe, "probe_match", side_effect=rows) as run, patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "unmatched"):
                    review.record_traces("standard", folder, "test", 17, [2, 3])
                self.assertEqual(run.call_count, 2)
            with self.assertRaisesRegex(ValueError, "already exists"):
                review.record_traces("standard", folder, "test", 17, [1, 2])
            self.assertEqual([review.reviewed(p)[0] for p in sorted(folder.iterdir())], rows)

    def test_native_rules_and_openings_must_match_regular_panel(self):
        from unittest.mock import patch

        target = {"panels": {"work": dict(match_rules="a", match_openings="b")}}
        evidence = {"profiles": {"work": dict(rules="a", openings="b")}}
        with patch.object(review, "native_results", return_value=evidence):
            review.join_native(target, Path("."), "test")
            self.assertEqual(target["native"], evidence)
            for name in ("rules", "openings"):
                altered = deepcopy(target)
                altered["panels"]["work"]["match_" + name] = "other"
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "inputs"):
                    review.join_native(altered, Path("."), "test")

    def test_preflight_rechecks_every_civilization_and_map_before_compacting(self):
        inputs = acceptance.inputs()
        rules, book = inputs["rules"], inputs["book"]
        data = review.starters(rules, book, previous=deepcopy(book))
        self.assertEqual(data["map_civ_pairs"], len(rules.civilizations) * len(review.match.TERRAINS))
        self.assertGreaterEqual(data["cases"], data["map_civ_pairs"])
        self.assertGreaterEqual(data["commands"], data["cases"])
        self.assertEqual(len(data["paired_commands"]), 64)
        bad = deepcopy(book)
        bad["systems"]["battlefield"]["healers"]["unknown-worker"] = {"rate": 4, "range": 4}
        with self.assertRaisesRegex(ValueError, "incompatible pair"):
            review.starters(rules, bad)

    def test_preflight_and_opening_replay_must_agree_on_receipt_count(self):
        inputs = acceptance.inputs()
        case = dict(civ="", terrain="open", strategies=["rush", "boom"], ticks=6, orders=[0, 0])
        with self.assertRaisesRegex(ValueError, "preflight and opening differ"):
            review.first_turn(inputs["rules"], inputs["book"], case)
