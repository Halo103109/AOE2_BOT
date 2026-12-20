"""Offline negative and real-match regression tests for tools.sim_release_review.

Uses only public repository rules, synthetic fixtures, short offline matches, and
public native-check JSON fixtures. Never loads a dynamic library or private data.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim import Rules, acceptance, batch, match
from sim.rules import digest
from tools import sim_mirror_probe as probe, sim_release_review as review

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DEFAULT = ROOT / "experiments" / "sim-completeness" / "native-default-v1.json"
NATIVE_COMBINED = ROOT / "experiments" / "sim-completeness" / "native-combined-v1.json"
STANDARD_RULES = ROOT / "sim" / "standard.json"
COMBINED_BOOK = ROOT / "sim" / "combined.json"


def _panel_fixture(*, key="work"):
    plans = [asdict(cfg) for cfg in acceptance.skirmishes(4200)]
    controls = [("arena", "land"), ("arena", "sea"), ("armies", "armies_2v1"), ("armies", "armies_squad_ffa3")]
    rows = []
    for reverse in (False, True):
        for mode, name in controls:
            rows.append(dict(
                mode=mode, name=name, rules="std-rules", initial="init-ctrl",
                final=f"ctrl-{name}-{'rev' if reverse else 'fwd'}", events=f"ev-{name}",
                reverse=reverse, status="timeout", winners=[], reason="time",
                tick=8400, seconds=4200, rejections=[],
                transport=dict(outcomes={}, voyages=0),
                reconciliation=dict(ok=True, state_ok=True, errors=[]),
                players={}, counts={},
            ))
        for idx, cfg in enumerate(plans):
            players = {str(i + 1): {"built": {}} for i in range(len(cfg["teams"]))}
            players["1"]["built"].update(lumber_camp=2, mining_camp=2)
            row = dict(
                mode="match", config=deepcopy(cfg), rules="rules", initial=f"init-{idx}",
                final=f"match-{idx}-{'rev' if reverse else 'fwd'}", events=f"ev-match-{idx}",
                reverse=reverse, status="timeout", winners=[], reason="time",
                tick=8400, seconds=4200, rejections=[],
                transport=dict(outcomes={"cross_island": 2}, voyages=2) if cfg["terrain"] == "islands"
                else dict(outcomes={}, voyages=0),
                reconciliation=dict(ok=True, state_ok=True, errors=[]),
                players=players,
                counts=dict(delivery=1, constructed=4, trained=1, researched=1,
                            damage=1, death=1, tree_cleared=2),
                starting_trees=10, remaining_trees=8,
            )
            rows.append(row)
    jobs = [
        dict(id=j["id"], status="match",
             same=dict(job=True, outcome=True, report=True, rules=True, state=True, trajectory=True),
             hp_error=0, stock_error=0, tick_error=0)
        for j in batch.benchmark_jobs()
    ]
    return dict(
        schema="sim.acceptance.v1", seed=17, seconds=4200, full=True, mirror=True,
        strict_mirror=True, custom_matches=(key != "standard"), workers=2,
        match_rules="rules", match_openings="book", rows=rows,
        pairs=list(acceptance.pairs(rows)), observed=acceptance.coverage(rows),
        accounting_errors=[], ok=True,
        batch=dict(all_match=True, counts={"match": len(jobs)},
                   maximum=dict(tick_error=0, hp_error=0, stock_error=0), rows=jobs),
    )


def _trace_fixture(panel, idx=5):
    row = deepcopy(panel["rows"][idx])
    other = deepcopy(panel["rows"][idx + 8])
    cfg = dict(
        row["config"], seed=panel["seed"], seconds=None, pos_tol=1e-5, num_tol=1e-9,
        rules_fingerprint=panel["match_rules"], openings_digest=panel["match_openings"],
        strategies=list(row["config"]["strategies"]) or ["test"] * len(row["config"]["teams"]),
        grid=[120, 120],
    )
    runs = [{k: r[k] for k in ("reverse", "initial", "final", "events")} for r in (row, other)]
    trace = dict(
        schema="sim.mirror_probe.v1", config=cfg, status="matched", divergence=None,
        ticks_checked=row["tick"], time_s=row["seconds"], max_pos_error=0.0, runs=runs,
    )
    return trace, row, other


def _recompute_summary(panel):
    panel["pairs"] = list(acceptance.pairs(panel["rows"]))
    panel["observed"] = acceptance.coverage(panel["rows"])


def _write_custom_profile(root: Path, rel_rules: str, rel_book: str, delta: int):
    rules_doc = json.loads(STANDARD_RULES.read_text(encoding="utf-8"))
    book_doc = json.loads(COMBINED_BOOK.read_text(encoding="utf-8"))
    rules_doc["types"]["monastery"]["hp"] += delta
    book_doc["stock"][0] += delta * 5
    rp = root / rel_rules
    bp = root / rel_book
    rp.parent.mkdir(parents=True, exist_ok=True)
    bp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rules_doc, sort_keys=True) + "\n", encoding="utf-8")
    bp.write_text(json.dumps(book_doc, sort_keys=True) + "\n", encoding="utf-8")
    return Rules.from_dict(rules_doc).fingerprint, digest(book_doc)


def _write_native_shards(folder: Path, stage: str, key: str, full_doc: dict, *, split=8):
    for suffix, rows in (("a", full_doc["cases"][:split]), ("b", full_doc["cases"][split:])):
        shard = deepcopy(full_doc)
        shard["cases"] = rows
        shard["counts"] = {
            k: sum(r["calls"][k] for r in rows)
            for k in ("visible", "straight", "route", "advance")
        }
        (folder / f"{stage}-{key}-{suffix}.json").write_text(
            json.dumps(shard, sort_keys=True) + "\n", encoding="utf-8"
        )
    (folder / f"{stage}-{key}-full.json").write_text(
        json.dumps(full_doc, sort_keys=True) + "\n", encoding="utf-8"
    )


def _build_native_suite(tempdir: Path, *, same_custom: bool = False, mutate=None):
    root = tempdir / "root"
    folder = tempdir / "native"
    folder.mkdir(parents=True, exist_ok=True)
    ref = json.loads(NATIVE_DEFAULT.read_text(encoding="utf-8"))
    std = json.loads(NATIVE_COMBINED.read_text(encoding="utf-8"))
    cat_r, cat_b = _write_custom_profile(root, *review.PROFILES["catalog"], 1)
    wrk_r, wrk_b = _write_custom_profile(root, *review.PROFILES["work"], 1 if same_custom else 2)
    docs = {
        "reference": deepcopy(ref),
        "standard": deepcopy(std),
        "catalog": deepcopy(std),
        "work": deepcopy(std),
    }
    for key, (rfp, bfp, ch) in (("catalog", (cat_r, cat_b, "a")), ("work", (wrk_r, wrk_b, "b"))):
        doc = docs[key]
        doc["combined"] = False
        doc["custom_profile"] = True
        doc["match_rules"] = rfp
        doc["openings"] = bfp
        doc["session"]["checkpoint"] = ch * 64
        for idx, row in enumerate(doc["cases"]):
            if row["case"] not in ("choke", "fleet", "mixed"):
                row["final"] = f"{ch}{idx:02x}" + row["final"][3:]
                row["trace"] = f"{ch}{idx:02x}" + row["trace"][3:]
    if mutate is not None:
        mutate(docs)
    for key, doc in docs.items():
        _write_native_shards(folder, "st", key, doc)
    return folder, root, docs


class PanelEvidenceTests(unittest.TestCase):
    def test_valid_panel_including_allied_win_draw_and_mirrored_rejections(self):
        panel = _panel_fixture()
        # Allied 2v1 victory (seats 1 & 2 share team 1) ending before timeout
        for i in (5, 13):
            panel["rows"][i].update(status="win", winners=[1, 2], tick=4800, seconds=2400)
        # Valid draw ending before timeout with matching rejections on both orientations
        for i in (7, 15):
            panel["rows"][i].update(status="draw", winners=[], tick=3600, seconds=1800)
            panel["rows"][i]["counts"]["rejected"] = 2
            panel["rows"][i]["rejections"] = [{"verb": "train", "reason": "pop", "count": 2}]
        _recompute_summary(panel)
        review.verify_panel(panel, 17, "work", "rules", "book")

    def test_reviewed_rejects_non_object_top_level_json(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            for raw in ("[]", "123", '"text"', "null", "true"):
                p.write_text(raw, encoding="utf-8")
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "JSON object"):
                    review.reviewed(p)

    def test_panel_rejects_bad_header_inputs(self):
        base = _panel_fixture()
        with self.assertRaises(ValueError):
            review.verify_panel([], 17, "work", "rules", "book")
        with self.assertRaises(ValueError):
            review.verify_panel(deepcopy(base), 17, "unknown", "rules", "book")
        with self.assertRaises(ValueError):
            d = deepcopy(base)
            d["seed"] = -1
            review.verify_panel(d, -1, "work", "rules", "book")
        with self.assertRaises(ValueError):
            d = deepcopy(base)
            d["seed"] = 1
            review.verify_panel(d, True, "work", "rules", "book")
        with self.assertRaises(ValueError):
            d = deepcopy(base)
            d["seconds"] = 4200.0
            review.verify_panel(d, 17, "work", "rules", "book")
        with self.assertRaises(ValueError):
            d = deepcopy(base)
            d["match_rules"] = ""
            review.verify_panel(d, 17, "work", "", "book")

    def test_panel_rejects_both_sides_underreporting_and_unknown_states(self):
        base = _panel_fixture()

        def mutate_and_check(label, fn):
            bad = deepcopy(base)
            fn(bad)
            with self.subTest(case=label), self.assertRaises(ValueError):
                review.verify_panel(bad, 17, "work", "rules", "book")

        # Unknown battle mode on both orientations
        def unknown_battle_mode(d):
            for i in (0, 8):
                d["rows"][i]["mode"] = "unknown"
            _recompute_summary(d)
        mutate_and_check("unknown battle mode both sides", unknown_battle_mode)

        # Battle rows with forged zero seconds or mismatched mirror seconds
        def zero_battle_seconds(d):
            for i in (0, 8):
                d["rows"][i]["seconds"] = 0
        mutate_and_check("battle seconds=0 both sides", zero_battle_seconds)

        def mismatched_battle_seconds(d):
            d["rows"][0]["seconds"] = 100
            d["rows"][8]["seconds"] = 200
        mutate_and_check("battle seconds mismatch across mirror", mismatched_battle_seconds)

        # Both sides report zero events on open-3 while open-2 still satisfies open.* coverage
        def zero_events_open3(d):
            for i in (7, 15):
                d["rows"][i]["counts"] = {}
                d["rows"][i]["remaining_trees"] = d["rows"][i]["starting_trees"]
            _recompute_summary(d)
        mutate_and_check("zero events open-3 both sides", zero_events_open3)

        # Unknown or fabricated transport outcome on both sides
        for bad_outcome in ("unknown", "teleported"):
            def bad_transport(d, name=bad_outcome):
                for i in (6, 14):
                    d["rows"][i]["transport"] = {"outcomes": {"cross_island": 2, name: 1}, "voyages": 3}
                _recompute_summary(d)
            mutate_and_check(f"transport outcome {bad_outcome!r}", bad_transport)

        # Invalid winner encodings / opposing teams on both sides
        for label, idx_pair, winners in (
            ("opposing 1v1 winners", (4, 12), [1, 2]),
            ("opposing 2v1 winners", (5, 13), [1, 3]),
            ("duplicate winner", (4, 12), [1, 1]),
            ("unsorted winners", (5, 13), [2, 1]),
            ("string winner list", (4, 12), ["1"]),
            ("string winners scalar", (4, 12), "1"),
        ):
            def bad_winners(d, pair=idx_pair, w=winners):
                for i in pair:
                    d["rows"][i]["status"] = "win"
                    d["rows"][i]["winners"] = w
                _recompute_summary(d)
            mutate_and_check(label, bad_winners)

        # Tree count mismatch on both sides
        def bad_tree_count(d):
            for i in (4, 12):
                d["rows"][i]["remaining_trees"] = 9
            _recompute_summary(d)
        mutate_and_check("inconsistent tree count", bad_tree_count)

        # Non-bool truthy fields and bad batch.maximum
        mutate_and_check("reconciliation ok=1", lambda d: d["rows"][0]["reconciliation"].update(ok=1))
        mutate_and_check("batch all_match=1", lambda d: d["batch"].update(all_match=1))
        mutate_and_check("batch same.trajectory=1", lambda d: d["batch"]["rows"][0]["same"].update(trajectory=1))
        mutate_and_check("batch hp_error=False", lambda d: d["batch"]["rows"][0].update(hp_error=False))
        mutate_and_check("batch maximum non-zero", lambda d: d["batch"]["maximum"].update(tick_error=1))
        mutate_and_check("pairs equal=1", lambda d: d["pairs"][0].update(equal=1))
        mutate_and_check("observed value=1", lambda d: d["observed"].update(tree_harvested=1))
        mutate_and_check("ok=1", lambda d: d.update(ok=1))
        mutate_and_check("accounting_errors=None", lambda d: d.update(accounting_errors=None))
        mutate_and_check("players seat non-dict", lambda d: d["rows"][4]["players"].update({"1": None}))

    def test_panel_rejects_mirror_forgery_rejections_and_duplicate_scenarios(self):
        base = _panel_fixture()

        # Forged mirror: reverse copies forward final digest
        bad = deepcopy(base)
        bad["rows"][12]["final"] = bad["rows"][4]["final"]
        with self.assertRaisesRegex(ValueError, "mirrored final"):
            review.verify_panel(bad, 17, "work", "rules", "book")

        # Frozen run: initial == final
        bad = deepcopy(base)
        bad["rows"][4]["final"] = bad["rows"][4]["initial"]
        with self.assertRaisesRegex(ValueError, "digests"):
            review.verify_panel(bad, 17, "work", "rules", "book")

        # Mismatched rejections across mirror with identical total count
        bad = deepcopy(base)
        bad["rows"][4]["counts"]["rejected"] = 2
        bad["rows"][12]["counts"]["rejected"] = 2
        bad["rows"][4]["rejections"] = [{"verb": "move", "reason": "blocked", "count": 2}]
        bad["rows"][12]["rejections"] = [{"verb": "train", "reason": "pop", "count": 2}]
        _recompute_summary(bad)
        with self.assertRaisesRegex(ValueError, "mirror"):
            review.verify_panel(bad, 17, "work", "rules", "book")

        # Duplicate (verb, reason) or missing verb in rejections
        for rej in (
            [{"verb": "move", "reason": "blocked", "count": 1},
             {"verb": "move", "reason": "blocked", "count": 1}],
            [{"count": 2}],
        ):
            bad = deepcopy(base)
            for i in (4, 12):
                bad["rows"][i]["counts"]["rejected"] = 2
                bad["rows"][i]["rejections"] = deepcopy(rej)
            _recompute_summary(bad)
            with self.subTest(rej=rej), self.assertRaisesRegex(ValueError, "rejection"):
                review.verify_panel(bad, 17, "work", "rules", "book")

        # Duplicate match scenario replacing another
        bad = deepcopy(base)
        bad["rows"][5]["config"] = deepcopy(bad["rows"][4]["config"])
        bad["rows"][13]["config"] = deepcopy(bad["rows"][12]["config"])
        with self.assertRaisesRegex(ValueError, "scenario"):
            review.verify_panel(bad, 17, "work", "rules", "book")

        # Name forged on match row
        bad = deepcopy(base)
        for i in (4, 12):
            bad["rows"][i]["name"] = "forged"
        with self.assertRaisesRegex(ValueError, "scenario"):
            review.verify_panel(bad, 17, "work", "rules", "book")

        # Unpaired forward/reverse interleaving raises ValueError (not AssertionError)
        # Preserve relative order of controls and matches while swapping the boundary.
        bad = deepcopy(base)
        bad["rows"][11], bad["rows"][12] = bad["rows"][12], bad["rows"][11]
        with self.assertRaisesRegex(ValueError, "unpaired"):
            review.verify_panel(bad, 17, "work", "rules", "book")


class TraceEvidenceTests(unittest.TestCase):
    def test_synthetic_trace_rejects_zero_frames_unknown_state_and_side_tampering(self):
        panel = _panel_fixture()
        trace, row, other = _trace_fixture(panel, idx=5)
        review.verify_trace(trace, panel, row, other, "test")

        cases = []

        def zero_frames(t, r, o):
            r["tick"] = o["tick"] = t["ticks_checked"] = 0
            r["seconds"] = o["seconds"] = t["time_s"] = 0
        cases.append(("zero frames both sides", zero_frames))

        def early_timeout(t, r, o):
            r["tick"] = o["tick"] = t["ticks_checked"] = 20
            r["seconds"] = o["seconds"] = t["time_s"] = 10
        cases.append(("early timeout both sides", early_timeout))

        def clock_mismatch(t, r, o):
            r["tick"] = o["tick"] = t["ticks_checked"] = 100
            r["seconds"] = o["seconds"] = t["time_s"] = 4200
        cases.append(("clock mismatch hz*time != ticks", clock_mismatch))

        def overrun_limit(t, r, o):
            r["tick"] = o["tick"] = t["ticks_checked"] = 8402
            r["seconds"] = o["seconds"] = t["time_s"] = 4201
        cases.append(("time exceeds limit_s", overrun_limit))

        def unknown_status(t, r, o):
            r["status"] = o["status"] = "unknown"
        cases.append(("unknown status both sides", unknown_status))

        def running_status(t, r, o):
            r["status"] = o["status"] = "running"
        cases.append(("running status both sides", running_status))

        def opposing_winners(t, r, o):
            r["status"] = o["status"] = "win"
            r["winners"] = o["winners"] = [1, 3]
        cases.append(("opposing winners both sides", opposing_winners))

        def other_config_diff(t, r, o):
            o["config"]["terrain"] = "open"
        cases.append(("other config differs", other_config_diff))

        def other_tick_diff(t, r, o):
            o["tick"] = 8398
        cases.append(("other tick differs", other_tick_diff))

        def other_status_diff(t, r, o):
            o["status"] = "draw"
        cases.append(("other status differs", other_status_diff))

        def other_missing_seat(t, r, o):
            o["players"].pop("3")
        cases.append(("other missing seat", other_missing_seat))

        def unreconciled_row(t, r, o):
            r["reconciliation"]["ok"] = False
        cases.append(("unreconciled forward row", unreconciled_row))

        def non_match_mode(t, r, o):
            r["mode"] = o["mode"] = "arena"
        cases.append(("non-match mode", non_match_mode))

        def wrong_row_rules(t, r, o):
            o["rules"] = "other-rules"
        cases.append(("other rules mismatch", wrong_row_rules))

        def identical_mirror_final(t, r, o):
            o["final"] = r["final"]
            t["runs"][1]["final"] = r["final"]
        cases.append(("forged identical mirror final both sides", identical_mirror_final))

        def frozen_initial_final(t, r, o):
            r["final"] = r["initial"]
            t["runs"][0]["final"] = r["initial"]
        cases.append(("frozen initial == final", frozen_initial_final))

        def int_reverse_in_runs(t, r, o):
            t["runs"][0]["reverse"] = 0
            t["runs"][1]["reverse"] = 1
        cases.append(("int reverse in runs", int_reverse_in_runs))

        def bool_pos_error(t, r, o):
            t["max_pos_error"] = False
        cases.append(("bool max_pos_error", bool_pos_error))

        def bad_grid(t, r, o):
            t["config"]["grid"] = [0, 120]
        cases.append(("zero grid dimension", bad_grid))

        for label, fn in cases:
            t, r, o = deepcopy(trace), deepcopy(row), deepcopy(other)
            fn(t, r, o)
            with self.subTest(case=label), self.assertRaises(ValueError):
                review.verify_trace(t, panel, r, o, "test")

    def test_real_short_matches_reject_single_item_mutations(self):
        opts = acceptance.inputs()
        rules_id = opts["rules"].fingerprint
        book_id = digest(opts["book"])
        default_plan = opts["book"]["default"]

        # Two distinct real short scenarios & seeds: 1v1 open (seed 17) and 2v1 coast (seed 23)
        scenarios = (
            (17, list(acceptance.skirmishes(12))[0]),
            (23, list(acceptance.skirmishes(12))[1]),
        )
        for seed, cfg in scenarios:
            rows = []
            for rev in (False, True):
                world, controllers = match.setup(cfg, seed=seed, reverse=rev, trace=True, **opts)
                settled = acceptance.settle(world, controllers, cfg.interval)
                rows.append(json.loads(json.dumps(
                    dict(mode="match", config=asdict(cfg), reverse=rev, **settled)
                )))
            trace = json.loads(json.dumps(probe.probe_match(cfg, seed=seed, **opts)))
            trial = dict(seed=seed, match_rules=rules_id, match_openings=book_id)
            review.verify_trace(trace, trial, rows[0], rows[1], default_plan)

            def check_mut(label, fn):
                t, r0, r1 = deepcopy(trace), deepcopy(rows[0]), deepcopy(rows[1])
                fn(t, r0, r1)
                with self.subTest(seed=seed, terrain=cfg.terrain, mutation=label), self.assertRaises(ValueError):
                    review.verify_trace(t, trial, r0, r1, default_plan)

            # Side swap (passing reversed before forward)
            with self.subTest(seed=seed, mutation="swapped orientations"), self.assertRaises(ValueError):
                review.verify_trace(trace, trial, rows[1], rows[0], default_plan)

            # Single-item mutations on real short match output
            check_mut("zero frame both sides", lambda t, r0, r1: (
                t.update(ticks_checked=0, time_s=0),
                r0.update(tick=0, seconds=0),
                r1.update(tick=0, seconds=0),
            ))
            check_mut("early timeout both sides", lambda t, r0, r1: (
                t.update(ticks_checked=6, time_s=3),
                r0.update(tick=6, seconds=3),
                r1.update(tick=6, seconds=3),
            ))
            check_mut("unknown status both sides", lambda t, r0, r1: (
                r0.update(status="unknown"),
                r1.update(status="unknown"),
            ))
            check_mut("other seat dropped", lambda t, r0, r1: r1["players"].pop("1"))
            check_mut("other config terrain altered", lambda t, r0, r1: r1["config"].update(terrain="islands"))
            check_mut("forged identical mirror final", lambda t, r0, r1: (
                r1.update(final=r0["final"]),
                t["runs"][1].update(final=r0["final"]),
            ))
            check_mut("wrong rules on forward row", lambda t, r0, r1: r0.update(rules="0" * 64))
            check_mut("reconciliation failed on reverse row", lambda t, r0, r1: r1["reconciliation"].update(ok=False))


class NativeEvidenceTests(unittest.TestCase):
    def test_valid_native_shards_recompose_and_join_cleanly(self):
        with TemporaryDirectory() as td:
            folder, root, docs = _build_native_suite(Path(td))
            native = review.native_results(folder, "st", root=root)
            self.assertEqual(set(native["shared"]), {"library", "python", "controls", "settings"})
            self.assertEqual(set(native["profiles"]), {"reference", "standard", "catalog", "work"})
            report = {
                "panels": {
                    key: dict(match_rules=docs[key]["match_rules"], match_openings=docs[key]["openings"])
                    for key in review.PROFILES
                }
            }
            review.join_native(report, folder, "st", root=root)
            self.assertEqual(report["native"], native)

    def test_native_results_rejects_cross_profile_mixing_and_shard_tampering(self):
        mutations = (
            ("different platform across profiles",
             lambda docs: docs["work"].update(platform="Linux", machine="x86_64")),
            ("different machine across profiles",
             lambda docs: docs["catalog"].update(machine="arm64")),
            ("different library across profiles",
             lambda docs: docs["work"].update(library_sha256="f" * 64)),
            ("control case changed across profiles",
             lambda docs: docs["work"]["cases"][0].update(final="e" * 64)),
            ("forged mirror copies forward final",
             lambda docs: docs["standard"]["cases"][7].update(final=docs["standard"]["cases"][6]["final"])),
            ("forged mirror copies forward trace",
             lambda docs: docs["standard"]["cases"][7].update(trace=docs["standard"]["cases"][6]["trace"])),
            ("work reuses catalog session checkpoint",
             lambda docs: docs["work"]["session"].update(checkpoint=docs["catalog"]["session"]["checkpoint"])),
            ("work reuses standard match final under edited header",
             lambda docs: docs["work"]["cases"][6].update(final=docs["standard"]["cases"][6]["final"])),
            ("work reuses reference match trace under edited header",
             lambda docs: docs["work"]["cases"][6].update(trace=docs["reference"]["cases"][6]["trace"])),
            ("wrong seed",
             lambda docs: docs["standard"].update(seed=17)),
            ("non-zero repeats",
             lambda docs: docs["standard"].update(repeats=1)),
            ("truncated limit_s",
             lambda docs: docs["standard"].update(limit_s=60)),
            ("zero ticks in match case",
             lambda docs: docs["standard"]["cases"][6].update(ticks=0)),
            ("zero native advance calls in match case",
             lambda docs: docs["standard"]["cases"][6]["calls"].update(advance=0)),
        )
        for label, mut in mutations:
            with self.subTest(case=label), TemporaryDirectory() as td:
                folder, root, _ = _build_native_suite(Path(td), mutate=mut)
                with self.assertRaises(ValueError):
                    review.native_results(folder, "st", root=root)

        # Duplicate (match_rules, openings) between catalog and work
        with self.subTest(case="duplicate catalog/work profile"), TemporaryDirectory() as td:
            folder, root, _ = _build_native_suite(Path(td), same_custom=True)
            with self.assertRaisesRegex(ValueError, "duplicate native profile"):
                review.native_results(folder, "st", root=root)

        # Shard union disagrees with saved -full.json
        with self.subTest(case="saved full report tampered"), TemporaryDirectory() as td:
            folder, root, _ = _build_native_suite(Path(td))
            full_path = folder / "st-standard-full.json"
            tampered = json.loads(full_path.read_text(encoding="utf-8"))
            tampered["cases"][6]["ticks"] -= 1
            full_path.write_text(json.dumps(tampered, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shard union"):
                review.native_results(folder, "st", root=root)

        # Cross-profile shard mix: standard-b replaced with reference-b
        with self.subTest(case="mixed shards reference-b into standard-b"), TemporaryDirectory() as td:
            folder, root, _ = _build_native_suite(Path(td))
            (folder / "st-standard-b.json").write_bytes((folder / "st-reference-b.json").read_bytes())
            with self.assertRaises(ValueError):
                review.native_results(folder, "st", root=root)

        # Duplicate case across shards a and b
        with self.subTest(case="duplicate case across shards"), TemporaryDirectory() as td:
            folder, root, _ = _build_native_suite(Path(td))
            (folder / "st-standard-b.json").write_bytes((folder / "st-standard-a.json").read_bytes())
            with self.assertRaises(ValueError):
                review.native_results(folder, "st", root=root)

    def test_join_native_rejects_missing_extra_unknown_or_duplicate_profiles(self):
        good_evidence = {
            "profiles": {
                "reference": dict(rules="r0", openings="b0"),
                "standard": dict(rules="r1", openings="b1"),
                "catalog": dict(rules="r2", openings="b2"),
                "work": dict(rules="r3", openings="b3"),
            }
        }
        good_panels = {
            "standard": dict(match_rules="r1", match_openings="b1"),
            "catalog": dict(match_rules="r2", match_openings="b2"),
            "work": dict(match_rules="r3", match_openings="b3"),
        }
        with patch.object(review, "native_results", return_value=deepcopy(good_evidence)):
            target = {"panels": deepcopy(good_panels)}
            review.join_native(target, Path("."), "st")
            self.assertEqual(target["native"], good_evidence)

        bad_cases = [
            ("empty panels", {"panels": {}}, good_evidence),
            ("missing catalog in panels", {"panels": {"standard": good_panels["standard"], "work": good_panels["work"]}}, good_evidence),
            ("unknown profile key in panels", {"panels": {**good_panels, "extra": dict(match_rules="rx", match_openings="bx")}},
             {"profiles": {**good_evidence["profiles"], "extra": dict(rules="rx", openings="bx")}}),
            ("duplicate rules/openings in native profiles",
             {"panels": {**good_panels, "work": dict(match_rules="r2", match_openings="b2")}},
             {"profiles": {**good_evidence["profiles"], "work": dict(rules="r2", openings="b2")}}),
            ("empty rules digest",
             {"panels": {**good_panels, "work": dict(match_rules="", match_openings="b3")}},
             {"profiles": {**good_evidence["profiles"], "work": dict(rules="", openings="b3")}}),
        ]
        for label, target, evidence in bad_cases:
            with self.subTest(case=label), patch.object(review, "native_results", return_value=deepcopy(evidence)):
                with self.assertRaises(ValueError):
                    review.join_native(deepcopy(target), Path("."), "st")


class CliAndRecompositionTests(unittest.TestCase):
    def test_cli_probe_output_and_check_with_native_folder(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            archive = tmp / "bundle.zip"
            archive.write_bytes(b"zip")
            trace_dir = tmp / "traces"
            trace_dir.mkdir()
            out_path = tmp / "review.json"
            folder, root, docs = _build_native_suite(tmp)

            # --probe path writes trace file and prints status
            fake_trace = dict(status="matched", ticks_checked=24, max_pos_error=0.0)
            with patch.object(review, "check_package", return_value={"ok": True, "tracked_changes": []}), \
                 patch.object(probe, "probe_match", return_value=fake_trace), \
                 patch("builtins.print"), \
                 patch.object(sys, "argv", [
                     "sim_release_review", str(archive), "--folder", str(trace_dir),
                     "--stage", "r8", "--seed", "17", "--probe", "standard", "--index", "0",
                 ]):
                review.main()
            created = trace_dir / "r8-trace-standard-s17-0.json"
            self.assertTrue(created.is_file())
            self.assertEqual(review.reviewed(created)[0], fake_trace)

            # --output + --native-folder followed by --check + --native-folder
            fake_report = {
                "schema": "sim.release.review.v1",
                "seed": 17,
                "panels": {
                    key: dict(match_rules=docs[key]["match_rules"], match_openings=docs[key]["openings"])
                    for key in review.PROFILES
                },
            }
            orig_native = review.native_results
            with patch.object(review, "review", side_effect=lambda *a, **kw: deepcopy(fake_report)), \
                 patch.object(review, "native_results", side_effect=lambda f, s: orig_native(f, s, root=root)), \
                 patch("builtins.print"):
                with patch.object(sys, "argv", [
                    "sim_release_review", str(archive), "--stage", "st",
                    "--native-folder", str(folder), "--output", str(out_path),
                ]):
                    review.main()
                self.assertTrue(out_path.is_file())

                with patch.object(sys, "argv", [
                    "sim_release_review", str(archive), "--stage", "st",
                    "--native-folder", str(folder), "--output", str(out_path), "--check",
                ]):
                    review.main()

                # Mutating output by one byte must fail --check
                raw = out_path.read_bytes()
                out_path.write_bytes(raw.replace(b'"seed": 17', b'"seed": 18', 1))
                with patch.object(sys, "argv", [
                    "sim_release_review", str(archive), "--stage", "st",
                    "--native-folder", str(folder), "--output", str(out_path), "--check",
                ]), self.assertRaisesRegex(ValueError, "summary mismatch"):
                    review.main()

    def test_review_rejects_bad_seed_and_duplicate_profile_inputs(self):
        with self.assertRaisesRegex(ValueError, "invalid seed"):
            review.review(Path("bundle.zip"), Path("."), "r8", -1)
        with self.assertRaisesRegex(ValueError, "invalid seed"):
            review.review(Path("bundle.zip"), Path("."), "r8", True)

        with TemporaryDirectory() as td:
            root = Path(td)
            folder = root / "trials"
            folder.mkdir()
            # Copy identical rules/book into standard, catalog, work under temp root
            for rel_r, rel_b in review.PROFILES.values():
                rp, bp = root / rel_r, root / rel_b
                rp.parent.mkdir(parents=True, exist_ok=True)
                bp.parent.mkdir(parents=True, exist_ok=True)
                rp.write_bytes(STANDARD_RULES.read_bytes())
                bp.write_bytes(COMBINED_BOOK.read_bytes())
            for key in review.PROFILES:
                panel = _panel_fixture(key=key)
                panel["external"] = {"checkpoint": "abc"}
                panel["seat_test_rules"] = "std-rules"
                (folder / f"r8-{key}-s17.json").write_text(json.dumps(panel), encoding="utf-8")
            for n in range(4):
                (folder / f"r8-trace-standard-s17-{n}.json").write_text(
                    json.dumps({"ticks_checked": 8400, "max_pos_error": 0.0}), encoding="utf-8"
                )
            with patch.object(review, "check_package", return_value={"ok": True, "tracked_changes": []}), \
                 patch.object(review, "verify_panel"), \
                 patch.object(review, "verify_controls"), \
                 patch.object(review, "starters", return_value={}), \
                 patch.object(review, "verify_trace"), \
                 patch.object(acceptance, "compact", return_value={}):
                with self.assertRaisesRegex(ValueError, "duplicate profile"):
                    review.review(root / "bundle.zip", folder, "r8", 17, root=root)


if __name__ == "__main__":
    unittest.main()
