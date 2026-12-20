"""Compare row-relative ordinal hypotheses with frozen arena loss records, without fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from tools import teacher_audit
from tools.teacher_counters_run import (
    BASE, DESIGN, PIN, REPORT, ROOT, check, count, design, frozen_plan, hashfile, keys, raw_line,
)

RESOURCES = ("food", "wood", "gold", "stone")
TABLES = {"regular": "unitCounters", "low_g": "unitCountersLowG"}


def sign(value):
    return (value > 0) - (value < 0)


def axes(rows):
    check(rows[0]["B"].lower().split() == ["my", "unit"]
          and rows[1]["A"].lower().split() == ["enemy", "unit"], "player axes not identified")
    cols = [k for k in rows[1] if k not in ("A", "B")]
    labels = [rows[1][k] for k in cols]
    check(len(set(labels)) == len(labels) == 16 and labels == [r["B"] for r in rows[2:]], "axis mismatch")
    result = {r["B"]: {rows[1][c]: float(r[c]) for c in cols} for r in rows[2:]}
    check(all(math.isfinite(x) for row in result.values() for x in row.values()), "nonfinite cell")
    return result


def matrix_evidence(plan):
    manifest = json.loads(teacher_audit.MANIFEST.read_bytes())
    teacher_audit.validate(manifest)
    versions = {"alpha": "strategy-builder-1.0", "snapshot": "strategy-builder"}
    sources = {}
    for key, name in versions.items():
        path = ROOT / "build/teacher-source" / name
        meta = manifest["builder"][key]
        teacher_audit.inputs(path, meta, restore=False)
        book = path / "data/UnitComp.xlsx"
        check(plan["teacher_sources"][key] == {"commit": meta["commit"], "unit_sha256": hashfile(book)},
              "unplanned teacher source")
        check("counter-unit-factor" in (path / "documentation.md").read_text(encoding="utf8"),
              "missing documentation")
        sources[key] = book
    book = sources["alpha"]
    check(hashfile(book) == hashfile(sources["snapshot"]), "do not pool different teacher versions")
    with ZipFile(book) as z:
        worksheets = [k for k in z.namelist() if k.startswith("xl/worksheets/sheet") and k.endswith(".xml")]
        check(not any("comment" in k.lower() for k in z.namelist()), "review workbook comments")
        check(not any(ET.fromstring(z.read(k)).findall(".//{*}f") for k in worksheets), "formula present")
    docs = teacher_audit.values(book)
    tables = {key: axes(docs[name]) for key, name in TABLES.items()}
    roles = list(axes(docs["relStrength"]))
    check(all(list(t) == roles for t in tables.values()), "inconsistent sheets")
    diff = sum(tables["regular"][a][b] != tables["low_g"][a][b] for a in roles for b in roles)
    evidence = dict(verified_sources=len(versions), checked_files_per_source=len(teacher_audit.INPUTS),
                    independent_workbooks=1, axes=len(roles), sheets_checked=3, differing_cells=diff,
                    enemy_rows=True, candidate_columns=True, formulas=False, comments=False,
                    low_gold_threshold_verified=False, stronger_direction_verified=False,
                    conversion_to_orders_verified=False, strength_used=False)
    return tables, evidence


def preferences(matrix, a, b):
    """Compare two choices within each enemy row. Never subtract across rows."""
    x = sign(matrix[b][a] - matrix[b][b])
    y = sign(matrix[a][b] - matrix[a][a])
    if x * y < 0:
        return "strict", x
    if x * y > 0:
        return "same_sign", None
    return ("one_tied" if x or y else "both_tied"), None


def seat(row, slot, unit_id, condition, costs):
    kind = f"id{unit_id}"
    cost = costs[unit_id]
    n = count(cost, condition)
    side = "left" if slot == 1 else "right"
    check(row["settings"][side] == dict(roster=[[kind, n]], tactic=condition["tactic"], techs=[]),
          "army selection mismatch")
    player = row["players"][str(slot)]
    lost = player["lost"].get(kind, 0)
    check(set(player["lost"]) <= {kind} and set(player["alive"]) <= {kind}
          and 0 <= lost <= n and player["alive"].get(kind, 0) + lost == n
          and lost * sum(cost) == player["loss_value"], "casualties inconsistent")
    return dict(unit=unit_id, size=n, lost=lost, cost=cost, losses=[x * lost for x in cost])


def trial(row, i, j, seed, reverse, plan, condition, costs, swap):
    check(row["seed"] == seed and row["reverse"] is reverse and row["mode"] == "arena"
          and all(row["settings"][k] == v for k, v in plan["arena"].items()), "wrong match")
    a, b = seat(row, 1, i, condition, costs), seat(row, 2, j, condition, costs)
    check(Counter(e["event"] for e in row["trace"]) == row["events"]
          and row["events"].get("death", 0) == a["lost"] + b["lost"]
          and row["trace"][-1]["status"] == row["status"], "trace inconsistent")
    living = [k for k, s in enumerate((a, b), 1) if s["size"] > s["lost"]]
    check(row["status"] == ("timeout" if len(living) == 2 else "win" if living else "draw")
          and row["winners"] == (living if len(living) == 1 else []), "wrong ending")
    if swap:
        a, b = b, a
    delta = [y - x for x, y in zip(a["losses"], b["losses"])]
    outcome = None if len(living) == 2 else (int(a["lost"] < a["size"]) - int(b["lost"] < b["size"]))
    last = max((e["tick"] for e in row["trace"] if e["event"] == "damage"), default=None)
    quiet = last is None or row["tick"] - last >= 30 * plan["arena"]["hz"]
    return dict(first=a, second=b, nominal=sum(delta), vector=delta,
                share_numerator=b["lost"] * a["size"] - a["lost"] * b["size"],
                outcome=outcome, seed=seed, side=reverse, swap=swap, rejected=row["events"].get("rejected", 0),
                quiet_timeout=outcome is None and quiet, no_damage=last is None)


def pair_result(rows):
    complete = all(r["outcome"] is not None for r in rows)
    nominal = sign(sum(r["nominal"] for r in rows)) if complete else None
    share = sign(sum(r["share_numerator"] for r in rows)) if complete else None
    stable = bool(nominal) and all(sign(r["nominal"]) == nominal for r in rows)
    return dict(nominal=nominal, share=share, stable=stable, trials=rows)


def compare(pairs, matrix, labels, metric="nominal"):
    counts = Counter()
    for (i, j), pair in pairs.items():
        category, prediction = preferences(matrix, labels[i], labels[j])
        counts[category] += 1
        if category != "strict":
            continue
        actual = pair[metric]
        if actual is None:
            counts["incomplete"] += 1
        elif not actual:
            counts["tie"] += 1
        else:
            counts["higher_agrees" if actual == prediction else "lower_agrees"] += 1
    return {k: counts[k] for k in ("strict", "both_tied", "one_tied", "same_sign", "incomplete", "tie",
                                   "higher_agrees", "lower_agrees")}


def opposition(a, b):
    return a is not None and b is not None and a * b < 0


def owner_swaps(pair):
    # Keep the first troop type on the same physical side. Jitter belongs to the logical seat.
    indexed = {(r["seed"], r["side"] ^ r["swap"], r["swap"]): r for r in pair["trials"]}
    check(len(indexed) == len(pair["trials"]), "duplicate owner comparison")
    for (seed, side, swap), row in indexed.items():
        if not swap:
            yield row, indexed[seed, side, True]


def summarize(pairs, mirrors, tables, labels):
    tests = {name: compare(pairs, table, labels) for name, table in tables.items()}
    games = [trial for rows in (*mirrors.values(), *pairs.values()) for trial in rows["trials"]]
    side_pairs = list(zip(games[::2], games[1::2], strict=True))
    owners = [item for p in pairs.values() for item in owner_swaps(p)]
    check(all(not a["side"] and b["side"] and a["seed"] == b["seed"] for a, b in side_pairs),
          "unpaired physical sides")
    return dict(
        games=len(games), pairs=len(pairs), mirrors=len(mirrors),
        draws=sum(r["outcome"] == 0 for r in games), timeouts=sum(r["outcome"] is None for r in games),
        quiet_timeouts_30s=sum(r["quiet_timeout"] for r in games), no_damage=sum(r["no_damage"] for r in games),
        rejected=sum(r["rejected"] for r in games), physical_pairs=len(side_pairs),
        physical_outcome_changes=sum(a["outcome"] != b["outcome"] for a, b in side_pairs),
        physical_loss_changes=sum(a["nominal"] != b["nominal"] for a, b in side_pairs),
        owner_jitter_swaps=len(owners),
        owner_jitter_outcome_changes=sum(a["outcome"] != b["outcome"] for a, b in owners),
        identical_unit_slot1_positive=sum(x["nominal"] == 1 for x in mirrors.values()),
        identical_unit_slot2_positive=sum(x["nominal"] == -1 for x in mirrors.values()),
        stable_nominal_pairs=sum(p["stable"] for p in pairs.values()),
        share_reversals=sum(opposition(x["nominal"], x["share"]) for x in pairs.values()),
        rank_checks=tests, regular_by_killed_fraction=compare(pairs, tables["regular"], labels, "share"))


def common_support(variations, tables, labels):
    """Post-hoc check on the same pairs, not an estimate of actual gold-switch behavior."""
    shared = Counter()
    tags = ("nominal", "capped")
    for i, j in variations["nominal"]:
        rankings = {k: preferences(table, labels[i], labels[j])[1] for k, table in tables.items()}
        signs = {tag: variations[tag][i, j]["nominal"] for tag in tags}
        if not all(rankings.values()) or not all(signs.values()):
            continue
        shared["pairs"] += 1
        shared["table_sign_changes"] += rankings["regular"] != rankings["low_g"]
        shared["exchange_sign_changes"] += signs["nominal"] != signs["capped"]
        for tag, actual in signs.items():
            for table, prediction in rankings.items():
                shared[f"{tag}_{table}_agrees"] += actual == prediction
    return dict(shared)


def example(pair):
    """Simulator-only aggregates, without exposing any teacher preference or value."""
    rows = pair["trials"]
    counts = [rows[0][key]["size"] for key in ("first", "second")]
    return dict(start=counts, trials=len(rows),
                mean_deaths=[sum(r[k]["lost"] for r in rows) / len(rows) for k in ("first", "second")],
                first_survives_alone=sum(r["outcome"] == 1 for r in rows),
                second_survives_alone=sum(r["outcome"] == -1 for r in rows),
                mean_nominal_advantage_first=sum(r["nominal"] for r in rows) / len(rows))


def analyse(plan, tables):
    receipt = json.loads((BASE / "arena/receipt.json").read_bytes())
    check(receipt["plan"] == PIN and receipt["games"] == plan["expected_games"], "wrong receipt")
    rules = json.loads((BASE / "rules.json").read_bytes())["types"]
    costs = {int(i): [rules["id" + i]["cost"][k] for k in RESOURCES] for i in plan["proxies"]}
    results, records = defaultdict(dict), defaultdict(dict)
    for group, numbers, condition in design(plan):
        labels = {i: role for role, i in plan["groups"][group]}
        tag = condition["tag"]
        name = f"{group}-{tag}.jsonl.gz"
        path = BASE / "arena" / name
        part = receipt["parts"][name]
        check(hashfile(path) == part["gzip"], "trace archive changed")
        all_rows = defaultdict(list)
        h = sha256()
        with gzip.open(path, "rb") as source:
            for raw, (i, j, seed, rev) in zip(source, keys(numbers, plan["seeds"]), strict=True):
                h.update(raw)
                swap = numbers.index(i) > numbers.index(j)
                row = trial(json.loads(raw), i, j, seed, rev, plan, condition, costs, swap)
                all_rows[(j, i) if swap else (i, j)].append(row)
        check(h.hexdigest() == part["raw"], "trace contents changed")
        pairs, mirrors = {}, {}
        for pair, rows in all_rows.items():
            same = pair[0] == pair[1]
            check(len(rows) == len(plan["seeds"]) * (2 if same else 4), "missing swap")
            (mirrors if same else pairs)[pair] = pair_result(rows)
        check(len(pairs) == plan["group_pairs"][group], "missing pairs")
        records[group][tag] = pairs
        results[group][tag] = summarize(pairs, mirrors, tables, labels)
        check(results[group][tag]["games"] == part["games"], "part size mismatch")
    for group, variations in records.items():
        standard = variations["nominal"]
        for tag, family in variations.items():
            results[group][tag]["reversals_vs_nominal"] = sum(
                opposition(p["nominal"], standard[k]["nominal"]) for k, p in family.items())
    return results, records


def private_rows(plan, tables, records):
    for group, variations in records.items():
        labels = {i: role for role, i in plan["groups"][group]}
        for tag, family in variations.items():
            for (i, j), pair in family.items():
                checks = {t: preferences(sheet, labels[i], labels[j]) for t, sheet in tables.items()}
                yield raw_line(dict(group=group, tag=tag, hypotheses=checks, **pair))


def study(write):
    plan = frozen_plan()
    tables, evidence = matrix_evidence(plan)
    results, records = analyse(plan, tables)
    data = b"".join(private_rows(plan, tables, records))
    common = {k: common_support(v, tables, {i: r for r, i in plan["groups"][k]}) for k, v in records.items()}
    examples = {
        label: {tag: example(records[group][tag][ids]) for tag in ("headcount", "nominal")}
        for label, group, ids in (("spearman_knight", "mixed", (93, 38)),
                                  ("pikeman_knight", "castle", (358, 38)),
                                  ("crossbow_elite_skirmisher", "castle", (24, 6)))
    }
    total = sum(r["games"] for group in results.values() for r in group.values())
    check(total == plan["expected_games"], "run incomplete")
    summary = dict(schema="teacher.counters.v1", plan_sha256=PIN, sim_commit=plan["sim_commit"],
                   source="offline_arena", native_trials=0, training_updates=0, games=total,
                   evidence=evidence, groups=results, exploratory_common_support=common,
                   exploratory_sim_examples=examples, comparisons_sha256=sha256(data).hexdigest(),
                   receipt_sha256=hashfile(BASE / "arena/receipt.json"))
    if write:
        environment = dict(python=list(sys.version_info[:3]), implementation=platform.python_implementation(),
                           system=platform.system(), architecture=platform.machine(), cpu_processes=1,
                           dependencies="stdlib", resource_order=RESOURCES)
        for path, body in ((BASE / "analysis.py", Path(__file__).read_bytes()),
                           (BASE / "environment.json", raw_line(environment)),
                           (BASE / "teacher_audit.py", Path(teacher_audit.__file__).read_bytes()),
                           (BASE / "audit_ai.py", (ROOT / "tools/audit_ai.py").read_bytes()),
                           (BASE / "design.json", DESIGN.read_bytes()), (BASE / "comparisons.jsonl", data),
                           (REPORT, (json.dumps(summary, indent=2) + "\n").encode())):
            with path.open("xb") as target:
                target.write(body)
    check((BASE / "comparisons.jsonl").read_bytes() == data and json.loads(REPORT.read_bytes()) == summary,
          "comparison report changed")
    print(json.dumps(summary["groups"]["castle"]["nominal"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write new comparisons without replacing anything")
    study(parser.parse_args().write)
