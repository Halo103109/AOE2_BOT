"""Verify frozen knight policies over the sealed training examples without fitting.

Reads only the sealed manifests, locked trees, environment metadata and
train/examples.json. Refuses missing, symlinked or substituted files, never reads
diagnostics or holdout scores, and never emits absolute paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys

from . import archive, frozen_policy as fp, tactics

EXAMPLES, SCORE_TOL, SCHEMA = "train/examples.json", 1e-5, "tactical-clone.replay-check.v1"


def _label(run):
    path = Path(run)
    try:
        rel = path.resolve().relative_to(archive.ROOT.resolve())
        return rel.as_posix() if rel.parts else path.name or "run"
    except ValueError:
        return path.name or "run"


def _evaluate(run, *, pins=None, root=archive.ROOT):
    fp.study(root)
    path, label = Path(run), _label(run)
    if path.exists() and not path.is_dir():
        raise ValueError(f"not a directory: {label}")
    missing = [rel for rel in (*fp.FILES.values(), EXAMPLES)
               if not (path / rel).exists() and not (path / rel).is_symlink()]
    if missing:
        raise fp.Unavailable(f"{label} lacks " + ", ".join(missing))
    try:
        bundle = fp.load(path, pins=pins, root=root)
    except fp.Unavailable as exc:
        raise fp.Unavailable(f"{label} is missing sealed files") from exc
    digest = (fp.PINS if pins is None else pins)["examples"]
    rows = fp._pinned(path / EXAMPLES, digest)
    if not isinstance(rows, list) or not rows:
        raise ValueError("examples must be a non-empty list")

    labels, matches = Counter(), Counter()
    counts = {p: Counter() for p in fp.POLICIES}
    score_totals = {p: 0.0 for p in fp.POLICIES}
    trace, legal_rows, no_rider_rows, decisions, max_err = [], 0, 0, 0, 0.0
    for idx, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"x", "label"} or row["label"] not in fp.ACTIONS:
            raise ValueError(f"row {idx}: expected only x and valid action label")
        x, target = row["x"], row["label"]
        labels[target] += 1
        out = fp.query(x, bundle.plan, bundle)
        legal = list(fp.ACTIONS) if x["riders"] else []
        if (out["actions"] != list(fp.ACTIONS) or out["unavailable"]
                or set(out["policies"]) != set(fp.POLICIES) or out["legal"] != legal):
            raise ValueError(f"row {idx}: inconsistent query metadata or legal actions")
        legal_rows, no_rider_rows = legal_rows + bool(legal), no_rider_rows + (not legal)
        step = {}
        for policy in fp.POLICIES:
            action, scores = out["policies"][policy]["action"], out["policies"][policy]["scores"]
            if not legal:
                if action is not None or scores is not None:
                    raise ValueError(f"row {idx} {policy}: action without riders")
                step[policy] = [None, None]
                continue
            direct = tactics.decide(policy, x, bundle.models[policy] if policy in fp.TREES else None)
            if action != direct or action not in legal:
                raise ValueError(f"row {idx} {policy}: query {action!r} != decide {direct!r}")
            if (not isinstance(scores, list) or len(scores) != len(fp.ACTIONS)
                    or any(type(s) not in (int, float) or not isfinite(s) or not 0 <= s <= 1
                           for s in scores)):
                raise ValueError(f"row {idx} {policy}: invalid score vector")
            total, err = sum(scores), abs(sum(scores) - 1.0)
            if err > SCORE_TOL or fp.ACTIONS[max(range(len(fp.ACTIONS)), key=scores.__getitem__)] != action:
                raise ValueError(f"row {idx} {policy}: score sum {total} or argmax mismatch")
            decisions, max_err = decisions + 1, max(max_err, err)
            score_totals[policy] += total
            counts[policy][action] += 1
            matches[policy] += action == target
            step[policy] = [action, scores]
        trace.append(step)

    return dict(
        run=label, official=bundle.official, digests=dict(bundle.digests, examples=digest),
        rows=len(rows), legal_rows=legal_rows, no_rider_rows=no_rider_rows, decisions=decisions,
        decide_mismatches=0, illegal_actions=0, max_score_sum_error=round(max_err, 9),
        score_sum_totals={p: round(score_totals[p], 6) for p in fp.POLICIES},
        labels={a: labels[a] for a in fp.ACTIONS},
        action_counts={p: {a: counts[p][a] for a in fp.ACTIONS} for p in fp.POLICIES},
        label_agreement={p: matches[p] for p in fp.POLICIES},
        replay_sha256=archive.stamp(archive.encoded(trace)),
    ), trace


def _compare_pair(first, second):
    (a, ta), (b, tb) = first, second
    shared, extra = min(len(ta), len(tb)), abs(len(ta) - len(tb)) * len(fp.POLICIES)
    decision_diffs = extra + sum(ta[i][p][0] != tb[i][p][0] for i in range(shared) for p in fp.POLICIES)
    score_diffs = extra + sum(ta[i][p][1] != tb[i][p][1] for i in range(shared) for p in fp.POLICIES)
    same = (a["digests"] == b["digests"], a["rows"] == b["rows"],
            a["action_counts"] == b["action_counts"], a["replay_sha256"] == b["replay_sha256"])
    return dict(
        runs=[a["run"], b["run"]], identical=all(same) and not score_diffs,
        digests_equal=same[0], rows_equal=same[1], action_counts_equal=same[2],
        replay_sha256_equal=same[3], decision_diffs=decision_diffs, score_diffs=score_diffs,
    )


def replay(run=fp.DEFAULT_RUN, *, pins=None, root=archive.ROOT):
    """Verify one sealed run directory against train/examples.json."""
    return _evaluate(run, pins=pins, root=root)[0]


def compare(runs, *, pins=None, root=archive.ROOT):
    """Independently verify one or two runs and summarize their agreement."""
    runs = list(runs)
    if not 1 <= len(runs) <= 2:
        raise ValueError("provide one or two run directories")
    pin_list = [pins] * len(runs) if pins is None or isinstance(pins, dict) else list(pins)
    if len(pin_list) != len(runs):
        raise ValueError("pins count must match runs count")
    results = [_evaluate(run, pins=pin, root=root) for run, pin in zip(runs, pin_list)]
    report = dict(schema=SCHEMA, plan=fp.PINS["plan"], actions=list(fp.ACTIONS),
                  policies=list(fp.POLICIES), runs=[item[0] for item in results])
    if len(results) == 2:
        report["comparison"] = _compare_pair(*results)
    return report


def main(argv=None):
    cli = argparse.ArgumentParser(prog="python -m training.tactical_clone.replay_check", description=__doc__)
    cli.add_argument("--run", action="append", type=Path, help="sealed run directory (up to two)")
    runs = cli.parse_args(argv).run or [fp.DEFAULT_RUN]
    report = dict(schema=SCHEMA, plan=fp.PINS["plan"], actions=list(fp.ACTIONS), policies=list(fp.POLICIES))
    if len(runs) > 2:
        report.update(status="invalid", reason="provide one or two --run directories")
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return 1
    results, entries, codes = [], [], []
    for run in runs:
        label = _label(run)
        try:
            item = _evaluate(run)
            results.append(item)
            entries.append(dict(status="verified", **item[0]))
            codes.append(0)
        except fp.Unavailable as exc:
            entries.append(dict(run=label, status="unavailable", reason=str(exc)))
            codes.append(3)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            msg = type(exc).__name__ if isinstance(exc, OSError) else f"{type(exc).__name__}: {exc}"
            entries.append(dict(run=label, status="invalid", reason=msg))
            codes.append(1)
    report["runs"] = entries
    if len(results) == 2:
        report["comparison"] = _compare_pair(*results)
    bad = 1 in codes or (report.get("comparison") and not report["comparison"]["identical"])
    report["status"], code = ("invalid", 1) if bad else ("unavailable", 3) if 3 in codes else ("verified", 0)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
