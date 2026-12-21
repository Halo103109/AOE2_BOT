"""Rebuild a compact public report from saved choices, rollouts and audits."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from . import batch_data as bd, battle, battle_set, execution as ex, weakness
from .batch_data import require

PLAN = ex.PLAN
PUBLIC = bd.HERE / "experiments" / "apprentice-results-v1.json"


def _load(root, name="report.json"):
    p = root / name
    ex.dataset._plain(p)
    return json.loads(p.read_bytes())


def _estimate(stats):
    return [round(stats[k], 6) for k in ("candidate", "baseline", "delta", "lo", "hi")]


def _choices(root, locked, split):
    report = _load(root)
    sealed = _load(root, "commitments.json")
    require(report.keys() == sealed.keys() == ex.GPU["selected"].keys(), "missing topic")
    result = {}
    for t, r in report.items():
        picks = _load(root, t+".json")
        require(bd.digest(picks) == sealed[t] == r["commitment"] and picks["locked"] == locked and
                picks["split"] == r["split"] == split and picks["topic"] == r["topic"] == t and
                all(len(p) == r["decisions"] for p in picks["choices"].values()), "choices changed")
        nov = r["novel"]["novel"]
        mask, tree = r["mask"]["paired"], r["tree"]["paired"]
        item = result[t] = dict(choices=sealed[t], rows=r["decisions"], novel_rows=nov["samples"],
                                novel_accuracy=nov["candidate"]["group_accuracy"],
                                accuracy=mask["candidate_group_accuracy"],
                                mask_accuracy=mask["baseline_group_accuracy"],
                                tree_accuracy=tree["baseline_group_accuracy"], nodes=r["tree_nodes"])
        if t not in battle.TOPICS:
            eco = r["economy"]
            pairs = eco["paired"]
            item.update(groups=eco["student"]["groups"], net=eco["student"]["mean_net"],
                        vs={k: _estimate(v["equal_value"]["gain_vs_none"]) for k, v in pairs.items()},
                        ore={k: _estimate(v["gain_vs_none"]) for k, v in pairs["rule"]["by_ore_weight"].items()},
                        example=eco["worst"][:1])
            if split == "validation":
                item["retain_for_comparison"] = eco["retains_net_gain"]
    for spec, topics in [(ex.CAMP, ("E03", "E04")), (ex.BATTLE, battle.TOPICS)]:
        require(sum(result[t]["rows"] for t in topics) == spec["splits"][split]["rows"], "incomplete labels")
    return dict(report=bd.digest(report), commitments=bd.digest(sealed), topics=result)


def _battles(root, audit, locked, split):
    record = _load(root, "receipt.json")
    report = _load(audit)
    groups = [g for g in battle_set.design("study") if g["split"] == split]
    ledger = root / "military.jsonl"
    ex.dataset._plain(ledger)
    h = sha256()
    with ledger.open("rb") as f:
        for line in f:
            h.update(line)
    size = len(groups) * 4 * 2
    require(report["split"] == record["split"] == split and report["controls"] == record["controls"] == locked
            and report["plan"] == record["plan"] == bd.digest(PLAN) and record["groups"] == groups
            and report["ledger"] == record["ledger"] == h.hexdigest()
            and report["commands_replayed"] == size*len(battle.TOPICS)
            and record["count"] == report["commands_replayed"]*len(PLAN["comparison"]),
            "incomplete or unrelated battle record")
    topics = {}
    for t in battle.TOPICS:
        st = report["topics"][t]
        require(st["episodes"] == size == 2*st["mirrors"] and not st["mismatches"] and
                set(st["paired"]) == set(PLAN["comparison"])-{"student"}, "unverified battles")
        pairs = {}
        metrics = [*PLAN["guards"][t], "issued_orders", "decision_steps", "received"]
        for name, pair in st["paired"].items():
            require(pair["groups"] == len(groups) and pair["rows"] == size and
                    pair["seed"] == PLAN["seed"] and pair["draws"] == PLAN["draws"], "pairing error")
            pairs[name] = {k: _estimate(pair["metrics"][k]) for k in metrics}
        item = topics[t] = dict(episodes=size, mirror_pairs=st["mirrors"], mismatches=st["mismatches"],
                                vs=pairs, outside=st["distribution"]["out_of_distribution_rate"],
                                failures={k: v[0] for k, v in st["failures"].items() if v})
        if t == "naval":
            item["families_vs_rule"] = {
                s: dict(groups=r["groups"], metrics={k: _estimate(r["metrics"][k]) for k in PLAN["guards"][t]})
                for s, r in st["families"].items()}
    return dict(report=bd.digest(report), ledger=record["ledger"], episodes=record["count"],
                replays=report["commands_replayed"], groups=len(groups), topics=topics)


def _targets(validation, final):
    require("gate" not in _load(final) and not (final / "freeze.json").exists(), "final cannot select")
    gates = _load(validation)["gate"]
    freeze = _load(validation, "freeze.json")
    require(set(gates) == set(PLAN["skills"]) and
            weakness.build_freeze_plan(list(gates.values())) == freeze and not freeze["blocked_skills"],
            "invalid validation decision")
    return dict(split="validation", freeze=bd.digest(freeze), verdicts={k: r["verdict"] for k, r in gates.items()},
                research_only=sorted(freeze["trainable_targets"]), frozen=sorted(freeze["frozen_skills"]))


def summarize(controls, locked, validation, final):
    ex.check_source()
    for topic in ex.GPU["selected"]:
        ex.read_controls(controls, topic, locked)
    result = dict(schema="apprentice.results.v1", plan=bd.digest(PLAN), simulator=PLAN["simulator"],
                  controls=locked, models=ex.GPU["selected"], environment=PLAN["environment"],
                  estimate_columns=["student", "control", "difference", "lower95", "upper95"],
                  deployment=False, split={})
    for split, (choices, play, audit) in zip(PLAN["split_order"], [validation, final], strict=True):
        result["split"][split] = dict(choices=_choices(choices, locked, split),
                                      battles=_battles(play, audit, locked, split))
    result["decision"] = _targets(validation[2], final[2])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("locked")
    for split in PLAN["split_order"]:
        parser.add_argument("--"+split, nargs=3, type=Path, required=True, metavar=("CHOICES", "PLAY", "AUDIT"))
    parser.add_argument("--output", type=Path, help="Write a new file. Default verifies the published report.")
    args = parser.parse_args()
    summary = summarize(args.controls, args.locked, args.validation, args.final)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(bd.digest(_load(PUBLIC.parent, PUBLIC.name)) == bd.digest(summary), "results differ")
    print(bd.digest(summary))
