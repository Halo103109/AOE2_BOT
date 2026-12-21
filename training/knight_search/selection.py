"""Verify the retained searches and rank the 15 contenders on validation only."""
from __future__ import annotations

import json
from collections import Counter
from itertools import groupby

from training.tactical_clone import frozen_policy as fp, search_policy as policy
from training.tactical_clone.archive import encoded, stamp
from . import actions, corpus, fit, inputs, protocol as pr, shards
from .protocol import require

DEVICE = pr.PLAN.with_name("device-v1.json")


def digest(value):
    return stamp(encoded(value))


def device():
    info = json.loads(DEVICE.read_bytes())
    require(info["plan"] == pr.PLAN_HASH and info["generator"] == pr.generator_id()
            and info["fit_source"] == fit.fingerprint(), "different training code or plan")
    return info


def contenders(results):
    """Bind every retained gene vector to the fully replayed search and its 8 checkpoints."""
    evidence = device()["train"]
    cfg = fit.manifest(evidence["input"], "train")
    key = digest(cfg)
    data = shards.load(results, "train", "finish", study=key)
    require(digest(data) == evidence["result"] and data["manifest"] == cfg,
            "unrecognised training result")
    out = {}
    for prior in cfg["priors"]:
        for seed, record in zip(cfg["seeds"], data["winners"][prior], strict=True):
            require(record["seed"] == seed, "incorrect training sequence")
            period = cfg["checkpoint_every"]
            steps = range(period, cfg["generations"] + 1, period)
            for end, ref in zip(steps, record["checkpoints"], strict=True):
                name = fit.run_key(prior, seed, end)
                chunk = shards.load(results, "train", name, study=key)
                require(digest(chunk) == ref and chunk["prior"] == prior
                        and chunk["next"]["generation"] == end, "history mismatch")
            require(chunk["next"]["best"] == record["genes"]
                    and chunk["next"]["score"] == record["train_score"], "winner mismatch")
            actions.table(record["genes"])
            out[f"{prior}-{seed}"] = dict(prior=prior, seed=seed, genes=record["genes"],
                                           train_score=record["train_score"])
    return out


def rank(winners, totals):
    """Use only the preregistered integer validation score and tie breakers."""
    cfg = pr.plan()
    require(winners and totals.keys() == winners.keys(), "missing validation scores")
    def key(name):
        item = winners[name]
        require(type(totals[name]) is int, "validation scores must be integers")
        return (-totals[name], sum(map(abs, item["genes"])), cfg["search"].index(item["prior"]),
                cfg["study"]["seeds"].index(item["seed"]))
    return sorted(winners, key=key)


def configure(entry):
    genes = entry["genes"]
    actions.table(genes)
    cfg = policy.default(entry["prior"])
    cfg["deltas"] = [genes[i:i+3] for i in range(0, len(genes), 3)]
    return cfg


def controllers(bundle, winners, frozen):
    require(bundle.official, "unverified frozen student")
    ctrls = {name: policy.build(bundle.plan, bundle, configure(entry))
             for name, entry in winners.items()}
    require(not ctrls.keys() & set(frozen), "name collision")
    ctrls.update(inputs.prior_map(bundle, frozen))
    return ctrls


def choose_leaf(nodes, choose):
    """Walk the observed path directly, independently of the GPU indexing formula."""
    index = 0
    for _ in range(3):
        x = nodes[index]
        a = choose(x) if x is not None else None
        require((x is None) == (a is None), "invalid terminal decision")
        index = index * 3 + 1 + (0 if a is None else fp.ACTIONS.index(a))
    return index - 13


def row(spec, name, metrics, **extra):
    return dict(layout=spec["layout"], riders=spec["riders"], reverse=spec["reverse"],
                variant=spec["variant"], policy=name, metrics=metrics, **extra)


def evaluate(cases, ctrls, tables, baseline, blocks, *, direct):
    """Also verify the compressed lookup path and some full simulation replays."""
    rows, checks = [], []
    for n, case in enumerate(cases):
        spec, nodes = case["spec"], case["nodes"]
        encoded_nodes = {}
        for name, choose in ctrls.items():
            idx = choose_leaf(nodes, choose)
            prior = choose.prior
            if prior not in encoded_nodes:
                encoded_nodes[prior] = [actions.encode(x, baseline[prior]) for x in nodes]
            require(actions.leaf(encoded_nodes[prior], tables[name]) == idx,
                    "policy and table disagree")
            metrics = case["leaves"][idx]
            if n < 2 and name in direct:
                replay = corpus.direct(spec, choose, blocks)
                require(metrics == replay["metrics"], "full simulation changed")
                checks.append([name, n, replay["events"]["digest"]])
            rows.append(row(spec, name, metrics, leaf=idx))
    return dict(rows=rows, checks=checks)


def verify_rows(data, group, names):
    expected = ((spec, name) for spec in pr.scenarios(group) for name in names)
    for (spec, name), r in zip(expected, data["rows"], strict=True):
        require(all(r[k] == v for k, v in row(spec, name, r["metrics"]).items()),
                "row identity mismatch")


def score_split(root, out, bundle, winners, split, study, *, lock=None):
    cfg = pr.plan()
    require(split == "validation" or (split == "final" and len(winners) == 1 and lock),
            "final comparison requires a single frozen winner")
    ctrls = controllers(bundle, winners, cfg["frozen"])
    baseline = inputs.prior_map(bundle, cfg["frozen"])
    tables = {k: actions.table(v["genes"]) for k, v in winners.items()}
    tables.update({k: actions.table([0] * actions.GENES) for k in cfg["frozen"]})
    direct = list(winners) if split == "validation" else list(ctrls)
    groups = pr.groups(split, final_lock=lock)
    by_group = groupby(corpus.read(root, split, final_lock=lock), lambda c: c["spec"]["layout"])
    refs, rows = {}, []
    for (name, cases), group in zip(by_group, groups, strict=True):
        require(name == group["family"], "wrong family")
        key = "scores-" + name
        if not shards.exists(out, split, key, study=study):
            data = evaluate(cases, ctrls, tables, baseline, cfg["blocks"], direct=direct)
            shards.save(out, split, key, data, study=study)
        saved = shards.load(out, split, key, study=study)
        verify_rows(saved, group, ctrls)
        require(len(saved["checks"]) == 2 * len(direct), "incomplete replay checks")
        refs[name] = digest(saved)
        rows.extend(saved["rows"])
    return refs, rows


def select(root, out, bundle, winners):
    """Never load or generate the final corpus here, even on recovery."""
    inventory = shards.load(root, "validation", "inventory", study=pr.generator_id())
    context = dict(schema="knight.selection.v1", plan=pr.PLAN_HASH, fit=device()["train"]["result"],
                   validation=digest(inventory), candidates=digest(winners))
    refs, rows = score_split(root, out, bundle, winners, "validation", digest(context))
    totals, seen = Counter(), Counter()
    for r in rows:
        if r["policy"] in winners:
            totals[r["policy"]] += inputs.utility(r["metrics"])
            seen[r["policy"]] += 1
    require(set(seen.values()) == {inventory["count"]}, "different validation coverage")
    order = rank(winners, totals)
    selected = order[0]
    ranking = [dict(id=k, score=totals[k], l1=sum(map(abs, winners[k]["genes"])),
                    candidate=digest(winners[k])) for k in order]
    receipt = dict(**context, roots=inventory["count"], groups=refs, ranking=ranking,
                   selected=selected, policy=digest(configure(winners[selected])))
    shards.save(out, "validation", "selection", receipt, study=pr.PLAN_HASH)
    return receipt, [r for r in rows if r["policy"] == selected or r["policy"] not in winners]
