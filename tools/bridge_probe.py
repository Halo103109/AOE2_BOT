"""Frozen diagnostic inputs for the five networks. No new fitting or selection.

Pick one non-label example for each naturally winning output on the *previously
opened* final panels. For never-winning outputs, retain a real input and expose
just that output. The latter are wiring checks, not decisions under competition.
"""
from __future__ import annotations

from hashlib import sha256
import json
from itertools import zip_longest

from tools import bridge_mux, bridge_vectors, learned_controls, learned_projection
from tools import xs_bridge, xs_study
from training.apprentice import batch_data, compiled


def decisions(model, rows):
    spec = {k: model[k] for k in ("features", "actions")}
    choices = spec["actions"]
    scorer = compiled.compile_model(model)
    for row in rows:
        legal = row["legal"]
        x = batch_data.transformed(spec, row["x"], legal)
        allowed = [a for a in choices if a in legal]
        if not allowed:
            raise ValueError("empty diagnostic menu")
        yield choices.index(scorer.predict(x, allowed))


def cases(layout, rows, choices):
    natural = bridge_vectors.select(layout, rows, choices)
    if not natural:
        raise ValueError("empty diagnostic panel")
    by_action = {c["action"]: dict(c, forced=False) for c in natural}
    # Re-use the first chosen frame for one-hot wiring checks only.
    result = []
    for index in range(len(layout["actions"])):
        masks = [int(i == index) for i in range(len(layout["actions"]))]
        forced = dict(natural[0], action=index, masks=masks, forced=True)
        result.append(by_action.get(index, forced))
    return result


def _ordered(groups):
    # Rotate across models even in the warm-up. Each call shares the same Goals.
    rounds = zip_longest(*(groups[t] for t in bridge_mux.TOPICS))
    return [dict(item, topic=topic)
            for row in rounds for topic, item in zip(bridge_mux.TOPICS, row, strict=True)
            if item is not None]


def prepare(layouts, controls, camp, battle):
    receipt = json.loads(xs_study.CHECKS.read_bytes())
    models = learned_controls.load_controls(controls)
    groups = {}
    for kind, folder in (("camp", camp), ("battle", battle)):
        panel = learned_projection.read_panel(folder, receipt["panels"][kind], "final")
        for topic in batch_data.KINDS[kind]:
            model = models[topic]["student"]
            if xs_bridge.describe(model) != layouts[topic]:
                raise ValueError(f"{topic} Goal layout differs")
            records = [row for row in panel if row["topic"] == topic]
            ref = receipt["networks"][topic]["splits"]["final"]
            stream = list(decisions(model, records))
            if len(records) != ref["rows"] or sha256(bytes(stream)).hexdigest() != ref["reference_sha256"]:
                raise ValueError(f"{topic} diagnostic source drift")
            groups[topic] = cases(layouts[topic], records, stream)
    return _ordered(groups)


def fingerprint(cases):
    return sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def _dispatch(name, suffix):
    lines = [f"void {name}(int kind = 0) {{"]
    for i, prefix in enumerate(bridge_mux.TOPICS.values(), 1):
        lines.extend((f"    if (kind == {i}) {{", f"        {prefix}{suffix}();", "    }"))
    return "\n".join(lines + ["}", ""])


def render(samples):
    """Emit only numeric constants. Expected index is returned separately from the network."""
    branches = []
    for i, item in enumerate(samples, 1):
        kind = list(bridge_mux.TOPICS).index(item["topic"]) + 1
        index = item["action"]
        masks = item["masks"]
        if (type(index) is not int or not 0 <= index < len(masks) <= 9 or masks[index] != 1
                or not 0 < len(item["raw"]) <= 48
                or any(type(x) is not int or abs(x) > 2 ** 24 for x in item["raw"])
                or any(type(x) is not int or x not in (0, 1) for x in masks)):
            raise ValueError("invalid diagnostic vector")
        branches += [f"    if (sample == {i}) {{", f"        xsSetGoal(12204, {kind});",
                     f"        abReset({kind});"]
        for base, fields in ((xs_bridge.RAW, item["raw"]), (xs_bridge.LEGAL, masks)):
            branches.extend(f"        xsSetGoal({base + j}, {value});" for j, value in enumerate(fields))
        branches += [f"        return ({index});", "    }"]
    return (_dispatch("abReset", "ObservationReset") + _dispatch("abInfer", "Observe")
            + "int abProbe(int sample = 0) {\n" + "\n".join(branches) + "\n    return (-1);\n}\n")
