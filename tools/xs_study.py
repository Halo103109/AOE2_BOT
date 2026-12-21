"""Offline readback and decision audit of five frozen apprentice MLPs.

The individual XS files are independent research exports. No game installation,
mod authoring, training, model selection or label-based scoring takes place here.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from tools import learned_controls, learned_projection as projection
from tools import xs_bridge, xs_expand, xs_float, xs_local, xs_mlp, xs_observe
from training.apprentice import batch_data

CHECKS = projection.RECEIPT.with_name("ab-xs-networks-062.json")


def _artifact(model):
    """Return a report and two local files, without the original JSON weights."""
    expanded = xs_mlp.render(model)
    network = xs_local.render(model)
    if xs_expand.expand(network) != expanded:
        raise ValueError("cached XS does not restore the original forward pass")
    adapter = xs_observe.render(model)
    source = (network + adapter).encode("ascii")
    layout = xs_bridge.describe(model)
    mapping = (json.dumps(layout, sort_keys=True, ensure_ascii=True, indent=2) + "\n").encode("ascii")
    f, h, a = len(layout["features"]), len(model["w1"]), len(layout["actions"])
    report = dict(model_sha256=batch_data.digest(model), inputs=f, hidden=h, actions=a,
                  raw_inputs=len(layout["raw_inputs"]), features=layout["counts"],
                  affine_parameters=(f + 1) * h + (h + 1) * a, normalization_constants=2 * f,
                  xs_bytes=len(source), adapter_bytes=len(adapter), xs_sha256=sha256(source).hexdigest(),
                  network_sha256=sha256(network.encode("ascii")).hexdigest(),
                  expanded_sha256=sha256(expanded.encode("ascii")).hexdigest(),
                  expanded_bytes=len(expanded) + len(adapter),
                  feature_reads=network.count(" = xsGetGoal("),
                  expanded_feature_reads=expanded.count(" = xsGetGoal("),
                  rejected_frames=xs_bridge.Bridge(adapter, layout).faults(),
                  mapping_sha256=sha256(mapping).hexdigest(), splits={})
    return report, source, mapping


def _panel(model, source, rows):
    pairs = ((r["x"], r["legal"]) for r in rows if r["topic"] == model["topic"])
    body, marker, tail = source.decode("ascii").partition("void abObservationReset() {")
    bridge = xs_bridge.Bridge(marker + tail, xs_bridge.describe(model))
    audit = xs_float.compare(model, pairs, source=xs_expand.expand(body), bridge=bridge)
    audit["choices"] = {k: v for k, v in bridge.counts.items() if k is not None}
    if bridge.rows != audit["rows"] or bridge.counts[None] != audit["abstained"]:
        raise ValueError("incomplete observation replay")
    if not audit["rows"] or audit["rows"] != audit["matched"] + audit["changed"] + audit["abstained"]:
        raise ValueError("missing rows or inconsistent decision counts")
    # The exact action-stream digests are locked. Round only diagnostic magnitudes.
    for field in ("min_margin", "max_abs_error"):
        if audit[field] is not None:
            audit[field] = float(format(audit[field], ".8g"))
    return audit


def reproduce(controls, camp, battle):
    models = learned_controls.load_controls(controls)
    selected = json.loads(learned_controls.RESULTS_PATH.read_bytes())["models"]
    economy = json.loads((projection.RUNS / "apprentice-economy-v1.json").read_bytes())
    sources = projection.sources()
    panels = dict(camp=economy["camp"]["splits"], battle=sources["splits"])
    result = dict(schema="ab.xs.networks.v1", arithmetic="float32-sequential-no-fma",
                  near_tie_margin=xs_float.NEAR_TIE_MARGIN,
                  controls=sources["controls"], panels=panels, networks={})
    files = {}
    for topic in learned_controls.TOPICS:
        item, source, mapping = _artifact(models[topic]["student"])
        item["run"] = selected[topic]
        result["networks"][topic] = item
        files[topic + ".xs"] = source
        files[topic + ".goals.json"] = mapping
    totals = dict(rows=0, matched=0, changed=0, abstained=0, near_ties=0)
    for kind, folder in (("camp", camp), ("battle", battle)):
        topics = batch_data.KINDS[kind]
        for split in projection.PANELS:
            rows = projection.read_panel(folder, panels[kind], split)
            if {row["topic"] for row in rows} != set(topics):
                raise ValueError(f"{kind}/{split}: unexpected or missing topics")
            for topic in topics:
                audit = _panel(models[topic]["student"], files[topic + ".xs"], rows)
                result["networks"][topic]["splits"][split] = audit
                for field in totals:
                    totals[field] += audit[field]
    if totals["rows"] != sum(s["rows"] for p in panels.values() for s in p.values()):
        raise ValueError("incomplete panels")
    result["totals"] = totals
    return result, files


def _export(folder, files):
    """Fail on a differing existing file before writing any new research export."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("export directory must be a local directory")
    pending = []
    for name, blob in files.items():
        path = folder / name
        if path.parent != folder or path.is_symlink():
            raise ValueError(f"invalid export path {name}")
        if not path.exists():
            pending.append((path, blob))
        elif not path.is_file() or path.stat().st_size != len(blob) or path.read_bytes() != blob:
            raise FileExistsError(f"{name} exists and differs, choose another --export-dir")
    for path, blob in pending:
        with path.open("xb") as out:
            out.write(blob)
    if any((folder / name).read_bytes() != blob for name, blob in files.items()):
        raise ValueError("export readback failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("controls", "camp", "battle"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, help="write separate local XS and Goal maps")
    args = parser.parse_args(argv)
    try:
        report, files = reproduce(args.controls, args.camp, args.battle)
        if report != json.loads(CHECKS.read_bytes()):
            raise ValueError("XS audit differs from reviewed report")
        if args.export_dir is not None:
            _export(args.export_dir, files)
        print(json.dumps(report["totals"], sort_keys=True))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
