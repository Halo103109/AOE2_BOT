"""Read a bounded Colab return, replay validation locally and freeze the selected models."""
from __future__ import annotations

import argparse
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

from tools.project_data import next_folder
from . import batch_data as bd, compiled, parcel, student

EXPECTED = {"pilot.json", "pilot-state.json.gz", "checkpoint.json.gz", "progress.json",
            "models.json.gz", "pilot.log", "train.log"}
LIMIT = 32 << 20


def _json(data):
    def bad(value):
        raise ValueError(f"nonfinite {value}")

    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate field")
        return dict(items)
    return json.loads(data, parse_constant=bad, object_pairs_hook=unique)


def _unpack(path, expected):
    bd.require(path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT, "invalid archive")
    data = path.read_bytes()
    bd.require(sha256(data).hexdigest() == expected, "download fingerprint mismatch")
    entries = {}
    with ZipFile(BytesIO(data)) as z:
        bd.require(len(z.namelist()) == len(EXPECTED) and set(z.namelist()) == EXPECTED and
                   sum(i.file_size for i in z.infolist()) <= LIMIT, "unexpected members or size")
        for name in sorted(EXPECTED):
            b = z.read(name)
            if name.endswith(".gz"):
                if name == "checkpoint.json.gz":
                    entries["checkpoint_sha"] = sha256(b).hexdigest()
                with GzipFile(fileobj=BytesIO(b)) as f:
                    b = f.read(LIMIT+1)
                bd.require(len(b) <= LIMIT, "oversize compressed entry")
            if name.endswith(".log"):
                entries[name] = b.decode("utf8")
            else:
                entries[name] = _json(b)
    return entries


def receipts(entries, panels):
    """Verify that all independent lanes completed and the selections follow the frozen plan."""
    result = entries["models.json.gz"]
    cfg, pilot = bd.plan(), entries["pilot.json"]
    identity = result["identity"]
    jobs = [(topic, seed) for topic in cfg["topics"] for seed in cfg["seeds"]]
    bd.require(identity["source"] == parcel.fingerprint() and identity["data"] == bd.digest(panels)
               and identity["plan"] == bd.digest(cfg) == panels["plan"]
               and identity["cuda"] and identity["device"] and identity["memory"] > 0, "wrong run")
    tol = cfg["numerical_tolerance"]
    bd.require(pilot["identity"] == identity and bd.digest(pilot) == result["pilot"]
               and pilot["jobs"] == len(jobs) and pilot["steps"] == cfg["pilot_steps"]
               and pilot["restart_max"] == 0 and 0 <= pilot["serial_max"] <= tol
               and set(pilot["oracle"]) == set(cfg["topics"])
               and all(0 <= v <= tol for v in pilot["oracle"].values()), "failed pilot")
    for name, expected in (("checkpoint", cfg["steps"]), ("pilot-state", cfg["restart_step"])):
        payload = entries[name + ".json.gz"]
        state = payload["data"]
        bd.require(state["identity"] == identity and bd.digest(state) == payload["digest"]
                   and state["step"] == expected, "bad checkpoint receipt")
        for key in ("p", "m", "v"):
            bd.require(set(state[key]) == {"w1", "b1", "w2", "b2"} and
                       all(len(arr) == len(jobs) for arr in state[key].values()), "missing optimizer lanes")
        if name == "checkpoint":
            bd.require(result["checkpoint"] == entries["checkpoint_sha"] and
                       result["best"] == state["best"] and result["history"] == state["history"],
                       "returned weights disagree with the checkpoint")
    hist = result["history"]
    bd.require(entries["progress.json"]["current"] == hist[-1] and
               entries["progress.json"]["step"] == result["step"] == cfg["steps"] and
               len(hist)*cfg["interval"] == cfg["steps"], "incomplete training")
    for n, frame in enumerate(hist, 1):
        bd.require([(s["topic"], s["seed"]) for s in frame] == jobs and
                   all(s["step"] == n*cfg["interval"] and math.isfinite(s["loss"])
                       and math.isfinite(s["train_loss"]) and
                       abs(s["objective"] - (s["group_accuracy"] + s["recall"])/2) < 1e-12
                       for s in frame), "invalid evaluation history")
    keys = [f"{t}-{s}" for t, s in jobs]
    bd.require(set(result["best"]) == set(keys), "missing model")
    for j, key in enumerate(keys):
        best = max((frame[j] for frame in hist), key=bd.rank)
        bd.require(best == result["best"][key]["score"], "non-optimal checkpoint")
    for topic in cfg["topics"]:
        expected = max((f"{topic}-{s}" for s in cfg["seeds"]), key=lambda k: bd.rank(result["best"][k]["score"]))
        bd.require(result["selected"][topic] == expected, "incorrect selection")
    return result


def replay(item, topic, p, cfg):
    model = item["model"]
    bd.require(model["topic"] == topic and len(model["b1"]) == cfg["hidden"]
               and all(model[k] == p[k] for k in ("features", "actions", "mean", "scale")),
               "incompatible model dimensions or normalization")
    student.check(model)
    frozen = compiled.compile_model(model)
    panel = p["validation"]
    labels = model["actions"]
    pred, losses = [], []
    for features, mask, y in zip(panel["x"], panel["mask"], panel["y"], strict=True):
        x = dict(zip(model["features"], features, strict=True))
        scores = frozen.scores(x)
        legal = [j for j in range(len(labels)) if mask & (1 << j)]
        decision = max(legal, key=lambda j: scores[labels[j]])
        top = scores[labels[decision]]
        losses.append(top - scores[labels[y]] + math.log(math.fsum(math.exp(scores[labels[j]]-top) for j in legal)))
        pred.append(decision)
    bd.require(pred == item["choices"], "local inference differs from the GPU")
    estimate = bd.scores(panel, pred, losses, cfg["min_recall_support"])
    err = max(abs(estimate[k] - item["score"][k]) for k in estimate)
    bd.require(err <= cfg["numerical_tolerance"], "validation scores do not reproduce")
    return len(pred), err


def verify(camp, battle, download, expected, directory=None):
    entries = _unpack(download, expected)
    cfg = bd.plan()
    panels = bd.pack(camp, battle)
    result = receipts(entries, panels)
    checks, output = {}, {}
    for key, item in result["best"].items():
        topic = item["score"]["topic"]
        n, err = replay(item, topic, panels["topics"][topic], cfg)
        checks[key] = dict(validation_rows=n, max_metric_error=err, model=bd.digest(item["model"]), **item["score"])
        output[key] = item["model"]
        print(key, n, round(err, 14), flush=True)
    record = dict(schema="apprentice.t4.receipt.v1", identity=result["identity"], archive=expected,
                  input_archive=sha256(parcel.bundle(panels)).hexdigest(), checkpoint=result["checkpoint"],
                  selected=result["selected"], verified=checks, peak_bytes=result["peak"],
                  elapsed=result["elapsed"], completed=result["time"], step=result["step"],
                  observed_validation_decisions=sum(v["validation_rows"] for v in checks.values()),
                  disagreements=0, pilot={k: v for k, v in entries["pilot.json"].items()
                                          if k not in ("identity", "validation")})
    dest = next_folder("training", "apprentice-freeze", directory=directory)
    dest.mkdir()
    (dest / "models").mkdir()
    for key, model in output.items():
        (dest / "models" / f"{key}.json").write_bytes(bd.raw(model))
    (dest / "history.json").write_bytes(bd.raw(result["history"]))
    (dest / "receipt.json").write_bytes(bd.raw(record))
    print(dest, flush=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("camp", "battle", "download"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    verify(args.camp, args.battle, args.download, args.sha256, args.data_dir)
