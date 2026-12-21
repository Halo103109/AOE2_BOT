from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from training.apprentice import batch_data as bd, batch_receive as receive, batch_run, parcel


class Parcel(unittest.TestCase):
    def test_no_training_dependency_or_unapproved_file_in_payload(self):
        payload = {"topics": {}, "plan": bd.digest(bd.plan())}
        b = parcel.bundle(payload)
        self.assertEqual(b, parcel.bundle(payload))
        paths = {f"training/apprentice/{name}.py" for name in
                 ("batch_data", "batch_run", "metrics", "oracle", "parcel", "student")}
        with ZipFile(BytesIO(b)) as z:
            self.assertEqual(set(z.namelist()), paths | {"experiments/apprentice-parallel-v1.json",
                                                        "input/panels.json"})
            self.assertEqual(json.loads(z.read(parcel.INPUT)), payload)
            for path in paths:
                compile(z.read(path), path, "exec")

    def test_locked_receipt_notebook_and_scores(self):
        r = json.loads((bd.HERE / "experiments" / "apprentice-gpu-v1.json").read_bytes())
        audit = json.loads((bd.HERE / "experiments" / "apprentice-execution-v1.json").read_bytes())
        cfg = bd.plan()
        self.assertEqual(bd.digest(r), audit["receipt"])
        self.assertEqual(r["identity"]["source"], parcel.fingerprint())
        self.assertEqual(r["identity"]["plan"], bd.digest(cfg))
        self.assertEqual(r["disagreements"], 0)
        self.assertEqual(r["observed_validation_decisions"], 19449)
        self.assertEqual(len(r["verified"]), 15)
        self.assertEqual(r["pilot"]["restart_max"], 0)
        self.assertLessEqual(r["pilot"]["serial_max"], cfg["numerical_tolerance"])
        for topic in cfg["topics"]:
            keys = [f"{topic}-{seed}" for seed in cfg["seeds"]]
            self.assertEqual(r["selected"][topic], max(keys, key=lambda k: bd.rank(r["verified"][k])))
        nb = json.loads((bd.HERE / "training" / "apprentice" / "parallel.ipynb").read_bytes())
        self.assertEqual(nb, parcel.notebook(r["input_archive"]))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), "cell", "exec")

    def test_refuse_tampering_and_wrong_member(self):
        with TemporaryDirectory() as d:
            dest = Path(d) / "return.zip"
            with ZipFile(dest, "w") as z:
                z.writestr("../invalid", "x")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                receive._unpack(dest, "0"*64)
            with self.assertRaisesRegex(ValueError, "members"):
                receive._unpack(dest, sha256(dest.read_bytes()).hexdigest())
            self.assertFalse((dest.parent / "invalid").exists())
        for bad in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                receive._json(bad)

    def test_scalars_and_checkpoint_encoding(self):
        with TemporaryDirectory() as d:
            for name in ("scores.json", "checkpoint.json.gz"):
                path = Path(d) / name
                state = dict(step=11, model=[1, -3.25e-7, 1.000002])
                batch_run.put(path, state)
                self.assertEqual(batch_run.read(path), state)
                with self.assertRaises(ValueError):
                    batch_run.put(path, dict(n=float("inf")))
                self.assertEqual(batch_run.read(path), state)

    def test_reject_wrong_validation_decision(self):
        p = dict(features=["food"], mean=[0], scale=[1], actions=["build", "wait"],
                 validation=dict(x=[[1]], y=[0], mask=[3], groups=[0]))
        net = {k:v for k,v in p.items() if k != "validation"}
        model = dict(net, schema="apprentice.mlp.v1", topic="E03", w1=[[1]], b1=[0], w2=[[1],[0]], b2=[0,0])
        cfg = dict(bd.plan(), hidden=1, min_recall_support=1)
        bad = dict(choices=[1], model=model)
        with self.assertRaisesRegex(ValueError, "inference"):
            receive.replay(bad, "E03", p, cfg)
        m = deepcopy(bad)
        m["model"]["mean"][0] = 1
        with self.assertRaisesRegex(ValueError, "normalization"):
            receive.replay(m, "E03", p, cfg)
