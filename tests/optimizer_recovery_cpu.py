"""Explicit two-process recovery check. Uses only artificial observations."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from training.loop.protocol import encode


def original(root):
    from tests.test_campaign_optimizer import Optimizer, synthetic
    from opening_policy import optimizer, snapshots

    Optimizer.setUpClass()
    behavior = Optimizer.rnn
    plan = optimizer.Contract.fixtures(synthetic(root, behavior))
    state = optimizer.start(plan, behavior)
    zero = snapshots.publish(root, state)
    first = optimizer.advance(root, state)
    one = snapshots.publish(root, first, prior=zero)
    direct = optimizer.advance(root, first)
    # Only the source manifest and expected digests cross the process boundary.
    receipt = dict(entries=[asdict(p) for p in plan.entries], pin=asdict(one),
                   expected=asdict(snapshots.stamp(direct)))
    (root / "receipt.json").write_bytes(encode(receipt))


def restored(root):
    from opening_policy import archive, optimizer, snapshots
    from opening_policy.comparison import Conditions, Fixture

    data = json.loads((root / "receipt.json").read_bytes())
    pairs = []
    for e in data["entries"]:
        r = e["registration"]
        r["fixture"] = Fixture(**r["fixture"])
        r["conditions"] = Conditions(**r["conditions"])
        r["exclusive"] = tuple(r["exclusive"])
        pairs.append((archive.Registration(**r), archive.Seal(**e["seal"])))
    plan = optimizer.Contract.fixtures(pairs)
    pin = snapshots.Stamp(**data["pin"])
    state = snapshots.resume(root, plan, expected=pin, records=root)
    final = optimizer.advance(root, state)
    ticket = snapshots.publish(root, final, prior=pin)
    if ticket != snapshots.Stamp(**data["expected"]) or not final.complete:
        raise AssertionError("continuous and resumed optimizer steps differ")


class Recovery(TestCase):
    def test_fresh_interpreter_can_reproduce_the_next_step(self):
        import sim
        root = Path(__file__).resolve().parents[1]
        sim_root = Path(sim.__file__).absolute().parents[1]
        child = ("from pathlib import Path\n"
                 "import sys\n"
                 "sys.path.insert(0, sys.argv[1])\n"
                 "import sim\n"
                 "sys.path.pop(0)\n"
                 "from tests.optimizer_recovery_cpu import original, restored\n"
                 "(original if sys.argv[2] == 'first' else restored)(Path(sys.argv[3]))\n")
        with TemporaryDirectory() as scratch:
            for name, seed in (("first", "1"), ("resume", "41")):
                env = dict(os.environ, PYTHONHASHSEED=seed, OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
                subprocess.run([sys.executable, "-B", "-c", child, str(sim_root), name, scratch],
                               cwd=root, env=env, check=True, timeout=60)
