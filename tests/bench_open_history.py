"""Lightweight acceptance probe. Each sample is a new interpreter, on hand-written files only.

Run PYTHONPATH=tests python3 -B -m tests.bench_open_history in a checkout containing BASE.
The baseline needs only the original open_parallel package from the local Git object store.
"""
from collections import Counter
from contextlib import ExitStack
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from tests import test_open_history as harness
from training.open_data import gate

BASE = 'f51992775d0042ebd5c5d0f71275d8ca5f641bc3'
ROOT = Path(__file__).resolve().parents[1]


def baseline(root):
    """Load the unedited validator package by path. The producer and all test inputs stay the same."""
    folder = root/'baseline'
    folder.mkdir(exist_ok=True)
    def git(*args):
        return subprocess.check_output(['git', '-C', ROOT, *args])
    for name in git('ls-tree', '--name-only', BASE+':training/open_parallel').decode().splitlines():
        if name.endswith('.py'):
            (folder/name).write_bytes(git('show', BASE+':training/open_parallel/'+name))
    spec = spec_from_file_location('old_parallel', folder/'__init__.py', submodule_search_locations=[str(folder)])
    sys.modules['old_parallel'] = module_from_spec(spec)
    spec.loader.exec_module(sys.modules['old_parallel'])
    from old_parallel import cache, coordinator, ledger, source
    source.OWN = ROOT
    harness.source, harness.coordinator, harness.cache, harness.ledger = source, coordinator, cache, ledger


def sample(root, mode):
    if mode in ('baseline', 'previous'):
        baseline(root)
    counts = Counter()
    parse = json.load
    def counted(stream, *args, **kwargs):
        record = parse(stream, *args, **kwargs)
        if isinstance(stream, gzip.GzipFile):
            counts['gzip_json'] += 1
            body = record.get('body')
            if isinstance(body, dict):
                if 'snapshot' in body and 'decisions' in body and 'branches' in body:
                    counts['proof' if 'frames' in body else 'evidence'] += 1
                elif 'value' in body and 'q' in body or set(body) == {'value'}:
                    counts['recording'] += 1
        return record

    def wrap(fn):
        def actual(path, *a, **kw):
            result = fn(path, *a, **kw)
            if Path(path).suffix == '.gz':
                counts['archive_hashes'] += 1
            return result
        return actual

    with harness.world(root), ExitStack() as stack:
        hashes = getattr(harness.ledger, 'safeio', harness.ledger)
        for module, name in ((hashes, 'describe'), (harness.cache, 'read_snapshot'), (gate, '_file_digest')):
            stack.enter_context(patch.object(module, name, wrap(getattr(module, name))))
        stack.enter_context(patch.object(json, 'load', counted))
        cpu, start = time.process_time(), time.perf_counter()
        p = harness.open_part(root, for_worker=mode == 'worker')
        loaded = time.perf_counter()
        if mode != 'worker':
            with harness.locked(p) as c:
                c._survey()
                surveyed = time.perf_counter()
                for pos in p.recorded():
                    for role in harness.source.FOLDERS:
                        p.proved(pos, role, describe=c.evidence.describe_path)
                c._unmoved()
        else:
            surveyed = loaded
        verified = time.perf_counter()
        progress = p.progress() if mode != 'worker' else None
        end = time.perf_counter()
        measured = dict(counts)
        out = dict(mode=mode, counts=measured, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   cpu=round(time.process_time()-cpu, 4), seconds=round(end-start, 4),
                   init=round(loaded-start, 4), survey=round(surveyed-loaded, 4), proofs_guard=round(verified-surveyed, 4),
                   progress=round(end-verified, 4),
                   audit=getattr(getattr(p, 'history', None), 'stats', {}).copy())
        out['result'] = harness.digest([p.step(), dict(progress or p.progress(), home=p.home.name)])
        print(json.dumps(out))


def bench():
    for large in (False, True):
        with TemporaryDirectory() as tmp, harness.world(Path(tmp)):
            root = Path(tmp)
            if large:
                # Increase JSON parse and content-hash costs without changing decisions or playing a game.
                original = harness.cases.snapshot
                memory = random.Random(185).randbytes(128 << 10).hex()

                def larger(*a, **kw):
                    body = original(*a, **kw)['body']
                    return harness.protocol.sealed(dict(body, memory=memory))

                with patch.object(harness.cases, 'snapshot', larger):
                    home, _ = harness.fixture(root, 12)
            else:
                home, _ = harness.fixture(root)
            compare(root, home, large)


def compare(root, home, large):
    for size in ([12] if large else [2, 12]):
        if size == 12 and not large:
            harness.add(home, 2, size)
        results = []
        for mode in ('baseline', 'previous', 'cold' if size == 2 or large else 'incremental', 'warm', 'worker'):
            raw = subprocess.check_output([sys.executable, '-B', '-m', 'tests.bench_open_history', root, mode])
            row = json.loads(raw)
            results.append(row['result'])
            print(json.dumps(dict(row, size=size, memory_kib=256 if large else 0)), flush=True)
            if mode in ('warm', 'worker'):
                assert row['audit']['diagnosis_hits'] == 1
                assert not any(row['counts'].get(k) for k in ('proof', 'evidence', 'recording'))
            if mode == 'warm':
                assert row['audit']['games_hit'] == size
            if mode == 'incremental':
                assert row['audit']['games_hit'] == 2 and row['audit']['games_full'] == 10
        assert len(set(results)) == 1

if __name__ == '__main__':
    if len(sys.argv) == 1:
        bench()
    else:
        sample(Path(sys.argv[1]), sys.argv[2])
