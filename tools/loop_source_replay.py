"""Prove an older reference pilot recording with the very code that recorded it.

    python -m tools.loop_source_replay STUDY --producer BOT_DIR --engine SIM_DIR --output NEW_DIR [--upto N]

STUDY    the recorded pilot folder or a complete copy under the same folder name. Only read.
BOT_DIR  a checkout or export of a registered producer revision of this repository
SIM_DIR  the clean plain clone of AOE2_sim that the frozen plan names

A recording names the code that made it, so newer code cannot replay it and must not claim to have.
Some registered producers cannot finish their own replay command either, because the key order of
the rules and the book is lost in the archived schedule. This command changes neither side. An
isolated process loads training.loop and the pilot tool of the producer, checks the frozen order,
study, pool and code with them, and lets them play every recorded step and every Q fork again.
Only the comparison comes from here (training/loop/proof.py), and each proof names both.

Proofs go to a new folder, never into the study. They are proofs of the old source: no dataset, G
package or newer study accepts them. Games that were never played stay pending. The study can be
continued only with the original producer itself.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
PROOF = PROJECT/'training'/'loop'/'proof.py'
SCHEMA = 'ab.loop.source-replay.v1'
# What each producer ran, by content. loop is training.loop.pool.build_id()['loop'] of that revision.
PRODUCERS = {
    '5800d233a69bc56a836d410d27ae924cd2925da1': dict(
        tree='fc2de840f268af7adaf2077bf9d264c4acfac3c2',
        loop='6e8ec1ecae2ed0cab2c15488b8657483edef9a49c1fe80927018fb54aa6f9b1e',
        tools={'loop_reference_pilot.py': 'cd97d4d05c061b12cb3a0e710dd4e114f8a605b49a7607be27332b69b4d748b0',
               'loop_reference.py': 'b05cfeae43b7ad8964c23a60df488e1194bc1712f01d39bb20760f6c8bb9f41c',
               'loop_support.py': '163b2992d688e03e6af4d1ebbcea0fbfe06293ece537b15c530980097b18b877'}),
}


def _sha256(path):
    return sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def _load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- worker: every training.loop module here belongs to the producer ---

def _inside(module, root):
    return Path(root).resolve() in Path(module.__file__).resolve().parents


def replay(home, producer, upto):
    """Facts of every played game among the first upto, or an error. Writes nothing."""
    from training.loop import archive, pool as pools, runner
    from training.loop.experiment import Experiment
    from training.loop.protocol import digest, require
    from training.loop.study import Study
    import sim.session
    require(_inside(runner, producer) and not _inside(sim.session, producer), 'imported from the wrong place')
    tool = _load('loop_reference_pilot', Path(producer)/'tools'/'loop_reference_pilot.py')
    proof = _load('training.loop.proof', PROOF)
    home = Path(home)
    frozen = archive.read(home/'protocol.json.gz')
    # The frozen protocol holds the whole parsed profile. The original code has to build the same study from it.
    study = Study(frozen['plan'], entries=pools.builtin(), models={}, scripts={}, rules=frozen['rules'],
                  book=frozen['book'])
    require(study.id == digest(frozen), 'the producer builds another study from this protocol')
    run = Experiment(study, home.parent)
    require(run.home == home, f'the study belongs in {run.home.name}')
    jobs, rows = tool._claim(run), []       # the frozen order and the producer's own code identity
    require(0 < upto <= len(jobs), f'--upto takes 1 to {len(jobs)}')
    for position, job in enumerate(jobs[:upto], 1):
        summary, failed = tool._state(home, frozen, job)
        row = dict(position=position, job=digest(job), state='played' if summary else 'failed' if failed else 'pending')
        if summary is not None:
            row['proof'] = proof.prove(home/'reference'/job['split'], study.pool(), summary, branches=True,
                                       options=proof.planned_options(run, job['split']))
        rows.append(row)
        print(json.dumps(dict(stage='source-replay', **row)), file=sys.stderr, flush=True)
    return dict(study=study.id, order=digest(tool._order(frozen, jobs)), code=pools.build_id(), games=rows)


def _worker():
    job = json.load(sys.stdin)
    try:
        reply = dict(ok=replay(**job))
    except (ValueError, KeyError, TypeError, OSError, EOFError) as exc:
        reply = dict(refused=f'{type(exc).__name__}: {exc}'[:500])
    sys.stdout.write(json.dumps(reply, allow_nan=False))


BOOT = ('import importlib.util, sys; engine, producer, tool = sys.argv[1:4]; sys.path[:0] = [engine, producer]; '
        'spec = importlib.util.spec_from_file_location("loop_source_replay", tool); '
        'module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module._worker()')


# --- parent: this repository ---

def files(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob('*')) if p.is_file()}


def producer_of(folder, code):
    """The registered revision that both the frozen order and this folder contain, file by file."""
    from training.loop.pool import _tree
    from training.loop.protocol import require
    found = [k for k, v in PRODUCERS.items() if v['loop'] == code['loop']]
    require(found, 'recorded by a producer that is not registered here')
    wanted, folder = PRODUCERS[found[0]], Path(folder)
    require(_tree(folder/'training'/'loop') == wanted['loop'] and all(
        _sha256(folder/'tools'/n) == v for n, v in wanted['tools'].items()),
        f'--producer does not hold the files of {found[0][:8]}')
    return dict(revision=found[0], **wanted)


def verify(study, producer, engine, output, *, upto=1, timeout=7200):
    """Replay, compare the study folder before and after, then publish all proofs together."""
    from training.loop import archive, engines
    from training.loop.protocol import digest, require
    study, producer, engine, output = (Path(p).resolve() for p in (study, producer, engine, output))
    require(not output.exists() and not any(root == output or root in output.parents
                                            for root in (study, producer, engine)),
            'the output must be a new folder outside study, producer and engine')
    before = files(study)
    frozen, order = archive.read(study/'protocol.json.gz'), archive.read(study/'pilot'/'order.json.gz')
    pin, origin = engines.settings(frozen['plan'].get('engine')), producer_of(producer, order['code'])
    engines.checkout(engine, pin)
    with TemporaryDirectory() as cache:
        # An own cache folder, so that no stale bytecode of either checkout is used.
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', f'pycache_prefix={cache}', '-c', BOOT,
                               str(engine), str(producer), str(Path(__file__).resolve())], cwd=cache,
                              input=json.dumps(dict(home=str(study), producer=str(producer), upto=upto)).encode(),
                              stdout=subprocess.PIPE, timeout=timeout, check=False)
    require(done.returncode == 0, 'the producer process failed, see its traceback')
    reply = json.loads(done.stdout)
    require('ok' in reply, 'not proved: '+str(reply.get('refused')))
    found = reply['ok']
    engines._checkout.cache_clear()     # look at the engine files again, not at the first answer
    engines.checkout(engine, pin)
    producer_of(producer, order['code'])
    require(files(study) == before, 'the study changed during its replay')
    require(found['study'] == digest(frozen) and found['code'] == order['code'], 'another study or code was replayed')
    identity = dict(schema=SCHEMA, study=found['study'], order=found['order'], producer=origin, code=found['code'],
                    simulator=pin, verifier={p.name: _sha256(p) for p in (Path(__file__).resolve(), PROOF)})
    proved = [g for g in found['games'] if 'proof' in g]
    require(proved, 'no recorded game among the first games of the order')
    for game in proved:
        archive.write(output/f'{game["job"]}.json.gz', dict(identity, **game))
    report = dict(identity, status='proved', games=found['games'], proved=len(proved), source_files=before,
                  training_eligible=False, accepted_by='nothing newer than its own producer')
    archive.write(output/'report.json.gz', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_source_replay', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('study', type=Path)
    for name in ('producer', 'engine', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--upto', type=int, default=1, help='the first N games of the frozen order')
    parser.add_argument('--timeout', type=int, default=7200)
    args = parser.parse_args(argv)
    try:
        report = verify(args.study, args.producer, args.engine, args.output, upto=args.upto, timeout=args.timeout)
    except (ValueError, OSError, EOFError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f'nothing proved: {type(exc).__name__}: {exc}') from exc
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
