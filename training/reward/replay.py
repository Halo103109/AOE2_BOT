"""Replay recorded reference games with the very code that recorded them and sample the asset ledger.

The parent checks the clean engine clone, the producer's files and the study, starts an isolated worker
and compares every file it used before and after. In the worker all of training.loop belongs to the
producer. Only this package comes from here, and it uses nothing that training.loop lacked at any
registered producer. A recording of unknown code is refused, never replayed under another name.
Only the public diagnoses in SOURCES may be read. Every other study is refused before any recording is opened.

The game is rebuilt from its recorded text. Every frame, the final snapshot, all decisions with their
model inputs and the ending must come out the same. Each sample is taken before the orders of its
decision, so no effect of the action is in it. One refused game refuses the whole call: dropping it
would select the games that suit the ledger.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

from training.loop import archive
from training.loop.protocol import NATURAL, digest, label, require
from training.loop.sim_evidence import Refused, need

from . import assets

GAME, RUN = 'aoe2.reward.game.v1', 'aoe2.reward.replay.v1'
SPLITS = ('train', 'dev', 'calibration')
MANIFEST = 'manifest.json.gz'
PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]
# training.loop.pool.build_id() of each producer whose diagnosis may be read, on one simulator.
SIMULATOR = dict(
    revision='a4d23fc2b0dedc8554fe3be6dbf282ea75a53897', tree='6feb0a1a4ed24ff812f8fc3b3f99e8919cc83108',
    kernel='4bd2dbd71eb9430a3c501b0579daf6962ea53a709383537038b7f7ad31e49ccb',
    build='af70ecef7f5b7257a35d444ec163c973d30ef88f92ed890021bd50a584b31aee',
    rules='f78108ffa1e8861df764187050b287775558f6647a0fa1d6cd5e5069215e2fd4',
    openings='4a198f43079fcc739ce845bba6fbdfda3980a386b6aa1d224290b5c7171bc317')
SIEGE = '4ba780ecc6c358bfa01471aad82fd559b7e78d0224f1e670f94ed9b4b0290399'
PRODUCERS = {
    'v2': dict(source='PR83, 52e5426e4158b34be2e2a225127cae9f64ab4703', code=dict(
        sim=SIMULATOR['build'], siege=SIEGE, loop='fc0b8b75755b340b6633433c789dffaeb5f1662f281000b81e04c7f0fe521f1d')),
    'v3': dict(source='PR88 and PR91, 7b1b25734d7fa7cabcc8d11800118e8f9250da15', code=dict(
        sim=SIMULATOR['build'], siege=SIEGE, loop='5db6822165e4f44b3362489809be9270040c97fd9d8b23b8dcd4897e8d737069')),
}
# digest() of each whole plan whose diagnosis may be read: a public pilot that can never train. A new one is
# added here on purpose. Neither its name nor the word 'reference-pilot' in some other plan is enough.
SOURCES = {
    'reference-pilot-v2': 'e2fbea03604d3befc143ad61083531bd5cbd44384ca300fd6a8109fb8eeec1b4',
    'open-matrix-v1-3000-early': 'b924f62127f26799921043f26e52b6fb70c0f6a9310235804caefb28839027ce',
    'open-matrix-v1-3000-late': '1b1b2b74c33271294807359756a18e23b10bf5ab0c04347940cf815d67e44244',
    'open-matrix-v1-5400-early': 'd9244914ebf4d1e89e2a40fe8151c9cf70db624bf3a867c6a0a8ecc45914729f',
    'open-matrix-v1-5400-late': '12b20ae0f9015a1af4de2119159d56bf9c6df029dd8acf28513a9cb9c28a01fd',
}
USE = dict(purpose='audit-0a', training=False, reward_fit=False, formal_sample=False)


# --- one game ---

def _plain(state):
    return {str(k): {name: [round(v, 9) for v in amounts] for name, amounts in rows.items()}
            for k, rows in state.items()}


def endings(run):
    """The engine's own words, and a result for each seat only where training.loop accepts one."""
    turn, reason = run.session.turn, run.ending
    seats = run.session.seats
    if not run.session.done:
        return dict(status='running', winners=[], reason='recording_truncated', natural=False,
                    results={str(k): 'unresolved' for k in seats})
    return dict(status=turn.status, winners=list(turn.winners), reason=reason, natural=reason in NATURAL,
                results={str(k): label(turn.status, turn.winners, k, reason) for k in seats})


def walk(run, tape):
    """Step a Runner at tick 0 through its tape. Returns the samples and the ending."""
    book, samples = assets.Book(run.session._world), []
    opening = _plain(book.opening)
    flows, transfers = _plain({k: {} for k in book.types}), _plain({k: {} for k in book.types})

    def keep(tick, state, decisions):
        samples.append(dict(tick=tick, assets=state, flows=flows, transfers=transfers, decisions=decisions))
    for frame in tape:
        need(not frame['forced'], 'not_a_natural_parent_game')
        tick, state, known = run.session.tick, _plain(book.assets()), len(run.decisions)
        run.step(ticks=frame['ticks'])
        need(run.tape[-1] == frame, 'replay_diverged', 'MISMATCH')
        made = run.decisions[known:]
        need(all(r['tick'] == tick and not r['forced'] for r in made), 'decision_at_another_time', 'MISMATCH')
        if made:
            keep(tick, state, [[r['seat'], r['counter'], r['id']] for r in made])
            book.drain()
        book.read(run.session._world)
        flows, transfers = map(_plain, book.pending())
    keep(run.session.tick, _plain(book.assets()), [])
    return opening, samples, endings(run)


def document(run, tape, snapshot, *, identity):
    """The evidence of one game. It holds no observation, menu, action or label for a model."""
    opening, samples, ending = walk(run, tape)
    need(run.snapshot()['sha256'] == snapshot, 'replay_diverged', 'MISMATCH')
    from sim import accounting
    need(accounting.summarize(run.session._world, partial=True)['reconciliation']['ok'], 'accounting_mismatch',
         'MISMATCH')
    return dict(schema=GAME, use=USE, ledger=assets.LEDGER, code=code(), **identity, match=run.match, snapshot=snapshot,
                family=run.family, split=run.partition, source=run.source, hz=run.session.hz,
                seats=list(run.session.seats), inputs=digest([[r['id'], digest([r['x'], r['state'], r['mask']])]
                                                              for r in run.decisions]),
                opening=opening, samples=samples, ending=ending)


def code():
    """Content of this package, the part of an audit that is not the producer's."""
    return digest({p.name: _sha256(p, text=True) for p in sorted(PACKAGE.glob('*.py'))})


def _sha256(path, *, text=False):
    raw = Path(path).read_bytes()
    return sha256(raw.replace(b'\r\n', b'\n') if text else raw).hexdigest()


# --- worker: every training.loop module here belongs to the producer ---

def _inside(module, root):
    return Path(root).resolve() in Path(module.__file__).resolve().parents


def _study(home):
    from training.loop import pool
    from training.loop.study import Study
    frozen = archive.read(Path(home)/'protocol.json.gz')
    built = Study(frozen['plan'], entries=pool.builtin(), models={}, scripts={}, rules=frozen['rules'],
                  book=frozen['book'])
    need(built.id == digest(frozen), 'the_producer_builds_another_study', 'MISMATCH')
    return built


def replay_game(root, pool, summary, *, identity):
    """One archived parent game, checked like training.loop.proof does, with the ledger read between its steps."""
    from training.loop import proof
    options, evidence = proof.evidence(root, pool, summary)
    snapshot = evidence['snapshot']
    run, _ = proof.reopen(pool, summary['job'], options, snapshot, summary['match'])
    out = document(run, snapshot['body']['tape'], snapshot['sha256'], identity=identity)
    need(digest(run.decisions) == digest(evidence['decisions']), 'other_decisions_or_model_inputs', 'MISMATCH')
    end = out['ending']
    need([end['status'], end['winners'], end['reason'], run.session.time]
         == [summary[k] for k in ('status', 'winners', 'ending', 'seconds')], 'another_ending', 'MISMATCH')
    return out


def _replay(home, producer, sources, games, folder):
    from training.loop import pool as pools, runner
    import sim.session
    need(_inside(runner, producer) and not _inside(sim.session, producer), 'imported_from_the_wrong_place', 'BLOCKED')
    need(pools.build_id() == sources, 'producer_not_registered', 'BLOCKED')
    study = _study(home)
    pool, done = study.pool(), []
    for game in games:
        root = Path(home)/'reference'/game['split']
        try:
            summary = archive.read(root/'games'/game['artifact']/'summary.json.gz')
            need(digest(summary['job']) == game['job'], 'summary_of_another_game', 'MISMATCH')
            body = replay_game(root, pool, summary, identity=dict(study=study.id, job=game['job'], producer=sources))
        except Refused as exc:
            raise Refused(f'game_{game["position"]}/{exc.reason}', exc.status) from exc
        except (ValueError, AssertionError, KeyError, OSError, EOFError) as exc:
            raise Refused(f'game_{game["position"]}/{type(exc).__name__}: {exc}'[:300], 'MISMATCH') from exc
        done.append([game['position'], archive.write(Path(folder)/f'{game["job"]}.json.gz', body)])
        print(json.dumps(dict(stage='reward-replay', position=game['position'], samples=len(body['samples']),
                              ending=body['ending']['reason'])), file=sys.stderr, flush=True)
    return dict(study=study.id, games=done)


def _worker():
    job = json.load(sys.stdin)
    try:
        reply = dict(ok=_replay(**job))
    except Refused as exc:
        reply = dict(refused=[exc.reason, exc.status])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        reply = dict(refused=[f'{type(exc).__name__}: {exc}'[:300], 'INVALID'])
    sys.stdout.write(json.dumps(reply, allow_nan=False))


BOOT = ('import sys; from importlib.util import module_from_spec, spec_from_file_location as find; '
        'engine, producer, package = sys.argv[1:4]; sys.path[:0] = [engine, producer]; import training.loop; '
        'spec = find("training.reward", package+"/__init__.py", submodule_search_locations=[package]); '
        'module = sys.modules["training.reward"] = module_from_spec(spec); spec.loader.exec_module(module); '
        'from training.reward import replay; replay._worker()')


def isolated(engine, producer, job, *, timeout):
    """Nothing but the engine, the producer and this package can be imported. No bytecode of either is used."""
    cache = mkdtemp(prefix='reward-replay-')
    try:
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-X', f'pycache_prefix={cache}', '-c', BOOT, str(engine),
                               str(producer), str(PACKAGE)], cwd=cache, input=json.dumps(job).encode(),
                              stdout=subprocess.PIPE, timeout=timeout, check=False)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    need(done.returncode == 0, 'worker_failed', 'BLOCKED')
    reply = json.loads(done.stdout)
    if 'refused' in reply:
        raise Refused(*reply['refused'])
    return reply['ok']


# --- parent ---

def registered(frozen):
    """Which registered producer recorded this study. Decided from the frozen protocol alone."""
    need(frozen['plan'].get('engine') == SIMULATOR, 'another_simulator', 'BLOCKED')
    found = [k for k, v in PRODUCERS.items() if digest(v['code']) == frozen['engine']]
    need(found, 'producer_not_registered', 'BLOCKED')
    return found[0]


def approved(frozen):
    """The name of the approved public diagnosis behind this study. Decided from the frozen protocol alone."""
    from training.loop.study import PILOT, assignments
    from training.open_data import sheet
    plan = frozen['plan']
    need(sheet.owner(plan) is None, 'formal_study_is_not_part_of_this_audit', 'BLOCKED')
    need(plan.get('purpose') == PILOT, 'only_a_public_reference_pilot_may_be_read', 'BLOCKED')
    found = [k for k, v in SOURCES.items() if v == digest(plan)]
    need(found, 'diagnosis_not_approved', 'BLOCKED')
    need(digest(frozen['openings']) == digest(assignments(plan)), 'other_openings_than_the_approved_plan', 'BLOCKED')
    return found[0]


def planned(home, frozen):
    """The whole frozen order of the open partitions with what is on disk. A sealed partition is never listed."""
    from training.loop import games
    approved(frozen)
    plan, rows = frozen['plan'], []
    for split in SPLITS:
        jobs = list(games.schedule(plan['cases'], frozen['openings'][split], [plan['teach']], plan['known'],
                                   salt=plan['salt'], split=split, stage='reference'))
        root, spec = home/'reference'/split, None
        if (root/'schedule.json.gz').is_file():
            spec = archive.read(root/'schedule.json.gz')
            need(spec['pool'] == frozen['pool'] and spec['engine'] == frozen['engine'] and spec['jobs'] == jobs,
                 'archive_of_another_schedule', 'MISMATCH')
        for job in jobs:
            state, key = 'pending', None
            if spec is not None:
                key = digest(dict(pool=spec['pool'], job=job, options=spec['settings']))
                folder = root/'games'/key
                state = ('played' if (folder/'summary.json.gz').is_file() else
                         'failed' if any(folder.glob('failed-*.json.gz')) else 'pending')
            rows.append(dict(position=len(rows)+1, split=split, family=job['family'], opponent=job['opponent'],
                             reverse=job['reverse'], job=digest(job), artifact=key, state=state))
    return rows


def _used(home, rows):
    """Digest of every file the replay reads. The collection may go on beside it and add others."""
    paths = [home/'protocol.json.gz', *(home/'reference'/s/'schedule.json.gz' for s in {r['split'] for r in rows})]
    paths += [home/'reference'/r['split']/'games'/r['artifact']/name for r in rows
              for name in ('summary.json.gz', 'evidence.json.gz')]
    return {p.relative_to(home).as_posix(): _sha256(p) for p in sorted(paths)}


def _apart(output, *roots):
    return not any(root == output or root in output.parents or output in root.parents for root in roots)


def verify(study, engine, output, *, producer=PROJECT, first=1, upto=1, timeout=7200):
    """Replay the played games among positions first to upto and publish their ledgers together."""
    from training.loop import engines, pool as pools
    study, engine, output, producer = (Path(p).resolve() for p in (study, engine, output, producer))
    need(not output.exists() and _apart(output, study, engine), 'the_output_must_be_a_new_folder_elsewhere')
    frozen = archive.read(study/'protocol.json.gz')
    approved(frozen)
    name = registered(frozen)
    origin = PRODUCERS[name]
    need(pools._tree(producer/'training'/'loop') == origin['code']['loop'],
         f'producer_folder_is_not/{origin["source"]}', 'BLOCKED')
    rows = planned(study, frozen)
    need(1 <= first <= upto <= len(rows), f'positions_go_from_1_to_{len(rows)}')
    chosen = rows[first-1:upto]
    played = [r for r in chosen if r['state'] == 'played']
    need(played, 'no_recorded_game_at_these_positions', 'BLOCKED')
    engines.checkout(engine, SIMULATOR)
    before = _used(study, played)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix='.partial-reward-', dir=output.parent))
    try:
        found = isolated(engine, producer, dict(home=str(study), producer=str(producer), sources=origin['code'],
                                                games=played, folder=str(staging)), timeout=timeout)
        engines._checkout.cache_clear()     # look at the engine files again, not at the first answer
        engines.checkout(engine, SIMULATOR)
        need(pools._tree(producer/'training'/'loop') == origin['code']['loop'], 'producer_changed', 'MISMATCH')
        need(_used(study, played) == before, 'the_recordings_changed', 'MISMATCH')
        need(found['study'] == digest(frozen) and [p for p, _ in found['games']] == [r['position'] for r in played],
             'other_games_were_replayed', 'MISMATCH')
        ledgers = dict(found['games'])
        manifest = dict(schema=RUN, use=USE, ledger=assets.LEDGER, code=code(), producer=dict(name=name, **origin),
                        simulator=SIMULATOR, study=digest(frozen), name=frozen['plan']['name'],
                        order=digest([r['job'] for r in rows]), first=first, upto=upto, planned=len(rows),
                        games=[dict(r, ledger=ledgers.get(r['position'])) for r in chosen], source_files=before)
        archive.write(staging/MANIFEST, manifest)
        from . import report
        report.load(staging)        # the parent reads and checks everything again itself
        staging.rename(output)
        staging = None
        return manifest
    finally:
        if staging is not None:
            shutil.rmtree(staging)
