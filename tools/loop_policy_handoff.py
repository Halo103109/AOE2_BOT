"""Fit the first PPO update on another machine. Its raw games stay where they were played.

export policy-in   protocol, openings, the passed clone with its dev evidence, all update-1 samples
export policy-out  the finished fit, or only the recorded refusal to fit
import             add a verified policy-out bundle to the study that holds the samples

Unpack policy-in with training.loop.transfer restore into a new data root. Checks here
need neither torch nor sim, so stages.audit still has the last word on every fit.
Nothing here plays, fits or evaluates.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zlib

from tools.loop_handoff import PROTOCOL, _head, _index, _load, _open, _openings, _plain
from training.loop import data, games, guards, league, shards, strata, transfer
from training.loop.archive import read
from training.loop.pool import entry
from training.loop.protocol import digest, fingerprint, require

KINDS = ('policy-in', 'policy-out')
STEP = 1
ROUND = f'policy/update-{STEP:05}'
REVIEW = f'{ROUND}/reward-review/review.json.gz'


def _verify(protocol, entries, index, results, seeds, subject, opponents, split, stage):
    """The scheduled games of this pool, all of them, each with one data part. Returns the schedule."""
    plan = protocol['plan']
    pool = digest(dict(entries=entries, engine=protocol['engine'], receipts={}))
    jobs = list(games.schedule(plan['cases'], protocol['openings'][seeds], [subject], opponents,
                               salt=plan['salt'], split=split, stage=stage))
    league.verify(SimpleNamespace(identity=pool, engine=protocol['engine']), jobs, results)
    chunks = index['chunks']
    require(index['salt'] == plan['salt'] and not index['untriggered'] and len(chunks) == len(results)
            and {c['match']: (c['family'], c['seed'], c['source']) for c in chunks} ==
            {r['match']: (r['job']['family'], r['job']['seed'], r['source']) for r in results},
            f'incomplete data set: {stage}')
    return jobs


def _clone(home, protocol):
    """The imitation policy that stages will accept, and the files they need to accept it."""
    plan, entries = protocol['plan'], protocol['entries']
    require(protocol['incumbent'] is None and protocol['pool'] == digest(
        dict(entries=entries, engine=protocol['engine'], receipts={})), 'past champions and hosts are not carried')
    names = [f'heads/clone/{n}.json.gz' for n in ('model', 'assessment', 'gate')]
    model, report, gate = (_load(home, n) for n in names)
    index = _index(home, protocol, 'dev', 'clone')
    results = 'reference/dev/results.json.gz'
    _verify(protocol, entries, index, _load(home, results, index['results']), 'dev', plan['teach'],
            plan['known'], 'dev', 'reference')
    require(gate['model'] == report['model'] == digest(model) and gate['assessment'] == digest(report)
            and report['dataset'] == digest(index) and model['reference'] == protocol['reference']
            and model['phases'] == ['clone'], 'gate of another clone')
    require(not gate['hold'] and not guards.imitation(report, screen=plan['settings'].get('screen_probe', False)),
            'clone did not pass its gate')
    return model, [*names, results, 'reference/dev/datasets/clone/index.json.gz']


def _samples(home, protocol, clone):
    """Every update-1 shard, revalidated, played by exactly this clone."""
    plan, base, folder = protocol['plan'], protocol['entries']['base'], f'{ROUND}/datasets/ppo'
    index = _load(home, f'{folder}/index.json.gz')
    expected = dict(task='ppo', split='train', behavior=digest(clone), reference=protocol['reference'],
                    engine=protocol['engine'])
    require({k: index[k] for k in expected} == expected, 'samples from another policy or study')
    # Study.pool gives a learned actor the strategy and authority of the base entry.
    options = {k: v for k, v in base['controller'].items() if k != 'kind'}
    actor = entry('learned', 'checkpoint', base['strategy'], sha256=digest(clone), **options)
    results = _load(home, f'{ROUND}/results.json.gz', index['results'])
    jobs = _verify(protocol, dict(protocol['entries'], behavior=actor), index, results, f'update-{STEP}',
                   'behavior', [*plan['known'], 'behavior'], 'train', 'ppo')
    require(all(fingerprint(c['key']) for c in index['chunks']), 'invalid shard name')
    names = [f'{folder}/{c["key"]}.json.gz' for c in index['chunks']]
    for name in names:
        _plain(home, name)
    stats = data.validate(shards.open_index(home/folder))
    require(stats['source'] == 'sim', 'need simulator observations')
    return (SimpleNamespace(clone=clone, index=index, results=results, stats=stats, schedule=digest(jobs)),
            [f'{ROUND}/results.json.gz', f'{folder}/index.json.gz', *names])


def _held(home, c):
    """The one file fit_policy leaves when it refuses to fit, checked like stages does."""
    review = _load(home, REVIEW)
    require(review['update'] == STEP and review['candidate'] is None and review['hold']
            and review['decision'] == 'insufficient-evidence' and review['behavior'] == digest(c.clone)
            and review['results'] == c.index['results'] and review['schedule'] == c.schedule,
            'hold does not match its samples')
    require(not os.path.lexists(home/ROUND/'fit') or not any((home/ROUND/'fit').iterdir()), 'both a hold and a fit')
    return None, [REVIEW]


def _fitted(home, protocol, c, torch):
    """All checkpoints of the finished fit. final comes last, so a partial import stays unfinished."""
    folder, plan = f'{ROUND}/fit', protocol['plan']
    present = {p.name for p in _plain(home, folder).iterdir()} if os.path.lexists(home/folder) else set()
    require('final.json.gz' in present, 'policy fit is not finished')
    final = _load(home, f'{folder}/final.json.gz')
    settings = {k: v for k, v in plan['learner'].items() if k != 'tasks'} | plan['learner']['tasks']['ppo']
    settings['seed'] += STEP*104729
    made = final['plan']
    require(set(made) == {'schema', 'data', 'phase', 'settings', 'torch', 'initial'} and made['phase'] == 'ppo'
            and made['data'] == digest(c.index) and made['initial'] == digest(c.clone)
            and final['counts'] == c.stats and all(made['settings'].get(k) == v for k, v in settings.items()),
            'fit from other data, settings or policy')
    require(made['torch'] == torch, f'fitted with torch {made["torch"]}')
    epoch, curve = final['epoch'], final['curve']
    require(type(epoch) is int and 1 <= epoch <= settings['epochs']
            and [r['epoch'] for r in curve] == [*range(1, epoch+1)], 'invalid training curve')
    stopped = curve[-1]['decision_kl'] > made['settings']['max_kl']
    updates = epoch*-(-c.stats['samples']//settings['batch'])
    require(final['finished'] is True and final['kl_stop'] is stopped and (stopped or epoch == settings['epochs'])
            and final['updates'] == curve[-1]['updates'] == updates and final['optimizer']
            and all(r['step'] == updates for r in final['optimizer']), 'unfinished or altered fit')

    def fixed(model):
        return dict({k: v for k, v in model.items() if k not in ('phases', 'tensors')},
                    tensors={k: v for k, v in model['tensors'].items() if not k.startswith('actor.')})

    require(final['model']['phases'] == ['clone', 'ppo'] and fixed(final['model']) == fixed(c.clone),
            'unrelated weights changed')
    epochs = [f'epoch-{i:06}.json.gz' for i in range(1, epoch+1)]
    files = [*epochs, 'strata.json.gz', 'final.json.gz']
    require(present == set(files), f'missing or unexpected files in {folder}: {sorted(present ^ set(files))[:3]}')
    for i, name in enumerate(epochs[:-1], 1):
        state = _load(home, f'{folder}/{name}')
        require(state['plan'] == made and state['epoch'] == i and state['curve'] == curve[:i]
                and state['finished'] is False, 'checkpoint of another fit')
    _load(home, f'{folder}/{epochs[-1]}', digest(final))
    report, offsets = strata.report(c.results), None
    require(not report['hold'], 'these samples do not allow a fit')
    if plan['settings']['lam'] == plan['settings']['gamma'] == 1:
        offsets = strata.offsets(c.results)
    _load(home, f'{folder}/strata.json.gz', digest(dict(
        report, results=c.index['results'], adjustment='other-families-rms' if offsets else 'ordinary-gae',
        offsets=digest(offsets) if offsets else None)))
    return digest(final['model']), [f'{folder}/{n}' for n in files]


def _result(home, protocol, c, torch):
    """(candidate, files). A review of a finished fit is not part of the exchange."""
    if os.path.lexists(home/REVIEW) and _load(home, REVIEW)['candidate'] is None:
        return _held(home, c)
    return _fitted(home, protocol, c, torch)


def _admit(home, candidate, names):
    """Refuse local work that contradicts the incoming result."""
    for name in ('fit', 'reward-review'):
        folder = home/ROUND/name
        if not os.path.lexists(folder):
            continue
        _plain(home, f'{ROUND}/{name}')
        if name == 'fit' or candidate is None:
            other = {f'{ROUND}/{name}/{p.name}' for p in folder.iterdir()}-set(names)
            require(not other, f'local update has other files: {sorted(other)[:3]}')
        elif os.path.lexists(home/REVIEW):
            require(_load(home, REVIEW)['candidate'] == candidate, 'local review of another result')


def export(study, bundle, *, kind, versions):
    """Pack one side of the exchange. Finished artifacts are immutable, so linking them is safe."""
    home, protocol = _open(study)
    root = home.parent
    require(kind in KINDS and set(versions) == {'bot', 'sim', 'torch'}, 'invalid kind or versions')
    require(not Path(bundle).parent.resolve().is_relative_to(root.resolve()), 'write the bundle outside the archive')
    clone, names = _clone(home, protocol)
    c, samples = _samples(home, protocol, clone)
    if kind == 'policy-in':
        # Only this side has the complete clone fit, so check it before it leaves.
        _head(home, home, protocol, 'clone', _load(home, 'heads/clone/final.json.gz')['plan']['torch'])
        for name in ('fit', 'reward-review'):
            folder = home/ROUND/name
            require(not os.path.lexists(folder) or not any(folder.iterdir()), f'update already has a {name}')
        names += samples
    else:
        _, names = _result(home, protocol, c, versions['torch'])
    names = [f'{home.name}/{n}' for n in (PROTOCOL, *names)]+_openings(protocol)
    with TemporaryDirectory(dir=root.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        for name in names:
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(_plain(root, name), target)
        return transfer.pack(stage, home.name, bundle, dict(versions, kind=kind), records=True)


def import_policy(bundle, study, *, expected, versions=None):
    """Add only new files, after everything incoming and everything present has been checked."""
    home, protocol = _open(study)
    root = home.parent
    require(fingerprint(expected), 'need the manifest digest printed by export')
    with TemporaryDirectory(dir=root.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        report = transfer.restore(bundle, stage, records=True, expected=expected,
                                  versions=dict(versions or {}, kind='policy-out'))
        require((report['folder'], report['study']) == (home.name, digest(protocol)), 'bundle of another study')
        c, _ = _samples(home, protocol, _clone(home, protocol)[0])
        incoming = stage/home.name
        candidate, names = _result(incoming, protocol, c, report['versions']['torch'])
        shared = [f'{home.name}/{PROTOCOL}', *_openings(protocol)]
        found = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if not p.is_dir()}
        require(found == {*shared, *(f'{home.name}/{n}' for n in names)}, 'files outside the declared result')
        for name in shared:
            _load(root, name, digest(read(stage/name)))
        _admit(home, candidate, names)
        seals = {name: digest(read(incoming/name)) for name in names}
        reused = [n for n in names if os.path.lexists(home/n)]
        for name in reused:
            _load(home, name, seals[name])
        added = [n for n in names if n not in reused]
        for name in added:
            target = home/name
            target.parent.mkdir(exist_ok=True)
            _plain(home, name.rsplit('/', 1)[0])
            try:
                os.link(incoming/name, target)
            except FileExistsError:
                _load(home, name, seals[name])
    return dict(study=report['study'], versions=report['versions'], manifest_sha256=expected,
                status='held' if candidate is None else 'fitted', candidate=candidate, added=added, reused=reused)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Exchange the samples and the fit of the first PPO update.')
    actions = parser.add_subparsers(dest='action', required=True)
    out = actions.add_parser('export')
    out.add_argument('study', type=Path, help='folder with protocol.json.gz')
    out.add_argument('bundle', type=Path)
    out.add_argument('--kind', required=True, choices=KINDS)
    back = actions.add_parser('import')
    back.add_argument('bundle', type=Path, help='policy-out only')
    back.add_argument('study', type=Path, help='folder with protocol.json.gz and the samples')
    back.add_argument('--manifest-sha256', required=True)
    for p in (out, back):
        for key in ('bot', 'sim', 'torch'):
            p.add_argument('--'+key, required=p is out)
    args = parser.parse_args(argv)
    versions = {k: v for k in ('bot', 'sim', 'torch') if (v := getattr(args, k)) is not None}
    try:
        if args.action == 'export':
            result = export(args.study, args.bundle, kind=args.kind, versions=versions)
        else:
            result = import_policy(args.bundle, args.study, expected=args.manifest_sha256, versions=versions)
    except (ValueError, KeyError, TypeError, OSError, EOFError, zlib.error) as e:
        raise SystemExit(f'{args.action} refused: {e}') from e
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
