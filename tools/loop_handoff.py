"""Move only what the heads need between machines. Raw games stay where they were played.

export heads-in   frozen protocol, opening reservations, data sets for the chosen heads
export heads-out  the finished heads, without any data set
import            add a verified heads-out bundle to the study that holds its data

Subsets are assembled as hard links beside rl-loop, so nothing is copied except the
bundle. training.loop.transfer packs and verifies them. Nothing here fits or plays.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import zlib

from training.loop import comparison, data, integrity, policy_baseline, shards, transfer
from training.loop.archive import read
from training.loop.branches import q_support
from training.loop.protocol import digest, fingerprint, require

HEADS = ('clone', 'value', 'q')
KINDS = ('heads-in', 'heads-out')
PROTOCOL = 'protocol.json.gz'


def _plain(base, name=''):
    """Reject links and special files at every level below base. Return the full path."""
    path = base
    for part in ('', *name.split('/')):
        path = path/part
        info = os.lstat(path)
        reparse = getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        kind = stat.S_ISREG if part.endswith('.json.gz') else stat.S_ISDIR
        require(kind(info.st_mode) and not reparse, f'not an ordinary file or folder: {path}')
    return path


def _load(base, name, expected=None):
    return read(_plain(base, name), expected)


def _open(study):
    home = Path(os.path.abspath(study))
    require(home.parent.name == transfer.ROOT, f'need a study folder inside {transfer.ROOT}')
    _plain(home.parent, home.name)
    return home, _load(home, PROTOCOL)


def _choice(heads):
    require(heads and set(heads) <= set(HEADS) and len(set(heads)) == len(heads), 'invalid heads')
    return [h for h in HEADS if h in heads]


def _openings(protocol):
    return [f'openings/{s}.json.gz' for s in sorted(s for group in protocol['openings'].values() for s in group)]


def _splits(task):
    return ('train', 'dev', 'calibration') if task == 'value' else ('train', 'dev')


def _index(home, protocol, split, task):
    index = _load(home, f'reference/{split}/datasets/{task}/index.json.gz')
    require((index['task'], index['split']) == (task, split) and index['reference'] == protocol['reference']
            and index['engine'] == protocol['engine'], f'data set of another study: {split}/{task}')
    return index


def _q_index(home, protocol, split):
    """A Q index together with the games that prove it complete, as the fit demands them."""
    index = _index(home, protocol, split, 'q')
    results = _load(home, f'reference/{split}/results.json.gz', index['results'])
    try:
        integrity.check_results(protocol, split)(results)
        integrity.check_index(protocol, split, 'q', results)(index)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f'unreadable Q evidence in {split}') from exc
    return index, results


def _inputs(home, protocol, heads):
    """Exactly the shards named by each index and the results it was built from."""
    names = {}
    if 'q' in heads:
        integrity.separate(*(_q_index(home, protocol, s) for s in _splits('q')))
    for task in heads:
        for split in _splits(task):
            index = _index(home, protocol, split, task)
            results = f'reference/{split}/results.json.gz'
            _load(home, results, index['results'])
            folder = f'reference/{split}/datasets/{task}'
            require(all(fingerprint(c['key']) for c in index['chunks']), 'invalid shard name')
            names.update(dict.fromkeys([results, f'{folder}/index.json.gz',
                                        *(f'{folder}/{c["key"]}.json.gz' for c in index['chunks'])]))
    return list(names)


def _control_proof(report, controls=None):
    """The control a report was made with. Only a report without the whole field is legacy."""
    if 'menu_comparison' not in report:
        return None
    proof = report['menu_comparison']
    require(isinstance(proof, dict) and fingerprint(proof.get('artifact')),
            'missing frozen policy control lineage')
    if controls is not None:
        require(isinstance(controls, dict) and proof['artifact'] == digest(controls)
                and all(proof.get(k) == controls[k] for k in ('train', 'source_model', 'parameters')),
                'wrong frozen policy control proof')
    return proof


def _controls(load, source, protocol, indexes, model, report):
    """Whether this clone has a frozen control, after checking it against the fit's own data.

    The train and dev indexes, including their audits, define the control's identity. The
    train shards define which actions each menu and option offered. Dev shards stay closed,
    and no game, test data, network or repeated learning is needed.
    """
    proof = _control_proof(report)
    if proof is None:
        return False
    artifact = load('menu-controls', proof['artifact'])
    try:
        _control_proof(report, artifact)
        require(model['phases'] == ['clone'], 'wrong frozen policy control source clone')
        train, dev = (shards.DiskData(source/f'reference/{s}/datasets/clone', indexes[s])
                      for s in ('train', 'dev'))
        require(train['salt'] == dev['salt'] == protocol['plan']['salt'],
                'wrong frozen policy control study')
        for chunk in indexes['train']['chunks']:
            require(fingerprint(chunk['key']), 'invalid shard name')
            _plain(source, f'reference/train/datasets/clone/{chunk["key"]}.json.gz')
        data.validate(train)
        policy_baseline.verify_source(artifact, train, model)
        # Check the held partition and the representation with the same
        # admission used by the evaluator, without scoring any observations.
        policy_baseline.admitted(artifact, dev, model)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('invalid frozen policy control lineage') from exc
    return True


def _head(home, source, protocol, task, torch):
    """One finished or held head, in publication order. source holds the data it was fitted on."""
    folder = f'heads/{task}'
    present = {p.name for p in _plain(home, folder).iterdir()}

    def load(name, expected=None):
        return _load(home, f'{folder}/{name}.json.gz', expected)

    if present == {'support.json.gz'}:
        support = load('support')
        require(support['task'] == task and support['hold'], 'invalid support record')
        return [f'{folder}/support.json.gz']
    require({'final.json.gz', 'model.json.gz', 'assessment.json.gz'} <= present, f'unfinished head: {task}')
    final, model, report = load('final'), load('model'), load('assessment')
    indexes = {s: _index(source, protocol, s, task) for s in ('train', 'dev')}
    train, dev = (digest(indexes[s]) for s in ('train', 'dev'))
    plan, learner = final['plan'], protocol['plan']['learner']
    settings = {k: v for k, v in learner.items() if k != 'tasks'} | learner['tasks'][task]
    require(final['finished'] is True and plan['phase'] == task and plan['data'] == train
            and all(plan['settings'].get(k) == v for k, v in settings.items()),
            f'head from other data or settings: {task}')
    if task == 'q':
        # The same admission as the fit, from the audits of the data this head names
        # and the recorded games behind them.
        integrity.separate(*(_q_index(source, protocol, s) for s in indexes))
        require({'min_families', 'max_censored'} <= set(plan['settings']), 'q head without support limits')
        reasons = [f'{r}/{s}' for s, index in indexes.items() for r in comparison.holds(
            q_support(index), s, **{k: plan['settings'][k] for k in ('min_families', 'max_censored')})]
        require(not reasons, f'q head without comparable support: {", ".join(reasons)}')
    require(plan['torch'] == torch, f'{task} was fitted with torch {plan["torch"]}')
    epochs = [f'epoch-{i:06}' for i in range(1, final['epoch']+1)]
    load(epochs[-1], digest(final))
    names, fitted = [*epochs, 'final'], final['model']
    if task == 'value':
        prior, scale = load('baselines'), load('calibration')
        require(prior['train'] == train and scale['original'] == digest(fitted)
                and scale['set'] == digest(_index(source, protocol, 'calibration', task)), 'wrong value calibration')
        names += ['baselines', 'calibration']
        fitted = dict(fitted, temperature=scale['temperature'])
    require(model == fitted and report['model'] == digest(model) and report['dataset'] == dev,
            f'model or assessment does not belong to this fit: {task}')
    names.append('model')
    if task == 'clone':
        gate = load('gate')
        require(gate['model'] == digest(model) and gate['assessment'] == digest(report), 'gate of another clone')
        # Same order as _fit_head: the control exists before the assessment that binds it.
        if _controls(load, source, protocol, indexes, model, report):
            names.append('menu-controls')
    names.append('assessment')
    if task == 'clone':
        names.append('gate')
    names = [n+'.json.gz' for n in names]
    require(present == set(names), f'missing or unexpected files in {folder}: {sorted(present ^ set(names))[:3]}')
    return [f'{folder}/{n}' for n in names]


def _outputs(home, source, protocol, heads, torch):
    """All chosen heads. Three finished heads also carry their merged model and its report."""
    names = [n for task in heads for n in _head(home, source, protocol, task, torch)]
    if all(f'heads/{task}/model.json.gz' in names for task in HEADS):
        merged = _load(home, 'imitation.json.gz')
        parts = {p: _load(home, f'heads/{t}/model.json.gz')['tensors']
                 for p, t in (('actor', 'clone'), ('reference', 'value'), ('intervention', 'q'))}
        report = _load(home, 'heads/assessment.json.gz')
        require(all(v == parts[k.split('.')[0]].get(k) for k, v in merged['tensors'].items())
                and report['model'] == digest(merged) and report['split'] == 'dev', 'merged model of other heads')
        if 'heads/clone/menu-controls.json.gz' in names:
            controls = _load(home, 'heads/clone/menu-controls.json.gz')
            clone = report.get('clone')
            require(isinstance(clone, dict) and clone.get('model') == digest(merged)
                    and clone.get('dataset') == digest(_index(source, protocol, 'dev', 'clone'))
                    and _control_proof(clone, controls) is not None,
                    'merged assessment missing its frozen policy control proof')
        elif isinstance(report.get('clone'), dict):
            # A legacy aggregate may have no menu field, or explicitly state
            # that historical controls are unavailable. It cannot name a
            # control which the clone publication did not provide.
            proof = report['clone'].get('menu_comparison')
            require(proof is None or isinstance(proof, dict) and 'artifact' not in proof,
                    'merged assessment names an unpublished policy control')
        names += ['heads/assessment.json.gz', 'imitation.json.gz']
    return names


def export(study, bundle, *, kind, heads, versions):
    """Pack one subset. Finished artifacts are immutable, so linking them is safe."""
    home, protocol = _open(study)
    heads, root = _choice(heads), home.parent
    require(kind in KINDS and not {'kind', 'heads'} & set(versions), 'invalid kind or versions')
    require(not Path(bundle).parent.resolve().is_relative_to(root.resolve()), 'write the bundle outside the archive')
    names = _inputs(home, protocol, heads) if kind == 'heads-in' else _outputs(
        home, home, protocol, heads, versions['torch'])
    names = [f'{home.name}/{n}' for n in (PROTOCOL, *names)]+_openings(protocol)
    with TemporaryDirectory(dir=root.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        for name in names:
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(_plain(root, name), target)
        return transfer.pack(stage, home.name, bundle, dict(versions, kind=kind, heads=','.join(heads)),
                             records=True)


def import_heads(bundle, study, *, expected, versions=None):
    """Add only new files, after everything incoming and everything present has been checked."""
    home, protocol = _open(study)
    root = home.parent
    require(fingerprint(expected), 'need the manifest digest printed by export')
    with TemporaryDirectory(dir=root.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        report = transfer.restore(bundle, stage, records=True, expected=expected,
                                  versions=dict(versions or {}, kind='heads-out'))
        require((report['folder'], report['study']) == (home.name, digest(protocol)), 'bundle of another study')
        heads = _choice(report['versions']['heads'].split(','))
        incoming = stage/home.name
        names = _outputs(incoming, home, protocol, heads, report['versions']['torch'])
        shared = [f'{home.name}/{PROTOCOL}', *_openings(protocol)]
        found = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if not p.is_dir()}
        require(found == {*shared, *(f'{home.name}/{n}' for n in names)}, 'files outside the declared heads')
        for name in shared:
            _load(root, name, digest(read(stage/name)))
        if os.path.lexists(home/'heads'):
            _plain(home, 'heads')
        for task in heads:
            folder = home/'heads'/task
            if os.path.lexists(folder):
                _plain(home, f'heads/{task}')
                other = {f'heads/{task}/{p.name}' for p in folder.iterdir()}-set(names)
                require(not other, f'local head has other files: {sorted(other)[:3]}')
        seals = {name: digest(read(incoming/name)) for name in names}
        reused = [n for n in names if os.path.lexists(home/n)]
        for name in reused:
            _load(home, name, seals[name])
        added = [n for n in names if n not in reused]
        for name in added:
            target = home/name
            target.parent.mkdir(parents=True, exist_ok=True)
            _plain(home, name.rsplit('/', 1)[0] if '/' in name else '')
            try:
                os.link(incoming/name, target)
            except FileExistsError:
                _load(home, name, seals[name])
    return dict(study=report['study'], versions=report['versions'], manifest_sha256=expected,
                added=added, reused=reused)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Exchange head data and results without raw games.')
    actions = parser.add_subparsers(dest='action', required=True)
    out = actions.add_parser('export')
    out.add_argument('study', type=Path, help='folder with protocol.json.gz')
    out.add_argument('bundle', type=Path)
    out.add_argument('--kind', required=True, choices=KINDS)
    out.add_argument('--heads', required=True, nargs='+', choices=HEADS)
    back = actions.add_parser('import')
    back.add_argument('bundle', type=Path)
    back.add_argument('study', type=Path, help='folder with protocol.json.gz and the data sets')
    back.add_argument('--manifest-sha256', required=True)
    for p in (out, back):
        for key in ('bot', 'sim', 'torch'):
            p.add_argument('--'+key, required=p is out)
    args = parser.parse_args(argv)
    versions = {k: v for k in ('bot', 'sim', 'torch') if (v := getattr(args, k)) is not None}
    try:
        if args.action == 'export':
            result = export(args.study, args.bundle, kind=args.kind, heads=args.heads, versions=versions)
        else:
            result = import_heads(args.bundle, args.study, expected=args.manifest_sha256, versions=versions)
    except (ValueError, OSError, EOFError, zlib.error) as e:
        raise SystemExit(f'{args.action} refused: {e}') from e
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
