"""Carry the formal open study to a GPU machine together with everything its fit gate reads.

    python -m tools.loop_open_transfer export   STUDY NEW_FOLDER --collection DIR --profile DIR --heads clone value
    python -m tools.loop_open_transfer restore  FOLDER NEW_PLACE --seal SHA256
    python -m tools.loop_open_transfer check    PLACE --engine DIR [--heads clone value]
    python -m tools.loop_open_transfer rehearse STUDY NEW_FOLDER --collection DIR [--profile DIR --engine DIR]
    python -m tools.loop_open_transfer save     STUDY NEW_TAR --heads value
    python -m tools.loop_open_transfer load     TAR STUDY --manifest-sha256 SHA256

The `heads-in` bundle of tools/loop_handoff.py holds data sets only, so the gate of the formal study
(training/open_data/gate.py) could not judge again on the other side. An export of this tool holds the
frozen study with its registration, every recorded game and replay proof, every frozen diagnostic cell,
the referee's collection and the rule profile. training.loop.transfer packs and checks each study.

Nothing in a bundle is a permission. The verdict of the sender is kept as a digest to compare with. Restore
and check judge all files again with the same code and refuse any difference. Admission records stay behind,
and so do models, later stages and sealed games. A fit needs `tools.loop_open_study fit`, which judges once more.

A study that no committed sheet composes, such as the public QA studies, travels as `qa`. It is
compared in the same way and never admits a head.

save and load move the epochs of an unfinished fit, each with its own optimizer state. Finished heads
return with `tools/loop_handoff.py`. No command here plays, collects, fits or connects to anything.
"""
from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import zlib

from training.loop import archive, pool, transfer
from training.loop.protocol import digest, encode, fingerprint, load, require, save
from training.loop.study import PILOT
from training.open_data import gate, sheet as sheets
from training.referee_data import collection, joint, package

PROJECT = Path(__file__).resolve().parents[1]
SCHEMA, INDEX = 'ab.loop.open-transfer.v1', 'handoff.json'
FORMAL, QA, EPOCHS = 'open-formal', 'open-qa', 'open-epochs'
SOURCES = ('training', 'tools', 'experiments/learning')     # all that a verdict or a fit executes or compares with
SEALED = 'open/sealed-schedule.json'
PACKAGE = (package.MANIFEST, *package.FILES.values())
# Files that the archive format of transfer cannot name. They travel as sealed pieces inside the study's bundle.
CARRIED = (SEALED, 'profile/match.rules.json', 'profile/combined.json', *(
    f'collection/{n}' for n in (*sorted(collection.MEMBERS-{'package'}), collection.SEALED_PLAN)),
    *(f'collection/package/{n}' for n in PACKAGE))
PIECE = 4 << 20
HEX = '[0-9a-f]{64}'
TAKEN = re.compile(
    rf'(?:protocol|pilot/order|pilot/replayed(?:-forks)?/{HEX}|open/(?:selection|registration)'
    rf'|reference/(?:train|dev|calibration)/(?:schedule|results|counts'
    rf'|games/{HEX}/(?:summary|recording|evidence|failed-{HEX})|datasets/(?:clone|value|q)/(?:index|{HEX})))\.json\.gz')
# Made by a fit, or true for one machine only. A later test or sealed stage is not listed and stops the export.
LEFT = re.compile(r'open/(?:admission-[0-9a-f]{16}\.json\.gz|sealed-schedule\.json)|imitation\.json\.gz|(?:heads|policy)/.+')
# Reasons that mean missing, damaged or foreign evidence. All others are limits of a head, which only hold that head.
BROKEN = frozenset((
    'unproved-parents', 'no-collection-proof', 'other-sealed-schedule', 'no-supporting-diagnosis', 'repeated-games',
    'reference', 'collection', 'not-recorded', 'forecast-incomplete', 'forecast-invalid'))
LOCAL = re.compile(r'(?<![\w.])/(?:home|Users|root|mnt|media|tmp|var|content)/|\b[A-Za-z]:[\\/]|\\\\\w')
KEYS = {'schema', 'kind', 'study', 'folder', 'code', 'engine', 'profile', 'registration', 'heads', 'verdict', 'parts',
        'carried'}
DAMAGE = (ValueError, OSError, EOFError, KeyError, TypeError, zlib.error)


def _sibling(name):
    # AOE2_sim has its own tools package. Load this repository's file by its path.
    spec = spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


handoff = _sibling('loop_handoff')


# --- who made it ---

def commit():
    """The commit of this checkout, whose sources have to be exactly the committed ones."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}

    def git(*args):
        return subprocess.check_output(['git', '-C', str(PROJECT), *args], env=env, text=True).strip()
    require(not git('status', '--porcelain', '--untracked-files=all', '--', *SOURCES),
            f'uncommitted changes in {", ".join(SOURCES)}, the other machine could not get this code')
    return git('rev-parse', 'HEAD')


def sources():
    return {k: pool._tree(PROJECT/k) for k in SOURCES}


def _same_code(index):
    other = [k for k, v in sources().items() if index['code'].get(k) != v]
    require(not other, f'this checkout differs in {", ".join(other)}, use commit {index["code"]["commit"]}')


# --- what the gate says ---

def _kind(plan):
    """(FORMAL, its sheet) or (QA, None). A plan that only resembles a formal study is an error."""
    found = sheets.claim(plan)
    return (FORMAL, found[0]) if found else (QA, None)


def judge(home, folder):
    """The real verdict on these files, without any path in it. Reads only."""
    plan = archive.read(home/'protocol.json.gz')['plan']
    kind, sheet = _kind(plan)
    tool = gate._tool()
    if kind == FORMAL:
        found = tool.quality(sheet, home.parent, folder)
        found.pop('home')
        heads = found['admission']['heads']
        return dict(kind=kind, heads=heads, rejected=found['rejected_proofs'], report=found)
    shared, support = joint.report(home, folder), tool.pilot.support.report(home)
    report = dict(joint=shared, support=support)
    if plan.get('purpose') == PILOT:
        report['pilot'] = tool.pilot.report(home)
    heads = {k: dict(admitted=False, reasons=sorted({'qa-study-never-fits', *v['reasons'], *(
        {f'forecast-{support["heads"][k]["status"]}'} if k in support['heads'] else ())}))
        for k, v in shared['fits'].items()}
    rejected = [g for g in report.get('pilot', {}).get('games', ()) if g.get('rejected_proofs')]
    return dict(kind=kind, heads=heads, rejected=rejected, report=report)


def _complete(found):
    """Refuse missing or damaged evidence. A held head alone is no reason."""
    bad = sorted({r for h in found['heads'].values() for r in h['reasons'] if r.split('/')[0] in BROKEN})
    require(not bad and not found['rejected'], 'the evidence is not complete: '+', '.join(bad or ['rejected proofs']))


def _asked(found, heads):
    held = {k: found['heads'][k]['reasons'] for k in heads if not found['heads'][k]['admitted']}
    require(not held, 'held: '+'; '.join(f'{k}: {", ".join(v)}' for k, v in held.items()))


def _registration(home, sheet):
    """Identities of what was fixed before the first formal game."""
    tool = gate._tool()
    record = tool.registered(sheet, home)
    return dict(sheet=record['sheet'], name=sheet['name'], cell=record['cell'], mode=record['mode'],
                selection=record['selection'], sealed=record['sealed'], registration=digest(record),
                diagnosis=digest(tool.diagnosed(sheet, home.parent)))


# --- export ---

def _names(home):
    """Every file that belongs to the open evidence, or an error naming the first one that is not known."""
    out = []
    for folder, folders, files in os.walk(home):
        for name in (*folders, *files):
            path = Path(folder)/name
            require(not path.is_symlink(), f'a link inside the study: {path}')
        for name in files:
            found = (Path(folder)/name).relative_to(home).as_posix()
            if TAKEN.fullmatch(found):
                out.append(found)
            else:
                require(LEFT.fullmatch(found), f'unfinished, foreign or sealed file, nothing was exported: {found}')
    for name in out:
        # Only shards are named after their content. Proofs and failures have other digests as names.
        key = name.rsplit('/', 1)[-1].removesuffix('.json.gz')
        try:
            record = archive.read(home/name, key if '/datasets/' in name and fingerprint(key) else None)
        except DAMAGE as e:
            raise ValueError(f'damaged file, nothing was exported: {name}: {e}') from e
        require(not key.startswith('failed-') or not LOCAL.search(str(record['reason'])),
                f'a failure record names a path of this machine, nothing was exported: {name}')
    return sorted(out)


def _pieces(folder, files):
    """Store plain files as sealed pieces of bounded size. Returns their sizes and digests."""
    listed, n = {}, 0
    for name, path in files.items():
        whole, size = sha256(), 0
        transfer._plain(path, stat.S_ISREG)
        with Path(path).open('rb') as f:
            while (block := f.read(PIECE)) or not size:
                require(block, f'empty file: {name}')
                archive.write(folder/f'{n:06}.json.gz', dict(path=name, data=b64encode(block).decode()))
                whole.update(block)
                size, n = size+len(block), n+1
        listed[name] = dict(size=size, sha256=whole.hexdigest())
    return listed


def _pack(home, bundle, versions, files=None):
    """One study with its opening reservations, linked beside the archive and packed by transfer."""
    protocol = archive.read(home/'protocol.json.gz')
    names = [f'{home.name}/{n}' for n in _names(home)]+handoff._openings(protocol)
    with TemporaryDirectory(dir=home.parent.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        for name in names:
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(handoff._plain(home.parent, name), target)
        carried = _pieces(stage/home.name/'carried', files) if files else {}
        made = transfer.pack(stage, home.name, bundle, versions)      # _names has opened every record
    return dict(file=bundle.name, folder=home.name, manifest=made['manifest_sha256'], count=made['count'],
                bytes=made['bytes']), carried


def _collected(folder, tmp):
    """The files of a collection. Its request gets the same recordings without the place they were read from."""
    names = {p.relative_to(folder).as_posix() for p in folder.rglob('*') if not p.is_dir()}
    plain = {n.removeprefix('collection/') for n in CARRIED if n.startswith('collection/')}
    require(plain-{collection.SEALED_PLAN} <= names <= plain, 'unexpected or missing collection files')
    files = {f'collection/{n}': folder/n for n in sorted(names)}
    request = tmp/'request.json'
    request.write_bytes(encode(collection._portable(json.loads((folder/'request.json').read_bytes())))+b'\n')
    return files | {'collection/request.json': request}


def _roots(home, sheet, folder):
    """All that is read: the study, every frozen cell of its sheet, the reservations and the collection."""
    cells = [] if sheet is None else [h for h in gate._tool()._cells(sheet, home.parent).values() if h]
    return [home, *cells], [home, *cells, home.parent/'openings', folder]


def _room(place, need):
    free = shutil.disk_usage(place).free
    require(free > need*1.1, f'{place} has {free >> 20} MiB free, this needs about {int(need*1.1) >> 20} MiB')


def export(study, output, *, folder, profile=None, heads=(), rehearsal=False):
    """Write a new folder with one bundle per study and the index that names them all, or nothing."""
    home, output, folder = Path(study).resolve(), Path(output).absolute(), Path(folder).resolve()
    require(not os.path.lexists(output), 'the output already exists')
    require(not any(output.parent.resolve().is_relative_to(p) for p in (home.parent, folder)),
            'write the bundle outside the archive and the collection')
    protocol = archive.read(home/'protocol.json.gz')
    kind, sheet = _kind(protocol['plan'])
    require(protocol['plan'].get('engine'), 'the study names no engine, use tools/loop_handoff.py for older studies')
    require(kind == QA or home.parent.name == transfer.ROOT and profile is not None,
            f'a formal study lies in {transfer.ROOT} and needs its --profile')
    code = dict(sources(), commit=commit())
    homes, roots = _roots(home, sheet, folder)
    before = gate._stamp(roots)
    found = judge(home, folder)
    _complete(found)
    require(kind == QA and not heads or rehearsal or heads and kind == FORMAL,
            'name the heads to fit' if kind == FORMAL else 'a qa study never fits, so it takes no heads')
    _asked(found, heads)
    output.parent.mkdir(parents=True, exist_ok=True)
    _room(output.parent, sum(size for _, size, *_ in before))
    versions = dict(bot=code['commit'], sim=protocol['plan']['engine']['revision'], torch='none', kind=kind)
    pending = Path(mkdtemp(dir=output.parent, prefix='.export-'))
    try:
        with TemporaryDirectory(dir=output.parent, prefix='.export-') as tmp:
            files = _collected(folder, Path(tmp))
            if kind == FORMAL:
                files[SEALED] = home/SEALED
            if profile is not None:
                files |= {f'profile/{n}': Path(profile).resolve()/n for n in ('match.rules.json', 'combined.json')}
                _check_profile(protocol, *(files[f'profile/{n}'] for n in ('match.rules.json', 'combined.json')))
            first, carried = _pack(home, pending/'study.tar', versions, files)
        parts = [first, *(_pack(h, pending/f'cell-{i}.tar', versions)[0] for i, h in enumerate(homes[1:], 1))]
        index = dict(schema=SCHEMA, kind=kind, study=digest(protocol), folder=home.name, code=code,
                     engine=protocol['plan']['engine'], profile=protocol['profile'],
                     registration=sheet and _registration(home, sheet), heads=sorted(heads), verdict=digest(found),
                     parts=parts, carried=carried)
        require(gate._stamp(roots) == before, 'the study changed while it was packed')
        seal = save(pending/INDEX, index)
        os.rename(pending, output)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return dict(status='exported', kind=kind, study=index['study'], output=str(output), seal=seal, heads=index['heads'],
                admitted=[k for k, v in found['heads'].items() if v['admitted']], commit=code['commit'],
                engine=versions['sim'], parts=len(parts), files=sum(p['count'] for p in parts),
                bytes=sum(p.stat().st_size for p in output.iterdir()))


def _check_profile(protocol, rules, book):
    """The files a study was built from. An opening book may have been extended by the plan, see Study."""
    require(digest(json.loads(rules.read_bytes())) == digest(protocol['rules']), 'the profile has other rules')
    require('opening' in protocol['plan'] or digest(json.loads(book.read_bytes())) == digest(protocol['book']),
            'the profile has another opening book')


# --- restore and check ---

def _index(folder, seal):
    require(fingerprint(seal), 'need the seal that export printed')
    index = load(Path(folder)/INDEX, seal)
    require(set(index) == KEYS and index['schema'] == SCHEMA and index['kind'] in (FORMAL, QA)
            and set(index['carried']) <= set(CARRIED) and index['parts']
            and index['parts'][0]['folder'] == index['folder'], 'unknown handoff')
    names = [p['file'] for p in index['parts']]
    require(names == ['study.tar', *(f'cell-{i}.tar' for i in range(1, len(names)))], 'unknown bundle names')
    return index


def _unpack(source, target, listed):
    """Put the pieces back together. Only the names of CARRIED can be written."""
    done, last = {}, None
    for path in sorted(source.iterdir()):
        piece = archive.read(path)
        name = piece['path']
        require(name in listed and name in CARRIED, 'a carried file that the index does not list')
        require(name not in done or name == last, 'pieces out of order')
        data, last = b64decode(piece['data'], validate=True), name
        out = target[name]
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('ab' if name in done else 'xb') as f:
            f.write(data)
        whole, size = done.get(name, (sha256(), 0))
        whole.update(data)
        done[name] = whole, size+len(data)
    require({n: dict(size=s, sha256=h.hexdigest()) for n, (h, s) in done.items()} == listed,
            'carried files are missing or damaged')
    shutil.rmtree(source)


def _places(place, index):
    home = place/'data'/'training'/transfer.ROOT/index['folder']
    return home, {n: (home if n == SEALED else place)/n for n in index['carried']}


def _compare(place, index):
    """Judge everything again and hold the result against the one of the sender."""
    home, _ = _places(place, index)
    protocol = archive.read(home/'protocol.json.gz')
    kind, sheet = _kind(protocol['plan'])
    require((kind, digest(protocol), protocol['plan']['engine'], protocol['profile'])
            == tuple(index[k] for k in ('kind', 'study', 'engine', 'profile')), 'another study than the index names')
    require((sheet and _registration(home, sheet)) == index['registration'], 'registered for something else')
    found = judge(home, place/'collection')
    _complete(found)
    require(digest(found) == index['verdict'], 'the evidence here leads to another verdict than at the sender')
    return found


def restore(folder, place, *, seal):
    """Unpack below a new place, judge it there and publish it, or leave nothing."""
    folder, place = Path(folder), Path(place).absolute()
    require(not os.path.lexists(place), 'restore needs a new place')
    index = _index(folder, seal)
    names = {n for p in index['parts'] for n in (p['file'], p['file']+'.manifest.json')} | {INDEX}
    require({p.name for p in folder.iterdir()} == names, 'missing or additional files beside the index')
    _same_code(index)
    place.parent.mkdir(parents=True, exist_ok=True)
    _room(place.parent, sum(p.stat().st_size for p in folder.iterdir()))
    versions = dict(bot=index['code']['commit'], sim=index['engine']['revision'], kind=index['kind'])
    pending = Path(mkdtemp(dir=place.parent, prefix='.restore-open-'))
    try:
        home, target = _places(pending, index)
        for i, part in enumerate(index['parts']):
            root = home.parent if i == 0 else pending/f'part-{i}'/transfer.ROOT
            made = transfer.restore(folder/part['file'], root, expected=part['manifest'], versions=versions)
            require(all(made[k] == part[k] for k in ('folder', 'count', 'bytes')), f'{part["file"]} is another part')
            if i:
                os.rename(root/part['folder'], home.parent/part['folder'])
                for path in (root/'openings').iterdir():
                    require(not (home.parent/'openings'/path.name).exists(), 'two studies claim one opening')
                    os.rename(path, home.parent/'openings'/path.name)
                shutil.rmtree(root.parent)
        _unpack(home/'carried', target, index['carried'])
        found = _compare(pending, index)
        shutil.copyfile(folder/INDEX, pending/INDEX)
        require(not os.path.lexists(place), 'the place appeared while restoring')
        os.rename(pending, place)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return dict(_summary(index, found), status='restored', place=str(place))


def _summary(index, found):
    heads = found['heads']
    return dict(kind=index['kind'], study=index['study'], folder=index['folder'], commit=index['code']['commit'],
                engine=index['engine']['revision'], asked=index['heads'], heads=heads,
                admitted=[k for k in handoff.HEADS if heads[k]['admitted']], same_verdict=True)


def check(place, engine=None, *, heads=()):
    """Everything a fit here will ask, without starting it. engine is the clean clone of the simulator."""
    place = Path(place).resolve()
    index = _index(place, json.loads((place/INDEX).read_bytes())['sha256'])
    _same_code(index)
    found, (home, _) = _compare(place, index), _places(place, index)
    heads, plan = list(heads) or index['heads'], archive.read(home/'protocol.json.gz')['plan']
    if engine is not None:
        require((place/'profile').is_dir(), 'this handoff holds no profile to build the study from')
        # The very study is built again on the pinned engine, and the gate of the execution layer is asked.
        reference = gate._tool().pilot.reference
        reference.prepare(home, 'train', plan=plan, engine=engine, profile=place/'profile')._permit('reference')
    ready = index['kind'] == FORMAL and engine is not None and heads and all(found['heads'][k]['admitted'] for k in heads)
    from training.referee_value.study import load_plan
    return dict(_summary(index, found), status='READY' if ready else 'HELD', asked=heads,
                engine_checked=engine is not None, home=str(home), collection=str(place/'collection'), profile=str(place/'profile'), data_root=str(place/'data'),
                learner={k: plan['learner'][k] for k in ('device', 'batch', 'width')},
                # The referee has its own registered device, gate and command. Nothing here may change them.
                referee=dict(found['heads']['referee'], device=load_plan()['device'], command='tools/referee_value.py'))


# --- rehearsal ---

def _refusals(sent, place, index, seal):
    """Each damage has to be refused and must leave nothing. Whole bundles are linked, never changed."""
    out, tries = {}, place.with_name('refused')
    small = min(index['parts'], key=lambda p: (sent/p['file']).stat().st_size)['file']

    def attempt(name, change=lambda folder: None, key=seal):
        copy = tries/name
        copy.mkdir(parents=True)
        for path in sent.iterdir():
            os.link(path, copy/path.name)
        change(copy)
        try:
            restore(copy, tries/'place', seal=key)
        except DAMAGE as e:
            out[name] = str(e)[:200]
        require(name in out and not any(p.name.startswith('.restore') or p.name == 'place' for p in tries.iterdir()),
                f'not refused cleanly: {name}')

    def cut(folder):
        (folder/small).unlink()
        shutil.copyfile(sent/small, folder/small)
        os.truncate(folder/small, (sent/small).stat().st_size//2)
    attempt('other-seal', key='0'*64)
    attempt('missing-manifest', lambda f: (f/(small+'.manifest.json')).unlink())
    attempt('additional-file', lambda f: (f/'receipt.json').write_text('{"admitted": true}'))
    attempt('truncated-bundle', cut)
    shutil.rmtree(tries)
    home, _ = _places(place, index)
    game = next((home/'reference'/'dev'/'games').iterdir())
    kept = place.with_name('kept-game')
    os.rename(game, kept)
    try:
        check(place)
    except DAMAGE as e:
        out['missing-game'] = str(e)[:200]
    finally:
        os.rename(kept, game)
    require('missing-game' in out, 'a missing game was not noticed')
    return out


def rehearse(study, output, *, folder, profile=None, engine=None):
    """The whole way into a clean directory and back to the same verdict. The sources keep every byte."""
    home, output, folder = Path(study).resolve(), Path(output).absolute(), Path(folder).resolve()
    require(not os.path.lexists(output), 'the output already exists')
    require(not any(output.parent.resolve().is_relative_to(p) for p in (home.parent, folder)),
            'rehearse outside the sources')
    roots = _roots(home, _kind(archive.read(home/'protocol.json.gz')['plan'])[1], folder)[1]
    before = gate._stamp(roots)
    output.mkdir(parents=True)
    sent = export(home, output/'sent', folder=folder, profile=profile, rehearsal=True)
    index = _index(output/'sent', sent['seal'])
    moved = restore(output/'sent', output/'moved', seal=sent['seal'])
    found, there = check(output/'moved', engine), gate._stamp([output/'moved'])
    refused = _refusals(output/'sent', output/'moved', index, sent['seal'])
    require(gate._stamp([output/'moved']) == there, 'the restored place changed')
    require(gate._stamp(roots) == before, 'the sources changed')
    report = dict(status='PASSED', kind=index['kind'], study=index['study'], verdict=index['verdict'], heads=found['heads'],
                  admitted=found['admitted'], engine_checked=found['engine_checked'], refused=refused, sources_unchanged=True,
                  same_verdict=moved['same_verdict'] and found['same_verdict'], commit=sent['commit'],
                  parts=sent['parts'], files=sent['files'], bytes=sent['bytes'],
                  note='shows that the evidence moves whole. It admits nothing and starts nothing')
    save(output/'report.json', report)
    return report


# --- epochs of an unfinished fit ---

def _epochs(home, protocol, source, task):
    """(names, torch) of all epochs of one head. source holds the data they were fitted on."""
    folder = handoff._plain(home, f'heads/{task}')
    names = sorted(p.name for p in folder.iterdir() if p.name.startswith('epoch-'))
    require(names and names == [f'epoch-{i:06}.json.gz' for i in range(1, len(names)+1)], f'missing epochs: {task}')
    learner = protocol['plan']['learner']
    settings = {k: v for k, v in learner.items() if k != 'tasks'} | learner['tasks'][task]
    data, builds = digest(handoff._index(source, protocol, 'train', task)), set()
    for i, name in enumerate(names, 1):
        state = handoff._load(home, f'heads/{task}/{name}')
        plan = state['plan']
        require(plan['phase'] == task and plan['data'] == data
                and all(plan['settings'].get(k) == v for k, v in settings.items()), f'epochs of another fit: {task}')
        require(state['epoch'] == len(state['curve']) == i and i <= settings['epochs'] and state['optimizer']
                and state['finished'] == (i == settings['epochs']), f'not a state to continue from: {task}/{name}')
        builds.add(plan['torch'])
    require(len(builds) == 1, f'epochs of several torch builds: {task}')
    return [f'heads/{task}/{n}' for n in names], builds.pop()


def save_epochs(study, bundle, *, heads):
    """Pack every epoch so far. Run it between fits, a running fit may add one meanwhile."""
    home, protocol = handoff._open(study)
    heads, root = handoff._choice(heads), home.parent
    require(not Path(bundle).absolute().parent.resolve().is_relative_to(root.resolve()),
            'write the bundle outside the archive')
    found = {k: _epochs(home, protocol, home, k) for k in heads}
    builds = {torch for _, torch in found.values()}
    require(len(builds) == 1, 'the heads were fitted with several torch builds, save them one by one')
    names = [f'{home.name}/{n}' for n in (handoff.PROTOCOL, *(n for f, _ in found.values() for n in f))]
    with TemporaryDirectory(dir=root.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        for name in names+handoff._openings(protocol):
            target = stage/name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(handoff._plain(root, name), target)
        made = transfer.pack(stage, home.name, bundle, dict(
            bot=commit(), sim=protocol['plan']['engine']['revision'], torch=builds.pop(), kind=EPOCHS,
            heads=','.join(heads)), records=True)
    return dict(made, epochs={k: len(f) for k, (f, _) in found.items()})


def load_epochs(bundle, study, *, expected):
    """Add saved epochs to the study that holds their data. The ordinary fit then continues after the last one."""
    home, protocol = handoff._open(study)
    require(fingerprint(expected), 'need the manifest digest that save printed')
    with TemporaryDirectory(dir=home.parent.parent, prefix='.handoff-') as tmp:
        stage = Path(tmp)/transfer.ROOT
        made = transfer.restore(bundle, stage, records=True, expected=expected, versions=dict(kind=EPOCHS))
        require((made['folder'], made['study']) == (home.name, digest(protocol)), 'epochs of another study')
        incoming, heads = stage/home.name, handoff._choice(made['versions']['heads'].split(','))
        found = {k: _epochs(incoming, protocol, home, k) for k in heads}
        require({t for _, t in found.values()} == {made['versions']['torch']}, 'epochs of another torch build')
        wanted = {n for f, _ in found.values() for n in f}
        require({p.relative_to(incoming).as_posix() for p in incoming.rglob('*') if p.is_file()}
                == wanted | {handoff.PROTOCOL}, 'files outside the declared epochs')
        for task in heads:      # nothing is written before every local file has been compared
            folder = home/'heads'/task
            if os.path.lexists(folder):
                handoff._plain(home, f'heads/{task}')
                other = {f'heads/{task}/{p.name}' for p in folder.iterdir()}-wanted
                require(not other, f'the local head is further or another one: {sorted(other)[:3]}')
        for name in sorted(n for n in wanted if os.path.lexists(home/n)):
            handoff._load(home, name, digest(archive.read(incoming/name)))
        added = []
        for name in sorted(wanted):     # in order, so an interruption leaves a state to continue from
            target = home/name
            target.parent.mkdir(parents=True, exist_ok=True)
            handoff._plain(home, name.rsplit('/', 1)[0])
            if not os.path.lexists(target):
                os.link(incoming/name, target)
                added.append(name)
    return dict(study=made['study'], torch=made['versions']['torch'], added=added,
                epochs={k: len(f) for k, (f, _) in found.items()})


def arguments(argv):
    parser = argparse.ArgumentParser(prog='python -m tools.loop_open_transfer', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('export', 'rehearse'):
        p = actions.add_parser(name)
        p.add_argument('study', type=Path, help='folder with protocol.json.gz')
        p.add_argument('output', type=Path, help='new folder')
        p.add_argument('--collection', type=Path, required=True, help='the referee data collected from this study')
        p.add_argument('--profile', type=Path, help='folder with match.rules.json and combined.json')
        if name == 'export':
            p.add_argument('--heads', nargs='+', choices=handoff.HEADS, default=[])
        else:
            p.add_argument('--engine', type=Path, help='clean AOE2_sim clone, also builds the study there')
    p = actions.add_parser('restore')
    p.add_argument('folder', type=Path)
    p.add_argument('place', type=Path, help='new folder')
    p.add_argument('--seal', required=True)
    p = actions.add_parser('check')
    p.add_argument('place', type=Path)
    p.add_argument('--engine', type=Path)
    p.add_argument('--heads', nargs='+', choices=handoff.HEADS, default=[])
    p = actions.add_parser('save')
    p.add_argument('study', type=Path)
    p.add_argument('bundle', type=Path)
    p.add_argument('--heads', nargs='+', choices=handoff.HEADS, required=True)
    p = actions.add_parser('load')
    p.add_argument('bundle', type=Path)
    p.add_argument('study', type=Path)
    p.add_argument('--manifest-sha256', required=True)
    return parser.parse_args(argv)


def main(argv=None):
    a = arguments(argv)
    try:
        if a.action == 'export':
            out = export(a.study, a.output, folder=a.collection, profile=a.profile, heads=a.heads)
        elif a.action == 'rehearse':
            out = rehearse(a.study, a.output, folder=a.collection, profile=a.profile, engine=a.engine)
        elif a.action == 'restore':
            out = restore(a.folder, a.place, seal=a.seal)
        elif a.action == 'check':
            out = check(a.place, a.engine, heads=a.heads)
        elif a.action == 'save':
            out = save_epochs(a.study, a.bundle, heads=a.heads)
        else:
            out = load_epochs(a.bundle, a.study, expected=a.manifest_sha256)
    except DAMAGE as e:
        raise SystemExit(f'{a.action} refused: {type(e).__name__}: {e}') from e
    print(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2))
    return 3 if a.action == 'check' and out['status'] != 'READY' else 0


if __name__ == '__main__':
    sys.exit(main())
