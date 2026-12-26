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
and check judge all files again with the same code and refuse any difference. Before a byte is unpacked, every
folder and file name has to be one that this very study can have. Admission records stay behind,
and so do models, later stages and sealed games. A fit needs `tools.loop_open_study fit`, which judges once more.

A study that no committed sheet composes, such as the public QA studies, travels as `qa`. It is
compared in the same way and never admits a head.

save and load move the epochs of an unfinished fit, each with its own optimizer state. Finished heads
return with `tools/loop_handoff.py`. No command here plays, collects, fits or connects to anything.
"""
from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
from contextlib import suppress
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
import tarfile
from tempfile import TemporaryDirectory, mkdtemp
from types import SimpleNamespace
import zlib

from training.loop import archive, engines, games, pool, transfer
from training.loop.protocol import digest, encode, fingerprint, load, require, save
from training.loop.splits import partition
from training.loop.study import PILOT, assignments
from training.open_data import gate, migration, sheet as sheets
from training.referee_data import collection, joint, package

PROJECT = Path(__file__).resolve().parents[1]
SCHEMA, INDEX = 'ab.loop.open-transfer.v1', 'handoff.json'
FORMAL, QA, EPOCHS = 'open-formal', 'open-qa', 'open-epochs'
SOURCES = ('training', 'tools', 'experiments/learning')     # all that a verdict or a fit executes or compares with
SEALED = 'open/sealed-schedule.json'
PACKAGE = (package.MANIFEST, *package.FILES.values())
# Files that the archive format of transfer cannot name. They travel as sealed pieces inside the study's bundle.
PROFILE = ('profile/match.rules.json', 'profile/combined.json')      # its rules first, then its opening book
CARRIED = (SEALED, *PROFILE, *(
    f'collection/{n}' for n in (*sorted(collection.MEMBERS-{'package'}), collection.SEALED_PLAN)),
    *(f'collection/package/{n}' for n in PACKAGE))
PIECE = 4 << 20
_PLANNED = {}        # by the digest of the protocol, which decides all of it
HEX = '[0-9a-f]{64}'
TAKEN = re.compile(
    rf'(?:protocol|pilot/order|pilot/replayed(?:-forks)?/{HEX}|open/(?:selection|registration)'
    rf'|reference/(?:train|dev|calibration)/(?:schedule|results|counts'
    rf'|games/{HEX}/(?:summary|recording|evidence|failed-{HEX}))'
    rf'|reference/(?:(?:train|dev)/datasets/(?:clone|value|q)|calibration/datasets/value)/(?:index|{HEX}))\.json\.gz')
# Made by a fit, or true for one machine only. A later test or sealed stage is not listed and stops the export.
LEFT = re.compile(r'open/(?:admission-[0-9a-f]{16}\.json\.gz|sealed-schedule\.json)|imitation\.json\.gz|(?:heads|policy)/.+')
# Reasons that mean missing, damaged or foreign evidence. All others are limits of a head, which only hold that head.
BROKEN = frozenset((
    'unproved-parents', 'no-collection-proof', 'other-sealed-schedule', 'no-supporting-diagnosis', 'repeated-games',
    'reference', 'collection', 'not-recorded', 'forecast-incomplete', 'forecast-invalid'))
# A failure keeps the text of an exception. No list of folders can prove that such a text names no place of a machine.
# So only errors of the program itself pass, in plain words: no slash, no file, host or user@host, no drive or port.
PROGRAM = frozenset((
    'ArithmeticError', 'AssertionError', 'AttributeError', 'IndexError', 'KeyError', 'LookupError', 'MemoryError',
    'NotImplementedError', 'OverflowError', 'RecursionError', 'RuntimeError', 'TypeError', 'ValueError', 'ZeroDivisionError'))
WORDS = re.compile(r"""(?!.*\d\.\d+\.)(?:[A-Za-z0-9 ,;'"()\[\]{}=+<>!?#*_-]|:(?= |$)|\.(?=[ \d'")\]]|$)){0,512}""")
KEYS = {'schema', 'kind', 'study', 'folder', 'code', 'engine', 'profile', 'registration', 'heads', 'verdict', 'parts',
        'carried'}
PART = {'file', 'folder', 'manifest', 'count', 'bytes'}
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

def _reservations(protocol):
    """{name: record} exactly as Experiment.freeze wrote them, from nothing but the frozen protocol."""
    plan, study, out = protocol['plan'], digest(protocol), {}
    require(digest(protocol['openings']) == digest(assignments(plan)), 'openings differ from the frozen plan')
    for seed in (s for group in protocol['openings'].values() for s in group):
        split = partition(games.family(seed), plan['salt'])
        out[f'openings/{seed}.json.gz'] = dict(seed=seed, split=split, test_owner=study if split == 'test' else None)
    return out


def _reserved(base, wanted):
    """The files say what the protocol says. A reservation moved to another partition would free a holdout."""
    for name, record in wanted.items():
        try:
            found = archive.read(handoff._plain(base, name))
        except DAMAGE as e:
            raise ValueError(f'missing or damaged opening reservation: {name}: {e}') from e
        require(digest(found) == digest(record), f'an opening reservation differs from the frozen study: {name}')


def _known(folder, protocol, formal):
    """All that a study of this protocol can have: its reservations, its games and one proof of each kind per game."""
    key = digest(protocol)
    if key not in _PLANNED:         # each name of a game takes a digest of the whole rules
        frozen = collection.Frozen(protocol)
        planned = {f'reference/{p["split"]}/games/{p["key"]}': job for p, job in frozen.planned()}
        _PLANNED[key] = dict(name=frozen.name, openings=_reservations(protocol), games=planned, pool=frozen.pool,
                             proofs={digest(job) for job in planned.values()})
    require(folder == _PLANNED[key]['name'], 'folder of another study')
    return SimpleNamespace(formal=formal, **_PLANNED[key])


def _belongs(name, known):
    if not isinstance(name, str) or not TAKEN.fullmatch(name):
        return False
    folder, file = name.rsplit('/', 1) if '/' in name else ('', name)
    if '/games/' in name:
        return folder in known.games
    if name.startswith('pilot/replayed'):
        return file.removesuffix('.json.gz') in known.proofs
    return known.formal or folder != 'open'


def _harmless(record, key, job, pool):
    """Whether a failure says nothing but what the frozen plan and plain words of the program say."""
    return (isinstance(record, dict) and set(record) == {'job', 'pool', 'error', 'reason'} and digest(record) == key
            and digest(record['job']) == digest(job) and record['pool'] == pool and record['error'] in PROGRAM
            and isinstance(record['reason'], str) and WORDS.fullmatch(record['reason']) is not None)


def _names(home, known):
    """Every file that belongs to the open evidence, or an error naming the first one that is not known."""
    out = []
    for folder, folders, files in os.walk(home):
        for name in (*folders, *files):
            path = Path(folder)/name
            require(not path.is_symlink(), f'a link inside the study: {path}')
        for name in files:
            found = (Path(folder)/name).relative_to(home).as_posix()
            if _belongs(found, known):
                out.append(found)
            else:
                require(LEFT.fullmatch(found), f'unfinished, foreign or sealed file: {found}')
    listed = {}
    for name in sorted(out, key=lambda n: not n.endswith('/index.json.gz')):        # each index before its shards
        # Only shards are named after their content. Proofs and failures have other digests as names.
        folder, key = name.rsplit('/', 1) if '/' in name else ('', name)
        key = key.removesuffix('.json.gz')
        try:
            record = archive.read(home/name, key if '/datasets/' in name and fingerprint(key) else None)
        except DAMAGE as e:
            raise ValueError(f'damaged file: {name}: {e}') from e
        if key == 'index':
            listed[folder] = {c['key'] for c in record['chunks']}
        elif '/datasets/' in name:
            require(key in listed.get(folder, ()), f'a shard that no index lists: {name}')
        elif key.startswith('failed-'):
            require(_harmless(record, key.removeprefix('failed-'), known.games[folder], known.pool),
                    f'a failure record is not proven free of details of a machine: {name}')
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


def _pack(home, bundle, versions, files=None, *, formal=False):
    """One study with its opening reservations, linked beside the archive and packed by transfer."""
    known = _known(home.name, archive.read(home/'protocol.json.gz'), formal)
    _reserved(home.parent, known.openings)
    names = [f'{home.name}/{n}' for n in _names(home, known)]+sorted(known.openings)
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


def _profile(folder):
    """{name in a bundle: file} of the rule profile, or nothing without one."""
    return {} if folder is None else {n: Path(folder).resolve()/Path(n).name for n in PROFILE}


def _roots(home, sheet, folder, profile):
    """All that is read: the study, every frozen cell of its sheet, the reservations, the collection and the profile."""
    cells = [] if sheet is None else [h for h in gate._tool()._cells(sheet, home.parent).values() if h]
    return [home, *cells], [home, *cells, home.parent/'openings', folder, *_profile(profile).values()]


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
    homes, roots = _roots(home, sheet, folder, profile)
    before = gate._stamp(roots)
    if profile is not None:
        _check_profile(protocol, _profile(profile))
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
            first, carried = _pack(home, pending/'study.tar', versions, files | _profile(profile), formal=kind == FORMAL)
        parts = [first, *(_pack(h, pending/f'cell-{i}.tar', versions)[0] for i, h in enumerate(homes[1:], 1))]
        index = dict(schema=SCHEMA, kind=kind, study=digest(protocol), folder=home.name, code=code,
                     engine=protocol['plan']['engine'], profile=protocol['profile'],
                     registration=sheet and _registration(home, sheet), heads=sorted(heads), verdict=digest(found),
                     parts=parts, carried=carried)
        require(gate._stamp(roots) == before, 'the study changed while it was packed')
        seal = save(pending/INDEX, index)
        _roles(_index(pending, seal))       # what the other side will ask before it unpacks
        os.rename(pending, output)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return dict(status='exported', kind=kind, study=index['study'], output=str(output), seal=seal, heads=index['heads'],
                admitted=[k for k, v in found['heads'].items() if v['admitted']], commit=code['commit'],
                engine=versions['sim'], parts=len(parts), files=sum(p['count'] for p in parts),
                bytes=sum(p.stat().st_size for p in output.iterdir()))


def _check_profile(protocol, files):
    """All that Study asks of the files it is built from, without the simulator.

    A plan names its source files. With an `opening` it also extends the source book, and only the extended one is
    in the protocol. The same extension is made here, so the pair has to lead to exactly the frozen rules and book.
    """
    rules, book = (json.loads(files[n].read_bytes()) for n in PROFILE)
    plan, frozen = protocol['plan'], protocol['profile']
    require(digest(rules) == digest(protocol['rules']) and plan['profile']['rules'] == frozen['rules'],
            'the profile has other rules than the frozen study')
    other = 'the profile has another opening book than the frozen study'
    require(digest(book) == plan['profile']['book'], other)
    if 'opening' in plan:
        start = plan['opening']
        require(all(start[k] == plan['profile'][k] for k in ('rules', 'book')), 'the plan extends another profile than it names')
        book['start'].extend(start['add'])
        if 'safe_radius' in start:
            require(isinstance(book.get('landscape'), dict), 'the source book has no landscape to reserve ground in')
            book['landscape']['safe_radius'] = start['safe_radius']
    require(digest(book) == digest(protocol['book']) == frozen['book'], other)


# --- restore and check ---

def _index(folder, seal):
    """The index behind the seal. Every name in it becomes a path, so each one is checked before any use."""
    require(fingerprint(seal), 'need the seal that export printed')
    transfer._plain(Path(folder)/INDEX, stat.S_ISREG)
    index = load(Path(folder)/INDEX, seal)
    require(isinstance(index, dict) and set(index) == KEYS and index['schema'] == SCHEMA and index['kind'] in (FORMAL, QA)
            and isinstance(index['code'], dict) and set(index['code']) == {'commit', *SOURCES}
            and re.fullmatch('[0-9a-f]{40}', str(index['code']['commit']))
            and all(fingerprint(index[k]) for k in ('study', 'verdict')), 'unknown handoff')
    engines.settings(index['engine'])
    formal, heads, parts = index['kind'] == FORMAL, index['heads'], index['parts']
    require(isinstance(heads, list) and all(h in handoff.HEADS for h in heads) and heads == sorted(set(heads))
            and (formal or not heads) and isinstance(index['registration'], dict) == formal
            and (formal or index['registration'] is None), 'heads or registration do not fit this kind of study')
    require(isinstance(parts, list) and parts and all(
        isinstance(p, dict) and set(p) == PART and isinstance(p['folder'], str) and transfer.STUDY.fullmatch(p['folder'])
        and fingerprint(p['manifest']) and all(type(p[k]) is int and p[k] > 0 for k in ('count', 'bytes')) for p in parts),
        'a part without a plain study folder')
    require(len({p['folder'].lower() for p in parts}) == len(parts), 'one study folder named twice')
    require(index['folder'] == parts[0]['folder'] and index['folder'][-16:] == index['study'][:16],
            'the first part is not the study of this index')
    require([p['file'] for p in parts] == ['study.tar', *(f'cell-{i}.tar' for i in range(1, len(parts)))],
            'unknown bundle names')
    carried = index['carried']
    require(isinstance(carried, dict) and all(
        isinstance(v, dict) and set(v) == {'size', 'sha256'} and type(v['size']) is int and v['size'] > 0
        and fingerprint(v['sha256']) for v in carried.values()), 'invalid list of carried files')
    profile = set(PROFILE)
    need = {n for n in CARRIED if n.startswith('collection/')}-{f'collection/{collection.SEALED_PLAN}'} | (
        {SEALED, *profile} if formal else profile & set(carried) and profile)
    require(need <= set(carried) <= need | {f'collection/{collection.SEALED_PLAN}'},
            'the carried files are not those of such a handoff')
    return index


def _roles(index):
    """The first folder has to be the study of the named sheet and each other one a different cell of it, in order."""
    names = [p['folder'][:-17] for p in index['parts']]
    if index['kind'] == QA:
        require(len(names) == 1, 'a qa study travels alone')
        return
    found = [s for p in sorted(sheets.FOLDER.glob('open-study-*.json')) for s in [sheets.load(p)]
             if digest(s) == index['registration'].get('sheet')]
    require(found, 'registered for a sheet that is not committed here')
    cells = [c['name'] for c in found[0]['matrix']['cells']]
    require(names[0] == found[0]['formal']['name'] and names[1:] == [c for c in cells if c in names[1:]],
            'a study folder that this sheet does not name')


def _inspect(folder, index, versions):
    """Read all bundles without writing. Each may hold only what its own frozen protocol accounts for."""
    taken = set()
    for i, part in enumerate(index['parts']):
        bundle, name = folder/part['file'], part['folder']
        for path in (bundle, transfer._manifest_path(bundle)):
            transfer._plain(path, stat.S_ISREG)
        m, _ = transfer._load(bundle, part['manifest'], versions)
        require(m['versions'] == dict(versions, torch='none') and all(m[k] == part[k] for k in ('folder', 'count', 'bytes'))
                and m['study'][:16] == name[-16:] and (i or m['study'] == index['study']), f'{part["file"]} is another part')
        transfer._scan(bundle, m, records=False)
        with tarfile.open(bundle, mode='r:') as tar:
            known = _known(name, archive.read(tar.extractfile(f'{name}/protocol.json.gz')), index['kind'] == FORMAL and not i)
        pieces = 0 if i else sum(-(-v['size']//PIECE) for v in index['carried'].values())
        carried = {f'carried/{n:06}.json.gz' for n in range(pieces)}
        names = {f['path'] for f in m['files']}
        openings = {n for n in names if n.startswith('openings/')}
        own = {n.removeprefix(name+'/') for n in names-openings}
        strange = sorted(openings ^ set(known.openings))+sorted(carried-own)+sorted(
            n for n in own-carried if not _belongs(n, known))
        require(not strange, f'{part["file"]} holds or lacks a file against its frozen study: {strange[:1]}')
        require(taken.isdisjoint(openings), 'two studies claim one opening')
        taken |= openings


def _unpack(source, target, listed):
    """Put the pieces back together. Only the names of CARRIED can be written."""
    done, last = {}, None
    for path in sorted(source.iterdir()):
        piece = archive.read(path)
        require(isinstance(piece, dict) and set(piece) == {'path', 'data'}, 'not a piece of a carried file')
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
    # A fit is built from these files. The index only says which bytes were sent, not that they belong to the study.
    profile = place/'profile'
    there = {f'profile/{p.name}' for p in profile.iterdir()} if os.path.lexists(profile) else set()
    require(there == set(PROFILE) & set(index['carried']), 'missing or additional profile files')
    if there:
        _check_profile(protocol, _profile(profile))
    require((sheet and _registration(home, sheet)) == index['registration'], 'registered for something else')
    wanted = {}
    for part in index['parts']:
        wanted |= _reservations(archive.read(home.parent/part['folder']/'protocol.json.gz'))
    require({f'openings/{p.name}' for p in (home.parent/'openings').iterdir()} == set(wanted),
            'missing or additional opening reservations')
    _reserved(home.parent, wanted)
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
    _roles(index)
    versions = dict(bot=index['code']['commit'], sim=index['engine']['revision'], kind=index['kind'])
    _inspect(folder, index, versions)
    # Nothing was written so far. From here on every write is below pending.
    created = [p for p in place.parents if not p.exists()]
    pending = None
    try:
        place.parent.mkdir(parents=True, exist_ok=True)
        _room(place.parent, sum(p.stat().st_size for p in folder.iterdir()))
        pending = Path(mkdtemp(dir=place.parent, prefix='.restore-open-'))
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
        for i, part in enumerate(index['parts']):
            path = home.parent/part['folder']
            _names(path, _known(path.name, archive.read(path/'protocol.json.gz'), index['kind'] == FORMAL and not i))
        found = _compare(pending, index)
        require(save(pending/INDEX, index) == seal, 'the index changed while restoring')
        require(not os.path.lexists(place), 'the place appeared while restoring')
        os.rename(pending, place)
    except BaseException:
        if pending is not None:
            shutil.rmtree(pending, ignore_errors=True)
        for path in created:        # deepest first, and only while empty
            with suppress(OSError):
                path.rmdir()
        raise
    return dict(_summary(index, found), status='restored', place=str(place))


def _summary(index, found):
    heads = found['heads']
    return dict(kind=index['kind'], study=index['study'], folder=index['folder'], commit=index['code']['commit'],
                engine=index['engine']['revision'], asked=index['heads'], heads=heads,
                admitted=[k for k in handoff.HEADS if heads[k]['admitted']], same_verdict=True)


def _checked(place):
    index = _index(place, json.loads((place/INDEX).read_bytes())['sha256'])
    _same_code(index)
    _roles(index)
    return index, _compare(place, index)


def fit_registration(run):
    """Only the restored study of a fully rechecked handoff can fit without its original root."""
    place = run.base.parents[2]
    require(run.base == place/'data'/'training'/transfer.ROOT, 'expected a restored training handoff')
    index, _ = _checked(place)
    require(index['kind'] == FORMAL and _places(place, index)[0] == run.home and index['study'] == run.study.id,
            'another study than the restored handoff')
    registration = index['registration']['registration']
    gate.verify_handoff(run, registration)
    return registration


def check(place, engine=None, *, heads=()):
    """Everything a fit here will ask, without starting it. engine is the clean clone of the simulator."""
    place = Path(place).resolve()
    index, found = _checked(place)
    home, _ = _places(place, index)
    heads, plan = list(heads) or index['heads'], archive.read(home/'protocol.json.gz')['plan']
    if engine is not None:
        require((place/'profile').is_dir(), 'this handoff holds no profile to build the study from')
        # The very study is built again on the pinned engine, and the gate of the execution layer is asked.
        reference = gate._tool().pilot.reference
        run = reference.prepare(home, 'train', plan=plan, engine=engine, profile=place/'profile')
        if index['kind'] == FORMAL and index['registration']['sheet'] == migration.TARGET_ID:
            gate.verify_handoff(run, index['registration']['registration'])
        else:
            run._permit('reference')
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
        key = change(copy) or key
        try:
            restore(copy, tries/'place', seal=key)
        except DAMAGE as e:
            out[name] = str(e)[:200]
        require(name in out and {p.name for p in tries.iterdir()} == set(out), f'not refused cleanly: {name}')

    def cut(folder):
        (folder/small).unlink()
        shutil.copyfile(sent/small, folder/small)
        os.truncate(folder/small, (sent/small).stat().st_size//2)
    attempt('other-seal', key='0'*64)
    attempt('missing-manifest', lambda f: (f/(small+'.manifest.json')).unlink())
    attempt('additional-file', lambda f: (f/'receipt.json').write_text('{"admitted": true}') and None)

    def outside(folder):
        """The forger seals the index again, so only the name itself can be refused."""
        name = '../../outside-'+index['study'][:16]
        (folder/INDEX).unlink()
        return save(folder/INDEX, dict(index, folder=name, parts=[dict(index['parts'][0], folder=name), *index['parts'][1:]]))
    attempt('outside-folder', outside)
    attempt('truncated-bundle', cut)
    shutil.rmtree(tries)
    home, _ = _places(place, index)
    seed = archive.read(home/'protocol.json.gz')['openings']['train'][0]
    opening = home.parent/'openings'/f'{seed}.json.gz'
    kept = place.with_name('kept')
    changes = [('missing-game', next((home/'reference'/'dev'/'games').iterdir()), None),
               ('changed-opening', opening, lambda p: archive.write(p, dict(archive.read(kept), split='dev')))]
    if PROFILE[0] in index['carried']:      # valid files of the same shape that say something else
        changes += [(name, place/file, lambda p: p.write_bytes(encode(dict(json.loads(kept.read_bytes()), label='other'))))
                    for name, file in zip(('other-rules', 'other-opening-book'), PROFILE)]
    for name, path, change in changes:
        os.rename(path, kept)
        try:
            if change is not None:
                change(path)
            check(place)
        except DAMAGE as e:
            out[name] = str(e)[:200]
        finally:
            os.replace(kept, path)
        require(name in out, f'not noticed: {name}')
    return out


def rehearse(study, output, *, folder, profile=None, engine=None):
    """The whole way into a clean directory and back to the same verdict. The sources keep every byte."""
    home, output, folder = Path(study).resolve(), Path(output).absolute(), Path(folder).resolve()
    require(not os.path.lexists(output), 'the output already exists')
    require(not any(output.parent.resolve().is_relative_to(p) for p in (home.parent, folder)),
            'rehearse outside the sources')
    roots = _roots(home, _kind(archive.read(home/'protocol.json.gz')['plan'])[1], folder, profile)[1]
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
