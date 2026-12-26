"""May this study play or fit now? One answer for every command and every caller.

`training.loop.experiment` asks here before it freezes, plays or fits, and the fit of the referee asks
before its first update. A study that no committed sheet touches gets no question, so older studies keep
their behaviour. A preregistered formal study needs

    freeze   the selection that the diagnosis on disk still leads to
    play     its registration, written by `tools.loop_open_study freeze --part formal`
    fit      the same, and an admission of every asked head that still holds when judged again

The answer is only yes or an error. No number of any report is handed to a study or its models.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from threading import RLock

from training.loop import archive
from training.loop.protocol import digest, fingerprint, require

from . import admission, migration, sheet as sheets

TOOL = Path(__file__).resolve().parents[2]/'tools'/'loop_open_study.py'
SELECTION, REGISTRATION = 'selection.json.gz', migration.REGISTRATION
SELECTED, ADMITTED = 'ab.loop.open-selection.v1', 'ab.loop.open-admitted.v1'
HOW = 'use tools.loop_open_study'
_LOCK, _KEPT = RLock(), {}
_SCOPE_DEPTH = 0
_SCOPE_DIGESTS = None
_MAX_ONCE_RETRIES = 3


@lru_cache(maxsize=1)
def _tool():
    # By its path: AOE2_sim has a tools package of its own. Loaded only when a formal study asks.
    spec = spec_from_file_location('loop_open_study', TOOL)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _file_digest(path):
    with open(path, 'rb') as f:
        st = os.fstat(f.fileno())
        digest_hex = file_digest(f, 'sha256').hexdigest()
        size = f.tell()
    return str(path), size, st.st_mtime_ns, st.st_ino, digest_hex


def _stamp(roots, *, reuse_scope=False):
    """Exact directory tree, inode/mtime identity and real byte SHA-256 of every file under `roots`."""
    dirs, files = [], []
    seen_files = set()
    for root in map(Path, roots):
        if root.is_file():
            if root not in seen_files:
                seen_files.add(root)
                files.append(root)
            continue
        for d, _, names in os.walk(root):
            dirs.append((d, -1, 0, 0, ''))
            for n in names:
                p = Path(d)/n
                if p not in seen_files:
                    seen_files.add(p)
                    files.append(p)
    scope = _SCOPE_DIGESTS if reuse_scope else None
    todo = [p for p in files if scope is None or p not in scope]
    if len(todo) >= 16:
        workers = min(4, len(todo), max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            computed = dict(zip(todo, pool.map(_file_digest, todo)))
    else:
        computed = {p: _file_digest(p) for p in todo}
    if scope is not None:
        scope.update(computed)
    file_entries = [scope[p] if scope is not None else computed[p] for p in files]
    return sorted(dirs + file_entries)


def once(name, roots, work):
    """The result of reading these files, read again after any byte, inode or tree change."""
    global _SCOPE_DEPTH, _SCOPE_DIGESTS
    with _LOCK:
        outer = _SCOPE_DEPTH == 0
        for _ in range(_MAX_ONCE_RETRIES):
            if outer:
                _SCOPE_DIGESTS = {}
            before = _stamp(roots, reuse_scope=True)
            cached = _KEPT.get(name)
            if cached is not None and cached[0] == before:
                if outer:
                    _SCOPE_DIGESTS = None
                return deepcopy(cached[1])
            _SCOPE_DEPTH += 1
            try:
                value = work()
            finally:
                _SCOPE_DEPTH -= 1
                if outer:
                    _SCOPE_DIGESTS = None
            after = _stamp(roots, reuse_scope=False)
            if after == before:
                _KEPT[name] = after, deepcopy(value)
                return deepcopy(value)
            if _SCOPE_DIGESTS is not None:
                _SCOPE_DIGESTS.clear()
        raise ValueError('files changed while reading gate evidence')


def selection(sheet, study, step, code):
    """What is written before the protocol of the formal study. code recorded the diagnosis."""
    return dict(schema=SELECTED, sheet=digest(sheet), study=study, cell=step['cell'], mode=step['mode'],
                decision=step, diagnosis=code)


def admitted(report, heads, folder):
    """What the fit command writes for exactly the heads it was asked to fit."""
    return dict(schema=ADMITTED, study=report['study'], heads=sorted(heads), report=report,
                collection=folder and str(folder))


def _selected(sheet, base, home, study):
    path = home/'open'/SELECTION
    require(path.is_file(), f'this formal study was never selected, {HOW} freeze --part formal')
    record = archive.read(path)
    tool = _tool()
    if hasattr(tool, 'diagnosis'):
        step, code = tool.diagnosis(sheet, base)
    else:
        step, code = tool.decided(sheet, base), tool.diagnosed(sheet, base)
    require(step['status'] == 'selected' and record == selection(sheet, study, step, code),
            'the diagnosis on disk selects another formal study, or none')
    return record


def _registered(sheet, base, home, study):
    """Asked before every single game, so nothing is read twice while no file changes."""
    base, home = Path(base), Path(home)
    cells = [p for c in sheet['matrix']['cells'] for p in sorted(base.glob(c['name']+'-*'))]
    files = [home/'protocol.json.gz', home/'pilot'/'order.json.gz', *sorted((home/'open').glob('*'))]
    once(('registered', digest(sheet), study, str(home.resolve())), [*cells, *files],
         lambda: _check_registration(sheet, base, home, study))


def _check_registration(sheet, base, home, study):
    selected = _selected(sheet, base, home, study)
    require((home/'open'/REGISTRATION).is_file(), f'this formal study is not registered, {HOW} freeze --part formal')
    record = _tool().registered(sheet, home)
    require(record['study'] == study and record['selection'] == digest(selected), 'the registration describes another study')


def _admitted(sheet, base, home, study, heads):
    """The record says what was approved and where the other data is. The verdict itself is made anew."""
    records = [archive.read(p) for p in sorted((home/'open').glob('admission-*.json.gz'))]
    folders = {r['collection'] for r in records if r.get('schema') == ADMITTED and r['study'] == study
               and heads <= set(r['heads'])}
    require(folders, f'no admission for {", ".join(sorted(heads))}, {HOW} fit')
    why = None
    for folder in sorted(folders, key=str):
        try:
            report = _tool().quality(sheet, base, folder)['admission']
            require(report['study'] == study, 'admission of another study')
            return admission.allow(report, sorted(heads))
        except (ValueError, OSError) as e:
            why = e
    raise ValueError(f'the admission no longer holds: {why}') from why


def permit(run, stage, heads=()):
    """Return for every study outside the sheets and for a formal study at its time. Raise otherwise."""
    require(stage in ('freeze', 'play', 'fit'), 'unknown stage')
    # fit_heads rechecks its frozen protocol and reservations via Experiment.freeze.
    # A transferred run may do that, but can never acquire a play permit.
    handoff = getattr(run, '_fit_registration', None) if stage in ('fit', 'freeze') else None
    migration.guard(run, freeze=stage == 'freeze', handoff=handoff)
    found = sheets.claim(run.study.config)
    if found is not None:
        where = found[0], run.base, run.home, run.study.id
        if stage == 'freeze':
            _selected(*where)
        else:
            _registered(*where)
            if stage == 'fit':
                # A policy update continues the imitation, so it needs what the imitation needed.
                _admitted(*where, {'clone' if h == 'ppo' else h for h in heads})
    migration.recheck(run)


def verify_handoff(run, registration):
    """Recheck a restored formal study against its transfer index without authorizing play."""
    found = sheets.claim(run.study.config)
    require(found and digest(found[0]) == migration.TARGET_ID and fingerprint(registration),
            'expected a migrated formal study')
    migration.guard(run, freeze=False, handoff=registration)
    _registered(found[0], run.base, run.home, run.study.id)


def permit_referee(plan, study, home, folder):
    """The same for the referee's own fit on the collection in folder. home is the recorded study."""
    found = sheets.claim(plan)
    if found is None:
        return
    require(home is not None, 'the recorded study behind the collection is needed, name it with --sources')
    home = Path(home).resolve()
    _registered(found[0], home.parent, home, study)
    report = _tool().quality(found[0], home.parent, folder)['admission']
    why = report['heads']['referee']['reasons']
    require(report['study'] == study and report['heads']['referee']['admitted'], 'fit held: referee: '+', '.join(why))
