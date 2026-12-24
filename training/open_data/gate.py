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

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from threading import RLock

from training.loop import archive
from training.loop.protocol import digest, require

from . import admission, sheet as sheets

TOOL = Path(__file__).resolve().parents[2]/'tools'/'loop_open_study.py'
SELECTION, REGISTRATION = 'selection.json.gz', 'registration.json.gz'
SELECTED, ADMITTED = 'ab.loop.open-selection.v1', 'ab.loop.open-admitted.v1'
HOW = 'use tools.loop_open_study'
_LOCK, _KEPT = RLock(), {}


@lru_cache(maxsize=1)
def _tool():
    # By its path: AOE2_sim has a tools package of its own. Loaded only when a formal study asks.
    spec = spec_from_file_location('loop_open_study', TOOL)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stamp(roots):
    """Name, size, time and inode of every file, and every folder by name. No published file changes in place."""
    out = []
    for root in map(Path, roots):
        walked = [] if root.is_file() else list(os.walk(root))
        files = [Path(d)/n for d, _, names in walked for n in names] if walked else [root]*root.is_file()
        out += [(d, 0, 0, 0) for d, *_ in walked]
        out += [(str(p), s.st_size, s.st_mtime_ns, s.st_ino) for p in files for s in [p.stat()]]
    return sorted(out)


def once(name, roots, work):
    """The result of reading these files, read again only after one of them changed."""
    with _LOCK:
        now = _stamp(roots)
        if name not in _KEPT or _KEPT[name][0] != now:
            _KEPT[name] = now, work()
        return _KEPT[name][1]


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
    record, step = archive.read(path), _tool().decided(sheet, base)
    require(step['status'] == 'selected' and record == selection(sheet, study, step, _tool().diagnosed(sheet, base)),
            'the diagnosis on disk selects another formal study, or none')
    return record


def _registered(sheet, base, home, study):
    """Asked before every single game, so nothing is read twice while no file changes."""
    cells = [p for c in sheet['matrix']['cells'] for p in sorted(base.glob(c['name']+'-*'))]
    files = [home/'protocol.json.gz', home/'pilot'/'order.json.gz', *sorted((home/'open').glob('*'))]
    once(('registered', digest(sheet), study, str(home)), [*cells, *files],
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
    found = sheets.claim(run.study.config)
    if found is None:
        return
    where = found[0], run.base, run.home, run.study.id
    if stage == 'freeze':
        _selected(*where)
        return
    _registered(*where)
    if stage == 'fit':
        # A policy update continues the imitation, so it needs what the imitation needed.
        _admitted(*where, {'clone' if h == 'ppo' else h for h in heads})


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
