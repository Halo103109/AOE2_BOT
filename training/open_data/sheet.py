"""One committed sheet fixes every study of the open data preparation before any of its games.

The diagnostic cells are ordinary reference pilots and can never fit. The formal study has one variant
per cell and one without Q. All of them are written down here, so a result may choose between them but
cannot shape one. The sheet is not a study plan, and `training.loop` refuses to read it as one.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from training.loop import games, study
from training.loop.protocol import digest, require

SCHEMA = 'ab.loop.open-study.v1'
FOLDER = Path(__file__).resolve().parents[2]/'experiments/learning'
DEFAULT = FOLDER/'open-study-v1.json'
SPLITS = ('train', 'dev', 'calibration')
FULL, PARENTS = 'full', 'parents'       # with Q forks, or parent games only
COMMON = {'engine', 'profile', 'settings', 'case', 'teach', 'known', 'unseen', 'anchors', 'learner', 'gate', 'max_ece'}
CELL = {'name', 'salt', 'first_seed', 'limit_s', 'probes'}
RULES = {'max_unresolved', 'min_outcome_families', 'max_undecided', 'min_contrast_families'}
FORMAL = {'name', 'salt', 'first_seed', 'families', 'policy', 'sealed_families', 'fork_proof_families'}


def load(path=DEFAULT):
    return check(json.loads(Path(path).read_bytes()))


def check(s):
    require(isinstance(s, dict) and set(s) == {'schema', 'name', 'common', 'matrix', 'formal'} and s['schema'] == SCHEMA
            and set(s['common']) == COMMON and set(s['matrix']) == {'families', 'policy', 'cells', 'rules'}
            and set(s['matrix']['rules']) == RULES and set(s['formal']) == FORMAL, 'unknown open study sheet')
    cells, f = s['matrix']['cells'], s['formal']
    require(cells and all(set(c) == CELL and c['probes'] and max(c['probes']) < c['limit_s'] for c in cells),
            'invalid diagnostic cell')
    require('limit_s' not in s['common']['case']['game'] and 'probes' not in s['common']['settings'],
            'the time limit and the probes belong to a cell')
    require(set(f['fork_proof_families']) == {'train', 'dev'}
            and all(0 < n <= f['families'][k] for k, n in f['fork_proof_families'].items()), 'invalid fork proof')
    parts = [*cells, f]
    require(all(len({p[k] for p in parts}) == len(parts) for k in ('name', 'salt', 'first_seed')),
            'two studies share a name, a salt or their first opening')
    seen = [seed for p in (*(cell(s, c['name']) for c in cells), formal(s, cells[0]['name'], FULL))
            for group in study.assignments(p).values() for seed in group]
    require(len(seen) == len(set(seen)), 'two studies share an opening')
    return s


def _find(s, name):
    found = next((c for c in s['matrix']['cells'] if c['name'] == name), None)
    require(found, 'no such diagnostic cell')
    return found


def _plan(s, part, clock, probes, **more):
    common = deepcopy(s['common'])
    case = common.pop('case')
    case['game']['limit_s'] = clock
    common['settings']['probes'] = list(probes)
    return dict(schema=study.SCHEMA, **{k: part[k] for k in ('name', 'salt', 'first_seed')}, cases=[case], **common, **more)


def cell(s, name):
    """The complete plan of one diagnostic cell."""
    c, m = _find(s, name), s['matrix']
    return _plan(s, c, c['limit_s'], c['probes'], families=dict(m['families']), policy=dict(m['policy']),
                 purpose=study.PILOT)


def formal(s, name, mode):
    """The complete plan of the formal study, with the clock and the probes of the chosen cell.

    Without Q the only probe is asked for at the time limit. No decision ever comes that late, so every
    game records it as not reached, plays no fork, and the Q head stays held for want of data.
    """
    require(mode in (FULL, PARENTS), 'unknown mode')
    c, f = _find(s, name), s['formal']
    return _plan(s, f, c['limit_s'], c['probes'] if mode == FULL else [c['limit_s']],
                 families=dict(f['families']), policy=dict(f['policy']))


def variants(s):
    """[(cell name, mode, plan)] of every formal study that this sheet can lead to.

    Without Q only the time limit is left of a cell, so the first cell of each limit stands for all of them.
    """
    cells = s['matrix']['cells']
    first = {c['limit_s']: c for c in reversed(cells)}
    return [(c['name'], mode, formal(s, c['name'], mode)) for mode in (FULL, PARENTS) for c in cells
            if mode == FULL or first[c['limit_s']] is c]


def owner(plan):
    """(sheet, cell name, mode) behind a formal plan, from the committed sheets only. None for any other plan."""
    for path in sorted(FOLDER.glob('open-study-*.json')):
        s = load(path)
        for name, mode, known in variants(s):
            if digest(known) == digest(plan):
                return s, name, mode
    return None


def referee_seeds(s, taken):
    """Same allocation as collection.plan_sealed in a dedicated data root."""
    formal = s['formal']
    return games.allocate(max(taken)+1, {'test': formal['sealed_families']}, formal['salt'])['test']


def claim(plan):
    """What `owner` says, or None for a study that no sheet touches. Any other use of a sheet's openings is an error.

    A diagnostic cell is a pilot and keeps the rules of pilots. A copy of a sheet's study under another name,
    limit or purpose is refused, so changing a detail does not lead around the registration.
    """
    if not {'name', 'salt', 'first_seed', 'families', 'policy'} <= set(plan):
        return None         # not a study plan, `Study` never builds one like this
    found = owner(plan)
    if found:
        return found
    seeds = None
    for path in sorted(FOLDER.glob('open-study-*.json')):
        s = load(path)
        cells = [cell(s, c['name']) for c in s['matrix']['cells']]
        if any(digest(c) == digest(plan) for c in cells):
            return None
        # Every variant of the formal study has the same openings.
        known = [*cells, formal(s, cells[0]['name'], FULL)]
        if seeds is None:
            seeds = {n for group in study.assignments(plan).values() for n in group}
        taken = {n for k in known for group in study.assignments(k).values() for n in group}
        require(all(plan['name'] != k['name'] and plan['salt'] != k['salt'] for k in known)
                and seeds.isdisjoint(taken) and seeds.isdisjoint(referee_seeds(s, taken)),
                f'this plan uses a name, salt or opening of {s["name"]} but is not one of its studies')
    return None


def jobs(plan):
    """The whole frozen order of the open partitions. Needs no engine and plays nothing."""
    openings = study.assignments(plan)
    return [j for split in SPLITS for j in games.schedule(
        plan['cases'], openings[split], [plan['teach']], plan['known'], salt=plan['salt'], split=split,
        stage='reference')]


def scale(plan):
    """Upper bounds of one study. The real number of forks is smaller: some probes have no alternative."""
    rows, settings = jobs(plan), plan['settings']
    reached = [t for t in settings['probes'] if t < plan['cases'][0]['game']['limit_s']]
    probed = sum(j['split'] != 'calibration' for j in rows)
    return dict(plan=digest(plan), limit_s=plan['cases'][0]['game']['limit_s'], probes=reached,
                families={s: plan['families'][s] for s in SPLITS},
                parents={s: sum(j['split'] == s for j in rows) for s in SPLITS}, max_parents=len(rows),
                max_probes=probed*len(reached), max_forks=probed*len(reached)*settings['alternatives'],
                order=digest([digest(j) for j in rows]))
