"""Does a data index still describe exactly the games it was built from?

An index names its games, its intervention audits and its own totals. None of that proves
that a recorded game was not moved, dropped or repeated. The reference results do: they hold
the frozen schedule and every probe of every game. The forecast, the formal loader, the Q
fit and evaluation, the final candidate and the head exchange all ask here.

This compares recorded evidence with recorded evidence. It replays nothing, and it cannot
expose an archive whose results, index and shards were all rewritten together.
"""
from __future__ import annotations

from types import SimpleNamespace

from . import comparison, games, league, shards
from .actions import ACTIONS, extra_names
from .archive import read
from .branches import audit_claims, audit_gap, consistent, execution_group
from .protocol import digest, fingerprint, require


def branched(summary):
    return [p for p in summary['probes'] if p['status'] == 'branched']


def unresolved(task, audit):
    return audit['censored'] if task == 'q' else audit['target'] == 'unresolved'


def menu_size(plan):
    return len(ACTIONS+extra_names(plan['settings'].get('extras')))


def ending_claims(audits, known, split, salt):
    """Partly audited groups contribute only individually valid receipts."""
    out = [t for a in audits for t in audit_claims(a, split=split, salt=salt)]
    # A branch may also coincide with a parent game with no intervention.
    for s in known.values():
        parent = {k: s['job'][k] for k in ('family', 'seed', 'split')}
        out.extend(dict(parent, final=s['hash'], seat=s['job'][seat], target=s[side]['target'],
                        action='parent')
                   for seat, side in (('seat', 'subject'), ('against', 'opponent')))
    return out


def check_audits(summary, audits, split, salt, menu=None):
    """Every recorded intervention of one game exactly once, as its own probe recorded it."""
    probes = branched(summary)
    starts = [a['start'] for a in audits if isinstance(a, dict) and fingerprint(a.get('start'))]
    require(len(audits) == len(probes) and len(set(starts)) == len(starts),
            'missing or repeated intervention audit')
    origin = dict(seed=summary['job']['seed'], split=split, seat=summary['job']['seat'],
                  source='sim-branch' if summary['source'] == 'sim' else 'synthetic')
    for a in audits:
        require(all(k not in a or type(a[k]) is type(v) and a[k] == v for k, v in origin.items()),
                'intervention identity differs from its scheduled game')
        if audit_gap(a, split=split, salt=salt) is not None:
            continue
        probe = [p for p in probes if p.get('start') == a['start']]
        require(len(probe) == 1 and type(probe[0].get('tick')) is int and probe[0]['tick'] == a['tick']
                and isinstance(probe[0].get('choices'), list)
                and all(type(k) is int for k in probe[0]['choices'])
                and probe[0]['choices'] == [t['action'] for t in a['attempts']]
                and (menu is None or max(a['legal']) < menu), 'intervention differs from its recorded probe')
        probe, = probe
        if 'execution' in probe or any('execution' in t for t in a['attempts']):
            require(probe.get('execution') == execution_group(a['attempts'], a['tick']),
                    'intervention execution differs from its recorded probe')
        if 'comparison' in probe or 'comparison' in a:
            require(probe.get('comparison') == a.get('comparison'),
                    'intervention comparison differs from its recorded probe')
            # Endings and recordings of every arm, not only the verdict they led to.
            require(probe.get('attempts') == digest(a['attempts']),
                    'intervention attempts differ from their recorded probe')


def check_endings(chunks, known, split, salt, menu=None):
    """Stored branch endings against each other and against their own parent game."""
    from .evaluation import q_coverage
    consistent(ending_claims([a for c in chunks for a in c['audits']], known, split, salt))
    for c in chunks:
        s = known[c['match']]
        check_audits(s, c['audits'], split, salt, menu)
        cover = q_coverage(c['audits'], split, salt=salt)
        if cover['status'] == 'complete':
            total = cover['total']
            old = all('comparison' not in a for a in c['audits'])
            recorded = {k: c['stats'][k] for k in comparison.COUNTS if k in c['stats']}
            require(type(c['stats']['samples']) is int
                    and total['labels']+total['legacy_labels'] == c['stats']['samples']
                    and type(c['groups']) is int
                    and c['groups'] == sum(bool(comparison.labelled(a)) or 'comparison' not in a
                                           and not a['censored'] for a in c['audits'])
                    and (recorded == comparison.counts(c['audits']) or old and not recorded)
                    and c['stats']['source'] == ('sim-branch' if s['source'] == 'sim' else 'synthetic'),
                    'index labels disagree with its attempts')
    # Detect repeated intervention keys across chunks while still inside the
    # index validation boundary, so damaged history is reported as invalid.
    q_coverage([a for c in chunks for a in c['audits']], split, salt=salt)


def check_source(results, origin):
    """Every summary names the engine, partition and partition salt of its data set."""
    engine, split, salt = (origin[k] for k in ('engine', 'split', 'salt'))
    require(all(isinstance(s, dict) and isinstance(s.get('job'), dict) and s.get('engine') == engine
                and s['job'].get('split') == split and s['job'].get('salt') == salt for s in results),
            'results of other games')


def check_games(index, results, menu=None):
    """Every game once, on the right side of the index, with every audit it recorded."""
    require(index['results'] == digest(results), 'index of another study or result file')
    check_source(results, index)
    task, split = index['task'], index['split']
    known = {s['match']: s for s in results}
    chunks, empty = index['chunks'], index['untriggered']
    require(len(known) == len(results) == len(chunks)+len(empty) and (task == 'q' or not empty)
            and {c['match']: (c['family'], c['seed'], c['source'], c['split']) for c in chunks+empty} ==
            {m: (s['job']['family'], s['job']['seed'], s['source'], split) for m, s in known.items()},
            'incomplete index')
    require(task != 'q' or not any(branched(known[c['match']]) for c in empty),
            'branched game listed as untriggered')
    for c in chunks:
        summary, audits = known[c['match']], c['audits']
        require(all(a['match'] == c['match'] and a['family'] == c['family'] for a in audits)
                and len(audits) == c['stats']['episodes'] == (len(branched(summary)) if task == 'q' else 1)
                and sum(unresolved(task, a) for a in audits) == c['stats']['censored']
                and (task == 'q' or audits[0]['target'] == summary['subject']['target']
                     and audits[0].get('ending') == summary.get('ending')),
                'index disagrees with its games')
    if task == 'q':
        check_endings(chunks, known, split, index['salt'], menu)


def check_results(frozen, split):
    """Results must be the complete frozen reference schedule of this partition."""
    plan = frozen['plan']
    jobs = list(games.schedule(plan['cases'], frozen['openings'][split], [plan['teach']], plan['known'],
                               salt=plan['salt'], split=split, stage='reference'))
    pool = SimpleNamespace(identity=frozen['pool'], engine=frozen['engine'])
    return lambda results: league.verify(pool, jobs, results)


def check_index(frozen, split, task, results):
    """The index must describe exactly these games. Its shards stay closed."""
    expected = dict(schema=shards.SCHEMA, task=task, split=split, behavior=None, results=digest(results),
                    salt=frozen['plan']['salt'], **{k: frozen[k] for k in ('reference', 'engine')})

    def check(index):
        require({k: index[k] for k in expected} == expected, 'index of another study or result file')
        check_games(index, results, menu_size(frozen['plan']))
    return check


def separate(*parts):
    """Partitions as (index, results). One recording cannot serve two of them, nor end two ways."""
    consistent([t for index, results in parts for t in ending_claims(
        [a for c in index['chunks'] for a in c['audits']], {s['match']: s for s in results},
        index['split'], index['salt'])])


def recorded_games(ds, games=None):
    """The results behind a Q data set. Without them nobody can tell what it left out.

    A sharded set finds them in its own archive. A set held in memory has none, so its
    caller must supply the summaries of all games that were played for it.
    """
    if isinstance(ds, shards.DiskData):
        path = ds.root.parent.parent/'results.json.gz'
        require(path.is_file(), 'Q data without its reference results')
        found = read(path, ds.index['results'])
        require(games is None or digest(games) == digest(found), 'results of other games')
        return found
    require(games, 'Q data without its reference results')
    return list(games)


def admit(ds, games=None):
    """Refuse Q data that hides a recorded game, group, arm or ending. Returns its results."""
    require(ds['task'] == 'q', 'only intervention data')
    results = recorded_games(ds, games)
    if isinstance(ds, shards.DiskData):
        check_games(ds.index, results)
        return results
    check_source(results, ds)
    known, by = {s['match']: s for s in results}, {}
    for a in ds['audits']:
        by.setdefault(a['match'], []).append(a)
    require(len(known) == len(results) and set(by) <= set(known), 'results of other games')
    consistent(ending_claims(ds['audits'], known, ds['split'], ds['salt']))
    for match, summary in known.items():
        audits = by.get(match, [])
        require(all(a['family'] == summary['job']['family'] for a in audits), 'results of other games')
        check_audits(summary, audits, ds['split'], ds['salt'])
    return results


def check_final(ds):
    """Test data shares no recording with the train and dev data of its own archive.

    Only a final report asks this, once the test partition is open. Nothing in training,
    model choice or a dev report may call it, because those must leave the test data closed.
    """
    require(ds['split'] == 'test' and isinstance(ds, shards.DiskData),
            'final Q data without its train and dev partitions')
    parts = [(ds.index, recorded_games(ds))]
    for split in ('train', 'dev'):
        folder = ds.root.parent.parent.parent/split/'datasets'/'q'
        require((folder/'index.json.gz').is_file(), 'final Q data without its train and dev partitions')
        other = shards.open_index(folder)
        require(other['split'] == split and all(other[k] == ds[k] for k in ('task', 'reference', 'engine', 'salt')),
                'partitions of different studies')
        parts.append((other.index, admit(other)))
    separate(*parts)
