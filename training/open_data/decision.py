"""What a diagnostic cell shows so far, and which study its preregistered rules lead to.

A cell is stopped early only when no result of its missing games could still let it pass, so stopping
never changes a verdict. Every scheduled game stays in the denominator. An unresolved game is never
dropped, retried or read as a result, and nothing here asks who won more often.
"""
from __future__ import annotations

from collections import Counter, defaultdict

from training.loop.protocol import digest, require

from . import sheet as sheets

SCHEMA = 'ab.loop.open-decision.v1'
OPEN, PASS, FAIL = 'open', 'pass', 'fail'


def over(count, share, whole):
    """count > share*whole without a rounding surprise at the limit itself."""
    return count > share*whole+1e-9


def _repeated(played):
    """Games that were played step by step alike, whatever their controllers are called."""
    groups = defaultdict(list)
    for g in played:
        groups[g['trajectory']].append(g['position'])
    return sorted(v for v in groups.values() if len(v) > 1)


def _parents(rows, played, waiting, rules):
    unresolved = sum(not g['natural'] for g in played)
    families = defaultdict(set)
    for g in played:
        if g['natural']:
            families[g['sides']['subject']['target']].add(g['family'])
    # A missing game may still give any result in its own opening.
    reachable = sum(len(families[k] | waiting) >= rules['min_outcome_families'] for k in ('win', 'draw', 'loss'))
    repeated, why = _repeated(played), []
    if repeated:
        why.append('repeated-games')
    if over(unresolved, rules['max_unresolved'], len(rows)):
        why.append('unresolved-over-limit')
    if reachable < 2:
        why.append('no-outcome-contrast')
    return why, dict(natural=len(played)-unresolved, unresolved=unresolved, repeated=repeated,
                     natural_families=len({g['family'] for g in played if g['natural']}),
                     outcome_families={k: len(v) for k, v in sorted(families.items())})


def _forks(rows, played, waiting, probes, rules):
    seen, refused, apart = Counter(), Counter(), set()
    for g in played:
        for p in g['probes']:
            seen[p['status']] += 1
            refused.update(set(p['refused'].values()) if p['status'] == 'refused' else ())
            if p.get('contrast'):
                apart.add(g['family'])
                seen['contrast'] += 1
    missing = probes*sum(g['state'] != 'played' and g['split'] != 'calibration' for g in rows)
    why = []
    if seen['unverified']:
        why.append('unverified-comparison')
    if over(seen['undecided'], rules['max_undecided'], seen['undecided']+seen['comparable']+missing):
        why.append('undecided-over-limit')
    if len(apart | waiting) < rules['min_contrast_families']:
        why.append('few-contrast-openings')
    return why, dict(probes=sum(len(g['probes']) for g in played), no_alternative=seen['no-alternative'],
                     refused=seen['refused'], refused_because=dict(sorted(refused.items())), undecided=seen['undecided'],
                     comparable=seen['comparable'], same_result=seen['comparable']-seen['contrast'],
                     contrasts=seen['contrast'], contrast_families=len(apart),
                     not_reached=seen['not-reached'], same_boundary=seen['same-boundary'])


def verdict(rows, rules, probes):
    """rows are the scheduled games as the collector reports them, played or not."""
    played = [g for g in rows if g['state'] == 'played']
    waiting = {g['family'] for g in rows if g['state'] != 'played'}
    probed = {g['family'] for g in rows if g['state'] != 'played' and g['split'] != 'calibration'}
    unproved = sum(not g['forks_replayed'] for g in played)
    done = len(played) == len(rows) and not unproved
    out = dict(planned=len(rows), played=len(played), failed=sum(g['state'] == 'failed' for g in rows),
               unproved=unproved, rejected_proofs=[[g['position'], g['rejected_proofs']] for g in played
                                                   if g.get('rejected_proofs')], families=len({g['family'] for g in played}))
    for name, (why, facts) in (('parents', _parents(rows, played, waiting, rules)),
                               ('q', _forks(rows, played, probed, probes, rules))):
        out[name] = dict(status=FAIL if why else PASS if done else OPEN, reasons=why, **facts)
    out['by_opponent'] = {name: dict(
        games=sum(g['opponent'] == name for g in rows), **dict(sorted(Counter(
            g['sides']['subject']['target'] for g in played if g['opponent'] == name).items())))
        for name in sorted({g['opponent'] for g in rows})}
    return out


def finished(found):
    """Whether more games of this cell could change anything."""
    return found['parents']['status'] == FAIL or found['played'] == found['planned']


def decide(sheet, found):
    """{cell name: verdict or None} -> the one next step. Cells are judged strictly in the order of the sheet."""
    cells = sheet['matrix']['cells']
    require(set(found) == {c['name'] for c in cells}, 'verdicts of other cells')
    failed, passed, path = set(), None, []

    def out(status, **more):
        return dict(schema=SCHEMA, sheet=digest(sheet), status=status, path=path, **dict(
            dict(next=None, cell=None, mode=None), **more))
    for c in cells:
        name, v = c['name'], found[c['name']]
        if c['limit_s'] in failed:
            require(v is None, f'{name} was played although its time limit had already failed')
            path.append([name, 'skipped-time-limit-failed'])
            continue
        if v is None or v['parents']['status'] == OPEN:
            rest = [k['name'] for k in cells[len(path)+1:]]
            require(all(found[k] is None for k in rest), 'a later cell was played before this one was decided')
            path.append([name, OPEN])
            return out('collecting', next=name)
        path.append([name, dict(parents=v['parents']['status'], q=v['q']['status'])])
        if v['parents']['status'] == FAIL:
            failed.add(c['limit_s'])
            continue
        passed = passed or name
        if v['q']['status'] == PASS:
            require(all(found[k['name']] is None for k in cells[len(path):]), 'a cell was played after the decision')
            return out('selected', cell=name, mode=sheets.FULL)
    if passed:
        return out('selected', cell=passed, mode=sheets.PARENTS)
    return out('stopped')
