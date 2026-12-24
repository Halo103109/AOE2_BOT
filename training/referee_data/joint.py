"""One recorded study seen from both sides: what the seats and the referee can each learn from it.

Reads files only. Every number is counted again from the recordings and, if given, the collected
package. Nothing is weighted, no score is estimated and no gate is lowered: a small or one-sided
study is reported with its reasons and stays closed for every fit. The two sides share games and
nothing else. No referee value ever reaches a seat, and neither side qualifies the other.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from training.loop import study
from training.loop.protocol import digest, require

from . import collection, schema

SCHEMA = 'aoe2.referee.joint-quality.v1'
DONE = ('recorded', 'refused', 'conflict', 'repeated', 'verified')   # files and seat rows match the plan


def _part(rows, verified):
    """One partition. Every planned game stays in the denominator, whatever became of it."""
    inside = [r for r in rows if r['state'] != 'outside']
    bound = [r for r in inside if r['seats'] is not None and r['state'] in DONE]
    natural = [r for r in bound if r['seats']['natural']]
    causes = Counter('/'.join((r['result'][0], str(r['result'][3]))) for r in bound)
    both = [r for r in bound if r['key'] in verified]
    q = [r for r in bound if r['seats']['q'] is not None]
    comparable = [r for r in q if r['seats']['q']['comparable']]
    states = Counter()
    for r in q:
        states.update(r['seats']['q']['states'])

    def families(some):
        return len({r['family'] for r in some})
    return dict(
        planned=len(inside), states=dict(sorted(Counter(r['state'] for r in inside).items())),
        # Equal histories are one piece of evidence, not two.
        parents=dict(checked=len(bound), families=families(bound), histories=len({r['trajectory'] for r in bound}),
                     natural=len(natural), natural_families=families(natural),
                     natural_histories=len({r['trajectory'] for r in natural}), causes=dict(sorted(causes.items()))),
        q=dict({k: sum(r['seats']['q'][k] for r in q)
                for k in ('probes', 'starts', 'forks', 'comparable', 'contrasts')},
               families=families(comparable), planned_games=len(q), states=dict(sorted(states.items()))),
        referee=dict(verified=len(both), families=families(both), **{
            k: sum(verified[r['key']][0] == k for r in both) for k in ('decided', 'draw', 'unresolved')}),
        shared_natural_families=families([r for r in both if r['seats']['natural']]))


def report(home, folder=None):
    """home is the recorded study. folder is its collection, which is confirmed against these recordings."""
    fresh = collection.audit(Path(home))
    frozen = collection.Frozen.open(home)
    proof, held, verified = None, ['no-collection'], {}
    if folder is not None:
        ledger = collection.confirm(folder, home)
        require(ledger['study'] == fresh['study'], 'collection of another study')
        verified = {r['key']: r['ending'] for r in ledger['rows'] if r['state'] == 'verified'}
        proof, held = ledger['proof'], ledger['holds']
    parts = {s: _part([r for r in fresh['rows'] if r['split'] == s], verified) for s in schema.SPLITS}
    fits = {k: list(v['holds']) for k, v in fresh['heads'].items()}
    pilot = frozen.plan.get('purpose') == study.PILOT
    unfinished = [h for h in fresh['holds'] if h.split('/')[0] != 'recorded-games']
    for holds in fits.values():
        holds += [f'reference/{h}' for h in unfinished]
    fits['value'] += [f'no-natural-opening/{s}' for s, p in parts.items() if not p['parents']['natural']]
    fits['q'] += [f'no-comparable-start/{s}' for s in ('train', 'dev') if not parts[s]['q']['comparable']]
    fits['referee'] = [f'collection/{h}' for h in held]+[
        f'no-natural-opening/{s}' for s, p in parts.items() if not p['shared_natural_families']]
    if pilot:
        for holds in fits.values():
            holds.append('pilot-plan-never-fits')
    profile = schema.PROFILES[frozen.version]
    return dict(
        schema=SCHEMA, status='INCOMPLETE' if any(fits.values()) else 'COMPLETE', study=fresh['study'],
        version=frozen.version, engine=profile.engine, build=frozen.engine, package=profile.package, proof=proof,
        partitions=parts, fits={k: dict(refused=bool(v), reasons=sorted(set(v))) for k, v in sorted(fits.items())},
        problems=[{k: r[k] for k in ('split', 'family', 'opponent', 'reverse', 'state', 'reason')}
                  for r in fresh['rows'] if r['state'] not in ('outside', 'recorded', 'missing')],
        # The G fit has more gates of its own, checked by its own reader before any fit. This report starts nothing.
        note='counts only, each fit is still decided by its own study', sources=digest(fresh['rows']))
