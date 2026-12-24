"""Append-only simulator champion ledger. Never changes the live game or a mod."""
from __future__ import annotations

from pathlib import Path

from .archive import read, write
from .predict import validate
from .protocol import digest, fingerprint, require
from .rewards import REWARD

SCHEMA = 'ab.loop.registry.v1'


def readiness(model, league, evaluation, *, max_ece, min_families):
    """Independent decision gate. Keep training and diagnostic artifacts available on failure."""
    validate(model)
    require(league['schema'] == 'ab.loop.review.v1' and evaluation['schema'] == 'ab.loop.assess.v1'
            and 0 <= max_ece <= 1 and type(min_families) is int and min_families > 1,
            'invalid release protocol')
    key = digest(model)
    require(key == league['artifact'] == evaluation['model'] and league['reward'] == REWARD
            and evaluation['engine'] == league['engine'] and evaluation['reference'] == model['reference'],
            'unmatched artifacts')
    reasons = list(league['reasons'])
    if not league['eligible'] or league['sources'] != ['sim'] or league['partitions'] != ['test']:
        reasons.append('unverified-league')
    if evaluation['split'] != 'test' or not set(league['openings']).isdisjoint(evaluation['openings']):
        reasons.append('reused-holdout')
    if not {'value', 'q', 'clone', 'ppo'} <= set(model['phases']):
        reasons.append('incomplete-model')
    if evaluation['value']['scores']['v']['win_ece'] > max_ece or not evaluation['value']['beats_both']:
        reasons.append('reference-calibration')
    for task in ('value', 'q', 'clone'):
        metrics = evaluation[task]
        counts = metrics['counts']
        expected = 'sim-branch' if task == 'q' else 'sim'
        if (metrics['model'] != key or counts['source'] != expected
                or counts['families'] < min_families or counts['episodes'] <= 0
                or counts['censored'] > counts['episodes']*league['limits']['max_timeout']):
            reasons.append('insufficient-coverage/'+task)
    # An assessment from before the comparison rule has none of these counts.
    support = evaluation['q']['counts']
    if support.get('unverified') != 0 or not support.get('comparable'):
        reasons.append('unverified-comparison/q')
    elif support['undecided'] > (support['comparable']+support['undecided'])*league['limits']['max_timeout']:
        reasons.append('insufficient-coverage/q')
    if not evaluation['q']['choices_differ']:
        reasons.append('indistinguishable-outcomes')
    if evaluation['q'].get('informative_families', 0) < min_families:
        reasons.append('insufficient-action-contrasts')
    discrimination = evaluation['q'].get('uniform_gain')
    if not discrimination or discrimination['families'] < min_families or discrimination['low'] <= 0:
        reasons.append('unproven-action-ranking')
    for name in ('base', 'rule'):
        comparison = evaluation['q']['gain'].get(name)
        if not comparison or comparison['families'] < min_families or comparison['low'] < 0:
            reasons.append('action-regression/'+name)
        bound = evaluation['q'].get('menu_gain', {}).get(name, {}).get('pessimistic')
        if not bound or bound['families'] < min_families or bound['low'] < 0:
            reasons.append('unproven-full-menu/'+name)
    if evaluation['clone']['nontrivial_fraction'] <= 0:
        reasons.append('no-choice')
    return dict(model=key, league=digest(league), assessment=digest(evaluation),
                thresholds=dict(max_ece=max_ece, min_families=min_families),
                eligible=not reasons, reasons=sorted(set(reasons)))


class Registry:
    def __init__(self, directory):
        self.root = Path(directory)

    def history(self):
        previous, current = None, None
        events = []
        for i, file in enumerate(sorted((self.root/'ledger').glob('*.json.gz'))):
            e = read(file)
            require(e['schema'] == SCHEMA and e['sequence'] == i and file.name == f'{i:08}.json.gz'
                    and e['parent'] == previous and e['old'] == current
                    and e['operation'] in ('promote', 'rollback'), 'broken registry chain')
            self.model(e['new'])
            events.append(e)
            previous, current = digest(e), e['new']
        return events

    def model(self, key):
        require(fingerprint(key), 'bad model ID')
        return read(self.root/'models'/f'{key}.json.gz', key)

    def current(self):
        chain = self.history()
        return chain[-1]['new'] if chain else None

    def _append(self, operation, events, key, *, reason, report):
        require(isinstance(reason, str) and reason.strip(), 'missing decision rationale')
        old = events[-1]['new'] if events else None
        require(old != key, 'already current')
        e = dict(schema=SCHEMA, operation=operation, sequence=len(events), old=old, new=key,
                 parent=digest(events[-1]) if events else None, reason=reason, report=report)
        write(self.root/'ledger'/f'{len(events):08}.json.gz', e)
        return e

    def promote(self, model, league, evaluation, *, expected, reason, max_ece, min_families):
        events = self.history()
        current = events[-1]['new'] if events else None
        require(current == expected, 'champion changed')
        if current is not None:
            require(current in league['control_artifacts'].values(), 'missing incumbent comparison')
        gate = readiness(model, league, evaluation, max_ece=max_ece, min_families=min_families)
        require(gate['eligible'], 'release held: '+', '.join(gate['reasons']))
        key = gate['model']
        write(self.root/'reviews'/f'{gate["league"]}.json.gz', league)
        write(self.root/'reviews'/f'{gate["assessment"]}.json.gz', evaluation)
        write(self.root/'models'/f'{key}.json.gz', model)
        return self._append('promote', events, key, reason=reason, report=gate)

    def rollback(self, key, *, expected, reason):
        events = self.history()
        require(events and events[-1]['new'] == expected, 'champion changed')
        require(any(e['operation'] == 'promote' and e['new'] == key for e in events[:-1]),
                'target was never champion')
        validate(self.model(key))
        return self._append('rollback', events, key, reason=reason, report=None)
