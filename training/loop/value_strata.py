"""Where a frozen V is miscalibrated: by opponent, case, side and opening. Diagnostic only.

A pooled report can be a correct marginal for a fixed mix of opponents and still
hide that V does not tell them apart. A gap inside one group is a question about
generalization, not proof of a faulty model. Nothing here is a gate.

Group names come from the scheduled job of a verified recording, joined to the
audited trajectory after prediction. They never enter x, state or the mask. A game
without one consistent job stays unmapped. Its opponent is never guessed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from zlib import error as DeflateError

from . import metrics
from .protocol import OUTCOMES, digest, fingerprint, outcome, require

SCHEMA = 'ab.loop.value-strata.v1'
# Independent openings needed before showing a paired interval. A reading aid,
# unrelated to the study's fit, release and coverage thresholds.
MIN_FAMILIES = 8
GROUPS = ('opponent', 'case', 'matchup', 'side', 'matchup_side', 'case_seat')
# Diagnostic archive damage must not erase the already valid pooled report.
_DAMAGE = (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError,
           IndexError, OverflowError, RecursionError, DeflateError)


@dataclass(frozen=True)
class Attribution:
    """Internal, dataset-bound result of the per-game archive consistency checks."""
    dataset: str
    where: dict
    reasons: dict
    invalid_records: dict
    origin: str = 'verified-archive'


def unavailable(held, reason):
    from .shards import dataset_id
    where = {(a['match'], a['seat']): None for a in held['audits']}
    return Attribution(dataset_id(held), where, {reason: len(where)}, {}, 'unavailable')


def _names(audit, summary, held):
    """Group names, or None unless the job describes exactly this trajectory."""
    try:
        j = summary['job']
        opponent, case, reverse, seat = j['opponent'], j['case']['name'], j['reverse'], j['seat']
        same = (all(j[k] == audit[k] for k in ('family', 'seed', 'split', 'seat'))
                and summary['source'] == audit['source'] and summary['engine'] == held['engine']
                and j['salt'] == held['salt'] and summary['subject']['target'] == audit['target'])
    except (KeyError, TypeError):
        return None
    from .pool import name_ok
    if (not same or type(reverse) is not bool or type(seat) is not int or seat <= 0
            or not all(name_ok(n) for n in (opponent, case))):
        return None
    side = 'mirrored' if reverse else 'original'
    return dict(opponent=opponent, case=case, matchup=case+'/'+opponent,
                side=side, matchup_side=case+'/'+opponent+'/'+side,
                case_seat=case+'/seat-'+str(seat))


def _claims(games):
    """Malformed/unrelated records cannot create a lookup key or crash grouping."""
    claims, invalid = defaultdict(list), Counter()
    if games is None:
        return claims, invalid
    if not isinstance(games, (list, tuple)):
        invalid['invalid-results-list'] += 1
        return claims, invalid
    for s in games:
        if not isinstance(s, dict):
            invalid['invalid-summary'] += 1
        elif not fingerprint(s.get('match')):
            invalid['invalid-match'] += 1
        else:
            claims[s['match']].append(s)
    return claims, invalid


def locate(held, games):
    """Pure join for explicitly synthetic, in-memory diagnostic fixtures only."""
    claims, invalid = _claims(games)
    out, reasons = {}, Counter()
    for a in held['audits']:
        found = claims.get(a['match'], [])
        names = _names(a, found[0], held) if len(found) == 1 else None
        out[a['match'], a['seat']] = names
        if names is None:
            reasons['no-results' if games is None else 'missing-game' if not found else
                    'repeated-game' if len(found) > 1 else 'conflicting-game'] += 1
    return out, dict(reasons), dict(invalid)


def _inside(root, path, *, exact=False):
    # A computed digest is a safe path component, but a symlink must not make
    # this diagnostic read another partition (e.g. a sealed test recording).
    try:
        resolved, base = path.resolve(), root.resolve()
        require(resolved.is_relative_to(base), 'outside partition')
        if exact:
            require(resolved == base/path.relative_to(root), 'different archive file')
    except RuntimeError as exc:
        raise ValueError('invalid archive path') from exc
    return path


def verify_archive(held, root, *, pool, jobs, expected_settings=None):
    """Bind grouping ONLY to this partition's existing per-game archive.

    The results list is a claims index, not proof of the opponent. Recompute
    the immutable game directory from the frozen schedule, compare the full
    per-game summary, and rebuild the exact reference shard from its recording.
    Value and imitation use the same seat-trajectory archive format. Value
    diagnostics only use dev/test, imitation diagnostics only train/dev. When
    caller has frozen options, compare the entire options object too. This
    is a read-only consistency audit of a trusted archive, not a signature
    against someone who can replace the entire archive and its trust roots.
    """
    from . import archive, data
    from .shards import dataset_id

    task = held['task']
    require((task == 'value' and held['split'] in ('dev', 'test'))
            or (task == 'clone' and held['split'] in ('train', 'dev')),
            'only value dev/test or clone train/dev reference data')
    root = Path(root)
    inside = lambda path: _inside(root, path, exact=task == 'clone')
    try:
        require(root.name == held['split'] and root.resolve() == root.parent.resolve()/held['split'],
                'different partition directory')
        require(Path(held.root).resolve() == inside(root/'datasets'/task).resolve(),
                'different dataset partition')
        results = archive.read(inside(root/'results.json.gz'), held.index['results'])
    except FileNotFoundError:
        return unavailable(held, 'missing-results')
    except _DAMAGE:
        return unavailable(held, 'invalid-results')
    claims, invalid = _claims(results)
    try:
        schedule = archive.read(inside(root/'schedule.json.gz'))
        settings = schedule['settings']
        expected = {digest(j): j for j in jobs}
        require(expected and len(expected) == len(jobs) and digest(schedule['jobs']) == digest(jobs)
                and schedule['pool'] == pool.identity and schedule['engine'] == pool.engine == held['engine']
                and digest(schedule['entries']) == digest(pool.entries)
                and isinstance(settings, dict) and isinstance(settings['tasks'], list)
                and task in settings['tasks'] and 'ppo' not in settings['tasks']
                and (expected_settings is None or digest(settings) == digest(expected_settings))
                and all(j['stage'] == 'reference' and j['split'] == held['split'] and j['salt'] == held['salt']
                        for j in jobs), 'different schedule')
        parts = {c['match']: c for c in held.index['chunks']}
        require(len(parts) == len(held.index['chunks']), 'repeated shard')
    except FileNotFoundError:
        return unavailable(held, 'missing-schedule')
    except _DAMAGE:
        return unavailable(held, 'invalid-schedule')

    where, reasons = {}, Counter()

    def verify(a, summary):
        names = _names(a, summary, held)
        if names is None:
            return None, 'conflicting-game'
        try:
            j = summary['job']
            require(digest(j) in expected and digest(expected[digest(j)]) == digest(j)
                    and summary['pool'] == pool.identity, 'job not scheduled')
            key = digest(dict(pool=pool.identity, job=j, options=settings))
            require(summary['artifact'] == key, 'changed job/artifact binding')
            folder = inside(root/'games'/key)
            require(folder.resolve() == root.resolve()/'games'/key, 'different game directory')
        except _DAMAGE:
            return None, 'artifact-identity'
        try:
            stored = archive.read(inside(folder/'summary.json.gz'))
            require(digest(stored) == digest(summary), 'changed per-game summary')
            require(all(fingerprint(stored[k]) for k in ('match', 'hash', 'evidence'))
                    and isinstance(stored['winners'], list)
                    and all(type(k) is int and k > 0 for k in stored['winners'])
                    and len(set(stored['winners'])) == len(stored['winners'])
                    and outcome(stored['status'], stored['winners'], a['seat']) == a['target'],
                    'unreliable archived outcome')
        except FileNotFoundError:
            return None, 'missing-summary'
        except _DAMAGE:
            return None, 'conflicting-summary'
        try:
            require(fingerprint(stored['recording']), 'missing recording digest')
            recording = archive.read(inside(folder/'recording.json.gz'), stored['recording'])
            # Use the identical construction used by shards.build, without
            # rewriting the shard, executing a game or giving metadata to V.
            part = data.dataset(task, episodes=recording[task], reference=held['reference'],
                                engine=held['engine'], salt=held['salt'], split=held['split'], behavior=held['behavior'])
            chunk = parts[a['match']]
            require(part['audits'] == chunk['audits'] == [a] and digest(part) == chunk['key'],
                    'recording does not bind this reference shard')
        except FileNotFoundError:
            return None, 'missing-recording'
        except _DAMAGE:
            return None, 'conflicting-recording'
        return names, None

    for a in held['audits']:
        found = claims.get(a['match'], [])
        names, problem = (verify(a, found[0]) if len(found) == 1 else
                          (None, 'missing-game' if not found else 'repeated-game'))
        where[a['match'], a['seat']] = names
        if names is None:
            reasons[problem] += 1
    return Attribution(dataset_id(held), where, dict(reasons), dict(invalid))


def _reliability(points, draws):
    """Existing descriptive ECE plus a diagnostic family-cluster interval.

    The bootstrap uses signed probability-minus-outcome mass in each fixed
    bin, normalizing within family exactly as metrics.reliability. Aggregate
    once per family; do not resample individual decisions or mirrored seats.
    """
    result = metrics.reliability(points)
    groups = defaultdict(list)
    for p in points:
        groups[p['family']].append(p)
    n = len(groups)
    for label, row in result.items():
        row.update(support_families=n,
                   observed_label_families=len({p['family'] for p in points if p['target'] == label}),
                   support_status='estimated' if n >= MIN_FAMILIES else 'insufficient-families',
                   interval=None)
    if n < MIN_FAMILIES:
        return result
    require(type(draws) is int and draws >= 100, 'too few bootstrap draws')
    profiles = []
    for family in sorted(groups):
        group = groups[family]
        mass = sum(p['weight'] for p in group)
        bins = defaultdict(float)
        for p in group:
            weight = p['weight']/mass
            for y, label in enumerate(OUTCOMES):
                probability = p['probs'][y]
                key = y*10+min(9, int(probability*10))
                bins[key] += weight*(probability-int(p['target'] == label))
        profiles.append(tuple(bins.items()))
    rng, samples = Random(17), [[] for _ in OUTCOMES]
    for _ in range(draws):
        chosen = Counter(rng.choices(range(n), k=n))
        bins = [0.]*(10*len(OUTCOMES))
        for i, copies in chosen.items():
            for k, value in profiles[i]:
                bins[k] += copies*value
        for y in range(len(OUTCOMES)):
            samples[y].append(min(1., sum(abs(v) for v in bins[10*y:10*(y+1)])/n))
    for label, values in zip(OUTCOMES, samples, strict=True):
        values.sort()
        result[label]['interval'] = dict(low=values[int(.025*draws)], high=values[int(.975*draws)],
                                        families=n, draws=draws, unit='opening-family')
    return result


def _summary(points, draws):
    scores = metrics.outcomes(points)
    support = {}
    for label in OUTCOMES:
        rows = [p for p in points if p['target'] == label]
        support[label] = dict(games=len({p['match'] for p in rows}), families=len({p['family'] for p in rows}))
    enough = scores['families'] >= MIN_FAMILIES
    gain = {}
    for name in points[0]['gains'] if enough else ():
        gain[name] = metrics.paired([dict(family=p['family'], weight=p['weight'], candidate=p['gains'][name],
                                          baseline=0.) for p in points], draws=draws)
    return dict(families=scores['families'], games=len({p['match'] for p in points}), decisions=len(points),
                support=support, **{k: scores[k] for k in ('unresolved_rate', 'win_bounds', 'brier', 'log_loss')},
                reliability=_reliability(points, draws),
                comparison=dict(status='compared' if enough else 'insufficient-families', gain=gain or None))


def phase_equal(points, draws):
    """Conditional observed-stage diagnostics; not the training objective.

    Every represented opening gets equal mass in a scope, then every game,
    then any evaluated seats of that game, then the observed decisions of the
    selected trajectory in that scope. A missing phase is not an observation.
    """
    def coverage(rows):
        return dict(families=len({p['family'] for p in rows}),
                    games=len({p['match'] for p in rows}),
                    trajectories=len({(p['match'], p['seat']) for p in rows}), decisions=len(rows))

    population = coverage(points)

    def summary(rows):
        groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for p in rows:
            groups[p['family']][p['match']][p['seat']].append(p)
        balanced = [dict(p, weight=1/(len(games)*len(seats)*len(trajectory)))
                    for games in groups.values() for seats in games.values()
                    for trajectory in seats.values() for p in trajectory]
        seen = coverage(rows)
        return dict(coverage=dict(observed=seen,
                                  absent={k: population[k]-seen[k] for k in ('families', 'games', 'trajectories')},
                                  outside_decisions=population['decisions']-seen['decisions']),
                    summary=_summary(balanced, draws) if balanced else None)

    first = {}
    phases = defaultdict(list)
    for p in points:
        key = p['match'], p['seat']
        if key not in first or p['tick'] < first[key]['tick']:
            first[key] = p
        phases[p['phase']].append(p)
    return dict(role='diagnostic-only', weighting='opening/game/seat/observed-decision',
                population=population, first_observed=summary(list(first.values())),
                by_phase={phase: summary(phases[phase]) for phase in ('early', 'mid', 'late')})


def report(points, held, games=None, *, known=None, draws=2000):
    """Describe one held partition. points are finished predictions of its rows.

    games are the summaries behind held, already checked against the schedule.
    known names the opponents V was fitted on, None when that is not recorded.
    A positive gain means a smaller error than that baseline on the same rows.
    """
    require(points and held['split'] in ('dev', 'test'), 'diagnose only a held partition')
    from .shards import dataset_id
    if isinstance(games, Attribution):
        if games.dataset != dataset_id(held):
            games = unavailable(held, 'different-attribution-dataset')
        where, reasons, invalid, origin = games.where, games.reasons, games.invalid_records, games.origin
    else:
        # Raw caller-supplied summaries cannot prove attribution, even when
        # their caller claims synthetic source. Only internal archive evidence
        # establishes names in a production report.
        unbound = unavailable(held, 'no-results' if games is None else 'unverified-results')
        where, reasons, invalid, origin = unbound.where, unbound.reasons, unbound.invalid_records, unbound.origin
        _, malformed = _claims(games)
        invalid = dict(malformed)
    groups = {k: defaultdict(list) for k in (*GROUPS, 'opening')}
    unmapped = []
    for p in points:
        # The opening family is part of the audited data and needs no job.
        groups['opening'][p['family']].append(p)
        names = where[p['match'], p['seat']]
        if names is None:
            unmapped.append(p)
            continue
        for kind, name in names.items():
            groups[kind][name].append(p)
    tables = {'by_'+kind: {name: _summary(rows, draws) for name, rows in sorted(table.items())}
              for kind, table in groups.items()}
    for name, row in tables['by_opponent'].items():
        row['seen_in_training'] = None if known is None else name in known
    mapping = dict(trajectories=len(where), mapped=len(where)-sum(reasons.values()), unmapped=reasons)
    if invalid:
        mapping['invalid_records'] = invalid
    return dict(schema=SCHEMA, role='diagnostic-only', split=held['split'], min_families=MIN_FAMILIES,
                mapping=mapping, mapping_evidence=origin,
                reliability=_reliability(points, draws), phase_equal=phase_equal(points, draws), **tables,
                unmapped=_summary(unmapped, draws) if unmapped else None)
