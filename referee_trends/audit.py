"""Linux-only prefix verification. Read named open records and nothing from a running queue."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from stat import S_ISDIR
from pathlib import Path
import re
import zlib

from continuity.source import Prefix, equal
from rolling.snapshot import independent
from training.loop import pool
from training.loop.protocol import digest, fingerprint, require
from training.open_parallel import safeio
from training.referee_data import batches, outcome, package, schema

from . import FAMILIES, ROLES, gaps, measured, paired


class _Part(Prefix):
    """Keep compact observations during the existing review. Never reread the full archive."""
    def __init__(self, home, split):
        self.parents = []
        super().__init__(home, ROLES[split], FAMILIES)

    def game(self, job):
        record, summary, evidence, stored = super().game(job)
        try:
            game = paired.parent(job, summary, evidence, hz=self.frozen.clocks()[job['case']['name']],
                                 period=self.settings['period'])
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            raise ValueError(f'invalid-seat-evidence/{self.split}/{len(self.parents)+1}: {exc}') from exc
        self.parents.append(game)
        return record, summary, evidence, stored


@dataclass(frozen=True)
class _Pinned:
    """Only measured files that survived the native prefix review. Never serialize a source path."""
    inputs: object
    path: Path
    match: dict
    content: str

    def read(self):
        return self.inputs.archive(self.path, self.content)['result']


def _measurements(part, cache, retained):
    coverage, files = measured.Coverage(), []
    for index, (record, game) in enumerate(zip(part.records, part.parents, strict=True), 1):
        if cache is None:
            coverage.missing.append(index)
            continue
        item = dict(family=record['family'], sha256=record['snapshot'])
        identity = cache.identity(item, salt=part.frozen.salt, fixture=False)
        try:
            path = part.inputs.pin(cache.path(identity), single=True)
        except FileNotFoundError:
            coverage.missing.append(index)
            continue
        # Read via the same descriptor-relative checks as the parent files. An existing damaged
        # or linked file is never treated as an absent measurement, or replaced by a replay.
        try:
            files.append((index, record['job'], safeio.describe(path, part.inputs.stamp(path))))
            body = part.inputs.archive(path)
            require(set(body) == {'identity', 'result'} and set(body['result']) == {'match', 'labels', 'frames', 'events'},
                    'unexpected cache members')
            equal(body['identity'], identity, 'cache identity')
            coverage.add(game, record, body['result'], part.frozen)
        except (ValueError, OSError, KeyError, TypeError, IndexError, EOFError, zlib.error) as exc:
            raise ValueError(f'invalid-global-measurement/{part.split}/{index}: {exc}') from exc
        if retained is not None:
            retained.append(_Pinned(part.inputs, path, body['result']['match'], digest(body)))
        del body
    return coverage, digest(files) if files else None


def _report(part, coverage, files_digest):
    counts, natural = Counter(decided=0, draw=0, unresolved=0, invalid=0), set()
    for game in part.parents:
        s = game.summary
        labels = outcome.outcomes(dict(status=s['status'], winners=s['winners'], reason=s['ending']), (1, 2))
        label = labels[game.job['seat']][0]
        if label in ('win', 'loss', 'draw'):
            natural.add(game.job['family'])
        counts['decided' if label in ('win', 'loss') else label] += 1
    return dict(parents=len(part.records), families=len(part.origin['families']), natural_families=len(natural),
                outcomes=counts, unresolved_share=counts['unresolved']/len(part.records),
                proof_roles=Counter('+'.join(sorted(r['proofs'])) for r in part.records),
                opponents=Counter(g.job['opponent'] for g in part.parents),
                paired=paired.coverage(part.parents),
                global_measurements=dict(coverage.report(), files_digest=files_digest))


def review(home, accepted, *, cache=None, retained=None, checked_parts=None):
    """Require the controller's prior independent acceptance for each role. No self-approval."""
    require(set(accepted) in ({'train', 'dev'}, set(ROLES))
            and all(map(fingerprint, accepted.values())) and len(set(accepted.values())) == len(accepted),
            'expected distinct accepted train, dev and optional calibration prefixes')
    require(re.fullmatch(r'open-reference-v2-[a-f0-9]{16}', Path(home).name),
            'expected registered open-reference-v2 study directory')
    parts = {}
    for split in ROLES:
        if split in accepted:
            part = parts[split] = _Part(home, split)
            part.review(accepted[split])
    independent(parts)
    frozen = parts['train'].frozen
    requested = cache is not None
    if requested:
        try:
            require(S_ISDIR(safeio.info(cache).st_mode), 'expected existing cache directory')
        except FileNotFoundError:
            if retained is None:
                raise
            cache = None
        else:
            cache = batches.Cache(cache, 'v4')
    reports, matches = {}, []
    for split, part in parts.items():
        measured_part, files_digest = _measurements(part, cache, retained)
        matches.extend(measured_part.matches)
        reports[split] = _report(part, measured_part, files_digest)
    if matches:
        package.check_matches(matches, frozen.salt)
    for part in parts.values():
        part.inputs.check()
    shortfall = gaps({s: r['natural_families'] for s, r in reports.items()})
    for split in ROLES:
        if split not in parts:
            shortfall['holds'].append('no-approved-prefix/'+split)
            continue
        global_facts = reports[split]['global_measurements']
        if global_facts['missing_positions']:
            shortfall['holds'].append('missing-global-measurements/'+split)
        if global_facts['measured_parents']:
            if not all(global_facts['observed_grid_rows'].values()):
                shortfall['holds'].append('missing-grid-channels/'+split)
            for w, facts in global_facts['windows_s'].items():
                if not facts['observed_rows']['population.used']:
                    shortfall['holds'].append(f'no-global-population-window/{split}/{w}')
        if reports[split]['outcomes']['invalid']:
            shortfall['holds'].append('invalid-outcomes/'+split)
        if reports[split]['unresolved_share'] > shortfall['limits']['max_unresolved']:
            shortfall['holds'].append('unresolved-over-limit/'+split)
    if checked_parts is not None:
        require(not checked_parts, 'expected empty prefix result')
        checked_parts.update(parts)  # expose only reviewed paths, parents and pinned receipts to the coordinator
    case, = frozen.plan['cases']
    return dict(status='DIAGNOSTIC_ONLY', case=case['name'], population_cap=case['game']['cap'],
                evidence_checked=True, version=schema.V4.package, build=frozen.engine,
                engine=schema.V4.engine['revision'], study=frozen.id, prefixes=accepted, splits=reports,
                reservation_checked=True, cache_requested=requested, cache_found=cache is not None,
                diagnostic_code=pool._tree(Path(__file__).parent), feature_schema=schema.FEATURE_SCHEMA,
                gaps=shortfall, probability_scores=None)
