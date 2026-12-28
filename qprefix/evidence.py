"""Reconstruct Q from the exact accepted games, including empty and censored parents."""
from __future__ import annotations

from collections import Counter

from tools import loop_support
from training.loop import branches, comparison, data, evaluation, games, integrity
from training.loop.protocol import NATURAL, digest, fingerprint, require
from training.open_data import proofs, sheet

from .plan import PARENTS, RESEARCH, SPLITS, budget, frozen, review_window


def _execution(row):
    """A v3 receipt must be interpretable even for an arm without a label."""
    e = row.get('execution')
    require(branches.valid_execution(row, row['tick']) and e['schema'] == comparison.EXECUTION,
            'missing or invalid v3 execution')
    require((row['target'] != 'unresolved') == (e['ending'] in NATURAL)
            and type(row['score']) is not bool, 'branch result contradicts its cause')
    paid_turns = 0
    for _, orders, paid, notes in e['turns']:
        require(fingerprint(orders) and fingerprint(paid), 'invalid turn digest')
        require(orders != comparison.NOTHING or (paid == comparison.NOTHING and not notes),
                'receipt without an order')
        require('refunded-payment' not in notes or paid != comparison.NOTHING, 'refund without a debit')
        paid_turns += paid != comparison.NOTHING
    require(paid_turns <= e['charged'], 'more paid turns than debits')
    require(e['paid'] <= e['charged'] or any('unpriced-order' in r[3] for r in e['turns']),
            'unexplained payment count')


def _dataset(part, starts, endings):
    # snapshot.verify has just checked the parent tape, seat, continuation, planned
    # alternatives, probe, matching evidence, recording and proof of every job.
    # Read the same bound recording again, retaining only its small fork groups.
    groups = []

    def ending(final, stop, cause):
        require(endings.setdefault(final, (stop, cause)) == (stop, cause),
                'one recording has different stop or cause')

    for parent, summary in zip(part.records, part.summaries, strict=True):
        stored = part.read(part.root/'games'/parent['artifact']/'recording.json.gz', parent['recording'])
        ending(parent['hash'], stored['value'][0][1]['stop'], summary['ending'])
        for group in stored['q']:
            r = group[0]
            require(r['start'] not in starts, 'repeated intervention start')
            starts.add(r['start'])
            for name in ('expert', 'suggested'):
                data._legal(r, name)
            require(all(type(k) is int for k in r['state']['choices']), 'invalid menu choices')
            for arm in group:
                _execution(arm)
                ending(arm['final'], arm['stop'], arm['execution']['ending'])
            groups.append(group)
    part.inputs.check()
    if not groups:
        require(not part.forks and not any(map(integrity.branched, part.summaries)), 'missing interventions')
        return None
    ds = data.dataset('q', episodes=groups, reference=part.origin['reference'], engine=part.frozen.engine,
                      salt=part.frozen.salt, split=part.split)
    require(digest(ds['audits']) == digest(part.forks), 'other intervention audits')
    integrity.admit(ds, games=part.summaries)
    return ds


def _partition(part, ds, need, expected, limits):
    """Recount what was actually attempted and which independent families changed result."""
    split, audits = part.split, part.forks
    chunks = [dict(match=a['match'], family=a['family'], audits=[a]) for a in audits]
    index = dict(split=split, salt=part.frozen.salt, chunks=chunks)
    support = branches.q_support(index)
    contrasts = Counter(a['family'] for a in audits if comparison.separated(a))
    require(sum(contrasts.values()) == support['contrasts'] and len(contrasts) == support['contrast_families'],
            'contrast tally mismatch')
    cover = evaluation.q_coverage(audits, split, salt=index['salt'])
    require(cover['status'] in ('complete', 'empty') and not cover['total']['rejected_groups']
            and cover['total']['labels'] == support['samples'] == (len(ds['rows']) if ds else 0)
            and cover['total']['labeled_families'] == support['families'], 'incomplete Q audit')
    # Only the registered first positions count. A later proof cannot fill a hole.
    positions = [i for i, r in enumerate(part.records, 1) if proofs.FORKS in r['proofs']]
    missing = sorted(set(range(1, need+1))-set(positions))
    verified = dict(support, required_proofs=need, proved=need-len(missing))
    require(digest(verified) == digest(expected), 'snapshot support mismatch')
    reasons = [r+'/'+split for r in comparison.holds(support, split, **limits)]
    if missing:
        reasons.append('unproved-forks/'+split)
    if not audits:
        reasons.append('no-intervention-opportunities/'+split)
    denominator = support['comparable']+support['undecided']
    detail = loop_support._contrasts(part.summaries, index)
    refused = Counter(reason for a in audits for reason in a['comparison']['refused'].values())
    report = dict(parents=len(part.records), families=len(part.origin['families']),
                  parent_only_proofs=len(part.records)-len(positions), full_proof_positions=positions,
                  missing_proof_positions=missing, support=verified, contrast_groups_by_family=dict(contrasts),
                  undecided_denominator=denominator,
                  undecided_rate=support['undecided']/denominator if denominator else None,
                  untriggered_parents=sum(not integrity.branched(s) for s in part.summaries),
                  refusals=dict(refused), contrasts=detail, coverage=cover,
                  dataset=digest(ds) if ds else None, games=digest(part.summaries))
    return report, reasons, index


def _train_window(part, s):
    """Report the four preregistered families even if the approved prefix ends earlier."""
    first, stop, assigned = review_window(s)
    rows = []
    for i in range(first, stop):
        seed = assigned['train'][i]
        family = games.family(seed)
        positions = list(range(i*PARENTS+1, (i+1)*PARENTS+1))
        seen = [p for p in positions if p <= len(part.records)]
        require(len(seen) in (0, PARENTS) and all(part.jobs[p-1]['family'] == family for p in seen),
                'wrong registered train positions')
        proved = [p for p in seen if proofs.FORKS in part.records[p-1]['proofs']]
        groups = [a for a in part.forks if a['family'] == family]
        facts = comparison.counts(groups) if seen else None
        rows.append(dict(seed=seed, family=family, positions=positions, accepted_parents=len(seen),
                         missing_parent_positions=sorted(set(positions)-set(seen)), proved=len(proved),
                         missing_proof_positions=sorted(set(positions)-set(proved)), support=facts,
                         contrast_observed=bool(facts['contrasts']) if seen else None))
    return rows


def inspect(store, key, *, device='cpu'):
    """Require the externally retained rolling snapshot id. Never open calibration or test."""
    from rolling import snapshot

    require(fingerprint(key), 'snapshot sha256 required')
    saved = store.load(store.root/'snapshots'/(key+'.json.gz'), key)
    require(set(saved['selected']) == set(SPLITS), 'only train and dev may be selected')
    body, parts = snapshot.verify(store, key)
    s = frozen()
    plan = parts['train'].frozen.plan
    require(any(digest(plan) == digest(p) for _, mode, p in sheet.variants(s) if mode == sheet.FULL),
            'Q requires a registered full v2 plan')
    fixed = budget(s, device=device)
    limits = loop_support._limits(plan, 'q')
    datasets, reports, reasons, indexes = {}, {}, [], []
    starts, endings = set(), {}
    for split in SPLITS:
        part = parts[split]
        ds = datasets[split] = _dataset(part, starts, endings)
        expected = body['heads']['q']['support'][split]
        report, holds, index = _partition(part, ds, fixed['proof_parents'][split], expected, limits)
        reports[split] = report
        reasons.extend(holds)
        indexes.append((index, part.summaries))
    integrity.separate(*indexes)  # also compares the final checksums of untriggered parents
    if all(datasets.values()):
        data.compatible(*datasets.values())
    train = reports['train']
    gap = max(0, limits['min_families']-train['support']['contrast_families'])
    minimum = max(PARENTS*gap, fixed['proof_parents']['train']-train['parents'])
    warnings = []
    if reports['dev']['support']['contrast_families'] < limits['min_families']:
        warnings.append('small-dev-contrast-sample')
    for split, report in reports.items():
        strata = report['contrasts']['strata']
        if sum(row['different'] > 0 for row in strata.values()) == 1 < len(strata):
            warnings.append('contrast-from-one-opponent/'+split)
    audit = dict(schema='ab.qprefix.audit.v2', status='BLOCKED' if reasons else 'RESEARCH_READY',
                 snapshot=key, study=body['study'], selected=body['selected'], rolling_code=snapshot.code(),
                 budget=fixed,
                 partitions=reports, reasons=sorted(set(reasons)), warnings=warnings,
                 train_window=_train_window(parts['train'], s), missing_train_contrast_families=gap,
                 minimum_new_train_parents=minimum, **RESEARCH)
    return audit, parts, datasets
