"""Compare single legal interventions under the same continuation policy."""
from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from . import comparison, identity
from .actions import ACTIONS, LINES
from .protocol import OUTCOMES, digest, fingerprint, require
from .rewards import bounds, terminal
from .splits import PARTITIONS, RESERVED_SEEDS, partition

ATTEMPT = ('action', 'target', 'match', 'final', 'order_digest', 'stop')
EXECUTION = comparison.EXECUTION
LEGACY_EXECUTION = 'ab.loop.q-execution.v1'  # totals only, cannot show where two arms diverged
# v2 existed only on the unmerged branch of PR 45. It ignored refunded buildings, so it is not read.


def _production(action):
    # The stable action schema uses production × posture; opt-in extra
    # positions are explicit train/research/combined production actions.
    return action >= len(ACTIONS) or ACTIONS[action][0] != 'base'


def _execution(child, seat, start, rowmark, jobmark, action, complete):
    """Actual first-intervention-window receipts; only the referee sees them."""
    accepted, submitted = [], 0
    for row in child.ledger.rows[rowmark:]:
        if row['seat'] != seat:
            continue
        for order, receipt in zip(row['issued'], row['receipts'], strict=True):
            submitted += 1
            if receipt['accepted']:
                accepted.append([row['tick']-start, order])
    paid, lines, trace = [], [], []
    for job in child.ledger.jobs[jobmark:]:
        if job['owner'] != seat or job['paid'] is None:
            continue
        # These totals describe train/research only. charged and turns also
        # cover buildings and renewals. Trade and repairs stay unsupported.
        entry = [job['tick']-start, job['paid']-start, job['actor'],
                 job['verb'], job['item'], job['cost']]
        paid.append(entry)
        if job['verb'] == 'train' and job['item'] in LINES:
            lines.append(entry)
            trace.append([job['tick']-start, job['paid']-start, job['item'], job['actor']])
    return (dict(schema=EXECUTION, stop=child.session.tick, complete=complete,
                 production=_production(action), submitted=submitted, accepted=len(accepted),
                 rejected=submitted-len(accepted), accepted_digest=digest(sorted(accepted, key=digest)),
                 paid=len(paid), paid_digest=digest(sorted(paid, key=digest)),
                 line_paid=len(lines), line_paid_digest=digest(sorted(lines, key=digest)),
                 ending=None, **_payments(child, seat, start, rowmark, len(child.ledger.rows))),
            sorted(trace, key=digest))


def _payments(child, seat, start, first, last):
    """The turns of the window as they stand now. A later refund changes them."""
    own = [(row, costs) for row, costs in zip(child.ledger.rows[first:last], child.ledger.charges[first:last],
                                              strict=True) if row['seat'] == seat]
    rows, charges = [r for r, _ in own], [c for _, c in own]
    return dict(charged=comparison.charged(charges), turns=comparison.turns(rows, charges, start))


def valid_execution(row, tick):
    if not isinstance(row, dict) or type(tick) is not int or type(row.get('stop')) is not int:
        return False
    e = row.get('execution')
    keys = ('submitted', 'accepted', 'rejected', 'paid', 'line_paid')
    fields = {'schema', 'stop', 'complete', 'production', 'accepted_digest', 'paid_digest',
              'line_paid_digest', *keys}
    if not isinstance(e, dict) or e.get('schema') not in (EXECUTION, LEGACY_EXECUTION):
        return False
    current = e['schema'] == EXECUTION
    return (set(e) == fields | ({'charged', 'turns', 'ending'} if current else set())
            and type(e['stop']) is int and tick < e['stop'] <= row['stop']
            and type(e['complete']) is bool and type(e['production']) is bool
            and (e['complete'] or (e['stop'] == row['stop'] and row.get('target') == 'unresolved'))
            and type(row['action']) is int and row['action'] >= 0
            and e['production'] == _production(row['action'])
            and all(type(e[k]) is int and e[k] >= 0 for k in keys)
            and e['accepted']+e['rejected'] == e['submitted']
            and e['line_paid'] <= e['paid'] <= e['accepted']
            and all(fingerprint(e[k+'_digest']) and (e[k] == 0) == (e[k+'_digest'] == digest([]))
                    for k in ('accepted', 'paid', 'line_paid'))
            and (not current or type(e['charged']) is int and 0 <= e['charged'] <= e['accepted']
                 and comparison.valid_turns(e, e['stop']-tick)))


def execution_group(attempts, tick):
    """Comparability of recorded receipts, never a terminal/label decision."""
    if not attempts or not all(valid_execution(r, tick) and r['execution']['complete'] for r in attempts):
        return dict(status='unknown')
    rows = [r['execution'] for r in attempts]
    return dict(status='complete', production=any(r['production'] for r in rows),
                **{k+'_variants': len({r[k+'_digest'] for r in rows})
                   for k in ('accepted', 'paid', 'line_paid')})


def attempt_record(r):
    # Legacy evidence lacks execution entirely. Its outcome claims remain
    # independently checkable, but execution diagnostics are unknown.
    out = {k: r[k] for k in ATTEMPT}
    if 'execution' in r:
        out['execution'] = r['execution']
    return out


def production_effect(runner, seat, choices):
    """Compare new line purchases before the next decision, not nominal labels.

    This is a post-decision audit only. It never appears in an observation. A
    contact without any variation in paid production cannot supervise a
    production contrast. Keep its receipt even when no continuation is run.
    """
    start, trace, signatures = runner.session.tick, [], []
    for index in choices:
        child = runner.fork()
        rows, jobs = len(child.ledger.rows), len(child.ledger.jobs)
        child.step({seat: index})
        while (not child.session.done and seat in child.session.active
               and child.session.tick < child.next_tick[seat]):
            child.step()
        effect, paid = _execution(child, seat, start, rows, jobs, index, True)
        signatures.append(effect['line_paid_digest'])
        trace.append(dict(action=index, paid=paid, paid_digest=effect['line_paid_digest'],
                          stop=child.session.tick))
        del child
    variants = len(set(signatures))
    return dict(variants=variants, choices=trace)


def intervene(runner, seat, choices, *, until=None):
    """Each sibling starts at exactly the same pre-decision observation.

    A finite horizon is for diagnostics. The model never turns a censored
    difference into a Q label. All other seats recompute their own responses.
    """
    preview = runner.preview(seat)
    mask = preview['mask']
    choices = list(choices)
    require(len(choices) >= 2 and all(type(k) is int and 0 <= k < len(mask) and mask[k]
            for k in choices) and len(choices) == len(set(choices)), 'need distinct legal branches')
    initial = runner.snapshot()['sha256']
    now = runner.session.tick
    require(until is None or type(until) is int and until > now, 'invalid branch clock')
    rows = []
    for k in choices:
        child = runner.fork()
        start = len(child.decisions)
        rowmark, jobmark = len(child.ledger.rows), len(child.ledger.jobs)
        execution = window = None
        while not child.session.done and (until is None or child.session.tick < until):
            ticks = None if until is None else min(child.session.interval_ticks, until-child.session.tick)
            child.step({seat: k} if child.session.tick == now else {}, ticks=ticks)
            if execution is None:
                complete = (child.session.done or seat not in child.session.active
                            or child.session.tick >= child.next_tick[seat])
                if complete or (until is not None and child.session.tick >= until):
                    execution, _ = _execution(child, seat, now, rowmark, jobmark, k, complete)
                    window = len(child.ledger.rows)
        first = next(d for d in child.decisions[start:] if d['seat'] == seat)
        require(first['x'] == preview['x'] and first['state'] == preview['state']
                and first['mask'] == mask and first['action'] == k
                and first['forced'], 'intervention mismatch')
        label = child.label(seat) if child.session.done else 'unresolved'
        require(execution is not None, 'missing intervention receipt window')
        # A payment can still be refunded after the window. Read its final state.
        execution.update(ending=comparison.ending(child.session) if child.session.done else None,
                         **_payments(child, seat, now, rowmark, window))
        rows.append(dict(start=initial, tick=now, seat=seat, family=runner.family, seed=runner.seed,
                         parent=runner.branch, match=child.branch,
                         source='sim-branch' if runner.source == 'sim' else runner.source,
                         split=runner.partition, action=k, target=label, score=terminal(label),
                         x=preview['x'], state=preview['state'], mask=mask, stop=child.session.tick,
                         decision=first['id'], expert=preview['expert'], suggested=preview['suggested'],
                         continuation=identity.match(runner._header()),
                         order_digest=digest([first['issued'], first['mandate']]), final=child.session.checksum,
                         execution=execution))
    require(initial == runner.snapshot()['sha256'], 'parent mutated')
    return rows


def audit_identity(a, *, split=None, salt=None):
    """An actual Q intervention identity, not an arbitrary truthy ID."""
    if not isinstance(a, dict):
        return False
    family, seed = a.get('family'), a.get('seed')
    return (isinstance(family, str) and bool(family.strip()) and '\0' not in family
            and type(seed) is int and seed >= 0 and seed not in RESERVED_SEEDS
            and a.get('split') in PARTITIONS and (split is None or a['split'] == split)
            and (salt is None or a['split'] == partition(family, salt))
            and a.get('source') in ('sim-branch', 'synthetic')
            and type(a.get('seat')) is int and a['seat'] > 0
            and type(a.get('tick')) is int and a['tick'] >= 0
            and all(fingerprint(a.get(k)) for k in ('match', 'start', 'continuation')))


def valid_attempt(a, t):
    """Check one attempted branch against its actual parent, seat and clock."""
    if not isinstance(t, dict):
        return False
    action = t.get('action')
    return (type(action) is int and action >= 0 and t.get('target') in OUTCOMES
            and t.get('match') == digest([a['match'], a['tick'], [(a['seat'], action)]])
            and fingerprint(t.get('order_digest')) and fingerprint(t.get('final'))
            and type(t.get('stop')) is int and t['stop'] > a['tick'])


def audit_gap(a, *, split=None, salt=None):
    """Shared structural/provenance validation for the dataset and coverage."""
    if not audit_identity(a, split=split, salt=salt):
        return 'no-identity'
    trials, legal = a.get('attempts'), a.get('legal')
    if not (isinstance(legal, list) and legal and all(type(k) is int and k >= 0 for k in legal)
            and legal[0] == 0 and legal == sorted(set(legal))):
        return 'no-legal-menu'
    if not isinstance(trials, list) or not trials:
        return 'no-attempts'
    if len(trials) < 2 or type(a.get('count')) is not int or a['count'] != len(trials):
        return 'incomplete-siblings'
    if not all(isinstance(t, dict) and fingerprint(t.get('final'))
               and type(t.get('stop')) is int and t['stop'] > a['tick'] for t in trials):
        return 'no-terminal-evidence'
    if not all(valid_attempt(a, t) for t in trials):
        return 'invalid-attempt'
    if any('execution' in t and not valid_execution(t, a['tick']) for t in trials):
        return 'invalid-execution-evidence'
    if not (all(t['action'] in legal for t in trials)
            and len({t['action'] for t in trials}) == len({t['order_digest'] for t in trials}) == len(trials)
            and a.get('censored') is any(t['target'] == 'unresolved' for t in trials)):
        return 'inconsistent-audit'
    recorded_bounds = a.get('bounds')
    if not (isinstance(recorded_bounds, dict)
            and all(isinstance(v, list) and all(type(x) in (int, float) for x in v)
                    for v in recorded_bounds.values())
            and recorded_bounds == {str(t['action']): list(bounds(t['target'])) for t in trials}):
        return 'inconsistent-bounds'
    if 'comparison' in a:
        if a['comparison'] != comparison.compare(trials):
            return 'inconsistent-comparison'
    elif any(t.get('execution', {}).get('schema') == EXECUTION for t in trials):
        # Only recordings from before this rule may lack the verdict.
        return 'missing-comparison'
    return None


def q_support(index):
    """The Q counts an index can prove from its audits alone. Its own totals are not used.

    An audit that fails validation counts as unverified, like one from before the comparison rule.
    """
    audits = [a for c in index['chunks'] for a in c['audits']]
    valid = [a for a in audits if audit_gap(a, split=index['split'], salt=index['salt']) is None]
    out = comparison.counts(valid)
    out['unverified'] += len(audits)-len(valid)
    return dict(out, samples=sum(len(comparison.labelled(a)) for a in valid),
                families=len({a['family'] for a in valid if comparison.labelled(a)}))


def audit_claims(a, *, split=None, salt=None):
    """Even a partial audit can carry individually checkable terminal claims.

    Never promote malformed IDs or a bare target/final claim into evidence.
    A complete menu is needed for coverage, not for checking one branch's
    independently bound receipt against another complete receipt.
    """
    if not audit_identity(a, split=split, salt=salt) or not isinstance(a.get('attempts'), list):
        return []
    return [dict(t, parent=a['match'], tick=a['tick'],
                 **{k: a[k] for k in ('start', 'seat', 'family', 'seed', 'split')})
            for t in a['attempts'] if valid_attempt(a, t)]


def intervention_audit(batch, report):
    first = batch[0]
    audit = {k: first[k] for k in ('source', 'family', 'split', 'seed', 'tick', 'continuation')}
    audit.update(match=first['parent'], legal=[k for k, ok in enumerate(first['mask']) if ok])
    return dict(audit, **report, count=len(batch), attempts=[attempt_record(r) for r in batch])


def intervention_conflicts(points):
    """One deterministic parent/decision clock/seat cannot be two starts."""
    groups = defaultdict(list)
    for t in points:
        if (isinstance(t, dict) and fingerprint(t.get('parent')) and fingerprint(t.get('start'))
                and type(t.get('tick')) is int and t['tick'] >= 0
                and type(t.get('seat')) is int and t['seat'] > 0):
            groups[t['parent'], t['tick'], t['seat']].append(t)
    return [('different-start-for-one-intervention', digest(key), batch)
            for key, batch in groups.items() if len({t['start'] for t in batch}) > 1]


def conflicts(trials):
    """Contradictory evidence as (reason, identity digest, members).

    Session.checksum covers the opening and every frame, so equal checksums are
    the same finished session. It has one stop, one ending per seat and one kind
    of ending overall. Different actions may share it, and seats may win and lose.
    Its full checksum also binds the opening seed. One exact recording cannot
    be two independent families/partitions. Order digests and outcome labels
    alone do NOT establish a recording alias. A None stop is not compared.
    """
    sessions, matches = defaultdict(list), defaultdict(list)
    points = []
    for t in trials:
        if (isinstance(t, dict) and fingerprint(t.get('final')) and type(t.get('seat')) is int
                and t['seat'] > 0 and t.get('target') in OUTCOMES
                and (t.get('stop') is None or type(t['stop']) is int and t['stop'] > 0)):
            sessions[t['final']].append(t)
            # The branch identity is bound to its real parent, clock, seat
            # and action, not merely an arbitrary match-shaped digest.
            if (fingerprint(t.get('parent')) and type(t.get('tick')) is int and t['tick'] >= 0
                    and type(t.get('action')) is int and t['action'] >= 0
                    and t.get('match') == digest([t['parent'], t['tick'], [(t['seat'], t['action'])]])):
                matches[t['match'], t['seat']].append(t)
                points.append(t)
    found = []
    for final, batch in sessions.items():
        seats = defaultdict(set)
        for t in batch:
            seats[t['seat']].add(t['target'])
        kinds = {'decided' if t['target'] in ('win', 'loss') else t['target'] for t in batch}
        if any(len(v) > 1 for v in seats.values()):
            found.append(('different-result-for-one-seat', final, batch))
        elif len(kinds) > 1:
            found.append(('different-kind-of-ending', final, batch))
        if len({t['stop'] for t in batch if t.get('stop') is not None}) > 1:
            found.append(('different-stop', final, batch))
        origins = {(t['family'], t['seed'], t['split']) for t in batch
                   if isinstance(t.get('family'), str) and t['family'].strip()
                   and type(t.get('seed')) is int and t['seed'] >= 0 and t.get('split') in PARTITIONS}
        if len(origins) > 1:
            found.append(('different-opening-for-one-recording', final, batch))
    for (match, seat), batch in matches.items():
        for field, reason in (('target', 'different-result-for-one-branch'),
                              ('final', 'different-final-for-one-branch'),
                              ('stop', 'different-stop-for-one-branch')):
            if len({t[field] for t in batch if t.get(field) is not None}) > 1:
                found.append((reason, match, batch))
    found.extend(intervention_conflicts(points))
    return found


def consistent(trials):
    """Refuse every group involved. No side of a contradiction can be trusted."""
    found = conflicts(trials)
    if found:
        reason, final, batch = found[0]
        seen = ', '.join(sorted({f"seat {t['seat']} action {t.get('action')} {t['target']}@{t.get('stop')}"
                                 for t in batch}))
        require(False, f'contradictory terminal evidence/{reason}/{final[:12]}: {seen}')


def paired_labels(rows):
    """Label only arms proven to differ in execution; report every other set separately."""
    rows = list(rows)
    groups = defaultdict(list)
    for row in rows:
        require(isinstance(row, dict) and fingerprint(row.get('start'))
                and type(row.get('seat')) is int and row['seat'] > 0, 'invalid branch label')
        groups[row['start'], row['seat']].append(row)
    require(groups, 'no counterfactuals')
    labels, reports = [], []
    for (start, seat), batch in groups.items():
        keys = ('parent', 'tick', 'family', 'seed', 'split', 'x', 'state', 'mask', 'continuation',
                'source', 'expert', 'suggested')
        require(len({digest([r[k] for k in keys]) for r in batch}) == 1, 'incomparable branches')
        require(all(type(r.get('action')) is int and fingerprint(r.get('match'))
                    and fingerprint(r.get('order_digest')) for r in batch), 'invalid branch label')
        require(len(batch) >= 2 and len({r['action'] for r in batch}) == len(batch)
                and len({r['match'] for r in batch}) == len(batch)
                and len({r['order_digest'] for r in batch}) == len(batch),
                'duplicated or missing alternative')
        for r in batch:
            a = r['action']
            require(type(a) is int and 0 <= a < len(r['mask']) and r['mask'][a] and
                    terminal(r['target']) == r['score'] and fingerprint(r['final']),
                    'invalid branch label')
        require(all(valid_execution(r, r['tick']) for r in batch if 'execution' in r),
                'invalid intervention evidence/invalid-execution-evidence')
        censored = any(r['score'] is None for r in batch)
        report = dict(start=start, seat=seat, censored=censored,
                      bounds={str(r['action']): list(bounds(r['target'])) for r in batch},
                      comparison=comparison.compare(batch))
        reason = audit_gap(intervention_audit(batch, report))
        require(reason is None, 'invalid intervention evidence/'+str(reason))
        reports.append(report)
        kept = report['comparison']['actions']
        labels.extend(dict(r, weight=1/len(kept)) for r in batch if r['action'] in kept)
    consistent(rows)
    return labels, reports


def regret(rows, scorer):
    labels, reports = paired_labels(rows)
    by_start = defaultdict(list)
    for r in labels:
        by_start[r['start'], r['seat']].append(r)
    losses = []
    for batch in by_start.values():
        scores = scorer.infer(batch[0]['x'], batch[0]['mask'], state=batch[0]['state'])['q']
        best = max(batch, key=lambda r: (scores[r['action']], -r['action']))
        losses.append(max(r['score'] for r in batch)-best['score'])
    return dict(starts=len(reports), resolved=len(losses), mean_sample_regret=fmean(losses) if losses else None)
