"""Referee-only measurements from the same parent as the on-policy recording."""
import json
from collections import Counter

from four_net import evidence, standard_evidence, terminal
from pi_audit import verified
from pi_explore.evidence import payments
from pi_explore.policy import check_mask
from pi_match import contract
from training.loop import actions, data, identity, observation, proof, representation
from training.loop.protocol import digest, require
from training.referee_data import measure, outcome, schema, seats, tasks

from . import plan


def _ages(doc, seat):
    """Credit a refill and its eventual completion to the age of the issuing decision."""
    ages, decisions = {}, {}
    for d in doc['decisions']:
        if d['seat'] != seat:
            continue
        age = d['x'][-len(observation.FIELDS)+observation.FIELDS.index('age')]*4
        require(age in (1, 2, 3, 4), 'invalid visible age')
        row = ages.setdefault(str(int(age)), dict(decisions=0, multi=0, offered=Counter(), chosen=Counter(),
                                                   issued=0, paid=0, completed=0))
        decisions[d['id']] = row
        row['decisions'] += 1
        row['multi'] += sum(d['mask']) > 1
        row['offered'].update(actions.PRODUCTION[i] for i, ok in enumerate(d['mask']) if ok)
        row['chosen'][actions.PRODUCTION[d['action']]] += 1
    current = None
    for r in doc['execution']:
        if r['seat'] != seat:
            continue
        if r['suggested'] is not None:
            current = decisions[r['decision']]
        for index in r['jobs']:
            j = doc['jobs'][index]
            if j['verb'] == 'train' and j['item'] in actions.LINES:
                current['issued'] += 1
                current['paid'] += j['paid'] is not None
                current['completed'] += j['completed'] is not None
    return ages


def _frames(doc, summary):
    job, final = summary['job'], doc['terminal']
    hz = plan.GAME['hz']
    ticks, expected = 0, [0]
    execution = iter(doc['execution'])
    tape = doc['snapshot']['body']['tape']
    beat = hz*plan.GAME['interval']
    for i, frame in enumerate(tape):
        require(type(frame['ticks']) is int and 0 < frame['ticks'] <= beat
                and (i == len(tape)-1 or frame['ticks'] == beat),
                'unexpected base clock')
        for seat in (1, 2):
            row = next(execution, None)
            require(row and row['tick'] == ticks and row['seat'] == seat
                    and (row['suggested'] is not None) == (ticks % (hz*doc['snapshot']['body']['period']) == 0),
                    'missing execution beat or decision')
        ticks += frame['ticks']
        if ticks < final['tick'] and ticks % (schema.MINUTE_S*hz) == 0:
            expected.append(ticks)
    require(next(execution, None) is None and 0 <= ticks-final['tick'] < tape[-1]['ticks'],
            'wrong terminal clock')
    require([f['tick'] for f in doc['global_frames']] == expected, 'missing referee frames')
    for f in doc['global_frames']:
        schema.check_frame(f)
        require(('minute' if f['tick'] else 'opening') in f['sample_reason'].split('+')
                and f['match_id'] == summary['match'] and f['family'] == job['family']
                and f['split'] == job['split'] and f['context'] == final['context']
                and [r['side'] for r in f['players']] == [1, 2], 'foreign referee frame')


def check(doc, summary, actors, opts):
    """Additional checks after parents._check, for both fresh and cached games."""
    job, final, raw = summary['job'], doc['terminal'], doc['standard']
    seat = job['seat']
    body = doc['snapshot']['body']
    spec = json.loads(body['specification'])
    require(body['version'] == identity.VERSION and body['action_schema'] == actions.ACTIONS_ID
            and body['observation'] == observation.SCHEMA and body['structured'] == representation.SCHEMA_ID
            and contract.ordered_profile(spec['rules'], spec['book']) ==
            contract.ordered_profile(opts['rules'], opts['book']), 'changed interface or profile order')
    expected = tasks.expected(job, entries=actors.entries, engine=actors.engine, salt=plan.SALT,
                              period=opts['period'], rules=digest(opts['rules']), book=digest(opts['book']),
                              stock=plan.GAME['stock'])
    if opts['tasks']:
        expected['players'][str(seat)].update(sample=True, stream=opts['stream'])
    tasks.check(body, expected)
    require(summary['actor'] == actors.entries[job['subject']]['controller']['sha256']
            and summary['opponent_id'] == actors.policy_id(job['opponent'])
            and final['standard'] == digest(raw) and final['damage'] == digest(doc['damage'])
            and type(summary['cpu_ns']) is int and summary['cpu_ns'] > 0, 'wrong land evidence')
    # Keep the original snapshot (and its PPO receipt) intact for later replay.
    attached = terminal.attach(doc['snapshot'], final, doc['global_frames'])
    require(attached['sha256'] == doc['terminal_seal'], 'unbound terminal evidence')
    target = terminal.check(dict(doc, snapshot=attached), summary)
    seats.labels(summary, job)
    _frames(doc, summary)
    require(all(j['id'] == i and j['owner'] in (1, 2) for i, j in enumerate(doc['jobs'])),
            'foreign production job')
    previous = {}
    for d in doc['decisions']:
        check_mask(d['mask'])
        verified._menu(d, previous.get(d['seat']))
        previous[d['seat']] = d
        data._legal(d, 'expert')
        player = body['players'][str(d['seat'])]
        require(d['hz'] == plan.GAME['hz'] and d['tick'] == d['counter']*opts['period']*d['hz']
                and d['behavior'] == player.get('sha256', player['kind'])
                and (d['seat'] == seat or d['outputs'] is None and d['probability'] == 1), 'invalid decision')
    economy = {}
    for side, k in [('subject', seat), ('opponent', job['against'])]:
        counts = evidence.payments(doc, summary, k, side)
        require(counts['accepted'] > 0, 'no executed orders')
        proof_row = standard_evidence.economy(raw, doc['jobs'], doc['execution'], k, final['tick'],
                                              plan.GAME['stock'])
        stats = summary[side]
        require(stats['delivered'] == proof_row['delivered'] and stats['income'] == sum(proof_row['delivered'])
                and all(stats['produced'].get(n, 0) >= v for n, v in proof_row['produced'].items()),
                'wrong economic outcome')
        economy[side] = proof_row
    lines = payments(doc, summary, set())
    first = next((e['tick'] for e in doc['damage'] if e['damage'] > 0 and
                  {measure.owner_of(e['actor']), measure.owner_of(e['target'])} == {1, 2}), None)
    require(first is None or 0 <= first <= final['tick'], 'combat after end')
    return dict(match=summary['match'], family=job['family'], reverse=job['reverse'], opponent=job['opponent'],
                subject=job['subject'], outcome=target, ending=summary['ending'], seconds=summary['seconds'],
                timeout=outcome.CLOCK.get(summary['ending']),
                first_combat_s=None if first is None else first/plan.GAME['hz'],
                cpu_ns=summary['cpu_ns'], economy=economy, ages=_ages(doc, seat), **lines)


def diagnostics(root, actors, rows, opts, budget):
    details = []
    for s in rows:
        budget.room()
        _, doc = proof.evidence(root, actors, s)
        details.append(check(doc, s, actors, opts))
        del doc
    return details


def episodes(audits, rows):
    """Bind each audit, including trajectories without any training rows, to the terminal clock."""
    for audit, row in zip(audits, rows, strict=True):
        job = row['job']
        require(audit['match'] == audit['continuation'] == row['match']
                and audit['source'] == row['source'] == 'sim'
                and all(audit[k] == job[k] for k in ('seat', 'seed', 'family', 'split'))
                and audit['stop'] == row['seconds']*plan.GAME['hz'], 'unbound episode or terminal clock')


def support(outcomes, stats, details, cfg):
    """Report every independent reason, including when several gates fail together."""
    require(stats['episodes'] == stats['attempted_families'] == len(details) == 12
            and len({r['family'] for r in details}) == 12 and stats['censored'] == outcomes['unresolved']
            and stats['families'] == 12-stats['censored'], 'incomplete training batch')
    holds = list(outcomes['hold']) + standard_evidence.holds(details)
    if stats['families'] < cfg['min_families']:
        holds.append('too-few-openings')
    if stats['censored'] > cfg['max_censored']*stats['episodes']:
        holds.append('insufficient-terminal-coverage')
    if not any(r['policy_paid_decisions'] and r['outcome'] != 'unresolved' for r in details):
        holds.append('no-executed-policy-payment')
    if any(r['policy_lines']['accepted'] != r['policy_lines']['issued'] for r in details):
        holds.append('rejected-policy-line')
    return holds


def efficiency(details):
    def rate(rows):
        seconds = sum(r['cpu_ns'] for r in rows)/1e9
        labeled = [r for r in rows if r['outcome'] != 'unresolved']
        paid = sum(bool(r['policy_paid_decisions']) for r in labeled)
        return dict(cpu_seconds=seconds, labeled=len(labeled), paid_labeled=paid,
                    labeled_per_cpu_hour=3600*len(labeled)/seconds, paid_labeled_per_cpu_hour=3600*paid/seconds)
    return dict(total=rate(details), opponents={n: rate([r for r in details if r['opponent'] == n])
                                               for n in sorted({r['opponent'] for r in details})})
