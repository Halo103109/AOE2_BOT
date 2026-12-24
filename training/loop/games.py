"""Shared schedules and recording for reference data, PPO, ablations and league."""
from __future__ import annotations

from collections import Counter
from itertools import product
from random import Random

from . import comparison, response
from .representation import TABLES
from .branches import attempt_record, execution_group, intervene, production_effect
from .data import dataset, episode
from .observation import FIELDS, SCREENS
from .pool import name_ok
from .protocol import digest, require
from .runner import Runner
from .splits import PARTITIONS, RESERVED_SEEDS, partition


def family(seed):
    require(type(seed) is int and seed >= 0 and seed not in RESERVED_SEEDS, 'invalid experiment seed')
    return f'opening-{seed}'


def allocate(first, sizes, salt):
    """Allocate by opening, never by perspective, variant, mirror or time."""
    require(type(first) is int and first >= 0 and sizes and set(sizes) <= set(PARTITIONS)
            and all(type(n) is int and n > 0 for n in sizes.values()), 'invalid opening allocation')
    out = {name: [] for name in sizes}
    remaining = sum(sizes.values())
    seed = first
    while remaining:
        if seed not in RESERVED_SEEDS:
            name = partition(family(seed), salt)
            if name in sizes and len(out[name]) < sizes[name]:
                out[name].append(seed)
                remaining -= 1
        seed += 1
    return out


def layouts(case):
    """@ is the measured seat, ? is its opponent. Other slots stay fixed.

    Rotate only with a teammate. None is a solo side, not an implicit alliance.
    """
    lineup = list(case['lineup'])
    config = case['game']
    teams = config['teams']
    require(name_ok(case['name']) and len(lineup) == len(teams)
            and 'strategies' not in config and lineup.count('@') == lineup.count('?') == 1
            and all(n in ('@', '?') or name_ok(n) for n in lineup), 'invalid case layout')
    i, j = lineup.index('@'), lineup.index('?')
    require(teams[i] is None or teams[i] != teams[j], 'compared seats must oppose each other')
    for seat, side in enumerate(teams):
        if seat != i and (teams[i] is None or side != teams[i]):
            continue
        row = list(lineup)
        row[seat], row[i] = row[i], row[seat]
        yield row


def schedule(cases, seeds, subjects, opponents, *, salt, split, stage, mirrors=(False, True)):
    """Stream jobs. Candidate is deliberately excluded from the pairing key."""
    for seq in (seeds, subjects, opponents, mirrors):
        require(seq and len(seq) == len(set(seq)), 'duplicate or empty schedule dimension')
    require(cases and len({c['name'] for c in cases}) == len(cases)
            and all(type(r) is bool for r in mirrors), 'invalid cases or mirrors')
    for case in cases:
        for seed, row, other, reverse in product(seeds, layouts(case), opponents, mirrors):
            fam = family(seed)
            require(partition(fam, salt) == split, 'opening in wrong partition')
            common = dict(case=case, seed=seed, family=fam, salt=salt, split=split, reverse=reverse,
                          stage=stage, seat=1+row.index('@'), against=1+row.index('?'), opponent=other)
            key = digest(common)
            for name in subjects:
                actors = [name if n == '@' else other if n == '?' else n for n in row]
                yield dict(**common, actors=actors, subject=name, pair=key)


def setup(pool, job, *, period=15, sample=False, stream=0, book=None, rules=None, source='sim'):
    case = job['case']
    seats = dict(enumerate(job['actors'], 1))
    subject = job['seat']
    require(seats[subject] == job['subject'] and seats[job['against']] == job['opponent']
            and family(job['seed']) == job['family'] and
            partition(job['family'], job['salt']) == job['split'], 'invalid job assignment')
    game, players, bindings = pool.bind(
        seats, case['game'], seed=job['seed'], reverse=job['reverse'],
        scope=case['name'], sample=[subject] if sample else (), stream=stream, book=book, rules=rules)
    run = Runner(game, players, family=job['family'], seed=job['seed'], salt=job['salt'],
                 reverse=job['reverse'], period=period, source=source, engine=pool.engine,
                 bindings=bindings, book=book, rules=rules)
    return run, bindings


def _situations(trace):
    """Visible opportunities, never rewards. Mark unsupported actions separately."""
    seen, streak, had_pressure = set(), 0, False
    for r in trace:
        feat = dict(zip(FIELDS, r['x'][-len(FIELDS):], strict=True))
        ours, theirs = round(60*feat['army']), round(60*feat['visible_army'])
        if feat['home_pressure'] > 0:
            seen.add('defend')
        if ours and (theirs > 1.5*ours or feat['has_visible_fort'] and 0 <= feat['nearest_fort'] < .35):
            seen.add('withdraw')
            had_pressure = True
        if feat['has_contact'] and ours >= max(3, 1.5*theirs):
            seen.add('attack')
            if had_pressure and not feat['home_pressure']:
                seen.add('reengage')
        free = _can_produce(r)
        streak = streak+1 if free else 0
        if streak >= 2 and (theirs or not ours):
            seen.add('idle')
        if free and not feat['home_pressure'] and ours >= max(6, 2*theirs):
            seen.add('spam')
    return sorted(seen)


def _can_produce(r):
    col = TABLES['options'].columns.index('immediate_line')
    return any(values[col] > 0 for values, _ in r['state']['tables']['options'])


def _outcomes(run, seat):
    """Referee fields for audits only. No path into the input encoder."""
    info = run.session.referee_report()['players'][str(seat)]
    defs = run.rules.types
    deliveries = list(info['totals'].get('delivered', (0,)*4))
    workers = sum(n for k, n in info['alive'].items() if defs[k].gathers)
    troops = sum(n for k, n in info['produced'].items()
                 if defs[k].attack and not defs[k].gathers and not defs[k].footprint)
    trace = [r for r in run.decisions if r['seat'] == seat]
    assigned = [j for j in run.ledger.jobs if j['owner'] == seat]
    jobs = [j for j in assigned if j['verb'] == 'train' and j['item'] in defs
            and defs[j['item']].attack and not defs[j['item']].gathers and not defs[j['item']].footprint]
    # Hash engine-accepted orders and actual charged production, excluding
    # policy IDs, menu choices and simulator-rejected proposals. The comparable
    # clocks and actors are local to a single matched opening.
    accepted = [[r['tick'], order] for r in run.ledger.rows if r['seat'] == seat
                for order, receipt in zip(r['issued'], r['receipts'], strict=True) if receipt['accepted']]
    production = [[j['paid'], j['actor'], j['item'], j['verb'], j['cost']]
                  for j in assigned if j['paid'] is not None]
    free = [r for r in trace if _can_produce(r)]
    return dict(target=run.label(seat) if run.session.done else None,
                workers=workers, delivered=deliveries, income=sum(deliveries),
                age=info['age'], military=troops, losses=info['loss_value'], hp_value=info['hp_value'],
                produced=info['produced'], lost=info['lost'], decisions=len(trace),
                opportunities=len(free), changes=sum(r['action'] != 0 for r in trace),
                screen_response=response.execution(trace, assigned, stop=run.session.tick),
                accepted_trace=digest(accepted), paid_trace=digest(production),
                actions=dict(Counter(str(r['action']) for r in trace)),
                refused=sum(not j['accepted'] for j in jobs),
                issued=len(jobs), paid=sum(j['paid'] is not None for j in jobs),
                completed=sum(j['completed'] is not None for j in jobs),
                arrived=sum(j['arrived'] is not None for j in jobs),
                cases=_situations(trace), tactics=run.players[seat].get('tactics', False),
                no_production=bool(free and not troops))


def _alternatives(preview, n, seed, priority=()):
    legal = [i for i, x in enumerate(preview['mask']) if x]
    Random(digest([seed, preview['tick'], preview['seat']])).shuffle(legal)
    # Include ordinary play, the visible rule and base whenever the budget allows.
    return list(dict.fromkeys([preview['suggested'], preview['expert'], 0, *priority]+legal))[:n]


def _screen_contact(view):
    friendly = set(view.allies) | {view.owner}
    return sum(u.kind in SCREENS and u.owner not in friendly for u in view.visible) >= 3


def play(pool, job, *, tasks=(), probes=(), alternatives=4, period=15, stream=0, rules=None, book=None,
         source='sim', gamma=1., lam=.95, economy_s=900, screen_probe=False):
    """Execute one frozen job. Start each requested branch before the observed action."""
    require(not tasks or source != 'diagnostic', 'diagnostics cannot produce datasets')
    require(not set(tasks)-{'value', 'q', 'clone', 'ppo'} and
            ('ppo' not in tasks or tuple(tasks) == ('ppo',)), 'incompatible recording jobs')
    require('q' not in tasks or (type(alternatives) is int and type(screen_probe) is bool
            and alternatives >= (5 if screen_probe else 2)
            and (probes or screen_probe) and list(probes) == sorted(set(probes))
            and all(type(t) is int and t >= 0 for t in probes)), 'invalid branch budget')
    seat = job['seat']
    run, bindings = setup(pool, job, sample='ppo' in tasks, period=period, stream=stream,
                          rules=rules, book=book, source=source)
    status, branch_groups, inputs = [], [], {}
    economy = None
    require(type(economy_s) is int and economy_s > 0, 'invalid economic audit clock')
    points = list(probes) if 'q' in tasks else []
    seek_switch = 'q' in tasks and screen_probe
    while not run.session.done:
        s = run.session
        ready = seat in s.active and s.tick >= run.next_tick[seat]
        timed = ready and points and s.time >= points[0]
        contact = ready and seek_switch and _screen_contact(s.observe(seat))
        peek = run.preview(seat) if timed or contact else None
        switch = response.intents(peek) if contact else ()
        if timed or switch:
            desired = points.pop(0) if timed else None
            choices = _alternatives(peek, alternatives, run.seed, switch)
            item = dict(requested=desired, tick=s.tick, choices=choices, status='no-alternative',
                        trigger='screen-switch' if switch else 'clock')
            if switch:
                seek_switch = False
                item['immediate'] = bool(response.alternatives(peek))
                item['effect'] = production_effect(run, seat, choices)
                if item['effect']['variants'] < 2:
                    item['status'] = 'no-payment-difference'
            if len(choices) >= 2 and item['status'] != 'no-payment-difference':
                start = run.snapshot()
                # Reconstruct once from disk-compatible data before trusting a
                # physical fork. A stateful controller must give the same menu.
                other = Runner.restore(start, bindings, expected=start['sha256'], engine=pool.engine)
                require(other.preview(seat) == peek, 'inconsistent continuation')
                del other
                batch = intervene(run, seat, choices)
                item.update(status='branched', start=start['sha256'], tape_frames=len(run.tape),
                            execution=execution_group(batch, s.tick))
                if switch:
                    require(item['execution']['status'] == 'complete'
                            and item['execution']['line_paid_variants'] == item['effect']['variants'],
                            'continuation differs from the production payment precheck')
                # Recorded either way. Only comparable arms can become Q labels.
                item['comparison'] = comparison.compare(batch)
                item['attempts'] = digest([attempt_record(r) for r in batch])
                branch_groups.append(batch)
            status.append(item)
            while points and s.time >= points[0]:
                status.append(dict(requested=points.pop(0), status='same-boundary'))
        run.step()
        if economy is None and s.time >= economy_s:
            economic = _outcomes(run, seat)
            economy = dict(second=s.time, **{k: economic[k] for k in (
                'workers', 'income', 'military', 'losses', 'age', 'opportunities', 'completed')})
    status.extend(dict(requested=t, status='not-reached') for t in points)
    if seek_switch:
        status.append(dict(requested=None, trigger='screen-switch', status='not-reached'))
    for task in tasks:
        if task == 'q':
            inputs[task] = branch_groups
        else:
            behavior = run.players[seat]['sha256'] if task == 'ppo' else None
            inputs[task] = [episode(run, seat, task, behavior=behavior, gamma=gamma, lam=lam,
                                    imitation='executed' if task == 'clone' else 'rule')]
    evidence = dict(snapshot=run.snapshot(), execution=run.ledger.rows, jobs=run.ledger.jobs,
                    decisions=run.decisions, branches=branch_groups, probes=status)
    summary = dict(job=job, pool=pool.identity, engine=run.engine, source=source, match=run.match,
                   hash=run.session.checksum, seconds=run.session.time,
                   status=run.session.turn.status, winners=list(run.session.turn.winners),
                   ending=run.ending,
                   subject=_outcomes(run, seat), opponent=_outcomes(run, job['against']),
                   evidence=digest(evidence), probes=status, economy=economy,
                   diagnostics={str(k): a.report() for k, (a, _) in run.agents.items()
                                if run.players[k].get('diagnostic')})
    return dict(summary=summary, inputs=inputs, evidence=evidence)


def assemble(task, games, *, reference, salt, engine, split, behavior=None):
    batches = []
    matches = set()
    for record in games:
        s = record['summary']
        require(s['engine'] == engine and s['job']['split'] == split and s['job']['salt'] == salt
                and s['match'] not in matches, 'unmatched or repeated recording')
        matches.add(s['match'])
        batches.extend(record['inputs'][task])
    require(batches, 'no decision points reached, inspect probe reports')
    return dataset(task, episodes=batches, reference=reference, salt=salt, engine=engine,
                   split=split, behavior=behavior)
