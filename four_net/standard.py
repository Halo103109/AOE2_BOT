"""Standard-land registration, independent host acceptance and research-only binding."""
from __future__ import annotations

from pathlib import Path

from pi_match import contract
from training.loop import engines, games, pool
from training.loop.protocol import digest, fingerprint, require, unseal
from training.referee_data import schema

from . import opponents, plan, standard_domain

DEFAULT = Path(__file__).with_name('standard.json')
SCOPE = 'standard-land-1v1'


def registration(config):
    template = plan.read(DEFAULT)
    require(set(config) == set(template) and config['schema'] == template['schema']
            and digest(config['case']) == digest(template['case']) and config['stage'] in plan.STAGES,
            'unregistered standard duel')
    stage = config['stage']
    names = ('official',) if stage == 'official' else plan.SCRIPT
    require(isinstance(config['hosts'], dict) and isinstance(config['heads'], dict)
            and set(config['hosts']) <= set(names) and set(config['heads']) <= set(plan.ROLES),
            'wrong standard head or host')
    required = {k: config[k] for k in ('profile', 'study', 'reference', 'calibration')}
    research = stage == 'official' and set(config['heads']) == {'pi'}
    roles = ('pi',) if research else plan.ROLES
    required.update({'heads.'+k: config['heads'].get(k) for k in roles})
    required.update({'hosts.'+k: config['hosts'].get(k) for k in names})
    supplied = [v for v in required.values() if v is not None]
    castle = {contract.STUDY, contract.REFERENCE, contract.ORDERED_PROFILE, *contract.MODELS.values()}
    require(all(map(fingerprint, supplied)) and len(set(supplied)) == len(supplied)
            and castle.isdisjoint(supplied), 'reused or invalid domain identity')
    scripts = plan.catalog()
    salt = 'ab-237-standard-land-'+stage
    seeds = games.allocate(2900000+10000*plan.STAGES.index(stage),
                           dict(train=8, dev=2, calibration=40, test=40), salt)
    used = sum(seeds.values(), [])
    require(len(set(used)) == len(used) and not contract.exclusions().intersection(used)
            and max(used)-min(used) < 9900, 'reserved standard opening')
    return dict(**plan.FLAGS, schema=config['schema'], domain=SCOPE, stage=stage, promotion=False,
                cases=[config['case']], engine=schema.V4.build, simulator=schema.PIN_V4,
                scripts={k: dict(scripts[k], difficulty='extreme', scope=SCOPE,
                                 receipt=config['hosts'].get(k)) for k in names},
                roles=plan.ROLES, mode='ppo-research' if research else 'four-net',
                salt=salt, seeds=seeds, orientations=[False, True],
                strict_percent=plan.THRESHOLDS, requested=config, profile=config['profile'],
                missing=sorted(k for k, v in required.items() if v is None))


def behavior(probe, identity, seat, game):
    """Check independently pinned host traces for both the branch and effective behavior."""
    programs = identity['seats'][str(seat)]
    primary, control = probe['extreme'], probe['hardest']
    require(probe['seat'] == seat and type(seat) is int and fingerprint(probe['opening'])
            and primary['program'] == programs['program'] and control['program'] == programs['hardest_control']
            and primary['program'] != control['program'], 'wrong difficulty comparison')
    for level, row in [('extreme', primary), ('hardest', control)]:
        branch = row['branch']
        require(row['opening'] == probe['opening'] and row['seat'] == seat
                and branch['observed'] == level and branch['test'] == 'difficulty-extreme'
                and branch['taken'] is (level == 'extreme') and fingerprint(branch['site'])
                and type(branch['tick']) is int and 0 <= branch['tick'] < game['limit_s']*game['hz']
                and type(row['scans']) is type(row['acknowledged']) is int
                and row['scans'] == row['acknowledged'] > 0 and row['helpers'] == row['approximations'] == []
                and fingerprint(row['trace']), 'difficulty branch not exercised')
    require(primary['branch']['site'] == control['branch']['site'] and primary['trace'] != control['trace'],
            'no observed difficulty contrast')
    paid, trained, gather = set(), set(), False
    for step in probe['execution']:
        if step['seat'] != seat:
            continue
        for order, ack in zip(step['issued'], step['receipts'], strict=True):
            require(all(order[k] == ack[k] for k in ('actor', 'verb')) and type(ack['accepted']) is bool,
                    'wrong order acknowledgement')
            if not ack['accepted']:
                continue
            gather |= order['verb'] == 'gather'
            if order['verb'] == 'train':
                paid.add((step['tick'], order['actor'], order['item']))
    for job in probe['jobs']:
        if job['owner'] != seat or job['verb'] != 'train' or job['completed'] is None:
            continue
        require((job['tick'], job['actor'], job['item']) in paid and job['accepted'] is True
                and job['cancelled'] is None and job['produced'] == job['item']
                and type(job['paid']) is type(job['completed']) is int
                and 0 <= job['tick'] <= job['paid'] < job['completed'] <= game['hz']*game['limit_s']
                and len(job['cost']) == 4 and all(type(x) is int and x >= 0 for x in job['cost'])
                and sum(job['cost']) > 0, 'production without completed paid order')
        trained.add(job['produced'])
    delivered = probe['totals']['delivered']
    require(gather and len(delivered) == 4 and all(type(v) is int and v >= 0 for v in delivered)
            and sum(delivered) > 0 and trained, 'no effective economy or production')
    return dict(delivered=delivered, produced=sorted(trained))


def _contrast(probe, identity, seat, p):
    """A macro or a different VM checksum alone cannot prove an effective branch."""
    from . import standard_evidence

    game = p['cases'][0]['game']
    result = behavior(probe, identity, seat, game)
    require(type(probe['seed']) is int and probe['seed'] in p['seeds']['calibration']
            and type(probe['reverse']) is bool,
            'unregistered control opening')
    streams, peers, issued = [], [], []
    for level in ('extreme', 'hardest'):
        row = probe[level]
        execution = probe['execution'] if level == 'extreme' else row['execution']
        scans = [r for r in execution if r['seat'] == seat]
        require(len(scans) == row['scans'] and row['default_reads'] == 0
                and row['seed'] == probe['seed'] and row['reverse'] is probe['reverse'],
                'unmatched difficulty scans')
        standard_evidence.history(row, execution, seat)
        peers.append([step for step in execution if step['seat'] != seat])
        issued.append({step['tick']: step['issued'] for step in scans})
        accepted = {}
        for i, step in enumerate(scans):
            tick = step['tick']
            require(type(tick) is int and tick == i*game['interval']*game['hz']
                    and tick < game['limit_s']*game['hz'], 'wrong scan clock')
            accepted[tick] = []
            for order, ack in zip(step['issued'], step['receipts'], strict=True):
                require(all(order[k] == ack[k] for k in ('actor', 'verb')) and type(ack['accepted']) is bool,
                        'foreign control receipt')
                if ack['accepted']:
                    accepted[tick].append(order)
        require(row['branch']['tick'] in accepted, 'branch outside observed scans')
        require([(r['seat'], r['tick']) for r in peers[-1]] == [(3-seat, t) for t in accepted],
                'missing opposing control commands')
        streams.append(accepted)
    stop = probe['stop']
    upper = min(game['limit_s'], len(streams[0])*game['interval'])*game['hz']
    require(type(stop) is int and max(streams[0]) < stop <= upper, 'invalid production probe clock')
    proof = standard_evidence.economy(probe['standard'], probe['jobs'], probe['execution'],
                                      seat, stop, game['stock'])
    require(proof['effective'] and proof['delivered'] == result['delivered'],
            'unverified probe delivery or production')
    a, b = streams
    tick = probe['extreme']['branch']['tick']
    changed = sorted(t for t in a.keys() & b.keys() if digest(a[t]) != digest(b[t]))
    require(tick == probe['hardest']['branch']['tick'] and changed and changed[0] >= tick
            and digest(issued[0][changed[0]]) != digest(issued[1][changed[0]]),
            'no effective difficulty contrast')
    for left, right in zip(*peers):
        if left['tick'] > changed[0]:
            break
        require(digest(left['issued']) == digest(right['issued']), 'opposing control changed first')
    return dict(result, seed=probe['seed'], reverse=probe['reverse'], opening=probe['opening'],
                first_difference=changed[0], extreme=digest(a), hardest=digest(b))


def calibration(p, hosts, envelope):
    config = p['requested']
    cal = unseal(envelope, config['calibration'])
    require(cal['domain'] == SCOPE and cal['case'] == digest(config['case']) and cal['engine'] == p['engine']
            and cal['profile'] == p['profile'] and cal['reference'] == config['reference']
            and cal['study'] == config['study'] and cal['heads'] == config['heads']
            and cal['split'] == 'calibration' and cal['seeds'] == p['seeds']['calibration']
            and cal['status'] == 'passed' and set(cal['hosts']) == set(hosts), 'missing new-domain calibration')
    checks = {}
    for name, host in hosts.items():
        r, item = host.receipt, cal['hosts'][name]
        de = item['de']
        require(isinstance(r['scopes'], list) and SCOPE in r['scopes']
                and item['binding'] == r['binding'] and digest(item['probes']) == r['command_trace']
                and digest(de) == r['real_comparison'] and de['passed'] is True
                and de['package'] == r['package'] and de['difficulty'] == 'extreme'
                and de['case'] == cal['case'] and fingerprint(de['recording'])
                and de['original_game'] is True and isinstance(de['differences'], list)
                and set(item['probes']) == {'1', '2'}, 'unverified real comparison')
        seats = [_contrast(item['probes'][str(i)], r['identity'], i, p) for i in (1, 2)]
        checks[name] = dict(seats=seats, de=r['real_comparison'], differences=len(de['differences']),
                            command_trace=r['command_trace'])
    return checks


def _profile(p, paths):
    from tools import loop_reference
    from pi_ppo_4628.probe import python_backend
    engines.checkout(paths['engine'], p['simulator'])
    loop_reference.use_engine(paths['engine'])
    engines.running(p['simulator'])
    python_backend()
    require(pool.build_id() == schema.V4.sources, 'wrong simulator or controller')
    from sim.match import openings
    from sim.rules import Rules
    rules = plan.read(paths['profile']/'match.rules.json')
    book = plan.read(paths['profile']/'combined.json')
    order = contract.ordered_profile(rules, book)
    require(p['profile'] in (None, order) and order != contract.ORDERED_PROFILE
            and digest(rules) == p['simulator']['rules'] == Rules.from_dict(rules).fingerprint
            and digest(book['stock']) == digest(p['cases'][0]['game']['stock'])
            and contract.ordered_profile(rules, openings(book)) == order
            and digest(book['start']) == digest(openings()['start'])
            and digest(book) != contract.target()['profile']['book'], 'wrong standard profile')
    return order, dict(rules=rules, book=book)


def load(config, paths, *, inspect=False, device='cpu', batch=128, workers=1):
    """Inspection can derive identities. Only a separately pinned registration can run."""
    p = registration(config)
    if not inspect and p['missing']:
        return dict(**plan.FLAGS, status='BLOCKED', reason='missing-standard-inputs', manifest=p)
    required = {'engine', 'profile', 'game'}
    if p['stage'] != 'official':
        required.add('library')
    if not inspect:
        required.update({'calibration', *p['scripts']})
        if p['mode'] == 'ppo-research':
            required.add('pi')
    require(required <= set(paths), 'missing standard input paths')
    if p['mode'] == 'ppo-research' and not inspect:
        require(set(paths) == required, 'unregistered research input')
    order, profile = _profile(p, paths)
    if inspect:
        p = dict(p, profile=order)
        ids = {k: opponents.identity(p, k, paths['game' if k == 'official' else 'library']) for k in p['scripts']}
        bindings = {k: digest(v) for k, v in ids.items()}
        result = dict(**plan.FLAGS, status='INSPECTED_ONLY', identities=ids, bindings=bindings, profile=order,
                      case=digest(config['case']), seeds=p['seeds'], promotion=False)
        if p['stage'] == 'official':
            spec = standard_domain.protocol(p, bindings, device=device, batch=batch, workers=workers)
            result.update(study=spec['study'], reference=spec['reference'])
            if 'pi' in paths:
                from pi_ppo import __main__ as producer
                producer.runtime('cpu')
                result['heads'] = dict(pi=digest(standard_domain.initialize(paths['pi'], spec)))
        return result
    hosts = opponents.bind(dict(p, missing_hosts=[]), paths)
    checks = calibration(p, hosts, plan.read(paths['calibration']))
    if p['mode'] != 'ppo-research':
        return dict(**plan.FLAGS, status='BLOCKED', reason='independent-standard-heads-and-evaluation-required',
                    preflight=checks, promotion=False, plan=digest(p))
    return standard_domain.bind(p, hosts, profile, paths, checks, device=device, batch=batch, workers=workers)


def check(config, paths, **options):
    experiment = load(config, paths, **options)
    if isinstance(experiment, dict):
        return experiment
    return dict(**plan.FLAGS, status='BOUND', manifest=experiment.p, manifest_sha256=digest(experiment.p),
                promotion=False)
