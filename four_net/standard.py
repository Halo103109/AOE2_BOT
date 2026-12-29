"""Separate, non-playing registration for a dark-age land duel. No castle checkpoint transfer."""
from __future__ import annotations

from pathlib import Path

from pi_match import contract
from training.loop import engines, games
from training.loop.protocol import digest, fingerprint, require, unseal
from training.referee_data import schema

from . import opponents, plan

DEFAULT = Path(__file__).with_name('standard.json')
SCOPE = 'standard-land-1v1'


def registration(config):
    template = plan.read(DEFAULT)
    require(set(config) == set(template) and config['schema'] == template['schema']
            and digest(config['case']) == digest(template['case']) and config['stage'] in plan.STAGES,
            'unregistered standard duel')
    stage = config['stage']
    names = ('official',) if stage == 'official' else plan.SCRIPT
    require(set(config['hosts']) <= set(names) and set(config['heads']) <= set(plan.ROLES),
            'wrong standard head or host')
    required = {k: config[k] for k in ('profile', 'study', 'reference', 'calibration')}
    required.update({'heads.'+k: config['heads'].get(k) for k in plan.ROLES})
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
                roles=plan.ROLES, salt=salt, seeds=seeds, orientations=[False, True],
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


def check(config, paths, *, inspect=False):
    p = registration(config)
    if not inspect and p['missing']:
        return dict(**plan.FLAGS, status='BLOCKED', reason='missing-standard-inputs', manifest=p)
    require(fingerprint(p['profile']), 'missing standard profile')
    from tools import loop_reference

    engines.checkout(paths['engine'], p['simulator'])
    loop_reference.use_engine(paths['engine'])
    engines.running(p['simulator'])
    rules = plan.read(paths['profile']/'match.rules.json')
    book = plan.read(paths['profile']/'combined.json')
    require(contract.ordered_profile(rules, book) == p['profile'] and digest(rules) == p['simulator']['rules']
            and book['stock'] == config['case']['game']['stock'], 'wrong standard profile')
    if inspect:
        ids = {k: opponents.identity(p, k, paths['game' if k == 'official' else 'library']) for k in p['scripts']}
        return dict(**plan.FLAGS, status='INSPECTED_ONLY', identities=ids, promotion=False)
    hosts = opponents.bind(dict(p, missing_hosts=[]), paths)
    cal = unseal(plan.read(paths['calibration']), config['calibration'])
    require(cal['domain'] == SCOPE and cal['case'] == digest(config['case']) and cal['engine'] == p['engine']
            and cal['profile'] == p['profile'] and cal['reference'] == config['reference']
            and cal['study'] == config['study'] and cal['heads'] == config['heads']
            and cal['split'] == 'calibration' and cal['seeds'] == p['seeds']['calibration']
            and cal['status'] == 'passed' and set(cal['hosts']) == set(hosts), 'missing new-domain calibration')
    checks = {}
    for name, host in hosts.items():
        r, item = host.receipt, cal['hosts'][name]
        require(item['binding'] == r['binding'] and digest(item['probes']) == r['command_trace']
                and digest(item['de']) == r['real_comparison'] and item['de']['passed'] is True
                and item['de']['package'] == r['package'] and item['de']['difficulty'] == 'extreme'
                and item['de']['case'] == cal['case'] and fingerprint(item['de']['recording'])
                and set(item['probes']) == {'1', '2'}, 'unverified real comparison')
        checks[name] = [behavior(item['probes'][str(i)], r['identity'], i, config['case']['game']) for i in (1, 2)]
    # The registered V4 readers accept castle artifacts only. No caller-supplied
    # string, even a well-formed approval, can authorize a domain transfer.
    return dict(**plan.FLAGS, status='BLOCKED', reason='standard-head-readers-not-registered',
                preflight=checks, promotion=False, plan=digest(p))
