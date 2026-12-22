"""Structural coverage on fabricated public observations. No Session, rollout, fit or replay."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

from .actions import ACTIONS, Menu
from .observation import frame, history
from .protocol import digest, require
from .representation import inventory, validate
from .sensors import sense


def _position(rules, name, pos):
    # Default and file-derived profiles use different tower footprints.
    width = rules.types[name].footprint
    return tuple(int(x)+.5*(width % 2) for x in pos) if width else pos


def make_view(rules, civ, age):
    from sim.model import Contact, Order, Own, View
    # Deliberately a sensor fixture, not a plausible build order or a game.
    templates = [('town_center', (6, 6)), ('range', (11.5, 6.5)), ('stable', (16.5, 6.5)),
                 ('barracks', (11.5, 12.5)), ('villager', (8.5, 8.5)), ('archer', (21.5, 6.5)),
                 ('dock', (11.5, 26.5))]
    types, _, _, _, _, disabled = rules.profile(civ, ())
    own = tuple(Own(i, name, _position(rules, name, pos), types[name].hp,
                    Order(i, 'guard'), 0, 0, 0, True, (), 0, '')
                for i, (name, pos) in enumerate(templates, 1))
    enemy = (Contact(1, 2, 'skirmisher', (24.5, 7.5), 26., 1800, True),)
    return View(1800, 2, 1, (1,), (1000, 1000, 800, 500), age, 2, 20, (), own, enemy, (),
                ((-1, 'wood', (8.5, 10.5), 100, 'land', 1800),), active_players=(1, 2),
                pop_cap=200, civ=civ, disabled=tuple(sorted(disabled)))


def encode(rules, view, terrain, *, extras=None, last=None, period=15, series=None):
    feature = frame(view, rules)
    menu = Menu(view, rules, (), tactics=True, scope='period', extras=extras)
    state, _ = sense(view, rules, terrain, menu, series=series or [], feature=feature, previous=-1,
                     authority='period', last_view=last, period=period)
    validate(state, menu.mask)
    return dict(x=history([s[1] for s in series or ()]+[feature]), mask=list(menu.mask), state=state)


def fleet_history(rules, base, terrain, position, seconds):
    then = base.tick-seconds*base.hz
    contact = replace(base.visible[0], kind='galley', tick=then, pos=position)
    prior = replace(base, tick=then, visible=(contact,), resources=())
    _, instant = sense(prior, rules, terrain, Menu(prior, rules, ()), series=[],
                       feature=frame(prior, rules), previous=-1)
    return instant


def stress(rules, view):
    """Synthetic tensor shapes, deliberately independent of physical map placement."""
    from sim.model import Contact, Order, Own
    terrain = tuple(['.'*96]*48+['~'*96]*48)
    types = rules.profile(view.civ, view.techs)[0]
    names = ['archer', 'skirmisher', 'villager', 'knight', 'galley']

    def pose(i, water):
        return (i % 88+1.5, i//88+1.5+48*water)

    def make(side, total, troops):
        mine = list(view.own)
        for i in range(len(mine), troops):
            kind = names[i % len(names)]
            t = types[kind]
            mine.append(Own(i+1, kind, pose(i, t.medium == 'water'), t.hp, Order(i+1, 'guard'),
                            0, 0, 0, True, (), 0, ''))
        group = []
        for owner in range(2, total+1):
            for i in range(troops):
                kind = names[(i+owner) % len(names)]
                t = rules.types[kind]
                point = pose(i+(owner-1)*troops, t.medium == 'water')
                group.append(Contact(len(group)+1, owner, kind, point, t.hp, view.tick, True))
        local = replace(view, active_players=tuple(range(1, total+1)), allies=tuple(range(1, side+1)),
                        own=tuple(mine), visible=tuple(group), pop=troops-5, limit=200)
        obs = encode(rules, local, terrain)
        require(len(obs['state']['tables']['entities']) == total*troops and
                len(obs['state']['tables']['seats']) == total, 'observation truncated')
        return obs

    return {'one-versus-two': make(1, 3, 24), 'two-versus-two': make(2, 4, 32),
            'eight-solo-visible': make(1, 8, 200)}


def catalog_check(rules, *, forward):
    """Stress every catalog key as a possible descriptor, never as a legal build order."""
    from sim.model import Contact, Order, Own
    base = make_view(rules, '', 4)
    terrain = tuple(['.'*192]*128+['~'*192]*128)

    def position(index, name, side):
        water = rules.types[name].medium == 'water'
        p = (4.5+(index % 12)*7+side*96, 5.5+index//12*7+128*water)
        return _position(rules, name, p)

    items = sorted(rules.types.items())
    own = tuple(Own(i+1, name, position(i, name, 0), t.hp, Order(i+1, 'guard'), 0, 0, 0,
                    True, (), 0, '') for i, (name, t) in enumerate(items))
    visible = tuple(Contact(i+1, 2, name, position(i, name, 1), t.hp, base.tick, True)
                    for i, (name, t) in enumerate(items))
    view = replace(base, own=own, visible=visible, stock=(50000,)*4, limit=200,
                   pop=sum(t.pop for _, t in items))
    extras = dict(train=sorted(rules.types), research=sorted(rules.techs))
    menu = Menu(view, rules, (), tactics=True, scope='period', extras=extras)
    obs = encode(rules, view, terrain, extras=extras)
    extra = Counter()
    for i, opt in menu.options.items():
        if i < len(ACTIONS):
            continue
        verb, key = menu.labels[i][0].split(':', 1)
        order, = opt.orders
        require((order.verb, order.item) == (verb, key), 'extension changed target or verb')
        require(verb != 'train' or not rules.types[key].footprint, 'train accepted a building')
        extra[verb] += 1
    state = obs['state']['tables']
    require(len(state['entities']) == 2*len(items) and len(state['options']) == sum(menu.mask)
            and len(state['lines']) == len(items) and len(state['technology']) == len(rules.techs),
            'catalog truncated')
    report = dict(attempted=len(menu.mask), legal=sum(menu.mask), extra_legal=dict(extra),
                  blocked=dict(Counter(reason.split(':')[0] for reason in menu.reasons.values())),
                  entities=len(state['entities']), matchups=len(state['matchups']),
                  effects=len(state['effects']), paired_permutation=False)
    if forward:
        from .rich import Structured, StructuredScorer, vocabulary
        mutated = {k: list(reversed(values)) for k, values in extras.items()}
        alt = encode(rules, view, terrain, extras=mutated)
        tag = Menu(view, rules, (), tactics=True, scope='period', extras=mutated)
        model = Structured(64, vocabulary([obs]), seed=2)
        a, b = StructuredScorer(model.export('catalog-only')).many([obs, alt])

        def near(x, y):
            return all(abs(u-v) < 1.e-6 for u, v in zip(x, y, strict=True))
        require(near(a['v'], b['v']) and near([sum(a['v']), sum(a['pi']), sum(b['pi'])], [1.]*3),
                'catalog permuted state score or probability mass')
        for i, key in enumerate(menu.labels):
            j = tag.labels.index(key)
            require(menu.mask[i] == tag.mask[j] and abs(a['pi'][i]-b['pi'][j]) < 1.e-6,
                    'policy changes with catalog order')
            if menu.mask[i]:
                require(near(a['q_wdl'][i], b['q_wdl'][j]) and abs(a['q'][i]-b['q'][j]) < 1.e-6,
                        'Q changes with catalog order')
            else:
                require(a['pi'][i] == b['pi'][j] == 0 and a['q'][i] is None and b['q'][j] is None,
                        'invalid extended action enabled')
        report.update(paired_permutation=True, width=64, seed=2)
    return report


def inspect(rules, *, forward=False):
    from sim.model import Contact, SystemsView
    from .pool import build_id
    terrain = tuple(['.'*40]*24+['~'*40]*8)
    variants, summary, masks = set(), Counter(), Counter()
    items = ('galley', 'ram', 'villager', 'knight')
    extras = dict(train=list(items), research=['crossbows', 'castle_age'])
    rows = []
    for civ in sorted(rules.civilizations) or ['']:
        for age in range(1, 5):
            view = make_view(rules, civ, age)
            record = encode(rules, view, terrain, extras=extras)
            summary[age] += 1
            masks[sum(record['mask'])] += 1
            variants.add(digest(record['state']))
            if forward:
                rows.append(record)
    checks, pairs = {}, {}

    def compare(name, a, b):
        pairs[name] = (a, b)
        checks[name] = dict(structured=a['state'] != b['state'], small=a['x'] != b['x'])
    base = make_view(rules, next(iter(sorted(rules.civilizations)), ''), 2)
    anchor = encode(rules, base, terrain)
    u = base.own[-2]
    contact = base.visible[0]
    past = replace(contact, tick=base.tick-120)
    r = base.resources[0]
    # Each pair changes a visible fact while keeping the old summary constant
    # whenever possible. Handles alone must not be learned.
    cases = {
        'wounded': replace(base, own=base.own[:-2]+(replace(u, hp=u.hp*.5), base.own[-1])),
        'position': replace(base, visible=(replace(contact, pos=(25.5, 7.5)),)),
        'cooldown': replace(base, own=base.own[:-2]+(replace(u, ready=base.tick+2), base.own[-1])),
        'order': replace(base, own=base.own[:-2]+(replace(u, order=replace(
            u.order, verb='move', point=(19., 9.))), base.own[-1])),
        'node_age': replace(base, resources=((*r[:-1], base.tick-600),)),
        'node_depleted': replace(base, resources=((*r[:3], 0, *r[4:]),)),
        'prior_contact': replace(base, visible=(), memory=(past,)),
        'inventory': replace(base, own=(*base.own[:4], replace(base.own[4], cargo_kind='food', cargo=8),
                                        *base.own[5:])),
        'transport': replace(base, own=(replace(base.own[0], capacity_used=1), *base.own[1:5],
                                        replace(u, inside=base.own[0].id, pos=base.own[0].pos), base.own[-1])),
        'construction': replace(base, own=(*base.own[:-1], replace(base.own[-1], finished=False))),
        'enemy_tower': replace(base, visible=(Contact(1, 2, 'tower', _position(rules, 'tower', (24, 7)),
                                                     100, 1800, True),)),
        'alliance': replace(base, allies=(1, 2), active_players=(1, 2, 3)),
        'queue': replace(base, own=(replace(base.own[0], queue=('villager',)), *base.own[1:])),
        'tech': replace(base, techs=('fletching',)),
        'food': replace(base, stock=(500, 1000, 800, 500)),
    }
    for name, view in cases.items():
        changed = encode(rules, view, terrain)
        compare(name, anchor, changed)
    coast = encode(rules, base, tuple(['.'*40]*23+['~'*40]*9))
    compare('coast', anchor, coast)
    compare('decision_period', anchor, encode(rules, base, terrain, period=60))
    settings = SystemsView(**{k: getattr(base, k) for k in base.__dataclass_fields__},
                           modules=('auras', 'projectiles', 'timing'))
    compare('public_modules', anchor, encode(rules, settings, terrain))
    old = replace(base, tick=1798, visible=(replace(contact, pos=(23.5, 7.5), tick=1798),),
                  resources=((*r[:-1], 1798),))
    lateral = replace(old, visible=(replace(old.visible[0], pos=(24.5, 6.5)),))
    compare('approach_direction', encode(rules, base, terrain, last=old),
            encode(rules, base, terrain, last=lateral))
    # Both seats see two units at the same two locations and with the same HP.
    # Swap one pair so each player now has mixed rather than homogeneous forces.
    def owners(assignments):
        targets = tuple(replace(contact, id=i+1, owner=k, kind='archer' if i < 2 else 'skirmisher',
                                pos=(24.5+i % 2, 7.5), hp=1) for i, k in enumerate(assignments))
        return encode(rules, replace(base, visible=targets, active_players=(1, 2, 3)), terrain)

    compare('troop_ownership', owners([2, 2, 3, 3]), owners([2, 3, 3, 2]))
    def previously_at(p):
        return encode(rules, base, terrain, series=[fleet_history(rules, base, terrain, p, 120)])
    compare('prior_fleet_location', previously_at((15.5, 27.5)), previously_at((34.5, 27.5)))
    # Two hypothetical catalogs differ in a single public gathering attribute.
    from sim.rules import Rules
    book = rules.export()
    book['types']['villager']['capacity'] += 1
    compare('worker_capacity', anchor, encode(Rules.from_dict(book), base, terrain))
    book = rules.export()
    book['techs']['fletching']['rates'] = [('wood', 1.12)]
    compare('unresearched_bonus', anchor, encode(Rules.from_dict(book), base, terrain))
    other = encode(rules, replace(base, visible=(replace(contact, id=99),)), terrain)
    require(other == anchor, 'local handle leaked')
    require(all(v['structured'] for v in checks.values()), 'undetected visible change')
    report = dict(schema='ab.loop.input-audit.v1', layout=inventory(), fixture='hand-authored-view',
                  matches=0, updates=0, rules=rules.fingerprint, build=build_id(),
                  civilizations=len(rules.civilizations),
                  types=len(rules.types), technologies=len(rules.techs),
                  counts_by_age={str(k): v for k, v in sorted(summary.items())},
                  distinct_observations=len(variants), local_handle_invariant=True,
                  legal_count_distribution={str(k): v for k, v in sorted(masks.items())}, changes=checks)
    report['catalog'] = catalog_check(rules, forward=forward)
    large = stress(rules, base)
    report['stress'] = {name: dict(seats=len(r['state']['tables']['seats']),
                                   entities=len(r['state']['tables']['entities']),
                                   actions=sum(r['mask'])) for name, r in large.items()}
    if forward:
        from .rich import Structured, StructuredScorer, vocabulary
        # Random parameters are used only for type and shape checking.
        model = Structured(16, vocabulary(rows), seed=2)
        scorer = StructuredScorer(model.export('shape-only'))
        all_rows = rows+list(large.values())
        for i in range(0, len(all_rows), 16):
            batch = all_rows[i:i+16]
            for record, out in zip(batch, scorer.many(batch), strict=True):
                require(abs(sum(out['pi'])-1) < 1.e-5 and abs(sum(out['v'])-1) < 1.e-5,
                        'invalid policy or outcome probabilities')
                for legal, p, q, wdl in zip(record['mask'], out['pi'], out['q'], out['q_wdl'], strict=True):
                    require((legal and 0 <= q <= 1 and abs(sum(wdl)-1) < 1.e-5)
                            or (not legal and p == 0 and q is None and wdl is None), 'invalid action score')
        import torch
        report['forward_config'] = dict(torch=str(torch.__version__), width=16, seed=2, device='cpu')
        report['forward_only'] = len(rows)
        report['stress_forward_only'] = len(large)
        # Geometry only. A change here is not evidence of a good prediction.
        for name, pair in pairs.items():
            x, y = scorer.many(pair)
            checks[name]['changed_output'] = {k: x[k] != y[k] for k in ('pi', 'v', 'q_wdl')}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--rules', type=Path)
    parser.add_argument('--forward', action='store_true')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.engine.resolve()))
    from sim.rules import Rules
    report = inspect(Rules.load(args.rules) if args.rules else Rules.load(), forward=args.forward)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
