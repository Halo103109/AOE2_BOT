"""Separate a viable immediate-withdrawal suggestion from actual native retreat evidence."""
from collections import Counter, defaultdict
from math import hypot

from tools import net_arc, net_arc_wire, net_escape_results, net_raid_audit

MIN_LEG = 1800
LIMIT = 60000


def position(gx, gy, fx, fy, distance, px, py):
    """Conservative integer cone, in hundredths of a tile. No runtime floating point needed."""
    if (any(type(k) is not int or not 0 <= k <= LIMIT for k in (gx, gy, fx, fy, px, py))
            or not 350 <= distance <= 1050):
        return 'invalid'
    dx, dy = gx-fx, gy-fy
    x, y = px-gx, py-gy
    leg = round(hypot(x, y))
    if max(abs(dx), abs(dy)) > 1051 or abs(distance-hypot(dx, dy)) > 1:
        return 'inconsistent'
    if leg < MIN_LEG:
        return 'short'
    return 'away' if 2*(dx*x+dy*y) >= (distance+1)*(leg+1) else 'direction'


def response(row, scores):
    if net_arc.supported(row):
        raise ValueError('outside validated input envelope')
    danger = net_escape_results.exposed(*(row[k] for k in ('fort', 'crew', 'distance', 'reach')))
    if net_escape_results.decision(scores, danger):
        return 'candidate'
    if not danger:
        return 'outside'
    if max(scores[:2]) == 0:
        return 'tie'
    return net_raid_audit.decision(scores)


def contacts(encounters):
    """Describe every pre-filter observation, including rejected records, by scan and building."""
    rows = [e for e in encounters if e['kind'] == 1]
    scans = Counter((e['seat'], e['serial'], e['group']) for e in rows)
    buildings = defaultdict(list)
    counts = Counter()
    for e in rows:
        buildings[e['fort']].append(e)
        counts[e['total']-e['army']-e['workers']] += 1
    sites = []
    for fort, batch in sorted(buildings.items()):
        distances = [e['distance'] for e in batch]
        sites.append(dict(fort=fort, measured=len(batch), first=min(e['seconds'] for e in batch),
                          last=max(e['seconds'] for e in batch), min_distance=min(distances),
                          max_distance=max(distances), reach=sorted({e['reach'] for e in batch}),
                          exposed=sum(net_escape_results.exposed(fort, e['crew'], e['distance'], e['reach'])
                                      for e in batch)))
    return dict(measured=len(rows), scans=len(scans), multi=sum(n > 1 for n in scans.values()),
                sites=sites, unclassified={str(k): n for k, n in sorted(counts.items())},
                distance_units='hundredths_of_tile', acted=False)


def measure(arcs, encounters, model):
    """Evaluate I observations without treating the absence of a second frame as proof of a single site."""
    verified = net_arc_wire.summarize(arcs, encounters, model)
    if verified['barrier_mismatch']:
        raise ValueError('native eligibility prediction does not match real checks')
    source = {r['events']: r for r in encounters if r['kind'] in (1, 2)}
    if len(source) != sum(r['kind'] in (1, 2) for r in encounters):
        raise ValueError('ambiguous event')
    def key(r):
        return r['serial'], r['group']
    scans = Counter(key(r) for r in source.values())
    sets = defaultdict(dict)
    for r in arcs:
        if not r['kind']:
            continue
        events = sets[key(r)]
        if r['kind'] == 1:
            events.setdefault(1, []).append((r, source[r['events']]))
        elif r['kind'] in events:
            raise ValueError('repeated native stage')
        else:
            events[r['kind']] = r
    reasons, coverage, modes = Counter(), Counter(), Counter()
    examples = []
    for k, stages in sets.items():
        seen = stages[1]
        decisions = [response(s, a['scores']) for a, s in seen]
        reasons.update(decisions)
        if 'candidate' not in decisions:
            continue
        coverage['suggested'] += 1
        if len(seen) != 1 or scans[k] != 1:
            reason = 'multiple'
        elif 2 not in stages:
            reason = 'unreached'
        elif 3 not in stages:
            reason = net_arc_wire.barrier(stages[2])
        elif 4 in stages:
            reason = 'already_native'
        else:
            scan, event = seen[0]
            gate = stages[3]
            modes[(gate['order_mode'], gate['group_mode'])] += 1
            if gate['seconds'] != scan['seconds'] or gate['events'] != scan['events']:
                reason = 'stale'
            elif gate['order_mode'] == 5:
                reason = 'retreat_mode'
            else:
                leg = position(*(event[n] for n in ('gx', 'gy', 'fx', 'fy', 'distance')),
                               gate['px'], gate['py'])
                reason = 'potential' if leg == 'away' else leg
        coverage[reason] += 1
        if len(examples) < 12:
            examples.append(dict(seconds=seen[0][0]['seconds'], group=k[1], serial=k[0], reason=reason))
    if sum(coverage.values()) != 2*coverage['suggested'] or sum(reasons.values()) != verified['eligible']:
        raise ValueError('incomplete action accounting')
    return dict(schema='ab.escape.observer.v1', seat=verified['seat'], scores=dict(reasons),
                groups=dict(coverage), modes={f'{a}/{b}': n for (a, b), n in modes.items()},
                examples=examples, scope='observed_sites_only', acted=False)
