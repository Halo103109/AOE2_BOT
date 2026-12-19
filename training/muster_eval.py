"""Audit completed units from building events, then apply the fixed mobilization gates."""
from collections import Counter
from hashlib import sha256
import json
from statistics import mean

from training.lines import COST, NAMES, TIME
from training.muster import CHECKS, SIGHT
from training.muster_run import PLANS, TRACES, digest, trace_name
from training.opening_check import FOLDER, TEST
from training.series_check import save
from training.workbench import REVISION

CUTOFF = CHECKS[-1]
TRAIN_TIMES = {'ab_train_'+k: int(v) for k, v in zip(NAMES, TIME)}
TRAIN_TIMES['ab_train_ram'] = 36


def completions(events):
    """Follow each producer to idle. Queued, unfinished recruits do not count."""
    work, arrivals = {}, []
    for event in events:
        site, at, target = event['entityId'], event['time'], event['to']
        if site in work:
            action, when = work.pop(site)
            if target != 'idle' or at != when:
                raise ValueError(f'{site} did not complete {action} at {when}')
            arrivals.append((at, action[9:]))
        if target.startswith('action:ab_train_'):
            action = target[7:]
            work[site] = action, at+TRAIN_TIMES[action]
    if any(t <= CUTOFF for _, t in work.values()):
        raise ValueError('missed completion within horizon')
    return sorted(arrivals)


def depleted_fields(events):
    """Count fields exhausted by the engine. Reassignment does not generate an idle gap."""
    previous, times = {}, []
    for event in events:
        site, target = event['entityId'], event['to']
        if previous.get(site) == 'gather:food:farm_patch' and target == 'idle':
            times.append(event['time'])
        previous[site] = target
    return times


def inspect(trace):
    row = trace['summary']
    arrivals = completions(trace['activity'])
    depleted = depleted_fields(trace['activity'])
    if not row['cli'] or row['warnings'] or row['missing'] or row['late'] or row['debt']:
        raise ValueError(f"invalid replay {row['code']} {row['index']} {row['sight']}")
    if row['counts']['town_center'] != 1 or row['time'] != CUTOFF:
        raise ValueError('out of scope')
    for t in CHECKS:
        snap = row['military'][str(t)]
        snap.pop('chain')
        counted = Counter(kind for when, kind in arrivals if when <= t)
        for i in (1, 2, 3):
            if 'ab_research_'+NAMES[i] in snap['researched']:
                counted[NAMES[i]] += counted.pop(NAMES[i+3], 0)
        if [counted[k] for k in NAMES] != snap['army'] or counted['ram'] != snap['rams']:
            raise ValueError(f'unit mismatch {counted} {snap}')
        if snap['value'] != int((snap['army'] @ COST).sum()) or snap['total'] != sum(snap['army']):
            raise ValueError('cost mismatch')
        visible = [s for s, kind in arrivals if kind != 'ram' and s <= t]
        for field, n in (('six', 6), ('eight', 8)):
            if len(visible) < n:
                if snap[field] is not None:
                    raise ValueError('premature milestone')
            else:
                actual = visible[n-1]
                if snap[field] is None or not actual <= snap[field] < actual+row['step']:
                    raise ValueError('unobserved milestone')
                snap[field] = actual
        snap['depleted'] = sum(when <= t for when in depleted)
        snap['built'] = sum(event['time'] <= t and event['to']=='action:build_farm'
                            for event in trace['activity'])
    return {k: row[k] for k in ('code', 'index', 'step', 'setting', 'boars', 'sight', 'military',
                                 'opening', 'script', 'dsl_sha256', 'late', 'warnings', 'debt', 'missing', 'cli')}


def read_row(code, index, sight, dest=TRACES, fingerprint=None):
    key = trace_name(code, index, sight)
    trace = json.loads((dest/(key+'.json')).read_text())
    row = trace['summary']
    reference = json.loads((FOLDER/'validation.json').read_text())['results'][code][index]
    body = (dest/(key+'.dsl')).read_bytes().replace(b'\r\n', b'\n')
    if row['fingerprint'] != (fingerprint or digest()) or sha256(body).hexdigest() != row['dsl_sha256']:
        raise ValueError('mismatched trace')
    if (code, index, sight) != (row['code'], row['index'], row['sight']):
        raise ValueError('unexpected assignment')
    if row['opening'] != reference['dsl_sha256'] or row['script'] != reference['script']:
        raise ValueError('unmatched opening')
    if (row['setting'], row['boars'], row['step']) != TEST[index]:
        raise ValueError('wrong conditions')
    return inspect(trace)


def summarize(snapshots):
    def ms(key):
        return round(mean(s[key] if s[key] is not None else CUTOFF for s in snapshots), 3)
    def missing(key):
        return sum(s[key] is None for s in snapshots)
    return dict(six=ms('six'), eight=ms('eight'), no_six=missing('six'), no_eight=missing('eight'),
                **{k: round(mean(s[k] for s in snapshots), 3) for k in
                   ('people', 'total', 'value', 'rams', 'idle', 'depleted', 'fallback')},
                **{k: round(mean(s['stock'][k] for s in snapshots), 3) for k in ('food', 'wood', 'gold')})


def evaluate(rows):
    keys = {(r['code'], r['index'], r['sight']) for r in rows}
    expected = {(c, i, s) for c in PLANS for i in range(len(TEST)) for s in SIGHT}
    if keys != expected or len(rows) != len(expected):
        raise ValueError('incomplete pairs')
    tables = {}
    for code in PLANS:
        tables[code] = {}
        for sight in (*SIGHT, 'all'):
            subset = [r['military'] for r in rows if r['code'] == code and sight in ('all', r['sight'])]
            tables[code][sight] = {str(t): summarize([s[str(t)] for s in subset]) for t in CHECKS}
    before, after = (tables[c] for c in PLANS)
    lead = round(before['all']['1500']['six']-after['all']['1500']['six'], 3)
    gates = dict(early=lead >= 30)
    for t in CHECKS:
        gates['value_'+str(t)] = after['all'][str(t)]['value'] >= before['all'][str(t)]['value']
    for sight in SIGHT:
        gates[sight] = after[sight]['1500']['value'] >= .90*before[sight]['1500']['value']
    return dict(earlier=lead, gates=gates, passed=all(gates.values()), tables=tables)


def report(dest=TRACES, fingerprint=None):
    token = fingerprint or digest()
    rows = [read_row(code, i, sight, dest, token)
            for i in range(len(TEST)) for code in PLANS for sight in SIGHT]
    return dict(revision=REVISION, fingerprint=token, order=NAMES, **evaluate(rows), results=rows)


if __name__ == '__main__':
    data = report()
    print(data['earlier'], data['gates'])
    for c in PLANS:
        print(c, data['tables'][c]['all'])
    save(FOLDER/'muster.json', data)
