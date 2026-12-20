"""Pre-registered lure experiments. Generate sheets and compare paired observations offline."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

PROTOCOL = Path(__file__).resolve().parents[1]/'experiments/sim-calibration/protocol-v1.json'
STAMP = '80f053be558f71941da34201c5767965978d23c9a9f496cff5951d0a5cb416b7'
SPLITS = ('pilot', 'dev', 'holdout')
SOURCES = ('sim', 'native')
ACTIONS = ('chase', 'retreat')
DIRECTIONS = ('east', 'west')
TRACE = {'sim': 'sim_trace', 'native': 'native_capture'}
FAILED = ('rejected', 'unsupported', 'script_error', 'unobserved', 'interrupted')
FIXED = ('study', 'protocol', 'source', 'split', 'run', 'family', 'seed', 'domain', 'fire',
         'direction', 'action', 'build', 'civ', 'age', 'research', 'limit_ms', 'pursuer', 'bait',
         'defense', 'garrison', 'pursuer_x', 'bait_x', 'route_y', 'goal_x', 'guard_y',
         'fallback_x', 'delay_ms')
DETAIL = ('ack_ms', 'start_ms', 'hit_ms', 'entry_ms', 'exit_ms', 'exposure_ms',
          'own_loss_bp', 'bait_loss_bp', 'killed_by')
OBS = ('status', 'runner', 'sim_trace', 'native_capture') + DETAIL
HEADER = FIXED + OBS


def protocol():
    # Hash the UTF-8 text with normalized line endings on Windows and Linux.
    body = PROTOCOL.read_text(encoding='utf8')
    if sha256(body.encode()).hexdigest() != STAMP:
        raise ValueError('pre-registration changed, assign a new version before collecting data')
    return json.loads(body)


def layout(row):
    """Resolve the fixed continuous coordinates for a single branch, in map tiles."""
    spec = protocol()
    lane = float(row['route_y'])
    goal = float(row['goal_x'])
    return dict(size=tuple(spec['size']), water_y=spec['domains'][row['domain']]['water_y'],
                pursuer=(float(row['pursuer_x']), lane), bait=(float(row['bait_x']), lane),
                guard=(goal, float(row['guard_y'])) if row['fire'] == 'on' else None,
                goal=(goal, lane), fallback=(float(row['fallback_x']), lane),
                delay_ms=int(row['delay_ms']), garrison=int(row['garrison']))


def plan(split='pilot', source='sim'):
    """Keep both actions, both fire settings and both mirrors in one family."""
    if split not in SPLITS or source not in SOURCES:
        raise ValueError('unknown split or source')
    spec = protocol()
    rows = []
    for values in spec['layouts']:
        case = dict(zip(spec['columns'], values, strict=True))
        if case['split'] != split:
            continue
        domain = spec['domains'][case['domain']]
        # Counterbalance action order within a family, independently of the outcomes.
        for i, fire in enumerate(('on', 'off')):
            for j, direction in enumerate(DIRECTIONS):
                def x(value):
                    return value if direction == 'east' else spec['size'][0] - value
                for action in (ACTIONS if i == j else reversed(ACTIONS)):
                    fields = (spec['study'], STAMP, source, split, len(rows)+1,
                              case['family'], case['seed'], case['domain'], fire, direction, action,
                              spec['build'], spec['civ'], spec['age'], spec['research'], spec['limit_ms'],
                              domain['pursuer'], domain['bait'], domain['defense'] if fire == 'on' else 'none',
                              domain['garrison'] if fire == 'on' else 0, x(case['pursuer_x']), x(case['bait_x']),
                              case['route_y'], x(case['guard_x']), case['guard_y'],
                              x(spec['fallback_x']), case['delay_ms'])
                    rows.append(dict(zip(FIXED, map(str, fields), strict=True)) | dict.fromkeys(OBS, ''))
    return rows


def create(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, HEADER)
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError('unexpected calibration columns')
        return list(reader)


def result(row, *, runner, trace, own_loss_bp, bait_loss_bp, start_ms, hit_ms, entry_ms,
           exit_ms, exposure_ms, ack_ms=None, killed_by='none'):
    """Fill a simulation row. Native observations must come from an independent capture."""
    if row['source'] != 'sim' or any(row[k] for k in OBS):
        raise ValueError('need an empty sim row')
    values = ('?' if ack_ms is None else ack_ms, start_ms, hit_ms, entry_ms, exit_ms,
              exposure_ms, own_loss_bp, bait_loss_bp, killed_by)
    data = dict(zip(DETAIL, ('-' if v is None else str(v) for v in values), strict=True))
    filled = dict(row, status='ok', runner=runner, sim_trace=trace, **data)
    _measurement(filled)
    return filled


def _integer(value, upper):
    if not re.fullmatch(r'0|[1-9][0-9]*', value) or int(value) > upper:
        raise ValueError(f'expected integer between 0 and {upper}')
    return int(value)


def _measurement(row):
    for field in ('runner', TRACE[row['source']]):
        if not re.fullmatch('[0-9a-f]{64}', row[field]):
            raise ValueError(f'invalid {field} digest')
    if row['sim_trace'] and row['native_capture']:
        raise ValueError('mixed evidence sources')
    if row['status'] in FAILED:
        if any(row[k] for k in DETAIL):
            raise ValueError('failed trial must not supply scores')
        return None
    if row['status'] != 'ok':
        raise ValueError('unknown observation status')

    limit = int(row['limit_ms'])
    start = _integer(row['start_ms'], limit)
    if row['ack_ms'] != '?':
        _integer(row['ack_ms'], start)
    hit, entry, exit_ = (None if row[k] == '-' else _integer(row[k], limit)
                         for k in ('hit_ms', 'entry_ms', 'exit_ms'))
    exposure = _integer(row['exposure_ms'], limit)
    own, bait = (_integer(row[k], 10000) for k in ('own_loss_bp', 'bait_loss_bp'))
    if (hit is not None) != (bait > 0) or (hit is not None and hit < start):
        raise ValueError('bait damage disagrees with first hit')
    if entry is None:
        if exit_ is not None or exposure or own:
            raise ValueError('no exposure or own damage expected without an entry')
    elif (row['fire'] == 'off' or entry < start or exposure > limit-entry
          or (exit_ is not None and not entry <= exit_ <= entry+exposure)):
        raise ValueError('inconsistent threat interval')
    causes = ('defense', 'unknown') if own == 10000 else ('none',)
    if row['killed_by'] not in causes:
        raise ValueError('death source disagrees with own loss')
    return dict(own=own, bait=bait, start=start, exposure=exposure)


def check(rows, split='pilot', source='sim'):
    """Refuse modified trials and count complete entries without showing interim effects."""
    expected = plan(split, source)
    if len(rows) != len(expected):
        raise ValueError('wrong number of trials')
    statuses, runners, traces = Counter(), set(), set()
    ack_seen = 0
    for row, ref in zip(rows, expected, strict=True):
        if (set(row) != set(HEADER) or not all(isinstance(v, str) for v in row.values())
                or any(row[k] != ref[k] for k in FIXED)):
            raise ValueError('trial altered or reordered at run '+ref['run'])
        if not any(row[k] for k in OBS):
            continue
        try:
            _measurement(row)
        except ValueError as exc:
            raise ValueError(f"run {row['run']}: {exc}") from exc
        runners.add(row['runner'])
        trace = row[TRACE[source]]
        if trace in traces:
            raise ValueError('duplicate trial evidence')
        traces.add(trace)
        statuses[row['status']] += 1
        ack_seen += int(row['status'] == 'ok' and row['ack_ms'] != '?')
    if len(runners) > 1:
        raise ValueError('mixed runner versions')
    return dict(study=expected[0]['study'], protocol=STAMP, source=source, split=split,
                runner=next(iter(runners), None), expected=len(rows), recorded=len(traces),
                pending=len(rows)-len(traces), statuses=dict(statuses),
                observed_acknowledgements=ack_seen, measured_starts=statuses['ok'])


def _ranking(branches, weight, tie):
    # A weighted loss of the bait credits the pursuer. The decision is made before
    # detecting how the lure ends. Weight is a utility parameter, not DE's unit cost.
    def utility(item):
        return item['bait']*weight - item['own']*10000
    diff = (utility(branches['chase'])-utility(branches['retreat']))/10000
    label = 'tie' if abs(diff) <= tie else 'chase' if diff > 0 else 'retreat'
    return diff, label


def _cell(records, weight, limits):
    """Aggregate mirrors as one family. Also test each direction for serious errors."""
    families = defaultdict(list)
    losses, errors = [], defaultdict(list)
    costly, deaths_unknown = [], 0
    for (family, direction), branches in records.items():
        sim, native = branches['sim'], branches['native']
        predicted, proposed = _ranking(sim, weight, limits['tie_bp'])
        observed, preferred = _ranking(native, weight, limits['tie_bp'])
        families[family].append((proposed, preferred))
        # The specified fallback on a simulator tie is retreat.
        chase = proposed == 'chase'
        regret = max(0, -observed if chase else observed)
        losses.append(regret)
        selected, other = ('chase', 'retreat') if chase else ('retreat', 'chase')
        death = native[selected]['own'] == 10000 and native[other]['own'] < 10000
        if regret >= limits['costly_regret_bp'] or (death and regret > limits['tie_bp']):
            costly.append(dict(family=family, direction=direction, regret_bp=regret,
                               sim_delta_bp=predicted, native_delta_bp=observed, avoidable_death=death))
        for action in ACTIONS:
            for metric in ('own', 'bait', 'start', 'exposure'):
                errors[action, metric].append(abs(sim[action][metric]-native[action][metric]))
            deaths_unknown += int(native[action]['unknown'] or sim[action]['unknown'])

    counts = Counter()
    for mirrors in families.values():
        (s1, n1), (s2, n2) = mirrors
        if n1 != n2:
            counts['native_unstable'] += 1
        elif n1 == 'tie':
            counts['native_tie'] += 1
        elif s1 != s2 or s1 == 'tie':
            counts['sim_abstain'] += 1
        else:
            counts['agree' if s1 == n1 else 'reverse'] += 1
    decisive = counts['agree']+counts['reverse']+counts['sim_abstain']
    agreement = 10000*counts['agree']/decisive if decisive else None
    mae = {a: {m: mean(errors[a, m]) for m in ('own', 'bait', 'start', 'exposure')} for a in ACTIONS}
    reasons = []
    if decisive < limits['min_decisive_families']:
        reasons.append('insufficient_decisive_families')
    if agreement is None or agreement < limits['min_agreement_bp']:
        reasons.append('ranking')
    if mean(losses) > limits['max_mean_regret_bp']:
        reasons.append('regret')
    if costly:
        reasons.append('costly_reversal')
    if deaths_unknown:
        reasons.append('unknown_death_source')
    for action, measurements in mae.items():
        for name, error in measurements.items():
            threshold = 'max_mean_hp_error_bp' if name in ('own', 'bait') else f'max_mean_{name}_error_ms'
            if error > limits[threshold]:
                reasons.append(action+'_'+name+'_error')
    return dict(families=len(families), decisive_families=decisive, rankings=dict(counts),
                agreement_bp=agreement, mean_regret_bp=mean(losses), costly=costly,
                unknown_death_trials=deaths_unknown, mean_absolute_errors=mae, flags=reasons)


def compare(sim_rows, native_rows, split='pilot'):
    """Compare exact paired ledgers. Never return a win-rate or certify deployment."""
    sim = check(sim_rows, split, 'sim')
    native = check(native_rows, split, 'native')
    if ({r['sim_trace'] for r in sim_rows if r['sim_trace']}
            & {r['native_capture'] for r in native_rows if r['native_capture']}):
        raise ValueError('the two sources reuse trial evidence')
    info = dict(sim=sim, native=native, verdict='incomplete')
    if sim['pending'] or native['pending']:
        return info
    if any(sheet['statuses'].get('ok', 0) != sheet['expected'] for sheet in (sim, native)):
        info['verdict'] = 'trial_failure'
        return info
    spec = protocol()
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for row in sim_rows + native_rows:
        cell = (row['domain'], row['fire'])
        pair = (row['family'], row['direction'])
        data = _measurement(row)
        data['unknown'] = row['killed_by'] == 'unknown'
        cells[cell][pair][row['source']][row['action']] = data
    info['cells'] = {
        f'{domain}/{fire}': _cell(samples, spec['domains'][domain]['bait_weight_bp'], spec['thresholds'])
        for (domain, fire), samples in cells.items()
    }
    if split == 'holdout':
        flagged = any(cell['flags'] for cell in info['cells'].values())
        info['verdict'] = 'holdout_rejected' if flagged else 'holdout_for_review'
    else:
        info['verdict'] = split+'_only'
    return info


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest='command', required=True)
    for action in ('plan', 'check', 'compare'):
        parser = cmds.add_parser(action)
        parser.add_argument('--split', choices=SPLITS, default='pilot')
        if action == 'compare':
            parser.add_argument('sim')
            parser.add_argument('native')
        else:
            parser.add_argument('sheet')
            parser.add_argument('--source', choices=SOURCES, required=True)
    args = cli.parse_args(argv)
    try:
        if args.command == 'compare':
            report = compare(read(args.sim), read(args.native), args.split)
        else:
            if args.command == 'plan':
                create(args.sheet, plan(args.split, args.source))
            report = check(read(args.sheet), args.split, args.source)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        cli.error(str(exc))


if __name__ == '__main__':
    main()
