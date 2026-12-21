"""Align the first skirmisher signal, decision, DUC action and receipt by seat."""
from collections import Counter


def _first(rows, check):
    return next((r['seconds'] for r in rows if check(r)), None)


def response(frames, orders=None):
    """One trial per seat. Exclude probes and maintain a separate count for each source."""
    by_seat = {}
    for f in frames:
        s = f['seat']
        if not 1 <= s <= 8 or f['seconds'] < 0 or f['kind'] not in (1, 2, 3):
            raise ValueError('bad seat, time or kind')
        track = by_seat.setdefault(s, [])
        if track and (track[-1]['seconds'] > f['seconds'] or f['kind'] == 1):
            raise ValueError('separate trials before measuring response')
        track.append(f)
    out = []
    for seat, track in by_seat.items():
        samples = [f for f in track if f['kind'] == 2 and f['x'][11] == 0]
        press = _first(samples, lambda f: f['x'][7] >= 2)
        ratio = _first(samples, lambda f: f['x'][7] >= 2 and f['x'][2] >= 4 and 2*f['x'][3] < f['x'][2])
        events = [f for f in track if f['kind'] == 3 and f['x'][11] == 0 and f['count'] == 1
                  and f['old'] == 4 and f['want'] == 7 and f['changed'] == 1]
        issued = _first(events, lambda f: press is not None and f['seconds'] >= press)
        summary = dict(seat=seat, samples=len(samples), first_pressure=press, first_ratio=ratio,
                       first_redirect=issued, issued=len(events),
                       seconds_to_redirect=None if issued is None else issued-press)
        if orders is not None and press is not None:
            end = issued if issued is not None else samples[-1]['seconds']
            data = [r for r in orders if r['seat'] == seat and press <= r['seconds'] <= end]
            archers = [r for r in data if r['return_to'] == 6782 and r['original'] == 4]
            causes = Counter()
            for r in archers:
                if r['unit'] == 7:
                    causes['substituted'] += 1
                elif not r['ready7'] or not r['ready4']:
                    causes['site'] += 1
                elif not r['can4'] or not r['can7']:
                    causes['permission'] += 1
                elif r['food'] < 75 or r['wood'] < 35:
                    causes['reserve' if r['active'] else 'reserve_and_unsampled'] += 1
                elif r['active'] == 1:
                    causes['sampled_keep'] += 1
                else:
                    causes['unsampled'] += 1
            summary.update(end=end, censored=issued is None, orders=len(data), archer_requests=len(archers),
                           first_skirm_order=_first(data, lambda r: r['unit'] == 7),
                           archer_breakdown=dict(causes))
        out.append(summary)
    return out


def evidence(checkpoints, max_gap_ms=6000):
    """Contrast last live intelligence with base-ID counts, never supplied to the agent."""
    result = []
    for cp in checkpoints:
        network = cp['network']
        f = network.get('last')
        if not f or f['kind'] not in (2, 3):
            continue
        lag = cp['world_ms'] - 1000*f['seconds']
        if not 0 <= lag <= max_gap_ms:
            continue
        p = next((p for p in cp['players'] if p['slot'] == f['target']), None)
        if not p or not p.get('map_base_ids') or p['slot'] == network['slot']:
            continue
        counts, observed = p['map_base_ids'], f['x'][4:8]
        delta = [a-min(15, b) for a, b in zip(observed, counts, strict=True)]
        result.append(dict(seat=network['slot'], target=p['slot'], world_ms=cp['world_ms'],
                           lag_ms=lag, observed=observed, on_map=counts, delta=delta,
                           military=p['military_population'],
                           excess=max(0, sum(observed)-p['military_population'])))
    return result
