"""Audit native archery requests without treating stale samples as new intelligence."""
from collections import Counter

from tools import net_order_audit, net_range, net_response

REASONS = ('pre_contact', 'site', 'permission', 'redirected', 'cooldown', 'reserve',
           'armed', 'not_armed')
FLAGS = ('food_gate', 'wood_gate', 'alt4', 'alt7', 'default_flag', 'alternate_flag')


def _reason(row, press, resume):
    if press is None or row['seconds'] < press:
        return 'pre_contact'
    if not row['ready4'] or not row['ready7']:
        return 'site'
    if not row['can4'] or not row['can7']:
        return 'permission'
    if row['unit'] == 7:
        return 'redirected'
    if row['seconds'] < resume:
        return 'cooldown'
    if not _funded(row):
        return 'reserve'
    return 'armed' if row['active'] == 1 else 'not_armed'


def _funded(row):
    if 'food_gate' in row:
        return row['food_gate'] and row['wood_gate']
    return row['food'] >= 75 and row['wood'] >= 35


def _flags(rows):
    if not rows or all(not set(r).intersection(FLAGS) for r in rows):
        return None
    if any(any(r.get(k) not in (0, 1) for k in FLAGS) for r in rows):
        raise ValueError('mixed or invalid flag evidence')
    flags = Counter((r['default_flag'], r['alternate_flag']) for r in rows)
    keyed = lambda pairs: {str(a)+str(b): n for (a, b), n in sorted(pairs.items())}
    return dict(default_and_alternate=keyed(flags),
                skirm=keyed(Counter((r['can7'], r['alt7']) for r in rows)),
                archer=keyed(Counter((r['can4'], r['alt4']) for r in rows)),
                site_both_changed=sum(r['ready4'] == r['ready7'] == 1 and
                                      (r['can4'], r['can7']) != (r['alt4'], r['alt7']) for r in rows),
                food_disagrees=sum(r['food_gate'] != int(r['food'] >= 75) for r in rows),
                wood_disagrees=sum(r['wood_gate'] != int(r['wood'] >= 35) for r in rows))


def summarize(orders, frames):
    """Measure overlap first. Only issued redirects start the observed 45 second cooldown."""
    by_seat = {r['seat']: r for r in net_order_audit.summarize(orders, frames)}
    first = {r['seat']: r for r in net_response.response(frames)}
    observed = {(r['seat'], r['calls']): r for r in frames if r['kind'] == 2}
    result = []
    for seat, totals in sorted(by_seat.items()):
        if totals['redirected'] != totals['receipts'] or totals['wrong_unit_or_row']:
            raise ValueError('unconfirmed changed order')
        requests = [r for r in orders if r['seat'] == seat and r['return_to'] == 6782
                    and r['original'] == 4]
        press = first.get(seat, {}).get('first_pressure')
        issued = first.get(seat, {}).get('first_redirect')
        reasons = dict.fromkeys(REASONS, 0)
        before, unlogged, candidates = [], Counter(), []
        resume = 0
        for r in requests:
            if (r['unit'] not in (4, 7) or (r['unit'] == 7) != (r['argstate'] == 3)
                    or any(r[k] not in (0, 1) for k in (*net_order_audit.FACTS, 'active'))):
                raise ValueError('invalid archer request')
            when = r['seconds']
            sample = observed.get((seat, r['calls']))
            lag = None if sample is None else when-sample['seconds']
            if r['calls'] and (lag is None or lag < 0):
                raise ValueError('missing or future observation')
            if press is not None and when >= press and (issued is None or when <= issued):
                before.append(r)
            reason = _reason(r, press, resume)
            reasons[reason] += 1
            if not r['active'] and all(r[k] for k in net_order_audit.FACTS):
                unlogged[reason] += 1
            if reason in ('reserve', 'not_armed'):
                candidates.append(dict(seconds=when, lag=lag, order=r['order_serial'],
                                       reason=reason, stock=[r['food'], r['wood'], r['gold']],
                                       queue_length=r['queue_length'], sampled=bool(r['active'])))
            if r['unit'] == 7:
                if reason != 'redirected' or when < resume or not _funded(r):
                    raise ValueError('unexpected override')
                resume = when + net_range.COOLDOWN
        if sum(unlogged.values()) != totals['unlogged_feasible_archer']:
            raise ValueError('unreported request')
        result.append(dict(seat=seat, first_pressure=press, first_redirect=issued,
                           all_requests=len(requests), count_by_priority=reasons,
                           feasible_unlogged=dict(unlogged), inspect=candidates,
                           flags=_flags(requests), flags_before_redirect=_flags(before)))
    return result
