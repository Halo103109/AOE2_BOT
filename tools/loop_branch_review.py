"""Read-only review of the first counter intervention in one frozen partition.

    python -m tools.loop_branch_review STUDY --split train

Opens the protocol, the results and the Q index of that partition, nothing else.
Limited to the screen-pilot-v3 design: visible rule demonstrator, one screen-switch
start per game, no clock probes. Needs neither torch nor sim and writes nothing.

The first arm is what the demonstrator chose. Replayed as a fork it has to end in the
very recording of its parent game. Any disagreement is listed by game and withholds
all statistics. These numbers are neither Q labels nor an admission gate.

Exit code 1 means the evidence is damaged, inconsistent or of another design.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean
import sys

from tools.loop_support import DAMAGE, _check_index, _check_results, _get, _stratum
from training.loop.actions import ACTIONS, extra_names
from training.loop.archive import read
from training.loop.protocol import OUTCOMES, digest, fingerprint, require
from training.loop.rewards import bounds
from training.loop.study import assignments

SCHEMA = 'ab.loop.branch-review.v1'
SPLITS = ('train', 'dev')
UNREACHED, UNPAID, BRANCHED = 'not-reached', 'no-payment-difference', 'branched'
SCOPE = ('Conditional on starts that occurred, one forced decision and rule play afterwards. '
         'Forks of one opening are not independent openings. Payments cover only the first '
         'decision period. Contact details such as visible spearmen are not in these files.')


def _design(home, frozen):
    """The frozen plan must be the reviewed design and own this folder."""
    plan = frozen['plan']
    require(home.name == plan['name']+'-'+digest(frozen)[:16], 'protocol does not belong to this folder')
    require(assignments(plan) == frozen['openings'], 'openings do not follow from the plan')
    opts, rule = plan['settings'], frozen['entries'][plan['teach']]
    control = rule['controller']
    require(plan['teach'] == 'rule' and rule['origin'] == 'visible-rule' and control['kind'] == 'fixed'
            and not {'priority', 'bottom'} & set(control), 'demonstrator is not the plain visible rule')
    require(opts.get('screen_probe') is True and opts['probes'] == [] and opts['alternatives'] >= 5
            and opts['scope'] == control['scope'] == 'period' and opts['tactics'] is False
            and control.get('extras') == opts.get('extras'), 'not a first-counter design without clock probes')
    return ACTIONS+extra_names(opts.get('extras'))


def _probe(summary):
    """The single start record, checked against the public contact counts of its game."""
    require(len(summary['probes']) == 1, 'expected one start record')
    p, seen = summary['probes'][0], summary['subject']['screen_response']
    require(p['trigger'] == 'screen-switch' and p['requested'] is None
            and p['status'] in (UNREACHED, UNPAID, BRANCHED), 'unexpected start record')
    require((p['status'] != UNREACHED) == (seen['intent'] > 0), 'start disagrees with the counted intents')
    if p['status'] == UNREACHED:
        return p
    choices, effect = p['choices'], p['effect']
    require(seen['first_tick'] is not None and seen['first_tick'] <= p['tick'], 'start before contact')
    require(len(choices) == len(set(choices)) >= 2 and 0 in choices
            and [c['action'] for c in effect['choices']] == choices, 'payments of other actions')
    variants = len({digest(c['paid']) for c in effect['choices']})
    require(effect['variants'] == variants and (p['status'] == BRANCHED) == (variants > 1),
            'start status disagrees with its payments')
    require(summary['subject']['actions'].get(str(choices[0]), 0) > 0, 'demonstrator never played the first arm')
    return p


def _start(summary, probe, audit, labels, limit):
    """Everything data._check_branches can tell without the rows, plus the parent game."""
    job, arms = summary['job'], audit['attempts']
    actions, legal = [v['action'] for v in arms], audit['legal']
    require(audit['tick'] == probe['tick'] and audit['start'] == probe['start']
            and audit['seat'] == job['seat'] and audit['seed'] == job['seed']
            and audit['split'] == job['split'], 'audit of another start')
    require(actions == probe['choices'] and audit['count'] == len(arms) <= limit, 'audit and start list other arms')
    require(legal[0] == 0 and legal == sorted(set(legal)) and 0 <= legal[-1] < len(labels)
            and set(actions) <= set(legal), 'invalid legal menu')
    require(len({v['order_digest'] for v in arms}) == len(arms), 'repeated intervention')
    require(audit['censored'] is any(v['target'] == 'unresolved' for v in arms)
            and audit['bounds'] == {str(v['action']): list(bounds(v['target'])) for v in arms},
            'censoring or bounds disagree with the arms')
    ends = {}
    for v in arms:
        require(v['match'] == digest([summary['match'], audit['tick'], [(audit['seat'], v['action'])]])
                and fingerprint(v['final']) and v['stop'] > audit['tick'], 'invalid arm evidence')
        end = v['target'], v['stop']
        require(ends.setdefault(v['final'], end) == end, 'one recording with two endings')
    first = arms[0]
    require(first['final'] == summary['hash'], 'first arm ends in another recording than its parent')
    require(first['target'] == summary['subject']['target'], 'first arm and parent have different outcomes')
    require(first['stop'] == round(summary['seconds']*job['case']['game']['hz']),
            'first arm and parent stop at different times')


def _name(labels, action):
    line, stance = labels[action]
    return f'{action}:{line}' if stance == 'base' else f'{action}:{line}/{stance}'


def _by_action(labels, counts):
    return {_name(labels, k): counts[k] for k in sorted(counts)}


def _natural(results):
    ends = Counter(s['subject']['target'] for s in results)
    lost = {s['job']['family'] for s in results if s['subject']['target'] == 'unresolved'}
    return dict(games=len(results), openings=len({s['job']['family'] for s in results}),
                labels={k: ends[k] for k in OUTCOMES}, openings_with_unresolved=len(lost))


def _twins(starts):
    """Do one scout order and the standing scout mandate differ at all?"""
    a, b = (ACTIONS.index((k, 'base')) for k in ('scout', 'scout_full'))
    out = Counter()
    for _, probe, audit in starts:
        arms = {v['action']: v for v in audit['attempts']}
        if not {a, b} <= set(arms):
            continue
        paid = {c['action']: c['paid'] for c in probe['effect']['choices']}
        same = dict(same_payment=paid[a] == paid[b], same_final=arms[a]['final'] == arms[b]['final'],
                    same_outcome=arms[a]['target'] == arms[b]['target'])
        out.update(['both_tried', *(k for k, ok in same.items() if ok)])
        out['same_payment_and_final'] += same['same_payment'] and same['same_final']
    return dict(actions=[a, b], **{k: out[k] for k in (
        'both_tried', 'same_payment', 'same_final', 'same_payment_and_final', 'same_outcome')})


def _against_teacher(starts, scheduled):
    """Score of action 0 minus the demonstrator's arm. Unresolved spans [0, 1] on either side."""
    pairs, same_choice, identical = defaultdict(list), 0, 0
    for s, _, audit in starts:
        arms = {v['action']: v for v in audit['attempts']}
        teacher = audit['attempts'][0]
        if teacher['action'] == 0:
            same_choice += 1
            continue
        (a, b), (c, d) = bounds(arms[0]['target']), bounds(teacher['target'])
        pairs[s['job']['family']].append((a-d, b-c))
        identical += arms[0]['final'] == teacher['final']
    means = [[fmean(p[i] for p in rows) for rows in pairs.values()] for i in (0, 1)]
    return dict(pairs=sum(map(len, pairs.values())), teacher_chose_zero=same_choice, identical_final=identical,
                openings=len(pairs), pessimistic=fmean(means[0]) if pairs else None,
                optimistic=fmean(means[1]) if pairs else None,
                incomplete_openings={f: dict(pairs=len(pairs[f]), scheduled=scheduled[f])
                                     for f in sorted(pairs) if len(pairs[f]) < scheduled[f]})


def _opponent(results, probes, audits, labels):
    starts = [(s, probes[s['match']], audits[s['match']]) for s in results if s['match'] in audits]
    unpaid = [p for p in (probes[s['match']] for s in results) if p['status'] == UNPAID]
    status = Counter(probes[s['match']]['status'] for s in results)
    lost = Counter(sum(v['target'] == 'unresolved' for v in a['attempts']) for _, _, a in starts)
    arms, legal, first = defaultdict(Counter), Counter(), Counter()
    for _, _, a in starts:
        legal.update(a['legal'])
        first[a['attempts'][0]['action']] += 1
        for v in a['attempts']:
            arms[v['action']].update(['tried', v['target']])
    return dict(
        natural=_natural(results), start_status={k: status[k] for k in (BRANCHED, UNPAID, UNREACHED)},
        siblings=dict(starts=len(starts), openings=len({s['job']['family'] for s, _, _ in starts}),
                      censored=sum(a['censored'] for _, _, a in starts),
                      censored_openings=len({s['job']['family'] for s, _, a in starts if a['censored']}),
                      censored_with_resolved_parent=sum(
                          a['censored'] and s['subject']['target'] != 'unresolved' for s, _, a in starts),
                      unresolved_arms={str(k): lost[k] for k in sorted(lost)}),
        first_choice=_by_action(labels, first),
        first_choice_without_payment_difference=_by_action(labels, Counter(p['choices'][0] for p in unpaid)),
        actions={_name(labels, k): dict(
            legal=legal[k], tried=arms[k]['tried'], legal_untried=legal[k]-arms[k]['tried'],
            tried_as_first=first[k], **{o: arms[k][o] for o in OUTCOMES}) for k in sorted(legal)},
        scout_pair=_twins(starts),
        zero_minus_teacher=_against_teacher(starts, Counter(s['job']['family'] for s in results)))


def report(home, split='train'):
    """Return a JSON-ready review. Raises when the protocol is unusable or of another design."""
    require(split in SPLITS, 'only train and dev have interventions to review')
    home = Path(home).absolute()
    frozen = read(home/'protocol.json.gz')
    labels = _design(home, frozen)
    root = home/'reference'/split
    out = dict(schema=SCHEMA, study=digest(frozen), name=frozen['plan']['name'], split=split,
               issues=[], opponents=None, scope=SCOPE)
    state, results = _get(root/'results.json.gz', _check_results(frozen, split))
    files = dict(results=state)
    if state == 'complete':
        files['q'], index = _get(root/'datasets'/'q'/'index.json.gz', _check_index(frozen, split, 'q', results))
        if files['q'] == 'invalid':
            out['issues'].append(dict(file='q', reason=index))
    elif state == 'invalid':
        out['issues'].append(dict(file='results', reason=results))
    if set(files.values()) != {'complete'}:
        return dict(out, files=files, evidence='invalid' if out['issues'] else 'incomplete')

    # The index check proved one audit per branched game and none elsewhere.
    audits = {a['match']: a for c in index['chunks'] for a in c['audits']}
    probes, strata = {}, defaultdict(list)
    for s in results:
        strata[_stratum(s['job'])].append(s)
        try:
            p = probes[s['match']] = _probe(s)
            require((p['status'] == BRANCHED) == (s['match'] in audits), 'start and audit disagree')
            if s['match'] in audits:
                _start(s, p, audits[s['match']], labels, frozen['plan']['settings']['alternatives'])
        except DAMAGE as e:
            j = s['job']
            out['issues'].append(dict(match=s['match'], opponent=j['opponent'], seed=j['seed'],
                                      reverse=j['reverse'], reason=f'{type(e).__name__}: {e}'))
    if out['issues']:
        return dict(out, files=files, evidence='invalid')
    return dict(out, files=files, evidence='complete', games=len(results),
                openings=len({s['job']['family'] for s in results}), verified_first_arms=len(audits),
                opponents={k: _opponent(v, probes, audits, labels) for k, v in sorted(strata.items())})


def main(argv=None):
    parser = ArgumentParser(prog='python -m tools.loop_branch_review', description=__doc__.split('\n')[0])
    parser.add_argument('study', type=Path, help='frozen study folder containing protocol.json.gz')
    parser.add_argument('--split', choices=SPLITS, default='train')
    args = parser.parse_args(argv)
    try:
        out = report(args.study, args.split)
    except DAMAGE as e:
        print(f'cannot review {args.study}: {type(e).__name__}: {e}', file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
    return int(out['evidence'] == 'invalid')


if __name__ == '__main__':
    raise SystemExit(main())
