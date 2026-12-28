"""Count legal (start, seat, action) opportunities, including entire unlabelled menus."""
from __future__ import annotations

from collections import Counter, defaultdict

from training.loop import actions, comparison, contrast, representation
from training.loop.protocol import require

STAGES = ('legal', 'attempted', 'untried', 'incomplete_window', 'accepted_order', 'paid_train_research', 'charged',
          'clean_divergent_debit', 'unresolved', 'undecided', 'refused', 'labelled',
          'full_first', 'first_untried', 'first_refused', 'first_undecided', 'first_labelled',
          'labelled_first', 'unknown_slot', 'descriptor_mismatch', 'unknown_tag')


def _collisions(keys, legal):
    buckets = defaultdict(list)
    for key, action in zip(keys, legal, strict=True):
        buckets[key].append(action)
    return [ids for ids in buckets.values() if len(ids) > 1]


def descriptors(row, encoder):
    """Compare original rows, float32 + vocabulary ids and the actual option projection locally."""
    from training.loop import rich

    state = row['state']
    legal = state['choices']
    options = state['tables']['options']
    groups, _, _ = rich._batch([row], 'cpu')
    projected, _ = encoder._project('options', groups['options'])
    numbers = groups['options'][0][0].tolist()
    raw, encoded, unknown = [], [], {}
    for k, (values, tags), nums in zip(legal, options, numbers, strict=True):
        ids = [encoder.index.get(word, 1) if word else 0 for word in tags]
        raw.append((tuple(values), tuple(tags)))
        encoded.append((tuple(nums), tuple(ids)))
        unknown[k] = [name for name, code in zip(representation.TABLES['options'].tags, ids, strict=True)
                      if code == 1]
    collisions = dict(descriptor=_collisions(raw, legal), encoded_input=_collisions(encoded, legal),
                      projection=_collisions(map(tuple, projected[0].tolist()), legal))
    return unknown, collisions


def menu(audit, row, scores, encoder):
    """Both top sets use the same forward pass over the original complete legal mask."""
    legal = audit['legal']
    attempts = {t['action']: t for t in audit['attempts']}
    verdict = audit['comparison']
    labels = comparison.labelled(audit)
    first, _ = contrast._first(scores, legal)
    sampled = contrast._first(scores, labels)[0] if labels else []
    unknown, collisions = descriptors(row, encoder)
    items = []
    for k, (_, tags) in zip(legal, row['state']['tables']['options'], strict=True):
        known = k < len(actions.ACTIONS)
        category = '/'.join(actions.ACTIONS[k]) if known else 'unknown'
        stages = ['legal']
        if not known:
            stages.append('unknown_slot')
        elif tuple(tags[:2]) != actions.ACTIONS[k]:
            stages.append('descriptor_mismatch')
        if unknown[k]:
            stages.append('unknown_tag')
        reason = verdict['refused'].get(str(k))
        if k not in attempts:
            status = 'untried'
        else:
            stages.append('attempted')
            attempt = attempts[k]
            e = attempt['execution']
            if not e['complete']:
                stages.append('incomplete_window')
            if e['accepted']:
                stages.append('accepted_order')
            if e['paid']:
                stages.append('paid_train_research')
            if e['charged']:
                stages.append('charged')
            if any(t == verdict['turn'] and paid != comparison.NOTHING and not notes
                   for t, _, paid, notes in e['turns']):
                stages.append('clean_divergent_debit')
            if attempt['target'] == 'unresolved':
                stages.append('unresolved')
            if verdict['status'] == 'undecided':
                status = 'undecided'
            elif reason:
                status = 'refused'
            else:
                require(k in labels, 'unaccounted attempt')
                status = 'labelled'
        stages.append(status)
        if k in first:
            stages.extend(['full_first', 'first_'+status])
        if k in sampled:
            stages.append('labelled_first')
        items.append(dict(action=k, category=category, q=scores[k], stages=stages,
                          refusal=reason, unknown_fields=unknown[k]))
    return dict(full_first=first, labelled_first=sampled, options=items, collisions=collisions)


def _counts(entries):
    counts = Counter(dict.fromkeys(STAGES, 0))
    families = defaultdict(set)
    reasons = Counter()
    for family, item in entries:
        for stage in item['stages']:
            counts[stage] += 1
            families[stage].add(family)
        if item['refusal']:
            reasons[item['refusal']] += 1

    def share(n, d):
        return counts[n]/counts[d] if counts[d] else None

    return dict(arms=dict(counts), families={k: len(families[k]) for k in STAGES},
                refusals=dict(reasons), untried_per_legal=share('untried', 'legal'),
                refused_per_attempt=share('refused', 'attempted'),
                undecided_per_attempt=share('undecided', 'attempted'),
                untried_per_full_first=share('first_untried', 'full_first'))


def summarize(starts, families):
    all_items, by_category, by_family = [], defaultdict(list), {f: [] for f in families}
    tops = Counter(all=0, some=0, none=0)
    collisions = Counter(descriptor=0, encoded_input=0, projection=0)
    for start in starts:
        m = start['menu']
        known = sum('first_labelled' in item['stages'] for item in m['options'])
        tops['all' if known == len(m['full_first']) else 'some' if known else 'none'] += 1
        for key, groups in m['collisions'].items():
            collisions[key] += bool(groups)
        for item in m['options']:
            entry = start['family'], item
            all_items.append(entry)
            by_category[item['category']].append(entry)
            by_family[start['family']].append(entry)
    return dict(total=_counts(all_items), by_category={k: _counts(v) for k, v in by_category.items()},
                by_family={k: _counts(v) for k, v in by_family.items()},
                full_first_label_coverage=dict(tops), starts_with_collisions=dict(collisions))
