"""Compare the shipped XS candidate to the frozen PER and training code, offline."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tools import learned_link as old, learned_probe as probe, learned_trace as tr
from tools import learned_priority as policy, xs_archive, xs_basis, xs_cases, xs_link, xs_trace

CHECKS = old.LOCK.with_name('ab-core-xs-probes-062.json')
# The callback bank is the sole new state a completed invocation may leave behind.
PRIVATE = {12027, *range(12100, 12174)}


class Pair:
    """Run the same input through both archives, before checking the model oracle."""

    def __init__(self, control, candidate):
        tr.need(control.base == candidate.base, 'different frozen bases')
        self.control = control
        self.candidate = candidate

    def run(self, caller, state, facts):
        # Seed a stale receipt plus all-one flags. A missing reset must be visible.
        start = {**dict.fromkeys(PRIVATE, 1), 12027: 2, **state} if caller == old.ENTRY else state
        before = self.control.run(caller, start, facts)
        after = self.candidate.run(caller, start, facts)
        for key in (before.keys() | after.keys()) - PRIVATE:
            tr.need(before.get(key) == after.get(key), f'PER and XS differ at Goal {key}')
        if caller == old.ENTRY and before.get(policy.NEXT) != state.get(policy.NEXT):
            tr.need(after[12027] == 2, 'missing score receipt')
        return after

    def first(self, state):
        a = self.control.first(state)
        b = self.candidate.first(state)
        tr.need(a == b, 'different native arguments')
        return b


def faults(candidate):
    """Emulate calls that return without completing or fail to write a receipt."""
    program = candidate.program
    checked = 0
    try:
        for skip in ('abPpoReset', 'abPpoScore', 'partial'):
            class Interrupted:
                @staticmethod
                def run(name, state):
                    if name == skip:
                        return state
                    if skip == 'partial' and name == 'abPpoScore':
                        return {**state, 12010: 999999}
                    return program.run(name, state)

            candidate.program = Interrupted
            for layout in ('e', 'ee', 'eeee'):
                facts, *_, enemy = probe.game_facts(probe.Scene(others=layout))
                state = probe.memory(probe.queue())
                state.update(dict.fromkeys(PRIVATE, 1))
                state.update({12027: 2, tr.ENEMY: enemy, tr.TARGET: 8})
                out = candidate.run(old.ENTRY, state, facts)
                tr.need(out[policy.MODE] == out[policy.PICK] == out[policy.WANT] == 0
                        and out[policy.SWAPPED] == -1 and out[tr.TARGET] == 8
                        and out[12027] != 2, 'failed XS call did not defer')
                for column in policy.COLUMNS:
                    tr.need(all(out[n] == state[n] for n in range(column, column + 16)),
                            'failed XS call modified queue')
                checked += 1
    finally:
        candidate.program = program
    return checked


def panel(pair, samples):
    counts, modes, choices = Counter(), Counter(), Counter()
    digest = sha256()
    for label, scene, rows in samples:
        # Also checks original NumPy quantization, independent legality and full row swaps.
        result = probe.evaluate(pair, scene, rows)
        counts['rows'] += 1
        counts['reorders'] += int(result['changed'])
        counts['vetoes'] += int(result['veto'])
        modes[probe.LAYOUTS[scene.others]] += 1
        choices[result['pick']] += 1
        line = json.dumps([label, vars(scene), rows, result], sort_keys=True, separators=(',', ':'))
        digest.update((line + '\n').encode('ascii'))
    tr.need(set(modes) == set(probe.MODES), 'incomplete mode coverage')
    return dict(**counts, modes=dict(modes), choices=dict(choices), sha256=digest.hexdigest())


def audit(source, blob):
    files, _ = old.check(source)
    control = tr.Trace(files[old.NAME + '.per'])
    stamp = xs_link.check(blob)
    content = xs_archive.read_zip(blob, xs_link.NAME)
    candidate = xs_trace.Trace(content[xs_link.NAME + '.per'], content[xs_link.NAME + '.xs'])
    pair = Pair(control, candidate)
    stress = panel(pair, ((i, s, r) for i, (s, r) in enumerate(probe.scenes())))
    baseline = json.loads(probe.CHECKS.read_bytes())
    tr.need(stress['reorders'] == baseline['order_changes']['live_lines'], 'order drift')
    tr.need(probe.examples(pair) == baseline['examples'], 'example drift')
    return dict(schema='ab.xs.probes.v1', source_zip=sha256(source).hexdigest(),
                candidate_zip=stamp['zip_sha256'], xs=stamp['xs_sha256'],
                controls=probe.controls(pair), defensive=probe.defensive(pair),
                incomplete_calls=faults(candidate), coefficients=xs_basis.audit(candidate.program.run),
                stress=stress, boundaries=panel(pair, xs_cases.cases()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=xs_link.ARCHIVE)
    parser.add_argument('--source', type=Path, default=old.ARCHIVE)
    args = parser.parse_args(argv)
    with args.archive.open('rb') as handle:
        result = audit(old._read(args.source), handle.read(xs_archive.MAX_BLOB + 1))
    if result != json.loads(CHECKS.read_bytes()):
        parser.error('results differ from reviewed candidate')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
