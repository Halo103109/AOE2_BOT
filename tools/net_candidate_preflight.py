"""One read-only check for the three unpackaged candidates, before any authorized host acceptance.

Links each candidate into a whole script in memory with the existing generators, then checks
the result without trusting the patcher. It writes no file, enables nothing and builds no package.
The default host is a PUBLIC stand-in with K's rule count and hook sites. Passing on it says
nothing about the private K script, let alone the game.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Callable, NamedTuple

from tools import (native_inventory, net_contact_link as link, net_contact_per as c, net_infantry_commit,
                   net_scout_identity, teacher_flow)
from tools.learned_link import _require

SCHEMA = 'ab.candidate.preflight.v1'
CONTACT = range(link.CODE, c.SPAN+1)  # K1's own goals, shared by every candidate.


class Candidate(NamedTuple):
    program: Callable
    goals: tuple
    loggers: Callable   # The candidate's XS records, as text.
    blocked: tuple = ()
    wire: Callable | None = None  # Its own stricter link, when it has one.


CANDIDATES = {
    'K1-route-recheck': Candidate(
        lambda: c.program(recheck=True), tuple(c.ROUTE_GOALS), lambda: link.route_loggers().decode()),
    net_infantry_commit.NAME: Candidate(
        net_infantry_commit.program, tuple(net_infantry_commit.GOALS), lambda: link.loggers().decode(),
        net_infantry_commit.BLOCKED, net_infantry_commit.wire),
    net_scout_identity.NAME: Candidate(
        net_scout_identity.program, tuple(net_scout_identity.GOALS),
        lambda: link.loggers().decode() + net_scout_identity.logger(), net_scout_identity.BLOCKED),
}
UNVERIFIED = (
    'destinations of jumps through goals or strategic numbers, and of unresolved symbols',
    'goals reached through computed addresses',
    'native scans, save and load, movement, paths, damage and timing in the game',
    'package build, installation and XS records in the game',
)
ABSENT = ('private K package absent', 'element budget of the real')  # Settled by the frozen host itself.
STAND_IN = 'the private frozen K script: this run used a public stand-in'


def parsed(*actions):
    return teacher_flow.parse(c.p.rule([c.p.TRUE], *actions))[0][0][1]


def direct(target):
    return 'up-jump-direct', 'c:', str(target)


def check_hooks(before, after, program):
    """Compare every edited call site with the native rule it came from, action by action."""
    to = {name: direct(address) for name, address in program.labels.items()}
    end = direct(c.START + len(program.rows))
    added = {1885: (to['reset'],) if 'reset' in to else parsed(*c.reset()), 1904: parsed(*c.damage()),
             2077: (to['tower'],), 2094: (to['cover'],),
             7393: (*parsed(*program.scout_inputs()), to['scout'])}
    swapped = {2410: (direct(9205), to['unit']), 2480: (parsed(c.NATIVE)[0], to['guard']),
               8715: (direct(c.START), end)}
    _require(added.keys() | swapped.keys() == link.HOOKS, 'unchecked hook')
    trailing = []
    for n in sorted(link.HOOKS):
        (facts, native), (new_facts, actions) = before[n], after[n]
        _require(facts == new_facts, f'condition of rule #{n} changed')
        if n in swapped:
            old, new = swapped[n]
            _require(native.count(old) == 1 and
                     actions == tuple(new if act == old else act for act in native), f'wrong hook in rule #{n}')
        else:
            left, extra = list(native), list(added[n])
            for act in actions:
                queue = next((q for q in (left, extra) if q and q[0] == act), None)
                _require(queue is not None, f'wrong or reordered action in rule #{n}')
                queue.pop(0)
            _require(not left and not extra, f'missing action in rule #{n}')
        jumps = [i for i, act in enumerate(actions) if act in to.values() or act == end]
        if jumps and jumps[-1] != len(actions)-1:
            trailing.append(n)
    return trailing


def check_flow(edges, program):
    """Native rules may enter candidate code only at the hooks, and it may leave only where K1 does."""
    end, labels = c.START + len(program.rows), program.labels
    entries = {(2077, labels['tower']), (2094, labels['cover']), (2410, labels['unit']),
               (2480, labels['guard']), (7393, labels['scout']), (8715, end)}
    k1 = teacher_flow.parse(c.program().render())[0]
    exits = {int(f[2]) for rule in k1 for f in link.forms(rule[1]) if f[:2] == ('up-jump-direct', 'c:')}
    exits = {t for t in exits if t < c.START}
    if 'reset' in labels:
        entries.add((1885, labels['reset']))
        exits.add(1886)
    # #9253 used to be the last rule. A native jump to it, or past the old end, lands in the candidate.
    stray = sorted({n for n, t in edges if n < c.START <= t and (n, t) not in entries})
    _require(not stray, f'native jump into candidate code: rules {stray}')
    _require(entries <= set(edges), 'missing hook entry')
    returns = sorted({t for n, t in edges if c.START <= n < end and t < c.START})
    _require(set(returns) == exits, 'candidate returns to an unreviewed rule')
    return returns


def conditional_rules(text):
    """Rules inside #load-if blocks. Every rule number is certain only when there are none."""
    depth = count = 0
    for token in link.TOKENS.findall(text.lower()):
        depth += token.startswith('#load-if') - (token == '#end-if')
        count += token == 'defrule' and depth > 0
    return count


def spans(goals):
    """Inclusive runs of goal numbers, so a gap is never shown as reserved."""
    runs = []
    for g in sorted(goals):
        if runs and g == runs[-1][1] + 1:
            runs[-1][1] = g
        else:
            runs.append([g, g])
    return runs


def check_records(raw, dst, xs):
    """Each new XS call needs exactly one definition among the candidate's own loggers."""
    calls = [set(re.findall(r'\(xs-script-call "(\w+)"\)', text.decode())) for text in (raw, dst)]
    names = sorted(calls[1] - calls[0])
    _require(all(xs.count(f'void {name}()') == 1 for name in names), 'missing or duplicate XS recorder')
    return names


def inspect(raw, candidate, *, synthetic):
    program = candidate.program()
    conflicts = c.occupied(raw.decode(), (*CONTACT, *candidate.goals))
    _require(not conflicts, f'goals in use: {conflicts}')
    if candidate.wire:
        dst, receipt = candidate.wire(raw, synthetic=synthetic)
    else:
        dst, receipt = link.dry_link(raw, program, candidate.goals, synthetic=synthetic)
    text = dst.decode()
    lex = link.native_core.inspect_per(dst)
    _require(not lex['loads'], 'script loads other files, rule numbers unknown')
    before, after = (teacher_flow.parse(x.decode())[0] for x in (raw, dst))
    trailing = check_hooks(before, after, program)
    edges, jumps = link.static_jumps(text, after)
    returns = check_flow(edges, program)
    rows = [link.blocks(x.decode())[1] for x in (raw, dst)]
    sizes = {str(n): [native_inventory.measure(part[n])['max_elements'] for part in rows]
             for n in sorted(link.HOOKS)}
    conditional = conditional_rules(text)
    review = [f'native actions follow the hook jump in rule #{n}' for n in trailing]
    if jumps['unresolved']:
        review.append(f"{jumps['unresolved']} symbolic jumps not resolved")
    if conditional:
        review.append(f'{conditional} rules in #load-if blocks: rule numbers assume every branch is loaded')
    return dict(receipt, linked_sha256=link.sha(dst), hooks=sizes,
                returns=returns, jumps=dict(jumps, valid=[0, receipt['rules']-1]),
                literal_goal_conflicts=conflicts, xs_records=check_records(raw, dst, candidate.loggers()), review=review)


def preflight(raw, name, *, synthetic=False):
    """Receipt for one candidate in one host. `status` is never a statement about the game.

    refused: a check failed, see `reason`. needs_review: nothing failed, but `review` lists what
    only a person can settle. synthetic_only: every static check passed on a public stand-in.
    static_checked: they passed on the frozen K script. `unverified` stays open in every case.
    """
    candidate = CANDIDATES[name]
    program, proven = candidate.program(), link.frozen(raw)
    fragment = program.render().encode()
    result = dict(
        schema=SCHEMA, candidate=name, status='refused',
        host='frozen K' if proven else 'synthetic' if synthetic else 'unrecognised', host_sha256=link.sha(raw),
        enabled=False, packaged=False, tested_in_game=False,
        candidate_rules=len(program.rows), fragment_sha256=link.sha(fragment),
        goals=dict(private=spans(candidate.goals), shared_with_k1=spans(CONTACT)))
    try:
        result.update(inspect(raw, candidate, synthetic=synthetic))
    except ValueError as error:
        return dict(result, reason=str(error))
    status = 'needs_review' if result['review'] else 'static_checked' if proven else 'synthetic_only'
    blocked = [line for line in candidate.blocked if not (proven and line.startswith(ABSENT))]
    return dict(result, status=status, unverified=[*(() if proven else (STAND_IN,)), *UNVERIFIED, *blocked])


# --- Public stand-in host -------------------------------------------------------------------

SEED, MIX, NEXT, SERIAL = 20000, 20001, 20002, 12218
MARKERS = {1904: '(up-get-object-data object_data-next-attack varTmp3193)',
           2077: '(up-modify-goal varTmp3266 g:- varTmp3265)',
           2094: '(up-modify-goal varTmp3280 g:/ var104)',
           2410: '(up-jump-direct c: 9205)', 2480: c.NATIVE, 8715: f'(up-jump-direct c: {c.START})'}


def native(size, *last):
    """One condition with a side effect, then order-sensitive actions up to `size` elements."""
    steps = [f'(up-modify-goal {MIX} c:{"*" if i % 2 else "+"} {i+2})' for i in range(size-1-len(last))]
    return c.p.rule([f'(up-modify-goal {SEED} c:+ 1)'], *steps, *last)


def host(size=14, reset=None):
    """A public stand-in for K: its rule count, anchors, notices and AB-Core's published rule sizes.

    12 elements is the published #1885. 14 adds the two actions of the earlier observer.
    """
    path = link.native_core.ROOT/'experiments/teachers/ab-core-signatures.csv'
    with path.open(newline='') as stream:
        public = {int(row['id']): int(row['size']) for row in csv.DictReader(stream)}
    _require(public[1885] == 12, 'published rule sizes changed')
    rows = [c.p.rule([c.p.TRUE], '(do-nothing)') for _ in range(c.START+1)]
    rows[0] = c.p.rule([c.p.TRUE], f'(up-change-name "{link.k.NAME} {link.k.VERSION}")')
    for i in link.NOTICE_CODES | link.KEEP:
        rows[i] = c.p.rule([c.p.TRUE], '(chat-to-all "note")')
    rows[5659] = c.p.rule([c.p.TRUE], *(x.decode() for x in link.native_core.CREDITS), *['(chat-to-all "by")']*2)
    for i, marker in MARKERS.items():
        rows[i] = native(public.get(i, 2), marker)
    rows[7393] = native(public[7393], '(up-set-target-by-id g: var72)', '(up-get-search-state ducState)')
    observer = (f'(up-modify-goal {SERIAL} c:+ 1)',) if size == 14 else ()
    rows[1885] = reset or native(size, *observer, link.ANCHOR)
    rows[1886] = c.p.rule([c.p.TRUE], f'(up-modify-goal {NEXT} c:+ 1)')
    return (f'(include "{link.k.NAME}.xs")\n' + ''.join(rows)).replace('\n', '\r\n').encode()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--candidate', choices=sorted(CANDIDATES), action='append', help='default: all three')
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--host', type=Path, metavar='ZIP', help='the private frozen K archive, read only')
    source.add_argument('--elements', type=int, choices=(12, 14), default=14,
                        help='size of #1885 in the public stand-in (default 14)')
    args = cli.parse_args(argv)
    names = args.candidate or list(CANDIDATES)
    if args.host and not args.host.is_file():
        print(json.dumps(dict(schema=SCHEMA, status='host_missing', candidates=names), indent=2))
        return 2
    try:
        raw = (link.xs_archive.read_zip(args.host.read_bytes(), link.k.NAME)[link.k.NAME+'.per']
               if args.host else host(args.elements))
    except ValueError as error:
        print(json.dumps(dict(schema=SCHEMA, status='refused', candidates=names, reason=str(error)),
                         ensure_ascii=False, indent=2))
        return 1
    results = [preflight(raw, name, synthetic=not args.host) for name in names]
    print(json.dumps(results, indent=2))
    return int(any(r['status'] not in ('synthetic_only', 'static_checked') for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
