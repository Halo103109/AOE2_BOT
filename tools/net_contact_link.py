"""Generate AB-NetK1 locally. Keep the frozen K package and all teacher files untouched."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from tools import (native_core, native_inventory, net_ablation as parent, net_contact_per as c,
                   net_contact_wire as wire, net_fork_shadow as k, net_fork_wire, net_per as p,
                   teacher_flow, xs_archive)
from tools.audit_ai import TOKENS
from tools.learned_link import _require
from tools.net_retreat_data import snapshot

NAME, VERSION, MOD = 'AB-NetK1', '0.7.5a', 'AOE2_BOT-Net-075a'
CONTROL = ('AB-NetK0', '0.7.5q', 'AOE2_BOT-Net-075q')
LOCK = native_core.CHECKS.with_name('ab-net-075-selection.json')
RECEIPT = LOCK.with_name('ab-net-075a.json')
RELEASES = native_core.ARCHIVE.parent
CODE, VALUE, OWNER = 12900, 12901, 12902
KEEP = {5659, 8705, 8706, 8710}  # Builder credit, two GG messages and taunt reply.
RULE = re.compile(r'(?m)^[ \t]*\(defrule\b')
CHAT = re.compile(r'\((?:chat-to-(?:all|enemies)|up-chat-data-to-all) "([^"]*)"(?: ([gc]): (\w+))?\)')
HOOKS = {1885, 1904, 2077, 2094, 2410, 2480, 7393, 8715}
ANCHOR = '(up-modify-goal 12224 c:= 0)'  # The earlier observer's last action in #1885.
INTEGER = re.compile(r'[+-]?[0-9]+')
DIRECT = re.compile(rb'\(up-target-(?:objects|point)\s+[^)]+\)')
NOTICE_CODES = frozenset((
    364, 517, 518, 535, 537, 758, 947, 1002, 1005, 1152, 1776, 2081, 2482, 2484, 2626,
    2694, 2780, 2786, 3000, 3072, 3130, 3139, 3191, 3199, 3241, 3276, 3434, 3458, 3735,
    4199, 4686, 5690, 5697, 6075, 6129, 6186, 6271, 6282, 6388, 6389, 6613, 6695, 8200,
    8344, 8720, 8724, 8725, 8726, 8727, 8728, 8730, 8731, 8732, 8733, 8734, 8753, 9004,
    9058, 9069, 9237,
))

# The route recheck candidate's own record. The frozen K1 reader refuses this header.
ROUTE_HEAD = 75031901
ROUTE_FIELDS = (*wire.CONTACT_FIELDS, 'other_id', 'memory', 'memory_1', 'memory_2', 'since', 'clock', 'until')
ROUTE = struct.Struct(f'<{len(ROUTE_FIELDS)+2}i')


def sha(raw):
    return sha256(raw).hexdigest()


def once(text, old, new):
    _require(text.count(old) == 1, 'missing or duplicate contact anchor')
    return text.replace(old, new)


def notice(code, match):
    message, kind, operand = match.groups()
    if '%s' in message:
        # A volatile engine buffer has no useful numeric value in an XS trace.
        _require((kind, operand) == ('c', '7031232'), 'unknown text buffer')
        message, operand = 'Waiting for build option', '0'
    kind, operand = kind or 'c', operand or '0'
    actions = (f'(up-log-data _false "{message}" {kind}: {operand})',
               p.put(OWNER, 'my-player-number'), p.put(CODE, code),
               c.op(VALUE, '=', operand, kind), '(xs-script-call "abNoticeRecord")')
    return '\r\n    '.join(actions)


def forms(form):
    """Every command of a parsed (lower-case, comment-free) rule, nested ones included."""
    for part in form:
        if isinstance(part, tuple):
            yield part
            yield from forms(part)


def heads(form):
    return (part[0] for part in forms(form))


def constants(text):
    """Every value a script gives each defconst name, in ANY #load branch."""
    tokens = [t for t in TOKENS.findall(text.lower()) if not t.startswith(';')]
    values = defaultdict(set)
    for first, command, name, value, last in zip(*(tokens[i:] for i in range(5))):
        if (first, command, last) == ('(', 'defconst', ')'):
            values[name].add(value)
    return values


def static_jumps(text, rules=None):
    """Check every jump whose destination the script itself states. Raise if one is impossible.

    Returns (rule, destination) pairs and counts. `literal` and `symbolic` destinations are
    all inside the script. A symbol counts only if every defconst value of it is. Two groups
    are NOT checked: `unresolved` symbols, and `indirect` jumps through a goal or strategic
    number. Rule numbers assume that every conditional branch is loaded.
    `rules` may pass the parsed form of the same text.
    """
    rules = rules or teacher_flow.parse(text)[0]
    names, edges = constants(text), []
    seen = Counter(literal=0, symbolic=0, unresolved=0, indirect=0)
    for i, form in ((i, form) for i, rule in enumerate(rules) for side in rule for form in forms(side)):
        if form[0] not in teacher_flow.JUMPS:
            continue
        args = ('c:', *form[1:]) if form[0] == 'up-jump-rule' else form[1:]  # It takes no kind.
        _require(len(args) == 2 and args[0] in ('c:', 'g:', 's:') and isinstance(args[1], str),
                 f'malformed jump in rule #{i}')
        kind, value = args
        if kind != 'c:':
            seen['indirect'] += 1
            continue
        literal = INTEGER.fullmatch(value)
        _require(literal or not (value.lstrip('+-')[:1].isdigit() or value[0] in '+-"'),
                 f'malformed jump in rule #{i}')
        options = {value} if literal else names.get(value, ())
        if not options or not all(INTEGER.fullmatch(v) for v in options):
            seen['unresolved'] += 1  # Perhaps an engine constant, or a chain of names.
            continue
        base = 0 if form[0] == 'up-jump-direct' else i + 1  # The others count from the next rule.
        inside = {base + int(v) for v in options if 0 <= base + int(v) < len(rules)}
        _require(inside, f'jump outside the script: rule #{i} to {value}')
        if len(inside) != len({int(v) for v in options}):
            seen['unresolved'] += 1  # Which definition is loaded decides whether it is valid.
            continue
        seen['literal' if literal else 'symbolic'] += 1
        edges += ((i, target) for target in sorted(inside))
    return edges, dict(seen)


def detour(original, jump):
    """Leave #1885 by one final jump. Its condition and native actions stay as they are."""
    rules, _, _ = teacher_flow.parse(original)
    _require(len(rules) == 1 and len(rules[0][0]) == 1, 'unexpected reset rule or condition')
    facts, actions = rules[0]
    anchor, step = (tuple(text.strip('()').split()) for text in (ANCHOR, jump))
    _require(actions[-1] == anchor and actions.count(anchor) == 1, 'reset anchor is not the last action')
    _require(teacher_flow.JUMPS.isdisjoint(heads(rules[0])), 'reset rule already jumps')
    result = once(original, ANCHOR, ANCHOR + '\r\n\t\t' + jump)
    _require(teacher_flow.parse(result)[0] == [(facts, (*actions, step))], 'native reset actions changed')
    return result


def edit_rule(number, original, addresses, end, inputs=None):
    """Every original address remains valid. Edit only reviewed call sites.

    `inputs` are the program's own #7393 reads. K1's are the default.
    """
    if number in NOTICE_CODES:
        _require(len(CHAT.findall(original)) == 1, 'unknown notice context')
        return CHAT.sub(lambda m: notice(number, m), original)

    def go(label):
        return f'(up-jump-direct c: {addresses[label]})'

    def extend(marker, *actions):
        return once(original, marker, '\r\n\t\t'.join((marker, *actions)))

    if number == 1885:
        if 'reset' in addresses:  # Candidate only: its reset does not fit in this rule.
            return detour(original, go('reset'))
        return extend(ANCHOR, *c.reset())
    if number == 1904:
        return extend('(up-get-object-data object_data-next-attack varTmp3193)', *c.damage())
    if number == 2077:
        return extend('(up-modify-goal varTmp3266 g:- varTmp3265)', go('tower'))
    if number == 2094:
        return extend('(up-modify-goal varTmp3280 g:/ var104)', go('cover'))
    if number == 2410:
        return once(original, '(up-jump-direct c: 9205)', go('unit'))
    if number == 2480:
        return once(original, c.NATIVE, go('guard'))
    if number == 7393:
        result = extend('(up-set-target-by-id g: var72)', *(inputs or c.scout_inputs()))
        marker = '(up-get-search-state ducState)'
        return once(result, marker, marker + '\r\n\t\t' + go('scout'))
    if number == 8715:
        return once(original, f'(up-jump-direct c: {c.START})', f'(up-jump-direct c: {end})')
    return original


def identity(raw, *, control=False, reverse=False):
    name, version, _ = CONTROL if control else (NAME, VERSION, MOD)
    for a, b in ((f'(include "{k.NAME}.xs")', f'(include "{name}.xs")'),
                 (f'(up-change-name "{k.NAME} {k.VERSION}")', f'(up-change-name "{name} {version}")')):
        raw = once(raw, b, a) if reverse else once(raw, a, b)
    return raw


def blocks(source):
    starts = [m.start() for m in RULE.finditer(source)]
    return source[:starts[0]], [source[i:j] for i, j in zip(starts, starts[1:] + [len(source)])]


def verify_patch(old, new, program, *, control=False):
    """Independently bracket the insertion, verify untouched blocks, undo the patch."""
    head, before = blocks(old)
    start, after = blocks(identity(new, reverse=True, control=control))
    body = program.render().replace('\n', '\r\n')
    end = c.START + len(program.rows)
    _require(len(after) == end+1 and head == start and after[end] == before[-1]
             and ''.join(after[c.START:end]) == body, 'unexpected PER insertion')
    for n, (a, b) in enumerate(zip(before[:-1], after[:c.START], strict=True)):
        if n in NOTICE_CODES or (not control and n in HOOKS):
            _require(b == edit_rule(n, a, program.labels, end, program.scout_inputs()) and a != b, 'incorrect hook')
            after[n] = a
    _require(start + ''.join(after[:c.START]) + after[end] == old, 'unrelated rule drift')
    _require(Counter(i for i, part in enumerate(after[:c.START]) for _ in CHAT.finditer(part))
             == Counter({**dict.fromkeys(NOTICE_CODES | KEEP, 1), 5659: 4}), 'unexpected original chat')


def patch(raw, *, control=False, program=None):
    """`program` links an unpackaged candidate instead of K1. build() never passes it."""
    src = raw.decode('utf-8')
    _require(not re.search(r'(?<!\d)129\d\d(?!\d)', src), 'contact goals in use')
    program = program or (c.Program() if control else c.program())
    head, parts = blocks(src)
    end = c.START + len(program.rows)
    _require(len(parts) == c.START + 1 and end < 10000, 'base rule count or limit')
    for i in (NOTICE_CODES if control else HOOKS | NOTICE_CODES):
        parts[i] = edit_rule(i, parts[i], program.labels, end, program.scout_inputs())
    parts.insert(c.START, program.render().replace('\n', '\r\n'))
    dst = identity(head + ''.join(parts), control=control)
    verify_patch(src, dst, program, control=control)
    _require(Counter(i for i, part in enumerate(blocks(dst)[1]) for _ in CHAT.finditer(part))
             == Counter({5659: 4, 8705: 1, 8706: 1, 8710: 1}), 'debug chat remains')
    _require(all(x.decode() in dst for x in native_core.CREDITS)
             and max(map(len, dst.splitlines())) < 255, 'attribution or line length')
    return dst.encode('utf-8')


def frozen(raw):
    return sha(raw) == json.loads(LOCK.read_bytes())['package']['per_sha256']


def dry_link(raw, program, goals, *, synthetic=False):
    """Link a candidate into a whole K script in memory and check every rule. Never writes a package.

    Only the frozen K script counts as a host. `synthetic` is for public same-shape tests
    and stays marked as such in the receipt. Destinations are checked as far as static_jumps()
    can read them. tools.net_candidate_preflight reports the rest and is the acceptance gate.
    """
    proven = frozen(raw)
    _require(proven or synthetic, 'host is not the frozen K script, refusing to link')
    _require(not c.occupied(raw.decode(), goals), 'candidate goals in use')
    dst = patch(raw, program=program)
    info = native_inventory.checked(dst)  # Raises if ANY rule exceeds 32 elements.
    rules = teacher_flow.parse(dst.decode())[0]
    _require(len(rules) == info['rules'], 'rule counts disagree')
    static_jumps(dst.decode(), rules)
    return dst, dict(host='frozen K' if proven else 'synthetic', packaged=False, tested_in_game=False,
                     rules=info['rules'], max_elements=info['max_elements'])


def contact_logger(name, head, trace):
    block = p.logger(head=head, foot=head+1, trace=trace, name=name)
    for item in trace:
        if isinstance(item, str):
            # Constants for fields that the dedicated scout path does not have.
            block = block.replace(f'xsGetGoal({item})', item)
    return block


def loggers(*, control=False):
    notice_trace = (OWNER, p.NOW, CODE, VALUE)
    _require(len(wire.NOTICE_FIELDS) == len(notice_trace) and
             len(c.TRACE) == len(c.SCOUT_TRACE) == len(wire.CONTACT_FIELDS), 'trace shape')
    text = p.logger(head=wire.NOTICE_HEAD, foot=wire.NOTICE_HEAD+1,
                    trace=notice_trace, name='abNoticeRecord')
    # Allow messages during early initialization before K copies p.SELF.
    text = text.replace(f'xsGetGoal({p.SELF})', f'xsGetGoal({OWNER})')
    if control:
        return parent.lines(text+'\n')
    for name, trace in (('abContactRecord', c.TRACE), ('abScoutRecord', c.SCOUT_TRACE)):
        text += '\n' + contact_logger(name, wire.CONTACT_HEAD, trace)
    return parent.lines(text+'\n')


def route_loggers():
    """XS for the unpackaged route recheck candidate. It has no K1 contact recorder at all."""
    text = loggers(control=True).decode()
    for name, trace in zip(c.ROUTE_RECORDERS, (c.ROUTE_TRACE, c.ROUTE_SCOUT_TRACE), strict=True):
        _require(len(trace) == len(ROUTE_FIELDS), 'trace shape')
        text += parent.lines('\n' + contact_logger(name, ROUTE_HEAD, trace) + '\n').decode()
    return text.encode()


def _route_ok(e):
    """What the candidate must have established before it writes a record."""
    why, since, now, until = (e[k] for k in ('reason', 'since', 'clock', 'until'))
    extra = tuple(e[k] for k in ('other_id', 'memory', 'memory_1', 'memory_2'))
    if (not 1 <= e['seat'] <= 8 or e['seconds'] < 0 or e['n'] < 1 or e['ram'] not in (0, 1)
            or min(e[k] for k in ('spears', 'skirms', 'under', 'gx', 'gy', 'goalx', 'goaly')) < 0):
        return False
    if why == 8:
        return wire._scout_ok(e) and (*extra, since, now) == (-1, 0, -1, -1, -1, -1) and until >= 0
    if (why not in c.REASONS and why != c.REROUTE or not wire._group_ok(e) or now < 0
            or not 1 <= e['group'] <= 6 or e['memory'] not in (0, c.INCOMPLETE)):
        return False
    if why == c.REROUTE:
        return (e['tower_id'] > 0 and c.INCOMPLETE not in extra and since <= now < until
                and until == min(now+1400, since+c.CHAIN))
    if why in (5, 6):
        return since == now >= until  # An attack starts no cooldown.
    return since == now and until == now + (650 if why == 9 else 1400)


def route_split(blob):
    """Take out candidate records. The rest is K's stream. Refuse any K1 contact record in it."""
    view = memoryview(blob).cast('B')
    rest, events, pos = bytearray(), [], 0
    known = {**net_fork_wire.LENGTH, wire.NOTICE_HEAD: wire.NOTICE.size, ROUTE_HEAD: ROUTE.size}
    while pos < len(view):
        if pos + 4 > len(view):
            raise ValueError('short record header')
        head, = struct.unpack_from('<i', view, pos)
        size = known.get(head)
        if not size or pos + size > len(view):
            raise ValueError(f'unknown, foreign or incomplete frame at {pos}')
        if head == ROUTE_HEAD:
            nums = ROUTE.unpack_from(view, pos)
            e = dict(zip(ROUTE_FIELDS, nums[1:-1], strict=True))
            if nums[-1] != ROUTE_HEAD+1 or not _route_ok(e):
                raise ValueError(f'bad route candidate frame at {pos}')
            events.append({**e, 'offset': len(rest)})
        else:
            rest.extend(view[pos:pos+size])
        pos += size
    return bytes(rest), events


def build(source, *, control=False):
    name, version, mod = CONTROL if control else (NAME, VERSION, MOD)
    extra = 0 if control else 4
    lock = json.loads(LOCK.read_bytes())['package']
    _require(sha(source) == lock['zip_sha256'], 'expected frozen AB-NetK archive')
    parts = xs_archive.read_zip(source, k.NAME)
    old, prior = parts[k.NAME+'.per'], parts[k.NAME+'.xs']
    _require(sha(old) == lock['per_sha256'] and sha(prior) == lock['xs_sha256']
             and not re.search(rb'xs(?:Set|Get)Goal\(129\d\d\b|ab(?:Contact|Scout|Notice)Record', prior),
             'unexpected base or occupied XS symbols')
    raw = patch(old, control=control)
    script = loggers(control=control) + prior
    inventory = native_inventory.checked(raw)
    scan = native_core.inspect_per(raw)
    before = DIRECT.findall(old)
    _require(len(before) == 276 and DIRECT.findall(raw)[:276] == before
             and scan['direct'] == 276 + extra and not scan['loads']
             and inventory['rules'] == c.START + 1 + (0 if control else len(c.program().rows))
             and scan['xs'] == lock['xs_calls'] + len(NOTICE_CODES) + extra,
             'commands, rule count or XS callbacks drifted')
    blob = xs_archive.make_zip(name, parts[k.NAME+'.ai'], raw, script)
    saved = xs_archive.read_zip(blob, name)
    _require(saved[name+'.per'] == raw and saved[name+'.xs'] == script, 'ZIP round trip')
    receipt = dict(schema='ab.contact.release.v1', name=name, version=version, mod=mod,
                   base=k.NAME, base_sha256=sha(source), zip_sha256=sha(blob),
                   per_sha256=sha(raw), xs_sha256=sha(script), model_sha256=lock['model_sha256'],
                   inventory=inventory, xs_calls=scan['xs'], old_direct_sites=len(before),
                   new_direct_sites=scan['direct']-len(before), hooks=[] if control else sorted(HOOKS),
                   notices=len(NOTICE_CODES), camp_placement_changed=False,
                   contact_authority='native' if control else 'static PER', new_trained_weights=False, tested_in_game=False)
    return blob, receipt


def package(folder=RELEASES):
    source = (folder/(k.MOD+'.zip')).read_bytes()
    builds = [build(source, control=flag) for flag in (True, False)]
    receipts = {info['name']: info for _, info in builds}
    _require(receipts == json.loads(RECEIPT.read_bytes()), 'unexpected K0/K1 build')
    for blob, info in builds:
        snapshot(folder/(info['mod']+'.zip'), blob)
    return receipts


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--releases', type=Path, default=RELEASES)
    print(json.dumps(package(cli.parse_args().releases), indent=2, sort_keys=True))
