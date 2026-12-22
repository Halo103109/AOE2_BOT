"""Build four authenticated, reversible 0.7.4 research packages locally.

The input is an operator-built 0.7.1 archive. No native script or weight file
is redistributed. Verify the complete group before writing any package.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import net_ablation_per as a, net_link as link, net_range as opt, net_per as p
from tools import native_inventory, xs_archive
from tools.learned_link import _once, _require

SOURCE = 'eca868992fb590f9b22a91fe3baa3b0ea71739056f57bdad8d7de5e80560b05b'
VERSION = '0.7.4'
LOCK = link.ARC_LOCK.with_name('ab-net-074.json')
NATIVE = {5976: '0204b5a018b960b6a4ab97d42cfd1403ce51350d409b3380ec439372f3f5cef8',
          5980: 'd3f8f9f1c26b6ce1fc4dcf1f955a9efe2576f2f3308225e405832e708c6a17ed'}


def identity(arm):
    index = a.number(arm)
    return f'AB-NetJ{index}', f'AOE2_BOT-Net-074-{index}'


def sha(raw):
    return sha256(raw).hexdigest()


def lines(s):
    return s.replace('\n', '\r\n').encode('ascii')


def layout(arm):
    addresses, parts = [], []
    at = a.END
    for text in (a.sample(arm), a.choose(), a.attempt(), a.fail()):
        addresses.append(at)
        parts.append(text)
        at += native_inventory.checked(text.encode('ascii'))['rules']
    body = ''.join(parts)
    _require(at < 10000 and max(map(len, body.splitlines())) < 255, 'PER budget')
    return [*addresses, at], lines(body)


def _redirect(raw, n, old, new, reverse):
    first, after = (lines(f'; Rule #{j}\n') for j in (n, n+1))
    _require(raw.count(first) == raw.count(after) == 1, 'native label drift')
    lo, hi = raw.index(first), raw.index(after)
    block = raw[lo:hi]
    original = _once(block, new, old) if reverse else block
    _require(sha(original) == NATIVE[n], 'native code drift')
    return raw[:lo] + (original if reverse else _once(original, old, new)) + raw[hi:]


def _jump(rule, to):
    _require(rule.endswith('\n)\n') and rule.count('=>') == 1, 'invalid generated rule')
    return lines(rule[:-2] + '    ' + a.jump(to) + '\n)\n')


def patch(raw, arm, *, reverse=False):
    name, _ = identity(arm)
    (sample, choose, attempt, fail, end), body = layout(arm)
    clock = p.rule([p.TRUE], f'(up-get-fact game-time 0 {p.NOW})')
    first, *_, gate = opt.option()
    tail = lines(p.rule([p.TRUE], '(do-nothing)')) + link.base.END
    edits = [(b'(include "AB-NetI.xs")', f'(include "{name}.xs")'.encode()),
             (b'(up-change-name "AB-NetI 0.7.1")', f'(up-change-name "{name} {VERSION}")'.encode()),
             (lines(clock), _jump(clock, sample)), (lines(first), _jump(first, choose)),
             (lines(gate), lines(a.guarded_option()[-1])),
             (lines(p.rule([p.TRUE], a.jump(a.END))), lines(p.rule([p.TRUE], a.jump(end)))),
             (tail, body + tail)]
    if not reverse:
        _require(not re.search(rb'(?<!\d)127(?:0\d|1[0-8])(?!\d)', raw), 'private goals in use')
        for rule, address in ((clock, a.CLOCK), (first, a.OPTION)):
            _require(raw[:raw.index(lines(rule))].count(b'(defrule') == address, 'unexpected hook')
    else:
        edits = [(after, before) for before, after in reversed(edits)]
    for old, new in edits:
        raw = _once(raw, old, new)
    raw = _redirect(raw, 5976, a.NATIVE.encode(), a.jump(attempt).encode(), reverse)
    old = b'(up-set-timer c: 21 c: 35)\r\n\t\t(chat-to-all "WARNING: house placement failed!")'
    return _redirect(raw, 5980, old, a.jump(fail).encode(), reverse)


def normalize(raw, arm):
    """The three intended substitutions must account for every PER difference."""
    name, _ = identity(arm)
    zero, _ = identity('off')
    for text in ('(include "{}.xs")', '(up-change-name "{} ' + VERSION + '")'):
        raw = _once(raw, text.format(name).encode(), text.format(zero).encode())
    return _once(raw, p.put(a.ARM, a.number(arm)).encode(), p.put(a.ARM, 0).encode())


def build(source):
    _require(sha(source) == SOURCE, 'unexpected input zip')
    files = xs_archive.read_zip(source, 'AB-NetI')
    original = files['AB-NetI.per']
    prior = json.loads(link.ARC_LOCK.read_bytes())
    _require(prior['zip_sha256'] == SOURCE and prior['addresses'][-1] == a.END
             and prior['per_sha256'] == sha(original), 'unexpected parent receipt')
    script = lines(a.logger() + '\n') + files['AB-NetI.xs']
    packages, entries = {}, {}
    for arm in a.ARMS:
        name, mod = identity(arm)
        raw = patch(original, arm)
        _require(patch(raw, arm, reverse=True) == original, 'irreversible treatment')
        invariant = normalize(raw, arm)
        if arm == 'off':
            common = invariant
        _require(common == invariant, 'unmatched treatment')
        addresses, _ = layout(arm)
        inv = native_inventory.checked(raw)
        scan = link.base.core.inspect_per(raw)
        _require(inv['rules'] == addresses[-1] + 1 and scan['loads'] == 0
                 and scan['direct'] == prior['inventory']['footprints']['direct_orders']
                 and scan['xs'] == prior['xs_calls'] + 1, 'hook scan mismatch')
        blob = xs_archive.make_zip(name, files['AB-NetI.ai'], raw, script)
        stored = xs_archive.read_zip(blob, name)
        _require(stored[name+'.per'] == raw and stored[name+'.xs'] == script, 'zip mismatch')
        packages[arm] = blob
        entries[arm] = dict(id=a.number(arm), name=name, mod=mod, zip_sha256=sha(blob),
                            per_sha256=sha(raw), normalized_sha256=sha(invariant))
    receipt = dict(schema='ab.ablation.v1', version=VERSION, arms=entries, source_zip=SOURCE,
                   inventory=inv, tail_addresses=addresses, xs_sha256=sha(script),
                   xs_bytes=len(script), xs_calls=scan['xs'], weights=prior['model_sha256'],
                   parent_models={k: v for k, v in prior.items() if k.endswith('model_sha256')})
    return packages, receipt


def write(packages, receipt, folder):
    """Never silently replace an older artifact or install into a game directory."""
    folder.mkdir(parents=True, exist_ok=True)
    targets = [(folder/(identity(k)[1]+'.zip'), data, k) for k, data in packages.items()]
    for path, data, arm in targets:
        if path.exists() and (path.is_symlink() or path.read_bytes() != data):
            raise ValueError(f'archive conflict: {path.name}')
    for path, data, arm in targets:
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(data)
        _require(sha(path.read_bytes()) == receipt['arms'][arm]['zip_sha256'], 'disk mismatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=link.ARC_ARCHIVE)
    parser.add_argument('--out', type=Path, default=link.ARC_ARCHIVE.parent)
    args = parser.parse_args()
    packages, receipt = build(args.source.read_bytes())
    _require(receipt == json.loads(LOCK.read_bytes()), 'unverified ablation manifest')
    write(packages, receipt, args.out)
    for arm, entry in receipt['arms'].items():
        print(arm, entry['mod'], entry['zip_sha256'])


if __name__ == '__main__':
    main()
