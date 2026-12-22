"""Attach a read-only 0.7.5 advisor to the authenticated 0.7.4 J2 build, locally."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from tools import (learned_priority as q, net_ablation as parent, net_early_per as early,
                   net_fire_per as fire, net_fork_per as features, net_fork_xs as xs,
                   net_per as p, net_link, project_data, native_inventory, xs_archive)
from tools.learned_link import _once, _require
from tools.net_retreat_data import snapshot

NAME, VERSION, MOD = 'AB-NetK', '0.7.5', 'AOE2_BOT-Net-075'
BASE, ARM = 'AB-NetJ2', 'net'
HEAD = 75021601
TRACE = (p.SELF, p.NOW, early.SERIAL, early.PLAYER, xs.ACK, features.VALID, features.ADVICE,
         *features.RAW, *xs.INPUTS, *xs.SCORES)
START = 9240


def layout():
    # Called after abEarlyRecord and before the old unconditional jump to 709.
    raw = features.RAW
    back = fire.jump(709)
    guards = [p.eq(early.HOSTILE, 1), p.eq(early.CIV, 7),
              *[p.eq(g, 0, '>=') for g in early.RAW[:9]]]
    parts = [p.rule([p.TRUE], p.put(features.VALID, 0)),
             p.rule(guards, p.put(features.VALID, 1)),
             p.rule([p.eq(features.VALID, 0)], back),
             p.rule([p.TRUE], *[q.copy(g, src) for g, src in zip(raw[:9], early.RAW[:9], strict=True)],
                    f'(up-get-fact housing-headroom 0 {raw[9]})',
                    f'(up-get-fact resource-amount amount-total-queued-count {raw[10]})',
                    q.copy(raw[11], p.NOW)),
             *features.rules(), p.rule([p.TRUE], '(xs-script-call "abForkRecord")', back)]
    text = ''.join(parts)
    n = native_inventory.checked(text.encode('ascii'))['rules']
    _require(len(parts) == n and START+n < 10000 and max(map(len, text.splitlines())) < 255,
             'invalid PER budget')
    return START+n, parent.lines(text)


def patch(raw, *, reverse=False):
    end, body = layout()
    last = parent.lines(p.rule([p.TRUE], '(do-nothing)'))+net_link.base.END

    def go(i):
        return parent.lines(p.rule([p.TRUE], fire.jump(i)))

    anchor = parent.lines(early.observe()[-1])
    if not reverse:
        _require(raw.count(fire.jump(START).encode()) == 1 and
                 raw[:raw.index(anchor+go(709))].count(b'(defrule') == 9201 and
                 raw[:raw.index(last)].count(b'(defrule') == START, 'changed J2 hook')
        _require(not re.search(rb'(?<!\d)128\d\d(?!\d)', raw), 'reserved goals occupied')
    edits = [(b'(include "AB-NetJ2.xs")', f'(include "{NAME}.xs")'.encode()),
             (b'(up-change-name "AB-NetJ2 0.7.4")', f'(up-change-name "{NAME} {VERSION}")'.encode()),
             (go(START), go(end)), (anchor+go(709), anchor+go(START)), (last, body+last)]
    for old, new in reversed(edits) if reverse else edits:
        raw = _once(raw, new, old) if reverse else _once(raw, old, new)
    return raw


def build(source, model):
    """Reversible construction only. No installation and no in-game write permissions."""
    lock = json.loads(parent.LOCK.read_bytes())
    _require(parent.sha(source) == lock['arms'][ARM]['zip_sha256'], 'not the frozen J2 archive')
    files = xs_archive.read_zip(source, BASE)
    original, previous = files[BASE+'.per'], files[BASE+'.xs']
    _require(not re.search(rb'xs(?:Set|Get)Goal\(128\d\d\b|abFork', previous), 'occupied XS symbols')
    raw = patch(original)
    _require(patch(raw, reverse=True) == original, 'failed to restore J2')
    code = xs.render(model)
    _require(xs.decode(code) == model, 'failed to decode XS')
    logger = p.logger(head=HEAD, foot=HEAD+1, trace=TRACE, name='abForkRecord')
    script = parent.lines(code+'\n'+logger+'\n')+previous
    scan = net_link.base.core.inspect_per(raw)
    inventory = native_inventory.checked(raw)
    _require(inventory['rules'] == layout()[0]+1 and not scan['loads']
             and scan['direct'] == lock['inventory']['footprints']['direct_orders']
             and scan['xs'] == lock['xs_calls']+2, 'unexpected orders, loads or calls')
    blob = xs_archive.make_zip(NAME, files[BASE+'.ai'], raw, script)
    saved = xs_archive.read_zip(blob, NAME)
    _require(saved[NAME+'.per'] == raw and saved[NAME+'.xs'] == script, 'archive mismatch')
    receipt = dict(schema='ab.fork.observer.v1', version=VERSION, base=BASE, name=NAME, mod=MOD,
                   base_zip=parent.sha(source), zip_sha256=parent.sha(blob), per_sha256=parent.sha(raw),
                   xs_sha256=parent.sha(script), scorer_sha256=parent.sha(code.encode()),
                   prior_rules=lock['inventory']['rules'], inventory=inventory,
                   xs_calls=scan['xs'], direct_orders=scan['direct'], authority='J2 only',
                   new_order_authority=False, tested_in_game=False)
    return blob, receipt


def package(release, folder):
    frozen = json.loads((folder/'frozen.json').read_bytes())
    raw = (folder/'model.json').read_bytes()
    _require(frozen['schema'] == 'ab.fork.selection.v1' and
             frozen['files']['model.json'] == sha256(raw).hexdigest(), 'wrong model')
    source = release/(parent.identity(ARM)[1]+'.zip')
    blob, receipt = build(source.read_bytes(), json.loads(raw))
    _require(frozen['xs_sha256'] == receipt['scorer_sha256'], 'wrong scorer')
    receipt.update(job=frozen['job'], model_sha256=parent.sha(raw))
    snapshot(release/(MOD+'.zip'), blob)
    snapshot(folder/'package.json', json.dumps(receipt, sort_keys=True, indent=2).encode()+b'\n')
    return receipt


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--release', type=Path, default=net_link.ARC_ARCHIVE.parent)
    ap.add_argument('--folder', type=Path,
                    default=project_data.data_root()/'training/ab-net-075-v1')
    args = ap.parse_args()
    print(json.dumps(package(args.release, args.folder), sort_keys=True, indent=2))
