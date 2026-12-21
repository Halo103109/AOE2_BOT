"""AB-NetD. Advice and observation only. No writes to production or score goals."""
from hashlib import sha256
import json

from tools import learned_priority as q, net_aux as a, net_per as p, net_range as r
from tools.net_dual_wire import HEAD, TAIL

IDENTITY = ('AB-NetD', '0.6.7', 'AOE2_BOT-Net-067')
PROBE = (12, 3, 4, 8, 2, 1, 9, 4, 3, 7, 13, 4)
FACTS = ('resource-amount amount-food', 'resource-amount amount-wood',
         'resource-amount amount-gold', 'unit-type-count-total villager-food',
         'unit-type-count-total villager-wood', 'unit-type-count-total villager-gold',
         'unit-type-count villager', 'unit-type-count archer-line',
         'unit-type-count-total archer-line', 'unit-type-count skirmisher-line',
         'unit-type-count-total skirmisher-line', 'civilization 0')
RAW = tuple(range(12137, 12149))
SCOUT, OPTION, HEALTH = range(12149, 12152)
LOG = (f'xsWriteInt({HEAD});',
       *(f'xsWriteInt(xsGetGoal({g}));' for g in range(12120, 12152)),
       f'xsWriteInt({TAIL});')
CALL = '(xs-script-call "abChoice")'


def read(path, receipt):
    evidence = json.loads(receipt.read_bytes())
    blob = path.read_bytes()
    if (evidence['test']['promote'] is not False
            or sha256(blob).hexdigest() != evidence['files']['model.json']):
        raise ValueError('unexpected shadow study or model')
    model = json.loads(blob)
    if a.decode(a.render(model)) != model:
        raise ValueError('auxiliary XS round trip failed')
    return model


def probe(model):
    """Latch only the secondary call off on a failed probe. Primary stays active."""
    from tools.net_emit import score
    expected = score(model, PROBE)
    return [p.rule([p.TRUE], p.put(HEALTH, 0), p.put(OPTION, 0), p.put(a.ACK, 1),
                   *[p.put(g, n) for g, n in zip(a.INPUTS, PROBE, strict=True)], CALL),
            p.rule([p.eq(a.ACK, 2),
                    *[p.eq(g, v) for g, v in zip(a.SCORES, expected, strict=True)]],
                   p.put(HEALTH, 1))]


def intel():
    # Run inside the primary collector's existing bilateral target guard.
    return [p.rule([p.TRUE], p.put(SCOUT, -1),
                   f'(up-get-player-fact target unit-type-count scout-cavalry-line {SCOUT})')]


def observe(*, floor_bins=False):
    chunks = [p.rule([p.TRUE], p.put(a.ACK, 0), q.copy(OPTION, r.ACTION))]
    for offset in (0, 6):
        ops = []
        for i in range(offset, offset + 6):
            ops += [p.put(RAW[i], -1), f'(up-get-fact {FACTS[i]} {RAW[i]})']
        chunks.append(p.rule([p.TRUE], *ops))
    sources = [p.INPUTS[i] for i in (2, 3, 6, 7, 5)] + [SCOUT, *RAW[:6]]
    chunks.append(p.rule([p.TRUE], *[q.copy(g, src)
                                    for g, src in zip(a.INPUTS, sources, strict=True)]))
    for i in (5, 9):
        ops = []
        for j in range(i, min(i + 4, 12)):
            g = a.INPUTS[j]
            if floor_bins and j in (6, 7, 8):
                from tools.net_divider import chunks as division
                ops.extend(division(g, 15 if j == 8 else 10))
                continue
            ops.append(f'(up-modify-goal {g} c:max 0)')
            if j in (6, 7, 8):
                ops.append(f'(up-modify-goal {g} c:/ {15 if j == 8 else 10})')
            ops.append(f'(up-modify-goal {g} c:min 15)')
        chunks.append(p.rule([p.TRUE], *ops))
    chunks += [p.rule([p.eq(HEALTH, 1)], p.put(a.ACK, 1), CALL),
               p.rule([p.eq(a.ACK, 1)], p.put(HEALTH, 0))]
    return chunks
