"""Synthetic checkpoints. No local profile is needed."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import zlib

from tests.test_save_snapshot import synthetic
from tests.test_net_link import MODEL
from tools import net_decode, net_link, net_per as p
from tools.net_capture import capture, _composition
from tools import save_snapshot as save


def image(*, legacy=False, live=False, slot=2):
    g = [-1] * 12071
    g[8:14] = [1, 790, 565, 443485, 0, 443485]
    g[p.NOW] = 443
    if not legacy:
        g[p.HEALTH], g[p.SELF], g[p.STAMP] = 1, slot, p.INITIALIZED
        g[p.CALLS], g[p.MISSED] = int(live), 0
        g[p.VISITS], g[p.IN_AGE], g[p.HAS_TARGET] = 9, 5, 3
        g[p.ELIGIBLE] = g[p.MULTIPLE] = g[p.CHANGES] = int(live)
        g[p.ISSUED] = g[p.ISSUED_ALL] = int(live)
        x = list(p.PROBES[0 if live else -1])
        g[p.LAST:] = [3 if live else 1, slot, 7, 1 if live else 0, 2, *x, *net_decode.score(MODEL, x)]
    return g


class Capture(unittest.TestCase):
    def read(self, *rows, initial=False, slot=2, label=None):
        name = label or ('AB-Net 0.6.4' if initial else f'{net_link.NAME} {net_link.VERSION}')
        buf = synthetic(seats=4, time_ms=443852, names={2: name.encode()})
        data = zlib.decompress(buf, -15) + b''.join(struct.pack('<12071i', *row) for row in rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.aoe2spgame'
            path.write_bytes(zlib.compress(data, wbits=-15))
            return capture(path, slot=slot, model=MODEL, initial=initial)['network']

    def test_distinguish_unset_probe_and_live(self):
        a = image(legacy=True)
        self.assertEqual(self.read(a, initial=True)['status'], 'uninitialized')
        self.assertEqual(self.read(image())['status'], 'probe_only')
        r = self.read(image(slot=4), image(live=True))
        self.assertEqual((r['status'], r['calls'], r['issued']), ('live', 1, 1))
        self.assertEqual(r['last']['x'], list(p.PROBES[0]))
        b = image()
        b[p.HEALTH] = -1
        self.assertEqual(self.read(b)['status'], 'probe_failed')

    def test_map_counts_do_not_replace_per_observations(self):
        data = zlib.decompress(synthetic(seats=2, with_units=True), -15)
        # The fixture contains a live ram and a dead knight. Replace the ram with an archer.
        data = data.replace(struct.pack('<BBH', 70, 1, 1258), struct.pack('<BBH', 70, 1, 4))
        cp = save._snapshot(data)
        cp['players'][0]['military_population'] = 1
        _composition(data, cp)
        self.assertEqual(cp['players'][0]['map_base_ids'], [0, 0, 1, 0])
        self.assertEqual(cp['players'][1]['map_base_ids'], [0, 0, 0, 0])
        cp = save._snapshot(data)
        _composition(data, cp)
        self.assertNotIn('map_base_ids', cp['players'][0])

    def test_wrong_label_clock_slot_stamp_score_counter_or_ambiguous(self):
        for bad in (dict(slot=1), dict(label='private'), dict(initial=True)):
            with self.assertRaises(ValueError):
                self.read(image(), **bad)
        for i in (p.STAMP, p.NOW, 13, p.LAST + 20, p.LAST + 2,
                  p.ISSUED, p.CALLS, p.LAST + 4, p.LAST + 3):
            g = image()
            g[i] = 9999
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.read(g)
        with self.assertRaises(ValueError):
            self.read(image(), image())
