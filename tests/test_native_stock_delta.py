"""Synthetic tests for tools.native_stock_delta without local packages or submodules."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import native_core as core, native_inventory as inv, native_stock_delta as delta

ZONES = ((0, 1, 'system', 'a'), (1, 2, 'defense', 'b'), (2, 3, 'strategy', 'c'), (3, 4, 'system', 'd'))


def make_per(ident: bytes, *, hdr: bytes = b'(defconst k 1)\r\n', bodies=(b'1', b'2', b'3'), credits=core.CREDITS):
    r0 = b'\r\n'.join((b'(defrule (true) =>', *credits, ident, b'(up-target-objects 0 1 2 3))')) + b'\r\n'
    rules = [r0] + [b'(defrule (true) => (set-goal 1 ' + b + b'))\r\n' for b in bodies]
    return hdr + b''.join(f'; Rule #{i}\r\n'.encode('ascii') + r for i, r in enumerate(rules))


class TestNativeStockDelta(unittest.TestCase):
    def test_pure_compare_roles_alignment_and_header(self):
        stock, other = make_per(delta.STOCK_ID), make_per(delta.CORE_ID, bodies=(b'9', b'2', b'8'))
        res = delta.compare_per(stock, other, zones=ZONES)
        self.assertEqual((res['version'], res['header_differs'], res['rules'], res['same'], res['different']),
                         ('0.6.0', False, 4, 2, 2))
        self.assertEqual(res['roles'], {'system': {'rules': 2, 'same': 1, 'different': 1},
                                        'defense': {'rules': 1, 'same': 0, 'different': 1},
                                        'strategy': {'rules': 1, 'same': 1, 'different': 0}})
        self.assertEqual((res['stock_per_sha256'], res['per_sha256']),
                         (sha256(delta.align_stock(stock)).hexdigest(), sha256(other).hexdigest()))
        hdr = delta.compare_per(stock, make_per(delta.CORE_ID, hdr=b'(defconst k 2)\r\n'), zones=ZONES)
        self.assertEqual((hdr['header_differs'], hdr['same'], hdr['different']), (True, 4, 0))

    def test_rejects_broken_numbering_count_and_attribution(self):
        stock, other = make_per(delta.STOCK_ID), make_per(delta.CORE_ID)
        for sample in (stock.replace(b'#2\r\n', b'#9\r\n'), stock.replace(b'#1\r\n', b'#01\r\n'),
                       stock.replace(b'#1\r\n', b'#1\n'), stock + b'; Rule #4\r\n(defrule (true) => (do-nothing))\r\n',
                       stock.replace(b'1 1))', b'1 1))(defrule (true) => (do-nothing))'),
                       make_per(delta.STOCK_ID, credits=(core.CREDITS[0],)),
                       stock.replace(core.CREDITS[0], b'; ' + core.CREDITS[0]), other,
                       stock.replace(delta.STOCK_ID, delta.STOCK_ID + b'\r\n' + delta.STOCK_ID)):
            with self.assertRaises(ValueError):
                delta.compare_per(sample, other, zones=ZONES)
        with self.assertRaises(ValueError):
            delta.compare_per(stock, other)

    def test_zips_checks_and_cli_deterministic_json(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        s_per, c_per = make_per(delta.STOCK_ID), make_per(delta.CORE_ID, bodies=(b'9', b'2', b'3'))
        s_zip, c_zip = core.native_zip.make_zip('AB-Stock', b'', s_per), core.native_zip.make_zip('AB-Core', b'', c_per)
        s_path, c_path, checks = root / 'stock.zip', root / 'core.zip', root / 'checks.json'
        s_path.write_bytes(s_zip)
        c_path.write_bytes(c_zip)
        valid = {'version': '0.6.0', 'per_sha256': sha256(c_per).hexdigest(),
                 'stock_per_sha256': sha256(delta.align_stock(s_per)).hexdigest()}
        checks.write_text(json.dumps(valid), encoding='utf-8')
        s_rec = dict(core.stock_recipe(), zip_sha256=sha256(s_zip).hexdigest())
        c_rec = dict(core.recipe(), zip_sha256=sha256(c_zip).hexdigest())
        with (patch.object(inv, 'SIZE', 4), patch.object(inv, 'layout', return_value=ZONES),
              patch.object(core, 'CHECKS', checks), patch.object(core, 'STOCK_ARCHIVE', s_path),
              patch.object(core, 'ARCHIVE', c_path), patch.object(core, 'stock_recipe', return_value=s_rec),
              patch.object(core, 'recipe', return_value=c_rec)):
            buf = io.StringIO()
            with redirect_stdout(buf):
                delta.main([])
            raw = buf.getvalue()
            data = json.loads(raw)
            self.assertEqual((raw, data['rules'], data['same'], data['different']),
                             (json.dumps(data, sort_keys=True) + '\n', 4, 3, 1))
            self.assertFalse(any(s in raw for s in (str(root), 'stock.zip', 'core.zip', 'defrule', 'up-change-name')))
            for broken in ({'version': '0.6.0', 'per_sha256': valid['per_sha256']},
                           {'version': '0.6.0', 'stock_per_sha256': valid['stock_per_sha256']},
                           dict(valid, per_sha256='0' * 64)):
                checks.write_text(json.dumps(broken), encoding='utf-8')
                with self.assertRaises(ValueError):
                    delta.compare_zips(s_zip, c_zip)
            checks.write_text(json.dumps(valid), encoding='utf-8')
            with self.assertRaises(ValueError):
                delta.compare_zips(c_zip, s_zip)
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                delta.main(['--stock', str(root / 'missing.zip')])
            self.assertEqual(out.getvalue(), '')
