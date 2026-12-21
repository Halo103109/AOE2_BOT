"""Keep AB-Core and the AB-Stock control apart. Synthetic bytes only: no compiler, network or game."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import native_core as core

CORE_ID, STOCK_ID = (f'(up-change-name "AB-{n} 0.6.0")'.encode() for n in ('Core', 'Stock'))
CHECKS = core.ROOT / 'experiments/teachers/ab-core-060-checks.json'
STOCK_SHA = json.loads(CHECKS.read_bytes())['stock_per_sha256']
REAL = hashlib.sha256
PINNED = (core.ARCHIVE, getattr(core, 'STOCK_ARCHIVE', None))
STOCK = {'name': 'AB-Stock', 'version': '0.6.0', 'mod': 'AOE2_BOT-Stock-060', 'global_options': {},
         'options': {}, 'openings': {},
         'zip_sha256': '9d69604ba5c4977a4573b61dc3337575f5945676c3247562f976adc519c8ed2f'}


def per(*idents):
    return b'\n'.join([b'(defrule (true) =>', *core.CREDITS, *idents, b'(up-target-objects 0 1 2 3))'])


def fake_sha256(data=b''):
    """Only these restored bytes reproduce the pinned stock digest: a lone and a doubled identity."""
    hexed = STOCK_SHA if bytes(data) in (per(CORE_ID), per(CORE_ID, CORE_ID)) else REAL(data).hexdigest()
    return SimpleNamespace(hexdigest=lambda: hexed, digest=lambda: bytes.fromhex(hexed))


class TestNativeStock(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(TemporaryDirectory()))
        self.zips = {n: core.native_zip.make_zip(f'AB-{n}', b'', per(i))
                     for n, i in (('Core', CORE_ID), ('Stock', STOCK_ID))}
        files = {'Core': b'core', 'Stock': b'stock', 'explicit': b'explicit',
                 'core.zip': self.zips['Core'], 'stock.zip': self.zips['Stock']}
        self.paths = {name: self.dir / name for name in files}
        for name, raw in files.items():
            self.paths[name].write_bytes(raw)
        new = {'ARCHIVE': self.paths['Core'], 'STOCK_ARCHIVE': self.paths['Stock'],
               'sources': Mock(return_value={}), 'build': Mock(return_value=(self.zips['Stock'], {}))}
        for name in ('ARCHIVE', 'STOCK_ARCHIVE', 'deploy', 'sources', 'build', 'compile_de'):
            kw = dict(new=new[name], create=True) if name in new else dict(side_effect=AssertionError(name))
            setattr(self, name, self.enterContext(patch.object(core, name, **kw)))  # stray calls raise

    def run_cli(self, *argv):
        with patch('sys.argv', ['native_core', *argv]), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            core.main()

    def test_two_recipes_and_unchanged_default(self):
        base, stock = core.recipe(), core.stock_recipe()
        self.assertEqual((base['name'], len(base['options']), len(base['openings'])), ('AB-Core', 7, 3))
        self.assertEqual({k: stock[k] for k in STOCK}, STOCK)
        self.assertEqual((stock['schema'], stock['builder']), (base['schema'], base['builder']))
        stock['options']['x'] = 1
        self.assertEqual((core.recipe(), core.stock_recipe()['options']), (base, {}))
        self.assertEqual(PINNED, tuple(core.ROOT / f'build/releases/AOE2_BOT-{n}-060.zip'
                                       for n in ('Core', 'Stock')))

    def test_check_routes_identity_and_rejects_the_other_package(self):
        p = {n: dict(r, zip_sha256=REAL(self.zips[n]).hexdigest())
             for n, r in (('Core', core.recipe()), ('Stock', core.stock_recipe()))}
        with patch.object(core, 'verify_stock') as verify:
            core.check(self.zips['Core'], p['Core'])
            core.check(self.zips['Stock'], p['Stock'])
            verify.assert_called_once_with(per(STOCK_ID))
        # Every pairing is wrong: right name with wrong bytes, or right digest with the other name.
        swap = [dict(p[a], zip_sha256=p[b]['zip_sha256']) for a, b in (('Stock', 'Core'), ('Core', 'Stock'))]
        for (n, blob), recipe in product(self.zips.items(), (core.recipe(), core.stock_recipe(), *swap)):
            with self.subTest(blob=n, recipe=recipe['name'], pin=recipe['zip_sha256'][:8]), \
                    patch.object(core, 'verify_stock'), self.assertRaises(ValueError):
                core.check(blob, recipe)

    def test_verify_stock_restores_unique_identity(self):
        with self.assertRaises(ValueError):
            core.verify_stock(per(STOCK_ID))  # synthetic bytes never match the real pinned digest
        with patch('hashlib.sha256', fake_sha256), patch.object(core, 'sha256', fake_sha256), \
                patch.object(core.teacher_audit, 'sha256', fake_sha256):
            core.verify_stock(per(STOCK_ID))
            near = [per(STOCK_ID.replace(a, b)) for a, b in ((b'0.6.0', b'0.6.1'), (b'AB-', b'ab-'))]
            for forged in (per(CORE_ID), per(STOCK_ID, STOCK_ID), per(STOCK_ID).replace(b'3)', b'4)'), *near):
                with self.subTest(forged=forged), self.assertRaises(ValueError):
                    core.verify_stock(forged)

    def test_cli_selects_package_and_explicit_archive(self):
        cases = [(('check',), 'Core', b'core'), (('check', '--stock'), 'Stock', b'stock'),
                 (('check', '--archive', str(self.paths['explicit'])), 'Core', b'explicit'),
                 (('check', '--stock', '--archive', str(self.paths['explicit'])), 'Stock', b'explicit')]
        for argv, name, blob in cases:
            with self.subTest(argv=argv), patch.object(core, 'check', return_value=({}, {})) as check:
                self.run_cli(*argv)
                self.assertEqual((check.call_args[0][0], check.call_args[0][1]['name']), (blob, 'AB-' + name))
        with patch.object(core, 'check', return_value=({'k': b''}, {})):
            self.deploy.side_effect, self.deploy.return_value = None, self.dir
            self.run_cli('install', '--stock', str(self.dir / 'mods/local'))
        self.assertEqual(self.deploy.call_args[0][2]['mod'], 'AOE2_BOT-Stock-060')
        with self.assertRaises(SystemExit):
            self.run_cli('restore', '--stock')
        self.sources.assert_not_called()

    def test_cli_never_bypasses_digest_or_overwrites(self):
        core_zip, stock_zip = str(self.paths['core.zip']), str(self.paths['stock.zip'])
        for argv in (('check', '--stock', '--archive', core_zip), ('check', '--archive', stock_zip),
                     ('install', '--stock', '--archive', core_zip, str(self.dir / 'mods/local'))):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self.run_cli(*argv)
        with patch.object(core, 'check', return_value=({}, {})):
            with self.assertRaises(SystemExit):  # a different stock archive already exists
                self.run_cli('build', '--stock')
            self.assertEqual(self.paths['Stock'].read_bytes(), b'stock')
            self.paths['Stock'].unlink()
            self.run_cli('build', '--stock')
        self.assertEqual(self.build.call_args[0][1]['name'], 'AB-Stock')
        self.assertEqual((self.paths['Stock'].read_bytes(), self.paths['Core'].read_bytes()),
                         (self.zips['Stock'], b'core'))
