"""Exercise the local release without calling Steam, a network or the real compiler."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import native_core as core

LOG = '\r\r\n'.join(
    [f"Loading: 'data/build-orders/{key}.xlsx'" for key in core.teacher_audit.ORDERS] + [
        'Goal Usage (STANDARD_MEMORY): 1/15849 (0%)',
        'Goal Usage (FUNCTION_A_MEMORY): 1/38 (2%)',
        'Goal Usage (FUNCTION_B_MEMORY): 1/47 (2%)',
        'Goal Usage (FUNCTION_C_MEMORY): 1/45 (2%)',
        'Goal Usage (FUNCTION_D_MEMORY): 1/20 (5%)',
        'Rule Usage: 1/10000 (0%)',
        'Timer Usage: 1/50 (2%)',
        'SN Usage: 1/302 (0%)',
    ])
FAKE = b'\n'.join([b'(defrule (true) =>', *core.CREDITS, b'(up-change-name "AB-Core 0.6.0")',
                   b'(up-target-objects 0 1 2 3))'])


class TestNativeCore(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)
        self.p = core.recipe()
        self.blob = core.native_zip.make_zip('AB-Core', b'', FAKE)
        self.p['zip_sha256'] = sha256(self.blob).hexdigest()

    def output(self, raw=FAKE):
        ai = self.dir / 'ai'
        ai.mkdir(exist_ok=True)
        (ai / 'AB-Core 0_6_0.ai').write_bytes(b'')
        (ai / 'AB-Core 0_6_0.per').write_bytes(raw)
        return ai

    def test_pins_and_recipe(self):
        self.assertEqual(core.recipe()['builder'], core.native_vendor.COMMIT)
        self.assertNotIn('generic', self.p['openings'])
        self.assertEqual(sum(map(len, self.p['openings'].values())), 6)
        self.assertEqual(len(self.p['options']), 7)
        self.assertTrue(all(self.p['global_options'][k] == 1 for k in core.teacher_audit.SWITCHES))
        self.assertEqual(len(core.native_vendor.pins()), 2)

    def test_compile_collect_install_and_rerun(self):
        self.output()
        blob, limits = core.collect(self.dir, LOG, self.p)
        pair, scan = core.check(blob, self.p)
        self.assertEqual(scan['rules'], limits['rules'][0])
        local = self.dir / 'profile/mods/local'
        local.mkdir(parents=True)
        with patch('subprocess.run', side_effect=AssertionError('unexpected process')):
            target = core.deploy(local, pair, self.p)
            self.assertEqual((target / 'resources/_common/ai/AB-Core.per').read_bytes(), FAKE)
            info = target / 'info.json'
            info.write_bytes(b'{}')
            self.assertEqual(core.deploy(local, pair, self.p), target)
            self.assertEqual(info.read_bytes(), b'{}')

    def test_conflict_in_subscribed_or_wrong_profile(self):
        pair, _ = core.check(self.blob, self.p)
        local = self.dir / 'mods/local'
        local.mkdir(parents=True)
        other = local.parent / 'subscribed/other/resources/_common/ai'
        other.mkdir(parents=True)
        (other / 'AB-Core.ai').touch()
        with self.assertRaises(FileExistsError):
            core.deploy(local, pair, self.p)
        with self.assertRaises(ValueError):
            core.deploy(self.dir, pair, self.p)
        self.assertFalse(list(local.iterdir()))

    def test_incomplete_or_false_success(self):
        with self.assertRaises(ValueError):
            core.collect(self.dir, LOG + '\nERROR: Failed to load build-order', self.p)
        (self.dir / 'ai').mkdir()
        with self.assertRaises(ValueError):
            core.collect(self.dir, LOG, self.p)
        ai = self.output()
        for log in (LOG.replace('generic.xlsx', 'typo'), LOG.replace('1/10000', '2/10000')):
            with self.assertRaises(ValueError):
                core.collect(self.dir, log, self.p)
        (ai / 'unlisted.per').touch()
        with self.assertRaises(ValueError):
            core.collect(self.dir, LOG, self.p)

    def test_missing_identity_credit_or_standalone_logic(self):
        for change in (FAKE.replace(core.CREDITS[0], b';' + core.CREDITS[0]),
                       FAKE.replace(core.CREDITS[1], b''), FAKE.replace(b'AB-Core', b'Old'),
                       FAKE + b'\n(load "missing")', FAKE + b'\n(xs-script-call "x")',
                       FAKE.replace(b'up-target-objects', b'other')):
            with self.assertRaises(ValueError):
                core.inspect_script(change, self.p)

    def test_tamper_and_archive_collision(self):
        path = self.dir / 'out.zip'
        core.save(path, self.blob)
        core.save(path, self.blob)
        with self.assertRaises(FileExistsError):
            core.save(path, self.blob + b'!')
        with self.assertRaises(ValueError):
            core.check(self.blob + b'!', self.p)
        self.assertEqual(path.read_bytes(), self.blob)

    def test_compiler_paths_are_local_and_inputs_are_immutable(self):
        files = {'data/OptionsDefault.ini': b'One = 2', 'data/OptionsGlobalDefault.ini': b'All = 0',
                 'data/build-orders/fake.xlsx': b'original'}
        p = dict(self.p, options={'One': 4}, global_options={'All': 1},
                 openings={'fake': {'C4': [4, 5]}})
        with patch.object(core.native_cells, 'patch_cells', return_value=b'edited') as edit, \
                patch.object(core.native_setup, 'setup', return_value=b'local') as setup:
            core.prepare(self.dir, files, p)
        setup.assert_called_once_with('AB-Core', '0.6.0', self.dir / 'ai')
        edit.assert_called_once_with(b'original', {('build-order', 'C4'): (4, 5)}, shared=True)
        self.assertEqual((self.dir / 'data/Options.ini').read_bytes(), b'One = 4\n')
        self.assertEqual((self.dir / 'data/build-orders/fake.xlsx').read_bytes(), b'edited')
        self.assertEqual(files['data/build-orders/fake.xlsx'], b'original')
        self.assertNotIn('data/setup.ini', files)
