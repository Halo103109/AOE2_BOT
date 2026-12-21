"""AB-Fleet only renames AB-Core and raises the two boat group sizes, byte for byte."""
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import native_core as core
from tools import native_fleet as fleet

MIN = b'(up-modify-sn sn-minimum-boat-attack-group-size c:= %d)'
MAX = b'(up-modify-sn sn-maximum-boat-attack-group-size c:= %d)'


def script(name=b'AB-Core', n=1, mins=2, maxs=2, names=1):
    rule = lambda *body: b'(defrule (true) =>\r\n  ' + b'\r\n  '.join(body) + b')'
    return b'\r\n'.join([
        b'; AB-Core 0.6.0 c:= 1)',
        rule(*core.CREDITS, *[b'(up-change-name "%s 0.6.0")' % name] * names),
        *[rule(MIN % n)] * mins, *[rule(MAX % n)] * maxs,
        rule(b'(up-modify-sn sn-maximum-town-size c:= 1)', b'(up-target-objects 0 1 2 3)'),
        b'(defrule (goal 1 1) =>\n  (up-jump-rule 1))\n'])


CORE = core.native_zip.make_zip('AB-Core', b'', script())
FLEET = core.native_zip.make_zip('AB-Fleet', b'', script(b'AB-Fleet', 3))


class TestNativeFleet(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    @contextmanager
    def pin(self, core_blob=CORE, fleet_blob=FLEET):
        real_core, real_fleet = core.recipe, fleet.recipe  # fleet.recipe calls core.recipe
        with ExitStack() as stack:
            for mod, real, blob in ((core, real_core, core_blob), (fleet, real_fleet, fleet_blob)):
                fake = lambda real=real, h=sha256(blob).hexdigest(): dict(real(), zip_sha256=h)
                stack.enter_context(patch.object(mod, 'recipe', side_effect=fake))
            yield stack.enter_context(patch.object(core, 'check', wraps=core.check))

    def cli(self, *argv):
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            fleet.main(list(argv))

    def test_recipe(self):
        p, base = fleet.recipe(), core.recipe()
        self.assertEqual(fleet.ARCHIVE, core.ROOT / 'build/releases/AOE2_BOT-Fleet-060.zip')
        self.assertEqual(p, dict(base, name='AB-Fleet', mod='AOE2_BOT-Fleet-060', zip_sha256=(
            '4dfd91ba78f347b28e3c0e317c8fdab7183c487fdddbbe287e5c95beb1e10d4e')))
        self.assertEqual(p['version'], '0.6.0')

    def test_only_name_and_boat_sizes_change(self):
        with self.pin() as check:
            out = fleet.make_fleet(CORE)
        self.assertEqual(out, FLEET)
        self.assertEqual([(c.args[0], c.args[1]['name']) for c in check.call_args_list],
                         [(CORE, 'AB-Core'), (FLEET, 'AB-Fleet')])
        per = core.native_zip.read_zip(out, 'AB-Fleet')['AB-Fleet.per']
        src = script()
        for kept in (*core.CREDITS, b'sn-maximum-town-size c:= 1)', b'; AB-Core 0.6.0 c:= 1)',
                     b'(up-jump-rule 1))\n'):
            self.assertEqual(per.count(kept), src.count(kept))
        for end in (b'\r\n', b'\n'):
            self.assertEqual(per.count(end), src.count(end))
        self.assertEqual((per.count(MIN % 3), per.count(MAX % 3), per.count(MIN % 1)), (2, 2, 0))

    def test_wrong_core_counts_or_output_are_rejected(self):
        with self.assertRaises(ValueError):
            fleet.make_fleet(CORE)  # real pinned hash differs from the synthetic sample
        with self.pin(), self.assertRaises(ValueError):
            fleet.make_fleet(CORE + b'!')
        with self.pin(fleet_blob=b'other'), self.assertRaises(ValueError):
            fleet.make_fleet(CORE)
        for case in (dict(mins=1), dict(mins=3), dict(maxs=1), dict(maxs=3), dict(names=2)):
            blob = core.native_zip.make_zip('AB-Core', b'', script(**case))
            naive = core.native_zip.make_zip('AB-Fleet', b'', script(b'AB-Fleet', 3, **case))
            with self.subTest(case), self.pin(blob, naive), self.assertRaises(ValueError):
                fleet.make_fleet(blob)

    def test_cli_build_check_install(self):
        src, out, local = self.dir / 'core.zip', self.dir / 'fleet.zip', self.dir / 'p/mods/local'
        src.write_bytes(CORE)
        local.mkdir(parents=True)
        with self.pin(), patch('subprocess.run', side_effect=AssertionError('no process')):
            self.cli('build', '--source', str(src), '--archive', str(out))
            src.unlink()  # check and install must not need the source
            self.cli('check', '--archive', str(out))
            self.cli('install', str(local), '--archive', str(out))
        self.assertEqual(out.read_bytes(), FLEET)
        target = local / 'AOE2_BOT-Fleet-060/resources/_common/ai'
        self.assertEqual((target / 'AB-Fleet.per').read_bytes(), script(b'AB-Fleet', 3))

    def test_cli_wrong_archive_writes_nothing(self):
        bad, out, local = self.dir / 'bad.zip', self.dir / 'fleet.zip', self.dir / 'p/mods/local'
        bad.write_bytes(core.native_zip.make_zip('AB-Fleet', b'', script(b'AB-Fleet', 3) + b' '))
        (self.dir / 'wrong.zip').write_bytes(FLEET)  # a fleet is the wrong build source
        local.mkdir(parents=True)
        with self.pin():
            for argv in (('check', '--archive', str(bad)),
                         ('install', str(local), '--archive', str(bad)),
                         ('build', '--source', str(self.dir / 'wrong.zip'), '--archive', str(out))):
                with self.subTest(argv), self.assertRaises(SystemExit):
                    self.cli(*argv)
        self.assertEqual(list(local.iterdir()), [])
        self.assertFalse(out.exists())
