"""Offline packaging checks. Full checks run when the private K archive is present."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import net_contact_link as link, net_install, teacher_flow

BASE = link.RELEASES/(link.k.MOD+'.zip')


class ContactLinkTests(unittest.TestCase):
    def test_logger_contract(self):
        script = link.loggers()
        self.assertEqual(script.count(b'xsCreateFile(true)'), 3)
        self.assertEqual(script.count(b'xsCloseFile()'), 3)
        self.assertNotIn(b'xsSetGoal', script)
        self.assertNotIn(b'xsChat', script)
        self.assertNotIn(b'xsGetGoal(-1)', script)
        self.assertNotIn(b'xsGetGoal(0)', script)
        self.assertIn(b'xsGetGoal(12902)', script)
        self.assertEqual(script.count(b'xsWriteInt('),
                         2*(len(link.wire.CONTACT_FIELDS)+2)+len(link.wire.NOTICE_FIELDS)+2)
        self.assertNotIn(b'abContactRecord', link.loggers(control=True))
        with self.assertRaises(ValueError):
            link.build(b'changed base')

    def test_format_number_and_do_not_touch_credit(self):
        message = '(up-chat-data-to-all "failed; result %d" g: 123)'
        result = link.edit_rule(1002, message, {}, 1)
        self.assertIn('(up-log-data _false "failed; result %d" g: 123)', result)
        self.assertIn('(up-modify-goal 12901 g:= 123)', result)
        self.assertIn('(up-modify-goal 12900 c:= 1002)', result)
        self.assertNotIn('chat-data', result)
        self.assertEqual(link.edit_rule(5659, message, {}, 1), message)
        with self.assertRaises(ValueError):
            link.edit_rule(1002, message+message, {}, 1)

    @unittest.skipUnless(BASE.is_file(), 'requires frozen local K')
    def test_build_pair_against_frozen_k(self):
        source = BASE.read_bytes()
        old = link.xs_archive.read_zip(source, link.k.NAME)
        baseline = old[link.k.NAME+'.per']
        bases = link.blocks(baseline.decode())[1]
        with TemporaryDirectory() as root:
            local = Path(root)/'mods/local'
            local.mkdir(parents=True)
            for quiet in (True, False):
                data, receipt = link.build(source, control=quiet)
                name = receipt['name']
                self.assertEqual(receipt, json.loads(link.RECEIPT.read_bytes())[name])
                saved = link.xs_archive.read_zip(data, name)
                self.assertTrue(saved[name+'.xs'].endswith(old[link.k.NAME+'.xs']))
                raw = saved[name+'.per']
                self.assertEqual(raw.count(b'(up-log-data '), 61)
                self.assertEqual(raw.count(b'(chat-to-all '), 6)
                self.assertEqual(raw.count(b'(chat-to-enemies '), 1)
                self.assertNotIn(b'(up-chat-data-', raw)
                self.assertEqual(len(link.DIRECT.findall(raw)), 276 if quiet else 280)
                self.assertEqual(link.DIRECT.findall(raw)[:276], link.DIRECT.findall(baseline))
                blocks = link.blocks(link.identity(raw.decode(), reverse=True, control=quiet))[1]
                for i in (*range(586, 607), *range(761, 1008)):
                    expected = bases[i]
                    if i in (947, 1002, 1005):
                        expected = link.edit_rule(i, expected, {}, 0)
                    self.assertEqual(blocks[i], expected)
                if not quiet:
                    self.assertIn('abScoutRecord', raw.decode())
                    self.assertIn('abContactRecord', raw.decode())
                    self.assertEqual(receipt['hooks'], sorted(link.HOOKS))
                    with self.assertRaises(ValueError):
                        link.verify_patch(baseline.decode(), raw.decode().replace(
                            '(up-jump-direct c: 592)', '(up-jump-direct c: 591)', 1), link.c.program())
                rules, _, _ = teacher_flow.parse(raw.decode())
                self.assertEqual(len(rules), receipt['inventory']['rules'])
                self.assertLessEqual(receipt['inventory']['max_elements'], 32)
                self.assertEqual(int(rules[8715][1][-1][-1]), len(rules)-1)
                for _, actions in rules[link.c.START:]:
                    for act in actions:
                        if act[:2] == ('up-jump-direct', 'c:'):
                            self.assertIn(int(act[-1]), range(len(rules)))
                args = (local, receipt['mod'], name, data, receipt['zip_sha256'])
                target = net_install.install(*args)
                self.assertEqual(net_install.verify(*args), target)
                self.assertEqual(net_install.install(*args), target)
        self.assertEqual(BASE.read_bytes(), source)
