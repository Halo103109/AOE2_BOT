"""Offline packaging checks. Full checks run when the private K archive is present."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import net_contact_link as link, net_install, teacher_flow
from tools.net_candidate_preflight import host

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

    def test_whole_k0_and_k1_scripts_are_unchanged(self):
        # Computed on cd6a3b7c, before the signed destination check and the candidate scout reads.
        for size, digests in {
            12: ('adbb1099fc76ea260a3b65a907a0804460c32d01299c471fbf1200e57a46fa8e',
                 '5ff7230e46d8f60e72038db145a9d0068500d66bb769bb270b419b70613f9d7a',
                 '1358bf5798c8ba6fcbbd847215174d5c4cba352efb53859589b622888124ecb1'),
            14: ('0af651c3d22e1657e032a22ae46fe42b098ef8e593b163cd36b7b4c222927155',
                 'b580c9f7c2ebad204514265e7b660de82192f5a8c87e17f32434146bcd0b60ad',
                 '3f8333bd8733c543045425e64350e6453a796bd7eeeea5247a2fa6c67ef6646e')}.items():
            raw = host(size)
            self.assertEqual(tuple(sha256(x).hexdigest() for x in
                                   (raw, link.patch(raw, control=True), link.patch(raw))), digests)

    def test_static_jump_destinations(self):
        def check(*jumps, consts=''):
            rows = [f'(defrule (true) => {jump})' for jump in jumps]
            return link.static_jumps(consts + ''.join(rows + ['(defrule (true) => (do-nothing))']*(5-len(rows))))

        def counts(**kw):
            return dict(dict(literal=0, symbolic=0, unresolved=0, indirect=0), **kw)

        for text, target in (('0', 0), ('-0', 0), ('+0', 0), ('4', 4), ('+4', 4), ('004', 4)):
            self.assertEqual(check(f'(UP-Jump-Direct C: {text})'), ([(0, target)], counts(literal=1)), text)
        for text in ('-1', '-100', '5', '+5', '99999', '-99999999999999999999', '99999999999999999999'):
            with self.subTest(text), self.assertRaisesRegex(ValueError, 'jump outside the script: rule #0'):
                check(f'(up-jump-direct c: {text})')
        # Offsets count from the next rule: -1 repeats this one, 1 skips one.
        self.assertEqual(check('(do-nothing)', '(up-jump-rule -1)', '(up-jump-rule 1)', '(up-jump-dynamic c: -4)'),
                         ([(1, 1), (2, 4), (3, 0)], counts(literal=3)))
        for jump in ('(up-jump-rule -2)', '(up-jump-rule 4)', '(up-jump-dynamic c: +4)'):
            with self.subTest(jump), self.assertRaisesRegex(ValueError, 'jump outside'):
                check(jump)
        # Anything that cannot be an operand is refused, never skipped.
        for jump in ('(up-jump-direct c: 1e3)', '(up-jump-direct c: 1.5)', '(up-jump-direct c: --1)',
                     '(up-jump-direct c: -)', '(up-jump-direct c: "1")', '(up-jump-direct c: \uff11)',
                     '(up-jump-direct c: 1_0)', '(up-jump-direct 1)', '(up-jump-direct c: 1 2)',
                     '(up-jump-direct x: 1)', '(up-jump-direct c: (goal 1 1))', '(up-jump-rule c: 1)'):
            with self.subTest(jump), self.assertRaisesRegex(ValueError, 'malformed jump'):
                check(jump)
        # Not proven, and counted as such. A goal's number is not a destination.
        self.assertEqual(check('(up-jump-direct g: 99999)', '(up-jump-dynamic s: -5)', '(up-jump-direct c: villager)'),
                         ([], counts(indirect=2, unresolved=1)))
        # Comments and strings are not commands. A jump in a nested condition is still a jump.
        self.assertEqual(check('(chat-to-all "(up-jump-direct c: -1)") ; (up-jump-direct c: -1)\n'), ([], counts()))
        with self.assertRaisesRegex(ValueError, 'jump outside'):
            link.static_jumps('(defrule (not (up-jump-direct c: -1)) => (do-nothing))')

    def test_symbolic_destinations_need_every_definition_inside(self):
        rule = '(defrule (true) => (up-jump-direct c: Spot))(defrule (true) => (do-nothing))'
        def check(consts):
            return link.static_jumps(consts + rule)
        self.assertEqual(check('(defconst spot 1)')[1]['symbolic'], 1)
        # The parser hides constants once a script has an include. The check must not lose them.
        self.assertEqual(check('(include "x.xs")(defconst spot +1)'),
                         ([(0, 1)], dict(literal=0, symbolic=1, unresolved=0, indirect=0)))
        branches = '#load-if-defined A\n(defconst spot {})\n#else\n(defconst SPOT {})\n#end-if\n'
        self.assertEqual(check(branches.format(0, 1))[1]['symbolic'], 1)
        for consts in (branches.format(1, 9), branches.format(1, 'other'), '(defconst spot other)(defconst other 1)',
                       '; (defconst spot 1)\n', ''):
            edges, seen = check(consts)
            self.assertEqual((edges, seen['symbolic'], seen['unresolved']), ([], 0, 1), consts)
        for consts in ('(defconst spot -1)', '(defconst spot 2)', branches.format(-1, 2)):
            with self.subTest(consts), self.assertRaisesRegex(ValueError, 'jump outside'):
                check(consts)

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
