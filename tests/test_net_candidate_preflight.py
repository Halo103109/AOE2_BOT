"""The shared pre-release check on public stand-in hosts, good and bad. Never the real K or the game."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from tests.contact_stub import Field
from tests.test_net_infantry_commit import HostSteps
from tools import (net_candidate_preflight as f, net_contact_link as link, net_contact_per as c, net_infantry_commit as infantry,
                   net_scout_identity as scouts, teacher_flow)

ROUTE = 'K1-route-recheck'
SLOT = f'(up-modify-goal {f.NEXT} c:+ 1)'  # The only action of native rule #1886.
FINGERPRINTS = {
    ROUTE: '239af7625c128192c1ff3d66c6e83636f662402c2d569c2f58ff4384c1164d99',
    infantry.NAME: '304ff4389957029e12faf6fc84a19b6f64eb6177fef203aacd9cc8d55d622f5b',
    scouts.NAME: '7a3b43854cf7e727eda80d7ac51b50c36272a73ba53543a3cff6f90ffbca2139'}


def edited(old, new, size=14):
    text = f.host(size).decode()
    assert text.count(old) == 1, old
    return text.replace(old, new).encode()


class Steps(HostSteps, Field):
    """The public command double, entered at any native rule."""


class PreflightTests(unittest.TestCase):
    def refused(self, raw, reason, names=tuple(f.CANDIDATES)):
        for name in names:
            with self.subTest(name, reason=reason):
                r = f.preflight(raw, name, synthetic=True)
                self.assertEqual(r['status'], 'refused')
                self.assertRegex(r['reason'], reason)
                self.assertFalse({'rules', 'jumps', 'linked_sha256', 'unverified'} & set(r))

    def test_every_candidate_on_both_public_hosts(self):
        k1_returns = [1873, 2078, 2095, 3029, 7394, 7630, 9205]
        self.assertEqual(set(f.CANDIDATES), set(FINGERPRINTS))
        for size in (12, 14):
            raw = f.host(size)
            for name, candidate in f.CANDIDATES.items():
                with self.subTest(name, size=size):
                    r, program = f.preflight(raw, name, synthetic=True), candidate.program()
                    self.assertEqual((r['status'], r['host'], r['enabled'], r['packaged'], r['tested_in_game']),
                                     ('synthetic_only', 'synthetic', False, False, False))
                    self.assertEqual((r['fragment_sha256'], r['rules'], r['candidate_rules'], r['review']),
                                     (FINGERPRINTS[name], c.START+len(program.rows)+1, len(program.rows), []))
                    self.assertLessEqual(r['max_elements'], 32)
                    self.assertEqual(r['unverified'][0], f.STAND_IN)
                    own = name == infantry.NAME
                    self.assertEqual(r['returns'], sorted(k1_returns + [1886]*own))
                    self.assertEqual(r['hooks']['1885'], [size, size+1 if own else size+17])
                    self.assertEqual(r['hooks']['7393'], [14, 23 if name == scouts.NAME else 21])
                    # Recount from the linked script itself.
                    dst = link.patch(raw, program=program)
                    self.assertEqual(link.sha(dst), r['linked_sha256'])
                    direct = [form for rule in teacher_flow.parse(dst.decode())[0] for form in rule[1]
                              if form[0] == 'up-jump-direct']
                    self.assertEqual((r['jumps']['literal'], r['jumps']['indirect']),
                                     tuple(sum(x[1] == kind for x in direct) for kind in ('c:', 'g:')))
        self.assertEqual({name: f.preflight(raw, name, synthetic=True)['goals']['private'] for name in FINGERPRINTS},
                         {ROUTE: [[13000, 13096], [13140, 13175]], infantry.NAME: [[13200, 13308]],
                          scouts.NAME: [[13100, 13130]]})

    def test_impossible_destination_anywhere_in_the_host(self):
        # Spellings and operand kinds are covered on small scripts in test_net_contact_link.
        for text in ('(up-jump-direct c: -1)', '(UP-JUMP-DIRECT C: -100)', '(up-jump-direct c: +99999)'):
            self.refused(edited(SLOT, text), 'jump outside the script: rule #1886')
        self.refused(edited(SLOT, '(up-jump-direct c: 1e3)'), 'malformed jump', [ROUTE])
        self.refused(b'(defconst spot -1)' + edited(SLOT, '(up-jump-direct c: spot)'), 'jump outside', [ROUTE])
        # The older entry points share the check.
        raw = edited(SLOT, '(up-jump-direct c: -1)')
        with self.assertRaisesRegex(ValueError, 'jump outside'):
            infantry.wire(raw, synthetic=True)
        with self.assertRaisesRegex(ValueError, 'jump outside'):
            link.dry_link(raw, scouts.program(), scouts.GOALS, synthetic=True)

    def test_checked_destinations_are_what_the_interpreter_does(self):
        for name, candidate in f.CANDIDATES.items():
            program = candidate.program()
            last = c.START + len(program.rows)
            whole = link.patch(f.host(), program=program).decode()
            base = teacher_flow.parse(whole)[0]
            for text, pc in (('-1', -1), ('-100', -100), ('0', 0), ('+0', 0), ('+5', 5), ('1886', 1886),
                             (str(c.START-1), c.START-1), (str(last), last), (str(last+1), last+1)):
                with self.subTest(name, text=text):
                    text = f'(up-jump-direct c: {text})'
                    script = list(base)
                    script[1886] = teacher_flow.parse(f'(defrule (true) => {text})')[0][0]
                    s = Steps()
                    s.script = script
                    self.assertEqual(s.act(script[1886][1][0]), pc)
                    if pc < c.START:
                        self.assertEqual(s.step(1886), pc)
                    if 0 <= pc <= last:
                        self.assertIn((1886, pc), link.static_jumps(whole, script)[0])
                        self.assertEqual(len(script), last+1)
                    else:
                        with self.assertRaisesRegex(ValueError, 'jump outside'):
                            link.static_jumps(whole, script)

    def test_valid_native_jumps_pass(self):
        for text in ('(up-jump-direct c: 0)', f'(up-jump-direct c: +{c.START-1}) ; (up-jump-direct c: -1)\r\n',
                     '(chat-local-to-self "(up-jump-direct c: -1)")(up-jump-rule -1)'):
            for name in FINGERPRINTS:
                with self.subTest(name, text=text):
                    self.assertEqual(f.preflight(edited(SLOT, text), name, synthetic=True)['status'], 'synthetic_only')

    def test_native_jump_must_not_fall_into_the_candidate(self):
        """Inside the linked script, but the old end moved and these now land in new code."""
        for target in (c.START, c.START+100):
            raw = edited(SLOT, f'(up-jump-direct c: {target})')
            self.refused(raw, r'native jump into candidate code: rules \[1886\]')

    def test_unproven_destinations_are_counted_not_passed(self):
        raw = edited(SLOT, '(up-jump-direct g: 20005)(up-jump-direct c: villager)')
        for name, candidate in f.CANDIDATES.items():
            own = candidate.program().render().count('(up-jump-direct g: ')
            r = f.preflight(raw, name, synthetic=True)
            self.assertEqual((r['status'], r['jumps']['indirect'], r['jumps']['unresolved'], len(r['review'])),
                             ('needs_review', own+1, 1, 1))
            self.assertIn(f.UNVERIFIED[0], r['unverified'])
        # A rule that may not be loaded shifts every later number.
        guarded = edited(f'(defrule\r\n    (true)\r\n    =>\r\n    {SLOT}\r\n)\r\n',
                         f'#load-if-defined X\r\n(defrule (true) => {SLOT})\r\n#end-if\r\n')
        r = f.preflight(guarded, scouts.NAME, synthetic=True)
        self.assertEqual((r['status'], r['review'][0][:7]), ('needs_review', '1 rules'))
        harmless = b'#load-if-defined X\r\n(defconst spot 7)\r\n#end-if\r\n' + edited(SLOT, '(up-jump-direct c: spot)')
        r = f.preflight(harmless, scouts.NAME, synthetic=True)
        self.assertEqual((r['status'], r['jumps']['symbolic']), ('synthetic_only', 1))

    def test_goal_conflicts_include_wide_writes(self):
        for name, candidate in f.CANDIDATES.items():
            for g in (candidate.goals[0], candidate.goals[-1]):
                self.refused(edited(SLOT, SLOT.replace(str(f.NEXT), str(g))), rf'goals in use: \[{g}\]', [name])
            wide = f'(up-get-search-state {candidate.goals[0]-1})'
            self.refused(edited(SLOT, wide), 'goals in use', [name])
        self.refused(edited(SLOT, '(up-get-search-state 12898)'), r'goals in use: \[12900, 12901\]')
        self.refused(edited(SLOT, '(up-modify-goal 12950 c:= 1)'), r'goals in use: \[12950\]')

    def test_broken_anchors_and_budgets(self):
        self.refused(edited(f.MARKERS[2077], '(do-nothing)'), 'contact anchor')
        self.refused(edited('(up-get-search-state ducState)', '(do-nothing)'), 'contact anchor')
        self.refused(f.host(reset=f.native(14, link.ANCHOR, link.ANCHOR)), 'anchor')
        self.refused(f.host(reset=f.native(14, '(up-jump-direct c: 1886)', link.ANCHOR)), 'already jumps', [infantry.NAME])
        self.refused(f.host(reset=f.native(16, link.ANCHOR)), 'element count', [ROUTE, scouts.NAME])
        # 24 elements still fit K1's seven additions at #7393, but not the scout candidate's nine.
        def crowded(size):
            old = f.native(14, '(up-set-target-by-id g: var72)', '(up-get-search-state ducState)')
            new = f.native(size, '(up-set-target-by-id g: var72)', '(up-get-search-state ducState)')
            return edited(old.replace('\n', '\r\n'), new.replace('\n', '\r\n'))
        self.refused(crowded(24), 'element count', [scouts.NAME])
        self.assertEqual(f.preflight(crowded(24), ROUTE, synthetic=True)['hooks']['7393'], [24, 31])
        self.assertEqual(f.preflight(crowded(23), scouts.NAME, synthetic=True)['hooks']['7393'], [23, 32])

    def test_actions_behind_a_hook_jump_need_review(self):
        raw = edited(f.MARKERS[2094], f.MARKERS[2094] + '(do-nothing)')
        for name in FINGERPRINTS:
            r = f.preflight(raw, name, synthetic=True)
            self.assertEqual((r['status'], r['review']),
                             ('needs_review', ['native actions follow the hook jump in rule #2094']))

    def test_hooks_are_compared_without_the_patcher(self):
        raw = f.host()
        for name, candidate in f.CANDIDATES.items():
            program = candidate.program()
            before, after = (teacher_flow.parse(x.decode())[0] for x in (raw, link.patch(raw, program=program)))
            self.assertEqual(f.check_hooks(before, after, program), [])
            for n in sorted(link.HOOKS):
                facts, acts = after[n]
                bad = [(facts, acts[1:]), (facts, (*acts, ('do-nothing',))), ((('true',), ('true',)), acts),
                       (facts, (*acts[:-1], ('up-jump-direct', 'c:', '7')))]
                if len(acts) > 2:
                    bad.append((facts, (acts[1], acts[0], *acts[2:])))
                for row in bad:
                    with self.subTest(name, rule=n, row=row), self.assertRaises(ValueError):
                        f.check_hooks(before, {**dict(enumerate(after)), n: row}, program)
        # The defect this caught: #7393 with K1's reads instead of the candidate's.
        program = scouts.program()
        with mock.patch.object(scouts.Program, 'scout_inputs', c.Program.scout_inputs):
            after = teacher_flow.parse(link.patch(raw, program=program).decode())[0]
        with self.assertRaisesRegex(ValueError, '#7393'):
            f.check_hooks(before, after, program)

    def test_candidate_must_return_to_reviewed_rules(self):
        for name, candidate in f.CANDIDATES.items():
            program = candidate.program()
            edges = link.static_jumps(link.patch(f.host(), program=program).decode())[0]
            f.check_flow(edges, program)
            with self.assertRaisesRegex(ValueError, 'unreviewed'):
                f.check_flow([*edges, (c.START+1, 2079)], program)
            with self.assertRaisesRegex(ValueError, 'missing hook'):
                f.check_flow([e for e in edges if e[0] != 7393], program)

    def test_records_have_exactly_one_definition(self):
        raw = f.host()
        for name, candidate in f.CANDIDATES.items():
            dst, xs = link.patch(raw, program=candidate.program()), candidate.loggers()
            self.assertEqual(f.check_records(raw, dst, xs), f.preflight(raw, name, synthetic=True)['xs_records'])
            for text in ('', xs+xs):
                with self.assertRaisesRegex(ValueError, 'XS recorder'):
                    f.check_records(raw, dst, text)
        route, other = (set(f.preflight(raw, n, synthetic=True)['xs_records']) for n in (ROUTE, scouts.NAME))
        self.assertEqual(route & other, {'abNoticeRecord'})
        self.assertIn(scouts.RECORDER, other)

    def test_host_identity(self):
        raw = f.host()
        for name in FINGERPRINTS:
            r = f.preflight(raw, name)
            self.assertEqual((r['status'], r['host']), ('refused', 'unrecognised'))
            self.assertIn('not the frozen K', r['reason'])
        # Only the labels change when the digest is the frozen one. No real K is involved here.
        with mock.patch.object(link, 'frozen', lambda raw: True):
            for name in FINGERPRINTS:
                r = f.preflight(raw, name)
                self.assertEqual((r['status'], r['host'], r['tested_in_game']), ('static_checked', 'frozen K', False))
                self.assertNotIn(f.STAND_IN, r['unverified'])
                self.assertTrue(set(f.UNVERIFIED) <= set(r['unverified']))
                self.assertFalse([x for x in r['unverified'] if x.startswith(f.ABSENT)])
        lines = [x for candidate in f.CANDIDATES.values() for x in candidate.blocked]
        for prefix in f.ABSENT:
            self.assertTrue(any(x.startswith(prefix) for x in lines), prefix)

    def test_command_line_is_read_only_and_says_what_is_missing(self):
        def run(*args):
            with redirect_stdout(StringIO()) as out:
                code = f.main(args)
            return code, json.loads(out.getvalue())
        with mock.patch.object(Path, 'write_bytes', side_effect=AssertionError), \
                mock.patch.object(Path, 'write_text', side_effect=AssertionError):
            code, rows = run()
            self.assertEqual((code, [r['candidate'] for r in rows], {r['status'] for r in rows}),
                             (0, list(FINGERPRINTS), {'synthetic_only'}))
            code, rows = run('--candidate', scouts.NAME, '--elements', '12')
            self.assertEqual((code, len(rows), rows[0]['hooks']['1885']), (0, 1, [12, 29]))
        with TemporaryDirectory() as root:
            path = Path(root)/'k.zip'
            self.assertEqual(run('--host', str(path)),
                             (2, dict(schema=f.SCHEMA, status='host_missing', candidates=list(FINGERPRINTS))))
            path.write_bytes(b'not a zip')
            code, result = run('--host', str(path))
            self.assertEqual((code, result['status']), (1, 'refused'))
            fake = link.xs_archive.make_zip(link.k.NAME, b'', f.host(), b'void f() {}\n')
            path.write_bytes(fake)
            code, rows = run('--host', str(path))
            self.assertEqual((code, {(r['status'], r['host']) for r in rows}), (1, {('refused', 'unrecognised')}))
            self.assertEqual(path.read_bytes(), fake)

    @unittest.skipUnless((link.RELEASES/(link.k.MOD+'.zip')).is_file(), 'requires frozen local K')
    def test_frozen_k(self):
        files = link.xs_archive.read_zip((link.RELEASES/(link.k.MOD+'.zip')).read_bytes(), link.k.NAME)
        for name in FINGERPRINTS:
            r = f.preflight(files[link.k.NAME+'.per'], name)
            self.assertEqual((r['host'], r.get('reason')), ('frozen K', None))
            self.assertLessEqual(r['max_elements'], 32)


if __name__ == '__main__':
    unittest.main()
