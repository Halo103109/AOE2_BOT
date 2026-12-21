"""XS packaging regressions that need no private game, teacher or training files."""
from hashlib import sha256
import json
import unittest

from tools import learned_link as old, learned_probe as probe, native_inventory
from tools import xs_archive, xs_link, xs_probe, xs_scores, xs_trace
from tools import learned_priority as policy, learned_trace as tr


class Candidate(unittest.TestCase):
    def test_rules_and_archive_fingerprints(self):
        previous = old.recovery()
        lock = json.loads(xs_link.LOCK.read_bytes())
        study = json.loads(xs_probe.CHECKS.read_bytes())
        self.assertEqual(previous['zip_sha256'], lock['source_zip'])
        self.assertEqual(previous['actors'], lock['actors'])
        self.assertEqual(lock['zip_sha256'], study['candidate_zip'])
        self.assertEqual(lock['xs_sha256'], study['xs'])
        xs = xs_scores.render().replace('\n', '\r\n').encode('ascii')
        self.assertEqual(sha256(xs).hexdigest(), lock['xs_sha256'])
        extra, n, hooks = xs_link.extension()
        self.assertEqual(sha256(extra).hexdigest(), lock['extension_sha256'])
        self.assertEqual(n, lock['inventory']['rules'])
        self.assertEqual(n, old.RULES + sum(lock['modules'].values()))
        self.assertEqual(n, previous['inventory']['rules'] - lock['saved'])
        self.assertEqual(lock['saved'], 86)
        self.assertEqual(set(hooks), {1885, 2426, 2465})
        stats = native_inventory.checked(extra)
        self.assertEqual(stats['rules'], n - old.RULES)
        self.assertEqual(stats['footprints']['direct_orders'], 0)
        self.assertEqual(extra.count(b'(xs-script-call '), 2)
        self.assertIn(f'(up-jump-direct c: {n-1})'.encode(), extra.split(b'(defrule')[1])
        self.assertNotIn(b'up-train ', extra)
        self.assertNotIn(b'up-build ', extra)
        self.assertEqual(study['stress']['reorders'],
                         json.loads(probe.CHECKS.read_bytes())['order_changes']['live_lines'])

    def test_bad_archives_or_mismatched_scorer(self):
        for func in (xs_link.assemble, xs_link.check, xs_link.unlink, xs_link.link):
            with self.assertRaises(ValueError):
                func(b'unrelated')
        bad = xs_archive.make_zip(xs_link.NAME, b'', b'(defrule (true) => (do-nothing))', b'void x() {}')
        with self.assertRaisesRegex(ValueError, 'XS differs'):
            xs_link.check(bad)

    def test_both_paths_without_private_archive(self):
        new = xs_trace.fragment(policy.decision(scoring=xs_link.xs_collect.render()))
        program = xs_trace.xs_eval.Program(xs_scores.render())
        old_code = policy.decision()
        for scene, rows in probe.scenes(20):
            facts = probe.game_facts(scene)[0]
            start = probe.memory(rows)
            start.update(dict.fromkeys(xs_probe.PRIVATE, 1))
            start[12027] = 2
            reference = tr.vm.run(old_code, start, facts)
            actual = xs_trace.execute(new, start, facts, program.run)
            self.assertEqual(actual[12027], 2)
            for n in (reference.keys() | actual.keys()) - xs_probe.PRIVATE:
                self.assertEqual(reference.get(n), actual.get(n), n)


@unittest.skipUnless(old.ARCHIVE.is_file() and xs_link.ARCHIVE.is_file(),
                     'optional frozen local AB-Core-Learn and AB-Core-XS archives')
class PackageIntegrity(unittest.TestCase):
    def test_reversible_pair_and_corrupted_candidates(self):
        source = old.ARCHIVE.read_bytes()
        candidate = xs_link.ARCHIVE.read_bytes()
        self.assertEqual(candidate, xs_link.assemble(source))
        old_per = old.check(source)[0][old.NAME + '.per']
        name = xs_link.NAME
        files = xs_archive.read_zip(candidate, name)
        ai, per, xs = (files[name + ext] for ext in ('.ai', '.per', '.xs'))
        original = xs_link.unlink(per)
        self.assertEqual(old.unlink(old_per), original)
        self.assertEqual(old.link(original), old_per)
        self.assertEqual(xs_link.link(original), per)

        def changes():
            for token, replacement in (
                (xs_link.INCLUDE, b''), (b'abPpoReset', b'abPpoResetX'),
                (b'abPpoScore', b'abPpoScory'), (b'(goal 12027 2)', b'(goal 12027 1)'),
                (xs_link.IDENTITY, old.NEW_ID),
            ):
                self.assertIn(token, per)
                yield token, xs_archive.make_zip(name, ai, per.replace(token, replacement, 1), xs)
            for token, replacement in (
                (b'xsSetGoal(12027, 2)', b'xsSetGoal(12027, 1)'),
                (b'xsGetGoal(12000)', b'xsGetGoal(12001)'),
                (b'xsSetGoal(12010', b'xsSetGoal(12011'),
            ):
                self.assertIn(token, xs)
                yield token, xs_archive.make_zip(name, ai, per, xs.replace(token, replacement, 1))
            yield 'trailing byte', candidate + b'\x00'
            yield 'missing end', candidate[:-29]
            yield 'wrong version', source

        for mutation, blob in changes():
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                xs_link.check(blob)
