from contextlib import contextmanager
from hashlib import sha256
from tools import learned_tree, learned_vm
import unittest
from unittest import mock

import tools.learned_table_audit as table_audit
from training.apprentice import compact, tree


def _sample_table():
    """Two-leaf table: gold <= 4 -> ['raid', 'hold'], gold > 4 -> ['wall']."""
    model = {
        "kind": tree.KIND,
        "version": tree.VERSION,
        "topic": "audit_demo",
        "features": ["gold", "wood"],
        "max_depth": 2,
        "min_leaf": 1,
        "groups": 6,
        "nodes": [
            {"feature": "gold", "threshold": 4, "left": 1, "right": 2},
            {"support": [["raid", "3"], ["hold", "1"]]},
            {"support": [["wall", "2"]]},
        ],
    }
    return compact.compile_tree(tree.check(model))


STUB_PROGRAM = (
    "; stub compiled tree (defrule ignored in comment)\n"
    "(defrule\n"
    "  (goal 12498 1)\n"
    "=>\n"
    "  (set-goal 12499 1)\n"
    ")\n"
    "(defrule\n"
    "  (goal 12498 1)\n"
    "=>\n"
    "  (set-goal 12499 2)\n"
    ")\n"
)


def _table_stub_run(table, *, features, legal, codes, gate, output):
    """Minimal explicit VM stub matching the table's leaf-only PER semantics."""
    def run(program, goals, facts):
        out = dict(goals)
        if out.get(gate) != 1 or facts:
            return out
        x = {name: out[gid] for name, gid in features.items()}
        idx = 0
        nodes = table["nodes"]
        while nodes[idx][0] == compact.BRANCH:
            _, fid, threshold, left, right = nodes[idx]
            idx = left if x[table["features"][fid]] <= threshold else right
        for aid in nodes[idx][1:]:
            action = table["actions"][aid]
            if out.get(legal[action]) == 1:
                out[output] = codes[action]
                break
        return out

    return run


@contextmanager
def _inject_stubs(compile_table, run):
    with mock.patch.object(learned_tree, 'compile_table', compile_table), \
         mock.patch.object(learned_vm, 'run', run):
        yield


class LearnedTableAuditTests(unittest.TestCase):
    def test_real_compiler_and_vm_at_boundary(self):
        samples = [({"gold": gold, "wood": 0}, legal)
                   for gold in (3, 4, 5) for legal in (["raid", "wall"], ["hold"], ["wall"])]
        result = table_audit.audit(_sample_table(), samples)
        self.assertEqual((result["rows"], result["matched"], result["fallback"]), (9, 6, 3))
        self.assertEqual(result["rules"], 3)

    def test_matches_priority_and_independent_leaf_fallback(self):
        table = _sample_table()
        compile_calls = []
        vm_calls = []
        runner = {}

        def fake_compile(tbl, *, features, legal, codes, gate, output):
            compile_calls.append((tbl, features, legal, codes, gate, output))
            runner["fn"] = _table_stub_run(
                tbl,
                features=features,
                legal=legal,
                codes=codes,
                gate=gate,
                output=output,
            )
            return STUB_PROGRAM

        def fake_run(program, goals, facts):
            vm_calls.append((program, dict(goals), dict(facts)))
            return runner["fn"](program, goals, facts)

        samples = (
            item
            for item in [
                ({"gold": 3, "wood": 10}, ["hold", "raid", "wall"]),  # leaf ['raid', 'hold'] -> raid
                ({"gold": 4, "wood": 10}, ["hold", "wall"]),          # leaf ['raid', 'hold'] -> hold
                ({"gold": 5, "wood": 10}, ["hold", "wall"]),          # leaf ['wall'] -> wall
                ({"gold": 8, "wood": 10}, ["hold", "raid"]),          # leaf ['wall'], legal[0] in table -> fallback 0
                ({"gold": 2, "wood": 10}, ["retreat"]),               # leaf ['raid', 'hold'], unseen action -> fallback 0
            ]
        )

        with _inject_stubs(fake_compile, fake_run):
            result = table_audit.audit(table, samples)

        self.assertEqual(len(compile_calls), 1)
        tbl, features, legal, codes, gate, output = compile_calls[0]
        self.assertIs(tbl, table)
        self.assertEqual(features, {"gold": 12500, "wood": 12501})
        self.assertEqual(legal, {"hold": 12502, "raid": 12503, "wall": 12504})
        self.assertEqual(codes, {"hold": 1, "raid": 2, "wall": 3})
        self.assertEqual(gate, 12498)
        self.assertEqual(output, 12499)

        self.assertEqual(len(vm_calls), 5)
        for program, goals, facts in vm_calls:
            self.assertEqual(program, STUB_PROGRAM)
            self.assertEqual(facts, {})
            self.assertEqual(goals[12498], 1)
            self.assertEqual(goals[12499], 0)
        # Check feature & legality goal encoding on sample 1 (gold=4, wood=10, legal=['hold', 'wall'])
        self.assertEqual(
            vm_calls[1][1],
            {12498: 1, 12499: 0, 12500: 4, 12501: 10, 12502: 1, 12503: 0, 12504: 1},
        )

        self.assertEqual(
            result,
            {
                "rows": 5,
                "matched": 3,
                "fallback": 2,
                "rules": 2,
                "sha256": sha256(STUB_PROGRAM.encode("ascii")).hexdigest(),
            },
        )
        self.assertEqual(result["matched"] + result["fallback"], result["rows"])

    def test_sha256_normalizes_crlf_to_lf(self):
        table = _sample_table()
        crlf_program = STUB_PROGRAM.replace("\n", "\r\n")

        def fake_compile(tbl, *, features, legal, codes, gate, output):
            return crlf_program

        def fake_run(program, goals, facts):
            return {**goals, 12499: 2}

        with _inject_stubs(fake_compile, fake_run):
            result = table_audit.audit(
                table, [({"gold": 1, "wood": 0}, ["raid", "hold"])]
            )

        self.assertEqual(result["rules"], 2)
        self.assertEqual(
            result["sha256"], sha256(STUB_PROGRAM.encode("ascii")).hexdigest()
        )

    def test_raises_on_wrong_action_code(self):
        table = _sample_table()

        with _inject_stubs(
            lambda *a, **kw: STUB_PROGRAM,
            lambda program, goals, facts: {**goals, 12499: 1},  # hold instead of raid (2)
        ):
            with self.assertRaises(ValueError):
                table_audit.audit(
                    table, [({"gold": 2, "wood": 0}, ["hold", "raid"])]
                )

    def test_raises_on_unexpected_fallback_when_leaf_has_legal_action(self):
        table = _sample_table()

        with _inject_stubs(
            lambda *a, **kw: STUB_PROGRAM,
            lambda program, goals, facts: {**goals, 12499: 0},
        ):
            with self.assertRaises(ValueError):
                table_audit.audit(
                    table, [({"gold": 2, "wood": 0}, ["hold", "raid"])]
                )

    def test_raises_when_all_leaf_candidates_illegal_but_vm_outputs_nonzero(self):
        table = _sample_table()
        # gold=8 reaches leaf ['wall']; legal=['hold'] -> compact.predict returns 'hold' (code 1),
        # but PER must fall back to 0 rather than emitting code 1.
        with _inject_stubs(
            lambda *a, **kw: STUB_PROGRAM,
            lambda program, goals, facts: {**goals, 12499: 1},
        ):
            with self.assertRaises(ValueError):
                table_audit.audit(table, [({"gold": 8, "wood": 0}, ["hold"])])

    def test_rejects_bad_vm_output_and_non_ascii_program(self):
        table = _sample_table()

        for bad_out in ({}, {12499: True}):
            with _inject_stubs(
                lambda *a, **kw: STUB_PROGRAM,
                lambda program, goals, facts, out=bad_out: out,
            ):
                with self.assertRaises(ValueError):
                    table_audit.audit(table, [({"gold": 2, "wood": 0}, ["raid"])])

        with _inject_stubs(
            lambda *a, **kw: "; 中文注释\n" + STUB_PROGRAM,
            lambda program, goals, facts: {**goals, 12499: 2},
        ):
            with self.assertRaises(ValueError):
                table_audit.audit(table, [({"gold": 2, "wood": 0}, ["raid"])])

    def test_rejects_malformed_table_before_compiling(self):
        called = False

        def fake_compile(*a, **kw):
            nonlocal called
            called = True
            return STUB_PROGRAM

        with _inject_stubs(fake_compile, lambda *a, **kw: {}):
            with self.assertRaises(ValueError):
                table_audit.audit({"bad": True}, [])

        self.assertFalse(called)

    def test_rejects_malformed_samples(self):
        table = _sample_table()
        bad_samples = [
            [({"gold": 1}, ["raid"])],                # missing feature 'wood'
            [({"gold": 1, "wood": 0}, [])],           # empty legal
            [({"gold": 1, "wood": 0}, ["raid", "raid"])],  # duplicate legal
        ]
        for samples in bad_samples:
            with _inject_stubs(
                lambda *a, **kw: STUB_PROGRAM,
                lambda program, goals, facts: {**goals, 12499: 2},
            ):
                with self.assertRaises(ValueError):
                    table_audit.audit(table, samples)


if __name__ == "__main__":
    unittest.main()
