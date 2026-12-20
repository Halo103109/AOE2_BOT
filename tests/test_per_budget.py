"""Offline unit and release-package tests for tools.per_budget."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools.per_budget import (
    DEFAULT_ARCHIVE,
    ELEMENT_LIMIT,
    RULE_LIMIT,
    audit_archive,
    audit_path,
    audit_source,
    main,
)

PROBE_ARCHIVE = DEFAULT_ARCHIVE.with_name("AOE2_BOT-Commanders-056-Probe.zip")


def _repeat_rules(count: int) -> str:
    return "(defrule (true) => (do-nothing))\n" * count


class PerBudgetTests(unittest.TestCase):
    def test_synthetic_rule_limit_boundaries(self):
        cases = (
            (9999, 1, False, 0, True, "ok"),
            (10000, 0, False, 0, True, "ok"),
            (10001, -1, True, 1, False, "over_budget"),
        )
        for n, headroom, over, excess, within, status in cases:
            with self.subTest(rules=n):
                row = audit_source(_repeat_rules(n), name=f"r{n}.per")
                self.assertTrue(row["complete"])
                self.assertEqual(row["rules"], n)
                self.assertEqual(row["rule_headroom"], headroom)
                self.assertEqual(row["over_rule_limit"], over)
                self.assertEqual(row["rules_over_limit"], excess)
                self.assertEqual(row["max_elements"], 2)
                self.assertEqual(row["element_headroom"], ELEMENT_LIMIT - 2)
                self.assertEqual(row["over_element_limit_rules"], 0)
                self.assertEqual(row["within_budget"], within)
                self.assertEqual(row["status"], status)
                self.assertEqual(row["jump_risk"], "none")

    def test_synthetic_element_limit_flat_and_nested(self):
        # Flat: 1 fact + 31 actions = 32 (ok) vs 1 fact + 32 actions = 33 (over).
        flat32 = "(defrule (true) => " + " ".join(["(set-goal 100 1)"] * 31) + ")\n"
        flat33 = "(defrule (true) => " + " ".join(["(set-goal 100 1)"] * 32) + ")\n"
        r32 = audit_source(flat32)
        self.assertEqual((r32["max_elements"], r32["element_headroom"], r32["over_element_limit_rules"]), (32, 0, 0))
        self.assertTrue(r32["within_budget"])
        r33 = audit_source(flat33)
        self.assertEqual((r33["max_elements"], r33["element_headroom"], r33["over_element_limit_rules"]), (33, -1, 1))
        self.assertFalse(r33["within_budget"])
        self.assertEqual(r33["status"], "over_budget")

        # Nested logical operators: each operator and leaf command counts as 1; args/defrule/=> count 0.
        # 15 binary ops + 16 leaves = 31 fact elements; + 1 action = 32 (ok), + 2 actions = 33 (over).
        expr = "(goal 100 1)"
        for op in ("and", "or", "nand", "nor", "xor", "xnor") * 2 + ("and", "or", "nand"):
            expr = f"({op} {expr} (food-amount >= 500))"
        nested32 = f"(defrule {expr} => (set-goal 101 2))\n"
        nested33 = f"(defrule {expr} => (set-goal 101 2) (disable-self))\n"
        n32 = audit_source(nested32)
        self.assertEqual((n32["max_elements"], n32["element_headroom"], n32["over_element_limit_rules"]), (32, 0, 0))
        self.assertTrue(n32["within_budget"])
        n33 = audit_source(nested33)
        self.assertEqual((n33["max_elements"], n33["element_headroom"], n33["over_element_limit_rules"]), (33, -1, 1))
        self.assertFalse(n33["within_budget"])

        # Deep unary not chain: 16 not + 1 fact = 17, plus 15 actions = 32; +1 more not => 33.
        not16 = "(not " * 16 + "(true)" + ")" * 16
        not17 = "(not " + not16 + ")"
        acts15 = " ".join(["(do-nothing)"] * 15)
        self.assertEqual(audit_source(f"(defrule {not16} => {acts15})")["max_elements"], 32)
        both = audit_source(f"(defrule {not17} => {acts15})\n{flat33}")
        self.assertEqual(both["rules"], 2)
        self.assertEqual(both["over_element_limit_rules"], 2)
        self.assertEqual(both["max_elements"], 33)

    def test_comments_quotes_case_and_command_spoofing(self):
        script = (
            '\ufeff; (defrule (true) => (up-jump-direct c: 1)) #load-if-defined BAD "unclosed (\r\n'
            '(defconst defrule 1)\r\n'
            '(defconst up-jump-direct 2)\r\n'
            '(defconst load 3)\r\n'
            '(defrule\r\n'
            '  (goal defrule 1) ; (load "ignored")\r\n'
            '  (goal up-jump-direct 2)\r\n'
            '  (goal not 3)\r\n'
            '  (not-a-logical-op 1 2)\r\n'
            '  (and-custom 3)\r\n'
            '  =>\r\n'
            '  (chat-to-all "fake (defrule (true) => (up-jump-direct c: 0)) => #load-if-defined ; (load \\"x\\")")\r\n'
            '  (set-goal up-jump-rule 4)\r\n'
            '  (up-jump-direct-fake 5)\r\n'
            '  (load-fake 6)\r\n'
            ') ; trailing (defrule (true) => (up-jump-rule 1))\r\n'
        )
        row = audit_source(script.encode("utf-8"))
        self.assertTrue(row["complete"])
        self.assertEqual(row["rules"], 1)
        self.assertEqual(row["max_elements"], 9)  # 5 facts + 4 actions
        self.assertEqual(row["jump_risk"], "none")
        self.assertEqual(sum(row["jumps"].values()), 0)

        # Case-insensitive commands and logical operators.
        upper = audit_source("(DEFRULE (NOT (TRUE)) => (UP-JUMP-DIRECT C: 0))")
        self.assertTrue(upper["complete"])
        self.assertEqual(upper["rules"], 1)
        self.assertEqual(upper["max_elements"], 3)
        self.assertEqual(upper["jump_risk"], "high")
        self.assertEqual(upper["jumps"]["up-jump-direct"], 1)
        self.assertEqual(upper["jumps"]["up-jump-direct-const"], 1)

    def test_static_jump_risk_levels(self):
        rel = audit_source("(defrule (true) => (up-jump-rule 2))")
        self.assertEqual(rel["jump_risk"], "medium")
        self.assertEqual(rel["jumps"]["up-jump-rule"], 1)

        direct_const = audit_source("(defrule (true) => (up-jump-direct c: 12))")
        self.assertEqual(direct_const["jump_risk"], "high")
        self.assertEqual(direct_const["jumps"]["up-jump-direct-const"], 1)
        self.assertEqual(direct_const["jumps"]["up-jump-direct-dynamic"], 0)

        direct_dyn = audit_source("(defrule (true) => (up-jump-direct g: 100) (up-jump-dynamic g: 101) (up-get-rule-id 102))")
        self.assertEqual(direct_dyn["jump_risk"], "high")
        self.assertEqual(direct_dyn["jumps"]["up-jump-direct-dynamic"], 1)
        self.assertEqual(direct_dyn["jumps"]["up-jump-dynamic"], 1)
        self.assertEqual(direct_dyn["jumps"]["up-get-rule-id"], 1)

    def test_incomplete_external_and_preprocessor_inputs(self):
        cases = (
            ('(defrule (true) => (do-nothing))\n(load "sub")', ["load"]),
            ('(load "Promisory\\units")\n(defrule (true) => (do-nothing))', ["load"]),
            ('(load-random 50 "a" 50 "b")\n(defrule (true) => (do-nothing))', ["load-random"]),
            ('(include "helper.xs")\n(defrule (true) => (do-nothing))', ["include"]),
            ('#load-if-defined DIFFICULTY-HARDEST\n(defrule (true) => (do-nothing))\n#end-if', ["preprocessor"]),
            ('#load-if-not-defined DARK-AGE\n(defrule (true) => (do-nothing))\n#else\n(defrule (true) => (disable-self))\n#end-if', ["preprocessor"]),
            ('(defrule #load-if-defined FOO (true) #end-if => (do-nothing))', ["preprocessor"]),
            ('(defrule (true) => (load "nested"))', ["load"]),
            ('(defrule (include "x.xs") => (do-nothing))', ["include"]),
        )
        for text, expected_reasons in cases:
            with self.subTest(text=text):
                row = audit_source(text)
                self.assertFalse(row["complete"])
                self.assertEqual(row["status"], "incomplete")
                self.assertEqual(row["reasons"], expected_reasons)
                self.assertIsNone(row["rules"])
                self.assertIsNone(row["rule_headroom"])
                self.assertIsNone(row["max_elements"])
                self.assertIsNone(row["element_headroom"])
                self.assertIsNone(row["within_budget"])
                self.assertEqual(row["jump_risk"], "unknown")
                self.assertIsNone(row["jumps"])

    def test_empty_and_malformed_inputs(self):
        self.assertEqual(audit_source("")["reasons"], ["empty"])
        self.assertEqual(audit_source("   \n; comment only\n")["reasons"], ["empty"])
        self.assertEqual(audit_source("(defconst x 1)")["reasons"], ["no_rules"])
        self.assertEqual(audit_source(b"\xff\xfe\x00")["reasons"], ["parse_error"])
        self.assertEqual(audit_source("(defrule-fake (true) => (do-nothing))")["reasons"], ["unsupported_form"])

        malformed = (
            "(defrule (true) => )",
            "(defrule => (do-nothing))",
            "(defrule (true) (do-nothing))",
            "(defrule (true) => (do-nothing) => (disable-self))",
            "(defrule true => (do-nothing))",
            "(defrule (true) => do-nothing)",
            '(defrule ("true") => (do-nothing))',
            '(defrule (true) => ("do-nothing"))',
            "(defrule (123) => (do-nothing))",
            "(defrule (not) => (do-nothing))",
            "(defrule (not (true) (false)) => (do-nothing))",
            "(defrule (not true) => (do-nothing))",
            "(defrule (and (true)) => (do-nothing))",
            "(defrule (or (true) (false) (true)) => (do-nothing))",
            "(defrule (true) => (not (do-nothing)))",
            "(defrule (goal (true) 1) => (do-nothing))",
            "(defrule (true) => (set-goal (true) 1))",
            "(defrule (defrule (true) => (do-nothing)) => (do-nothing))",
            "(defrule (true) => (defrule (true) => (do-nothing)))",
            '(defrule (true) => (chat-to-all "unterminated))',
            '(defrule (true) => (chat-to-all "line1\nline2"))',
            "(defrule (true) => (do-nothing)",
            "(defrule (true) => (do-nothing)))",
            "()",
            "bare-token",
            "(defconst 123 456)(defrule (true) => (do-nothing))",
            "(defconst x (1))(defrule (true) => (do-nothing))",
            "(" * 65 + "true" + ")" * 65,
        )
        for bad in malformed:
            with self.subTest(bad=bad):
                row = audit_source(bad)
                self.assertFalse(row["complete"])
                self.assertEqual(row["status"], "incomplete")
                self.assertIn("parse_error", row["reasons"])
                self.assertIsNone(row["within_budget"])

    def test_release_056_formal_and_probe_packages(self):
        formal = audit_archive(DEFAULT_ARCHIVE, strict=True)
        self.assertEqual(formal["limits"], {"rules": RULE_LIMIT, "elements_per_rule": ELEMENT_LIMIT})
        self.assertEqual(formal["summary"]["entries"], 7)
        self.assertTrue(formal["summary"]["all_ok"])
        self.assertEqual(formal["summary"]["incomplete_entries"], 0)
        self.assertEqual(formal["summary"]["over_budget_entries"], 0)
        self.assertEqual(formal["summary"]["jump_risk_entries"], 0)
        expected_formal_rules = {
            "resources/_common/ai/AB-Control.per": 756,
            "resources/_common/ai/AB-Khan.per": 804,
            "resources/_common/ai/AB-Pachacuti.per": 1022,
            "resources/_common/ai/AB-Richard.per": 797,
            "resources/_common/ai/AB-Saladin.per": 1018,
            "resources/_common/ai/AB-SunTzu.per": 804,
            "resources/_common/ai/AB-Sundiata.per": 972,
        }
        self.assertEqual({e["name"]: e["rules"] for e in formal["entries"]}, expected_formal_rules)
        for entry in formal["entries"]:
            self.assertEqual(entry["max_elements"], 23)
            self.assertEqual(entry["element_headroom"], 9)
            self.assertEqual(entry["rule_headroom"], RULE_LIMIT - entry["rules"])
            self.assertEqual(entry["jump_risk"], "none")
            self.assertTrue(entry["within_budget"])

        probe = audit_archive(PROBE_ARCHIVE, strict=True)
        self.assertEqual(probe["summary"]["entries"], 7)
        self.assertTrue(probe["summary"]["all_ok"])
        self.assertEqual(probe["summary"]["max_elements"], 32)
        self.assertEqual(probe["summary"]["min_element_headroom"], 0)
        self.assertEqual(probe["summary"]["jump_risk_entries"], 0)
        expected_probe_rules = {
            "resources/_common/ai/AB-ControlLog.per": 757,
            "resources/_common/ai/AB-KhanLog.per": 805,
            "resources/_common/ai/AB-PachacutiLog.per": 1024,
            "resources/_common/ai/AB-RichardLog.per": 798,
            "resources/_common/ai/AB-SaladinLog.per": 1020,
            "resources/_common/ai/AB-SunTzuLog.per": 805,
            "resources/_common/ai/AB-SundiataLog.per": 974,
        }
        self.assertEqual({e["name"]: e["rules"] for e in probe["entries"]}, expected_probe_rules)
        for entry in probe["entries"]:
            self.assertEqual(entry["max_elements"], 32)
            self.assertEqual(entry["element_headroom"], 0)

    def test_synthetic_archives_and_cli_exit_codes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixed = root / "mixed.zip"
            with ZipFile(mixed, "w") as z:
                z.writestr("a.per", "(defrule (true) => (do-nothing))\n")
                z.writestr("b.per", '(load "other")\n(defrule (true) => (do-nothing))\n')
            report = audit_archive(mixed)
            self.assertFalse(report["summary"]["all_ok"])
            self.assertEqual(report["summary"]["complete_entries"], 1)
            self.assertEqual(report["summary"]["incomplete_entries"], 1)
            self.assertIsNone(report["summary"]["max_rules"])
            self.assertIsNone(report["summary"]["min_rule_headroom"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(mixed), "--check"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(buf.getvalue())["summary"]["incomplete_entries"], 1)

            single = root / "ok.per"
            single.write_text("(defrule (not (false)) => (do-nothing))\n", encoding="utf-8")
            self.assertTrue(audit_path(single)["summary"]["all_ok"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = main([str(single), "--check"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(json.loads(buf.getvalue())["entries"][0]["max_elements"], 3)

            collide = root / "collide.zip"
            with ZipFile(collide, "w") as z:
                z.writestr("a.per", "(defrule (true) => (do-nothing))\n")
                z.writestr("A.per", "(defrule (true) => (do-nothing))\n")
            with self.assertRaises(ValueError):
                audit_archive(collide)

            empty_zip = root / "empty.zip"
            with ZipFile(empty_zip, "w") as z:
                z.writestr("readme.txt", "none")
            self.assertFalse(audit_archive(empty_zip)["summary"]["all_ok"])


if __name__ == "__main__":
    unittest.main()
