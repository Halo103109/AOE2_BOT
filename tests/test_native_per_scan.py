"""Offline unit tests for tools.native_per_scan using minimal synthetic payloads."""
from __future__ import annotations

from hashlib import sha256
import unittest
from unittest.mock import patch

from tools.native_per_scan import TAGS, inspect_per


class NativePerScanTests(unittest.TestCase):
    def test_minimal_rule_and_zero_missing_tags(self):
        raw = b"(defrule (true) => (do-nothing))\n"
        result = inspect_per(raw)
        self.assertEqual(result["rules"], 1)
        self.assertEqual(result["loads"], 0)
        self.assertIs(type(result["loads"]), int)
        self.assertEqual(result["xs"], 0)
        self.assertEqual(result["direct"], 0)
        self.assertEqual(
            result["tags"],
            {
                "defrule": 1,
                "load": 0,
                "load-random": 0,
                "xs-script-call": 0,
                "up-target-objects": 0,
                "up-target-point": 0,
            },
        )
        self.assertEqual(tuple(result["tags"].keys()), TAGS)
        self.assertEqual(result["bytes"], len(raw))
        self.assertEqual(result["sha256"], sha256(raw).hexdigest())
        self.assertEqual(result["lines"], 1)

    def test_counts_all_tags_branches_bom_non_ascii_and_crlf(self):
        script = (
            "; 非 ASCII 注释：中文 / Estratégia / ((( \"unclosed in comment\r\n"
            "(load \"sub/eco\")\r\n"
            "(load-random 50 \"sub/a\" 50 \"sub/b\")\r\n"
            "#load-if-defined DARK-AGE-START\r\n"
            "(defrule\r\n"
            "  (true)\r\n"
            "=>\r\n"
            "  (xs-script-call \"init\")\r\n"
            "  (up-target-objects 0 action-default -1 -1)\r\n"
            "  (up-target-point 0 action-move -1 -1)\r\n"
            ")\r\n"
            "#else\r\n"
            "(defrule\r\n"
            "  (true)\r\n"
            "=>\r\n"
            "  (up-target-point 1 action-patrol -1 -1)\r\n"
            ")\r\n"
            "#end-if\r\n"
        )
        raw = b"\xef\xbb\xbf" + script.encode("utf-8")
        result = inspect_per(raw)
        self.assertEqual(result["rules"], 2)
        self.assertEqual(result["loads"], 2)
        self.assertIs(type(result["loads"]), int)
        self.assertEqual(result["xs"], 1)
        self.assertEqual(result["direct"], 3)
        self.assertEqual(
            result["tags"],
            {
                "defrule": 2,
                "load": 1,
                "load-random": 1,
                "xs-script-call": 1,
                "up-target-objects": 1,
                "up-target-point": 2,
            },
        )

    def test_legacy_non_utf8_comment_bytes_allowed(self):
        raw = b"; Strategie f\xfcr DE \xe9\r\n(defrule (true) => (do-nothing))\r\n"
        result = inspect_per(raw)
        self.assertEqual(result["rules"], 1)

    def test_ignores_comments_strings_escaped_quotes_and_non_heads(self):
        raw = (
            b'; (defrule (load "x") (xs-script-call "f") (up-target-point 0 0 -1 -1))\r\n'
            b"(defconst load 1)\r\n"
            b"(defconst defrule 2)\r\n"
            b"(defconst up-target-objects 3)\r\n"
            b"(load-if-defined MY-FLAG)\r\n"
            b'(defrule;comment right after op\r\n'
            b"  (true)\r\n"
            b"=>\r\n"
            b'  (chat-to-all "ignored (defrule) (load \\"x\\") (up-target-point 0 1 -1 -1) ; not comment (")\r\n'
            b'  (chat-to-all "trailing backslash \\\\")\r\n'
            b'  (chat-to-all "escaped backslash + quote \\\\\\" still inside ) (load \\"y\\")")\r\n'
            b'  (chat-to-all "")\r\n'
            b'  ("defrule")\r\n'
            b") ; trailing comment without eol with ((( and \"unclosed"
        )
        result = inspect_per(raw)
        self.assertEqual(result["rules"], 1)
        self.assertEqual(result["loads"], 0)
        self.assertEqual(result["xs"], 0)
        self.assertEqual(result["direct"], 0)

    def test_case_insensitive_command_matching(self):
        raw = (
            b'(LOAD "a")\r\n'
            b'(Load-Random 50 "b" 50 "c")\r\n'
            b"( ; comment before head\r\n"
            b"  DefRule\r\n"
            b"  (TRUE)\r\n"
            b"=>\r\n"
            b'  (XS-Script-Call "cb")\r\n'
            b"  (UP-TARGET-OBJECTS 0 0 -1 -1)\r\n"
            b"  (Up-Target-Point 0 1 -1 -1)\r\n"
            b")\r\n"
            b"(DEFRULE (true) => (do-nothing))\r\n"
        )
        result = inspect_per(raw)
        self.assertEqual(result["rules"], 2)
        self.assertEqual(result["loads"], 2)
        self.assertEqual(result["xs"], 1)
        self.assertEqual(result["direct"], 2)
        self.assertEqual(
            result["tags"],
            {
                "defrule": 2,
                "load": 1,
                "load-random": 1,
                "xs-script-call": 1,
                "up-target-objects": 1,
                "up-target-point": 1,
            },
        )

    def test_no_io_performed(self):
        raw = b"(defrule (true) => (do-nothing))\n"
        with patch("builtins.open", side_effect=AssertionError("unexpected IO")):
            result = inspect_per(raw)
        self.assertEqual(result["rules"], 1)

    def test_rejects_empty_and_bom_only(self):
        for payload in (b"", b"   \t\r\n  ", b"\xef\xbb\xbf", b"\xef\xbb\xbf  \r\n"):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "empty"):
                    inspect_per(payload)

    def test_rejects_nul_bytes(self):
        samples = (
            b"\x00",
            b"(defrule (true) => (do-nothing))\x00",
            b"; comment \x00\n(defrule (true) => (do-nothing))\n",
            b'(defrule (true) => (chat-to-all "a\x00b"))\n',
            "(defrule (true) => (do-nothing))\n".encode("utf-16"),
        )
        for payload in samples:
            with self.subTest(payload=payload[:24]):
                with self.assertRaisesRegex(ValueError, "NUL"):
                    inspect_per(payload)

    def test_rejects_files_without_rules(self):
        samples = (
            b"; only comment\r\n",
            b"(defconst foo 1)\r\n",
            b'(load "eco")\r\n(load-random 50 "a" 50 "b")\r\n',
            b'; (defrule (true) => (do-nothing))\r\n(defconst x "(defrule)")\r\n',
            b"()\r\n",
            b"defrule\r\n",
        )
        for payload in samples:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "no defrule"):
                    inspect_per(payload)

    def test_rejects_unclosed_and_extra_parentheses(self):
        unclosed = (
            b"(defrule (true) => (do-nothing)",
            b"((defrule (true) => (do-nothing))",
            b"(defrule (true) => (do-nothing)) (",
            b"(defrule ((true) => (do-nothing))",
        )
        for payload in unclosed:
            with self.subTest(kind="unclosed", payload=payload):
                with self.assertRaisesRegex(ValueError, "unclosed parenthesis"):
                    inspect_per(payload)

        extra = (
            b")(defrule (true) => (do-nothing))",
            b"(defrule (true) => (do-nothing)))",
            b"(defrule (true)) => (do-nothing))",
        )
        for payload in extra:
            with self.subTest(kind="extra", payload=payload):
                with self.assertRaisesRegex(ValueError, "extra closing parenthesis"):
                    inspect_per(payload)

    def test_rejects_unclosed_strings(self):
        samples = (
            b'(defrule (true) => (chat-to-all "unclosed))',
            b'(defrule (true) => (chat-to-all "escaped quote \\"))',
            b'(defrule (true) => (chat-to-all "trailing backslash \\',
            b'(defrule (true) => (chat-to-all "odd escapes \\\\\\"))',
            b'(defrule (true) => (chat-to-all "line1\nline2"))',
            b'(defrule (true) => (chat-to-all "line1\r\nline2"))',
            b'(defrule (true) => (chat-to-all "a)\r\n(chat-to-all "b))',
            b'(defrule (true) => (chat-to-all "slash-eol\\\r\n"))',
        )
        for payload in samples:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "unclosed string"):
                    inspect_per(payload)

    def test_rejects_non_bytes_input(self):
        for bad in ("(defrule (true) => (do-nothing))", None, 123):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    inspect_per(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
