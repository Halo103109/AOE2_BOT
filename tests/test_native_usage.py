"""Offline unit tests for tools.native_usage.usage."""
import unittest

from tools.native_usage import usage

KEYS = (
    'rules',
    'timers',
    'sn',
    'STANDARD_MEMORY',
    'FUNCTION_A_MEMORY',
    'FUNCTION_B_MEMORY',
    'FUNCTION_C_MEMORY',
    'FUNCTION_D_MEMORY',
)

VALID_LINES = (
    'Rule Usage: 8720/10000 (87%)',
    'Timer Usage: 39/50 (78%)',
    'SN Usage: 296/302 (98%)',
    'Goal Usage (STANDARD_MEMORY): 484/15849 (3%)',
    'Goal Usage (FUNCTION_A_MEMORY): 37/38 (97%)',
    'Goal Usage (FUNCTION_B_MEMORY): 41/47 (87%)',
    'Goal Usage (FUNCTION_C_MEMORY): 12/45 (27%)',
    'Goal Usage (FUNCTION_D_MEMORY): 5/20 (25%)',
)

EXPECTED = {
    'rules': [8720, 10000],
    'timers': [39, 50],
    'sn': [296, 302],
    'STANDARD_MEMORY': [484, 15849],
    'FUNCTION_A_MEMORY': [37, 38],
    'FUNCTION_B_MEMORY': [41, 47],
    'FUNCTION_C_MEMORY': [12, 45],
    'FUNCTION_D_MEMORY': [5, 20],
}


def make_log(lines=VALID_LINES, sep='\r\r\n'):
    return sep.join(lines) + sep


class NativeUsageTests(unittest.TestCase):
    def test_valid_log_with_crcrlf_and_noise(self):
        noisy = [
            '\ufeffStrategy Builder Alpha',
            'Loading error_handler.per and failed_retry.per',
            'Resource Usage:',
            'Peak Memory Usage: 64 MB',
            '',
            '  ' + VALID_LINES[0] + '  ',
            'Warning: unused constant FOO',
            VALID_LINES[1],
            VALID_LINES[2],
            '--- Goal Memory ---',
            VALID_LINES[3],
            VALID_LINES[4],
            VALID_LINES[5],
            VALID_LINES[6],
            VALID_LINES[7],
            'Build complete: 0 errors, 0 warnings; Errors: 0; Failed: 0; no errors (error-free).',
        ]
        got = usage(make_log(noisy, '\r\r\n'))
        self.assertEqual(got, EXPECTED)
        self.assertEqual(tuple(got), KEYS)

    def test_valid_boundaries_shuffled_mixed_newlines_and_rounding_ignored(self):
        lines = [
            'Goal Usage (FUNCTION_D_MEMORY): 20/20 (99%)',
            'Goal Usage (FUNCTION_C_MEMORY): 0/45 (1%)',
            'Goal Usage (FUNCTION_B_MEMORY): 47/47 (100.0%)',
            'Goal Usage (FUNCTION_A_MEMORY): 1/38 (0%)',
            'Goal Usage (STANDARD_MEMORY): 0/15849 (0.0%)',
            'SN Usage: 302/302 (99.9%)',
            'Timer Usage: 0/50 (50%)',
            'Rule Usage: 10000/10000 (99%)',
        ]
        log = (
            lines[0] + '\r\r\n'
            + lines[1] + '\r\n'
            + lines[2] + '\n'
            + lines[3] + '\r'
            + lines[4] + '\r\r\n'
            + lines[5] + '\n'
            + lines[6] + '\r\n'
            + lines[7]
        )
        got = usage(log)
        self.assertEqual(tuple(got), KEYS)
        self.assertEqual(
            got,
            {
                'rules': [10000, 10000],
                'timers': [0, 50],
                'sn': [302, 302],
                'STANDARD_MEMORY': [0, 15849],
                'FUNCTION_A_MEMORY': [1, 38],
                'FUNCTION_B_MEMORY': [47, 47],
                'FUNCTION_C_MEMORY': [0, 45],
                'FUNCTION_D_MEMORY': [20, 20],
            },
        )

    def test_reject_missing_items(self):
        with self.assertRaises(ValueError):
            usage('')
        with self.assertRaises(ValueError):
            usage('Compiling...\r\r\nDone.\r\r\n')
        for idx in range(len(VALID_LINES)):
            partial = VALID_LINES[:idx] + VALID_LINES[idx + 1:]
            with self.subTest(missing_index=idx), self.assertRaises(ValueError):
                usage(make_log(partial))

    def test_reject_duplicate_items(self):
        for extra in (
            VALID_LINES[0],
            'Rule Usage: 100/10000 (1%)',
            VALID_LINES[5],
            'Goal Usage (FUNCTION_D_MEMORY): 6/20 (30%)',
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                usage(make_log((*VALID_LINES, extra)))

    def test_reject_unknown_capacity(self):
        bad_caps = (
            (0, 'Rule Usage: 8720/10001 (87%)'),
            (1, 'Timer Usage: 39/60 (65%)'),
            (2, 'SN Usage: 296/300 (99%)'),
            (3, 'Goal Usage (STANDARD_MEMORY): 484/16000 (3%)'),
            (4, 'Goal Usage (FUNCTION_A_MEMORY): 37/40 (93%)'),
            (5, 'Goal Usage (FUNCTION_B_MEMORY): 41/48 (85%)'),
            (6, 'Goal Usage (FUNCTION_C_MEMORY): 12/44 (27%)'),
            (7, 'Goal Usage (FUNCTION_D_MEMORY): 5/25 (20%)'),
        )
        for idx, replacement in bad_caps:
            lines = list(VALID_LINES)
            lines[idx] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                usage(make_log(lines))

        for extra in (
            'Goal Usage (FUNCTION_E_MEMORY): 1/20 (5%)',
            'Goal Usage (UNKNOWN_MEMORY): 1/10 (10%)',
            'Goal Usage (rules): 1/10000 (0%)',
            'Fact Usage: 1/10 (10%)',
            'Const Usage: 5/100 (5%)',
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                usage(make_log((*VALID_LINES, extra)))

    def test_reject_over_limit(self):
        over_cases = (
            (0, 'Rule Usage: 10001/10000 (100%)'),
            (1, 'Timer Usage: 51/50 (102%)'),
            (2, 'SN Usage: 303/302 (100%)'),
            (3, 'Goal Usage (STANDARD_MEMORY): 15850/15849 (100%)'),
            (4, 'Goal Usage (FUNCTION_A_MEMORY): 39/38 (103%)'),
            (5, 'Goal Usage (FUNCTION_B_MEMORY): 48/47 (102%)'),
            (6, 'Goal Usage (FUNCTION_C_MEMORY): 46/45 (102%)'),
            (7, 'Goal Usage (FUNCTION_D_MEMORY): 21/20 (105%)'),
        )
        for idx, replacement in over_cases:
            lines = list(VALID_LINES)
            lines[idx] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                usage(make_log(lines))

    def test_reject_negative_values(self):
        negatives = (
            (0, 'Rule Usage: -1/10000 (0%)'),
            (0, 'Rule Usage: -0/10000 (0%)'),
            (1, 'Timer Usage: 1/-50 (2%)'),
            (2, 'SN Usage: 1/302 (-1%)'),
            (4, 'Goal Usage (FUNCTION_A_MEMORY): -5/38 (0%)'),
        )
        for idx, replacement in negatives:
            lines = list(VALID_LINES)
            lines[idx] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                usage(make_log(lines))

    def test_reject_malformed_lines(self):
        malformed_replacements = (
            (0, 'Rule Usage: 8720/10000'),
            (0, 'Rule Usage: 8720/10000 (87)'),
            (0, 'Rule Usage: 8720/10000 (abc%)'),
            (0, 'Rule Usage: 8720/10000 (87%) extra'),
            (0, '[INFO] Rule Usage: 8720/10000 (87%)'),
            (0, 'Rule Usage 8720/10000 (87%)'),
            (0, 'Rule Usage: 8720.0/10000 (87%)'),
            (0, 'Rule Usage: +8720/10000 (87%)'),
            (1, 'Timer Usage: 39 (78%)'),
            (2, 'SN Usage: 296 / 302 (98%)'),
            (3, 'Goal Usage: 484/15849 (3%)'),
            (3, 'Goal Usage (): 484/15849 (3%)'),
            (3, 'Goal Usage (STANDARD_MEMORY) 484/15849 (3%)'),
        )
        for idx, replacement in malformed_replacements:
            lines = list(VALID_LINES)
            lines[idx] = replacement
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                usage(make_log(lines))

        for extra in (
            'Rule Usage: broken',
            'Goal Usage (BAD-BANK): 1/20 (5%)',
            'Rule Usage: 1/10000 (0%) Timer Usage: 1/50 (2%)',
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                usage(make_log((*VALID_LINES, extra)))

    def test_reject_error_and_failed_markers(self):
        markers = (
            'Error: syntax error on line 42',
            'ERROR: rule limit exceeded',
            '[ERROR] invalid constant',
            'Compilation failed.',
            'Build Failed',
            'FAILED: could not write output',
            '1 error, 0 warnings',
            '10 errors',
            'Errors: 1',
            'Errors: 01',
            'Error: 0 rules generated',
            'Failed: 1',
            'Failed: 0 targets built',
            '0 errors; Build failed',
        )
        for marker in markers:
            with self.subTest(marker=marker), self.assertRaises(ValueError):
                usage(make_log((*VALID_LINES, marker)))

    def test_reject_non_str_input(self):
        for bad in (None, b'Rule Usage: 1/10000 (0%)', 123):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                usage(bad)


if __name__ == '__main__':
    unittest.main()
