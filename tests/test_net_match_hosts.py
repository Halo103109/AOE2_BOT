"""Unit tests for tools.net_match_hosts."""
from __future__ import annotations

import unittest

from tools.net_match_hosts import validate

SHA = '0123456789abcdef' * 4


def _entry(eid: str, kind: str, **overrides) -> dict:
    return {'id': eid, 'kind': kind, 'sha256': SHA, 'verified': True, 'version': '1.0', **overrides}


class NetMatchHostsTest(unittest.TestCase):
    def _reject(self, rows, host: str = 'game') -> None:
        with self.assertRaises(ValueError):
            validate(rows, host=host)

    def test_valid_game_entries_and_independent_copies(self):
        src = [
            _entry('official-extreme', 'official', version='188329'),
            _entry('immortal', 'immortal', version='2024'),
            _entry('ab-stock', 'builder', meta=['base']),
            _entry('simple-bot', 'bot', version='0.7.1'),
        ]
        out = validate(src, host='game')
        self.assertEqual(list(out), ['official-extreme', 'immortal', 'ab-stock', 'simple-bot'])
        self.assertIsNot(out['ab-stock'], src[2])
        src[2]['version'] = 'mutated'
        src[2]['meta'].append('x')
        out['simple-bot']['version'] = 'changed'
        self.assertEqual(out['ab-stock']['version'], '1.0')
        self.assertEqual(out['ab-stock']['meta'], ['base'])
        self.assertEqual(src[3]['version'], '0.7.1')

    def test_valid_simulation_and_empty_entries(self):
        self.assertEqual(validate([], host='game'), {})
        self.assertEqual(validate([], host='simulation'), {})
        rows = [_entry('sim-boom', 'proxy'), _entry('sim-ab-net-071', 'proxy')]
        out = validate(rows, host='simulation')
        self.assertEqual(set(out), {'sim-boom', 'sim-ab-net-071'})
        self.assertIsNot(out['sim-boom'], rows[0])

    def test_host_and_container_validation(self):
        with self.assertRaises(TypeError):
            validate([], 'game')  # type: ignore[misc]
        for bad_host in ('', 'Game', 'sim', None, 1):
            self._reject([], host=bad_host)  # type: ignore[arg-type]
        for bad_entries in (None, {}, (), 'abc', ['x'], [None]):
            self._reject(bad_entries)

    def test_schema_field_validation(self):
        for key in ('id', 'kind', 'sha256', 'verified', 'version'):
            row = _entry('ab-core', 'bot')
            del row[key]
            self._reject([row])
        for bad_id in ('', '   ', ' ab-core', 'ab-core ', 123, None):
            self._reject([_entry(bad_id, 'bot')])  # type: ignore[arg-type]
        for bad_kind in ('', 'Bot', 'human', None):
            self._reject([_entry('ab-core', bad_kind)])  # type: ignore[arg-type]
        for bad_sha in ('A' * 64, 'a' * 63, 'a' * 65, 'g' * 64, 'a' * 63 + '\n', None):
            self._reject([_entry('ab-core', 'bot', sha256=bad_sha)])
        for bad_ver in (False, 1, 0, 'true', None):
            self._reject([_entry('ab-core', 'bot', verified=bad_ver)])
        self._reject([_entry('sim-rush', 'proxy', verified=False)], host='simulation')
        for bad_version in ('', '   ', ' 1.0', '1.0 ', 1, None):
            self._reject([_entry('ab-core', 'bot', version=bad_version)])

    def test_cross_host_rejection(self):
        self._reject([_entry('sim-rush', 'proxy')], host='game')
        for kind, eid in (('official', 'official-extreme'), ('immortal', 'immortal'),
                          ('builder', 'ab-stock'), ('bot', 'ab-net-071')):
            self._reject([_entry(eid, kind)], host='simulation')
        for kind in ('builder', 'bot'):
            for eid in ('sim-rush', 'SIM-boom'):
                self._reject([_entry(eid, kind)], host='game')

    def test_canonical_names_and_no_implicit_renaming(self):
        for bad in ('Official-Extreme', 'official', 'extreme', ' official-extreme '):
            self._reject([_entry(bad, 'official')])
        for bad in ('Immortal', 'IMMORTAL', 'immortal-v2', ' immortal '):
            self._reject([_entry(bad, 'immortal')])
        for kind in ('builder', 'bot'):
            for bad in ('official-extreme', 'Official-Extreme', 'immortal', 'IMMORTAL'):
                self._reject([_entry(bad, kind)])

    def test_simulation_proxy_prefix_and_disguised_native_names(self):
        for bad in ('rush', 'SIM-rush', 'Sim-boom', 'sim-', 'sim- ', 'sim- rush'):
            self._reject([_entry(bad, 'proxy')], host='simulation')
        disguised = ('sim-immortal', 'sim-Immortal', 'sim-IMMORTAL', 'sim-immortal-v2',
                     'sim-official', 'sim-Official', 'sim-official-extreme',
                     'sim-extreme', 'sim-Extreme', 'sim-extreme-ai')
        for bad in disguised:
            self._reject([_entry(bad, 'proxy')], host='simulation')

    def test_duplicate_ids_rejected(self):
        self._reject([_entry('ab-core', 'bot'), _entry('ab-core', 'bot')], host='game')
        self._reject([_entry('AB-Core', 'bot'), _entry('ab-core', 'builder')], host='game')
        self._reject([_entry('sim-Rush', 'proxy'), _entry('sim-rush', 'proxy')], host='simulation')


if __name__ == '__main__':
    unittest.main()
