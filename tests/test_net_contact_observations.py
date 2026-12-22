"""Optional backward checks against a private K diagnostic stream, never a replay."""
from hashlib import sha256
import json
import math
import struct
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from tests.contact_stub import Field
from tests.test_net_contact_wire import notice
from tools import (net_arc_wire, net_contact_per as c, net_contact_session as session,
                   net_early_wire, net_fork_session as old, net_house_wire,
                   net_raid_wire, net_session, net_tower_window, project_data)

ROOT = project_data.PROJECT/'data'
MATCH = ROOT/'matches/20261222T145903763974Z-ab-net-075-frames-08faee4478/result.json'
DIGEST = '3fdca645084516793aa06133712909466c3d5919245037b254e4dc5662fd9989'
MODEL = ROOT/'training/ab-net-075-v1/model.json'


@unittest.skipUnless(MATCH.is_file() and MODEL.is_file(), 'requires private K archive and models')
class ArchivedContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        whole = net_session.read(MATCH, 'AB-NetK')
        if sha256(whole).hexdigest() != DIGEST:
            raise ValueError('different K diagnostics')
        cls.parts = old.split_starts(whole)
        cls.prior = old.run(MATCH, ROOT, split=True)

    def test_two_independent_starts_with_inserted_notices(self):
        # Insert only synthetic markers to check framing. The old data cannot
        # establish whether K1's script executed or whether its movement succeeded.
        self.assertEqual([r['seat'] for r in self.prior], [2, 1])
        marked = []
        cut = session.READY_AT
        for part in self.parts:
            _, seat, t = struct.unpack_from('<3i', part)
            marked.append(part[:cut]+notice(value=seat, seat=seat, t=t)+part[cut:])
        marked.append(notice(1002, -5, seat=1, t=1800))
        with TemporaryDirectory() as temp:
            tag = session.TAGS[1]
            path = Path(temp)/(tag+'.xsdat')
            path.write_bytes(b''.join(marked))
            entries = session.run(path, tag, ROOT)['sessions']
        self.assertEqual([r['legacy_sha256'] for r in entries], [r['sha256'] for r in self.prior])
        self.assertEqual([r['camp_reports'] for r in entries], [[], [(1800, 'gold', -5)]])
        self.assertTrue(all(not r['commands'] for r in entries))

    def test_archer_geometry_in_isolation_without_path_obstacles(self):
        original, _ = old.audit(self.parts[1], json.loads(MODEL.read_bytes()))
        before, _ = net_house_wire.split(original)
        before, phases = net_arc_wire.split(before)
        before, _ = net_early_wire.split(before)
        _, samples, _ = net_raid_wire.split(before)
        window = net_tower_window.summarize(samples, phases, start=1696, stop=1724,
                                            group=6, fort=79, upgrade=24)
        self.assertEqual((window['samples'], window['center_in_range']), (50, 43))
        site, = window['sites']
        self.assertEqual((site['first_n'], site['last_n'], site['min_distance']), (14, 7, 531))
        self.assertEqual(site['phases']['barriers'], {'flags': 26, 'mode': 0, 'open': 0})
        seen = 0
        for e in samples:
            if not (1696 <= e['seconds'] <= 1724 and e['visible'] == 1
                    and (e['kind'], e['group'], e['fort'], e['upgrade']) == (1, 6, 79, 24)):
                continue
            # Each position is independent. No claim about the next state, fog,
            # command success, movement, number of commands per game or casualties.
            f = Field(True, size=e['n'], group=e['group'])
            f.pos(363, (e['gx'], e['gy']))
            f.tower(e['fx'], e['fy'], reach=e['reach']//100)
            f.cover()
            self.assertEqual(f.run('guard'), 3029)
            self.assertEqual(f.g[c.REASON], 1)
            self.assertGreater(math.dist(f.orders[0][1], (e['fx'], e['fy'])), e['reach'])
            seen += 1
        self.assertEqual(seen, 50)
