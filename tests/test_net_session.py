"""Keep direct and archived diagnostics bound to their release."""
import base64
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import net_link, net_session as session, project_data


class Session(unittest.TestCase):
    def test_separate_builds(self):
        self.assertEqual(net_link.identity(True, {}, {}, {}, True)[0], session.ALIGNED)
        self.assertEqual(net_link.identity(True, {}, {}, {}, True, {})[0], session.EARLY)
        self.assertEqual(net_link.identity(True, {}, {}, {}, True, {}, {})[0], session.ARC)
        with self.assertRaises(ValueError):
            net_link.identity(True, {}, {}, {}, True, arc={})
        with self.assertRaises(ValueError):
            net_link.identity(True, {}, {}, {}, early={})
        with self.assertRaises(ValueError):
            session.summarize(b'', primary={}, aux={}, fire={}, raid={}, arc={})

    def test_direct_size_and_name(self):
        with TemporaryDirectory() as t:
            p = Path(t)/'AB-NetH.xsdat'
            p.touch()
            with self.assertRaises(ValueError):
                session.read(p, session.EARLY)
            p.write_bytes(b'raw')
            self.assertEqual(session.read(p, session.EARLY), b'raw')
            for other in (session.ARC, session.ALIGNED, 'other'):
                with self.assertRaises(ValueError):
                    session.read(p, other)

    def test_archive_manifest_and_payload(self):
        with TemporaryDirectory() as t:
            raw = b'numeric-test'
            doc = dict(recording=base64.b64encode(raw).decode(), bytes=len(raw),
                       sha256=sha256(raw).hexdigest(), schema='ab.net.frames.v7')
            def save(payload):
                return project_data.publish('matches', 'ab-net-071-frames',
                                            lambda p: p.write_bytes(json.dumps(payload).encode()),
                                            directory=Path(t))
            path = save(doc)
            self.assertEqual(session.read(path, session.ARC), raw)
            with self.assertRaises(ValueError):
                session.read(path, session.EARLY)
            for bad in (dict(doc, bytes=999), dict(doc, sha256='0'*64),
                        dict(doc, schema='ab.net.frames.v5'), dict(doc, recording='!!!')):
                with self.assertRaises(ValueError):
                    session.read(save(bad), session.ARC)
            path.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                session.read(path, session.ARC)

    def test_release_evidence_chain(self):
        # Public checks also run without the licensed base archive or local checkpoint files.
        def read(stem):
            p = net_link.ROOT/'experiments/teachers'/('ab-net-'+stem+'.json')
            return json.loads(p.read_bytes())

        g, h, i = map(read, ('069b', '070', '071'))
        for version, record, label, key in (('070', h, session.EARLY, 'early'), ('071', i, session.ARC, 'arc')):
            training = read(version+'-train')
            self.assertEqual(training['steps'], 2000)
            self.assertEqual(training['job'], (session.net_early_per if key == 'early' else session.net_arc_per).VERSION)
            self.assertEqual(training['mode'], record[key+'_mode'])
            self.assertEqual(record[key+'_mode'], 'observe')
            self.assertEqual(record[key+'_passed'], all(training['test']['checks'].values()))
            self.assertEqual(record[key+'_model_sha256'], training['files']['model.json'])
            self.assertEqual(record['name'], label)
            self.assertEqual(len(record[key+'_probe']['x']), 12)
            self.assertEqual(len(record[key+'_probe']['y']), 4)
            for attr in ('base_sha256', 'model_sha256', 'aux_model_sha256', 'fire_model_sha256',
                         'raid_model_sha256', 'order_audit', 'position_source'):
                self.assertEqual(record[attr], g[attr])
            self.assertEqual(record['inventory']['footprints']['direct_orders'],
                             g['inventory']['footprints']['direct_orders'])
            self.assertLess(record['inventory']['rules'], 10000)
            self.assertEqual(record['addresses'], sorted(set(record['addresses'])))
        self.assertEqual(i['arc_stages'], [2436, 2465, 2476])
        self.assertEqual(i['early_model_sha256'], h['early_model_sha256'])
        self.assertEqual(i['inventory']['rules']-h['inventory']['rules'], 25)
        self.assertEqual(read('071-train')['baseline_sha256'], g['raid_model_sha256'])
