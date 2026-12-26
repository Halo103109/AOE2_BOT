"""Check Dot's driver and its rejection criteria without running a match."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests import bench_open_shard_joint as joint, test_open_history as h


class AuditTests(unittest.TestCase):
    def test_original_and_candidate_host_read_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with h.world(root):
                h.fixture(root)
            joint.baseline(root/'serial')
            reports = []
            for driver in (root/'serial', joint.ROOT):
                metrics = root/('metrics-'+driver.name)
                metrics.mkdir()
                config = root/'host.json'
                sheet = root/'open-study-test.json'
                joint.save(config, dict(driver=str(driver), sheet=str(sheet), metrics=str(metrics), interrupt=False))
                run = subprocess.run([sys.executable, '-B', joint.HERE, '--host', config, 'shard-status',
                                      '--sheet', sheet, '--producer', joint.ROOT, '--data-root', root/'data'],
                                     capture_output=True, text=True, timeout=30,
                                     env=dict(os.environ, HOME=tmp, PYTHONPATH=''))
                self.assertEqual(run.returncode, 0, run.stderr)
                reports.append(json.loads(run.stdout))
                metric, = metrics.glob('*.json')
                phases = json.loads(metric.read_bytes())['phases']
                self.assertEqual(phases['part_init']['calls'], 1)
                if driver == joint.ROOT:
                    self.assertGreater(phases['input_pin']['inclusive_seconds'], 0)
                    self.assertGreater(phases['part_init']['reader_entries'], 0)
                    self.assertGreater(phases['part_init']['reader_exit_seconds'], 0)
            self.assertEqual(*reports)
            self.assertEqual(reports[0]['status'], 'read-only')

    def test_synthetic_journal_requires_every_unit_and_cpu_witness(self):
        for remote in (False, True):
            rows = []
            for pos in range(1, 5):
                for kind in (('game', 'forks') if remote else ('forks',)):
                    for unit in [kind+'_parent', *(f'{kind}_branch-p000-c00{i}' for i in range(3))]:
                        identity = dict(position=pos, unit=unit, pid=100+len(rows))
                        rows.append(dict(identity, event='started' if remote else 'verify_started'))
                        rows.append(dict(identity, event='piece_done' if remote else 'verify_piece_done',
                                         processor_seconds=1, exit=0, cpu_ns=1, begin_ns=1, end_ns=2))
            activity = dict(measured=len(rows)//2, peak=2, cpu_peak=[1, 2], cpu_mixed=[1, 2], cpu_forks=[3, 4],
                            parent_branch_seconds=1, branch_overlap_seconds=1)
            report = dict(peak=dict(workers=2, memory_left=1 << 30, disk_left=5 << 30),
                          observed_workers=2, activity=activity)
            joint.audit_workers(rows, [report], 2, True, remote)
            for bad in (rows[:-2], rows+rows[:2], rows[:-1]+[dict(rows[-1], cpu_ns=0)],
                        rows[:-2]+[dict(row, unit='forks_branch-p000-c003') for row in rows[-2:]]):
                with self.assertRaises(RuntimeError):
                    joint.audit_workers(bad, [report], 2, True, remote)
            for change in (dict(cpu_mixed=[]), dict(cpu_forks=[]), dict(peak=3)):
                with self.assertRaises(RuntimeError):
                    joint.audit_workers(rows, [dict(report, activity=dict(activity, **change))], 2, True, remote)
