"""Linux integration with the public continuity archive builder. No actual study, replay or fit."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch

if sys.platform == 'linux':
    from continuity.source import Prefix
    from referee_trends import FAMILIES, paired
    from tests import test_continuity as toy
    from tests.test_referee_trends import cache_result, invoke, seat
    from training.loop import archive
    from training.loop.protocol import digest, sealed
    from training.open_parallel import safeio
    from training.referee_data import batches, replay

    original = toy.toy_game

    def execution_receipt(summary, evidence):
        """Every active seat submits a row at each of these toy decision boundaries."""
        body = evidence['snapshot']['body']
        rows = evidence['decisions']
        evidence['execution'] = [dict(tick=r['tick'], seat=r['seat'], decision=r['id']) for r in rows]
        body['execution'] = digest([evidence['execution'], evidence['jobs']])
        evidence['snapshot'] = sealed(body)
        for role, key in (('subject', 'seat'), ('opponent', 'against')):
            summary[role]['decisions'] = sum(r['seat'] == summary['job'][key] for r in rows)

    def two_seats(frozen, job):
        summary, evidence, stored = original(frozen, job)
        summary.update(status='win', winners=[1], ending='conquest',
                       subject=dict(target='win'), opponent=dict(target='loss'))
        first, = evidence['decisions']
        second = deepcopy(first)
        second.update(seat=2, id=digest([summary['match'], 2, 0, 0]))
        evidence['decisions'].append(second)
        for row in evidence['decisions']:
            reading = seat(0, row['seat'], 4, 0)
            row['x'] = reading['x']
            row['state']['tables'].update(reading['state']['tables'])
        body = evidence['snapshot']['body']
        body['tape'][0]['decisions'] = digest(evidence['decisions'])
        execution_receipt(summary, evidence)
        for task in ('clone', 'value'):
            if task in stored:
                (rows, audit), = stored[task]
                rows[0].update(x=first['x'], state=first['state'], target='win')
                audit.update(receipt=evidence['snapshot']['sha256'], target='win', ending='conquest')
        summary.update(recording=digest(stored), evidence=digest(evidence))
        return summary, evidence, stored

    class PrefixCLI(toy.ToyArchives):
        families = FAMILIES

        def setUp(self):
            self.enterContext(patch.object(toy, 'toy_game', two_seats))
            super().setUp()

        def test_fixed_prefix_cache_no_replay_or_unselected_open(self):
            # Only test fixtures generate their own receipts. The command always requires external digests.
            specs = [Prefix(self.new, name, FAMILIES) for name in ('target', 'evaluate', 'calibrate')]
            train, dev, cal = [digest(p.review()) for p in specs]
            args = ['audit', str(self.new), '--train', train, '--dev', dev]
            part = specs[0]
            record, s, e, _ = part.game(part.jobs[0])
            game = paired.parent(part.jobs[0], s, e, hz=2, period=15)
            cache = batches.Cache(self.root/'existing', 'v4')
            identity = cache.identity(dict(family=record['family'], sha256=record['snapshot']),
                                      salt=part.frozen.salt, fixture=False)
            path = cache.path(identity)
            archive.write(path, dict(identity=identity, result=cache_result(game, record, part.frozen)))

            def inventory():
                return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in self.root.rglob('*') if p.is_file()}

            before, paths, info = inventory(), set(), safeio.info

            def watch(p):
                paths.add(Path(p))
                return info(p)

            self.enterContext(patch.object(safeio, 'info', watch))
            self.enterContext(patch.object(replay, 'extract', side_effect=AssertionError('replay')))
            self.enterContext(patch.object(batches, 'measure', side_effect=AssertionError('collect')))
            code, report = invoke(*args)
            self.assertEqual(code, 0, report)
            self.assertFalse(report['formal_admission'] or report['training_eligible'] or report['real_fit'])
            self.assertEqual(report['parents_replayed'], 0)
            self.assertIsNone(report['probability_scores'])
            self.assertTrue(report['reservation_checked'])
            self.assertEqual(set(report['splits']), {'train', 'dev'})
            for split in report['splits'].values():
                self.assertEqual((split['parents'], split['natural_families']), (32, 8))
                self.assertEqual(split['proof_roles'], {'parent': 32})
                self.assertEqual(split['opponents'], {'pressure': 16, 'range-pressure': 16})
                self.assertIsNone(split['global_measurements']['files_digest'])
                self.assertEqual(split['paired']['paired_decisions'], 32)
                self.assertEqual(split['paired']['single_seat_decisions'], 0)
                self.assertEqual(split['paired']['seat_rows'], 64)
                self.assertEqual(split['paired']['asymmetric_parents'], [])
                self.assertEqual(split['paired']['windows_s']['300']['before_window'], 32)
                self.assertEqual(split['global_measurements']['missing_positions'], list(range(1, 33)))
            self.assertFalse(any({'test', 'calibration', 'qualify', 'league', 'sealed'} & set(p.parts)
                                 for p in paths))
            self.assertNotIn(path, paths)
            code, held = invoke('prepare', *args[1:])
            self.assertEqual((code, held['status']), (3, 'BLOCKED'))
            self.assertIn('no-approved-prefix/calibration', held['holds'])
            self.assertIn('missing-global-measurements/dev', held['holds'])
            self.assertFalse(any('calibration' in p.parts for p in paths))
            code, report = invoke(*args, '--calibration', cal, '--cache', str(cache.root))
            self.assertEqual(code, 0, report)
            self.assertEqual(report['gaps']['missing_at_least'], dict(train=92, dev=32, calibration=32))
            measured = report['splits']['train']['global_measurements']
            self.assertEqual(measured['measured_parents'], 1)
            self.assertEqual(measured['files_digest'], digest([(1, record['job'], safeio.describe(path))]))
            self.assertEqual(measured['missing_positions'], list(range(2, 33)))
            self.assertTrue(any('calibration' in p.parts for p in paths))
            self.assertIn(path, paths)
            self.assertFalse(any({'test', 'qualify', 'league', 'sealed'} & set(p.parts) for p in paths))
            output = self.root/'experiment'
            code, held = invoke('fit', *args[1:], '--calibration', cal, '--cache', str(cache.root),
                                '--out', str(output), '--evidence', digest('untrusted'))
            self.assertEqual((code, held['status'], held['evidence']), (3, 'BLOCKED', None))
            self.assertIn('missing-global-measurements/train', held['holds'])
            self.assertEqual(held['source']['audit']['splits']['train']['global_measurements']['missing_positions'],
                             list(range(2, 33)))
            self.assertFalse(output.exists())
            self.assertEqual(inventory(), before)

            # A stale or damaged cache is a hard failure. Neither collect nor extract may run.
            original_bytes = path.read_bytes()
            path.write_bytes(b'broken')
            code, error = invoke(*args, '--cache', str(cache.root))
            self.assertEqual((code, error['status']), (3, 'BLOCKED'))
            self.assertIn('invalid-global-measurement/train/1', error['reason'])
            self.assertEqual(path.read_bytes(), b'broken')
            path.write_bytes(original_bytes)

            # A correct digest from another role is not authorization. Losing the very first proof
            # cannot silently shrink the denominator or cause a new game to be run.
            code, error = invoke('audit', str(self.new/'reference'/'test'), *args[2:])
            self.assertEqual(code, 3)
            self.assertIn('registered open-reference-v2', error['reason'])
            self.assertFalse(any('test' in p.parts for p in paths))
            code, error = invoke(*args[:-1], cal)
            self.assertEqual(code, 3)
            self.assertIn('acceptance digest', error['reason'])
            proof = self.new/'pilot/replayed'/(record['job']+'.json.gz')
            proof.unlink()
            code, error = invoke(*args)
            self.assertEqual(code, 3)
            self.assertIn('missing replay proof', error['reason'])
