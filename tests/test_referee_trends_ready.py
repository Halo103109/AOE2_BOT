"""Full native open preflight over public hand-made tapes. No simulator, private games or replay."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if sys.platform == 'linux':
    from continuity.source import Prefix
    from referee_trends import FAMILIES, checkpoints, paired, trial
    from tests import test_continuity as toy
    from tests.test_referee_trends import cache_result, invoke, seat
    from tests.test_referee_trends_prefix import execution_receipt, two_seats
    from training.loop import archive, data
    from training.loop.protocol import digest
    from training.referee_data import batches, replay

    def short_tape(frozen, job):
        s, evidence, stored = two_seats(frozen, job)
        if frozen.version != 'v4':
            return s, evidence, stored
        # Four exact frame times are sufficient for all three horizons. Time jumps
        # are deliberately long to exercise the "missed minutes" contract.
        body = evidence['snapshot']['body']
        body['tape'][0]['ticks'] = 600
        templates = list(evidence['decisions'])
        for counter, (tick, duration) in enumerate(((600, 480), (1080, 120), (1200, 2)), 1):
            rows = []
            # In half the public tapes the opponent is inactive for the very last beat.
            last_alone = tick == 1200 and job['opponent'] == 'pressure'
            for old in templates:
                side = old['seat']
                if last_alone and side == job['against']:
                    continue
                r = deepcopy(old)
                reading = seat(tick, side, 8+side*counter+job['seed']%5, counter, enemies=0 if last_alone else 1)
                r.update(counter=counter, tick=tick, id=digest([s['match'], side, tick, counter]),
                         x=reading['x'], action=0, expert=0, suggested=0, mask=[True]+[False]*(len(r['mask'])-1))
                r['state']['choices'] = [0]
                r['state']['tables']['options'] = r['state']['tables']['options'][:1]
                r['state']['tables'].update(reading['state']['tables'])
                rows.append(r)
            evidence['decisions'].extend(rows)
            body['tape'].append(dict(ticks=duration, forced={}, frame=digest([job, tick]), decisions=digest(rows)))
        execution_receipt(s, evidence)
        for p in evidence['probes']:
            if p['requested'] <= 600:
                at = next(t for t in (600, 1080, 1200) if t >= 2*p['requested'])
                p.update(tick=at, trigger='time', status='no-alternative', choices=[0])
        for task in ('clone', 'value'):
            if task not in stored:
                continue
            (rows, audit), = stored[task]
            for r in evidence['decisions'][2:]:
                if r['seat'] == job['seat']:
                    example = dict({k: r[k] for k in data.BASE}, id=r['id'], target='win')
                    if task == 'clone':
                        example.update(expert=r['action'], teacher=audit['teacher'])
                    rows.append(example)
            audit.update(stop=1202, count=4, receipt=evidence['snapshot']['sha256'])
        s.update(seconds=601, probes=evidence['probes'], recording=digest(stored), evidence=digest(evidence))
        return s, evidence, stored

    class RunDirectory(unittest.TestCase):
        def test_native_lock_stale_partial_and_foreign_artifacts(self):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)/'run'
                with checkpoints.directory(root, create=True) as (_, count):
                    self.assertEqual(count, 0)
                    with self.assertRaises(BlockingIOError), checkpoints.directory(root):
                        self.fail('two writers')
                    (root/'.partial-orphan').write_bytes(b'interrupted')
                with checkpoints.directory(root, reading=True) as (_, count):
                    self.assertEqual(count, 0)
                (root/'unknown').write_bytes(b'foreign')
                with self.assertRaisesRegex(ValueError, 'unknown artifact'), checkpoints.directory(root):
                    self.fail('unrelated file')
                (root/checkpoints.PROTOCOL).symlink_to(root/'unknown')
                with self.assertRaisesRegex(ValueError, 'linked'), checkpoints.directory(root):
                    self.fail('linked path')
                self.assertEqual((root/'unknown').read_bytes(), b'foreign')

    class NativeOpenExperiment(toy.ToyArchives):
        families = FAMILIES

        def setUp(self):
            self.enterContext(patch.object(toy, 'toy_game', short_tape))
            super().setUp()
            self.enterContext(patch.object(replay, 'extract', side_effect=AssertionError('replay')))
            self.enterContext(patch.object(batches, 'measure', side_effect=AssertionError('collection')))

        def measure_public_examples(self):
            cache = batches.Cache(self.root/'measured', 'v4')
            args = [str(self.new), '--cache', str(cache.root)]
            for role in ('target', 'evaluate', 'calibrate'):
                part = Prefix(self.new, role, FAMILIES)
                args.extend(['--'+part.split, digest(part.review())])
                for job in part.jobs:
                    record, summary, evidence, _ = part.game(job)
                    game = paired.parent(job, summary, evidence, hz=2, period=15)
                    key = cache.identity(dict(family=record['family'], sha256=record['snapshot']),
                                         salt=part.frozen.salt, fixture=False)
                    result = cache_result(game, record, part.frozen)
                    result['match'].update(world=digest([record['match'], 'world']), opening=digest(record['family']))
                    for row in result['labels']:
                        row['evidence']['world'] = result['match']['world']
                    archive.write(cache.path(key), dict(identity=key, result=result))
            return args

        def test_complete_open_evidence_and_no_replay(self):
            args = self.measure_public_examples()
            with patch.object(trial, 'run', wraps=trial.run) as observed:
                code, r = invoke('prepare', *args)
            self.assertEqual(code, 0, r.get('reason', r.get('holds')))
            self.assertEqual((r['status'], r['parents_replayed'], r['holds']), ('EVIDENCE_READY', 0, []))
            self.assertFalse(r['training_eligible'] or r['formal_admission'] or r['real_fit'])
            self.assertEqual(len(r['evidence']), 64)
            for split in r['source']['audit']['splits'].values():
                projection = split['paired']
                self.assertEqual((projection['paired_decisions'], projection['single_seat_decisions'],
                                  projection['seat_rows']), (112, 16, 240))
                self.assertEqual(projection['windows_s']['600']['single_history'], 16)
                facts = split['global_measurements']
                self.assertEqual((facts['measured_parents'], facts['scheduled_frames']), (32, 128))
                self.assertEqual(facts['windows_s']['600']['recomputed'], 32)
                self.assertEqual(facts['scheduled_seat_rows'], 256)
            tickets = observed.call_args.args[2]
            self.assertEqual(len(tickets), 96)
            for i in (0, 32, 64):
                self.assertEqual(tickets[i].read()['match'], tickets[i].match)
            if find_spec('torch') and find_spec('numpy'):
                # On a Linux host with the CPU dependencies, also exercise the actual CLI
                # through the same native files, without replacing _review or the learner.
                out = self.root/'experiment'
                code, fit = invoke('fit', *args, '--evidence', r['evidence'], '--out', str(out))
                self.assertEqual(code, 0, fit.get('reason', fit.get('holds')))
                self.assertEqual(fit['status'], 'EXPERIMENT_COMPLETE')
                self.assertIn('no-natural-draw/train', fit['probability_scores']['warnings'])
                self.assertEqual(invoke('verify', str(out), '--seal', fit['seal'])[0], 0)
            tickets[0].path.write_bytes(b'changed after read')
            with self.assertRaisesRegex(ValueError, 'changed'):
                tickets[0].read()
