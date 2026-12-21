from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.roadmap import ROOT, index, main, ready, render, replay


def sample():
    return [{'version': '0.1', 'goal': '试验', 'tasks': [
        {'id': 'A-01', 'accept': '设计'},
        {'id': 'A-02', 'accept': '实现', 'needs': ['A-01']},
        {'id': 'A-03', 'accept': '验证', 'mode': 'game', 'needs': ['A-02']},
        {'id': 'B-01', 'accept': '训练', 'mode': 'gpu'},
    ]}]


def done(key):
    return dict(id=key, state='done', note='通过', date='2026-12-20', evidence='proof.md')


class RoadmapTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        data = self.root / 'roadmap'
        data.mkdir()
        (data / 'plan.json').write_text(json.dumps(sample()), encoding='utf8')
        self.log = data / 'events.jsonl'
        self.log.write_text('', encoding='utf8')
        (self.root / 'proof.md').write_text('proof', encoding='utf8')
        self.tasks = index(sample())

    def command(self, *args):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            main(list(args), self.root)
        return out.getvalue()

    def test_repository_matches_plan_and_journal(self):
        with redirect_stdout(StringIO()):
            main(['check'], ROOT)

    def test_record_history_and_stale_page(self):
        self.command('build')
        self.assertIn('A-01', self.command('next', '--mode', 'local'))
        self.assertNotIn('A-02', self.command('next'))
        self.assertIn('B-01', self.command('next', '--mode', 'gpu'))
        self.command('record', 'A-01', 'doing', '--note', '已开始')
        before = self.log.read_bytes()
        self.command('record', 'A-01', 'done', '--note', '通过', '--evidence', 'proof.md')
        self.assertTrue(self.log.read_bytes().startswith(before))
        events = [json.loads(row) for row in self.command('history', 'A-01').splitlines()]
        self.assertEqual([e['state'] for e in events], ['doing', 'done'])
        self.assertIn('A-02', self.command('next'))
        self.assertNotIn('A-03', self.command('next'))
        page = self.root / 'ROADMAP.md'
        self.assertIn('**1/4**', page.read_text(encoding='utf8'))
        self.command('check')
        page.write_text('stale', encoding='utf8')
        self.assertRaises(SystemExit, self.command, 'check')
        self.command('build')
        self.command('check')

    def test_failed_records_do_not_change_state(self):
        for args in [('A-01', 'done'), ('A-02', 'done', '--evidence', 'proof.md'),
                     ('C-01', 'review'), ('A-01', 'done', '--evidence', 'no-file'),
                     ('A-01', 'done', '--evidence', 'roadmap/../proof.md'),
                     ('A-01', 'done', '--evidence', str(self.root / 'proof.md'))]:
            self.assertRaises(SystemExit, self.command, 'record', *args, '--note', '记录')
        self.assertEqual(self.log.read_bytes(), b'')
        self.assertFalse((self.root / 'ROADMAP.md').exists())

    def test_reopen_invalidates_all_dependent_results(self):
        events = [done(k) for k in self.tasks] + [dict(done('A-01'), state='blocked')]
        current = replay(self.tasks, events, self.root)
        self.assertEqual([e['state'] for e in current.values()], ['blocked', 'review', 'review', 'done'])
        self.assertEqual(ready(self.tasks, current, 'local'), [])
        events.append(done('A-01'))
        current = replay(self.tasks, events, self.root)
        self.assertEqual(ready(self.tasks, current, 'local'), ['A-02'])
        self.assertEqual(ready(self.tasks, current, 'game'), [])
        self.assertIn('**2/4**', render(sample(), events, self.root))

    def test_simulator_evidence_uses_release_commit_and_local_checks(self):
        proof = self.root / "sim/example.md"
        proof.parent.mkdir()
        proof.write_text("test", encoding="utf8")
        events = [dict(done('A-01'), evidence='sim/example.md'), done('B-01')]
        self.assertIn('[证据](sim/example.md)', render(sample(), events, self.root))
        pin = self.root / 'experiments/simulator-source.json'
        pin.parent.mkdir()
        sha = 'a7' * 20
        pin.write_text(json.dumps({'commit': sha}), encoding='utf8')
        page = render(sample(), events, self.root)
        self.assertIn(f'[证据](https://github.com/Halo103109/AOE2_sim/blob/{sha}/sim/example.md)', page)
        self.assertIn('[证据](proof.md)', page)
        self.assertEqual(events[0]['evidence'], 'sim/example.md')
        proof.unlink()
        self.assertRaises(ValueError, render, sample(), events, self.root)

    def test_bad_plan_or_journal(self):
        for changes in [dict(id='A-01'), dict(needs=['A-02']), dict(mode='unknown'),
                        dict(needs=['A-03']), dict(needs=['ZZ-01']), dict(accept='a|b')]:
            plan = sample()
            plan[0]['tasks'][1].update(changes)
            self.assertRaises(ValueError, index, plan)
        for changes in [dict(date='2026-12-19'), dict(date='invalid'), dict(note='  '),
                        dict(state='shipped'), dict(id='NEW-99')]:
            events = [done('A-01'), dict(done('B-01'), **changes)]
            self.assertRaises(ValueError, replay, self.tasks, events, self.root)
