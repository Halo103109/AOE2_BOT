"""Offline lure experiments. No installation, local rules, native data or GPU required."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sim import Rules
from tools import sim_calibration as cal
from tools import sim_lure as lure


class LureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)/'pilot'
        cls.report = lure.run(cls.folder)
        cls.sheet = cal.read(cls.folder/'pilot.csv')
        cls.rules = Rules.load()

    def trace(self, row):
        key = lure.pilot_scene(cal.plan()[int(row['run'])-1]).key
        raw = (self.folder/'traces'/(key+'-'+row['action']+'.json')).read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), row['sim_trace'])
        return json.loads(raw)

    def test_only_approved_sim_pilot(self):
        self.assertEqual(cal.check(self.sheet), self.report['pilot'])
        self.assertEqual(self.report['pilot']['statuses'], {'ok': 16})
        self.assertFalse(self.report['calibrated'])
        self.assertEqual(self.report['native_trials'], 0)
        self.assertEqual(len(self.report['exploratory']), 12)
        self.assertEqual(len(self.report['sensitivity']), 8)
        runner = json.loads((self.folder/'runner.json').read_bytes())
        self.assertEqual(lure.stamp(runner), self.report['runner'])
        sources = self.folder/'source'
        for name, expected in runner['code'].items():
            self.assertEqual(sha256((sources/name).read_bytes()).hexdigest(), expected)
        self.assertEqual(Rules.load(sources/'sim/reference.json').fingerprint, runner['rules'])
        self.assertEqual(sha256((sources/'experiments/sim-calibration/protocol-v1.json').read_bytes()).hexdigest(),
                         runner['protocol'])
        observed = set()
        for row in self.sheet:
            self.assertEqual(row['source'], 'sim')
            self.assertEqual(row['split'], 'pilot')
            self.assertFalse(row['native_capture'])
            self.assertEqual(int(row['ack_ms']), 0)
            self.assertGreater(int(row['start_ms']), 0)
            data = self.trace(row)
            self.assertEqual(data['trial'], row['run'])
            self.assertEqual(data['runner'], row['runner'])
            self.assertEqual(data['frames'][-1]['ms'], 60000)
            self.assertEqual(len([e for e in data['events'] if e['event'] == 'accepted' and e['owner'] == 1]), 1)
            observed.add(row['sim_trace'])
        self.assertEqual(len(observed), 16)

    def test_mirrors_and_counterfactuals(self):
        branches, mirrors = defaultdict(set), defaultdict(set)
        for row in self.sheet:
            data = self.trace(row)
            branches[row['domain'], row['fire'], row['direction']].add(data['initial'])
            mirrors[row['domain'], row['fire'], row['action']].add(tuple(row[k] for k in cal.DETAIL))
            metrics = data['metrics']
            shots = [e for e in data['events'] if e['event'] == 'damage' and e['weapon'] == row['defense']]
            self.assertEqual(sum(e['damage'] for e in shots), metrics['loss_hp'])
            if row['fire'] == 'on' and row['action'] == 'chase':
                self.assertEqual(row['killed_by'], 'defense')
                self.assertGreater(metrics['hits'], 0)
                self.assertIsNone(metrics['exit_ms'])
                self.assertEqual(metrics['exposure_ms'], metrics['death_ms']-metrics['entry_ms'])
            else:
                self.assertEqual(metrics['loss_hp'], 0)
                self.assertEqual(metrics['exposure_ms'], 0)
                self.assertIsNone(metrics['entry_ms'])
            if row['action'] == 'retreat':
                self.assertIsNone(metrics['hit_ms'])
                self.assertEqual(data['frames'][-1]['actor'], data['scene']['fallback'])
            elif row['fire'] == 'off':
                self.assertEqual(metrics['bait_loss_bp'], 10000)
        for sets in (branches, mirrors):
            self.assertEqual(len(sets), 8)
            self.assertTrue(all(len(s) == 1 for s in sets.values()))

    def test_snapshot_stays_pristine_and_order_independent(self):
        for scene in (lure.pilot_scene(cal.plan()[0]), lure.diagnostic_scene('sea', 'hidden')):
            start = lure.prepare(scene, self.rules)
            first = lure.branch(start, 'chase')
            other = lure.branch(start, 'retreat' if scene.pilot else 'recall')
            self.assertEqual(first, lure.branch(start, 'chase'))
            self.assertEqual(start.checksum, start.snapshot.checksum())
            self.assertEqual(first['initial'], other['initial'])
            self.assertNotEqual(first['final'], other['final'])
            self.assertEqual(first['frames'][0]['hp'], other['frames'][0]['hp'])

    def test_fog_and_prior_scouting_use_only_visible_information(self):
        for domain in ('land', 'sea'):
            empty, hidden, seen = [lure.prepare(lure.diagnostic_scene(domain, c), self.rules)
                                   for c in lure.DIAGNOSTICS]
            self.assertEqual(empty.snapshot.observe(1), hidden.snapshot.observe(1))
            for case in (empty, hidden, seen):
                view = case.snapshot.observe(1)
                self.assertNotIn(case.snapshot.contact_id(1, case.defense), {u.id for u in view.visible})
                self.assertEqual(bool(view.memory), case is seen)
                target = case.snapshot.contact_id(1, case.bait)
                result = lure.recall(view, case.actor, target, case.snapshot.units[case.actor].hp)
                self.assertEqual(result, 'remembered' if case is seen else None)
            self.assertTrue(any(e['event'] == 'start' and e['actor'] == seen.partner for e in seen.snapshot.events))

    def test_hidden_and_open_water_orders_match_before_first_damage(self):
        def load(condition):
            path = self.folder/'traces'/('probe-sea-'+condition+'-recall.json')
            return json.loads(path.read_bytes())

        hidden = load('hidden')
        empty = load('empty')
        stop = hidden['metrics']['recall_ms']
        self.assertEqual(stop, hidden['metrics']['damage_ms'])
        self.assertLess(hidden['metrics']['entry_ms'], stop)

        def prefix(trace):
            # Exclude the referee's fire-zone flag. Neither controller can observe it.
            return [(f['actor'], f['bait'], f['hp'], f['bait_hp'], f['seen'], f['remembered'])
                    for f in trace['frames'] if f['ms'] < stop]

        self.assertEqual(prefix(hidden), prefix(empty))
        self.assertGreater(empty['metrics']['recall_ms'], stop)

    def test_recall_vs_full_commitment_and_regroup(self):
        rows = self.report['exploratory']
        for domain in ('land', 'sea'):
            scouted = rows[domain+'/scouted/recall']
            self.assertEqual(scouted['trigger'], 'remembered')
            self.assertEqual((scouted['recall_ms'], scouted['hits'], scouted['exposure_ms']), (0, 0, 0))
            self.assertGreater(scouted['regroup_ms'], 1000)
            empty = rows[domain+'/empty/recall']
            self.assertEqual(empty['trigger'], 'lost_contact')
            self.assertEqual(empty['recall_ms'], empty['bait_death_ms'])
            self.assertEqual(empty['loss_hp'], 0)
            held = rows[domain+'/hidden/chase']
            self.assertEqual(held['killed_by'], 'defense')
            self.assertIsNone(held['regroup_ms'])
            safe = rows[domain+'/hidden/recall']
            self.assertLess(safe['loss_hp'], held['loss_hp'])
            self.assertIsNone(safe['death_ms'])
            self.assertLess(safe['entry_ms'], safe['recall_ms'])
            self.assertLess(safe['recall_ms'], safe['turn_ms'])
            self.assertLess(safe['turn_ms'], safe['exit_ms'])
            self.assertLess(safe['exit_ms'], safe['regroup_ms'])
            self.assertEqual(safe['exposure_ms'], safe['exit_ms']-safe['entry_ms'])
        sea = rows['sea/hidden/recall']
        self.assertIsNone(sea['seen_ms'])
        self.assertEqual(sea['trigger'], 'damage')
        self.assertEqual(sea['damage_ms'], sea['recall_ms'])

    def test_prefire_does_not_get_fabricated_start_time(self):
        # Force an already-in-range shot using only synthetic reference rules.
        values = self.rules.export()
        values['types']['galley'].update(radius=.5, accuracy=1)
        row = cal.plan()[8]
        start = lure.prepare(lure.pilot_scene(row), Rules.from_dict(values))
        result = lure.branch(start, 'chase')
        data = result['metrics']
        self.assertLess(data['fire_ms'], data['hit_ms'])
        self.assertLess(data['hit_ms'], data['start_ms'])
        filled = lure.record(row, 'a'*64, lure.stamp(result), data)
        self.assertEqual(filled['status'], 'unsupported')
        self.assertFalse(any(filled[k] for k in cal.DETAIL))
        rows = cal.plan()
        rows[8] = filled
        self.assertEqual(cal.check(rows)['statuses'], {'unsupported': 1})

    def test_exploratory_cases_and_native_rows_cannot_enter_pilot(self):
        for key, value in [('source', 'native'), ('split', 'dev'), ('split', 'holdout'),
                           ('action', 'recall'), ('seed', '909002'), ('pursuer_x', '16')]:
            row = dict(cal.plan()[0], **{key: value})
            self.assertRaises(ValueError, lure.pilot_scene, row)
            self.assertRaises(ValueError, lure.record, row, '0'*64, '1'*64, {})
        start = lure.prepare(lure.pilot_scene(cal.plan()[0]), self.rules)
        self.assertRaises(ValueError, lure.branch, start, 'recall')
        for alt in self.report['sensitivity'].values():
            self.assertNotEqual(alt['runner'], self.report['runner'])
            self.assertNotIn(alt['trace'], {r['sim_trace'] for r in self.sheet})

    def test_profile_mismatch_has_no_fallback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'castle.rules.json'
            self.assertRaises(FileNotFoundError, lure.configuration, path)
            path.write_bytes(lure.encoded(self.rules.export()))
            self.assertRaises(FileNotFoundError, lure.configuration, path)
            path.with_suffix('.audit.json').write_text('{}', encoding='utf8')
            self.assertRaises(ValueError, lure.configuration, path)
            self.assertRaises(ValueError, lure.configuration, hz=3)

    def test_read_only_recompute_and_no_overwrite(self):
        self.assertRaises(FileExistsError, lure.run, self.folder)
        self.assertEqual(lure.run(self.folder, verify=True), self.report)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            broken = root/'runner.json'
            broken.write_text('tampered', encoding='utf8')
            self.assertRaises(ValueError, lure.run, root, verify=True)
            self.assertEqual(broken.read_text(), 'tampered')
            self.assertFalse((root/'traces').exists())

    def test_published_summaries_reconcile_without_local_game_files(self):
        for variant, unsupported in (('reference', 0), ('castle', 4)):
            folder = lure.ROOT/'experiments/lure'/variant
            config = json.loads((folder/'runner.json').read_bytes())
            summary = json.loads((folder/'summary.json').read_bytes())
            content = (folder/'pilot.csv').read_text(encoding='utf-8-sig').encode()
            self.assertEqual(summary['pilot_lf_sha256'], sha256(content).hexdigest())
            self.assertEqual(lure.stamp(config), summary['runner'])
            self.assertEqual(summary['native_trials'], 0)
            self.assertFalse(summary['calibrated'])
            rows = cal.read(folder/'pilot.csv')
            self.assertEqual(cal.check(rows), summary['pilot'])
            failures = {r['run'] for r in rows if r['status'] == 'unsupported'}
            self.assertEqual(len(failures), unsupported)
            self.assertEqual(failures, set(summary['timing_exceptions']))
            for r in summary['timing_exceptions'].values():
                self.assertLess(r['fire_ms'], r['hit_ms'])
                self.assertLess(r['hit_ms'], r['start_ms'])
