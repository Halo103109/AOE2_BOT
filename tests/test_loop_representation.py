"""Rich seat representation, variable action scores and privacy invariants."""
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import unittest

from loop_cases import REFERENCE, SIM, micro, scenario
from training.loop.actions import Menu
from training.loop.observation import frame
from training.loop.predict import Frozen
from training.loop.protocol import digest
from training.loop.representation import CHANNELS, LAGS, SCHEMA_ID, TABLES, inventory, schema, validate
from training.loop.runner import Binding, Runner
from training.loop.sensors import sense


def named(record, key, i=0):
    values, tags = record['tables'][key][i]
    t = TABLES[key]
    return dict(zip((*t.columns, *t.tags), (*values, *tags), strict=True))


@SIM
class SensorsTest(unittest.TestCase):
    def test_metadata_and_numeric_limits(self):
        obs = micro().preview(1)
        validate(obs['state'], obs['mask'])
        self.assertEqual(digest(schema()), SCHEMA_ID)
        self.assertEqual(inventory()['map'], [36, 12, 12])
        self.assertEqual(len(obs['state']['tables']['entities']), 5)
        self.assertEqual(len(obs['state']['tables']['options']), sum(obs['mask']))
        self.assertEqual(len(obs['state']['tables']['seats']), 2)
        self.assertEqual(named(obs['state'], 'options', 1)['line'], 'archer')
        obs['state']['tables']['entities'][0][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'entities'):
            validate(obs['state'], obs['mask'])

    def test_public_topology_channels_and_private_contacts(self):
        c = scenario()
        a = micro(c).preview(1)
        c['map'] = ['.'*28+'#' + '.'*19 for _ in range(30)]
        b = micro(c).preview(1)
        self.assertEqual(a['x'], b['x'])
        def reachable(r):
            return sum(r['state']['map'][CHANNELS.index('home_land_reach')])
        self.assertGreater(reachable(a), reachable(b))
        c['map'] = ['.'*32+'~'*16 for _ in range(30)]
        water = micro(c).preview(1)['state']
        self.assertGreater(sum(water['map'][CHANNELS.index('shore')]), 0)
        self.assertEqual(sum(water['map'][CHANNELS.index('dock_sea_reach')]), 0)
        self.assertEqual(named(water, 'context')['map_type'], 'with-water')
        c['units'][-1]['pos'] = [31.5, 25.5]
        hidden = micro(c).preview(1)
        c['units'][-1].update(kind='knight', hp=1)
        self.assertEqual(hidden, micro(c).preview(1))
        self.assertFalse(hidden['state']['tables']['matchups'])

    def test_seen_vs_remembered_and_timers(self):
        run = micro()
        v = run.session.observe(1)
        contact = v.visible[0]
        stale = replace(v, tick=24, visible=(), memory=(contact,))
        menu = Menu(stale, run.rules, (), tactics=True)
        state, _ = sense(stale, run.rules, run.session.terrain, menu, feature=frame(stale, run.rules),
                         series=[], previous=-1, last_view=v)
        self.assertTrue(named(state, 'entities', -1)['remembered'])
        self.assertFalse(named(state, 'entities', -1)['visible'])
        self.assertGreater(named(state, 'entities', -1)['age_s'], 0)
        self.assertFalse(state['tables']['matchups'])
        self.assertEqual(sum(state['map'][CHANNELS.index('hostile_army')]), 0.)
        self.assertGreater(sum(state['map'][CHANNELS.index('remembered_army')]), 0)
        self.assertFalse(any(i >= 10 and i < 20 for i in state['choices']))
        with self.assertRaisesRegex(ValueError, 'history'):
            sense(stale, run.rules, run.session.terrain, menu, feature=frame(stale, run.rules),
                  series=[], previous=-1, last_view=replace(v, owner=2))

    def test_observed_location_different_when_counts_identical(self):
        c = scenario()
        a = micro(c).preview(1)
        c['units'][-1]['pos'] = [20.5, 8.5]
        b = micro(c).preview(1)
        self.assertEqual(a['x'], b['x'])
        self.assertNotEqual(a['state'], b['state'])
        self.assertNotEqual(named(a['state'], 'matchups')['distance'],
                            named(b['state'], 'matchups')['distance'])
        self.assertNotEqual(a['state']['map'], b['state']['map'])

    def test_previous_actions_queues_and_restore(self):
        run = micro(scenario(36), period=15)
        run.step({1: 7}, ticks=30)
        obs = run.preview(1)
        context = named(obs['state'], 'context')
        self.assertEqual(context['previous_line'], 'skirmisher_full')
        self.assertTrue(context['previous_accepts'])
        self.assertTrue(context['previous_permitted'])
        self.assertEqual(len(obs['state']['tables']['history']), 2)
        self.assertEqual(len(obs['state']['tables']['jobs']), 2)
        self.assertEqual(named(obs['state'], 'jobs')['item'], 'skirmisher')
        self.assertLess(context['net_per_s_wood'], 0)
        self.assertEqual(Runner.restore(run.snapshot()).preview(1), obs)
        self.assertIn(1200, LAGS)


@SIM
@unittest.skipUnless(find_spec('torch'), 'install torch to test the structured model')
class StructuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from training.loop.rich import Structured, vocabulary
        cls.torch = torch
        cls.row = micro().preview(1)
        cls.small = micro(subject=dict(kind='base', reserve=[600, 600, 600, 50])).preview(1)
        cls.net = Structured(8, vocabulary([cls.row]), seed=721)
        cls.spec = cls.net.export(REFERENCE)
        cls.scorer = Frozen(cls.spec)

    def test_variable_batch_padding_masked_and_normalized(self):
        first, small = self.scorer.many([self.row, self.small])
        alone = self.scorer.many([self.row])[0]
        self.assertEqual(small['pi'][0], 1.)
        self.assertAlmostEqual(sum(first['v']), 1., places=6)
        for i, valid in enumerate(self.row['mask']):
            self.assertAlmostEqual(first['pi'][i], alone['pi'][i], places=6)
            if valid:
                w, d, loss = first['q_wdl'][i]
                self.assertAlmostEqual(w+d+loss, 1., places=6)
                self.assertAlmostEqual(w+.5*d, first['q'][i], places=6)
            else:
                self.assertEqual(first['pi'][i], 0.)
                self.assertIsNone(first['q'][i])
                self.assertIsNone(first['q_wdl'][i])

    def test_permutation_invariance_and_new_action_slot(self):
        a = self.scorer.many([self.row])[0]
        other = deepcopy(self.row)
        tables = other['state']['tables']
        for k in ('seats', 'entities', 'lines', 'technology', 'matchups'):
            tables[k].reverse()
        b = self.scorer.many([other])[0]
        for name in ('pi', 'v'):
            for x, y in zip(a[name], b[name], strict=True):
                self.assertAlmostEqual(x, y, places=6)
        idx = list(other['state']['choices'])
        i, j = idx[1:3]
        options = tables['options']
        options[1], options[2] = options[2], options[1]
        b = self.scorer.many([other])[0]
        self.assertAlmostEqual(a['q'][i], b['q'][j], places=6)
        self.assertAlmostEqual(a['pi'][j], b['pi'][i], places=6)
        other['state']['choices'].append(len(other['mask']))
        other['mask'].append(True)
        options.append(deepcopy(options[1]))
        options[-1][1][0] = 'new-legal-mix'
        tables['entities'][0][1][0] = 'new-faction-type'
        c = self.scorer.many([other])[0]
        self.assertEqual(len(c['pi']), len(self.row['mask'])+1)
        self.assertGreater(c['pi'][-1], 0.)
        self.assertIsNotNone(c['q'][-1])

    def test_actual_extension_train_research_and_unequal_batch_lengths(self):
        c = scenario(limit=25)
        c['slots'][0].update(age=3)
        cfg = dict(kind='base', extras=dict(train=['villager', 'unknown'], research=['crossbows']))
        r = micro(c, subject=cfg)
        preview = r.preview(1)
        i = len(self.row['mask'])
        self.assertEqual(preview['mask'][i:], [True, False, True])
        self.assertEqual(preview['orders'][i][0]['item'], 'villager')
        self.assertEqual(preview['orders'][i+2][0]['verb'], 'research')
        both = self.scorer.many([self.row, preview])
        self.assertEqual([len(head['q']) for head in both], [i, i+3])
        self.assertIsNone(both[1]['q'][i+1])
        self.assertGreater(both[1]['pi'][i+2], 0)
        self.assertTrue(self.torch.isfinite(self.net.objective(
            'clone', [self.row, dict(preview, expert=i+2)])))
        unit = r.fork()
        unit.step({1: i})
        self.assertEqual(unit.ledger.jobs[0]['item'], 'villager')
        self.assertIsNotNone(unit.ledger.jobs[0]['paid'])
        r.step({1: i+2}, ticks=30)
        self.assertTrue(r.ledger.jobs[0]['accepted'])
        self.assertFalse(r.preview(1)['mask'][i+2])
        self.assertEqual(named(r.preview(1)['state'], 'context')['previous_line'], 'research:crossbows')
        self.assertEqual(Runner.restore(r.snapshot()).snapshot(), r.snapshot())

    def test_actor_only_gradients_and_v_q_independence(self):
        a = self.scorer.many([self.row])[0]
        row = dict(self.row, target='win', score=1., action=3, probability=a['pi'][3],
                   advantage=.6, **{'return': .25})
        for phase, part in [('clone', 'actor'), ('value', 'reference'),
                            ('q', 'intervention'), ('ppo', 'actor')]:
            self.net.zero_grad(set_to_none=True)
            loss = self.net.objective(phase, [row])
            loss.backward()
            touched = set()
            for k, p in self.net.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(self.torch.isfinite(p.grad).all()))
                    if float(p.grad.abs().sum()) > 0:
                        touched.add(k.split('.')[0])
            self.assertEqual(touched, {part})
        self.assertEqual(self.net.export(REFERENCE), self.spec)

    def test_snapshot_and_network_schema_rejection(self):
        key = digest(self.spec)
        cfg = dict(kind='network', sample=True, tactics=True, sha256=key)
        b = {key: Binding(key, lambda: self.scorer)}
        r = micro(subject=cfg, bindings=b)
        r.step()
        self.assertEqual(Runner.restore(r.snapshot(), b).snapshot(), r.snapshot())
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            Frozen(dict(self.spec, features=digest('stale spec')))
        with self.assertRaisesRegex(ValueError, 'observation'):
            self.scorer.infer(self.row['x'], self.row['mask'])

    def test_additive_input_import_and_scale_change_rejection(self):
        from training.loop.evolve import upgrade
        from training.loop.rich import COMPONENTS
        prior = deepcopy(self.spec)
        expected = deepcopy(self.spec)
        layout = prior['layout']
        layout['channels'].pop(1)
        for k in ('columns', 'scales'):
            layout['tables']['nodes'][k].pop(2)
        prior['features'] = digest(layout)
        for part in COMPONENTS:
            key = f'{part}.encode.projections.nodes.0.weight'
            for row in prior['tensors'][key]:
                row.pop(2)
            for row in expected['tensors'][key]:
                row[2] = 0.
            key = f'{part}.encode.spatial.0.weight'
            for row in prior['tensors'][key]:
                row.pop(1)
            for row in expected['tensors'][key]:
                row[1] = [[0.]*3 for _ in range(3)]
        self.assertEqual(upgrade(prior), expected)
        layout['tables']['nodes']['scales'][0] = 999.
        prior['features'] = digest(layout)
        with self.assertRaisesRegex(ValueError, 'column'):
            upgrade(prior)

    def test_independently_extended_vocabularies(self):
        from training.loop.learner import combine
        from training.loop.rich import Structured
        a = self.net.export(REFERENCE, phases=['clone'])
        b = Structured(8, ['x']).export(REFERENCE, phases=['value'], temperature=1.75)
        c = Structured(8, ['x', 'y']).export(REFERENCE, phases=['q'])
        merged = Frozen(combine(a, b, c)).many([self.row])[0]
        for spec, key in [(a, 'pi'), (b, 'v'), (c, 'q')]:
            self.assertEqual(merged[key], Frozen(spec).many([self.row])[0][key])


if __name__ == '__main__':
    unittest.main()
