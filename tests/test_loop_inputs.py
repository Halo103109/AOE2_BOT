"""Counterexamples for observation loss, mask drift and checkpoint expansion. No fits."""
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from loop_cases import ENGINE, REFERENCE, SIM, micro, scenario
from training.loop.branches import intervene
from training.loop.data import dataset, validate
from training.loop.inspect_inputs import inspect, encode, fleet_history, make_view
from training.loop.protocol import digest
from training.loop.representation import inventory, TABLES


class Attack:
    def __call__(self, view):
        from sim.model import Order
        return tuple(Order(u.id, 'attack', target=view.visible[0].id)
                     for u in view.own if view.visible and u.kind == 'knight')


def named(record, table):
    descriptor = TABLES[table]
    columns = (*descriptor.columns, *descriptor.tags)
    return [dict(zip(columns, (*vals, *tags), strict=True))
            for vals, tags in record['state']['tables'][table]]


class Manifest(unittest.TestCase):
    def test_census_matches_layout(self):
        path = Path(__file__).resolve().parents[1]/'experiments'/'learning'/'inputs-v2.json'
        census = json.loads(path.read_bytes())
        self.assertEqual(census['layout'], inventory())
        self.assertEqual(census['matches']+census['updates'], 0)
        self.assertEqual(census['forward_only'], 4*census['civilizations'])
        self.assertEqual(census['forward_only'], census['distinct_observations'])
        self.assertEqual(census['stress']['eight-solo-visible']['entities'], 1600)
        self.assertEqual(census['stress_forward_only'], 3)
        self.assertEqual(len(census['changes']), 23)
        catalog = census['catalog']
        self.assertEqual(catalog['attempted'], 40+census['types']+census['technologies'])
        self.assertEqual(catalog['legal']+sum(catalog['blocked'].values()), catalog['attempted'])
        self.assertTrue(catalog['paired_permutation'])
        self.assertGreater(catalog['legal'], 40)
        for change in census['changes'].values():
            self.assertTrue(change['structured'])
            self.assertEqual(set(change['changed_output']), {'pi', 'v', 'q_wdl'})


@SIM
class Inputs(unittest.TestCase):
    def setUp(self):
        from sim.rules import Rules
        self.rules = Rules.load()
        self.base = make_view(self.rules, '', 2)
        self.terrain = tuple(['.'*40]*24+['~'*40]*8)

    def test_default_profile_and_paired_facts(self):
        report = inspect(self.rules)
        self.assertEqual(report['distinct_observations'], 4)
        self.assertTrue(report['local_handle_invariant'])
        for key in ('troop_ownership', 'public_modules', 'unresearched_bonus', 'worker_capacity',
                    'approach_direction', 'inventory', 'coast', 'construction', 'decision_period'):
            self.assertEqual(report['changes'][key], dict(structured=True, small=False))

    def test_technology_semantics_not_just_tech_count(self):
        from sim.rules import Rules
        before = encode(self.rules, self.base, self.terrain)
        cfg = self.rules.export()
        cfg['techs']['fletching']['changes'] = (('reach', 1), ('attack', 2))
        after = encode(Rules.from_dict(cfg), self.base, self.terrain)
        self.assertEqual(before['x'], after['x'])
        self.assertEqual([k for k in TABLES if named(before, k) != named(after, k)], ['effects'])
        def bonus(r):
            return next(v for v in named(r, 'effects') if v['technology'] == 'fletching'
                        and v['attribute'] == 'attack' and v['target'] == 'archer')
        self.assertGreater(bonus(after)['flat'], bonus(before)['flat'])
        self.assertGreater(bonus(after)['active'], 0.)
        cfg['techs']['crossbows']['requires'] = ['fletching']
        c = replace(self.base, age=3)
        def enc(view):
            return encode(Rules.from_dict(cfg), view, self.terrain, extras={'research': ['crossbows']})
        self.assertFalse(enc(c)['mask'][-1])
        ready = enc(replace(c, techs=('fletching',)))
        self.assertTrue(ready['mask'][-1])
        self.assertTrue(any(r['subject'] == 'crossbows' and r['need'] == 'fletching'
                            and r['present'] for r in named(ready, 'dependencies')))
        choice = named(ready, 'options')[-1]
        self.assertGreater(choice['affected_army'], 0.)
        self.assertEqual(choice['item'], 'crossbows')

    def test_lateral_motion_is_estimated_from_visible_history(self):
        c = self.base.visible[0]
        current = replace(self.base, visible=(replace(c, pos=(25.5, 6.5)),))
        def compare(p):
            last = replace(self.base, tick=1798, visible=(replace(c, tick=1798, pos=p),))
            v = encode(self.rules, current, self.terrain, last=last)
            return next(row for row in named(v, 'matchups') if row['our_kind'] == 'archer')
        parallel, cross = compare((24.5, 6.5)), compare((25.5, 5.5))
        self.assertEqual(parallel['lateral_miss'], 0.)
        self.assertGreater(cross['lateral_miss'], 0.)
        self.assertEqual(cross['radial_speed'], 0.)
        self.assertGreater(parallel['radial_speed'], 0.)
        unknown = named(encode(self.rules, current, self.terrain), 'matchups')
        self.assertFalse(any(r['motion_known'] for r in unknown))

    def test_fleet_history_decays_and_forgets_without_live_targets(self):
        from training.loop.representation import CHANNELS
        view = replace(self.base, tick=3000, visible=())
        def at(age):
            event = fleet_history(self.rules, replace(self.base, tick=3000), self.terrain, (15.5, 27.5), age)
            row = encode(self.rules, view, self.terrain, series=[event])
            maps = dict(zip(CHANNELS, row['state']['map'], strict=True))
            self.assertFalse(any(maps['hostile_ships']))
            self.assertFalse(any(row['mask'][10:20]))
            if age <= 1200:
                self.assertGreater(named(row, 'history')[0]['their_fleet'], 0.)
            self.assertEqual(named(row, 'history')[-1]['their_fleet'], 0.)
            return max(maps['prior_hostile_ships'])
        self.assertGreater(at(15), at(120))
        self.assertGreater(at(1200), 0)
        self.assertEqual(at(1201), 0)
        event = fleet_history(self.rules, self.base, self.terrain, (15.5, 27.5), 60)
        for invalid in ((*event[:-1], 4), (view.tick, *event[1:])):
            with self.assertRaisesRegex(ValueError, 'unmatched history'):
                encode(self.rules, view, self.terrain, series=[invalid])

    def test_extension_branches_reach_labels(self):
        cfg = scenario(limit=20, decisive=True)
        cfg['slots'][0].update(age=3)
        from training.loop.runner import Binding
        key = digest('synthetic-attack')
        extras = dict(train=['villager', 'absent'], research=['crossbows'])
        run = micro(cfg, subject=dict(kind='base', bottom=key, extras=extras),
                    bindings={key: Binding(key, Attack)})
        cfg = dict(reference=REFERENCE, salt=run.salt, engine=ENGINE, split=run.partition)
        start = run.preview(1)
        self.assertEqual(start['mask'][-3:], [True, False, True])
        # Both actions are beyond the 40-output small baseline.
        batch = intervene(run, 1, [40, 42])
        ds = dataset('q', episodes=[batch], **cfg)
        self.assertEqual([r['action'] for r in ds['rows']], [40, 42])
        self.assertEqual(validate(ds)['samples'], 2)
        with self.assertRaisesRegex(ValueError, 'illegal label'):
            bad = deepcopy(ds)
            bad['rows'][0]['action'] = 41
            validate(bad)
        with self.assertRaises(ValueError):
            validate(ds, for_fit=True)
        if find_spec('torch'):
            from training.loop.rich import Structured, vocabulary
            model = Structured(8, vocabulary(ds['rows']))
            out = model(ds['rows'])
            self.assertEqual(tuple(out['q_logits'].shape), (2, 43, 3))
            self.assertTrue(model.objective('q', ds['rows']).isfinite())


@SIM
@unittest.skipUnless(find_spec('torch'), 'install torch for checkpoint tests')
class Upgrades(unittest.TestCase):
    def test_optimizer_parameter_coverage_without_updating_weights(self):
        import torch
        from types import SimpleNamespace
        from training.loop.learner import _parts, _dump_optimizer, _restore_optimizer
        from training.loop.rich import Structured, vocabulary
        row = micro().preview(1)
        m = Structured(8, vocabulary([row]))
        before = m.export(REFERENCE)
        point = dict(row, expert=3, action=3, target='win', score=1., probability=.2,
                     advantage=.3, **{'return': .2})
        for phase in ('clone', 'ppo', 'q', 'value'):
            m.zero_grad(set_to_none=True)
            m.objective(phase, [point]).backward()
            params = _parts(m, phase)
            self.assertEqual(set(params), {p for p in m.parameters() if p.grad is not None})
            zeros = [dict(step=3., exp_avg=torch.zeros_like(p).tolist(),
                          exp_avg_sq=torch.zeros_like(p).tolist()) for p in params]
            opt = SimpleNamespace(state={})
            _restore_optimizer(opt, params, zeros, 3)
            self.assertEqual(_dump_optimizer(opt, params), zeros)
            with self.assertRaisesRegex(ValueError, 'bad AdamW counter'):
                _restore_optimizer(opt, params, zeros, 4)
        self.assertEqual(m.export(REFERENCE), before)

    def test_set_and_vocabulary_expansion_preserves_scores(self):
        from training.loop.evolve import upgrade
        from training.loop.rich import COMPONENTS, Structured, StructuredScorer, vocabulary
        row = micro().preview(1)
        spec = Structured(8, vocabulary([row]), seed=139).export(REFERENCE)
        prior = deepcopy(spec)
        layout = prior['layout']
        # Simulate a pre-effects checkpoint as stored in canonical, sorted JSON.
        for name in ('effects', 'dependencies'):
            del layout['tables'][name]
            ix = layout['sets'].index(name)
            layout['sets'].pop(ix)
            column = 3*8+ix*17
            for component in COMPONENTS:
                for k in list(prior['tensors']):
                    if k.startswith((f'{component}.encode.attend.{name}.',
                                     f'{component}.encode.projections.{name}.')):
                        prior['tensors'].pop(k)
                key = f'{component}.encode.fuse.0.weight'
                for a in prior['tensors'][key]:
                    del a[column:column+17]
        del layout['sets']
        prior['features'] = digest(layout)
        prior = json.loads(json.dumps(prior, sort_keys=True))
        first = upgrade(prior)
        again = deepcopy(row)
        again['state']['tables']['effects'] = []
        again['state']['tables']['dependencies'] = []
        scorer = StructuredScorer(first)
        expected = scorer.many([row])[0]
        self.assertEqual(expected, scorer.many([again])[0])
        newrow = deepcopy(row)
        newrow['state']['tables']['entities'][0][1][0] = '000-new-type'
        added = upgrade(first, add_words={k: ['000-new-type'] for k in COMPONENTS})
        self.assertNotIn('000-new-type', first['vocab']['actor'])
        self.assertEqual(scorer.many([newrow])[0], StructuredScorer(added).many([newrow])[0])
        self.assertEqual(expected, StructuredScorer(added).many([row])[0])


if __name__ == '__main__':
    unittest.main()
