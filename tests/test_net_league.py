"""Offline controls, bootstrapping and receipt checks with no game dependencies."""
from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from tools import (net_ablation as a, net_league as lab, net_league_report as audit,
                   net_match, net_match_policy as p, net_team_payoff, net_first_cost,
                   net_game_hosts, net_match_hosts)

MODEL = dict(w1=[[0]*12], b1=[0], w2=[[0]]*4, b2=[0, 0, 0, 1])
X = [0, 0, 5, 1, 0, 0, 1, 3, 0, 0, 0, 0]


def result(plan, game):
    team = game['teams']
    changes = int(lab.identify(game) != lab.REFERENCE)
    slot = game['slot']
    players = {str(i): dict(team=t, produced={}, lost={}, hp_value=0, stock=[0]*4,
                            loss_value=50*changes*int(team[slot-1] != t), pop=0)
               for i, t in enumerate(team, 1)}
    report = dict(seed=game['seed'], players=players, status='timeout', time=300, tick=600, winners=[])
    event = dict(tick=100, actor=12, target=team.index(3-team[slot-1])+1, inputs=X,
                 scores=[0, 0, 0, 1], budget=[75, 35, 100, 0], blocked=[],
                 item='skirmisher' if changes else 'archer')
    if changes:
        event['trained'] = dict(tick=152, kind='skirmisher')
    return dict(source='simulation', game=game, plan=lab.digest(plan), report=report, winners=[],
                checksum=lab.digest([slot, team, changes]), hz=2, opportunities=1, changes=changes,
                completed_changes=changes, orders=[event],
                checkpoints=[dict(tick=t, players=[dict(slot=slot, villagers_created=t,
                                  civilian_population=t, military_population=1)]) for t in range(0,601,120)],
                **net_team_payoff.score(report, slot))


def sample():
    plan = dict(schema=lab.SCHEMA, games=lab.games([101]), seeds=[101], files={}, limit=300,
                primary='value', timeout='keep', promotion='never')
    return plan, [result(plan, g) for g in plan['games']]


class League(unittest.TestCase):
    def test_verified_pairing_and_effects(self):
        plan, rows = sample()
        original = deepcopy(rows)
        self.assertEqual(len(rows), 18)
        summary = audit.summarize(plan, rows[::-1], MODEL)
        self.assertEqual(summary, audit.summarize(plan, rows, MODEL))
        self.assertEqual(original, rows)
        for mode, stats in summary['contrasts']['modes'].items():
            self.assertEqual(stats['blocks'], 2 if mode == '1v1' else 4)
            self.assertEqual(stats['resolved_wins_or_losses'], 0)
            self.assertEqual(stats['arms']['net']['wins'], 0)
            self.assertEqual(stats['arms']['net']['completed'], stats['blocks'])
            self.assertEqual(stats['contrasts']['net-rule']['utility_mean'], 0)
            self.assertTrue(stats['contrasts']['net-rule']['no_different_order'])
            self.assertEqual(stats['contrasts']['net-off']['utility_mean'], 50)
            self.assertIsNone(stats['contrasts']['net-off']['utility_ci95'])
            self.assertFalse(stats['contrasts']['net-off']['no_different_order'])

    def test_incomplete_and_forged_studies(self):
        plan, rows = sample()
        for part in (rows[:-1], rows[1:]+rows[1:2]):
            with self.assertRaises(ValueError):
                audit.summarize(plan, part, MODEL)
        for patch in [dict(plan='changed'), dict(utility=2), dict(completed_changes=0),
                      dict(source='game'), dict(checksum='new'), dict(changes=0)]:
            altered = deepcopy(rows)
            altered[1].update(patch)
            with self.assertRaises(ValueError, msg=patch):
                audit.summarize(plan, altered, MODEL)
        for patch in [dict(target=1), dict(scores=[0]*4), dict(item='archer'),
                      dict(trained={'tick': 1}), dict(budget=[75, 34, 100, 0])]:
            altered = deepcopy(rows)
            altered[1]['orders'][0].update(patch)
            with self.assertRaises(ValueError, msg=patch):
                audit.summarize(plan, altered, MODEL)

    def test_observations_do_not_pool_stale_or_allied_targets(self):
        def unit(i, owner=3, kind='skirmisher', tick=3):
            return NS(id=i, owner=owner, kind=kind, tick=tick)
        view = NS(own=[unit(1, 1, 'crossbowman')]*22, owner=1, allies=(1, 2), age=2,
                  tick=63, hz=2, techs=(), active_players=(1, 2, 3, 4),
                  memory=[unit(4),unit(5),unit(6,tick=2),unit(7,4),unit(8,5)],
                  visible=[unit(4),unit(9,2),unit(10,2),unit(11,2)])
        target, x = p.observe(view)
        self.assertEqual((target, x), (3, [0,0,15,0,0,0,0,2,0,0,0,0]))
        view.allies = view.active_players
        self.assertEqual(p.observe(view)[1][4:8], [0]*4)

    def test_queue_success_and_interruption(self):
        intent = dict(tick=5, actor=45, item='skirmisher', blocked=[])
        queued = dict(tick=5, actor=45, item='skirmisher', event='queued')
        trained = dict(tick=57, actor=45, kind_name='skirmisher', event='trained')
        self.assertEqual(p.reconcile([dict(intent)], [queued, trained])['completed_changes'], 1)
        for state in ('interrupted', 'cancelled'):
            middle = dict(event=state, tick=7, actor=45)
            self.assertEqual(p.reconcile([dict(intent)], [queued, middle, trained])['completed_changes'], 0)
        for events in [[], [queued, queued], [dict(queued, actor=43)], [dict(queued, item='archer')]]:
            with self.assertRaises(ValueError):
                p.reconcile([dict(intent)], events)

    def test_action_tie_legal_and_cooldown(self):
        for arm in p.ARMS:
            for ok, cooling, amount in ((False, False, 35), (True, True, 35), (True, False, 34)):
                item, reasons = p.decide(arm, X, [0,0,-1,1], [75,amount], ok, cooling)
                self.assertTrue(reasons)
                self.assertEqual(item, 'archer')
            item, reasons = p.decide(arm, X, [0]*4, [75,35], True, False)
            self.assertFalse(reasons)
            self.assertEqual(item == 'skirmisher', arm == lab.RULE)

    def test_reusable_profile_and_storage(self):
        base = dict(plans={n:{} for n in ('balanced', 'boom', 'rush')})
        self.assertNotEqual(net_match.strategies(base), base)
        self.assertFalse(base['plans']['rush'])
        plan, rows = sample()
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            tag = 'league-'+lab.digest(plan)[:20]
            self.assertEqual(lab.existing(target, plan), {})
            saved = lab.save(target, tag, rows[0])
            self.assertEqual(list(lab.existing(target, plan).values()), [rows[0]])
            (target/'simulations'/saved/'result.json').write_text('{}')
            with self.assertRaises(ValueError):
                lab.existing(target, plan)

    def test_host_receipt(self):
        path = a.LOCK.with_name('ab-net-074-hosts.json')
        h = json.loads(path.read_bytes())
        roster = net_match_hosts.validate(list(h['entries'].values()), host='game')
        self.assertIn('official-extreme', roster)
        self.assertIn('immortal', h['unavailable'])
        self.assertNotIn('immortal', roster)
        for r in json.loads(a.LOCK.read_bytes())['arms'].values():
            self.assertEqual(roster[r['name']]['sha256'], r['zip_sha256'])
        with self.assertRaises(ValueError):
            net_game_hosts.hosts(None, None, build=188329)

    def test_estimated_payment_risk(self):
        options = dict(phases=[0], busy=[0], due=[0])
        lag = net_first_cost.batches([105,27,215], [192,234,144], **options)
        self.assertEqual(lag['cases'], 15)
        self.assertEqual(lag['worst_house_delay']['delta'], 12)
        safe = net_first_cost.batches([105,32,215], [192,234,144], **options)
        self.assertEqual(safe['worst_house_delay']['delta'], 0)
