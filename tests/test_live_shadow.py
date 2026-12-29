import json
from dataclasses import replace
from unittest import TestCase

from live_probe.protocol import Session
from live_probe.shadow import Menu, Observation, Shadow

MENU = Menu(71, 3, 2, (120, 160, 90, 20), 4, (1, 2), 1)
ALT = '{"choice_id":2}'


class Advisory(TestCase):
    def setUp(self):
        self.seat = Shadow(Session(1234567, 2))

    def request(self):
        return self.seat.open(MENU, game_s=15, wall_ns=99)[0]

    def test_constrained_payload_and_unchanged_local_action(self):
        ticket, payload = self.seat.open(MENU, game_s=1, wall_ns=2)
        data = json.loads(payload)
        self.assertEqual(data, {"visible": {"age": 2, "free_population": 4, "food": 120,
                                            "wood": 160, "gold": 90, "stone": 20},
                                "choices": [{"id": 1, "unit": "archer"},
                                            {"id": 2, "unit": "skirmisher"}], "default_id": 1})
        self.assertEqual(self.seat.observe(ticket, ALT, MENU, game_s=2, wall_ns=3),
                         Observation("different", 1, 2))
        self.assertEqual(self.seat.observe(ticket, ALT, MENU, game_s=2, wall_ns=3),
                         Observation("stale", 1))

    def test_busy_slot_and_foreign_returns(self):
        ticket = self.request()
        with self.assertRaisesRegex(ValueError, "outstanding"):
            self.request()
        for other in (replace(ticket), replace(ticket, session=Session(1234567, 1)),
                      replace(ticket, generation=2), replace(ticket, sequence=10), None):
            self.assertEqual(self.seat.observe(other, ALT, MENU, game_s=15, wall_ns=101),
                             Observation("stale", 1))
        self.assertIs(ticket, self.seat.current)
        self.assertEqual(self.seat.observe(ticket, ALT, MENU, game_s=16, wall_ns=105),
                         Observation("different", 1, 2))

    def test_model_cannot_inject_actions(self):
        for text in ('{"choice_id":2,"choice_id":1}', '{"choice_id":true}', '{"choice_id":2.0}',
                     '{"choice_id":NaN}', '{"choice_id":-1}', '{"choice_id":3}', '{"choice_id":"2"}',
                     '{"choice_id":1,"verb":"attack"}', '["train"]', '{}', "2", "null", ALT * 11,
                     ALT.encode(), "choose 1", '', ' {"choice_id":{}} '):
            with self.subTest(text=text):
                self.assertEqual(self.seat.observe(self.request(), text, MENU, game_s=15, wall_ns=99),
                                 Observation("invalid", 1))
        for value, expected in ((None, Observation("unavailable", 1)),
                                ('{"choice_id":0}', Observation("abstained", 1)),
                                ('{"choice_id":1}', Observation("same", 1, 1))):
            self.assertEqual(self.seat.observe(self.request(), value, MENU, game_s=15, wall_ns=99),
                             expected)

    def test_change_in_any_binding_uses_current_default(self):
        for change in (dict(age=3), dict(stock=(119, 160, 90, 20)), dict(free_population=0),
                       dict(producer=72), dict(version=4), dict(choices=(2, 1)),
                       dict(choices=(2,), default_id=2)):
            current = replace(MENU, **change)
            self.assertEqual(self.seat.observe(self.request(), ALT, current, game_s=15, wall_ns=99),
                             Observation("menu_changed", current.default_id))

    def test_expiry_exact_boundary_and_new_request(self):
        for game_s, wall_ns in ((45, 100), (15, 10**10 + 99)):
            other = Shadow(self.seat.session)
            ticket = other.open(MENU, game_s=15, wall_ns=99)[0]
            self.assertEqual(other.observe(ticket, ALT, MENU, game_s=game_s, wall_ns=wall_ns),
                             Observation("timeout", 1))
        first = self.request()
        second = self.seat.open(MENU, game_s=45, wall_ns=100)[0]
        self.assertEqual(self.seat.observe(first, ALT, MENU, game_s=45, wall_ns=102).reason, "stale")
        self.assertIs(self.seat.current, second)

    def test_clock_rollback_and_reload(self):
        old = self.request()
        with self.assertRaisesRegex(ValueError, "backwards"):
            self.seat.observe(old, ALT, MENU, game_s=14, wall_ns=100)
        self.assertIsNone(self.seat.current)
        self.seat.reload(2)
        fresh = self.seat.open(MENU, game_s=0, wall_ns=0)[0]
        self.assertEqual(self.seat.observe(old, ALT, MENU, game_s=0, wall_ns=0).reason, "stale")
        self.assertIs(self.seat.current, fresh)

    def test_empty_or_bad_alternatives(self):
        for change in (dict(choices=()), dict(choices=(1, 1)), dict(choices=[1, 2]),
                       dict(choices=(True, 2)), dict(default_id=3), dict(stock=(-1, 5, 7, 8))):
            with self.assertRaises(ValueError):
                replace(MENU, **change)
        for menu in (replace(MENU, choices=(1,)), replace(MENU, free_population=0)):
            with self.assertRaisesRegex(ValueError, "alternative"):
                self.seat.open(menu, game_s=0, wall_ns=0)
