"""Offline tests for tools.bridge_orders with synthetic requests only (no game, no sim)."""
from __future__ import annotations

import ast
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import unittest

from tools.bridge_orders import DEFER, POINT, TOPICS, Arbiter, Request

ROOT = Path(__file__).resolve().parents[1]
ENEMY = 40  # visible enemy object id
MAP = {"keep": -1, "guard": -1, "withdraw": -1, "attack_threat": ENEMY, "attack_economy": 0}


def req(owner=1, actor=7, topic="cavalry", seq=1, tick=10, action="attack_threat", target=ENEMY):
    return Request(owner, actor, topic, seq, tick, action, target)


def run(arb, request, now=10, visible=None, **kw):
    kw.setdefault("owner", request.owner)
    kw.setdefault("actor", request.actor)
    return arb.decide(request, now=now, visible=MAP if visible is None else visible, **kw)


def _constant(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} missing in {path}")


class VocabularyTest(unittest.TestCase):
    def test_topics_follow_tracked_sources_without_importing_sim(self):
        self.assertEqual(set(TOPICS), {"E03", "E04", "cavalry", "siege", "naval"})
        arms = set(_constant("training/apprentice/camp_score.py", "ARMS"))
        self.assertEqual(TOPICS["E03"], arms)
        self.assertEqual(TOPICS["E04"], arms)
        groups = _constant("training/apprentice/intents.py", "_MOBILE_GROUPS")
        base = {_constant("training/apprentice/intents.py", n) for n in ("KEEP", "GUARD", "WITHDRAW")}
        intents = (ROOT / "training/apprentice/intents.py").read_text(encoding="utf-8")
        doctrine = (ROOT / "training/apprentice/doctrine.py").read_text(encoding="utf-8")
        for topic in ("cavalry", "siege", "naval"):
            self.assertLessEqual(base | {f"attack_{g}" for g in groups}, TOPICS[topic])
            for action in TOPICS[topic] - base:
                self.assertTrue(f'"{action}"' in intents or f'"{action}"' in doctrine
                                or action.startswith("attack_") and action[7:] in groups, action)
        self.assertEqual(TOPICS["cavalry"] - TOPICS["siege"], {"attack_second_worker"})
        self.assertEqual(TOPICS["naval"] - TOPICS["siege"], {"flank"})
        doc = (ROOT / "docs/xs-neural-study.md").read_text(encoding="utf-8")
        self.assertTrue(all(f"| {t}" in doc or f"{t}-" in doc for t in TOPICS))
        # Every action the five exported networks chose on archived rows is supported.
        study = json.loads((ROOT / "experiments/teachers/ab-xs-networks-062.json").read_text("utf-8"))
        for topic, net in study["networks"].items():
            chosen = set().union(*(split["choices"] for split in net["splits"].values()))
            self.assertLessEqual(chosen, TOPICS[topic], topic)
            self.assertGreaterEqual(len(TOPICS[topic]), net["actions"], topic)
        self.assertEqual(DEFER, {"keep", "none", "guard", "delayed"})
        self.assertLessEqual(POINT, TOPICS["naval"])

    def test_request_is_frozen_and_bad_config_raises(self):
        with self.assertRaises(FrozenInstanceError):
            req().seq = 2
        for bad in ((-1, 15), (3, -1), (True, 15), (3, 1.5)):
            with self.assertRaises(ValueError):
                Arbiter(*bad)
        with self.assertRaises(TypeError):
            Arbiter().revoke(1, 7, "2")


class DecideTest(unittest.TestCase):
    def setUp(self):
        self.arb = Arbiter()

    def test_shadow_is_default_and_takes_no_cooldown(self):
        self.assertEqual(run(self.arb, req(seq=1)), "shadow")
        self.assertEqual(run(self.arb, req(seq=2), shadow=False), "issue")
        self.assertEqual(run(self.arb, req(seq=3, tick=11), now=11, shadow=False), "cooldown")

    def test_issue_cooldown_is_shared_across_topics_and_rejects_do_not_count(self):
        self.assertEqual(run(self.arb, req(seq=1, target=99), shadow=False), "drift")
        self.assertEqual(run(self.arb, req(seq=2), shadow=False), "issue")
        siege = req(topic="siege", seq=3, tick=24, action="attack_economy", target=0)
        self.assertEqual(run(self.arb, siege, now=24, shadow=False), "cooldown")
        self.assertEqual(run(self.arb, replace(siege, seq=4, tick=25),
                             now=25, shadow=False), "issue")

    def test_sequence_is_consumed_once_and_must_increase(self):
        self.assertEqual(run(self.arb, req(seq=5)), "shadow")
        self.assertEqual(run(self.arb, req(seq=5)), "replay")
        self.assertEqual(run(self.arb, req(seq=4)), "replay")
        self.assertEqual(run(self.arb, req(seq=6, tick=1), now=10), "expired")
        self.assertEqual(run(self.arb, req(seq=6)), "replay")  # expired seq is still burnt
        self.assertEqual(run(self.arb, req(seq=7), blocked=True), "native")
        self.assertEqual(run(self.arb, req(seq=7)), "replay")
        self.assertEqual(run(self.arb, req(seq=8, target=1)), "drift")
        self.assertEqual(run(self.arb, req(seq=8)), "replay")

    def test_ttl_boundary(self):
        self.assertEqual(run(self.arb, req(seq=1, tick=10), now=13), "shadow")
        self.assertEqual(run(self.arb, req(seq=2, tick=10), now=14), "expired")
        zero = Arbiter(ttl=0, cooldown=0)
        self.assertEqual(run(zero, req(seq=1, tick=10), now=10, shadow=False), "issue")
        self.assertEqual(run(zero, req(seq=2, tick=10), now=11), "expired")
        self.assertEqual(run(zero, req(seq=3, tick=11), now=11, shadow=False), "issue")

    def test_clock_cannot_run_backwards_or_ahead_of_request(self):
        self.assertEqual(run(self.arb, req(seq=1, tick=20), now=20), "shadow")
        self.assertEqual(run(self.arb, req(seq=2, tick=19), now=19), "clock")
        self.assertEqual(run(self.arb, req(seq=3, tick=21), now=20), "clock")
        self.assertEqual(run(self.arb, req(seq=2, tick=20), now=20), "shadow")  # seq 2 unspent

    def test_ownership_and_actor_binding(self):
        self.assertEqual(run(self.arb, req(owner=2, seq=1), owner=1), "owner")
        self.assertEqual(run(self.arb, req(actor=8, seq=1), actor=7), "actor")
        # A forged request does not burn the real owner's sequence.
        self.assertEqual(run(self.arb, req(seq=1)), "shadow")

    def test_revoke_cancels_pending_requests_only(self):
        self.arb.revoke(1, 7, 3)
        self.assertEqual(run(self.arb, req(seq=2)), "replay")
        self.assertEqual(run(self.arb, req(seq=3)), "replay")
        self.assertEqual(run(self.arb, req(seq=4)), "shadow")
        self.arb.revoke(1, 7, 1)  # cannot lower the watermark
        self.assertEqual(run(self.arb, req(seq=2)), "replay")
        self.arb.revoke(2, 7, 9)  # another seat's revoke leaves this pair alone
        self.assertEqual(run(self.arb, req(seq=5)), "shadow")

    def test_native_protection_precedes_defer_and_cooldown(self):
        self.assertEqual(run(self.arb, req(seq=1, action="keep", target=-1), blocked=True), "native")
        self.assertEqual(run(self.arb, req(seq=2), shadow=False), "issue")
        self.assertEqual(run(self.arb, req(seq=3), blocked=True, shadow=False), "native")

    def test_defer_actions_hand_back_to_base(self):
        for i, (topic, action) in enumerate((("E03", "none"), ("E04", "delayed"),
                                             ("siege", "keep"), ("naval", "guard")), 1):
            self.assertEqual(run(self.arb, req(topic=topic, seq=i, action=action, target=-1),
                                 visible={}, shadow=False), "defer")
        self.assertEqual(run(self.arb, req(topic="E03", seq=9, action="immediate", target=-1),
                             visible={"immediate": -1}, shadow=False), "target")

    def test_topic_and_action_vocabulary(self):
        self.assertEqual(run(self.arb, req(topic="archery", seq=1)), "topic")
        self.assertEqual(run(self.arb, req(topic="siege", seq=1, action="flank", target=-1)), "action")
        self.assertEqual(run(self.arb, req(topic="E03", seq=1)), "action")
        self.assertEqual(run(self.arb, req(topic="naval", seq=1, action="flank", target=-1),
                             visible={"flank": -1}), "shadow")

    def test_target_must_match_current_legal_map(self):
        self.assertEqual(run(self.arb, req(seq=1, action="attack_building", target=5)), "hidden")
        self.assertEqual(run(self.arb, req(seq=2, target=-1)), "target")
        self.assertEqual(run(self.arb, req(seq=3, target=-2)), "target")
        self.assertEqual(run(self.arb, req(seq=4, target=41)), "drift")
        self.assertEqual(run(self.arb, req(seq=5, action="attack_economy", target=0)), "shadow")
        self.assertEqual(run(self.arb, req(seq=6, action="withdraw", target=-1)), "shadow")
        self.assertEqual(run(self.arb, req(seq=7, action="withdraw", target=3)), "drift")

    def test_target_drift_between_decision_and_arbitration(self):
        first = dict(MAP, attack_threat=ENEMY)
        self.assertEqual(run(self.arb, req(seq=1), visible=first), "shadow")
        moved = dict(MAP, attack_threat=55)  # nearest threat changed after the model ran
        self.assertEqual(run(self.arb, req(seq=2, tick=11), now=11, visible=moved), "drift")
        gone = {k: v for k, v in MAP.items() if k != "attack_threat"}
        self.assertEqual(run(self.arb, req(seq=3, tick=11), now=11, visible=gone), "hidden")

    def test_self_and_ally_safety(self):
        own = dict(MAP, attack_threat=7)  # a buggy base map pointing at the unit itself
        self.assertEqual(run(self.arb, req(seq=1, target=7), visible=own, shadow=False), "self")
        ally_unit = 12  # menu never lists allies, so an ally id cannot match the map
        self.assertEqual(run(self.arb, req(seq=2, target=ally_unit), shadow=False), "drift")
        # An ally seat cannot drive or replay-block this seat's unit.
        self.assertEqual(run(self.arb, req(owner=2, seq=50), owner=1, shadow=False), "owner")
        self.assertEqual(run(self.arb, req(seq=3), shadow=False), "issue")

    def test_concurrent_pairs_are_isolated(self):
        arb = Arbiter(ttl=3, cooldown=15)
        pairs = [(o, a) for o in (1, 2, 3, 4, 5, 6, 7, 8) for a in (7, 8)]  # any seat count
        for o, a in pairs:
            self.assertEqual(run(arb, req(owner=o, actor=a, seq=1), shadow=False), "issue")
        for o, a in pairs:
            self.assertEqual(run(arb, req(owner=o, actor=a, seq=1)), "replay")
            self.assertEqual(run(arb, req(owner=o, actor=a, seq=2), shadow=False), "cooldown")
        # Two humans and one AI, or same actor number under another owner: still independent.
        self.assertEqual(run(arb, req(owner=9, actor=7, seq=1), shadow=False), "issue")
        self.assertEqual(run(arb, req(owner=1, actor=9, seq=1, topic="naval", action="withdraw",
                                      target=-1), shadow=False), "issue")

    def test_invalid_inputs(self):
        self.assertEqual(self.arb.decide(object(), now=1, owner=1, actor=7, visible={}), "invalid")
        self.assertEqual(run(self.arb, req(seq=True)), "invalid")
        self.assertEqual(run(self.arb, req(), visible={"attack_threat": "40"}), "invalid")
        self.assertEqual(run(self.arb, req(), blocked=1), "invalid")
        self.assertEqual(self.arb.decide(req(), now=10.0, owner=1, actor=7, visible=MAP), "invalid")
        self.assertEqual(run(self.arb, req()), "shadow")  # nothing was consumed above


if __name__ == "__main__":
    unittest.main()
