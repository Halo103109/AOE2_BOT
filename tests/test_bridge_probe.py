import unittest

from tools import bridge_probe as p


def layout(topic):
    return {"topic": topic, "actions": [{"name": "a"}, {"name": "b"}, {"name": "c"}],
            "raw_inputs": [{"name": "value"}]}


def probes(topic):
    rows = [dict(topic=topic, x={"value": -3}, legal=["a", "b"]),
            dict(topic=topic, x={"value": 1}, legal=["b", "c", "a"])]
    return p.cases(layout(topic), rows, [0, 2])


class Tests(unittest.TestCase):
    def test_one_hot_only_when_not_selected(self):
        a, b, c = probes("E03")
        self.assertEqual([a["forced"], b["forced"], c["forced"]], [False, True, False])
        self.assertEqual(b, dict(index=0, action=1, raw=[-3], masks=[0, 1, 0], forced=True))
        self.assertEqual(c["masks"], [1, 1, 1])
        with self.assertRaises(ValueError):
            p.cases(layout("E03"), [], [])

    def test_round_robin_and_source(self):
        groups = {topic: probes(topic) for topic in p.bridge_mux.TOPICS}
        groups["naval"] = groups["naval"][:1]
        ordered = p._ordered(dict(reversed(list(groups.items()))))
        self.assertEqual([r["topic"] for r in ordered], list(groups) + list(groups)[:-1] * 2)
        src = p.render(ordered)
        self.assertEqual(src.count("xsSetGoal(12800,"), 13)
        self.assertEqual(src.count("xsSetGoal(12602,"), 13)
        for prefix in p.bridge_mux.TOPICS.values():
            self.assertEqual(src.count(prefix + "Observe();"), 1)
            self.assertEqual(src.count(prefix + "ObservationReset();"), 1)
        self.assertEqual(p.fingerprint(ordered), p.fingerprint(p._ordered(groups)))
        self.assertNotEqual(p.fingerprint(ordered), p.fingerprint(ordered[::-1]))

    def test_rejects_poisoned_probes(self):
        c = dict(probes("siege")[0], topic="siege")
        for patch in [dict(action=-1), dict(action=2), dict(action=True), dict(raw=["bad"]),
                      dict(masks=[1, 1, True]), dict(raw=[(1 << 24) + 1]), dict(raw=[1] * 49)]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                p.render([{**c, **patch}])
