import unittest

from tools import bridge_mux, xs_local, xs_observe
from training.apprentice import student

# Synthetic toy networks only: no real model, weights or digests are used here.
FEATURES = ["hp", "missing_foe_dist_ct", "foe_dist_ct", "can_attack"]
ACTIONS = ["attack", "keep"]


def toy(seed, features=FEATURES, actions=ACTIONS):
    f, a = len(features), len(actions)
    return dict(schema=student.SCHEMA, topic="toy", features=list(features), actions=list(actions),
                mean=[seed / 4] * f, scale=[1.0 + seed] * f,
                w1=[[0.5 * (j + seed) for j in range(f)], [-0.25] * f], b1=[0.0, seed / 8],
                w2=[[float(a - k), 0.5] for k in range(a)], b2=[0.5, -0.25][:a] + [0.0] * (a - 2))


def source(model):
    return (xs_local.render(model) + xs_observe.render(model)).encode("ascii")


def sources():
    return {t: source(toy(i + 1)) for i, t in enumerate(bridge_mux.TOPICS)}


def edit(blob, old, new, count=1):
    assert blob.count(old.encode()) >= count, old
    return blob.replace(old.encode(), new.encode(), count)


class MergeSplitTests(unittest.TestCase):
    def test_round_trip_is_byte_identical_and_order_free(self):
        src = sources()
        blob = bridge_mux.merge(src)
        self.assertEqual(bridge_mux.merge(dict(reversed(list(src.items())))), blob)
        self.assertTrue(blob.isascii() and b"\r" not in blob and blob.endswith(b"}\n"))
        self.assertEqual(bridge_mux.split(blob), src)
        self.assertEqual(list(bridge_mux.split(blob)), list(bridge_mux.TOPICS))
        marks = [blob.index(bridge_mux.MARK.format(t).encode()) for t in bridge_mux.TOPICS]
        self.assertEqual(marks, sorted(marks))

    def test_names_are_prefixed_and_goals_shared(self):
        blob = bridge_mux.merge(sources()).decode("ascii")
        for prefix in ("abE03", "abE04", "abCavalry", "abSiege", "abNaval"):
            self.assertEqual(blob.count(f"void {prefix}Predict() {{"), 1)
            self.assertEqual(blob.count(f"        {prefix}Predict();"), 1)
            self.assertEqual(blob.count(f"void {prefix}ObservationReset() {{"), 1)
            self.assertEqual(blob.count(f"void {prefix}Observe() {{"), 1)
        for bare in ("abPredict(", "abObservationReset(", "abObserve("):
            self.assertNotIn(bare, blob)
        self.assertEqual(blob.count("xsSetGoal(12700, best);"), 5)

    def test_rejects_bad_topic_sets_and_types(self):
        src = sources()
        for bad in ({k: v for k, v in src.items() if k != "naval"}, {**src, "E05": src["E03"]},
                    {**{k.lower(): v for k, v in src.items()}}, list(src.values())):
            with self.assertRaises(ValueError):
                bridge_mux.merge(bad)
        with self.assertRaises(TypeError):
            bridge_mux.merge({**src, "siege": src["siege"].decode()})
        with self.assertRaises(ValueError):
            bridge_mux.merge({**src, "E04": src["E03"]})  # duplicate source

    def test_rejects_nonstandard_injected_or_mismatched_sources(self):
        good = sources()["E03"]
        other = source(toy(9, features=FEATURES[:3]))
        bad = {
            "crlf": good.replace(b"\n", b"\r\n"),
            "non-ascii": edit(good, "offline", "off\xe9line"),
            "no final LF": good[:-1],
            "float literal": edit(good, "float s0 = 0.5;", "float s0 = 0.50;"),
            "injected call": edit(good, "    xsSetGoal(12701, 1);\n", "    xsSetGoal(12701, 1);\n    xsChatData(\"x\");\n"),
            "unknown syntax": edit(good, "    int ok = 1;\n", "    int ok = 1;\n    ok = 1 + 1;\n"),
            "extra function": good + b"void abExtra() {\n}\n",
            "repeated adapter": good + good[good.index(b"void abObservationReset"):],
            "prefixed already": good.replace(b"abPredict", b"abE03Predict"),
            "no predict call": edit(good, "        abPredict();\n", ""),
            "goal out of range": edit(good, "xsSetGoal(12701, 1);", "xsSetGoal(1, 1);"),
            "mismatched adapter": good[:good.index(b"void abObservationReset")]
            + other[other.index(b"void abObservationReset"):],
        }
        for why, blob in bad.items():
            with self.subTest(why), self.assertRaises(ValueError):
                bridge_mux.merge({**sources(), "E03": blob})

    def test_split_rejects_tampered_blobs(self):
        blob = bridge_mux.merge(sources())
        text = blob.decode("ascii")
        e04, cav = (text.index(bridge_mux.MARK.format(t)) for t in ("E04", "cavalry"))
        bad = {
            "header": blob[blob.index(b"\n") + 1:],
            "swapped sections": (text[:e04] + text[cav:text.index(bridge_mux.MARK.format("siege"))]
                                 + text[e04:cav] + text[text.index(bridge_mux.MARK.format("siege")):]).encode(),
            "wrong prefix": edit(blob, "abE04Predict", "abE03Predict", 2),
            "bare name": edit(blob, "abSiegeObserve()", "abObserve()"),
            "trailing text": blob + b"// tail\n",
            "blank line": edit(blob, "// ab-core.mux topic E04\n", "\n// ab-core.mux topic E04\n"),
            "crlf": blob.replace(b"\n", b"\r\n"),
        }
        for why, tampered in bad.items():
            with self.subTest(why), self.assertRaises(ValueError):
                bridge_mux.split(tampered)
        with self.assertRaises(TypeError):
            bridge_mux.split(text)


if __name__ == "__main__":
    unittest.main()
