"""Exercise a single network's XS observation functions with offline Goal snapshots."""
from __future__ import annotations

from collections import Counter

from tools import xs_inputs, xs_observe_vm

RAW, STAGE, EMPTY = 12800, 12701, -16777217
RESET, RUN = "abObservationReset", "abObserve"
RESULT, LEGAL = xs_inputs.RESULT_GOAL, xs_inputs.LEGAL_GOALS


def describe(model):
    desc = xs_inputs.describe(model)
    for i, row in enumerate(desc["raw_inputs"]):
        row["goal"] = RAW + i
    desc.update(reset=RESET, submit=RUN, stage_goal=STAGE, empty_raw=EMPTY,
                result_abstain=-1, result_index_base=0)
    return desc


class Bridge:
    """Use only the text of the actual adapter and the published Goal map."""

    def __init__(self, source, layout):
        self.vm = xs_observe_vm.Program(source)
        self.inputs = layout["raw_inputs"]
        self.actions = layout["actions"]
        self.xs = [row["goal"] for row in layout["features"]]
        self.ready = {**{row["goal"]: EMPTY for row in self.inputs},
                      **{row["goal"]: -1 for row in self.actions}, RESULT: -1, STAGE: 1}
        self.previous = dict.fromkeys(self.ready, 1)
        self.previous.update({RESULT: 0, STAGE: 2, 12027: 11})
        self.rows = 0
        self.counts = Counter()

    def check(self, raw, legal, values, masks, result):
        """Replay one sample with the already batched binary32 answer for its exact inputs."""
        bank = self.vm.run(RESET, self.previous)
        if bank != {**self.previous, **self.ready}:
            raise ValueError("incomplete XS reset or unrelated Goal changed")
        bank.update({r["goal"]: raw[r["name"]] for r in self.inputs})
        bank.update({r["goal"]: int(r["name"] in legal) for r in self.actions})
        expected = dict(zip(self.xs, values, strict=True))
        expected.update({row["goal"]: int(bit)
                         for row, bit in zip(self.actions, masks, strict=True)})
        # Poison the destination features so a stale value cannot accidentally pass.
        bank.update(dict.fromkeys(self.xs, EMPTY))
        count = 0

        def predict(goals):
            nonlocal count
            count += 1
            if count != 1 or goals != {**bank, **expected, STAGE: 0, RESULT: -1}:
                raise ValueError(f"wrong XS feature bank before scoring sample {self.rows}")
            return result

        out = self.vm.run(RUN, bank, predict)
        if count != 1 or out != {**bank, **expected, STAGE: 2, RESULT: result}:
            raise ValueError(f"XS action or completion flag differs on sample {self.rows}")
        if result == -1:
            if any(masks):
                raise ValueError("abstained despite a legal output")
            self.counts[None] += 1
        elif not 0 <= result < len(masks) or not masks[result]:
            raise ValueError("cannot publish an illegal action")
        else:
            self.counts[self.actions[result]["name"]] += 1
        self.previous = out
        self.rows += 1

    def faults(self):
        """Drop every input and mask separately, try poisoned frames and duplicate calls."""
        bank = self.vm.run(RESET, self.previous)
        valid = {**bank, **dict.fromkeys(self.ready, 0), RESULT: -1, STAGE: 1, LEGAL: 1}
        probes = [{STAGE: 0}, {STAGE: 2}, {LEGAL: 2}]
        if self.inputs:
            probes.append({RAW: -EMPTY})
        probes.extend({r["goal"]: EMPTY} for r in self.inputs)
        probes.extend({r["goal"]: -1} for r in self.actions)

        def reject(_):
            raise ValueError("invalid observation was scored")

        for changes in probes:
            bad = {**valid, RESULT: 0, **changes}
            if self.vm.run(RUN, bad, reject) != {**bad, RESULT: -1, STAGE: 0}:
                raise ValueError("fault did not clear the stale result")
        return len(probes)
