"""Compare fixed Rehoboam/official queue windows, retaining the expected old stop."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_development_check as windows


RECEIPT = windows.RECEIPT.with_name("host-queue.json")
KEY = "rehoboam-official"
SCHEMA = "ab.host.feudal-queue.v1"


def extract(packet, *, previous):
    samples = packet.get("samples", {})
    if packet != windows.packet(samples) or set(samples) != {KEY}:
        raise ValueError("expected exactly one intact Rehoboam window")
    r = samples[KEY]
    if (r["hz"] != 2 or r["seconds"] != windows.WINDOW or r["training_eligible"] is not False
            or r["status"] != "running" or r["seed"] != 11 or r["manual_empty"]
            or sorted(r["seats"]) != ["1", "2"]):
        raise ValueError("unexpected window configuration")
    tick, error = windows.STOPS[KEY]
    if previous:
        message = r["failure"]
        if (r["tick"] != tick or r["finished_window"] is not False
                or not isinstance(message, str) or not message.startswith(f"seat 1, tick {tick}: ")
                or not message.endswith(error)):
            raise ValueError("expected historical interruption at field 70")
    elif (r["failure"] is not None or r["finished_window"] is not True
          or r["tick"] != windows.WINDOW*r["hz"]):
        raise ValueError("incomplete later window")

    seats = {}
    for k, sample in enumerate(windows.CASES[KEY].scripts, 1):
        data = r["seats"][str(k)]
        timing, events = data["timing"], data["events"]
        food = timing["first_500_food"]
        request = events["research/feudal"]-1
        front = timing["feudal_front"]
        end = events["reached_age/2"]
        ahead = timing["feudal_ahead"]
        if (data["sample"] != sample or not 0 <= food <= request < front < end <= r["tick"]
                or not 0 <= ahead < timing["max_tc_queue"] <= 5
                or timing["readings"] != r["tick"]//r["hz"]):
            raise ValueError("inconsistent age or queue observations")
        # With no job ahead, the first queue observation follows the start
        # by one tick. Otherwise the old job ends at the observed boundary.
        start = front if ahead else request
        seats[sample] = dict(script=data["host"]["script"], food=food, request=request, ahead=ahead,
                             first_front=front, wait=start-request, duration=end-start, reached=end,
                             max_queue=timing["max_tc_queue"])
    return dict(input_digest=r["input_digest"], raw_digest=packet["samples_sha256"],
                control=r["control"], seats=seats, tick=r["tick"], failure=r["failure"],
                finished_window=r["finished_window"])


def compare(old, new):
    a, b = extract(old, previous=True), extract(new, previous=False)
    if (a["input_digest"] != b["input_digest"] or a["control"] != b["control"]
            or any(a["seats"][s]["script"] != b["seats"][s]["script"] for s in a["seats"])):
        raise ValueError("host inputs, scripts, map or food are different")
    return dict(schema=SCHEMA, training_eligible=False, hz=2, key=KEY, previous=a, later=b)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = compare(json.loads(args.previous.read_bytes()), json.loads(args.later.read_bytes()))
    if args.check:
        if result != json.loads(RECEIPT.read_bytes()):
            raise ValueError("queue observations differ from the archived pair")
        print("Verified matched queue windows including one historical stop")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
