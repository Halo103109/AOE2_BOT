"""Summarize continuous windows separately from isolated passenger scenarios."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

from tools import host_exit_check as cases, host_window_check as windows


RECEIPT = cases.RECEIPT.with_name("host-exit-windows.json")
KEY = "k-official"
ENGINE = dict(zip(cases.MODES, (
    "b615b9ece3586c8540e2e9c3e651b0dbf70dbedd",
    "4644361cd06eae30d69bf023d47b3ebe58848473",
    "1e5b54e89b1be787703e8c1cdd5b3e9fc6738e26",
    "49579a749abd5f32860671998e6288914c436e04",
), strict=True))
BASE = "f8629e8f16b5253e5d3e59c3b011990b1cb4a1b6b5ff3c115f2270789faf9800"
SEPARATE = "b54988e9f16c367596abbbf229ba5af62800044b2510569a16e1c2f0ba6650a3"


def summarize(mode, packet):
    raw = packet.get("samples", {})
    if set(raw) != {KEY} or packet != windows.source.packet(raw):
        raise ValueError("expected a single intact K vs official window")
    run = raw[KEY]
    summary = windows.compact(KEY, run)
    wanted = SEPARATE if mode in ("separate", "resume") else BASE
    if summary["input_digest"] != wanted:
        raise ValueError("unmatched rally configuration")
    summary["engine"] = ENGINE[mode]
    if {k: s["script"] for k, s in summary["seats"].items()} != cases.sites.programs():
        raise ValueError("different PER scripts")
    for k, s in summary["seats"].items():
        host = run["seats"][k]["host"]
        s["delivered"] = host["delivered"]
        s["building_orders"] = {op: host["accepted"].get(op, 0)
                                for op in ("rally", "board", "unload", "return_work")}
        if s["building_orders"]["board"] < s["shelter"]["boarded"]:
            raise ValueError("boarding without orders")
    return summary


def build(paths):
    return dict(schema="ab.host.exit-windows.v1", key=KEY, training_eligible=False,
                finished_game=False, seconds=windows.source.WINDOW, hz=2, seed=11,
                runs={m: summarize(m, json.loads(p.read_bytes()))
                      for m, p in zip(cases.MODES, paths, strict=True)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=4, help="in order of filter, rally and resume changes")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = build(args.runs)
    if args.check:
        if out != json.loads(RECEIPT.read_bytes()):
            raise ValueError("changed window comparison")
        print("Verified", windows.digest(out))
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
