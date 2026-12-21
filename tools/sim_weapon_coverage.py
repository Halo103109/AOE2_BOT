"""Count weapon and area-damage coverage gaps in a compiled catalog. Read-only; never imports sim."""
import argparse
from collections import Counter
import json
from pathlib import Path

STREAM_NOTES = {"continuous_stream_as_one_aimed_projectile", "fire_stream_as_one_aimed_projectile"}


def rounded(value):
    return None if value is None else round(value, 6)


def summarize(cache: dict, rules: dict, lookup: dict) -> dict:
    """Return aggregate counts only: no per-unit rows and no raw statistics.

    Links rules['types'][name] -> lookup['types'][name]['form_id'] -> cache['units'][str(form_id)].
    An unknown source attack delay (None) is never counted as a verified windup.
    """
    units, details = cache["units"], lookup["types"]
    reloads = set()
    counts = Counter()
    delays = Counter(nonzero=0, explicit_zero=0, unknown=0)
    for name, row in sorted(rules["types"].items()):
        if not row.get("attack", 0) > 0:
            continue
        counts["attacking_types"] += 1
        reloads.add(row.get("reload"))
        form_id = details.get(name, {}).get("form_id")
        source = units.get(str(form_id)) if form_id is not None else None
        if source is None or source.get("id") != form_id:
            counts["unlinked_types"] += 1
            continue
        if row.get("reload") != rounded(source.get("reload_s")):
            counts["reload_mismatches"] += 1
        delay = source.get("attack_delay_s")
        if delay is None:
            delays["unknown"] += 1
            continue
        delays["nonzero" if delay else "explicit_zero"] += 1
        counts["windup_verified" if row.get("windup") == rounded(delay) else "windup_mismatches"] += 1
    notes = [set(item.get("notes", ())) for item in details.values()]
    return dict(
        attacking_types=counts["attacking_types"],
        unlinked_types=counts["unlinked_types"],
        distinct_reloads=len(reloads),
        reload_mismatches=counts["reload_mismatches"],
        attack_delay=dict(delays),
        windup_verified=counts["windup_verified"],
        windup_mismatches=counts["windup_mismatches"],
        splash_omitted=sum("splash_omitted" in n for n in notes),
        continuous_stream_approximations=sum(bool(n & STREAM_NOTES) for n in notes),
        excluded_units=dict(sorted(Counter(lookup.get("excluded_units", {}).values()).items())),
    )


def read(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--cache", "--rules", "--lookup"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = summarize(read(args.cache), read(args.rules), read(args.lookup))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
