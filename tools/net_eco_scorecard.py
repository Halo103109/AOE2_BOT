"""Read-only verifier for published full-match economy league scorecards.

Pure Python 3.11+ standard-library helper and CLI. Recomputes published stage
summaries directly from ``league.json`` and ``league-<stage>-games.json`` via
``training.economy.league_report.summarize`` without re-running simulations or
reading local private archives.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path
import sys

from training.economy import batch, league, league_report

_PROTOCOL_FILE = "league.json"
_PROTOCOL_SCHEMA = "ab.eco.league.v1"
_LEDGER_SCHEMA = "ab.eco.matches.v1"
_SUMMARY_SCHEMA = "ab.eco.series.v1"
_SEED_COL = league_report.COLUMNS.index("seed")
_START_COL = league_report.COLUMNS.index("start")


def _read_mapping(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"missing public file: {path.name}")
    data = batch.read(path)
    if type(data) is not dict:
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def _stages(stages: object) -> tuple[str, ...]:
    if isinstance(stages, (str, bytes)) or not isinstance(stages, Iterable):
        raise ValueError("stages must be a non-empty sequence of league stage names")
    selected = tuple(stages)
    if not selected:
        raise ValueError("at least one stage is required")
    seen: set[str] = set()
    for stage in selected:
        if type(stage) is not str or stage not in league.STAGES:
            raise ValueError(f"unknown stage: {stage!r}")
        if stage in seen:
            raise ValueError(f"duplicate stage: {stage!r}")
        seen.add(stage)
    return selected


def _validate_protocol(protocol: dict[str, object]) -> bool:
    if protocol.get("schema") != _PROTOCOL_SCHEMA:
        raise ValueError("unexpected league.json schema")
    pilot = protocol.get("pilot")
    if type(pilot) is not bool:
        raise ValueError("league.json pilot flag must be a bool")
    expected_seeds = list(league.PILOT if pilot else league.SEEDS)
    if protocol.get("seeds") != expected_seeds:
        raise ValueError("league.json seeds do not match protocol")
    if "arms" in protocol and protocol["arms"] != list(league.ARMS):
        raise ValueError("league.json arms do not match protocol")
    if "settings" in protocol and protocol["settings"] != league.SETTINGS:
        raise ValueError("league.json settings do not match protocol")
    if type(protocol.get("stages")) is not list or len(protocol["stages"]) != len(league.STAGES):
        raise ValueError("league.json stages list is incomplete")
    return pilot


def run(directory: str | Path, stages: Iterable[str]) -> dict[str, object]:
    """Recompute and verify published league files in ``directory`` for ``stages``."""
    selected = _stages(stages)
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"directory does not exist: {root}")
    protocol = _read_mapping(root / _PROTOCOL_FILE)
    pilot = _validate_protocol(protocol)

    shared_starts: dict[int, str] = {}
    verified: dict[str, dict[str, object]] = {}
    total_games = 0
    for stage in selected:
        body = _read_mapping(root / f"league-{stage}-games.json")
        published = _read_mapping(root / f"league-{stage}.json")
        if body.get("schema") != _LEDGER_SCHEMA or body.get("stage") != stage:
            raise ValueError(f"invalid ledger metadata for stage {stage!r}")
        if published.get("schema") != _SUMMARY_SCHEMA or published.get("stage") != stage:
            raise ValueError(f"invalid summary metadata for stage {stage!r}")
        games = body.get("games")
        if type(games) is not list or any(type(r) is not list or len(r) != len(league_report.COLUMNS) for r in games):
            raise ValueError(f"malformed ledger games for stage {stage!r}")
        try:
            recomputed = league_report.summarize(body, protocol)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"malformed ledger for stage {stage!r}") from exc
        if published.get("ledger") != recomputed["ledger"]:
            raise ValueError(f"ledger digest mismatch for stage {stage!r}")
        if batch.digest(published) != batch.digest(recomputed):
            raise ValueError(f"published summary mismatch for stage {stage!r}")

        for row in games:
            seed, start = row[_SEED_COL], row[_START_COL]
            if type(start) is not str or not start.strip():
                raise ValueError(f"invalid start checksum for seed {seed} in stage {stage!r}")
            if shared_starts.setdefault(seed, start) != start:
                raise ValueError(f"opening start mismatch for seed {seed} across stages")

        count = int(recomputed["n"])
        total_games += count
        verified[stage] = {
            "games": count,
            "ledger": recomputed["ledger"],
            "summary": batch.digest(recomputed),
        }

    return {
        "protocol": batch.digest(protocol),
        "pilot": pilot,
        "seeds": len(shared_starts),
        "opening_digest": batch.digest(shared_starts),
        "games": total_games,
        "stages": verified,
    }


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="public league output directory")
    parser.add_argument("stages", nargs="+", choices=league.STAGES)
    args = parser.parse_args(argv)
    try:
        result = run(args.directory, args.stages)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parts = " ".join(f"{name}={info['games']}" for name, info in result["stages"].items())
    print(f"ok {parts} total={result['games']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
