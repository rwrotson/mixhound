import argparse
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Sequence
from uuid import UUID

from mixhound.config import load_settings
from mixhound.infrastructure.storage.trace_reader import TraceReader, archive_error


def _line(value: object) -> None:
    sys.stdout.write(f"{value}\n")


def _show(reader: TraceReader, run_id: UUID, match: str, *, jsonl: bool) -> int:
    run = reader.run(run_id)
    if run is None:
        _line("Unknown run")
        return 1
    header = json.dumps({"schema_version": 1, "run": run}, ensure_ascii=False)
    _line(header if jsonl else f"# Run {run_id}\n\n```json\n{header}\n```")
    for event in reader.events(run_id):
        body = json.dumps(event, ensure_ascii=False)
        if match.casefold() in body.casefold():
            if jsonl:
                _line(body)
            else:
                # Indented code blocks keep arbitrary model text inside the report.
                _line(f"\n## {event['seq']} · {event['kind']}\n\n    {body}")
    return 0


def _comparison(reader: TraceReader, run_id: UUID) -> tuple[dict[str, object], Counter[str]]:
    run = reader.run(run_id)
    if run is None:
        raise ValueError(f"Unknown run {run_id}")
    kinds: Counter[str] = Counter()
    timeline, requests, outcomes = [], [], []
    for event in reader.events(run_id):
        kind = str(event["kind"])
        kinds[kind] += 1
        if kind in {"stage.start", "stage.end", "run.error", "model.fallback"}:
            timeline.append(event)
        elif kind in {"model.start", "model.input", "model.response", "model.end"}:
            requests.append(event)
        elif kind in {"run.output", "candidate.publication"}:
            outcomes.append(event["data"])
    return {
        "run": run,
        "event_counts": kinds,
        "timeline": timeline,
        "request_contexts": requests,
        "outcomes": outcomes,
    }, kinds


def _compare(reader: TraceReader, first: UUID, second: UUID) -> None:
    before, first_counts = _comparison(reader, first)
    after, second_counts = _comparison(reader, second)
    delta = {
        kind: second_counts[kind] - first_counts[kind]
        for kind in sorted(first_counts.keys() | second_counts.keys())
        if first_counts[kind] != second_counts[kind]
    }
    _line(
        json.dumps(
            {"before": before, "after": after, "event_count_delta": delta},
            ensure_ascii=False,
            indent=2,
        )
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mixhound-trace")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    for name in ("status", "model", "release", "since", "until"):
        listing.add_argument(f"--{name}")
    for name in ("show", "export", "compare", "pin", "unpin"):
        cmd = commands.add_parser(name)
        cmd.add_argument("run_id", type=UUID)
        if name in {"show", "export"}:
            cmd.add_argument("--match", default="", help="Filter by step, operation or candidate")
            cmd.add_argument(
                "--format",
                choices=("markdown", "jsonl"),
                default="jsonl" if name == "export" else "markdown",
            )
        if name == "compare":
            cmd.add_argument("other_run_id", type=UUID)
    return parser


def _list(reader: TraceReader, args: argparse.Namespace) -> None:
    for run in reader.runs():
        if any(
            getattr(args, key) and run.get(key) != getattr(args, key)
            for key in ("status", "model", "release")
        ):
            continue
        start = str(run["started"])
        if (args.since and start < args.since) or (args.until and start > args.until):
            continue
        _line(json.dumps(run, ensure_ascii=False))


def trace_cli(argv: Sequence[str] | None = None) -> int:
    """Inspect, compare, export and retain discovery traces."""
    args = _parser().parse_args(argv)
    reader = TraceReader(load_settings().data_dir)
    try:
        if args.command == "list":
            _list(reader, args)
        elif args.command in {"pin", "unpin"}:
            if not reader.pin(args.run_id, args.command == "pin"):
                _line("Trace unavailable")
                return 1
        elif args.command == "compare":
            _compare(reader, args.run_id, args.other_run_id)
        else:
            return _show(reader, args.run_id, args.match, jsonl=args.format == "jsonl")
    except sqlite3.Error as error:
        _line(archive_error(error))
        return 1
    except ValueError as error:
        _line(error)
        return 1
    return 0
