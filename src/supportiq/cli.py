"""Command-line interface."""

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from supportiq.data.prepare import prepare
from supportiq.data.reader import InputError, read_complaints
from supportiq.data.report import build_quality_report
from supportiq.data.split import SplitError

EXIT_OK = 0
EXIT_INPUT_ERROR = 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="supportiq")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="validate a complaint CSV and print a JSON quality report"
    )
    prepare_command = commands.add_parser(
        "prepare", help="create the train, validation and test files and a manifest"
    )
    inspect.add_argument(
        "--input", type=Path, required=True, help="path to a CSV or ZIP file"
    )
    prepare_command.add_argument(
        "--input", type=Path, required=True, nargs="+", help="CSV or ZIP files"
    )
    for command in (inspect, prepare_command):
        command.add_argument("--member", help="CSV to read if the ZIP contains several")
    prepare_command.add_argument("--output", type=Path, default=Path("data/processed"))
    prepare_command.add_argument(
        "--source", required=True, help="where the file came from, including filters"
    )
    prepare_command.add_argument(
        "--retrieved-on",
        required=True,
        type=lambda value: date.fromisoformat(value).isoformat(),
        metavar="YYYY-MM-DD",
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "inspect":
            report = build_quality_report(read_complaints(args.input, args.member))
        else:
            report = prepare(
                args.input,
                args.output,
                source=args.source,
                retrieved_on=args.retrieved_on,
                member=args.member,
            )
    except (InputError, SplitError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(json.dumps(report, indent=2))
    return EXIT_OK
