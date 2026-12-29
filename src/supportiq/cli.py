"""Command-line interface."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from supportiq.data.reader import InputError, read_complaints
from supportiq.data.report import build_quality_report

EXIT_OK = 0
EXIT_INPUT_ERROR = 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="supportiq")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser(
        "inspect", help="validate a complaint CSV and print a JSON quality report"
    )
    inspect.add_argument("--input", type=Path, required=True, help="path to a CSV file")
    args = parser.parse_args(argv)

    try:
        report = build_quality_report(read_complaints(args.input))
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(json.dumps(report, indent=2))
    return EXIT_OK
