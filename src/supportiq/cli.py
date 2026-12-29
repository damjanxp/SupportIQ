"""Command-line interface."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from supportiq.data.prepare import prepare
from supportiq.data.reader import InputError, read_complaints
from supportiq.data.report import build_quality_report
from supportiq.errors import SupportIQError

EXIT_OK = 0
EXIT_INPUT_ERROR = 2

PROCESSED = Path("data/processed")


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    run: Callable[[argparse.Namespace], None] = args.run
    try:
        run(args)
    except SupportIQError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    return EXIT_OK


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="supportiq")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser(
        "inspect", help="validate a complaint CSV and print a JSON quality report"
    )
    command.set_defaults(run=_inspect)
    command.add_argument(
        "--input", type=Path, required=True, help="path to a CSV or ZIP file"
    )
    command.add_argument("--member", help="CSV to read if the ZIP contains several")

    command = commands.add_parser(
        "prepare", help="create the train, validation and test files and a manifest"
    )
    command.set_defaults(run=_prepare)
    command.add_argument(
        "--input", type=Path, required=True, nargs="+", help="CSV or ZIP files"
    )
    command.add_argument("--member", help="CSV to read if a ZIP contains several")
    command.add_argument("--output", type=Path, default=PROCESSED)
    command.add_argument(
        "--source", required=True, help="where the files came from, including filters"
    )
    command.add_argument(
        "--retrieved-on",
        required=True,
        type=lambda value: date.fromisoformat(value).isoformat(),
        metavar="YYYY-MM-DD",
    )

    command = commands.add_parser("eda", help="write a report on the training partition")
    command.set_defaults(run=_eda)
    command.add_argument("--data", type=Path, default=PROCESSED)
    command.add_argument("--output", type=Path, default=Path("reports/eda"))

    command = commands.add_parser(
        "train-baselines", help="train M0 and M1 and evaluate them on validation"
    )
    command.set_defaults(run=_train_baselines)
    _add_training_arguments(command)

    command = commands.add_parser(
        "download-encoder", help="download the pinned MiniLM weights (91 MB)"
    )
    command.set_defaults(run=_download_encoder)

    command = commands.add_parser(
        "train-semantic", help="train M2 and M3 and evaluate them on validation"
    )
    command.set_defaults(run=_train_semantic)
    _add_training_arguments(command)
    command.add_argument("--cache", type=Path, default=Path("data/cache"))

    command = commands.add_parser("predict", help="rank the products for one complaint")
    command.set_defaults(run=_predict)
    command.add_argument("--bundle", type=Path, required=True, help="bundle directory")
    command.add_argument("--text", required=True)
    return parser


def _add_training_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--data", type=Path, default=PROCESSED)
    command.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    command.add_argument("--reports", type=Path, default=Path("reports/runs"))


def _inspect(args: argparse.Namespace) -> None:
    _print_json(build_quality_report(read_complaints(args.input, args.member)))


def _prepare(args: argparse.Namespace) -> None:
    _print_json(
        prepare(
            args.input,
            args.output,
            source=args.source,
            retrieved_on=args.retrieved_on,
            member=args.member,
        )
    )


# The ML libraries are slow to import, so only the commands that need them load them.


def _eda(args: argparse.Namespace) -> None:
    from supportiq.ml.eda import write_eda_report

    print(write_eda_report(args.data, args.output))


def _train_baselines(args: argparse.Namespace) -> None:
    from supportiq.ml.train import train_baselines

    _print_runs(train_baselines(args.data, args.artifacts, args.reports))


def _download_encoder(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import download_minilm

    print(download_minilm())


def _train_semantic(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import MiniLMEncoder
    from supportiq.ml.train import train_semantic

    _print_runs(
        train_semantic(
            args.data, args.artifacts, args.reports, args.cache, MiniLMEncoder()
        )
    )


def _print_runs(reports: Sequence[dict[str, Any]]) -> None:
    headline = ("macro_f1", "weighted_f1", "accuracy", "top_3_accuracy")
    for report in reports:
        print(f"{report['run_id']} on validation, fitted in {report['fit_seconds']} s")
        for key in ("metrics", "metrics_without_templates"):
            metrics = report[key]
            values = "  ".join(f"{name} {metrics[name]:.4f}" for name in headline)
            print(f"  {key} ({metrics['rows']} rows): {values}")


def _predict(args: argparse.Namespace) -> None:
    from supportiq.ml.bundle import load_bundle
    from supportiq.ml.metrics import top_k

    if not args.text.strip():
        raise InputError("the text is empty")
    bundle = load_bundle(args.bundle)
    scores = bundle.predict([args.text])
    _print_json(
        {
            "model_version": bundle.metadata["run_id"],
            "top": [
                {"label": bundle.labels[i], "score": round(float(scores[0, i]), 4)}
                for i in top_k(scores, 3)[0]
            ],
        }
    )


def _print_json(content: object) -> None:
    print(json.dumps(content, indent=2))
