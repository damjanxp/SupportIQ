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

    command = commands.add_parser(
        "tune", help="search small grids for M1 and M2 on validation"
    )
    command.set_defaults(run=_tune)
    _add_training_arguments(command)

    command = commands.add_parser(
        "train-selected", help="train M0 to M3 with the settings chosen by tune"
    )
    command.set_defaults(run=_train_selected)
    _add_training_arguments(command)

    command = commands.add_parser(
        "freeze", help="fix candidates, champion and review threshold on validation"
    )
    command.set_defaults(run=_freeze)
    _add_training_arguments(command)
    command.add_argument("--runs", nargs=4, required=True, metavar="RUN_ID")

    command = commands.add_parser(
        "final-test", help="evaluate the frozen candidates on the test set, once"
    )
    command.set_defaults(run=_final_test)
    _add_training_arguments(command)

    command = commands.add_parser("latency", help="time single requests to one bundle")
    command.set_defaults(run=_latency)
    command.add_argument("--bundle", type=Path, required=True)
    command.add_argument("--data", type=Path, default=PROCESSED)

    command = commands.add_parser("serve", help="run the API on this computer")
    command.set_defaults(run=_serve)
    command.add_argument("--port", type=int, default=8000)

    command = commands.add_parser("predict", help="rank the products for one complaint")
    command.set_defaults(run=_predict)
    command.add_argument("--bundle", type=Path, required=True, help="bundle directory")
    command.add_argument("--text", required=True)
    return parser


def _add_training_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--data", type=Path, default=PROCESSED)
    command.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    command.add_argument("--reports", type=Path, default=Path("reports"))
    command.add_argument("--cache", type=Path, default=Path("data/cache"))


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

    _print_runs(train_baselines(args.data, args.artifacts, args.reports / "runs"))


def _download_encoder(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import download_minilm

    print(download_minilm())


def _train_semantic(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import MiniLMEncoder
    from supportiq.ml.train import train_semantic

    _print_runs(
        train_semantic(
            args.data,
            args.artifacts,
            args.reports / "runs",
            args.cache,
            MiniLMEncoder(),
        )
    )


def _tune(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import MiniLMEncoder
    from supportiq.ml.final import write_json
    from supportiq.ml.selection import tune

    result = tune(args.data, args.cache, MiniLMEncoder())
    write_json(args.reports / "tuning.json", result)
    _print_json(result)


def _train_selected(args: argparse.Namespace) -> None:
    from supportiq.ml.embeddings import MiniLMEncoder
    from supportiq.ml.final import measure_all, write_json
    from supportiq.ml.train import train_baselines, train_semantic

    path = args.reports / "tuning.json"
    if not path.is_file():
        raise InputError(f"{path} not found; run the tune command first")
    tuning = json.loads(path.read_text(encoding="utf-8"))
    places = (args.data, args.artifacts, args.reports / "runs")
    reports = train_baselines(*places, tuning["M1"]["selected"])
    reports += train_semantic(
        *places, args.cache, MiniLMEncoder(), tuning["M2"]["selected"]
    )
    _print_runs(reports)
    run_ids = [report["run_id"] for report in reports]
    latency = measure_all(run_ids, args.artifacts, args.data)
    write_json(args.reports / "latency.json", latency)
    _print_json(latency)


def _freeze(args: argparse.Namespace) -> None:
    from supportiq.ml.final import freeze

    _print_json(freeze(args.runs, args.data, args.artifacts, args.reports, args.cache))


def _final_test(args: argparse.Namespace) -> None:
    from supportiq.ml.final import run_final_test

    _print_json(run_final_test(args.data, args.artifacts, args.reports, args.cache))


def _latency(args: argparse.Namespace) -> None:
    from supportiq.ml.dataset import load_partition
    from supportiq.ml.latency import measure_latency

    texts = [example.text for example in load_partition(args.data, "validation")]
    _print_json(measure_latency(args.bundle, texts))


def _print_runs(reports: Sequence[dict[str, Any]]) -> None:
    headline = ("macro_f1", "weighted_f1", "accuracy", "top_3_accuracy")
    for report in reports:
        print(f"{report['run_id']} on validation, fitted in {report['fit_seconds']} s")
        for key in ("metrics", "metrics_without_templates"):
            metrics = report[key]
            values = "  ".join(f"{name} {metrics[name]:.4f}" for name in headline)
            print(f"  {key} ({metrics['rows']} rows): {values}")


def _serve(args: argparse.Namespace) -> None:
    import logging

    import uvicorn

    from supportiq.api.app import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # Local only. The API has no authentication, so it must not face a network.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, access_log=False)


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
