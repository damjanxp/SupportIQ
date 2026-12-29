import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from supportiq.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "complaints.csv"


def run(path: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(["inspect", "--input", str(path)])
    return code, out.getvalue(), err.getvalue()


class InspectTests(unittest.TestCase):
    def test_fixture_report(self):
        code, out, err = run(FIXTURE)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out),
            {
                "rows": {"total": 12, "accepted": 9, "rejected": 3},
                "rejections": {
                    "malformed_row": 0,
                    "invalid_date": 1,
                    "missing_id": 0,
                    "empty_text": 1,
                    "missing_label": 0,
                    "duplicate_id": 1,
                },
                "received_at": {"first": "2025-01-14", "last": "2025-08-30"},
                "labels": {
                    "Credit card": 3,
                    "Checking or savings account": 2,
                    "Debt collection": 2,
                    "Mortgage": 2,
                },
            },
        )

    def test_output_is_deterministic_and_labels_are_ordered(self):
        first, second = run(FIXTURE)[1], run(FIXTURE)[1]
        self.assertEqual(first, second)
        self.assertEqual(
            list(json.loads(first)["labels"]),
            ["Credit card", "Checking or savings account", "Debt collection", "Mortgage"],
        )

    def test_report_contains_no_narrative(self):
        self.assertNotIn("merchant", run(FIXTURE)[1])

    def test_missing_column_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            path.write_text("Complaint ID,Product\n1,Card\n", encoding="utf-8")
            code, out, err = run(path)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("Date received, Consumer complaint narrative", err)


if __name__ == "__main__":
    unittest.main()
