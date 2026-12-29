import contextlib
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from supportiq.cli import main
from supportiq.data.reader import InputError, read_complaints

HEADER = [
    "Complaint ID",
    "Date received",
    "Consumer complaint narrative",
    "Product",
    "Issue",
]
ROWS = [
    ["10", "2025-01-05", "Card fee of {$20.00}, call 555-123-4567", "Card", "leaky issue"],
    ["11", "2025-02-05", "Loan problem", "Loan", ""],
    ["12", "2025-03-05", "Second card problem", "Card", ""],
    # Same text as 12 in a later partition, with another label: must be dropped.
    ["13", "2025-11-05", "second  CARD problem", "Loan", ""],
    ["20", "2025-09-05", "Validation loan", "Loan", ""],
    ["21", "2025-09-06", "Unsupported product", "Crypto", ""],
    ["30", "2025-12-31", "Test card", "Card", ""],
    ["31", "2026-01-01", "Too late", "Card", ""],
    ["32", "2025-12-01", "XXXX XXXX", "Card", ""],
    ["33", "2025-12-01", "", "Card", ""],
]


def csv_bytes(rows: list[list[str]]) -> bytes:
    buffer = io.StringIO()
    csv.writer(buffer).writerows([HEADER, *rows])
    return buffer.getvalue().encode()


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.source = self.folder / "source.csv"
        self.source.write_bytes(csv_bytes(ROWS))

    def run_prepare(self, output: str = "out", *paths: Path):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(
                ["prepare", "--input", *map(str, paths or [self.source])]
                + ["--output", str(self.folder / output)]
                + ["--source", "synthetic", "--retrieved-on", "2026-01-01"]
            )
        return code, out.getvalue(), err.getvalue()

    def load(self, name: str, output: str = "out") -> list[dict]:
        text = (self.folder / output / f"{name}.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def test_end_to_end(self):
        code, out, err = self.run_prepare()
        self.assertEqual((code, err), (0, ""))
        manifest = json.loads(out)
        funnel = manifest["funnel"]
        self.assertEqual(funnel["rows_read"], 10)
        self.assertEqual(funnel["rejected"]["empty_text"], 1)
        self.assertEqual(funnel["outside_date_window"], 1)
        self.assertEqual(funnel["no_content_after_redaction"], 1)
        self.assertEqual(funnel["duplicate_text"], 1)
        self.assertEqual(funnel["eligible"], 6)
        self.assertEqual(manifest["texts_with_conflicting_labels"], 1)
        self.assertEqual(manifest["labels"], ["Card", "Loan"])
        validation = manifest["partitions"]["validation"]
        self.assertEqual(validation["coverage"], 0.5)
        self.assertEqual(validation["unsupported_labels"], {"Crypto": 1})
        self.assertIn("test: only 0 rows for 'Loan'", manifest["warnings"])

        ids = {n: {r["complaint_id"] for r in self.load(n)} for n in manifest["partitions"]}
        self.assertEqual(
            ids, {"train": {"10", "11", "12"}, "validation": {"20"}, "test": {"30"}}
        )

    def test_rows_are_redacted_and_contain_no_other_columns(self):
        self.run_prepare()
        row = next(r for r in self.load("train") if r["complaint_id"] == "10")
        self.assertEqual(row["text"], "Card fee of $20.00, call [PHONE]")
        self.assertEqual(
            set(row), {"complaint_id", "received_at", "text", "label", "fingerprint"}
        )

    def test_earlier_duplicate_wins_even_if_it_appears_later_in_the_file(self):
        self.source.write_bytes(csv_bytes(ROWS[::-1]))
        self.run_prepare()
        row = next(r for r in self.load("train") if r["complaint_id"] == "12")
        self.assertEqual((row["text"], row["label"]), ("Second card problem", "Card"))

    def test_file_order_and_zip_do_not_change_the_dataset(self):
        archive = self.folder / "source.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("complaints.csv", csv_bytes(ROWS[::-1]))
        first = json.loads(self.run_prepare("a")[1])
        second = json.loads(self.run_prepare("b", archive)[1])
        self.assertEqual(first["dataset_fingerprint"], second["dataset_fingerprint"])
        self.assertEqual(self.load("train", "a"), self.load("train", "b"))

    def test_several_files_are_checked_for_duplicates_together(self):
        paths = [self.folder / "a.csv", self.folder / "b.csv"]
        paths[0].write_bytes(csv_bytes(ROWS[:5]))
        # The first row repeats an ID from the other file.
        paths[1].write_bytes(csv_bytes([ROWS[0], *ROWS[5:]]))
        code, out, _ = self.run_prepare("many", *paths)
        self.assertEqual(code, 0)
        manifest = json.loads(out)
        self.assertEqual(manifest["funnel"]["rejected"]["duplicate_id"], 1)
        self.assertEqual(
            [f["name"] for f in manifest["source"]["files"]], ["a.csv", "b.csv"]
        )
        single = json.loads(self.run_prepare("one")[1])
        self.assertEqual(manifest["dataset_fingerprint"], single["dataset_fingerprint"])

    def test_failed_run_leaves_no_manifest_or_temporary_file(self):
        self.run_prepare()
        self.source.write_bytes(csv_bytes(ROWS[:3]))
        code, _, err = self.run_prepare()
        self.assertEqual(code, 2)
        self.assertIn("validation partition is empty", err)
        self.assertEqual(
            {p.name for p in (self.folder / "out").iterdir()},
            {"train.jsonl", "validation.jsonl", "test.jsonl"},
        )

    def test_zip_member_selection(self):
        archive = self.folder / "two.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("a.csv", csv_bytes(ROWS[:1]))
            handle.writestr("b.csv", csv_bytes(ROWS[:2]))
        self.assertEqual(len(list(read_complaints(archive, "b.csv"))), 2)
        with self.assertRaisesRegex(InputError, "found 2"):
            list(read_complaints(archive))
        with self.assertRaisesRegex(InputError, "no CSV named"):
            list(read_complaints(archive, "c.csv"))

    def test_damaged_zip_fails_clearly(self):
        archive = self.folder / "bad.zip"
        archive.write_bytes(b"not a zip")
        with self.assertRaisesRegex(InputError, "damaged ZIP"):
            list(read_complaints(archive))
