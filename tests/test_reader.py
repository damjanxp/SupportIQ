import tempfile
import unittest
from datetime import date
from pathlib import Path

from supportiq.data.reader import (
    Complaint,
    InputError,
    Rejection,
    parse_date,
    read_complaints,
)

HEADER = "Complaint ID,Date received,Consumer complaint narrative,Product\n"


class ReaderTestCase(unittest.TestCase):
    def read(self, content: str | bytes) -> list[Complaint | Rejection]:
        if isinstance(content, str):
            content = content.encode("utf-8")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.csv"
            path.write_bytes(content)
            return list(read_complaints(path))


class ParseDateTests(unittest.TestCase):
    def test_accepts_both_documented_formats(self):
        self.assertEqual(parse_date("02/03/2025"), date(2025, 2, 3))
        self.assertEqual(parse_date("2025-02-03"), date(2025, 2, 3))

    def test_rejects_other_values(self):
        for value in ("", "13/45/2025", "02/30/2025", "03.02.2025", "yesterday"):
            with self.subTest(value=value):
                self.assertIsNone(parse_date(value))


class FileFormatTests(ReaderTestCase):
    def test_missing_columns_are_all_named(self):
        with self.assertRaisesRegex(InputError, "Date received, Product"):
            self.read("Complaint ID,Consumer complaint narrative\n1,text\n")

    def test_empty_file_fails(self):
        with self.assertRaisesRegex(InputError, "missing required columns"):
            self.read("")

    def test_repeated_required_column_fails(self):
        with self.assertRaisesRegex(InputError, "repeated required columns: Product"):
            self.read(HEADER.strip() + ",Product\n")

    def test_header_only_file_has_no_rows(self):
        self.assertEqual(self.read(HEADER), [])

    def test_byte_order_mark_is_accepted(self):
        rows = self.read(b"\xef\xbb\xbf" + HEADER.encode() + b"1,2025-01-01,text,Card\n")
        self.assertEqual(rows[0].complaint_id, "1")

    def test_invalid_utf8_fails(self):
        with self.assertRaisesRegex(InputError, "not valid UTF-8"):
            self.read(HEADER.encode() + b"1,2025-01-01,\xff\xfe,Card\n")

    def test_unterminated_quote_fails(self):
        with self.assertRaisesRegex(InputError, "invalid CSV near line"):
            self.read(HEADER + '1,2025-01-01,"never closed,Card\n')

    def test_missing_file_fails(self):
        with self.assertRaisesRegex(InputError, "cannot read"):
            list(read_complaints(Path("does-not-exist.csv")))

    def test_column_order_and_extra_columns_do_not_matter(self):
        rows = self.read(
            "Company,Product,Complaint ID,Consumer complaint narrative,Date received\n"
            "Ignored Inc,Card,1,text,2025-01-01\n"
        )
        self.assertEqual(rows, [Complaint("1", date(2025, 1, 1), "text", "Card")])


class RowValidationTests(ReaderTestCase):
    def reasons(self, *lines: str) -> list[str | None]:
        rows = self.read(HEADER + "\n".join(lines) + "\n")
        return [row.reason if isinstance(row, Rejection) else None for row in rows]

    def test_quoted_commas_newlines_and_quotes_are_preserved(self):
        rows = self.read(HEADER + '007,2025-01-01," Not $1,200.\nI said ""no"". ",Card\n')
        self.assertEqual(rows[0].text, 'Not $1,200.\nI said "no".')
        self.assertEqual(rows[0].complaint_id, "007")

    def test_each_reason(self):
        cases = {
            "malformed_row": "1,2025-01-01,unquoted, comma,Card",
            "invalid_date": "1,nope,text,Card",
            "missing_id": " ,2025-01-01,text,Card",
            "empty_text": "1,2025-01-01,  ,Card",
            "missing_label": "1,2025-01-01,text, ",
        }
        for reason, line in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(self.reasons(line), [reason])

    def test_row_with_several_problems_gets_only_the_first_reason(self):
        self.assertEqual(self.reasons(",nope,,"), ["invalid_date"])
        self.assertEqual(self.reasons(",2025-01-01,,"), ["missing_id"])
        self.assertEqual(self.reasons("1,2025-01-01,,"), ["empty_text"])

    def test_duplicate_keeps_first_valid_row(self):
        self.assertEqual(
            self.reasons("1,nope,a,Card", "1,2025-01-01,b,Card", "1,2025-01-02,c,Card"),
            ["invalid_date", None, "duplicate_id"],
        )

    def test_blank_lines_are_not_counted(self):
        self.assertEqual(self.reasons("", "1,2025-01-01,text,Card", ""), [None])

    def test_repr_hides_narrative(self):
        row = Complaint("1", date(2025, 1, 1), "private story", "Card")
        self.assertNotIn("private story", repr(row))


if __name__ == "__main__":
    unittest.main()
